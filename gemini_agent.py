"""Gemini version of the agent loop. Shares the tools, prompt and limits in agent.py."""

from __future__ import annotations

from typing import Any, Callable

from google import genai
from google.genai import types

from agent import (
    MAX_TOKENS, MAX_TURNS, OUT_OF_TURNS, SYSTEM_PROMPT, TOOLS,
    AgentResult, ToolCall, execute_tool, new_usage,
)

MODEL = "gemini-3.5-flash-lite"  # free tier; gemini-3.8-flash is stronger but often overloaded


def make_client(api_key: str) -> genai.Client:
    # The free tier has per-minute limits, so retry once. Kept short: someone is waiting.
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=60_000, retry_options=types.HttpRetryOptions(attempts=2, initial_delay=3)))


def _config(allow_tools: bool = True) -> types.GenerateContentConfig:
    mode = types.FunctionCallingConfigMode.AUTO if allow_tools else types.FunctionCallingConfigMode.NONE
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=MAX_TOKENS,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=t["name"], description=t["description"], parameters_json_schema=t["input_schema"])
            for t in TOOLS
        ])],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _add_usage(total: dict[str, int], u: Any) -> None:
    total["api_calls"] += 1
    if u is None:
        return
    cached = u.cached_content_token_count or 0
    total["input"] += (u.prompt_token_count or 0) - cached  # Gemini's prompt count includes cached tokens
    total["cache_read"] += cached
    total["output"] += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)


def _user(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _tool_result(call: types.FunctionCall, content: str, is_error: bool) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(
        id=call.id, name=call.name, response={"error" if is_error else "output": content}))


def ask(
    client: genai.Client,
    messages: list[types.Content],
    owner: str,
    repo: str,
    question: str,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> AgentResult:
    """Run the agent loop for one question. Appends to `messages`, like agent.ask."""
    turn_start = len(messages)
    messages.append(_user(f"Repository: {owner}/{repo}\n\nQuestion: {question}"))

    files_read: list[str] = []
    calls: list[ToolCall] = []
    usage = new_usage()

    # One extra round at the end, without tools, for a best-effort answer.
    for turn in range(MAX_TURNS + 1):
        last = turn == MAX_TURNS
        if last:
            messages.append(_user(OUT_OF_TURNS))
        response = client.models.generate_content(model=MODEL, contents=messages, config=_config(not last))
        _add_usage(usage, response.usage_metadata)

        candidate = response.candidates[0] if response.candidates else None
        reason = candidate.finish_reason.name if candidate and candidate.finish_reason else "BLOCKED"
        if not candidate or not candidate.content or not candidate.content.parts:
            del messages[turn_start:]  # nothing usable to keep; follow-up questions still work
            return AgentResult(f"Gemini returned no answer (reason: {reason}). Try again or rephrase.",
                               files_read, calls, reason, usage)

        # Kept exactly as returned: it carries thought signatures that Gemini needs back.
        messages.append(candidate.content)
        parts = candidate.content.parts
        function_calls = [p.function_call for p in parts if p.function_call]

        if function_calls and reason == "STOP" and not last:
            results = []
            for fc in function_calls:
                content, is_error = execute_tool(fc.name, dict(fc.args or {}), files_read, calls, on_tool_call)
                results.append(_tool_result(fc, content, is_error))
            messages.append(types.Content(role="user", parts=results))
            continue

        if function_calls:  # cut off mid tool call: answer each one so the history stays valid
            messages.append(types.Content(role="user", parts=[
                _tool_result(fc, "Not run: the response was cut off.", True) for fc in function_calls]))
        text = "".join(p.text for p in parts if p.text and not p.thought).strip()
        if reason == "MAX_TOKENS":
            text += "\n\n_(Answer cut off: the response hit the output token limit.)_"
        return AgentResult(text or "_(No answer returned.)_", files_read, calls,
                           "max_turns" if last else reason, usage)

    raise AssertionError("unreachable")
