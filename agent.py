"""Claude agent loop + tool definitions for answering questions about a GitHub repo."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic

import github_tools as gh

MODEL = "claude-opus-5-5"
EFFORT = "medium"        # low | medium | high | xhigh | max - raise for deeper exploration
MAX_TOKENS = 16000
MAX_TURNS = 25           # hard cap on tool-use round trips per question

OUT_OF_TURNS = (
    "You've reached the exploration limit. Answer now with what you have, noting any gaps, "
    "and include the Sources section."
)

SYSTEM_PROMPT = """You are a codebase intelligence agent. You answer questions about a single public GitHub repository by exploring it with your tools.

How to work:
- Start from the file tree (get_repo_tree) unless you already have it from earlier in the conversation. For a question about a specific name or error message, skip the tree and go straight to search_code. Use search_files to narrow down by path keywords.
- To find where something is defined, used or called, start with search_code: it searches every file in one step. Then read only the regions that matter.
- For big files, or when you know the name of what you're looking for, use search_in_file first to find the line numbers, then read just that region with get_file_content(start_line, end_line). If a read says the file was truncated, continue with start_line or search; never guess about code you couldn't see.
- Read the files that actually answer the question with get_file_content. Read enough to be confident; don't guess about code you haven't opened. Prefer a few targeted reads over many shallow ones, and read independent files in parallel.
- For questions about issues, use get_open_issues (pass `number` for a specific issue, or `label` such as "good first issue").
- Every tool result stays in the conversation and costs tokens on each later step, so prefer searches and line ranges to whole files, and don't re-read what you already have.
- Stop exploring once you can answer with confidence.

How to answer (Markdown):
- Lead with the direct answer, then supporting detail. Reference code as `path/to/file.ext` (add function/class names where helpful).
- For "what would I change" questions, give a concrete, ordered list of files and what to change in each.
- If something is uncertain or the repo doesn't seem to contain what was asked, say so plainly.
- End with a section titled exactly "**Sources**" listing every file path you relied on, one per line, as `path` - one-line reason."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_repo_tree",
        "description": "Return the list of file paths in the repository's default branch, with binary files, node_modules, .git, vendor and build directories removed. Larger repos return root files and folder sizes instead; use search_files for exact paths. Also returns the default branch and primary language. Use it to orient yourself for broad questions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string", "description": "Repository owner (user or org)."},
                "repo": {"type": "string", "description": "Repository name."},
            },
            "required": ["owner", "repo"],
        },
    },
    {
        "name": "get_file_content",
        "description": "Read the text content of one file in the repository. Use exact paths from get_repo_tree or search_files. Binary and vendored files are refused. Without a line range, files over about 400 lines are cut off, and the result says which line to continue from. Pass start_line/end_line to read only part of a file (returned with line numbers); this is the cheap way to read a function you located with search_in_file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "path": {"type": "string", "description": "File path relative to the repo root, e.g. src/auth/login.py"},
                "start_line": {"type": "integer", "description": "Optional: first line to read (1-based)."},
                "end_line": {"type": "integer", "description": "Optional: last line to read (inclusive)."},
            },
            "required": ["owner", "repo", "path"],
        },
    },
    {
        "name": "search_in_file",
        "description": "Search the text inside one file (case-insensitive, like Ctrl+F) and return only the matching lines with line numbers and a few lines of context. Much cheaper than reading a big file. Use it to locate a function, class, or error message, then read that region with get_file_content(start_line, end_line).",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "path": {"type": "string", "description": "File path relative to the repo root."},
                "query": {"type": "string", "description": "Exact text to find, e.g. 'def get_error_hint' or 'class Option'."},
                "context": {"type": "integer", "description": "Lines of context around each match (default 3, max 10)."},
            },
            "required": ["owner", "repo", "path", "query"],
        },
    },
    {
        "name": "search_code",
        "description": "Search the text of every file in the repository at once (case-insensitive, exact text, not regex). Returns matching lines as path, line number and text, main source first, then tests and docs. Best way to find where a function, class, setting or error message is defined and everywhere it is used. Pass `path` to limit it to paths containing that text, e.g. 'src/'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "query": {"type": "string", "description": "Exact text to find, e.g. 'get_error_hint('."},
                "path": {"type": "string", "description": "Optional: only search files whose path contains this text."},
            },
            "required": ["owner", "repo", "query"],
        },
    },
    {
        "name": "search_files",
        "description": "Find files whose path contains a keyword (case-insensitive). Space-separated words must all appear in the path. Searches paths only; use search_code for file contents. Good for 'auth', 'test', 'routes', 'middleware', etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "keyword": {"type": "string", "description": "Keyword(s) to match against file paths."},
            },
            "required": ["owner", "repo", "keyword"],
        },
    },
    {
        "name": "get_open_issues",
        "description": "List open issues with number, title, labels, comment count and a short body excerpt (up to 50, most recently updated first). Pass `number` to get the full text of one specific issue, or `label` (e.g. 'good first issue', 'bug') to filter.",
        "input_schema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "number": {"type": "integer", "description": "Optional: a specific issue number to fetch in full."},
                "label": {"type": "string", "description": "Optional: only list issues with this label."},
            },
            "required": ["owner", "repo"],
        },
    },
]

_DISPATCH: dict[str, Callable[..., str]] = {
    "get_repo_tree": gh.get_repo_tree,
    "get_file_content": gh.get_file_content,
    "search_in_file": gh.search_in_file,
    "search_code": gh.search_code,
    "search_files": gh.search_files,
    "get_open_issues": gh.get_open_issues,
}


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    is_error: bool = False
    summary: str = ""


@dataclass
class AgentResult:
    answer: str
    files_read: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict[str, int] = field(default_factory=lambda: new_usage())


def new_usage() -> dict[str, int]:
    """Token counters, summed over every API call for one question."""
    return {"api_calls": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}


def _add_usage(total: dict[str, int], u: Any) -> None:
    total["api_calls"] += 1
    total["input"] += getattr(u, "input_tokens", 0) or 0
    total["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
    total["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
    total["output"] += getattr(u, "output_tokens", 0) or 0


def _run_tool(name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Execute one tool. Returns (content, is_error). Rate-limit errors propagate so the UI can show them."""
    fn = _DISPATCH.get(name)
    if fn is None:
        return f"Unknown tool: {name}", True
    try:
        return fn(**args), False
    except gh.GitHubRateLimitError:
        raise
    except gh.GitHubError as e:
        return str(e), True
    except TypeError as e:  # bad/missing arguments from the model
        return f"Invalid arguments for {name}: {e}", True


def _summarize(call: ToolCall, content: str) -> str:
    if call.is_error:
        return content[:200]
    if call.name == "get_file_content":
        return f"{len(content):,} chars"
    first = content.splitlines()[0] if content else ""
    return first[:120]


def execute_tool(
    name: str,
    args: dict[str, Any],
    files_read: list[str],
    calls: list[ToolCall],
    on_tool_call: Callable[[ToolCall], None] | None,
) -> tuple[str, bool]:
    """Run one tool and record it for the UI. Returns (content, is_error). Used by both providers."""
    content, is_error = _run_tool(name, args)
    call = ToolCall(name, args, is_error)
    call.summary = _summarize(call, content)
    calls.append(call)
    if name in ("get_file_content", "search_in_file") and not is_error and not content.startswith("Skipped"):
        path = str(args.get("path", "")).lstrip("/")
        if path and path not in files_read:
            files_read.append(path)
    if on_tool_call:
        on_tool_call(call)
    return content, is_error


def ask(
    client: anthropic.Anthropic,
    messages: list[dict[str, Any]],
    owner: str,
    repo: str,
    question: str,
    on_tool_call: Callable[[ToolCall], None] | None = None,
) -> AgentResult:
    """Run the agent loop for one question.

    `messages` is the session's full API history. It is appended to in place
    (earlier turns are never edited), so those turns - including tool results and thinking
    blocks - stay valid and cacheable for follow-up questions.
    """
    turn_start = len(messages)
    messages.append({"role": "user", "content": f"Repository: {owner}/{repo}\n\nQuestion: {question}"})

    files_read: list[str] = []
    calls: list[ToolCall] = []
    usage = new_usage()

    for _ in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": EFFORT},
            cache_control={"type": "ephemeral"},  # caches the growing history across loop iterations
            # If a safety classifier declines, the API reruns the request on a suitable fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        messages.append({"role": "assistant", "content": response.content})
        _add_usage(usage, response.usage)

        if response.stop_reason == "refusal":
            del messages[turn_start:]  # drop the declined turn so follow-up questions still work
            return AgentResult("The model declined to answer this request.", files_read, calls, "refusal", usage)

        if response.stop_reason == "pause_turn":
            continue

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            if tool_uses:
                # Cut off mid tool call. The API rejects a tool_use without a result, so answer
                # each one to keep the history valid for the next question.
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                     "content": "Not run: the response was cut off."}
                    for tu in tool_uses
                ]})
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                text += "\n\n_(Answer cut off: the response hit the output token limit.)_"
            return AgentResult(text or "_(No answer returned.)_", files_read, calls, response.stop_reason, usage)

        results = []
        for tu in tool_uses:
            args = tu.input if isinstance(tu.input, dict) else json.loads(tu.input)
            content, is_error = execute_tool(tu.name, args, files_read, calls, on_tool_call)
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": content, "is_error": is_error})

        # All results for one assistant turn go back in a single user message.
        messages.append({"role": "user", "content": results})

    # Out of turns: ask for a final answer without more tool use.
    messages.append({
        "role": "user",
        "content": OUT_OF_TURNS,
    })
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        tool_choice={"type": "none"},
        messages=messages,
        output_config={"effort": EFFORT},
        cache_control={"type": "ephemeral"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    messages.append({"role": "assistant", "content": response.content})
    _add_usage(usage, response.usage)
    text = "\n".join(b.text for b in response.content if b.type == "text").strip()
    return AgentResult(text or "_(No answer returned.)_", files_read, calls, "max_turns", usage)
