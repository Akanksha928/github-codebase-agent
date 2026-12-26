from types import SimpleNamespace as NS

from google.genai import types

import agent
import gemini_agent


def reply(reason, *parts):
    return NS(
        candidates=[NS(finish_reason=types.FinishReason[reason],
                       content=types.Content(role="model", parts=list(parts)) if parts else None)],
        usage_metadata=NS(prompt_token_count=100, cached_content_token_count=60,
                          candidates_token_count=5, thoughts_token_count=7))


def call(name="search_code", call_id="c1", **args):
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args),
                      thought_signature=b"sig")


def client(*replies):
    queue, seen = iter(replies), []

    def generate_content(**kwargs):
        seen.append(kwargs)
        return next(queue)

    return NS(models=NS(generate_content=generate_content), seen=seen)


def test_runs_parallel_tools_then_answers(monkeypatch):
    monkeypatch.setitem(agent._DISPATCH, "search_code", lambda **kw: f"found {kw['query']}")
    messages = []
    result = gemini_agent.ask(
        client(reply("STOP", call(query="a"), call(call_id="c2", query="b")),
               reply("STOP", types.Part(text="hidden", thought=True), types.Part(text="Done"))),
        messages, "o", "r", "q")
    assert result.answer == "Done"
    assert result.usage == {"api_calls": 2, "input": 80, "cache_write": 0, "cache_read": 120, "output": 24}
    assert messages[1].parts[0].thought_signature == b"sig"
    responses = [p.function_response for p in messages[2].parts]
    assert [(r.id, r.response) for r in responses] == [("c1", {"output": "found a"}), ("c2", {"output": "found b"})]


def test_empty_reply_drops_only_that_turn():
    messages = [gemini_agent._user("earlier")]
    result = gemini_agent.ask(client(reply("SAFETY")), messages, "o", "r", "q")
    assert "SAFETY" in result.answer and len(messages) == 1


def test_cut_off_tool_call_keeps_history_valid():
    messages = []
    result = gemini_agent.ask(client(reply("MAX_TOKENS", call())), messages, "o", "r", "q")
    assert "cut off" in result.answer
    assert messages[-1].parts[0].function_response.id == "c1"


def test_final_round_has_tools_switched_off(monkeypatch):
    monkeypatch.setattr(gemini_agent, "MAX_TURNS", 1)
    monkeypatch.setitem(agent._DISPATCH, "search_code", lambda **kw: "x")
    fake = client(reply("STOP", call(query="a")), reply("STOP", types.Part(text="Best effort")))
    result = gemini_agent.ask(fake, [], "o", "r", "q")
    assert result.stop_reason == "max_turns" and result.answer == "Best effort"
    assert fake.seen[-1]["config"].tool_config.function_calling_config.mode.name == "NONE"
