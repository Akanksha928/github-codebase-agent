from types import SimpleNamespace as NS

import agent


def reply(stop_reason, *content):
    return NS(stop_reason=stop_reason, content=list(content), usage=NS(input_tokens=10, output_tokens=5))


def text(value):
    return NS(type="text", text=value)


def tool_use(name, **args):
    return NS(type="tool_use", id="t1", name=name, input=args)


def client(*replies):
    queue = iter(replies)
    return NS(beta=NS(messages=NS(create=lambda **kwargs: next(queue))))


def test_every_tool_is_wired_up():
    assert {t["name"] for t in agent.TOOLS} == set(agent._DISPATCH)


def test_runs_tool_then_answers(monkeypatch):
    monkeypatch.setitem(agent._DISPATCH, "search_code", lambda **kw: f"found {kw['query']}")
    messages = []
    result = agent.ask(
        client(reply("tool_use", tool_use("search_code", owner="o", repo="r", query="hint")),
               reply("end_turn", text("Done"))),
        messages, "o", "r", "Where is hint used?")
    assert result.answer == "Done"
    assert result.usage["api_calls"] == 2 and result.usage["input"] == 20
    assert messages[2]["content"][0]["content"] == "found hint"


def test_cut_off_tool_call_keeps_history_valid():
    messages = []
    result = agent.ask(client(reply("max_tokens", tool_use("search_code"))), messages, "o", "r", "q")
    assert "cut off" in result.answer
    assert messages[-1]["content"][0]["tool_use_id"] == "t1"


def test_refusal_drops_only_that_turn():
    messages = [{"role": "user", "content": "earlier"}]
    result = agent.ask(client(reply("refusal")), messages, "o", "r", "q")
    assert result.stop_reason == "refusal"
    assert messages == [{"role": "user", "content": "earlier"}]
