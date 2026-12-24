"""Sensor lines (2026-12-09): the repeated call and the first text loop are reported in the thinking as SENSOR: lines
when INLINE_SENSORS=1. The output-budget marks were removed 2026-12-10; a test checks none is written."""
import asyncio, os, sys
os.environ["INLINE_SENSORS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_inline_tools import transport, execute, log, reply_of, CALLS, MOVE, AFTER_TOOL  # noqa: E402
import inline_tools as it  # noqa: E402
from manage import detect_repetition  # noqa: E402


def run(script, max_tokens=None, **kw):
    body = {"messages": kw.pop("messages", [{"role": "user", "content": "do it"}]), "tools": kw.pop("tools", [])}
    if max_tokens:
        body["max_tokens"] = max_tokens
    async def go():
        return [ev async for ev in it.run(body, "http://x", "m", execute, log, detect_repetition, transport(script), **kw)]
    evs = asyncio.run(go())
    return "".join(v for k, v in evs if k == "reasoning"), "".join(v for k, v in evs if k == "content"), evs[-1][1]


def test_no_budget_marks():
    assert it.SENSORS
    def script(p):
        r = reply_of(p)
        if r.count("Step 39") >= 1:
            return "Done planning.</think>done", "stop"
        return "".join(f"Step {i} of the plan is fine.\n" for i in range(40)), "stop"
    reasoning, content, end = run(script, max_tokens=400)
    assert "SENSOR:" not in reasoning and "output tokens used" not in reasoning, reasoning
    assert content == "done" and end["stats"]["sensors"] == 0


def test_repeated_call():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        n = r.count("TOOL RESPONSE")
        if n < 2:
            return 'Check it.\n{"move": "forward"}\n', "stop"
        return "Same again.</think>ok", "stop"
    reasoning, content, end = run(script, tools=MOVE, messages=AFTER_TOOL, inline_client_tools=("move",))
    assert reasoning.count("TOOL RESPONSE: moved forward") == 2
    assert "SENSOR: this exact call has now been made 2 times in this reply, with the same response each time." \
        in reasoning and end["stats"]["sensors"] == 1


def test_first_loop_is_reported_not_ended():
    para = "I should check the wall again because the wall might have moved since I last checked it. "
    def script(p):
        r = reply_of(p)
        if "SENSOR:" in r:
            return "Right, stop circling.</think>moved on", "stop"
        return para * 12, "stop"
    reasoning, content, end = run(script)
    assert "SENSOR: the last" in reasoning and "repeat the" in reasoning
    assert content == "moved on" and end["stats"]["loop_sensed"] == 1 and end["stats"]["loops"] == 0


def test_native_xml_call_is_moved_into_the_thinking():
    CALLS.clear()
    def script(p):
        r = reply_of(p)
        if "TOOL RESPONSE" in r:
            return "Wall ahead, so stop.</think>stopped", "stop"
        return ("Go.</think>Moving now.<tool_call>\n<function=move>\n<parameter=direction>\nforward\n"
                "</parameter>\n</function>\n</tool_call>"), "stop"
    reasoning, content, end = run(script, tools=MOVE, messages=AFTER_TOOL, inline_client_tools=("move",), memory=False)
    assert ("move", {"direction": "forward"}) in CALLS, CALLS
    assert 'Go.\n{"move": {"direction": "forward"}}\nTOOL RESPONSE: moved forward' in reasoning, reasoning
    assert content.endswith("stopped") and end["stats"]["moved"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
