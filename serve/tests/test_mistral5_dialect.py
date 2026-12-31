"""The Mistral 5 dialect: the prompt the pack's template writes, and a reply parsed the same however it is cut."""
import unittest

from serve.models import dialect_for
from serve.models.mistral5 import MARK, MARKED, Mistral5

SOURCE = "a pack without a template"
TOOLS = [{"name": "read", "description": "d", "parameters": {"type": "object"}}]
NAMED = [{"name": "read"}]


def marked(text):
    for t in MARKED:
        text = text.replace(t, MARK[t])
    return text


def run(text, step, tools=NAMED):
    p, out = Mistral5().parser(True, tools), []
    text = marked(text)
    for i in range(0, len(text), step):
        out += p.feed(text[i:i + step])
    out += p.finish()
    r = {"reasoning": "", "content": "", "args": {}, "calls": []}
    for e in out:
        if e.kind in ("reasoning", "content"):
            r[e.kind] += e.text
        elif e.kind == "tool_args":
            r["args"][e.call.id] = r["args"].get(e.call.id, "") + e.text
        elif e.kind == "tool_call":
            r["calls"].append((e.call.name, e.call.arguments))
    r["args"] = list(r["args"].values())
    return r


class Prompt(unittest.TestCase):
    def render(self, messages, tools=None, **kw):
        d = dialect_for("mistral5", SOURCE)
        return d.template(SOURCE).render(messages, tools=tools, **d.template_kwargs(kw))

    def test_first_turn(self):
        self.assertEqual(self.render([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], TOOLS),
                         '<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read", '
                         '"description": "d", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS]'
                         '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]U[/INST]')

    def test_tool_turn(self):
        t = self.render([{"role": "user", "content": "U"},
                         {"role": "assistant", "content": "", "reasoning_content": "R", "tool_calls": [
                             {"function": {"name": "read", "arguments": {"p": "a"}}}]},
                         {"role": "tool", "content": "X"}], reasoning_effort="max")
        self.assertTrue(t.endswith('{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]U[/INST][THINK]R[/THINK][TOOL_CALLS]read[ARGS]'
                                   '{"p": "a"}</s>[TOOL_RESULTS]X[/TOOL_RESULTS]'), t)

    def test_efforts(self):
        d = Mistral5()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "max")], ["low", "high", "high", "max"])
        off = self.render([{"role": "user", "content": "U"}], enable_thinking=False)
        self.assertTrue(off.endswith('{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]U[/INST][THINK][/THINK]'), off)
        self.assertTrue(self.render([{"role": "user", "content": "U"}], reasoning_effort="low").endswith("[INST]U[/INST]"))

    def test_shut_history_keeps_the_prefix(self):
        # with thinking off the prompt ends [THINK][/THINK]; an assistant turn in history must carry the same empty
        # block before its content, or the next turn's prompt stops matching the ids the previous turn generated.
        first = self.render([{"role": "user", "content": "U"}], enable_thinking=False)
        second = self.render([{"role": "user", "content": "U"}, {"role": "assistant", "content": "OK"},
                              {"role": "user", "content": "V"}], enable_thinking=False)
        self.assertTrue(second.startswith(first), second)
        self.assertTrue(second[len(first):].startswith("OK</s>[INST]V[/INST][THINK][/THINK]"), second)


class Reply(unittest.TestCase):
    def same(self, text, **want):
        for step in (1, 2, 3, 7, 1000):
            got = run(text, step)
            for k, v in want.items():
                self.assertEqual(got[k], v, (step, k))

    def test_whole(self):
        self.same('[THINK]hm[/THINK]Ok.[TOOL_CALLS]read[ARGS]{"p": "a[}\\"", "n": [1, 2]}[TOOL_CALLS]read[ARGS]{}',
                  reasoning="hm", content="Ok.", calls=[("read", {"p": 'a[}"', "n": [1, 2]}), ("read", {})],
                  args=['{"p": "a[}\\"", "n": [1, 2]}', "{}"])

    def test_no_thinking_and_text_after_a_call(self):
        self.same('Hi[TOOL_CALLS]read[ARGS]{"p": 1} done', content="Hi done", calls=[("read", {"p": 1})])

    def test_cut_off(self):
        self.same('[THINK]a[/THINK][TOOL_CALLS]read[ARGS]{"p": "ab', calls=[], args=['{"p": "ab"}'], content="")
        self.same("[THINK]still", reasoning="still", content="")
        for end in ("", " ", "\n"):          # right after [ARGS]: no call with empty arguments
            self.same('[TOOL_CALLS]read[ARGS]{"p": 1}[TOOL_CALLS]write[ARGS]' + end, calls=[("read", {"p": 1})], content="")
        self.same("[TOOL_CALLS]read[ARGS]{}", calls=[("read", {})], args=["{}"])

    def test_no_tools_is_text(self):
        self.assertEqual(run("a[TOOL_CALLS]read[ARGS]{}", 1, None)["content"], "a[TOOL_CALLS]read[ARGS]{}")


if __name__ == "__main__":
    unittest.main()
