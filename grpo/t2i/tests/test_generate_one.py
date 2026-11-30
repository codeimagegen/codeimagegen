"""grpo/t2i/eval/generate_one.py without a GPU: arguments, the request it builds, what it writes, and failed renders.
With GRPO_BROWSER_TEST=1 one test also renders in Chrome."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from grpo.t2i.eval import generate, generate_one as g
from train.system_prompt import SYSTEM_PROMPT

PROGRAM = ("async function render(stage) { const c = document.createElement('canvas'); c.width = c.height = 512; "
           "stage.append(c); const x = c.getContext('2d'); x.fillStyle = '#c33'; x.fillRect(100, 100, 300, 300); }")
COMPLETION = f"<think>I could use ```svg``` here</think>Here it is:\n```javascript\n{PROGRAM}\n```\nDone."


class Args(unittest.TestCase):
    def test_defaults(self):
        a = g.parse_args(["--model", "m", "--prompt", "a red fox", "--out", "fox.png"])
        self.assertEqual((a.model, a.prompt, a.out, a.seed, a.dtype, a.render_timeout_ms), ("m", "a red fox", Path("fox.png"), 0, "bfloat16", 60000))

    def test_refused(self):
        for argv in (["--model", "m", "--out", "fox.png"], ["--model", "m", "--prompt", "  ", "--out", "fox.png"],
                     ["--model", "m", "--prompt", "a fox", "--out", "fox.jpg"], ["--model", "m", "--prompt", "a fox", "--out", "fox"],
                     ["--model", "m", "--prompt", "a fox", "--out", "f.png", "--render-timeout-ms", "0"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr"):
                g.parse_args(argv)


class Request(unittest.TestCase):
    def test_protocol_system_prompt_thinking_and_sampling(self):
        protocol, _ = generate.load(("bench",))
        seen = {}
        class Tok:
            def apply_chat_template(self, messages, **kw):
                seen.update(messages=messages, **kw); return "PROMPT"
        self.assertEqual(generate.chat_prompt(Tok(), protocol, "a red fox"), "PROMPT")
        self.assertEqual(seen["messages"], [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "a red fox"}])
        self.assertIs(seen["enable_thinking"], False)
        self.assertEqual(generate.sampling(protocol, 7), dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=12000, seed=7))


class Main(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.out = Path(self.d.name) / "sub" / "fox.png"
        self.calls = []

    def tearDown(self):
        self.d.cleanup()

    def fake(self, model, prompt, protocol, seed, dtype, gpu_util):
        self.calls.append((model, prompt, seed, dtype, protocol["system_prompt"]))
        return COMPLETION

    def run_main(self, *extra):
        g.main(["--model", "org/repo", "--prompt", "a red fox", "--out", str(self.out), "--seed", "3", *extra], generate=self.fake)

    def test_writes_completion_and_program_then_renders(self):
        with mock.patch.object(g, "render", return_value=0) as r:
            self.run_main()
        self.assertEqual(self.calls, [("org/repo", "a red fox", 3, "bfloat16", SYSTEM_PROMPT)])
        self.assertEqual(self.out.with_suffix(".txt").read_text(), COMPLETION)
        self.assertEqual(self.out.with_suffix(".js").read_text(), PROGRAM)   # only the fenced code
        r.assert_called_once_with(self.out.resolve().with_suffix(".js"), self.out.resolve(), 60000)

    def test_a_failed_render_exits_nonzero_and_keeps_the_program(self):
        with mock.patch.object(g, "render", return_value=1), self.assertRaises(SystemExit) as e:
            self.run_main()
        self.assertIn("did not render", str(e.exception.code))
        self.assertTrue(self.out.with_suffix(".js").exists())

    @unittest.skipUnless(os.environ.get("GRPO_BROWSER_TEST"), "set GRPO_BROWSER_TEST=1 to render in Chrome")
    def test_renders_a_png_in_chrome(self):
        self.run_main()
        self.assertEqual(self.out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    @unittest.skipUnless(os.environ.get("GRPO_BROWSER_TEST"), "set GRPO_BROWSER_TEST=1 to render in Chrome")
    def test_a_program_that_throws_gives_no_png(self):
        self.assertNotEqual(g.render(self._write("async function render(stage) { throw new Error('x'); }"), self.out, 10000), 0)
        self.assertFalse(self.out.exists())

    def _write(self, code):
        p = Path(self.d.name) / "p.js"; p.write_text(code); return p


if __name__ == "__main__":
    unittest.main()
