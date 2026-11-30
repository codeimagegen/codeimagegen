"""strip_fence takes the program out of a completion, and leaves an already bare program alone."""
import unittest

from grpo.rendering import strip_fence


class StripFenceTest(unittest.TestCase):
    def test_fenced(self):
        self.assertEqual(strip_fence("```js\nconst a=1;\n```"), "const a=1;")

    def test_truncated_fence_still_yields_code(self):
        self.assertEqual(strip_fence("```javascript\nconst c = `rgba(1,2,3)`;"), "const c = `rgba(1,2,3)`;")

    def test_thinking_then_code(self):
        self.assertEqual(strip_fence("The user wants a drumstick.\nLet's design:\n</think>\nasync function render(stage){}"),
                         "async function render(stage){}")
        self.assertEqual(strip_fence("reasoning\n</think>\n```js\nconst a=1;\n```"), "const a=1;")

    def test_reasoning_that_mentions_the_tag_does_not_split_early(self):
        self.assertEqual(strip_fence("I should end with </think> now.\n</think>\nconst a=1;"), "const a=1;")

    def test_bare_program_passes_through(self):  # does not fire on legitimate input
        self.assertEqual(strip_fence("const a=1;"), "const a=1;")
        program = "async function render(stage){\n  const s = `a ${1}`;\n}"
        self.assertEqual(strip_fence(program), program)


if __name__ == "__main__":
    unittest.main()
