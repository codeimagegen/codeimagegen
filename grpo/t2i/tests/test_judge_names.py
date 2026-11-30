"""The --judge names: relay.mjs's JUDGES list is the source; reward_server.py and the launchers' check_judge.sh accept exactly the same."""
import ast
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def relay_judges():
    text = (ROOT / 'grpo/t2i/relay.mjs').read_text()
    return json.loads(re.search(r"const JUDGES = (\[[^\]]*\]);", text).group(1).replace("'", '"'))


def server_judges():
    for node in ast.walk(ast.parse((ROOT / 'grpo/t2i/reward_server.py').read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument' and node.args[0].value == '--judge':
            return [ast.literal_eval(k.value) for k in node.keywords if k.arg == 'choices'][0]


def launcher_judges():
    text = (ROOT / 'grpo/t2i/launch/check_judge.sh').read_text()
    return re.search(r'case "\$GRPO_JUDGE" in ([^)]*)\)', text).group(1).split('|')


class JudgeNamesTest(unittest.TestCase):
    def test_same_names_everywhere(self):
        names = relay_judges()
        self.assertEqual(len(names), 9)
        self.assertNotIn('prism', names)   # the legacy PRISM reward is gone; PRISM-Bench scoring is grpo/t2i/eval/score_prism.mjs
        self.assertEqual(list(server_judges()), names)
        self.assertEqual(launcher_judges(), names)

    def test_paper_rewards_are_accepted(self):  # IR, PR, IPR, avgR and the supplementary variants are not rejected
        for name in ('image', 'code', 'imagecode', 'combined', 'imagecode-look', 'combined-look', 'imagecode-struct',
                     'imagecode-aesthetics', 'combined-aesthetics'):
            self.assertIn(name, relay_judges())


if __name__ == '__main__':
    unittest.main()
