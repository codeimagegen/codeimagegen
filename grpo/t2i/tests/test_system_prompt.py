"""One system prompt: SFT, GRPO and the frozen evaluation protocol use the same string, byte for byte."""
import hashlib
import json
import unittest
from pathlib import Path

from train.system_prompt import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[3]
# sha256 of the prompt every paper run used; a change here is a different task
SHA256 = 'ff6b4f23f02b0ee8c1668de9447c2500fc3ccb645b1815e8c844a10e18c4b6cb'


class SystemPromptTest(unittest.TestCase):
    def test_matches_the_protocol(self):
        protocol = json.loads((ROOT / 'data/eval/protocol.json').read_text())
        self.assertEqual(SYSTEM_PROMPT.encode(), protocol['system_prompt'].encode())

    def test_hash_is_unchanged(self):
        self.assertEqual(hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(), SHA256)

    def test_sft_and_grpo_use_it(self):  # neither keeps a copy of its own
        for path in ('train/train_lora.py', 'grpo/t2i/trainer.py'):
            text = (ROOT / path).read_text()
            self.assertIn('import SYSTEM_PROMPT', text)
            self.assertNotIn('"Write JavaScript', text)


if __name__ == '__main__':
    unittest.main()
