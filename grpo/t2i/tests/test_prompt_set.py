"""PROMPT_SET resolves every registered set and rejects unknown names."""
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SH = REPO / 'grpo/t2i/launch/prompt_set.sh'


def run(name):
    return subprocess.run(['bash', str(SH), str(REPO), name], capture_output=True, text=True)


def test_every_registered_set_resolves_to_a_file():
    names = [l.split('\t')[0] for l in (REPO / 'grpo/t2i/prompt_sets.tsv').read_text().splitlines() if l and l[0] != '#']
    assert 'ge2-prism' in names
    for n in names:
        r = run(n)
        assert r.returncode == 0, r.stderr
        assert Path(r.stdout.strip()).is_file()


def test_unknown_or_prefix_name_fails():
    for n in ['nope', 'ge2', '']:
        r = run(n)
        assert r.returncode != 0 and 'unknown PROMPT_SET' in r.stderr


class PromptSetTest(unittest.TestCase):
    test_registered = staticmethod(test_every_registered_set_resolves_to_a_file)
    test_unknown = staticmethod(test_unknown_or_prefix_name_fails)


if __name__ == "__main__":
    unittest.main()
