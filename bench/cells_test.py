"""Tests for bench/cells.py on synthetic score files: failures and flagged programs count 0 and not valid, refusals are
dropped, and nothing is zeroed that should not be. The WISE part uses the official WISE code (bash bench/fetch.sh wise).

  python -m unittest bench/cells_test.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cases  # noqa: E402
import cells as C  # noqa: E402


def write_rows(arm, bench, n, status):
    (arm / 'rows').mkdir(parents=True)
    first = 0 if bench == 'dpg' else 1
    for i in range(first, first + n):
        rid = f'{bench}-{i:04d}-00'
        (arm / 'rows' / f'{rid}.json').write_text(json.dumps({'id': rid, 'status': status.get(rid, 'ok')}))


class DpgCells(unittest.TestCase):
    def setUp(self):
        self.arm = Path(tempfile.mkdtemp())
        write_rows(self.arm, 'dpg', 1065, {'dpg-0002-00': 'blank', 'dpg-0003-00': 'code_error'})
        recs = [{'id': 'dpg-0000', 'status': 'official_unscorable', 'score': None}]
        recs += [{'id': f'dpg-{i:04d}', 'status': 'scored', 'score': 0.5} for i in range(1, 1065)]
        recs[3] = {'id': 'dpg-0003', 'status': 'no_image', 'score': 0.0}
        self.answers = self.arm / 'answers.jsonl'
        self.answers.write_text(''.join(json.dumps(r) + '\n' for r in recs))

    def test_no_flags_changes_nothing(self):
        score, valid = C.dpg_cells(self.arm, self.answers)
        self.assertAlmostEqual(score, 100 * 0.5 * 1063 / 1064)  # only the missing image is 0
        self.assertAlmostEqual(valid, 100 * 1063 / 1065)  # blank and code error are not valid

    def test_flagged_program_scores_zero_and_is_not_valid(self):
        score, valid = C.dpg_cells(self.arm, self.answers, frozenset({'dpg-0001-00'}))
        self.assertAlmostEqual(score, 100 * 0.5 * 1062 / 1064)
        self.assertAlmostEqual(valid, 100 * 1062 / 1065)


@unittest.skipUnless((build_cases.WISE / 'gpt_eval.py').is_file(), 'no third_party/WISE (bash bench/fetch.sh wise)')
class WiseCells(unittest.TestCase):
    def setUp(self):
        self.arm = Path(tempfile.mkdtemp())
        write_rows(self.arm, 'wise', 1000, {'wise-0003-00': 'blank'})
        self.j = self.arm / 'judgements'
        self.j.mkdir()
        for p in range(1, 1001):
            status = 'extract_fail' if p == 2 else 'scored'
            c = 0.0 if p == 2 else 2.0
            (self.j / f'wise-{p:04d}.json').write_text(json.dumps({
                'id': f'wise-{p:04d}', 'prompt_id': p, 'status': status, 'consistency': c, 'realism': c,
                'aesthetic_quality': c}))

    def test_refusal_dropped_and_no_flags_changes_nothing(self):
        cons, real, aes, wiscore, valid = C.wise_cells(self.arm, self.j)
        self.assertEqual((cons, real, aes), (2.0, 2.0, 2.0))  # the refusal is dropped, not scored 0
        self.assertAlmostEqual(wiscore, 1.0)
        self.assertAlmostEqual(valid, 99.9)

    def test_flagged_program_scores_zero_and_is_not_valid(self):
        cons, _, _, wiscore, valid = C.wise_cells(self.arm, self.j, frozenset({'wise-0001-00'}))
        self.assertAlmostEqual(cons, 2.0 * 998 / 999)
        self.assertLess(wiscore, 1.0)
        self.assertAlmostEqual(valid, 99.8)


if __name__ == '__main__':
    unittest.main()
