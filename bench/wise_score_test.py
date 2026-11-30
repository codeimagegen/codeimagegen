"""Tests for bench/wise_score.py. No API calls (the HTTP post is replaced). They use the official WISE code, so they
need its checkout (bash bench/fetch.sh wise) and are skipped without it.

  python -m unittest bench/wise_score_test.py
"""
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cases  # noqa: E402

HAVE_WISE = (build_cases.WISE / "gpt_eval.py").is_file()
if HAVE_WISE:
    import wise_score as S  # noqa: E402

PNG = bytes.fromhex('89504e470d0a1a0a0000000d4948445200000001000000010806000000'
                    '1f15c4890000000d49444154789c6360f8cf00000301010018dd8db00000000049454e44ae426082')


def reply(text):
    return {'id': 'r', 'model': 'm', 'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1000, 'completion_tokens': 17}}


@unittest.skipUnless(HAVE_WISE, "no third_party/WISE (bash bench/fetch.sh wise)")
class WiseScoring(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.arm, self.out = self.tmp / 'arm', self.tmp / 'out'
        (self.arm / 'images').mkdir(parents=True)
        self.manifest = self.tmp / 'wise-manifest.json'  # as bench/build_cases.py writes it, from the upstream files
        self.manifest.write_text(json.dumps({'prompts': build_cases.wise_prompts()}))

    def run_main(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            S.main([str(self.arm), '--out', str(self.out), '--manifest', str(self.manifest), *extra])
        return json.loads((self.out / 'summary.json').read_text())

    def test_no_images_scores_zero_without_calling_the_judge(self):
        S.post = lambda *a: self.fail('judge called for a missing image')
        s = self.run_main()
        a = s['all_prompts']
        self.assertEqual(s['valid_rate'], 0.0)
        self.assertEqual(s['status_counts'], {'no_image': 1000})
        for k in ('wiscore', 'consistency', 'realism', 'aesthetics', 'wiscore_unweighted_mean'):
            self.assertEqual(a[k], 0.0, k)
        self.assertTrue(all(c['wiscore'] == 0.0 for c in a['categories'].values()))
        self.assertEqual(s['scored_only']['n'], 0)

    def test_judge_defaults_to_the_live_snapshot(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.main([str(self.arm), '--out', str(self.out), '--manifest', str(self.manifest), '--dry-run'])
        self.assertIn('with gpt-4o-2024-08-06 [dry run]', out.getvalue())
        self.assertNotEqual(S.DEFAULT_JUDGE, S.OFFICIAL_JUDGE)  # the official one is shut down

    def test_an_explicit_judge_is_kept(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            S.main([str(self.arm), '--out', str(self.out), '--manifest', str(self.manifest), '--dry-run', '--judge', 'gpt-4o-2024-11-20'])
        self.assertIn('with gpt-4o-2024-11-20 [dry run]', out.getvalue())

    def test_official_formula_on_known_example(self):
        # wise-0001 (cultural): C2 R1 A0 -> (1.4 + 0.2 + 0) / 2 = 0.8; wise-0950 (chemistry): 2 2 2 -> 1.0; rest missing = 0
        for pid, (c, r, a) in {'wise-0001': (2, 1, 0), 'wise-0950': (2, 2, 2)}.items():
            (self.arm / 'images' / f'{pid}-00.png').write_bytes(PNG)
            (self.out / 'judgements').mkdir(parents=True, exist_ok=True)
            S.atomic(self.out / 'judgements' / f'{pid}.json', {
                'id': pid, 'prompt_id': int(pid[5:]), 'status': 'scored', 'consistency': c, 'realism': r,
                'aesthetic_quality': a, 'image_sha256': S.sha256(PNG), 'judge': 'gpt-4o-2024-08-06'})
        S.post = lambda *a: self.fail('judge called for an already judged image')
        s = self.run_main('--judge', 'gpt-4o-2024-08-06')
        a = s['all_prompts']
        self.assertAlmostEqual(a['categories']['cultural']['wiscore'], 0.8 / 400)
        self.assertAlmostEqual(a['categories']['chemistry']['wiscore'], 1.0 / 100)
        self.assertAlmostEqual(a['categories']['time']['wiscore'], 0.0)
        self.assertAlmostEqual(a['wiscore'], 0.4 * 0.8 / 400 + 0.1 * 1.0 / 100)
        self.assertAlmostEqual(a['consistency'], 4 / 1000)
        self.assertAlmostEqual(s['valid_rate'], 2 / 1000)
        self.assertAlmostEqual(s['scored_only']['wiscore_unweighted_mean'], 0.9)
        self.assertIsNone(s['scored_only']['wiscore'])  # not every category has a scored image

    def test_matches_official_calculate_py(self):
        recs = [{'prompt_id': i, 'consistency': i % 3, 'realism': (i // 3) % 3, 'aesthetic_quality': (i * 7) % 3}
                for i in range(1, 1001)]
        f = self.tmp / 'scores.jsonl'
        f.write_text(''.join(json.dumps(r) + '\n' for r in recs))
        printed = subprocess.run([sys.executable, str(S.OFFICIAL / 'Calculate.py'), str(f), '--category', 'all'],
                                 capture_output=True, text=True, check=True).stdout
        official = float(re.search(r'Overall WiScore: ([\d.]+)', printed).group(1))
        ours = S.aggregate(recs)
        self.assertEqual(f"{ours['wiscore']:.2f}", f'{official:.2f}')
        cats = re.search(r'Overall\n([\d.\s]+)$', printed).group(1).split()
        self.assertEqual([f"{ours['categories'][c]['wiscore']:.2f}" for c in
                          ('cultural', 'time', 'space', 'biology', 'physics', 'chemistry')], cats[:6])

    def test_refusal_then_scores_is_scored_and_three_refusals_score_zero(self):
        p = {'id': 'wise-0001', 'prompt_id': 1, 'prompt': 'x', 'explanation': 'y'}
        img = self.tmp / 'i.png'
        img.write_bytes(PNG)
        (self.out / 'api-evidence').mkdir(parents=True)
        seq = iter([reply("I'm sorry, I can't assist with that."), reply('Consistency: 2\nRealism: 0\nAesthetic Quality: 1')])
        S.post = lambda *a: next(seq)
        r = S.judge_one(p, img, self.out, 'k')
        self.assertEqual((r['status'], r['consistency'], r['realism'], r['aesthetic_quality']), ('scored', 2, 0, 1))
        self.assertEqual(len(r['attempts']), 2)
        self.assertIsNone(S.unresolved(self.out, 'wise-0001'))  # every request has its response on disk
        S.post = lambda *a: reply("I'm sorry, I can't assist with that.")
        p['id'] = 'wise-0002'
        r = S.judge_one(p, img, self.out, 'k')
        self.assertEqual((r['status'], r['consistency'], r['realism'], r['aesthetic_quality']), ('extract_fail', 0, 0, 0))
        self.assertEqual(len(r['attempts']), 3)

    def test_valid_reply_parses_first_try_and_partial_reply_is_flagged(self):
        # non-firing: a reply in the official example format is scored from the first call, no retry (note: the official
        # regex does NOT parse "**Consistency:** 1"; such replies retry and can end as extract_fail, as in the official code)
        p = {'id': 'wise-0003', 'prompt_id': 3, 'prompt': 'x', 'explanation': 'y'}
        img = self.tmp / 'i.png'
        img.write_bytes(PNG)
        (self.out / 'api-evidence').mkdir(parents=True)
        calls = []
        S.post = lambda *a: calls.append(1) or reply(
            'Consistency: 1\nRealism: 2\nAesthetic Quality: 2')
        r = S.judge_one(p, img, self.out, 'k')
        self.assertEqual((r['status'], r['consistency'], r['realism'], r['aesthetic_quality']), ('scored', 1, 2, 2))
        self.assertEqual(len(calls), 1)
        # firing: a reply missing a sub-score is never scored from the partial parse; 3 such replies -> extract_fail (0)
        p['id'] = 'wise-0004'
        S.post = lambda *a: reply('Consistency: 2\nRealism: 2')
        r = S.judge_one(p, img, self.out, 'k')
        self.assertEqual((r['status'], r['consistency'], r['realism'], r['aesthetic_quality']), ('extract_fail', 0, 0, 0))
        self.assertEqual(len(r['attempts']), 3)

    def test_refusals_dropped_excludes_extract_fail_and_keeps_no_image_at_zero(self):
        # wise-0001 scored 2/2/2 (WiScore 1.0), wise-0002 extract_fail, the other 398 cultural prompts have no image
        (self.out / 'judgements').mkdir(parents=True, exist_ok=True)
        for pid, status, c in (('wise-0001', 'scored', 2), ('wise-0002', 'extract_fail', 0)):
            (self.arm / 'images' / f'{pid}-00.png').write_bytes(PNG)
            S.atomic(self.out / 'judgements' / f'{pid}.json', {
                'id': pid, 'prompt_id': int(pid[5:]), 'status': status, 'consistency': c, 'realism': c,
                'aesthetic_quality': c, 'image_sha256': S.sha256(PNG), 'judge': 'gpt-4o-2024-08-06'})
        S.post = lambda *a: self.fail('judge called for an already judged image')
        s = self.run_main('--judge', 'gpt-4o-2024-08-06')
        d, a = s['all_prompts_refusals_dropped'], s['all_prompts']
        self.assertEqual(d['n'], 999)  # only the refusal is dropped
        self.assertEqual(d['categories']['cultural']['n'], 399)
        self.assertAlmostEqual(d['categories']['cultural']['wiscore'], 1.0 / 399)  # no_image prompts count 0
        self.assertAlmostEqual(d['wiscore'], 0.4 * 1.0 / 399)
        self.assertAlmostEqual(a['categories']['cultural']['wiscore'], 1.0 / 400)  # all_prompts unchanged: refusal = 0
        self.assertEqual(s['status_counts'], {'scored': 1, 'extract_fail': 1, 'no_image': 998})

    def test_changed_image_after_judging_is_refused(self):
        self.test_official_formula_on_known_example()
        (self.arm / 'images' / 'wise-0001-00.png').write_bytes(PNG + b'x')
        with self.assertRaises(SystemExit):
            self.run_main('--summarize')


if __name__ == '__main__':
    unittest.main()
