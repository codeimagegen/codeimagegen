import hashlib
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from grpo.state import file_hash
from grpo.t2i.reward import JUDGES, RewardState, await_results, check_code_judgement as check_judgement, judge_prompt, post_requests, relay_key

FAILURE = JUDGES['code']['failure']


def chat(user, system='Write JavaScript that renders the described image.'):
    return [dict(role='system', content=system), dict(role='user', content=user)]


def batch(d, statuses, prompts=('a red cube', 'two cats'), g=8):
    rows = []
    for i, s in enumerate(statuses):
        code = Path(d) / f'{i}.js'
        code.write_text(f'// program {i}')
        p = prompts[i // g]
        rows.append(dict(id=f'run:1:{i}', group_id=f'run:1:group-{i // g}', prompt=p, prompt_hash=p, prism_category='composition',
                         status=s, code=str(code), code_sha256=file_hash(code), split='sft', family='compositional'))
    return rows


def judged(rows, score=60):
    return {i: dict(score=score, code_sha256=r['code_sha256']) for i, r in enumerate(rows) if r['status'] == 'ok'}


class CodeRewardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.d = self.tmp.name
        self.state = RewardState(judge='code', provenance=dict(x=1))

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_scores_and_failures_score_below_any_valid(self):
        rows = batch(self.d, ['ok'] * 7 + ['blank'] + ['ok'] * 6 + ['code_error', 'timeout'])
        r = self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=judged(rows, 85))
        totals = [x['total'] for x in r['rows']]
        self.assertEqual(totals[0], 8.5);self.assertEqual(totals[7], FAILURE);self.assertEqual(FAILURE, -1.)
        self.assertLess(FAILURE, check_judgement(dict(score=0, code_sha256='c'), 'c'))  # below even a valid 0
        self.assertEqual([x['reward_status'] for x in r['rows']][14:], ['code_error', 'timeout'])
        self.assertAlmostEqual(sum(x['advantage'] for x in r['rows'][:8]), 0.)

    def test_all_valid_identical_group_is_zero_variance_not_error(self):
        rows = batch(self.d, ['ok'] * 16)
        r = self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=judged(rows))
        self.assertTrue(all(g['zero_variance'] for g in r['groups']));self.assertEqual(r['rows'][0]['total'], 6.)

    def test_missing_or_extra_judgement_refused_not_zeroed(self):
        rows = batch(self.d, ['ok'] * 16);j = judged(rows);del j[3]
        with self.assertRaises(ValueError):
            self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=j)
        self.assertEqual(self.state.step, 0)
        rows2 = batch(self.d, ['blank'] + ['ok'] * 15);j2 = judged(batch(self.d, ['ok'] * 16))
        with self.assertRaises(ValueError):
            self.state.score(request_id='b', fingerprint='f', step=1, rows=rows2, judgements=j2)

    def test_judgement_for_other_program_or_malformed_refused(self):
        with self.assertRaises(ValueError):
            check_judgement(dict(score=50, code_sha256='other'), 'mine')
        for bad in (101, -1, 7.5, '70', None, True):
            with self.assertRaises(ValueError):
                check_judgement(dict(score=bad, code_sha256='mine'), 'mine')

    def test_legitimate_judgements_accepted(self):
        for score, total in ((0, 0.), (55, 5.5), (100, 10.)):
            self.assertEqual(check_judgement(dict(score=score, code_sha256='mine'), 'mine'), total)

    def test_judgement_from_another_judge_refused(self):
        judge = dict(model='gpt-6.1-sol', effort='medium')
        ok = dict(score=60, code_sha256='mine', judge=judge['model'], effort=judge['effort'])
        self.assertEqual(check_judgement(ok, 'mine', judge), 6.)
        for bad in (dict(ok, judge='gpt-4.1'), dict(ok, effort='low'), {k: v for k, v in ok.items() if k != 'judge'}):
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_judgement(bad, 'mine', judge)
        relay = dict(judge, relay_sha256='r' * 64)
        self.assertEqual(check_judgement(dict(ok, relay_sha256='r' * 64), 'mine', relay), 6.)
        for bad in (dict(ok, relay_sha256='s' * 64), ok):  # another relay.mjs, or a relay that does not say
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_judgement(bad, 'mine', relay)
        # Through the reward state, bound by its provenance: nothing is scored and the step does not advance.
        state = RewardState(judge='code', provenance=dict(judge=judge))
        rows = batch(self.d, ['ok'] * 16)
        good = {i: dict(j, judge=judge['model'], effort=judge['effort']) for i, j in judged(rows).items()}
        wrong = {**good, 3: dict(good[3], effort='low')}
        with self.assertRaisesRegex(ValueError, 'bound to'):
            state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=wrong)
        self.assertEqual(state.step, 0)
        self.assertEqual(state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=good)['rows'][0]['total'], good[0]['score'] / 10)

    def test_idempotent_and_ordered(self):
        rows = batch(self.d, ['ok'] * 16)
        r1 = self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=judged(rows))
        self.assertIs(self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements={}), r1)
        with self.assertRaises(ValueError):
            self.state.score(request_id='a', fingerprint='g', step=1, rows=rows, judgements={})
        with self.assertRaises(ValueError):
            self.state.score(request_id='c', fingerprint='f', step=3, rows=rows, judgements=judged(rows))

    def test_mixed_group_and_infrastructure_status_refused(self):
        rows = batch(self.d, ['ok'] * 16);rows[3]['prompt_hash'] = 'other'
        with self.assertRaises(ValueError):
            self.state.validate(1, rows)
        rows = batch(self.d, ['ok'] * 15 + ['worker_crash'])
        with self.assertRaises(ValueError):
            self.state.validate(1, rows)
        self.state.validate(1, batch(self.d, ['ok'] * 16))  # legitimate batch passes

    def test_save_restore_and_config_mismatch(self):
        rows = batch(self.d, ['ok'] * 16)
        self.state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=judged(rows))
        p = Path(self.d) / 'r.json';self.state.save(p)
        other = RewardState(judge='code', provenance=dict(x=1));other.restore(p);self.assertEqual(other.step, 1)
        with self.assertRaises(ValueError):
            RewardState(judge='code', provenance=dict(x=2)).restore(p)

    def test_relay_round_trip_and_timeout(self):
        rows = batch(self.d, ['ok', 'blank'] + ['ok'] * 14);relay = Path(self.d) / 'relay'
        k = relay_key(1, 'f' * 64)
        idx = post_requests(relay, 1, rows, k, 'code')
        self.assertEqual(idx, [0] + list(range(2, 16)));self.assertFalse((relay / 'requests' / k / '1.js').exists())
        self.assertEqual(post_requests(relay, 1, rows, k, 'code'), idx)  # idempotent repost
        res = relay / 'results' / k;res.mkdir(parents=True)
        for i in idx[:-1]:
            (res / f'{i}.json').write_text(json.dumps(dict(score=50, code_sha256=rows[i]['code_sha256'])))
        t = [0.]
        with self.assertRaises(TimeoutError):
            await_results(relay, k, idx, 10, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
        (res / f'{idx[-1]}.json').write_text(json.dumps(dict(score=50, code_sha256=rows[idx[-1]]['code_sha256'])))
        self.assertEqual(len(await_results(relay, k, idx, 10)), 15)

    def test_relay_failure_surfaces(self):
        relay = Path(self.d) / 'relay';(relay / 'results/000001-x').mkdir(parents=True)
        (relay / 'results/000001-x/FAILED.json').write_text('{"error":"unresolved billed request"}')
        with self.assertRaises(RuntimeError):
            await_results(relay, '000001-x', [0], 10)

    def test_relay_request_carries_user_text_not_chat(self):
        rows = batch(self.d, ['ok'] * 16)
        for r in rows:
            r['prompt'] = chat(r['prompt'])  # as the trainer passes it
        relay = Path(self.d) / 'relay';post_requests(relay, 1, rows, 'k', 'code')
        self.assertEqual(json.loads((relay / 'requests/k/0.json').read_text())['prompt'], 'a red cube')
        self.assertEqual(json.loads((relay / 'requests/k/15.json').read_text())['prompt'], 'two cats')

    def test_unusable_judge_prompt_refused_before_staging(self):
        two_users = chat('a') + [dict(role='user', content='b')]
        for bad in (chat(''), chat('  '), chat(None), chat([dict(type='text', text='a')]), two_users, chat('a')[:1], None, ''):
            with self.assertRaises(ValueError):
                judge_prompt(bad)
        rows = batch(self.d, ['ok'] * 16);rows[5]['prompt'] = two_users;relay = Path(self.d) / 'relay'
        with self.assertRaises(ValueError):
            post_requests(relay, 1, rows, 'k', 'code')
        self.assertFalse((relay / 'requests/k').exists())
        self.assertEqual(judge_prompt('two cats'), 'two cats')

    def test_changed_repost_refused(self):
        rows = batch(self.d, ['ok'] * 16);relay = Path(self.d) / 'relay';post_requests(relay, 1, rows, 'k', 'code')
        rows[0]['status'] = 'blank'
        with self.assertRaises(ValueError):
            post_requests(relay, 1, rows, 'k', 'code')
        self.assertEqual(len(post_requests(relay, 1, rows, 'k2', 'code')), 15)  # regenerated batch after resume: own folder


class SwitchTests(unittest.TestCase):
    def test_a_checkpoint_from_one_judge_does_not_restore_into_another(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'r.json';RewardState(judge='imagecode', provenance=dict(x=1)).save(p)
            with self.assertRaises(ValueError):
                RewardState(judge='code', provenance=dict(x=1)).restore(p)
            RewardState(judge='imagecode', provenance=dict(x=1)).restore(p)  # same judge restores

    def test_unknown_judge_refused(self):
        for judge in ('gpt', 'prism'):   # prism: a reward this code no longer has
            with self.assertRaises(KeyError):
                RewardState(judge=judge, provenance={})

    def test_code_score_spread_reaches_the_trainer_metrics(self):
        from grpo.t2i.trainer import spread_metrics
        with tempfile.TemporaryDirectory() as d:
            rows = batch(d, ['ok'] * 15 + ['code_error'])
            result = RewardState(judge='code', provenance={}).score(request_id='a', fingerprint='f', step=1, rows=rows,
                                                                    judgements={i: dict(j, score=10 * (i % 8)) for i, j in judged(rows).items()})
        m = spread_metrics(result, ('score',))
        self.assertIn('reward/score_within_group_std_mean', m);self.assertNotIn('reward/alignment_within_group_std_mean', m)

    def test_server_tells_the_trainer_which_fields_its_judge_scores(self):
        import threading, urllib.request
        from grpo.t2i.reward_server import build_server
        for judge, fields in (('combined', ['code_score', 'image_score']), ('code', ['score'])):
            with tempfile.TemporaryDirectory() as d:
                srv = build_server(RewardState(judge=judge, provenance={}), Path(d), 1., port=0)
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                with urllib.request.urlopen(f'http://127.0.0.1:{srv.server_address[1]}', timeout=10) as r:
                    self.assertEqual(json.load(r)['fields'], fields)
                srv.shutdown()

    def test_server_round_trip_with_the_code_judge(self):
        import threading
        from grpo.t2i.reward_server import build_server
        from grpo.t2i.tests.test_reward_server import call
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'out';srv = build_server(RewardState(judge='code', provenance=dict(policy='p')), out, 10., port=0)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            rows = batch(d, ['ok'] * 15 + ['code_error'])

            def relay():
                for _ in range(200):
                    found = sorted((out / 'relay/requests').glob('000001-*/READY.json'))
                    if found:
                        break
                    import time;time.sleep(.05)
                req = found[0].parent;self.assertTrue((req / '0.js').exists());self.assertFalse((req / '0.png').exists())
                res = out / 'relay/results' / req.name;res.mkdir(parents=True)
                for i in json.loads(found[0].read_text())['indices']:
                    (res / f'{i}.json').write_text(json.dumps(dict(score=60, code_sha256=rows[i]['code_sha256'])))
            threading.Thread(target=relay).start()
            r = call(srv.server_address[1], '/score', dict(request_id='run:1', step=1, rows=rows))
            self.assertEqual(r['rows'][0]['total'], 6.);self.assertEqual(r['rows'][15]['total'], -1.);self.assertEqual(r['timing']['judged_programs'], 15)
            srv.shutdown()


class ImageCodeTests(unittest.TestCase):
    """The judge shown the rendered image as well (judge='imagecode'), and the stripping setting."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, statuses):
        rows = batch(self.d, statuses)
        for i, r in enumerate(rows):
            img = Path(self.d) / f'{i}.png'; img.write_bytes(b'png-%d' % i)
            r.update(image=str(img), image_sha256=file_hash(img))
        return rows

    def test_staging_copies_program_and_image(self):
        rows = self.rows(['ok'] * 15 + ['code_error']);relay = Path(self.d) / 'relay'
        idx = post_requests(relay, 1, rows, 'k', 'imagecode')
        self.assertEqual(idx, list(range(15)))
        req = json.loads((relay / 'requests/k/3.json').read_text())
        self.assertEqual((req['code'], req['image'], req['image_sha256']), ('3.js', '3.png', rows[3]['image_sha256']))
        self.assertEqual((relay / 'requests/k/3.png').read_bytes(), b'png-3');self.assertTrue((relay / 'requests/k/3.js').exists())
        self.assertFalse((relay / 'requests/k/15.png').exists())   # a failed render is never sent

    def test_code_judge_staging_still_sends_no_image(self):
        rows = self.rows(['ok'] * 16);relay = Path(self.d) / 'relay';post_requests(relay, 1, rows, 'k', 'code')
        self.assertFalse((relay / 'requests/k/0.png').exists())
        self.assertNotIn('image_sha256', json.loads((relay / 'requests/k/0.json').read_text()))

    def test_score_needs_the_judged_image_to_be_this_image(self):
        rows = self.rows(['ok'] * 16)
        good = {i: dict(score=70, code_sha256=r['code_sha256'], image_sha256=r['image_sha256']) for i, r in enumerate(rows)}
        state = RewardState(judge='imagecode', provenance={})
        self.assertEqual(state.score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=good)['rows'][0]['total'], 7.)
        bad = {**good, 4: dict(good[4], image_sha256='other')}
        with self.assertRaisesRegex(ValueError, 'different image'):
            RewardState(judge='imagecode', provenance={}).score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=bad)

    def test_bound_to_input_and_stripping(self):
        judge = dict(model='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='imagecode', strip_comments=True)
        ok = dict(score=60, code_sha256='c', judge='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='imagecode', strip_comments=True)
        self.assertEqual(check_judgement(ok, 'c', judge), 6.)
        for bad in (dict(ok, input='code'), dict(ok, strip_comments=False), {k: v for k, v in ok.items() if k != 'strip_comments'}):
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_judgement(bad, 'c', judge)

    def test_provenance_records_input_and_stripping(self):
        from grpo.t2i.reward_server import provenance
        model = Path(self.d) / 'model';model.mkdir()
        (model / 'config.json').write_text('{}');(model / 'SHA256SUMS').write_text('x')
        for judge, strip in (('code', False), ('imagecode', True)):
            j = provenance(model, 8192, judge, strip)['judge']
            self.assertEqual((j['model'], j['input'], j['strip_comments']), ('gpt-6.1-sol', judge, strip))
            self.assertEqual(len(j['relay_sha256']), 64)

    def test_judge_model_and_effort_follow_the_relays_env_names(self):
        import subprocess, sys
        probe = 'from grpo.t2i.reward_server import CODE_JUDGE; print(CODE_JUDGE)'
        env = {k: v for k, v in __import__('os').environ.items() if not k.startswith('GRPO_JUDGE_')}
        out = lambda **e: subprocess.run([sys.executable, '-c', probe], env={**env, **e}, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out(), str(dict(model='gpt-6.1-sol', effort='medium')))   # unset: the paper's judge
        self.assertEqual(out(GRPO_JUDGE_MODEL='gpt-6.1-sol', GRPO_JUDGE_EFFORT='medium'), out())
        self.assertEqual(out(GRPO_JUDGE_MODEL='m2', GRPO_JUDGE_EFFORT='high'), str(dict(model='m2', effort='high')))

    def test_bound_to_remove_unused(self):
        judge = dict(model='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='code', strip_comments=True, remove_unused=True)
        ok = dict(score=60, code_sha256='c', judge='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='code', strip_comments=True, remove_unused=True)
        self.assertEqual(check_judgement(ok, 'c', judge), 6.)
        for bad in (dict(ok, remove_unused=False), {k: v for k, v in ok.items() if k != 'remove_unused'}):
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_judgement(bad, 'c', judge)
        # a run whose provenance predates the switch does not check it
        old = {k: v for k, v in judge.items() if k != 'remove_unused'}
        self.assertEqual(check_judgement(dict(ok, remove_unused=False), 'c', old), 6.)

    def test_provenance_records_remove_unused_for_judges_that_read_the_program(self):
        from grpo.t2i.reward_server import provenance
        model = Path(self.d) / 'model';model.mkdir()
        (model / 'config.json').write_text('{}');(model / 'SHA256SUMS').write_text('x')
        for judge in ('code', 'imagecode'):
            for unused in (False, True):
                self.assertEqual(provenance(model, 8192, judge, True, unused)['judge']['remove_unused'], unused)
        j = provenance(model, 8192, 'combined', True, True)['judge']
        self.assertTrue(j['code']['remove_unused']);self.assertNotIn('remove_unused', j['image'])   # the image judge reads no program
        self.assertNotIn('remove_unused', provenance(model, 8192, 'image')['judge'])

    def test_server_refuses_remove_unused_without_stripping(self):
        import subprocess, sys
        r = subprocess.run([sys.executable, '-m', 'grpo.t2i.reward_server', '--model', self.d, '--judge', 'code', '--remove-unused', '--output', self.d],
                           capture_output=True, text=True, cwd=Path(__file__).resolve().parents[3])
        self.assertNotEqual(r.returncode, 0);self.assertIn('--remove-unused needs --strip-comments', r.stderr)

    def test_server_reports_score_field_for_imagecode(self):
        import threading, urllib.request
        from grpo.t2i.reward_server import build_server
        srv = build_server(RewardState(judge='imagecode', provenance={}), Path(self.d), 1., port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with urllib.request.urlopen(f'http://127.0.0.1:{srv.server_address[1]}', timeout=10) as r:
            self.assertEqual(json.load(r)['fields'], ['score'])
        srv.shutdown()


class ImageTests(unittest.TestCase):
    """The judge shown only the rendered image (judge='image'): staged, checked and scored as imagecode."""
    setUp, tearDown, rows = ImageCodeTests.setUp, ImageCodeTests.tearDown, ImageCodeTests.rows

    def test_staging_matches_imagecode(self):
        rows = self.rows(['ok'] * 15 + ['blank']);a, b = Path(self.d) / 'a', Path(self.d) / 'b'
        self.assertEqual(post_requests(a, 1, rows, 'k', 'image'), post_requests(b, 1, rows, 'k', 'imagecode'))
        for f in ('3.json', '3.png', '3.js', 'READY.json'):
            x, y = (a / 'requests/k' / f).read_bytes(), (b / 'requests/k' / f).read_bytes()
            if f == 'READY.json':
                x, y = (json.loads(v) for v in (x, y));[v.pop('posted_at') for v in (x, y)]
            self.assertEqual(x, y, f)
        self.assertFalse((a / 'requests/k/15.png').exists())   # a failed render is never sent

    def test_repost_with_same_programs_but_other_images_refused(self):
        for judge in ('image', 'imagecode'):
            rows = self.rows(['ok'] * 16);relay = Path(self.d) / f'relay-{judge}'
            post_requests(relay, 1, rows, 'k', judge)
            self.assertEqual(post_requests(relay, 1, rows, 'k', judge), list(range(16)))   # the same request is fine
            Path(rows[5]['image']).write_bytes(b'new render');rows[5]['image_sha256'] = file_hash(rows[5]['image'])
            with self.assertRaisesRegex(ValueError, 'different content'):
                post_requests(relay, 1, rows, 'k', judge)

    def test_repost_of_ready_without_image_hashes_still_accepted(self):   # READY.json written before this field existed
        rows = self.rows(['ok'] * 16);relay = Path(self.d) / 'relay';post_requests(relay, 1, rows, 'k', 'imagecode')
        ready = relay / 'requests/k/READY.json';r = json.loads(ready.read_text());r.pop('image_sha256');ready.write_text(json.dumps(r))
        self.assertEqual(post_requests(relay, 1, rows, 'k', 'imagecode'), list(range(16)))

    def test_scored_like_imagecode(self):
        rows = self.rows(['ok'] * 7 + ['blank'] + ['ok'] * 6 + ['code_error', 'timeout'])
        j = {i: dict(score=10 * (i % 11), code_sha256=r['code_sha256'], image_sha256=r['image_sha256']) for i, r in enumerate(rows) if r['status'] == 'ok'}
        out = {k: RewardState(judge=k, provenance={}).score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=j) for k in ('image', 'imagecode', 'code')}
        totals = {k: [r['total'] for r in v['rows']] for k, v in out.items()}
        self.assertEqual(totals['image'], totals['imagecode']);self.assertEqual(totals['image'], totals['code'])
        self.assertEqual(totals['image'][7], -1.);self.assertEqual(totals['image'][1], 1.)   # failures -1, score / 10
        with self.assertRaisesRegex(ValueError, 'different image'):
            RewardState(judge='image', provenance={}).score(request_id='a', fingerprint='f', step=1, rows=rows,
                                                                 judgements={**j, 2: dict(j[2], image_sha256='other')})

    def test_configs_differ_only_in_name(self):
        c = {k: JUDGES[k] for k in ('code', 'imagecode', 'image')}
        for k in ('check', 'fields', 'failure'):
            self.assertEqual(c['image'][k], c['code'][k], k);self.assertEqual(c['image'][k], c['imagecode'][k], k)
        self.assertEqual({k: v for k, v in c['image'].items() if k != 'config'}, {k: v for k, v in c['imagecode'].items() if k != 'config'})
        self.assertEqual(c['image']['config'], dict(reward=dict(valid='image-only judge score/10 in [0,10]', invalid_penalty=-1.), schema='t2i-image-1'))

    def test_bound_to_image_input(self):
        judge = dict(model='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='image', strip_comments=False)
        ok = dict(score=60, code_sha256='c', judge='gpt-6.1-sol', effort='medium', relay_sha256='r' * 64, input='image', strip_comments=False)
        self.assertEqual(check_judgement(ok, 'c', judge), 6.)
        self.assertEqual(check_judgement(dict(ok, score=0), 'c', judge), 0.);self.assertEqual(check_judgement(dict(ok, score=100), 'c', judge), 10.)
        for bad in (dict(ok, input='imagecode'), dict(ok, input='code'), dict(ok, effort='low'), dict(ok, judge='gpt-4.1-2025-04-14'),
                    dict(ok, relay_sha256='s' * 64)):   # the last: e.g. relay_code.mjs's own hash, or relay_image.mjs with another relay_code.mjs
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_judgement(bad, 'c', judge)

    def test_timing_counts_images_for_the_image_judge(self):
        from grpo.t2i.reward_server import JUDGED
        self.assertEqual(set(JUDGED), set(JUDGES))
        self.assertEqual(JUDGED['image'], 'judged_images')
        self.assertEqual(JUDGED['code'], 'judged_programs');self.assertEqual(JUDGED['imagecode'], 'judged_programs')   # unchanged

    def test_image_judge_hash_follows_relay_code(self):
        import grpo.t2i.reward_server as rs
        root = Path(self.d) / 'repo';(root / 'grpo/t2i').mkdir(parents=True)
        for f in ('relay_image.mjs', 'relay_code.mjs'):
            (root / 'grpo/t2i' / f).write_bytes((rs.ROOT / 'grpo/t2i' / f).read_bytes())
        with mock.patch.object(rs, 'ROOT', root):
            before = {k: rs.judge_hash(k) for k in ('image', 'imagecode')}
            (root / 'grpo/t2i/relay_code.mjs').write_bytes((root / 'grpo/t2i/relay_code.mjs').read_bytes() + b'// edited\n')
            after = {k: rs.judge_hash(k) for k in ('image', 'imagecode')}
        self.assertNotEqual(before['image'], after['image']);self.assertNotEqual(before['imagecode'], after['imagecode'])

    def test_provenance_and_server_refuse_strip(self):
        from grpo.t2i.reward_server import provenance
        model = Path(self.d) / 'model';model.mkdir()
        (model / 'config.json').write_text('{}');(model / 'SHA256SUMS').write_text('x')
        j = provenance(model, 8192, 'image', False)['judge']
        ic = provenance(model, 8192, 'imagecode', False)['judge']
        t2i = Path(__file__).parents[1]
        both = hashlib.sha256((t2i / 'relay_image.mjs').read_bytes() + (t2i / 'relay_code.mjs').read_bytes()).hexdigest()
        ic_settings = {k: v for k, v in ic.items() if k != 'remove_unused'}   # the image judge reads no program to clean
        self.assertEqual(j, dict(ic_settings, input='image', relay_sha256=both));self.assertNotIn('remove_unused', j)   # but for input and judge files
        self.assertEqual(ic['relay_sha256'], file_hash(t2i / 'relay_code.mjs'))   # code and imagecode runs keep their hash
        import subprocess, sys
        r = subprocess.run([sys.executable, '-m', 'grpo.t2i.reward_server', '--model', str(model), '--output', self.d, '--judge', 'image', '--strip-comments'],
                           capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0);self.assertIn('--strip-comments', r.stderr)


class CombinedTests(unittest.TestCase):
    """combined: the code and image-only judges' results, each bound as on its own, averaged on the 0-10 scale."""
    setUp, tearDown, rows = ImageCodeTests.setUp, ImageCodeTests.tearDown, ImageCodeTests.rows
    JUDGE = dict(model='gpt-6.1-sol', effort='medium')

    def part(self, r, score, k):
        return dict(score=score, code_sha256=r['code_sha256'], judge='gpt-6.1-sol', effort='medium', relay_sha256=k[0] * 64, input=k,
                    strip_comments=k == 'code', **(dict(image_sha256=r['image_sha256']) if k == 'image' else {}))

    def judgement(self, r, code, image):
        return dict(code=self.part(r, code, 'code'), image=self.part(r, image, 'image'), code_score=code, image_score=image,
                    code_sha256=r['code_sha256'], image_sha256=r['image_sha256'])

    def provenance(self):
        return dict(judge=dict(code=dict(self.JUDGE, relay_sha256='c' * 64, input='code', strip_comments=True),
                               image=dict(self.JUDGE, relay_sha256='i' * 64, input='image', strip_comments=False)))

    def score(self, rows, j):
        return RewardState(judge='combined', provenance=self.provenance()).score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=j)

    def test_mean_of_both_judges_and_failures_below_any_valid(self):
        rows = self.rows(['ok'] * 7 + ['blank'] + ['ok'] * 6 + ['code_error', 'timeout'])
        j = {i: self.judgement(r, 10 * (i % 11), 100 - 10 * (i % 11)) for i, r in enumerate(rows) if r['status'] == 'ok'}
        j[0] = self.judgement(rows[0], 0, 0);j[1] = self.judgement(rows[1], 100, 100);j[2] = self.judgement(rows[2], 40, 80)
        out = self.score(rows, j)['rows']
        self.assertEqual([out[i]['total'] for i in (0, 1, 2, 7, 14, 15)], [0., 10., 6., -1., -1., -1.])
        self.assertEqual((out[2]['code_score'], out[2]['image_score']), (40., 80.))   # both halves reach the trainer's metrics

    def test_legitimate_judgements_accepted(self):   # the checks below must not fire on what the relay writes
        rows = self.rows(['ok'] * 16)
        self.assertEqual(len(self.score(rows, {i: self.judgement(r, 55, 70) for i, r in enumerate(rows)})['rows']), 16)

    def test_missing_mismatched_or_rebound_half_refused(self):
        rows = self.rows(['ok'] * 16);r = rows[3]
        good = {i: self.judgement(x, 55, 70) for i, x in enumerate(rows)}
        bad = [(dict(good[3], image=None), 'both code and image'),
               (dict(good[3], code_score=99), 'differ'),
               (dict(good[3], image=dict(good[3]['image'], image_sha256='other')), 'different image'),
               (dict(good[3], image_sha256='other', image=dict(good[3]['image'], image_sha256='other')), 'different image'),
               (dict(good[3], code=dict(good[3]['code'], code_sha256='other')), 'different program'),
               (dict(good[3], code=dict(good[3]['code'], strip_comments=False)), 'bound to'),        # code judge without stripping
               (dict(good[3], code=dict(good[3]['image'], image_sha256=None, code_sha256=r['code_sha256'])), 'bound to'),  # image result as the code half
               (dict(good[3], image=dict(good[3]['image'], relay_sha256='c' * 64)), 'bound to')]   # other relay files
        for j, msg in bad:
            with self.assertRaisesRegex(ValueError, msg):
                self.score(rows, {**good, 3: j})

    def test_provenance_binds_each_half_to_its_own_judge(self):
        from grpo.t2i.reward_server import provenance
        model = Path(self.d) / 'model';model.mkdir()
        (model / 'config.json').write_text('{}');(model / 'SHA256SUMS').write_text('x')
        p = lambda judge, strip: provenance(model, 8192, judge, strip)['judge']
        self.assertEqual(p('combined', True), dict(code=p('code', True), image=p('image', False)))
        self.assertEqual(p('combined', False)['code'], p('code', False))

    def test_server_accepts_strip_and_reports_both_fields(self):
        from grpo.t2i.reward_server import JUDGED
        self.assertEqual(JUDGES['combined']['fields'], ('code_score', 'image_score'));self.assertEqual(JUDGED['combined'], 'judged_programs')
        self.assertTrue(JUDGES['combined']['image'])   # staged with its PNG, as imagecode
        for k in ('code', 'imagecode', 'image'):   # the single-call judges' configs do not mention combined
            self.assertNotIn('combined', json.dumps(JUDGES[k]['config']))


if __name__ == '__main__':
    unittest.main()
