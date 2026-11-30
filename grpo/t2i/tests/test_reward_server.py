import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from grpo.t2i.reward import RewardState
from grpo.t2i.reward_server import build_server
from grpo.t2i.tests.test_reward_code import batch


def call(port, endpoint, payload=None):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{endpoint}', data=None if payload is None else json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return dict(http_error=e.code, **json.loads(e.read()))


class ServerTests(unittest.TestCase):
    def start(self, out, timeout_s=10.):
        state = RewardState(judge='code', provenance=dict(policy='p'))
        srv = build_server(state, out, timeout_s, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, srv.server_address[1]

    def fake_relay(self, out, step, rows, score=60):
        for _ in range(200):
            found = sorted((Path(out) / 'relay/requests').glob(f'{step:06d}-*/READY.json'))
            if found:
                break
            time.sleep(.05)
        ready = found[0];res = Path(out) / 'relay/results' / ready.parent.name
        res.mkdir(parents=True, exist_ok=True)
        for i in json.loads(ready.read_text())['indices']:
            (res / f'{i}.json').write_text(json.dumps(dict(score=score, code_sha256=rows[i]['code_sha256'])))

    def test_score_checkpoint_restore_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'out';srv, port = self.start(out)
            rows = batch(d, ['ok'] * 15 + ['code_error'])
            threading.Thread(target=self.fake_relay, args=(out, 1, rows)).start()
            r = call(port, '/score', dict(request_id='run:1', step=1, rows=rows))
            self.assertEqual(r['rows'][0]['total'], 6.);self.assertEqual(r['rows'][15]['total'], -1.)
            self.assertEqual(r['timing']['judged_programs'], 15)
            self.assertEqual(call(port, '/score', dict(request_id='run:1', step=1, rows=rows))['rows'], r['rows'])  # retry is cached
            ck = out / 'checkpoint-1';ck.mkdir()
            for name in ('adapter_model.safetensors', 'adapter_config.json', 'run-config.json', 'optimizer.pt', 'rng_state_0.pth'):
                (ck / name).write_text(name)
            (ck / 'trainer_state.json').write_text(json.dumps(dict(global_step=1)))
            self.assertEqual(call(port, '/checkpoint', dict(step=1))['step'], 1)
            srv.shutdown()
            srv2, port2 = self.start(out)
            self.assertEqual(call(port2, '/restore', dict(step=1)), dict(step=1))
            self.assertEqual(call(port2, '/')['step'], 1)
            (ck / 'adapter_model.safetensors').write_text('tampered')
            self.assertEqual(call(port2, '/restore', dict(step=1))['http_error'], 500)
            srv2.shutdown()

    def test_relay_timeout_is_an_error_not_a_reward(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'out';srv, port = self.start(out, timeout_s=.3)
            r = call(port, '/score', dict(request_id='run:1', step=1, rows=batch(d, ['ok'] * 16)))
            self.assertEqual(r['http_error'], 500);self.assertIn('TimeoutError', r['error'])
            self.assertEqual(call(port, '/')['step'], 0)
            srv.shutdown()

    def test_all_failed_renders_need_no_judge(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'out';srv, port = self.start(out, timeout_s=.3)
            r = call(port, '/score', dict(request_id='run:1', step=1, rows=batch(d, ['blank'] * 16)))
            self.assertEqual({x['total'] for x in r['rows']}, {-1.});self.assertTrue(all(g['zero_variance'] for g in r['groups']))
            srv.shutdown()


if __name__ == '__main__':
    unittest.main()
