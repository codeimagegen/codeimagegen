import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from grpo.t2i import rendering


def png(path, array):
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)
    return str(path)


class GateTests(unittest.TestCase):
    def report(self, d, images):
        return dict(rows=[dict(index=i, status='ok', image=png(Path(d) / f'{i}.png', a)) for i, a in enumerate(images)] +
                         [dict(index=len(images), status='code_error', image=str(Path(d) / 'missing.png'))])

    def run_gate(self, images):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(rendering, 'render_batch', return_value=self.report(d, images)) as r:
                out = rendering.render_batch_t2i(['code'] * (len(images) + 1), d, concurrency=2)
            self.assertEqual(r.call_args.kwargs['blank_std'], 0.)  # the flat-std gate is disabled
            return [row['status'] for row in out['rows']]

    def test_uniform_coloured_canvas_is_blank(self):
        red = np.zeros((64, 64, 3));red[..., 0] = 200
        self.assertEqual(self.run_gate([red])[0], 'blank')

    def test_low_contrast_real_image_is_not_blank(self):
        # A pale snow scene with a faint white cat: flat std well under the old gate's 16, yet a real image.
        snow = np.full((64, 64, 3), 240.);snow[20:44, 20:44] = 252;snow += np.random.default_rng(0).normal(0, 1.5, snow.shape)
        self.assertLess(snow.std(), 16)
        self.assertEqual(self.run_gate([np.clip(snow, 0, 255)])[0], 'ok')

    def test_failures_pass_through_unchanged(self):
        self.assertEqual(self.run_gate([np.zeros((8, 8, 3))]), ['blank', 'code_error'])


class TechniqueTests(unittest.TestCase):
    def test_programs_classified_by_how_they_draw(self):
        cases = {
            "const x = c.getContext('2d'); x.fillRect(0, 0, 9, 9);": 'canvas',
            'const gl = canvas.getContext("webgl2");': 'canvas',
            "const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');": 'svg',
            "const NS = 'http://www.w3.org/2000/svg'; stage.innerHTML = `<svg viewBox='0 0 9 9'></svg>`;": 'svg',
            "stage.innerHTML = '<svg></svg>'; c.getContext('2d');": 'canvas+svg',
            "stage.style.background = 'linear-gradient(red, blue)'; stage.appendChild(div);": 'dom',
            "// getContext is not called here": 'dom',
        }
        for program, expected in cases.items():
            self.assertEqual(rendering.technique(program), expected, program)

    def test_metrics_per_technique(self):
        from grpo.t2i.trainer import technique_metrics
        rows = ([dict(technique='canvas', reward_status='ok', total=6.)] * 2 + [dict(technique='canvas', reward_status='code_error', total=-1.)]
                + [dict(technique='svg', reward_status='ok', total=4.)] * 5)
        m = technique_metrics(rows)
        self.assertEqual((m['technique/canvas_share'], m['technique/svg_share'], m['technique/dom_share']), (3 / 8, 5 / 8, 0.))
        self.assertAlmostEqual(m['technique/canvas_failure_rate'], 1 / 3); self.assertAlmostEqual(m['technique/canvas_reward_mean'], 11 / 3)
        self.assertEqual((m['technique/svg_failure_rate'], m['technique/svg_reward_mean']), (0., 4.))
        self.assertNotIn('technique/dom_failure_rate', m)  # nothing to average: not logged, never a fake 0


class SpreadTests(unittest.TestCase):
    def test_component_spread_and_advantage_from_the_reward_service_result(self):
        # The reward state's own output: two groups, one with a failure, one with a single valid program.
        from grpo.t2i.reward import RewardState
        from grpo.t2i.trainer import spread_metrics
        rows = []
        for i in range(16):
            status = 'code_error' if i == 3 or i >= 9 else 'ok'
            rows.append(dict(id=f'r:1:{i}', group_id=f'r:1:g{i // 8}', prompt_hash=str(i // 8), prism_category='composition',
                             status=status, code=f'{i}.js', code_sha256=str(i)))
        scores = {0: 20, 1: 40, 2: 60, 4: 80, 5: 20, 6: 40, 7: 60, 8: 90}
        judgements = {i: dict(score=v, code_sha256=str(i)) for i, v in scores.items()}
        result = RewardState(judge='code', provenance={}).score(request_id='a', fingerprint='f', step=1, rows=rows, judgements=judgements)
        m = spread_metrics(result, ('score',))
        group0 = np.array([20., 40., 60., 80., 20., 40., 60.])
        self.assertAlmostEqual(m['reward/score_within_group_std_mean'], group0.std())  # group 1 has one valid program: left out
        self.assertAlmostEqual(m['reward/abs_advantage_mean'], np.mean([abs(r['advantage']) for r in result['rows']]))
        self.assertGreater(m['reward/abs_advantage_mean'], 0.)


if __name__ == '__main__':
    unittest.main()
