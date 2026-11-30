"""Tests for bench/dpg_score.py and bench/dpg_stub. No GPU, model or network: the official ELLA module is replaced by a
small stand-in with the same three functions, and accelerate by a stub.

  python -m unittest bench/dpg_score_test.py
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dpg_score as D  # noqa: E402

# The stand-in official module: item i has two questions; question 2 depends on question 1. partiprompts97 depends on a
# question that prepare_dpg_data dropped, as in the real table. The fake VQA says "yes" unless the image is pure black.
FAKE_OFFICIAL = '''
def prepare_dpg_data(args):
    q = {}
    for i in range(1065):
        item = "partiprompts97" if i == 0 else f"item{i}"
        q[item] = {"qid2tuple": {1: "entity - whole (x)", 2: "attribute - color (x, red)"},
                   "qid2dependency": {1: [0], 2: [1]} if i else {2: [1]},
                   "qid2question": {1: "is there x?", 2: "is x red?"} if i else {2: "is x red?"}}
    return q


class MPLUG:
    def __init__(self, ckpt, device):
        self.ckpt = ckpt

    def vqa(self, image, question):
        return "no" if image.convert("L").getextrema() == (0, 0) else "yes"


def compute_dpg_one_sample(args, question_dict, image_path, vqa_model, resolution):
    from PIL import Image
    assert args.pic_num == 1
    v = question_dict[image_path.rsplit("/", 1)[1][:-4]]
    image = Image.open(image_path).crop((0, 0, resolution, resolution))
    raw = {qid: float(vqa_model.vqa(image, q) == "yes") for qid, q in v["qid2question"].items()}
    scores = {qid: (s if all(d == 0 or raw[d] for d in v["qid2dependency"][qid]) else 0.0) for qid, s in raw.items()}
    return sum(scores.values()) / len(scores), v["qid2tuple"], raw
'''


class FakeAccelerator:
    def __init__(self, mixed_precision):
        self.device = 'cpu'

    def prepare(self, m):
        return m


class DpgScoring(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        official = self.tmp / 'official'
        official.mkdir()
        (official / 'compute_dpg_bench.py').write_text(FAKE_OFFICIAL)
        (official / 'dpg_bench.csv').write_text('item_id,text\n')
        sys.modules.pop('compute_dpg_bench', None)
        sys.modules['accelerate'] = types.SimpleNamespace(Accelerator=FakeAccelerator)
        self.official = official
        prompts = [{'id': f'dpg-{i:04d}', 'item_id': 'partiprompts97' if i == 0 else f'item{i}', 'prompt': 'p'}
                   for i in range(1065)]
        self.manifest = self.tmp / 'dpg-manifest.json'
        self.manifest.write_text(json.dumps({'prompts': prompts}))
        self.arm, self.out = self.tmp / 'arm', self.tmp / 'out'
        (self.arm / 'images').mkdir(parents=True)

    def tearDown(self):
        sys.modules.pop('accelerate', None)
        sys.modules.pop('compute_dpg_bench', None)

    def image(self, i, mode='RGB', size=(512, 512), color=(200, 30, 30)):
        Image.new(mode, size, color).save(self.arm / 'images' / f'dpg-{i:04d}-00.png')

    def run_main(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return D.main([str(self.arm), '--out', str(self.out), '--manifest', str(self.manifest),
                           '--official', str(self.official), *extra])

    def answers(self):
        return {r['id']: r for r in map(json.loads, (self.out / 'answers-0of1.jsonl').read_text().splitlines())}

    def test_no_images_score_zero_over_1064_prompts(self):
        s = self.run_main()
        self.assertEqual((s['n_prompts'], s['n_scored'], s['n_no_image']), (1064, 0, 1064))
        self.assertEqual(s['dpg_score'], 0.0)
        self.assertEqual(s['official_unscorable'], {'partiprompts97': 'dpg-0000'})

    def test_good_image_scores_and_missing_images_count_zero(self):
        self.image(1)
        self.image(2, color=(0, 0, 0))  # the fake VQA answers "no" on black: question 2 is zeroed by its dependency
        s = self.run_main()
        a = self.answers()
        self.assertEqual((a['dpg-0001']['status'], a['dpg-0001']['score'], a['dpg-0001']['resolution']), ('scored', 1.0, 512))
        self.assertEqual(a['dpg-0002']['score'], 0.0)
        self.assertAlmostEqual(s['dpg_score'], 100 * 1.0 / 1064)
        self.assertAlmostEqual(s['dpg_score_scored_only'], 50.0)
        self.assertEqual(s['n_scored'], 2)

    def test_opaque_square_passes_through_and_others_are_staged(self):
        # non-firing: an opaque RGB square is the file itself (a symlink), with no staging note
        self.image(1)
        self.image(2, mode='RGBA', color=(200, 30, 30, 255))
        # firing: transparency is flattened onto white, a non-square image padded to a square
        self.image(3, mode='RGBA', color=(200, 30, 30, 0))
        self.image(4, size=(512, 300))
        self.run_main()
        a = self.answers()
        for i in (1, 2):
            self.assertNotIn('staging', a[f'dpg-000{i}'])
            self.assertTrue((self.out / 'staged' / f'item{i}.png').is_symlink())
        self.assertIn('transparency flattened onto white', a['dpg-0003']['staging'])
        self.assertEqual(Image.open(self.out / 'staged' / 'item3.png').getpixel((5, 5)), (255, 255, 255))
        self.assertEqual(a['dpg-0004']['staging'], '512x300 padded to 512x512 on white')
        self.assertEqual(a['dpg-0004']['resolution'], 512)

    def test_empty_list_scores_zero_without_asking_the_model(self):
        self.image(1)
        empty = self.tmp / 'empty.json'
        empty.write_text(json.dumps({'rows': {'dpg-0001-00': {'empty': True}, 'dpg-0002-00': {'empty': False}}}))
        self.run_main('--empty', str(empty))
        self.assertEqual(self.answers()['dpg-0001']['status'], 'empty_image')

    def test_rerun_resumes_and_summarize_refuses_missing_shards(self):
        self.image(1)
        self.run_main()
        before = (self.out / 'answers-0of1.jsonl').read_text()
        self.run_main()
        self.assertEqual((self.out / 'answers-0of1.jsonl').read_text(), before)  # nothing scored twice
        out2 = self.tmp / 'out2'
        with contextlib.redirect_stdout(io.StringIO()):
            D.main([str(self.arm), '--out', str(out2), '--manifest', str(self.manifest), '--official', str(self.official),
                    '--shard', '0/2'])
        with self.assertRaises(SystemExit):
            self.run_main_out(out2, '--summarize')

    def run_main_out(self, out, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return D.main([str(self.arm), '--out', str(out), '--manifest', str(self.manifest),
                           '--official', str(self.official), *extra])

    def test_unscorable_finds_only_items_with_a_dropped_dependency(self):
        q = {'ok': {'qid2dependency': {1: [0], 2: [1]}, 'qid2question': {1: 'a', 2: 'b'}},
             'broken': {'qid2dependency': {2: [1]}, 'qid2question': {2: 'b'}}}
        self.assertEqual(D.unscorable(q), {'broken'})


class DpgStub(unittest.TestCase):
    def setUp(self):
        self.saved = dict(sys.modules)
        sys.modules.setdefault('transformers', types.SimpleNamespace(PreTrainedModel=type('P', (), {})))
        spec = importlib.util.spec_from_file_location('dpg_stub_site', HERE / 'dpg_stub' / 'sitecustomize.py')
        self.mod = importlib.util.module_from_spec(spec)
        before = list(sys.meta_path)
        spec.loader.exec_module(self.mod)
        self.finder = next(f for f in sys.meta_path if f not in before)

    def tearDown(self):
        sys.meta_path.remove(self.finder)
        for k in set(sys.modules) - set(self.saved):
            del sys.modules[k]

    def test_stubbed_modules_import_and_raise_only_when_called(self):
        TransformerModel = importlib.import_module('fairseq.models.transformer').TransformerModel  # stubbed at any depth
        self.assertFalse(isinstance(object(), TransformerModel))
        with self.assertRaises(RuntimeError):
            TransformerModel()
        for name in ('modelscope.preprocessors.ofa', 'modelscope.models.multi_modal.ofa.tokenizer',
                     'modelscope.models.multi_modal.ofa_for_all_tasks'):
            self.assertIsNotNone(self.finder.find_spec(name, None), name)

    def test_other_modules_are_not_intercepted(self):
        for name in ('json', 'modelscope', 'modelscope.pipelines', 'fairseqx', 'modelscope.preprocessors.multi_modal'):
            self.assertIsNone(self.finder.find_spec(name, None), name)


if __name__ == '__main__':
    unittest.main()
