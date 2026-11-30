"""DPG-Bench score for one arm, with the official ELLA scorer (third_party/ELLA/dpg_bench/compute_dpg_bench.py from
bench/fetch.sh, imported unmodified: prepare_dpg_data, MPLUG, compute_dpg_one_sample) and mPLUG-large.

Arm layout: <arm>/<images subdir>/<id>-00.png for ids in data/eval/dpg-manifest.json (bench/build_cases.py; rows/ is
read only for a status count). A prompt with no image is a failure and scores 0. Headline `dpg_score` = 100 * mean over
the 1,064 prompts the official code can score (partiprompts97 always raises in the official code and is skipped there;
see unscorable()). render_rate is over all 1,065.

Deviations from the paper protocol (documented in summary.json too):
  - one image per prompt, scored with the official --pic-num 1 path (crop (0,0,res,res) with res = the image's own size,
    i.e. the whole image). The paper scores a 2x2 grid of 4 seeds with --pic-num 4 and averages the 4 tiles.
  - images that are not opaque RGB square are staged as a copy: alpha flattened onto white, non-square padded on white
    at the bottom/right to a square. Opaque RGB(A) squares are passed through untouched (symlink).
  - an exception while scoring aborts the run (the official script skips the image, which silently raises the mean).

Needs venvs/dpg (envs/dpg-venv.txt) with bench/dpg_stub on PYTHONPATH (fairseq does not import on Python 3.12), one GPU
(~6 GB), and DPG_MPLUG_DIR = the local mPLUG snapshot bench/fetch.sh prints (otherwise ModelScope downloads it).
  PYTHONPATH=bench/dpg_stub venvs/dpg/bin/python bench/dpg_score.py <arm dir> --out <out dir> [--images-subdir images]
      [--empty empty.json] [--shard K/N]
  ... bench/dpg_score.py <arm dir> --out <out dir> --summarize        # merge shards, write summary.json
Without --shard it scores everything and then summarizes. Re-running resumes (ids already in answers-*.jsonl are skipped).
"""
import argparse
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def unscorable(qdict):
    """Items the official code can never score: prepare_dpg_data skips CSV row 0, so partiprompts97 loses question 1
    while its other questions still depend on it -> KeyError in compute_dpg_one_sample, which the official loop catches
    and skips. The official mean is therefore over 1,064 prompts; we drop the same item from every denominator (status
    official_unscorable) instead of scoring it 0 for every arm."""
    return {k for k, v in qdict.items()
            if any(d != 0 and d not in v['qid2question'] for ds in v['qid2dependency'].values() for d in ds)}


def done_records(out):
    recs = {}
    for f in sorted(glob.glob(str(out / 'answers-*.jsonl'))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                recs[r['id']] = r
    return recs


def stage(src, item_id, out):
    """Return (path the official code opens, note). Opaque RGB squares pass through unchanged."""
    d = out / 'staged'
    d.mkdir(exist_ok=True)
    im = Image.open(src)
    w, h = im.size
    opaque = im.mode == 'RGB' or (im.mode == 'RGBA' and im.getchannel('A').getextrema()[0] == 255)
    dst = d / f'{item_id}.png'
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if opaque and w == h:
        dst.symlink_to(src)
        return dst, None
    notes = []
    if not opaque:
        rgba = im.convert('RGBA')
        im = Image.new('RGB', rgba.size, 'white')
        im.paste(rgba, mask=rgba.getchannel('A'))
        notes.append(f'{Image.open(src).mode} with transparency flattened onto white')
    im = im.convert('RGB')
    if w != h:
        s = max(w, h)
        sq = Image.new('RGB', (s, s), 'white')
        sq.paste(im, (0, 0))
        im = sq
        notes.append(f'{w}x{h} padded to {s}x{s} on white')
    im.save(dst)
    return dst, '; '.join(notes)


def load_model(official, ckpt):
    """The official MPLUG wrapper as the official dist_eval.sh launches it (fp16 accelerate), recording each
    (question, answer) the official function asks."""
    from accelerate import Accelerator
    acc = Accelerator(mixed_precision='fp16')
    m = official.MPLUG(ckpt=ckpt, device=str(acc.device))
    m = acc.prepare(m)
    m = getattr(m, 'module', m)

    class Recorder:
        calls = []

        def vqa(self, image, question):
            a = m.vqa(image, question)
            self.calls.append([question, a])
            return a
    return Recorder()


def score(args, arm, out, prompts, official, qdict, skip, empty):
    k, n = (int(x) for x in args.shard.split('/'))
    mine = [p for i, p in enumerate(prompts) if i % n == k]
    have = done_records(out)
    todo = [p for p in mine if p['id'] not in have]
    print(f'shard {k}/{n}: {len(mine)} prompts, {len(todo)} to do', flush=True)
    if not todo:
        return
    model = None
    log = open(out / f'answers-{k}of{n}.jsonl', 'a')
    for j, p in enumerate(todo):
        rid = f"{p['id']}-00"
        src = arm / args.images_subdir / f'{rid}.png'
        rec = {'id': p['id'], 'row_id': rid, 'item_id': p['item_id']}
        if p['item_id'] in skip:
            rec.update(status='official_unscorable', score=None, has_image=src.is_file())
        elif not src.is_file():
            rec.update(status='no_image', score=0.0)
        elif rid in empty:
            rec.update(status='empty_image', score=0.0)
        else:
            if model is None:
                # DPG_MPLUG_DIR: local snapshot dir of the same model, so loading does not call modelscope.cn
                model = load_model(official, os.environ.get('DPG_MPLUG_DIR', 'damo/mplug_visual-question-answering_coco_large_en'))
            staged, note = stage(src.resolve(), p['item_id'], out)
            res = Image.open(staged).size[0]
            model.calls.clear()
            ns = argparse.Namespace(pic_num=1, res_path=str(out / f'official-{k}of{n}.txt'))
            t = time.time()
            s, qid2tuple, qid2scores_orig = official.compute_dpg_one_sample(
                args=ns, question_dict=qdict, image_path=str(staged), vqa_model=model, resolution=res)
            rec.update(status='scored', score=s, resolution=res, seconds=round(time.time() - t, 2),
                       qa=[[qid, qid2tuple[qid], q, a] for qid, (q, a) in zip(qid2tuple, model.calls)],
                       raw={str(q): v for q, v in qid2scores_orig.items()})
            if note:
                rec['staging'] = note
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if j % 25 == 0:
            print(f"{j + 1}/{len(todo)} {p['id']} {rec['status']} {rec['score']}", flush=True)


def summarize(args, arm, out, prompts):
    recs = done_records(out)
    missing = [p['id'] for p in prompts if p['id'] not in recs]
    if missing:
        sys.exit(f'{len(missing)} prompts not scored yet (e.g. {missing[:3]}); finish all shards first')
    rs = [recs[p['id']] for p in prompts]
    scored = [r for r in rs if r['status'] == 'scored']
    unsc = [r for r in rs if r['status'] == 'official_unscorable']
    rs_all, rs = rs, [r for r in rs if r['status'] != 'official_unscorable']
    l1, l2 = collections.defaultdict(list), collections.defaultdict(list)
    for r in scored:  # official category scores: raw answers, before dependency zeroing
        for qid, tup, _, _ in r['qa']:
            cat = tup.split('(')[0].strip()
            l2[cat].append(r['raw'][str(qid)])
            l1[cat.split('-')[0].strip()].append(r['raw'][str(qid)])
    mean = lambda xs: 100 * sum(xs) / len(xs) if xs else None
    rows = collections.Counter()
    for f in glob.glob(str(arm / 'rows' / 'dpg-*-00.json')):
        rows[json.loads(Path(f).read_text()).get('status')] += 1
    summary = {
        'benchmark': 'DPG-Bench', 'arm': str(arm), 'images_subdir': args.images_subdir, 'empty_file': args.empty,
        'n_prompts': len(rs), 'n_scored': len(scored),
        'official_unscorable': {r['item_id']: r['id'] for r in unsc},
        'n_no_image': sum(r['status'] == 'no_image' for r in rs), 'n_empty_image': sum(r['status'] == 'empty_image' for r in rs),
        'render_rate': 100 * (len(scored) + sum(bool(r.get('has_image')) for r in unsc)) / len(rs_all),
        'dpg_score': mean([r['score'] for r in rs]),
        'dpg_score_scored_only': mean([r['score'] for r in scored]),
        'l1_scored_only': {k: mean(v) for k, v in sorted(l1.items())},
        'l2_scored_only': {k: mean(v) for k, v in sorted(l2.items())},
        'row_status_counts': dict(rows),
        'staged_copies': {r['id']: r['staging'] for r in scored if r.get('staging')},
        'resolutions': dict(collections.Counter(r['resolution'] for r in scored)),
        'protocol': 'official compute_dpg_bench.py functions, mPLUG-large, pic-num 1 (one image per prompt, whole image); '
                    'paper uses a 2x2 grid of 4 seeds (pic-num 4). No image = 0 in dpg_score.',
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('n_prompts', 'n_scored', 'render_rate', 'dpg_score', 'dpg_score_scored_only')}))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', default=str(ROOT / 'data/eval/dpg-manifest.json'))
    ap.add_argument('--official', default=str(ROOT / 'third_party/ELLA/dpg_bench'))
    ap.add_argument('--images-subdir', default='images')
    ap.add_argument('--empty', help='json with {"rows": {row_id: {"empty": bool}}}; empty images score 0')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args(argv)

    arm, out = Path(args.arm).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(args.manifest).read_text())['prompts']
    assert len(prompts) == 1065, len(prompts)
    sys.path.insert(0, args.official)
    import compute_dpg_bench as official  # noqa: E402  (unmodified official code)

    qdict = official.prepare_dpg_data(argparse.Namespace(csv=os.path.join(args.official, 'dpg_bench.csv')))
    assert {p['item_id'] for p in prompts} == set(qdict), 'manifest item_ids != official question table'
    empty = set()
    if args.empty:
        empty = {k for k, v in json.loads(Path(args.empty).read_text())['rows'].items() if v.get('empty')}
    if not args.summarize:
        score(args, arm, out, prompts, official, qdict, unscorable(qdict), empty)
    if args.summarize or args.shard == '0/1':
        return summarize(args, arm, out, prompts)


if __name__ == '__main__':
    main()
