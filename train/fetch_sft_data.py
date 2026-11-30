"""Fetch the T2I SFT set from the HF dataset repo (--repo, or T2I_SFT_REPO) at a pinned revision and check every file
against the sha256 recorded here and in its manifest. Needs an HF token with access to that repo.
The paper's SFT set is `geneval-flux`: 35,000 teacher programs, half for GenEval2-style prompts and half for
FLUX-Reason-6M captions (data/sft-manifests/geneval-flux has its manifest).
  venvs/eval/bin/python train/fetch_sft_data.py geneval-flux --repo <hf-org>/<sft-dataset> --out data/sft/geneval-flux
  venvs/eval/bin/python train/fetch_sft_data.py geneval-flux --out data/sft/geneval-flux --staged   # only check it
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

# The dataset repo's commit. Re-pin it after uploading the set to a new repo; the sha256 checks hold either way.
REVISION = '83d8d6ea4b33fd8131318ec89445b925665fa801'  # CodeImageGen/Pictor-SFT-35k
TRAIN_SHA256 = {  # train.jsonl of each set; the other files are checked through its manifest
    'geneval-flux': '716c1c2143919c954794b133503bd2c61b776ee8b3a9ad4ad8839e2552337be6',  # 50/50, no COCO: the paper's set
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify(d, name):
    """Raise unless d holds the corpus `name` exactly as frozen."""
    d = Path(d)
    m = json.loads((d / 'manifest.json').read_text())
    if m['outputs']['train.jsonl'] != TRAIN_SHA256[name]:
        raise ValueError(f'{name}: manifest is not the pinned corpus')
    for f, h in m['outputs'].items():
        if sha(d / f) != h:
            raise ValueError(f'{name}/{f}: sha256 mismatch')
    if sha(d / 'validation.jsonl') != json.loads((d / 'validation-manifest.json').read_text())['sha256']:
        raise ValueError(f'{name}: validation sha256 mismatch')
    return m


def _check(tmp):
    """verify() accepts a correct folder and rejects a changed file (fires and does not fire)."""
    d = Path(tmp) / 'c'; d.mkdir()
    files = {'train.jsonl': b'a\n', 'register.jsonl': b'b\n', 'validation.jsonl': b'c\n'}
    for f, b in files.items():
        (d / f).write_bytes(b)
    out = {f: hashlib.sha256(b).hexdigest() for f, b in files.items()}
    (d / 'manifest.json').write_text(json.dumps({'outputs': out}))
    (d / 'validation-manifest.json').write_text(json.dumps({'sha256': out['validation.jsonl']}))
    TRAIN_SHA256['_test'] = out['train.jsonl']
    try:
        verify(d, '_test')
        (d / 'register.jsonl').write_bytes(b'changed\n')
        try:
            verify(d, '_test')
        except ValueError:
            return
        raise AssertionError('a changed file passed verification')
    finally:
        del TRAIN_SHA256['_test']


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        _check(t)
    ap = argparse.ArgumentParser()
    ap.add_argument('name', choices=sorted(TRAIN_SHA256))
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--repo', default=os.environ.get('T2I_SFT_REPO'), help='HF dataset repo id (default: $T2I_SFT_REPO)')
    ap.add_argument('--staged', action='store_true', help='--out already holds the set (copied in): check it, download nothing')
    a = ap.parse_args()
    if a.staged:
        m = verify(a.out, a.name)
        print(f"{a.name}: {m['count']} examples, teachers {m['teacher_counts']}, verified in {a.out}")
        raise SystemExit
    if not a.repo:
        ap.error('set --repo or T2I_SFT_REPO')
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(a.repo, repo_type='dataset', revision=REVISION, allow_patterns=[a.name + '/*'])) / a.name
    m = verify(src, a.name)
    a.out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        shutil.copyfile(f, a.out / f.name)
    print(f"{a.name}: {m['count']} examples, teachers {m['teacher_counts']}, verified -> {a.out}")
