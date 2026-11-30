"""The paper's DPG-Bench and WISE table cells for one policy, from its render rows, scores and flags.

DPG Score: 100 x the mean over the 1,064 scorable prompts of the DPG score, with a prompt that left no image or whose
program is flagged (bench/flag.py) at 0. WISE: consistency, realism, aesthetics (0-2) and WiScore (0-1) from
bench/wise_score.py's aggregate, with flagged programs at 0 on every sub-score and judge refusals (three unparseable
replies) dropped. Valid: % of prompts whose render status is ok (not blank, not an error) and whose program is not
flagged.
  python bench/cells.py --arm <arm> [--arms runs/bench] [--flags runs/bench/<arm>-flagged.json]
Reads <arms>/dpg/<arm>/{rows, dpg-mplug-large/answers-0of1.jsonl} and <arms>/wise/<arm>/{rows,
wise-gpt-4o-2024-08-06/judgements} (the --out directories the scoring commands in docs/RUNNING.md use).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
mean = lambda xs: sum(xs) / len(xs)


def load(path):
    with open(path) as f:
        return json.load(f)


def dpg_cells(arm_dir, answers, flag=frozenset()):
    """[score, valid] from a dpg_score.py answers file and the arm's render rows; flag holds row ids (<id>-00)."""
    with open(answers) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r['status'] != 'official_unscorable']
    assert len(recs) == 1064, len(recs)
    f = {i.rsplit('-', 1)[0] for i in flag}
    rows = [load(p) for p in glob.glob(f'{arm_dir}/rows/dpg-*-00.json')]
    assert len(rows) == 1065, len(rows)
    return [100 * mean([0 if r['id'] in f else (r['score'] or 0) for r in recs]),
            100 * mean([r['status'] == 'ok' and r['id'] not in flag for r in rows])]


def wise_cells(arm_dir, judgements, flag=frozenset()):
    """[consistency, realism, aesthetics, wiscore, valid] from wise_score.py judgements and the arm's render rows."""
    sys.path.insert(0, str(HERE))
    import wise_score as W
    recs = [load(p) for p in sorted(glob.glob(f'{judgements}/wise-*.json'))]
    assert len(recs) == 1000, len(recs)
    f = {i.rsplit('-', 1)[0] for i in flag}
    recs = [dict(r, status='no_image', consistency=0.0, realism=0.0, aesthetic_quality=0.0) if r['id'] in f else r
            for r in recs]
    a = W.aggregate(W.refusals_dropped(recs))
    rows = [load(p) for p in glob.glob(f'{arm_dir}/rows/wise-*-00.json')]
    assert len(rows) == 1000, len(rows)
    return [a['consistency'], a['realism'], a['aesthetics'], a['wiscore'],
            100 * mean([r['status'] == 'ok' and r['id'] not in flag for r in rows])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--arms', default=str(ROOT / 'runs/bench'))
    ap.add_argument('--flags', help='bench/flag.py output; default: no program flagged')
    a = ap.parse_args(argv)
    flags = load(a.flags) if a.flags else {}
    d, w = f'{a.arms}/dpg/{a.arm}', f'{a.arms}/wise/{a.arm}'
    out = {}
    if os.path.exists(f'{d}/dpg-mplug-large/answers-0of1.jsonl'):
        out['DPG Score'], out['DPG Valid'] = dpg_cells(d, f'{d}/dpg-mplug-large/answers-0of1.jsonl',
                                                       frozenset(flags.get('dpg', [])))
    if os.path.isdir(f'{w}/wise-gpt-4o-2024-08-06/judgements'):
        out.update(zip(['WISE Cons', 'WISE Real', 'WISE Aesth', 'WISE Score', 'WISE Valid'],
                       wise_cells(w, f'{w}/wise-gpt-4o-2024-08-06/judgements', frozenset(flags.get('wise', [])))))
    print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    main()
