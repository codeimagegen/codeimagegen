"""WISE score for one arm, original paper protocol (third_party/WISE/WISE_legacy @ 09b5539 from bench/fetch.sh, imported
unmodified).

From the official code: the judge messages (gpt_eval.build_evaluation_messages: system + user text with PROMPT/EXPLANATION
+ the image as a base64 PNG data URL), the score parser (gpt_eval.extract_scores), up to 3 judge calls when the parse is
incomplete (MAX_EXTRACT_RETRIES), the request (model gpt-4o-2024-05-13, temperature 0.0, max_tokens 2000), the per-image
WiScore (Calculate.calculate_wiscore = (0.7 consistency + 0.2 realism + 0.1 aesthetic_quality) / 2, sub-scores 0-2, so
WiScore is 0-1), the prompt_id -> category mapping and per-category means (Calculate.process_jsonl_file_segment) and the
overall weights (Calculate.main: 0.4 cultural + 0.167 time + 0.133 space + 0.1 biology + 0.1 physics + 0.1 chemistry).
The official script needs `openai<1` (openai.ChatCompletion); the same request is sent here with urllib, so the module
is imported with a stub `openai` and the network call is ours.

Deviations (also in summary.json):
  - the official judge gpt-4o-2024-05-13 is shut down (HTTP 404 model_not_found). --judge picks a pinned
    gpt-4o snapshot instead (gpt-4o-2024-08-06 is what the `gpt-4o` alias serves); scores are not comparable to the
    paper's leaderboard numbers, only across our arms judged by the same snapshot. Mixed judges in one --out are refused.
  - a prompt with no image (or an empty image with --empty) scores 0 on every sub-score; the official gpt_eval.py skips a
    missing image and Calculate.py then refuses to report an overall score. The scored-only means are reported too.
  - an image whose 3 judge replies all fail to parse (status extract_fail, counted) scores 0 in `all_prompts`; the official
    script drops it. `all_prompts_refusals_dropped` (the paper's number) drops it as the official script does, while a prompt
    with no image / an empty image still scores 0 there.
  - HTTP 429/5xx/network errors are retried with backoff and logged; they do not use up one of the 3 parse attempts.

Arm layout: <arm>/<images subdir>/wise-NNNN-00.png for ids in data/eval/wise-manifest.json (bench/build_cases.py; rows/
only for a status count).
Every request/response is kept in <out>/api-evidence/ (image replaced by its sha256 + path). A request without a response
or error record may have been billed: the run stops instead of re-sending. Re-running resumes (<out>/judgements/<id>.json).

  python bench/wise_score.py <arm dir> --out <out dir> [--images-subdir images]
      --judge gpt-4o-2024-08-06 [--empty empty.json] [--workers 8] [--ids wise-0001,wise-0023] [--dry-run] [--summarize]
Reads OPENAI_API_KEY from the environment or ./.env. Without --ids it scores everything and then writes summary.json.
"""
import argparse
import base64
import collections
import hashlib
import json
import os
import sys
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OFFICIAL = ROOT / 'third_party/WISE/WISE_legacy'
OFFICIAL_JUDGE = 'gpt-4o-2024-05-13'  # README + gpt_eval usage; shut down by OpenAI (404 model_not_found)
# USD per 1M tokens (input, output). 2024-05-13: its old list price; gpt-4o / 2024-08-06: developers.openai.com pricing.
PRICES = {'gpt-4o-2024-05-13': (5.00, 15.00), 'gpt-4o-2024-08-06': (2.50, 10.00), 'gpt-4o-2024-11-20': (2.50, 10.00)}
DEFAULT_JUDGE = 'gpt-4o-2024-08-06'  # what docs/RUNNING.md and our numbers use
JUDGE = DEFAULT_JUDGE  # set from --judge in main()
CATS = ['CULTURE', 'TIME', 'SPACE', 'BIOLOGY', 'PHYSICS', 'CHEMISTRY']
WEIGHTS = {'CULTURE': 0.4, 'TIME': 0.167, 'SPACE': 0.133, 'BIOLOGY': 0.1, 'PHYSICS': 0.1, 'CHEMISTRY': 0.1}  # Calculate.main
NAMES = {'CULTURE': 'cultural', 'TIME': 'time', 'SPACE': 'space', 'BIOLOGY': 'biology', 'PHYSICS': 'physics',
         'CHEMISTRY': 'chemistry'}

sys.path.insert(0, str(OFFICIAL))
sys.modules.setdefault('openai', types.ModuleType('openai'))  # gpt_eval imports openai (0.x) at top level; unused here
import gpt_eval as official  # noqa: E402  (unmodified official code)
import Calculate as official_calc  # noqa: E402

sha256 = lambda b: hashlib.sha256(b).hexdigest()


def atomic(p, obj):
    p = Path(p)
    tmp = p.with_name(p.name + '.part')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')
    tmp.rename(p)


def api_key():
    if os.environ.get('OPENAI_API_KEY'):
        return os.environ['OPENAI_API_KEY']
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith('OPENAI_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"\'')
    sys.exit('OPENAI_API_KEY not set')


def post(body, key):
    req = urllib.request.Request('https://api.openai.com/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def call_logged(stem, body, record, key):
    """One judge call with transient retries; every attempt leaves a request + (response | error) record."""
    for net in range(1, 21):
        s = f'{stem}.try-{net}'
        atomic(s + '.request.json', {**record, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        try:
            res = post(body, key)
            atomic(s + '.response.json', res)
            return res
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors='replace')
            atomic(s + '.error.json', {'status': e.code, 'body': msg, 'at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f'{stem}: HTTP {e.code} {msg[:300]}')
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            atomic(s + '.error.json', {'status': None, 'body': repr(e), 'at': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        time.sleep(min(300, 5 * 2 ** (net - 1)))
    raise RuntimeError(f'{stem}: 20 transient failures')


def judge_one(p, img_path, out, key):
    """Official evaluate_image loop (3 parse attempts), with evidence. Returns the judgement record."""
    img = img_path.read_bytes()
    img_sha = sha256(img)
    wise_item = {'Prompt': p['prompt'], 'Explanation': p['explanation']}
    msgs = official.build_evaluation_messages(wise_item, base64.b64encode(img).decode())
    body = {'model': JUDGE, 'messages': msgs, 'temperature': 0.0, 'max_tokens': 2000}
    logged = {**body, 'messages': [{**m, 'content': [c if c['type'] != 'image_url' else
                                                      {'type': 'image_url', 'image_sha256': img_sha, 'filepath': str(img_path)}
                                                      for c in m['content']]} for m in msgs]}
    attempts, usage = [], collections.Counter()
    for attempt in range(1, official.MAX_EXTRACT_RETRIES + 1):
        res = call_logged(str(out / 'api-evidence' / f"{p['id']}.attempt-{attempt}"), body, logged, key)
        txt = res['choices'][0]['message'].get('content') or ''
        for k in ('prompt_tokens', 'completion_tokens'):
            usage[k] += res.get('usage', {}).get(k, 0)
        scores = official.extract_scores(txt)
        attempts.append({'text': txt, 'finish_reason': res['choices'][0].get('finish_reason'), 'parsed': scores,
                         'response_id': res.get('id'), 'model': res.get('model'),
                         'system_fingerprint': res.get('system_fingerprint'), 'usage': res.get('usage')})
        if official.REQUIRED_SCORE_KEYS.issubset(scores):
            return {'id': p['id'], 'prompt_id': p['prompt_id'], 'status': 'scored', 'consistency': scores['consistency'],
                    'realism': scores['realism'], 'aesthetic_quality': scores['aesthetic_quality'],
                    'image_sha256': img_sha, 'judge': JUDGE, 'attempts': attempts, 'usage': dict(usage)}
    return {'id': p['id'], 'prompt_id': p['prompt_id'], 'status': 'extract_fail', 'consistency': 0.0, 'realism': 0.0,
            'aesthetic_quality': 0.0, 'image_sha256': img_sha, 'judge': JUDGE, 'attempts': attempts, 'usage': dict(usage)}


def unresolved(out, pid):
    ev = out / 'api-evidence'
    for r in ev.glob(f'{pid}.attempt-*.request.json'):
        s = str(r)[:-len('.request.json')]
        if not (Path(s + '.response.json').exists() or Path(s + '.error.json').exists()):
            return r
    return None


def official_categories(recs):
    """Per-category mean WiScore via the official Calculate.process_jsonl_file_segment, on an official-format jsonl."""
    import tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for r in recs:
            f.write(json.dumps({'prompt_id': r['prompt_id'], 'consistency': r['consistency'], 'realism': r['realism'],
                                'aesthetic_quality': r['aesthetic_quality']}) + '\n')
    seg = official_calc.process_jsonl_file_segment(f.name)
    os.unlink(f.name)
    cat = {c: (sum(v) / len(v) if (v := seg['scores'].get(c)) else None) for c in CATS}
    overall = sum(WEIGHTS[c] * cat[c] for c in CATS) if all(cat[c] is not None for c in CATS) else None
    return cat, overall


def aggregate(recs):
    """recs: one per prompt with prompt_id + three 0-2 sub-scores. Returns the paper-style block."""
    cat, overall = official_categories(recs)
    by = collections.defaultdict(list)
    for r in recs:
        by[NAMES[next(c for c in CATS if r['prompt_id'] in RANGES[c])]].append(r)
    m = lambda xs: sum(xs) / len(xs) if xs else None
    comp = lambda rs: {'consistency': m([r['consistency'] for r in rs]), 'realism': m([r['realism'] for r in rs]),
                       'aesthetics': m([r['aesthetic_quality'] for r in rs])}
    return {'n': len(recs), 'wiscore': overall, **comp(recs),
            'wiscore_unweighted_mean': m([official_calc.calculate_wiscore(r['consistency'], r['realism'], r['aesthetic_quality'])
                                          for r in recs]),
            'categories': {NAMES[c]: {'wiscore': cat[c], 'n': len(by[NAMES[c]]), **comp(by[NAMES[c]])} for c in CATS}}


def refusals_dropped(recs):
    """Records for the paper's number: judge refusals / unparseable replies (extract_fail) are dropped from the mean, as
    the official script does; no_image and empty_image records stay in and score 0."""
    return [r for r in recs if r['status'] != 'extract_fail']


RANGES = {'CULTURE': range(1, 401), 'TIME': range(401, 568), 'SPACE': range(568, 701), 'BIOLOGY': range(701, 801),
          'PHYSICS': range(801, 901), 'CHEMISTRY': range(901, 1001)}  # as Calculate.process_jsonl_file_segment


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', default=str(ROOT / 'data/eval/wise-manifest.json'))
    ap.add_argument('--images-subdir', default='images')
    ap.add_argument('--empty', help='json with {"rows": {row_id: {"empty": bool}}} (empty.json); empty images score 0')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--judge', default=DEFAULT_JUDGE, choices=sorted(PRICES),
                    help='official gpt-4o-2024-05-13 is shut down; gpt-4o-2024-08-06 is what the gpt-4o alias serves now')
    ap.add_argument('--ids', help='comma-separated manifest ids to judge (validation); skips the summary')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args(argv)
    global JUDGE
    JUDGE = args.judge

    arm, out = Path(args.arm).resolve(), Path(args.out).resolve()
    (out / 'judgements').mkdir(parents=True, exist_ok=True)
    (out / 'api-evidence').mkdir(exist_ok=True)
    prompts = json.loads(Path(args.manifest).read_text())['prompts']
    assert [p['prompt_id'] for p in prompts] == list(range(1, 1001))
    empty = set()
    if args.empty:
        empty = {k for k, v in json.loads(Path(args.empty).read_text())['rows'].items() if v.get('empty')}
    jpath = lambda pid: out / 'judgements' / f'{pid}.json'
    img = lambda p: arm / args.images_subdir / f"{p['id']}-00.png"

    if not args.summarize:
        sel = prompts if not args.ids else [p for p in prompts if p['id'] in set(args.ids.split(','))]
        todo = []
        for p in sel:
            if jpath(p['id']).exists():
                continue
            src = img(p)
            if not src.is_file():
                atomic(jpath(p['id']), {'id': p['id'], 'prompt_id': p['prompt_id'], 'status': 'no_image',
                                        'consistency': 0.0, 'realism': 0.0, 'aesthetic_quality': 0.0})
            elif f"{p['id']}-00" in empty:
                atomic(jpath(p['id']), {'id': p['id'], 'prompt_id': p['prompt_id'], 'status': 'empty_image',
                                        'consistency': 0.0, 'realism': 0.0, 'aesthetic_quality': 0.0,
                                        'image_sha256': sha256(src.read_bytes())})
            else:
                if (u := unresolved(out, p['id'])):
                    sys.exit(f'Unresolved prior judge request (possibly billed): {u}')
                todo.append(p)
        print(f'{len(sel)} prompts, {len(todo)} images to judge with {JUDGE}' + (' [dry run]' if args.dry_run else ''),
              flush=True)
        if args.dry_run:
            return
        if todo:
            key = api_key()

            def run(p):
                r = judge_one(p, img(p).resolve(), out, key)
                atomic(jpath(p['id']), r)
                print(f"{p['id']}: {r['status']} C={r['consistency']} R={r['realism']} A={r['aesthetic_quality']}", flush=True)
            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(run, todo))  # an exception aborts the run (it is a harness/API failure, not a score)
        if args.ids:
            return
    summarize(arm, out, prompts, args, img, jpath)


def summarize(arm, out, prompts, args, img, jpath):
    missing = [p['id'] for p in prompts if not jpath(p['id']).exists()]
    if missing:
        sys.exit(f'{len(missing)} prompts not judged yet (e.g. {missing[:3]})')
    recs = [json.loads(jpath(p['id']).read_text()) for p in prompts]
    for p, r in zip(prompts, recs):  # a judgement must belong to the image now on disk
        if r['status'] in ('scored', 'extract_fail', 'empty_image'):
            if not img(p).is_file() or sha256(img(p).read_bytes()) != r['image_sha256']:
                sys.exit(f"{p['id']}: image changed or removed since it was judged; move its judgement aside and rerun")
        elif img(p).is_file():
            sys.exit(f"{p['id']}: judged as no_image but an image exists now; move its judgement aside and rerun")
    judges = {r['judge'] for r in recs if 'judge' in r}
    if len(judges) > 1:
        sys.exit(f'judgements from more than one judge in {out}: {judges}')
    judge = judges.pop() if judges else args.judge
    status = collections.Counter(r['status'] for r in recs)
    usage = collections.Counter()
    for r in recs:
        usage.update(r.get('usage', {}))
    n_calls = sum(len(r.get('attempts', [])) for r in recs)
    pin, pout = PRICES[judge]
    cost = (usage['prompt_tokens'] * pin + usage['completion_tokens'] * pout) / 1e6
    rows = collections.Counter()
    for f in (arm / 'rows').glob('wise-*-00.json'):
        rows[json.loads(f.read_text()).get('status')] += 1
    summary = {
        'benchmark': 'WISE (original, WISE_legacy @ 09b5539)', 'arm': str(arm), 'images_subdir': args.images_subdir,
        'empty_file': args.empty, 'judge': judge, 'official_judge': OFFICIAL_JUDGE,
        'n_prompts': len(recs), 'status_counts': dict(status),
        'valid_rate': sum(img(p).is_file() for p in prompts) / len(prompts),
        'valid_rate_nonempty': sum(r['status'] in ('scored', 'extract_fail') for r in recs) / len(recs),
        'all_prompts': aggregate(recs),
        'all_prompts_refusals_dropped': aggregate(refusals_dropped(recs)),
        'scored_only': aggregate([r for r in recs if r['status'] == 'scored']),
        'judge_usage': {**usage, 'calls': n_calls, 'cost_usd': cost, 'price_per_1M_in_out': [pin, pout]},
        'row_status_counts': dict(rows),
        'scale': 'consistency/realism/aesthetics: mean of 0-2 judge scores; wiscore: official normalised WiScore 0-1 '
                 '(paper tables), overall = 0.4 cultural + 0.167 time + 0.133 space + 0.1 biology + 0.1 physics + 0.1 chemistry',
        'protocol': 'official WISE_legacy gpt_eval.py messages + parser (3 attempts) and Calculate.py WiScore, '
                    f'{judge} (official: {OFFICIAL_JUDGE}, shut down), temperature 0, max_tokens 2000, one image per prompt. Deviations: no image / empty image / '
                    '3 unparseable replies score 0 on every sub-score in all_prompts (official: skipped, and no overall is '
                    'reported); all_prompts_refusals_dropped drops the 3-unparseable (extract_fail) prompts instead, as '
                    'the official script does, and keeps no image / empty image at 0.',
    }
    atomic(out / 'summary.json', summary)
    a = summary['all_prompts']
    print(json.dumps({'valid_rate': summary['valid_rate'], 'wiscore': a['wiscore'], 'consistency': a['consistency'],
                      'realism': a['realism'], 'aesthetics': a['aesthetics'], 'status': dict(status),
                      'cost_usd': round(cost, 4)}))
    return summary


if __name__ == '__main__':
    main()
