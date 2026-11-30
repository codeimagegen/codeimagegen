"""T2I reward service (--judge code, imagecode, image, combined, imagecode-look, combined-look, imagecode-struct,
combined-aesthetics or imagecode-aesthetics): HTTP endpoints GET /config, /score, /checkpoint and
/restore, with judging delegated to the external relay (see grpo.t2i.reward)."""
import argparse
import hashlib
import json
import os
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from grpo.state import atomic_json, digest, file_hash
from grpo.t2i.reward import (REWARD_FILE, RewardState, await_results, binding, policy_provenance,
                             post_requests, relay_key, verify_checkpoint)

ROOT = Path(__file__).resolve().parents[2]
# The judge model and effort the run is bound to: relay_code.mjs's, from the same GRPO_JUDGE_MODEL / GRPO_JUDGE_EFFORT
# (unset: the paper's gpt-6.1-sol at medium effort). The judge prompt is in grpo/t2i/relay_code.mjs.
CODE_JUDGE = dict(model=os.environ.get('GRPO_JUDGE_MODEL') or 'gpt-6.1-sol', effort=os.environ.get('GRPO_JUDGE_EFFORT') or 'medium')
DECODING = dict(temperature=1., top_p=.95, top_k=20, enable_thinking=False)
# The judge files a judge's relay_sha256 covers, their bytes hashed in this order: the image judge imports its model,
# effort, timeout, retries and score parsing from relay_code.mjs (relay_image.mjs relaySha). One file hashes as file_hash.
# The two-call judges (combined*) have no entry: each of their calls is hashed under its own judge (judge_record).
JUDGE_FILES = dict(code=('relay_code.mjs',), imagecode=('relay_code.mjs',), image=('relay_image.mjs', 'relay_code.mjs'))
# The look-question judges of relay_look.mjs (its relaySha): the joint one, and the image-only one combined-look averages.
JUDGE_FILES.update({k: ('relay_look.mjs', 'relay_code.mjs') for k in ('imagecode-look', 'image-look', 'imagecode-struct', 'image-aesthetics', 'imagecode-aesthetics')})
# The timing field counting what was sent to the judge (W&B timing/reward_<field>): code and imagecode kept their name.
JUDGED = dict(code='judged_programs', imagecode='judged_programs', image='judged_images',
              combined='judged_programs', **{k: 'judged_programs' for k in ('imagecode-look', 'combined-look', 'imagecode-struct', 'combined-aesthetics', 'imagecode-aesthetics')})


def judge_hash(judge):
    return hashlib.sha256(b''.join((ROOT / 'grpo/t2i' / f).read_bytes() for f in JUDGE_FILES[judge])).hexdigest()


def build_server(state, output, relay_timeout_s, port=8766):
    output = Path(output).resolve();relay = output / 'relay'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body):
            payload = json.dumps(body, allow_nan=False).encode()
            self.send_response(code);self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)));self.end_headers();self.wfile.write(payload)

        def do_GET(self):
            self.reply(200, dict(step=state.step, config=state.config, fields=list(state.judge['fields'])))  # the judge's score fields

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/score':
                    fingerprint = digest(body)
                    result = state.cached(body['request_id'], fingerprint)
                    if result is None:
                        start = time.perf_counter();step, rows = body['step'], body['rows']
                        state.validate(step, rows)  # reject malformed batches before spending on judging
                        key = relay_key(step, fingerprint)
                        indices = post_requests(relay, step, rows, key, state.name)
                        judgements = await_results(relay, key, indices, relay_timeout_s) if indices else {}
                        relay_s = time.perf_counter() - start
                        result = state.score(request_id=body['request_id'], fingerprint=fingerprint, step=step, rows=rows, judgements=judgements)
                        result['timing'] = dict(relay_wait_s=relay_s, reward_service_s=time.perf_counter() - start,
                                                **{JUDGED[state.name]: len(indices)})
                        atomic_json(output / 'reward-events' / f'{step:06d}.json', result)
                elif self.path == '/checkpoint':
                    step = body['step']
                    if state.step != step:
                        raise ValueError('Cannot checkpoint mismatched trainer/reward progress')
                    path = output / f'checkpoint-{step}'
                    trainer = binding(path)
                    if json.loads((path / 'trainer_state.json').read_text())['global_step'] != step:
                        raise ValueError('Saved trainer step mismatch')
                    sha = state.save(path / REWARD_FILE)
                    result = dict(step=step, trainer=trainer, reward_sha256=sha)
                    atomic_json(path / 'run-complete.json', result)  # commit marker written last
                elif self.path == '/restore':
                    path = output / f"checkpoint-{body['step']}"
                    verify_checkpoint(path)
                    state.restore(path / REWARD_FILE)
                    result = dict(step=state.step)
                else:
                    raise ValueError('Unknown endpoint')
                self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, dict(error=f'{type(exc).__name__}: {exc}'))

    return HTTPServer(('127.0.0.1', port), Handler)


def judge_record(judge, strip_comments, remove_unused=False):
    # remove_unused is recorded for the judges that read the program; the image-only judge has no program to clean
    return dict(CODE_JUDGE, relay_sha256=judge_hash(judge), input=judge, strip_comments=strip_comments,
                **({} if judge in ('image', 'image-look', 'image-aesthetics') else dict(remove_unused=remove_unused)))


def provenance(model, max_completion, judge, strip_comments=False, remove_unused=False):
    return dict(policy=policy_provenance(model), generation=dict(DECODING, max_tokens=max_completion),
                renderer=dict(blank_metric='spatial_rgb_rms_std_v2_near_constant', blank_std=1.0,
                              baseline_sha256=file_hash(ROOT / 'renderer/render_baseline.js'),
                              worker_sha256=file_hash(ROOT / 'renderer/render_worker.mjs')),
                judge=dict(code=judge_record('code', strip_comments, remove_unused), image=judge_record('image', False)) if judge == 'combined'
                else dict(code=judge_record('code', strip_comments, remove_unused), image=judge_record('image-look', False)) if judge == 'combined-look'
                else dict(code=judge_record('code', strip_comments, remove_unused), image=judge_record('image-aesthetics', False)) if judge == 'combined-aesthetics'
                else judge_record(judge, strip_comments, remove_unused))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--judge', choices=('code', 'imagecode', 'image', 'combined', 'imagecode-look', 'combined-look', 'imagecode-struct', 'combined-aesthetics', 'imagecode-aesthetics'), required=True)
    ap.add_argument('--strip-comments', action='store_true', help='judges that read the program (code, imagecode, combined\'s code judge): the relay removes comments first')
    ap.add_argument('--remove-unused', action='store_true', help='with --strip-comments: the relay also removes unused code (variables, functions, strings) before judging')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--groups-per-update', type=int, default=2)
    ap.add_argument('--max-completion', type=int, default=8192)
    ap.add_argument('--relay-timeout-s', type=float, default=3600.)
    ap.add_argument('--port', type=int, default=8766)
    a = ap.parse_args()
    if a.judge == 'image' and a.strip_comments:
        ap.error(f'--strip-comments is for the judges that read the program (code, imagecode, combined); {a.judge} sees only the image')
    if a.remove_unused and not a.strip_comments:
        ap.error('--remove-unused needs --strip-comments (the relay removes unused code from the stripped program)')
    state = RewardState(provenance=provenance(a.model, a.max_completion, a.judge, a.strip_comments, a.remove_unused),
                             group_size=a.group_size, groups_per_update=a.groups_per_update, judge=a.judge)
    srv = build_server(state, a.output, a.relay_timeout_s, a.port)
    print(f'T2I {a.judge} reward server ready on localhost:{a.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
