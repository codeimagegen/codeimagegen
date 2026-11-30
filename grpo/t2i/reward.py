"""T2I GRPO reward, judged outside the offline compute node by the judge model (--judge on the reward server):

  code   the judge reads the prompt and the program, not the render: its 0-100 score / 10, in [0, 10].
         Relay: grpo/t2i/relay.mjs --judge code (the judge is grpo/t2i/relay_code.mjs).
  imagecode / image   the same judge shown the program and its render / only the render (relay --judge imagecode|image).
  combined   the code judge and the image-only judge, unchanged, each called once: (code + image) / 2 / 10, in [0, 10]
             (relay --judge combined; --strip-comments applies to the code judge).
  imagecode-look   one joint call (program and render): the code judge's question for the program plus a look question
             for the image, weighed equally by the judge (relay --judge imagecode-look; grpo/t2i/relay_look.mjs).
  combined-look    combined, with the image-only judge asked for look only: (code + image-look) / 2 / 10.
  imagecode-struct   one joint call asked for content (from program and image) plus image look (relay_look.mjs).
  combined-aesthetics   combined, with the image-only judge asked for aesthetics, no "ignore" sentence.
  imagecode-aesthetics   imagecode-look with the aesthetics question for the image (relay_look.mjs).

Failed renders get PENALTY (-1) with every judge, strictly below any valid score (a validity penalty).

Every rollout is rendered either way; blank, code-error and timeout renders are not sent to the judge. A missing,
malformed or mismatched judgement is an infrastructure failure: scoring stops, it is never a zero.

Relay protocol (RELAY = <output>/relay): the server writes requests/<key>/<i>.js (code) or <i>.js and <i>.png (every
other judge; the image judge is never sent the program) + <i>.json, then requests/<key>/READY.json listing
indices; key = <step:06d>-<batch fingerprint[:16]>, so a batch regenerated after a resume gets its own folder. The
relay writes results/<key>/<i>.json with the scores and the hash of the file it judged. Nothing here holds API
credentials.
"""
import json
import shutil
import time
from pathlib import Path

from grpo.state import atomic_json, checkpoint_binding, file_hash, stats
from grpo.t2i.resume import reward_identity

REWARD_FILE = 'reward-state.json'

PENALTY = -1.0  # a failed render, strictly below any valid score
CATEGORIES = ('affection', 'composition', 'entity', 'imagination', 'long_text', 'style', 'text_rendering')
STATUSES = {'ok', 'blank', 'code_error', 'timeout'}


def check_code_judgement(result, code_sha256, judge=None):
    """The code-judge reward of one relay result, on the 0-10 scale. judge (the reward provenance's): the model,
    effort and relay_code.mjs the relay must have used; the relay runs elsewhere, from its own checkout."""
    v = result.get('score')
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 100:
        raise ValueError(f'Malformed judgement: score={v!r}')
    if result.get('code_sha256') != code_sha256:
        raise ValueError('Judgement is for a different program')
    if judge is not None:   # every setting the provenance records must match: model, effort, relay code, input, stripping
        keys = [k for k in ('model', 'effort', 'relay_sha256', 'input', 'strip_comments', 'remove_unused') if k in judge]
        want = tuple(judge[k] for k in keys)
        got = tuple(result.get('judge' if k == 'model' else k) for k in keys)
        if got != want:
            raise ValueError(f'Judged with {dict(zip(keys, got))}; the reward is bound to {dict(zip(keys, want))}')
    return v / 10


def check_combined_judgement(result, code_sha256, judge=None):
    """combined: the code judge's and the image-only judge's results, each checked as on its own (judge: the provenance's
    {'code': ..., 'image': ...}), averaged on the 0-10 scale. The plain mean, not a within-group z-mean: the two agree
    within 0.4 points in our judge comparison, and the mean keeps the 0-10 scale the failure penalty sits under."""
    parts = {k: result.get(k) for k in ('code', 'image')}
    if not all(isinstance(v, dict) for v in parts.values()):
        raise ValueError('Malformed judgement: combined needs both code and image results')
    if parts['image'].get('image_sha256') != result.get('image_sha256'):
        raise ValueError('Judgement is for a different image')
    scores = [check_code_judgement(parts[k], code_sha256, judge and judge[k]) for k in ('code', 'image')]
    if [result.get('code_score'), result.get('image_score')] != [parts['code']['score'], parts['image']['score']]:
        raise ValueError('Malformed judgement: code_score/image_score differ from the judges\' scores')
    return sum(scores) / 2


# What differs between the judges. config is recorded in the reward checkpoint.
JUDGES = dict(
    code=dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',),
              failure=PENALTY, config=dict(reward=dict(valid='code judge score/10 in [0,10]', invalid_penalty=PENALTY),
                                           schema='t2i-code-1')),
    # imagecode: the code judge, also shown the rendered image (the program is staged with its PNG)
    imagecode=dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',), image=True,
                   failure=PENALTY, config=dict(reward=dict(valid='image+code judge score/10 in [0,10]', invalid_penalty=PENALTY),
                                                schema='t2i-imagecode-1')),
    # image: the same judge shown only the rendered image, not the program (staged as imagecode, for the same hashes)
    image=dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',), image=True,
               failure=PENALTY, config=dict(reward=dict(valid='image-only judge score/10 in [0,10]', invalid_penalty=PENALTY),
                                            schema='t2i-image-1')),
    # combined: the code judge and the image-only judge on the same rollout (staged as imagecode), scores averaged
    combined=dict(check=check_combined_judgement, file='code', ext='js', hash='code_sha256', fields=('code_score', 'image_score'),
                  image=True, failure=PENALTY,
                  config=dict(reward=dict(valid='(code judge + image-only judge)/2 /10 in [0,10]', invalid_penalty=PENALTY),
                              schema='t2i-combined-1')),
    # imagecode-look: one joint call asked for code alignment (the code judge's question) and image look (relay_look.mjs)
    **{'imagecode-look': dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',), image=True,
                              failure=PENALTY, config=dict(reward=dict(valid='joint code-alignment + image-look judge score/10 in [0,10]',
                                                                       invalid_penalty=PENALTY), schema='t2i-imagecode-look-1')),
       # combined-look: the code judge and the look-only image judge on the same rollout, scores averaged (as combined)
       'combined-look': dict(check=check_combined_judgement, file='code', ext='js', hash='code_sha256', fields=('code_score', 'image_score'),
                             image=True, failure=PENALTY,
                             config=dict(reward=dict(valid='(code judge + look-only image judge)/2 /10 in [0,10]', invalid_penalty=PENALTY),
                                         schema='t2i-combined-look-1')),
       # imagecode-struct: one joint call asked for content (program and image) and image look (relay_look.mjs)
       'imagecode-struct': dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',), image=True,
                                failure=PENALTY, config=dict(reward=dict(valid='joint code-structure + image-look judge score/10 in [0,10]',
                                                                         invalid_penalty=PENALTY), schema='t2i-imagecode-struct-1')),
       # combined-aesthetics: the code judge and the aesthetics image judge on the same rollout, scores averaged
       'combined-aesthetics': dict(check=check_combined_judgement, file='code', ext='js', hash='code_sha256', fields=('code_score', 'image_score'),
                                   image=True, failure=PENALTY,
                                   config=dict(reward=dict(valid='(code judge + aesthetics image judge)/2 /10 in [0,10]', invalid_penalty=PENALTY),
                                               schema='t2i-combined-aesthetics-1')),
       # imagecode-aesthetics: one joint call, code alignment as trained + image aesthetics (relay_look.mjs)
       'imagecode-aesthetics': dict(check=check_code_judgement, file='code', ext='js', hash='code_sha256', fields=('score',), image=True,
                                    failure=PENALTY, config=dict(reward=dict(valid='joint code-alignment + image-aesthetics judge score/10 in [0,10]',
                                                                             invalid_penalty=PENALTY), schema='t2i-imagecode-aesthetics-1'))})


class RewardState:
    """Stateless per-rollout reward (the judge: see JUDGES) plus the batch contract: one complete ordered batch per
    update, idempotent by request ID, saved and restored with the trainer checkpoint."""

    def __init__(self, *, provenance, judge, group_size=8, groups_per_update=2):
        if group_size < 2 or groups_per_update < 1:
            raise ValueError('Invalid group configuration')
        self.name, self.judge = judge, JUDGES[judge]
        self.config = dict(provenance=provenance, group_size=group_size, groups_per_update=groups_per_update, **self.judge['config'])
        self.step = 0
        self.processed = {}

    def cached(self, request_id, fingerprint):
        prior = self.processed.get(request_id)
        if prior is None:
            return None
        if prior['fingerprint'] != fingerprint:
            raise ValueError('Request ID reused with different content')
        return prior['response']

    def validate(self, step, rows):
        g = self.config['group_size']
        if step != self.step + 1:
            raise ValueError(f'Expected update {self.step + 1}, received {step}')
        if len(rows) != g * self.config['groups_per_update']:
            raise ValueError('Request must contain the complete global generation batch')
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate rollout ID')
        for start in range(0, len(rows), g):
            if len({(r['group_id'], r['prompt_hash'], r['prism_category']) for r in rows[start:start + g]}) != 1:
                raise ValueError('Mixed prompts or groups within GRPO group')
        if len({rows[i]['group_id'] for i in range(0, len(rows), g)}) != len(rows) // g:
            raise ValueError('Group ID reused')
        if any(r['status'] not in STATUSES for r in rows):
            raise ValueError('Infrastructure/unclassified failures cannot receive policy rewards')
        if any(r['prism_category'] not in CATEGORIES for r in rows):
            raise ValueError('Unknown PRISM category')

    def score(self, *, request_id, fingerprint, step, rows, judgements):
        """judgements: {row index: relay result} for every ok row."""
        old = self.cached(request_id, fingerprint)
        if old is not None:
            return old
        self.validate(step, rows)
        g = self.config['group_size']
        if set(judgements) != {i for i, r in enumerate(rows) if r['status'] == 'ok'}:
            raise ValueError('Judgements must cover exactly the usable renders')
        out, fields = [], self.judge['fields']
        for i, r in enumerate(rows):
            if r['status'] == 'ok':
                j = judgements[i]
                total = self.judge['check'](j, r[self.judge['hash']], self.config['provenance'].get('judge'))
                if self.judge.get('image') and j.get('image_sha256') != r['image_sha256']:
                    raise ValueError('Judgement is for a different image')
                out.append(dict(r, **{k: float(j[k]) for k in fields}, total=float(total), reward_status='ok'))
            else:
                out.append(dict(r, **dict.fromkeys(fields), total=self.judge['failure'], reward_status=r['status']))
        groups = []
        for start in range(0, len(rows), g):
            grp = out[start:start + g];totals = [r['total'] for r in grp];mean = sum(totals) / g
            for r in grp:
                r['advantage'] = r['total'] - mean
            valid = [r for r in grp if r['reward_status'] == 'ok']
            groups.append(dict(group_id=grp[0]['group_id'], split=grp[0].get('split'), family=grp[0].get('family'),
                               valid_count=len(valid), total=stats(totals), zero_variance=len(set(totals)) == 1,
                               **{k: stats([r[k] for r in valid]) for k in self.judge['fields']}))
        result = dict(step=step, groups=groups, rows=out)
        json.dumps(result, allow_nan=False)
        self.step = step
        self.processed[request_id] = dict(fingerprint=fingerprint, response=result)
        return result

    def save(self, path):
        atomic_json(Path(path), dict(config=self.config, step=self.step, processed=self.processed))
        return file_hash(path)

    def restore(self, path):
        meta = json.loads(Path(path).read_text())
        if reward_identity(meta['config']) != reward_identity(self.config):  # the policy may have moved clusters, not changed
            raise ValueError('Reward checkpoint configuration/provenance mismatch')
        self.step, self.processed = int(meta['step']), meta['processed']


def relay_key(step, fingerprint):
    return f'{step:06d}-{fingerprint[:16]}'


def judge_prompt(prompt):
    """The text for the rubric's {text_prompt}: the user's image description. Trainer rows carry the chat prompt
    ([system, user]); sending that list makes the relay fill the judge prompt with '[object Object],[object Object]'."""
    if isinstance(prompt, list):
        users = [m.get('content') for m in prompt if isinstance(m, dict) and m.get('role') == 'user']
        prompt = users[0] if len(users) == 1 else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Judge prompt must be exactly one non-empty user text')
    return prompt


def post_requests(relay, step, rows, key, judge):
    """Stage what the judge reads (judge: 'code' programs, every other judge programs and renders; the image
    judge never shows the program) for the rollouts that rendered; returns their indices. Idempotent per step."""
    file, ext, h = JUDGES[judge]['file'], JUDGES[judge]['ext'], JUDGES[judge]['hash']
    d = Path(relay) / 'requests' / key
    ready = d / 'READY.json'
    wanted = [i for i, r in enumerate(rows) if r['status'] == 'ok']
    if ready.exists():
        prior = json.loads(ready.read_text())
        if prior['indices'] != wanted or prior[h] != [rows[i][h] for i in wanted] or (
                'image_sha256' in prior and prior['image_sha256'] != [rows[i]['image_sha256'] for i in wanted]):
            raise ValueError('Relay request for this step already exists with different content')
        return wanted
    prompts = {i: judge_prompt(rows[i]['prompt']) for i in wanted}  # before writing anything
    d.mkdir(parents=True, exist_ok=True)
    for i in wanted:
        r = rows[i]
        if file_hash(r[file]) != r[h]:
            raise ValueError(f'{file} changed after manifest creation')
        shutil.copyfile(r[file], d / f'{i}.{ext}')
        extra = {}
        if JUDGES[judge].get('image'):
            if file_hash(r['image']) != r['image_sha256']:
                raise ValueError('image changed after manifest creation')
            shutil.copyfile(r['image'], d / f'{i}.png')
            extra = dict(image=f'{i}.png', image_sha256=r['image_sha256'])
        atomic_json(d / f'{i}.json', dict(step=step, index=i, row_id=r['id'], prompt=prompts[i], **extra, **{file: f'{i}.{ext}', h: r[h]}))
    images = dict(image_sha256=[rows[i]['image_sha256'] for i in wanted]) if JUDGES[judge].get('image') else {}
    atomic_json(ready, dict(step=step, indices=wanted, **{h: [rows[i][h] for i in wanted]}, **images, posted_at=time.time()))
    return wanted


def await_results(relay, key, indices, timeout_s, poll_s=1., clock=time.monotonic, sleep=time.sleep):
    """Wait for every relay result. Timeout is an infrastructure failure, raised, never scored."""
    d = Path(relay) / 'results' / key
    deadline = clock() + timeout_s
    while True:
        missing = [i for i in indices if not (d / f'{i}.json').exists()]
        if not missing:
            return {i: json.loads((d / f'{i}.json').read_text()) for i in indices}
        failed = d / 'FAILED.json'
        if failed.exists():
            raise RuntimeError('Relay reported failure: ' + failed.read_text()[:2000])
        if clock() > deadline:
            raise TimeoutError(f'Relay results missing for {key}: {missing[:8]}')
        sleep(poll_s)


def policy_provenance(model):
    """Bind to the merged policy by its recorded weight checksums (written by the merge job)."""
    model = Path(model).resolve()
    return dict(path=str(model), config_sha256=file_hash(model / 'config.json'), weights_sha256sums=file_hash(model / 'SHA256SUMS'))


def binding(directory):
    """The trainer-checkpoint binding (grpo/state.py), minus this reward file (it is written after the binding)."""
    b = checkpoint_binding(directory)
    b.pop(REWARD_FILE, None)
    return b


def verify_checkpoint(directory):
    d = Path(directory)
    marker = json.loads((d / 'run-complete.json').read_text())
    if marker['trainer'] != binding(d):
        raise ValueError('Trainer checkpoint does not match committed reward state')
    if marker['reward_sha256'] != file_hash(d / REWARD_FILE):
        raise ValueError('Reward checkpoint hash mismatch')
    return marker
