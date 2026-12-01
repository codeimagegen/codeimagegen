// Judge relay for T2I GRPO, for compute nodes without internet: it runs where the API key is. Credentials stay on this machine.
// Pulls <remote>/requests, judges each one, keeps every
// request/response under <local>/evidence, and pushes <local>/results back. A request record without a
// judgement may have been billed: the relay stops (FAILED.json for that step) instead of silently re-sending.
// Within one call, a 5xx, a dropped connection or a client timeout is re-sent up to --transient-retries times (3):
// each try counts against --max-calls and leaves <kind>.transient-<n>.json, so a possible double bill is on record.
// --judge is required. The paper's rewards are --judge image (IR), code (PR), imagecode (IPR) and combined (avgR);
// grpo/t2i/launch/run_relay.sh passes the run's judge.
// --judge code judges programs, with the judge model in relay_code.mjs (its own retry defaults); --judge imagecode
// also shows it each rendered image; --judge image shows it only the image (relay_image.mjs, same settings); --judge combined
// calls the code and the image judge, both unchanged, on each rollout (the reward averages them). --strip-comments (code,
// imagecode, combined's code judge) removes comments before judging. --judge imagecode-look and combined-look are their
// look-question forms (relay_look.mjs): the joint judge asked for code alignment plus image look in one call, and the
// code judge averaged with an image judge asked for look only.
//   node --env-file=.env grpo/t2i/relay.mjs --judge code|imagecode|image|combined|imagecode-look|combined-look|imagecode-struct|combined-aesthetics|imagecode-aesthetics [--strip-comments [--remove-unused]] --remote host:/path/to/run/relay --local <dir> [--max-calls 400]
import { readFile, readdir, mkdir, writeFile, rename } from 'node:fs/promises';
import { join } from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import OpenAI from 'openai';
import { withRateLimitRetry } from './api_retry.mjs';
import { sha256 } from './scoring.mjs';
import * as codeJudge from './relay_code.mjs';
import * as imageJudge from './relay_image.mjs';
import * as lookJudge from './relay_look.mjs';

const exec = promisify(execFile);
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const remote = arg('--remote'), local = arg('--local'), judgeKind = arg('--judge');
// Every judge is staged by program, which binds each score to its rollout, even for the image judge that never sees it.
// needsImage: the judge is shown the render.
// JUDGES is the one list of --judge values (grpo/t2i/tests/test_judge_names.py checks reward_server.py and the train
// launcher accept the same); READS_PROGRAM may take --strip-comments.
const JUDGES = ['code', 'imagecode', 'image', 'combined', 'imagecode-look', 'combined-look', 'imagecode-struct', 'combined-aesthetics', 'imagecode-aesthetics'];
const SEES_IMAGE = JUDGES.filter(j => j !== 'code'), READS_PROGRAM = JUDGES.filter(j => j !== 'image');
const needsImage = SEES_IMAGE.includes(judgeKind), strip = process.argv.includes('--strip-comments');
const unused = process.argv.includes('--remove-unused');   // also remove unused code (relay_code.mjs removeUnused); needs --strip-comments
// --concurrency images in flight (each sends its two judge calls together); --poll-ms between passes. The 15 s
// default suits rsync to a remote cluster; on one machine use ~1000 (a pass is two local rsyncs).
// Each must be a whole number: "15k" or "15,000" is NaN, and a NaN cap never stops a call (calls + n > NaN is false),
// a NaN concurrency starts no workers.
const count = (k, d, min = 0) => {
  const v = arg(k, d), n = Number(v);
  if (!Number.isInteger(n) || n < min) throw new Error(`${k} must be a whole number >= ${min}, got ${JSON.stringify(v)}`);
  return n;
};
const maxCalls = count('--max-calls', 400), concurrency = count('--concurrency', 16, 1);
const pollMs = count('--poll-ms', 15000), transientRetries = count('--transient-retries', codeJudge.transient.retries);
const transientWaitMs = count('--transient-wait-ms', codeJudge.transient.waitMs);
const transientMaxWaitMs = codeJudge.transient.maxWaitMs;
if (!JUDGES.includes(judgeKind)) throw new Error(`--judge is required: ${JUDGES.slice(0, -1).join(', ')} or ${JUDGES.at(-1)}`);
if (strip && !READS_PROGRAM.includes(judgeKind)) throw new Error(`--strip-comments is for the judges that read the program (${READS_PROGRAM.join(', ')})`);
if (unused && !strip) throw new Error('--remove-unused needs --strip-comments (it removes unused code from the stripped program)');
if (!remote || !local) throw new Error('need --remote and --local');
const client = new OpenAI({ maxRetries: 0, timeout: codeJudge.timeoutMs });
const transient = e => e instanceof OpenAI.APIConnectionError || e.status >= 500 || e.status === 408;  // timeouts included
const exists = async p => { try { await readFile(p); return true; } catch (e) { if (e.code === 'ENOENT') return false; throw e; } };
const json = async p => JSON.parse(await readFile(p, 'utf8'));
const atomic = async (p, v) => { await mkdir(join(p, '..'), { recursive: true }); await writeFile(p + '.part', JSON.stringify(v, null, 2) + '\n'); await rename(p + '.part', p); };
let calls = 0;
// Reserve before any await: concurrent workers cannot overshoot the cap.
const reserve = n => { if (calls + n > maxCalls) throw new Error(`Call cap ${maxCalls} reached`); calls += n; };
// One judge request, its first try already reserved: 429s back off; transient errors are re-sent, each try reserved
// and recorded.
const callJudge = (stem, send) => withRateLimitRetry(send, {
  onRateLimit: async (e, n) => atomic(`${stem}.rate-limit-${n}.json`, { status: 429, message: e.message, at: new Date().toISOString() }),
  transientAttempts: transientRetries, isTransient: transient, transientWaitMs, transientMaxWaitMs,
  onTransient: async (e, n) => {
    reserve(1);
    await atomic(`${stem}.transient-${n}.json`, { status: e.status ?? null, error: e.constructor.name, message: e.message, at: new Date().toISOString() });
  } });

// combined: the code judge and the image-only judge, as on their own, each with its own evidence folder (both write
// <index>.score.*). The reward checks each against its own provenance and averages them. look: the image judge is the
// look-only one of relay_look.mjs (combined-look); the code judge is the same either way.
// look: null (the trained image judge) or the relay_look.mjs image input: 'image-look' | 'image-aesthetics'.
async function judgeCombined(ev, req, code, image, ctx, look = null) {
  const [c, im] = await Promise.all([codeJudge.judgeOne(join(ev, 'code'), req, code, ctx, { input: 'code', strip, unused }),
    look ? lookJudge.judgeOne(join(ev, 'image'), req, code, ctx, { input: look, image }) : imageJudge.judgeOne(join(ev, 'image'), req, image, ctx)]);
  return { code: c, image: im, code_score: c.score, image_score: im.score, code_sha256: req.code_sha256, image_sha256: req.image_sha256,
    row_id: req.row_id, input: judgeKind, judged_at: new Date().toISOString() };
}

// Results written locally but not yet pushed. Cleared only by a push that succeeds: a step whose push failed has
// nothing left to judge, and the trainer, waiting on it, sends nothing new, so only this retries it. Set at start, for
// a relay restarted after a failed push.
let unpushed = true;

async function pass() {
  await mkdir(join(local, 'requests'), { recursive: true });
  await mkdir(join(local, 'results'), { recursive: true });
  await exec('rsync', ['-az', '--exclude=*.part', remote + '/requests/', join(local, 'requests') + '/'], { timeout: 120000 });
  let steps = [];
  try { steps = (await readdir(join(local, 'requests'))).sort(); } catch (e) { if (e.code !== 'ENOENT') throw e; }
  for (const step of steps) {
    const dir = join(local, 'requests', step), out = join(local, 'results', step), ev = join(local, 'evidence', step);
    if (!(await exists(join(dir, 'READY.json'))) || (await exists(join(out, 'FAILED.json')))) continue;
    const ready = await json(join(dir, 'READY.json'));
    const todo = [];
    for (const i of ready.indices) if (!(await exists(join(out, `${i}.json`)))) todo.push(i);
    if (!todo.length) continue;
    // The first failure fails the step: no worker takes another image (the trainer stops on FAILED.json, and a resumed
    // batch is a new step, so anything judged after it is spend for nothing). Calls already in flight finish and are kept.
    let cursor = 0, failure = null;
    await Promise.all(Array.from({ length: Math.min(concurrency, todo.length) }, async () => {
      while (!failure && cursor < todo.length) {
        const i = todo[cursor++];
        try {
          const req = await json(join(dir, `${i}.json`)), file = await readFile(join(dir, `${i}.js`));
          if (sha256(file) !== req.code_sha256) throw new Error(`Program hash mismatch for step ${step} index ${i}`);
          const image = needsImage ? await readFile(join(dir, `${i}.png`)) : null;
          if (image && sha256(image) !== req.image_sha256) throw new Error(`Image hash mismatch for step ${step} index ${i}`);
          const ctx = { client, reserve, callJudge, atomic, exists, json };
          await atomic(join(out, `${i}.json`), judgeKind.startsWith('combined') ? await judgeCombined(ev, req, file.toString('utf8'), image, ctx, { 'combined-look': 'image-look', 'combined-aesthetics': 'image-aesthetics' }[judgeKind] ?? null)
            : ['imagecode-look', 'imagecode-struct', 'imagecode-aesthetics'].includes(judgeKind) ? await lookJudge.judgeOne(ev, req, file.toString('utf8'), ctx, { input: judgeKind, strip, unused, image })
            : judgeKind === 'image' ? await imageJudge.judgeOne(ev, req, image, ctx)
            : await codeJudge.judgeOne(ev, req, file.toString('utf8'), ctx, { input: judgeKind, strip, unused, image }));
        } catch (error) { failure ??= error; }
      }
    }));
    if (failure) {
      await atomic(join(out, 'FAILED.json'), { step, error: failure.message, at: new Date().toISOString() });
      console.error(`step ${step} FAILED: ${failure.message}`);
    } else console.log(`${new Date().toISOString()} step ${step}: judged ${todo.length}; calls this session ${calls}`);
    unpushed = true;
  }
  if (unpushed) {
    await exec('rsync', ['-az', '--exclude=*.part', join(local, 'results') + '/', remote + '/results/'], { timeout: 120000 });
    unpushed = false;
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  console.log(`relay started pid=${process.pid} judge=${judgeKind}${strip ? ' (comments stripped' + (unused ? ', unused code removed)' : ')') : ''} remote=${remote} cap=${maxCalls}`);
  while (true) {
    try { await pass(); } catch (e) { console.error('relay pass error (will retry):', e.message); }
    await atomic(join(local, 'relay-status.json'), { pid: process.pid, calls, updated_at: new Date().toISOString() });
    await new Promise(r => setTimeout(r, pollMs));
  }
}
