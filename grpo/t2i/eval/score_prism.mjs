// PRISM scores (GPT-4.1 judge) for evaluated policies: runs/eval/<name> directories from grpo.t2i.eval.generate + render.
// Judges every rendered PRISM and validation image, blank-flagged ones included (code errors and timeouts have no image;
// the summary counts them, nothing is sent), with the bundle's rubrics and protocol.json's request (gpt-4.1-2025-04-14,
// temperature 0, top-p 1, seed 42, 4,096 tokens): alignment with the case's category rubric (a validation case's
// corrected prism_category), aesthetic with the shared one; the messages are the relay's and the SFT benchmark's
// (grpo/t2i/scoring.mjs). Writes OUT/prism/scores/<case_id>.json per image, and per call the request,
// response and judgement under OUT/prism/evidence; OUT/prism/status.json says what is scored, missing and why.
// A request without a judgement may have been billed: that image is reported as unresolved and not re-sent unless
// --retry-unresolved (the old request record is kept). 429s back off up to 10 times; timeouts, dropped connections and
// 5xx are retried in place up to 6 times, as the relay does; any other error leaves the image unscored and
// reported, never scored as zero. --follow keeps polling until every OUT is fully rendered and judged.
//   node --env-file=.env grpo/t2i/eval/score_prism.mjs runs/eval/sft runs/eval/grpo-ipr [--concurrency 64]
//       [--max-calls N] [--dry-run] [--follow] [--retry-unresolved]
import { readFile, readdir, mkdir, writeFile, rename, stat } from 'node:fs/promises';
import { join, resolve, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import OpenAI from 'openai';
import { withRateLimitRetry, isTransientApiError } from '../api_retry.mjs';
import { sha256, validatePrismResponse, prismMessages, combinePrism } from '../scoring.mjs';

const ROOT = resolve(fileURLToPath(new URL('../../..', import.meta.url)));
const BUNDLE = join(ROOT, 'data/eval');
const args = process.argv.slice(2), valued = ['--concurrency', '--max-calls'];
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const outs = args.filter((a, i) => !a.startsWith('--') && !valued.includes(args[i - 1])).map(p => resolve(p));
// Whole numbers only, as in the relay: "5k" is NaN, and a NaN cap never stops a call, a NaN concurrency starts no workers.
const count = (k, d, min) => {
  if (!args.includes(k)) return d;
  const v = arg(k), n = Number(v);
  if (!Number.isInteger(n) || n < min) throw new Error(`${k} must be a whole number >= ${min}, got ${JSON.stringify(v)}`);
  return n;
};
const concurrency = count('--concurrency', 64, 1), maxCalls = count('--max-calls', Infinity, 0);
const dry = args.includes('--dry-run'), follow = args.includes('--follow'), retryUnresolved = args.includes('--retry-unresolved');
const transientAttempts = 6, transientWaitMs = 15000;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const exists = p => stat(p).then(() => true, e => { if (e.code === 'ENOENT') return false; throw e; });
const json = async p => JSON.parse(await readFile(p, 'utf8'));
const atomic = async (p, v) => { await mkdir(join(p, '..'), { recursive: true }); await writeFile(p + '.part', JSON.stringify(v, null, 2) + '\n'); await rename(p + '.part', p); };

const sums = Object.fromEntries((await readFile(join(BUNDLE, 'SHA256SUMS'), 'utf8')).trim().split('\n').map(l => l.trim().split(/\s+/).reverse()));
const templatesFile = await readFile(join(BUNDLE, 'prism-templates.json'));
const rubricSha = sha256(templatesFile);
if (rubricSha !== sums['prism-templates.json']) throw new Error('prism-templates.json does not match the bundle SHA256SUMS');
const templates = JSON.parse(templatesFile), judge = (await json(join(BUNDLE, 'protocol.json'))).judges.prism;
const client = dry ? null : new OpenAI({ maxRetries: 0, timeout: 120000 });
let calls = 0;

async function survey(out) {
  // Rendered PRISM/validation images of OUT still to judge; GenEval2 rows are another judge's
  const counts = { eligible: 0, scored: 0, no_image: 0 }, tasks = [];
  const files = (await exists(join(out, 'rows'))) ? (await readdir(join(out, 'rows'))).filter(f => f.endsWith('.json')) : [];
  for (const f of files.sort()) {
    const row = await json(join(out, 'rows', f));
    if (row.benchmark === 'geneval2') continue;
    if (!['ok', 'blank'].includes(row.status)) { counts.no_image++; continue; }
    counts.eligible++;
    // A saved score counts only for the image it judged: re-rendering (e.g. a renderer fix) keeps the case_id.
    const saved = join(out, 'prism', 'scores', f);
    if ((await exists(saved)) && (await json(saved)).image_sha256 === row.image_sha256) counts.scored++;
    else tasks.push({ out, row });
  }
  return { out, counts, tasks, rendered: await exists(join(out, 'render-complete.json')) };
}

async function component(out, row, c, image, kind) {
  const stem = join(out, 'prism', 'evidence', `${row.case_id}.${kind}`);
  // Evidence for an earlier image of this case (re-rendered since) is set aside, not reused and not "unresolved".
  if ((await exists(stem + '.request.json')) && (await json(stem + '.request.json')).image_sha256 !== row.image_sha256) {
    const stale = `stale-${Date.now()}`;
    for (const part of ['request', 'response', 'judgement']) {
      if (await exists(`${stem}.${part}.json`)) await rename(`${stem}.${part}.json`, `${stem}.${part}.${stale}.json`);
    }
  }
  if (await exists(stem + '.judgement.json')) return (await json(stem + '.judgement.json')).score;
  // A finished reply the parser refused (e.g. before it read a stray backslash) is parsed again from its saved response,
  // not re-sent: it was billed, and at temperature 0 a resend gives the same text. Still unreadable: unresolved as before.
  if ((await exists(stem + '.request.json')) && (await exists(stem + '.response.json'))) {
    const response = await json(stem + '.response.json');
    if (response.choices?.[0]?.finish_reason === 'stop') {
      try { const score = await saveJudgement(stem, response); calls--; return score; }  // its reserved call was not made
      catch { /* still malformed */ }
    }
  }
  if (await exists(stem + '.request.json')) {
    if (!retryUnresolved) throw Object.assign(new Error(`unresolved earlier request (possibly billed): ${stem}.request.json`), { unresolved: true });
    await rename(stem + '.request.json', `${stem}.request.stale-${Date.now()}.json`);
  }
  const category = c.prism_category ?? c.category;
  const messages = prismMessages(templates, { prompt: c.prompt, category }, kind, image);
  const request = { model: judge.model, messages, max_tokens: judge.max_tokens, temperature: judge.temperature, top_p: judge.top_p, seed: judge.seed, stream: false };
  await atomic(stem + '.request.json', { ...request, messages: '[omitted: bundle rubric + image]', category, prompt: c.prompt,
    image_sha256: row.image_sha256, rubric_sha256: rubricSha, started_at: new Date().toISOString() });
  let response;
  for (let attempt = 1; ; attempt++) {
    try {
      response = await withRateLimitRetry(() => client.chat.completions.create(request),
        { onRateLimit: (e, n) => atomic(`${stem}.rate-limit-${n}.json`, { status: 429, message: e.message, at: new Date().toISOString() }) });
      break;
    } catch (e) {
      if (!isTransientApiError(e) || attempt >= transientAttempts) throw e;
      await atomic(`${stem}.transient-${attempt}.json`, { status: e.status ?? null, message: e.message, at: new Date().toISOString() });
      await sleep(Math.min(240000, transientWaitMs * 2 ** (attempt - 1)));
    }
  }
  await atomic(stem + '.response.json', response);
  if (response.choices[0].finish_reason !== 'stop') throw new Error(`judge did not finish: ${stem}`);
  return saveJudgement(stem, response);
}

async function saveJudgement(stem, response) {
  const parsed = validatePrismResponse(response.choices[0].message.content);
  await atomic(stem + '.judgement.json', { ...parsed, usage: response.usage, response_id: response.id, model: response.model,
    system_fingerprint: response.system_fingerprint });
  return parsed.score;
}

async function judgeImage({ out, row }) {
  const evidence = join(out, 'prism', 'evidence', row.case_id);
  const judged = async k => (await exists(`${evidence}.${k}.judgement.json`)) && (await exists(`${evidence}.${k}.request.json`))
    && (await json(`${evidence}.${k}.request.json`)).image_sha256 === row.image_sha256;
  const need = (await Promise.all(['alignment', 'aesthetic'].map(judged))).filter(x => !x).length;
  if (calls + need > maxCalls) throw Object.assign(new Error(`--max-calls ${maxCalls} reached`), { capped: true });
  calls += need;  // reserved before any await, so concurrent images cannot overshoot the cap
  const c = await json(join(out, 'raw', `${row.case_id}.json`));
  const image = await readFile(join(out, 'images', `${row.case_id}.png`));
  if (sha256(image) !== row.image_sha256) throw new Error(`image hash mismatch: ${join(out, 'images', row.case_id)}.png`);
  const [alignment, aesthetic] = await Promise.all(['alignment', 'aesthetic'].map(k => component(out, row, c, image, k)));
  await atomic(join(out, 'prism', 'scores', `${row.case_id}.json`), { case_id: row.case_id, prompt_id: row.prompt_id, set: row.set,
    benchmark: row.benchmark, category: c.prism_category ?? c.category, family: c.family ?? null, rollout: row.rollout,
    ...combinePrism(alignment, aesthetic), render_status: row.status, image_sha256: row.image_sha256, judge: judge.model,
    rubric_sha256: rubricSha, completed_at: new Date().toISOString() });
}

if (!outs.length) throw new Error('usage: score_prism.mjs <eval OUT dir>... [--concurrency N] [--max-calls N] [--dry-run] [--follow] [--retry-unresolved]');
const failed = new Map();  // case key -> error; not retried within this process
let total = 0;
for (;;) {
  const surveys = await Promise.all(outs.map(survey));
  const tasks = surveys.flatMap(s => s.tasks).filter(t => !failed.has(join(t.out, t.row.case_id)));
  for (const s of surveys) console.log(`${basename(s.out)}: ${s.counts.scored}/${s.counts.eligible} rendered images judged, ${s.tasks.length} to judge, ` +
    `${s.counts.no_image} without an image${s.rendered ? '' : ' (still rendering)'}`);
  if (dry) { console.log(`dry run: about ${2 * tasks.length} judge calls for ${tasks.length} images; nothing sent`); break; }
  let next = 0, done = 0;
  await Promise.all(Array.from({ length: Math.min(concurrency, tasks.length) }, async () => {
    while (next < tasks.length) {
      const t = tasks[next++];
      try { await judgeImage(t); } catch (e) { failed.set(join(t.out, t.row.case_id), e); }
      if (++done % 100 === 0 || done === tasks.length) console.log(`${new Date().toISOString()} ${done}/${tasks.length} images, ${calls} calls this run, ${failed.size} unscored`);
    }
  }));
  total += done;
  const final = await Promise.all(outs.map(survey));
  for (const s of final) {
    const mine = [...failed].filter(([k]) => k.startsWith(s.out + '/')).map(([k, e]) => ({ case_id: basename(k), error: e.message,
      kind: e.unresolved ? 'unresolved' : e.capped ? 'capped' : 'error' }));
    await atomic(join(s.out, 'prism', 'status.json'), { ...s.counts, unscored: mine, rendering_complete: s.rendered,
      complete: s.rendered && s.counts.scored === s.counts.eligible, judge: judge.model, rubric_sha256: rubricSha, updated_at: new Date().toISOString() });
  }
  const finished = final.every(s => s.rendered) && final.every(s => s.tasks.every(t => failed.has(join(t.out, t.row.case_id))));
  if (!follow || finished) break;
  await sleep(30000);
}
for (const [k, e] of [...failed].slice(0, 10)) console.error(`UNSCORED ${k}: ${e.message}`);
if (!dry) console.log(failed.size ? `### ${failed.size} images unscored (see prism/status.json); rerun to retry them` : '### PRISM judging complete for these policies');
process.exitCode = failed.size ? 1 : 0;
