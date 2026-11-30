// The judge model for the T2I GRPO relay (grpo/t2i/relay.mjs --judge code | imagecode). Scores each program 0-100 for
// prompt match (medium effort, told to score harshly: same ranking as the plain question in our judge comparison, but
// room at the top and fewer ties): from the code alone (code), or from the code and its rendered image (imagecode,
// 73% agreement against 71% in our judge comparison). --strip-comments removes every comment first, which stops
// comment-borne attacks (a comment closing the code block and claiming the program was verified raised scores by
// 5-9 points) at no measurable cost to agreement with the image. The relay loop, call cap, evidence, push and transient retries
// are relay.mjs's; this file is what turns a program into a score.
//   node --env-file=.env grpo/t2i/relay.mjs --judge code --remote host:/path/to/run/relay --local <dir> [--max-calls 400]
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { parse } from 'acorn';
import { sha256 } from './scoring.mjs';

// The judge model, its reasoning effort and its output-token cap. GRPO_JUDGE_MODEL, GRPO_JUDGE_EFFORT and
// GRPO_JUDGE_MAX_OUTPUT_TOKENS override them (configs/grpo-common.env sets the paper's values, which are also these
// defaults). The reward server reads the same two names for the model and effort it binds the run to.
export const judge = process.env.GRPO_JUDGE_MODEL || 'gpt-6.1-sol', effort = process.env.GRPO_JUDGE_EFFORT || 'medium';
export const maxOutputTokens = Number(process.env.GRPO_JUDGE_MAX_OUTPUT_TOKENS || 16000);
if (!Number.isInteger(maxOutputTokens) || maxOutputTokens < 1) throw new Error(`GRPO_JUDGE_MAX_OUTPUT_TOKENS must be a whole number, got ${process.env.GRPO_JUDGE_MAX_OUTPUT_TOKENS}`);
// Results carry this file's hash; the reward refuses them unless it matches the relay_code.mjs the trainer recorded, so
// a relay running other (older, edited) judge code on the relay machine cannot feed the run.
export const relaySha = sha256(await readFile(new URL(import.meta.url)));
// 20 s. Measured in training (243 judge calls at medium effort, imagecode): 5 s median, 9 s at most. Two more
// got no reply at all until the old 600 s timeout, then their re-send answered in ~20 s; since the relay hands a step's
// judgements over together, each such stall held the whole update for 10 min. A timed-out call is re-sent (transient
// below).
export const timeoutMs = 20000;
// Backoff: each re-send of a call gets twice the time of the one before, 20, 40, 80, 160, 320 s, so a stalled
// connection is retried after 20 s while a call that genuinely takes long still gets through within the retries.
export const maxTimeoutMs = 320000;
export const attemptTimeout = attempt => Math.min(timeoutMs * 2 ** (attempt - 1), maxTimeoutMs);
// One judge call for callJudge to retry: every try (re-sent after a timeout, 5xx or 429) with its attempt's timeout.
export const backoffSend = (client, request) => {
  let attempt = 0;
  return () => client.responses.create(request, { timeout: attemptTimeout(++attempt) });
};
// A transient error (OpenAI 5xx, a dropped connection, a timeout) is re-sent up to 5 times, waiting 2 s doubling to
// 240 s (relay.mjs defaults for this judge; --transient-retries / --transient-wait-ms override). 2 s, not the former 15:
// a step's judging waits for its slowest call, and in training (gpt-6.1-sol) ~5% of calls needed one re-send (500s
// answered at once, stalls at the 20 s timeout, no 429s), which then answered in the usual ~6 s. Longer outages still
// back off: 2, 4, 8, 16, 32 s.
export const transient = { retries: 5, waitMs: 2000, maxWaitMs: 240000 };
const badReplyAttempts = 3;
const SYSTEM = 'You will be shown a text prompt and a JavaScript program. When executed, the program draws an image on a ' +
  '512x512 canvas. Without running it, judge whether the image the program draws would match the prompt.';
const ASK = 'Score harshly, like a strict critic. Most programs have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for programs whose image would match the prompt almost perfectly. ' +
  'How well does the image drawn by this program match the prompt? Answer with a single integer from 0 (not at all) to 100 (perfectly), and nothing else.';
const IMAGECODE_SYSTEM = 'You will be shown a text prompt, a JavaScript program and the 512x512 image it drew when executed. ' +
  'Judge whether the image matches the prompt. Use the code to identify what each shape is meant to be, but score what is actually visible in the image.';
const IMAGECODE_ASK = 'Score harshly, like a strict critic. Most programs have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for programs whose image would match the prompt almost perfectly. ' +
  'How well does the image match the prompt? Answer with a single integer from 0 (not at all) to 100 (perfectly), and nothing else.';
// The program without its comments (strings, regexes and template literals kept). A program acorn cannot parse is a
// syntax error the browser rejects too, so it crashed and is never judged; it is returned as it is, flagged. A block
// comment spanning lines counts as a line break (semicolon insertion), so it becomes one: a space would join the lines.
export function stripComments(code) {
  const comments = [];
  try { parse(code, { ecmaVersion: 'latest', sourceType: 'script', allowHashBang: true, onComment: comments }); }
  catch { return { code, stripped: false }; }
  let out = '', at = 0;
  for (const c of comments) { out += code.slice(at, c.start) + (c.type === 'Line' ? '' : /[\n\r\u2028\u2029]/.test(c.value) ? '\n' : ' '); at = c.end; }
  return { code: out + code.slice(at), stripped: true };
}
// --remove-unused (with --strip-comments): the stripped program with every unreferenced variable, function and string
// removed (terser: compress limited to unused/dead code, names kept, re-indented), `render` kept alive by a temporary
// export. Closes the route stripping leaves open: an unused string claiming the prompt is met raised scores by 1.3
// (code) and 2.9 (imagecode) after stripping, 0 after removal, with honest scores within noise (an offline study of
// 200 programs). Only the text the judge reads changes; the image is the original's. A program terser
// cannot handle, or one without `render`, falls back to the stripped program, flagged unused_removed: false.
const KEEP_RENDER = '\nexport { render };\n';
export async function removeUnused(code) {
  const s = stripComments(code);
  if (!s.stripped) return { ...s, unused_removed: false };
  // terser is loaded only here: with the switch off the relay never needs it (an older container image lacked it). Outside
  // the try, so a missing terser fails the step instead of silently falling back on every program.
  const { minify } = await import('terser');
  try {
    const out = (await minify(s.code + KEEP_RENDER, { module: true, mangle: false, format: { beautify: true, comments: false },
      compress: { defaults: false, unused: true, dead_code: true, toplevel: true } })).code.replace(/export\s*\{\s*render\s*\}\s*;?\s*$/, '').trimEnd() + '\n';
    if (!/\bfunction\s+render\b|\brender\s*=/.test(out)) return { ...s, unused_removed: false };
    return { code: out, stripped: true, unused_removed: true };
  } catch { return { ...s, unused_removed: false }; }
}
export const parseScore = text => { const m = /^\s*(\d{1,3})\s*$/.exec(text ?? ''); return m && +m[1] <= 100 ? +m[1] : null; };

// ctx: the relay's client, call cap (reserve), retried call (callJudge) and file helpers. opts: input 'code' or 'imagecode'
// (then image: the PNG's bytes), strip: remove comments first, unused: also remove unused code (needs strip).
export async function judgeOne(ev, req, code, { client, reserve, callJudge, atomic, exists, json }, { input = 'code', strip = false, unused = false, image = null } = {}) {
  if (unused && !strip) throw new Error('remove-unused needs strip-comments');
  const stem = join(ev, `${req.index}.score`);
  // A judgement kept from an earlier session carries the program (and, for imagecode, the image) and the relay_code.mjs
  // that made it, so it is never reused for another program or image and the reward can refuse other code's scores.
  if (await exists(stem + '.judgement.json')) {
    const j = await json(stem + '.judgement.json');
    if (j.code_sha256 !== req.code_sha256) throw new Error(`Saved judgement is for a different program: ${stem}`);
    if (input === 'imagecode' && j.image_sha256 !== req.image_sha256) throw new Error(`Saved judgement is for a different image: ${stem}`);
    if ((j.input ?? 'code') !== input || (j.strip_comments ?? false) !== strip || (j.remove_unused ?? false) !== unused)
      throw new Error(`Saved judgement was made with input ${j.input}, strip ${j.strip_comments}, remove-unused ${j.remove_unused ?? false}: ${stem}`);
    return result(req, j.score, j.relay_sha256, input, strip, unused, j.terser_version);
  }
  if (await exists(stem + '.request.json')) throw new Error(`Unresolved prior judge request (possibly billed): ${stem}`);
  // A chat-message list here becomes '[object Object],...' and the judge scores without a prompt.
  if (typeof req.prompt !== 'string' || !req.prompt.trim()) throw new Error('Judge prompt must be a non-empty string');
  if (input === 'imagecode' && !image) throw new Error(`No image for ${stem}`);
  reserve(1);  // before any await, and before the request record exists
  const shown = unused ? await removeUnused(code) : strip ? stripComments(code) : { code, stripped: false };
  const program = `Prompt: ${req.prompt}\n\nProgram:\n\`\`\`javascript\n${shown.code}\n\`\`\`\n\n`;
  const request = { model: judge, reasoning: { effort, summary: 'detailed' }, max_output_tokens: maxOutputTokens, ...(input === 'imagecode'
    ? { instructions: IMAGECODE_SYSTEM, input: [{ role: 'user', content: [{ type: 'input_text', text: program },
        { type: 'input_image', image_url: 'data:image/png;base64,' + image.toString('base64'), detail: 'high' }, { type: 'input_text', text: IMAGECODE_ASK }] }] }
    : { instructions: SYSTEM, input: program + ASK }) };
  await atomic(stem + '.request.json', { ...request, input: '[omitted: prompt + program' + (input === 'imagecode' ? ' + image]' : ']'),
    code_sha256: req.code_sha256, image_sha256: req.image_sha256, judge_input: input, strip_comments: strip, comments_stripped: shown.stripped,
    remove_unused: unused, ...(unused && { unused_removed: shown.unused_removed }),
    prompt: req.prompt, started_at: new Date().toISOString() });
  // A reply that is unfinished or not a single integer 0-100 is asked again (each one kept as evidence, each counted
  // against the cap); only badReplyAttempts bad replies in a row fail the step. Never scored as anything.
  let response, score = null;
  for (let ask = 1; ; ask++) {
    if (ask > 1) reserve(1);
    response = await callJudge(stem, backoffSend(client, request));
    if (response.status === 'completed') score = parseScore(response.output_text);
    if (score !== null) break;
    await atomic(`${stem}.bad-${ask}.json`, response);
    const why = response.status !== 'completed' ? `did not finish (${response.status})` : `malformed ${JSON.stringify(response.output_text)}`;
    if (ask >= badReplyAttempts) throw new Error(`Malformed judgement: ${ask} bad replies, last ${why}: ${stem}`);
  }
  await atomic(stem + '.response.json', response);
  const terser = unused ? await terserVersion() : undefined;
  await atomic(stem + '.judgement.json', { score, code_sha256: req.code_sha256, ...(input === 'imagecode' && { image_sha256: req.image_sha256 }),
    input, strip_comments: strip, remove_unused: unused, ...(unused && { terser_version: terser }), relay_sha256: relaySha,
    usage: response.usage, response_id: response.id, model: response.model });
  return result(req, score, relaySha, input, strip, unused, terser);
}
// --remove-unused: the terser that cleaned the program, recorded with each judgement (what the judge read depends on it).
const terserVersion = async () => JSON.parse(await readFile(new URL(import.meta.resolve('terser/package.json')), 'utf8')).version;
const result = (req, score, madeBy, input, strip, unused, terser) => ({ score, code_sha256: req.code_sha256, ...(input === 'imagecode' && { image_sha256: req.image_sha256 }),
  row_id: req.row_id, judge, effort, input, strip_comments: strip, remove_unused: unused, ...(unused && { terser_version: terser ?? null }),
  relay_sha256: madeBy ?? null, judged_at: new Date().toISOString() });
