// Image-only judge for the T2I GRPO relay (grpo/t2i/relay.mjs --judge image): the code and imagecode judge of
// relay_code.mjs, shown the prompt and the rendered image but not the program, with the same question worded for an
// image (as the image-only judge of our judge comparison). Model, effort, timeout, retries, token cap and bad-reply handling
// are relay_code.mjs's, imported, so the three judges differ only in what they are shown. Its own file so relay_code.mjs,
// whose hash binds code and imagecode runs, is unchanged by it.
//   node --env-file=.env grpo/t2i/relay.mjs --judge image --remote host:/path/to/run/relay --local <dir> [--max-calls 400]
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { sha256 } from './scoring.mjs';
import { judge, effort, maxOutputTokens, parseScore, backoffSend } from './relay_code.mjs';

export { judge, effort, timeoutMs, transient } from './relay_code.mjs';
// Results carry the hash of this file and relay_code.mjs together, since the model, effort, timeout, retries and score
// parsing imported from it are part of this judge; the reward refuses them unless it matches what the trainer recorded
// (reward_server.py JUDGE_FILES). A relay_code.mjs edited under an image run is refused, as it is under code runs.
export const relaySha = sha256(Buffer.concat([await readFile(new URL(import.meta.url)), await readFile(new URL('./relay_code.mjs', import.meta.url))]));
const badReplyAttempts = 3;   // as relay_code.mjs
const SYSTEM = 'You will be shown a text prompt and a 512x512 image. Judge whether the image matches the prompt. Score what is actually visible in the image.';
// relay_code.mjs's IMAGECODE_ASK with "programs" made "images" (no program is shown); a test pins the two together.
const ASK = 'Score harshly, like a strict critic. Most images have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for images that match the prompt almost perfectly. ' +
  'How well does the image match the prompt? Answer with a single integer from 0 (not at all) to 100 (perfectly), and nothing else.';

// ctx: the relay's client, call cap (reserve), retried call (callJudge) and file helpers. image: the PNG's bytes. The
// program is staged (it binds the score to its rollout) but never sent.
export async function judgeOne(ev, req, image, { client, reserve, callJudge, atomic, exists, json }) {
  const stem = join(ev, `${req.index}.score`);
  // A judgement kept from an earlier session is reused only for the same rollout and the same image.
  if (await exists(stem + '.judgement.json')) {
    const j = await json(stem + '.judgement.json');
    if (j.code_sha256 !== req.code_sha256 || j.image_sha256 !== req.image_sha256) throw new Error(`Saved judgement is for a different rollout or image: ${stem}`);
    if (j.input !== 'image') throw new Error(`Saved judgement was made with input ${j.input}: ${stem}`);
    return result(req, j.score, j.relay_sha256);
  }
  if (await exists(stem + '.request.json')) throw new Error(`Unresolved prior judge request (possibly billed): ${stem}`);
  if (typeof req.prompt !== 'string' || !req.prompt.trim()) throw new Error('Judge prompt must be a non-empty string');
  if (!image) throw new Error(`No image for ${stem}`);
  reserve(1);  // before any await, and before the request record exists
  const request = { model: judge, reasoning: { effort, summary: 'detailed' }, max_output_tokens: maxOutputTokens, instructions: SYSTEM,
    input: [{ role: 'user', content: [{ type: 'input_text', text: `Prompt: ${req.prompt}\n\n` },
      { type: 'input_image', image_url: 'data:image/png;base64,' + image.toString('base64'), detail: 'high' }, { type: 'input_text', text: ASK }] }] };
  await atomic(stem + '.request.json', { ...request, input: '[omitted: prompt + image]', code_sha256: req.code_sha256, image_sha256: req.image_sha256,
    judge_input: 'image', strip_comments: false, prompt: req.prompt, started_at: new Date().toISOString() });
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
  await atomic(stem + '.judgement.json', { score, code_sha256: req.code_sha256, image_sha256: req.image_sha256, input: 'image', strip_comments: false,
    relay_sha256: relaySha, usage: response.usage, response_id: response.id, model: response.model });
  return result(req, score, relaySha);
}
const result = (req, score, madeBy) => ({ score, code_sha256: req.code_sha256, image_sha256: req.image_sha256, row_id: req.row_id,
  judge, effort, input: 'image', strip_comments: false, relay_sha256: madeBy ?? null, judged_at: new Date().toISOString() });
