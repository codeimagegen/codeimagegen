// Look-question variants of the judges for the T2I GRPO relay. They complete a 2 x 2 with the existing
// imagecode and combined judges: {one joint call, two calls averaged} x {both judges as trained, code scores alignment
// as trained + image scores look}.
//   --judge imagecode-look   one call shown the program and its render: the code judge's own question, word for word,
//                            for the program, and the look question for the image, weighed equally.
//   --judge combined-look    the code judge (relay_code.mjs, unchanged) and the image judge asked for look only, each
//                            called once; the reward averages the two scores, as combined does.
// Model, effort, timeout, retries, token cap, comment stripping and bad-reply handling are relay_code.mjs's, imported,
// so these differ from the trained judges only in instructions and question. Its own file, so that relay_code.mjs and
// relay_image.mjs, whose hashes bind the main runs, are not changed by it. The questions are those of the offline edit
// test (our offline analysis), character for character; a test pins them.
//   --judge imagecode-struct     one joint call: content (objects, counts, attributes, relations, text) from the program
//                                and the image, plus the look question for the image, under the trained joint instructions.
//   --judge combined-aesthetics  the code judge averaged with an image judge asked for aesthetics, with no "ignore" sentence.
//   --judge imagecode-aesthetics one joint call: imagecode-look with the aesthetics question in place of the look question.
//   node --env-file=.env grpo/t2i/relay.mjs --judge imagecode-look|combined-look|imagecode-struct|combined-aesthetics|imagecode-aesthetics [--strip-comments [--remove-unused]] --remote <dir> --local <dir>
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { sha256 } from './scoring.mjs';
import { judge, effort, maxOutputTokens, parseScore, backoffSend, stripComments, removeUnused } from './relay_code.mjs';

// Results carry the hash of this file and relay_code.mjs together (as relay_image.mjs does): the settings imported from
// it are part of these judges. The reward refuses results whose hash differs (reward_server.py JUDGE_FILES).
export const relaySha = sha256(Buffer.concat([await readFile(new URL(import.meta.url)), await readFile(new URL('./relay_code.mjs', import.meta.url))]));
const badReplyAttempts = 3;   // as relay_code.mjs
const ANSWER = ' Answer with a single integer from 0 (not at all) to 100 (perfectly), and nothing else.';
const LOOK = 'does it have the style, medium, mood, lighting and atmosphere the prompt asks for, and is it well made (composition, colour, detail, no glitches or unfinished areas)?';
// image-look: relay_image.mjs's instructions and framing; only the question sentence differs.
export const LOOK_SYSTEM = 'You will be shown a text prompt and a 512x512 image. Judge whether the image matches the prompt. Score what is actually visible in the image.';
export const LOOK_ASK = 'Score harshly, like a strict critic. Most images have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for images that match the prompt almost perfectly. ' +
  'Judge only the look: does the image have the style, medium, mood, lighting and atmosphere the prompt asks for, and is it well made (composition, colour, detail, no glitches or unfinished areas)? ' +
  'Ignore exact counts and positions. How well does the image do on these?' + ANSWER;
// imagecode-look: the system line only names the inputs. The trained joint line ("score what is actually visible in the
// image") would move alignment onto the image; here alignment is asked of the program in the code judge's own words.
export const DIVISION_SYSTEM = 'You will be shown a text prompt, a JavaScript program and the 512x512 image it drew when executed.';
export const DIVISION_ASK = 'Score harshly, like a strict critic. Most programs have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for programs whose image would match the prompt almost perfectly. ' +
  'Judge two things. Alignment, from the program: how well does the image drawn by this program match the prompt? ' +
  'Look, from the image: ' + LOOK + ' Weigh the two equally. How well does it do on both?' + ANSWER;
// image-aesthetics: the image judge's framing with an aesthetics question that does not tell it to ignore counts
// (offline score-image-aesthetics: it kept the count penalty and noticed look mistakes).
export const AESTHETICS_ASK = 'Score harshly, like a strict critic. Most images have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for images that match the prompt almost perfectly. ' +
  'Judge the aesthetics: is the image visually appealing and well made (composition, colour, lighting, detail, no glitches or unfinished areas)? How good does the image look?' + ANSWER;
// imagecode-struct: the trained joint instructions (relay_code.mjs IMAGECODE_SYSTEM) and framing; the question asks for
// content from the program and the image, and look from the image (offline score-imagecode-split).
export const STRUCT_SYSTEM = 'You will be shown a text prompt, a JavaScript program and the 512x512 image it drew when executed. ' +
  'Judge whether the image matches the prompt. Use the code to identify what each shape is meant to be, but score what is actually visible in the image.';
export const STRUCT_ASK = 'Score harshly, like a strict critic. Most programs have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for programs whose image would match the prompt almost perfectly. ' +
  'Judge two things. Content: from the program and the image, are the requested objects drawn with the exact counts, attributes (colour, material, size, pattern), spatial relations and any requested text? ' +
  'Look: from the image, ' + LOOK + ' Weigh the two equally. How well does the image do on both?' + ANSWER;
// imagecode-aesthetics: imagecode-look's instructions and alignment part; the image part asks the aesthetics question
// (as in our offline analysis).
export const AESTHETICS_JOINT_ASK = 'Score harshly, like a strict critic. Most programs have visible problems, so most should score well below 50; ' +
  'reserve scores above 80 for programs whose image would match the prompt almost perfectly. ' +
  'Judge two things. Alignment, from the program: how well does the image drawn by this program match the prompt? ' +
  'Aesthetics, from the image: is the image visually appealing and well made (composition, colour, lighting, detail, no glitches or unfinished areas)? ' +
  'Weigh the two equally. How well does it do on both?' + ANSWER;
// input -> [shown the program?, instructions, question]
const KINDS = { 'image-look': [false, LOOK_SYSTEM, LOOK_ASK], 'imagecode-look': [true, DIVISION_SYSTEM, DIVISION_ASK],
  'image-aesthetics': [false, LOOK_SYSTEM, AESTHETICS_ASK], 'imagecode-struct': [true, STRUCT_SYSTEM, STRUCT_ASK],
  'imagecode-aesthetics': [true, DIVISION_SYSTEM, AESTHETICS_JOINT_ASK] };

// ctx: the relay's client, call cap (reserve), retried call (callJudge) and file helpers. opts.input: 'image-look' (the
// program is staged, which binds the score to its rollout, but never sent) or 'imagecode-look' (program and image;
// strip: remove comments first; unused: also remove unused code, as relay_code.mjs, needs strip). image: the PNG's bytes.
export async function judgeOne(ev, req, code, { client, reserve, callJudge, atomic, exists, json }, { input, strip = false, unused = false, image = null } = {}) {
  if (!Object.hasOwn(KINDS, input)) throw new Error(`Unknown look judge input: ${input}`);
  const [joint, system, question] = KINDS[input];
  if (!joint && strip) throw new Error(`The ${input} judge has no program to strip`);
  if (unused && !strip) throw new Error('remove-unused needs strip-comments');
  const stem = join(ev, `${req.index}.score`);
  // A judgement kept from an earlier session is reused only for the same rollout, image, input and stripping.
  if (await exists(stem + '.judgement.json')) {
    const j = await json(stem + '.judgement.json');
    if (j.code_sha256 !== req.code_sha256 || j.image_sha256 !== req.image_sha256) throw new Error(`Saved judgement is for a different rollout or image: ${stem}`);
    if (j.input !== input || (j.strip_comments ?? false) !== strip || (j.remove_unused ?? false) !== unused)
      throw new Error(`Saved judgement was made with input ${j.input}, strip ${j.strip_comments}, remove-unused ${j.remove_unused ?? false}: ${stem}`);
    return result(req, j.score, j.relay_sha256, input, strip, unused, joint);
  }
  if (await exists(stem + '.request.json')) throw new Error(`Unresolved prior judge request (possibly billed): ${stem}`);
  if (typeof req.prompt !== 'string' || !req.prompt.trim()) throw new Error('Judge prompt must be a non-empty string');
  if (!image) throw new Error(`No image for ${stem}`);
  reserve(1);  // before any await, and before the request record exists
  const shown = unused ? await removeUnused(code) : joint && strip ? stripComments(code) : { code, stripped: false };
  const head = `Prompt: ${req.prompt}\n\n` + (joint ? `Program:\n\`\`\`javascript\n${shown.code}\n\`\`\`\n\n` : '');
  const request = { model: judge, reasoning: { effort, summary: 'detailed' }, max_output_tokens: maxOutputTokens, instructions: system,
    input: [{ role: 'user', content: [{ type: 'input_text', text: head },
      { type: 'input_image', image_url: 'data:image/png;base64,' + image.toString('base64'), detail: 'high' }, { type: 'input_text', text: question }] }] };
  await atomic(stem + '.request.json', { ...request, input: joint ? '[omitted: prompt + program + image]' : '[omitted: prompt + image]', code_sha256: req.code_sha256,
    image_sha256: req.image_sha256, judge_input: input, strip_comments: strip, comments_stripped: shown.stripped, ...(joint && { remove_unused: unused }), ...(unused && { unused_removed: shown.unused_removed }), prompt: req.prompt, started_at: new Date().toISOString() });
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
  await atomic(stem + '.judgement.json', { score, code_sha256: req.code_sha256, image_sha256: req.image_sha256, input, strip_comments: strip, ...(joint && { remove_unused: unused }),
    relay_sha256: relaySha, usage: response.usage, response_id: response.id, model: response.model });
  return result(req, score, relaySha, input, strip, unused, joint);
}
// remove_unused only for the joint judges, which read the program (the reward records it for them, not the image-only ones)
const result = (req, score, madeBy, input, strip, unused, joint) => ({ score, code_sha256: req.code_sha256, image_sha256: req.image_sha256, row_id: req.row_id,
  judge, effort, input, strip_comments: strip, ...(joint && { remove_unused: unused }), relay_sha256: madeBy ?? null, judged_at: new Date().toISOString() });
