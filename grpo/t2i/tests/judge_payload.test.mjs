// The judge requests are pinned byte for byte: with no GRPO_JUDGE_* override, every judge (code, imagecode, image and
// the relay_look.mjs variants) sends exactly the requests the paper's runs sent. The overrides change only the model,
// effort and output-token cap. Spawns node so the judge modules read a controlled environment.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

const ROOT = new URL('../../..', import.meta.url).pathname;
const PROBE = `
import { createHash } from 'node:crypto';
const dir = process.cwd() + '/grpo/t2i/';
const code = await import(dir + 'relay_code.mjs'), image = await import(dir + 'relay_image.mjs'), look = await import(dir + 'relay_look.mjs');
const SRC = "// draws a red apple\\nconst unused = 'the prompt is met';\\nasync function render(stage) {\\n  const c = document.createElement('canvas'); c.width = c.height = 512; stage.appendChild(c);\\n  const x = c.getContext('2d'); /* apple */ x.fillStyle = '#c00'; x.beginPath(); x.arc(256, 256, 120, 0, 7); x.fill();\\n}\\n";
const png = Buffer.from('89504e470d0a1a0a0000000d49484452', 'hex');
const reqs = [];
const ctx = { client: { responses: { create: async r => { reqs.push(r); return { status: 'completed', output_text: '42', usage: {}, id: 'x', model: 'm' }; } } },
  reserve: () => {}, callJudge: async (stem, fn) => fn(), atomic: async () => {}, exists: async () => false, json: async () => ({}) };
const req = { index: 0, prompt: 'a red apple on a table', code_sha256: 'c', image_sha256: 'i', row_id: 'r' };
for (const [input, strip, unused] of [['code', false, false], ['code', true, true], ['imagecode', true, true]]) await code.judgeOne('/ev', req, SRC, ctx, { input, strip, unused, image: png });
await image.judgeOne('/ev', req, png, ctx);
for (const input of ['imagecode-look', 'image-look', 'imagecode-struct', 'image-aesthetics', 'imagecode-aesthetics'])
  await look.judgeOne('/ev', req, SRC, ctx, input.startsWith('image-') ? { input, image: png } : { input, strip: true, unused: true, image: png });
console.log(JSON.stringify({ n: reqs.length, sha256: createHash('sha256').update(JSON.stringify(reqs)).digest('hex'),
  settings: [...new Set(reqs.map(r => JSON.stringify([r.model, r.reasoning, r.max_output_tokens])))] }));
`;
const probe = (env = {}) => {
  const base = Object.fromEntries(Object.entries(process.env).filter(([k]) => !k.startsWith('GRPO_JUDGE_')));
  return JSON.parse(execFileSync('node', ['--input-type=module', '-e', PROBE], { cwd: ROOT, env: { ...base, ...env }, encoding: 'utf8' }));
};

test('with no override the judge requests are byte-identical to the paper runs (pinned hash)', () => {
  const r = probe();
  assert.equal(r.n, 9);
  // Computed from the code the paper's runs used; a change here changes what the judge is sent.
  assert.equal(r.sha256, 'e996fe2424dfc6dda5a0846011bbc9f17c770e194a06355142cccb80bb268a7c');
  assert.deepEqual(r.settings, [JSON.stringify(['gpt-6.1-sol', { effort: 'medium', summary: 'detailed' }, 16000])]);
});

test('the config values of configs/grpo-common.env send the same requests as no override', () => {
  assert.equal(probe({ GRPO_JUDGE_MODEL: 'gpt-6.1-sol', GRPO_JUDGE_EFFORT: 'medium', GRPO_JUDGE_MAX_OUTPUT_TOKENS: '16000' }).sha256,
    probe().sha256);
});

test('GRPO_JUDGE_MODEL, GRPO_JUDGE_EFFORT and GRPO_JUDGE_MAX_OUTPUT_TOKENS change only those fields', () => {
  const r = probe({ GRPO_JUDGE_MODEL: 'other-model', GRPO_JUDGE_EFFORT: 'high', GRPO_JUDGE_MAX_OUTPUT_TOKENS: '2000' });
  assert.equal(r.n, 9); assert.notEqual(r.sha256, probe().sha256);
  assert.deepEqual(r.settings, [JSON.stringify(['other-model', { effort: 'high', summary: 'detailed' }, 2000])]);
});

test('a token cap that is not a whole number is refused at load', () => {
  assert.throws(() => probe({ GRPO_JUDGE_MAX_OUTPUT_TOKENS: '16k' }), /GRPO_JUDGE_MAX_OUTPUT_TOKENS must be a whole number/);
});
