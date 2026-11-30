// grpo/t2i/eval/score_prism.mjs against a local stub of the chat completions API (no network, no spend): saved scores and
// judge evidence count only for the image they judged, so a re-rendered case is judged again.
//   node --test grpo/t2i/tests/score_prism.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir, writeFile, readFile, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

const sha = b => createHash('sha256').update(b).digest('hex');
const CASE = 'val-001-00';

async function setup({ score = 6, status = 200, body = null } = {}) {
  const out = await mkdtemp(join(tmpdir(), 'score-prism-'));
  for (const d of ['rows', 'raw', 'images', 'prism/scores', 'prism/evidence']) await mkdir(join(out, d), { recursive: true });
  const png = Buffer.from('new-image');
  await writeFile(join(out, 'images', `${CASE}.png`), png);
  await writeFile(join(out, 'rows', `${CASE}.json`), JSON.stringify({ case_id: CASE, prompt_id: 'val-001', set: 'validation',
    benchmark: 'validation', rollout: 0, status: 'ok', image_sha256: sha(png) }));
  await writeFile(join(out, 'raw', `${CASE}.json`), JSON.stringify({ prompt: 'a red cube', prism_category: 'composition' }));
  await writeFile(join(out, 'render-complete.json'), '{}');
  let calls = 0;
  const server = http.createServer((req, res) => { calls++; req.resume(); req.on('end', () => {
    res.setHeader('Content-Type', 'application/json');
    res.statusCode = status;
    if (body !== null) return res.end(body);
    res.end(JSON.stringify({ id: 'stub', model: 'gpt-4.1-2025-04-14', usage: { prompt_tokens: 1, completion_tokens: 1 },
      choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify({ score, justification: 'stub' }) } }] }));
  }); });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { out, server, calls: () => calls, port: server.address().port, imageSha: sha(png) };
}

function score(s, extra = []) {
  return new Promise((resolve, reject) => {
    const p = spawn('node', ['grpo/t2i/eval/score_prism.mjs', s.out, ...extra], { stdio: ['ignore', 'ignore', 'pipe'],
      env: { ...process.env, OPENAI_API_KEY: 'test', OPENAI_BASE_URL: `http://127.0.0.1:${s.port}/v1` } });
    let err = '';
    p.stderr.on('data', d => { err += d; });
    p.on('exit', code => (code === 0 ? resolve() : reject(new Error(`score_prism exited ${code}: ${err}`))));
  });
}

async function earlierImage(s, { judged = 3 } = {}) {
  // A score and complete evidence for the image this case had before it was re-rendered.
  await writeFile(join(s.out, 'prism/scores', `${CASE}.json`), JSON.stringify({ case_id: CASE, combined: judged, image_sha256: 'old' }));
  for (const kind of ['alignment', 'aesthetic']) {
    const stem = join(s.out, 'prism/evidence', `${CASE}.${kind}`);
    await writeFile(`${stem}.request.json`, JSON.stringify({ image_sha256: 'old' }));
    await writeFile(`${stem}.response.json`, '{}');
    await writeFile(`${stem}.judgement.json`, JSON.stringify({ score: judged }));
  }
}

test('a re-rendered case is judged again; the earlier evidence is set aside', async () => {
  const s = await setup({ score: 6 });
  try {
    await earlierImage(s);
    await score(s);
    const r = JSON.parse(await readFile(join(s.out, 'prism/scores', `${CASE}.json`), 'utf8'));
    assert.equal(r.image_sha256, s.imageSha); assert.equal(r.combined, 6); assert.equal(s.calls(), 2);
    const kept = (await readdir(join(s.out, 'prism/evidence'))).filter(f => f.includes('.stale-'));
    assert.equal(kept.length, 6);  // request, response, judgement of both components
  } finally { s.server.close(); }
});

test('a score for the current image is kept, with no API call', async () => {
  const s = await setup();
  try {
    await writeFile(join(s.out, 'prism/scores', `${CASE}.json`), JSON.stringify({ case_id: CASE, combined: 4, image_sha256: s.imageSha }));
    await score(s);
    assert.equal(JSON.parse(await readFile(join(s.out, 'prism/scores', `${CASE}.json`), 'utf8')).combined, 4); assert.equal(s.calls(), 0);
  } finally { s.server.close(); }
});

test('judgements for the current image are reused when only the score file is missing', async () => {
  const s = await setup();
  try {
    for (const kind of ['alignment', 'aesthetic']) {
      const stem = join(s.out, 'prism/evidence', `${CASE}.${kind}`);
      await writeFile(`${stem}.request.json`, JSON.stringify({ image_sha256: s.imageSha }));
      await writeFile(`${stem}.judgement.json`, JSON.stringify({ score: 8 }));
    }
    await score(s);
    const r = JSON.parse(await readFile(join(s.out, 'prism/scores', `${CASE}.json`), 'utf8'));
    assert.equal(r.combined, 8); assert.equal(s.calls(), 0);
  } finally { s.server.close(); }
});

// A finished reply for the current image that the parser once refused: request and response saved, no judgement.
async function refusedReply(s, kind, content) {
  const stem = join(s.out, 'prism/evidence', `${CASE}.${kind}`);
  await writeFile(`${stem}.request.json`, JSON.stringify({ image_sha256: s.imageSha }));
  await writeFile(`${stem}.response.json`, JSON.stringify({ id: 'saved', model: 'gpt-4.1-2025-04-14', usage: {},
    choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }));
}

test('a saved reply the parser once refused is parsed again, not re-sent', async () => {
  const s = await setup({ score: 6 });
  try {
    await refusedReply(s, 'alignment', '{\n"justification": "misspelt \'Ma\\intenance\'",\n"score": 2\n}');
    await score(s);
    const r = JSON.parse(await readFile(join(s.out, 'prism/scores', `${CASE}.json`), 'utf8'));
    assert.equal(r.alignment, 2); assert.equal(r.aesthetic, 6); assert.equal(s.calls(), 1);  // only aesthetic was sent
    assert.equal(JSON.parse(await readFile(join(s.out, 'prism/evidence', `${CASE}.alignment.judgement.json`), 'utf8')).response_id, 'saved');
  } finally { s.server.close(); }
});

test('a saved reply that is still unreadable stays unresolved and is not re-sent', async () => {
  const s = await setup({ score: 6 });
  try {
    await refusedReply(s, 'alignment', 'not json');
    await assert.rejects(score(s));
    const status = JSON.parse(await readFile(join(s.out, 'prism/status.json'), 'utf8'));
    assert.equal(status.unscored[0].kind, 'unresolved'); assert.equal(s.calls(), 1);  // aesthetic only
  } finally { s.server.close(); }
});

test('--max-calls and --concurrency must be whole numbers; a bad value stops before any call', async () => {
  for (const extra of [['--max-calls', '5k'], ['--max-calls', '1.5'], ['--max-calls', '-1'], ['--concurrency', '0'],
    ['--concurrency', 'many'], ['--max-calls']]) {
    const s = await setup();
    try {
      await assert.rejects(score(s, extra), /must be a whole number/);
      assert.equal(s.calls(), 0);
    } finally { s.server.close(); }
  }
});

test('whole-number --max-calls and --concurrency are accepted', async () => {
  const s = await setup({ score: 5 });
  try {
    await score(s, ['--max-calls', '2', '--concurrency', '1']);
    assert.equal(JSON.parse(await readFile(join(s.out, 'prism/scores', `${CASE}.json`), 'utf8')).combined, 5); assert.equal(s.calls(), 2);
  } finally { s.server.close(); }
});

test('a 400 or an unreadable reply is not retried', async () => {
  for (const opts of [{ status: 400, body: JSON.stringify({ error: { message: 'bad' } }) }, { body: 'not json' }]) {
    const s = await setup(opts);
    try {
      await assert.rejects(score(s));
      assert.equal(s.calls(), 2);  // one per component, no retries
      assert.deepEqual((await readdir(join(s.out, 'prism/evidence'))).filter(f => f.includes('transient')), []);
    } finally { s.server.close(); }
  }
});
