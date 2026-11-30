import assert from 'node:assert/strict';
import test from 'node:test';
import { classifyRenderError, runBatch } from '../../renderer/render_worker.mjs';
import { mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('only attributed code errors and execution waits become policy failures', () => {
  assert.equal(classifyRenderError(new Error('render() threw: SyntaxError: bad token')), 'code_error');
  assert.equal(classifyRenderError({ name: 'TimeoutError', message: 'Waiting failed: 60000ms exceeded' }), 'timeout');
  assert.equal(classifyRenderError(new Error("Runtime.callFunctionOn timed out. Increase the 'protocolTimeout' setting")), 'timeout');
  assert.equal(classifyRenderError(new Error("Page.captureScreenshot timed out. Increase the 'protocolTimeout' setting")), 'timeout');
  // A program that collapses its own stage (height:100% under an unsized parent).
  assert.equal(classifyRenderError(new Error('Node has 0 height.')), 'code_error');
  assert.equal(classifyRenderError(new Error('Node has 0 width.')), 'code_error');
  for (const message of ['Target closed', 'ENOENT', 'Protocol error', 'Navigation timeout exceeded', 'Node is detached from document', 'Node has 0 height here']) {
    assert.equal(classifyRenderError(new Error(message)), 'infrastructure_error');
  }
});

test('browser records successful and failing attempts with timings', { skip: !process.env.GRPO_BROWSER_TEST }, async () => {
  const work = await mkdtemp(join(tmpdir(), 'grpo-render-test-'));
  try {
    const codes = [
      `async function render(stage) { const c=document.createElement('canvas'); c.width=512; c.height=512; stage.append(c); const x=c.getContext('2d'); x.fillStyle='#000'; x.fillRect(0,0,512,512); x.fillStyle='#444'; x.fillRect(0,0,256,256); }`,
      `async function render(stage) { throw new Error('intentional fixture'); }`,
      `async function render(stage) { await new Promise(() => {}); }`,
    ];
    const manifest = await Promise.all(codes.map(async (code, i) => {
      const path = join(work, `${i}.js`); await writeFile(path, code); return { code: path };
    }));
    // 100 ms is shorter than ordinary first-page Canvas setup on a fresh A100
    // Chrome profile, and therefore turns a harness-speed artifact into a
    // policy timeout.  This remains far below the production 60 s budget.
    const r = await runBatch(manifest, work, 2, 5000);
    assert.deepEqual(r.rows.map(x => x.status), ['ok', 'code_error', 'timeout']);
    assert.equal(r.rows[2].timeout_control, 'passed');
    assert.ok(r.batch_s > 0 && r.browser_startup_s > 0);
    for (const x of r.rows) assert.ok(x.render_s > 0 && x.queue_s >= 0);
    assert.ok((await readFile(join(work, '0.png'))).length > 100);
  } finally {
    await rm(work, { recursive: true, force: true });
  }
});

test('a synchronous infinite loop costs the render timeout plus 15 s, not 180 s', { skip: !process.env.GRPO_BROWSER_TEST }, async () => {
  const work = await mkdtemp(join(tmpdir(), 'grpo-render-test-'));
  try {
    const codes = [`while (true) {}\nasync function render(stage) {}`, `async function render(stage) { while (true) {} }`,
      `async function render(stage) { const c=document.createElement('canvas'); c.width=c.height=512; stage.append(c); c.getContext('2d').fillRect(0,0,256,256); }`];
    const manifest = await Promise.all(codes.map(async (code, i) => {
      const path = join(work, `${i}.js`); await writeFile(path, code); return { code: path };
    }));
    const r = await runBatch(manifest, work, 3, 2000);  // protocol timeout 17 s
    assert.deepEqual(r.rows.map(x => x.status), ['timeout', 'timeout', 'ok']);
    for (const x of r.rows.slice(0, 2)) { assert.equal(x.timeout_control, 'passed'); assert.ok(x.render_s < 30, `render_s=${x.render_s}`); }
  } finally {
    await rm(work, { recursive: true, force: true });
  }
});
