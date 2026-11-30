// Render one program file to a PNG with the batch renderer (render_worker.mjs runBatch: same page, timeout and
// timeout control). Exits 1 if the program throws, times out or the browser fails; the reason is printed.
//   node renderer/render_one.mjs program.js out.png [timeout_ms]
import { copyFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { runBatch } from './render_worker.mjs';

export async function renderOne(program, out, timeoutMs = 60000) {
  const work = await mkdtemp(join(tmpdir(), 'render-one-'));
  try {
    let row;
    try { row = (await runBatch([{ code: resolve(program) }], work, 1, timeoutMs)).rows[0]; }
    catch (error) { return { status: 'infrastructure_error', error: String(error?.message || error) }; }
    if (row.status === 'ok') await copyFile(join(work, '0.png'), out);
    return { status: row.status, ...(row.error && { error: row.error }) };
  } finally { await rm(work, { recursive: true, force: true }); }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [program, out, timeout] = process.argv.slice(2);
  if (!program || !out) { console.error('usage: node renderer/render_one.mjs program.js out.png [timeout_ms]'); process.exit(2); }
  const timeoutMs = timeout === undefined ? 60000 : Number(timeout);
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) { console.error(`timeout_ms must be a whole number >= 1, got ${JSON.stringify(timeout)}`); process.exit(2); }
  const r = await renderOne(program, out, timeoutMs);
  if (r.status === 'ok') console.log(`rendered ${out}`);
  else { console.error(`${r.status}: ${r.error ?? ''}`); process.exitCode = 1; }
}
