// Structured render outcomes; unknown/browser failures abort the batch.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { launchBrowser, renderInPage } from './render_baseline.js';

export function classifyRenderError(error) {
  const message = String(error?.message || error);
  if (message.startsWith('render() threw:')) return 'code_error';
  // A completion wait is only provisionally attributable; run the control below
  // before it becomes a policy timeout.
  if (error?.name === 'TimeoutError' && message.startsWith('Waiting failed:')) return 'timeout';
  // Synchronous generated JavaScript can block `setContent`/capture before
  // the completion wait is installed. Puppeteer then surfaces a DevTools
  // protocol timeout rather than `Waiting failed`. It remains provisional:
  // only the known-good control below may attribute it to the program.
  if (/^(Runtime\.callFunctionOn|Page\.captureScreenshot) timed out\./.test(message)) return 'timeout';
  // The program resized the 512x512 stage to nothing (e.g. height:100% under an
  // unsized parent), so there is no element to capture. Provisional like a
  // timeout: the control below must pass before it counts against the program.
  if (/^Node has 0 (height|width)\./.test(message)) return 'code_error';
  return 'infrastructure_error';
}

const CONTROL_RENDER = `async function render(stage) {
  const c = document.createElement('canvas'); c.width = c.height = 512;
  stage.append(c); const x = c.getContext('2d');
  x.fillStyle = '#18222f'; x.fillRect(0, 0, 512, 512);
  x.fillStyle = '#d7e2ea'; x.fillRect(96, 96, 320, 320);
}`;

export async function runBatch(manifest, output, concurrency = 16, renderTimeoutMs = 60000) {
  if (!Number.isInteger(concurrency) || concurrency < 1) throw new Error('Invalid concurrency');
  await mkdir(output, { recursive: true });
  const start = performance.now();
  // A per-batch profile prevents Chrome's singleton files/cache from leaking
  // across Slurm attempts or relying on the capacity-constrained home mount.
  // A launch failure is infrastructure, not a generated-program failure. A
  // fresh profile gets three bounded attempts; persistent failure still aborts
  // the batch and is recorded for diagnosis.
  let browser, launchError;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      // A synchronous infinite loop blocks setContent, outside the render wait: without this it costs 180 s, and
      // again when the program is re-run alone. 15 s over the render timeout leaves room for a slow capture.
      browser = await launchBrowser(join(output, `.chrome-profile-${attempt}`), { protocolTimeout: renderTimeoutMs + 15000 });
      break;
    } catch (error) {
      launchError = error;
      if (attempt < 3) await new Promise(resolve => setTimeout(resolve, 1500 * attempt));
    }
  }
  if (!browser) {
    await writeFile(join(output, 'renderer-infrastructure.json'), JSON.stringify({
      kind: 'browser_launch_failed', attempts: 3, error: String(launchError?.message || launchError),
    }));
    throw launchError;
  }
  const startupS = (performance.now() - start) / 1000;
  const queuedAt = performance.now();
  const results = new Array(manifest.length);
  let cursor = 0;
  try {
    await Promise.all(Array.from({ length: Math.min(concurrency, manifest.length) }, async () => {
      while (cursor < manifest.length) {
        const i = cursor++;
        const row = manifest[i];
        const begin = performance.now();
        const result = { index: i, status: 'ok', queue_s: (begin - queuedAt) / 1000 };
        try {
          const code = await readFile(row.code, 'utf8');
          const r = await renderInPage(browser, code, join(output, `${i}.png`), { timeoutMs: renderTimeoutMs });
          result.css_mismatch = Boolean(r?.cssMismatch);
        } catch (error) {
          result.status = classifyRenderError(error);
          result.error = String(error?.message || error);
          // A page wait can time out because generated code never settles, but
          // also because Chrome is wedged or the renderer lost capacity. Prove
          // the same browser can still execute/capture a known-good program
          // before assigning that timeout to the policy.
          if (result.status === 'timeout' || /^Node has 0 (height|width)\./.test(result.error)) {
            const controlStart = performance.now();
            try {
              await renderInPage(browser, CONTROL_RENDER, join(output, `.control-${i}.png`), {
                timeoutMs: Math.min(renderTimeoutMs, 5000),
              });
              result.timeout_control = 'passed';
            } catch (controlError) {
              result.status = 'infrastructure_error';
              result.timeout_control = `failed: ${String(controlError?.message || controlError)}`;
            }
            result.timeout_control_s = (performance.now() - controlStart) / 1000;
          }
        }
        result.render_s = (performance.now() - begin) / 1000;
        results[i] = result;
      }
    }));
  } finally {
    await browser.close();
  }
  const report = { rows: results, browser_startup_s: startupS,
    batch_s: (performance.now() - start) / 1000, concurrency,
    timing_boundary: 'render_s includes code read, page setup, execution, capture, PNG write and page close' };
  await writeFile(join(output, 'render-report.json'), JSON.stringify(report));
  if (results.some(r => r.status === 'infrastructure_error')) throw new Error('Infrastructure failure; inspect render-report.json');
  return report;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [manifest, output, concurrency, timeout] = process.argv.slice(2);
  const rows = JSON.parse(await readFile(manifest, 'utf8'));
  await runBatch(rows, output, Number(concurrency || 16), Number(timeout || 60000));
}
