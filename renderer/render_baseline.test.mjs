// Capture rule of renderInPage: the canvas is saved only when it is what the page shows; otherwise an
// opaque #stage screenshot. Both directions are tested: legitimate single-canvas renders (incl. the
// oversized-backing rescue) must keep the canvas path; layered, transparent, hidden or styled ones must not.
//   node --test renderer/render_baseline.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { launchBrowser, renderInPage } from "./render_baseline.js";

const browser = await launchBrowser();
const dir = await mkdtemp(join(tmpdir(), "capture-test-"));
test.after(() => browser.close());

// Decode the saved PNG in the browser: size, alpha range and sampled pixels.
async function inspect(path, points) {
  const url = "data:image/png;base64," + (await readFile(path)).toString("base64");
  const page = await browser.newPage();
  try {
    return await page.evaluate(async (url, points) => {
      const img = new Image(); img.src = url; await img.decode();
      const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
      const x = c.getContext("2d"); x.drawImage(img, 0, 0);
      const d = x.getImageData(0, 0, c.width, c.height).data;
      let minAlpha = 255; for (let i = 3; i < d.length; i += 4) minAlpha = Math.min(minAlpha, d[i]);
      const px = points.map(([u, v]) => { const i = (v * c.width + u) * 4; return [d[i], d[i + 1], d[i + 2]]; });
      return { width: c.width, height: c.height, minAlpha, px };
    }, url, points);
  } finally { await page.close(); }
}

let n = 0;
async function render(code, points, opts = {}) {
  const out = join(dir, `${n++}.png`);
  const r = await renderInPage(browser, code, out, { timeoutMs: 10000, ...opts });
  return { ...r, ...(await inspect(out, points)) };
}
const near = (a, b, tol = 8) => a.every((v, i) => Math.abs(v - b[i]) <= tol);
const canvas = (w, h, css, draw) => `function render(stage) {
  const c = document.createElement('canvas'); c.width = ${w}; c.height = ${h}; ${css}
  stage.appendChild(c); const x = c.getContext('2d'); ${draw} }`;

test("opaque single canvas keeps the canvas path", async () => {
  const r = await render(canvas(512, 512, "", "x.fillStyle='#f4f4f2'; x.fillRect(0,0,512,512); x.fillStyle='#e8e8e6'; x.fillRect(200,200,100,100);"), [[10, 10], [250, 250]]);
  assert.equal(r.capture, "canvas"); assert.equal(r.cssMismatch, false);
  assert.ok(near(r.px[0], [244, 244, 242], 1) && near(r.px[1], [232, 232, 230], 1));  // low contrast survives untouched
});

test("hi-DPI canvas (1024 backing, 512 CSS) keeps the canvas path, drawn down to the 512 stage", async () => {
  const r = await render(canvas(1024, 1024, "c.style.width='512px'; c.style.height='512px';", "x.fillStyle='#123456'; x.fillRect(0,0,1024,1024);"), [[300, 300]]);
  assert.equal(r.capture, "canvas"); assert.equal(r.cssMismatch, true); assert.equal(r.width, 512); assert.deepEqual(r.canvasSize, [1024, 1024]);
  assert.ok(near(r.px[0], [0x12, 0x34, 0x56], 1));
});

test("oversized canvas with no CSS size is still rescued (centre subject kept), at 512", async () => {
  const r = await render(canvas(1024, 1024, "", "x.fillStyle='#fff'; x.fillRect(0,0,1024,1024); x.fillStyle='#c00'; x.fillRect(412,412,200,200);"), [[256, 256], [100, 100]]);
  assert.equal(r.capture, "canvas"); assert.equal(r.cssMismatch, false); assert.equal(r.width, 512);  // laid out at 1024: backing = CSS, as before
  assert.ok(near(r.px[0], [204, 0, 0], 1) && near(r.px[1], [255, 255, 255], 1));
});

// The saved size used to follow the program's canvas (1024, 1536, 1024x2560) or a resized stage (512x516): judges
// saw different resolutions for different policies. Every image is now the 512 stage box.
test("every capture path saves exactly the 512x512 stage box", async () => {
  const cases = [
    canvas(1536, 1536, "c.style.width='512px'; c.style.height='512px';", "x.fillStyle='#2a7'; x.fillRect(0,0,1536,1536);"),
    canvas(1024, 2560, "c.style.width='512px'; c.style.height='512px';", "x.fillStyle='#2a7'; x.fillRect(0,0,1024,2560);"),
    canvas(1024, 1024, "c.style.width='512px'; c.style.height='512px';", "x.fillStyle='rgba(34,170,119,0.5)'; x.fillRect(0,0,1024,1024);"),  // flattened
    `function render(stage) { stage.style.height = '516px'; stage.style.width = '600px'; stage.style.background = '#2a7'; }`,  // resized stage
    `function render(stage) { stage.innerHTML = '<svg width="512" height="512"><rect width="512" height="512" fill="#2a7"/></svg>'; }`,
  ];
  for (const code of cases) {
    const r = await render(code, [[256, 256]]);
    assert.deepEqual([r.width, r.height], [512, 512], `${r.capture}: ${r.width}x${r.height}`);
    assert.equal(r.minAlpha, 255);
  }
});

test("transparent canvas over a plain stage colour is flattened onto it, not black", async () => {
  const r = await render(`function render(stage) { stage.style.background = '#00aa00';
    const c = document.createElement('canvas'); c.width = 512; c.height = 512; stage.appendChild(c);
    const x = c.getContext('2d'); x.fillStyle = '#c00'; x.fillRect(200,200,100,100); }`, [[10, 10], [250, 250]]);
  assert.equal(r.capture, "canvas-flattened"); assert.equal(r.minAlpha, 255);
  assert.ok(near(r.px[0], [0, 170, 0], 1) && near(r.px[1], [204, 0, 0], 1));
});

test("transparent canvas on the default stage is flattened onto white", async () => {
  const r = await render(canvas(512, 512, "", "x.fillStyle='#c00'; x.fillRect(200,200,100,100);"), [[10, 10]]);
  assert.equal(r.capture, "canvas-flattened"); assert.ok(near(r.px[0], [255, 255, 255], 1));
});

test("transparent canvas over a CSS gradient stage is a stage screenshot showing the gradient", async () => {
  const r = await render(`function render(stage) { stage.style.background = 'linear-gradient(#3399ff, #3399ff 50%, #e8c890 50%)';
    const c = document.createElement('canvas'); c.width = 512; c.height = 512; stage.appendChild(c);
    c.getContext('2d').fillRect(240,240,32,32); }`, [[10, 10], [10, 500]]);
  assert.equal(r.capture, "stage"); assert.equal(r.minAlpha, 255);
  assert.ok(near(r.px[0], [0x33, 0x99, 0xff]) && near(r.px[1], [0xe8, 0xc8, 0x90]));
});

test("several canvases: later layers are captured", async () => {
  const r = await render(`function render(stage) {
    for (const [i, col] of [[0, '#ffffff'], [1, '#0000cc']]) { const c = document.createElement('canvas'); c.width = 512; c.height = 512;
      c.style.position = 'absolute'; c.style.left = '0'; c.style.top = '0'; stage.appendChild(c); const x = c.getContext('2d');
      x.fillStyle = col; if (i === 0) x.fillRect(0,0,512,512); else x.fillRect(200,200,100,100); } }`, [[250, 250], [10, 10]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [0, 0, 204]) && near(r.px[1], [255, 255, 255]));
});

test("DOM text over a canvas is captured", async () => {
  const r = await render(`function render(stage) { const c = document.createElement('canvas'); c.width = 512; c.height = 512;
    stage.appendChild(c); const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0,0,512,512);
    const d = document.createElement('div'); d.style.cssText = 'position:absolute;left:0;top:0;width:100px;height:100px;background:#d0a000';
    stage.appendChild(d); }`, [[50, 50]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [0xd0, 0xa0, 0]));
});

test("a hidden canvas is not saved: the page shows nothing", async () => {
  const r = await render(canvas(512, 512, "c.style.display='none';", "x.fillStyle='#c00'; x.fillRect(0,0,512,512);"), [[250, 250]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [255, 255, 255]));
});

test("a canvas smaller than the stage is captured with its surroundings", async () => {
  const r = await render(`function render(stage) { stage.style.background = '#222';
    const c = document.createElement('canvas'); c.width = 256; c.height = 256; c.style.cssText = 'position:absolute;left:128px;top:128px';
    stage.appendChild(c); const x = c.getContext('2d'); x.fillStyle = '#eee'; x.fillRect(0,0,256,256); }`, [[10, 10], [256, 256]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [0x22, 0x22, 0x22]) && near(r.px[1], [0xee, 0xee, 0xee]));
});

test("a CSS filter on the canvas is captured", async () => {
  const r = await render(canvas(512, 512, "c.style.filter='invert(1)';", "x.fillStyle='#000'; x.fillRect(0,0,512,512);"), [[250, 250]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [255, 255, 255]));
});

test("SVG-only renders are a stage screenshot", async () => {
  const r = await render(`function render(stage) { stage.innerHTML = '<svg width="512" height="512"><rect width="512" height="512" fill="#5a2d82"/></svg>'; }`, [[250, 250]]);
  assert.equal(r.capture, "stage-no-canvas"); assert.equal(r.cssMismatch, false); assert.ok(near(r.px[0], [0x5a, 0x2d, 0x82]));
});

test("deviceScaleFactor 2 saves the whole stage at 1024 px, even for a single opaque 1x canvas", async () => {
  const r = await render(canvas(512, 512, "", "x.fillStyle='#123456'; x.fillRect(0,0,512,512); x.fillStyle='#c00'; x.fillRect(0,0,256,512);"), [[100, 500], [900, 500]], { deviceScaleFactor: 2 });
  assert.equal(r.capture, "stage"); assert.equal(r.width, 1024); assert.equal(r.minAlpha, 255);
  assert.ok(near(r.px[0], [204, 0, 0]) && near(r.px[1], [0x12, 0x34, 0x56]));
});

test("deviceScaleFactor 2: programs see devicePixelRatio 2 and a DPR-aware canvas keeps full detail", async () => {
  const r = await render(`function render(stage) { const d = window.devicePixelRatio; const c = document.createElement('canvas');
    c.width = 512 * d; c.height = 512 * d; c.style.width = '512px'; c.style.height = '512px'; stage.appendChild(c);
    const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#000'; x.fillRect(511, 0, 1, 1024); }`,
    [[511, 10], [513, 10]], { deviceScaleFactor: 2 });
  assert.equal(r.width, 1024); assert.ok(near(r.px[0], [0, 0, 0]) && near(r.px[1], [255, 255, 255]));  // a 1-device-pixel line survives
});

// GenOlympiad 166061 died on this: `stage.style.height = '100%'` collapses the stage to 0 px, and the
// element screenshot threw "Node has 0 height", which the worker counted as infrastructure and aborted.
// The page shows nothing in the stage box, so that is what is saved (an empty image, a model failure).
test("a stage collapsed to 0 height saves the 512 box the page shows (here empty), not an error", async () => {
  const code = `function render(stage) { stage.style.height = '100%'; stage.style.overflow = 'hidden'; stage.style.background = '#000';
    const c = document.createElement('canvas'); c.width = 512; c.height = 512; c.style.cssText = 'position:absolute;top:0;left:0';
    stage.appendChild(c); const x = c.getContext('2d'); x.fillStyle = '#c00'; x.fillRect(0,0,512,512); }`;
  for (const dsf of [1, 2]) {
    const r = await render(code, [[250, 250]], { deviceScaleFactor: dsf });
    assert.equal(r.capture, "stage-collapsed"); assert.equal(r.width, 512 * dsf); assert.equal(r.minAlpha, 255);
    assert.ok(near(r.px[0], [255, 255, 255]));
  }
});

test("a collapsed stage whose content overflows visibly is captured as the page shows it", async () => {
  const r = await render(`function render(stage) { stage.style.height = '0px'; stage.style.overflow = 'visible';
    const d = document.createElement('div'); d.style.cssText = 'position:absolute;top:0;left:0;width:512px;height:512px;background:#2a7';
    stage.appendChild(d); }`, [[250, 250]], { deviceScaleFactor: 2 });
  assert.equal(r.capture, "stage-collapsed"); assert.equal(r.width, 1024); assert.ok(near(r.px[0], [0x22, 0xaa, 0x77]));
});

// In an early run, 12 of 16 blanks were animation loops. render() schedules requestAnimationFrame(draw) and returns; the
// canvas was read before any frame ran, and with 16 renders at once (the GRPO worker) all but the newest tab were hidden
// and got no frames at all.
test("animation loops drawing only in requestAnimationFrame are captured, 16 at once", async () => {
  const code = `function render(stage) {
    const c = document.createElement('canvas'); c.width = 512; c.height = 512; stage.appendChild(c);
    const x = c.getContext('2d');
    function draw() { x.fillStyle = '#c00'; x.fillRect(0, 0, 512, 512); requestAnimationFrame(draw); }
    requestAnimationFrame(draw); }`;
  const results = await Promise.all(Array.from({ length: 16 }, () => render(code, [[250, 250]])));
  results.forEach((r, i) => { assert.equal(r.capture, "canvas"); assert.ok(near(r.px[0], [204, 0, 0]), `render ${i}: ${r.px[0]}`); });
});

// fp16 step 342 row 13: a "</script>" inside a string ended the inline <script> and a valid program was a code error.
test("a program containing </script> in strings and comments runs", async () => {
  const r = await render(`// draws "</script>" as text, see </script> above
    const TAG = "</script><script>window.__err = 'injected'</script>";
    function render(stage) { const c = document.createElement('canvas'); c.width = 512; c.height = 512; stage.appendChild(c);
      const x = c.getContext('2d'); x.fillStyle = TAG.length > 0 ? '#2a7' : '#000'; x.fillRect(0, 0, 512, 512); }`, [[250, 250]]);
  assert.equal(r.capture, "canvas"); assert.ok(near(r.px[0], [0x22, 0xaa, 0x77]));
});

test("the generated code still runs as a global script: top-level const render and helpers", async () => {
  const r = await render(`const COLOR = '#123456';
    const render = async (stage) => { const c = document.createElement('canvas'); c.width = 512; c.height = 512;
      stage.appendChild(c); const x = c.getContext('2d'); x.fillStyle = COLOR; x.fillRect(0, 0, 512, 512); };`, [[250, 250]]);
  assert.ok(near(r.px[0], [0x12, 0x34, 0x56]));
});

// 92 of the bf16 run's 188 code errors read "render is not defined": the runner's catch replaced the SyntaxError.
test("a syntax error is reported as itself, not as the missing render it causes", async () => {
  await assert.rejects(render(`function render(stage) { const x = ; }`, [[0, 0]]),
    (e) => /SyntaxError/.test(e.message) && !/render is not defined/.test(e.message));
});

test("an error thrown by render is still reported", async () => {
  await assert.rejects(render(`async function render(stage) { await null; throw new Error('boom'); }`, [[0, 0]]),
    (e) => /render\(\) threw: Error: boom/.test(e.message));
});

// The saved box must be what the page shows behind it, also for non-square and styled canvases.
test("a tall canvas with no CSS size keeps its top 512 rows, not squashed", async () => {
  const r = await render(canvas(512, 800, "", "x.fillStyle='#000'; x.fillRect(0,0,512,800); x.fillStyle='#0c0'; x.beginPath(); x.arc(256,256,60,0,7); x.fill();"), [[256, 256], [256, 210], [256, 150]]);
  assert.equal(r.capture, "canvas"); assert.deepEqual(r.crop, [512, 512]);
  assert.ok(near(r.px[0], [0, 204, 0], 2) && near(r.px[1], [0, 204, 0], 2) && near(r.px[2], [0, 0, 0], 2));  // squashed to 0.64 the circle sat at y~164
});

test("an oversized tall canvas with no CSS size is drawn down at one scale", async () => {
  const r = await render(canvas(1024, 2560, "", "x.fillStyle='#fff'; x.fillRect(0,0,1024,2560); x.fillStyle='#c00'; x.fillRect(412,412,200,200);"), [[256, 256], [256, 100]]);
  assert.equal(r.capture, "canvas"); assert.deepEqual(r.crop, [1024, 1024]); assert.deepEqual(r.canvasSize, [1024, 2560]);
  assert.ok(near(r.px[0], [204, 0, 0], 2) && near(r.px[1], [255, 255, 255], 2));
});

test("a canvas stretched by its CSS size is saved as the page shows it", async () => {
  const r = await render(canvas(512, 512, "c.style.width='512px'; c.style.height='1024px';", "x.fillStyle='#fff'; x.fillRect(0,0,512,512); x.fillStyle='#00c'; x.fillRect(0,0,512,128);"), [[256, 200], [256, 300]]);
  assert.equal(r.capture, "canvas"); assert.deepEqual(r.crop, [512, 256]);
  assert.ok(near(r.px[0], [0, 0, 204], 2) && near(r.px[1], [255, 255, 255], 2));  // rows 0-128 of the canvas fill the top half
});

test("a transparent canvas is flattened onto its own CSS background colour", async () => {
  const r = await render(canvas(512, 512, "c.style.cssText='width:512px;height:512px;display:block;background:#071514';", "x.fillStyle='#ff0'; x.fillRect(240,240,32,32);"), [[50, 50], [256, 256]]);
  assert.equal(r.capture, "canvas-flattened");
  assert.ok(near(r.px[0], [7, 21, 20], 2) && near(r.px[1], [255, 255, 0], 2));
});

test("rounded corners, padding or a stage smaller than the box are a stage screenshot", async () => {
  const red = "x.fillStyle='#c00'; x.fillRect(0,0,512,512);";
  let r = await render(canvas(512, 512, "c.style.cssText='display:block;border-radius:64px';", red), [[2, 2], [256, 256]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [255, 255, 255], 8) && near(r.px[1], [204, 0, 0], 2));
  r = await render(canvas(512, 512, "c.style.cssText='display:block;padding:20px;box-sizing:border-box;width:512px;height:512px';", red), [[5, 5], [256, 256]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [255, 255, 255], 2) && near(r.px[1], [204, 0, 0], 2));
  r = await render(canvas(400, 400, "stage.style.width='400px'; stage.style.height='400px'; c.style.display='block';", red), [[200, 200], [450, 450]]);
  assert.equal(r.capture, "stage"); assert.ok(near(r.px[0], [204, 0, 0], 2) && near(r.px[1], [255, 255, 255], 2));
});
