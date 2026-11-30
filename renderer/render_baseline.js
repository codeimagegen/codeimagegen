// Self-contained renderer: runs the generated `render(stage)` in headless Chrome and screenshots
// the 512x512 stage to PNG. Nothing is injected beyond `loadImage`.
//
// Browsers are meant to be long-lived: launch one per worker and feed it many
// renders via renderInPage (one throwaway tab each). Launching Chrome per image
// is the slow path.
import puppeteer from "puppeteer";
import { writeFile } from "node:fs/promises";

// --disable-dev-shm-usage: Chrome's default /dev/shm is small; parallel
// canvas/WebGL renders exhaust it and the process dies ("Connection closed").
// Rendering is 2D canvas and does not need a GPU.  On the GRPO node the two
// serving GPUs are saturated by vLLM; forcing Chrome's software path prevents
// a browser-launch failure from being misrecorded as a bad rollout.
const LAUNCH_ARGS = ["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"];

// protocolTimeout bounds every DevTools call, including the ones a page's synchronous loop blocks before any render
// wait starts (setContent, evaluate); puppeteer's default is 180 s.
export const launchBrowser = (userDataDir, { protocolTimeout } = {}) => puppeteer.launch({
  args: LAUNCH_ARGS,
  ...(userDataDir ? { userDataDir } : {}),
  ...(protocolTimeout ? { protocolTimeout } : {}),
  ...(process.env.PUPPETEER_EXECUTABLE_PATH ? { executablePath: process.env.PUPPETEER_EXECUTABLE_PATH } : {}),
});

export async function renderInPage(browser, jsCode, outPath, { width = 512, height = 512, libs = [], allowHosts = [], extraSnippet = "", timeoutMs = 60000, deviceScaleFactor = 1 } = {}) {
  const page = await browser.newPage();
  try {
    // deviceScaleFactor 2: the page renders at 2x (programs see devicePixelRatio 2) and the saved image is
    // the whole stage at 1024 px -- always a stage screenshot, since a canvas sized for 1x would save 512.
    await page.setViewport({ width, height, deviceScaleFactor });
    // Every tab acts focused and visible. Chrome shows only the newest of a browser's tabs and hides the rest (15 of
    // 16 opened together, the GRPO worker's concurrency), and a hidden page gets no animation frames: programs that
    // draw in requestAnimationFrame came out blank unless theirs was the newest tab (12 of the 16 blanks in an early
    // run).
    await (await page.createCDPSession()).send("Emulation.setFocusEmulationEnabled", { enabled: true });
    // Pure-JS baseline: the image must be constructed by the generated code, not
    // fetched. Block every network request except inline data: URIs and, when
    // explicitly opted into via allowHosts (for a libs-aware A/B variant), a
    // fixed set of CDN hosts serving real (non-generative) JS libraries.
    await page.setRequestInterception(true);
    page.on("request", (req) => {
      const url = req.url();
      if (url.startsWith("data:")) return req.continue();
      if (allowHosts.length && allowHosts.some((h) => new URL(url).hostname.endsWith(h))) return req.continue();
      req.abort();
    });
    const libTags = libs.map((url) => `<script src="${url}"></script>`).join("\n");
    const program = `
        window.loadImage = (url) => new Promise((resolve, reject) => {
          const img = new Image();
          img.crossOrigin = "anonymous";
          img.onload = () => resolve(img);
          img.onerror = reject;
          img.src = url;
        });
        ${extraSnippet}
        ${jsCode}`;
    const html = `<!doctype html><html><body style="margin:0">
      <div id="stage" style="width:${width}px;height:${height}px;position:relative;overflow:hidden;background:#fff"></div>
      ${libTags}
      <script>
        // Must be its own tag, before the generated code: a SyntaxError kills the
        // whole script block it lives in, so an error hook declared alongside the
        // generated code would never run. Without this, unparseable code leaves
        // both __done and __err unset and waitForFunction burns the full 60s
        // timeout -- which made syntax errors indistinguishable from infinite
        // loops, and cost 60s each instead of 5ms.
        window.__done = false; window.__err = null;
        window.addEventListener("error", (ev) => {
          window.__err = window.__err || String(ev.message || ev.error || "script error");
        });
      </script>
      <script>
        // The generated code goes in through the DOM, not the HTML parser: inline, a "</script" anywhere in it (a
        // string, a comment) ended the tag early and made a valid program a SyntaxError (fp16 step 342). The JSON
        // string has no "<" at all. Inserted here, it still runs at once as a global classic script.
        { const s = document.createElement("script"); s.textContent = ${JSON.stringify(program).replace(/</g, "\\u003c")};
          document.body.appendChild(s); }
      </script>
      <script>
        // render(...) is called synchronously, so a throw here (or a missing
        // render, when the code above failed to parse) escapes before
        // Promise.resolve can attach .catch -- hence the outer try. An error
        // already recorded is kept: a SyntaxError otherwise read "render is not defined".
        try {
          Promise.resolve(render(document.getElementById('stage')))
            .then(() => { window.__done = true; })
            .catch((e) => { window.__err = window.__err || String((e && e.stack) || e); });
        } catch (e) { window.__err = window.__err || String((e && e.stack) || e); }
      </script>
    </body></html>`;
    await page.setContent(html, { waitUntil: "domcontentloaded" });
    await page.waitForFunction("window.__done || window.__err", { timeout: timeoutMs });
    const err = await page.evaluate(() => window.__err);
    if (err) throw new Error(`render() threw: ${err}`);
    // Two animation frames before capture. An animation loop resolves render() having only scheduled
    // requestAnimationFrame(draw), and the canvas path reads the backing store, which no frame precedes. Callbacks run
    // in the order they were requested, so the program's first one has run by then. A hidden page would never get
    // there: that is the renderer's fault, not the program's (an infrastructure error for the worker).
    const visible = await page.evaluate(() => new Promise((resolve) => {
      if (document.visibilityState !== "visible") return resolve(false);
      requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)));
    }));
    if (!visible) throw new Error("Renderer page is hidden: it gets no animation frames");
    // Capture the canvas itself, not the #stage element.
    //
    // #stage is 512x512 with overflow:hidden. A program that sets a 1024x1024
    // backing store for sharpness but never sets the canvas CSS size lays out at
    // 1024px, so an element screenshot keeps only the top-left quadrant -- empty
    // background for a centred subject. That made 298 of checkpoint-1100's 463
    // usable renders look blank (33% "usable" instead of 92.6%), and inside GRPO
    // it would floor the majority of good rollouts as failures.
    //
    // The program is still wrong. `cssMismatch` is returned so callers can keep
    // penalising it -- but the reward should not be blind to an image that exists.
    //
    // The canvas is saved only when it is provably what the page shows: the
    // stage's only element, a 2D canvas at the stage origin covering it, no CSS
    // effects. Transparent pixels are flattened onto the stage's plain background
    // colour. Anything else (more canvases, SVG/DOM layers, CSS backgrounds or
    // filters, WebGL, a hidden or offset canvas) is an opaque #stage screenshot.
    // Saving the first canvas alone dropped those layers and left transparency for
    // the judge to see as black (base: 117 of 1,500 benchmark images >10% transparent).
    //
    // Every image is the stage box, width x height (x deviceScaleFactor). A saved canvas is drawn down to it:
    // its backing store was any size a program chose (1024 for sharpness, 1536, 1024x2560), so judges saw 39% of the
    // SFT policy's eval images at 1024 against ~2% of the RL policies'. A stage screenshot is the box at the stage's
    // origin, not the element, which a program can resize (512x516 seen).
    const shot = await page.evaluate((scale, width, height) => {
      const s = document.getElementById("stage");
      const sr = s.getBoundingClientRect();
      // A program can collapse the stage (e.g. height:100% of an auto-height parent). Save the box the page
      // shows at the stage origin; an element screenshot would throw "Node has 0 height".
      const clip = { x: sr.left, y: sr.top };
      if (sr.width < 1 || sr.height < 1) return { capture: "stage-collapsed", cssMismatch: false, clip };
      const c = s.querySelector("canvas");
      if (!c || !c.width || !c.height) return { capture: "stage", cssMismatch: false, noCanvas: true, clip };
      const r = c.getBoundingClientRect();
      const cssMismatch = c.width !== Math.round(r.width) || c.height !== Math.round(r.height);
      const cs = getComputedStyle(c), ss = getComputedStyle(s);
      const sides = ["Top", "Right", "Bottom", "Left"], corners = ["TopLeft", "TopRight", "BottomRight", "BottomLeft"];
      const plain = (st) => st.filter === "none" && st.opacity === "1" && st.transform === "none" &&
        st.mixBlendMode === "normal" && st.clipPath === "none" && st.maskImage === "none" && st.backdropFilter === "none" &&
        corners.every((k) => st[`border${k}Radius`] === "0px");
      // Padding or a border moves the canvas's pixels off its box; a shadow draws over it (none of these were seen in practice).
      const bare = cs.boxShadow === "none" && sides.every((k) => cs[`padding${k}`] === "0px" && cs[`border${k}Width`] === "0px");
      const alone = s.querySelectorAll("*").length === 1 && ![...s.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      // The canvas fills the saved box, and so does the stage: a smaller stage shows the page around it.
      const covers = Math.abs(r.left - sr.left) < 1 && Math.abs(r.top - sr.top) < 1 && r.width >= width - 1 && r.height >= height - 1 &&
        sr.width >= width - 1 && sr.height >= height - 1;
      // getContext("2d") is null for a WebGL canvas, whose buffer toDataURL may return cleared.
      if (scale !== 1 || !alone || !covers || !bare || !plain(cs) || !plain(ss) || cs.visibility !== "visible" || !c.getContext("2d")) {
        return { capture: "stage", cssMismatch, clip };
      }
      let d;
      try { d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; }
      catch { return { capture: "stage", cssMismatch, clip }; }  // tainted canvas: toDataURL would throw too
      let opaque = true;
      for (let i = 3; i < d.length; i += 4) if (d[i] !== 255) { opaque = false; break; }
      if (!opaque && (ss.backgroundImage !== "none" || cs.backgroundImage !== "none")) return { capture: "stage", cssMismatch, clip };
      // The part of the backing store behind the saved box. With a CSS size the page shows the canvas stretched to it, so
      // that is the box mapped back per axis. Without one, a canvas larger than the box (1024 for sharpness) is
      // rescued: drawn down whole when square, and at one scale otherwise, top-left kept (512x800 was squashed to 512).
      const k = Math.min(c.width / width, c.height / height);
      const [sw, sh] = cssMismatch ? [width * c.width / r.width, height * c.height / r.height] : [width * k, height * k];
      const exact = sw === c.width && sh === c.height && c.width === width && c.height === height;
      if (opaque && exact) return { capture: "canvas", url: c.toDataURL("image/png"), cssMismatch };
      const out = document.createElement("canvas");
      out.width = width; out.height = height;
      const x = out.getContext("2d");
      x.imageSmoothingQuality = "high";
      if (!opaque) {  // what shows through: the page ground, the stage colour, then the canvas's own CSS background
        for (const fill of ["#fff", ss.backgroundColor, cs.backgroundColor]) { x.fillStyle = fill; x.fillRect(0, 0, width, height); }
      }
      x.drawImage(c, 0, 0, sw, sh, 0, 0, width, height);
      const whole = Math.abs(sw - c.width) < 0.5 && Math.abs(sh - c.height) < 0.5;
      return { capture: opaque ? "canvas" : "canvas-flattened", url: out.toDataURL("image/png"), cssMismatch,
               ...(opaque ? {} : { background: ss.backgroundColor }), ...(exact ? {} : { canvasSize: [c.width, c.height] }),
               ...(whole ? {} : { crop: [Math.round(sw), Math.round(sh)] }) };
    }, deviceScaleFactor, width, height);
    if (shot.url) {
      await writeFile(outPath, Buffer.from(shot.url.split(",")[1], "base64"));
    } else {
      // Opaque: Chrome paints the white page ground under a transparent stage.
      await writeFile(outPath, await page.screenshot({ type: "png", clip: { ...shot.clip, width, height } }));
    }
    // capture "stage" with a canvas present is where the old first-canvas rule saved something else.
    return { cssMismatch: shot.cssMismatch, capture: shot.noCanvas ? "stage-no-canvas" : shot.capture,
             ...(shot.background ? { background: shot.background } : {}), ...(shot.canvasSize ? { canvasSize: shot.canvasSize } : {}),
             ...(shot.crop ? { crop: shot.crop } : {}) };
  } finally {
    await page.close().catch(() => {});
  }
}
