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

export const launchBrowser = (userDataDir) => puppeteer.launch({
  args: LAUNCH_ARGS,
  ...(userDataDir ? { userDataDir } : {}),
  ...(process.env.PUPPETEER_EXECUTABLE_PATH ? { executablePath: process.env.PUPPETEER_EXECUTABLE_PATH } : {}),
});

export async function renderInPage(browser, jsCode, outPath, { width = 512, height = 512, libs = [], allowHosts = [], allowTypes = [], extraSnippet = "", timeoutMs = 60000, deviceScaleFactor = 1 } = {}) {
  const page = await browser.newPage();
  try {
    // deviceScaleFactor 2: the page renders at 2x (programs see devicePixelRatio 2) and the saved image is
    // the whole stage at 1024 px -- always a stage screenshot, since a canvas sized for 1x would save 512.
    await page.setViewport({ width, height, deviceScaleFactor });
    // Pure-JS baseline: the image must be constructed by the generated code, not
    // fetched. Block every network request except inline data: URIs and, when
    // explicitly opted into via allowHosts (for a libs-aware A/B variant), a
    // fixed set of CDN hosts serving real (non-generative) JS libraries.
    await page.setRequestInterception(true);
    page.on("request", (req) => {
      const url = req.url();
      if (url.startsWith("data:")) return req.continue();
      if (allowHosts.length && allowHosts.some((h) => new URL(url).hostname.endsWith(h))) return req.continue();
      // allowTypes: scripts, stylesheets and fonts load from any host, as in renderer/render_baseline.js.
      if (allowTypes.length && allowTypes.includes(req.resourceType())) return req.continue();
      req.abort();
    });
    const libTags = libs.map((url) => `<script src="${url}"></script>`).join("\n");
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
        window.loadImage = (url) => new Promise((resolve, reject) => {
          const img = new Image();
          img.crossOrigin = "anonymous";
          img.onload = () => resolve(img);
          img.onerror = reject;
          img.src = url;
        });
        ${extraSnippet}
        ${jsCode}
      </script>
      <script>
        // render(...) is called synchronously, so a throw here (or a missing
        // render, when the code above failed to parse) escapes before
        // Promise.resolve can attach .catch -- hence the outer try.
        try {
          Promise.resolve(render(document.getElementById('stage')))
            .then(() => { window.__done = true; })
            .catch((e) => { window.__err = String((e && e.stack) || e); });
        } catch (e) { window.__err = String((e && e.stack) || e); }
      </script>
    </body></html>`;
    await page.setContent(html, { waitUntil: "domcontentloaded" });
    await page.waitForFunction("window.__done || window.__err", { timeout: timeoutMs });
    const err = await page.evaluate(() => window.__err);
    if (err) throw new Error(`render() threw: ${err}`);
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
    const shot = await page.evaluate((scale) => {
      const s = document.getElementById("stage");
      const sr = s.getBoundingClientRect();
      // A program can collapse the stage (e.g. height:100% of an auto-height parent). Save the box the page
      // shows at the stage origin; an element screenshot would throw "Node has 0 height".
      if (sr.width < 1 || sr.height < 1) return { capture: "stage-collapsed", cssMismatch: false, clip: { x: sr.left, y: sr.top } };
      const c = s.querySelector("canvas");
      if (!c || !c.width || !c.height) return { capture: "stage", cssMismatch: false, noCanvas: true };
      const r = c.getBoundingClientRect();
      const cssMismatch = c.width !== Math.round(r.width) || c.height !== Math.round(r.height);
      const cs = getComputedStyle(c), ss = getComputedStyle(s);
      const plain = (st) => st.filter === "none" && st.opacity === "1" && st.transform === "none" &&
        st.mixBlendMode === "normal" && st.clipPath === "none" && st.maskImage === "none" && st.backdropFilter === "none";
      const alone = s.querySelectorAll("*").length === 1 && ![...s.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      const covers = Math.abs(r.left - sr.left) < 1 && Math.abs(r.top - sr.top) < 1 && r.width >= sr.width - 1 && r.height >= sr.height - 1;
      // getContext("2d") is null for a WebGL canvas, whose buffer toDataURL may return cleared.
      if (scale !== 1 || !alone || !covers || !plain(cs) || !plain(ss) || cs.visibility !== "visible" || !c.getContext("2d")) {
        return { capture: "stage", cssMismatch };
      }
      let d;
      try { d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; }
      catch { return { capture: "stage", cssMismatch }; }  // tainted canvas: toDataURL would throw too
      let opaque = true;
      for (let i = 3; i < d.length; i += 4) if (d[i] !== 255) { opaque = false; break; }
      if (opaque) return { capture: "canvas", url: c.toDataURL("image/png"), cssMismatch };
      if (ss.backgroundImage !== "none") return { capture: "stage", cssMismatch };
      const flat = document.createElement("canvas");
      flat.width = c.width; flat.height = c.height;
      const x = flat.getContext("2d");
      x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);  // body/page ground behind the stage
      x.fillStyle = ss.backgroundColor; x.fillRect(0, 0, c.width, c.height);
      x.drawImage(c, 0, 0);
      return { capture: "canvas-flattened", url: flat.toDataURL("image/png"), cssMismatch, background: ss.backgroundColor };
    }, deviceScaleFactor);
    if (shot.url) {
      await writeFile(outPath, Buffer.from(shot.url.split(",")[1], "base64"));
    } else if (shot.clip) {
      await writeFile(outPath, await page.screenshot({ type: "png", clip: { ...shot.clip, width, height } }));
    } else {
      // Opaque: Chrome paints the white page ground under a transparent stage.
      await writeFile(outPath, await (await page.$("#stage")).screenshot({ type: "png" }));
    }
    // capture "stage" with a canvas present is where the old first-canvas rule saved something else.
    return { cssMismatch: shot.cssMismatch, capture: shot.noCanvas ? "stage-no-canvas" : shot.capture, ...(shot.background ? { background: shot.background } : {}) };
  } finally {
    await page.close().catch(() => {});
  }
}
