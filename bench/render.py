"""Render one policy's DPG-Bench and WISE completions the way the paper's images were rendered.

Input: a grpo.t2i.eval.generate OUT directory (OUT/raw/<case_id>.json, sets dpg and wise), or any folder of programs
named <id>.js (dpg-NNNN-00, wise-NNNN-00). Renderer: bench/renderer_libs (the paper run's renderer). Scripts,
stylesheets and fonts load from any host; images, media, fetch, XHR and JSON modules are blocked. 60 s per program,
512 px, 8 pages at once, 64-program batches. Blank gate: flat RGB std < 16 (status blank; the image is kept and scored).
Writes <arms>/<bench>/<arm>/{programs/<id>.js, images/<id>.png, rows/<id>.json}; a rerun skips rendered cases.
  venvs/eval/bin/python bench/render.py runs/eval/<policy> <arm> [--bench dpg,wise] [--arms runs/bench]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.renderer_libs.rendering import render_batch  # noqa: E402

TYPES = ("script", "stylesheet", "font")


def completions(src):
    """The completions to render: generate.py raw records, or programs <id>.js as if they were completions."""
    if (src / "raw").is_dir():
        return [json.loads(p.read_text()) for p in sorted((src / "raw").glob("*.json"))]
    out = []
    for p in sorted(src.glob("*.js")):
        i = p.stem
        bench = "dpg" if i.startswith("dpg-") else "wise" if i.startswith("wise-") else None
        if bench is None:
            raise SystemExit(f"{p}: not a dpg-NNNN-00 or wise-NNNN-00 program")
        pid = i[:-3] if i.endswith("-00") else i
        out.append(dict(case_id=f"{pid}-00", prompt_id=pid, benchmark=bench, text=p.read_text(),
                        finish_reason=None, completion_tokens=None, prompt_tokens=None))
    return out


def row_for(r, o, arm, sha):
    return dict(id=r["case_id"], prompt_id=r["prompt_id"], rollout=0, arm=arm, status=o["status"], error=o.get("error"),
                finish_reason=r["finish_reason"], completion_tokens=r["completion_tokens"], prompt_tokens=r["prompt_tokens"],
                render_s=o.get("render_s"), pixel_std=o.get("pixel_std"), image_sha256=sha, allow_types=list(TYPES),
                timeout_ms=60000, device_scale=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("arm")
    ap.add_argument("--bench", default="dpg,wise")
    ap.add_argument("--arms", type=Path, default=ROOT / "runs/bench")
    a = ap.parse_args(argv)
    raws = completions(a.src)
    os.environ["RENDER_DEVICE_SCALE"] = "1"  # the worker reads it; DPG and WISE images are 512 px
    for bench in a.bench.split(","):
        dest = a.arms / bench / a.arm
        for d in ("images", "programs", "rows"):
            (dest / d).mkdir(parents=True, exist_ok=True)
        todo = [r for r in raws if r["benchmark"] == bench and not (dest / "rows" / f"{r['case_id']}.json").exists()]
        count = Counter()
        for s in range(0, len(todo), 64):
            batch = todo[s:s + 64]
            with tempfile.TemporaryDirectory(prefix="bench-render-") as tmp:
                rows = render_batch([r["text"] for r in batch], Path(tmp), concurrency=8, render_timeout_ms=60000,
                                       allow_types=TYPES)["rows"]
                for r, o in zip(batch, rows):
                    i = r["case_id"]
                    shutil.copyfile(o["code"], dest / "programs" / f"{i}.js")
                    sha = None
                    if o["status"] in ("ok", "blank"):
                        shutil.copyfile(o["image"], dest / "images" / f"{i}.png")
                        sha = hashlib.sha256((dest / "images" / f"{i}.png").read_bytes()).hexdigest()
                    (dest / "rows" / f"{i}.json").write_text(json.dumps(row_for(r, o, a.arm, sha), indent=1))
                    count[o["status"]] += 1
            print(f"{bench} {s + len(batch)}/{len(todo)} {dict(count)}", flush=True)
        print(f"{bench} done -> {dest} {dict(count)}", flush=True)


if __name__ == "__main__":
    main()
