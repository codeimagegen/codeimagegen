"""Render a policy's saved evaluation completions (grpo.t2i.eval.generate) with the repo renderer, as the protocol asks.

grpo.rendering.render_batch as is: 512x512 stage, 60 s per program, a timed-out program re-run once on its own in a
fresh browser, the low-variance flag at pixel std 16 (blank images are kept and scored). Writes OUT/programs/<id>.js,
OUT/images/<id>.png (ok and blank only), OUT/rows/<id>.json (status, error, render time, hashes, token counts) and the
renderer's batch reports under OUT/batches. Completions already rendered are skipped; --follow keeps polling for new
ones while generation is still running and stops once every case in OUT/config.json is rendered. When all are,
OUT/render-complete.json records the status counts.
  venvs/train/bin/python -m grpo.t2i.eval.render --out runs/eval/sft [--follow]
"""
import argparse
from collections import Counter
import json
import shutil
import tempfile
import time
from pathlib import Path

from grpo.rendering import render_batch
from grpo.t2i.eval.cases import BUNDLE, file_sha256
from grpo.t2i.eval.generate import write_json

KEEP = ("case_id", "prompt_id", "set", "benchmark", "rollout", "seed", "finish_reason", "completion_tokens", "prompt_tokens")


def render_pending(out, batch_size, concurrency, rendering):
    done = {p.stem for p in (out / "rows").glob("*.json")}
    pending = sorted(p for p in (out / "raw").glob("*.json") if p.stem not in done)
    for start in range(0, len(pending), batch_size):
        raws = [json.loads(p.read_text()) for p in pending[start:start + batch_size]]
        with tempfile.TemporaryDirectory(prefix="t2i-eval-render-") as tmp:
            report = render_batch([r["text"] for r in raws], Path(tmp), concurrency=concurrency,
                                     blank_std=rendering["low_variance_std"], render_timeout_ms=rendering["timeout_ms"])
            name = raws[0]["case_id"]
            for log in Path(tmp).glob("*.log"):
                shutil.copyfile(log, out / "batches" / f"{name}-{log.name}")
            for raw, row in zip(raws, report["rows"]):
                program = out / "programs" / f"{raw['case_id']}.js"
                shutil.copyfile(row["code"], program)
                record = {k: raw[k] for k in KEEP} | dict(status=row["status"], error=row.get("error"), render_s=row.get("render_s"),
                    pixel_std=row.get("pixel_std"), isolation=row.get("isolation"), program_sha256=file_sha256(program))
                if row["status"] in ("ok", "blank"):
                    image = out / "images" / f"{raw['case_id']}.png"
                    shutil.copyfile(row["image"], image)
                    record["image_sha256"] = file_sha256(image)
                write_json(out / "rows" / f"{raw['case_id']}.json", record)
            write_json(out / "batches" / f"{name}.json", {k: v for k, v in report.items() if k != "rows"}
                       | dict(cases=[r["case_id"] for r in raws], statuses=[r["status"] for r in report["rows"]]))
        print(f"rendered {start + len(raws)}/{len(pending)} pending", flush=True)
    return len(pending)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--concurrency", type=int, help="browser pages at once; default: protocol.json (4)")
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    rendering = json.loads((BUNDLE / "protocol.json").read_text())["rendering_reference"]
    for d in ("programs", "images", "rows", "batches"):
        (out / d).mkdir(parents=True, exist_ok=True)
    while a.follow and not (out / "config.json").exists():  # generation writes it before loading the engine
        time.sleep(10)
    while True:
        render_pending(out, a.batch, a.concurrency or rendering["concurrency"], rendering)
        expected = json.loads((out / "config.json").read_text())["cases"]
        rows = [json.loads(p.read_text()) for p in (out / "rows").glob("*.json")]
        if not a.follow or len(rows) >= expected:
            break
        time.sleep(30)
    summary = dict(rendered=len(rows), expected=expected, statuses=dict(Counter(r["status"] for r in rows)),
                   truncated=sum(r["finish_reason"] == "length" for r in rows), completed_at=time.time())
    if len(rows) == expected:
        write_json(out / "render-complete.json", summary)
    print(f"RENDERED {len(rows)}/{expected} {summary['statuses']} truncated={summary['truncated']}", flush=True)


if __name__ == "__main__":
    main()
