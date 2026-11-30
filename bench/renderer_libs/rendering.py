"""The renderer the paper's DPG-Bench and WISE images were made with, kept as it ran: this file and the two
JavaScript files next to it. Not the repo renderer (grpo/rendering.py, renderer/): this one loads scripts, stylesheets
and fonts from any host when asked (allow_types), and gates blank images on flat RGB std only. Changes from the run's
copy: the paths (the worker is next to this file), strip_fence imported from grpo.rendering (the same code) and a
reference to a file not shipped removed from render_baseline.js's header comment.
Render GRPO rollouts with per-attempt timing and explicit failure categories."""
import json
import os
import signal
import subprocess
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from grpo.rendering import strip_fence

HERE = Path(__file__).resolve().parent


def gate_image(path, threshold=16.):
    # Missing/corrupt output after an allegedly successful render is an error.
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    value = float(pixels.std())
    return value >= threshold, value


def render_batch(texts, directory, concurrency=16, timeout=900, blank_std=16., render_timeout_ms=60000,
                    infrastructure_attempts=3, allow_types=()):
    """Render one generated batch.

    Browser startup is cluster infrastructure, not a property of a rollout.
    Retry the *whole worker* a bounded number of times on that boundary, while
    retaining each worker log.  Individual program errors remain rows in the
    final report and are never retried as infrastructure failures.
    """
    if infrastructure_attempts < 1:
        raise ValueError("infrastructure_attempts must be positive")
    work = Path(directory).resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, text in enumerate(texts):
        path = work / f"{i}.js"
        path.write_text(strip_fence(text))
        rows.append(dict(code=str(path)))
    manifest = work / "render-input.json"
    manifest.write_text(json.dumps(rows))
    begin = time.perf_counter()
    rc = None
    for attempt in range(1, infrastructure_attempts + 1):
        attempt_log = work / f"render-worker-attempt-{attempt}.log"
        with attempt_log.open("w") as log:
            proc = subprocess.Popen(["node", str(HERE / "render_worker.mjs"),
                str(manifest), str(work), str(concurrency), str(render_timeout_ms)] + ([','.join(allow_types)] if allow_types else []),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=HERE)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise RuntimeError(f"Render worker batch timeout; inspect {work}")
        # Keep every attempt separately and expose the most recent one at the
        # historical log path used by existing diagnostics.
        shutil.copyfile(attempt_log, work / "render-worker.log")
        if rc == 0:
            break
        if attempt < infrastructure_attempts:
            time.sleep(attempt)
    if rc:
        raise RuntimeError(
            f"Render worker exited {rc} after {infrastructure_attempts} infrastructure attempts; inspect {work}"
        )
    report = json.loads((work / "render-report.json").read_text())
    if len(report["rows"]) != len(texts):
        raise RuntimeError("Renderer lost rollout records")
    for i, row in enumerate(report["rows"]):
        if row["index"] != i or row["status"] not in {"ok", "code_error", "timeout"}:
            raise RuntimeError("Invalid renderer record")
        row.update(code=str(work / f"{i}.js"), image=str(work / f"{i}.png"))
        gate_start = time.perf_counter()
        if row["status"] == "ok":
            ok, std = gate_image(row["image"], blank_std)
            row.update(status="ok" if ok else "blank", pixel_std=std)
        row["gate_s"] = time.perf_counter() - gate_start
    report["total_with_gate_s"] = time.perf_counter() - begin
    return report
