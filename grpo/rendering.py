"""Render GRPO rollouts with per-attempt timing and explicit failure categories."""
import json
import os
import re
import signal
import subprocess
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grpo.blank import usable

ROOT = Path(__file__).resolve().parents[1]

# The model may wrap its program in a markdown code fence; DANGLING catches a closing fence lost past the token cap.
FENCE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n([\s\S]*?)```")
DANGLING = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n([\s\S]*)$")


def strip_fence(text):
    """Recover the program from a raw completion: the text after the last </think> (reasoning can mention the tag),
    then the first fenced block if there is one, else the text itself."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    m = FENCE.search(text) or DANGLING.search(text)
    return (m.group(1) if m else text).strip()


def gate_image(path, threshold=16.):
    # Missing/corrupt output after an allegedly successful render is an error.
    # Low std alone is not empty: a faint drawing with connected edge structure passes (grpo/blank.py).
    return usable(path, threshold)


SUSPECT = {"timeout", "infrastructure_error"}
CONTROL = """async function render(stage) {
  const c = document.createElement('canvas'); c.width = c.height = 512;
  stage.append(c); const x = c.getContext('2d');
  x.fillStyle = '#18222f'; x.fillRect(0, 0, 512, 512);
}"""
# Waits before re-running a batch after a *genuine* infrastructure failure (browser will not start, or a
# fresh browser cannot render a known-good program). Transient host stalls last minutes, not seconds.
BACKOFF_S = (30, 120, 300)


def _run_worker(manifest, work, concurrency, render_timeout_ms, timeout, log_path):
    with log_path.open("w") as log:
        proc = subprocess.Popen(["node", str(ROOT / "renderer/render_worker.mjs"),
            str(manifest), str(work), str(concurrency), str(render_timeout_ms)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise RuntimeError(f"Render worker batch timeout; inspect {work}")


def _read_report(work):
    try:
        return json.loads((Path(work) / "render-report.json").read_text())
    except (OSError, ValueError):
        return None


def _render_alone(work, i, render_timeout_ms, timeout):
    """Re-render program i by itself in a fresh browser; return (row, genuine_infrastructure_failure).

    A page that never settles can block every page sharing its renderer process, and can take the browser
    down with it: innocent programs then time out and the control render fails.  Only a fresh browser can
    say whose fault that was.  If the program still fails alone and a fresh browser cannot render a known-good
    control either, the infrastructure really is broken; otherwise the program is the culprit.
    """
    alone = Path(work) / f"alone-{i}"
    alone.mkdir(exist_ok=True)
    # A retried batch re-runs a program in the same directory: never read (or copy) an earlier attempt's result.
    for stale in ("render-report.json", "0.png", "control/render-report.json"):
        (alone / stale).unlink(missing_ok=True)
    manifest = alone / "render-input.json"
    manifest.write_text(json.dumps([dict(code=str(Path(work) / f"{i}.js"))]))
    _run_worker(manifest, alone, 1, render_timeout_ms, timeout, alone / "render-worker.log")
    report = _read_report(alone)
    if report is None:
        return None, True  # the worker could not even report: nothing to attribute to the program
    row = dict(report["rows"][0], index=i)
    if row["status"] == "ok" and (alone / "0.png").exists():
        shutil.copyfile(alone / "0.png", Path(work) / f"{i}.png")
    if row["status"] != "infrastructure_error":
        return row, False
    control = alone / "control"
    control.mkdir(exist_ok=True)
    (control / "control.js").write_text(CONTROL)
    (control / "render-input.json").write_text(json.dumps([dict(code=str(control / "control.js"))]))
    _run_worker(control / "render-input.json", control, 1, render_timeout_ms, timeout, control / "render-worker.log")
    control_report = _read_report(control)
    if control_report is not None and control_report["rows"][0]["status"] == "ok":
        return dict(row, status="timeout", browser_crash=True), False  # the program killed its browser
    return row, True


ISOLATION_WORKERS = 4


def _isolate(report, work, render_timeout_ms, timeout):
    """Re-judge every timeout/infrastructure row alone. Returns True if infrastructure is genuinely broken.

    Each program runs in its own fresh browser and directory, so several at once cannot affect each other; one at a
    time, a step with eight hanging programs waited out eight timeouts in a row."""
    broken = False
    suspects = [i for i, row in enumerate(report["rows"]) if row["status"] in SUSPECT]
    with ThreadPoolExecutor(max_workers=ISOLATION_WORKERS) as pool:
        outcomes = list(pool.map(lambda i: _render_alone(work, i, render_timeout_ms, timeout), suspects))
    for i, (alone, infra) in zip(suspects, outcomes):
        row = report["rows"][i]
        if infra:
            broken = True
            continue
        report["rows"][i] = dict(alone, isolation=dict(first_status=row["status"], first_error=row.get("error"),
                                                       alone_status=alone["status"]))
    return broken


def render_batch(texts, directory, concurrency=16, timeout=900, blank_std=16., render_timeout_ms=60000,
                    infrastructure_attempts=4, backoff=BACKOFF_S):
    """Render one generated batch.

    Programs that time out (or whose batch ends in an infrastructure error) are re-judged one at a time in a
    fresh browser before they count: a runaway program otherwise takes its batch-mates down with it (update 126
    of the first GRPO run: one hanging program, four collateral timeouts, one dead browser, run aborted).  Only a
    failure of the infrastructure itself, confirmed by a fresh browser failing a known-good control, is retried
    with backoff and finally aborts.  Each attempt's worker log is kept.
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
    exit_codes = []
    for attempt in range(1, infrastructure_attempts + 1):
        (work / "render-report.json").unlink(missing_ok=True)  # never read a previous attempt's report
        attempt_log = work / f"render-worker-attempt-{attempt}.log"
        rc = _run_worker(manifest, work, concurrency, render_timeout_ms, timeout, attempt_log)
        exit_codes.append(rc)
        # Keep every attempt separately and expose the most recent one at the
        # historical log path used by existing diagnostics.
        shutil.copyfile(attempt_log, work / "render-worker.log")
        report = _read_report(work)  # the worker writes its report before it throws on infrastructure rows
        if report is not None and not _isolate(report, work, render_timeout_ms, timeout):
            if rc == 0 or any(r.get("isolation") for r in report["rows"]):
                report["attempts"], report["worker_exit_codes"] = attempt, exit_codes
                report["isolated_rows"] = sum(1 for r in report["rows"] if r.get("isolation"))
                break
        if attempt < infrastructure_attempts:
            time.sleep(backoff[min(attempt - 1, len(backoff) - 1)])
    else:
        raise RuntimeError(
            f"Render infrastructure failed {infrastructure_attempts} attempts (exit codes {exit_codes}); inspect {work}"
        )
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
