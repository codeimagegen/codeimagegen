"""Resume guard with a documented, narrow escape hatch.

A resume must reproduce the saved run fingerprint exactly.  The one allowed exception is a code amendment:
with an explicit reason, ONLY the hashes of source files may differ.  Arguments, layout, reward config,
versions, FSDP environment, Triton cache, labels and world size must still match, so an amendment can never
hide a hyperparameter or environment change.  Every amendment is kept in the checkpoint config (`amendments`)
and appended to `<output>/amendments.jsonl`.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

IGNORED = {"amendments"}  # history, not part of the comparison


def strip_cli_only(arguments: dict) -> dict:
    """The amendment reason is a launch note, not run configuration."""
    return {k: v for k, v in arguments.items() if k != "amend_resume"}


def _same_place(path):
    """A batch scheduler may put the Triton cache on per-job node-local disk, under a directory named after the job id
    (digits, optionally with a suffix: /local/<job id>/...); the job id is not configuration."""
    return re.sub(r"/[0-9]+(\.[A-Za-z0-9_-]+)?/", "/<job>/", path) if isinstance(path, str) else path


def changed_keys(saved: dict, runtime: dict) -> list[str]:
    keys = (set(saved) | set(runtime)) - IGNORED
    norm = lambda d, k: _same_place(d.get(k)) if k == "triton_cache_dir" else d.get(k)
    return sorted(k for k in keys if norm(saved, k) != norm(runtime, k))


def check_resume(saved: dict, runtime: dict, reason: str | None, resumed_from_step: int, now=time.time) -> list[dict]:
    """Return the amendment history to store in the next checkpoint configs; raise if the resume is not allowed."""
    history = list(saved.get("amendments", []))
    diff = changed_keys(saved, runtime)
    if not diff:
        return history
    if not reason or not reason.strip():
        raise ValueError(f"Run configuration/code changed across resume ({', '.join(diff)}); start a distinct experiment, "
                         "or, if only source files changed, resume with an explicit --amend-resume REASON")
    if diff != ["sources"]:
        raise ValueError("An amendment may change source files only; also differs: "
                         + ", ".join(k for k in diff if k != "sources"))
    old, new = saved["sources"], runtime["sources"]
    changed = {f: [old.get(f), new.get(f)] for f in sorted(set(old) | set(new)) if old.get(f) != new.get(f)}
    entry = dict(reason=reason.strip(), resumed_from_step=resumed_from_step, changed_sources=changed, at=now())
    if not any(h["resumed_from_step"] == resumed_from_step and h["changed_sources"] == changed for h in history):
        history.append(entry)  # re-launching the same amendment from the same checkpoint is not a new amendment
    return history


def record(output: Path, history: list[dict], previous: list[dict]) -> None:
    """Append amendments that are new in this launch to the audit file (never rewrites it)."""
    new = [h for h in history if h not in previous]
    if not new:
        return
    path = Path(output) / "amendments.jsonl"
    with path.open("a") as f:
        for h in new:
            f.write(json.dumps(h, sort_keys=True) + "\n")
        f.flush()
