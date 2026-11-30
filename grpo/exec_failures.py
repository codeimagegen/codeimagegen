"""Programs that did not execute, made visible on W&B (per-update table + counters, and the abort reason)."""
from __future__ import annotations

import sys
from pathlib import Path

COLUMNS = ["update", "id", "label", "status", "reward_status", "error", "first_status", "finish_reason",
           "output_tokens", "render_s", "code_path", "code_excerpt"]


def failure_rows(records, scored, step, max_rows=8, excerpt=500):
    """Rows for every program that did not render ok, worst categories first, capped per update.

    `records` are the trainer's render records, `scored` the reward server's rows in the same order.
    A row re-judged in isolation keeps its first (batch) status so a collateral timeout stays visible.
    """
    out = []
    for rec, sc in zip(records, scored, strict=True):
        if rec["status"] == "ok":
            continue
        try:
            code = Path(rec["code"]).read_text()[:excerpt]
        except OSError:
            code = ""
        out.append([step, rec["id"], rec["label"], rec["status"], sc.get("reward_status"),
                    str(rec.get("error") or "")[:300], (rec.get("isolation") or {}).get("first_status"),
                    rec.get("finish_reason"), rec.get("output_tokens"), round(float(rec.get("render_s") or 0), 1),
                    rec["code"], code])
    order = {"timeout": 0, "code_error": 1, "blank": 2}
    out.sort(key=lambda r: order.get(r[3], 3))
    return out[:max_rows]


def _wandb():
    try:
        import wandb
    except ImportError:
        return None
    return wandb if wandb.run is not None else None


def log_table(step, rows):
    """Attach this update's non-executable programs to the next W&B log. Never raises into training."""
    wandb = _wandb()
    if wandb is None or not rows:
        return
    try:
        wandb.log({"exec_failures": wandb.Table(columns=COLUMNS, data=rows)}, commit=False)
    except Exception as exc:  # observability must not kill a 30-hour run
        print(f"[exec_failures] W&B table not logged at update {step}: {exc}", file=sys.stderr)


def log_abort(step, error, attempt_dir):
    """Record why the run died on the W&B run itself, so a crashed run is explained where you look first."""
    wandb = _wandb()
    if wandb is None:
        return
    try:
        wandb.run.summary["abort/update"] = step
        wandb.run.summary["abort/reason"] = str(error)[:500]
        wandb.run.summary["abort/attempt_dir"] = str(attempt_dir)
    except Exception as exc:
        print(f"[exec_failures] W&B abort note not logged: {exc}", file=sys.stderr)
