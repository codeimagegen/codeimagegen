"""Location-independent resume guard, so a run can move between clusters.

The base guard (grpo/amendment.py) compares the saved run fingerprint verbatim, which includes absolute paths.
Here every path is replaced by what it points to before comparing: the policy by its weight checksums (reward
provenance), the prompts by prompts_sha256, the output directory by nothing (it is where, not what), and the
Triton cache is dropped (per-job caches differ on every resume on some clusters). Everything else,
including versions, FSDP environment, layout and world size, must still match exactly. Paths stay recorded in
run-config.json, and every move is appended to <output>/relocations.jsonl.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from grpo import amendment

LOCATION_ARGUMENTS = ("model", "output", "prompts")  # bound by content elsewhere in the fingerprint
RETENTION_ARGUMENTS = ("keep_every",)  # which checkpoints are kept, not how the run trains (older runs lack it)
LOCATION_KEYS = ("triton_cache_dir",)


def reward_identity(config: dict) -> dict:
    """Reward service config minus the policy's location (its checksums stay)."""
    c = copy.deepcopy(config)
    policy = c.get("provenance", {}).get("policy")
    if isinstance(policy, dict):
        policy.pop("path", None)
    return c


def identity(runtime: dict) -> dict:
    r = {k: v for k, v in runtime.items() if k not in LOCATION_KEYS}
    r["arguments"] = {k: v for k, v in runtime.get("arguments", {}).items() if k not in LOCATION_ARGUMENTS + RETENTION_ARGUMENTS}
    if "reward" in r:
        r["reward"] = reward_identity(r["reward"])
    return r


def locations(runtime: dict) -> dict:
    a = runtime.get("arguments", {})
    return dict({k: a.get(k) for k in LOCATION_ARGUMENTS}, triton_cache_dir=runtime.get("triton_cache_dir"),
                policy_path=runtime.get("reward", {}).get("provenance", {}).get("policy", {}).get("path"))


def check_resume(saved: dict, runtime: dict, reason: str | None, resumed_from_step: int, now=time.time):
    """The amendment check on the location-free fingerprints. Returns (amendment history, relocation or None)."""
    history = amendment.check_resume(identity(saved), identity(runtime), reason, resumed_from_step, now)
    before, after = locations(saved), locations(runtime)
    moved = {k: [before[k], after[k]] for k in before if before[k] != after[k]}
    relocation = dict(resumed_from_step=resumed_from_step, changed=moved, at=now()) if moved else None
    return history, relocation


def record_relocation(output: Path, relocation: dict | None) -> None:
    if relocation is None:
        return
    with (Path(output) / "relocations.jsonl").open("a") as f:
        f.write(json.dumps(relocation, sort_keys=True) + "\n")
