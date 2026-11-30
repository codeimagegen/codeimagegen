"""Shared GRPO helpers: content hashes, atomic JSON writes, summary stats, checkpoint binding. No torch or network."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".json-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    return dict(n=len(a), mean=float(a.mean()), std=float(a.std()),
                median=float(np.median(a)), p90=float(np.percentile(a, 90)))


def checkpoint_binding(directory):
    """Bind reward state to the saved policy and trainer progress, not just a name."""
    d = Path(directory)
    required = ["trainer_state.json", "adapter_model.safetensors", "adapter_config.json", "run-config.json"]
    for name in required:
        if not (d / name).is_file():
            raise ValueError(f"Incomplete trainer checkpoint: {name}")
    files = sorted(p for p in d.rglob("*") if p.is_file()
                   and p.name not in {"reward-state.npz", "run-complete.json"}
                   and not p.name.startswith("."))
    if not any("optim" in str(p.relative_to(d)).lower() for p in files):
        raise ValueError("Checkpoint is missing optimizer state")
    if not any(p.name.startswith("rng_state") for p in files):
        raise ValueError("Checkpoint is missing RNG state")
    return {str(p.relative_to(d)): file_hash(p) for p in files}

