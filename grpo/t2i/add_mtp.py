"""Add the base model's multi-token-prediction (MTP) head to a re-keyed merged policy, for vLLM speculative decoding.

The merge loads the base with AutoModelForCausalLM, which drops the `mtp.*` weights; LoRA never touches them, so the
base's head is the right draft. vLLM rejection-samples every drafted token against the policy, so sampling and logprobs
are the policy's either way; the head only sets how many drafts are accepted. Policy shards are hard-linked (copied if
OUT is on another filesystem), the MTP tensors go to one extra shard (checked bitwise against the base), and OUT gets a
new SHA256SUMS and MTP.json naming both sources.
  python -m grpo.t2i.add_mtp --src runs/policy --base models/qwen3.8-27b --out runs/policy-mtp
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from grpo.t2i.rekey_merged import sha256

PREFIX, SHARD = "mtp.", "model-mtp.safetensors"


def add_mtp(src: Path, base: Path, out: Path):
    config = json.loads((src / "config.json").read_text())
    if config.get("architectures") != ["Qwen3_5ForCausalLM"] or not config.get("mtp_num_hidden_layers"):
        raise ValueError("expected a text-only Qwen3_5ForCausalLM config that declares mtp_num_hidden_layers")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    if any(k.startswith(PREFIX) for k in index["weight_map"]):
        raise ValueError("policy already has MTP weights")
    if any(k.startswith("model.language_model.") for k in index["weight_map"]):
        raise ValueError("policy is not re-keyed yet: run grpo.t2i.rekey_merged first")
    base_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(k for k in base_map if k.startswith(PREFIX))
    if not keys:
        raise ValueError(f"no {PREFIX}* weights in {base}")
    tmp = out.with_name(out.name + ".part")
    if out.exists() or tmp.exists():
        raise FileExistsError(out)
    tmp.mkdir(parents=True)
    for p in src.iterdir():
        if p.name in ("model.safetensors.index.json", "SHA256SUMS") or not p.is_file():
            continue
        if p.name.endswith(".safetensors"):
            try:
                os.link(p, tmp / p.name)
            except OSError:
                shutil.copy2(p, tmp / p.name)
        else:
            shutil.copy2(p, tmp / p.name)
    tensors = {}
    for shard in sorted({base_map[k] for k in keys}):
        with safe_open(base / shard, "pt") as f:
            tensors.update({k: f.get_tensor(k) for k in keys if base_map[k] == shard})
    save_file(tensors, tmp / SHARD, metadata={"format": "pt"})
    with safe_open(tmp / SHARD, "pt") as f:
        for k, x in tensors.items():
            y = f.get_tensor(k)
            if x.dtype != y.dtype or x.shape != y.shape or not x.reshape(-1).view(torch.uint8).equal(y.reshape(-1).view(torch.uint8)):
                raise ValueError(f"MTP tensor changed while copying: {k}")
    weight_map = dict(index["weight_map"], **{k: SHARD for k in keys})
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(index, weight_map=weight_map), indent=2) + "\n")
    shards = sorted(p.name for p in tmp.glob("*.safetensors"))
    (tmp / "SHA256SUMS").write_text("".join(f"{sha256(tmp / s)}  {s}\n" for s in shards))
    (tmp / "MTP.json").write_text(json.dumps(dict(source=str(src), source_sha256sums=sha256(src / "SHA256SUMS"),
        base=str(base), base_shard_sha256={s: sha256(base / s) for s in sorted({base_map[k] for k in keys})},
        tensors=keys, tensors_bitwise_identical=True), indent=2) + "\n")
    tmp.rename(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    add_mtp(a.src.resolve(), a.base.resolve(), a.out.resolve())
    print("MTP ADDED", a.out)
