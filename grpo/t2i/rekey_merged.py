"""Rename a merged text-only policy's weights to the layout its config declares.

The T2I merge (transformers 5.17 on the multimodal Qwen3.8-27B base) writes config `Qwen3_5ForCausalLM` but keeps the
base's `model.language_model.*` names; vLLM and our earlier merged SFT policies expect `model.*`. Tensors are copied unchanged
(checked bitwise per tensor); only names change. Writes OUT with a new SHA256SUMS and REKEY.json naming the source.
  python -m grpo.t2i.rekey_merged --src <merged> --out <new dir>
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

OLD, NEW = "model.language_model.", "model."


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_index(d):
    """The shard index; a single unsharded model.safetensors has none, so build one from its keys."""
    p = d / "model.safetensors.index.json"
    if p.exists():
        return json.loads(p.read_text())
    with safe_open(d / "model.safetensors", "pt") as f:
        return dict(metadata={}, weight_map={k: "model.safetensors" for k in f.keys()})


def rename(key):
    return NEW + key[len(OLD):] if key.startswith(OLD) else key


def rekey(src: Path, out: Path):
    config = json.loads((src / "config.json").read_text())
    if config.get("architectures") != ["Qwen3_5ForCausalLM"]:
        raise ValueError(f"expected a text-only Qwen3_5ForCausalLM config, got {config.get('architectures')}")
    index = load_index(src)
    if not any(k.startswith(OLD) for k in index["weight_map"]):
        raise ValueError("nothing to rename: weights already use the text-only layout")
    if any(k.startswith(("model.visual", "visual.")) for k in index["weight_map"]):
        raise ValueError("vision weights present: this is not a text-only merge")
    renamed = {rename(k): v for k, v in index["weight_map"].items()}
    if len(renamed) != len(index["weight_map"]):
        raise ValueError("renaming would collide two weights")
    tmp = out.with_name(out.name + ".part")
    if out.exists() or tmp.exists():
        raise FileExistsError(out)
    tmp.mkdir(parents=True)
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(src / shard, "pt") as f:
            meta = f.metadata()
            tensors = {rename(k): f.get_tensor(k) for k in f.keys()}
        save_file(tensors, tmp / shard, metadata=meta)
        with safe_open(src / shard, "pt") as a, safe_open(tmp / shard, "pt") as b:
            for k in a.keys():
                x, y = a.get_tensor(k), b.get_tensor(rename(k))
                if x.dtype != y.dtype or x.shape != y.shape or not x.reshape(-1).view(torch.uint8).equal(y.reshape(-1).view(torch.uint8)):
                    raise ValueError(f"tensor changed while renaming: {k}")
        del tensors
    (tmp / "model.safetensors.index.json").write_text(json.dumps(dict(index, weight_map=renamed), indent=2) + "\n")
    for p in src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("model.safetensors.index.json", "SHA256SUMS"):
            shutil.copy2(p, tmp / p.name)
    shards = sorted(p.name for p in tmp.glob("*.safetensors"))
    (tmp / "SHA256SUMS").write_text("".join(f"{sha256(tmp / s)}  {s}\n" for s in shards))
    (tmp / "REKEY.json").write_text(json.dumps(dict(source=str(src), source_shard_sha256={sh: sha256(src / sh) for sh in shards},
        rule=f"{OLD}* -> {NEW}*", renamed=sum(k.startswith(OLD) for k in index["weight_map"]), tensors_bitwise_identical=True), indent=2) + "\n")
    tmp.rename(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rekey(a.src.resolve(), a.out.resolve())
    print("REKEY COMPLETE", a.out)
