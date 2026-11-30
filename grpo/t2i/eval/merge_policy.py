"""Turn a GRPO LoRA checkpoint into a policy vLLM can serve: merge it into its SFT parent, check it, add the MTP head.

The adapter belongs on the parent it was trained on (the merged SFT policy without its MTP head), not on the raw Qwen weights.
The merge is train/merge_adapter.py (CPU, about 15 min), as for the GRPO starting policy, in --dtype: bfloat16, or
float16 for a run trained with GRPO_PRECISION=fp16, whose weight sync gave vLLM fp16(W + delta). Re-keying runs only if
the merge wrote the multimodal `model.language_model.*` names. The result is then compared with the parent tensor by
tensor: every LoRA-targeted weight must match dtype(W + alpha/r * B @ A) recomputed here in fp32 from the parent cast to
dtype (MERGE.json records how many elements match exactly; more than 25% relative error on the delta aborts), and every
other tensor must be bitwise the parent's, cast to dtype. Writes OUT (no MTP head; MERGE.json names adapter, parent,
dtype and the check) and OUT-mtp (grpo.t2i.add_mtp; the MTP head stays bf16, vLLM casts it to its --dtype).
  python -m grpo.t2i.eval.merge_policy --adapter runs/<run>/checkpoint-250 --parent runs/policies/sft-fp16 \
      --base models/qwen3.8-27b --out runs/policy-<name> [--dtype float16]
"""
import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from grpo.t2i.add_mtp import add_mtp
from grpo.t2i.rekey_merged import OLD, rekey, sha256

ROOT = Path(__file__).resolve().parents[3]
MAX_RELATIVE_ERROR = 0.25


def bitwise_equal(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8))


def check(adapter: Path, parent: Path, out: Path, dtype=torch.bfloat16):
    """Compare OUT with PARENT cast to DTYPE: LoRA-targeted weights against an fp32 recomputation of the merge, the rest
    bitwise."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora") or config.get("fan_in_fan_out"):
        raise ValueError("only plain LoRA (no rsLoRA, DoRA or fan_in_fan_out) is checked here")
    scale = config["lora_alpha"] / config["r"]
    lora = load_file(adapter / "adapter_model.safetensors")
    targets = {k.replace("base_model.model.", "", 1).replace(".lora_A", ""): (lora[k.replace(".lora_A.", ".lora_B.")], lora[k])
               for k in lora if ".lora_A." in k}
    parent_map = json.loads((parent / "model.safetensors.index.json").read_text())["weight_map"]
    out_map = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    if set(parent_map) != set(out_map):
        raise ValueError(f"merged tensor names differ from the parent's: {sorted(set(parent_map) ^ set(out_map))[:5]}")
    if not targets or not set(targets) <= set(parent_map):
        raise ValueError(f"adapter targets weights the parent does not have: {sorted(set(targets) - set(parent_map))[:5]}")
    # The check above says the merge is dtype(W + delta); these say what that rounding kept of delta: update_retained is
    # sum <merged - W, delta> / sum |delta|^2 and rounding_error |merged - (W + delta)| / |delta|, both against the exact
    # fp32 sum, over all targeted weights. bf16 keeps much less than fp16 (bf16 run, step 500: ~64% vs ~99.9%).
    stats = dict(untouched=0, targeted=0, elements=0, exact_elements=0, worst_relative_error=0., scale=scale,
                 update_retained=None, rounding_error=None)
    applied = squared = missed = 0.
    with contextlib.ExitStack() as stack:
        handles = {}

        def get(directory, weight_map, name):
            path = directory / weight_map[name]
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, "pt"))
            return handles[path].get_tensor(name)

        for name in sorted(parent_map):
            w, m = get(parent, parent_map, name).to(dtype), get(out, out_map, name)
            if name not in targets:
                if not bitwise_equal(w, m):
                    raise ValueError(f"{name} changed, but the adapter does not target it")
                stats["untouched"] += 1
                continue
            b, a = targets[name]
            delta = scale * (b.float() @ a.float())
            expected = (w.float() + delta).to(w.dtype)
            if m.dtype != w.dtype or m.shape != w.shape:
                raise ValueError(f"{name}: dtype or shape changed")
            relative = float((m.float() - expected.float()).norm() / delta.norm().clamp_min(1e-30))
            if relative > MAX_RELATIVE_ERROR:
                raise ValueError(f"{name}: merged weight is not W + {scale} * B @ A (relative error {relative:.3f})")
            stats["targeted"] += 1
            stats["elements"] += m.numel()
            stats["exact_elements"] += int((m == expected).sum())
            stats["worst_relative_error"] = max(stats["worst_relative_error"], relative)
            kept = m.float() - w.float()
            applied += float((kept * delta).sum())
            squared += float(delta.square().sum())
            missed += float((kept - delta).square().sum())
    if squared > 0:
        stats["update_retained"], stats["rounding_error"] = applied / squared, (missed / squared) ** .5
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--parent", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True, help="raw Qwen checkpoint that holds the MTP head")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    a = ap.parse_args()
    adapter, parent, base, out = (p.resolve() for p in (a.adapter, a.parent, a.base, a.out))
    raw, mtp = out.with_name(out.name + "-raw"), out.with_name(out.name + "-mtp")
    for p in (raw, out, mtp):
        if p.exists():
            raise FileExistsError(p)
    subprocess.run([sys.executable, str(ROOT / "train/merge_adapter.py"), "--adapter", str(adapter), "--base", str(parent),
                    "--out", str(raw), "--dtype", a.dtype], check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    for name in ("chat_template.jinja", "tokenizer.json"):  # generation applies the parent's chat template
        if not (raw / name).exists():
            shutil.copy2(parent / name, raw / name)
        elif sha256(raw / name) != sha256(parent / name):
            raise ValueError(f"merge wrote a {name} different from the parent's")
    rekeyed = any(k.startswith(OLD) for k in json.loads((raw / "model.safetensors.index.json").read_text())["weight_map"])
    if rekeyed:
        rekey(raw, out)
        shutil.rmtree(raw)
    else:
        (raw / "SHA256SUMS").write_text("".join(f"{sha256(s)}  {s.name}\n" for s in sorted(raw.glob("*.safetensors"))))
        raw.rename(out)
    stats = check(adapter, parent, out, getattr(torch, a.dtype))
    print(f"check: {stats['targeted']} merged weights ({stats['exact_elements'] / stats['elements']:.4%} of elements exactly "
          f"{a.dtype}(W + {stats['scale']:g} * B @ A), worst relative error {stats['worst_relative_error']:.2e}), "
          f"{stats['untouched']} other tensors bitwise unchanged", flush=True)
    if stats["update_retained"] is not None:
        print(f"{a.dtype} rounding kept {stats['update_retained']:.1%} of the LoRA update (error {stats['rounding_error']:.2f} of |delta|)"
              + (": the served policy is not the trained one; fp16 keeps ~99%" if stats["update_retained"] < .95 else ""), flush=True)
    state = adapter / "trainer_state.json"
    (out / "MERGE.json").write_text(json.dumps(dict(
        adapter=str(adapter), adapter_sha256={f: sha256(adapter / f) for f in ("adapter_model.safetensors", "adapter_config.json")},
        step=json.loads(state.read_text())["global_step"] if state.exists() else None,
        parent=str(parent), parent_sha256sums=sha256(parent / "SHA256SUMS"), merge_tool_sha256=sha256(ROOT / "train/merge_adapter.py"),
        dtype=a.dtype, rekeyed=rekeyed, check=stats), indent=2) + "\n")
    add_mtp(out, base, mtp)
    print("POLICY READY", out, mtp)


if __name__ == "__main__":
    main()
