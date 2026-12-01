"""Merge a LoRA adapter into the base weights and save a standalone model.

vLLM's runtime LoRA proved unreliable here: across two identical runs of
adapter_identity_test.py, one showed base != checkpoint-900 and the other showed
base == checkpoint-900 == 1000 == 1100, i.e. the adapter silently not applying.
A generation served that way cannot be trusted to be the model you asked for.

Merging removes the entire failure class -- the weights ARE the fine-tuned model,
vLLM loads it as an ordinary checkpoint, and there is no LoRA machinery left to
misfire. It also gives GRPO a clean starting policy.

Usage: venvs/train/bin/python train/merge_adapter.py --adapter <ckpt> --out <dir>
"""
import argparse
import os
from pathlib import Path

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from peft import PeftModel                                    # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--out", required=True)
    # float16 for a policy trained and served in fp16 (GRPO GRPO_PRECISION=fp16): the merge then rounds W + delta to fp16
    # as that run's weight sync to vLLM did, instead of to bf16
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    print(f"loading base {args.base} ({args.dtype}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=dtype, low_cpu_mem_usage=True, device_map="cpu")

    print(f"applying adapter {args.adapter} ...", flush=True)
    # Snapshot tensors the adapter ACTUALLY targets. The first key in the state
    # dict is model.embed_tokens.weight, which LoRA never touches -- checking that
    # one reports 0.0 no matter how well the merge worked.
    sd = model.state_dict()
    # Gemma 4 loads with its vision tower, whose q_proj gets no LoRA: probe the language model's layers
    lm = [k for k in sd if "language_model" in k] or list(sd)
    probe = [k for k in lm if k.endswith("q_proj.weight")][:3] + \
            [k for k in lm if k.endswith("down_proj.weight")][:2]
    if not probe:
        raise SystemExit("no q_proj/down_proj weights found -- cannot verify the merge")
    before = {k: sd[k].detach().clone() for k in probe}
    model = PeftModel.from_pretrained(model, args.adapter, torch_dtype=dtype)
    model = model.merge_and_unload()

    # A silent no-op merge is exactly the failure being escaped, so prove the
    # weights actually moved before writing 54GB to disk.
    after = model.state_dict()
    moved = 0
    for k, v in before.items():
        cand = [k, k.replace("base_model.model.", "")]
        tgt = next((c for c in cand if c in after), None)
        if tgt is None:
            print(f"  WARN: {k} vanished after merge")
            continue
        d = float((after[tgt].float() - v.float()).abs().max())
        print(f"  sanity: max abs change on {tgt.split('.')[-3:] and tgt[-46:]} = {d:.3e}")
        if d > 0:
            moved += 1
    if moved == 0:
        raise SystemExit("MERGE WAS A NO-OP on every probed weight -- refusing to save")
    print(f"  {moved}/{len(before)} probed weights changed -- merge is real")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    print(f"saving merged model to {args.out} ...", flush=True)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")  # always shards, so an index is written
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print("done")


if __name__ == "__main__":
    main()
