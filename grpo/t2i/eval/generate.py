"""Generate one policy's evaluation completions with offline vLLM, under the handoff protocol (grpo.t2i.eval.cases).

One process is one engine (--tp GPUs from CUDA_VISIBLE_DEVICES) over one shard of the cases; for data parallelism run
several with --shard i/n on disjoint GPUs, all writing the same OUT (grpo/t2i/eval/run_inference.sh starts all 8).
Every case is generated once with its own seed and saved as OUT/raw/<case_id>.json as soon as it finishes, so a rerun
skips what is saved. Rendering is a separate step (grpo.t2i.eval.render) so the GPUs never wait for the browser.

Sampling follows protocol.json (temperature 1.0, top-p 0.95, top-k 20, no thinking, 12,000 tokens, 14,336 context, 16
sequences per engine) in --dtype: bfloat16 (default), or float16 for a policy trained in fp16, which vLLM sampled in
fp16 during training (merge it with grpo.t2i.eval.merge_policy --dtype float16). --spec-k K drafts K tokens per step with the policy's MTP head (a policy from
grpo.t2i.add_mtp); vLLM rejection-samples every draft against the policy, so the output distribution is the policy's
either way, but a given seed yields different samples with and without it. OUT/config.json pins the policy and every
setting that can change outputs, and a process with different ones refuses to write there. Each process also writes
OUT/runs/<shard>-<start>.json with its timing (output tokens/s) and MTP acceptance. --every K takes every K-th case
(a quick speed test); --report prints those records for several OUT directories.
  CUDA_VISIBLE_DEVICES=0,1 NCCL_NVLS_ENABLE=0 venvs/train/bin/python -m grpo.t2i.eval.generate \
      --policy runs/policies/sft-fp16-mtp --out runs/eval/sft --tp 2 --spec-k 4 [--shard 0/4] [--sets bench]
  venvs/train/bin/python -m grpo.t2i.eval.generate --report runs/eval-probe/*
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from grpo.t2i.eval.cases import BUNDLE, DEFAULT_SETS, ROOT, SETS, canonical, file_sha256, load


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")  # shards may write the same config.json at once
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def policy_record(policy):
    """What identifies a policy directory: its weight checksums and how it was built."""
    record = dict(path=str(policy), sha256sums=file_sha256(policy / "SHA256SUMS"), config_sha256=file_sha256(policy / "config.json"))
    for name in ("MERGE.json", "MTP.json", "REKEY.json"):
        if (policy / name).exists():
            record[name] = json.loads((policy / name).read_text())
    return record


def spec_metrics(llm):
    totals = {}
    for m in llm.get_metrics():
        if m.name.startswith("vllm:spec_decode_num_") and isinstance(getattr(m, "value", None), (int, float)):
            totals[m.name.removeprefix("vllm:spec_decode_")] = totals.get(m.name.removeprefix("vllm:spec_decode_"), 0) + m.value
    if totals.get("num_drafts"):
        totals["mean_acceptance_length"] = 1 + totals["num_accepted_tokens"] / totals["num_drafts"]
    return totals


def vllm_env():
    """The environment vLLM runs in here; returns what it set."""
    # vLLM's PyTorch top-k/top-p sampler, as the SFT benchmark jobs, not FlashInfer's
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # FlashInfer's GDN prefill is JIT-built: ninja and nvcc from this env, as grpo/t2i/launch/train.sh sets them
    env_bin = Path(sys.executable).parent
    os.environ.setdefault("CUDA_HOME", str(env_bin.parent / "lib/python3.12/site-packages/nvidia/cu13"))
    os.environ["PATH"] = f"{env_bin}:{os.environ['CUDA_HOME']}/bin:{os.environ['PATH']}"
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "runs/triton-cache"))  # the GRPO runs' warmed kernels
    return {k: os.environ[k] for k in ("VLLM_USE_FLASHINFER_SAMPLER", "CUDA_HOME", "TRITON_CACHE_DIR")}


def chat_prompt(tokenizer, protocol, prompt):
    """The policy's input for one text prompt: protocol.json's system prompt, thinking as the protocol says."""
    return tokenizer.apply_chat_template([{"role": "system", "content": protocol["system_prompt"]}, {"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=protocol["generation"]["enable_thinking"])


def sampling(protocol, seed):
    """SamplingParams arguments for one case: protocol.json's decoding with the case's seed."""
    g = protocol["generation"]
    return dict(temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"], max_tokens=g["max_tokens"], seed=seed)


def report(dirs):
    print(f"{'run':<34} {'GPUs':>4} {'MTP':>3} {'cases':>5} {'out tokens':>10} {'gen s':>7} {'tok/s':>7} {'tok/s/GPU':>9} {'accept':>6}")
    for d in dirs:
        for f in sorted(Path(d).glob("runs/*.json")):
            r = json.loads(f.read_text())
            t, c = r.get("timing", {}), r["config"]
            if not t.get("generate_s"):
                continue
            rate = t["output_tokens"] / t["generate_s"]
            print(f"{Path(d).name + ' ' + r['shard']:<34} {r['args']['tp']:>4} {c['spec_k']:>3} {t['cases']:>5} {t['output_tokens']:>10} "
                  f"{t['generate_s']:>7.0f} {rate:>7.0f} {rate / r['args']['tp']:>9.0f} {r['spec'].get('mean_acceptance_length', 0):>6.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--spec-k", type=int, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--max-num-seqs", type=int, help="default: protocol.json (16)")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    # FLASH_ATTN as the GRPO server. "auto" lets vLLM choose: Gemma 4's full-attention layers have head size 512, above
    # what FlashAttention supports. Recorded in OUT/config.json only when not the default, so existing OUTs still resume.
    ap.add_argument("--attn-backend", default="FLASH_ATTN")
    ap.add_argument("--sets", default=DEFAULT_SETS)  # e.g. bench,val-ge2-prism (see cases.SETS)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--report", nargs="+", type=Path)
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    policy, out = a.policy.resolve(), a.out.resolve()
    a.sets = canonical(a.sets)
    protocol, cases = load(tuple(a.sets.split(",")))
    g = protocol["generation"]
    i, n = map(int, a.shard.split("/"))
    selected = cases[::a.every]
    mine = selected[i::n]
    config = dict(policy=policy_record(policy), protocol_sha256=file_sha256(BUNDLE / "protocol.json"), sets=a.sets, every=a.every,
                  cases=len(selected), dtype=a.dtype, spec_k=a.spec_k, max_num_seqs=a.max_num_seqs or g["max_num_seqs"],
                  sampling={k: g[k] for k in ("temperature", "top_p", "top_k", "max_tokens", "max_model_len", "enable_thinking")})
    if a.attn_backend != "FLASH_ATTN":
        config["attn_backend"] = a.attn_backend
    if (out / "config.json").exists():
        pinned = json.loads((out / "config.json").read_text())
        pinned["sets"] = canonical(pinned.get("sets", DEFAULT_SETS))   # folders started under the old names
        if pinned != config:
            diff = sorted(k for k in set(pinned) | set(config) if pinned.get(k) != config.get(k))
            raise SystemExit(f"{out} was generated with different settings ({', '.join(diff)}); use another --out")
    else:
        write_json(out / "config.json", config)
    if a.spec_k and not any(k.startswith("mtp.") for k in json.loads((policy / "model.safetensors.index.json").read_text())["weight_map"]):
        raise SystemExit("--spec-k needs a policy with MTP weights (python -m grpo.t2i.add_mtp)")
    todo = [c for c in mine if not (out / "raw" / f"{c['case_id']}.json").exists()]
    started = time.time()
    record = dict(shard=a.shard, args=vars(a) | dict(policy=str(policy), out=str(out), report=None), config=config,
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), started_at=started,
                  git=subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip(),
                  gpus=subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.splitlines())
    path = out / "runs" / f"{i}-of-{n}-{int(started)}.json"
    print(f"shard {a.shard}: {len(mine)} cases, {len(todo)} to generate", flush=True)
    if not todo:
        return
    record["env"] = vllm_env()
    import vllm
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(policy), tensor_parallel_size=a.tp, dtype=a.dtype, max_model_len=g["max_model_len"],
              max_num_seqs=config["max_num_seqs"], gpu_memory_utilization=a.gpu_util, disable_custom_all_reduce=True,
              kv_cache_dtype="auto", model_impl="vllm",
              **({} if a.attn_backend == "auto" else dict(attention_config={"backend": a.attn_backend})),  # FLASH_ATTN: as the GRPO server
              compilation_config={"pass_config": {"fuse_allreduce_rms": False}}, disable_log_stats=False,
              speculative_config={"method": "mtp", "num_speculative_tokens": a.spec_k} if a.spec_k else None)
    record.update(vllm=vllm.__version__, load_s=time.time() - started)
    tokenizer, engine = llm.get_tokenizer(), llm.llm_engine
    pending = {c["case_id"]: c for c in todo}
    # Queue the whole shard: the engine keeps max_num_seqs running and each case is saved the moment it finishes, so
    # the renderer can follow and a crash loses only the cases in flight.
    for c in todo:
        engine.add_request(c["case_id"], chat_prompt(tokenizer, protocol, c["prompt"]), SamplingParams(**sampling(protocol, c["seed"])))
    timing = dict(cases=0, output_tokens=0, prompt_tokens=0, truncated=0, generate_s=0.)
    t0 = time.time()
    while engine.has_unfinished_requests():
        for r in engine.step():
            if not r.finished:
                continue
            c, o = pending.pop(r.request_id), r.outputs[0]
            write_json(out / "raw" / f"{c['case_id']}.json", dict(c, text=o.text, finish_reason=o.finish_reason,
                       completion_tokens=len(o.token_ids), prompt_tokens=len(r.prompt_token_ids), generated_at=time.time()))
            timing["cases"] += 1
            timing["output_tokens"] += len(o.token_ids)
            timing["prompt_tokens"] += len(r.prompt_token_ids)
            timing["truncated"] += o.finish_reason == "length"
            if timing["cases"] % 16 == 0 or not pending:
                timing["generate_s"] = time.time() - t0
                record.update(timing=timing, spec=spec_metrics(llm), updated_at=time.time())
                write_json(path, record)
                print(f"shard {a.shard}: {timing['cases']}/{len(todo)} cases, {timing['output_tokens'] / timing['generate_s']:.0f} output tokens/s", flush=True)
    if pending:
        raise RuntimeError(f"vLLM finished without {len(pending)} cases: {sorted(pending)[:5]}")
    print(f"GENERATION COMPLETE shard {a.shard}", flush=True)


if __name__ == "__main__":
    main()
