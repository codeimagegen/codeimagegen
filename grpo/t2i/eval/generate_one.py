"""One text prompt -> one program -> one PNG, on one GPU.

The decoding and system prompt of data/eval/protocol.json (as grpo.t2i.eval.generate), no MTP head needed, then the
program is rendered by renderer/render_one.mjs. Writes OUT (the image), OUT with .js (the program) and OUT with .txt
(the raw completion). --model is a merged policy directory (docs/RUNNING.md section 5) or a Hugging Face model repo.
  venvs/train/bin/python -m grpo.t2i.eval.generate_one --model runs/policies/grpo-ipr --prompt "a red fox" --out fox.png
"""
import argparse
import subprocess
import sys
from pathlib import Path

from grpo.rendering import strip_fence
from grpo.t2i.eval.cases import ROOT, load
from grpo.t2i.eval.generate import chat_prompt, sampling, vllm_env


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged policy directory or Hugging Face model repo")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", type=Path, required=True, help="the PNG to write")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--render-timeout-ms", type=int, default=60000)
    a = ap.parse_args(argv)
    if not a.prompt.strip():
        ap.error("--prompt is empty")
    if a.out.suffix.lower() != ".png":
        ap.error(f"--out must be a .png file, got {a.out}")
    if a.render_timeout_ms < 1:
        ap.error("--render-timeout-ms must be >= 1")
    return a


def generate(model, prompt, protocol, seed, dtype, gpu_util):
    """The completion for one prompt: one vLLM engine on one GPU, no speculative decoding."""
    vllm_env()
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype=dtype, max_model_len=protocol["generation"]["max_model_len"], max_num_seqs=1,
              gpu_memory_utilization=gpu_util, compilation_config={"pass_config": {"fuse_allreduce_rms": False}})
    out = llm.generate([chat_prompt(llm.get_tokenizer(), protocol, prompt)], SamplingParams(**sampling(protocol, seed)))[0].outputs[0]
    if out.finish_reason == "length":
        print(f"warning: the completion hit the {protocol['generation']['max_tokens']}-token cap", file=sys.stderr)
    return out.text


def render(program, out, timeout_ms):
    return subprocess.run(["node", str(ROOT / "renderer/render_one.mjs"), str(program), str(out), str(timeout_ms)]).returncode


def main(argv=None, generate=generate):
    a = parse_args(argv)
    protocol, _ = load(("bench",))   # checks protocol.json against the bundle's SHA256SUMS
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    text = generate(a.model, a.prompt, protocol, a.seed, a.dtype, a.gpu_util)
    out.with_suffix(".txt").write_text(text)
    program = out.with_suffix(".js")
    program.write_text(strip_fence(text))
    print(f"program: {program}", flush=True)
    if render(program, out, a.render_timeout_ms):
        sys.exit(f"the program did not render (see above); it is in {program}")
    print(f"image: {out}")


if __name__ == "__main__":
    main()
