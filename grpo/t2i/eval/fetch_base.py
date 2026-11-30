"""Download an untrained base model (train/bases.py) as an evaluation policy for grpo/t2i/eval/run_inference.sh:
the pinned revision into runs/base-<name>, with SHA256SUMS over its weights (generate.py pins a policy by them) and
BASE.json saying what it is. Needs an HF token only for gated repos. Refuses to overwrite.
  venvs/train/bin/python -m grpo.t2i.eval.fetch_base gemma-4-31b      -> runs/base-gemma-4-31b
then (no MTP head; Gemma 4's 512-wide attention heads need a non-FlashAttention backend):
  EVAL_SPEC_K=0 EVAL_TP=2 EVAL_ATTN=auto bash grpo/t2i/eval/run_inference.sh runs/base-gemma-4-31b runs/eval/base-gemma-4-31b
"""
import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "train"))
import bases


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(name, out):
    from huggingface_hub import snapshot_download
    b = bases.get(name)
    if (out / "SHA256SUMS").exists():
        sys.exit(f"{out} exists; not overwriting")
    snapshot_download(b["repo"], revision=b["revision"], local_dir=out, max_workers=8,
                      allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
    weights = sorted(p.name for p in out.glob("*.safetensors"))
    with ThreadPoolExecutor(8) as ex:
        sums = list(ex.map(lambda f: sha256(out / f), weights))
    (out / "BASE.json").write_text(json.dumps({"base": name, **b, "lora": str(b["lora"])}, indent=2) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{s}  {f}\n" for s, f in zip(sums, weights)))  # last: marks it complete
    print(f"{name}: {b['repo']}@{b['revision'][:12]} -> {out} ({len(weights)} weight files)")


if __name__ == "__main__":
    name = sys.argv[1]
    bases.get(name)
    fetch(name, ROOT / "runs" / f"base-{name}")
