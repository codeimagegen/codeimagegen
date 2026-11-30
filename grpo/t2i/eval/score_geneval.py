"""GenEval2 (Soft-TIFA) scores for evaluated policies, with the official evaluator and the judge protocol.json pins.

The upstream evaluation.py (facebookresearch/GenEval2 a6e82d2; its sha256 must equal protocol.json's scorer_sha256) is
not imported: its function definitions are taken out with ast and run with our Qwen3-VL-8B-Instruct (revision 0c351dd,
read from the hf download metadata) and processor, as our earlier SFT benchmark scorer did,
 so questions, answer-token handling and image processing are upstream's. Every rendered GenEval2 image
(blank-flagged included; code errors and timeouts have none and are counted by the summary) gets one soft_tifa call:
atom probabilities, AM (their mean) and GM (geometric mean, 0 if any atom is 0) in OUT/geneval/scores/<case_id>.json.
Saved scores are skipped; an invalid evaluator output aborts instead of scoring zero. --shard i/n splits the images of
all OUTs across processes, one GPU each (grpo/t2i/eval/score_geneval.sh starts 8); --dry-run counts and checks only.
  CUDA_VISIBLE_DEVICES=0 venvs/train/bin/python -m grpo.t2i.eval.score_geneval runs/eval/sft [...] [--shard 0/8]
"""
import argparse
import ast
import json
import math
import statistics
import time
from pathlib import Path

from grpo.t2i.eval.cases import BUNDLE, ROOT, file_sha256
from grpo.t2i.eval.generate import write_json


def judge_revision(judge):
    """The commit `hf download --local-dir` fetched, from its metadata next to config.json."""
    meta = judge / ".cache/huggingface/download/config.json.metadata"
    if not meta.exists():
        raise SystemExit(f"no download metadata in {judge}: fetch the judge with `hf download ... --local-dir {judge}`")
    return meta.read_text().split()[0]


def pending(outs):
    tasks, counts = [], {}
    for out in outs:
        c = counts[out.name] = dict(eligible=0, scored=0, no_image=0)
        for f in sorted((out / "rows").glob("*.json")):
            row = json.loads(f.read_text())
            if row["benchmark"] != "geneval2":
                continue
            if row["status"] not in ("ok", "blank"):
                c["no_image"] += 1
                continue
            c["eligible"] += 1
            saved = out / "geneval" / "scores" / f.name  # counts only for the image it scored: re-rendering keeps the case_id
            if saved.exists() and json.loads(saved.read_text())["image_sha256"] == row["image_sha256"]:
                c["scored"] += 1
            else:
                tasks.append((out, row))
    return tasks, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+", type=Path)
    ap.add_argument("--official", type=Path, default=ROOT / "runs/geneval2/evaluation.py")
    ap.add_argument("--judge", type=Path, default=ROOT / "runs/geneval2/Qwen3-VL-8B-Instruct")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = json.loads((BUNDLE / "protocol.json").read_text())["judges"]["geneval2"]
    official_sha256 = file_sha256(a.official)
    if official_sha256 != spec["scorer_sha256"]:
        raise SystemExit(f"{a.official} is not the protocol's evaluator (sha256 {official_sha256}, expected {spec['scorer_sha256']})")
    revision = judge_revision(a.judge)
    if revision != spec["reference_revision"]:
        raise SystemExit(f"{a.judge} is revision {revision}, the protocol pins {spec['reference_revision']}")
    i, n = map(int, a.shard.split("/"))
    tasks, counts = pending([o.resolve() for o in a.outs])
    mine = tasks[i::n]
    for name, c in counts.items():
        print(f"{name}: {c['scored']}/{c['eligible']} rendered GenEval2 images scored, {c['no_image']} without an image", flush=True)
    print(f"shard {a.shard}: {len(mine)} images to score (judge {spec['model']} @ {revision[:12]})", flush=True)
    if a.dry_run or not mine:
        return
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(a.judge)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.judge, dtype="auto", device_map="auto")  # as upstream
    tree = ast.parse(a.official.read_text())
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name != "main"], type_ignores=[])
    namespace = {"torch": torch, "qwen_processor": processor, "qwen_model": model}
    exec(compile(functions, str(a.official), "exec"), namespace)
    judge = dict(model=spec["model"], path=str(a.judge), revision=revision, official_sha256=official_sha256, transformers=transformers.__version__)
    started = time.time()
    with torch.inference_mode():
        for k, (out, row) in enumerate(mine, 1):
            case = json.loads((out / "raw" / f"{row['case_id']}.json").read_text())
            image = out / "images" / f"{row['case_id']}.png"
            if file_sha256(image) != row["image_sha256"]:
                raise RuntimeError(f"image hash mismatch: {image}")
            _, atoms = namespace["soft_tifa"](case["vqa_list"], str(image))
            if len(atoms) != len(case["vqa_list"]) or any(not math.isfinite(x) or x < 0 for x in atoms):
                raise RuntimeError(f"invalid evaluator probabilities for {out.name}/{row['case_id']}: {atoms}")
            gm = math.exp(sum(math.log(x) for x in atoms) / len(atoms)) if all(atoms) else 0.0
            write_json(out / "geneval" / "scores" / f"{row['case_id']}.json", dict(
                case_id=row["case_id"], prompt_id=row["prompt_id"], atom_count=case["atom_count"], skills=case["skills"],
                atoms=atoms, am=statistics.mean(atoms), gm=gm, render_status=row["status"], image_sha256=row["image_sha256"],
                judge=judge, completed_at=time.time()))
            if k % 25 == 0 or k == len(mine):
                print(f"shard {a.shard}: {k}/{len(mine)} images, {(time.time() - started) / k:.1f} s per image", flush=True)
    print(f"GENEVAL COMPLETE shard {a.shard}", flush=True)


if __name__ == "__main__":
    main()
