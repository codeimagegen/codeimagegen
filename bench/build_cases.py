"""Build the DPG-Bench and WISE inputs from the pinned upstream files (bench/fetch.sh dpg wise), not shipped here.

Writes, into data/eval/:
  dpg-cases.jsonl, wise-cases.jsonl   the generation cases, one per prompt (grpo/t2i/eval/cases.py sets `dpg`, `wise`),
                                      checked against data/eval/SHA256SUMS: byte-identical to the paper's case files
  dpg-manifest.json, wise-manifest.json  the prompt lists the scorers read (bench/dpg_score.py, bench/wise_score.py),
                                      checked against the sha256 of the paper's lists (PROMPTS_SHA256)

DPG-Bench: the 1,065 prompts of ELLA dpg_bench/prompts/<item_id>.txt, ids dpg-0000..1064 in the order items first
appear in dpg_bench.csv. WISE: the 1,000 prompts of WISE_legacy/data/*.json (the original paper release, not
WISE_Verified), ids wise-0001..1000 = the official prompt_id. Seeds follow protocol.json: 130000 + 1000 * index.
  python bench/build_cases.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data/eval"
ELLA = ROOT / "third_party/ELLA/dpg_bench"
WISE = ROOT / "third_party/WISE/WISE_legacy"
WISE_FILES = ["cultural_common_sense", "spatio-temporal_reasoning", "natural_science"]
# sha256 of json.dumps(manifest["prompts"], ensure_ascii=False) of the lists the paper's scores were computed from
PROMPTS_SHA256 = {"dpg": "924acf25e2a956e96d51d86196641a016c3f7692caa6960354cb4a35c2e65ea0",
                  "wise": "f72b7e6f3d6daf94acc7fdc18ecfe3a420f9b2cd657671bd27bd50618e18a00e"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def wise_category(pid):
    """The official Calculate.py prompt_id ranges."""
    for name, lo, hi in [("cultural", 1, 400), ("time", 401, 567), ("space", 568, 700), ("biology", 701, 800),
                         ("physics", 801, 900), ("chemistry", 901, 1000)]:
        if lo <= pid <= hi:
            return name
    raise ValueError(pid)


def dpg_prompts(ella=ELLA):
    """Scorer prompt list: id, prompt (the official generation prompt file), item_id."""
    items = []
    with (ella / "dpg_bench.csv").open() as f:
        for row in csv.DictReader(f):  # one row per question; an item's prompt repeats on each
            if row["item_id"] not in items:
                items.append(row["item_id"])
    prompts = []
    for i, item in enumerate(items):
        src = ella / "prompts" / f"{item}.txt"
        prompts.append({"prompt": src.read_text().strip(), "id": f"dpg-{i:04d}", "benchmark": "dpg", "source_index": i,
                        "source": f"third_party/ELLA/dpg_bench/prompts/{item}.txt", "item_id": item})
    return prompts


def wise_prompts(wise=WISE):
    """Scorer prompt list: id, prompt, prompt_id, category, explanation, ..."""
    prompts = []
    for name in WISE_FILES:
        for i, x in enumerate(json.loads((wise / "data" / f"{name}.json").read_text())):
            pid = x["prompt_id"]
            prompts.append({"prompt": x["Prompt"], "id": f"wise-{pid:04d}", "benchmark": "wise", "source_index": i,
                            "source": f"third_party/WISE/WISE_legacy/data/{name}.json", "prompt_id": pid,
                            "category": wise_category(pid), "wise_category": x["Category"],
                            "subcategory": x["Subcategory"], "explanation": x["Explanation"]})
    prompts.sort(key=lambda p: p["prompt_id"])
    return prompts


def cases(name, prompts):
    """One generation case per prompt, field for field as the paper's case files."""
    out = []
    for i, p in enumerate(prompts):
        if name == "dpg":
            keep, category, index = {"item_id": p["item_id"]}, "dpg", "dpg1_index"
        else:
            keep, category, index = {"subcategory": p["subcategory"]}, p["wise_category"], "wise_index"
        out.append(dict(keep, id=p["id"], prompt_id=p["id"], case_id=f"{p['id']}-00", benchmark=name, category=category,
                        prompt=p["prompt"], rollout=0, seed=130000 + 1000 * i, **{index: i}))
    return out


def build(bundle=BUNDLE, ella=ELLA, wise=WISE, expected_prompts=PROMPTS_SHA256):
    """Write the four files; raise ValueError when anything differs from the pinned digests."""
    sums = {name: digest for digest, name in (line.split() for line in (bundle / "SHA256SUMS").read_text().splitlines())}
    for name, prompts, count in (("dpg", dpg_prompts(ella), 1065), ("wise", wise_prompts(wise), 1000)):
        if len(prompts) != count or len({p["id"] for p in prompts}) != count:
            raise ValueError(f"{name}: {len(prompts)} prompts, expected {count} distinct")
        digest = sha256(json.dumps(prompts, ensure_ascii=False).encode())
        if digest != expected_prompts[name]:
            raise ValueError(f"{name}: prompt list sha256 {digest}, expected {expected_prompts[name]}; is the upstream "
                             "checkout at the pinned commit (bench/fetch.sh)?")
        text = "".join(json.dumps(r) + "\n" for r in cases(name, prompts))
        if sha256(text.encode()) != sums[f"{name}-cases.jsonl"]:
            raise ValueError(f"{name}-cases.jsonl would not match data/eval/SHA256SUMS")
        (bundle / f"{name}-cases.jsonl").write_text(text)
        manifest = {"benchmark": name, "prompts": prompts}
        (bundle / f"{name}-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"{name}: {count} cases -> {bundle / f'{name}-cases.jsonl'}, {bundle / f'{name}-manifest.json'}")


if __name__ == "__main__":
    try:
        build()
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"FAIL: {e}")
