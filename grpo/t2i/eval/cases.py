"""The frozen evaluation cases of data/eval: 1,500 endpoint cases (800 GenEval2 +
700 PRISM, one sample each) and 382 validation cases (191 prompts x 2 seeds). DPG-Bench (1,065) and WISE (1,000), one
case per prompt, are built from their upstream releases by bench/build_cases.py (not shipped). Files are checked against the bundle's
SHA256SUMS and every seed against its rule before use; ids, seeds and annotations are kept as given, never renumbered."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "data/eval"
# bench = GenEval2 + PRISM-Bench (800 + 700). Validation, pick one: val-sft = 191 SFT held-out prompts x 2;
# val-ge2-prism = 100 GenEval2-style + 140 PRISM-style prompts x 2, matching the ge2-prism prompt set.
SETS = {"bench": ("endpoint-cases.jsonl", "full_manifest_index", 1500),
        "val-sft": ("validation-cases.jsonl", "validation_index", 382),
        "val-ge2-prism": ("validation-fresh-v1-cases.jsonl", "validation_index", 480),
        "dpg": ("dpg-cases.jsonl", "dpg1_index", 1065),
        "wise": ("wise-cases.jsonl", "wise_index", 1000)}
BUILT = {"dpg-cases.jsonl", "wise-cases.jsonl"}   # made by bench/build_cases.py
ALIASES = {"endpoint": "bench", "validation": "val-sft"}   # old names, still accepted
VALIDATION_SETS = {"val-sft", "val-ge2-prism"}
DEFAULT_SETS = "bench,val-sft"


def canonical(sets):
    """'endpoint,validation' -> 'bench,val-sft'; new names pass through."""
    return ",".join(ALIASES.get(s, s) for s in sets.split(","))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def prism_category(case):
    """The PRISM rubric of a case: the benchmark's category, or a validation case's corrected one; None for GenEval2."""
    return None if case["benchmark"] == "geneval2" else case.get("prism_category", case.get("category"))


def load(sets=tuple(DEFAULT_SETS.split(",")), bundle=BUNDLE):
    """(protocol, cases) for the named sets, in bundle order. Each case gets `set` (its set name)."""
    sets = canonical(",".join(sets)).split(",")
    unknown = [s for s in sets if s not in SETS]
    if unknown:
        raise ValueError(f"unknown sets {unknown}; known: {sorted(SETS)}")
    if len(VALIDATION_SETS.intersection(sets)) > 1:
        raise ValueError(f"pick one validation set, got {sorted(VALIDATION_SETS.intersection(sets))}")
    sums = {name: digest for digest, name in (line.split() for line in (bundle / "SHA256SUMS").read_text().splitlines())}
    for name in ["protocol.json", "prism-templates.json", *(SETS[s][0] for s in sets)]:
        if name in BUILT and not (bundle / name).exists():
            raise FileNotFoundError(f"{bundle / name} is missing: run bash bench/fetch.sh dpg wise, then python bench/build_cases.py")
        if file_sha256(bundle / name) != sums[name]:
            raise ValueError(f"{bundle / name} does not match the bundle's SHA256SUMS")
    protocol = json.loads((bundle / "protocol.json").read_text())
    cases = []
    for s in sets:
        name, index, count = SETS[s]
        rows = [json.loads(line) for line in (bundle / name).read_text().splitlines()]
        if len(rows) != count:
            raise ValueError(f"{name}: {len(rows)} cases, expected {count}")
        for r in rows:
            if r["seed"] != 130000 + 1000 * r[index] + r["rollout"]:  # protocol.json seed_policy
                raise ValueError(f"{r['case_id']}: seed {r['seed']} does not follow the bundle's rule")
            if r["benchmark"] != "geneval2" and not prism_category(r):
                raise ValueError(f"{r['case_id']}: no PRISM category")
            cases.append(dict(r, set=s))
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("duplicate case ids")
    return protocol, cases
