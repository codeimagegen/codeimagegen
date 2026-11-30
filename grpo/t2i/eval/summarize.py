"""Summary of evaluated policies: per-policy tables and paired comparisons, as the evaluation handoff asks.

Reads runs/eval/<policy>/ (rows, raw, prism/scores, geneval/scores) for the named policies. For each dataset (GenEval2,
800 prompts; PRISM, 700; validation, 191 prompts x 2 samples) it reports render outcomes, truncations and tokens, and
scores two ways: all attempts (a program that left no image, a code error or a timeout after the isolated re-run, is a
model failure and scores 0) and rendered images only (blank-flagged images count as rendered). A rendered image without
a judgement is an unresolved measurement: excluded, counted, and the summary is marked INCOMPLETE; never a zero.
  GenEval2: soft-TIFA GM and AM x100, the mean over prompts of per-image scores (as upstream), by atom count, and per
  skill (atom-level mean). PRISM: alignment and aesthetic (0-10) separately, overall and by category. Validation: the two
  samples of a prompt averaged (never the better one), overall, by family and by broad category.
--compare A:B gives B minus A on the same prompts and seeds, with a 95% interval from a paired bootstrap over prompts
(10,000 resamples; a prompt's samples and atoms stay together), for all attempts and for jointly rendered cases (both
policies emitted an image: a sensitivity check, not a causal split). Intervals cover prompt sampling, not training seeds.
Policies need the same benchmark cases and protocol to be compared. The validation set may differ (runs on the ge2-prism
prompt set are evaluated on val-ge2-prism): the summary's Validation is val-sft, so a policy evaluated on another set has
no validation numbers here (n/a, never 0), and its comparisons cover GenEval2 and PRISM only.
Writes OUT/summary.md, OUT/summary.csv and OUT/summary.json (every table, comparison and the handoff's fixed-prompt
gallery: validation rollout 0 of gallery-prompt-ids.json, with image and program paths relative to --eval and WebP
thumbnails in OUT/gallery), which the results web page reads.
  venvs/train/bin/python -m grpo.t2i.eval.summarize --policies sft grpo-ipr grpo-pr \
      --compare sft:grpo-ipr sft:grpo-pr
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import time
import zlib
from pathlib import Path

import numpy as np

from grpo.t2i.eval.cases import BUNDLE, ROOT, VALIDATION_SETS, canonical, prism_category

RESAMPLES = 10000
SKILLS = ("count", "object", "attribute", "position", "verb")
CATEGORIES = ("affection", "composition", "entity", "imagination", "long_text", "style", "text_rendering")
FAMILIES = ("compositional", "natural", "broad")
VALIDATION = "val-sft"  # the validation set the summary reports; a policy evaluated on another one has none here
DATASETS = {"GenEval2": lambda c: c["benchmark"] == "geneval2", "PRISM": lambda c: c["benchmark"] == "prism",
            "Validation": lambda c: c["benchmark"] == "validation"}


def load_policy(d):
    """(config, record of the generating run, {case_id: case}) of an evaluated policy; score is None without an image."""
    config = json.loads((d / "config.json").read_text())
    runs = sorted((d / "runs").glob("*.json"))
    record = json.loads(runs[-1].read_text()) if runs else {}
    cases = {}
    for f in (d / "rows").glob("*.json"):
        row, raw = json.loads(f.read_text()), json.loads((d / "raw" / f.name).read_text())
        c = dict(case_id=row["case_id"], prompt_id=row["prompt_id"], benchmark=row["benchmark"], status=row["status"],
                 rendered=row["status"] in ("ok", "blank"), truncated=row["finish_reason"] == "length", tokens=row["completion_tokens"])
        if row["benchmark"] == "geneval2":
            c.update(atom_count=raw["atom_count"], skills=raw["skills"])
            judged = d / "geneval" / "scores" / f.name
        else:
            c.update(category=prism_category(raw), family=raw.get("family"))
            judged = d / "prism" / "scores" / f.name
        c["score"] = json.loads(judged.read_text()) if c["rendered"] and judged.exists() else None
        if c["score"] is not None and c["score"]["image_sha256"] != row["image_sha256"]:
            c["score"] = None  # scored an earlier image of this case: unresolved until re-scored
        c["unresolved"] = c["rendered"] and c["score"] is None
        cases[c["case_id"]] = c
    if len(cases) != config["cases"]:
        raise SystemExit(f"{d}: {len(cases)} of {config['cases']} cases rendered; finish generation and rendering first")
    return config, record, cases


def validation_set(config):
    return next((s for s in canonical(config["sets"]).split(",") if s in VALIDATION_SETS), None)


def metric_specs():
    """(dataset, metric, select(case), value(case) -> (num, den), pooled). A case without an image scores 0."""
    geneval = lambda key: lambda c: (100 * c["score"][key] if c["rendered"] else 0., 1.)
    prism = lambda key: lambda c: (c["score"][key] if c["rendered"] else 0., 1.)

    def skill(name):
        def value(c):
            atoms = c["score"]["atoms"] if c["rendered"] else [0.] * len(c["skills"])
            hits = [100 * a for a, s in zip(atoms, c["skills"]) if s == name]
            return sum(hits), float(len(hits))
        return value

    G, P, V = DATASETS["GenEval2"], DATASETS["PRISM"], DATASETS["Validation"]
    specs = [("GenEval2", "GM", G, geneval("gm"), False), ("GenEval2", "AM", G, geneval("am"), False)]
    specs += [("GenEval2", f"GM, {k} atoms", lambda c, k=k: G(c) and c["atom_count"] == k, geneval("gm"), False) for k in range(3, 11)]
    specs += [("GenEval2", f"skill {s} (atom mean)", G, skill(s), True) for s in SKILLS]
    for key in ("alignment", "aesthetic"):
        specs.append(("PRISM", key, P, prism(key), False))
        specs += [("PRISM", f"{key}, {cat}", lambda c, cat=cat: P(c) and c["category"] == cat, prism(key), False) for cat in CATEGORIES]
        specs.append(("Validation", key, V, prism(key), False))
        specs += [("Validation", f"{key}, {fam}", lambda c, fam=fam: V(c) and c["family"] == fam, prism(key), False) for fam in FAMILIES]
        specs += [("Validation", f"{key}, broad {cat}", lambda c, cat=cat: V(c) and c["family"] == "broad" and c["category"] == cat,
                   prism(key), False) for cat in CATEGORIES]
    return specs


def per_prompt(cases, spec, keep):
    """{prompt_id: (num, den)}: the mean over a prompt's kept samples (its rollouts), or for a pooled metric the sums."""
    _, _, select, value, pooled = spec
    acc = defaultdict(lambda: [0., 0., 0])
    for c in cases.values():
        if select(c) and not c["unresolved"] and keep(c):
            num, den = value(c)
            a = acc[c["prompt_id"]]
            a[0], a[1], a[2] = a[0] + num, a[1] + den, a[2] + 1
    return {p: (n, d) if pooled else (n / k, 1.) for p, (n, d, k) in acc.items()}


def estimate(values):
    num, den = sum(v[0] for v in values.values()), sum(v[1] for v in values.values())
    return num / den if den else float("nan")


def paired_bootstrap(a, b, seed, resamples=RESAMPLES):
    """B minus A over the prompts both have, and its 95% interval resampling those prompts."""
    prompts = sorted(set(a) & set(b))
    if not prompts:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), prompts=0)
    na, da, nb, db = (np.array([v[p][i] for p in prompts]) for v, i in ((a, 0), (a, 1), (b, 0), (b, 1)))
    idx = np.random.default_rng(seed).integers(0, len(prompts), (resamples, len(prompts)))
    with np.errstate(invalid="ignore", divide="ignore"):
        diffs = nb[idx].sum(1) / db[idx].sum(1) - na[idx].sum(1) / da[idx].sum(1)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return dict(diff=nb.sum() / db.sum() - na.sum() / da.sum(), lo=float(lo), hi=float(hi), prompts=len(prompts))


def outcomes(cases):
    rows = {}
    for name, select in DATASETS.items():
        cs = [c for c in cases.values() if select(c)]
        if not cs:
            continue  # validation on another set than the summary's (see the module docstring)
        status = Counter(c["status"] for c in cs)
        rows[name] = dict(cases=len(cs), ok=status["ok"], blank=status["blank"], code_error=status["code_error"], timeout=status["timeout"],
                          truncated=sum(c["truncated"] for c in cs), mean_tokens=sum(c["tokens"] for c in cs) / len(cs),
                          judged=sum(c["score"] is not None for c in cs), unresolved=sum(c["unresolved"] for c in cs))
    return rows


def gallery(eval_root, loaded, out):
    """The handoff's fixed-prompt gallery: validation rollout 0 of each listed prompt, for every policy, with a WebP
    thumbnail of each image in OUT/gallery (the full PNGs are ~750 KB each, too heavy for a page of 96)."""
    from PIL import Image
    spec = json.loads((BUNDLE / "gallery-prompt-ids.json").read_text())
    items = []
    for g in spec["prompts"]:
        case_id = f"{g['prompt_id']}-{spec['rollout']:02d}"
        first = next((p for p, (_, _, cases) in loaded.items() if case_id in cases), None)
        if first is None:
            continue
        raw = json.loads((eval_root / first / "raw" / f"{case_id}.json").read_text())
        item = dict(prompt_id=g["prompt_id"], case_id=case_id, prompt=raw["prompt"], family=g["family"], category=g["prism_category"], policies={})
        for p, (_, _, cases) in loaded.items():
            if case_id not in cases:
                item["policies"][p] = dict(status="not evaluated")
                continue
            c, score = cases[case_id], cases[case_id]["score"] or {}
            thumb = None
            if c["rendered"]:
                thumb = out / "gallery" / p / f"{case_id}.webp"
                thumb.parent.mkdir(parents=True, exist_ok=True)
                Image.open(eval_root / p / "images" / f"{case_id}.png").convert("RGB").save(thumb, "WEBP", quality=82)
            item["policies"][p] = dict(status=c["status"], alignment=score.get("alignment"), aesthetic=score.get("aesthetic"), tokens=c["tokens"],
                                       image=f"{p}/images/{case_id}.png" if c["rendered"] else None, program=f"{p}/programs/{case_id}.js",
                                       thumb=f"gallery/{p}/{case_id}.webp" if thumb else None)
        items.append(item)
    return dict(selection=spec["selection"], rollout=spec["rollout"], items=items)


def number(x):
    return None if x != x else round(float(x), 4)


def fmt(dataset, x):
    return "n/a" if x != x else f"{x:.1f}" if dataset == "GenEval2" else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", required=True, help="directory names under --eval")
    ap.add_argument("--compare", nargs="*", default=[], help="A:B pairs; reports B minus A")
    ap.add_argument("--eval", type=Path, default=ROOT / "runs/eval")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = (a.out or a.eval / "summary").resolve()
    loaded = {p: load_policy(a.eval / p) for p in a.policies}
    vsets = {p: validation_set(config) for p, (config, _, _) in loaded.items()}
    for p, vset in vsets.items():
        if vset != VALIDATION:  # its validation cases are another set's: not reported, not compared
            config, record, cases = loaded[p]
            loaded[p] = config, record, {k: c for k, c in cases.items() if c["benchmark"] != "validation"}
    bench = lambda p: {k for k, c in loaded[p][2].items() if c["benchmark"] != "validation"}
    pairs = [tuple(x.split(":")) for x in a.compare]
    for x, y in pairs:
        if x not in loaded or y not in loaded:
            raise SystemExit(f"--compare {x}:{y} names a policy not in --policies")
        if bench(x) != bench(y) or loaded[x][0]["protocol_sha256"] != loaded[y][0]["protocol_sha256"]:
            raise SystemExit(f"{x} and {y} were not generated on the same cases and protocol")
    specs = metric_specs()
    csv_rows, md = [], []
    tables = {p: outcomes(cases) for p, (_, _, cases) in loaded.items()}
    incomplete = [f"{p} {ds}: {t['unresolved']} unresolved" for p, ts in tables.items() for ds, t in ts.items() if t["unresolved"]]
    report = dict(generated_at=time.strftime("%Y-%m-%d %H:%M"), complete=not incomplete, incomplete=incomplete, policies=[], outcomes=tables,
                  metrics=[], comparisons=[], gallery=gallery(a.eval, loaded, out))
    md += ["# T2I GRPO evaluation summary", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by grpo/t2i/eval/summarize.py.", ""]
    md += [f"**INCOMPLETE**: {'; '.join(incomplete)}. Unresolved images are excluded, not scored 0.", ""] if incomplete else \
          ["Every rendered image has its judgements.", ""]
    md += ["## Policies", "", "| policy | weights | adapter step | dtype | MTP | sequences/engine | git |", "|---|---|---|---|---|---|---|"]
    for p, (config, record, _) in loaded.items():
        merge = config["policy"].get("MERGE.json", {})
        md.append(f"| {p} | `{Path(config['policy']['path']).name}` | {merge.get('step', '-')} | {config['dtype']} | "
                  f"{config['spec_k']} | {config['max_num_seqs']} | {record.get('git', '?')} |")
        report["policies"].append(dict(name=p, weights=Path(config["policy"]["path"]).name, step=merge.get("step"), adapter=merge.get("adapter"),
                                       sets=canonical(config["sets"]), cases=config["cases"], validation_reported=vsets[p] == VALIDATION,
                                       dtype=config["dtype"], spec_k=config["spec_k"], max_num_seqs=config["max_num_seqs"],
                                       git=record.get("git"), vllm=record.get("vllm")))
    md += ["", "## Render outcomes", "", "| policy | dataset | cases | ok | blank | code error | timeout | truncated | mean tokens | judged | unresolved |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, ts in tables.items():
        for ds, t in ts.items():
            md.append(f"| {p} | {ds} | {t['cases']} | {t['ok']} | {t['blank']} | {t['code_error']} | {t['timeout']} | {t['truncated']} | "
                      f"{t['mean_tokens']:.0f} | {t['judged']} | {t['unresolved']} |")
            csv_rows.append(dict(kind="outcomes", policy=p, dataset=ds, **{k: v for k, v in t.items()}))
    modes = {"all attempts": lambda c: True, "rendered only": lambda c: c["rendered"]}
    for dataset in DATASETS:
        ds_specs = [s for s in specs if s[0] == dataset]
        md += ["", f"## {dataset}", "", "| metric | " + " | ".join(f"{p} (all / rendered)" for p in loaded) + " |",
               "|---|" + "---|" * len(loaded)]
        for spec in ds_specs:
            cells, entry = [], dict(dataset=dataset, metric=spec[1], values={})
            report["metrics"].append(entry)
            for p, (_, _, cases) in loaded.items():
                vals = {m: per_prompt(cases, spec, keep) for m, keep in modes.items()}
                t = tables[p].get(dataset)
                entry["values"][p] = dict(all=number(estimate(vals["all attempts"])), rendered=number(estimate(vals["rendered only"])),
                                          prompts=len(vals["all attempts"]), complete=not t or not t["unresolved"])
                if t is None:
                    cells.append(f"n/a (evaluated on {vsets[p]})")
                    continue
                cells.append(f"incomplete ({t['judged']}/{t['judged'] + t['unresolved']} judged)" if t["unresolved"] else
                             " / ".join(fmt(dataset, estimate(v)) for v in vals.values()))
                for m, v in vals.items():
                    csv_rows.append(dict(kind="policy", policy=p, dataset=dataset, metric=spec[1], mode=m, value=estimate(v), prompts=len(v)))
            md.append(f"| {spec[1]} | " + " | ".join(cells) + " |")
    for x, y in pairs:
        cx, cy = loaded[x][2], loaded[y][2]
        shared = cx.keys() & cy.keys()
        joint = lambda c: c["case_id"] in shared and c["rendered"] and cx[c["case_id"]]["rendered"] and cy[c["case_id"]]["rendered"]
        md += ["", f"## {y} minus {x}", "", f"Paired over the same prompts and seeds; 95% bootstrap interval over prompts. Jointly rendered: "
               f"{sum(joint(c) for c in cx.values())} of {len(shared)} cases have an image from both.", "",
               f"| dataset | metric | {x} | {y} | all attempts: diff [95% CI] | jointly rendered: diff [95% CI] |", "|---|---|---|---|---|---|"]
        comparison = dict(a=x, b=y, joint_cases=sum(joint(c) for c in cx.values()), cases=len(shared), rows=[])
        report["comparisons"].append(comparison)
        for spec in specs:
            dataset, metric = spec[0], spec[1]
            seed = zlib.crc32(f"{x}:{y}:{dataset}:{metric}".encode())
            va, vb = per_prompt(cx, spec, lambda c: True), per_prompt(cy, spec, lambda c: True)
            ja, jb = per_prompt(cx, spec, joint), per_prompt(cy, spec, joint)
            r_all, r_joint = paired_bootstrap(va, vb, seed), paired_bootstrap(ja, jb, seed)
            star = lambda r: "**" if r["lo"] > 0 or r["hi"] < 0 else ""
            cell = lambda r: f"{star(r)}{r['diff']:+.{1 if dataset == 'GenEval2' else 2}f}{star(r)} [{fmt(dataset, r['lo'])}, {fmt(dataset, r['hi'])}]"
            if dataset not in tables[x] or dataset not in tables[y]:
                continue  # one of them was evaluated on another validation set
            partial = " (incomplete)" if tables[x][dataset]["unresolved"] or tables[y][dataset]["unresolved"] else ""
            md.append(f"| {dataset} | {metric}{partial} | {fmt(dataset, estimate(va))} | {fmt(dataset, estimate(vb))} | {cell(r_all)} | {cell(r_joint)} |")
            comparison["rows"].append(dict(dataset=dataset, metric=metric, a=number(estimate(va)), b=number(estimate(vb)), complete=not partial,
                                           **{k: {f: number(r[f]) for f in ("diff", "lo", "hi")} | dict(prompts=r["prompts"])
                                              for k, r in (("all", r_all), ("joint", r_joint))}))
            for mode, r in (("all attempts", r_all), ("jointly rendered", r_joint)):
                csv_rows.append(dict(kind="compare", policy=f"{y} - {x}", dataset=dataset, metric=metric, mode=mode, value=r["diff"],
                                     lo=r["lo"], hi=r["hi"], prompts=r["prompts"]))
        md += ["", f"Bold: the 95% interval excludes 0. With {len(specs)} metrics per comparison, a few bold rows are expected by chance "
               "alone; trust the headline rows (GM, AM, alignment, aesthetic) over single breakdowns."]
    judge_note = ("No policy here was trained on a benchmark's judge, so GenEval2 and PRISM are both independent of the "
                  "reward; the training prompts imitate both benchmarks' styles.")
    md += ["", f"GenEval2 numbers are x100. PRISM and validation are 0-10. {judge_note} Treat the validation curves as development "
           "monitoring. Intervals cover prompt sampling only, not variation across training seeds."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    fields = ["kind", "policy", "dataset", "metric", "mode", "value", "lo", "hi", "prompts", "cases", "ok", "blank", "code_error",
              "timeout", "truncated", "mean_tokens", "judged", "unresolved"]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    (out / "summary.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(f"wrote {out / 'summary.md'}, summary.csv and summary.json" + (f"; INCOMPLETE: {'; '.join(incomplete)}" if incomplete else ""))


if __name__ == "__main__":
    main()
