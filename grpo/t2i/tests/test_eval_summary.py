"""grpo.t2i.eval.summarize on hand-made cases: validation samples averaged per prompt, a case without an image scores 0
in all attempts and is left out of rendered-only, an unresolved judgement is excluded (never 0), skills pool atoms, and
the paired bootstrap pairs prompts, and a saved score counts only for the image it judged.
  venvs/train/bin/python -m unittest grpo.t2i.tests.test_eval_summary"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grpo.t2i.eval.score_geneval import pending
from grpo.t2i.eval.summarize import estimate, load_policy, metric_specs, paired_bootstrap, per_prompt

SPECS = {(s[0], s[1]): s for s in metric_specs()}
ALL, RENDERED = (lambda c: True), (lambda c: c["rendered"])


def validation(prompt, rollout, alignment, rendered=True, judged=True):
    score = dict(alignment=alignment, aesthetic=5.) if rendered and judged else None
    return dict(case_id=f"{prompt}-{rollout:02d}", prompt_id=prompt, benchmark="validation", family="broad", category="entity",
                rendered=rendered, unresolved=rendered and not judged, score=score)


def geneval(prompt, atoms, skills, rendered=True):
    return dict(case_id=f"{prompt}-00", prompt_id=prompt, benchmark="geneval2", atom_count=len(skills), skills=skills, rendered=rendered,
                unresolved=False, score=dict(atoms=atoms, am=sum(atoms) / len(atoms), gm=0.) if rendered else None)


def as_cases(*cs):
    return {c["case_id"]: c for c in cs}


class Summary(unittest.TestCase):
    def test_validation_averages_samples_and_zeroes_failures(self):
        cases = as_cases(validation("p", 0, 8.), validation("p", 1, 4.), validation("q", 0, 6.), validation("q", 1, 0., rendered=False))
        spec = SPECS["Validation", "alignment"]
        self.assertEqual(per_prompt(cases, spec, ALL), {"p": (6., 1.), "q": (3., 1.)})  # q: (6 + 0) / 2
        self.assertAlmostEqual(estimate(per_prompt(cases, spec, ALL)), 4.5)
        self.assertAlmostEqual(estimate(per_prompt(cases, spec, RENDERED)), 6.)  # q's rendered sample alone
        self.assertAlmostEqual(estimate(per_prompt(cases, SPECS["Validation", "alignment, broad entity"], ALL)), 4.5)

    def test_unresolved_is_excluded_not_zero(self):
        cases = as_cases(validation("p", 0, 8.), validation("p", 1, 0., judged=False))
        self.assertEqual(per_prompt(cases, SPECS["Validation", "alignment"], ALL), {"p": (8., 1.)})

    def test_skills_pool_atoms(self):
        cases = as_cases(geneval("a", [1., .5], ["count", "object"]), geneval("b", [.2, .2, .2], ["count", "count", "object"], rendered=False))
        count = per_prompt(cases, SPECS["GenEval2", "skill count (atom mean)"], ALL)
        self.assertEqual(count, {"a": (100., 1.), "b": (0., 2.)})  # b failed: its atoms score 0
        self.assertAlmostEqual(estimate(count), 100 / 3)

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(0)
        base = {f"p{i}": (float(x), 1.) for i, x in enumerate(rng.normal(5, 2, 300))}
        shifted = {p: (v + .5, 1.) for p, (v, _) in base.items()}
        r = paired_bootstrap(base, shifted, seed=1, resamples=2000)
        self.assertAlmostEqual(r["diff"], .5)
        self.assertAlmostEqual(r["lo"], .5)  # paired: a constant shift has no spread, unlike two independent samples
        self.assertAlmostEqual(r["hi"], .5)
        noisy = {p: (v + .5 + float(rng.normal(0, 1)), 1.) for p, (v, _) in base.items()}
        r = paired_bootstrap(base, noisy, seed=1, resamples=2000)
        self.assertLess(r["lo"], .5)
        self.assertGreater(r["hi"], .5)
        self.assertEqual(r["prompts"], 300)


class ScoresBelongToTheirImage(unittest.TestCase):
    """Re-rendering a case (e.g. after a renderer fix) keeps its case_id: its old score must not pair with the new image."""
    def policy(self, d, benchmark, scored_sha):
        d = Path(d)
        (d / "config.json").write_text(json.dumps(dict(cases=1)))
        row = dict(case_id="c-00", prompt_id="c", benchmark=benchmark, status="ok", finish_reason="stop", completion_tokens=10,
                   image_sha256="new")
        raw = dict(benchmark=benchmark, **(dict(atom_count=1, skills=["count"]) if benchmark == "geneval2" else dict(prompt="a cube", prism_category="composition")))
        scores = d / ("geneval" if benchmark == "geneval2" else "prism") / "scores"
        for sub, value in (("rows", row), ("raw", raw)):
            (d / sub).mkdir()
            (d / sub / "c-00.json").write_text(json.dumps(value))
        scores.mkdir(parents=True)
        (scores / "c-00.json").write_text(json.dumps(dict(image_sha256=scored_sha, am=1., gm=1., atoms=[1.], alignment=9., aesthetic=9.)))
        return d

    def test_summary_treats_a_score_of_an_earlier_image_as_unresolved(self):
        for benchmark in ("geneval2", "validation"):
            with tempfile.TemporaryDirectory() as t:
                _, _, cases = load_policy(self.policy(t, benchmark, "old"))
                self.assertIsNone(cases["c-00"]["score"]); self.assertTrue(cases["c-00"]["unresolved"])
            with tempfile.TemporaryDirectory() as t:
                _, _, cases = load_policy(self.policy(t, benchmark, "new"))
                self.assertEqual(cases["c-00"]["score"]["image_sha256"], "new")

    def test_geneval_rescores_a_case_whose_image_changed(self):
        with tempfile.TemporaryDirectory() as t:
            tasks, counts = pending([self.policy(t, "geneval2", "old")])
            self.assertEqual((len(tasks), counts[Path(t).name]["scored"]), (1, 0))
        with tempfile.TemporaryDirectory() as t:
            tasks, counts = pending([self.policy(t, "geneval2", "new")])
            self.assertEqual((len(tasks), counts[Path(t).name]["scored"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
