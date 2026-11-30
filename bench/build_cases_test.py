"""Tests for bench/build_cases.py on a small stand-in for the upstream files (no network). With the real checkouts
(bash bench/fetch.sh dpg wise) it also checks that the built files are the paper's.

  python -m unittest bench/build_cases_test.py
"""
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cases as B  # noqa: E402

CATEGORIES = {"cultural_common_sense": (1, 400), "spatio-temporal_reasoning": (401, 700), "natural_science": (701, 1000)}


def fake_upstream(root):
    ella, wise = root / "ella", root / "wise"
    (ella / "prompts").mkdir(parents=True)
    (wise / "data").mkdir(parents=True)
    lines = ["item_id,proposition_id,text"]
    for i in range(1065):
        item = f"item{1064 - i}"  # ids follow CSV order, not name order
        lines += [f"{item},1,question one", f"{item},2,question two"]
        (ella / "prompts" / f"{item}.txt").write_text(f"  prompt for {item}\n")
    (ella / "dpg_bench.csv").write_text("\n".join(lines) + "\n")
    for name, (lo, hi) in CATEGORIES.items():
        rows = [{"prompt_id": p, "Prompt": f"wise {p}", "Category": name, "Subcategory": "s", "Explanation": "e"}
                for p in range(hi, lo - 1, -1)]  # sorted by prompt_id on build
        (wise / "data" / f"{name}.json").write_text(json.dumps(rows))
    return ella, wise


class BuildCases(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ella, self.wise = fake_upstream(self.tmp)
        self.bundle = self.tmp / "bundle"
        self.bundle.mkdir()
        dpg, wise = B.dpg_prompts(self.ella), B.wise_prompts(self.wise)
        self.expected = {n: hashlib.sha256(json.dumps(p, ensure_ascii=False).encode()).hexdigest()
                         for n, p in (("dpg", dpg), ("wise", wise))}
        sums = [f"{hashlib.sha256(''.join(json.dumps(r) + chr(10) for r in B.cases(n, p)).encode()).hexdigest()}  {n}-cases.jsonl"
                for n, p in (("dpg", dpg), ("wise", wise))]
        (self.bundle / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    def build(self, expected=None):
        with contextlib.redirect_stdout(io.StringIO()):
            B.build(self.bundle, self.ella, self.wise, expected or self.expected)

    def test_matching_upstream_builds_cases_with_the_seed_rule(self):
        self.build()
        dpg = [json.loads(line) for line in (self.bundle / "dpg-cases.jsonl").read_text().splitlines()]
        self.assertEqual(dpg[0]["item_id"], "item1064")  # CSV order
        self.assertEqual(dpg[0]["prompt"], "prompt for item1064")  # the prompt file, stripped
        self.assertEqual([c["seed"] for c in dpg[:3]], [130000, 131000, 132000])
        self.assertEqual(dpg[5]["case_id"], "dpg-0005-00")
        wise = [json.loads(line) for line in (self.bundle / "wise-cases.jsonl").read_text().splitlines()]
        self.assertEqual([c["id"] for c in wise[:2]], ["wise-0001", "wise-0002"])
        manifest = json.loads((self.bundle / "wise-manifest.json").read_text())["prompts"]
        self.assertEqual(manifest[400]["category"], "time")
        self.assertEqual(manifest[999]["category"], "chemistry")

    def test_changed_upstream_prompt_is_refused(self):
        (self.ella / "prompts" / "item3.txt").write_text("a different prompt")
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse((self.bundle / "dpg-cases.jsonl").exists())

    def test_case_file_not_matching_sha256sums_is_refused(self):
        (self.bundle / "SHA256SUMS").write_text(f"{'0' * 64}  dpg-cases.jsonl\n{'0' * 64}  wise-cases.jsonl\n")
        with self.assertRaises(ValueError):
            self.build()

    @unittest.skipUnless((B.ELLA / "dpg_bench.csv").is_file() and (B.WISE / "data").is_dir(),
                         "no upstream checkouts (bash bench/fetch.sh dpg wise)")
    def test_real_upstream_gives_the_papers_files(self):
        shutil.copyfile(B.BUNDLE / "SHA256SUMS", self.bundle / "SHA256SUMS")
        with contextlib.redirect_stdout(io.StringIO()):
            B.build(self.bundle)  # raises if any digest differs


if __name__ == "__main__":
    unittest.main()
