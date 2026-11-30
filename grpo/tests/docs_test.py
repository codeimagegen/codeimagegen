"""Every file, config, script and `python -m` module the docs name exists in the tree, so no documented command points
at something that was renamed or removed."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ["README.md", "docs/RUNNING.md", "configs/README.md", "data/eval/README.md"]
PATH = re.compile(r"(?<![\w./-])((?:configs|bench|grpo|train|scripts|envs|docs|data|renderer|results)/[\w./{},-]*[\w}]"
                  r"\.(?:env|sh|py|mjs|js|txt|json|jsonl|tsv|md|sbatch))\b")
MODULE = re.compile(r"-m (grpo(?:\.\w+)+)")
ENV_FILE = re.compile(r"(?<![\w/])(\.env\.example)\b")
# made by a documented command, not shipped
GENERATED = re.compile(r"^data/eval/(dpg|wise)-")


def expand(path):
    """configs/grpo-{ir,pr}.env -> both names."""
    m = re.search(r"\{([^}]*)\}", path)
    if not m:
        return [path]
    return [p for part in m.group(1).split(",") for p in expand(path[:m.start()] + part + path[m.end():])]


def references(text):
    paths = [p for raw in PATH.findall(text) for p in expand(raw)]
    paths += [m.replace(".", "/") + ".py" for m in MODULE.findall(text)]
    return sorted(set(paths + ENV_FILE.findall(text)))


SECTION = re.compile(r"""(docs/[\w.-]+\.md)\s*\n?\s*#?\s*["']([^"']+)["']""")
DOC_FILE = re.compile(r"(?<![\w/])(docs/[\w.-]+\.md)")


def tracked_text_files():
    import subprocess
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    names = out.stdout.split() if out.returncode == 0 and out.stdout.strip() else [
        str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()
        and not {"node_modules", "venvs", "third_party", "runs", "models", ".git"}.intersection(p.relative_to(ROOT).parts)]
    return [n for n in names if n.endswith((".py", ".sh", ".mjs", ".js", ".env", ".sbatch", ".md", ".txt"))
            or n in (".gitignore", ".env.example")]


def headings(doc):
    return [line.lstrip("#").strip() for line in (ROOT / doc).read_text().splitlines() if line.startswith("#")]


def bad_section_refs(text):
    """docs/X.md "Section" pointers whose file or heading does not exist."""
    bad = [f for f in DOC_FILE.findall(text) if not (ROOT / f).exists()]
    for doc, section in SECTION.findall(text):
        if (ROOT / doc).exists() and not any(section.lower() in h.lower() for h in headings(doc)):
            bad.append(f"{doc} '{section}'")
    return bad


class DocsTest(unittest.TestCase):
    def test_code_points_only_at_existing_docs_and_sections(self):
        files = [f for f in tracked_text_files() if f != "grpo/tests/docs_test.py"]  # this file holds the examples
        bad = {f: b for f in files if (b := bad_section_refs((ROOT / f).read_text(errors="replace")))}
        self.assertEqual(bad, {})

    def test_section_check_fires_on_a_missing_section_and_not_on_a_real_one(self):
        self.assertEqual(bad_section_refs('see docs/RUNNING.md "Trainer precision"'), [])
        self.assertEqual(bad_section_refs("(docs/RUNNING.md\n# 'Trainer precision'; fp32)"), [])
        self.assertEqual(bad_section_refs('see docs/RUNNING.md "No such part"'), ["docs/RUNNING.md 'No such part'"])
        self.assertEqual(bad_section_refs("docs/old-notes-2026.md"), ["docs/old-notes-2026.md"])

    def test_documented_paths_exist(self):
        missing = {}
        for doc in DOCS:
            refs = references((ROOT / doc).read_text())
            self.assertGreater(len(refs), 0, doc)
            gone = [r for r in refs if not GENERATED.match(r) and not (ROOT / r).exists()]
            if gone:
                missing[doc] = gone
        self.assertEqual(missing, {})

    def test_the_check_fires_on_a_missing_path_and_not_on_good_ones(self):
        text = ("GRPO_CONFIG=configs/grpo-ipr.env bash train/sft.sh; -m grpo.t2i.eval.merge_policy; "
                "cp .env.example .env; configs/grpo-{ir,pr}.env")
        refs = references(text)
        self.assertEqual(refs, [".env.example", "configs/grpo-ipr.env", "configs/grpo-ir.env", "configs/grpo-pr.env",
                                "grpo/t2i/eval/merge_policy.py", "train/sft.sh"])
        self.assertTrue(all((ROOT / r).exists() for r in refs))
        bad = references("bash grpo/t2i/launch/gone.sh -m grpo.t2i.nothing configs/nope.env")
        self.assertEqual([r for r in bad if not (ROOT / r).exists()], bad)
        self.assertEqual(len(bad), 3)


if __name__ == "__main__":
    unittest.main()
