"""Every shipped Python and JavaScript file compiles, and every import in it resolves: to the standard library, to a pinned
dependency, or to a file in the repo. Catches a module deleted while something still imports it. Static (nothing is run),
so it works in any of the venvs."""
import ast
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# third-party import name -> its name in envs/*.txt (None: optional, not pinned: liger is used when installed, duckdb only
# by the caption fetcher of the shipped GRPO prompt pool)
THIRD_PARTY = {"numpy": "numpy", "PIL": "pillow", "torch": "torch", "transformers": "transformers", "peft": "peft",
               "trl": "trl", "accelerate": "accelerate", "datasets": "datasets", "safetensors": "safetensors", "vllm": "vllm",
               "huggingface_hub": "huggingface_hub", "wandb": "wandb", "liger_kernel": None, "duckdb": None}
NODE_PACKAGES = {"puppeteer", "openai", "acorn", "terser", "image-size"}
# Benchmark code the scorers import from the upstream checkouts bench/fetch.sh makes in third_party/ (not shipped)
UPSTREAM = {("bench/wise_score.py", "gpt_eval"), ("bench/wise_score.py", "Calculate"),
            ("bench/dpg_score.py", "compute_dpg_bench")}


def tracked(*patterns):
    out = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, capture_output=True, text=True)
    if out.returncode == 0 and out.stdout.strip():
        return sorted(out.stdout.split())
    # not a git checkout: every matching file outside what setup and runs create
    skip = {"node_modules", "venvs", "third_party", "runs", "models", ".git", "__pycache__"}
    return sorted(str(p.relative_to(ROOT)) for pat in patterns for p in ROOT.rglob(pat)
                  if not skip.intersection(p.relative_to(ROOT).parts))


def local(name, path):
    """Does `import name` in repo file `path` find a repo file? Searches the repo root, train/ (on PYTHONPATH) and the
    file's own directory (a script's sys.path[0])."""
    rel = name.replace(".", "/")
    for d in (ROOT, ROOT / "train", (ROOT / path).parent):
        if (d / f"{rel}.py").is_file() or (d / rel).is_dir():
            return True
    return False


def unresolved_python(path, text=None):
    tree = ast.parse(text if text is not None else (ROOT / path).read_text())
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top in sys.stdlib_module_names or top == "__future__" or top in THIRD_PARTY or local(name, path):
                continue
            if (path, name) not in UPSTREAM:
                bad.append(name)
    return bad


SPEC = re.compile(r"""(?:\bfrom\s+|\bimport\s*\(\s*|^\s*import\s+)['"]([^'"]+)['"]""", re.M)


def unresolved_js(path, text=None):
    bad = []
    for spec in SPEC.findall(text if text is not None else (ROOT / path).read_text()):
        if spec.startswith("node:"):
            continue
        if spec.startswith("."):
            if not ((ROOT / path).parent / spec).resolve().is_file():
                bad.append(spec)
        elif spec.split("/")[0] not in NODE_PACKAGES:
            bad.append(spec)
    return bad


class ImportsTest(unittest.TestCase):
    def test_python_compiles_and_imports_resolve(self):
        files = tracked("*.py")
        self.assertGreater(len(files), 50)
        with tempfile.TemporaryDirectory() as d:
            for f in files:
                py_compile.compile(str(ROOT / f), cfile=str(Path(d) / "x.pyc"), doraise=True)
        self.assertEqual({f: b for f in files if (b := unresolved_python(f))}, {})

    def test_pinned_dependencies_are_pinned(self):
        pins = "".join(p.read_text().lower() for p in (ROOT / "envs").glob("*.txt"))
        for name, dist in THIRD_PARTY.items():
            if dist:
                self.assertTrue(re.search(rf"(?m)^{re.escape(dist)}==", pins), f"{name}: {dist} is not pinned in envs/")
        deps = __import__("json").loads((ROOT / "package.json").read_text())["dependencies"]
        self.assertEqual(set(deps), NODE_PACKAGES)

    def test_javascript_parses_and_imports_resolve(self):
        files = tracked("*.mjs", "*.js")
        self.assertGreater(len(files), 10)
        self.assertEqual({f: b for f in files if (b := unresolved_js(f))}, {})
        if shutil.which("node"):
            for f in files:
                r = subprocess.run(["node", "--check", str(ROOT / f)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f + r.stderr)

    def test_the_check_fires_on_a_missing_module_and_not_on_good_imports(self):
        self.assertEqual(unresolved_python("grpo/rendering.py", "from render_batch import strip_fence\n"), ["render_batch"])
        self.assertEqual(unresolved_python("grpo/t2i/x.py", "import grpo.state, json, torch\nfrom train.system_prompt import X\n"), [])
        self.assertEqual(unresolved_python("train/x.py", "import bases\nfrom sft_loss import f\n"), [])
        self.assertEqual(unresolved_js("grpo/t2i/x.mjs", "import { a } from './gone.mjs';\n"), ["./gone.mjs"])
        self.assertEqual(unresolved_js("grpo/t2i/x.mjs", "import x from 'node:fs';\nimport { a } from './scoring.mjs';\n"
                                       "const t = await import('terser');\n"), [])


if __name__ == "__main__":
    unittest.main()
