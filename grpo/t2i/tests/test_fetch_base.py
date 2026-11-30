"""fetch_base writes BASE.json and SHA256SUMS for a real base entry (its bases.py dict has a "lora" key too)."""
import hashlib, json, sys, tempfile, types, unittest
from pathlib import Path

from grpo.t2i.eval import fetch_base


class FetchBase(unittest.TestCase):
    def test_writes_base_json_and_sums_for_a_base_with_lora(self):
        def fake_download(repo, revision, local_dir, **kw):
            (Path(local_dir) / "model.safetensors").write_bytes(b"weights")
        real = sys.modules.get("huggingface_hub")
        self.addCleanup(lambda: sys.modules.__setitem__("huggingface_hub", real) if real else sys.modules.pop("huggingface_hub", None))
        sys.modules["huggingface_hub"] = types.SimpleNamespace(snapshot_download=fake_download)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "base-gemma-4-31b"; out.mkdir()
            fetch_base.fetch("gemma-4-31b", out)
            meta = json.loads((out / "BASE.json").read_text())
            self.assertEqual(meta["base"], "gemma-4-31b")
            self.assertIsInstance(meta["lora"], str)
            self.assertEqual((out / "SHA256SUMS").read_text(), hashlib.sha256(b"weights").hexdigest() + "  model.safetensors\n")


if __name__ == "__main__":
    unittest.main()
