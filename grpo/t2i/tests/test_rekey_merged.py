import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from grpo.t2i.rekey_merged import rekey


def model(d, keys, arch="Qwen3_5ForCausalLM"):
    d = Path(d);d.mkdir()
    shards = {"model-00001-of-00002.safetensors": keys[:2], "model-00002-of-00002.safetensors": keys[2:]}
    weights = {}
    for shard, ks in shards.items():
        t = {k: torch.randn(3, 4, dtype=torch.bfloat16) for k in ks}
        save_file(t, d / shard, metadata={"format": "pt"});weights.update(t)
    (d / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map={k: s for s, ks in shards.items() for k in ks})))
    (d / "config.json").write_text(json.dumps(dict(architectures=[arch])))
    (d / "tokenizer_config.json").write_text("{}")  # no SHA256SUMS: a fresh merge has none (prepare_policy.sh writes it after the rekey)
    return d, weights


class RekeyTests(unittest.TestCase):
    def test_renames_names_only_and_keeps_tensors(self):
        with tempfile.TemporaryDirectory() as t:
            src, w = model(Path(t) / "src", ["lm_head.weight", "model.language_model.embed_tokens.weight",
                                             "model.language_model.layers.0.mlp.down_proj.weight", "model.language_model.norm.weight"])
            rekey(src, Path(t) / "out");out = Path(t) / "out"
            index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(sorted(index), ["lm_head.weight", "model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight", "model.norm.weight"])
            for k, shard in index.items():
                with safe_open(out / shard, "pt") as f:
                    self.assertTrue(torch.equal(f.get_tensor(k), w[k.replace("model.", "model.language_model.", 1) if k != "lm_head.weight" else k]))
            self.assertTrue((out / "tokenizer_config.json").exists())
            self.assertEqual(len((out / "SHA256SUMS").read_text().splitlines()), 2)
            self.assertEqual(sorted(json.loads((out / "REKEY.json").read_text())["source_shard_sha256"]),
                             ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
            self.assertFalse((Path(t) / "out.part").exists())

    def test_single_unsharded_file(self):  # transformers writes one model.safetensors and no index for a small model
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "src";src.mkdir()
            w = {k: torch.randn(3, 4, dtype=torch.bfloat16) for k in ["lm_head.weight", "model.language_model.norm.weight"]}
            save_file(w, src / "model.safetensors", metadata={"format": "pt"})
            (src / "config.json").write_text(json.dumps(dict(architectures=["Qwen3_5ForCausalLM"])))
            out = Path(t) / "out";rekey(src, out)
            index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(index, {"lm_head.weight": "model.safetensors", "model.norm.weight": "model.safetensors"})
            with safe_open(out / "model.safetensors", "pt") as f:
                self.assertTrue(torch.equal(f.get_tensor("model.norm.weight"), w["model.language_model.norm.weight"]))

    def test_refuses_already_correct_and_multimodal(self):  # does not fire on a model that is already right
        with tempfile.TemporaryDirectory() as t:
            ok, _ = model(Path(t) / "ok", ["lm_head.weight", "model.embed_tokens.weight", "model.layers.0.w", "model.norm.weight"])
            with self.assertRaisesRegex(ValueError, "nothing to rename"):
                rekey(ok, Path(t) / "o1")
            mm, _ = model(Path(t) / "mm", ["lm_head.weight", "model.language_model.x", "model.visual.blocks.0.w", "model.language_model.y"],
                          arch="Qwen3_5ForConditionalGeneration")
            with self.assertRaises(ValueError):
                rekey(mm, Path(t) / "o2")
            self.assertFalse((Path(t) / "o1").exists() or (Path(t) / "o2").exists())


if __name__ == "__main__":
    unittest.main()
