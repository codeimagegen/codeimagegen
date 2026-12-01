import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from grpo.t2i.add_mtp import SHARD, add_mtp


def checkpoint(d, shards, config):
    d = Path(d);d.mkdir()
    weights = {}
    for shard, ks in shards.items():
        t = {k: torch.randn(3, 4, dtype=torch.bfloat16) for k in ks}
        save_file(t, d / shard, metadata={"format": "pt"});weights.update(t)
    (d / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map={k: s for s, ks in shards.items() for k in ks})))
    (d / "config.json").write_text(json.dumps(config))
    (d / "SHA256SUMS").write_text("old\n")
    return d, weights


POLICY = dict(architectures=["Qwen3_5ForCausalLM"], mtp_num_hidden_layers=1)


class AddMtpTests(unittest.TestCase):
    def test_adds_base_mtp_shard_and_keeps_policy(self):
        with tempfile.TemporaryDirectory() as t:
            src, pw = checkpoint(Path(t) / "policy", {"model-00001-of-00001.safetensors": ["lm_head.weight", "model.layers.0.w"]}, POLICY)
            base, bw = checkpoint(Path(t) / "base", {"b1.safetensors": ["model.language_model.layers.0.w"],
                                                     "b2.safetensors": ["mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"]},
                                  dict(architectures=["Qwen3_5ForConditionalGeneration"]))
            out = Path(t) / "out";add_mtp(src, base, out)
            index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(sorted(index), ["lm_head.weight", "model.layers.0.w", "mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"])
            for k, shard in index.items():
                with safe_open(out / shard, "pt") as f:
                    self.assertTrue(torch.equal(f.get_tensor(k), (bw if k.startswith("mtp.") else pw)[k]))
            self.assertEqual(index["mtp.fc.weight"], SHARD)
            self.assertEqual(sorted(l.split()[1] for l in (out / "SHA256SUMS").read_text().splitlines()), ["model-00001-of-00001.safetensors", SHARD])
            self.assertEqual(json.loads((out / "MTP.json").read_text())["tensors"], ["mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"])
            self.assertEqual((src / "SHA256SUMS").read_text(), "old\n")  # source untouched
            self.assertFalse((Path(t) / "out.part").exists())

    def test_policy_without_index(self):  # a single model.safetensors, no index
        with tempfile.TemporaryDirectory() as t:
            src, _ = checkpoint(Path(t) / "policy", {"model.safetensors": ["lm_head.weight"]}, POLICY)
            (src / "model.safetensors.index.json").unlink()
            base, _ = checkpoint(Path(t) / "base", {"b.safetensors": ["mtp.fc.weight"]}, {})
            out = Path(t) / "out";add_mtp(src, base, out)
            index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(index, {"lm_head.weight": "model.safetensors", "mtp.fc.weight": SHARD})

    def test_refuses_unkeyed_policy_existing_mtp_and_base_without_mtp(self):
        with tempfile.TemporaryDirectory() as t:
            base, _ = checkpoint(Path(t) / "base", {"b.safetensors": ["mtp.fc.weight"]}, {})
            raw, _ = checkpoint(Path(t) / "raw", {"s.safetensors": ["model.language_model.layers.0.w"]}, POLICY)
            with self.assertRaisesRegex(ValueError, "not re-keyed"):
                add_mtp(raw, base, Path(t) / "o1")
            has, _ = checkpoint(Path(t) / "has", {"s.safetensors": ["model.layers.0.w", "mtp.fc.weight"]}, POLICY)
            with self.assertRaisesRegex(ValueError, "already has MTP"):
                add_mtp(has, base, Path(t) / "o2")
            ok, _ = checkpoint(Path(t) / "ok", {"s.safetensors": ["model.layers.0.w"]}, POLICY)
            nobase, _ = checkpoint(Path(t) / "nobase", {"b.safetensors": ["model.layers.0.w"]}, {})
            with self.assertRaisesRegex(ValueError, "no mtp"):
                add_mtp(ok, nobase, Path(t) / "o3")
            self.assertFalse(any((Path(t) / o).exists() for o in ("o1", "o2", "o3")))


if __name__ == "__main__":
    unittest.main()
