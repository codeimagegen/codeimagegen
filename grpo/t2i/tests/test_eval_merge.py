"""grpo.t2i.eval.merge_policy.check on a tiny synthetic parent and adapter: a correct merge passes, and a changed
untouched tensor, a wrong LoRA scale or a missing delta are caught.
  venvs/train/bin/python -m unittest grpo.t2i.tests.test_eval_merge"""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from grpo.t2i.eval.merge_policy import check

TARGET, OTHER = "model.layers.0.mlp.down_proj.weight", "model.norm.weight"


def write_policy(directory, tensors):
    directory.mkdir()
    save_file(tensors, directory / "model-00001-of-00001.safetensors")
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map={k: "model-00001-of-00001.safetensors" for k in tensors})))


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(8, 12, generator=g).to(torch.bfloat16)
        self.norm = torch.randn(12, generator=g).to(torch.bfloat16)
        self.a, self.b = torch.randn(2, 12, generator=g), torch.randn(8, 2, generator=g)  # r=2, alpha=4 -> scale 2
        self.adapter = self.tmp / "adapter"
        self.adapter.mkdir()
        save_file({f"base_model.model.{TARGET[:-7]}.lora_A.weight": self.a, f"base_model.model.{TARGET[:-7]}.lora_B.weight": self.b},
                  self.adapter / "adapter_model.safetensors")
        (self.adapter / "adapter_config.json").write_text(json.dumps(dict(r=2, lora_alpha=4)))
        write_policy(self.tmp / "parent", {TARGET: self.w, OTHER: self.norm})

    def merged(self, name, scale=2., norm=None):
        out = self.tmp / name
        write_policy(out, {TARGET: (self.w.float() + scale * self.b @ self.a).to(torch.bfloat16), OTHER: self.norm if norm is None else norm})
        return out

    def test_correct_merge_passes(self):
        stats = check(self.adapter, self.tmp / "parent", self.merged("ok"))
        self.assertEqual((stats["targeted"], stats["untouched"]), (1, 1))
        self.assertEqual(stats["exact_elements"], stats["elements"])

    def test_untouched_tensor_changed(self):
        with self.assertRaisesRegex(ValueError, "does not target it"):
            check(self.adapter, self.tmp / "parent", self.merged("norm", norm=self.norm + 1))

    def test_float16_merge_of_a_bf16_parent(self):
        out = self.tmp / "fp16"
        w16 = self.w.to(torch.float16)
        write_policy(out, {TARGET: (w16.float() + 2. * self.b @ self.a).to(torch.float16), OTHER: self.norm.to(torch.float16)})
        stats = check(self.adapter, self.tmp / "parent", out, torch.float16)
        self.assertEqual(stats["exact_elements"], stats["elements"])
        with self.assertRaisesRegex(ValueError, "dtype or shape changed"):  # a bf16 merge is not the fp16 policy
            check(self.adapter, self.tmp / "parent", self.merged("bf16"), torch.float16)

    def test_retained_update_measured_against_the_exact_sum(self):
        # A large delta survives rounding whole. A ~1e-3 one (as late in an early bf16 run) is a correct bf16 merge, every
        # element exactly bf16(W + delta), yet much of the update is gone; fp16 keeps far more of it.
        stats = check(self.adapter, self.tmp / "parent", self.merged("ok"))
        self.assertAlmostEqual(stats["update_retained"], 1., delta=1e-3)
        small = self.tmp / "small-adapter"
        small.mkdir()
        b = self.b * 3e-4
        save_file({f"base_model.model.{TARGET[:-7]}.lora_A.weight": self.a, f"base_model.model.{TARGET[:-7]}.lora_B.weight": b},
                  small / "adapter_model.safetensors")
        (small / "adapter_config.json").write_text(json.dumps(dict(r=2, lora_alpha=4)))
        retained = {}
        for dtype, name in ((torch.bfloat16, "small-bf16"), (torch.float16, "small-fp16")):
            out = self.tmp / name
            w = self.w.to(dtype)
            write_policy(out, {TARGET: (w.float() + 2. * b @ self.a).to(dtype), OTHER: self.norm.to(dtype)})
            stats = check(small, self.tmp / "parent", out, dtype)
            self.assertEqual(stats["exact_elements"], stats["elements"])
            retained[dtype] = stats["update_retained"]
        self.assertLess(retained[torch.bfloat16], .9)
        self.assertGreater(retained[torch.float16], retained[torch.bfloat16])

    def test_wrong_scale_or_no_delta(self):
        for scale in (1., 0.):
            with self.assertRaisesRegex(ValueError, "relative error"):
                check(self.adapter, self.tmp / "parent", self.merged(f"scale{scale}", scale=scale))


if __name__ == "__main__":
    unittest.main()
