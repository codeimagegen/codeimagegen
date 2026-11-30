"""Resume and full-disk handling in train_lora.py, both directions.

- load_resume_adapter puts a checkpoint's exact LoRA weights into a fresh PEFT model and refuses a mismatched one.
- ResumeGuard passes a trained-adapter val loss and stops on a fresh-adapter one.
- _save_checkpoint skips or abandons a save when the disk is full (no crash), but still raises other errors.
  ./eval/.venv/bin/python train/train_lora_resume_test.py
"""
import errno
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Trainer

sys.path.insert(0, str(Path(__file__).parent))
import train_lora as tl


def tiny(targets=("q_proj", "v_proj")):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    return get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules=list(targets)))


class LoadResumeAdapter(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        trained = tiny()
        with torch.no_grad():
            for n, p in trained.named_parameters():
                if "lora_" in n:
                    p.copy_(torch.randn_like(p))
        trained.save_pretrained(self.d.name)
        self.want = {n: p.detach().clone() for n, p in trained.named_parameters() if "lora_" in n}

    def tearDown(self):
        self.d.cleanup()

    def test_fresh_model_gets_the_checkpoint_weights_exactly(self):
        fresh = tiny()
        self.assertNotEqual(sum((p - self.want[n]).abs().sum().item() for n, p in fresh.named_parameters() if "lora_" in n), 0)
        self.assertEqual(tl.load_resume_adapter(fresh, self.d.name), len(self.want))
        for n, p in fresh.named_parameters():
            if "lora_" in n:
                self.assertTrue(torch.equal(p, self.want[n]), n)

    def test_adapter_for_other_targets_is_refused(self):
        with self.assertRaises(ValueError):
            tl.load_resume_adapter(tiny(("q_proj", "k_proj", "v_proj")), self.d.name)


class Guard(unittest.TestCase):
    def test_trained_loss_passes_and_other_steps_are_ignored(self):
        g = tl.ResumeGuard(665, 0.45)
        g.on_evaluate(None, SimpleNamespace(global_step=665), None, metrics={"eval_loss": 0.40})
        g.on_evaluate(None, SimpleNamespace(global_step=700), None, metrics={"eval_loss": 0.90})

    def test_fresh_adapter_loss_stops_the_run(self):
        with self.assertRaises(SystemExit):
            tl.ResumeGuard(665, 0.45).on_evaluate(None, SimpleNamespace(global_step=665), None, metrics={"eval_loss": 0.54})


class FullDisk(unittest.TestCase):
    def trainer(self, out, min_free_gb=0):
        t = tl.WeightedTrainer.__new__(tl.WeightedTrainer)
        t.state = SimpleNamespace(global_step=675)
        t.args = SimpleNamespace(output_dir=out, device="cpu")
        t.min_free_gb = min_free_gb
        t.is_world_process_zero = lambda: True
        return t

    def setUp(self):
        tl.SKIPPED_SAVES.clear()
        self.d = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.d.cleanup()

    def test_normal_save_is_untouched(self):
        with mock.patch.object(Trainer, "_save_checkpoint") as save:
            self.trainer(self.d.name, min_free_gb=0.001)._save_checkpoint(None, None)
        save.assert_called_once()
        self.assertNotIn(675, tl.SKIPPED_SAVES)

    def test_low_space_skips_without_writing(self):
        with mock.patch.object(Trainer, "_save_checkpoint") as save:
            self.trainer(self.d.name, min_free_gb=1e9)._save_checkpoint(None, None)
        save.assert_not_called()
        self.assertIn(675, tl.SKIPPED_SAVES)

    def test_disk_full_mid_save_is_abandoned_and_partial_removed(self):
        partial = Path(self.d.name) / "checkpoint-675"
        def fail(*a, **k):
            partial.mkdir(); (partial / "rng_state_1.pth").write_bytes(b"x")
            raise OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(Trainer, "_save_checkpoint", side_effect=fail):
            self.trainer(self.d.name)._save_checkpoint(None, None)
        self.assertIn(675, tl.SKIPPED_SAVES)
        self.assertFalse(partial.exists())

    def test_other_errors_still_raise(self):
        with mock.patch.object(Trainer, "_save_checkpoint", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(OSError):
                self.trainer(self.d.name)._save_checkpoint(None, None)

    def test_errno_less_save_error_on_a_full_disk_is_abandoned(self):
        # torch.save raises RuntimeError and safetensors SafetensorError on a full disk, with no errno
        for err in (RuntimeError("PytorchStreamWriter failed writing file: unexpected pos"), Exception("SafetensorError")):
            tl.SKIPPED_SAVES.clear()
            with mock.patch.object(Trainer, "_save_checkpoint", side_effect=err), \
                 mock.patch.object(tl, "enough_space", side_effect=lambda p, gb: gb < 0.5):  # 0.5 GB free
                self.trainer(self.d.name)._save_checkpoint(None, None)
            self.assertIn(675, tl.SKIPPED_SAVES)

    def test_enospc_in_the_exception_chain_is_disk_full(self):
        try:
            try:
                raise OSError(errno.ENOSPC, "No space left on device")
            except OSError as inner:
                raise RuntimeError("unexpected pos") from inner
        except RuntimeError as e:
            self.assertTrue(tl.disk_full(e, self.d.name))

    def test_errno_less_save_error_with_free_space_still_raises(self):
        with mock.patch.object(Trainer, "_save_checkpoint", side_effect=RuntimeError("a real bug")):
            with self.assertRaises(RuntimeError):
                self.trainer(self.d.name)._save_checkpoint(None, None)
        self.assertNotIn(675, tl.SKIPPED_SAVES)


class FullUpload(unittest.TestCase):
    """A background full-checkpoint upload used to fail silently: the checkpoint's auto README has
    base_model = a local path, the Hub rejects it, and the future's exception was never read."""
    def cb(self, future):
        cb = tl.PushAdapterCallback.__new__(tl.PushAdapterCallback)
        cb.repo_id, cb.run_name, cb.full_keep, cb.full = "u/r", "run", 2, []
        cb.api = mock.Mock(); cb.api.upload_folder.return_value = future
        return cb

    def test_readme_is_left_out_and_success_is_quiet(self):
        from concurrent.futures import Future
        f = Future(); cb = self.cb(f)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "CHECKPOINT_COMPLETE.json").write_text("{}")
            cb.push_full(Path(d), 715)
        self.assertIn("README.md", cb.api.upload_folder.call_args.kwargs["ignore_patterns"])
        with mock.patch("builtins.print") as out:
            f.set_result(None)
        self.assertFalse(any("failed" in str(c) for c in out.call_args_list))

    def test_a_failed_background_upload_is_reported(self):
        from concurrent.futures import Future
        f = Future(); cb = self.cb(f)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "CHECKPOINT_COMPLETE.json").write_text("{}")
            cb.push_full(Path(d), 715)
        with mock.patch("builtins.print") as out:
            f.set_exception(ValueError("Invalid metadata in README.md"))
        self.assertTrue(any("full upload failed @ step 715" in str(c) for c in out.call_args_list))


if __name__ == "__main__":
    unittest.main()
