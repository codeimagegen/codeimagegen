"""sft_fp16 on CPU: skipped updates are counted from the scale dropping, and the resume patch hands torch the plain
optimizer. The numerics (no overflow at scale 1024, the loss against bf16) need GPUs: the smoke run checks them."""
import contextlib, io, types, unittest
from unittest import mock
import torch
import torch.distributed.checkpoint.state_dict as dcp_state_dict
from accelerate.optimizer import AcceleratedOptimizer
import sft_fp16

class Scaler:
    def __init__(self, scale): self.scale = scale
    def get_scale(self): return self.scale

def step(cb, scaler, after, n, rank0=True):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cb.on_step_begin(None, None, None); scaler.scale = after
        cb.on_step_end(None, types.SimpleNamespace(global_step=n, is_world_process_zero=rank0), None)
    return out.getvalue()

class Fp16Tests(unittest.TestCase):
    def test_a_drop_of_the_scale_counts_as_a_skipped_update_and_says_so(self):
        s = Scaler(1024.); cb = sft_fp16.Fp16Steps(s)
        self.assertIn("[fp16] step 7: gradient overflow, update skipped; loss scale now 512", step(cb, s, 512., 7))
        self.assertEqual(cb.skipped, 1)

    def test_a_steady_or_growing_scale_is_not_a_skip(self):
        s = Scaler(1024.); cb = sft_fp16.Fp16Steps(s)
        self.assertEqual(step(cb, s, 1024., 1) + step(cb, s, 2048., 2), ""); self.assertEqual(cb.skipped, 0)

    def test_other_ranks_count_the_skip_without_printing(self):
        s = Scaler(1024.); cb = sft_fp16.Fp16Steps(s)
        self.assertEqual(step(cb, s, 512., 3, rank0=False), ""); self.assertEqual(cb.skipped, 1)

    def test_resume_patch_hands_torch_the_unwrapped_optimizer(self):
        saved = {n: getattr(dcp_state_dict, n) for n in ("get_optimizer_state_dict", "set_optimizer_state_dict")}
        got = []
        try:
            for n in saved:
                setattr(dcp_state_dict, n, lambda model, optimizers, *a, _n=n, **k: got.append((_n, optimizers)))
            sft_fp16.unwrap_accelerate_optimizer()
            opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
            wrapped = AcceleratedOptimizer.__new__(AcceleratedOptimizer); wrapped.optimizer = opt  # no Accelerator needed
            twice = AcceleratedOptimizer.__new__(AcceleratedOptimizer); twice.optimizer = wrapped
            dcp_state_dict.get_optimizer_state_dict(None, wrapped)
            dcp_state_dict.set_optimizer_state_dict(None, wrapped)   # the resume path: the one that stepped the scaler
            dcp_state_dict.set_optimizer_state_dict(None, twice); dcp_state_dict.set_optimizer_state_dict(None, opt)
        finally:
            for n, f in saved.items(): setattr(dcp_state_dict, n, f)
        self.assertEqual([n for n, _ in got], ["get_optimizer_state_dict"] + ["set_optimizer_state_dict"] * 3)
        self.assertTrue(all(o is opt for _, o in got))

    def test_use_fp16_swaps_in_the_scaler_and_installs_the_patch_and_the_counter(self):
        saved = {n: getattr(dcp_state_dict, n) for n in ("get_optimizer_state_dict", "set_optimizer_state_dict")}
        added = []
        t = types.SimpleNamespace(accelerator=types.SimpleNamespace(scaler=object()), add_callback=added.append)
        try:
            with mock.patch("torch.amp.GradScaler") as made:         # a real one switches itself off without CUDA
                steps = sft_fp16.use_fp16(t, 512.)
            patched = [getattr(dcp_state_dict, n) is not f for n, f in saved.items()]
        finally:
            for n, f in saved.items(): setattr(dcp_state_dict, n, f)
        made.assert_called_once_with("cuda", init_scale=512., growth_interval=400)
        self.assertIs(t.accelerator.scaler, made.return_value); self.assertEqual(patched, [True, True])
        self.assertEqual(added, [steps]); self.assertIs(steps.scaler, made.return_value)
        with self.assertRaises(AssertionError):                      # fp16 asked for, but the Trainer built no scaler
            sft_fp16.use_fp16(types.SimpleNamespace(accelerator=types.SimpleNamespace(scaler=None), add_callback=added.append), 512.)

if __name__ == "__main__":
    unittest.main()
