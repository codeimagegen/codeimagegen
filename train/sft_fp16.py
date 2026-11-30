"""fp16 for SFT, set up the way the GRPO trainer sets it up (grpo/t2i/trainer.py, --precision fp16; docs/RUNNING.md
"Trainer precision"), so both stages train in one precision. A copy of that set-up, not shared code: the GRPO trainer
stays untouched. If one side changes, change the other.

Why fp16: bf16 distorts the LoRA gradient of the first ~30 layers (cosine to the fp32 gradient 0.53 in layers 0-15 and
0.84 over all layers; fp16 with loss scaling 0.955 and 0.990, measured for GRPO), at the same speed and memory.
The frozen weights load in fp16 and LoRA keeps fp32 masters (PEFT's default).

Checked on the SFT loss itself (token mean / accumulation 4, raw base, two examples of 3k and 5k tokens, an offline
probe), cosine to fp32 in layers 0-15 / over all layers:
  bf16                 0.77-0.84 / 0.93-0.94
  fp16, scale 1        0.76-0.79 / 0.87-0.89   (underflow)
  fp16, scale 32       0.93-0.97 / 0.97-0.99
  fp16, scale 256-16384  0.96-0.97 / 0.985-0.992   (1024, where a run starts, is in the middle)
  fp16, scale 65536    non-finite gradient (overflow: the scaler skips the update and halves the scale)
The scale doubles after every 400 updates without an overflow, so an 1,100-update run reaches 4096: still in range.
"""
import torch
from transformers import TrainerCallback


class Fp16Steps(TrainerCallback):
    """Counts the updates the scaler skipped. The scale only drops on an overflow; accelerate's step_was_skipped can't
    tell, because fused AdamW skips inside the kernel."""

    def __init__(self, scaler):
        self.scaler, self.before, self.skipped = scaler, None, 0

    def on_step_begin(self, args, state, control, **kwargs):
        self.before = self.scaler.get_scale()

    def on_step_end(self, args, state, control, **kwargs):
        scale = self.scaler.get_scale()
        if self.before is not None and scale < self.before:
            self.skipped += 1
            if state.is_world_process_zero:
                print(f"[fp16] step {state.global_step}: gradient overflow, update skipped; loss scale now {scale:g}", flush=True)


def unwrap_accelerate_optimizer():
    """Resuming under FSDP2, torch's set_optimizer_state_dict steps the optimizer once to build empty state. accelerate
    1.14 hands it its wrapper, so that also steps the GradScaler, which fails before any loss is scaled ("Attempted step
    but _scale is None"). accelerate's main branch unwraps the optimizer first (_unwrap_optimizer); same here."""
    import torch.distributed.checkpoint.state_dict as dcp_state_dict
    from accelerate.optimizer import AcceleratedOptimizer
    for name in ("get_optimizer_state_dict", "set_optimizer_state_dict"):
        def unwrapped(model, optimizers, *args, _torch_fn=getattr(dcp_state_dict, name), **kwargs):
            while isinstance(optimizers, AcceleratedOptimizer):
                optimizers = optimizers.optimizer
            return _torch_fn(model, optimizers, *args, **kwargs)
        setattr(dcp_state_dict, name, unwrapped)


def use_fp16(trainer, init_scale):
    """Give a Trainer built with fp16=True the GRPO trainer's scaler; returns the callback that counts skipped updates.

    The same scaler accelerate builds, but starting at init_scale: its 65536 overflows to NaN on this model and 1
    underflows; 256-1024 work. The optimizer picks it up in train(). Under FSDP2 the inf check spans all ranks, so they
    skip a step together. Not ShardedGradScaler: its [1]-shaped found_inf breaks fused AdamW."""
    assert trainer.accelerator.scaler is not None, "fp16 without a grad scaler"
    trainer.accelerator.scaler = torch.amp.GradScaler("cuda", init_scale=init_scale, growth_interval=400)
    unwrap_accelerate_optimizer()
    steps = Fp16Steps(trainer.accelerator.scaler)
    trainer.add_callback(steps)
    return steps
