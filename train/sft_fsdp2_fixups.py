"""Two things accelerate's FSDP2 preparation (cpu_ram_efficient_loading, as train_lora.py runs it) cannot handle. Qwen3.5
has neither, Gemma 4 has both (found before the first Gemma SFT run; train/sft_fsdp2_fixups_test.py):

- An output embedding tied to the input embedding. accelerate gives the embedding its own FSDP group and leaves the head in
  the root group, and torch refuses a parameter "shared with a parameter already managed by another FSDP group" at the
  first forward. The head gets its own frozen copy. Both are frozen under LoRA, so the outputs do not change; it costs
  one more vocabulary matrix (Gemma 4 31B: 2.8 GB in bf16).
- Persistent buffers (Gemma's per-layer `layer_scalar`, 0.036 to 0.99 in the real checkpoint). accelerate's
  fsdp2_load_full_state_dict treats every state-dict entry as a sharded parameter and fails on a plain tensor
  ("'Tensor' object has no attribute 'device_mesh'"). Marked non-persistent, they stay out of that state dict and accelerate
  re-registers each rank's own copy instead. That is right only while every rank has loaded the real checkpoint (it does:
  torch.distributed is not initialised yet when train_lora.py calls from_pretrained, so transformers' rank-0-only loading
  does not apply). BufferCheck proves it on every run: at the start of training each rank must still hold what it
  loaded, and all ranks must hold the same.

Nothing changes for a model with untied embeddings and no persistent buffers. Only the adapter is saved, so neither
change reaches a checkpoint.
"""
import torch
from transformers import TrainerCallback


def prepare_model_for_fsdp2(model):
    """Apply both changes to a freshly loaded base model, in place. Returns {buffer name: its value} for the buffers that
    were persistent (empty for Qwen), for BufferCheck."""
    head, emb = model.get_output_embeddings(), model.get_input_embeddings()
    untied = head is not None and emb is not None and head.weight is emb.weight
    if untied:
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
        for cfg in (model.config, getattr(model.config, "text_config", None)):
            if cfg is not None:
                cfg.tie_word_embeddings = False  # accelerate calls tie_weights() twice while preparing
    kept = {}
    for name, mod in model.named_modules():
        for b in list(mod._buffers):
            if b not in mod._non_persistent_buffers_set and mod._buffers[b] is not None:
                kept[f"{name}.{b}" if name else b] = mod._buffers[b].detach().float().cpu().clone()
                mod._non_persistent_buffers_set.add(b)
    if untied or kept:
        print(f"[fsdp2] output embedding {'untied from the input embedding' if untied else 'was not tied'}; "
              f"{len(kept)} persistent buffers kept per rank", flush=True)
    return kept


def buffer_checksum(values):
    return float(sum(v.double().abs().sum() for v in values))


class BufferCheck(TrainerCallback):
    """Fail at the start of training unless every buffer prepare_model_for_fsdp2 kept still has the value this rank
    loaded, and every rank has the same ones. A rank that came out of FSDP preparation with empty or zero buffers would
    otherwise train a different model without any error."""
    def __init__(self, kept):
        self.kept = kept

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.kept:
            return
        now = dict(model.named_buffers())
        for name, want in self.kept.items():
            have = [v for k, v in now.items() if k == name or k.endswith("." + name)]  # PEFT prefixes the names
            if len(have) != 1 or not torch.equal(have[0].detach().float().cpu(), want):
                raise RuntimeError(f"buffer {name} changed during FSDP preparation ({len(have)} matches)")
        s = buffer_checksum(self.kept.values())
        lo = hi = s
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor([s, -s], dtype=torch.float64, device=args.device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            lo, hi = float(t[0]), -float(t[1])
        if not (lo == hi == s and s > 0):
            raise RuntimeError(f"the ranks do not hold the same buffers: this rank {s}, lowest {lo}, highest {hi}")
        if state.is_world_process_zero:
            print(f"[fsdp2] {len(self.kept)} buffers identical on every rank and unchanged since loading (checksum {s:.6g})", flush=True)
