"""T2I GRPO trainer (TRL 1.12.0 GRPOTrainer with hooks).

DAPO loss, LoRA, render isolation and a checkpoint/commit/amendment protocol for resumes.
T2I-specific: prompts come from a frozen pool file (SFT system prompt, raw user prompt); the reward is the judge model's
score (grpo.t2i.reward_server --judge code|imagecode|image|combined|...); the blank gate is the T2I
SFT data gate (grpo.t2i.rendering); the policy is bound by its merged-weight checksums; metrics report the judge's
components, gate rates and within-group spread by prompt split (exploration check).
"""
from __future__ import annotations

import argparse
import collections
import errno
import functools
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from grpo.state import atomic_json, digest, file_hash, stats
from grpo.t2i.rendering import BLANK_METRIC, TECHNIQUES, render_batch_t2i, technique
from grpo.t2i.reward import PENALTY, policy_provenance, verify_checkpoint
from grpo.exec_failures import failure_rows, log_abort, log_table
from grpo import amendment
from grpo.t2i import resume as resume_guard
from train.system_prompt import SYSTEM_PROMPT

# The code a run's rollouts and rewards go through: a resume with any of them changed needs --amend-resume.
FINGERPRINTED_SOURCES = (
    "grpo/t2i/trainer.py", "grpo/distributed.py", "grpo/rendering.py", "renderer/render_worker.mjs",
    "renderer/render_baseline.js", "grpo/state.py", "grpo/exec_failures.py",
    "grpo/amendment.py", "grpo/t2i/rendering.py", "grpo/t2i/reward.py", "grpo/t2i/reward_server.py",
    "grpo/t2i/resume.py", "train/bases.py", "grpo/blank.py", "train/system_prompt.py")


# The reward server waits up to GRPO_RELAY_TIMEOUT_S for a step's scores; the trainer waits that long plus a margin.
POST_TIMEOUT_S = float(os.environ.get("GRPO_RELAY_TIMEOUT_S", "3600")) + 600


def post(url, endpoint, payload, timeout=None):
    data = json.dumps(payload, allow_nan=False).encode()
    for attempt in range(3):
        try:
            request = urllib.request.Request(url + endpoint, data=data,
                                           headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=POST_TIMEOUT_S if timeout is None else timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc
        except TimeoutError:
            # Sent, no reply in time: the server is still on it, and a resend would only queue behind it (one thread).
            # A connect timeout comes as URLError and is retried below.
            raise
        except (urllib.error.URLError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(1)  # same request ID/payload; server deduplicates


def batch_layout(group_size, groups, world_size):
    count = group_size * groups
    if group_size < 2 or groups < 1 or world_size < 1 or count % world_size:
        raise ValueError("Global generation batch must contain full groups and divide across ranks")
    return dict(batch=count, accumulation=count // world_size)


def technique_metrics(rows):
    """Per update, for each way of drawing (grpo.t2i.rendering.technique): its share of the rollouts, and, where it
    occurs, the share of those that failed (blank, code error, timeout: -1) and their mean reward."""
    metrics = {}
    for t in TECHNIQUES:
        mine = [r for r in rows if r["technique"] == t]
        metrics[f"technique/{t}_share"] = len(mine) / len(rows)
        if mine:
            metrics[f"technique/{t}_failure_rate"] = sum(r["reward_status"] != "ok" for r in mine) / len(mine)
            metrics[f"technique/{t}_reward_mean"] = sum(r["total"] for r in mine) / len(mine)
    return metrics


def spread_metrics(result, fields):
    """What the update can learn from: the mean |advantage| over all rollouts (failed renders included), and the
    within-group spread of each judge component over the valid images, averaged over groups with at least two (a
    group's total spread alone can't tell one component's signal from another's noise). fields: the judge's components,
    as the reward service reports them (code: score; combined: code_score, image_score)."""
    metrics = {"reward/abs_advantage_mean": sum(abs(r["advantage"]) for r in result["rows"]) / len(result["rows"])}
    for field in fields:
        stds = [g[field]["std"] for g in result["groups"] if g[field].get("n", 0) >= 2]
        if stds:
            metrics[f"reward/{field}_within_group_std_mean"] = sum(stds) / len(stds)
    return metrics


# Shared cluster disks fill without warning, and a full disk kills a job mid-save.
# Env, not CLI: the resume fingerprint covers CLI arguments.
MIN_FREE_GB = float(os.environ.get("GRPO_MIN_FREE_GB", "10"))
SPACE_WAIT_S = float(os.environ.get("GRPO_SPACE_WAIT_S", "7200"))
SKIPPED_SAVES = set()


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def wait_for_space(path, agree, min_gb=MIN_FREE_GB, max_wait_s=SPACE_WAIT_S, poll_s=300, sleep=time.sleep):
    """Pause (all ranks together) until the output disk has min_gb free; False if it never does within max_wait_s."""
    waited = 0
    while not agree(free_gb(path) >= min_gb):
        if waited >= max_wait_s:
            print(f"[disk] still < {min_gb} GB free after {waited:.0f}s; continuing", flush=True)
            return False
        print(f"[disk] < {min_gb} GB free on {path}; pausing before the next update", flush=True)
        sleep(poll_s)
        waited += poll_s
    return True


FULL_GB = 1.


def disk_full(error, path):
    """A save that ran out of space: ENOSPC anywhere in the exception chain, or any error while the disk is now under
    FULL_GB free. torch.save (RuntimeError "unexpected pos") and safetensors (SafetensorError) carry no errno: catching
    OSError alone turned a full disk mid-save into a crash."""
    e = error
    while e is not None:
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return True
        e = e.__cause__ or e.__context__
    return free_gb(path) < FULL_GB


def guarded_save(save, partial, agree, is_main, min_gb=MIN_FREE_GB):
    """Run a checkpoint save unless the disk is nearly full; abandon it (all ranks agree) if it fills mid-write.
    Returns 'saved', 'skipped' or 'abandoned'. Other errors propagate."""
    if not agree(free_gb(partial.parent) >= min_gb):
        return "skipped"
    ok = True
    try:
        save()
    except Exception as e:
        if not disk_full(e, partial.parent):
            raise
        ok = False
    if not agree(ok):
        if is_main:
            shutil.rmtree(partial, ignore_errors=True)
        return "abandoned"
    return "saved"


def latest_checkpoint(output):
    candidates = sorted(Path(output).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    committed = [p for p in candidates if (p / "run-complete.json").exists()]
    if candidates and not committed:
        raise ValueError("Checkpoints exist but none has matching committed reward state")
    if not committed:
        return None
    verify_checkpoint(committed[-1])  # corrupted committed state must not silently roll back
    return committed[-1]


def lora_state_dict(model, keep):
    """The LoRA weights of an FSDP2-sharded PEFT model, gathered whole (to CPU where keep, else dropped). That is all
    PEFT's save_pretrained keeps (bias="none": the "lora_" keys) of the full state dict transformers gathers for it under
    FULL_STATE_DICT: 353 MB of communication instead of the whole 54 GB model. Every rank must call it."""
    state = {}
    for k, v in model.state_dict().items():
        if "lora_" in k:
            full = v.to(v.device_mesh.device_type).full_tensor()  # gathered on GPU, also when FSDP offloads to CPU
            if keep:
                state[k] = full.cpu()
    return state


def load_lora(model, checkpoint):
    """Resume an FSDP2-sharded PEFT model's LoRA weights: every rank takes its own shard of the whole tensors in the
    checkpoint's adapter_model.safetensors, then checks the result against the file. Every rank must call it.

    transformers resumes through accelerate's load_fsdp_model, which reads pytorch_model_fsdp.bin: rank 0's shards only,
    loaded on rank 0 only. The other ranks silently kept their fresh LoRA (A random, B zero): 3/4 of the adapter on 4
    GPUs was lost at every resume."""
    import torch
    from safetensors.torch import load_file
    from torch.distributed.tensor import distribute_tensor
    saved = load_file(str(Path(checkpoint) / "adapter_model.safetensors"))
    # The names PEFT saves under: no activation-checkpoint wrapper, no adapter name.
    params = {k.replace("_checkpoint_wrapped_module.", "").replace(f".{model.active_adapter}", ""): p
              for k, p in model.named_parameters() if "lora_" in k}
    if params.keys() != saved.keys():
        raise ValueError(f"{checkpoint}: adapter tensors differ from the model's LoRA "
                         f"(missing {sorted(params.keys() - saved.keys())[:3]}, extra {sorted(saved.keys() - params.keys())[:3]})")
    with torch.no_grad():
        for k, p in params.items():
            if saved[k].shape != p.shape or saved[k].dtype != p.dtype:
                raise ValueError(f"{checkpoint}: {k} is {saved[k].dtype}{list(saved[k].shape)}, the model's {p.dtype}{list(p.shape)}")
            # Every rank has the whole tensor, so no rank sends: each keeps its shard (on GPU, then into its params,
            # which may be offloaded to CPU).
            p.to_local().copy_(distribute_tensor(saved[k], p.device_mesh, p.placements, src_data_rank=None).to_local())
        for k, p in params.items():
            if not torch.equal(p.to(p.device_mesh.device_type).full_tensor().cpu(), saved[k]):
                raise RuntimeError(f"{checkpoint}: {k} did not load")


def merged_named_params(model, fix_name, stats=None):
    """The weights vLLM serves, named as vLLM expects, for an FSDP2-sharded PEFT LoRA model, without changing the model.
    Every rank must iterate it: gathering a tensor is a collective.

    TRL 1.12.0 merges in place on the 16-bit base (merge_adapter, read, unmerge_adapter): vLLM got bf16(W + dW), rounded
    from an already rounded dW, and W + dW - dW != W left the frozen base drifting (~0.28% of its elements per sync with
    step 500's dW). Here each LoRA layer's W + scale * B @ A is computed in fp32 from the whole tensors (B @ A in fp64,
    so TF32 can't touch it) and rounded once to the model dtype; the model is only read. Otherwise TRL's
    _iter_fsdp2_params: the same names, order, dtypes and shapes.

    stats, if given, gets update_retained: how much of the update survives that rounding, sum <served - W, dW> /
    sum |dW|^2 over all LoRA layers (None while dW is 0). A bf16 merge kept only 15-28% of it at step 50."""
    import torch
    from peft.tuners.lora import LoraLayer
    adapter = model.active_adapter
    state = model.state_dict()
    # State-dict names lack the activation-checkpoint wrapper's "_checkpoint_wrapped_module." (its hook strips it); module
    # paths keep it.
    layers = {p.replace("_checkpoint_wrapped_module.", ""): m for p, m in model.named_modules() if isinstance(m, LoraLayer)}

    def whole(t):  # gathered on GPU, also when FSDP offloads to CPU
        return t.to(t.device_mesh.device_type).full_tensor() if hasattr(t, "full_tensor") else t

    # Per layer (sum <served - W, dW>, sum |dW|^2), added up only at the end: vLLM's NCCL producer consumes this generator
    # on rotating CUDA streams, so a running GPU total would be read on one stream while another still writes it.
    parts = []
    for name, param in state.items():
        if "lora_" in name:
            continue  # served inside their base layer
        if "modules_to_save" in name or "original_module" in name:
            raise ValueError(f"{name}: modules_to_save is not supported")
        w = whole(param)
        if name.endswith(".base_layer.weight"):
            path = name.removesuffix(".base_layer.weight")
            layer = layers.get(path)
            if (layer is None or layer.merged or layer.use_dora.get(adapter)
                    or getattr(layer, "fan_in_fan_out", False)):
                raise ValueError(f"{path}: expected an unmerged plain LoRA layer")
            a = whole(state[f"{path}.lora_A.{adapter}.weight"]).double()
            b = whole(state[f"{path}.lora_B.{adapter}.weight"]).double()
            delta = ((b @ a) * layer.scaling[adapter]).float()
            if delta.shape != w.shape:
                raise ValueError(f"{path}: B @ A is {list(delta.shape)}, the weight {list(w.shape)}")
            served = (w.float() + delta).to(w.dtype)
            if stats is not None:
                parts.append(torch.stack((((served.float() - w.float()) * delta).sum(), delta.square().sum())))
            w = served
        yield fix_name(name.removeprefix("base_model.model.").replace(".base_layer", "")), w
    if stats is not None:
        if parts and parts[0].is_cuda:
            torch.cuda.synchronize()  # every stream's sums are written
        applied, squared = torch.stack(parts).double().sum(0).tolist() if parts else (0., 0.)
        stats["update_retained"] = applied / squared if squared > 0 else None


# Inputs of a TRL 1.12.0 micro-batch (text-only, our config) that run along the completion, and those that don't.
COMPLETION_INPUTS = ("completion_ids", "completion_mask", "sampling_per_token_logps", "old_per_token_logps",
                     "ref_per_token_logps", "importance_sampling_ratio", "tool_mask")
OTHER_INPUTS = ("prompt_ids", "prompt_mask", "advantages", "num_items_in_batch")


def trim_completion_padding(batch):
    """A micro-batch without the right padding all its completions share. TRL pads every completion to the longest on
    its rank; the policy is causal, so real tokens never see the padding, and the loss masks it out (its normaliser is
    the global token count). Only the forward and backward cost of the padding goes."""
    unknown = set(batch) - set(COMPLETION_INPUTS) - set(OTHER_INPUTS)
    if unknown:
        raise ValueError(f"Unknown micro-batch inputs {sorted(unknown)}: can't tell whether they run along the completion")
    used = batch["completion_mask"].any(0).nonzero()
    length = int(used.max()) + 1 if used.numel() else 1
    return {k: v[:, :length] if k in COMPLETION_INPUTS else v for k, v in batch.items()}


class ResumedEpochOrder:
    """Trainer mixin: a resumed run walks the prompts in the order an uninterrupted run would.

    TRL's RepeatSampler seeds its generator once and draws one permutation per epoch. A resume builds a new sampler, and
    transformers (5.17) starts at the resumed epoch without iterating the earlier ones, so a resume past epoch 1 got
    epoch 1's order again: in the resumed epoch some prompts came twice and others never. The sampler
    draws the permutations of the epochs already trained before its next one, as an uninterrupted run's generator has."""
    resumed_epochs = 0

    def _init_training_state(self, *args, **kwargs):
        epochs_trained, steps_in_epoch = super()._init_training_state(*args, **kwargs)
        self.resumed_epochs = epochs_trained
        return epochs_trained, steps_in_epoch

    def _get_train_sampler(self, dataset=None):
        return epoch_resumed_sampler(super()._get_train_sampler(dataset), lambda: self.resumed_epochs)


def epoch_resumed_sampler(sampler, epochs_trained):
    """sampler (a TRL RepeatSampler), rebuilt to draw epochs_trained() permutations first once training starts."""
    import torch
    from trl.trainer.utils import RepeatSampler

    class EpochResumedSampler(RepeatSampler):
        drawn = 0  # permutations drawn by this sampler's generator

        def __iter__(self):
            if self.shuffle:
                for _ in range(epochs_trained() - self.drawn):  # nothing on a fresh start: epochs_trained() is 0
                    torch.randperm(self.num_samples, generator=self.generator)
                self.drawn = max(self.drawn, epochs_trained()) + 1
            return super().__iter__()

    return EpochResumedSampler(data_source=sampler.data_source, mini_repeat_count=sampler.mini_repeat_count,
                               batch_size=sampler.batch_size, repeat_count=sampler.repeat_count,
                               shuffle=sampler.shuffle, seed=sampler.seed)


class SharedForwardImportanceSampling:
    """GRPOTrainer mixin (TRL 1.12.0): the vLLM importance-sampling ratio from the training forward's log-probs, instead
    of TRL's extra no-grad forward over the whole batch before training (5.2 s of an 89 s update on 4x H100).

    TRL needs the old policy's log-probs for the ratio. With vLLM it always runs that forward, but when no optimizer step
    falls between generation and training (checked below) the old policy is the current one: the training forward gives
    the same log-probs, up to float noise. TRL itself relies on this without vLLM (old = per_token_logps.detach() in
    _compute_loss). The ratio's clipping, NaN handling and sampling/* metrics are TRL's, done after the training forward."""
    loss_inputs = None  # the micro-batch _compute_loss is working on, while its forward runs

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.use_vllm and self.vllm_importance_sampling_correction
                and self.vllm_importance_sampling_mode == "token_truncate" and self.loss_type != "vespo"
                and not self.use_liger_kernel and self.num_iterations == 1
                and self.args.gradient_accumulation_steps % self.args.steps_per_generation == 0):
            raise ValueError("Shared-forward importance sampling needs vLLM with token_truncate correction, no VESPO or "
                             "Liger loss, and no optimizer step between generation and training (num_iterations=1, "
                             "gradient_accumulation_steps a multiple of steps_per_generation)")
        self.sampling_stats = []

    def _generate_and_score_completions(self, inputs):
        # Off, TRL skips the old-logps forward and the ratio; it still returns vLLM's sampling log-probs.
        self.vllm_importance_sampling_correction = False
        self.sampling_stats = []
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            self.vllm_importance_sampling_correction = True

    def _compute_loss(self, model, inputs):
        self.loss_inputs = inputs
        try:
            return super()._compute_loss(model, inputs)
        finally:
            self.loss_inputs = None

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if self.loss_inputs is not None:  # the training forward: _compute_loss applies the ratio after it
            self.importance_sampling(self.loss_inputs, result[0].detach(), result[1])
        return result

    def importance_sampling(self, inputs, old_per_token_logps, entropies=None):
        import torch
        sampling_per_token_logps = inputs["sampling_per_token_logps"]
        mask = inputs["completion_mask"] if "tool_mask" not in inputs else inputs["completion_mask"] * inputs["tool_mask"]
        # Tokens vLLM could not score (NaN) get ratio 1, as in TRL.
        per_token_logps_diff = torch.nan_to_num((old_per_token_logps - sampling_per_token_logps) * mask, nan=0.0)
        ratio = torch.clamp(torch.exp(per_token_logps_diff), min=self.vllm_importance_sampling_clip_min,
                            max=self.vllm_importance_sampling_clip_max)
        inputs["importance_sampling_ratio"] = ratio
        delta = torch.abs(old_per_token_logps - sampling_per_token_logps)
        mask = mask.bool()
        entropy = entropies.detach()[mask].float() if entropies is not None else delta.new_zeros(0)
        self.sampling_stats.append((delta[mask & ~torch.isnan(delta)], ratio[mask], entropy))

    def training_step(self, *args, **kwargs):
        loss = super().training_step(*args, **kwargs)
        if len(self.sampling_stats) == self.args.steps_per_generation:
            self.log_sampling_stats()
        return loss

    def log_sampling_stats(self):
        """TRL's sampling/* metrics, over this rank's whole generation batch like TRL (all its micro-batches), then
        across ranks. After the backward, so the gather doesn't wait inside a timed forward."""
        import torch
        from trl.trainer.utils import nanmax, nanmin
        delta, ratio, entropy = (torch.cat(parts) for parts in zip(*self.sampling_stats))
        self.sampling_stats = []
        zero = torch.tensor(0.0, device=delta.device)
        gather, metrics = self.accelerator.gather, self._metrics["train" if self.model.training else "eval"]
        metrics["sampling/sampling_logp_difference/mean"].append(gather(delta.mean() if delta.numel() else zero).mean().item())
        metrics["sampling/sampling_logp_difference/max"].append(gather(delta.max() if delta.numel() else zero).max().item())
        metrics["sampling/importance_sampling_ratio/min"].append(nanmin(gather(ratio.min() if ratio.numel() else zero)).item())
        metrics["sampling/importance_sampling_ratio/mean"].append(gather(ratio.mean() if ratio.numel() else zero).nanmean().item())
        metrics["sampling/importance_sampling_ratio/max"].append(nanmax(gather(ratio.max() if ratio.numel() else zero)).item())
        # The tail of the per-token entropy (TRL logs only its mean): a position close to uniform over the vocabulary
        # (10-11 nats) appeared in failing programs well before the mean entropy moved.
        # p99 is each rank's, averaged; the fractions are exact over all ranks.
        n = gather(torch.tensor(float(entropy.numel()), device=delta.device)).sum().clamp(min=1.)
        metrics["entropy/max"].append(gather(entropy.max() if entropy.numel() else zero).max().item())
        metrics["entropy/p99"].append(gather(entropy.quantile(.99) if entropy.numel() else zero).mean().item())
        for t in (4, 8):
            metrics[f"entropy/frac_gt_{t}"].append((gather((entropy > t).sum().float()).sum() / n).item())


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--reward-url", default="http://127.0.0.1:8766")
    ap.add_argument("--vllm-port", type=int, default=8010)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--groups-per-update", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-scheduler", choices=["constant", "linear", "cosine"], default="constant",
                    help="linear / cosine: from --lr down to 0 at --steps, no warmup")
    ap.add_argument("--kl", type=float, default=0.)
    ap.add_argument("--max-grad-norm", type=float, default=1.,
                    help="gradient-norm clipping threshold. 1.0 (TRL's default) never engages here: the norm is about "
                         "0.01 at r=64/alpha=32 and scales with alpha / sqrt(r). A resume must keep it")
    ap.add_argument("--stop-failed-rate", type=float, default=0.,
                    help="stop rule for the stability experiments: save and end the run once more than this fraction "
                         "of an update's programs failed for --stop-patience updates in a row, or over half its "
                         "groups failed entirely. 0: off")
    ap.add_argument("--stop-patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-completion", type=int, default=8192)
    ap.add_argument("--lora-r", type=int, default=16, help="LoRA rank (r=128 fits on 4x H100 80 GB without offload: 65 GiB reserved)")
    ap.add_argument("--lora-alpha", type=int, default=None,
                    help="LoRA alpha; default 2 x --lora-r, so the update scale alpha/r stays 2 as in the r=16, alpha=32 runs")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16",
                    help="fp32: fp32 weights and activations with TF32 matmuls (near-exact LoRA gradients, 2x memory); "
                         "fp16: fp16 compute with loss scaling (close to fp32 at bf16 speed and memory). "
                         "docs/RUNNING.md 'Trainer precision'")
    ap.add_argument("--fp16-init-scale", type=float, default=1024.,
                    help="fp16 starting loss scale: 65536 overflows on this model and 1 underflows; 256-1024 work")
    ap.add_argument("--save-steps", type=int, default=5)
    ap.add_argument("--keep-every", type=int, default=50,
                    help="checkpoints at multiples of this keep their adapter in eval-adapters/ when pruned (a multiple of --save-steps)")
    ap.add_argument("--render-concurrency", type=int, default=16)
    ap.add_argument("--render-timeout-ms", type=int, default=60000)
    ap.add_argument("--report-to", choices=["none", "wandb"], default="wandb")
    ap.add_argument("--run-name", default="t2i-grpo")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--amend-resume", default=None, metavar="REASON",
                    help="allow resuming with changed SOURCE files only (see grpo/amendment.py); the reason is recorded")
    a = ap.parse_args()
    if a.lora_r < 1:
        ap.error(f"--lora-r {a.lora_r} must be at least 1")
    if a.lora_alpha is None:
        a.lora_alpha = 2 * a.lora_r  # resolved here so run-config.json records the alpha the run used
    if a.max_grad_norm <= 0:
        ap.error(f"--max-grad-norm {a.max_grad_norm} must be positive")
    if a.keep_every < 1 or a.keep_every % a.save_steps:
        ap.error(f"--keep-every {a.keep_every} must be a multiple of --save-steps {a.save_steps}: no checkpoint would be kept")
    return a


def main():
    a = arguments()
    # Without torchrun WORLD_SIZE is unset: world is 2 here and the check below (default 1) refuses to start.
    world = int(os.environ.get("WORLD_SIZE", "2"))
    layout = batch_layout(a.group_size, a.groups_per_update, world)
    if a.dry_run:
        print(json.dumps(dict(group_size=a.group_size, groups_per_update=a.groups_per_update,
                             world_size=world, lora_r=a.lora_r, lora_alpha=a.lora_alpha, **layout), indent=2))
        return
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from grpo.distributed import gather_rollouts, main_process_call

    if importlib.metadata.version("trl") != "1.12.0":
        raise RuntimeError("GRPO hooks require TRL 1.12.0; validate adapter before upgrading")
    if int(os.environ.get("WORLD_SIZE", "1")) != world:
        raise ValueError("Launch through torchrun")
    if os.environ.get("ACCELERATE_USE_FSDP") != "true":
        raise ValueError("ACCELERATE_USE_FSDP=true is required")
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    resume = latest_checkpoint(a.output)
    with urllib.request.urlopen(a.reward_url, timeout=30) as response:
        service = json.load(response)
    if (service["config"]["group_size"], service["config"]["groups_per_update"]) != (a.group_size, a.groups_per_update):
        raise ValueError("Reward service/trainer grouping mismatch")
    provenance = service["config"]["provenance"]
    judge_fields = service["fields"]  # what the judge scores; the reward service is the authority
    if provenance["policy"] != policy_provenance(a.model):
        raise ValueError("Reward service is bound to a different starting policy")
    decoding = provenance["generation"]
    for k, v in dict(temperature=1., top_p=.95, top_k=20, max_tokens=a.max_completion, enable_thinking=False).items():
        if decoding[k] != v:
            raise ValueError(f"Seed/trainer decoding mismatch: {k}")
    renderer = provenance["renderer"]
    if (renderer.get("blank_metric"), renderer.get("blank_std")) != (BLANK_METRIC, 1.0):
        raise ValueError("Reward service blank gate differs from the trainer's")
    if renderer.get("baseline_sha256") != file_hash(ROOT / "renderer/render_baseline.js"):
        raise ValueError("Seed/trainer baseline renderer mismatch")
    if renderer.get("worker_sha256") != file_hash(ROOT / "renderer/render_worker.mjs"):
        raise ValueError("Seed/trainer render worker mismatch")
    runtime = dict(arguments=amendment.strip_cli_only({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}),
                   layout=layout, world_size=world, reward=service["config"],
                   prompts_sha256=file_hash(a.prompts),
                   triton_cache_dir=os.environ["TRITON_CACHE_DIR"],
                   versions={k: importlib.metadata.version(k) for k in ("trl", "transformers", "accelerate", "torch", "peft")},
                   fsdp_environment={k: v for k, v in os.environ.items() if k.startswith("FSDP_")},
                   # The sampler is part of the policy that generates: a resume on another vLLM, dtype, TP or MTP depth
                   # changes the rollouts and the importance ratios. Set by train.sh.
                   vllm=dict(version=importlib.metadata.version("vllm"), dtype=os.environ.get("GRPO_VLLM_DTYPE"),
                             tensor_parallel=os.environ.get("GRPO_VLLM_TP"), speculative_tokens=os.environ.get("GRPO_SPEC_K")),
                   # One run, one W&B history: a resume without the same project silently split it.
                   wandb=dict(entity=os.environ.get("WANDB_ENTITY"), project=os.environ.get("WANDB_PROJECT")) if a.report_to == "wandb" else {},
                   sources={p: file_hash(ROOT / p) for p in FINGERPRINTED_SOURCES})
    runtime["amendments"] = []
    if resume:
        saved = json.loads((resume / "run-config.json").read_text())
        runtime["amendments"], relocation = resume_guard.check_resume(saved, runtime, a.amend_resume, int(resume.name.rsplit("-", 1)[-1]))
        if int(os.environ.get("RANK", "0")) == 0:
            amendment.record(a.output, runtime["amendments"], saved.get("amendments", []))
            resume_guard.record_relocation(a.output, relocation)
            if runtime["amendments"] != saved.get("amendments", []):
                print(f"[amendment] resumed from {resume.name} with changed sources: {runtime['amendments'][-1]['reason']}", flush=True)

    fp16_scaler = None  # set after the trainer is built, for --precision fp16
    # The model family (train/bases.py): FSDP wrap class and LoRA targets. Qwen's are the values this trainer always used.
    sys.path.insert(0, str(ROOT / "train"))
    import bases
    base = bases.for_model_dir(a.model)

    # This rank's seconds per trainer phase in the current update (one entry per call, GPU-synchronized), and the
    # padded token count of each forward. Written per rank at step end as timing/phases-<step>-rank<r>.json.
    # Measurement only: no phase does anything differently.
    phases, forward_tokens = collections.defaultdict(list), collections.defaultdict(list)

    early_stop = dict(streak=0, reason=None)

    def watch_failures(rows, rewards):
        """--stop-failed-rate. Rank 0 broadcasts the rewards and every rank gathered the same rows, so every rank
        decides the same. A run that stalls with whole groups failing has no gradient left (one run ran 55 such
        steps); in the experiments one crisis already fails the run, so stopping loses nothing."""
        failed = [r == PENALTY for r in rewards]
        rate = sum(failed) / len(failed)
        early_stop["streak"] = early_stop["streak"] + 1 if rate > a.stop_failed_rate else 0
        groups = collections.defaultdict(list)
        for row, f in zip(rows, failed, strict=True):
            groups[row["label"]].append(f)
        dead = sum(all(g) for g in groups.values()) / len(groups)
        if early_stop["streak"] >= a.stop_patience:
            early_stop["reason"] = f"failed rate above {a.stop_failed_rate:g} for {early_stop['streak']} updates (now {rate:.2f})"
        elif dead > .5:
            early_stop["reason"] = f"{dead:.0%} of the groups failed entirely"

    class CheckpointsAndTiming(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            def restore():
                if resume:
                    return post(a.reward_url, "/restore", dict(step=state.global_step))
                if service["step"]:
                    raise ValueError("New trainer must start with unused reward state")
                return dict(step=0)
            main_process_call(restore)

        def on_step_begin(self, args, state, control, **kwargs):
            wait_for_space(a.output, agree)
            phases.clear(); forward_tokens.clear()
            self.begin = time.perf_counter()
            self.scale_before = fp16_scaler.get_scale() if fp16_scaler is not None else None

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = time.perf_counter() - self.begin
            # fp16: the scale after this step, and whether an overflow made every rank skip the update. The scale only
            # drops on an overflow; accelerate's step_was_skipped can't tell, because fused AdamW skips inside the kernel.
            scaling = dict(fp16_scale=fp16_scaler.get_scale(),
                           fp16_step_skipped=fp16_scaler.get_scale() < self.scale_before) if fp16_scaler is not None else {}
            if state.is_world_process_zero:
                atomic_json(a.output / "timing" / f"update-{state.global_step:06d}.json",
                            dict(step=state.global_step, update_s=elapsed, includes_checkpoint=False, **scaling))
                if scaling.get("fp16_step_skipped"):
                    print(f"[fp16] step {state.global_step}: gradient overflow, update skipped; loss scale now "
                          f"{scaling['fp16_scale']:g}", flush=True)
            rank = dist.get_rank()
            atomic_json(a.output / "timing" / f"phases-{state.global_step:06d}-rank{rank}.json",
                        dict(step=state.global_step, rank=rank, update_s=elapsed,
                             seconds={k: sum(v) for k, v in phases.items()}, calls=dict(phases),
                             forward_tokens=dict(forward_tokens)))
            if early_stop["reason"] and not control.should_training_stop:
                control.should_save = control.should_training_stop = True  # the save commits it
                if state.is_world_process_zero:
                    atomic_json(a.output / "stopped-early.json", dict(step=state.global_step, reason=early_stop["reason"]))
                    print(f"### STOPPED EARLY at step {state.global_step}: {early_stop['reason']}", flush=True)

        def on_save(self, args, state, control, **kwargs):
            if state.global_step in SKIPPED_SAVES:
                return  # every rank agreed the save did not happen; nothing to commit
            # Rank-local RNG/FSDP files must all exist before rank zero hashes them.
            dist.barrier()
            def commit():
                begin = time.perf_counter()
                path = a.output / f"checkpoint-{state.global_step}"
                atomic_json(path / "run-config.json", runtime)
                result = post(a.reward_url, "/checkpoint", dict(step=state.global_step))
                atomic_json(a.output / "timing" / f"reward-save-{state.global_step:06d}.json",
                            dict(step=state.global_step, reward_checkpoint_s=time.perf_counter() - begin))
                # Prune only after commit; keep at least three committed restore points.
                # Trainer rotation is disabled so a partial save cannot evict them.
                points = sorted((p for p in a.output.glob("checkpoint-*") if (p / "run-complete.json").exists()),
                                key=lambda p: int(p.name.split("-")[-1]))
                for old in points[:-3]:
                    if int(old.name.split("-")[-1]) % a.keep_every == 0:
                        protected = a.output / "eval-adapters" / old.name
                        protected.mkdir(parents=True, exist_ok=True)
                        for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "run-config.json"):
                            shutil.copy2(old / name, protected / name)
                    shutil.rmtree(old)
                return result
            main_process_call(commit)

    def agree(ok):
        if not (dist.is_available() and dist.is_initialized()):
            return bool(ok)
        t = torch.tensor([int(ok)], device=torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def unused_reward(**kwargs):
        raise RuntimeError("GRPO must use the global reward hook")

    class RenderGRPOTrainer(ResumedEpochOrder, SharedForwardImportanceSampling, GRPOTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.generation_record = None
            self.sync_seconds = 0.
            self.scoring = False  # inside _generate_and_score_completions: a forward there is the --kl reference pass
            original_sync = self.vllm_generation.sync_weights

            @functools.wraps(original_sync)
            def sync(*args, **kwargs):
                begin = time.perf_counter()
                try:
                    return original_sync(*args, **kwargs)
                finally:
                    self.sync_seconds = time.perf_counter() - begin
            self.vllm_generation.sync_weights = sync
            # TRL's in-place merge rounds the update away and drifts the frozen base (merged_named_params).
            vllm = self.vllm_generation
            if not (vllm._dist.fsdp_version == 2 and isinstance(vllm.model, PeftModel)):
                raise ValueError("merged_named_params serves an FSDP2-sharded PEFT model")
            self.sync_stats = {}
            vllm._iter_named_params = lambda: merged_named_params(vllm.model, vllm._fix_param_name_to_vllm, self.sync_stats)
            if self.accelerator.is_main_process:
                client = self.vllm_generation.vllm_client
                original_post = client._post

                @functools.wraps(original_post)
                def capture(url, **kwargs):
                    begin = time.perf_counter()
                    response = None
                    try:
                        response = original_post(url, **kwargs)
                        if url.endswith("/v1/completions"):
                            self.generation_record = dict(batch_s=time.perf_counter() - begin,
                                choices=[dict(token_ids=c["token_ids"], finish_reason=c["finish_reason"],
                                              prompt_tokens=len(c["prompt_token_ids"])) for c in response["choices"]])
                        return response
                    finally:
                        if url.endswith("/v1/completions"):
                            atomic_json(a.output / "generation-attempts" / f"{uuid.uuid4().hex}.json",
                                dict(step=self.state.global_step+1, batch_s=time.perf_counter()-begin,
                                     success=response is not None, job_id=os.environ.get("SLURM_JOB_ID"),
                                     completion_count=len(response["choices"]) if response else 0,
                                     output_tokens=sum(len(c["token_ids"]) for c in response["choices"]) if response else 0))
                client._post = capture

        def _timed(self, name, fn, *args, **kwargs):
            torch.cuda.synchronize()  # charge GPU work to the phase that queued it, not to the next one
            begin = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                torch.cuda.synchronize()
                phases[name].append(time.perf_counter() - begin)

        # Phase timers. training_step (one per micro-batch) contains everything else: the first one of each update
        # also runs generate_and_score (generate incl. weight sync, rewards = render + judge, the --kl reference forward).
        def training_step(self, model, inputs, num_items_in_batch):
            return self._timed("training_step", super().training_step, model, inputs, num_items_in_batch)

        def _generate_and_score_completions(self, inputs):
            if self.beta != 0.:
                self.fsdp_lazy_init()
            self.scoring = True
            try:
                return self._timed("generate_and_score", super()._generate_and_score_completions, inputs)
            finally:
                self.scoring = False

        def fsdp_lazy_init(self):
            """FSDP2 fixes each layer's gradient dtype at the first forward through the model, from the parameters that
            require grad then (_init_mp_dtypes). With --kl the first forward is the reference pass, LoRA disabled: no
            parameter requires grad, the dtype is recorded as None, and the first backward assigns fp16 gradients to
            the fp32 LoRA masters (a RuntimeError). Initialise while LoRA is trainable instead."""
            from torch.distributed.fsdp import FSDPModule
            assert isinstance(self.model, FSDPModule), "expected the FSDP2 root module as self.model"
            state = self.model._get_fsdp_state()
            if state._is_root is not None:
                return
            state._lazy_init()
            for s in state._state_ctx.all_states:
                group = s._fsdp_param_group
                if group is not None and any(p.sharded_param.requires_grad for p in group.fsdp_params):
                    assert group._orig_dtype is not None, "FSDP gradient dtype not set for a trainable layer"

        def _generate(self, prompts):
            return self._timed("generate", super()._generate, prompts)

        def _get_per_token_logps_and_entropies(self, model, input_ids, *args, **kwargs):
            name = "ref_forward" if self.scoring else "train_forward"
            forward_tokens[name].append(int(input_ids.numel()))
            return self._timed(name, super()._get_per_token_logps_and_entropies, model, input_ids, *args, **kwargs)

        def _prepare_inputs(self, generation_batch):
            inputs = super()._prepare_inputs(generation_batch)
            if not self.model.training:
                return inputs
            # Ranks run each micro-batch in step (FSDP gathers every layer together), so each costs the longest
            # sequence on any rank. Longest first on every rank lines long up with long; TRL's order was random, and
            # the gradient is their sum either way. Sorting a sorted buffer changes nothing, so sort on every call.
            self._buffered_inputs.sort(key=lambda b: -int(b["completion_mask"].sum()))
            return trim_completion_padding(self._buffered_inputs[self._step % self.args.steps_per_generation])

        def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
            # transformers' FSDP resume restores only rank 0's LoRA shard (see load_lora). The optimizer state, which
            # transformers loads next, does restore on every rank.
            load_lora(model if model is not None else self.model, resume_from_checkpoint)

        def save_model(self, output_dir=None, _internal_call=False):
            # The adapter files transformers writes, without gathering the whole model for them (35 s of a 37 s save).
            # Resuming reads adapter_model.safetensors (load_lora), not transformers' pytorch_model_fsdp.bin.
            def save():
                state = lora_state_dict(self.model, keep=self.args.should_save)
                if self.args.should_save:
                    self._save(output_dir or self.args.output_dir, state_dict=state)
            return self._timed("save_model", save)

        def _save_optimizer_and_scheduler(self, *args, **kwargs):
            return self._timed("save_optimizer_and_scheduler", super()._save_optimizer_and_scheduler, *args, **kwargs)

        def _save_rng_state(self, *args, **kwargs):
            return self._timed("save_rng_state", super()._save_rng_state, *args, **kwargs)

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            local = [dict(prompt=p, label=inp["prompt_id"], prism_category=inp["prism_category"],
                          family=inp["family"], split=inp["split"],
                          text=c[0]["content"] if isinstance(c, list) else c, tokens=ids,
                          rank=self.accelerator.process_index)
                     for inp, p, c, ids in zip(inputs, prompts, completions, completion_ids_list, strict=True)]
            rows = gather_rollouts(local)
            step = self.state.global_step + 1

            def score():
                if len(rows) != layout["batch"] or self.generation_record is None:
                    raise ValueError("Missing generation metadata or unexpected generation batch size")
                gen = self.generation_record
                if len(gen["choices"]) != len(rows):
                    raise ValueError("Generation metadata count mismatch")
                for row, choice in zip(rows, gen["choices"], strict=True):
                    if row["tokens"] != choice["token_ids"]:
                        raise ValueError("Generation metadata/rollout order mismatch")
                work = a.output / "rollouts" / f"update-{step:06d}"
                # Distinct attempt folders preserve previous interrupted-attempt evidence.
                work.mkdir(parents=True, exist_ok=True)
                attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=work))
                render_start = time.perf_counter()
                try:
                    report = render_batch_t2i([r["text"] for r in rows], attempt,
                        concurrency=a.render_concurrency, blank_std=renderer["blank_std"],
                        render_timeout_ms=a.render_timeout_ms)
                except Exception as exc:
                    atomic_json(attempt / "infrastructure-error.json", dict(step=step,
                        elapsed_s=time.perf_counter()-render_start, error=str(exc)))
                    log_abort(step, exc, attempt)
                    raise
                records = []
                for i, (row, rendered, choice) in enumerate(zip(rows, report["rows"], gen["choices"], strict=True)):
                    records.append(dict(rendered, id=f"{a.run_name}:{step}:{i}",
                        group_id=f"{a.run_name}:{step}:group-{i // a.group_size}",
                        label=row["label"], prism_category=row["prism_category"], family=row["family"], split=row["split"],
                        prompt_hash=digest(row["prompt"]), prompt=row["prompt"], rank=row["rank"],
                        output_tokens=len(row["tokens"]), prompt_tokens=choice["prompt_tokens"],
                        finish_reason=choice["finish_reason"], code_sha256=file_hash(rendered["code"]),
                        technique=technique(Path(rendered["code"]).read_text()),
                        image_sha256=file_hash(rendered["image"]) if Path(rendered["image"]).exists() else None))
                payload = dict(request_id=f"{a.run_name}:{step}", step=step, rows=records)
                atomic_json(attempt / "score-request.json", payload)
                result = post(a.reward_url, "/score", payload)
                timing = dict(generation_batch_s=gen["batch_s"], weight_sync_s=self.sync_seconds,
                    weight_sync_update_retained=self.sync_stats.get("update_retained"),
                    generation_amortized_s=gen["batch_s"] / len(rows),
                    generation_tokens_per_s=sum(len(r["tokens"]) for r in rows) / gen["batch_s"],
                    render_batch_s=report["total_with_gate_s"], browser_startup_s=report["browser_startup_s"],
                    render_all=stats([r["render_s"] for r in records]),
                    render_usable=stats([r["render_s"] for r in records if r["status"] == "ok"]),
                    individual_generation_latency="unavailable from batched completions endpoint")
                atomic_json(a.output / "events" / f"{step:06d}.json", dict(step=step, timing=timing, reward=result))
                metrics = {f"timing/{k}": v for k, v in timing.items() if isinstance(v, (int, float))}
                metrics.update({"gate/render_rate": sum(r["status"] in ("ok", "blank") for r in records) / len(rows),
                    "gate/usable_rate": sum(r["status"] == "ok" for r in records) / len(rows),
                    "gate/truncated_rate": sum(r["finish_reason"] == "length" for r in records) / len(rows)})
                for status in ("blank", "code_error", "timeout"):
                    metrics[f"gate/{status}_rate"] = sum(r["reward_status"] == status for r in result["rows"]) / len(rows)
                valid_rows = [r for r in result["rows"] if r["reward_status"] == "ok"]
                metrics["reward/total_mean"] = stats([r["total"] for r in result["rows"]])["mean"]
                for field in (*judge_fields, "total"):
                    for k, v in stats([r[field] for r in valid_rows]).items():
                        metrics[f"reward/{field}_valid_{k}"] = v
                metrics.update(technique_metrics(result["rows"]))
                metrics.update(spread_metrics(result, judge_fields))
                metrics["group/zero_variance_fraction"] = sum(g["zero_variance"] for g in result["groups"]) / len(result["groups"])
                metrics["group/all_invalid_fraction"] = sum(g["valid_count"] == 0 for g in result["groups"]) / len(result["groups"])
                for split in sorted({g["split"] for g in result["groups"]}):
                    gs = [g for g in result["groups"] if g["split"] == split]
                    metrics[f"split/{split}/within_group_std_mean"] = sum(g["total"].get("std", 0.) for g in gs) / len(gs)
                    metrics[f"split/{split}/zero_variance_fraction"] = sum(g["zero_variance"] for g in gs) / len(gs)
                for key in ("render_all", "render_usable"):
                    for name, val in timing[key].items():
                        metrics[f"timing/{key}_{name}"] = val
                metrics.update({f"timing/reward_{k}": v for k, v in result["timing"].items()})
                for gi, group in enumerate(result["groups"]):
                    metrics[f"group/{gi}/valid_count"] = group["valid_count"]
                    for name, val in group["total"].items():
                        metrics[f"group/{gi}/total_{name}"] = val
                # Programs that did not execute: counters every update, the offenders themselves as a W&B table.
                metrics["render/failed_count"] = sum(r["status"] != "ok" for r in records)
                metrics["render/isolated_rows"] = report.get("isolated_rows", 0)
                metrics["render/attempts"] = report.get("attempts", 1)
                if a.report_to == "wandb":
                    log_table(step, failure_rows(records, result["rows"], step))
                # Let TRL emit these with the completed optimizer update, avoiding
                # an extra mid-step log that would clear its generation metrics.
                for key, value in metrics.items():
                    self._metrics["train"][key].append(value)
                self.generation_record = None
                return [r["total"] for r in result["rows"]]

            rewards = self._timed("rewards", main_process_call, score)
            if a.stop_failed_rate:
                watch_failures(rows, rewards)
            return torch.tensor(rewards, dtype=torch.float32, device=self.accelerator.device).unsqueeze(1)

        def _save_checkpoint(self, *args, **kwargs):
            begin = time.perf_counter()
            save, step = super()._save_checkpoint, self.state.global_step
            result = None
            def run():
                nonlocal result
                result = save(*args, **kwargs)
            outcome = guarded_save(run, a.output / f"checkpoint-{step}", agree, self.accelerator.is_main_process)
            if outcome != "saved":
                SKIPPED_SAVES.add(step)
                print(f"[disk] checkpoint-{step} {outcome}: disk full; training continues", flush=True)
                return None
            parts = {k: sum(phases.pop(k, [])) for k in ("save_model", "save_optimizer_and_scheduler", "save_rng_state")}
            if self.accelerator.is_main_process:
                atomic_json(a.output / "timing" / f"save-{self.state.global_step:06d}.json",
                            dict(step=self.state.global_step, trainer_save_s=time.perf_counter() - begin, parts=parts))
            return result

    pool = [json.loads(line) for line in a.prompts.read_text().splitlines() if line.strip()]
    dataset = Dataset.from_list([dict(prompt=[dict(role="system", content=SYSTEM_PROMPT),
        dict(role="user", content=r["prompt"])], prompt_id=r["id"], prism_category=r["prism_category"],
        family=r["family"], split=r.get("split", "train")) for r in pool])
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps, learning_rate=a.lr,
        lr_scheduler_type=a.lr_scheduler, beta=a.kl, max_grad_norm=a.max_grad_norm, seed=a.seed,
        per_device_train_batch_size=1, gradient_accumulation_steps=layout["accumulation"],
        steps_per_generation=layout["accumulation"], num_generations=a.group_size, num_iterations=1,
        scale_rewards="none", loss_type="dapo", epsilon=0.2, mask_truncated_completions=False,
        max_completion_length=a.max_completion, temperature=1., top_p=.95, top_k=20,
        chat_template_kwargs={"enable_thinking": False}, use_vllm=True, vllm_mode="server",
        # GRPO_VLLM_HOST: vLLM on another node (2-node runs); env, not CLI, so the resume fingerprint is unchanged.
        vllm_server_host=os.environ.get("GRPO_VLLM_HOST") or "127.0.0.1", vllm_server_port=a.vllm_port, vllm_server_timeout=1800.,
        vllm_importance_sampling_mode="token_truncate", bf16=a.precision == "bf16", fp16=a.precision == "fp16",
        tf32=a.precision == "fp32", gradient_checkpointing=False, ddp_timeout=7200,
        model_init_kwargs={"dtype": dict(bf16="bfloat16", fp16="float16", fp32="float32")[a.precision], "low_cpu_mem_usage": True},
        logging_steps=1, save_steps=a.save_steps, save_total_limit=None, report_to=a.report_to,
        run_name=a.run_name, fsdp="full_shard auto_wrap",
        # FSDP2, as transformers 5 already chose by default. bf16/fp16: frozen weights stay 16-bit, only LoRA gets fp32
        # masters. fp32: everything fp32, no mixed precision.
        # CPU offload comes from FSDP_OFFLOAD_PARAMS (the launcher's GRPO_OFFLOAD_PARAMS).
        fsdp_config={"version": 2, "transformer_layer_cls_to_wrap": [base["layer"]],
                     "activation_checkpointing": True, "reshard_after_forward": True})
    os.environ.setdefault("WANDB_RUN_ID", a.run_name)
    os.environ.setdefault("WANDB_RESUME", "allow")
    trainer = RenderGRPOTrainer(model=a.model, args=cfg, train_dataset=dataset, reward_funcs=[unused_reward],
        peft_config=LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.,
            target_modules=base["lora"], task_type="CAUSAL_LM"), callbacks=[CheckpointsAndTiming()])
    if a.precision == "fp16":
        # The same scaler accelerate builds, but starting at --fp16-init-scale: its 65536 overflows on this model. The
        # optimizer picks it up in train(). Under FSDP2 the inf check spans all ranks, so they skip a step together
        # (checked by planting an inf in one rank's shard). Not ShardedGradScaler: its [1]-shaped found_inf breaks fused AdamW.
        assert trainer.accelerator.scaler is not None, "fp16 without a grad scaler"
        fp16_scaler = trainer.accelerator.scaler = torch.amp.GradScaler("cuda", init_scale=a.fp16_init_scale, growth_interval=400)
        # Resuming under FSDP2, torch's set_optimizer_state_dict steps the optimizer once to build empty state. accelerate
        # 1.14 hands it its wrapper, so that also steps the GradScaler, which fails before any loss is scaled ("Attempted
        # step but _scale is None"). accelerate's main branch unwraps the optimizer first (_unwrap_optimizer); same here.
        import torch.distributed.checkpoint.state_dict as dcp_state_dict
        from accelerate.optimizer import AcceleratedOptimizer
        for name in ("get_optimizer_state_dict", "set_optimizer_state_dict"):
            def unwrapped(model, optimizers, *args, _torch_fn=getattr(dcp_state_dict, name), **kwargs):
                while isinstance(optimizers, AcceleratedOptimizer):
                    optimizers = optimizers.optimizer
                return _torch_fn(model, optimizers, *args, **kwargs)
            setattr(dcp_state_dict, name, unwrapped)
    if trainer.accelerator.is_main_process:
        atomic_json(a.output / "run-config.json", runtime)
        atomic_json(a.output / "effective-trainer-config.json", cfg.to_dict())
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(a.output / "final"))


if __name__ == "__main__":
    main()
