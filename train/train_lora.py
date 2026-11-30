"""LoRA SFT: distill GPT-5.6-sol's JS-canvas code onto Qwen3.8-27B, weighted by
per-example reward (VLM-judged photorealism, gated on semantic correctness —
weights come with the data; rows without one train at weight 1).

Steering toward photorealistic examples: standard SFT loss is per-example
cross-entropy averaged across the batch. We instead compute per-example loss
BEFORE batch-averaging and multiply each by its `weight`, so a weight-0.9
example contributes ~3x the gradient of a weight-0.3 one. Low-weight examples
still train (keeps label coverage / diversity across all 800 classes), they
just influence the model less — no example is thrown away except the ~1 gated
to weight 0 for having the wrong subject entirely.

Usage: python train_lora.py --data imagenet_distill_train.jsonl --output ./lora-out
"""
import argparse
import errno
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
from sft_loss import chunked_cross_entropy, activation_storage
from sft_checkpoint import check_world_size, sha, write_receipt
from sft_sampler import LengthMatchedSampler
import sft_fp16
import bases
from system_prompt import SYSTEM_PROMPT
from sft_fsdp2_fixups import BufferCheck, prepare_model_for_fsdp2
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from huggingface_hub import HfApi
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments)

os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
# Steps whose save was skipped or abandoned (full shared disk); callbacks must not publish them.
SKIPPED_SAVES = set()

# LoRA targets per base model are in train/bases.py.


def build_dataset(path, tokenizer, max_len, name="train"):
    """Load either data format and encode.

    Two formats exist in this project:
      {id, label, prompt, code, weight}  -- reward-weighted distillation data
      {messages: [system, user, assistant]}  -- the bulk SFT corpus

    Rows without a weight train at weight 1.0, so the two can be mixed and the
    weighted-loss machinery degrades gracefully to plain SFT.

    Over-length examples are DROPPED, not truncated. A truncated program ends
    mid-statement and renders nothing, so it actively teaches the failure mode
    this project is trying to remove -- at max_len 2048 that was 99.6% of the
    corpus.
    """
    rows = []
    for line in open(path):
        r = json.loads(line)
        if "messages" in r:
            msgs = r["messages"]
            by_role = {m["role"]: m["content"] for m in msgs}
            rows.append({"prompt": by_role.get("user", ""),
                         "code": by_role.get("assistant", ""),
                         "weight": float(r.get("weight", 1.0)),
                         "system": by_role.get("system", SYSTEM_PROMPT)})
        else:
            rows.append({"prompt": r["prompt"], "code": r["code"],
                         "weight": float(r.get("weight", 1.0)),
                         "system": SYSTEM_PROMPT})

    n_raw = len(rows)
    rows = [r for r in rows if r["weight"] > 0]  # drop the semantic-gated ones
    n_gated = n_raw - len(rows)

    encoded, n_long = [], 0
    for r in rows:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": r["system"]},
             {"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(r["code"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        if len(prompt_ids) + len(completion_ids) > max_len:
            n_long += 1
            continue
        ids = prompt_ids + completion_ids
        encoded.append({"input_ids": ids,
                        "labels": [-100] * len(prompt_ids) + completion_ids,
                        "weight": r["weight"],
                        "length": len(ids)})  # for group_by_length

    kept = len(encoded)
    print(f"[{name}] {n_raw} rows -> {kept} kept "
          f"({n_gated} weight-0, {n_long} over max_len={max_len} "
          f"[{n_long / max(n_raw, 1) * 100:.1f}%])")
    if kept == 0:
        raise SystemExit(f"[{name}] nothing left after filtering -- is max_len too small?")
    if n_long / max(n_raw, 1) > 0.25:
        print(f"[{name}] WARNING: dropping >25% of the corpus to length. "
              f"Raise --max-len or the data is being wasted.")
    return Dataset.from_list(encoded)


def collate(batch, pad_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn, weights = [], [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
        weights.append(b["weight"])
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attn),
        "labels": torch.tensor(labels),
        "weight": torch.tensor(weights, dtype=torch.float32),
    }


class TokenBudgetBatchSampler(torch.utils.data.Sampler):
    """Yield batches whose TOTAL token count fits a budget, instead of a fixed
    number of examples.

    Memory is driven by tokens, not examples: at p50 4288 tokens against an 8192
    window, a fixed batch of 1 leaves half the budget unused on most steps, so
    fixed per-microbatch overheads (FSDP all-gather, kernel launches) amortise
    over half the work they could. Packing to a token budget raises utilisation
    without truncating or dropping anything -- every example still contributes
    its full gradient.

    This is NOT sequence packing: examples stay in separate rows of the batch,
    each with its own attention mask, so there is no cross-contamination.
    """

    def __init__(self, lengths, budget, num_replicas=1, rank=0, seed=0, shuffle=True):
        self.lengths = list(lengths)
        self.budget = budget
        self.num_replicas, self.rank = num_replicas, rank
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(idx)
        # Bucket by length within shuffled chunks: a long and a short example
        # cannot share a batch (collate pads to the max), so grouping similar
        # lengths is what makes packing work at all -- measured 1.12x -> 1.25x
        # fewer steps on the real corpus. Chunking preserves shuffling across
        # the epoch rather than sorting globally.
        CHUNK = 256
        idx = [i for c in range(0, len(idx), CHUNK)
               for i in sorted(idx[c:c + CHUNK], key=lambda j: self.lengths[j])]
        batches, cur, cur_max = [], [], 0
        for i in idx:
            L = self.lengths[i]
            # a batch costs (rows x longest row) because collate pads to the max
            new_max = max(cur_max, L)
            if cur and new_max * (len(cur) + 1) > self.budget:
                batches.append(cur)
                cur, cur_max = [i], L
            else:
                cur, cur_max = cur + [i], new_max
        if cur:
            batches.append(cur)
        # every rank must run the same number of steps or the all-reduce hangs
        keep = (len(batches) // self.num_replicas) * self.num_replicas
        return batches[:keep]

    def __iter__(self):
        return iter(self._batches()[self.rank::self.num_replicas])

    def __len__(self):
        return len(self._batches()) // self.num_replicas


class CheckpointReceiptCallback(TrainerCallback):
    def __init__(self, data_hash, base_hash, max_len, hardware=None):
        self.hardware = hardware or {}
        self.data_hash, self.base_hash, self.max_len = data_hash, base_hash, max_len
    def on_train_begin(self, args, state, control, **kwargs):
        # Explicit cadence overrides must also apply when Trainer restores state.
        state.save_steps = args.save_steps
        state.eval_steps = args.eval_steps
    def on_save(self, args, state, control, **kwargs):
        # Every rank's RNG/state writer must finish before publishing completeness.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if state.global_step in SKIPPED_SAVES:
            return
        if state.is_world_process_zero:
            recipe = dict(max_steps=args.max_steps, gradient_accumulation_steps=args.gradient_accumulation_steps,
                          per_device_train_batch_size=args.per_device_train_batch_size, learning_rate=args.learning_rate,
                          seed=args.seed, max_len=self.max_len, base_config_sha256=self.base_hash)
            recipe.update(self.hardware)
            write_receipt(Path(args.output_dir) / f"checkpoint-{state.global_step}", self.data_hash, recipe,
                          world_size=args.world_size)
            print(f"[checkpoint] verified complete step={state.global_step}", flush=True)


class StopAtStepCallback(TrainerCallback):
    """End training at `stop` while max_steps keeps shaping the LR schedule.

    A run can stop at step 2200 of a 2400-step linear schedule; that
    needs max_steps=2400 and a clean stop at 2200, which max_steps alone cannot express.
    evaluate=False for a run without --val-data: asking the Trainer to evaluate then raises."""
    def __init__(self, stop, evaluate=True):
        self.stop, self.evaluate = stop, evaluate
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop:
            control.should_save = control.should_training_stop = True
            control.should_evaluate = self.evaluate
        return control


class StopOnDivergence(TrainerCallback):
    """Fail the run once training has diverged, instead of spending the remaining updates on a dead model. Diverged runs
    otherwise run to the end and exit 0 with a useless adapter. Diverged =
    `patience` log lines in a row with a non-finite gradient norm (one alone is an fp16 overflow, which the scaler
    handles) or with a loss above `factor` x the first one logged. The loss alone would miss it: the Trainer replaces a
    NaN loss in its log (logging_nan_inf_filter)."""
    def __init__(self, patience=3, factor=3.0):
        self.patience, self.factor, self.first, self.bad = patience, factor, None, 0
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        loss, norm = float(logs["loss"]), float(logs.get("grad_norm", 0.0))
        if self.first is None and math.isfinite(loss) and loss > 0:
            self.first = loss
        high = self.first is not None and loss > self.factor * self.first
        self.bad = self.bad + 1 if high or not math.isfinite(norm) or not math.isfinite(loss) else 0
        if self.bad >= self.patience:
            raise RuntimeError(f"training diverged by update {state.global_step}: {self.bad} log lines in a row with "
                               f"loss {loss:g} (first {self.first}) / gradient norm {norm:g}; "
                               "the checkpoints saved before it are intact")


def already_at_stop(ckpt, stop, output):
    """True when `ckpt` already holds update `stop` or a later one, so nothing is left to train. StopAtStepCallback acts
    only after an update, so resuming from the stop checkpoint (the job failed or was preempted after its last save) would
    train one more update and save that as the final adapter. The final adapter is this checkpoint's: copy it instead."""
    step = json.loads((Path(ckpt) / "trainer_state.json").read_text())["global_step"]
    if step < stop:
        return False
    if int(os.environ.get("RANK", "0")) == 0:
        Path(output).mkdir(parents=True, exist_ok=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(Path(ckpt) / f, Path(output) / f)
        print(f"[resume] {Path(ckpt).name} is already at --stop-step {stop}: nothing to train; "
              f"its adapter is the final one, copied to {output}", flush=True)
    return True


class SamplerEpochCallback(TrainerCallback):
    """Tell the length-matched sampler which epoch is starting. accelerate 1.14 passes the epoch on in a normal epoch, but
    not through the SkipBatchSampler it wraps around the first epoch after a resume: without this a resume inside epoch 1
    or later would replay epoch 0's order (checked on 8 emulated ranks). Both set the same value."""
    def __init__(self, trainer):
        self.trainer = trainer
    def on_epoch_begin(self, args, state, control, **kwargs):
        sampler = self.trainer.length_sampler
        if sampler is not None:
            sampler.set_epoch(state.global_step // sampler.updates_per_epoch())
        # --tokens-per-device: transformers calls set_epoch on the DataLoader, and a plain DataLoader has none, so without
        # this every epoch replayed epoch 0's order. Updates per epoch as transformers counted them (from epoch 0's length).
        tokens = getattr(self.trainer, "token_sampler", None)
        if tokens is not None:
            tokens.set_epoch(state.global_step // self.trainer.token_updates_per_epoch)


class PushAdapterCallback(TrainerCallback):
    """Upload each checkpoint's ADAPTER to a private HF repo as it is written.

    Only the adapter goes up: it is 353MB and is the entire fine-tuning result.
    optimizer.bin (707MB) only matters for resuming on the same filesystem, and a
    merged model is a deterministic function of base+adapter -- 13 minutes to
    regenerate, so uploading 51GB of it is waste.

    This exists because save_total_limit=3 silently deleted checkpoints 200-800 of
    the first full run, which made "where does the loss curve flatten" permanently
    unanswerable. A whole run's checkpoints is ~4GB on the Hub; local disk is the
    scarce resource here (home is ~91G against a ~100G quota), not the Hub.

    Failures never interrupt training -- a dropped upload should cost you a copy,
    not a run.
    """

    def __init__(self, repo_id: str, run_name: str, interval=0, full_keep=0):
        self.interval = interval
        self.repo_id = repo_id
        self.run_name = run_name
        self.full_keep = full_keep      # >0: also upload every complete full checkpoint, keep the newest N on the Hub
        self.full = []
        self.api = HfApi()

    def push_full(self, ck, step):
        """Off-cluster copy of the whole resume state (shared cluster disks fill up). Background upload;
        only receipt-complete checkpoints go up, and older full copies are pruned (adapters stay)."""
        if not (ck / "CHECKPOINT_COMPLETE.json").exists():
            print(f"[hf] step {step}: no completion receipt, full checkpoint not uploaded", flush=True)
            return
        prefix = f"{self.run_name}/resume/checkpoint-{step}"
        try:
            # The checkpoint's auto README has base_model = a local path, which makes the Hub reject the whole
            # upload; and a background upload's error is only seen if someone reads the future.
            fut = self.api.upload_folder(folder_path=str(ck), path_in_repo=prefix, repo_id=self.repo_id,
                                         repo_type="model", run_as_future=True, ignore_patterns=["README.md"])
            fut.add_done_callback(lambda f: f.exception() and print(
                f"[hf] full upload failed @ step {step}: {type(f.exception()).__name__}: {f.exception()}", flush=True))
            self.full.append(prefix)
            while len(self.full) > self.full_keep:
                self.api.delete_folder(path_in_repo=self.full.pop(0), repo_id=self.repo_id, run_as_future=True)
            print(f"[hf] uploading full checkpoint-{step} to {prefix}", flush=True)
        except Exception as e:                          # noqa: BLE001
            print(f"[hf] full upload failed @ step {step}: {type(e).__name__}: {e}", flush=True)

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or state.global_step in SKIPPED_SAVES:
            return                      # rank 0 only: every rank sees on_save
        if self.full_keep:
            self.push_full(Path(args.output_dir) / f"checkpoint-{state.global_step}", state.global_step)
        if self.interval and state.global_step % self.interval and state.global_step < state.max_steps:
            return
        ck = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        wanted = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json"]
        have = [f for f in wanted if (ck / f).exists()]
        if "adapter_model.safetensors" not in have:
            print(f"[hf] step {state.global_step}: no adapter in {ck}, skipping", flush=True)
            return
        for f in have:
            try:
                self.api.upload_file(
                    path_or_fileobj=str(ck / f),
                    path_in_repo=f"{self.run_name}/checkpoint-{state.global_step}/{f}",
                    repo_id=self.repo_id, repo_type="model",
                )
            except Exception as e:                      # noqa: BLE001
                print(f"[hf] upload failed for {f} @ step {state.global_step}: "
                      f"{type(e).__name__}: {e}", flush=True)
                return
        print(f"[hf] pushed checkpoint-{state.global_step} ({', '.join(have)})", flush=True)


def enough_space(path, min_free_gb):
    return shutil.disk_usage(path).free >= min_free_gb * 1e9


FULL_GB = 1.


def disk_full(error, path):
    """The rule of grpo/t2i/trainer.py disk_full: ENOSPC anywhere in the exception chain, or any error while the disk is
    now under FULL_GB free. torch.save (RuntimeError "unexpected pos") and safetensors (SafetensorError) carry no errno."""
    e = error
    while e is not None:
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return True
        e = e.__cause__ or e.__context__
    return not enough_space(path, FULL_GB)


def load_resume_adapter(model, checkpoint):
    """Put a checkpoint's LoRA weights into the fresh PEFT model before the Trainer wraps it.

    HF's FSDP resume restores weights from pytorch_model_fsdp.bin, which holds one rank's quarter of
    the adapter here, so resumes silently trained a fresh adapter (lora_A
    relative change 1.14 in 5 steps vs 0.019 in 10 healthy ones). adapter_model.safetensors is complete."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(Path(checkpoint) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, sd)
    if getattr(result, "unexpected_keys", None):
        raise ValueError(f"resume adapter has unexpected keys: {result.unexpected_keys[:4]}")
    lora = [n for n, _ in model.named_parameters() if "lora_" in n]
    if len(sd) != len(lora):
        raise ValueError(f"resume adapter has {len(sd)} tensors, model has {len(lora)} LoRA parameters")
    return len(sd)


class ResumeGuard(TrainerCallback):
    """Abort unless the step-0 validation loss shows the resumed adapter took effect (eval_on_start)."""
    def __init__(self, step, limit):
        self.step, self.limit = step, limit

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if state.global_step != self.step or metrics is None:
            return
        v = metrics.get("eval_loss")
        print(f"[resume] step-{self.step} val loss {v:.4f} (must be < {self.limit})", flush=True)
        if not v < self.limit:
            raise SystemExit(f"[resume] adapter did not take effect: val loss {v:.4f} >= {self.limit}")


class WeightedTrainer(Trainer):
    token_budget = 0          # 0 disables; set from --tokens-per-device
    adapter_preloaded = False # set when load_resume_adapter ran: skip HF's FSDP weight restore
    min_free_gb = 0           # >0: skip a save (all ranks agree) when the output disk is this full
    sampling = "random"       # --sampling; "length-matched": sft_sampler.py
    length_sampler = None     # the LengthMatchedSampler in use, for SamplerEpochCallback
    token_sampler = None      # the TokenBudgetBatchSampler in use (--tokens-per-device), for SamplerEpochCallback
    fp16 = None               # sft_fp16.Fp16Steps under --precision fp16
    last_log = None           # (time, update) of the previous training log line, for s_per_update

    def _get_train_sampler(self, train_dataset=None):
        if self.sampling != "length-matched":
            return super()._get_train_sampler(train_dataset)
        if self.args.per_device_train_batch_size != 1:  # a group of `ranks` examples is one micro-batch, one per rank
            raise ValueError("--sampling length-matched needs --batch-size 1")
        ds = self.train_dataset if train_dataset is None else train_dataset
        self.length_sampler = LengthMatchedSampler(ds["length"], self.args.world_size,
                                                   self.args.gradient_accumulation_steps, seed=self.args.seed)
        if self.is_world_process_zero():
            print(f"[sampling] length-matched: {self.args.world_size} ranks x {self.args.gradient_accumulation_steps} "
                  f"micro-batches, {self.length_sampler.updates_per_epoch()} updates per epoch", flush=True)
        return self.length_sampler

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:  # a training line; s_per_update includes the checkpoint saves in between
            now, step = time.perf_counter(), self.state.global_step
            if self.last_log is not None and step > self.last_log[1]:
                logs["s_per_update"] = round((now - self.last_log[0]) / (step - self.last_log[1]), 2)
            self.last_log = (now, step)
            if self.fp16 is not None:
                logs.update(fp16_scale=self.fp16.scaler.get_scale(), fp16_steps_skipped=self.fp16.skipped)
        super().log(logs, *args, **kwargs)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if self.adapter_preloaded:
            print(f"[resume] weights from adapter_model.safetensors; HF weight restore skipped", flush=True)
            return
        super()._load_from_checkpoint(resume_from_checkpoint, model)

    def _all_ok(self, ok):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor([int(ok)], device=self.args.device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            return bool(t.item())
        return ok

    def _save_checkpoint(self, model, trial):
        # A shared disk can fill up without warning, and a full disk kills a run mid-save.
        # A skipped save costs 5 steps of redo after a crash; a crash costs the node.
        step = self.state.global_step
        if self.min_free_gb and not self._all_ok(enough_space(self.args.output_dir, self.min_free_gb)):
            SKIPPED_SAVES.add(step)
            print(f"[checkpoint] step {step}: < {self.min_free_gb} GB free, save skipped", flush=True)
            return
        ok = True
        try:
            super()._save_checkpoint(model, trial)
        except Exception as e:
            if not disk_full(e, self.args.output_dir):
                raise
            ok = False
            print(f"[checkpoint] step {step}: disk full while saving ({e}); abandoning this save", flush=True)
        if not self._all_ok(ok):
            SKIPPED_SAVES.add(step)
            if self.is_world_process_zero():
                shutil.rmtree(Path(self.args.output_dir) / f"checkpoint-{step}", ignore_errors=True)

    def get_train_dataloader(self):
        if not self.token_budget:
            return super().get_train_dataloader()
        ds = self.train_dataset
        world = int(os.environ.get("WORLD_SIZE", 1))
        rank = int(os.environ.get("RANK", 0))
        bs = TokenBudgetBatchSampler([len(r) for r in ds["input_ids"]],
                                     self.token_budget, world, rank,
                                     seed=self.args.seed)
        self.token_sampler = bs
        self.token_updates_per_epoch = max(math.ceil(len(bs) / self.args.gradient_accumulation_steps), 1)
        print(f"[batching] token budget {self.token_budget}/device -> "
              f"{len(bs)} steps/epoch on rank {rank} "
              f"(fixed batch size would give {len(ds)//max(world,1)})", flush=True)
        return torch.utils.data.DataLoader(
            ds, batch_sampler=bs, collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=True)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        with activation_storage(getattr(self, "activation_offload", False)):
            return self._compute_weighted_loss(model, inputs, return_outputs, **kwargs)

    def _compute_weighted_loss(self, model, inputs, return_outputs=False, **kwargs):
        weight = inputs.pop("weight")
        if model.training and self.state.global_step < 2:  # the lengths that meet in a micro-batch (see --sampling)
            print(f"[batch] update {self.state.global_step + 1} rank {self.args.process_index}: "
                  f"{inputs['input_ids'].shape[1]} tokens", flush=True)
        # Pop labels before calling the model — HF's forward() computes its own
        # internal loss over the full vocab whenever labels are present, which
        # duplicates the manual loss below and was the actual OOM cause (that
        # internal loss lands entirely on the last pipeline-parallel GPU, where
        # device_map="auto" places the LM head).
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        # fp32 for the loss: bf16 has ~3 decimal digits of mantissa and a
        # log-softmax over a 248k vocabulary is exactly where that loses
        # precision -- HF's own loss path upcasts for the same reason. But
        # upcasting all of [8192 x 248320] at once costs 8.1GB on top of the
        # 4.1GB bf16 logits, which alone can push an 8192 run off a 40GB card.
        # Chunking over rows bounds that copy to chunk_size x vocab.
        logits = outputs.logits[:, :-1, :]
        labels = labels[:, 1:]
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        chunk = getattr(self, "loss_chunk", 2048) or flat_logits.size(0)
        per_tok = chunked_cross_entropy(flat_logits, flat_labels, chunk).view(labels.size())
        mask = (labels != -100).float()
        per_example = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)
        loss = (per_example * weight).sum() / weight.sum()
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-data", default=None,
                    help="held-out jsonl; without it there is no overfitting signal "
                         "and no basis for choosing between epoch checkpoints")
    ap.add_argument("--output", default="./lora-out")
    ap.add_argument("--push-to-hub", default=None,
                    help="HF repo id, e.g. <hf-org>/<sft-repo>. Uploads each checkpoint's adapter (353MB) as it is written.")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=None,
                    help="LoRA alpha (the update is scaled by alpha / r). Default 2 x --lora-r (r16 / alpha 32). "
                         "For another rank keep 32: with alpha fixed the best LR barely depends on the rank, while "
                         "2 x r would multiply the effective LR by r / 16")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="base model; the MoE (Qwen3.5-35B-A3B) needs different "
                         "fsdp transformer_layer_cls_to_wrap and target_modules")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable activation checkpointing: roughly 30-40 percent faster, much more "
                         "memory. Only viable at shorter --max-len")
    ap.add_argument("--liger", action="store_true",
                    help="fused RMSNorm/SwiGLU/RoPE kernels. NOTE: the fused linear-CE "
                         "does NOT apply here, because WeightedTrainer pops labels and "
                         "computes the loss itself")
    ap.add_argument("--base", default=bases.DEFAULT, choices=sorted(bases.BASES),
                    help="which base model family this is (train/bases.py): sets the FSDP wrap class and LoRA targets, "
                         "and is checked against --model's config")
    ap.add_argument("--wrap-cls", default=None,
                    help="FSDP auto-wrap class; default from --base. Verify against the model's modeling_*.py before "
                         "trusting a run")
    ap.add_argument("--sampling", choices=["random", "length-matched"], default="random",
                    help="training order. length-matched: every micro-batch gives the ranks sequences of similar "
                         "length, so they stop waiting for the longest one, and every update still spans the lengths "
                         "(train/sft_sampler.py). Same examples per epoch, another order")
    ap.add_argument("--precision", choices=["bf16", "fp16"], default="bf16",
                    help="fp16: fp16 compute with loss scaling, as the GRPO trainer's --precision fp16 (closer to the "
                         "fp32 gradient at bf16 speed and memory; train/sft_fp16.py)")
    ap.add_argument("--fp16-init-scale", type=float, default=1024.,
                    help="fp16 starting loss scale: 65536 overflows on this model and 1 underflows; 256-1024 work")
    ap.add_argument("--logging-steps", type=int, default=5)
    ap.add_argument("--tokens-per-device", type=int, default=0,
                    help="EXPERIMENTAL, default off. Batches by token count instead of "
                         "example count. Measured: 1.17x fewer steps but variable batch "
                         "shapes fragment the CUDA caching allocator -- 133+ allocator "
                         "OOM-retries and step time degrading 17s -> 236s. Net strongly "
                         "negative on this hardware. Left in for future measurement.")
    ap.add_argument("--eval-steps", type=int, default=100,
                    help="validate this often. The curve is the stopping rule: if it "
                         "flattens at step 400 of 900, the rest is wasted compute")
    ap.add_argument("--warmup-steps", type=int, default=20,
                    help="LR ramp length; transformers 5.x takes steps, not a ratio")
    ap.add_argument("--loss-chunk", type=int, default=2048,
                    help="rows per chunk when upcasting logits to fp32 for the loss; "
                         "bounds the fp32 logits copy (8192x248320 fp32 is 8.1GB)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--stop-step", type=int, default=0, help="Stop cleanly at this update while --max-steps sets the LR schedule; zero disables")
    ap.add_argument("--save-steps", type=int, default=250,
                    help="checkpoint interval. save_strategy=epoch is dangerous when an "
                         "epoch takes days: a node going down loses everything since the "
                         "run started. A cluster's maintenance reservation can end before a "
                         "full epoch finishes")
    ap.add_argument("--checkpoint-receipts", action="store_true", help="Hash the full checkpoint (every rank's files) after save")
    ap.add_argument("--hub-save-steps", type=int, default=0, help="Hub upload interval; zero uploads every local save")
    ap.add_argument("--resume-checkpoint", default=None, help="Exact verified checkpoint path; avoids selecting a newer concurrent mirror")
    ap.add_argument("--activation-offload", action="store_true", help="Offload saved autograd tensors to CPU; slower fallback for long sequences")
    ap.add_argument("--cpu-offload", action="store_true",
                    help="Offload FSDP parameters/gradients to CPU; memory fallback for 40GB GPUs")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the newest checkpoint in --output")
    ap.add_argument("--resume-max-val-loss", type=float, default=0.0,
                    help="when resuming with --val-data: evaluate at the resume step and abort unless val loss is below this")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="skip a checkpoint save (instead of crashing) when the output filesystem has less free space")
    ap.add_argument("--hub-full-checkpoints", type=int, default=0,
                    help="with --push-to-hub: also upload every complete full checkpoint, keeping the newest N on the Hub")
    args = ap.parse_args()

    os.environ["WANDB_PROJECT"] = "cig-sft"  # picked up by Trainer's own wandb integration below

    # resume_from_checkpoint=True asks HF to discover the checkpoint itself, and
    # it silently did nothing under FSDP+PEFT -- the run restarted from step 0
    # with no error and no log line. Resolve the path explicitly and say so.
    ckpt = None
    if args.resume_checkpoint:
        ckpt = args.resume_checkpoint
        if not (Path(ckpt) / "optimizer.bin").exists() or not (Path(ckpt) / "trainer_state.json").exists():
            raise ValueError("Explicit resume checkpoint is incomplete: " + ckpt)
        print(f"[resume] explicit checkpoint {ckpt}", flush=True)
    elif args.resume:
        # Take the newest checkpoint that is actually COMPLETE. A node dying
        # mid-write leaves a checkpoint directory without trainer_state.json,
        # and HF's get_last_checkpoint() returns it anyway -- resume then dies
        # with FileNotFoundError. Since the run is expected to be killed by a
        # maintenance outage, falling back to the previous checkpoint matters.
        cks = sorted(Path(args.output).glob("checkpoint-*"),
                     key=lambda q: int(q.name.split("-")[1]), reverse=True)
        for c in cks:
            if (c / "trainer_state.json").exists() and (c / "optimizer.bin").exists():
                ckpt = str(c)
                break
            print(f"[resume] skipping incomplete checkpoint {c.name}", flush=True)
        print(f"[resume] {'resuming from ' + ckpt if ckpt else 'no complete checkpoint; starting fresh'}",
              flush=True)
    # A checkpoint holds one RNG state (and optimizer shard layout) per rank: resume it on the same number of ranks
    if ckpt and (Path(ckpt) / "CHECKPOINT_COMPLETE.json").exists():
        check_world_size(json.loads((Path(ckpt) / "CHECKPOINT_COMPLETE.json").read_text()), int(os.environ.get("WORLD_SIZE", "1")))
    if ckpt and args.stop_step and already_at_stop(ckpt, args.stop_step, args.output):
        return

    base = bases.get(args.base)
    if Path(args.model).is_dir() and bases.for_model_dir(args.model)["layer"] != base["layer"]:
        raise SystemExit(f"--model {args.model} is not a {args.base} model (train/bases.py)")
    args.wrap_cls = args.wrap_cls or base["layer"]
    print(f"[base] {args.base}: wrap {args.wrap_cls}, LoRA targets {base['lora']}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("loading model...")
    # No device_map here — FSDP (via TrainingArguments.fsdp below) shards the
    # model across GPUs and computes in parallel, unlike device_map="auto"'s
    # pipeline-parallel layer-by-layer placement, which serializes work onto
    # one GPU at a time and was ~24h/run slow. low_cpu_mem_usage + the
    # FSDP_CPU_RAM_EFFICIENT_LOADING env var (set in the launch script) keep
    # only rank 0 loading real weights, broadcasting to the other 3 processes,
    # instead of every one of the 4 torchrun processes loading the full 54GB
    # model into host RAM redundantly.
    dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, low_cpu_mem_usage=True)
    # Gemma 4: an output embedding tied to the input one and persistent buffers both break accelerate's FSDP2
    # preparation; nothing to do for Qwen (train/sft_fsdp2_fixups.py)
    kept_buffers = prepare_model_for_fsdp2(model)

    if args.liger:
        # Apply liger SELECTIVELY. Its fused linear cross-entropy computes the
        # loss inside forward() and so requires `labels` -- but compute_loss
        # pops labels deliberately (HF's internal full-vocab loss was the
        # original OOM cause). Enabling liger via TrainingArguments turns the CE
        # patch on unconditionally and eval then dies in pad(None).
        # rope/rms_norm/swiglu are compatible and carry the rest of the gain.
        from liger_kernel.transformers import monkey_patch as _lmp
        mt = getattr(model.config, "model_type", "")
        fn = (getattr(_lmp, f"apply_liger_kernel_to_{mt}", None)
              or getattr(_lmp, f"apply_liger_kernel_to_{mt.removesuffix('_text')}", None))
        if fn is None:
            print(f"[liger] no patcher for model_type={mt!r}; continuing without", flush=True)
        else:
            # rope=False: liger_rotary_pos_emb is not implemented for Qwen3_5.
            # Pass each kernel individually so an unsupported one degrades to
            # "not applied" rather than raising.
            applied = []
            for kernel in ("rms_norm", "swiglu"):
                try:
                    fn(**{kernel: True}, rope=False, cross_entropy=False,
                       fused_linear_cross_entropy=False, model=model)
                    applied.append(kernel)
                except (NotImplementedError, TypeError) as e:
                    print(f"[liger] {kernel} unavailable: {e}", flush=True)
            print(f"[liger] applied {fn.__name__}: {applied or 'nothing'} "
                  f"(rope and fused CE off)", flush=True)
    if args.no_grad_ckpt:
        print("activation checkpointing DISABLED (faster, much more memory)")
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_alpha = args.lora_r * 2 if args.lora_alpha is None else args.lora_alpha
    print(f"[lora] r={args.lora_r} alpha={lora_alpha:g} (scale {lora_alpha / args.lora_r:g}), lr {args.lr:g}", flush=True)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=lora_alpha, target_modules=base["lora"],
                           lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    if ckpt:
        print(f"[resume] loaded {load_resume_adapter(model, ckpt)} adapter tensors from {ckpt}", flush=True)

    ds = build_dataset(args.data, tokenizer, args.max_len, name="train")
    val_ds = (build_dataset(args.val_data, tokenizer, args.max_len, name="val")
              if args.val_data else None)
    print(f"training on {len(ds)} examples"
          + (f", validating on {len(val_ds)}" if val_ds else " (no validation set)"))

    targs = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        # HF defaults per_device_eval_batch_size to 8 while training uses 1.
        # Eight sequences x 8192 tokens x 248320 vocab is a ~23GB logits
        # allocation -- eval OOM'd on a 40GB card while training was fine.
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,   # transformers 5.x removed the ratio form
        max_steps=args.max_steps,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,         # /home is at 92%; keep the last few only
        eval_strategy=("steps" if val_ds is not None else "no"),
        eval_steps=args.eval_steps,
        eval_on_start=bool(ckpt and val_ds is not None and args.resume_max_val_loss),
        # compute_loss pops `labels` out of inputs, so the Trainer's prediction
        # path finds None where it expects a tensor and dies in pad(). We only
        # want the loss anyway -- gathering [8192 x 248320] logits across ranks
        # would be ruinous on memory.
        prediction_loss_only=True,
        dataloader_num_workers=4,
        report_to="wandb",
        remove_unused_columns=False,
        gradient_checkpointing=False,  # already enabled manually above (peft needs enable_input_require_grads first)
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "version": 2,  # FSDP2, as the GRPO trainer; transformers 5 already chose it by default
            "transformer_layer_cls_to_wrap": [args.wrap_cls],
            "cpu_offload": args.cpu_offload,
            "sync_module_states": True,
            "cpu_ram_efficient_loading": True,
            "use_orig_params": True,  # required for FSDP + PEFT (mixed frozen/trainable params)
        },
    )

    cbs = [BufferCheck(kept_buffers)]  # fails at the start of training if a rank lost the buffers it loaded
    if args.checkpoint_receipts:
        cbs.append(CheckpointReceiptCallback(sha(args.data), sha(Path(args.model) / "config.json"), args.max_len, {"cpu_offload":args.cpu_offload,"activation_offload":args.activation_offload,"loss_chunk":args.loss_chunk,"stop_step":args.stop_step,"sampling":args.sampling,"precision":args.precision,"lora_r":args.lora_r,"lora_alpha":args.lora_alpha,"ranks":int(os.environ.get("WORLD_SIZE","1"))}))
    if args.stop_step:
        if not 0 < args.stop_step <= args.max_steps:
            raise ValueError("--stop-step must be within --max-steps")
        cbs.append(StopAtStepCallback(args.stop_step, evaluate=val_ds is not None))
    if args.push_to_hub:
        # namespace uploads by the output dir name (out_5k, sft-full-out, ...) so
        # arms of the same ablation never overwrite each other in the repo
        cbs.append(PushAdapterCallback(args.push_to_hub, Path(args.output).name, args.hub_save_steps, args.hub_full_checkpoints))
        print(f"pushing adapters to {args.push_to_hub}", flush=True)

    trainer = WeightedTrainer(
        model=model, args=targs, train_dataset=ds, eval_dataset=val_ds,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
        callbacks=cbs or None,
    )
    trainer.activation_offload = args.activation_offload
    trainer.sampling = args.sampling
    trainer.add_callback(SamplerEpochCallback(trainer))
    trainer.add_callback(StopOnDivergence())
    if args.precision == "fp16":
        trainer.fp16 = sft_fp16.use_fp16(trainer, args.fp16_init_scale)
        print(f"[fp16] loss scale starts at {args.fp16_init_scale:g}", flush=True)
    trainer.adapter_preloaded = bool(ckpt)
    trainer.min_free_gb = args.min_free_gb
    if ckpt and val_ds is not None and args.resume_max_val_loss:
        trainer.add_callback(ResumeGuard(int(Path(ckpt).name.split("-")[1]), args.resume_max_val_loss))
    trainer.loss_chunk = args.loss_chunk
    # Loss scaling under gradient accumulation.
    #
    # transformers skips its `loss /= grad_accum` when the MODEL's forward
    # accepts loss kwargs AND num_items_in_batch is passed -- it assumes
    # compute_loss normalized by token count itself. Qwen3_5 accepts them, but
    # our weighted compute_loss returns a per-example mean and ignores
    # num_items_in_batch, so nothing divides and gradients come out
    # grad_accum times too large. Silent: the tell is train_loss/eval_loss
    # equalling grad_accum (observed once: 2.83/0.3534 = 8.0, an effective LR of
    # ~1.1e-3 rather than the nominal 1.4e-4). Setting this False restores the division.
    trainer.model_accepts_loss_kwargs = False
    trainer.token_budget = args.tokens_per_device
    trainer.train(resume_from_checkpoint=ckpt)
    print(f"[resume] finished at global_step={trainer.state.global_step}", flush=True)
    if torch.cuda.is_available():
        print(f"[memory] rank {targs.process_index}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    trainer.save_model(args.output)  # gathers the sharded FSDP state dict correctly, unlike model.save_pretrained
    print(f"saved LoRA adapter to {args.output}")
    # Stop NCCL's watchdog thread before the interpreter tears CUDA down. Without this a rank can abort at exit
    # ("CUDA driver error: unknown error" in ProcessGroupNCCL::Watchdog) and fail the job after the adapter is saved
    # (seen on one rank of 8).
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
