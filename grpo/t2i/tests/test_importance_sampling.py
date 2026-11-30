"""SharedForwardImportanceSampling in grpo/t2i/trainer.py: without TRL's old-logps forward, TRL's real _compute_loss gives
the same loss and gradients as with it, the sampling/* metrics match TRL's, and TRL still has the code this relies on.
Needs torch and TRL: venvs/train/bin/python -m unittest grpo.t2i.tests.test_importance_sampling"""
import collections
import inspect
import types
import unittest

import torch
from trl import GRPOTrainer
from trl.trainer.utils import nanmax, nanmin

from grpo.t2i.trainer import SharedForwardImportanceSampling

VOCAB, PROMPT, COMPLETION = 11, 3, 6


class FakeTRL:
    """What the mixin and TRL's _compute_loss use of GRPOTrainer, with a toy policy (one embedding of next-token logits).
    _compute_loss is TRL's own."""
    _compute_loss = GRPOTrainer._compute_loss

    def __init__(self, num_iterations=1, steps_per_generation=2, accumulation=2, mode="token_truncate", fail=False):
        self.use_vllm, self.vllm_importance_sampling_correction = True, True
        self.vllm_importance_sampling_mode = mode
        self.vllm_importance_sampling_clip_min, self.vllm_importance_sampling_clip_max = None, 3.0
        self.loss_type, self.use_liger_kernel, self.num_iterations = "dapo", False, num_iterations
        self.args = types.SimpleNamespace(gradient_accumulation_steps=accumulation, steps_per_generation=steps_per_generation,
                                          delta=None, use_bias_correction_kl=False)
        self.current_gradient_accumulation_steps = accumulation
        self.top_entropy_quantile, self.off_policy_mask_threshold, self.importance_sampling_level = 1.0, None, "token"
        self.beta, self.epsilon_low, self.epsilon_high = 0.0, 0.2, 0.2
        self._entropy_bonus_enabled, self.aux_loss_enabled = False, False
        self.model = types.SimpleNamespace(training=True)
        self.accelerator = types.SimpleNamespace(num_processes=1, sync_gradients=True,
                                                 gather=lambda t: t.reshape(-1), reduce=lambda t, reduction: t)
        self._metrics = collections.defaultdict(lambda: collections.defaultdict(list))
        self.fail, self.correction_while_scoring = fail, None

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                           compute_entropy=False, compute_aux_loss=False, **kwargs):
        logps = torch.log_softmax(model(input_ids)[:, -logits_to_keep - 1:-1], -1)
        per_token = logps.gather(-1, input_ids[:, -logits_to_keep:, None]).squeeze(-1)
        return per_token, -(logps.exp() * logps).sum(-1) if compute_entropy else None, None

    def _generate_and_score_completions(self, inputs):
        self.correction_while_scoring = self.vllm_importance_sampling_correction
        if self.fail:
            raise RuntimeError("generation failed")
        return inputs

    def training_step(self, model, inputs, num_items_in_batch):  # stands in for transformers' forward + backward
        loss = self.compute_loss(model, inputs)
        loss.backward()
        return loss.detach()

    def compute_loss(self, model, inputs):
        return self._compute_loss(model, inputs)


class Shared(SharedForwardImportanceSampling, FakeTRL):
    pass


def generation_batch(seed=0):
    """Two right-padded completions with vLLM log-probs that differ from the policy's (some ratios clip at 3), one NaN
    vLLM log-prob on a real token and one on padding."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (2, PROMPT + COMPLETION), generator=g)
    completion_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    sampling = -torch.rand(2, COMPLETION, generator=g) * 4
    sampling[0, 2], sampling[1, 4] = float("nan"), float("nan")
    return dict(prompt_ids=ids[:, :PROMPT], prompt_mask=torch.ones(2, PROMPT, dtype=torch.long),
                completion_ids=ids[:, PROMPT:], completion_mask=completion_mask,
                advantages=torch.tensor([0.7, -0.4]), num_items_in_batch=completion_mask.sum(),
                sampling_per_token_logps=sampling)


def micro_batches(batch):
    return [{k: v[i:i + 1] if v.ndim else v for k, v in batch.items()} for i in range(2)]


def policy():
    torch.manual_seed(0)
    return torch.nn.Embedding(VOCAB, VOCAB)


def trl_ratio(old, sampling, mask):
    """TRL 1.12.0 _generate_and_score_completions, token_truncate (its source is checked in TRLSourceUnchanged)."""
    per_token_logps_diff = torch.nan_to_num((old - sampling) * mask, nan=0.0)
    return torch.clamp(torch.exp(per_token_logps_diff), min=None, max=3.0)


class LossAndGradients(unittest.TestCase):
    def test_same_as_trl_with_its_old_logps_forward(self):
        batch = generation_batch()
        # TRL as shipped: a no-grad forward over the whole batch for the old log-probs, the ratio, then training.
        model, trl = policy(), FakeTRL()
        with torch.no_grad():
            ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], 1)
            old = trl._get_per_token_logps_and_entropies(model, ids, None, COMPLETION)[0]
        reference = dict(batch, old_per_token_logps=old,
                         importance_sampling_ratio=trl_ratio(old, batch["sampling_per_token_logps"], batch["completion_mask"]))
        self.assertGreater(reference["importance_sampling_ratio"].max().item(), 2.99)  # clipping is exercised
        trl_losses = [trl.training_step(model, mb, None) for mb in micro_batches(reference)]
        trl_grad = model.weight.grad.clone()

        model, shared = policy(), Shared()
        shared_losses = [shared.training_step(model, mb, None) for mb in micro_batches(shared._generate_and_score_completions(batch))]
        torch.testing.assert_close(torch.stack(shared_losses), torch.stack(trl_losses), rtol=0, atol=0)
        torch.testing.assert_close(model.weight.grad, trl_grad, rtol=0, atol=0)

    def test_metrics_match_trl(self):
        batch, model, shared = generation_batch(1), policy(), Shared()
        for mb in micro_batches(shared._generate_and_score_completions(batch)):
            shared.training_step(model, mb, None)
        with torch.no_grad():
            ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], 1)
            old = FakeTRL()._get_per_token_logps_and_entropies(model, ids, None, COMPLETION)[0]
        # TRL 1.12.0's metrics over the whole batch
        mask = batch["completion_mask"].bool()
        delta = torch.abs(old - batch["sampling_per_token_logps"])
        delta = delta[mask & ~torch.isnan(delta)]
        ratio = trl_ratio(old, batch["sampling_per_token_logps"], batch["completion_mask"])[mask]
        expected = {"sampling/sampling_logp_difference/mean": torch.mean(delta).item(),
                    "sampling/sampling_logp_difference/max": torch.max(delta).item(),
                    "sampling/importance_sampling_ratio/min": nanmin(ratio.min().reshape(1)).item(),
                    "sampling/importance_sampling_ratio/mean": ratio.mean().item(),
                    "sampling/importance_sampling_ratio/max": nanmax(ratio.max().reshape(1)).item()}
        logged = {k: v for k, v in shared._metrics["train"].items() if k.startswith("sampling/")}
        self.assertEqual(logged.keys(), expected.keys())
        for k, v in expected.items():
            self.assertEqual(len(logged[k]), 1, k)  # once per generation batch, as in TRL
            self.assertAlmostEqual(logged[k][0], v, places=6, msg=k)


class Scoring(unittest.TestCase):
    def test_correction_off_only_while_scoring(self):
        shared = Shared()
        shared._generate_and_score_completions(generation_batch())
        self.assertIs(shared.correction_while_scoring, False)
        self.assertIs(shared.vllm_importance_sampling_correction, True)

    def test_correction_restored_when_scoring_fails(self):
        shared = Shared(fail=True)
        with self.assertRaises(RuntimeError):
            shared._generate_and_score_completions(generation_batch())
        self.assertIs(shared.vllm_importance_sampling_correction, True)

    def test_refuses_layouts_with_an_update_between_generation_and_training(self):
        for kwargs in (dict(num_iterations=2), dict(steps_per_generation=4, accumulation=2), dict(mode="token_mask")):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                Shared(**kwargs)


class TRLSourceUnchanged(unittest.TestCase):
    """The TRL 1.12.0 code the mixin relies on and trl_ratio transcribes."""
    def test_source(self):
        squash = lambda s: " ".join(s.split())
        score = squash(inspect.getsource(GRPOTrainer._generate_and_score_completions))
        loss = squash(inspect.getsource(GRPOTrainer._compute_loss))
        for snippet in ("if self.args.gradient_accumulation_steps % generate_every != 0 or ( self.use_vllm and self.vllm_importance_sampling_correction ):",
                        "mask = completion_mask if tool_mask is None else completion_mask * tool_mask",
                        "per_token_logps_diff = (old_per_token_logps - sampling_per_token_logps) * mask",
                        "per_token_logps_diff = torch.nan_to_num(per_token_logps_diff, nan=0.0)",
                        "vllm_importance_sampling_ratio = torch.exp(logps_diff)",
                        "vllm_importance_sampling_ratio = torch.clamp( vllm_importance_sampling_ratio, min=self.vllm_importance_sampling_clip_min, max=self.vllm_importance_sampling_clip_max, )",
                        "delta = torch.abs(old_per_token_logps - sampling_per_token_logps)",
                        "delta = delta[mask & ~torch.isnan(delta)]",
                        "output[\"sampling_per_token_logps\"] = sampling_per_token_logps"):
            self.assertIn(snippet, score)
        for snippet in ("old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps",
                        "if self.use_vllm and self.vllm_importance_sampling_correction and self.loss_type != \"vespo\": per_token_loss = per_token_loss * inputs[\"importance_sampling_ratio\"]"):
            self.assertIn(snippet, loss)
        # The training forward is the only one in _compute_loss, and it runs before the ratio is used.
        self.assertEqual(loss.count("self._get_per_token_logps_and_entropies("), 1)
        self.assertLess(loss.index("self._get_per_token_logps_and_entropies("), loss.index("inputs[\"importance_sampling_ratio\"]"))


if __name__ == "__main__":
    unittest.main()
