"""trim_completion_padding in grpo/t2i/trainer.py: it drops only the right padding a micro-batch shares, and TRL's real
_compute_loss gives the same loss and gradients without it. (That the policy is causal, so real tokens never see the
padding, is the model's property, not tested here.)
Needs torch and TRL: venvs/train/bin/python -m unittest grpo.t2i.tests.test_padding"""
import unittest

import torch

from grpo.t2i.tests.test_importance_sampling import COMPLETION, Shared, generation_batch, micro_batches, policy
from grpo.t2i.trainer import trim_completion_padding


def padded(batch, extra):
    """The batch with `extra` more columns of right padding, as if another completion on the rank were longer."""
    pad = lambda v, value: torch.cat([v, torch.full((v.size(0), extra), value, dtype=v.dtype)], 1)
    return dict(batch, completion_ids=pad(batch["completion_ids"], 0), completion_mask=pad(batch["completion_mask"], 0),
                sampling_per_token_logps=pad(batch["sampling_per_token_logps"], 0.0))


class Trim(unittest.TestCase):
    def test_drops_only_shared_right_padding(self):
        batch = padded(generation_batch(), 4)
        short = micro_batches(batch)[1]  # 3 real tokens of 10 columns
        trimmed = trim_completion_padding(short)
        self.assertEqual(trimmed["completion_ids"].shape[1], 3)
        for k in ("completion_ids", "completion_mask", "sampling_per_token_logps"):
            torch.testing.assert_close(trimmed[k], short[k][:, :3], rtol=0, atol=0, equal_nan=True)
        for k in ("prompt_ids", "prompt_mask", "advantages", "num_items_in_batch"):
            self.assertIs(trimmed[k], short[k])
        # several rows: down to the longest of them
        self.assertEqual(trim_completion_padding(batch)["completion_ids"].shape[1], COMPLETION)

    def test_refuses_unknown_inputs(self):
        with self.assertRaises(ValueError):
            trim_completion_padding(dict(micro_batches(generation_batch())[0], token_type_ids=torch.zeros(1, 9)))

    def test_same_loss_and_gradients(self):
        batch = padded(generation_batch(), 5)
        results = []
        for trim in (False, True):
            model, shared = policy(), Shared()
            mbs = micro_batches(shared._generate_and_score_completions(batch))
            losses = [shared.training_step(model, trim_completion_padding(mb) if trim else mb, None) for mb in mbs]
            results.append((torch.stack(losses), model.weight.grad.clone(), dict(shared._metrics["train"])))
        (loss, grad, metrics), (trimmed_loss, trimmed_grad, trimmed_metrics) = results
        # Equal up to float32 rounding: sums over fewer (zero) terms add up in a different order.
        torch.testing.assert_close(trimmed_loss, loss, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(trimmed_grad, grad, rtol=1e-6, atol=1e-7)
        for k in metrics:
            torch.testing.assert_close(torch.tensor(trimmed_metrics[k]), torch.tensor(metrics[k]), rtol=1e-6, atol=1e-7, msg=k)


if __name__ == "__main__":
    unittest.main()
