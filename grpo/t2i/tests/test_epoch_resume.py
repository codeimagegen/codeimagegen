"""ResumedEpochOrder in grpo/t2i/trainer.py: a run resumed past epoch 1 sees, step by step, the same prompts as one that
never stopped. Real transformers Trainer and TRL RepeatSampler on CPU, a 6-row dataset, 2 rows per step (3 steps per
epoch), 9 steps; the resume starts from checkpoint-4, in the middle of epoch 2."""
import tempfile
import unittest

import torch
from torch import nn
from transformers import Trainer, TrainingArguments
from trl.trainer.utils import RepeatSampler

from grpo.t2i.trainer import ResumedEpochOrder


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, idx):
        return {"loss": (self.w * idx.float()).sum() * 0 + self.w.square().sum()}


class Rows(torch.utils.data.Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, i):
        return {"idx": i}


class Recording(Trainer):
    """TRL's sampler (shuffled, seeded) on a plain Trainer; records the rows of every step."""
    def __init__(self, *args, seen, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = seen

    def _get_train_sampler(self, dataset=None):
        return RepeatSampler(data_source=self.train_dataset, mini_repeat_count=1, batch_size=1, shuffle=True, seed=self.args.seed)

    def training_step(self, model, inputs, *args, **kwargs):
        self.seen[self.state.global_step + 1] = sorted(inputs["idx"].tolist())
        return super().training_step(model, inputs, *args, **kwargs)


class Fixed(ResumedEpochOrder, Recording):
    pass


def run(cls, output, steps, resume=False):
    seen = {}
    args = TrainingArguments(output_dir=output, max_steps=steps, per_device_train_batch_size=2, save_steps=4,
                             save_strategy="steps", logging_steps=100, report_to=[], use_cpu=True, seed=7,
                             dataloader_num_workers=0, save_only_model=False, disable_tqdm=True)
    trainer = cls(model=Tiny(), args=args, train_dataset=Rows(), data_collator=lambda rows: {"idx": torch.tensor([r["idx"] for r in rows])},
                  seen=seen)
    trainer.train(resume_from_checkpoint=resume or None)
    return seen


class ResumedEpochOrderTests(unittest.TestCase):
    def orders(self, cls):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            straight = run(cls, a, 9)
            run(cls, b, 4)  # stops after checkpoint-4: step 4 is the first step of epoch 2
            resumed = run(cls, b, 9, resume=f"{b}/checkpoint-4")
        return straight, resumed

    def test_a_resume_in_epoch_two_sees_the_same_prompts_as_a_straight_run(self):
        straight, resumed = self.orders(Fixed)
        self.assertEqual(sorted(resumed), [5, 6, 7, 8, 9])
        self.assertEqual({k: straight[k] for k in resumed}, resumed)
        for epoch in (range(1, 4), range(4, 7), range(7, 10)):  # each epoch still covers every row once
            self.assertEqual(sorted(i for k in epoch for i in straight[k]), list(range(6)))

    def test_without_the_mixin_the_resumed_epoch_replays_epoch_one(self):
        straight, resumed = self.orders(Recording)
        self.assertNotEqual({k: straight[k] for k in resumed}, resumed)


if __name__ == "__main__":
    unittest.main()
