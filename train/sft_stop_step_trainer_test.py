"""Real HF Trainer check: --stop-step ends at the stop, saves, evaluates, and keeps the max_steps LR schedule."""
import ast
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

source = Path(__file__).with_name('train_lora.py')
node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'StopAtStepCallback')
ns = {'TrainerCallback': TrainerCallback}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), ns)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(1, 1)

    def forward(self, x, labels=None):
        return {'loss': ((self.w(x) - labels) ** 2).mean()}


class Data(torch.utils.data.Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        return {'x': torch.tensor([float(i)]), 'labels': torch.tensor([1.0])}


class StopStepTrainerTest(unittest.TestCase):
    def run_to(self, stop):
        d = tempfile.mkdtemp()
        args = TrainingArguments(output_dir=d, max_steps=12, learning_rate=1e-2, warmup_steps=2, lr_scheduler_type='linear',
                                 per_device_train_batch_size=1, logging_steps=1, save_steps=100, eval_strategy='steps',
                                 eval_steps=100, report_to=[], use_cpu=True)
        t = Trainer(model=Tiny(), args=args, train_dataset=Data(), eval_dataset=Data(),
                    callbacks=[ns['StopAtStepCallback'](stop)] if stop else None)
        t.train()
        return t, Path(d)

    def test_stops_at_stop_with_full_schedule_lr(self):
        full, _ = self.run_to(0)
        cut, d = self.run_to(11)
        self.assertEqual(cut.state.global_step, 11)
        self.assertTrue((d / 'checkpoint-11').exists())
        self.assertTrue(any('eval_loss' in r for r in cut.state.log_history))
        lr = lambda t: [r['learning_rate'] for r in t.state.log_history if 'learning_rate' in r]
        # Identical LR trajectory up to the stop: the schedule is still the 12-step one.
        self.assertEqual(lr(cut), lr(full)[:11])
        self.assertGreater(lr(cut)[-1], 0)

    def test_no_stop_runs_to_max_steps(self):
        full, _ = self.run_to(0)
        self.assertEqual(full.state.global_step, 12)


if __name__ == '__main__':
    unittest.main()
