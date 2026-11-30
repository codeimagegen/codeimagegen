import ast
import os
import types
import unittest
from pathlib import Path

source = Path(__file__).with_name('train_lora.py')
nodes = [n for n in ast.parse(source.read_text()).body
         if isinstance(n, ast.ClassDef) and n.name in ('CheckpointReceiptCallback', 'StopAtStepCallback')]
ns = {'SKIPPED_SAVES': set(), 'os': os, 'TrainerCallback': object, 'Path': Path, 'write_receipt': lambda *a, **k: None,
      'torch': types.SimpleNamespace(distributed=types.SimpleNamespace(is_available=lambda: False))}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), ns)


class CadenceTests(unittest.TestCase):
    def test_explicit_resume_cadence_replaces_saved_cadence(self):
        state = types.SimpleNamespace(save_steps=100, eval_steps=5)
        args = types.SimpleNamespace(save_steps=5, eval_steps=100)
        ns['CheckpointReceiptCallback']('data', 'base', 12000).on_train_begin(args, state, None)
        self.assertEqual(state.save_steps, 5)
        self.assertEqual(state.eval_steps, 100)

    def test_all_ranks_synchronize_before_receipt_publication(self):
        events = []
        old_torch, old_write = ns['torch'], ns['write_receipt']
        ns['torch'] = types.SimpleNamespace(distributed=types.SimpleNamespace(
            is_available=lambda: True, is_initialized=lambda: True, barrier=lambda: events.append('barrier')))
        ns['write_receipt'] = lambda *a, **k: events.append(('publish', k.get('world_size')))
        args = types.SimpleNamespace(output_dir='/tmp/test', max_steps=1100, gradient_accumulation_steps=8,
                                     per_device_train_batch_size=1, learning_rate=1.4e-4, seed=42, world_size=8)
        state = types.SimpleNamespace(is_world_process_zero=True, global_step=5)
        try:
            ns['CheckpointReceiptCallback']('data', 'base', 12000).on_save(args, state, None)
        finally:
            ns['torch'], ns['write_receipt'] = old_torch, old_write
        self.assertEqual(events, ['barrier', ('publish', 8)])  # the receipt records the run's real world size

    def test_non_primary_rank_does_not_publish_receipt(self):
        calls = []
        old = ns['write_receipt']
        ns['write_receipt'] = lambda *a, **k: calls.append(a)
        try:
            ns['CheckpointReceiptCallback']('data', 'base', 12000).on_save(
                None, types.SimpleNamespace(is_world_process_zero=False, global_step=5), None)
        finally:
            ns['write_receipt'] = old
        self.assertEqual(calls, [])

    def test_skipped_save_publishes_no_receipt(self):
        calls = []
        old = ns['write_receipt']
        ns['write_receipt'] = lambda *a, **k: calls.append(a)
        ns['SKIPPED_SAVES'].add(675)
        try:
            ns['CheckpointReceiptCallback']('data', 'base', 12000).on_save(
                None, types.SimpleNamespace(is_world_process_zero=True, global_step=675), None)
        finally:
            ns['write_receipt'] = old
            ns['SKIPPED_SAVES'].clear()
        self.assertEqual(calls, [])


class StopStepTests(unittest.TestCase):
    def control(self):
        return types.SimpleNamespace(should_save=False, should_evaluate=False, should_training_stop=False)

    def test_stops_saves_and_evaluates_at_stop_step(self):
        c = ns['StopAtStepCallback'](1100).on_step_end(None, types.SimpleNamespace(global_step=1100), self.control())
        self.assertTrue(c.should_save and c.should_evaluate and c.should_training_stop)

    def test_does_not_fire_before_stop_step(self):
        for step in (1, 1099):
            c = ns['StopAtStepCallback'](1100).on_step_end(None, types.SimpleNamespace(global_step=step), self.control())
            self.assertFalse(c.should_save or c.should_evaluate or c.should_training_stop)


if __name__ == '__main__':
    unittest.main()
