import json
import tempfile
import unittest
from pathlib import Path

from sft_checkpoint import latest_verified, verify_checkpoint, write_receipt


class CheckpointTests(unittest.TestCase):
    def make(self, root, step, world_size=4):
        p = root / f'checkpoint-{step}'
        p.mkdir()
        names = ['adapter_model.safetensors', 'adapter_config.json', 'optimizer.bin', 'scheduler.pt', 'pytorch_model_fsdp.bin']
        for name in names + [f'rng_state_{i}.pth' for i in range(world_size)]:
            (p / name).write_bytes(b'checkpoint payload')
        (p / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
        return p

    def test_complete_checkpoint_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.make(Path(d), 5)
            write_receipt(p, 'datahash')
            self.assertEqual(verify_checkpoint(p, 'datahash')['global_step'], 5)

    def test_corruption_or_wrong_data_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.make(Path(d), 5)
            write_receipt(p, 'datahash')
            with self.assertRaises(ValueError):
                verify_checkpoint(p, 'otherdata')
            (p / 'optimizer.bin').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verify_checkpoint(p, 'datahash')

    def test_incomplete_newer_checkpoint_never_selected(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            p = self.make(r, 5)
            write_receipt(p, 'datahash')
            self.make(r, 10)
            self.assertEqual(latest_verified(r, 'datahash').name, 'checkpoint-5')

    def test_missing_rng_cannot_be_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.make(Path(d), 5)
            (p / 'rng_state_3.pth').unlink()
            with self.assertRaises(ValueError):
                write_receipt(p, 'datahash')

    def test_eight_gpu_receipt_records_and_requires_eight_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.make(Path(d), 5, world_size=8)
            self.assertEqual(write_receipt(p, 'datahash', world_size=8)['world_size'], 8)
            # does not fire: resuming on the same 8 ranks, or verifying without a current world size
            self.assertEqual(verify_checkpoint(p, 'datahash', world_size=8)['world_size'], 8)
            self.assertEqual(verify_checkpoint(p, 'datahash')['world_size'], 8)
            self.assertEqual(latest_verified(Path(d), 'datahash', world_size=8).name, 'checkpoint-5')
            # fires: resuming on another number of ranks
            with self.assertRaises(ValueError):
                verify_checkpoint(p, 'datahash', world_size=4)
            self.assertIsNone(latest_verified(Path(d), 'datahash', world_size=4))
            # an 8-rank checkpoint missing rank 7's RNG state is not complete
            (p / 'rng_state_7.pth').unlink()
            with self.assertRaises(ValueError):
                write_receipt(p, 'datahash', world_size=8)

    def test_smaller_world_sizes_write_receipts(self):
        for n in (1, 2):
            with tempfile.TemporaryDirectory() as d:
                p = self.make(Path(d), 5, world_size=n)
                write_receipt(p, 'datahash', world_size=n)  # rng_state_2/3 do not exist and are not required
                self.assertEqual(verify_checkpoint(p, 'datahash', world_size=n)['world_size'], n)

    def test_version_1_receipt_world_size_is_not_compared(self):
        # version 1 receipts said 4 whatever the run used: an 8-GPU run's old checkpoint still verifies on 8
        with tempfile.TemporaryDirectory() as d:
            p = self.make(Path(d), 5, world_size=8)
            r = write_receipt(p, 'datahash', world_size=4)
            r.update(version=1)
            (p / 'CHECKPOINT_COMPLETE.json').write_text(json.dumps(r))
            self.assertEqual(verify_checkpoint(p, 'datahash', world_size=8)['version'], 1)


if __name__ == '__main__':
    unittest.main()
