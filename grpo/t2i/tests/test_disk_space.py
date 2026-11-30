"""Full-disk handling in grpo/t2i/trainer.py, both directions: normal saves and updates are untouched;
a nearly full disk pauses updates and skips saves; a save that fills the disk is abandoned, not fatal."""
import errno
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from grpo.t2i import trainer as t

same = lambda ok: bool(ok)  # single-rank agreement


class WaitForSpace(unittest.TestCase):
    def test_enough_space_never_pauses(self):
        sleeps = []
        with mock.patch.object(t, "free_gb", return_value=50.):
            self.assertTrue(t.wait_for_space("/x", same, min_gb=10, sleep=sleeps.append))
        self.assertEqual(sleeps, [])

    def test_pauses_until_space_returns(self):
        sleeps = []
        with mock.patch.object(t, "free_gb", side_effect=[2., 3., 40.]):
            self.assertTrue(t.wait_for_space("/x", same, min_gb=10, poll_s=300, sleep=sleeps.append))
        self.assertEqual(sleeps, [300, 300])

    def test_gives_up_after_max_wait(self):
        with mock.patch.object(t, "free_gb", return_value=1.):
            self.assertFalse(t.wait_for_space("/x", same, min_gb=10, max_wait_s=600, poll_s=300, sleep=lambda s: None))


class GuardedSave(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.partial = Path(self.d.name) / "checkpoint-6"

    def tearDown(self):
        self.d.cleanup()

    def test_normal_save_runs(self):
        calls = []
        with mock.patch.object(t, "free_gb", return_value=50.):
            self.assertEqual(t.guarded_save(lambda: calls.append(1), self.partial, same, True, min_gb=10), "saved")
        self.assertEqual(calls, [1])

    def test_low_space_skips_without_saving(self):
        calls = []
        with mock.patch.object(t, "free_gb", return_value=2.):
            self.assertEqual(t.guarded_save(lambda: calls.append(1), self.partial, same, True, min_gb=10), "skipped")
        self.assertEqual(calls, [])

    def test_disk_full_mid_save_is_abandoned_and_removed(self):
        def fill():
            self.partial.mkdir(); (self.partial / "optimizer.bin").write_bytes(b"x")
            raise OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(t, "free_gb", return_value=50.):
            self.assertEqual(t.guarded_save(fill, self.partial, same, True, min_gb=10), "abandoned")
        self.assertFalse(self.partial.exists())

    def test_a_full_disk_under_torch_save_is_abandoned_too(self):
        import torch  # torch.save raises RuntimeError without an errno; the disk being full is what says why
        def fill():
            self.partial.mkdir()
            torch.save(torch.zeros(1 << 20), "/dev/full")
        with mock.patch.object(t, "free_gb", side_effect=[50., 0.2]):
            self.assertEqual(t.guarded_save(fill, self.partial, same, True, min_gb=10), "abandoned")
        self.assertFalse(self.partial.exists())

    def test_a_wrapped_enospc_is_recognised_whatever_the_free_space(self):
        def fill():
            try:
                raise OSError(errno.ENOSPC, "No space left on device")
            except OSError as e:
                raise RuntimeError("writer failed") from e
        with mock.patch.object(t, "free_gb", return_value=50.):
            self.assertEqual(t.guarded_save(fill, self.partial, same, True, min_gb=10), "abandoned")

    def test_other_errors_propagate_while_the_disk_has_room(self):
        def broken():
            raise RuntimeError("not a disk problem")
        with mock.patch.object(t, "free_gb", return_value=50.), self.assertRaises(RuntimeError):
            t.guarded_save(broken, self.partial, same, True, min_gb=10)

    def test_other_errors_propagate(self):
        def deny():
            raise OSError(errno.EACCES, "denied")
        with mock.patch.object(t, "free_gb", return_value=50.), self.assertRaises(OSError):
            t.guarded_save(deny, self.partial, same, True, min_gb=10)


if __name__ == "__main__":
    unittest.main()
