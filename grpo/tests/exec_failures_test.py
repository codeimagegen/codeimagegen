import tempfile
import unittest
from pathlib import Path
from unittest import mock

from grpo import exec_failures as ef


class ExecFailures(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.dir = Path(self.t.name)
    def tearDown(self): self.t.cleanup()

    def rec(self, i, status, **kw):
        p = self.dir / f"{i}.js"; p.write_text(f"code {i} " + "x" * 800)
        return dict(id=f"run:5:{i}", label="a dog", status=status, code=str(p), finish_reason="stop", output_tokens=10, render_s=1.234, **kw)

    def test_only_non_ok_rows_are_listed_worst_first_and_capped(self):
        recs = [self.rec(0, "ok"), self.rec(1, "code_error", error="render() threw: x"), self.rec(2, "timeout", error="Waiting failed"),
                self.rec(3, "blank")] + [self.rec(10 + i, "code_error") for i in range(10)]
        scored = [dict(reward_status="ok" if r["status"] == "ok" else r["status"]) for r in recs]
        rows = ef.failure_rows(recs, scored, step=5)
        self.assertEqual(len(rows), 8)
        self.assertEqual([r[3] for r in rows][:3], ["timeout", "code_error", "code_error"])
        self.assertEqual(rows[0][:5], [5, "run:5:2", "a dog", "timeout", "timeout"])
        self.assertEqual(len(rows[0][-1]), 500)  # code excerpt is capped

    def test_non_firing_all_ok_gives_no_rows(self):
        recs = [self.rec(i, "ok") for i in range(4)]
        self.assertEqual(ef.failure_rows(recs, [dict(reward_status="ok")] * 4, 1), [])

    def test_a_collateral_timeout_keeps_its_first_status_visible(self):
        recs = [self.rec(0, "code_error", isolation=dict(first_status="timeout"))]
        self.assertEqual(ef.failure_rows(recs, [dict(reward_status="code_error")], 1)[0][6], "timeout")

    def test_logging_without_a_wandb_run_is_a_no_op(self):
        ef.log_table(1, [[1] * len(ef.COLUMNS)]); ef.log_abort(1, "boom", "dir")  # must not raise

    def test_table_and_abort_go_to_the_active_run(self):
        wandb = mock.MagicMock(); wandb.run = mock.MagicMock()
        with mock.patch.dict("sys.modules", {"wandb": wandb}):
            ef.log_table(7, [[7] * len(ef.COLUMNS)])
            ef.log_abort(7, RuntimeError("Render worker exited 1"), "/x/attempt")
        wandb.Table.assert_called_once()
        self.assertEqual(wandb.log.call_args.kwargs, {"commit": False})
        self.assertEqual(wandb.run.summary.__setitem__.call_args_list[1].args, ("abort/reason", "Render worker exited 1"))

    def test_a_wandb_failure_never_reaches_training(self):
        wandb = mock.MagicMock(); wandb.run = object(); wandb.log.side_effect = RuntimeError("network")
        with mock.patch.dict("sys.modules", {"wandb": wandb}):
            ef.log_table(1, [[1] * len(ef.COLUMNS)])  # logs a warning, does not raise


if __name__ == "__main__":
    unittest.main()
