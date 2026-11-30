"""render_batch must judge timeouts alone in a fresh browser and only abort on real infrastructure failure."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from grpo import rendering


def fake_worker(state):
    """Emulates render_worker.mjs at the report-file level.

    POISON hangs its page (timeout; with batch-mates, they time out too: shared renderer).
    CRASH kills the browser (its row and the control fail => infrastructure_error, exit 1).
    state["down"]: the infrastructure itself is broken (no report at all).
    state["calls"] records (n_programs, concurrency).
    """
    def run(manifest, work, concurrency, render_timeout_ms, timeout, log_path):
        rows_in = json.loads(Path(manifest).read_text())
        code = [Path(r["code"]).read_text() for r in rows_in]
        state["calls"].append((len(code), concurrency))
        Path(log_path).write_text("fake worker")
        if state.get("down") and state["down"] > 0:
            state["down"] -= 1
            return 1  # browser would not start: no report
        work = Path(work)
        rows, rc = [], 0
        shared_hang = len(code) > 1 and any("POISON" in c for c in code)
        for i, c in enumerate(code):
            if "CRASH" in c:
                rows.append(dict(index=i, status="infrastructure_error", error="Session with given id not found", render_s=60.0)); rc = 1
            elif "POISON" in c or shared_hang:
                rows.append(dict(index=i, status="timeout", error="Waiting failed: 60000ms exceeded", timeout_control="passed", render_s=60.0))
            elif "SYNTAX" in c:
                rows.append(dict(index=i, status="code_error", error="render() threw: boom", render_s=0.1))
            else:
                Image.effect_noise((64, 64), 80).save(work / f"{i}.png")
                rows.append(dict(index=i, status="ok", render_s=0.2))
        (work / "render-report.json").write_text(json.dumps(dict(rows=rows, browser_startup_s=0.3, batch_s=1.0, concurrency=concurrency)))
        return rc
    return run


class Isolation(unittest.TestCase):
    def render(self, texts, **kw):
        state = dict(calls=[], down=kw.pop("down", 0))
        sleeps = []
        with tempfile.TemporaryDirectory() as t, mock.patch.object(rendering, "_run_worker", fake_worker(state)), \
                mock.patch.object(rendering.time, "sleep", sleeps.append):
            report = rendering.render_batch(texts, Path(t) / "b", **kw)
            alone_dirs = sorted(p.name for p in (Path(t) / "b").glob("alone-*"))
        return report, state, sleeps, alone_dirs

    def test_clean_batch_is_one_attempt_and_nothing_is_isolated(self):
        report, state, sleeps, alone = self.render(["a", "b", "c"])
        self.assertEqual((report["attempts"], report["isolated_rows"], sleeps, alone), (1, 0, [], []))
        self.assertEqual([r["status"] for r in report["rows"]], ["ok"] * 3)

    def test_a_hanging_program_does_not_take_its_batch_mates_with_it(self):
        report, state, sleeps, alone = self.render(["a", "POISON", "b", "c"])
        self.assertEqual([r["status"] for r in report["rows"]], ["ok", "timeout", "ok", "ok"])
        self.assertEqual([bool(r.get("isolation")) for r in report["rows"]], [True] * 4)
        self.assertEqual(report["rows"][0]["isolation"], dict(first_status="timeout", first_error="Waiting failed: 60000ms exceeded", alone_status="ok"))
        self.assertEqual((report["attempts"], sleeps), (1, []))  # no abort, no retry, no backoff

    def test_suspects_are_rerun_alone_several_at_a_time_and_land_on_their_own_rows(self):
        import threading
        live, peak, lock = [0], [0], threading.Lock()
        base = fake_worker(dict(calls=[]))

        def worker(manifest, work, concurrency, render_timeout_ms, timeout, log_path):
            alone = len(json.loads(Path(manifest).read_text())) == 1
            if alone:
                with lock:
                    live[0] += 1; peak[0] = max(peak[0], live[0])
                threading.Event().wait(0.2)  # time.sleep is patched in this module's tests
            try:
                return base(manifest, work, concurrency, render_timeout_ms, timeout, log_path)
            finally:
                if alone:
                    with lock:
                        live[0] -= 1
        texts = ["a", "POISON", "b", "POISON", "c", "POISON", "d", "POISON", "e", "POISON"]
        with tempfile.TemporaryDirectory() as t, mock.patch.object(rendering, "_run_worker", worker):
            report = rendering.render_batch(texts, Path(t) / "b")
        self.assertEqual([r["status"] for r in report["rows"]], ["ok", "timeout"] * 5)
        self.assertEqual([r["index"] for r in report["rows"]], list(range(10)))
        self.assertEqual(peak[0], rendering.ISOLATION_WORKERS)

    def test_a_program_that_kills_the_browser_is_the_programs_fault_not_infrastructure(self):
        report, state, sleeps, alone = self.render(["a", "CRASH", "b"])
        self.assertEqual([r["status"] for r in report["rows"]], ["ok", "timeout", "ok"])
        self.assertTrue(report["rows"][1]["browser_crash"])
        self.assertEqual((report["attempts"], sleeps), (1, []))

    def test_code_errors_are_never_isolated(self):
        report, state, sleeps, alone = self.render(["a", "SYNTAX", "b"])
        self.assertEqual(([r["status"] for r in report["rows"]], alone, report["isolated_rows"]), (["ok", "code_error", "ok"], [], 0))

    def test_genuine_infrastructure_failure_backs_off_then_aborts(self):
        with self.assertRaisesRegex(RuntimeError, "4 attempts"):
            self.render(["a", "b"], down=99)
        report_sleeps = []
        state = dict(calls=[], down=99)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(rendering, "_run_worker", fake_worker(state)), \
                mock.patch.object(rendering.time, "sleep", report_sleeps.append):
            with self.assertRaises(RuntimeError):
                rendering.render_batch(["a"], Path(t) / "b")
        self.assertEqual(report_sleeps, [30, 120, 300])

    def test_transient_infrastructure_failure_recovers_after_one_backoff(self):
        report, state, sleeps, alone = self.render(["a", "b"], down=1)
        self.assertEqual((report["attempts"], sleeps, [r["status"] for r in report["rows"]]), (2, [30], ["ok", "ok"]))

    def test_a_stale_report_from_an_earlier_attempt_is_never_read(self):
        # attempt 1: an all-ok report but a non-zero exit (not accepted); attempt 2: exit 0 and NO report.
        # Reading attempt 1's leftover report would wrongly succeed; the batch must abort instead.
        calls = {"n": 0}
        def run(manifest, work, concurrency, render_timeout_ms, timeout, log_path):
            calls["n"] += 1
            Path(log_path).write_text("x")
            if calls["n"] == 1:
                (Path(work) / "render-report.json").write_text(json.dumps(dict(rows=[dict(index=0, status="ok", render_s=0.1)])))
                Image.effect_noise((64, 64), 80).save(Path(work) / "0.png")
                return 1
            return 0
        with tempfile.TemporaryDirectory() as t, mock.patch.object(rendering, "_run_worker", run), mock.patch.object(rendering.time, "sleep", lambda s: None):
            with self.assertRaisesRegex(RuntimeError, "2 attempts"):
                rendering.render_batch(["a"], Path(t) / "b", infrastructure_attempts=2)

    def test_a_stale_isolation_report_from_an_earlier_attempt_is_never_read(self):
        # Program 0 times out with program 1 failing the infrastructure. Attempt 1: alone, program 0 renders (alone-0
        # gets an ok report), but program 1's control fails, so the attempt is retried. Attempt 2: program 1 is fine,
        # program 0 times out again, and its re-run alone leaves NO report (the browser would not start). Reading
        # alone-0's report from attempt 1 would call program 0 ok; nothing is known about it, so the batch must abort.
        calls = []
        def run(manifest, work, concurrency, render_timeout_ms, timeout, log_path):
            work = Path(work); Path(log_path).write_text("x")
            n_programs = len(json.loads(Path(manifest).read_text()))
            calls.append(work.name)
            attempt = calls.count("b")  # batch calls so far, this one included
            if work.name == "b":  # the batch
                rows = [dict(index=0, status="timeout", error="Waiting failed: 60000ms exceeded", render_s=60.0),
                        dict(index=1, status="infrastructure_error" if attempt == 1 else "ok", error="x", render_s=60.0)]
                if attempt > 1:
                    Image.effect_noise((64, 64), 80).save(work / "1.png")
                (work / "render-report.json").write_text(json.dumps(dict(rows=rows)))
                return 1
            if work.name == "alone-0" and attempt == 1:
                Image.effect_noise((64, 64), 80).save(work / "0.png")
                (work / "render-report.json").write_text(json.dumps(dict(rows=[dict(index=0, status="ok", render_s=0.2)])))
                return 0
            if work.name == "alone-1":
                (work / "render-report.json").write_text(json.dumps(dict(rows=[dict(index=0, status="infrastructure_error", error="x")])))
                return 1
            return 1  # control fails; alone-0 in attempt 2 writes nothing
        with tempfile.TemporaryDirectory() as t, mock.patch.object(rendering, "_run_worker", run), mock.patch.object(rendering.time, "sleep", lambda s: None):
            with self.assertRaisesRegex(RuntimeError, "2 attempts"):
                rendering.render_batch(["a", "b"], Path(t) / "b", infrastructure_attempts=2)
        self.assertIn("alone-0", calls[calls.index("b", 1):])  # attempt 2 did re-run program 0 alone


if __name__ == "__main__":
    unittest.main()
