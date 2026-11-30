import json
import tempfile
import unittest
from pathlib import Path

from grpo import amendment as am

SAVED = dict(arguments=dict(lr=1e-5, steps=600), layout=dict(batch=16), world_size=2, reward=dict(capacity=50000),
             labels_sha256="L", triton_cache_dir="/t", versions=dict(trl="1.12.0"), fsdp_environment=dict(FSDP_X="1"),
             sources={"a.py": "h1", "b.py": "h2"})


def runtime(**over):
    r = json.loads(json.dumps(SAVED)); r["amendments"] = []; r.update(over); return r


class Amendment(unittest.TestCase):
    # allowed
    def test_identical_run_needs_no_amendment_and_ignores_a_stray_reason(self):
        self.assertEqual(am.check_resume(SAVED, runtime(), None, 125), [])
        self.assertEqual(am.check_resume(SAVED, runtime(), "unneeded", 125), [])

    def test_changed_and_added_sources_are_recorded_with_old_and_new_hashes(self):
        rt = runtime(sources={"a.py": "h1x", "b.py": "h2", "c.py": "h3"})
        h = am.check_resume(SAVED, rt, "isolate render timeouts", 125, now=lambda: 7.0)
        self.assertEqual(h, [dict(reason="isolate render timeouts", resumed_from_step=125, at=7.0,
                                  changed_sources={"a.py": ["h1", "h1x"], "c.py": [None, "h3"]})])

    def test_history_is_kept_and_relaunching_the_same_amendment_does_not_duplicate_it(self):
        rt = runtime(sources={"a.py": "h1x", "b.py": "h2"})
        first = am.check_resume(SAVED, rt, "r", 125)
        saved2 = dict(SAVED, sources=rt["sources"], amendments=first)       # a later checkpoint saved after the amendment
        self.assertEqual(am.check_resume(saved2, runtime(sources=rt["sources"]), None, 130), first)  # plain resume: no reason needed
        again = am.check_resume(SAVED, rt, "r", 125)                          # relaunch from the OLD checkpoint, same change
        self.assertEqual(len(again), 1)

    # must still be refused
    def test_source_change_without_a_reason_is_refused(self):
        for reason in (None, "", "   "):
            with self.assertRaisesRegex(ValueError, "--amend-resume"):
                am.check_resume(SAVED, runtime(sources={"a.py": "x", "b.py": "h2"}), reason, 125)

    def test_a_reason_cannot_launder_a_non_source_change(self):
        for field, value in (("arguments", dict(lr=2e-5, steps=600)), ("triton_cache_dir", "/other"), ("versions", dict(trl="1.13.0")),
                             ("layout", dict(batch=8)), ("reward", dict(capacity=1)), ("labels_sha256", "L2"), ("world_size", 4),
                             ("fsdp_environment", dict(FSDP_X="0"))):
            with self.assertRaisesRegex(ValueError, "source files only"):
                am.check_resume(SAVED, runtime(sources={"a.py": "x", "b.py": "h2"}, **{field: value}), "r", 125)

    def test_a_non_source_change_alone_is_refused_even_with_a_reason(self):
        with self.assertRaisesRegex(ValueError, "source files only"):
            am.check_resume(SAVED, runtime(triton_cache_dir="/other"), "r", 125)

    def test_a_new_job_id_in_the_triton_cache_path_is_not_a_change(self):
        saved = dict(SAVED, triton_cache_dir="/local/1001.sched/triton-cache")
        self.assertEqual(am.check_resume(saved, runtime(triton_cache_dir="/local/1002.sched/triton-cache"), None, 195), [])
        self.assertEqual(am.check_resume(dict(SAVED, triton_cache_dir="/local/1001/triton-cache"),
                                         runtime(triton_cache_dir="/local/1002/triton-cache"), None, 195), [])
        for other in ("/local/1002.sched/other-cache", "/other/1002.sched/triton-cache", "/tmp/x/triton-cache", "/t"):   # does NOT hide a real move
            with self.assertRaisesRegex(ValueError, "triton_cache_dir"):
                am.check_resume(saved, runtime(triton_cache_dir=other), None, 195)

    # plumbing
    def test_the_amend_flag_is_not_part_of_the_fingerprint(self):
        self.assertEqual(am.strip_cli_only(dict(lr=1, amend_resume="why")), dict(lr=1))

    def test_record_appends_only_new_entries_and_never_rewrites(self):
        with tempfile.TemporaryDirectory() as t:
            e1 = dict(reason="a", resumed_from_step=125, changed_sources={}, at=1.0)
            am.record(Path(t), [e1], [])
            am.record(Path(t), [e1], [e1])              # nothing new
            e2 = dict(reason="b", resumed_from_step=200, changed_sources={}, at=2.0)
            am.record(Path(t), [e1, e2], [e1])
            lines = (Path(t) / "amendments.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(l)["reason"] for l in lines], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
