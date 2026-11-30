"""Eval case sets: the default is unchanged, val-ge2-prism loads, and two validation sets cannot be mixed."""
import unittest
from pathlib import Path

from grpo.t2i.eval.cases import load


def test_default_is_endpoint_plus_old_validation():
    _, cases = load()
    assert len(cases) == 1882


def test_fresh_validation_loads_and_does_not_overlap_endpoint():
    _, cases = load(("bench", "val-ge2-prism"))
    val = [c for c in cases if c["set"] == "val-ge2-prism"]
    assert len(val) == 480 and all(c["benchmark"] == "validation" and c["prism_category"] for c in val)
    end = {c["prompt"].strip().lower() for c in cases if c["set"] == "bench"}
    assert len(end) > 1000
    assert not end & {c["prompt"].strip().lower() for c in val}


def test_bad_set_combinations_fail():
    for sets in [("val-sft", "val-ge2-prism"), ("validation", "val-ge2-prism"), ("nope",)]:
        try:
            load(sets)
        except ValueError:
            continue
        raise AssertionError(f"{sets} loaded")


def test_old_names_still_work():
    from grpo.t2i.eval.cases import canonical
    assert canonical("endpoint,validation") == "bench,val-sft"
    _, cases = load(("endpoint", "validation"))
    assert len(cases) == 1882 and {c["set"] for c in cases} == {"bench", "val-sft"}


def test_built_sets_load_or_say_how_to_build_them():
    from grpo.t2i.eval.cases import BUNDLE
    if (BUNDLE / "dpg-cases.jsonl").exists() and (BUNDLE / "wise-cases.jsonl").exists():
        _, cases = load(("dpg", "wise"))   # does not fire on the built files: sha256 and seeds check out
        assert [len([c for c in cases if c["set"] == s]) for s in ("dpg", "wise")] == [1065, 1000]
        assert cases[0]["case_id"] == "dpg-0000-00" and cases[-1]["case_id"] == "wise-1000-00"
    import tempfile, shutil
    with tempfile.TemporaryDirectory() as d:   # fires: a bundle without the built files
        for f in ("SHA256SUMS", "protocol.json", "prism-templates.json"):
            shutil.copy(BUNDLE / f, d)
        try:
            load(("dpg",), bundle=Path(d))
        except FileNotFoundError as e:
            assert "bench/build_cases.py" in str(e)
        else:
            raise AssertionError("loaded a missing case file")


def test_every_shipped_bundle_file_matches_sha256sums():
    from grpo.t2i.eval.cases import BUILT, BUNDLE, file_sha256
    sums = {name: digest for digest, name in (line.split() for line in (BUNDLE / "SHA256SUMS").read_text().splitlines())}
    shipped = {p.name for p in BUNDLE.iterdir() if p.name != "SHA256SUMS" and not p.name.startswith(("dpg-", "wise-"))}
    assert shipped <= set(sums), shipped - set(sums)   # every shipped file is listed
    for name, digest in sums.items():
        if name in BUILT and not (BUNDLE / name).exists():
            continue
        assert file_sha256(BUNDLE / name) == digest, name


class CaseSetsTest(unittest.TestCase):
    test_sums = staticmethod(test_every_shipped_bundle_file_matches_sha256sums)
    test_built = staticmethod(test_built_sets_load_or_say_how_to_build_them)
    test_default = staticmethod(test_default_is_endpoint_plus_old_validation)
    test_fresh = staticmethod(test_fresh_validation_loads_and_does_not_overlap_endpoint)
    test_bad = staticmethod(test_bad_set_combinations_fail)
    test_old_names = staticmethod(test_old_names_still_work)


if __name__ == "__main__":
    unittest.main()
