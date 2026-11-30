"""The paper run configs (configs/*.env): each sets every setting its launcher needs (configs/lib.sh), the SFT configs
resolve to the paper's SFT settings, MTP drafting is on for Qwen policies and off for Gemma 4, which has no MTP head,
and a value set on the command line always wins. (The GRPO settings: grpo/t2i/tests/test_launch_judge.py.)"""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def spec_k(config, model_type=None, text_type=None, **env):
    with tempfile.TemporaryDirectory() as d:
        if model_type:
            cfg = {"model_type": model_type, **({"text_config": {"model_type": text_type}} if text_type else {})}
            (Path(d) / "config.json").write_text(json.dumps(cfg, indent=2))
        out = subprocess.run(["bash", "-c", f'source "{ROOT / config}"; echo "$GRPO_SPEC_K"'], capture_output=True, text=True,
                             check=True, env={"PATH": "/usr/bin:/bin", "GRPO_MODEL": d, **env})
        return out.stdout.strip()


def resolved(config, names_var):
    """The values of the launcher's settings list after sourcing the config, in a clean environment."""
    script = (f'source "{ROOT}/configs/lib.sh"; source "{ROOT / config}"; require_settings "${{{names_var}[@]}}" && '
              f'for n in "${{{names_var}[@]}}"; do echo "$n=${{!n}}"; done')
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    return dict(line.split("=", 1) for line in out.stdout.splitlines())


SFT_PAPER = dict(SFT_DATA="geneval-flux", SFT_PRECISION="bf16", SFT_LORA_R="64", SFT_LORA_ALPHA="32", SFT_LR="1.4e-4",
                 SFT_WARMUP_STEPS="30", SFT_MAX_STEPS="2400", SFT_STOP_STEP="2200", SFT_SAVE_STEPS="200", SFT_NPROC="8",
                 SFT_BATCH_SIZE="1", SFT_GRAD_ACCUM="4", SFT_MAX_LEN="8192", SFT_SAMPLING="length-matched",
                 SFT_LOSS_CHUNK="1024", SFT_VAL="0", SFT_EVAL_STEPS="100")


class Configs(unittest.TestCase):
    def test_sft_configs_resolve_to_the_paper_settings(self):
        for config, base, extra in (("configs/sft-qwen3.8-27b.env", "qwen3.8-27b", {}),
                                    ("configs/sft-qwen3.5-9b.env", "qwen3.5-9b", {}),
                                    ("configs/sft-gemma-4-31b.env", "gemma-4-31b", dict(SFT_MAX_LEN="9216"))):
            self.assertEqual(resolved(config, "SFT_SETTINGS"), dict(SFT_PAPER, SFT_NAME=f"sft-{base}", SFT_BASE=base, **extra), config)

    def test_every_grpo_config_sets_every_launcher_setting(self):
        for config in sorted(ROOT.glob("configs/grpo-*.env")):
            if "common" not in config.name:
                self.assertTrue(all(resolved(config.relative_to(ROOT), "GRPO_SETTINGS").values()), config.name)

    def test_qwen_policy_drafts_four_tokens(self):
        for config in ("configs/grpo-ir.env", "configs/grpo-pr.env", "configs/grpo-ipr.env", "configs/grpo-avgr.env"):
            self.assertEqual(spec_k(config, "qwen3_5_text"), "4", config)
            self.assertEqual(spec_k(config, "qwen3_5", "qwen3_5_text"), "4", config)

    def test_gemma_policy_has_no_mtp(self):
        for config in ("configs/grpo-ir.env", "configs/grpo-ipr.env"):
            self.assertEqual(spec_k(config, "gemma4", "gemma4_text"), "0", config)
            self.assertEqual(spec_k(config, "gemma4_text"), "0", config)

    def test_command_line_wins(self):
        self.assertEqual(spec_k("configs/grpo-ipr.env", "gemma4", GRPO_SPEC_K="2"), "2")
        self.assertEqual(spec_k("configs/grpo-ipr.env", "qwen3_5_text", GRPO_SPEC_K="0"), "0")

    def test_no_model_directory_keeps_the_default(self):
        self.assertEqual(spec_k("configs/grpo-ipr.env"), "4")


if __name__ == "__main__":
    unittest.main()
