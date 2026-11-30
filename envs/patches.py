"""The three source patches the training env needs, applied to an installed venv, then checked. Safe to run twice.
  venvs/train/bin/python envs/patches.py
1. vLLM weight-sync buffer 1 GB -> 256 MB: less GPU memory held while the trainer pushes weights to vLLM.
2. TRL GRPO skips `logits / temperature` when temperature == 1.0 (saves a full copy of the logits).
3. vLLM maps qwen3_5 configs to its MTP draft model but not the text-only qwen3_5_text our merge writes (needed only
   for GRPO_SPEC_K > 0, MTP speculative decoding).
The GRPO launcher checks for all three at start."""
import importlib.util
import inspect
import re
import site
from pathlib import Path

SP = Path(site.getsitepackages()[0])


def patch(rel, old, new, regex=False):
    p = SP / rel
    s = p.read_text()
    if new in s:
        return
    if regex:
        s, n = re.subn(old, new, s, flags=re.M)
    else:
        n = s.count(old)
        s = s.replace(old, new)
    assert n == 1, f"{rel}: patch site found {n} times (not the pinned version?)"
    p.write_text(s)


patch("vllm/distributed/weight_transfer/packed_tensor.py", r"^DEFAULT_PACKED_BUFFER_SIZE_BYTES = .*$",
      "DEFAULT_PACKED_BUFFER_SIZE_BYTES = 256 * 1024 * 1024  # 256MB", regex=True)
patch("trl/trainer/grpo_trainer.py", "            logits = logits / self.temperature\n",
      "            if self.temperature != 1.0:\n                logits = logits / self.temperature\n")
patch("vllm/config/speculative.py", 'if hf_config.model_type in ("qwen3_5", "qwen3_5_moe"):',
      'if hf_config.model_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe"):')

from vllm.distributed.weight_transfer import packed_tensor  # noqa: E402
from trl import GRPOTrainer  # noqa: E402
from vllm.config.speculative import SpeculativeConfig  # noqa: E402
assert packed_tensor.DEFAULT_PACKED_BUFFER_SIZE_BYTES <= 256 * 1024 * 1024
assert 'if self.temperature != 1.0:' in inspect.getsource(GRPOTrainer)
assert 'qwen3_5_text' in inspect.getsource(SpeculativeConfig.hf_config_override), 'vLLM MTP patch missing'
assert importlib.util.find_spec('fla') is not None, 'flash-linear-attention missing (envs/grpo-venv.txt pins 0.6.0)'
print('train env ok, patches applied')
