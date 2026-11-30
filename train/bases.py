"""The base models SFT and GRPO support. Pick one with --base (train/train_lora.py), SFT_BASE
(train/sft.sh) or BASE (grpo/t2i/launch/prepare_policy.sh); code that only has a model directory uses for_model_dir().

Per base:
  repo, revision  the pinned Hugging Face checkpoint (instruct versions; all three are vision-language checkpoints whose
                  text model is what we train)
  layer           the decoder-layer class FSDP wraps
  lora            LoRA targets. A list matches module-name suffixes (PEFT's rule); a string is a full-name regex. Qwen keeps
                  the first SFT runs' exact list (its text-only loader has no vision modules). Gemma 4 loads with its vision and
                  audio towers, which also have q_proj/k_proj/..., so its regex keeps LoRA on the language model only.
  fla             needs flash-linear-attention (Qwen3.5's gated-delta-rule layers; without it the PyTorch path is ~3.5x
                  slower, docs/RUNNING.md "Trainer precision")
  mtp             has a multi-token-prediction head for vLLM speculative decoding (grpo.t2i.add_mtp, GRPO_SPEC_K > 0)
  rekey           the merged policy needs grpo.t2i.rekey_merged before vLLM serves it (Qwen's text-only merge)
Decoding (temperature 1, top_p 0.95, top_k 20, thinking off) and the system prompt are the project's and the same for
every base, so results compare. Gemma's own default is top_k 64; we keep 20.
"""
QWEN_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
GEMMA_LORA = r".*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

BASES = {
    "qwen3.8-27b": dict(repo="Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                        layer="Qwen3_5DecoderLayer", lora=QWEN_LORA, fla=True, mtp=True, rekey=True),
    "qwen3.5-9b": dict(repo="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                       layer="Qwen3_5DecoderLayer", lora=QWEN_LORA, fla=True, mtp=True, rekey=True),
    "gemma-4-31b": dict(repo="google/gemma-4-31B-it", revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
                        layer="Gemma4TextDecoderLayer", lora=GEMMA_LORA, fla=False, mtp=False, rekey=False),
}
DEFAULT = "qwen3.8-27b"
_FAMILY = {"qwen3_5": "qwen3.8-27b", "qwen3_5_text": "qwen3.8-27b", "gemma4": "gemma-4-31b", "gemma4_text": "gemma-4-31b"}


def get(name):
    if name not in BASES:
        raise ValueError(f"unknown base {name!r}; known: {sorted(BASES)}")
    return BASES[name]


def for_model_dir(path):
    """The family settings (layer, lora, fla, mtp, rekey) for a downloaded or merged model directory, from its config.
    Sizes of one family share them, so the family's first entry stands in (repo/revision are not meaningful here)."""
    import json
    from pathlib import Path
    config = json.loads((Path(path) / "config.json").read_text())
    for model_type in (config.get("model_type"), (config.get("text_config") or {}).get("model_type")):
        if model_type in _FAMILY:
            return BASES[_FAMILY[model_type]]
    raise ValueError(f"{path}: model_type {config.get('model_type')!r} is not a supported base family")


def _check():
    import json, tempfile
    from pathlib import Path
    assert get("qwen3.8-27b")["lora"] == QWEN_LORA and get("qwen3.5-9b")["layer"] == "Qwen3_5DecoderLayer"
    try:
        get("llama")
        raise AssertionError("an unknown base must fail")
    except ValueError:
        pass
    import re
    hit = lambda n: re.fullmatch(GEMMA_LORA, n) is not None
    assert hit("model.language_model.layers.3.self_attn.q_proj") and hit("model.language_model.layers.3.mlp.down_proj")
    assert not hit("model.vision_tower.encoder.layers.0.self_attn.q_proj"), "no LoRA on the vision tower"
    assert not hit("model.audio_tower.layers.0.self_attn.q_proj"), "no LoRA on the audio tower"
    assert not hit("model.language_model.embed_tokens") and not hit("model.embed_vision.embedding_projection")
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}))
        assert for_model_dir(t)["layer"] == "Gemma4TextDecoderLayer"
        (Path(t) / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))
        assert for_model_dir(t)["mtp"]
        (Path(t) / "config.json").write_text(json.dumps({"model_type": "llama"}))
        try:
            for_model_dir(t)
            raise AssertionError("an unsupported family must fail")
        except ValueError:
            pass


if __name__ == "__main__":
    _check()
    print("bases ok:", ", ".join(BASES))
