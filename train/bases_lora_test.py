"""LoRA lands where train/bases.py says, on tiny random models of each family (CPU, seconds): Qwen3.5 text-only keeps
the first SFT runs' eight projection types; Gemma 4, loaded with its vision tower as train_lora.py loads it, gets LoRA on the
language model only (and on all seven of its projection types). The FSDP wrap class exists in each model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import bases
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

def tiny(model_type, **text):
    cfg = AutoConfig.for_model(model_type)
    t = getattr(cfg, "text_config", cfg)
    for k, v in text.items():
        setattr(t, k, v)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)

def lora_names(model, base):
    m = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=bases.get(base)["lora"], task_type="CAUSAL_LM"))
    return [n for n, _ in m.named_modules() if n.endswith(".lora_A")]

q = tiny("qwen3_5_text", num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
         head_dim=16, vocab_size=128, layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_value_heads=4,
         linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16)
qn = lora_names(q, "qwen3.5-9b")
assert {n.rsplit(".", 2)[-2] for n in qn} == set(bases.QWEN_LORA), sorted({n.rsplit(".", 2)[-2] for n in qn})
assert any(type(m).__name__ == bases.get("qwen3.8-27b")["layer"] for m in q.modules())

# google/gemma-4-31B-it's config.json shrunk (train/fixtures): same architecture, vision tower included
from transformers import Gemma4Config
g = AutoModelForCausalLM.from_config(Gemma4Config.from_json_file(Path(__file__).with_name("fixtures") / "gemma4-31b-tiny-config.json"))
all_proj = [n for n, mod in g.named_modules() if n.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj")]
outside = [n for n in all_proj if "language_model" not in n]
gn = lora_names(g, "gemma-4-31b")
assert gn and all("language_model" in n for n in gn), "no LoRA outside the language model"
assert outside, "the test model must have vision/audio projections, or this test checks nothing"
assert {n.rsplit(".", 2)[-2] for n in gn} == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
assert any(type(m).__name__ == bases.get("gemma-4-31b")["layer"] for m in g.modules())
print(f"ok: qwen {len(qn)} LoRA layers; gemma {len(gn)} LoRA layers, {len(outside)} vision/audio projections left alone")
