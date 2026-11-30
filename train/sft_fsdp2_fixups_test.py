"""train/sft_fsdp2_fixups.py against the real accelerate.Accelerator.prepare under FSDP2, on tiny random models built the
way train_lora.py builds them (CPU, one rank, seconds):
- Gemma 4 without the changes fails in prepare (the check fires); with them it prepares, its logits and layer_scalar
  are unchanged, two optimizer steps move every LoRA tensor, and BufferCheck passes;
- BufferCheck fails when a kept buffer is changed behind its back;
- Qwen3.5 has nothing to change and still prepares and trains.
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD:$PWD/train venvs/train/bin/python train/sft_fsdp2_fixups_test.py"""
import os, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ.update(FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP", FSDP_ACTIVATION_CHECKPOINTING="true",
                  FSDP_TRANSFORMER_CLS_TO_WRAP="Qwen3_5DecoderLayer")  # as train/sft.sh exports for every base
sys.modules["fla"] = None  # Qwen's linear attention on the PyTorch path: no kernel needed here
import torch, torch.distributed as dist
import bases
from sft_fsdp2_fixups import BufferCheck, prepare_model_for_fsdp2
from accelerate import Accelerator
from accelerate.utils import DistributedType, FullyShardedDataParallelPlugin
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import AutoConfig, AutoModelForCausalLM, Gemma4Config, TrainingArguments


def tiny(which):
    torch.manual_seed(0)
    if which == "gemma":
        m = AutoModelForCausalLM.from_config(
            Gemma4Config.from_json_file(Path(__file__).with_name("fixtures") / "gemma4-31b-tiny-config.json"), dtype=torch.bfloat16)
        for i, (n, b) in enumerate(x for x in m.named_buffers() if x[0].endswith("layer_scalar")):
            b.fill_(0.25 + 0.125 * i)  # distinct, exact in bf16: a lost or swapped buffer shows
        return m, bases.get("gemma-4-31b")
    cfg = AutoConfig.for_model("qwen3_5_text", num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=16, vocab_size=1024, layer_types=["linear_attention"] * 3 + ["full_attention"],
                               linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16), bases.get("qwen3.5-9b")


def run(which, fix):
    """Build, optionally apply the changes, prepare under FSDP2, train two steps. Returns what the asserts below need."""
    model, base = tiny(which)
    kept = prepare_model_for_fsdp2(model) if fix else {}
    scalars = {n: float(b) for n, b in model.named_buffers() if n.endswith("layer_scalar")}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=base["lora"], lora_dropout=0.0, task_type="CAUSAL_LM"))
    ids = torch.randint(3, 1000, (1, 40)); att = torch.ones_like(ids)
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=att).logits.float()
    model.train()
    targs = TrainingArguments(output_dir=tempfile.mkdtemp(), bf16=True, use_cpu=True, report_to=[], fsdp=True,
                              fsdp_config={"version": 2, "transformer_layer_cls_to_wrap": [base["layer"]], "cpu_offload": False,
                                           "sync_module_states": True, "cpu_ram_efficient_loading": True, "use_orig_params": True})
    plugin = FullyShardedDataParallelPlugin(**targs.fsdp_plugin_args)
    acc = Accelerator(cpu=True, mixed_precision="bf16")
    acc.state.distributed_type = DistributedType.FSDP; acc.state.fsdp_plugin = plugin; plugin.set_mixed_precision("bf16")
    assert acc.is_fsdp2 and plugin.transformer_cls_names_to_wrap == [base["layer"]], "train_lora.py's wrap class must win over the env"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model, opt = acc.prepare(model, opt)
    model.eval()
    with torch.no_grad():
        diff = (model(input_ids=ids, attention_mask=att).logits.float() - ref).abs().max().item()
    model.train()
    before = {k: v.detach().float().clone() for k, v in get_peft_model_state_dict(model).items()}
    for _ in range(2):
        with acc.autocast():
            logits = model(input_ids=ids, attention_mask=att).logits
        acc.backward(torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:])); opt.step(); opt.zero_grad()
    after = get_peft_model_state_dict(model)
    moved = sum(float((after[k].float() - before[k]).abs().sum()) > 0 for k in before)
    now = {n.split("base_model.model.")[-1]: float(b) for n, b in model.named_buffers() if n.endswith("layer_scalar")}
    return dict(model=model, kept=kept, diff=diff, tensors=len(after), moved=moved, other=[k for k in after if "lora_" not in k],
                scalars=scalars, scalars_now=now, args=targs)


def mps_only_host():
    """accelerate's FSDP2 preparation calls torch.mps.is_initialized, which this torch lacks on an MPS (macOS) host:
    the failure is the host's, not the code's. False on Linux, so the test runs there."""
    return torch.backends.mps.is_available() and not torch.cuda.is_available() and not hasattr(torch.mps, "is_initialized")


if __name__ == "__main__":
    from unittest import mock
    with mock.patch.object(torch.backends.mps, "is_available", return_value=False):
        assert not mps_only_host(), "the skip must not fire on a host without MPS (every Linux host)"
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert not mps_only_host(), "the skip must not fire on a CUDA host"
    if mps_only_host():
        print("SKIP: FSDP2 preparation needs a Linux (CPU or CUDA) host; accelerate calls torch.mps.is_initialized, "
              "which torch lacks on macOS")
        sys.exit(0)
    dist.init_process_group(backend="gloo", rank=0, world_size=1, init_method="file://" + tempfile.mktemp())
    state = types.SimpleNamespace(is_world_process_zero=True)
    try:
        run("gemma", fix=False)
        raise AssertionError("Gemma prepared without the changes: this test no longer checks anything")
    except (AttributeError, ValueError) as e:
        assert "device_mesh" in str(e) or "another FSDP group" in str(e), e

    g = run("gemma", fix=True)
    assert g["diff"] == 0, f"logits changed by {g['diff']}"
    assert len(g["kept"]) >= len(g["scalars"]) > 0 and g["scalars_now"] == g["scalars"], (g["scalars"], g["scalars_now"])
    assert g["moved"] == g["tensors"] > 0 and not g["other"], (g["moved"], g["tensors"], g["other"])
    BufferCheck(g["kept"]).on_train_begin(g["args"], state, None, model=g["model"])  # passes
    name, buf = next((n, b) for n, b in g["model"].named_buffers() if n.endswith("layer_scalar"))
    buf.zero_()
    try:
        BufferCheck(g["kept"]).on_train_begin(g["args"], state, None, model=g["model"])
        raise AssertionError("BufferCheck missed a zeroed buffer")
    except RuntimeError as e:
        assert "changed during FSDP preparation" in str(e), e

    q = run("qwen", fix=True)
    assert q["kept"] == {} and q["diff"] == 0 and q["moved"] == q["tensors"] > 0 and not q["other"]
    print(f"ok: gemma fails without the changes; with them {g['tensors']} LoRA tensors train, {len(g['kept'])} buffers kept, "
          f"logits unchanged; BufferCheck fires on a zeroed buffer; qwen untouched ({q['tensors']} LoRA tensors)")
