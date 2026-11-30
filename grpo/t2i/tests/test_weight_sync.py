"""merged_named_params in grpo/t2i/trainer.py: on a real FSDP2-sharded PEFT model (2 CPU ranks, gloo) it serves vLLM the same
tensors TRL 1.12.0's in-place merge would (names, order, dtypes, shapes), except that each LoRA layer is W + dW rounded
once from the exact sum, the model is left bit-identical, and update_retained measures what survived the rounding.
Needs torch, PEFT and TRL: venvs/train/bin/python -m unittest grpo.t2i.tests.test_weight_sync"""
import functools
import inspect
import tempfile
import types
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from peft import LoraConfig, get_peft_model
from trl.generation.vllm_generation import VLLMGeneration

from grpo.t2i.trainer import merged_named_params

HIDDEN, INTERMEDIATE, BLOCKS, R, ALPHA = 64, 96, 2, 4, 8


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(HIDDEN)
        self.q_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.down_proj = torch.nn.Linear(INTERMEDIATE, HIDDEN, bias=True)
        self.gate = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)  # not a LoRA target

    def forward(self, x):
        return x + self.q_proj(self.norm(x)) + self.down_proj(self.gate(x))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(Block() for _ in range(BLOCKS))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def tiny_lora(seed=0):
    """bf16 base, LoRA on q_proj/down_proj with |dW|/|W| ~ 1e-3, as late in an early bf16 run: much of dW is below half a
    bf16 ulp of W. (nn.Linear's weights have std ~0.07 here; 2 * B @ A has std ~2 * 4e-5 * .5 * sqrt(4).)"""
    torch.manual_seed(seed)
    model = get_peft_model(Tiny().to(torch.bfloat16), LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.,
                                                                  target_modules=["q_proj", "down_proj"]))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn_like(p) * .5)
            elif "lora_B" in name:
                p.copy_(torch.randn_like(p) * 4e-5)
    return model


def fake_vllm_generation():
    fake = types.SimpleNamespace(accelerator=types.SimpleNamespace(device=torch.device("cpu")))
    fake._fix_param_name_to_vllm = functools.partial(VLLMGeneration._fix_param_name_to_vllm, fake)
    return fake


def whole(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def sharded_rank(rank, world, init_file):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        model = tiny_lora()
        # Exact references from the unsharded model, keyed by the base weight's state-dict name minus the wrapper.
        exact, delta32 = {}, {}
        with torch.no_grad():
            for path, layer in model.named_modules():
                if hasattr(layer, "lora_A"):
                    w, a, b = (x.weight.double() for x in (layer.base_layer, layer.lora_A["default"], layer.lora_B["default"]))
                    d = (b @ a) * layer.scaling["default"]
                    exact[f"{path}.base_layer.weight"], delta32[f"{path}.base_layer.weight"] = w + d, d.float()
        # As accelerate prepares it: activation-checkpoint wrappers, then FSDP2 per decoder layer and at the root.
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
        mesh = init_device_mesh("cpu", (world,))
        for block in model.base_model.model.layers:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        before = {k: whole(v).clone() for k, v in model.state_dict().items()}
        check(any("_checkpoint_wrapped_module." in p for p, _ in model.named_modules()), "test model lacks the checkpoint wrapper")
        unwrapped = lambda k: k.replace("_checkpoint_wrapped_module.", "")

        stats = {}
        ours = [(n, t.clone()) for n, t in merged_named_params(model, fake_vllm_generation()._fix_param_name_to_vllm, stats)]
        after = {k: whole(v) for k, v in model.state_dict().items()}
        check(all(torch.equal(before[k], after[k]) for k in before), "serving changed the model")

        # TRL 1.12.0's own path for PEFT + FSDP2 (_iter_named_params): merge in place, read, unmerge.
        model.merge_adapter()
        trl = [(n, t.clone()) for n, t in VLLMGeneration._iter_fsdp2_params(fake_vllm_generation(), model)]
        model.unmerge_adapter()
        drifted = {k: whole(v) for k, v in model.state_dict().items()}
        check(any(not torch.equal(before[k], drifted[k]) for k in before if "lora_" not in k),
              "TRL's merge/unmerge was expected to drift the bf16 base")

        check([n for n, _ in ours] == [n for n, _ in trl], f"names/order differ: {[n for n, _ in ours]} vs {[n for n, _ in trl]}")
        check(all(o.dtype == t.dtype and o.shape == t.shape for (_, o), (_, t) in zip(ours, trl)), "dtype/shape differ")
        served = dict(zip((n for n, _ in ours), (t for _, t in ours)))
        trl_served = dict(trl)
        lora_keys = {k for k in before if k.endswith(".base_layer.weight")}
        name_of = {k: unwrapped(k).removeprefix("base_model.model.").replace(".base_layer", "") for k in before}
        for k in before:
            if "lora_" in k or k in lora_keys:
                continue
            check(torch.equal(served[name_of[k]], trl_served[name_of[k]]), f"{k}: non-LoRA tensor differs from TRL's")

        applied = squared = 0.
        for k in lora_keys:
            x = exact[unwrapped(k)]
            mine, theirs = served[name_of[k]].double(), trl_served[name_of[k]].double()
            err, trl_err = (mine - x).abs(), (theirs - x).abs()
            # TRL rounds dW to bf16 before adding; that second rounding rarely changes the result, so the two mostly agree.
            check(bool((err <= trl_err + 1e-12).all()), f"{k}: a served element is further from W + dW than TRL's")
            nearest = x.float().to(torch.bfloat16).double()
            check(float((mine == nearest).double().mean()) > .999, f"{k}: not W + dW rounded once")
            w, d = before[k].float(), delta32[unwrapped(k)]
            applied += float(((served[name_of[k]].float() - w) * d).sum())
            squared += float(d.square().sum())
        retained = stats["update_retained"]
        check(abs(retained - applied / squared) < 1e-5, f"update_retained {retained} vs {applied / squared}")
        check(0. < retained < 1., f"update_retained {retained}: bf16 should keep part of a ~1e-3 update")
        if rank == 0:
            print(f"bf16 update_retained {retained:.2f}")
    finally:
        dist.destroy_process_group()


class WeightSyncTests(unittest.TestCase):
    def test_fsdp2_sharded_model_served_exactly_and_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(sharded_rank, args=(2, f"{d}/init"), nprocs=2)

    def test_fresh_adapter_serves_the_base_and_reports_nothing(self):
        model = tiny_lora()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.zero_()
        stats = {}
        served = dict(merged_named_params(model, fake_vllm_generation()._fix_param_name_to_vllm, stats))
        for k, v in model.state_dict().items():
            if "lora_" not in k:
                self.assertTrue(torch.equal(served[k.removeprefix("base_model.model.").replace(".base_layer", "")], v))
        self.assertIsNone(stats["update_retained"])

    def test_fp16_keeps_more_of_the_same_update(self):
        retained = {}
        for dtype in (torch.bfloat16, torch.float16):
            model = tiny_lora().to(dtype)
            stats = {}
            for _ in merged_named_params(model, fake_vllm_generation()._fix_param_name_to_vllm, stats):
                pass
            retained[dtype] = stats["update_retained"]
        self.assertGreater(retained[torch.float16], retained[torch.bfloat16])

    def test_merged_layer_refused(self):
        model = tiny_lora()
        model.merge_adapter()
        with self.assertRaises(ValueError):
            list(merged_named_params(model, fake_vllm_generation()._fix_param_name_to_vllm))

    def test_trl_still_merges_in_place_through_the_replaced_method(self):
        # What RenderGRPOTrainer replaces must still be where TRL 1.12.0 reads the weights: sync_weights' metadata pass, the main
        # process's stream, the other ranks' gathers, colocate mode.
        self.assertIn("merge_adapter()", inspect.getsource(VLLMGeneration._iter_named_params))
        sync = inspect.getsource(VLLMGeneration.sync_weights)
        self.assertEqual(sync.count("self._iter_named_params()"), 4)
        self.assertNotIn("merge_adapter", sync)


if __name__ == "__main__":
    unittest.main()
