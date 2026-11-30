"""Real HF Trainer checks of --sampling length-matched with train_lora's own WeightedTrainer: the examples arrive in the
sampler's order, the second epoch uses the second epoch's order, a resume continues where the run stopped (also inside
the second epoch), and a run without a validation set stops cleanly at --stop-step."""
import os, random, tempfile, types, unittest
from unittest import mock
from pathlib import Path
import torch
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import TrainingArguments
import train_lora
from sft_sampler import LengthMatchedSampler

SEEN = []  # the example id (first token) of every training forward, in order

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.emb = torch.nn.Embedding(1024, 8); self.head = torch.nn.Linear(8, 1024)
    def forward(self, input_ids, attention_mask=None):
        if self.training:
            SEEN.extend(input_ids[:, 0].tolist())
        return types.SimpleNamespace(logits=self.head(self.emb(input_ids)))

def data(n=40):
    rng = random.Random(0); rows = []
    for i, L in enumerate(rng.sample(range(3, 3 + 2 * n), n)):
        ids = [i] + [rng.randrange(40, 64) for _ in range(L - 1)]
        rows.append({"input_ids": ids, "labels": [-100] + ids[1:], "weight": 1.0, "length": L})
    return Dataset.from_list(rows)

def trainer(out, stop, sampling="length-matched", evaluate=False, max_steps=24, tokens=0, n=40):
    args = TrainingArguments(output_dir=out, max_steps=max_steps, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                             learning_rate=1e-2, logging_steps=1, save_strategy="steps", save_steps=100, eval_strategy="no",
                             report_to=[], use_cpu=True, seed=42, remove_unused_columns=False, dataloader_num_workers=0)
    torch.manual_seed(0)
    t = train_lora.WeightedTrainer(model=Tiny(), args=args, train_dataset=data(n),
                                   data_collator=lambda b: train_lora.collate(b, 0),
                                   callbacks=[train_lora.StopAtStepCallback(stop, evaluate=evaluate)])
    t.sampling = sampling; t.add_callback(train_lora.SamplerEpochCallback(t)); t.model_accepts_loss_kwargs = False
    t.token_budget = tokens
    return t

class SamplingTrainerTests(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        s = LengthMatchedSampler(data()["length"], 1, 2, seed=42)   # 40 examples, 20 updates per epoch
        self.expected = s.order(0) + s.order(1)[:8]                  # 24 updates of 2: all of epoch 0, 4 updates of epoch 1

    def test_examples_arrive_in_the_samplers_order_across_two_epochs(self):
        t = trainer(tempfile.mkdtemp(), 24); t.train()
        self.assertEqual(t.state.global_step, 24); self.assertEqual(SEEN, self.expected)
        self.assertNotEqual(self.expected[40:], self.expected[:8])   # so a repeat of epoch 0's order would have failed

    def test_resume_inside_the_second_epoch_continues_the_same_order(self):
        d = tempfile.mkdtemp(); trainer(d, 22).train()
        self.assertEqual(SEEN, self.expected[:44]); self.assertTrue((Path(d) / "checkpoint-22").exists())
        SEEN.clear(); t = trainer(d, 24); t.train(resume_from_checkpoint=str(Path(d) / "checkpoint-22"))
        self.assertEqual(t.state.global_step, 24); self.assertEqual(SEEN, self.expected[44:])

    def test_resume_inside_the_first_epoch_continues_the_same_order(self):
        d = tempfile.mkdtemp(); trainer(d, 7).train(); SEEN.clear()
        trainer(d, 12).train(resume_from_checkpoint=str(Path(d) / "checkpoint-7"))
        self.assertEqual(SEEN, self.expected[14:24])

    def test_the_epoch_callback_sets_the_samplers_epoch_from_the_update_count(self):
        # With several ranks accelerate wraps the batch sampler and nothing else passes the epoch on (one rank: it does,
        # so the two tests above pass without the callback). 35,000 examples on 8 ranks x 4: 1,094 updates per epoch.
        t = types.SimpleNamespace(length_sampler=LengthMatchedSampler(list(range(35000)), 8, 4))
        cb = train_lora.SamplerEpochCallback(t)
        for step, epoch in ((0, 0), (1093, 0), (1094, 1), (1100, 1), (2188, 2)):
            cb.on_epoch_begin(None, types.SimpleNamespace(global_step=step), None)
            self.assertEqual(t.length_sampler.epoch, epoch)
        none = train_lora.SamplerEpochCallback(types.SimpleNamespace(length_sampler=None))
        none.on_epoch_begin(None, types.SimpleNamespace(global_step=5), None)   # --sampling random: nothing to set

    def test_token_budget_batches_take_a_new_order_each_epoch(self):
        # --tokens-per-device: a plain DataLoader has no set_epoch, so the callback has to pass the epoch on.
        # 600 examples: the sampler sorts by length within chunks of 256, so a smaller set has one order whatever the seed.
        s = train_lora.TokenBudgetBatchSampler(data(600)["length"], 3000, 1, 0, seed=42)
        epoch0 = list(s); s.set_epoch(1); epoch1 = list(s)
        updates = -(-len(epoch0) // 2)                                # 2 micro-batches per update, the last one may be short
        ids = lambda batches: [i for b in batches for i in b]         # an example's id is its first token
        want = ids(epoch0) + ids(epoch1[:4])
        self.assertNotEqual(ids(epoch1[:4]), ids(epoch0[:4]))         # so a repeat of epoch 0's order would have failed
        t = trainer(tempfile.mkdtemp(), updates + 2, sampling="random", max_steps=updates + 2, tokens=3000, n=600); t.train()
        self.assertEqual(t.state.global_step, updates + 2); self.assertEqual(SEEN, want)

    def test_without_a_token_budget_there_is_no_token_sampler(self):
        t = trainer(tempfile.mkdtemp(), 2, sampling="random", max_steps=2); t.train()
        self.assertIsNone(t.token_sampler)

    def test_several_ranks_resuming_inside_a_later_epoch_need_the_epoch_callback(self):
        # accelerate's own sharding and skipping, called as transformers' _run_epoch calls them after a resume: 640
        # examples on 8 ranks x 4 are 20 updates per epoch; resume at update 25 = epoch 1 with 5 updates (20 batches) done
        n, ranks, acc = 640, 8, 4; L = random.Random(0).sample(range(1000, 9000), n)
        def after_resume(callback):
            per_rank = []
            for r in range(ranks):
                s = LengthMatchedSampler(L, ranks, acc, seed=42)
                dl = prepare_data_loader(DataLoader(range(n), batch_size=1, sampler=s, collate_fn=lambda b: b[0]),
                                         device=None, num_processes=ranks, process_index=r, put_on_device=False)
                if callback:
                    cb = train_lora.SamplerEpochCallback(types.SimpleNamespace(length_sampler=s))
                    cb.on_epoch_begin(None, types.SimpleNamespace(global_step=25), None)
                dl = skip_first_batches(dl, 5 * acc)
                dl.set_epoch(1)
                inner = getattr(getattr(dl, "batch_sampler", None), "batch_sampler", None)
                if hasattr(inner, "set_epoch"):
                    inner.set_epoch(1)
                per_rank.append(list(dl))
            self.assertEqual({len(p) for p in per_rank}, {(20 - 5) * acc})
            return [per_rank[r][m] for m in range(len(per_rank[0])) for r in range(ranks)]
        want = LengthMatchedSampler(L, ranks, acc, seed=42).order(1)[5 * acc * ranks:]
        self.assertEqual(after_resume(callback=True), want)
        self.assertNotEqual(after_resume(callback=False), want)      # accelerate alone replays epoch 0's order here

    def test_a_checkpoint_already_at_the_stop_step_is_not_trained_further(self):
        d = Path(tempfile.mkdtemp()); ck = d / "checkpoint-22"; ck.mkdir()
        (ck / "trainer_state.json").write_text('{"global_step": 22}')
        (ck / "adapter_model.safetensors").write_bytes(b"weights"); (ck / "adapter_config.json").write_text("{}")
        self.assertFalse(train_lora.already_at_stop(str(ck), 23, str(d / "out")))
        self.assertFalse((d / "out").exists())
        for stop in (22, 20):                                        # at the stop step, or past it
            self.assertTrue(train_lora.already_at_stop(str(ck), stop, str(d / "out")))
        self.assertEqual((d / "out" / "adapter_model.safetensors").read_bytes(), b"weights")
        self.assertEqual((d / "out" / "adapter_config.json").read_text(), "{}")
        with mock.patch.dict(os.environ, {"RANK": "3"}):             # the other ranks agree but leave the copy to rank 0
            self.assertTrue(train_lora.already_at_stop(str(ck), 22, str(d / "other")))
        self.assertFalse((d / "other").exists())
        # what it prevents: StopAtStepCallback acts after an update, so a resume from the stop checkpoint trains one more
        run = tempfile.mkdtemp(); trainer(run, 22).train(); SEEN.clear()
        t = trainer(run, 22); t.train(resume_from_checkpoint=str(Path(run) / "checkpoint-22"))
        self.assertEqual(t.state.global_step, 23); self.assertEqual(len(SEEN), 2)

    def test_length_matched_refuses_a_batch_size_other_than_one(self):
        t = trainer(tempfile.mkdtemp(), 2); t.args.per_device_train_batch_size = 2
        with self.assertRaisesRegex(ValueError, "needs --batch-size 1"):
            t.train()

    def test_random_sampling_does_not_use_the_sampler(self):
        t = trainer(tempfile.mkdtemp(), 3, sampling="random"); t.train()
        self.assertIsNone(t.length_sampler); self.assertNotEqual(SEEN, self.expected[:6])

    def test_without_a_validation_set_the_stop_must_not_ask_for_an_evaluation(self):
        with self.assertRaises(ValueError):                          # what evaluate=True does without --val-data
            trainer(tempfile.mkdtemp(), 2, evaluate=True).train()
        t = trainer(tempfile.mkdtemp(), 2); t.train(); self.assertEqual(t.state.global_step, 2)

    def test_a_diverged_run_fails_instead_of_training_on(self):
        state = types.SimpleNamespace(global_step=600)
        def feed(rows):
            cb = train_lora.StopOnDivergence()
            for r in rows:
                cb.on_log(None, state, None, logs=r)
        ok, nan = {"loss": 0.43, "grad_norm": 0.5}, {"loss": 0.0, "grad_norm": float("nan")}   # a NaN loss is logged as 0
        feed([{"loss": 0.54, "grad_norm": 0.09}] + [ok, nan, ok, nan, nan, ok] * 3)   # fp16 overflows: the scaler's job
        feed([ok, {"loss": 1.2, "grad_norm": 2.0}, {"loss": 12.96, "grad_norm": 3.0}, ok])   # a spike that recovers
        feed([ok, {"train_runtime": 1.0}, {"eval_loss": 9.0}])                         # not training lines
        with self.assertRaisesRegex(RuntimeError, "diverged by update 600"):
            feed([ok, nan, nan, nan])
        with self.assertRaisesRegex(RuntimeError, "diverged"):                         # finite, but 3x the first loss
            feed([ok] + [{"loss": 4.9, "grad_norm": 1.0}] * 3)
        t = trainer(tempfile.mkdtemp(), 4); t.add_callback(train_lora.StopOnDivergence()); t.train()   # a healthy run
        self.assertEqual(t.state.global_step, 4)

    def test_training_lines_carry_the_seconds_per_update(self):
        t = trainer(tempfile.mkdtemp(), 4); t.train()
        lines = [r for r in t.state.log_history if "loss" in r]
        self.assertNotIn("s_per_update", lines[0]); self.assertTrue(all(r["s_per_update"] >= 0 for r in lines[1:]))
        self.assertNotIn("fp16_scale", lines[-1])                    # only under --precision fp16

if __name__ == "__main__":
    unittest.main()
