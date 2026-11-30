"""Two real CPU/Gloo ranks exercise the collectives the GRPO trainer uses (grpo/distributed.py)."""
import argparse
import datetime
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from grpo.distributed import gather_rollouts, main_process_call


def worker(rank, rendezvous, backend):
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=2,
                            init_method=f"file://{rendezvous}", timeout=datetime.timedelta(seconds=90))
    try:
        local = [dict(id=f"{rank}:{i}", group_id=f"group-{rank}", label=f"label-{rank}",
                      prompt_hash=f"prompt-{rank}", status="ok") for i in range(4)]
        global_rows = gather_rollouts(local)
        assert [r["id"] for r in global_rows] == [f"{r}:{i}" for r in range(2) for i in range(4)]

        def score():  # a stand-in reward: rank 0 alone computes it from the gathered rows
            assert rank == 0
            return [float(np.tanh(i - 3.5)) for i, _ in enumerate(global_rows)]

        rewards = main_process_call(score)
        assert len(rewards) == 8
        both = gather_rollouts([rewards])
        assert both[0] == both[1]

        if backend == "nccl":
            # Exercise actual CUDA/BF16 backward + sharded optimizer plumbing.
            # This tiny network is NOT a substitute for the real TRL/Qwen path.
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
            torch.manual_seed(42)
            net = FSDP(torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Tanh(),
                torch.nn.Linear(64, 1)).cuda(rank), device_id=rank,
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16))
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
            for _ in range(2):
                optimizer.zero_grad()
                prediction = net(torch.ones(4, 64, device=rank)).float().flatten()
                target = torch.tensor(rewards[rank*4:(rank+1)*4], device=rank)
                loss = (prediction - target).square().mean()
                assert torch.isfinite(loss)
                loss.backward()
                assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
                optimizer.step()
            print(f"rank {rank}: tiny BF16 FSDP backward/optimizer passed", flush=True)

        def fail():
            raise ValueError("injected encoder failure")
        try:
            main_process_call(fail)
        except RuntimeError as exc:
            assert "injected encoder failure" in str(exc)
        else:
            raise AssertionError("scoring failure was not propagated")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args()
    if args.backend == "nccl" and torch.cuda.device_count() < 2:
        raise RuntimeError("The NCCL test requires two available CUDA GPUs")
    with tempfile.TemporaryDirectory(prefix="grpo-gloo-") as tmp:
        mp.spawn(worker, args=(str(Path(tmp) / "rendezvous"), args.backend), nprocs=2, join=True)
    print(f"GRPO {args.backend} two-rank ordering, identical rewards and error propagation passed")
