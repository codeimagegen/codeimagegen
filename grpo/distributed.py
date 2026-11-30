"""Cross-rank ordering and error propagation shared by GRPO training and CPU tests."""
import torch.distributed as dist


def gather_rollouts(local):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return [row for part in gathered for row in part]


def main_process_call(fn):
    packet = [None]
    if dist.get_rank() == 0:
        try:
            packet[0] = dict(result=fn())
        except Exception as exc:
            packet[0] = dict(error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(packet, src=0)
    if "error" in packet[0]:
        raise RuntimeError(packet[0]["error"])
    return packet[0]["result"]
