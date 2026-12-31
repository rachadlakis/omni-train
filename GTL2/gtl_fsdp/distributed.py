"""Process group setup, teardown and small helpers. Works with torchrun (also with 1 process)."""

import os
import random

import numpy as np
import torch
import torch.distributed as dist


def setup():
    """Start the process group. Returns (rank, world_size, local_rank, device).
    NCCL on GPUs, gloo on CPU (the CPU path is only for tests)."""
    if "RANK" not in os.environ:          # plain `python -m ...`: behave like torchrun with 1 process
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                          MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29511"))
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(f"Process {local_rank} needs GPU {local_rank}, but only {torch.cuda.device_count()} "
                               f"GPU(s) are visible: use --nproc_per_node={torch.cuda.device_count()} (NGPU=...)")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size(), local_rank, device


def cleanup():
    if dist.is_available() and dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dist.destroy_process_group()


def barrier():
    if dist.is_initialized():
        if dist.get_backend() == "nccl":
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg: str):
    """Print once (rank 0 only)."""
    if is_main():
        print(msg, flush=True)


def set_seed(seed: int):
    """Same seed on every rank, so every rank builds the same model and data order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def all_reduce_sum(values, device):
    """Sum a list of numbers over all ranks."""
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()
