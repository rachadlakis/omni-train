"""Guided Transfer Learning under FSDP2.

The guidance matrix (one value per weight, saved as {name: tensor}) is split across the
GPUs exactly like the weights: each rank keeps only the guidance for its own shard.

mode="update"  (default, the Adam fix)
    After optimizer.step():  new = old + guidance * (new - old)
    Guidance 0.01 really gives a 100x smaller change; guidance 0 gives no change at all,
    weight decay included. Each rank works on its own shard: no extra communication.

mode="grad"    (the paper's way; works with SGD, mostly cancelled by Adam)
    After backward():  grad *= guidance
"""

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from gtl_fsdp.distributed import log

_PREFIXES = ("_orig_mod.", "_checkpoint_wrapped_module.", "_fsdp_wrapped_module.", "module.")


def clean_name(name: str) -> str:
    for p in _PREFIXES:
        name = name.replace(p, "")
    return name


def _local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def _local_slice(g: torch.Tensor, p: DTensor) -> torch.Tensor:
    """This rank's piece of the full guidance g, cut exactly like p's shard (no communication).
    (distribute_tensor(..., src_data_rank=None) does the same, but only exists from torch 2.7.)"""
    shape, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
    index = tuple(slice(o, o + n) for o, n in zip(offset, shape))
    local = g[index]
    if tuple(local.shape) != tuple(p.to_local().shape):
        raise RuntimeError(f"Guidance slice {tuple(local.shape)} != local shard {tuple(p.to_local().shape)}")
    return local


def guidance_stats(guidance: dict) -> dict:
    total = zeros = ones = 0
    s, vmax, vmin = 0.0, float("-inf"), float("inf")
    for g in guidance.values():
        g = g.float()
        total += g.numel()
        zeros += (g == 0).sum().item()
        ones += (g == 1).sum().item()
        s += g.double().sum().item()
        vmax, vmin = max(vmax, g.max().item()), min(vmin, g.min().item())
    return {"min": vmin, "max": vmax, "mean": s / max(total, 1),
            "zero_fraction": zeros / max(total, 1), "one_fraction": ones / max(total, 1)}


class Guidance:
    def __init__(self, model, path: str, mode: str = "update"):
        if mode not in ("update", "grad"):
            raise ValueError("mode must be 'update' or 'grad'")
        self.mode = mode
        full = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        full = {clean_name(k): v for k, v in full.items()}
        self.stats = guidance_stats(full)
        log(f"Guidance {path}: min {self.stats['min']:.4g} | max {self.stats['max']:.4g} | "
            f"mean {self.stats['mean']:.4g} | exactly 0: {100 * self.stats['zero_fraction']:.2f}% | "
            f"exactly 1: {100 * self.stats['one_fraction']:.2f}%")
        if self.stats["one_fraction"] == 1.0:
            raise ValueError("Every guidance value is 1: GTL would do nothing.")
        if self.stats["zero_fraction"] == 1.0:
            raise ValueError("Every guidance value is 0: nothing could learn.")

        self.params, self.local_g, missing = {}, {}, []
        for name, p in model.named_parameters():
            key = clean_name(name)
            if not p.requires_grad:
                continue
            if key not in full:
                missing.append(key)
                continue
            g = full[key].to(torch.float32)
            if tuple(g.shape) != tuple(p.shape):
                raise ValueError(f"Guidance shape {tuple(g.shape)} != weight shape {tuple(p.shape)} for {key}")
            if isinstance(p, DTensor):
                # Every rank has the full tensor (memory-mapped file), so each one just keeps
                # its own slice: no communication.
                g = _local_slice(g, p).to(p.device)
            else:
                g = g.to(p.device)
            self.params[key] = p
            self.local_g[key] = g.contiguous()
        del full
        if missing:
            log(f"NOTE: {len(missing)} weight tensors have no guidance and train freely: {missing[:5]}")
        log(f"GTL on ({mode}): guidance for {len(self.local_g)} weight tensors")
        self.before = {k: torch.empty_like(_local(p)) for k, p in self.params.items()} if mode == "update" else None

    @torch.no_grad()
    def after_backward(self):
        if self.mode != "grad":
            return
        for k, p in self.params.items():
            if p.grad is not None:
                _local(p.grad).mul_(self.local_g[k].to(_local(p.grad).dtype))

    @torch.no_grad()
    def before_step(self):
        if self.before is None:
            return
        for k, p in self.params.items():
            self.before[k].copy_(_local(p))

    @torch.no_grad()
    def after_step(self):
        if self.before is None:
            return
        for k, p in self.params.items():
            w = _local(p)
            w.sub_(self.before[k]).mul_(self.local_g[k]).add_(self.before[k])
