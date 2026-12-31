"""Build, shuffle and inspect guidance matrices (runs on the CPU, no GPU needed).

    # 1. from scouts (each one saved by train.py with train.save=final):
    python -m gtl_fsdp.guidance build --base meta-llama/Llama-3.2-1B \\
        --scouts outputs/scout_0/model outputs/scout_1/model --out guidance.pt

    # 2. random-mask baseline: same values, shuffled inside each tensor
    python -m gtl_fsdp.guidance shuffle --input guidance.pt --out guidance_random.pt --seed 0

    # 3. check a matrix
    python -m gtl_fsdp.guidance stats --input guidance.pt

Formula (paper, section 2.2):  M = mean over scouts of (w_scout - w_base)^2   (or |.| with --absolute)
then per weight tensor:  max -> M/max(M) | mean -> M/mean(M) | minmax -> (M-min)/(max-min) | none.
Everything is float32 and read one tensor at a time, so memory stays near the size of one model.
"""

import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

from gtl_fsdp.gtl import guidance_stats


def _resolve_dir(name_or_dir: str, token=None) -> str:
    if os.path.isdir(name_or_dir):
        return name_or_dir
    from huggingface_hub import snapshot_download
    return snapshot_download(name_or_dir, allow_patterns=["*.safetensors", "*.json"], token=token)


class Weights:
    """Lazy access to the tensors of a Hugging Face model folder (one or several .safetensors files)."""

    def __init__(self, name_or_dir: str, token=None):
        folder = _resolve_dir(name_or_dir, token)
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                mapping = json.load(f)["weight_map"]
            self.where = {k: os.path.join(folder, v) for k, v in mapping.items()}
        else:
            files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
            if not files:
                raise FileNotFoundError(f"No .safetensors files in {folder}")
            self.where = {}
            for path in files:
                with safe_open(path, framework="pt") as f:
                    self.where.update({k: path for k in f.keys()})
        self._open = {}

    def keys(self):
        return list(self.where)

    def get(self, key) -> torch.Tensor:
        path = self.where[key]
        if path not in self._open:
            self._open[path] = safe_open(path, framework="pt")
        return self._open[path].get_tensor(key).to(torch.float32)


def normalize(m: torch.Tensor, how: str) -> torch.Tensor:
    if how == "max":
        return m / m.max().clamp_min(1e-30)
    if how == "mean":
        return m / m.mean().clamp_min(1e-30)
    if how == "minmax":
        return (m - m.min()) / (m.max() - m.min()).clamp_min(1e-30)
    if how == "none":
        return m
    raise ValueError(how)


def build(base: str, scouts, out: str, absolute=False, how="max", dtype="float32", token=None):
    base_w = Weights(base, token)
    scout_w = [Weights(s, token) for s in scouts]
    keys = [k for k in base_w.keys() if all(k in s.where for s in scout_w)]
    skipped = [k for k in base_w.keys() if k not in keys]
    if not keys:
        raise ValueError("No weight names in common between the base model and the scouts")
    if skipped:
        print(f"Skipping {len(skipped)} tensors missing from some scouts, e.g. {skipped[:3]}")
    result, changed, total = {}, 0, 0
    for i, k in enumerate(keys):
        b = base_w.get(k)
        if not torch.is_floating_point(b):
            continue
        m = torch.zeros_like(b)
        for s in scout_w:
            d = s.get(k) - b
            if d.shape != b.shape:
                raise ValueError(f"Shape mismatch for {k}")
            changed += (d != 0).sum().item()
            total += d.numel()
            m += d.abs() if absolute else d.pow(2)
        result[k] = normalize(m / len(scout_w), how).to(getattr(torch, dtype))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(keys)} tensors")
    torch.save(result, out)
    st = guidance_stats(result)
    print(f"Saved {out}: {len(result)} tensors from {len(scouts)} scouts")
    print(f"Scout weights that changed: {100 * changed / max(total, 1):.2f}%  (very low = bfloat16 rounding problem)")
    _print_stats(st)
    return st


def shuffle(inp: str, out: str, seed: int = 0):
    g = torch.load(inp, map_location="cpu", mmap=True, weights_only=True)
    gen = torch.Generator().manual_seed(seed)
    res = {k: v.flatten()[torch.randperm(v.numel(), generator=gen)].view_as(v).clone() for k, v in g.items()}
    torch.save(res, out)
    print(f"Saved random-mask guidance {out} (same values as {inp}, shuffled inside each tensor, seed {seed})")


def _print_stats(st):
    print(f"min {st['min']:.4g} | max {st['max']:.4g} | mean {st['mean']:.4g} | "
          f"exactly 0: {100 * st['zero_fraction']:.2f}% | exactly 1: {100 * st['one_fraction']:.2f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True, help="HF model name or local folder (the start point of the scouts)")
    b.add_argument("--scouts", nargs="+", required=True, help="scout model folders (saved by train.py)")
    b.add_argument("--out", required=True)
    b.add_argument("--absolute", action="store_true", help="|difference| instead of squared difference")
    b.add_argument("--normalize", default="max", choices=["max", "mean", "minmax", "none"])
    b.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                   help="file dtype (bfloat16 halves the size; values stay accurate to ~0.4%%)")
    s = sub.add_parser("shuffle")
    s.add_argument("--input", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("stats")
    t.add_argument("--input", required=True)
    a = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if a.cmd == "build":
        build(a.base, a.scouts, a.out, a.absolute, a.normalize, a.dtype, token)
    elif a.cmd == "shuffle":
        shuffle(a.input, a.out, a.seed)
    else:
        _print_stats(guidance_stats(torch.load(a.input, map_location="cpu", mmap=True, weights_only=True)))


if __name__ == "__main__":
    main()
