"""Draw the two GTL graphs from saved results (CPU only, no training).

    python scripts/plot_results.py --outputs outputs_small --guidance guidance/guidance.pt

1. guidance_distribution.png: histogram of guidance values for a few layers (like the library's
   plot_guidance_distribution, but with a log count axis, because most values are tiny).
   A health check of the matrix: almost all 0 = nearly everything frozen; all 1 = GTL does nothing;
   many small values and a few large ones = healthy (paper, Figure 3C). It does NOT show whether GTL helps.
2. validation_loss.png: validation loss per epoch for every run (baseline / gtl / random / ...), one line per
   seed. This is the graph that shows whether GTL helps.
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

COLORS = {"baseline": "#555555", "gtl": "#1f77b4", "random": "#d62728", "oldgtl": "#ff7f0e", "gtl_maths": "#2ca02c"}
LABELS = {"baseline": "baseline (no GTL)", "gtl": "GTL", "random": "random mask", "oldgtl": "old GTL (gradient)",
          "gtl_maths": "GTL, maths scouts"}


def pick_layers(names):
    """First and last block's attention + MLP, the embeddings and one norm (whatever exists)."""
    blocks = sorted({int(m.group(1)) for n in names if (m := re.search(r"layers\.(\d+)\.", n))})
    wanted = ["embed_tokens.weight"]
    if blocks:
        for b in (blocks[0], blocks[-1]):
            wanted += [f"layers.{b}.self_attn.q_proj.weight", f"layers.{b}.mlp.down_proj.weight"]
        wanted.append(f"layers.{blocks[len(blocks) // 2]}.input_layernorm.weight")
    return [n for w in wanted for n in names if n.endswith(w)][:7]


def plot_guidance(path, out_png):
    g = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    layers = pick_layers(list(g))
    bins = torch.linspace(0, 1, 51)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in layers:
        v = g[name].float().flatten().clamp(0, 1)
        counts = torch.histogram(v, bins=bins)[0]
        short = name.replace("model.", "")
        axes[0].plot(bins[:-1] + 0.01, (counts / v.numel()).clamp_min(1e-9), label=f"{short} (mean {v.mean():.3f})")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-7, 1.5)
    axes[0].set_xlabel("guidance value")
    axes[0].set_ylabel("share of the layer's weights (log)")
    axes[0].set_title("Guidance distribution per layer")
    axes[0].legend(fontsize=7)

    # whole model: share of weights whose guidance is at least x
    xs = torch.tensor([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 0.9])
    above, total, means = torch.zeros(len(xs), dtype=torch.float64), 0, []
    for name, t in g.items():
        v = t.float().flatten()
        above += (v[None, :] >= xs[:, None]).sum(1).double()
        total += v.numel()
        means.append(v.mean().item())
    share = (above / total).tolist()
    axes[1].plot(xs.tolist(), [100 * s for s in share], "o-", color=COLORS["gtl"])
    for x, s in zip(xs.tolist(), share):
        axes[1].annotate(f"{100 * s:.1f}%", (x, 100 * s), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("guidance at least")
    axes[1].set_ylabel("% of all weights")
    axes[1].set_title(f"Whole model: {total / 1e6:.0f}M weights, {len(g)} tensors")
    fig.suptitle(os.path.basename(path))
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return dict(zip([f">={x:g}" for x in xs.tolist()], [round(100 * s, 2) for s in share]))


def load_runs(folder):
    runs = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "metrics.json"))):
        m = json.load(open(path))
        if m.get("val_loss"):
            m["method"] = re.sub(r"_s\d+$", "", m["run_name"])
            runs.append(m)
    return runs


def _draw(ax, runs, title):
    labelled = set()
    for m in sorted(runs, key=lambda r: list(COLORS).index(r["method"]) if r["method"] in COLORS else 99):
        color = COLORS.get(m["method"])
        label = None if m["method"] in labelled else LABELS.get(m["method"], m["method"])
        labelled.add(m["method"])
        ax.plot(range(len(m["val_loss"])), m["val_loss"], color=color, alpha=0.85, label=label)
        ax.plot(m["best_epoch"], m["best_val_loss"], "o", color=color, ms=4)
    ax.set_xlabel("epoch (0 = before training)")
    ax.set_ylabel("validation loss (padding excluded)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def plot_losses(outputs, out_png):
    """One panel for outputs/<run>/, or one panel per outputs/train_<n>/ folder (data sizes)."""
    sizes = sorted(glob.glob(os.path.join(outputs, "train_*")), key=lambda f: int(f.rsplit("_", 1)[1]))
    groups = [(f"{f.rsplit('_', 1)[1]} training texts", load_runs(f)) for f in sizes] or \
             [(None, load_runs(outputs))]
    groups = [(t, r) for t, r in groups if r]
    if not groups:
        return 0
    fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 5), squeeze=False)
    for ax, (title, runs) in zip(axes[0], groups):
        _draw(ax, runs, title or f"{runs[0]['n_train']} training texts, one line per seed (dot = best epoch)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)

    if len(groups) > 1:            # best loss per method and data size
        methods = [m for m in COLORS if any(r["method"] == m for _, runs in groups for r in runs)]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        w = 0.8 / len(methods)
        for j, meth in enumerate(methods):
            xs, ys = [], []
            for i, (_, runs) in enumerate(groups):
                v = [r["best_val_loss"] for r in runs if r["method"] == meth]
                if v:
                    xs.append(i + (j - (len(methods) - 1) / 2) * w)
                    ys.append(sum(v) / len(v))
            bars = ax.bar(xs, ys, w, color=COLORS[meth], label=LABELS.get(meth, meth))
            ax.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        ax.set_xticks(range(len(groups)), [t for t, _ in groups])
        lo = min(r["best_val_loss"] for _, runs in groups for r in runs)
        hi = max(r["val_loss"][0] for _, runs in groups for r in runs)
        ax.set_ylim(lo - 0.05, hi + 0.03)
        ax.axhline(groups[0][1][0]["val_loss"][0], color="black", lw=0.8, ls="--", label="before fine-tuning")
        ax.set_ylabel("best validation loss (lower is better)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_png.replace(".png", "_best.png"), dpi=130)
        plt.close(fig)
    return sum(len(r) for _, r in groups)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs_small")
    p.add_argument("--guidance", default="guidance/guidance.pt")
    p.add_argument("--out", default=None, help="folder for the PNGs (default: <outputs>/plots)")
    a = p.parse_args()
    out = a.out or os.path.join(a.outputs, "plots")
    os.makedirs(out, exist_ok=True)
    print("share of weights with guidance >= x (%):", plot_guidance(a.guidance, os.path.join(out, "guidance_distribution.png")))
    print("runs plotted:", plot_losses(a.outputs, os.path.join(out, "validation_loss.png")))
    print("saved in", out)


if __name__ == "__main__":
    main()
