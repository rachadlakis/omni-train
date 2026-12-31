"""Build the experiment report (one self-contained HTML page) from the saved results.

    python scripts/make_report.py --outputs outputs_general --out outputs_general/report.html

Reads outputs/train_<n>/<method>/metrics.json and the guidance matrices, computes their statistics
(share of weights above thresholds, how much two matrices agree), and writes the page with the numbers
embedded as JSON. Charts are drawn in the page (SVG), so they follow the light/dark theme.
"""

import argparse
import glob
import html
import json
import os
import re

import torch

THRESHOLDS = [0.001, 0.01, 0.03, 0.1, 0.3, 0.5]
CAPS = {5: 80, 50: 40, 200: 25}           # epoch limit per data size (outputs_general/run_pipeline.sh)


def load_runs(outputs):
    runs = []
    for path in sorted(glob.glob(os.path.join(outputs, "train_*", "*", "metrics.json"))):
        m = json.load(open(path))
        size = int(path.split("train_")[1].split(os.sep)[0])
        name = os.path.basename(os.path.dirname(path))      # folder name (reused runs keep their old run_name)
        hit = re.fullmatch(r"(.+)_s(\d+)", name)
        method, seed = (hit.group(1), int(hit.group(2))) if hit else (name, m.get("seed", 0))
        runs.append({"size": size, "method": method, "seed": seed, "val": [round(v, 5) for v in m["val_loss"]],
                     "train": [round(v, 5) for v in m["train_loss"]], "best": round(m["best_val_loss"], 4),
                     "best_epoch": m["best_epoch"], "epochs": len(m["val_loss"]) - 1, "cap": CAPS.get(size),
                     "steps": m["steps"], "minutes": round(m["minutes"], 1),
                     "guidance_mean": (m.get("guidance_stats") or {}).get("mean")})
    return runs


@torch.no_grad()
def guidance_stats(path):
    g = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    total, s, above = 0, 0.0, [0] * len(THRESHOLDS)
    for t in g.values():
        v = t.float().flatten()
        total += v.numel()
        s += v.double().sum().item()
        for i, x in enumerate(THRESHOLDS):
            above[i] += (v >= x).sum().item()
    return {"mean": s / total, "weights": total, "tensors": len(g),
            "shares": {str(x): 100 * a / total for x, a in zip(THRESHOLDS, above)}}


@torch.no_grad()
def agreement(path_a, path_b, top=0.10):
    """Pearson correlation of two matrices over all weights, and the share of each tensor's top 10% that is
    also in the other's top 10% (10% would be pure chance)."""
    a = torch.load(path_a, map_location="cpu", mmap=True, weights_only=True)
    b = torch.load(path_b, map_location="cpu", mmap=True, weights_only=True)
    n = sa = sb = saa = sbb = sab = 0.0
    both = tops = 0
    for k in a:
        if k not in b:
            continue
        x, y = a[k].double().flatten(), b[k].double().flatten()
        n += x.numel(); sa += x.sum().item(); sb += y.sum().item()
        saa += (x * x).sum().item(); sbb += (y * y).sum().item(); sab += (x * y).sum().item()
        kk = max(1, int(top * x.numel()))
        ta = torch.zeros(x.numel(), dtype=torch.bool); ta[torch.topk(x, kk).indices] = True
        tb = torch.zeros(y.numel(), dtype=torch.bool); tb[torch.topk(y, kk).indices] = True
        both += (ta & tb).sum().item(); tops += kk
    cov = sab / n - (sa / n) * (sb / n)
    corr = cov / (((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2)) ** 0.5)
    return {"pearson": corr, "top10_overlap": 100 * both / tops}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs_general")
    p.add_argument("--general", default="guidance/general.pt")
    p.add_argument("--maths", default="guidance/guidance.pt")
    p.add_argument("--stats", default="outputs_general/report_stats.json", help="cache of the guidance statistics")
    p.add_argument("--template", default="scripts/report_template.html")
    p.add_argument("--out", default="outputs_general/report.html")
    a = p.parse_args()

    if os.path.exists(a.stats):
        stats = json.load(open(a.stats))
    else:
        stats = {"general": guidance_stats(a.general), "maths": guidance_stats(a.maths),
                 "agreement": agreement(a.general, a.maths)}
        json.dump(stats, open(a.stats, "w"), indent=1)
    data = {"runs": load_runs(a.outputs), "guidance": stats}
    page = open(a.template).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    open(a.out, "w").write(page)
    print(f"wrote {a.out}: {len(data['runs'])} runs")
    print(json.dumps(stats, indent=1))
    for r in data["runs"]:
        print(r["size"], r["method"], r["best"], "epoch", r["best_epoch"], "of", r["epochs"], "cap", r["cap"])


if __name__ == "__main__":
    main()
