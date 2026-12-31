"""Read every outputs/<run>/metrics.json and compare the methods.

    python scripts/summarize.py outputs

Runs are grouped by name without the seed suffix (gtl_s0, gtl_s1 -> gtl).
GTL "works" only if it beats BOTH the baseline and the random mask by more than the seed spread.
"""

import glob
import json
import os
import re
import statistics
import sys


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    groups = {}
    for path in sorted(glob.glob(os.path.join(folder, "*", "metrics.json"))):
        m = json.load(open(path))
        if m.get("best_val_loss") is None:
            continue                                      # scouts have no validation
        name = re.sub(r"_s\d+$", "", m["run_name"])
        groups.setdefault(name, []).append(m)
    if not groups:
        print(f"No finished runs with validation in {folder}")
        return

    rows = []
    print(f"{'method':<16}{'seeds':>6}{'best val (mean)':>17}{'± std':>9}{'best epoch':>12}{'start':>9}")
    for name, runs in groups.items():
        vals = [r["best_val_loss"] for r in runs]
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        ep = statistics.mean(r["best_epoch"] for r in runs)
        rows.append((name, mean, std))
        print(f"{name:<16}{len(runs):>6}{mean:>17.4f}{std:>9.4f}{ep:>12.1f}{runs[0]['val_loss'][0]:>9.4f}")

    res = {n: (m, s) for n, m, s in rows}
    if "gtl" in res:
        print()
        for other in ("baseline", "random"):
            if other in res:
                d = res[other][0] - res["gtl"][0]
                noise = max(res["gtl"][1], res[other][1], 1e-4)
                word = "better than" if d > 2 * noise else "worse than" if d < -2 * noise else "about the same as"
                print(f"GTL is {word} {other} ({-d:+.4f} loss, seed spread ~{noise:.4f})")


if __name__ == "__main__":
    main()
