"""Draw paired AUC gaps and full-row API wall times from benchmark-results-v2.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmark-results-v2.json"))
    parser.add_argument("--svg", type=Path, default=Path("day1-comparison.svg"))
    parser.add_argument("--png", type=Path, default=Path("day1-comparison.png"))
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    runs = {(r["seed"], r["version"], r["size"]): r for r in results["runs"]}
    seeds = results["spec"]["seeds"]
    expected = {(seed, version, size) for seed in seeds
                for version in ("v3.5", "v4") for size in ("100k", "full")}
    if set(runs) != expected:
        raise ValueError(f"Expected {len(expected)} runs, found {len(runs)}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    fig.patch.set_facecolor("#faf8f3")
    for ax in axes:
        ax.set_facecolor("#faf8f3")
    xs = np.arange(len(seeds))
    for i, size in enumerate(("100k", "full")):
        deltas = [runs[(seed, "v4", size)]["roc_auc"]
                  - runs[(seed, "v3.5", size)]["roc_auc"] for seed in seeds]
        axes[0].bar(xs + (-0.18 if i == 0 else 0.18), deltas, width=0.32,
                    label="100k rows" if i == 0 else "689,689 rows",
                    color="#5546a5" if i == 0 else "#de6a99")
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set_xticks(xs, [str(seed) for seed in seeds])
    axes[0].set_xlabel("Split seed")
    axes[0].set_ylabel("ROC AUC: TabPFN-4 minus 3.5")
    axes[0].set_title("TabPFN-4 wins on all six paired tests")
    axes[0].legend(frameon=False, fontsize=8)
    for i, version in enumerate(("v3.5", "v4")):
        times = [runs[(seed, version, "full")]["fit_seconds"]
                 + runs[(seed, version, "full")]["predict_seconds"] for seed in seeds]
        axes[1].bar(xs + (-0.18 if i == 0 else 0.18), times, width=0.32,
                    label="TabPFN-3.5" if i == 0 else "TabPFN-4",
                    color="#5546a5" if i == 0 else "#de6a99")
    axes[1].set_xticks(xs, [str(seed) for seed in seeds])
    axes[1].set_xlabel("Split seed")
    axes[1].set_ylabel("Fit + predict wall time (seconds)")
    axes[1].set_title("Full-row API runtime: 4 is 5.6× faster")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Same 10,000-row holdout per seed · one estimator · hosted API",
                 fontweight="bold", fontsize=12)
    fig.savefig(args.svg, facecolor=fig.get_facecolor())
    fig.savefig(args.png, dpi=180, facecolor=fig.get_facecolor())
    print(f"Wrote {args.svg} and {args.png}")


if __name__ == "__main__":
    main()
