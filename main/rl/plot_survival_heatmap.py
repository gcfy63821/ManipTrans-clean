"""Plot a per-task survival heatmap: success rate as a function of normalized
start frame, one row per task.

Reads the same `per_task/<task>.json` files produced by `evaluate.py` (the same
inputs as `coverage_post.py`).

Usage:
    # default: scan dumps/ for the latest eval_* runs and aggregate per task
    python main/rl/plot_survival_heatmap.py

    # explicit dirs:
    python main/rl/plot_survival_heatmap.py dumps/eval_05-07-11-21-44 dumps/eval_05-07-11-39-05

    # latest only (when a task has multiple eval runs):
    python main/rl/plot_survival_heatmap.py --strategy latest

    # different bin count or output:
    python main/rl/plot_survival_heatmap.py --bins 20 -o my_heatmap.png
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Reuse the discovery logic so the inputs match `coverage_post.py`.
from coverage_post import find_per_task_files, aggregate


def short_label(task: str) -> str:
    """Compact label for the plot y-axis. `rt/<obj>_<verb>_<target>/<inst>` is
    long; we keep just the middle segment which has the manipulation semantics."""
    parts = task.split("/")
    if len(parts) >= 2:
        return parts[1]
    return task


def per_task_success_by_bin(eps_list, n_bins, min_per_bin=1):
    """For one task, compute success-rate per normalized-start-frame bin.
    Returns (rates, totals) — both length n_bins. rate is NaN where
    total < min_per_bin."""
    success_counts = np.zeros(n_bins, dtype=np.int64)
    total_counts = np.zeros(n_bins, dtype=np.int64)
    for d in eps_list:
        starts = np.asarray(d["start_frame"], dtype=np.float64)
        traj = np.asarray(d["traj_len"], dtype=np.float64)
        succ = np.asarray(d["success"], dtype=np.int64)
        if starts.size == 0:
            continue
        norm = np.clip(starts / np.where(traj > 0, traj, 1.0), 0.0, 1.0 - 1e-9)
        bin_idx = np.clip((norm * n_bins).astype(np.int64), 0, n_bins - 1)
        np.add.at(total_counts, bin_idx, 1)
        np.add.at(success_counts, bin_idx, succ)
    rates = np.full(n_bins, np.nan, dtype=np.float64)
    valid = total_counts >= min_per_bin
    rates[valid] = success_counts[valid] / total_counts[valid]
    return rates, total_counts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=["dumps"],
                   help="eval_<ts> dirs, parents thereof, or per_task json files. Default: dumps")
    p.add_argument("--strategy", choices=["all", "latest"], default="all",
                   help="When multiple eval runs exist per task: aggregate all (default) or latest only.")
    p.add_argument("--bins", type=int, default=10, help="Number of normalized-start-frame bins (default 10).")
    p.add_argument("--min-per-bin", type=int, default=1,
                   help="Bins with fewer episodes than this are shown as NaN (default 1).")
    p.add_argument("-o", "--out", default="dumps/survival_heatmap.png", help="Output PNG path.")
    p.add_argument("--annotate", action="store_true", default=True,
                   help="Write success rate inside each cell.")
    p.add_argument("--no-annotate", dest="annotate", action="store_false")
    args = p.parse_args(argv)

    files = find_per_task_files(args.paths)
    if not files:
        print("No per_task/*.json found under: " + ", ".join(args.paths), file=sys.stderr)
        sys.exit(1)
    grouped = aggregate(files, strategy=args.strategy)

    tasks = sorted(grouped.keys())
    n_bins = args.bins
    heatmap = np.zeros((len(tasks), n_bins), dtype=np.float64)
    totals = np.zeros((len(tasks), n_bins), dtype=np.int64)
    overall_rates = []
    n_episodes_per_task = []
    traj_lens_per_task = []

    for i, t in enumerate(tasks):
        eps = grouped[t]["data"]
        rates, count = per_task_success_by_bin(eps, n_bins, min_per_bin=args.min_per_bin)
        heatmap[i] = rates
        totals[i] = count
        # overall task success-rate (for sorting / annotation)
        n = sum(len(d["success"]) for d in eps)
        s = sum(int(np.sum(d["success"])) for d in eps)
        overall_rates.append(s / n if n else float("nan"))
        n_episodes_per_task.append(n)
        traj_len_set = set()
        for d in eps:
            traj_len_set.update(int(x) for x in d["traj_len"])
        traj_lens_per_task.append(traj_len_set)

    # Sort tasks by overall success rate (descending) so the heatmap reads naturally.
    order = np.argsort(-np.asarray(overall_rates))
    tasks = [tasks[i] for i in order]
    heatmap = heatmap[order]
    totals = totals[order]
    overall_rates = [overall_rates[i] for i in order]
    n_episodes_per_task = [n_episodes_per_task[i] for i in order]
    traj_lens_per_task = [traj_lens_per_task[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(8, 0.7 * n_bins + 4), 0.55 * len(tasks) + 2))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#bbbbbb")  # NaN cells
    masked = np.ma.masked_invalid(heatmap)
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0,
                   interpolation="nearest")

    # x-axis: bin edges
    ax.set_xticks(np.arange(n_bins + 1) - 0.5, minor=False)
    ax.set_xticklabels([f"{e:.1f}" for e in np.linspace(0, 1, n_bins + 1)],
                       rotation=0, fontsize=9)
    ax.set_xlabel("Normalized start frame   (start_frame / traj_len)")

    # y-axis: task labels with success-rate and n
    y_labels = [
        f"{short_label(t)}\n(n={n_episodes_per_task[i]}, sr={overall_rates[i]*100:.1f}%, "
        f"len={'/'.join(str(x) for x in sorted(traj_lens_per_task[i]))})"
        for i, t in enumerate(tasks)
    ]
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(y_labels, fontsize=9)

    if args.annotate:
        for i in range(len(tasks)):
            for j in range(n_bins):
                v = heatmap[i, j]
                count = totals[i, j]
                if np.isnan(v) or count == 0:
                    txt = "—"
                    color = "#444"
                else:
                    txt = f"{v*100:.0f}\n(n={count})"
                    color = "white" if (v < 0.25 or v > 0.75) else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=7.5, color=color)

    ax.set_title(
        "Per-task survival heatmap — success rate vs. normalized start frame\n"
        "(rows sorted by overall success rate; gray cells = no episodes in bin)",
        fontsize=11,
    )

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Success rate")
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    fig.tight_layout()
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap to {args.out}")


if __name__ == "__main__":
    main()
