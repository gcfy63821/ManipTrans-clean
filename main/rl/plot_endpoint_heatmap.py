"""Plot a per-task heatmap of where episodes started AND where they ended.

Layout: one row per task. Each row is binned by normalized start frame
(start_frame / traj_len). Cell color encodes how far the policy progressed
from that start point — specifically, the mean normalized terminal frame
(terminal_frame / traj_len) across episodes that started in the bin.

Brighter / lower-saturation = stayed near the starting frame (failed early).
Deeper color = pushed deep into the trajectory (succeeded or died late).

Usage:
    # default: scan dumps/, aggregate all eval_* runs, write to dumps/endpoint_heatmap.png
    python main/rl/plot_endpoint_heatmap.py

    # only latest eval per task, custom bins & output
    python main/rl/plot_endpoint_heatmap.py --strategy latest --bins 12 -o dumps/eh_latest.png

    # try a different palette
    python main/rl/plot_endpoint_heatmap.py --cmap mako
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

from coverage_post import find_per_task_files, aggregate


def setup_font(preferred="Aptos"):
    """Use the requested font if installed on this system, otherwise fall back
    silently to a matplotlib default. Aptos isn't bundled on most Linux boxes —
    drop Aptos.ttf into ~/.local/share/fonts/ and run `fc-cache -f` to enable.
    Avoid putting the missing font in the family list (it produces a stream of
    matplotlib `findfont: ... not found` warnings)."""
    available = {f.name for f in fm.fontManager.ttflist}
    if preferred in available:
        family = [preferred, "DejaVu Sans"]
        plt.rcParams["font.family"] = family
        plt.rcParams["font.sans-serif"] = family
        return preferred
    print(f"note: font '{preferred}' not found; using DejaVu Sans. "
          f"To install Aptos: drop Aptos.ttf into ~/.local/share/fonts/ "
          f"and run `fc-cache -f`.", file=sys.stderr)
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return None


def short_label(task: str) -> str:
    parts = task.split("/")
    return parts[1] if len(parts) >= 2 else task


def per_task_endpoint_stats(eps_list, n_bins, min_per_bin=1):
    """For one task, bin by normalized start_frame and report:
        - mean normalized terminal_frame  (depth = how far the policy got)
        - bin count
        - bin success rate (for optional secondary annotation)
    Returns three (n_bins,) arrays; depth/sr are NaN where count < min_per_bin."""
    sum_term = np.zeros(n_bins, dtype=np.float64)
    sum_succ = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    for d in eps_list:
        starts = np.asarray(d["start_frame"], dtype=np.float64)
        terminals = np.asarray(d["terminal_frame"], dtype=np.float64)
        succ = np.asarray(d["success"], dtype=np.float64)
        traj = np.asarray(d["traj_len"], dtype=np.float64)
        if starts.size == 0:
            continue
        traj_safe = np.where(traj > 0, traj, 1.0)
        norm_start = np.clip(starts / traj_safe, 0.0, 1.0 - 1e-9)
        norm_term = np.clip(terminals / traj_safe, 0.0, 1.0)
        bin_idx = np.clip((norm_start * n_bins).astype(np.int64), 0, n_bins - 1)
        np.add.at(sum_term, bin_idx, norm_term)
        np.add.at(sum_succ, bin_idx, succ)
        np.add.at(counts, bin_idx, 1)
    depth = np.full(n_bins, np.nan, dtype=np.float64)
    sr = np.full(n_bins, np.nan, dtype=np.float64)
    valid = counts >= min_per_bin
    depth[valid] = sum_term[valid] / counts[valid]
    sr[valid] = sum_succ[valid] / counts[valid]
    return depth, counts, sr


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=["dumps"],
                   help="eval_<ts> dirs / parents / per_task json files. Default: dumps")
    p.add_argument("--strategy", choices=["all", "latest"], default="all",
                   help="Aggregate all eval runs (default) or take latest per task.")
    p.add_argument("--bins", type=int, default=10, help="Start-frame bin count (default 10).")
    p.add_argument("--min-per-bin", type=int, default=1,
                   help="Bins with fewer episodes than this are blank (default 1).")
    p.add_argument("--cmap", default="YlGnBu",
                   help="Matplotlib/seaborn colormap (default 'YlGnBu' — fresh light→deep). "
                        "Try also 'viridis', 'mako', 'crest', 'GnBu', 'BuPu'.")
    p.add_argument("-o", "--out", default="dumps/endpoint_heatmap.png", help="Output PNG path.")
    p.add_argument("--annotate", action="store_true", default=True)
    p.add_argument("--no-annotate", dest="annotate", action="store_false")
    p.add_argument("--font", default="Aptos", help="Preferred font family (default: Aptos).")
    args = p.parse_args(argv)

    setup_font(args.font)

    files = find_per_task_files(args.paths)
    if not files:
        print("No per_task/*.json found under: " + ", ".join(args.paths), file=sys.stderr)
        sys.exit(1)
    grouped = aggregate(files, strategy=args.strategy)

    tasks = sorted(grouped.keys())
    n_bins = args.bins
    depth_mat = np.zeros((len(tasks), n_bins), dtype=np.float64)
    count_mat = np.zeros((len(tasks), n_bins), dtype=np.int64)
    sr_mat = np.zeros((len(tasks), n_bins), dtype=np.float64)
    overall_rates = []
    n_per_task = []
    traj_per_task = []

    for i, t in enumerate(tasks):
        eps = grouped[t]["data"]
        depth, counts, sr = per_task_endpoint_stats(eps, n_bins, args.min_per_bin)
        depth_mat[i] = depth
        count_mat[i] = counts
        sr_mat[i] = sr
        n_total = sum(len(d["success"]) for d in eps)
        n_succ = sum(int(np.sum(d["success"])) for d in eps)
        overall_rates.append(n_succ / n_total if n_total else float("nan"))
        n_per_task.append(n_total)
        tl = set()
        for d in eps:
            tl.update(int(x) for x in d["traj_len"])
        traj_per_task.append(tl)

    # Sort tasks by overall success rate desc, same convention as the survival plot.
    order = np.argsort(-np.asarray(overall_rates))
    tasks = [tasks[i] for i in order]
    depth_mat = depth_mat[order]
    count_mat = count_mat[order]
    sr_mat = sr_mat[order]
    overall_rates = [overall_rates[i] for i in order]
    n_per_task = [n_per_task[i] for i in order]
    traj_per_task = [traj_per_task[i] for i in order]

    # ---- plot ----
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888",
        "axes.labelcolor": "#333",
        "xtick.color": "#333",
        "ytick.color": "#333",
    })

    fig, ax = plt.subplots(figsize=(max(8.5, 0.75 * n_bins + 4.5), 0.6 * len(tasks) + 2.2),
                           facecolor="white")
    cmap = plt.get_cmap(args.cmap).copy()
    cmap.set_bad(color="#eeeeee")

    masked = np.ma.masked_invalid(depth_mat)
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0,
                   interpolation="nearest")

    # Overlay: a tiny "x = start bin center, y = task row" tick + an arrow toward
    # mean terminal — visual reminder of "started here, ended there". We draw a
    # short horizontal segment from start-bin-center (col j) to "expected end col"
    # mapped onto the same x-axis (depth * n_bins).
    for i in range(len(tasks)):
        for j in range(n_bins):
            d = depth_mat[i, j]
            if np.isnan(d):
                continue
            start_x = j  # column index = start bin center
            end_x = d * n_bins - 0.5   # absolute frame position mapped to columns
            # only draw if there's meaningful forward distance
            if end_x - start_x > 0.15:
                ax.annotate(
                    "", xy=(end_x, i), xytext=(start_x, i),
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.8,
                                    alpha=0.55, shrinkA=0, shrinkB=0),
                )

    # Bin edges on x-axis
    ax.set_xticks(np.arange(n_bins + 1) - 0.5, minor=False)
    ax.set_xticklabels([f"{e:.1f}" for e in np.linspace(0, 1, n_bins + 1)],
                       fontsize=9)
    ax.set_xlabel("Start frame")

    y_labels = [
        f"{short_label(t)}  ({overall_rates[i]*100:.0f}%)" for i, t in enumerate(tasks)
    ]
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(y_labels, fontsize=10)

    if args.annotate:
        for i in range(len(tasks)):
            for j in range(n_bins):
                d = depth_mat[i, j]
                c = count_mat[i, j]
                if np.isnan(d) or c == 0:
                    continue
                txt = f"{d*100:.0f}"
                color = "white" if d > 0.55 else "#222"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=9, color=color)

    ax.set_title("Where episodes started → ended", fontsize=12, color="#222")

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Reach")
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cb.outline.set_edgecolor("#888")

    fig.tight_layout()
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap to {args.out}")


if __name__ == "__main__":
    main()
