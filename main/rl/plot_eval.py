"""Visualize the success / failure distribution of a single task evaluated by
`main/rl/evaluate.py`.

Reads one of the per-task JSON files written under
    <eval_run>/per_task/<safe_task_name>.json
and produces a multi-panel PNG showing where episodes terminated relative to
the demo trajectory length, split by success / failure.

Usage:
    python main/rl/plot_eval.py dumps/eval_05-07-12-34-56/per_task/rt__mallet_crush_banana__mallet_1.json
    # or aim at the eval dir and pick the task by name (no need to sanitize):
    python main/rl/plot_eval.py dumps/eval_05-07-12-34-56 --task "rt/mallet_crush_banana/mallet_1"
    # custom output path / bin count:
    python main/rl/plot_eval.py <input> -o my_plot.png --bins 40
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


def load_task_data(path_or_dir: str, task_name: str = None) -> dict:
    """Locate and load a per-task JSON. `path_or_dir` may be either the JSON
    file directly or the eval_<ts> directory (in which case --task is required)."""
    if os.path.isfile(path_or_dir):
        with open(path_or_dir) as f:
            return json.load(f)

    if os.path.isdir(path_or_dir):
        per_task_dir = os.path.join(path_or_dir, "per_task")
        if not os.path.isdir(per_task_dir):
            per_task_dir = path_or_dir
        if task_name is None:
            files = sorted(f for f in os.listdir(per_task_dir) if f.endswith(".json"))
            raise SystemExit(
                f"--task is required when input is a directory. Available task files:\n"
                + "\n".join(f"  {f}" for f in files)
            )
        safe = (
            task_name.replace("/", "__").replace("\\", "__")
            .replace(" ", "_").replace(":", "_")
        )
        candidate = os.path.join(per_task_dir, f"{safe}.json")
        if not os.path.isfile(candidate):
            raise SystemExit(f"No per-task file at {candidate}")
        with open(candidate) as f:
            return json.load(f)

    raise SystemExit(f"Path not found: {path_or_dir}")


def plot(data: dict, out_path: str, bins: int = 30):
    running = np.asarray(data["running_steps"], dtype=np.float64)
    start = np.asarray(data["start_frame"], dtype=np.float64)
    terminal = np.asarray(data["terminal_frame"], dtype=np.float64)
    traj_len = np.asarray(data["traj_len"], dtype=np.float64)
    success = np.asarray(data["success"], dtype=bool)

    if running.size == 0:
        raise SystemExit("No episodes recorded for this task — nothing to plot.")

    succ_running = running[success]
    fail_running = running[~success]
    succ_terminal = terminal[success]
    fail_terminal = terminal[~success]

    n_succ, n_fail = int(success.sum()), int((~success).sum())
    rate = n_succ / running.size

    # Use the median trajectory length as the reference axis for the survival
    # curve. (All envs assigned to one task should share the same demo, so this
    # is essentially the one trajectory length.)
    ref_traj_len = float(np.median(traj_len)) if traj_len.size else 1.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Task: {data.get('task', '?')}\n"
        f"episodes={running.size}  success={n_succ}  fail={n_fail}  "
        f"rate={rate:.3f}  discarded={data.get('n_discarded', 0)}  "
        f"max_survival={data.get('max_survival_steps', float('nan')):.0f} steps",
        fontsize=11,
    )

    # --- (0,0) Histogram of running_steps split by outcome ---
    ax = axes[0, 0]
    edges = np.linspace(0, max(running.max(), 1.0), bins + 1)
    ax.hist(
        [fail_running, succ_running],
        bins=edges, stacked=True,
        label=[f"failure (n={n_fail})", f"success (n={n_succ})"],
        color=["#d6604d", "#4393c3"], edgecolor="black", linewidth=0.3,
    )
    ax.axvline(np.median(running), ls="--", color="k", lw=1, label=f"median={np.median(running):.0f}")
    ax.set_xlabel("running_steps (frames executed)")
    ax.set_ylabel("# episodes")
    ax.set_title("Episode length distribution")
    ax.legend(loc="upper right", fontsize=9)

    # --- (0,1) Survival curve over absolute trajectory frame ---
    # For each frame f along the demo, fraction of episodes still alive at f
    # (episodes with start_frame <= f < terminal_frame).
    ax = axes[0, 1]
    frames = np.linspace(0, ref_traj_len, 200)
    alive_total = np.array(
        [np.sum((start <= f) & (terminal > f)) for f in frames], dtype=np.float64
    )
    alive_succ = np.array(
        [np.sum((start[success] <= f) & (terminal[success] > f)) for f in frames],
        dtype=np.float64,
    )
    alive_fail = np.array(
        [np.sum((start[~success] <= f) & (terminal[~success] > f)) for f in frames],
        dtype=np.float64,
    )
    started = np.array([np.sum(start <= f) for f in frames], dtype=np.float64)
    started_safe = np.where(started > 0, started, 1.0)
    ax.plot(frames, alive_total / started_safe, color="black", lw=2, label="total alive / started")
    ax.plot(frames, alive_succ / started_safe, color="#4393c3", lw=1.5, label="successful path")
    ax.plot(frames, alive_fail / started_safe, color="#d6604d", lw=1.5, label="failed path")
    ax.axvline(ref_traj_len, ls=":", color="gray", lw=1, label=f"traj_len={ref_traj_len:.0f}")
    ax.set_xlabel("absolute trajectory frame")
    ax.set_ylabel("fraction still running")
    ax.set_title("Survival curve along the demo trajectory")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower left", fontsize=9)

    # --- (1,0) Scatter: start_frame vs terminal_frame, colored by outcome ---
    ax = axes[1, 0]
    ax.scatter(start[~success], terminal[~success], s=18, alpha=0.6,
               color="#d6604d", label=f"failure (n={n_fail})")
    ax.scatter(start[success], terminal[success], s=18, alpha=0.7,
               color="#4393c3", label=f"success (n={n_succ})")
    lim = max(terminal.max(), ref_traj_len) * 1.05
    ax.plot([0, lim], [0, lim], ls=":", color="gray", lw=1, label="terminal=start (no progress)")
    ax.axhline(ref_traj_len, ls="--", color="green", lw=1, label="traj_len (success line)")
    ax.set_xlabel("start_frame")
    ax.set_ylabel("terminal_frame")
    ax.set_xlim(-5, lim)
    ax.set_ylim(-5, lim)
    ax.set_title("Where each episode started vs. ended")
    ax.legend(loc="lower right", fontsize=9)

    # --- (1,1) CDF of running_steps split by outcome ---
    ax = axes[1, 1]
    if succ_running.size:
        xs = np.sort(succ_running)
        ys = np.arange(1, xs.size + 1) / xs.size
        ax.plot(xs, ys, color="#4393c3", lw=2, label=f"success (n={n_succ})")
    if fail_running.size:
        xs = np.sort(fail_running)
        ys = np.arange(1, xs.size + 1) / xs.size
        ax.plot(xs, ys, color="#d6604d", lw=2, label=f"failure (n={n_fail})")
    ax.set_xlabel("running_steps")
    ax.set_ylabel("CDF within group")
    ax.set_title("Episode length CDF (success vs failure)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def plot_lifelines(data: dict, out_path: str, sort_by: str = "terminal"):
    """One horizontal line per episode spanning [start_frame, terminal_frame],
    colored by success/failure. Useful to see which initial frames are hard
    and where in the trajectory episodes tend to die.

    sort_by:
        'terminal' — by terminal_frame ascending (default, easiest to read)
        'start'    — by start_frame ascending
        'running'  — by episode length
        'success'  — failures first, successes last (grouped)
        'index'    — preserve original ordering
    """
    running = np.asarray(data["running_steps"], dtype=np.float64)
    start = np.asarray(data["start_frame"], dtype=np.float64)
    terminal = np.asarray(data["terminal_frame"], dtype=np.float64)
    traj_len = np.asarray(data["traj_len"], dtype=np.float64)
    success = np.asarray(data["success"], dtype=bool)

    if running.size == 0:
        raise SystemExit("No episodes recorded for this task — nothing to plot.")

    if sort_by == "terminal":
        order = np.lexsort((success.astype(int), terminal))
    elif sort_by == "start":
        order = np.argsort(start)
    elif sort_by == "running":
        order = np.argsort(running)
    elif sort_by == "success":
        order = np.lexsort((terminal, success.astype(int)))
    elif sort_by == "index":
        order = np.arange(running.size)
    else:
        raise SystemExit(f"Unknown --sort value: {sort_by}")

    n = running.size
    ref_traj_len = float(np.median(traj_len)) if traj_len.size else 1.0

    # Tall figure when there are many episodes; clamp to a sensible range.
    height = float(np.clip(2.5 + n * 0.05, 4, 22))
    fig, ax = plt.subplots(figsize=(12, height))

    succ_color = "#4393c3"
    fail_color = "#d6604d"
    for row, idx in enumerate(order):
        c = succ_color if success[idx] else fail_color
        ax.hlines(row, start[idx], terminal[idx], color=c, lw=1.0, alpha=0.85)
        # tick at start, end-cap denoting outcome
        ax.plot(start[idx], row, marker="|", color=c, ms=5, mew=1)
        end_marker = "o" if success[idx] else "x"
        ax.plot(terminal[idx], row, marker=end_marker, color=c, ms=4, mew=1.2)

    ax.axvline(ref_traj_len, ls="--", color="green", lw=1.2,
               label=f"traj_len ≈ {ref_traj_len:.0f}")
    ax.axvline(0, ls=":", color="gray", lw=0.8)

    n_succ = int(success.sum())
    n_fail = int((~success).sum())
    handles = [
        plt.Line2D([0], [0], color=succ_color, lw=2, marker="o",
                   ms=5, label=f"success (n={n_succ})"),
        plt.Line2D([0], [0], color=fail_color, lw=2, marker="x",
                   ms=5, label=f"failure (n={n_fail})"),
        plt.Line2D([0], [0], ls="--", color="green", lw=1.2,
                   label=f"traj_len ≈ {ref_traj_len:.0f}"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9)

    ax.set_xlabel("trajectory frame")
    ax.set_ylabel(f"episode (sorted by {sort_by})")
    ax.set_ylim(-1, n)
    ax.invert_yaxis()  # row 0 at top
    rate = n_succ / max(n, 1)
    ax.set_title(
        f"Episode lifelines — task: {data.get('task', '?')}\n"
        f"n={n}  success={n_succ}  fail={n_fail}  rate={rate:.3f}  "
        f"max_survival={data.get('max_survival_steps', float('nan')):.0f} steps"
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved lifelines figure to {out_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "input",
        help="Either a per_task/<task>.json file, or an eval_<ts> directory (then --task is required).",
    )
    p.add_argument("--task", default=None, help="Task name (only when `input` is a directory).")
    p.add_argument("-o", "--out", default=None, help="Output PNG path. Defaults next to input.")
    p.add_argument("--bins", type=int, default=30, help="Histogram bin count (default 30).")
    p.add_argument("--mode", choices=["both", "summary", "lifelines"], default="both",
                   help="Which figure(s) to produce.")
    p.add_argument("--sort", default="terminal",
                   choices=["terminal", "start", "running", "success", "index"],
                   help="How to sort episodes in the lifelines plot.")
    args = p.parse_args(argv)

    data = load_task_data(args.input, args.task)
    if args.out is None:
        if os.path.isfile(args.input):
            base = os.path.splitext(args.input)[0]
        else:
            safe = (data["task"].replace("/", "__").replace("\\", "__")
                    .replace(" ", "_").replace(":", "_"))
            base = os.path.join(args.input, safe)
        args.out = base + ".png"
    base, ext = os.path.splitext(args.out)
    if not ext:
        ext = ".png"

    if args.mode in ("both", "summary"):
        plot(data, base + ext, bins=args.bins)
    if args.mode in ("both", "lifelines"):
        plot_lifelines(data, base + "_lifelines" + ext, sort_by=args.sort)


if __name__ == "__main__":
    main()
