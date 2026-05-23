"""Post-hoc absolute-frame coverage from evaluate.py per-task dumps.

For each finished episode (across all per_task/<task>.json files found under the
given eval directories), compute whether its absolute terminal_frame reached
q * traj_len for q in [0.25, 0.5, 0.75, 1.0]. Aggregate per task.

Unlike `phase_rates` in results.json — which is relative to each episode's
random start frame — this metric is absolute: "did the policy push the demo
state past 25 / 50 / 75 / 100 % of the trajectory length, regardless of where
it started." That's the right number when you want phase to map onto a fixed
manipulation sub-stage in the demo.

Note: episodes are taken as-is from the per-task json — episodes that were
already discarded (`running_progress < eval_min_episode_length`) are NOT in
the file. Pass --include-discarded only if you re-emit them upstream.

Usage:
    # default: scan dumps/ for the latest eval_* runs and aggregate
    python main/rl/coverage_post.py

    # explicit dirs (one or more):
    python main/rl/coverage_post.py dumps/eval_05-07-11-21-44 dumps/eval_05-07-11-39-05

    # only latest run per task:
    python main/rl/coverage_post.py --strategy latest

    # custom thresholds:
    python main/rl/coverage_post.py --q 0.1 0.25 0.5 0.75 0.9 1.0
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict


DEFAULT_Q = [0.25, 0.50, 0.75, 1.00]


def find_per_task_files(roots):
    """Yield (eval_dir_mtime, json_path) for every per_task/*.json under roots."""
    out = []
    for root in roots:
        if os.path.isfile(root) and root.endswith(".json"):
            out.append((os.path.getmtime(root), root))
            continue
        if not os.path.isdir(root):
            print(f"warning: skipping missing path {root}", file=sys.stderr)
            continue
        # accept either an eval_<ts> dir or a parent of many.
        candidates = glob.glob(os.path.join(root, "per_task", "*.json"))
        candidates += glob.glob(os.path.join(root, "eval_*", "per_task", "*.json"))
        for p in candidates:
            eval_dir = os.path.dirname(os.path.dirname(p))
            out.append((os.path.getmtime(eval_dir), p))
    return out


def aggregate(files, strategy):
    """Group episodes by task name. strategy:
    'all'    — concatenate every json's episodes for a task (more data)
    'latest' — use only the newest eval_<ts> run per task
    """
    by_task = defaultdict(list)  # task -> list of (mtime, json_path)
    for mtime, path in files:
        with open(path) as f:
            d = json.load(f)
        by_task[d["task"]].append((mtime, path, d))

    grouped = {}
    for task, entries in by_task.items():
        entries.sort(key=lambda e: e[0], reverse=True)  # newest first
        chosen = [entries[0]] if strategy == "latest" else entries
        eps = []
        sources = []
        for mtime, path, d in chosen:
            eps.append(d)
            sources.append(path)
        grouped[task] = {"sources": sources, "data": eps}
    return grouped


def coverage_for_task(eps_list, q_thresholds):
    """Across (possibly multiple) eval json blobs for the same task, compute
    two flavours of coverage at each milestone q:

      uncond[q] = P(terminal_frame >= q * traj_len)             over all episodes
      cond[q]   = P(terminal_frame >= q * traj_len  |  start_frame < q * traj_len)

    With randomStateInit=True the unconditional version inflates the early
    milestones (an episode that starts at 80% trivially "passes" q=0.25/0.5/0.75
    without doing any work). The conditional version restricts to episodes that
    actually had to cross the milestone — that's the meaningful per-stage
    success rate."""
    n_total = 0
    n_success = 0
    n_failure = 0
    n_discarded_total = 0
    uncond_counts = {q: 0 for q in q_thresholds}
    cond_counts = {q: 0 for q in q_thresholds}
    cond_eligible = {q: 0 for q in q_thresholds}
    max_terminal_frac = 0.0
    traj_lens_seen = set()

    for d in eps_list:
        starts = d["start_frame"]
        terminals = d["terminal_frame"]
        traj_lens = d["traj_len"]
        succ = d["success"]
        n_discarded_total += int(d.get("n_discarded", 0))
        for sf, tf, tl, s in zip(starts, terminals, traj_lens, succ):
            if tl <= 0:
                continue
            n_total += 1
            if s:
                n_success += 1
            else:
                n_failure += 1
            traj_lens_seen.add(float(tl))
            frac = tf / tl
            if frac > max_terminal_frac:
                max_terminal_frac = frac
            for q in q_thresholds:
                threshold = q * tl
                reached = tf >= threshold
                if reached:
                    uncond_counts[q] += 1
                # Eligible only if the milestone was actually ahead of this episode.
                if sf < threshold:
                    cond_eligible[q] += 1
                    if reached:
                        cond_counts[q] += 1

    uncond_rates = {
        q: (uncond_counts[q] / n_total if n_total else float("nan"))
        for q in q_thresholds
    }
    cond_rates = {
        q: (cond_counts[q] / cond_eligible[q] if cond_eligible[q] else float("nan"))
        for q in q_thresholds
    }
    return {
        "n_episodes": n_total,
        "n_success": n_success,
        "n_failure": n_failure,
        "n_discarded": n_discarded_total,
        "traj_len": sorted(traj_lens_seen),
        "max_terminal_frac": max_terminal_frac,
        "uncond_counts": uncond_counts,
        "uncond_rates": uncond_rates,
        "cond_counts": cond_counts,
        "cond_eligible": cond_eligible,
        "cond_rates": cond_rates,
    }


def fmt_pct(x):
    return f"{x*100:5.1f}%" if x == x else "  nan"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=["dumps"],
                   help="eval_<ts> dirs, parents thereof, or per_task json files. Default: dumps")
    p.add_argument("--strategy", choices=["all", "latest"], default="all",
                   help="When multiple eval runs exist per task: aggregate all (default) or take latest only.")
    p.add_argument("--q", type=float, nargs="+", default=DEFAULT_Q,
                   help=f"Coverage fractions (default: {DEFAULT_Q}).")
    p.add_argument("--out", default=None,
                   help="Optional JSON output file with the full report.")
    p.add_argument("--mode", choices=["cond", "uncond", "both"], default="cond",
                   help="What to print in the table. 'cond' (default) restricts to "
                        "episodes whose start_frame < q*traj_len — the meaningful "
                        "per-stage success rate under randomStateInit=True. "
                        "'uncond' prints the raw P(terminal>=q*traj_len). "
                        "'both' prints both columns.")
    args = p.parse_args(argv)

    files = find_per_task_files(args.paths)
    if not files:
        print("No per_task/*.json found under: " + ", ".join(args.paths), file=sys.stderr)
        sys.exit(1)

    grouped = aggregate(files, strategy=args.strategy)

    # Pretty table.
    qs = list(args.q)

    def q_headers(prefix):
        return [f"{prefix}≥{q*100:.0f}%" for q in qs]

    if args.mode == "cond":
        q_cols = q_headers("")
    elif args.mode == "uncond":
        q_cols = q_headers("u")
    else:  # both
        q_cols = q_headers("c") + q_headers("u")

    headers = ["task", "n", "succ", "fail", "disc", "traj_len", "max_frac"] + q_cols
    rows = []
    report = {"strategy": args.strategy, "q": qs, "tasks": {}}

    for task in sorted(grouped):
        info = grouped[task]
        cov = coverage_for_task(info["data"], qs)
        report["tasks"][task] = {**cov, "sources": info["sources"]}
        if args.mode == "cond":
            q_cells = [fmt_pct(cov["cond_rates"][q]) for q in qs]
        elif args.mode == "uncond":
            q_cells = [fmt_pct(cov["uncond_rates"][q]) for q in qs]
        else:
            q_cells = (
                [fmt_pct(cov["cond_rates"][q]) for q in qs]
                + [fmt_pct(cov["uncond_rates"][q]) for q in qs]
            )
        rows.append([
            task,
            str(cov["n_episodes"]),
            str(cov["n_success"]),
            str(cov["n_failure"]),
            str(cov["n_discarded"]),
            "/".join(f"{int(t)}" for t in cov["traj_len"]),
            f"{cov['max_terminal_frac']:.3f}",
            *q_cells,
        ])

    # Compute column widths.
    col_w = [max(len(h), max((len(r[i]) for r in rows), default=0)) for i, h in enumerate(headers)]

    def line(cells):
        return "  ".join(c.ljust(col_w[i]) for i, c in enumerate(cells))

    print()
    print(line(headers))
    print(line(["-" * w for w in col_w]))
    for r in rows:
        print(line(r))
    print()

    print("Sources used:")
    for task in sorted(grouped):
        for src in grouped[task]["sources"]:
            print(f"  [{task}] {src}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
