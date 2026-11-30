"""Speedup of the OpenMP grid contact by schedule (#27), from bench_contact's CSV.

    python scripts/plot_contact_schedules.py bench/results/contact_schedules_laptop.csv \\
        -o fig.png [--n 8000,64000] [--title T]

bench_contact (thread mode) writes one row per (schedule, N, version, threads) with the
median time of its rounds: version grid is the one-thread grid, grid_omp the OpenMP grid,
build and build_omp the grid build alone. This plots, for each N given (one panel each),
the speedup of grid_omp against threads, one line per schedule. The baseline is the
one-thread grid's time pooled over all schedule runs (the median of their medians), so
every schedule is measured against the same number and a slow or fast baseline run can't
move one schedule's line. Prints the speedups it plotted. Exit codes: 0 ok, 1 bad input,
2 bad command line. Needs scripts/requirements.txt (matplotlib).
"""

import argparse
import csv
import os
import statistics
import sys

COLUMNS = ["cpu_model", "logical_cpus", "proc_bind", "schedule", "chunk", "n", "version",
           "threads", "rounds", "seconds_median", "seconds_min", "seconds_max"]

# Reference palette, light mode, categorical slots 1-4, in fixed order (as plot_energy.py).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


class PlotError(Exception):
    """The input can't be plotted; the message says why."""


def load(path):
    """{(schedule, version, threads, n): seconds_median}. The schedule is 'static', or
    'dynamic,64'-style for kinds with a chunk size."""
    times = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != COLUMNS:
            raise PlotError(f"{path}: not a bench_contact thread-mode CSV (columns differ)")
        for k, values in enumerate(reader, start=2):
            if len(values) != len(COLUMNS):
                raise PlotError(f"{path}:{k}: expected {len(COLUMNS)} values")
            r = dict(zip(COLUMNS, values))
            try:
                key = (r["schedule"] if r["schedule"] in ("static", "auto")
                       else f"{r['schedule']},{r['chunk']}",
                       r["version"], int(r["threads"]), int(r["n"]))
                times[key] = float(r["seconds_median"])
            except ValueError:
                raise PlotError(f"{path}:{k}: threads, n or seconds_median isn't a number")
    if not times:
        raise PlotError(f"{path}: no rows")
    return times


def schedules(times):
    """The schedules in the file, in the order bench_contact's runs usually go."""
    order = {"static": 0, "dynamic": 1, "guided": 2, "auto": 3}
    return sorted({k[0] for k in times}, key=lambda s: (order.get(s.split(",")[0], 9), s))


def pooled_baseline(times, n):
    """The one-thread grid's time at n: the median over the schedule runs."""
    runs = [t for (s, v, th, nn), t in times.items() if v == "grid" and nn == n]
    if not runs:
        raise PlotError(f"no one-thread grid ('grid') rows at N = {n}")
    return statistics.median(runs)


def speedups(times, n):
    """{schedule: {threads: baseline / grid_omp time}} at n."""
    base = pooled_baseline(times, n)
    out = {}
    for (s, v, th, nn), t in times.items():
        if v == "grid_omp" and nn == n:
            out.setdefault(s, {})[th] = base / t
    if not out:
        raise PlotError(f"no OpenMP grid ('grid_omp') rows at N = {n}")
    return out


def plot(times, ns, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = schedules(times)
    if len(names) > len(COLORS):
        raise PlotError(f"{len(names)} schedules is too many lines to tell apart (at most "
                        f"{len(COLORS)})")
    fig, axes = plt.subplots(1, len(ns), figsize=(5 * len(ns), 4.5), dpi=100, sharey=True,
                             squeeze=False)
    for ax, n in zip(axes[0], ns):
        curves = speedups(times, n)
        threads = sorted({t for c in curves.values() for t in c})
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_SECONDARY)
        ax.tick_params(colors=TEXT_SECONDARY)
        ideal = [threads[-1] ** (k / 100.0) for k in range(101)]  # y = x on a log x axis
        ax.plot(ideal, ideal, color=TEXT_SECONDARY, linewidth=1, linestyle="--", label="ideal")
        for color, s in zip(COLORS, names):
            if s in curves:
                ts = sorted(curves[s])
                ax.plot(ts, [curves[s][t] for t in ts], color=color, linewidth=2, marker="o",
                        markersize=6, label=s)
                print(f"N = {n}, {s}: " + ", ".join(f"{t}t {curves[s][t]:.2f}x" for t in ts))
        ax.set_xscale("log", base=2)
        ax.set_xticks(threads)
        ax.set_xticklabels([str(t) for t in threads])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("OpenMP threads", color=TEXT)
        ax.set_title(f"N = {n:,}", color=TEXT, loc="left")
    axes[0][0].set_ylabel("speedup vs the one-thread grid", color=TEXT)
    axes[0][-1].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.suptitle(title or "Grid contact on OpenMP threads, by schedule", color=TEXT, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main(argv):
    parser = argparse.ArgumentParser(description="Plot bench_contact's schedule comparison.")
    parser.add_argument("results", help="CSV from bench_contact N_max rounds threads results.csv")
    parser.add_argument("-o", "--out", required=True, help="output image, e.g. fig.png")
    parser.add_argument("--n", default="8000,64000", help="particle counts to plot (one panel each)")
    parser.add_argument("--title", help="plot title")
    args = parser.parse_args(argv)
    try:
        ns = [int(v) for v in args.n.split(",")]
    except ValueError:
        parser.error(f"--n needs whole numbers like 8000,64000, got '{args.n}'")
    if not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):
        print(f"plot_contact_schedules.py: the folder for '{args.out}' doesn't exist",
              file=sys.stderr)
        return 1
    try:
        times = load(args.results)
        plot(times, ns, args.out, args.title)
    except (PlotError, OSError) as err:
        print(f"plot_contact_schedules.py: {err}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
