"""The scaling runs for #34, the same on every machine: three sweeps with bench.py, each
into its own CSV in bench/results/, then the plot commands to draw them.

    python scripts/scaling_runs.py NAME --label "Pearce PC" --threads 1,2,4,6,12 [--hip]
        [--main-threads 6] [--planet-sim build/release/planet_sim] [--dry-run]

  NAME          file name part: bench/results/scaling_time_vs_n_NAME.csv and so on
  --threads     OpenMP thread counts for the strong-scaling sweep
  --main-threads  thread count of every other OpenMP and Barnes-Hut run (default: the
                largest --threads; pick the fastest, e.g. 16 on Kyle's laptop, where 22
                is slower)
  --hip         also run the GPU (needs a HIP build): both precisions in time_vs_n, float
                in the breakdown
  --dry-run     print the bench.py commands instead of running them

The sweeps:
  time_vs_n   the gravity-only cloud from N = 1,000 to 100,000: serial, all-pairs OpenMP
              and Barnes-Hut on the most threads (and the GPU), 3 steps
  strong      all-pairs OpenMP at N = 16,000 and 64,000 on each --threads count, for
              speedup, efficiency and the Amdahl fit, 3 steps
  breakdown   configs/head_on.cfg (4,000 particles with contact), 20 steps: serial, then
              OpenMP and Barnes-Hut with contact on one thread (--serial-contact, the setup
              before #27) and on all threads (and the GPU), for where the step time goes

Each sweep repeats every run 3 times, interleaved. Run plugged in on a quiet machine with
a release build: on battery the laptop ran up to 1.8x slower and far noisier (#35). A
sweep that stops can be finished with bench.py run ... --resume.
"""

import argparse
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

CLOUD_NS = "1000,2000,4000,8000,16000,32000,64000,100000"
STRONG_NS = "16000,64000"
BREAKDOWN_CONFIG = "configs/head_on.cfg"


def results_path(kind, name):
    return os.path.join("bench", "results", f"scaling_{kind}_{name}.csv")


def sweeps(args):
    """The bench.py argument lists to run, in order."""
    most = str(args.main_threads or max(args.threads))
    common = ["--label", args.label, "--repeats", "3"]
    if args.planet_sim:
        common += ["--planet-sim", args.planet_sim]
    gpu = ["hip"] if args.hip else []
    out = []
    out.append(["run", "-o", results_path("time_vs_n", args.name), "--n", CLOUD_NS,
                "--backends", ",".join(["serial", "omp", "bh"] + gpu), "--threads", most,
                "--gpu-precision", "float,double", "--steps", "3"] + common)
    out.append(["run", "-o", results_path("strong", args.name), "--n", STRONG_NS,
                "--backends", "omp", "--threads", ",".join(str(t) for t in args.threads),
                "--steps", "3"] + common)
    breakdown = ["-o", results_path("breakdown", args.name), "--config", BREAKDOWN_CONFIG,
                 "--threads", most, "--gpu-precision", "float", "--steps", "20"] + common
    out.append(["run"] + breakdown + ["--backends", ",".join(["serial", "omp", "bh"] + gpu)])
    out.append(["run"] + breakdown + ["--backends", "omp,bh", "--serial-contact", "--append"])
    return out


def plots(args):
    """The bench.py plot commands for the three CSVs (printed, not run: titles and
    output folders are the author's choice)."""
    return [["plot", results_path("time_vs_n", args.name), "-o", "OUTDIR"],
            ["plot", results_path("strong", args.name), "-o", "OUTDIR"],
            ["plot", results_path("breakdown", args.name), "-o", "OUTDIR"]]


def main(argv):
    parser = argparse.ArgumentParser(description="Run the #34 scaling sweeps.")
    parser.add_argument("name", help="file name part, e.g. laptop or pearce")
    parser.add_argument("--label", required=True, help="machine name for the CSVs")
    parser.add_argument("--threads", type=bench.int_list, required=True,
                        help="OpenMP thread counts for strong scaling, e.g. 1,2,4,6,12")
    parser.add_argument("--main-threads", type=int,
                        help="threads for the time_vs_n and breakdown runs (default: the most)")
    parser.add_argument("--hip", action="store_true", help="also run the GPU backend")
    parser.add_argument("--planet-sim", help="planet_sim to run (default: bench.py's)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args(argv)
    if 1 not in args.threads:
        parser.error("--threads needs 1 (speedup is measured against one thread)")
    if args.main_threads is not None and args.main_threads < 1:
        parser.error("--main-threads needs a value >= 1")
    for argv_run in sweeps(args):
        print("bench.py " + shlex.join(argv_run), flush=True)
        if args.dry_run:
            continue
        code = bench.main(argv_run)
        if code != 0:
            print(f"scaling_runs.py: stopped; finish with --resume added to the command "
                  f"above", file=sys.stderr)
            return code
    print("plots:")
    for argv_plot in plots(args):
        print("  python scripts/bench.py " + shlex.join(argv_plot))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
