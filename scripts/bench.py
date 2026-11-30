"""Benchmark harness (#20): runs planet_sim --bench over a grid of settings, writes a CSV
with the hardware it ran on, and plots the results.

    python scripts/bench.py run -o bench/results/NAME.csv --n 1000,2000,4000 \\
        [--backends serial,omp,bh,hip] [--threads 1,2,4,6] [--schedules static,dynamic] \\
        [--steps 20] [--repeats 3] [--gpu-precision float,double] [--label "Pearce PC"] \\
        [--config configs/head_on.cfg] [--serial-contact] [--no-pin] \\
        [--planet-sim build/release/planet_sim] [--append | --resume] [--timeout SECONDS]
    python scripts/bench.py plot bench/results/NAME.csv [MORE.csv ...] -o OUTDIR \\
        [--title T] [--threads 1,6]

run
  The workload is either the built-in gravity-only cloud at each --n, or a config file
  (--config, a real collision with contact) at its own N; --steps sets the steps timed
  (it overrides the config's). planet_sim only times the step loop, not the setup, so a
  config's relaxation costs wall time on every run but isn't in seconds_per_step. The
  workload column names a config by its file name only, so give configs distinct names.
  serial runs once per N (1 thread), hip once per N and --gpu-precision (0 CPU
  threads), omp (all-pairs) and bh (Barnes-Hut, #35) once per N, --threads and
  --schedules. Threads are set with
  OMP_NUM_THREADS and, unless --no-pin, pinned to cores (OMP_PROC_BIND=close,
  OMP_PLACES=cores) so the OS can't move them around mid-run. Every other OMP_*, GOMP_*
  and KMP_* setting from your shell is removed first, so it can't change a run behind
  the CSV's back (an OMP_THREAD_LIMIT of 2 would make a "4 thread" row run 2).
  --schedules sets OMP_SCHEDULE for omp and bh runs (dynamic:64 means
  OMP_SCHEDULE=dynamic,64, a chunk of 64; 'default' leaves it unset). Three loops read
  it when it is set: all-pairs gravity (omp), the Barnes-Hut walk (bh, #35) and the
  OpenMP contact grid (#27). When it is unset each uses its own default, which is what
  a normal run gets: static for all pairs, dynamic,64 for the Barnes-Hut walk and the
  contact grid. Without --schedules every run is 'default'.
  Repeats are interleaved: round 1 runs every setting once, then round 2, and so on, so
  CPU clock changes (boost, heat, other programs) hit all settings alike instead of
  biasing whichever ran last. Every run is checked (exit code, exactly one bench line,
  and the backend, N, threads, steps and precision it reports); a failed run stops the
  sweep with the reason, and the rows already written stay in the CSV. One row per run.
  --append adds rows to an existing CSV with the same columns; --resume does too, but
  skips every setting and repeat already in it, to finish a sweep that stopped.
  Each row also records the step's time split: gravity_ and contact_seconds_per_step
  are the parts of seconds_per_step spent in each force (#34; the rest is the
  integrator). The GPU computes both in one kernel, so its contact part is 0.
  --serial-contact runs contact on one thread on omp and bh (the setup before #27,
  for a before/after comparison; contact column 'serial', otherwise 'default').
  Each row records which planet_sim ran (its path and file date) and the git commit;
  the commit gets '-dirty' if src/, CMakeLists.txt or CMakePresets.json have
  uncommitted changes (other edits don't change what's timed).

plot
  Takes the mean and standard deviation over the repeats of each setting (backend,
  threads, schedule, precision, N, pinning, steps, workload and label), and draws the
  mean with the standard deviation as error bars, and writes, when the data allows:
    OUTDIR/time_vs_n.png   seconds per step against N, log-log, one line per backend,
                           thread count and precision (needs 2+ values of N, so a
                           config workload, which has one N, never appears here)
    OUTDIR/speedup.png     OpenMP speedup and efficiency against threads, one line per
                           N, relative to OpenMP on 1 thread (needs threads=1 and 2+
                           thread counts), with an Amdahl's-law fit: the serial
                           fraction f that best matches S(p) = 1 / (f + (1 - f) / p)
    OUTDIR/breakdown.png   where each setting's step time goes: gravity, contact and
                           the rest, one bar per setting and N (needs rows with the
                           split, from planet_sim since #34; at most 8 bars)
  Each plot holds at most 6 lines (a plot with more is skipped, with the reason);
  --threads keeps only those OpenMP thread counts in time_vs_n and breakdown (e.g.
  serial + 3 thread counts + 2 GPU precisions is already 6), and --backends and --n
  keep only those backends and particle counts in every plot. It warns
  if one label mixes git commits or CPUs, since their repeats would be blended.

Exit codes: 0 ok, 1 a run failed or bad input, 2 bad command line.
Needs scripts/requirements.txt (numpy, matplotlib) for plot; run needs only Python.
"""

import argparse
import collections
import csv
import datetime
import math
import os
import re
import shlex
import statistics
import subprocess
import sys

COLUMNS = ["date", "label", "git_commit", "planet_sim", "cpu_model", "physical_cores",
           "logical_cpus", "gpu_model", "workload", "backend", "precision", "n", "threads",
           "schedule", "pinning", "steps", "repeat", "seconds_per_step", "contact",
           "gravity_seconds_per_step", "contact_seconds_per_step"]
# Results written before #34 have no contact or time-split columns; plot still reads them.
OLD_COLUMNS = COLUMNS[:-3]

# planet_sim's --bench line (src/main.cpp).
BENCH_LINE = re.compile(r"^bench backend=(\S+) n=(\d+) threads=(\d+) steps=(\d+) "
                        r"seconds_per_step=(\S+) precision=(\S+)"
                        r"(?: gravity_seconds_per_step=(\S+) contact_seconds_per_step=(\S+))?$")
HIP_DEVICE = re.compile(r"^planet_sim: hip device: (.*)$")

# Settings that change how the OpenMP runtime behaves; removed before every run.
OMP_PREFIXES = ("OMP_", "GOMP_", "KMP_")

# Files whose changes change what planet_sim computes (for '-dirty').
CODE_PATHS = ["src", "CMakeLists.txt", "CMakePresets.json"]

# Reference palette, light mode, categorical slots 1-6, in fixed order (as plot_energy.py).
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

# CPU backends that take an OpenMP thread count and schedule.
CPU_THREADED = ("omp", "bh")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PLANET_SIM = os.path.join(REPO, "build", "release", "planet_sim")

# One line in a plot: every setting except N (and threads, for speedup curves).
Series = collections.namedtuple(
    "Series", "label workload backend precision schedule threads pinning steps contact",
    defaults=("default",))


class BenchError(Exception):
    """A run failed or the input is unusable; the message says why."""


# ---- Settings and parsing ----

def int_list(text):
    """'1000,2000' -> [1000, 2000]; every value a whole number >= 1, no repeats."""
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"need whole numbers like 1,2,4, got '{text}'")
    if any(v < 1 for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"need distinct whole numbers >= 1, got '{text}'")
    return values


def word_list(choices):
    def parse(text):
        values = text.split(",")
        bad = [v for v in values if v not in choices]
        if bad or len(set(values)) != len(values):
            raise argparse.ArgumentTypeError(
                f"need distinct values from {','.join(choices)}, got '{text}'")
        return values
    return parse


def schedule_list(text):
    """OMP_SCHEDULE kinds: static, dynamic, guided or auto, or 'default' (leave
    OMP_SCHEDULE unset, so each loop uses its own default). A chunk size is written
    'dynamic:64' here (',' separates the list); it becomes OMP_SCHEDULE=dynamic,64."""
    values = text.split(",")
    for v in values:
        kind, _, chunk = v.partition(":")
        if v == "default":
            continue
        if kind not in ("static", "dynamic", "guided", "auto") or (chunk and not chunk.isdigit()):
            raise argparse.ArgumentTypeError(
                f"schedules are default, static, dynamic, guided or auto, with an optional "
                f"':chunk' (e.g. dynamic:64), got '{v}'")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"schedules repeat in '{text}'")
    return values


def settings(args):
    """Every (backend, n, threads, schedule, precision) to run, in a fixed order. n is
    None for a config workload (planet_sim decides it)."""
    ns = args.n if args.config is None else [None]
    out = []
    for n in ns:
        for backend in args.backends:
            if backend == "serial":
                out.append(("serial", n, 1, "", "double"))
            elif backend in CPU_THREADED:
                for t in args.threads:
                    for s in args.schedules:
                        out.append((backend, n, t, s, "double"))
            else:
                for prec in args.gpu_precision:
                    out.append(("hip", n, 0, "", prec))
    return out


def parse_bench_output(stdout):
    """The values of the one bench line in stdout. Raises BenchError if there isn't
    exactly one."""
    lines = [l for l in stdout.splitlines() if l.startswith("bench ")]
    if len(lines) != 1:
        raise BenchError(f"expected one 'bench ...' line, got {len(lines)}: {stdout.strip()!r}")
    m = BENCH_LINE.match(lines[0])
    if m is None:
        raise BenchError(f"can't read the bench line: {lines[0]!r}")
    seconds = float(m.group(5))
    # The time split is missing from a planet_sim older than #34: None, not 0.
    gravity = float(m.group(7)) if m.group(7) is not None else None
    contact = float(m.group(8)) if m.group(8) is not None else None
    return {"backend": m.group(1), "n": int(m.group(2)), "threads": int(m.group(3)),
            "steps": int(m.group(4)), "seconds_per_step": seconds, "precision": m.group(6),
            "gravity_seconds_per_step": gravity, "contact_seconds_per_step": contact}


def gpu_model(stderr):
    for line in stderr.splitlines():
        m = HIP_DEVICE.match(line)
        if m:
            return m.group(1).strip()
    return ""


def failure_reason(stderr):
    """What planet_sim said went wrong: its first 'planet_sim:' line (the reason; any
    usage text follows it), then the last few lines."""
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    first = next((l for l in lines if l.startswith("planet_sim:")), "")
    tail = "\n".join(lines[-3:])
    if first and first not in tail:
        return f"{first}\n...\n{tail}"
    return tail or "(nothing on stderr)"


# ---- Hardware and version ----

def parse_cpuinfo(text):
    """(model name, physical cores) from the text of /proc/cpuinfo. Physical cores are
    the distinct (physical id, core id) pairs; 0 if the file doesn't list them (some ARM
    and virtual machines). Model is '' if there's no 'model name' line."""
    model, cores = "", set()
    phys = core = None
    for line in text.splitlines() + [""]:
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name" and not model:
            model = value
        elif key == "physical id":
            phys = value
        elif key == "core id":
            core = value
        elif key == "":  # end of one CPU's block
            if phys is not None and core is not None:
                cores.add((phys, core))
            phys = core = None
    return model, len(cores)


def cpu_info():
    """(model name, physical cores, logical CPUs) of this machine, with fallbacks. Under
    WSL these are what the virtual machine reports, which can differ from the chip."""
    try:
        with open("/proc/cpuinfo") as f:
            model, physical = parse_cpuinfo(f.read())
    except OSError:
        model, physical = "", 0
    logical = os.cpu_count() or 0
    if not model:
        import platform
        model = platform.processor() or "unknown"
    return model, physical or logical, logical


def git_commit(repo=REPO):
    """Short commit of repo, with '-dirty' if the code that planet_sim is built from
    (CODE_PATHS) has uncommitted changes. 'unknown' outside a git checkout."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True,
                              capture_output=True, timeout=10)
        if head.returncode != 0:
            return "unknown"
        # core.autocrlf=input compares by content with line endings normalized: a Windows
        # checkout read from WSL has CRLF files that plain git there calls all modified.
        dirty = subprocess.run(["git", "-c", "core.autocrlf=input", "status", "--porcelain",
                                "--untracked-files=no", "--"] + CODE_PATHS, cwd=repo, text=True,
                               capture_output=True, timeout=10)
        return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def planet_sim_command(arg):
    """The command to run: the default build path as one word (so a space in the repo
    path is fine), or what --planet-sim says, split like a shell would ('python3 x.py')."""
    return [DEFAULT_PLANET_SIM] if arg is None else shlex.split(arg)


def describe_binary(cmd):
    """Which planet_sim this is, for the CSV: the last word of the command that is a file
    (the binary, or the script after a launcher), relative to the repo when inside it,
    with its modification time, so a stale or dev build can be told apart later."""
    path = next((w for w in reversed(cmd) if os.path.isfile(w)), None)
    if path is None:
        return " ".join(cmd)
    stamp = datetime.datetime.fromtimestamp(os.path.getmtime(path), datetime.timezone.utc)
    full = os.path.abspath(path)
    shown = os.path.relpath(full, REPO) if full.startswith(REPO + os.sep) else full
    return f"{shown} (built {stamp.strftime('%Y-%m-%dT%H:%M:%SZ')})"


# ---- run ----

def command(args, backend, n, precision):
    cmd = planet_sim_command(args.planet_sim)
    if args.config is not None:
        cmd += ["--config", args.config]
    else:
        cmd += ["--scenario", "cloud", "--n", str(n)]
    cmd += ["--backend", backend, "--steps", str(args.steps), "--bench"]
    if contact_mode(args, backend) == "serial":
        cmd += ["--serial-contact"]
    if backend == "hip":
        cmd += ["--gpu-precision", precision]
    return cmd


def contact_mode(args, backend):
    """'serial' if --serial-contact changes this backend's contact (omp and bh split it
    across threads otherwise), else 'default'."""
    return "serial" if args.serial_contact and backend in CPU_THREADED else "default"


def pinning(args, backend):
    """What the run's threads were pinned to: only CPU backends get pinned."""
    return "close/cores" if backend != "hip" and not args.no_pin else "none"


def environment(args, backend, threads, schedule):
    env = {k: v for k, v in os.environ.items() if not k.startswith(OMP_PREFIXES)}
    if backend != "hip":
        env["OMP_NUM_THREADS"] = str(threads)
        if backend in CPU_THREADED and schedule != "default":
            env["OMP_SCHEDULE"] = schedule.replace(":", ",")
        if pinning(args, backend) != "none":
            env["OMP_PROC_BIND"] = "close"
            env["OMP_PLACES"] = "cores"
    return env


def run_once(args, setting):
    """Runs one setting once and returns (parsed bench values, gpu model)."""
    backend, n, threads, schedule, precision = setting
    cmd = command(args, backend, n, precision)
    try:
        proc = subprocess.run(cmd, env=environment(args, backend, threads, schedule), text=True,
                              capture_output=True, timeout=args.timeout)
    except FileNotFoundError:
        raise BenchError(f"can't run '{cmd[0]}' (build planet_sim, or pass --planet-sim)")
    except subprocess.TimeoutExpired:
        raise BenchError(f"{' '.join(cmd)} took over {args.timeout:g} s (--timeout)")
    if proc.returncode != 0:
        why = "became NaN/Inf" if proc.returncode == 2 else f"exited with {proc.returncode}"
        raise BenchError(f"{' '.join(cmd)} {why}:\n{failure_reason(proc.stderr)}")
    got = parse_bench_output(proc.stdout)
    want_threads = threads if backend != "hip" else 0
    problems = []
    if got["backend"] != backend:
        problems.append(f"backend {got['backend']}, asked for {backend}")
    if n is not None and got["n"] != n:
        problems.append(f"n={got['n']}, asked for {n}")
    if got["threads"] != want_threads:
        problems.append(f"threads={got['threads']}, asked for {want_threads}")
    if got["steps"] != args.steps:
        problems.append(f"steps={got['steps']}, asked for {args.steps}")
    if got["precision"] != precision:
        problems.append(f"precision={got['precision']}, asked for {precision}")
    s = got["seconds_per_step"]
    if not (math.isfinite(s) and s > 0.0):
        problems.append(f"seconds_per_step={s}")
    if problems:
        raise BenchError(f"{' '.join(cmd)} reported something else: {'; '.join(problems)}")
    return got, gpu_model(proc.stderr)


def done_key(workload, backend, n, threads, schedule, precision, steps, pinned, contact,
             repeat):
    """What identifies one finished run for --resume. n is None for a config workload."""
    return (workload, backend, n, int(threads), schedule, precision, int(steps), pinned,
            contact, int(repeat))


def open_output(path, append):
    """(file, csv writer, keys of the runs already in it). An existing file needs --append
    (or --resume) and the same columns."""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise BenchError(f"the folder for '{path}' doesn't exist")
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists and not append:
        raise BenchError(f"'{path}' already exists (pass --append or --resume)")
    done = set()
    if exists:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            if next(reader, []) != COLUMNS:
                raise BenchError(f"'{path}' has other columns than this version of bench.py "
                                 "writes")
            for values in reader:
                r = dict(zip(COLUMNS, values))
                n = None if r["workload"].startswith("config:") else int(r["n"])
                done.add(done_key(r["workload"], r["backend"], n, r["threads"], r["schedule"],
                                  r["precision"], r["steps"], r["pinning"], r["contact"],
                                  r["repeat"]))
    f = open(path, "a" if exists else "w", newline="")
    writer = csv.writer(f)
    if not exists:
        writer.writerow(COLUMNS)
    return f, writer, done


def split_text(seconds):
    """A time-split value for the CSV: empty if planet_sim didn't report it."""
    return "" if seconds is None else f"{seconds:.6g}"


def run(args):
    if args.config is None and args.n is None:
        raise BenchError("give --n (cloud sizes) or --config")
    if args.config is not None and args.n is not None:
        raise BenchError("--n is for the cloud scenario; a --config sets its own N")
    if args.config is not None and not os.path.isfile(args.config):
        raise BenchError(f"config '{args.config}' doesn't exist")
    todo = settings(args)
    workload = f"config:{os.path.basename(args.config)}" if args.config else "cloud"
    model, physical, logical = cpu_info()
    fixed = {"date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "label": args.label, "git_commit": git_commit(),
             "planet_sim": describe_binary(planet_sim_command(args.planet_sim)),
             "cpu_model": model, "physical_cores": physical, "logical_cpus": logical,
             "workload": workload}
    f, writer, done = open_output(args.out, args.append or args.resume)
    plan = []
    for repeat in range(1, args.repeats + 1):
        for setting in todo:
            backend, n, threads, schedule, precision = setting
            key = done_key(workload, backend, n, threads, schedule, precision, args.steps,
                           pinning(args, backend), contact_mode(args, backend), repeat)
            if not (args.resume and key in done):
                plan.append((repeat, setting))
    skipped = len(todo) * args.repeats - len(plan)
    if skipped:
        print(f"--resume: {skipped} runs are already in {args.out}, {len(plan)} to go")
    with f:
        for k, (repeat, setting) in enumerate(plan, start=1):
            got, gpu = run_once(args, setting)
            backend, _, threads, schedule, precision = setting
            row = dict(fixed, gpu_model=gpu, backend=backend, precision=precision,
                       n=got["n"], threads=got["threads"], schedule=schedule,
                       pinning=pinning(args, backend), steps=got["steps"], repeat=repeat,
                       seconds_per_step=f"{got['seconds_per_step']:.6g}",
                       contact=contact_mode(args, backend),
                       gravity_seconds_per_step=split_text(got["gravity_seconds_per_step"]),
                       contact_seconds_per_step=split_text(got["contact_seconds_per_step"]))
            writer.writerow([row[c] for c in COLUMNS])
            f.flush()  # a later failure keeps the rows so far (and --resume can go on)
            print(f"[{k}/{len(plan)}] {backend} n={got['n']} threads={got['threads']}"
                  f"{' ' + schedule if schedule else ''}"
                  f"{' ' + precision if backend == 'hip' else ''}: "
                  f"{got['seconds_per_step']:.4g} s/step", flush=True)
    print(f"wrote {len(plan)} rows to {args.out} ({model}, {physical} cores, {logical} CPUs)")
    return 0


# ---- plot ----

def load_results(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header not in (COLUMNS, OLD_COLUMNS):
                raise BenchError(f"{path}: not a results file from this version of bench.py "
                                 "(columns differ)")
            for k, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise BenchError(f"{path}:{k}: expected {len(header)} values")
                r = dict(zip(header, values))
                r["contact"] = r.get("contact") or "default"
                try:
                    r["n"] = int(r["n"])
                    r["threads"] = int(r["threads"])
                    r["steps"] = int(r["steps"])
                    r["seconds_per_step"] = float(r["seconds_per_step"])
                    for c in ("gravity_seconds_per_step", "contact_seconds_per_step"):
                        r[c] = float(r[c]) if r.get(c) else None
                except ValueError:
                    raise BenchError(f"{path}:{k}: n, threads, steps or a seconds value isn't "
                                     "a number")
                rows.append(r)
    if not rows:
        raise BenchError("no rows to plot")
    return rows


def mixed_labels(rows):
    """Warnings for labels whose rows come from more than one git commit or CPU: their
    medians blend different code or hardware."""
    out = []
    for label in sorted({r["label"] for r in rows}):
        mine = [r for r in rows if r["label"] == label]
        for column in ("git_commit", "cpu_model"):
            values = sorted({r[column] for r in mine})
            if len(values) > 1:
                out.append(f"label '{label}' mixes {column} values {', '.join(values)}; "
                           f"their medians are blended (give each its own --label)")
    return out


def series_of(r):
    return Series(r["label"], r["workload"], r["backend"], r["precision"], r["schedule"],
                  r["threads"], r["pinning"], r["steps"], r["contact"])


def medians(rows):
    """{(Series, n): median s/step} over the repeats of each setting."""
    groups = {}
    for r in rows:
        key = (series_of(r), r["n"])
        groups.setdefault(key, []).append(r["seconds_per_step"])
    return {k: statistics.median(v) for k, v in groups.items()}


def summaries(rows):
    """{(Series, n): (mean, standard deviation)} of s/step over the repeats of each
    setting. The standard deviation is the sample one (n - 1), 0 for a single repeat.
    The plots draw these: the mean, with the standard deviation as error bars."""
    groups = {}
    for r in rows:
        key = (series_of(r), r["n"])
        groups.setdefault(key, []).append(r["seconds_per_step"])
    return {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0)
            for k, v in groups.items()}


def speedup_errors(stats):
    """{(Series without threads, n): {threads: standard deviation of the speedup}} for the
    curves speedup_curves draws. S = T1 / Tp, so its relative error is the two times'
    relative errors added in quadrature (independent runs)."""
    times = {}
    for (key, n), (mean, sd) in stats.items():
        if key.backend in CPU_THREADED:
            times.setdefault((key._replace(threads=0), n), {})[key.threads] = (mean, sd)
    out = {}
    for k, v in times.items():
        if 1 not in v or len(v) < 2:
            continue
        t1, s1 = v[1]
        out[k] = {t: (t1 / tp) * math.sqrt((s1 / t1) ** 2 + (sp / tp) ** 2)
                  for t, (tp, sp) in v.items()}
    return out


def series_differences(keys):
    """Which fields differ between the series, so names only mention those. Only OpenMP
    runs have a schedule, so serial's and the GPU's empty one doesn't count, and only CPU
    runs are pinned, so the GPU's 'none' doesn't either. 'barnes_hut' says a Barnes-Hut
    series is present, so the OpenMP ones are named all-pairs to tell the two apart."""
    cpu = [k for k in keys if k.backend != "hip"]
    return {"label": len({k.label for k in keys}) > 1,
            "workload": len({k.workload for k in keys}) > 1,
            "schedule": len({k.schedule for k in keys if k.backend in CPU_THREADED}) > 1,
            "pinning": len({k.pinning for k in cpu}) > 1,
            "steps": len({k.steps for k in keys}) > 1,
            "contact": len({k.contact for k in keys if k.backend in CPU_THREADED}) > 1,
            "barnes_hut": any(k.backend == "bh" for k in keys)}


def series_name(key, varies, show_threads=True):
    """Short legend text for a Series, naming only the parts that differ between series."""
    if key.backend == "serial":
        name = "serial"
    elif key.backend in CPU_THREADED:
        if key.backend == "bh":
            name = "Barnes-Hut"
        else:
            name = "all-pairs OpenMP" if varies.get("barnes_hut") else "OpenMP"
        if show_threads:
            name += f" {key.threads} thread{'s' if key.threads != 1 else ''}"
        if varies["schedule"]:
            name += f" {key.schedule}"
    else:
        name = f"GPU {key.precision}"
    if varies.get("contact") and key.backend in CPU_THREADED:
        name += ", serial contact" if key.contact == "serial" else ", parallel contact"
    if varies["pinning"] and key.backend != "hip":
        name += ", unpinned" if key.pinning == "none" else ", pinned"
    if varies["steps"]:
        name += f", {key.steps} steps"
    if varies["workload"]:
        name += f", {key.workload}"
    if varies["label"]:
        name += f" ({key.label})"
    return name


def n_label(n):
    """Tick label for a particle count: 500, 1k, 1.5k, 16k, 1M."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:g}M"
    if n >= 1000:
        return f"{n / 1000:g}k"
    return str(n)


def speedup_curves(med):
    """{(Series without threads, n): {threads: speedup}} for the threaded backends (omp
    and bh, each its own curve): each N's time on 1 thread divided by its time on t
    threads. Only curves that have a 1-thread run and at least one other thread count."""
    times = {}
    for (key, n), t in med.items():
        if key.backend in CPU_THREADED:
            times.setdefault((key._replace(threads=0), n), {})[key.threads] = t
    return {k: {t: v[1] / v[t] for t in sorted(v)} for k, v in times.items()
            if 1 in v and len(v) >= 2}


def amdahl_fit(speedups):
    """The serial fraction f that best fits {threads: speedup} to Amdahl's law,
    S(p) = 1 / (f + (1 - f) / p). Rearranged, 1/S - 1/p = f * (1 - 1/p): a line through
    the origin in x = 1 - 1/p, so least squares gives f = sum(x*y) / sum(x*x) with
    y = 1/S - 1/p. Clamped to [0, 1]. None without a run on 2+ threads."""
    xs = [1.0 - 1.0 / p for p in speedups if p > 1]
    ys = [1.0 / speedups[p] - 1.0 / p for p in speedups if p > 1]
    if not xs:
        return None
    f = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    return min(max(f, 0.0), 1.0)


def amdahl_speedup(f, p):
    return 1.0 / (f + (1.0 - f) / p)


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def plot_time_vs_n(stats, out, title, keep_threads):
    import matplotlib.pyplot as plt

    series = {}
    for (key, n), t in stats.items():
        if key.backend in CPU_THREADED and keep_threads and key.threads not in keep_threads:
            continue
        series.setdefault(key, {})[n] = t
    series = {k: v for k, v in series.items() if len(v) >= 2}
    if not series:
        return "needs 2+ values of N for at least one backend"
    if len(series) > len(SERIES_COLORS):
        return (f"{len(series)} lines is too many to tell apart; keep at most "
                f"{len(SERIES_COLORS)} (e.g. --threads 1,6 or --backends)")
    keys = sorted(series, key=lambda k: (k.backend != "serial", k.backend == "hip", k.threads,
                                         k.precision, k.schedule, k.pinning, k.steps,
                                         k.workload, k.label))
    varies = series_differences(keys)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    style(ax)
    all_n = sorted({n for v in series.values() for n in v})
    for color, key in zip(SERIES_COLORS, keys):
        ns = sorted(series[key])
        means = [series[key][n][0] for n in ns]
        sds = [series[key][n][1] for n in ns]
        ax.errorbar(ns, means, yerr=sds, color=color, linewidth=2, marker="o", markersize=6,
                    capsize=4, elinewidth=1.5, label=series_name(key, varies))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(all_n)
    ax.set_xticklabels([n_label(n) for n in all_n])
    ax.minorticks_off()
    ax.set_xlabel("particles N", color=TEXT)
    ax.set_ylabel("seconds per step (mean ± standard deviation)", color=TEXT)
    ax.set_title(title or "Time per step", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return None


def plot_speedup(stats, out, title):
    import matplotlib.pyplot as plt

    curves = speedup_curves({k: mean for k, (mean, _) in stats.items()})
    errors = speedup_errors(stats)
    if not curves:
        return "needs OpenMP runs at threads=1 and at least one other thread count"
    if len(curves) > len(SERIES_COLORS):
        return (f"{len(curves)} lines is too many to tell apart; keep at most "
                f"{len(SERIES_COLORS)} (e.g. --n 8000,64000 or --backends)")
    keys = sorted(curves, key=lambda k: (k[0].backend, k[1], k[0].schedule, k[0].pinning,
                                         k[0].steps, k[0].workload, k[0].label))
    varies = series_differences([k[0] for k in keys])
    one_backend = len({k[0].backend for k in keys}) == 1
    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=100)
    for ax in (ax_s, ax_e):
        style(ax)
    t_max = max(t for v in curves.values() for t in v)
    # Many points, so the line is right on the log-scale thread axis (two points would be
    # joined straight on screen, which isn't y = x there).
    ideal = [t_max ** (k / 100.0) for k in range(101)]
    ax_s.plot(ideal, ideal, color=TEXT_SECONDARY, linewidth=1, linestyle="--", label="ideal")
    ax_e.axhline(100.0, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    for color, key in zip(SERIES_COLORS, keys):
        series, n = key
        ts = sorted(curves[key])
        speedup = [curves[key][t] for t in ts]
        name = series_name(series, varies, show_threads=False)
        if one_backend:  # e.g. "OpenMP dynamic" -> " dynamic"; the axis names the backend
            rest = name[len("OpenMP" if series.backend == "omp" else "Barnes-Hut"):]
        else:
            rest = ", " + name
        f = amdahl_fit(curves[key])
        speedup_sd = [errors[key][t] for t in ts]
        ax_s.errorbar(ts, speedup, yerr=speedup_sd, color=color, linewidth=2, marker="o",
                      markersize=6, capsize=4, elinewidth=1.5,
                      label=f"N = {n:,}{rest} (Amdahl fit: {100.0 * f:.1f}% serial)")
        # The fit as a thin dashed line in the same color, smooth on the log axis.
        ps = [ts[-1] ** (k / 100.0) for k in range(101)]
        ax_s.plot(ps, [amdahl_speedup(f, p) for p in ps], color=color, linewidth=1,
                  linestyle=":")
        ax_e.errorbar(ts, [100.0 * s / t for s, t in zip(speedup, ts)],
                      yerr=[100.0 * d / t for d, t in zip(speedup_sd, ts)], color=color,
                      linewidth=2, marker="o", markersize=6, capsize=4, elinewidth=1.5)
    all_t = sorted({t for v in curves.values() for t in v})
    for ax in (ax_s, ax_e):
        ax.set_xscale("log", base=2)  # 1, 2, 4, 8 ... spread evenly; 1 and 2 don't touch
        ax.set_xticks(all_t)
        ax.set_xticklabels([str(t) for t in all_t])
        ax.minorticks_off()
        ax.set_xlabel("OpenMP threads", color=TEXT)
    ax_s.set_ylabel("speedup vs 1 thread (mean ± standard deviation)", color=TEXT)
    ax_e.set_ylabel("efficiency (%)", color=TEXT)
    ax_e.set_ylim(bottom=0)
    ax_s.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle(title or "OpenMP speedup", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return None


def breakdown(rows):
    """{(Series, n): (gravity, contact, rest)} median seconds per step over the repeats
    of each setting, from the rows that have the time split. rest is the total minus the
    two forces (the integrator, mostly), never below 0. (plot_breakdown draws
    breakdown_means, the same split from means, with the total's spread.)"""
    groups = {}
    for r in rows:
        if r["gravity_seconds_per_step"] is None or r["contact_seconds_per_step"] is None:
            continue
        groups.setdefault((series_of(r), r["n"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        total = statistics.median(r["seconds_per_step"] for r in rs)
        gravity = statistics.median(r["gravity_seconds_per_step"] for r in rs)
        contact = statistics.median(r["contact_seconds_per_step"] for r in rs)
        out[key] = (gravity, contact, max(total - gravity - contact, 0.0))
    return out


def breakdown_means(rows):
    """{(Series, n): (gravity, contact, rest, total standard deviation)}: breakdown() with
    means over the repeats instead of medians, plus the standard deviation of the total
    step time for the error bar."""
    groups = {}
    for r in rows:
        if r["gravity_seconds_per_step"] is None or r["contact_seconds_per_step"] is None:
            continue
        groups.setdefault((series_of(r), r["n"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        totals = [r["seconds_per_step"] for r in rs]
        total = statistics.mean(totals)
        gravity = statistics.mean(r["gravity_seconds_per_step"] for r in rs)
        contact = statistics.mean(r["contact_seconds_per_step"] for r in rs)
        sd = statistics.stdev(totals) if len(totals) > 1 else 0.0
        out[key] = (gravity, contact, max(total - gravity - contact, 0.0), sd)
    return out


BREAKDOWN_MAX_BARS = 8
REST_COLOR = "#a3a29d"  # neutral: the rest of the step isn't a force


def plot_breakdown(parts, out, title):
    import matplotlib.pyplot as plt

    if not parts:
        return "needs rows with the gravity/contact time split (planet_sim from #34 on)"
    if len(parts) > BREAKDOWN_MAX_BARS:
        return (f"{len(parts)} bars is too many; keep at most {BREAKDOWN_MAX_BARS} "
                "(e.g. --n, --backends or --threads)")
    keys = sorted(parts, key=lambda k: (k[1], k[0].backend != "serial", k[0].backend == "hip",
                                        k[0].backend, k[0].threads, k[0].contact != "serial",
                                        k[0].precision, k[0].schedule, k[0].workload,
                                        k[0].label))
    varies = series_differences([k[0] for k in keys])
    many_n = len({k[1] for k in keys}) > 1
    labels = []
    for series, n in keys:
        name = series_name(series, varies)
        labels.append(f"{name}, N = {n:,}" if many_n else name)
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.55 * len(keys)), dpi=100)
    style(ax)
    ax.grid(False, axis="y")
    ys = list(range(len(keys)))[::-1]  # first key on top
    lefts = [0.0] * len(keys)
    names = ("gravity", "contact", "rest of the step")
    colors = (SERIES_COLORS[0], SERIES_COLORS[1], REST_COLOR)
    for part, (name, color) in enumerate(zip(names, colors)):
        widths = [1e3 * parts[k][part] for k in keys]
        ax.barh(ys, widths, left=lefts, height=0.6, color=color, edgecolor="white",
                linewidth=2, label=name)
        lefts = [a + b for a, b in zip(lefts, widths)]
    sds = [1e3 * parts[k][3] if len(parts[k]) > 3 else 0.0 for k in keys]
    ax.errorbar(lefts, ys, xerr=sds, fmt="none", ecolor=TEXT, capsize=4, elinewidth=1.5)
    for y, total, sd in zip(ys, lefts, sds):  # the total at the end of each bar
        ax.text(total + sd, y, f"  {total:.3g} ms", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=TEXT)
    ax.set_xlim(0, 1.18 * max(a + b for a, b in zip(lefts, sds)))
    ax.set_xlabel("milliseconds per step (mean ± standard deviation of the total)", color=TEXT)
    ax.set_title(title or "Where the step time goes", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return None


def keep_threads(rows, threads):
    """rows without the omp/bh runs at thread counts not in threads (None keeps all)."""
    return [r for r in rows if not threads or r["backend"] not in CPU_THREADED
            or r["threads"] in threads]


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    if not os.path.isdir(args.out):
        raise BenchError(f"output folder '{args.out}' doesn't exist")
    rows = load_results(args.results)
    if args.backends:
        rows = [r for r in rows if r["backend"] in args.backends]
    if args.n:
        rows = [r for r in rows if r["n"] in args.n]
    if not rows:
        raise BenchError("no rows left after --backends/--n")
    for warning in mixed_labels(rows):
        print(f"bench.py: warning: {warning}", file=sys.stderr)
    stats = summaries(rows)
    wrote = 0
    for name, why in (
            ("time_vs_n.png", plot_time_vs_n(stats, os.path.join(args.out, "time_vs_n.png"),
                                             args.title, args.threads)),
            ("speedup.png", plot_speedup(stats, os.path.join(args.out, "speedup.png"),
                                         args.title)),
            ("breakdown.png", plot_breakdown(breakdown_means(keep_threads(rows, args.threads)),
                                             os.path.join(args.out, "breakdown.png"),
                                             args.title))):
        if why is None:
            print(f"wrote {os.path.join(args.out, name)}")
            wrote += 1
        else:
            print(f"skipped {name}: {why}")
    if wrote == 0:
        raise BenchError("nothing to plot from these results")
    return 0


# ---- command line ----

def main(argv):
    parser = argparse.ArgumentParser(description="Benchmark planet_sim and plot the results.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a sweep and write a CSV")
    r.add_argument("-o", "--out", required=True, help="results CSV, e.g. bench/results/x.csv")
    r.add_argument("--planet-sim", help="planet_sim to run (default build/release/planet_sim); "
                                        "may include a launcher, e.g. 'python3 fake.py'")
    r.add_argument("--n", type=int_list, help="cloud sizes, e.g. 1000,2000,4000")
    r.add_argument("--config", help="time a config file's run instead of the cloud")
    r.add_argument("--backends", type=word_list(("serial", "omp", "bh", "hip")),
                   default=["serial", "omp"])
    r.add_argument("--threads", type=int_list, default=[1], help="OpenMP thread counts")
    r.add_argument("--schedules", type=schedule_list, default=["default"],
                   help="OMP_SCHEDULE values for omp and bh runs (default: leave it unset)")
    r.add_argument("--gpu-precision", type=word_list(("float", "double")), default=["float"])
    r.add_argument("--steps", type=int, default=20, help="steps timed per run (default 20)")
    r.add_argument("--repeats", type=int, default=3, help="interleaved rounds (default 3)")
    r.add_argument("--label", default="", help="machine name to record, e.g. 'Pearce PC'")
    r.add_argument("--no-pin", action="store_true", help="don't pin threads to cores")
    r.add_argument("--serial-contact", action="store_true",
                   help="contact on one thread on omp and bh (the setup before #27)")
    r.add_argument("--append", action="store_true", help="add rows to an existing CSV")
    r.add_argument("--resume", action="store_true",
                   help="like --append, but skip runs already in the CSV (finish a stopped sweep)")
    r.add_argument("--timeout", type=float, default=3600.0, help="seconds per run (default 3600)")
    p = sub.add_parser("plot", help="plot one or more results CSVs")
    p.add_argument("results", nargs="+", help="results CSVs from 'run'")
    p.add_argument("-o", "--out", required=True, help="folder for the PNGs")
    p.add_argument("--title", help="plot title")
    p.add_argument("--threads", type=int_list,
                   help="OpenMP thread counts to keep in time_vs_n and breakdown")
    p.add_argument("--backends", type=word_list(("serial", "omp", "bh", "hip")),
                   help="backends to keep in both plots")
    p.add_argument("--n", type=int_list, help="particle counts to keep in both plots")
    args = parser.parse_args(argv)
    if args.cmd == "run" and (args.steps < 1 or args.repeats < 1 or not args.timeout > 0):
        parser.error("--steps and --repeats need values >= 1 and --timeout > 0")
    try:
        return run(args) if args.cmd == "run" else plot(args)
    except (BenchError, OSError) as err:
        print(f"bench.py: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
