"""Tests for bench.py. Run with: python -m unittest discover scripts

The runs use a fake planet_sim (a small Python script written into a temp folder) that
prints a bench line like the real one, so these tests need no build. CI's render job
also runs a tiny sweep with the real planet_sim.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

FAKE = r'''
import json, os, sys, time
a = sys.argv[1:]
def opt(name, default=None):
    return a[a.index(name) + 1] if name in a else default
backend = opt("--backend")
n = int(opt("--n", "0")) if "--n" in a else 777  # a config's N
steps = int(opt("--steps"))
prec = opt("--gpu-precision", "float") if backend == "hip" else "double"
threads = {"serial": 1, "omp": int(os.environ.get("OMP_NUM_THREADS", "4")),
           "bh": int(os.environ.get("OMP_NUM_THREADS", "4")), "hip": 0}[backend]
log = os.environ.get("FAKE_LOG")
if log:
    with open(log, "a") as f:
        env = {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "GOMP_", "KMP_"))}
        f.write(json.dumps({"argv": a, "env": env}) + "\n")
mode = os.environ.get("FAKE_MODE", "")
if os.environ.get("FAKE_FAIL_N") and str(n) != os.environ["FAKE_FAIL_N"]:
    mode = ""
if mode == "fail":
    sys.stderr.write("planet_sim: boom\n"); sys.exit(1)
if mode == "usage":  # the reason first, then a long usage text, like planet_sim
    sys.stderr.write("planet_sim: this build has no hip backend\n" + "usage: lots\n" * 200)
    sys.exit(1)
if mode == "nan":
    sys.stderr.write("planet_sim: particle 3 became NaN/Inf after step 2\n"); sys.exit(2)
if mode == "sleep":
    time.sleep(5)
if backend == "hip":
    sys.stderr.write("planet_sim: hip device: Fake GPU 9000 (gfx1200)\n")
seconds = 1e-9 * n * n / max(threads, 1)
if mode == "zero":
    seconds = 0.0
if mode == "wrong_n":
    n += 1
if mode == "wrong_threads":
    threads += 1
if mode == "wrong_precision":
    prec = "half"
if mode == "wrong_backend":
    backend = "serial" if backend != "serial" else "omp"
line = (f"bench backend={backend} n={n} threads={threads} steps={steps} "
        f"seconds_per_step={seconds:.6g} precision={prec}")
# The time split (#34): contact only in a config (the cloud has none), slower on one thread.
contact = 0.0 if "--config" not in a else (0.5 if "--serial-contact" in a else 0.2)
if mode != "oldline":
    line += (f" gravity_seconds_per_step={0.4 * seconds:.6g}"
             f" contact_seconds_per_step={contact * seconds:.6g}")
if mode == "noline":
    line = "ran something"
if mode == "garbled":
    line = "bench backend=omp n=lots"
print(line)
if mode == "twolines":
    print(line)
'''

CPUINFO_2_SOCKETS_HT = """processor\t: 0
model name\t: Fake Xeon 9000
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: Fake Xeon 9000
physical id\t: 0
core id\t\t: 0

processor\t: 2
model name\t: Fake Xeon 9000
physical id\t: 0
core id\t\t: 1

processor\t: 3
model name\t: Fake Xeon 9000
physical id\t: 1
core id\t\t: 0

processor\t: 4
model name\t: Fake Xeon 9000
physical id\t: 1
core id\t\t: 0
"""

CPUINFO_ARM = """processor\t: 0
BogoMIPS\t: 48.00
CPU implementer\t: 0x41

processor\t: 1
BogoMIPS\t: 48.00
"""


def series(backend="omp", threads=4, label="box", workload="cloud", precision="double",
           schedule="static", pinning="close/cores", steps=20, contact="default"):
    return bench.Series(label, workload, backend, precision, schedule, threads, pinning, steps,
                        contact)


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.fake = os.path.join(self.dir, "fake_planet_sim.py")
        with open(self.fake, "w") as f:
            f.write(FAKE)
        self.log = os.path.join(self.dir, "calls.jsonl")
        self.saved_env = dict(os.environ)
        os.environ["FAKE_LOG"] = self.log
        for key in list(os.environ):
            if key.startswith(("FAKE_MODE", "FAKE_FAIL_N") + bench.OMP_PREFIXES):
                del os.environ[key]

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved_env)
        self.tmp.cleanup()

    def bench(self, argv):
        """bench.main(argv) with output captured. Returns (exit code, stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = bench.main(argv)
            except SystemExit as e:  # argparse errors
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def run_bench(self, extra, out="r.csv"):
        path = os.path.join(self.dir, out)
        argv = ["run", "-o", path, "--planet-sim", f"{sys.executable} {self.fake}"] + extra
        return (*self.bench(argv), path)

    def rows(self, path):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [json.loads(line) for line in f]

    # ---- settings and parsing ----

    def test_settings_cover_every_combination_once(self):
        ns = argparse.Namespace(n=[1000, 2000], config=None, backends=["serial", "omp", "hip"],
                                threads=[1, 2], schedules=["static", "dynamic"],
                                gpu_precision=["float", "double"])
        s = bench.settings(ns)
        # per N: serial once, omp 2 threads x 2 schedules, hip 2 precisions
        self.assertEqual(len(s), 2 * (1 + 4 + 2))
        self.assertEqual(len(set(s)), len(s))
        self.assertIn(("serial", 1000, 1, "", "double"), s)
        self.assertIn(("omp", 2000, 2, "dynamic", "double"), s)
        self.assertIn(("hip", 1000, 0, "", "float"), s)

    def test_barnes_hut_runs_like_openmp(self):
        # bh (#35) takes threads and schedules like omp, and gets the same environment.
        ns = argparse.Namespace(n=[1000], config=None, backends=["omp", "bh"], threads=[1, 4],
                                schedules=["static", "dynamic"], gpu_precision=["float"])
        s = bench.settings(ns)
        self.assertEqual(len(s), 2 * 2 * 2)
        self.assertIn(("bh", 1000, 4, "dynamic", "double"), s)
        code, _, err, path = self.run_bench(["--n", "500", "--backends", "bh", "--threads", "3",
                                             "--schedules", "guided", "--repeats", "1"])
        self.assertEqual(code, 0, err)
        self.assertEqual(self.calls()[0]["env"], {"OMP_NUM_THREADS": "3", "OMP_SCHEDULE": "guided",
                                                  "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})
        row = self.rows(path)[0]
        self.assertEqual((row["backend"], row["threads"], row["schedule"], row["pinning"]),
                         ("bh", "3", "guided", "close/cores"))
        same = {"label": False, "workload": False, "schedule": False, "pinning": False,
                "steps": False}
        self.assertEqual(bench.series_name(series(backend="bh", threads=4), same),
                         "Barnes-Hut 4 threads")
        # Next to a Barnes-Hut line, OpenMP is named as the all-pairs method.
        both = bench.series_differences([series(backend="bh"), series(backend="omp")])
        self.assertEqual(bench.series_name(series(threads=16), both),
                         "all-pairs OpenMP 16 threads")
        alone = bench.series_differences([series(threads=1), series(threads=16)])
        self.assertEqual(bench.series_name(series(threads=16), alone), "OpenMP 16 threads")
        # Schedules differ between bh series: named.
        self.assertTrue(bench.series_differences([series(backend="bh"),
                                                  series(backend="bh", schedule="dynamic")])
                        ["schedule"])
        # Speedup curves: one per backend.
        med = {(series(threads=1), 1000): 8.0, (series(threads=4), 1000): 2.0,
               (series(backend="bh", threads=1), 1000): 1.0,
               (series(backend="bh", threads=4), 1000): 0.5}
        curves = bench.speedup_curves(med)
        self.assertEqual(curves[(series(threads=0), 1000)], {1: 1.0, 4: 4.0})
        self.assertEqual(curves[(series(backend="bh", threads=0), 1000)], {1: 1.0, 4: 2.0})

    def test_parses_the_bench_line(self):
        got = bench.parse_bench_output(
            "noise\nbench backend=omp n=5000 threads=6 steps=20 seconds_per_step=0.0121 "
            "precision=double\n")
        # A planet_sim older than #34 has no time split: None, not 0.
        self.assertEqual(got, {"backend": "omp", "n": 5000, "threads": 6, "steps": 20,
                               "seconds_per_step": 0.0121, "precision": "double",
                               "gravity_seconds_per_step": None,
                               "contact_seconds_per_step": None})
        got = bench.parse_bench_output(
            "bench backend=bh n=500 threads=4 steps=3 seconds_per_step=0.01 precision=double "
            "gravity_seconds_per_step=0.006 contact_seconds_per_step=0\n")
        self.assertEqual((got["gravity_seconds_per_step"], got["contact_seconds_per_step"]),
                         (0.006, 0.0))
        for bad in ["", "ran 20 steps", "bench backend=omp n=5\n",
                    "bench backend=omp n=5 threads=1 steps=2 seconds_per_step=1 "
                    "precision=double\n" * 2]:
            with self.assertRaises(bench.BenchError, msg=bad):
                bench.parse_bench_output(bad)
        self.assertEqual(bench.gpu_model("x\nplanet_sim: hip device: RX 9060 XT (gfx1200)\n"),
                         "RX 9060 XT (gfx1200)")
        self.assertEqual(bench.gpu_model(""), "")

    def test_failure_reason_keeps_the_first_planet_sim_line(self):
        stderr = "planet_sim: this build has no hip backend\n" + "usage: lots\n" * 200
        why = bench.failure_reason(stderr)
        self.assertIn("this build has no hip backend", why)
        self.assertIn("usage: lots", why)
        self.assertLess(len(why), 200)
        self.assertEqual(bench.failure_reason("planet_sim: boom\n"), "planet_sim: boom")
        self.assertEqual(bench.failure_reason(""), "(nothing on stderr)")

    def test_command_line_errors_exit_2(self):
        for extra in (["--n", "0"], ["--n", "10,10"], ["--n", "abc"],
                      ["--n", "10", "--steps", "0"],
                      ["--n", "10", "--schedules", "fast"],
                      ["--n", "10", "--schedules", "dynamic:x"],
                      ["--n", "10", "--schedules", "default:4"],
                      ["--n", "10", "--backends", "cuda"], ["--n", "10", "--backends", "BH"],
                      ["--n", "10", "--repeats", "0"],
                      ["--n", "10", "--timeout", "0"]):
            code, _, _, _ = self.run_bench(extra)
            self.assertEqual(code, 2, extra)

    # ---- hardware and version ----

    def test_parse_cpuinfo(self):
        model, cores = bench.parse_cpuinfo(CPUINFO_2_SOCKETS_HT)
        self.assertEqual(model, "Fake Xeon 9000")
        self.assertEqual(cores, 3)  # (0,0), (0,1), (1,0): hyperthreads don't count twice
        self.assertEqual(bench.parse_cpuinfo(CPUINFO_ARM), ("", 0))
        self.assertEqual(bench.parse_cpuinfo(""), ("", 0))
        model, physical, logical = bench.cpu_info()  # this machine: always filled in
        self.assertTrue(model)
        self.assertGreaterEqual(physical, 1)
        self.assertGreaterEqual(logical, physical)

    def git(self, repo, *args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                       env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                                GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t"))

    def test_git_commit_is_dirty_only_for_code(self):
        repo = os.path.join(self.dir, "repo")
        os.makedirs(os.path.join(repo, "src"))
        os.makedirs(os.path.join(repo, "docs"))
        # Like a Windows checkout: CRLF files in the folder, committed by git with
        # core.autocrlf=true (LF inside git). Plain git on Linux/WSL calls them modified.
        for path in ("src/a.cpp", "docs/notes.md", "CMakeLists.txt"):
            with open(os.path.join(repo, path), "w", newline="") as f:
                f.write("x\r\n")
        self.git(repo, "init", "-q")
        self.git(repo, "-c", "core.autocrlf=true", "add", ".")
        self.git(repo, "-c", "core.autocrlf=true", "commit", "-q", "-m", "first")
        plain = subprocess.run(["git", "-c", "core.autocrlf=false", "status", "--porcelain",
                                "--untracked-files=no"], cwd=repo, capture_output=True, text=True)
        self.assertIn("src/a.cpp", plain.stdout)  # the case this guards against
        clean = bench.git_commit(repo)
        self.assertRegex(clean, r"^[0-9a-f]{4,}$")
        with open(os.path.join(repo, "docs/notes.md"), "w") as f:
            f.write("edited\n")
        self.assertEqual(bench.git_commit(repo), clean)  # docs don't change what's timed
        with open(os.path.join(repo, "src/a.cpp"), "w", newline="") as f:
            f.write("edited\r\n")
        self.assertEqual(bench.git_commit(repo), clean + "-dirty")
        self.assertEqual(bench.git_commit(self.dir), "unknown")  # not a checkout

    def test_planet_sim_command_and_description(self):
        # The default path is one word, even if the repo path has a space in it.
        self.assertEqual(bench.planet_sim_command(None), [bench.DEFAULT_PLANET_SIM])
        self.assertEqual(bench.planet_sim_command("python3 'my dir/fake.py'"),
                         ["python3", "my dir/fake.py"])
        spaced = os.path.join(self.dir, "my build")
        os.makedirs(spaced)
        binary = os.path.join(spaced, "planet_sim")
        with open(binary, "w") as f:
            f.write("")
        desc = bench.describe_binary([binary])
        self.assertTrue(desc.startswith(binary + " (built 20"), desc)
        self.assertTrue(bench.describe_binary([sys.executable, self.fake])
                        .startswith(self.fake + " (built "))
        self.assertEqual(bench.describe_binary(["no_such", "thing"]), "no_such thing")

    # ---- run ----

    def test_sweep_writes_one_row_per_run_interleaved(self):
        code, out, err, path = self.run_bench(
            ["--n", "1000,2000", "--backends", "serial,omp,hip", "--threads", "1,4",
             "--schedules", "static,dynamic:64", "--gpu-precision", "float,double",
             "--steps", "7", "--repeats", "2", "--label", "test box"])
        self.assertEqual(code, 0, err)
        rows = self.rows(path)
        with open(path, newline="") as f:
            self.assertEqual(next(csv.reader(f)), bench.COLUMNS)
        per_round = 2 * (1 + 2 * 2 + 2)
        self.assertEqual(len(rows), 2 * per_round)
        # interleaved: every setting once in round 1, then all of round 2
        self.assertEqual([r["repeat"] for r in rows], ["1"] * per_round + ["2"] * per_round)
        for r in rows:
            self.assertEqual(r["label"], "test box")
            self.assertEqual(r["workload"], "cloud")
            self.assertEqual(r["steps"], "7")
            self.assertTrue(r["planet_sim"].startswith(self.fake + " (built "), r["planet_sim"])
            self.assertGreater(float(r["seconds_per_step"]), 0.0)
            self.assertAlmostEqual(float(r["gravity_seconds_per_step"]),
                                   0.4 * float(r["seconds_per_step"]), places=12)
            self.assertEqual(r["contact_seconds_per_step"], "0")  # the cloud: no contact
            self.assertEqual(r["contact"], "default")
            self.assertGreaterEqual(int(r["logical_cpus"]), 1)
            if r["backend"] == "hip":
                self.assertEqual(r["gpu_model"], "Fake GPU 9000 (gfx1200)")
                self.assertEqual(r["threads"], "0")
                self.assertEqual(r["schedule"], "")
                self.assertEqual(r["pinning"], "none")  # GPU runs aren't pinned
            else:
                self.assertEqual(r["gpu_model"], "")
                self.assertEqual(r["precision"], "double")
                self.assertEqual(r["pinning"], "close/cores")
        omp = [r for r in rows if r["backend"] == "omp"]
        self.assertEqual({r["schedule"] for r in omp}, {"static", "dynamic:64"})
        self.assertEqual({r["threads"] for r in omp}, {"1", "4"})
        self.assertIn("wrote 28 rows", out)

    def test_runs_get_the_right_environment(self):
        # Nothing from the caller's shell may change a run behind the CSV's back.
        os.environ.update({"OMP_NUM_THREADS": "99", "OMP_SCHEDULE": "guided",
                           "OMP_THREAD_LIMIT": "2", "OMP_PROC_BIND": "spread",
                           "OMP_DYNAMIC": "true", "GOMP_CPU_AFFINITY": "0-3",
                           "KMP_AFFINITY": "compact"})
        code, _, err, _ = self.run_bench(["--n", "500", "--backends", "serial,omp,hip",
                                          "--threads", "3", "--schedules", "dynamic:16",
                                          "--repeats", "1"])
        self.assertEqual(code, 0, err)
        calls = {c["argv"][c["argv"].index("--backend") + 1]: c for c in self.calls()}
        self.assertEqual(calls["serial"]["env"], {"OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "close",
                                                  "OMP_PLACES": "cores"})
        self.assertEqual(calls["omp"]["env"], {"OMP_NUM_THREADS": "3", "OMP_SCHEDULE": "dynamic,16",
                                               "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})
        self.assertEqual(calls["hip"]["env"], {})
        self.assertIn("--gpu-precision", calls["hip"]["argv"])
        for c in calls.values():
            argv = c["argv"]
            self.assertEqual(argv[argv.index("--scenario") + 1], "cloud")
            self.assertEqual(argv[argv.index("--n") + 1], "500")
            self.assertIn("--bench", argv)

    def test_no_pin(self):
        code, _, err, path = self.run_bench(["--n", "500", "--backends", "omp", "--threads", "2",
                                             "--repeats", "1", "--no-pin"])
        self.assertEqual(code, 0, err)
        # No --schedules: OMP_SCHEDULE stays unset, so the loop uses its own default.
        self.assertEqual(self.calls()[0]["env"], {"OMP_NUM_THREADS": "2"})
        self.assertEqual(self.rows(path)[0]["schedule"], "default")
        self.assertEqual(self.rows(path)[0]["pinning"], "none")

    def test_config_workload(self):
        cfg = os.path.join(self.dir, "head_on.cfg")
        with open(cfg, "w") as f:
            f.write("dt = 0.002\n")
        code, _, err, path = self.run_bench(["--config", cfg, "--backends", "serial,omp",
                                             "--threads", "2", "--steps", "5", "--repeats", "1"])
        self.assertEqual(code, 0, err)
        rows = self.rows(path)
        self.assertEqual([r["n"] for r in rows], ["777", "777"])  # N from planet_sim
        self.assertEqual({r["workload"] for r in rows}, {"config:head_on.cfg"})
        argv = self.calls()[0]["argv"]
        self.assertEqual(argv[argv.index("--config") + 1], cfg)
        self.assertNotIn("--scenario", argv)
        self.assertEqual(argv[argv.index("--steps") + 1], "5")

        code, _, err, _ = self.run_bench(["--config", cfg, "--n", "100"], out="x.csv")
        self.assertEqual(code, 1)
        self.assertIn("--n is for the cloud", err)
        code, _, err, _ = self.run_bench(["--config", cfg + ".missing"], out="y.csv")
        self.assertEqual(code, 1)
        self.assertIn("doesn't exist", err)
        code, _, err, _ = self.run_bench([], out="z.csv")
        self.assertEqual(code, 1)
        self.assertIn("give --n", err)

    def test_failed_runs_stop_the_sweep(self):
        cases = {"fail": "exited with 1", "nan": "became NaN/Inf", "noline": "one 'bench",
                 "twolines": "got 2", "garbled": "can't read", "wrong_n": "n=501, asked for 500",
                 "zero": "seconds_per_step=0", "wrong_threads": "threads=3, asked for 2",
                 "wrong_precision": "precision=half, asked for double",
                 "wrong_backend": "backend serial, asked for omp",
                 "usage": "this build has no hip backend"}
        for mode, message in cases.items():
            os.environ["FAKE_MODE"] = mode
            code, _, err, _ = self.run_bench(["--n", "500", "--backends", "omp", "--threads", "2",
                                              "--repeats", "1"], out=f"{mode}.csv")
            self.assertEqual(code, 1, mode)
            self.assertIn(message, err, mode)

    def test_timeout(self):
        os.environ["FAKE_MODE"] = "sleep"
        code, _, err, _ = self.run_bench(["--n", "500", "--backends", "serial", "--repeats", "1",
                                          "--timeout", "0.5"])
        self.assertEqual(code, 1)
        self.assertIn("took over 0.5 s", err)

    def test_rows_before_a_failure_are_kept_and_resume_finishes(self):
        os.environ["FAKE_MODE"] = "fail"
        os.environ["FAKE_FAIL_N"] = "2000"  # only N = 2000 fails
        sweep = ["--n", "1000,2000", "--backends", "serial,omp", "--threads", "2", "--repeats", "2"]
        code, out, err, path = self.run_bench(sweep)
        self.assertEqual(code, 1)
        self.assertIn("boom", err)
        self.assertEqual([(r["n"], r["backend"]) for r in self.rows(path)],
                         [("1000", "serial"), ("1000", "omp")])
        # Fixed: --resume runs only what's missing, and the result is the full sweep.
        del os.environ["FAKE_MODE"]
        os.remove(self.log)
        code, out, err, _ = self.run_bench(sweep + ["--resume"])
        self.assertEqual(code, 0, err)
        self.assertIn("2 runs are already in", out)
        self.assertEqual(len(self.calls()), 6)
        got = sorted((r["n"], r["backend"], r["repeat"]) for r in self.rows(path))
        want = sorted((n, b, rep) for n in ("1000", "2000") for b in ("serial", "omp")
                      for rep in ("1", "2"))
        self.assertEqual(got, want)  # each run exactly once
        # Resuming a finished sweep runs nothing.
        os.remove(self.log)
        code, out, err, _ = self.run_bench(sweep + ["--resume"])
        self.assertEqual(code, 0, err)
        self.assertEqual(self.calls(), [])

    def test_missing_planet_sim(self):
        path = os.path.join(self.dir, "r.csv")
        code, _, err = self.bench(["run", "-o", path, "--planet-sim",
                                   os.path.join(self.dir, "no_such_binary"), "--n", "10"])
        self.assertEqual(code, 1)
        self.assertIn("can't run", err)

    def test_output_rules(self):
        code, _, err, path = self.run_bench(
            ["--n", "500", "--backends", "serial", "--repeats", "1"])
        self.assertEqual(code, 0, err)
        code, _, err, _ = self.run_bench(["--n", "500", "--backends", "serial", "--repeats", "1"])
        self.assertEqual(code, 1)
        self.assertIn("--append", err)  # never overwrites results by accident
        code, _, err, _ = self.run_bench(["--n", "600", "--backends", "serial", "--repeats", "1",
                                          "--append"])
        self.assertEqual(code, 0, err)
        self.assertEqual([r["n"] for r in self.rows(path)], ["500", "600"])

        other = os.path.join(self.dir, "other.csv")
        with open(other, "w") as f:
            f.write("a,b\n1,2\n")
        code, _, err, _ = self.run_bench(["--n", "500", "--backends", "serial", "--append"],
                                         out="other.csv")
        self.assertEqual(code, 1)
        self.assertIn("other columns", err)
        code, _, err, _ = self.run_bench(["--n", "500"], out=os.path.join("no", "dir.csv"))
        self.assertEqual(code, 1)
        self.assertIn("doesn't exist", err)

    # ---- plot ----

    def write_results(self, name, rows):
        path = os.path.join(self.dir, name)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(bench.COLUMNS)
            for r in rows:
                full = {c: "" for c in bench.COLUMNS}
                full.update({"label": "box", "workload": "cloud", "precision": "double",
                             "repeat": "1", "steps": "20", "pinning": "close/cores",
                             "git_commit": "abc123", "cpu_model": "Fake CPU"})
                full.update(r)
                w.writerow([full[c] for c in bench.COLUMNS])
        return path

    def sweep_rows(self):
        rows = []
        for n in (1000, 2000, 4000):
            for rep in (1, 2, 3):
                noise = 1.0 + 0.1 * (rep - 2)  # medians must pick the middle repeat
                rows.append({"backend": "serial", "n": n, "threads": 1, "repeat": rep,
                             "seconds_per_step": 1e-9 * n * n * noise})
                for t in (1, 2, 4):
                    rows.append({"backend": "omp", "n": n, "threads": t, "repeat": rep,
                                 "schedule": "static",
                                 "seconds_per_step": 1e-9 * n * n / (0.9 * t + 0.1) * noise})
        return rows

    def test_medians(self):
        med = bench.medians(bench.load_results([self.write_results("m.csv", self.sweep_rows())]))
        key = (series(backend="serial", threads=1, schedule=""), 2000)
        self.assertAlmostEqual(med[key], 1e-9 * 2000 * 2000)

    def test_summaries_mean_and_standard_deviation(self):
        # The plots draw the mean with the sample standard deviation (the rubric asks for
        # the mean and the square root of the variance over several runs per size).
        rows = [{"backend": "omp", "n": 1000, "threads": 2, "schedule": "static",
                 "repeat": rep, "seconds_per_step": t} for rep, t in ((1, 1.0), (2, 2.0), (3, 6.0))]
        rows.append({"backend": "serial", "n": 1000, "threads": 1, "seconds_per_step": 4.0})
        stats = bench.summaries(bench.load_results([self.write_results("s.csv", rows)]))
        mean, sd = stats[(series(threads=2), 1000)]
        self.assertAlmostEqual(mean, 3.0)  # not the median, 2.0
        self.assertAlmostEqual(sd, math.sqrt(7.0))  # sum of squares 14 over n - 1 = 2
        self.assertEqual(stats[(series(backend="serial", threads=1, schedule=""), 1000)],
                         (4.0, 0.0))  # one repeat: no spread

    def test_speedup_errors_add_in_quadrature(self):
        stats = {(series(threads=1), 1000): (8.0, 0.8), (series(threads=4), 1000): (2.0, 0.1),
                 (series(threads=4), 2000): (1.0, 0.1)}  # no 1-thread run at 2000: no curve
        errors = bench.speedup_errors(stats)
        self.assertEqual(list(errors), [(series(threads=0), 1000)])
        curve = errors[(series(threads=0), 1000)]
        # S = 8 / 2 = 4, relative errors 10% and 5%: 4 * sqrt(0.01 + 0.0025).
        self.assertAlmostEqual(curve[4], 4.0 * math.sqrt(0.01 + 0.0025))
        self.assertAlmostEqual(curve[1], math.sqrt(0.02))  # T1 / T1, both errors count

    def test_breakdown_means(self):
        rows = [{"backend": "omp", "n": 4000, "threads": 8, "schedule": "", "repeat": rep + 1,
                 "seconds_per_step": total, "gravity_seconds_per_step": g,
                 "contact_seconds_per_step": c}
                for rep, (total, g, c) in enumerate([(1.0, 0.5, 0.3), (2.0, 0.6, 0.2),
                                                     (3.0, 0.9, 0.9)])]
        got = bench.breakdown_means(bench.load_results([self.write_results("bm.csv", rows)]))
        g, c, rest, sd = got[(series(threads=8, schedule=""), 4000)]
        self.assertAlmostEqual(g, 2.0 / 3.0)
        self.assertAlmostEqual(c, 1.4 / 3.0)
        self.assertAlmostEqual(rest, 2.0 - 2.0 / 3.0 - 1.4 / 3.0)
        self.assertAlmostEqual(sd, 1.0)  # totals 1, 2, 3

    def test_medians_keep_pinning_and_steps_apart(self):
        rows = [{"backend": "omp", "n": 1000, "threads": 2, "schedule": "static",
                 "seconds_per_step": 1.0},
                {"backend": "omp", "n": 1000, "threads": 2, "schedule": "static",
                 "seconds_per_step": 9.0, "pinning": "none"},
                {"backend": "omp", "n": 1000, "threads": 2, "schedule": "static",
                 "seconds_per_step": 5.0, "steps": "200"}]
        med = bench.medians(bench.load_results([self.write_results("p.csv", rows)]))
        self.assertEqual(len(med), 3)
        self.assertEqual(med[(series(threads=2), 1000)], 1.0)
        self.assertEqual(med[(series(threads=2, pinning="none"), 1000)], 9.0)
        self.assertEqual(med[(series(threads=2, steps=200), 1000)], 5.0)

    def test_speedup_curves(self):
        med = {(series(threads=1), 1000): 8.0, (series(threads=2), 1000): 4.0,
               (series(threads=4), 1000): 2.5,
               (series(threads=2), 2000): 3.0,  # no 1-thread run: no curve
               (series(backend="serial", threads=1, schedule=""), 1000): 7.0}  # not OpenMP
        curves = bench.speedup_curves(med)
        self.assertEqual(list(curves), [(series(threads=0), 1000)])
        self.assertEqual(curves[(series(threads=0), 1000)], {1: 1.0, 2: 2.0, 4: 3.2})

    def test_n_label(self):
        self.assertEqual([bench.n_label(n) for n in (500, 1000, 1500, 16000, 100000, 1000000,
                                                     2500000)],
                         ["500", "1k", "1.5k", "16k", "100k", "1M", "2.5M"])

    def test_series_differences(self):
        serial = series(backend="serial", threads=1, schedule="")
        omp4 = series()
        gpu = series(backend="hip", threads=0, schedule="", precision="float", pinning="none")
        v = bench.series_differences([serial, omp4, gpu])
        self.assertFalse(v["schedule"])  # one OpenMP schedule; serial's "" doesn't count
        self.assertFalse(v["pinning"])  # the GPU's "none" doesn't count either
        self.assertFalse(v["label"])
        self.assertTrue(bench.series_differences([serial, omp4, series(schedule="dynamic")])
                        ["schedule"])
        self.assertTrue(bench.series_differences([omp4, series(label="Pearce PC")])["label"])
        self.assertTrue(bench.series_differences([omp4, series(pinning="none")])["pinning"])
        self.assertTrue(bench.series_differences([omp4, series(steps=200)])["steps"])

    def test_series_names_only_name_what_differs(self):
        same = {"label": False, "workload": False, "schedule": False, "pinning": False,
                "steps": False}
        self.assertEqual(bench.series_name(series(backend="serial", threads=1, schedule=""),
                                           same), "serial")
        self.assertEqual(bench.series_name(series(threads=4), same), "OpenMP 4 threads")
        self.assertEqual(bench.series_name(series(threads=1), same), "OpenMP 1 thread")
        self.assertEqual(bench.series_name(series(backend="hip", threads=0, precision="float"),
                                           same), "GPU float")
        differ = {k: True for k in same}
        self.assertEqual(
            bench.series_name(series(label="Pearce PC", workload="config:head_on.cfg",
                                     schedule="dynamic", threads=6, pinning="none", steps=200),
                              differ),
            "OpenMP 6 threads dynamic, unpinned, 200 steps, config:head_on.cfg (Pearce PC)")

    def test_plot_writes_every_figure(self):
        rows = self.sweep_rows()
        for r in rows:
            r["gravity_seconds_per_step"] = 0.6 * r["seconds_per_step"]
            r["contact_seconds_per_step"] = 0.3 * r["seconds_per_step"]
        path = self.write_results("p.csv", [r for r in rows if r["n"] == 1000] +
                                  [r for r in self.sweep_rows() if r["n"] != 1000])
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        code, stdout, err = self.bench(["plot", path, "-o", out, "--title", "test"])
        self.assertEqual(code, 0, err)
        self.assertNotIn("warning", err)
        for name in ("time_vs_n.png", "speedup.png", "breakdown.png"):
            with open(os.path.join(out, name), "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n", name)
            self.assertIn(name, stdout)

    def test_plot_warns_about_mixed_commits_and_cpus(self):
        rows = self.sweep_rows()
        for r in rows[:5]:
            r["git_commit"] = "def456"
        rows[0]["cpu_model"] = "Other CPU"
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        code, _, err = self.bench(["plot", self.write_results("w.csv", rows), "-o", out])
        self.assertEqual(code, 0, err)
        self.assertIn("mixes git_commit values abc123, def456", err)
        self.assertIn("mixes cpu_model values", err)

    def test_plot_skips_what_the_data_cant_show(self):
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        # One N only: no time_vs_n, but speedup works.
        one_n = [r for r in self.sweep_rows() if r["n"] == 1000]
        code, stdout, err = self.bench(["plot", self.write_results("a.csv", one_n), "-o", out])
        self.assertEqual(code, 0, err)
        self.assertIn("skipped time_vs_n.png", stdout)
        self.assertIn("wrote", stdout)
        # Serial only, one N: nothing to plot.
        serial = [r for r in one_n if r["backend"] == "serial"]
        code, stdout, err = self.bench(["plot", self.write_results("b.csv", serial), "-o", out])
        self.assertEqual(code, 1)
        self.assertIn("nothing to plot", err)

    def test_plot_limits_and_filters(self):
        rows = []
        for t in range(1, 9):  # 8 thread counts: 8 lines in time_vs_n
            for n in (1000, 2000):
                rows.append({"backend": "omp", "n": n, "threads": t, "schedule": "static",
                             "seconds_per_step": 1e-3 / t})
        path = self.write_results("many.csv", rows)
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        # Too many lines skips that plot (with the reason); the other one is still made.
        code, stdout, err = self.bench(["plot", path, "-o", out])
        self.assertEqual(code, 0, err)
        self.assertIn("skipped time_vs_n.png: 8 lines is too many", stdout)
        self.assertIn("speedup.png", stdout)
        code, stdout, err = self.bench(["plot", path, "-o", out, "--threads", "1,8"])
        self.assertEqual(code, 0, err)
        self.assertNotIn("skipped time_vs_n", stdout)
        self.assertNotIn("skipped speedup", stdout)
        # Nothing drawable at all is still an error.
        one = self.write_results(
            "one.csv", [r for r in rows if r["n"] == 1000 and r["threads"] == 1])
        code, _, err = self.bench(["plot", one, "-o", out])
        self.assertEqual(code, 1)
        self.assertIn("nothing to plot", err)

    def test_plot_filters(self):
        # --backends and --n keep only those rows; nothing left is an error.
        path = self.write_results("f.csv", self.sweep_rows())
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        code, stdout, err = self.bench(["plot", path, "-o", out, "--backends", "omp",
                                        "--n", "1000"])
        self.assertEqual(code, 0, err)
        self.assertIn("skipped time_vs_n.png", stdout)  # one N left
        self.assertIn("speedup.png", stdout)
        code, _, err = self.bench(["plot", path, "-o", out, "--backends", "bh"])
        self.assertEqual(code, 1)
        self.assertIn("no rows left", err)

    def test_plot_rejects_bad_files(self):
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        bad = os.path.join(self.dir, "bad.csv")
        with open(bad, "w") as f:
            f.write("x,y\n1,2\n")
        code, _, err = self.bench(["plot", bad, "-o", out])
        self.assertEqual(code, 1)
        self.assertIn("not a results file", err)
        good = self.write_results("g.csv", self.sweep_rows())
        code, _, err = self.bench(["plot", good, "-o", os.path.join(self.dir, "missing")])
        self.assertEqual(code, 1)
        self.assertIn("doesn't exist", err)
        broken = self.write_results("broken.csv", [{"backend": "omp", "n": "many", "threads": 1,
                                                    "seconds_per_step": 1}])
        code, _, err = self.bench(["plot", broken, "-o", out])
        self.assertEqual(code, 1)
        self.assertIn("isn't a number", err)


    # ---- the time split and serial contact (#34) ----

    def test_serial_contact_runs(self):
        cfg = os.path.join(self.dir, "head_on.cfg")
        with open(cfg, "w") as f:
            f.write("# fake\n")
        code, _, err, path = self.run_bench(["--config", cfg, "--backends", "serial,omp,bh",
                                             "--threads", "2", "--serial-contact",
                                             "--repeats", "1"])
        self.assertEqual(code, 0, err)
        # Only omp and bh change: serial is one thread anyway.
        flagged = {c["argv"][c["argv"].index("--backend") + 1]: "--serial-contact" in c["argv"]
                   for c in self.calls()}
        self.assertEqual(flagged, {"serial": False, "omp": True, "bh": True})
        got = {r["backend"]: (r["contact"], float(r["contact_seconds_per_step"]))
               for r in self.rows(path)}
        self.assertEqual(got["serial"][0], "default")
        self.assertEqual(got["omp"][0], "serial")
        self.assertGreater(got["omp"][1], 0.0)
        # The parallel-contact runs are new settings for --resume, not repeats of these.
        code, out, err, _ = self.run_bench(["--config", cfg, "--backends", "serial,omp,bh",
                                            "--threads", "2", "--repeats", "1", "--resume"])
        self.assertEqual(code, 0, err)
        self.assertIn("1 runs are already in", out)  # serial; omp and bh run again
        rows = self.rows(path)
        self.assertEqual(sorted((r["backend"], r["contact"]) for r in rows),
                         [("bh", "default"), ("bh", "serial"), ("omp", "default"),
                          ("omp", "serial"), ("serial", "default")])

    def test_old_planet_sim_and_old_results(self):
        # A planet_sim from before #34 prints no split: the columns stay empty.
        os.environ["FAKE_MODE"] = "oldline"
        code, _, err, path = self.run_bench(["--n", "100", "--backends", "omp", "--repeats", "1"])
        self.assertEqual(code, 0, err)
        row = self.rows(path)[0]
        self.assertEqual((row["gravity_seconds_per_step"], row["contact_seconds_per_step"]),
                         ("", ""))
        # Results files written before #34 (fewer columns) still plot.
        old = os.path.join(self.dir, "old.csv")
        with open(old, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(bench.OLD_COLUMNS)
            for t in (1, 2):
                full = {c: "" for c in bench.OLD_COLUMNS}
                full.update({"label": "box", "workload": "cloud", "backend": "omp",
                             "precision": "double", "n": "1000", "threads": str(t),
                             "schedule": "static", "pinning": "close/cores", "steps": "20",
                             "repeat": "1", "seconds_per_step": str(1.0 / t)})
                w.writerow([full[c] for c in bench.OLD_COLUMNS])
        rows = bench.load_results([old])
        self.assertEqual(rows[0]["contact"], "default")
        self.assertIsNone(rows[0]["gravity_seconds_per_step"])
        self.assertEqual(bench.breakdown(rows), {})
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        code, stdout, err = self.bench(["plot", old, "-o", out])
        self.assertEqual(code, 0, err)
        self.assertIn("wrote", stdout)
        self.assertIn("skipped breakdown.png: needs rows with the gravity/contact time split",
                      stdout)
        # But --append can't mix the two layouts in one file.
        code, _, err, _ = self.run_bench(["--n", "100", "--backends", "omp", "--append"],
                                         out="old.csv")
        self.assertEqual(code, 1)
        self.assertIn("other columns", err)

    def test_amdahl_fit(self):
        # Exact Amdahl speedups give back their serial fraction.
        for f in (0.0, 0.05, 0.3, 1.0):
            s = {p: bench.amdahl_speedup(f, p) for p in (1, 2, 4, 8, 16)}
            self.assertAlmostEqual(bench.amdahl_fit(s), f, places=12)
        # Noisy: between the fractions each point alone gives (2 threads at 1.9x: 0.053;
        # 4 threads at 3.2x: 0.083).
        fit = bench.amdahl_fit({1: 1.0, 2: 1.9, 4: 3.2})
        self.assertGreater(fit, 2.0 / 1.9 - 1.0)
        self.assertLess(fit, (4.0 / 3.2 - 1.0) / 3.0)
        # Superlinear speedup can't have a negative serial part; no 2+ threads, no fit.
        self.assertEqual(bench.amdahl_fit({1: 1.0, 2: 2.5}), 0.0)
        self.assertIsNone(bench.amdahl_fit({1: 1.0}))

    def test_breakdown(self):
        rows = []
        for rep, (total, g, c) in enumerate([(1.0, 0.5, 0.3), (2.0, 0.6, 0.2), (3.0, 0.9, 0.9)]):
            rows.append({"backend": "omp", "n": 4000, "threads": 8, "schedule": "",
                         "repeat": rep + 1, "seconds_per_step": total,
                         "gravity_seconds_per_step": g, "contact_seconds_per_step": c})
        rows.append({"backend": "omp", "n": 4000, "threads": 8, "schedule": "", "repeat": 1,
                     "contact": "serial", "seconds_per_step": 5.0,
                     "gravity_seconds_per_step": 0.5, "contact_seconds_per_step": 4.0})
        rows.append({"backend": "serial", "n": 4000, "threads": 1, "schedule": "", "repeat": 1,
                     "seconds_per_step": 1.0, "gravity_seconds_per_step": 0.7,
                     "contact_seconds_per_step": 0.4})  # rounding: parts over the total
        got = bench.breakdown(bench.load_results([self.write_results("b.csv", rows)]))
        # Medians of each part separately; the rest is what the median total leaves.
        for want, have in zip((0.6, 0.3, 2.0 - 0.6 - 0.3),
                              got[(series(threads=8, schedule=""), 4000)]):
            self.assertAlmostEqual(have, want, places=12)
        for want, have in zip((0.5, 4.0, 0.5),
                              got[(series(threads=8, schedule="", contact="serial"), 4000)]):
            self.assertAlmostEqual(have, want, places=12)
        self.assertEqual(got[(series(backend="serial", threads=1, schedule=""), 4000)],
                         (0.7, 0.4, 0.0))
        # Named apart when contact differs between omp series.
        varies = bench.series_differences(list(k[0] for k in got))
        self.assertTrue(varies["contact"])
        self.assertEqual(bench.series_name(series(threads=8, contact="serial"), varies),
                         "OpenMP 8 threads, serial contact")
        self.assertEqual(bench.series_name(series(threads=8), varies),
                         "OpenMP 8 threads, parallel contact")
        out = os.path.join(self.dir, "plots")
        os.mkdir(out)
        path = self.write_results("b.csv", rows)
        code, stdout, err = self.bench(["plot", path, "-o", out])
        self.assertEqual(code, 0, err)
        self.assertIn("breakdown.png", stdout)
        with open(os.path.join(out, "breakdown.png"), "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
        # Too many bars is skipped with the reason; --threads trims it.
        many = [dict(rows[0], threads=t) for t in range(1, 10)]
        path = self.write_results("many.csv", many)
        code, stdout, err = self.bench(["plot", path, "-o", out])
        self.assertIn("skipped breakdown.png: 9 bars is too many", stdout)
        code, stdout, err = self.bench(["plot", path, "-o", out, "--threads", "1,8"])
        self.assertEqual(code, 0, err)
        self.assertIn("wrote " + os.path.join(out, "breakdown.png"), stdout)


if __name__ == "__main__":
    unittest.main()
