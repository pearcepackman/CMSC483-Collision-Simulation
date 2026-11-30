"""Tests for scaling_runs.py. Run with: python -m unittest discover scripts"""

import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import scaling_runs  # noqa: E402


def run(argv):
    """scaling_runs.main(argv) with output captured: (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = scaling_runs.main(argv)
        except SystemExit as e:  # argparse errors
            code = e.code
    return code, out.getvalue(), err.getvalue()


class ScalingRunsTest(unittest.TestCase):
    def setUp(self):
        self.saved_main = bench.main
        self.saved_run = bench.run

    def tearDown(self):
        bench.main = self.saved_main
        bench.run = self.saved_run

    def parsed_sweeps(self, *extra):
        """What bench.py's own parser makes of each sweep scaling_runs.py runs, so a
        malformed command fails here instead of after an hour of sweeping."""
        seen = []
        bench.run = lambda args: seen.append(args) or 0
        code, _, err = run(["box", "--label", "Test box", "--threads", "1,2,8"] + list(extra))
        self.assertEqual(code, 0, err)
        return seen

    def test_every_sweep_is_a_valid_bench_command(self):
        time_vs_n, strong, breakdown, breakdown_serial = self.parsed_sweeps()
        self.assertEqual(time_vs_n.out, scaling_runs.results_path("time_vs_n", "box"))
        self.assertEqual(time_vs_n.backends, ["serial", "omp", "bh"])
        self.assertEqual(time_vs_n.threads, [8])  # the most threads
        self.assertEqual((time_vs_n.n[0], time_vs_n.n[-1]), (1000, 100000))
        self.assertEqual(strong.out, scaling_runs.results_path("strong", "box"))
        self.assertEqual(strong.backends, ["omp"])
        self.assertEqual(strong.threads, [1, 2, 8])
        self.assertEqual(strong.n, [16000, 64000])
        self.assertEqual(breakdown.config, "configs/head_on.cfg")
        self.assertEqual(breakdown.backends, ["serial", "omp", "bh"])
        self.assertFalse(breakdown.serial_contact)
        self.assertFalse(breakdown.append)
        # The before-#27 runs go into the same CSV.
        self.assertEqual(breakdown_serial.out, breakdown.out)
        self.assertTrue(breakdown_serial.serial_contact)
        self.assertTrue(breakdown_serial.append)
        self.assertEqual(breakdown_serial.backends, ["omp", "bh"])
        for sweep in (time_vs_n, strong, breakdown, breakdown_serial):
            self.assertEqual(sweep.label, "Test box")
            self.assertEqual(sweep.repeats, 3)

    def test_hip_adds_the_gpu(self):
        time_vs_n, strong, breakdown, breakdown_serial = self.parsed_sweeps("--hip")
        self.assertEqual(time_vs_n.backends, ["serial", "omp", "bh", "hip"])
        self.assertEqual(time_vs_n.gpu_precision, ["float", "double"])
        self.assertEqual(breakdown.backends, ["serial", "omp", "bh", "hip"])
        self.assertEqual(breakdown.gpu_precision, ["float"])
        self.assertEqual(breakdown_serial.backends, ["omp", "bh"])  # contact is in the kernel
        self.assertEqual(strong.backends, ["omp"])

    def test_main_threads(self):
        time_vs_n, strong, breakdown, breakdown_serial = self.parsed_sweeps(
            "--main-threads", "2")
        self.assertEqual(strong.threads, [1, 2, 8])
        for sweep in (time_vs_n, breakdown, breakdown_serial):
            self.assertEqual(sweep.threads, [2])
        code, _, err = run(["box", "--label", "x", "--threads", "1,4", "--main-threads",
                            "0", "--dry-run"])
        self.assertEqual(code, 2)

    def test_printed_commands_can_be_pasted(self):
        code, out, err = run(["box", "--label", "Kyle laptop (WSL)", "--threads", "1,4",
                              "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertIn("--label 'Kyle laptop (WSL)'", out)

    def test_planet_sim_is_passed_on(self):
        sweeps = self.parsed_sweeps("--planet-sim", "build/x/planet_sim")
        self.assertEqual({s.planet_sim for s in sweeps}, {"build/x/planet_sim"})

    def test_dry_run_only_prints(self):
        bench.main = lambda argv: self.fail("ran a sweep in --dry-run")
        code, out, err = run(["box", "--label", "x", "--threads", "1,4", "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertEqual(sum(l.startswith("bench.py run ") for l in out.splitlines()), 4)
        self.assertIn("plot " + scaling_runs.results_path("breakdown", "box"), out)

    def test_needs_one_thread(self):
        code, _, err = run(["box", "--label", "x", "--threads", "2,4", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("--threads needs 1", err)

    def test_a_failed_sweep_stops(self):
        calls = []
        bench.main = lambda argv: calls.append(argv) or (1 if len(calls) == 2 else 0)
        code, _, err = run(["box", "--label", "x", "--threads", "1,4"])
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)  # the third and fourth never ran
        self.assertIn("--resume", err)


if __name__ == "__main__":
    unittest.main()
