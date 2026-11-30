"""Tests for plot_contact_schedules.py. Run with: python -m unittest discover scripts"""

import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_contact_schedules as pcs  # noqa: E402

HEADER = ",".join(pcs.COLUMNS) + "\n"


def row(schedule, chunk, n, version, threads, seconds):
    return f'"Fake CPU",8,close,{schedule},{chunk},{n},{version},{threads},5,{seconds},{seconds},{seconds}\n'


class PlotContactSchedulesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text, name="r.csv"):
        path = os.path.join(self.dir, name)
        with open(path, "w", newline="") as f:
            f.write(text)
        return path

    def sample(self):
        # Two schedule runs whose one-thread baselines differ (1.0 and 3.0 at N = 100):
        # the pooled baseline is their median, 2.0, for both.
        text = HEADER
        for schedule, chunk, base in (("static", 0, 1.0), ("dynamic", 64, 3.0)):
            for n in (100, 200):
                text += row(schedule, chunk, n, "grid", 1, base * n / 100)
                text += row(schedule, chunk, n, "build", 1, 0.001)
                for t in (1, 2, 4):
                    text += row(schedule, chunk, n, "grid_omp", t, 2.0 * n / 100 / t)
                    text += row(schedule, chunk, n, "build_omp", t, 0.001)
        return self.write(text)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = pcs.main(argv)
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_load_names_schedules_with_their_chunk(self):
        times = pcs.load(self.sample())
        self.assertEqual(times[("static", "grid", 1, 100)], 1.0)
        self.assertEqual(times[("dynamic,64", "grid_omp", 4, 200)], 1.0)
        self.assertEqual(pcs.schedules(times), ["static", "dynamic,64"])

    def test_pooled_baseline_and_speedups(self):
        times = pcs.load(self.sample())
        self.assertEqual(pcs.pooled_baseline(times, 100), 2.0)
        s = pcs.speedups(times, 100)
        # both schedules measured against the same 2.0, not their own 1.0 or 3.0
        self.assertEqual(s["static"], {1: 1.0, 2: 2.0, 4: 4.0})
        self.assertEqual(s["dynamic,64"], {1: 1.0, 2: 2.0, 4: 4.0})
        with self.assertRaises(pcs.PlotError):
            pcs.speedups(times, 300)

    def test_main_writes_png(self):
        png = os.path.join(self.dir, "f.png")
        code, out, err = self.run_main([self.sample(), "-o", png, "--n", "100,200"])
        self.assertEqual(code, 0, err)
        with open(png, "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
        self.assertIn("N = 100, static: 1t 1.00x, 2t 2.00x, 4t 4.00x", out)

    def test_errors(self):
        png = os.path.join(self.dir, "f.png")
        bad = self.write("a,b\n1,2\n", "bad.csv")
        code, _, err = self.run_main([bad, "-o", png])
        self.assertEqual(code, 1)
        self.assertIn("not a bench_contact", err)
        code, _, err = self.run_main([self.sample(), "-o", png, "--n", "999"])
        self.assertEqual(code, 1)
        self.assertIn("N = 999", err)
        code, _, err = self.run_main([self.sample(), "-o", os.path.join(self.dir, "no", "f.png")])
        self.assertEqual(code, 1)
        code, _, _ = self.run_main([self.sample(), "-o", png, "--n", "x"])
        self.assertEqual(code, 2)
        broken = self.write(HEADER + row("static", 0, "many", "grid", 1, 1.0), "broken.csv")
        code, _, err = self.run_main([broken, "-o", png])
        self.assertEqual(code, 1)
        self.assertIn("isn't a number", err)


if __name__ == "__main__":
    unittest.main()
