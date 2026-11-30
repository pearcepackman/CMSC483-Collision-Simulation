"""Tests for impact_setup.py. Run with: python -m unittest discover scripts"""

import contextlib
import io
import math
import os
import shlex
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impact_setup  # noqa: E402

# Pearce's Theia-style planets (#33 issue comment): target M 2, R 1; impactor M 0.2.
THEIA = dict(m0=2.0, r0=1.0, m1=0.2, r1=0.464159)
CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


class ImpactSetupTest(unittest.TestCase):
    def test_center_of_mass_at_rest_at_the_origin(self):
        s = impact_setup.setup(speed=1.0, angle_deg=45, distance=4, **THEIA)
        for i in range(3):
            self.assertAlmostEqual(2.0 * s["center0"][i] + 0.2 * s["center1"][i], 0.0, places=12)
            self.assertAlmostEqual(2.0 * s["velocity0"][i] + 0.2 * s["velocity1"][i], 0.0,
                                   places=12)
        rel = [s["center1"][i] - s["center0"][i] for i in range(3)]
        self.assertAlmostEqual(math.hypot(*rel), 4.0, places=12)

    def test_start_has_the_contact_energy_and_angular_momentum(self):
        s = impact_setup.setup(speed=0.9, angle_deg=45, distance=5, **THEIA)
        rel = [s["center1"][i] - s["center0"][i] for i in range(2)]
        vel = [s["velocity1"][i] - s["velocity0"][i] for i in range(2)]
        mu, contact = 2.2, 1.464159
        energy = 0.5 * (vel[0] ** 2 + vel[1] ** 2) - mu / math.hypot(*rel)
        h = abs(rel[0] * vel[1] - rel[1] * vel[0])
        v_esc = math.sqrt(2 * mu / contact)
        v_c = 0.9 * v_esc
        self.assertAlmostEqual(s["v_esc"], v_esc, places=12)
        self.assertAlmostEqual(energy, 0.5 * v_c ** 2 - mu / contact, places=12)
        self.assertAlmostEqual(h, contact * v_c * math.sin(math.radians(45)), places=12)
        self.assertGreater(vel[0], 0.0)  # moving toward the target
        self.assertLess(rel[0], 0.0)

    def test_orbit_arrives_with_the_asked_speed_and_angle(self):
        # Integrate the two-body orbit forward: contact must happen with the speed and
        # angle asked for, for bound (0.9x) and unbound (1.2x) orbits and several angles.
        for speed, angle in ((0.9, 45), (1.0, 45), (1.2, 60), (1.0, 0), (1.1, 75)):
            with self.subTest(speed=speed, angle=angle):
                s = impact_setup.setup(speed=speed, angle_deg=angle, distance=4, **THEIA)
                t, v, a = impact_setup.time_to_contact(s, dt=2e-4)
                self.assertGreater(t, 0.0)
                self.assertAlmostEqual(v, s["v_contact"], delta=1e-4 * v)
                self.assertAlmostEqual(a, angle, delta=0.05)

    def test_impossible_setups(self):
        cases = {"overlap": dict(speed=1.0, angle_deg=45, distance=1.4),
                 "bound too far": dict(speed=0.5, angle_deg=45, distance=100),
                 "angle 90": dict(speed=1.0, angle_deg=90, distance=4),
                 "negative angle": dict(speed=1.0, angle_deg=-5, distance=4),
                 "zero speed": dict(speed=0.0, angle_deg=45, distance=4),
                 # Bound and steep: energy allows 7.7 apart, but the orbit's farthest point
                 # is 6.4, so only the offset check catches a start 7 apart.
                 "farther than the orbit goes": dict(speed=0.9, angle_deg=75, distance=7)}
        for name, kw in cases.items():
            with self.subTest(name), self.assertRaises(impact_setup.SetupError):
                impact_setup.setup(**kw, **THEIA)
        with self.assertRaises(impact_setup.SetupError):
            impact_setup.setup(m0=0, r0=1, m1=1, r1=1, speed=1, angle_deg=0, distance=4)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = impact_setup.main(argv)
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_shipped_configs_match_their_from_line(self):
        # Each impact config's start lines must be what its "# From:" command prints, so
        # a hand edit can't leave the numbers and the comments (speed, angle, contact
        # time) disagreeing.
        for name in ("theia.cfg", "grazing.cfg"):
            with self.subTest(name):
                with open(os.path.join(CONFIGS, name)) as f:
                    lines = [l.strip() for l in f]
                froms = [l for l in lines if l.startswith("# From: scripts/impact_setup.py ")]
                self.assertEqual(len(froms), 1)
                argv = shlex.split(froms[0][len("# From: scripts/impact_setup.py "):])
                code, out, err = self.run_main(argv)
                self.assertEqual(code, 0, err)
                printed = out.splitlines()
                for line in printed:  # comments and start lines, all copied into the config
                    self.assertIn(line, lines)
                keys = ("planet0.center", "planet0.velocity", "planet1.center", "planet1.velocity")
                in_config = [l for l in lines if l.split(" = ")[0] in keys]
                self.assertEqual(in_config, [l for l in printed if not l.startswith("#")])

    def test_main_rejects_a_failed_orbit_check(self):
        real = impact_setup.time_to_contact
        try:
            impact_setup.time_to_contact = lambda s, **kw: (2.0, s["v_contact"] * 1.01, 45.0)
            code, _, err = self.run_main(["--m0", "2", "--r0", "1", "--m1", "0.2", "--r1",
                                          "0.464159", "--speed", "1", "--angle", "45",
                                          "--distance", "4"])
        finally:
            impact_setup.time_to_contact = real
        self.assertEqual(code, 1)
        self.assertIn("orbit check", err)

    def test_main_prints_config_lines(self):
        code, out, err = self.run_main(["--m0", "2", "--r0", "1", "--m1", "0.2", "--r1",
                                        "0.464159", "--speed", "1", "--angle", "45",
                                        "--distance", "4"])
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith("# Mutual escape speed"))
        self.assertIn("--speed 1 --angle 45 --distance 4", out)
        keys = [l.split(" = ")[0] for l in lines if not l.startswith("#")]
        self.assertEqual(keys, ["planet0.center", "planet0.velocity", "planet1.center",
                                "planet1.velocity"])
        self.assertNotIn("-0.000000", out)
        code, _, err = self.run_main(["--m0", "2", "--r0", "1", "--m1", "0.2", "--r1", "0.46",
                                      "--speed", "1", "--angle", "45", "--distance", "1"])
        self.assertEqual(code, 1)
        self.assertIn("overlapping", err)
        code, _, _ = self.run_main(["--m0", "2"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
