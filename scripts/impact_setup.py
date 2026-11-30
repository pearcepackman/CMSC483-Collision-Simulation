"""Starting positions and velocities for a two-planet impact (#33), as config lines.

    python scripts/impact_setup.py --m0 2 --r0 1 --m1 0.2 --r1 0.464159 \\
        --speed 1.0 --angle 45 --distance 4

Describes the impact the way giant-impact papers do, at the moment the two surfaces
touch: the relative speed as a multiple of the mutual escape speed sqrt(2 G M / (R0 + R1))
(M = M0 + M1), and the impact angle between the relative velocity and the line between
the centers (0 = head-on, 45 = the most likely angle, near 90 = grazing). It then runs
the two-body orbit backwards to where the centers are --distance apart, using the
orbit's energy and angular momentum, which gravity keeps constant:

    energy   E = v^2 / 2 - G M / r          (per unit reduced mass)
    angular momentum   h = r v sin(angle)

At the start the impactor (planet1) moves along +x, offset in y by h / v_start, so it
has the same h and E and arrives at contact with the asked speed and angle. Planet0 is
the target. The center of mass is at the origin and at rest. Planets are treated as
point masses until they touch, which is what the simulation does too (their gravity
outside the surface is a point mass's, up to softening). G = 1, as in planet_sim.

Prints the planet0/planet1 center and velocity lines for a config, plus comment lines
with the numbers behind them and the time until contact (from integrating the two-body
orbit; exit 1 if that check doesn't arrive with the asked speed and angle). Exit codes:
0 ok, 1 an impossible setup (e.g. --distance inside contact), 2 bad command line.
"""

import argparse
import math
import sys


class SetupError(Exception):
    """The impact can't be set up as asked; the message says why."""


def setup(m0, r0, m1, r1, speed, angle_deg, distance):
    """Dict with the start state (center0, velocity0, center1, velocity1, each (x, y, z))
    and the numbers behind it: v_esc, v_contact, v_start, offset (h / v_start), energy,
    h, contact (R0 + R1)."""
    if not (m0 > 0 and m1 > 0 and r0 > 0 and r1 > 0):
        raise SetupError("masses and radii must be > 0")
    if not speed > 0:
        raise SetupError("--speed must be > 0")
    if not 0 <= angle_deg < 90:
        raise SetupError("--angle must be at least 0 and below 90 degrees")
    mu = m0 + m1  # G = 1
    contact = r0 + r1
    if not distance > contact:
        raise SetupError(f"--distance {distance:g} must be more than R0 + R1 = {contact:g}, "
                         "or the planets start overlapping")
    v_esc = math.sqrt(2.0 * mu / contact)
    v_contact = speed * v_esc
    h = contact * v_contact * math.sin(math.radians(angle_deg))
    energy = 0.5 * v_contact ** 2 - mu / contact
    kinetic_start = energy + mu / distance
    if not kinetic_start > 0:
        raise SetupError(f"at {speed:g}x escape speed the pair can't be {distance:g} apart "
                         "(the orbit's farthest point is closer); use a smaller --distance")
    v_start = math.sqrt(2.0 * kinetic_start)
    offset = h / v_start
    if offset >= distance:
        raise SetupError("the orbit never reaches --distance with this angle; use a smaller "
                         "--distance")
    # Impactor relative to target: behind on the x axis, offset in y, moving along +x.
    rel = (-math.sqrt(distance ** 2 - offset ** 2), offset, 0.0)
    vel = (v_start, 0.0, 0.0)
    f0, f1 = m1 / mu, m0 / mu  # center of mass at the origin, at rest
    return {"center0": tuple(-f0 * c for c in rel), "velocity0": tuple(-f0 * v for v in vel),
            "center1": tuple(f1 * c for c in rel), "velocity1": tuple(f1 * v for v in vel),
            "v_esc": v_esc, "v_contact": v_contact, "v_start": v_start, "offset": offset,
            "energy": energy, "h": h, "contact": contact, "mu": mu}


def time_to_contact(s, dt=1e-4, t_max=1000.0):
    """Integrates the relative two-body orbit from the start (RK4) until the centers are
    R0 + R1 apart. Returns (time, speed, angle in degrees) at that moment, interpolated
    to the crossing. Raises SetupError if they don't meet within t_max."""
    mu = s["mu"]
    x = [s["center1"][i] - s["center0"][i] for i in range(2)]
    v = [s["velocity1"][i] - s["velocity0"][i] for i in range(2)]

    def acc(p):
        r3 = math.hypot(p[0], p[1]) ** 3
        return [-mu * p[0] / r3, -mu * p[1] / r3]

    t = 0.0
    while t < t_max:
        r_before = math.hypot(*x)
        state = (x, v)
        k1x, k1v = v, acc(x)
        x2 = [x[i] + 0.5 * dt * k1x[i] for i in range(2)]
        v2 = [v[i] + 0.5 * dt * k1v[i] for i in range(2)]
        k2x, k2v = v2, acc(x2)
        x3 = [x[i] + 0.5 * dt * k2x[i] for i in range(2)]
        v3 = [v[i] + 0.5 * dt * k2v[i] for i in range(2)]
        k3x, k3v = v3, acc(x3)
        x4 = [x[i] + dt * k3x[i] for i in range(2)]
        v4 = [v[i] + dt * k3v[i] for i in range(2)]
        k4x, k4v = v4, acc(x4)
        x = [x[i] + dt / 6 * (k1x[i] + 2 * k2x[i] + 2 * k3x[i] + k4x[i]) for i in range(2)]
        v = [v[i] + dt / 6 * (k1v[i] + 2 * k2v[i] + 2 * k3v[i] + k4v[i]) for i in range(2)]
        t += dt
        r_after = math.hypot(*x)
        if r_after <= s["contact"]:
            frac = (r_before - s["contact"]) / (r_before - r_after)
            px = [state[0][i] + frac * (x[i] - state[0][i]) for i in range(2)]
            pv = [state[1][i] + frac * (v[i] - state[1][i]) for i in range(2)]
            speed = math.hypot(*pv)
            radial = -(px[0] * pv[0] + px[1] * pv[1]) / (math.hypot(*px) * speed)
            return t - dt + frac * dt, speed, math.degrees(math.acos(max(-1.0, min(1.0, radial))))
    raise SetupError(f"the planets don't touch within t = {t_max:g}")


def config_lines(s):
    def vec(v):
        return f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}".replace("-0.000000", "0.000000")

    return [f"planet0.center = {vec(s['center0'])}", f"planet0.velocity = {vec(s['velocity0'])}",
            f"planet1.center = {vec(s['center1'])}", f"planet1.velocity = {vec(s['velocity1'])}"]


def main(argv):
    parser = argparse.ArgumentParser(description="Config lines for a two-planet impact.")
    parser.add_argument("--m0", type=float, required=True, help="target mass")
    parser.add_argument("--r0", type=float, required=True, help="target radius")
    parser.add_argument("--m1", type=float, required=True, help="impactor mass")
    parser.add_argument("--r1", type=float, required=True, help="impactor radius")
    parser.add_argument("--speed", type=float, required=True,
                        help="relative speed at contact, in mutual escape speeds")
    parser.add_argument("--angle", type=float, required=True,
                        help="impact angle at contact in degrees (0 = head-on)")
    parser.add_argument("--distance", type=float, required=True,
                        help="distance between the centers at the start")
    args = parser.parse_args(argv)
    try:
        s = setup(args.m0, args.r0, args.m1, args.r1, args.speed, args.angle, args.distance)
        t, v_check, angle_check = time_to_contact(s)
    except SetupError as err:
        print(f"impact_setup.py: {err}", file=sys.stderr)
        return 1

    # The forward integration must land where the start was built to land.
    if abs(v_check - s["v_contact"]) > 1e-3 * s["v_contact"] or abs(angle_check - args.angle) > 0.1:
        print(f"impact_setup.py: the orbit check arrived at speed {v_check:.4f} and {angle_check:.2f} "
              f"degrees instead of {s['v_contact']:.4f} and {args.angle:g}", file=sys.stderr)
        return 1
    print(f"# Mutual escape speed sqrt(2 (M0 + M1) / (R0 + R1)) = {s['v_esc']:.4f}; "
          f"{args.speed:g}x is {s['v_contact']:.4f} at contact, at {args.angle:g} degrees.")
    print(f"# Start {args.distance:g} apart at relative speed {s['v_start']:.4f}, offset "
          f"{s['offset']:.4f}; contact after t = {t:.3f} (two-body orbit; checked: "
          f"{v_check:.4f} at {angle_check:.2f} degrees).")
    print(f"# From: scripts/impact_setup.py --m0 {args.m0:g} --r0 {args.r0:g} --m1 {args.m1:g} "
          f"--r1 {args.r1:g} --speed {args.speed:g} --angle {args.angle:g} "
          f"--distance {args.distance:g}")
    for line in config_lines(s):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
