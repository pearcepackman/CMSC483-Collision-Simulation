#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "cli.hpp"
#include "diagnostics.hpp"
#include "forces.hpp"
#include "integrator.hpp"
#include "sim.hpp"
#include "timer.hpp"

namespace {

bool parse(std::vector<const char *> args, CliOptions *opts, std::string *error) {
    args.insert(args.begin(), "planet_sim");
    return parse_cli(static_cast<int>(args.size()), args.data(), opts, error);
}

Particles orbit(SimParams *params) {
    Particles p;
    EXPECT_TRUE(build_scenario("orbit", 0, 0, p, *params));
    return p;
}

std::vector<std::string> read_lines(FILE *f) {
    std::rewind(f);
    std::vector<std::string> lines;
    char buf[512];
    while (std::fgets(buf, sizeof buf, f) != nullptr) {
        lines.emplace_back(buf);
    }
    return lines;
}

} // namespace

// ---- Command line ----

TEST(Cli, ParsesEveryFlag) {
    CliOptions o;
    std::string err;
    ASSERT_TRUE(
        parse({"--scenario", "cloud", "--n", "500", "--seed", "7", "--backend", "omp", "--steps",
               "200", "--dt", "0.01", "--out", "frames/run", "--output-every", "20", "--bench"},
              &o, &err))
        << err;
    EXPECT_EQ(o.scenario, "cloud");
    EXPECT_EQ(o.n, 500);
    EXPECT_EQ(o.seed, 7u);
    EXPECT_EQ(o.backend, BACKEND_OMP);
    EXPECT_TRUE(o.has_steps);
    EXPECT_EQ(o.steps, 200);
    EXPECT_TRUE(o.has_dt);
    EXPECT_DOUBLE_EQ(o.dt, 0.01);
    EXPECT_EQ(o.out_dir, "frames/run");
    EXPECT_TRUE(o.has_output_every);
    EXPECT_EQ(o.output_every, 20);
    EXPECT_TRUE(o.bench);
}

TEST(Cli, ConfigWithoutOverridesLeavesThemUnset) {
    CliOptions o;
    std::string err;
    ASSERT_TRUE(parse({"--config", "configs/head_on.cfg"}, &o, &err)) << err;
    EXPECT_EQ(o.config_path, "configs/head_on.cfg");
    EXPECT_FALSE(o.has_steps); // so the config's values win
    EXPECT_FALSE(o.has_dt);
    EXPECT_FALSE(o.has_output_every);
    EXPECT_FALSE(o.bench);
}

TEST(Cli, RejectsBadInput) {
    const std::vector<std::vector<const char *>> bad = {
        {},                                           // neither --config nor --scenario
        {"--config", "a.cfg", "--scenario", "orbit"}, // both
        {"--scenario", "orbit", "--bogus"},           // unknown flag
        {"--scenario"},                               // missing value
        {"--scenario", "orbit", "--steps", "ten"},    // not a number
        {"--scenario", "orbit", "--steps", "-5"},     // negative
        {"--scenario", "orbit", "--dt", "0"},         // dt must be > 0
        {"--scenario", "orbit", "--output-every", "0"},
        {"--scenario", "cloud", "--n", "0"},
        {"--scenario", "cloud", "--n", "20000000"},   // over the 10M cap (~1 GB of particles)
        {"--scenario", "orbit", "--backend", "cuda"}, // unknown backend
        {"--scenario", "orbit", "--dt", "inf"},       // must be finite
        {"--scenario", "orbit", "--dt", "1e999"},     // overflows to infinity
        {"--scenario", "orbit", "--dt", "nan"},
        {"--scenario", "orbit", "--dt", "-1"},
        {"--scenario", "cloud", "--seed", "-1"},
        {"--scenario", "cloud", "--seed", "99999999999999999999"}, // out of range
        {"--scenario", "orbit", "--out", ""},
    };
    for (const auto &args : bad) {
        CliOptions o;
        std::string err;
        EXPECT_FALSE(parse(args, &o, &err)) << "accepted: " << (args.empty() ? "" : args[0]);
        EXPECT_FALSE(err.empty());
    }
}

TEST(Cli, HipBackendOnlyInHipBuilds) {
    CliOptions o;
    std::string err;
#ifdef SIM_HAVE_HIP
    ASSERT_TRUE(parse({"--scenario", "orbit", "--backend", "hip"}, &o, &err)) << err;
    EXPECT_EQ(o.backend, BACKEND_HIP);
#else
    EXPECT_FALSE(parse({"--scenario", "orbit", "--backend", "hip"}, &o, &err));
    EXPECT_NE(err.find("this build has no hip backend"), std::string::npos) << err;
#endif
}

TEST(Cli, GpuPrecisionFlag) {
    CliOptions o;
    std::string err;
    ASSERT_TRUE(parse({"--scenario", "orbit"}, &o, &err)) << err;
    EXPECT_FALSE(o.gpu_double); // float by default
    ASSERT_TRUE(parse({"--scenario", "orbit", "--gpu-precision", "double"}, &o, &err)) << err;
    EXPECT_TRUE(o.gpu_double);
    ASSERT_TRUE(parse({"--scenario", "orbit", "--gpu-precision", "float"}, &o, &err)) << err;
    EXPECT_FALSE(o.gpu_double);
    EXPECT_FALSE(parse({"--scenario", "orbit", "--gpu-precision", "half"}, &o, &err));
    EXPECT_NE(err.find("--gpu-precision needs float or double, got 'half'"), std::string::npos)
        << err;
    EXPECT_FALSE(parse({"--scenario", "orbit", "--gpu-precision"}, &o, &err)); // no value
}

TEST(Cli, UnknownFlagIsReportedAsUnknownEvenAtTheEnd) {
    // A trailing typo must say "unknown flag", not "missing value".
    CliOptions o;
    std::string err;
    EXPECT_FALSE(parse({"--scenario", "orbit", "--bogus"}, &o, &err));
    EXPECT_NE(err.find("unknown flag '--bogus'"), std::string::npos) << err;
    EXPECT_FALSE(parse({"--scenario"}, &o, &err));
    EXPECT_NE(err.find("missing value after --scenario"), std::string::npos) << err;
}

TEST(Cli, LargeSeedsStayDistinct) {
    // Seeds above 32 bits must not wrap (4294967297 would become 1 in 32 bits).
    CliOptions o;
    std::string err;
    ASSERT_TRUE(parse({"--scenario", "cloud", "--seed", "4294967297"}, &o, &err)) << err;
    EXPECT_EQ(o.seed, 4294967297ULL);
}

TEST(Cli, OverridesReplaceConfigValuesOnlyWhenGiven) {
    SimParams params;
    params.dt = 0.5;
    int steps = 100, output_every = 10;
    CliOptions none;
    std::string err;
    ASSERT_TRUE(apply_overrides(none, true, &params, &steps, &output_every, &err)) << err;
    EXPECT_EQ(params.dt, 0.5); // nothing given: config values stay
    EXPECT_EQ(steps, 100);
    EXPECT_EQ(output_every, 10);

    CliOptions all;
    ASSERT_TRUE(parse({"--config", "x.cfg", "--dt", "0.25", "--steps", "7", "--output-every", "3"},
                      &all, &err))
        << err;
    ASSERT_TRUE(apply_overrides(all, true, &params, &steps, &output_every, &err)) << err;
    EXPECT_EQ(params.dt, 0.25);
    EXPECT_EQ(steps, 7);
    EXPECT_EQ(output_every, 3);
}

TEST(Cli, OverridesRejectUnusableSettings) {
    CliOptions none;
    std::string err;
    SimParams params;
    params.dt = 0.1;
    int steps = 0, output_every = 10;
    // A config that sets no steps would "succeed" without simulating anything.
    EXPECT_FALSE(apply_overrides(none, true, &params, &steps, &output_every, &err));
    EXPECT_NE(err.find("steps"), std::string::npos) << err;

    steps = 10;
    params.dt = 0.0; // config without dt
    EXPECT_FALSE(apply_overrides(none, true, &params, &steps, &output_every, &err));
    EXPECT_NE(err.find("dt"), std::string::npos) << err;
}

TEST(Cli, HelpNeedsNothingElse) {
    CliOptions o;
    std::string err;
    ASSERT_TRUE(parse({"--help"}, &o, &err)) << err;
    EXPECT_TRUE(o.help);
}

// ---- NaN / Inf detection ----

TEST(Sim, FindsFirstNonFiniteParticle) {
    Particles p;
    p.resize(5);
    EXPECT_EQ(first_non_finite(p), 5u);
    p.vx[3] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(first_non_finite(p), 3u);
    p.z[1] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(first_non_finite(p), 1u);
}

TEST(Sim, ChecksEveryPositionAndVelocityField) {
    // Each of the six fields on its own must be caught.
    for (int field = 0; field < 6; ++field) {
        Particles p;
        p.resize(4);
        std::vector<double> *fields[6] = {&p.x, &p.y, &p.z, &p.vx, &p.vy, &p.vz};
        (*fields[field])[2] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(first_non_finite(p), 2u) << "field " << field;
    }
}

TEST(Sim, StopsEarlyOnNaN) {
    SimParams params;
    Particles p = orbit(&params);
    p.vy[1] = std::numeric_limits<double>::quiet_NaN();
    RunOptions opts;
    opts.steps = 100;
    RunResult r = run_simulation(p, params, opts, nullptr);
    EXPECT_FALSE(r.finite);
    EXPECT_EQ(r.bad_particle, 1u);
    EXPECT_EQ(r.steps_done, 0); // caught before the first step
}

// A frame that can't be saved stops the run (main then exits 1), so a run whose
// output is missing can't look like a success.
TEST(Sim, StopsWhenAFrameCantBeWritten) {
    SimParams params;
    Particles p = orbit(&params);
    RunOptions opts;
    opts.steps = 100;
    opts.write_frames = true;
    opts.out_dir = "/this/folder/does/not/exist";
    RunResult r = run_simulation(p, params, opts, nullptr);
    EXPECT_FALSE(r.io_ok);
    EXPECT_TRUE(r.finite);
    EXPECT_EQ(r.steps_done, 0); // the step-0 frame failed, so no steps were taken
}

TEST(Sim, StopsAtTheStepThatBlowsUp) {
    // A finite start that overflows during step 1: the check inside the loop must stop
    // the run right there, not carry on or only check every few steps.
    SimParams params;
    Particles p = orbit(&params);
    params.dt = 1e300; // positions overflow to infinity on the first drift
    RunOptions opts;
    opts.steps = 50;
    RunResult r = run_simulation(p, params, opts, nullptr);
    EXPECT_FALSE(r.finite);
    EXPECT_EQ(r.steps_done, 1);
}

// ---- The loop ----

TEST(Sim, MatchesHandWrittenLeapfrogLoop) {
    SimParams params;
    Particles via_sim = orbit(&params);
    Particles by_hand = orbit(&params);
    RunOptions opts;
    opts.steps = 500;
    RunResult r = run_simulation(via_sim, params, opts, nullptr);
    ASSERT_TRUE(r.finite);
    EXPECT_EQ(r.steps_done, 500);

    compute_accelerations(by_hand, params, BACKEND_SERIAL);
    for (int s = 0; s < 500; ++s) {
        leapfrog_step(by_hand, params, BACKEND_SERIAL);
    }
    for (std::size_t i = 0; i < 2; ++i) { // same code path, so identical bits
        EXPECT_EQ(via_sim.x[i], by_hand.x[i]);
        EXPECT_EQ(via_sim.y[i], by_hand.y[i]);
        EXPECT_EQ(via_sim.vx[i], by_hand.vx[i]);
        EXPECT_EQ(via_sim.vy[i], by_hand.vy[i]);
    }
}

// ---- One step at a time (the viewer's loop, #45) ----

TEST(SimStep, MatchesRunSimulation) {
    SimParams params;
    Particles via_run = orbit(&params);
    Particles via_steps = orbit(&params);
    RunOptions opts;
    opts.steps = 300;
    ASSERT_TRUE(run_simulation(via_run, params, opts, nullptr).finite);

    ASSERT_EQ(sim_init(via_steps, params, BACKEND_SERIAL), via_steps.size());
    for (int s = 0; s < 300; ++s) {
        ASSERT_EQ(sim_step(via_steps, params, BACKEND_SERIAL), via_steps.size()) << "step " << s;
    }
    for (std::size_t i = 0; i < 2; ++i) { // same code path, so identical bits
        EXPECT_EQ(via_steps.x[i], via_run.x[i]);
        EXPECT_EQ(via_steps.y[i], via_run.y[i]);
        EXPECT_EQ(via_steps.vx[i], via_run.vx[i]);
        EXPECT_EQ(via_steps.vy[i], via_run.vy[i]);
    }
}

TEST(SimStep, InitRejectsNonFiniteInputWithoutComputing) {
    SimParams params;
    Particles p = orbit(&params);
    p.z[1] = std::numeric_limits<double>::infinity();
    p.ax[0] = 42.0; // must be left alone: nothing is computed from a bad state
    EXPECT_EQ(sim_init(p, params, BACKEND_SERIAL), 1u);
    EXPECT_EQ(p.ax[0], 42.0);
}

TEST(SimStep, InitComputesStartingAccelerations) {
    SimParams params;
    Particles p = orbit(&params);
    ASSERT_EQ(sim_init(p, params, BACKEND_SERIAL), p.size());
    // Orbit: masses 0.5 at x = -0.5 and 0.5, so each pulls the other with 0.5 / 1^2.
    EXPECT_NEAR(p.ax[0], 0.5, 1e-12);
    EXPECT_NEAR(p.ax[1], -0.5, 1e-12);
}

TEST(SimStep, ReportsBlowUp) {
    SimParams params;
    Particles p = orbit(&params);
    ASSERT_EQ(sim_init(p, params, BACKEND_SERIAL), p.size());
    params.dt = 1e300; // positions overflow to infinity on the first drift
    EXPECT_LT(sim_step(p, params, BACKEND_SERIAL), p.size());
}

TEST(SimStep, SwitchingBackendsMidRunMatches) {
    // The viewer's 1/2/3 keys (#48): serial, then OpenMP, then serial again must give
    // the same state as serial throughout, up to rounding. Few steps (gravity is chaotic).
    // OpenMP sums in serial's order, so this can't tell whether sim_step honours its
    // backend argument; the GPU version (tests/gpu/) can, since HIP rounds differently.
    SimParams params;
    Particles reference, switched;
    ASSERT_TRUE(build_scenario("cloud", 200, 5, reference, params));
    ASSERT_TRUE(build_scenario("cloud", 200, 5, switched, params));

    ASSERT_EQ(sim_init(reference, params, BACKEND_SERIAL), reference.size());
    ASSERT_EQ(sim_init(switched, params, BACKEND_SERIAL), switched.size());
    const Backend order[] = {BACKEND_SERIAL, BACKEND_OMP, BACKEND_SERIAL};
    for (Backend b : order) {
        for (int s = 0; s < 5; ++s) {
            ASSERT_EQ(sim_step(reference, params, BACKEND_SERIAL), reference.size());
            ASSERT_EQ(sim_step(switched, params, b), switched.size());
        }
    }
    for (std::size_t i = 0; i < reference.size(); ++i) {
        double r = std::sqrt(reference.x[i] * reference.x[i] + reference.y[i] * reference.y[i] +
                             reference.z[i] * reference.z[i]);
        EXPECT_LE(std::fabs(switched.x[i] - reference.x[i]), 1e-12 * r) << "particle " << i;
        EXPECT_LE(std::fabs(switched.y[i] - reference.y[i]), 1e-12 * r) << "particle " << i;
        EXPECT_LE(std::fabs(switched.z[i] - reference.z[i]), 1e-12 * r) << "particle " << i;
    }
}

TEST(Sim, EnergyLogHasOneRowPerOutputStep) {
    SimParams params;
    Particles p = orbit(&params);
    FILE *log = std::tmpfile();
    ASSERT_NE(log, nullptr);
    write_energy_header(log);
    RunOptions opts;
    opts.steps = 100;
    opts.output_every = 10;
    RunResult r = run_simulation(p, params, opts, log);
    ASSERT_TRUE(r.finite);

    std::vector<std::string> lines = read_lines(log);
    std::fclose(log);
    ASSERT_EQ(lines.size(), 1u + 11u); // header + steps 0, 10, ..., 100
    EXPECT_EQ(lines[0], "step,t,kinetic,potential,contact,heat,total,px,py,pz\n");

    // Total energy (column 6) stays within the orbit test's bound of its start (-0.125).
    for (std::size_t row = 1; row < lines.size(); ++row) {
        int step = 0;
        double t = 0, ke = 0, pe = 0, spring = -1, heat = -1, e = 0, px = 0, py = 0, pz = 0;
        ASSERT_EQ(std::sscanf(lines[row].c_str(), "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &step,
                              &t, &ke, &pe, &spring, &heat, &e, &px, &py, &pz),
                  10)
            << lines[row];
        EXPECT_EQ(step, static_cast<int>(row - 1) * 10);
        EXPECT_LE(std::fabs(t - step * params.dt), 1e-15 * (1.0 + std::fabs(t)));
        EXPECT_EQ(spring, 0.0); // no contact in the orbit: no springs, nothing heats up
        EXPECT_EQ(heat, 0.0);
        EXPECT_EQ(e, ((ke + pe) + spring) + heat); // %.17g round-trips; same order as C++
        EXPECT_LE(std::fabs(e - (-0.125)), 1e-5 * 0.125);
        EXPECT_LE(std::fabs(ke + pe - e), 1e-14);
        // Momentum starts at exactly zero and the mirror-image pair keeps it there.
        EXPECT_LE(std::fabs(px) + std::fabs(py) + std::fabs(pz), 1e-15);
    }
}

TEST(Sim, EnergyLogCountsHeatInTheTotal) {
    // A damped head-on bounce of two unit masses (the contact tests' setup, restitution
    // about 0.5): after it, kinetic + potential has dropped by ~0.88 of the starting
    // kinetic energy, and the heat column must hold that energy so the total stays put.
    SimParams params;
    params.dt = 1e-4;
    params.softening = 0.0;
    params.contact_enabled = true;
    params.contact_k = 1e4;
    params.contact_c = 30.4;
    Particles p;
    p.resize(2);
    p.x[0] = -0.6;
    p.x[1] = 0.6;
    p.vx[0] = 1.0;
    p.vx[1] = -1.0;
    p.radius[0] = p.radius[1] = 0.5;
    p.mass[0] = p.mass[1] = 1.0;
    FILE *log = std::tmpfile();
    ASSERT_NE(log, nullptr);
    write_energy_header(log);
    RunOptions opts;
    opts.steps = 3000;
    opts.output_every = 3000;
    ASSERT_TRUE(run_simulation(p, params, opts, log).finite);
    std::vector<std::string> lines = read_lines(log);
    std::fclose(log);
    ASSERT_EQ(lines.size(), 3u); // header, step 0, step 3000

    double ke[2], pe[2], spring[2], heat[2], e[2];
    for (std::size_t r = 0; r < 2; ++r) {
        int step = 0;
        double t = 0, px = 0, py = 0, pz = 0;
        ASSERT_EQ(std::sscanf(lines[r + 1].c_str(), "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &step,
                              &t, &ke[r], &pe[r], &spring[r], &heat[r], &e[r], &px, &py, &pz),
                  10);
        EXPECT_EQ(spring[r], 0.0); // apart at both rows: no spring compressed
        EXPECT_EQ(e[r], ((ke[r] + pe[r]) + spring[r]) + heat[r]);
    }
    EXPECT_EQ(heat[0], 0.0);
    EXPECT_NEAR(heat[1], total_heat(p), 1e-15);
    EXPECT_GT(heat[1], 0.5 * ke[0]);                 // most of the energy became heat
    EXPECT_LT(std::fabs(e[1] - e[0]), 1e-4 * ke[0]); // and the total kept it
}

TEST(Sim, LogsTheFinalStepEvenIfNotAMultiple) {
    // 105 steps every 10: rows at 0, 10, ..., 100 and the final step 105, so the
    // energy over the whole run can be measured.
    SimParams params;
    Particles p = orbit(&params);
    FILE *log = std::tmpfile();
    ASSERT_NE(log, nullptr);
    write_energy_header(log);
    RunOptions opts;
    opts.steps = 105;
    opts.output_every = 10;
    ASSERT_TRUE(run_simulation(p, params, opts, log).finite);
    std::vector<std::string> lines = read_lines(log);
    std::fclose(log);
    ASSERT_EQ(lines.size(), 1u + 12u);
    EXPECT_EQ(lines.back().rfind("105,", 0), 0u) << lines.back();
}

TEST(Sim, FinishLogReportsWriteErrors) {
    // /dev/full accepts the open but fails every write ("disk full").
    FILE *f = std::fopen("/dev/full", "w");
    if (f == nullptr) {
        GTEST_SKIP() << "/dev/full not available";
    }
    write_energy_header(f);
    EXPECT_FALSE(finish_log(f)); // must not report success for a truncated file

    FILE *ok = std::tmpfile();
    ASSERT_NE(ok, nullptr);
    write_energy_header(ok);
    EXPECT_TRUE(finish_log(ok));
}

// ---- Setup ----

TEST(Sim, PlacePlanetShiftsAndAppends) {
    Particles planet;
    planet.resize(2);
    planet.x[1] = 1.0;
    planet.vy[1] = 0.5; // the planet's own internal motion is kept
    planet.mass[0] = planet.mass[1] = 2.0;
    planet.radius[0] = planet.radius[1] = 0.1;
    planet.body[0] = planet.body[1] = 3;
    planet.heat[1] = 0.75;     // a planet that already heated up keeps its heat
    planet.heat_rate[1] = 9.0; // the rate isn't copied: sim_init recomputes it

    Particles dst;
    dst.resize(1); // one particle already there
    place_planet(dst, planet, Vec3{10.0, -5.0, 1.0}, Vec3{0.0, 0.0, 2.0});
    ASSERT_EQ(dst.size(), 3u);
    EXPECT_DOUBLE_EQ(dst.x[2], 11.0);
    EXPECT_DOUBLE_EQ(dst.y[2], -5.0);
    EXPECT_DOUBLE_EQ(dst.z[2], 1.0);
    EXPECT_DOUBLE_EQ(dst.vy[2], 0.5);
    EXPECT_DOUBLE_EQ(dst.vz[2], 2.0);
    EXPECT_DOUBLE_EQ(dst.mass[2], 2.0);
    EXPECT_DOUBLE_EQ(dst.radius[2], 0.1);
    EXPECT_EQ(dst.body[2], 3);
    EXPECT_EQ(dst.heat[2], 0.75);
    EXPECT_EQ(dst.heat[1], 0.0);
    EXPECT_EQ(dst.ax[2], 0.0); // forces get recomputed after setup
    EXPECT_EQ(dst.heat_rate[2], 0.0);
}

TEST(Sim, BuildPlanetsPlacesEachPlanet) {
    Config cfg;
    cfg.relax_max_steps = 0; // no relaxation: placement only
    PlanetSpec s;
    s.n = 300;
    s.radius = 1.0;
    s.particle_radius = 0.05;
    s.mass = 1.0;
    s.seed = 3;
    s.center = Vec3{-4.0, 1.0, 0.0};
    s.velocity = Vec3{0.5, 0.0, 0.0};
    s.body = 0;
    cfg.planets.push_back(s);
    s.seed = 4;
    s.center = Vec3{4.0, -1.0, 2.0};
    s.velocity = Vec3{-0.5, 0.25, 0.0};
    s.body = 1;
    cfg.planets.push_back(s);

    Particles p = build_planets(cfg, BACKEND_SERIAL);
    ASSERT_EQ(p.size(), 600u);
    std::size_t base = 0;
    for (int b = 0; b < 2; ++b) {
        // Each planet is the one make_planet builds at rest at the origin, shifted to
        // its center and given its velocity.
        const PlanetSpec &spec = cfg.planets[static_cast<std::size_t>(b)];
        PlanetSpec at_rest = spec;
        at_rest.center = Vec3{0.0, 0.0, 0.0};
        at_rest.velocity = Vec3{0.0, 0.0, 0.0};
        Particles ref;
        make_planet(ref, at_rest);
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const std::size_t k = base + i;
            EXPECT_DOUBLE_EQ(p.x[k], ref.x[i] + spec.center.x);
            EXPECT_DOUBLE_EQ(p.y[k], ref.y[i] + spec.center.y);
            EXPECT_DOUBLE_EQ(p.z[k], ref.z[i] + spec.center.z);
            EXPECT_DOUBLE_EQ(p.vx[k], spec.velocity.x);
            EXPECT_DOUBLE_EQ(p.vy[k], spec.velocity.y);
            EXPECT_DOUBLE_EQ(p.vz[k], spec.velocity.z);
            EXPECT_DOUBLE_EQ(p.mass[k], ref.mass[i]);
            EXPECT_DOUBLE_EQ(p.radius[k], ref.radius[i]);
            EXPECT_EQ(p.body[k], b);
        }
        base += ref.size();
    }
}

TEST(Sim, BuiltInScenarios) {
    SimParams params;
    Particles p;
    ASSERT_TRUE(build_scenario("orbit", 0, 0, p, params));
    ASSERT_EQ(p.size(), 2u);
    EXPECT_GT(params.dt, 0.0);
    EXPECT_FALSE(params.contact_enabled);
    double e = kinetic_energy(p) + potential_energy(p, params);
    EXPECT_LE(std::fabs(e - (-0.125)), 1e-14);

    ASSERT_TRUE(build_scenario("figure8", 0, 0, p, params));
    EXPECT_EQ(p.size(), 3u);

    Particles a, b;
    ASSERT_TRUE(build_scenario("cloud", 300, 42, a, params));
    ASSERT_TRUE(build_scenario("cloud", 300, 42, b, params));
    ASSERT_EQ(a.size(), 300u);
    for (std::size_t i = 0; i < a.size(); ++i) { // same seed, same cloud
        EXPECT_EQ(a.x[i], b.x[i]);
        EXPECT_LE(a.x[i] * a.x[i] + a.y[i] * a.y[i] + a.z[i] * a.z[i], 1.0); // in the sphere
    }

    EXPECT_FALSE(build_scenario("nope", 10, 1, p, params));
    EXPECT_FALSE(build_scenario("cloud", 0, 1, p, params));
}

// ---- Where a step's time goes (#34) ----

namespace {

// 125 particles on a squeezed 5x5x5 grid: every neighbor pair overlaps, so contact has
// real work, and the masses and velocities vary so no force cancels by symmetry.
Particles touching_block(SimParams *params) {
    Particles p;
    p.resize(125);
    std::size_t k = 0;
    for (int a = 0; a < 5; ++a) {
        for (int b = 0; b < 5; ++b) {
            for (int c = 0; c < 5; ++c) {
                p.x[k] = 0.09 * a + 0.001 * b;
                p.y[k] = 0.09 * b - 0.002 * c;
                p.z[k] = 0.09 * c + 0.003 * a;
                p.vx[k] = 0.01 * (a - b);
                p.vy[k] = 0.02 * (c - 2);
                p.vz[k] = 0.005 * (a + b + c);
                p.radius[k] = 0.05;
                p.mass[k] = 1e-3 * (1.0 + 0.01 * static_cast<double>(k));
                ++k;
            }
        }
    }
    *params = SimParams();
    params->dt = 1e-4;
    params->softening = 0.01;
    params->contact_enabled = true;
    params->contact_k = 20.0;
    params->contact_c = 0.05;
    return p;
}

} // namespace

TEST(Cli, SerialContactFlag) {
    CliOptions o;
    std::string err;
    SimParams params;
    params.dt = 0.1;
    int steps = 1, output_every = 1;
    ASSERT_TRUE(parse({"--scenario", "orbit"}, &o, &err)) << err;
    EXPECT_FALSE(o.serial_contact);
    ASSERT_TRUE(apply_overrides(o, false, &params, &steps, &output_every, &err)) << err;
    EXPECT_FALSE(params.serial_contact);
    ASSERT_TRUE(parse({"--scenario", "orbit", "--serial-contact"}, &o, &err)) << err;
    EXPECT_TRUE(o.serial_contact);
    ASSERT_TRUE(apply_overrides(o, false, &params, &steps, &output_every, &err)) << err;
    EXPECT_TRUE(params.serial_contact);
}

TEST(Forces, ContactOnThreadsOnlyForThreadedBackends) {
    SimParams params;
    EXPECT_FALSE(contact_on_threads(BACKEND_SERIAL, params));
    EXPECT_TRUE(contact_on_threads(BACKEND_OMP, params));
    EXPECT_TRUE(contact_on_threads(BACKEND_BH, params));
    params.serial_contact = true; // the setup before #27
    EXPECT_FALSE(contact_on_threads(BACKEND_SERIAL, params));
    EXPECT_FALSE(contact_on_threads(BACKEND_OMP, params));
    EXPECT_FALSE(contact_on_threads(BACKEND_BH, params));
}

TEST(Forces, SerialContactGivesTheSameForces) {
    SimParams params;
    Particles threaded = touching_block(&params);
    Particles one = threaded;
    compute_accelerations(threaded, params, BACKEND_OMP);
    params.serial_contact = true;
    compute_accelerations(one, params, BACKEND_OMP);
    double amax = 0.0;
    for (std::size_t i = 0; i < one.size(); ++i) {
        amax = std::fmax(amax, std::hypot(one.ax[i], one.ay[i], one.az[i]));
    }
    ASSERT_GT(amax, 0.0);
    for (std::size_t i = 0; i < one.size(); ++i) {
        // Same pairs, maybe summed in another order: equal to rounding.
        EXPECT_LE(std::hypot(threaded.ax[i] - one.ax[i], threaded.ay[i] - one.ay[i],
                             threaded.az[i] - one.az[i]),
                  1e-12 * amax)
            << "particle " << i;
        EXPECT_LE(std::fabs(threaded.heat_rate[i] - one.heat_rate[i]),
                  1e-12 * std::fmax(1.0, std::fabs(one.heat_rate[i])))
            << "particle " << i;
    }
}

TEST(Forces, TimesAddUpAndReset) {
    SimParams params;
    Particles p = touching_block(&params);
    reset_force_times();
    EXPECT_EQ(force_times().gravity, 0.0);
    EXPECT_EQ(force_times().contact, 0.0);
    compute_accelerations(p, params, BACKEND_SERIAL);
    ForceTimes once = force_times();
    EXPECT_GT(once.gravity, 0.0);
    EXPECT_GT(once.contact, 0.0);
    compute_accelerations(p, params, BACKEND_SERIAL);
    EXPECT_GT(force_times().gravity, once.gravity); // summed, not replaced
    EXPECT_GT(force_times().contact, once.contact);
    params.contact_enabled = false;
    reset_force_times();
    compute_accelerations(p, params, BACKEND_SERIAL);
    EXPECT_GT(force_times().gravity, 0.0);
    EXPECT_EQ(force_times().contact, 0.0); // no contact, no contact time
}

TEST(Sim, ReportsWhereTheStepTimeGoes) {
    const Backend backends[] = {BACKEND_SERIAL, BACKEND_OMP, BACKEND_BH};
    for (Backend b : backends) {
        SCOPED_TRACE(backend_name(b));
        SimParams params;
        Particles p = touching_block(&params);
        RunOptions opts;
        opts.backend = b;
        opts.steps = 5;
        RunResult r = run_simulation(p, params, opts, nullptr);
        ASSERT_TRUE(r.finite);
        EXPECT_GT(r.gravity_seconds, 0.0);
        EXPECT_GT(r.contact_seconds, 0.0);
        // Parts of the step loop's time, so they can't add up to more than it.
        EXPECT_LE(r.gravity_seconds + r.contact_seconds, r.seconds);
    }
    // Gravity only: nothing is counted as contact.
    SimParams params;
    Particles p = orbit(&params);
    RunOptions opts;
    opts.steps = 20;
    RunResult r = run_simulation(p, params, opts, nullptr);
    EXPECT_GT(r.gravity_seconds, 0.0);
    EXPECT_EQ(r.contact_seconds, 0.0);
    EXPECT_LE(r.gravity_seconds, r.seconds);
}

TEST(Sim, TimerResolvesWellUnderAMicrosecond) {
    // Step and force times add up many short calls (a 2-particle gravity evaluation is a
    // few ns). With a timer that ticks once per microsecond, as omp_get_wtime does in
    // clang's OpenMP runtime, each call reads 0 and so does the sum: the clang CI job
    // failed ReportsWhereTheStepTimeGoes that way. Read until the clock moves: the
    // smallest step seen must be well under 1 us.
    double smallest = 1.0;
    for (int trial = 0; trial < 20; ++trial) {
        const double a = now_seconds();
        double b = now_seconds();
        while (b == a) {
            b = now_seconds();
        }
        smallest = std::fmin(smallest, b - a);
    }
    EXPECT_GT(smallest, 0.0);
    EXPECT_LT(smallest, 7.5e-7); // libomp's clock never moves by less than 1e-6
}

TEST(Sim, StepTimesLeaveOutTheStartingForces) {
    // sim_init's force evaluation is setup, like the step-0 output: a 0-step run reports
    // no force time at all, even right after other work left the totals non-zero.
    SimParams params;
    Particles p = touching_block(&params);
    compute_accelerations(p, params, BACKEND_SERIAL);
    RunOptions opts;
    opts.steps = 0;
    RunResult r = run_simulation(p, params, opts, nullptr);
    EXPECT_EQ(r.gravity_seconds, 0.0);
    EXPECT_EQ(r.contact_seconds, 0.0);
}
