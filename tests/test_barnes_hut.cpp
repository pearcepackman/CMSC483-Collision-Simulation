#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <omp.h>

#include "forces.hpp"
#include "gravity.hpp"
#include "init.hpp"
#include "integrator.hpp"
#include "params.hpp"
#include "particles.hpp"

// Barnes-Hut tree gravity (#35) against the serial all-pairs reference. Barnes-Hut is an
// approximation, so the comparisons use a tolerance measured for theta = 0.5
// (docs/notes.md): each particle's error at most 2% of the largest acceleration in the
// system (measured worst 0.87%), and the median error relative to each particle's own
// acceleration at most 1% (measured 0.2 to 0.4%). Per-particle relative error alone is a
// poor measure: near a planet's center the true acceleration is close to 0.

namespace {

Particles cloud(std::size_t n, unsigned seed, double box = 2.0) {
    Particles p;
    p.resize(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(-0.5 * box, 0.5 * box), m(0.5, 2.0);
    for (std::size_t i = 0; i < n; ++i) {
        p.x[i] = u(rng);
        p.y[i] = u(rng);
        p.z[i] = u(rng);
        p.mass[i] = m(rng) / static_cast<double>(n);
    }
    return p;
}

Particles layered_planet(int n, unsigned seed, Vec3 shift) {
    PlanetSpec s;
    s.n = n;
    s.radius = std::cbrt(n / 2000.0);
    s.particle_radius = 0.065;
    s.mass = 2.0 * n / 2000.0;
    s.seed = seed;
    s.core_radius_fraction = 0.55;
    s.core_density_ratio = 2.5;
    Particles p;
    make_planet(p, s);
    for (std::size_t i = 0; i < p.size(); ++i) {
        p.x[i] += shift.x;
        p.y[i] += shift.y;
        p.z[i] += shift.z;
    }
    return p;
}

void append(Particles &dst, const Particles &src) {
    const std::size_t base = dst.size();
    dst.resize(base + src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst.x[base + i] = src.x[i];
        dst.y[base + i] = src.y[i];
        dst.z[base + i] = src.z[i];
        dst.mass[base + i] = src.mass[i];
    }
}

struct Error {
    double worst_scaled; // max over particles of |a_bh - a_ref| / max |a_ref|
    double median_rel;   // median over particles of |a_bh - a_ref| / |a_ref|
};

Error bh_error(const Particles &base, double theta, double softening) {
    SimParams params;
    params.softening = softening;
    params.bh_theta = theta;
    Particles ref = base, bh = base;
    compute_gravity_serial(ref, params);
    compute_gravity_bh(bh, params);
    double a_max = 0.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        a_max = std::fmax(a_max, std::hypot(ref.ax[i], ref.ay[i], ref.az[i]));
    }
    Error e{0.0, 0.0};
    std::vector<double> rel;
    for (std::size_t i = 0; i < base.size(); ++i) {
        double err = std::hypot(bh.ax[i] - ref.ax[i], bh.ay[i] - ref.ay[i], bh.az[i] - ref.az[i]);
        e.worst_scaled = std::fmax(e.worst_scaled, err / a_max);
        double a = std::hypot(ref.ax[i], ref.ay[i], ref.az[i]);
        rel.push_back(a > 0.0 ? err / a : 0.0);
    }
    if (!rel.empty()) {
        std::sort(rel.begin(), rel.end());
        e.median_rel = rel[rel.size() / 2];
    }
    return e;
}

// Sets the OpenMP thread count for one test (dynamic teams off) and checks the team
// really has that many threads; puts both settings back afterwards.
struct ThreadCount {
    int saved;
    int saved_dynamic;
    explicit ThreadCount(int n) : saved(omp_get_max_threads()), saved_dynamic(omp_get_dynamic()) {
        omp_set_dynamic(0);
        omp_set_num_threads(n);
        int team = 0;
#pragma omp parallel default(none) shared(team)
        {
#pragma omp single
            team = omp_get_num_threads();
        }
        EXPECT_EQ(team, n);
    }
    ~ThreadCount() {
        omp_set_num_threads(saved);
        omp_set_dynamic(saved_dynamic);
    }
};

} // namespace

TEST(BarnesHut, ThetaZeroIsTheAllPairsSum) {
    // Every node opened: the exact sum, only added up in a different order.
    Particles two = layered_planet(2000, 1, Vec3{0, 0, 0});
    append(two, layered_planet(1000, 2, Vec3{4.0, 1.0, -0.5}));
    const Particles sets[] = {cloud(3000, 1), layered_planet(3000, 3, Vec3{0, 0, 0}), two};
    for (const Particles &p : sets) {
        SCOPED_TRACE(p.size());
        EXPECT_LT(bh_error(p, 0.0, 0.05).worst_scaled, 1e-12);
    }
}

TEST(BarnesHut, ThetaHalfWithinTheDocumentedTolerance) {
    Particles two = layered_planet(2000, 1, Vec3{0, 0, 0});
    append(two, layered_planet(2000, 2, Vec3{5.0, 1.0, 0.0}));
    struct Case {
        const char *name;
        Particles p;
        double softening;
    };
    const Case cases[] = {{"uniform cloud", cloud(4000, 1), 0.01},
                          {"layered planet", layered_planet(4000, 1, Vec3{0, 0, 0}), 0.05},
                          {"two separated planets", two, 0.05}};
    for (const Case &c : cases) {
        SCOPED_TRACE(c.name);
        Error e = bh_error(c.p, 0.5, c.softening);
        EXPECT_LT(e.worst_scaled, 2e-2);
        EXPECT_LT(e.median_rel, 1e-2);
        EXPECT_GT(e.median_rel, 1e-5); // it really is approximating (not opening everything)
    }
}

TEST(BarnesHut, ErrorGrowsWithTheta) {
    // A larger opening angle uses coarser nodes: the error must grow with theta.
    Particles p = cloud(3000, 4);
    double last = 0.0;
    const double thetas[] = {0.0, 0.3, 0.5, 0.7, 1.0};
    for (double theta : thetas) {
        SCOPED_TRACE(theta);
        Error e = bh_error(p, theta, 0.01);
        EXPECT_GE(e.median_rel, last);
        last = e.median_rel;
    }
    EXPECT_GT(last, 1e-3); // theta = 1 is visibly approximate
}

TEST(BarnesHut, NeverUsesANodeHoldingTheParticleAsOneMass) {
    // 8 particles packed near (1, 1, 1) and one alone at (-1, -1, -1). For the lone
    // particle the root's center of mass (0.78, 0.78, 0.78) is 3.1 away and the root is 2
    // across, so at theta = 1 the root would pass the distance test, and the lone particle
    // would be pulled by a total that includes its own mass from too close. The
    // root contains it, so it must be opened instead.
    Particles p;
    p.resize(9);
    for (std::size_t i = 0; i < 8; ++i) {
        p.x[i] = 1.0 - 0.01 * static_cast<double>(i % 2);
        p.y[i] = 1.0 - 0.01 * static_cast<double>((i / 2) % 2);
        p.z[i] = 1.0 - 0.01 * static_cast<double>(i / 4);
        p.mass[i] = 1.0;
    }
    p.x[8] = p.y[8] = p.z[8] = -1.0;
    p.mass[8] = 1.0;
    // The packed particles pull on each other hard, so judge the lone particle against
    // its own acceleration (with the bug it is off by about 40%).
    SimParams params;
    params.softening = 0.001;
    Particles ref = p;
    compute_gravity_serial(ref, params);
    const double a = std::hypot(ref.ax[8], ref.ay[8], ref.az[8]);
    const double thetas[] = {1.0, 1.5};
    for (double theta : thetas) {
        SCOPED_TRACE(theta);
        params.bh_theta = theta;
        Particles bh = p;
        compute_gravity_bh(bh, params);
        EXPECT_LT(std::hypot(bh.ax[8] - ref.ax[8], bh.ay[8] - ref.ay[8], bh.az[8] - ref.az[8]),
                  1e-3 * a);
    }
}

TEST(BarnesHut, NeverUsesASmallerNodeHoldingTheParticleAsOneMass) {
    // The same check one level down, where the bookkeeping matters (the root holds every
    // particle, so it can't tell a wrong slot from a right one). Particle 0 is alone at
    // (0.95, 0.95, 0.95); 8 packed near (0.05, 0.05, 0.05) share its octant of the root,
    // and 8 more packed near (-1, -1, -1) fill the opposite one. That octant (about 1
    // across, center of mass about 1.4 from particle 0) passes the distance test at
    // theta = 1 but holds particle 0, which comes first in the input but last in the
    // octant's range of the tree's order: a range check one short, or a slot taken from
    // the input order, would accept it as one mass.
    Particles p;
    p.resize(17);
    p.x[0] = p.y[0] = p.z[0] = 0.95;
    p.mass[0] = 1.0;
    for (std::size_t i = 0; i < 8; ++i) {
        const double ox = 0.01 * static_cast<double>(i % 2);
        const double oy = 0.01 * static_cast<double>((i / 2) % 2);
        const double oz = 0.01 * static_cast<double>(i / 4);
        p.x[1 + i] = 0.05 + ox;
        p.y[1 + i] = 0.05 + oy;
        p.z[1 + i] = 0.05 + oz;
        p.x[9 + i] = -1.0 + ox;
        p.y[9 + i] = -1.0 + oy;
        p.z[9 + i] = -1.0 + oz;
        p.mass[1 + i] = 1.0;
        p.mass[9 + i] = 1.0;
    }
    SimParams params;
    params.softening = 0.001;
    Particles ref = p;
    compute_gravity_serial(ref, params);
    const double a = std::hypot(ref.ax[0], ref.ay[0], ref.az[0]);
    const double thetas[] = {1.0, 1.5};
    for (double theta : thetas) {
        SCOPED_TRACE(theta);
        params.bh_theta = theta;
        Particles bh = p;
        compute_gravity_bh(bh, params);
        EXPECT_LT(std::hypot(bh.ax[0] - ref.ax[0], bh.ay[0] - ref.ay[0], bh.az[0] - ref.az[0]),
                  1e-3 * a);
    }
}

TEST(BarnesHut, NodeTermsUseTheSoftening) {
    // With softening comparable to the distances, a node's pull must be softened like a
    // particle's (the same formula as gravity_serial.cpp), or it is off by 3 to 25%.
    Error e = bh_error(cloud(2000, 18), 0.5, 0.5);
    EXPECT_LT(e.worst_scaled, 2e-2);
    EXPECT_LT(e.median_rel, 1e-2);
}

TEST(BarnesHut, ThreadsGiveTheSameResult) {
    // Each particle's walk is done by one thread in the same order, whatever the count, so
    // the results must be identical. This catches threads interfering with each other's
    // results (e.g. a shared accumulator); data races in general are TSan's job (CI tsan).
    Particles base = layered_planet(3000, 5, Vec3{0, 0, 0});
    append(base, cloud(500, 6, 6.0));
    SimParams params;
    params.softening = 0.05;
    params.bh_theta = 0.5;
    Particles one = base, four = base;
    {
        ThreadCount use(1);
        compute_gravity_bh(one, params);
    }
    {
        ThreadCount use(4);
        compute_gravity_bh(four, params);
    }
    double a_max = 0.0;
    for (std::size_t i = 0; i < base.size(); ++i) {
        a_max = std::fmax(a_max, std::hypot(one.ax[i], one.ay[i], one.az[i]));
    }
    for (std::size_t i = 0; i < base.size(); ++i) {
        EXPECT_LE(std::fabs(one.ax[i] - four.ax[i]), 1e-14 * a_max) << "particle " << i;
        EXPECT_LE(std::fabs(one.ay[i] - four.ay[i]), 1e-14 * a_max) << "particle " << i;
        EXPECT_LE(std::fabs(one.az[i] - four.az[i]), 1e-14 * a_max) << "particle " << i;
    }
}

TEST(BarnesHut, TinyAndDegenerateInputs) {
    SimParams params;
    params.softening = 0.1;
    params.bh_theta = 0.5;
    Particles none;
    compute_gravity_bh(none, params); // nothing to do, and no crash

    Particles one = cloud(1, 7);
    one.ax[0] = 5.0; // overwritten, not added to
    compute_gravity_bh(one, params);
    EXPECT_EQ(one.ax[0], 0.0);

    // Fewer particles than a leaf holds: the exact sum.
    EXPECT_LT(bh_error(cloud(2, 8), 0.5, 0.1).worst_scaled, 1e-14);
    EXPECT_LT(bh_error(cloud(7, 9), 0.5, 0.1).worst_scaled, 1e-14);

    // 50 particles at one point can't be split by the tree: the depth limit must stop it,
    // and with softening every pull has dx = 0, so the result is exactly 0.
    Particles same = cloud(50, 10);
    for (std::size_t i = 0; i < same.size(); ++i) {
        same.x[i] = 0.25;
        same.y[i] = -0.5;
        same.z[i] = 1.0;
    }
    Particles same_bh = same;
    compute_gravity_bh(same_bh, params);
    for (std::size_t i = 0; i < same.size(); ++i) {
        EXPECT_EQ(same_bh.ax[i], 0.0); // every pull has dx = 0
    }

    // Two small clusters a million units apart: the root cube is huge and the tree deep.
    Particles far = cloud(300, 11);
    Particles away = cloud(300, 12);
    for (std::size_t i = 0; i < away.size(); ++i) {
        away.x[i] += 1e6;
    }
    append(far, away);
    Error e = bh_error(far, 0.5, 0.01);
    EXPECT_TRUE(std::isfinite(e.worst_scaled));
    EXPECT_LT(e.worst_scaled, 2e-2);

    // Massless particles feel gravity but pull on nothing.
    Particles light = cloud(200, 13);
    for (std::size_t i = 0; i < 100; ++i) {
        light.mass[i] = 0.0;
    }
    EXPECT_LT(bh_error(light, 0.5, 0.01).worst_scaled, 2e-2);
}

TEST(BarnesHut, IsABackend) {
    // --backend bh runs Barnes-Hut through compute_gravity, with params.bh_theta.
    Particles p = cloud(1000, 14);
    SimParams params;
    params.softening = 0.01;
    params.bh_theta = 0.7;
    Particles direct = p, via = p;
    compute_gravity_bh(direct, params);
    compute_gravity(via, params, BACKEND_BH);
    for (std::size_t i = 0; i < p.size(); ++i) {
        EXPECT_EQ(direct.ax[i], via.ax[i]);
        EXPECT_EQ(direct.az[i], via.az[i]);
    }
    // compute_accelerations: Barnes-Hut gravity plus the OpenMP contact grid.
    SimParams contact = params;
    contact.contact_enabled = true;
    contact.contact_k = 20.0;
    contact.contact_c = 0.05;
    contact.dt = 0.002;
    Particles planet = layered_planet(1000, 15, Vec3{0, 0, 0});
    Particles a = planet, b = planet;
    compute_accelerations(a, contact, BACKEND_BH);
    compute_gravity_bh(b, contact);
    double heat = 0.0;
    for (std::size_t i = 0; i < planet.size(); ++i) {
        heat += a.heat_rate[i];
    }
    bool contact_added = false;
    for (std::size_t i = 0; i < planet.size(); ++i) {
        contact_added = contact_added || a.ax[i] != b.ax[i];
    }
    EXPECT_TRUE(contact_added); // the planet's particles touch: contact adds to gravity
    EXPECT_GE(heat, 0.0);
}

TEST(BarnesHut, ScheduleFromEnvironmentOnlyWhenSet) {
    const char *saved = std::getenv("OMP_SCHEDULE");
    std::string saved_value = saved ? saved : "";
    unsetenv("OMP_SCHEDULE");
    EXPECT_FALSE(omp_schedule_from_env());
    setenv("OMP_SCHEDULE", "", 1);
    EXPECT_FALSE(omp_schedule_from_env());
    setenv("OMP_SCHEDULE", "guided", 1);
    EXPECT_TRUE(omp_schedule_from_env());
    // OpenMP reads OMP_SCHEDULE once at startup, so setting it here only picks the
    // schedule(runtime) branch; omp_set_schedule makes that branch really run guided.
    // Both loops must give the same forces as with their defaults.
    omp_sched_t saved_kind;
    int saved_chunk = 0;
    omp_get_schedule(&saved_kind, &saved_chunk);
    omp_set_schedule(omp_sched_guided, 7);
    Particles p = cloud(2000, 16);
    SimParams params;
    params.softening = 0.01;
    Particles bh_env = p, omp_env = p;
    compute_gravity_bh(bh_env, params);
    compute_gravity_omp(omp_env, params);
    omp_set_schedule(saved_kind, saved_chunk);
    unsetenv("OMP_SCHEDULE");
    Particles bh_default = p, omp_default = p;
    compute_gravity_bh(bh_default, params);
    compute_gravity_omp(omp_default, params);
    for (std::size_t i = 0; i < p.size(); ++i) {
        EXPECT_EQ(bh_env.ax[i], bh_default.ax[i]);
        EXPECT_EQ(omp_env.ay[i], omp_default.ay[i]);
    }
    if (saved) {
        setenv("OMP_SCHEDULE", saved_value.c_str(), 1);
    }
}

TEST(BarnesHut, ShortRunStaysCloseToAllPairs) {
    // 50 leapfrog steps of a cold cloud collapsing under its own gravity: Barnes-Hut
    // against all pairs. The force error is about 0.3%, so positions drift apart slowly:
    // measured 5.0e-4 after 50 steps (the cloud is 2 across), so the bound is 1e-3. A
    // missing or doubled node would be off by far more (the force tests catch it too).
    Particles start = cloud(1500, 17);
    SimParams params;
    params.softening = 0.05;
    params.dt = 0.01;
    params.bh_theta = 0.5;
    Particles bh = start, ref = start;
    compute_accelerations(bh, params, BACKEND_BH);
    compute_accelerations(ref, params, BACKEND_OMP);
    for (int s = 0; s < 50; ++s) {
        leapfrog_step(bh, params, BACKEND_BH);
        leapfrog_step(ref, params, BACKEND_OMP);
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < start.size(); ++i) {
        worst = std::fmax(worst,
                          std::hypot(bh.x[i] - ref.x[i], bh.y[i] - ref.y[i], bh.z[i] - ref.z[i]));
        ASSERT_TRUE(std::isfinite(bh.x[i]));
    }
    EXPECT_LT(worst, 1e-3);
}
