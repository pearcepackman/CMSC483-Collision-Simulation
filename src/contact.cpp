#include "contact.hpp"

#include <cmath>
#include <cstdlib>

#include "grid.hpp"

// Same loop shape as gravity_serial.cpp: each particle sums the push from every other,
// so each pair is computed twice. The two sides see exactly negated dx and dv, so their
// forces cancel bit for bit, and a parallel version can split the outer loop with no
// two threads writing the same particle.
void compute_contact_bruteforce(Particles &p, const SimParams &params) {
    const std::size_t n = p.size();
    const double k = params.contact_k;
    const double c = params.contact_c;
    const double dt = params.dt; // only for the heat (see below)

    for (std::size_t i = 0; i < n; ++i) {
        double fx = 0.0, fy = 0.0, fz = 0.0;
        double q = 0.0; // heating rate of particle i
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }
            double dx = p.x[i] - p.x[j];
            double dy = p.y[i] - p.y[j];
            double dz = p.z[i] - p.z[j];
            double reach = p.radius[i] + p.radius[j];
            double d2 = dx * dx + dy * dy + dz * dz;
            // Not touching, or at the same point (no direction to push in).
            if (d2 >= reach * reach || d2 == 0.0) {
                continue;
            }
            double d = std::sqrt(d2);
            double nx = dx / d, ny = dy / d, nz = dz / d; // unit vector from j to i
            double overlap = reach - d;
            // Normal relative velocity: negative while the pair is approaching.
            double vn =
                (p.vx[i] - p.vx[j]) * nx + (p.vy[i] - p.vy[j]) * ny + (p.vz[i] - p.vz[j]) * nz;
            double f = k * overlap - c * vn; // spring pushes apart, damper resists vn
            fx += f * nx;
            fy += f * ny;
            fz += f * nz;
            // The damper turns c * vn^2 of power into heat. vn is from the half-step
            // velocities, and the damper force acts through two half kicks (this step's
            // last, the next step's first), which shrink vn on average by the factor
            // (1 - c dt / (2 m_eff)). With it, the heat matches the kinetic energy the
            // damper removes: exactly for a damper acting alone over a contact that begins
            // and ends apart, to about 1e-5 of the starting kinetic energy in the bounce
            // tests, and 1.3% short in the head-on collision (docs/notes.md). It is < 0
            // only past c dt / m_eff = 2, where the damper is unstable anyway
            // (build_planets warns).
            // This pair is visited once from each side, so each side takes half.
            double m_eff = p.mass[i] * p.mass[j] / (p.mass[i] + p.mass[j]);
            q += 0.5 * c * vn * vn * (1.0 - 0.5 * c * dt / m_eff);
        }
        p.ax[i] += fx / p.mass[i];
        p.ay[i] += fy / p.mass[i];
        p.az[i] += fz / p.mass[i];
        p.heat_rate[i] = q;
    }
}

double contact_energy(const Particles &p, const SimParams &params) {
    if (!params.contact_enabled) {
        return 0.0;
    }
    const std::size_t n = p.size();
    double e = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            double dx = p.x[i] - p.x[j];
            double dy = p.y[i] - p.y[j];
            double dz = p.z[i] - p.z[j];
            double reach = p.radius[i] + p.radius[j];
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= reach * reach || d2 == 0.0) { // as in compute_contact_bruteforce
                continue;
            }
            double overlap = reach - std::sqrt(d2);
            e += 0.5 * params.contact_k * overlap * overlap;
        }
    }
    return e;
}

// Particles that touch are less than 2 * max radius apart, so a cell of that side puts
// them in the same or neighboring cells. The tiny margin is only a safeguard: review
// scanned pairs just below every cell boundary up to 2^40 cells and found none two
// cells apart even without it (subtraction and division round the same way), so no
// test can fail if it's removed.
static double contact_cell_size(const Particles &p) {
    double r_max = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p.radius[i] > r_max) {
            r_max = p.radius[i];
        }
    }
    return 2.0 * r_max * (1.0 + 1e-9);
}

// The grid's arrays, kept between calls so a step allocates nothing (they only grow).
// One call at a time, like the HIP gravity buffers: two calls at once would rebuild the
// grid under each other (review saw a crash). The OpenMP version splits the work inside
// one call, which is fine.
static CellList g_grid;

// Particle i's contact force and heat rate from the particles in its own cell and the 26
// around it; writes only p.ax/ay/az[i] (adds) and p.heat_rate[i] (sets). The serial grid
// uses it; the OpenMP grid uses sorted_contact_one below, which visits the same
// neighbors in the same order. The per-pair math is written out again here on purpose instead of
// shared with compute_contact_bruteforce, so the test that compares the two checks two independent
// copies.
static void grid_contact_one(Particles &p, const CellList &g, std::size_t i, double k, double c,
                             double dt) {
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double q = 0.0;
    for (std::int64_t ox = -1; ox <= 1; ++ox) {
        for (std::int64_t oy = -1; oy <= 1; ++oy) {
            for (std::int64_t oz = -1; oz <= 1; ++oz) {
                const std::int64_t cx = g.cx[i] + ox, cy = g.cy[i] + oy, cz = g.cz[i] + oz;
                const std::size_t s = cell_slot(cx, cy, cz, g.table_size);
                for (std::size_t a = g.start[s]; a < g.start[s + 1]; ++a) {
                    const std::size_t j = g.order[a];
                    // Another cell sharing this slot, or i itself (the d2 == 0 check
                    // below would skip i too; this just says so).
                    if (g.cx[j] != cx || g.cy[j] != cy || g.cz[j] != cz || j == i) {
                        continue;
                    }
                    double dx = p.x[i] - p.x[j];
                    double dy = p.y[i] - p.y[j];
                    double dz = p.z[i] - p.z[j];
                    double reach = p.radius[i] + p.radius[j];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= reach * reach || d2 == 0.0) {
                        continue;
                    }
                    double d = std::sqrt(d2);
                    double nx = dx / d, ny = dy / d, nz = dz / d;
                    double overlap = reach - d;
                    double vn = (p.vx[i] - p.vx[j]) * nx + (p.vy[i] - p.vy[j]) * ny +
                                (p.vz[i] - p.vz[j]) * nz;
                    double f = k * overlap - c * vn;
                    fx += f * nx;
                    fy += f * ny;
                    fz += f * nz;
                    double m_eff = p.mass[i] * p.mass[j] / (p.mass[i] + p.mass[j]);
                    q += 0.5 * c * vn * vn * (1.0 - 0.5 * c * dt / m_eff);
                }
            }
        }
    }
    p.ax[i] += fx / p.mass[i];
    p.ay[i] += fy / p.mass[i];
    p.az[i] += fz / p.mass[i];
    p.heat_rate[i] = q;
}

// What both grid versions do before building the grid: the cell size, or 0 if there is
// nothing to do (no particles, or every radius 0, in which case heat_rate is cleared).
static double grid_cell_size_or_skip(Particles &p) {
    const double cell_size = contact_cell_size(p);
    if (p.size() > 0 && !(cell_size > 0.0)) { // every radius is 0: nothing can touch
        for (std::size_t i = 0; i < p.size(); ++i) {
            p.heat_rate[i] = 0.0;
        }
    }
    return p.size() > 0 ? cell_size : 0.0;
}

// The fields the contact loop reads, copied into cell order for the OpenMP version (#27):
// entry a is particle g.order[a], so the particles of one slot sit next to each other in
// memory and a particle's neighbors are read from a few short runs instead of from all
// over the arrays. Measured 1.2 to 1.3x faster at 32k and 64k particles on 1 to 8 threads
// (docs/notes.md). Kept between calls like g_grid.
struct CellOrdered {
    std::vector<double> x, y, z, vx, vy, vz, m, r;
    std::vector<std::int64_t> cx, cy, cz;
};
static CellOrdered g_sorted;

static void fill_cell_order(const Particles &p, const CellList &g, CellOrdered &s) {
    const std::size_t n = p.size();
    for (std::vector<double> *v : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz, &s.m, &s.r}) {
        v->resize(n);
    }
    s.cx.resize(n);
    s.cy.resize(n);
    s.cz.resize(n);
#pragma omp parallel for schedule(static) default(none) shared(p, g, s, n)
    for (std::size_t a = 0; a < n; ++a) {
        const std::size_t i = g.order[a];
        s.x[a] = p.x[i];
        s.y[a] = p.y[i];
        s.z[a] = p.z[i];
        s.vx[a] = p.vx[i];
        s.vy[a] = p.vy[i];
        s.vz[a] = p.vz[i];
        s.m[a] = p.mass[i];
        s.r[a] = p.radius[i];
        s.cx[a] = g.cx[i];
        s.cy[a] = g.cy[i];
        s.cz[a] = g.cz[i];
    }
}

// grid_contact_one for the entry a of the cell-ordered copy (particle i = g.order[a]):
// the same neighbors in the same order, so the same sums, read from s instead of p.
// Writes only p.ax/ay/az[i] (adds) and p.heat_rate[i] (sets).
static void sorted_contact_one(Particles &p, const CellList &g, const CellOrdered &s, std::size_t a,
                               double k, double c, double dt) {
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double q = 0.0;
    for (std::int64_t ox = -1; ox <= 1; ++ox) {
        for (std::int64_t oy = -1; oy <= 1; ++oy) {
            for (std::int64_t oz = -1; oz <= 1; ++oz) {
                const std::int64_t cx = s.cx[a] + ox, cy = s.cy[a] + oy, cz = s.cz[a] + oz;
                const std::size_t sl = cell_slot(cx, cy, cz, g.table_size);
                for (std::size_t b = g.start[sl]; b < g.start[sl + 1]; ++b) {
                    if (s.cx[b] != cx || s.cy[b] != cy || s.cz[b] != cz || b == a) {
                        continue;
                    }
                    double dx = s.x[a] - s.x[b];
                    double dy = s.y[a] - s.y[b];
                    double dz = s.z[a] - s.z[b];
                    double reach = s.r[a] + s.r[b];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= reach * reach || d2 == 0.0) {
                        continue;
                    }
                    double d = std::sqrt(d2);
                    double nx = dx / d, ny = dy / d, nz = dz / d;
                    double overlap = reach - d;
                    double vn = (s.vx[a] - s.vx[b]) * nx + (s.vy[a] - s.vy[b]) * ny +
                                (s.vz[a] - s.vz[b]) * nz;
                    double f = k * overlap - c * vn;
                    fx += f * nx;
                    fy += f * ny;
                    fz += f * nz;
                    double m_eff = s.m[a] * s.m[b] / (s.m[a] + s.m[b]);
                    q += 0.5 * c * vn * vn * (1.0 - 0.5 * c * dt / m_eff);
                }
            }
        }
    }
    const std::size_t i = g.order[a];
    p.ax[i] += fx / s.m[a];
    p.ay[i] += fy / s.m[a];
    p.az[i] += fz / s.m[a];
    p.heat_rate[i] = q;
}

void compute_contact_grid(Particles &p, const SimParams &params, std::size_t table_size) {
    const double cell_size = grid_cell_size_or_skip(p);
    if (!(cell_size > 0.0)) {
        return;
    }
    const std::size_t n = p.size();
    build_cell_list(p, cell_size, table_size == 0 ? cell_table_size(n) : table_size, g_grid);
    for (std::size_t i = 0; i < n; ++i) {
        grid_contact_one(p, g_grid, i, params.contact_k, params.contact_c, params.dt);
    }
}

void compute_contact_grid_omp(Particles &p, const SimParams &params, std::size_t table_size) {
    const double cell_size = grid_cell_size_or_skip(p);
    if (!(cell_size > 0.0)) {
        return;
    }
    const std::size_t n = p.size();
    build_cell_list_omp(p, cell_size, table_size == 0 ? cell_table_size(n) : table_size, g_grid);
    const CellList &g = g_grid;
    const double k = params.contact_k, c = params.contact_c, dt = params.dt;
    fill_cell_order(p, g, g_sorted);
    const CellOrdered &so = g_sorted;
    // Threads take entries a in cell order; entry a writes only particle order[a], and
    // order lists each particle once, so no two threads write the same particle.
    // With OMP_SCHEDULE set (bench.py --schedules), schedule(runtime) uses it, so
    // schedules can be compared without rebuilding. Without it, dynamic with chunks of 64,
    // the measured default; written into the loop rather than set with omp_set_schedule,
    // which would change the schedule of every other schedule(runtime) loop too.
    if (contact_schedule_from_env()) {
#pragma omp parallel for schedule(runtime) default(none) shared(p, g, so, n, k, c, dt)
        for (std::size_t a = 0; a < n; ++a) {
            sorted_contact_one(p, g, so, a, k, c, dt);
        }
    } else {
#pragma omp parallel for schedule(dynamic, 64) default(none) shared(p, g, so, n, k, c, dt)
        for (std::size_t a = 0; a < n; ++a) {
            sorted_contact_one(p, g, so, a, k, c, dt);
        }
    }
}

bool contact_schedule_from_env() {
    const char *env = std::getenv("OMP_SCHEDULE");
    return env != nullptr && env[0] != '\0';
}
