#include "gravity.hpp"

#include <cmath>
#include <vector>

// Barnes-Hut tree gravity (#35). Far-away groups of particles pull like one particle at
// their center of mass, so a particle needs O(log N) interactions instead of N.
//
// The tree is an octree: the root is a cube around all particles; a node with more than
// BH_LEAF_SIZE particles is split into its 8 half-size sub-cubes (only the non-empty
// ones are kept). Every node's particles are contiguous in `index`, so a leaf's
// particles are index[first .. first + count). Nodes are flat arrays (Struct-of-Arrays),
// kept between calls so a step allocates nothing after the first.
//
// Force on particle i: walk the tree from the root. A node of side s whose center of
// mass is d away is used as one mass if s < theta * d (the "opening angle" test);
// otherwise its children are visited, and a leaf's particles are summed one by one, as
// in gravity_serial.cpp. A node that holds particle i is always opened (checked exactly,
// by i's slot in `index`), so i never pulls on itself through a node's total. theta = 0 opens every
// node: an exact all-pairs sum, in a different order from the serial loop.

namespace {

const std::size_t BH_LEAF_SIZE = 8;
// Depth limit: particles at (nearly) the same position can't be split apart, so stop
// there and keep them in one leaf. 2^-40 of the root's side is far below any particle.
const int BH_MAX_DEPTH = 40;

struct BhTree {
    // Per node: cube center and half side, total mass, center of mass, children
    // (first child's node index and how many, 0 for a leaf), particles (first, count).
    std::vector<double> cx, cy, cz, half;
    std::vector<double> mass, mx, my, mz;
    std::vector<std::size_t> child_first, child_count;
    std::vector<std::size_t> first, count;
    std::vector<std::size_t> index;   // particle indices, each node's contiguous
    std::vector<std::size_t> scratch; // for splitting a node's range into octants
    std::vector<std::size_t> slot;    // slot[i]: where particle i sits in index
};

BhTree g_tree; // one call at a time, like the contact grid (see compute_gravity_bh)

std::size_t add_node(BhTree &t, double cx, double cy, double cz, double half, std::size_t first,
                     std::size_t count) {
    t.cx.push_back(cx);
    t.cy.push_back(cy);
    t.cz.push_back(cz);
    t.half.push_back(half);
    t.mass.push_back(0.0);
    t.mx.push_back(0.0);
    t.my.push_back(0.0);
    t.mz.push_back(0.0);
    t.child_first.push_back(0);
    t.child_count.push_back(0);
    t.first.push_back(first);
    t.count.push_back(count);
    return t.cx.size() - 1;
}

// Fills node `node`: its mass and center of mass, then (unless it is small or deep
// enough to be a leaf) its children. Recursion depth is at most BH_MAX_DEPTH.
void build_node(BhTree &t, const Particles &p, std::size_t node, int depth) {
    const std::size_t first = t.first[node], count = t.count[node];
    double m = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    for (std::size_t k = first; k < first + count; ++k) {
        const std::size_t i = t.index[k];
        m += p.mass[i];
        sx += p.mass[i] * p.x[i];
        sy += p.mass[i] * p.y[i];
        sz += p.mass[i] * p.z[i];
    }
    t.mass[node] = m;
    if (m > 0.0) {
        t.mx[node] = sx / m;
        t.my[node] = sy / m;
        t.mz[node] = sz / m;
    } else { // massless particles only: any point works, they pull on nothing
        t.mx[node] = t.cx[node];
        t.my[node] = t.cy[node];
        t.mz[node] = t.cz[node];
    }
    if (count <= BH_LEAF_SIZE || depth >= BH_MAX_DEPTH) {
        return;
    }

    // Split [first, first + count) by octant (bit 0: x above the center, bit 1: y,
    // bit 2: z), keeping index order inside each octant.
    const double cx = t.cx[node], cy = t.cy[node], cz = t.cz[node], h = t.half[node];
    std::size_t in_octant[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::size_t k = first; k < first + count; ++k) {
        const std::size_t i = t.index[k];
        const int o = (p.x[i] >= cx ? 1 : 0) | (p.y[i] >= cy ? 2 : 0) | (p.z[i] >= cz ? 4 : 0);
        ++in_octant[o];
    }
    std::size_t at[8];
    std::size_t run = first;
    for (int o = 0; o < 8; ++o) {
        at[o] = run;
        run += in_octant[o];
    }
    for (std::size_t k = first; k < first + count; ++k) {
        const std::size_t i = t.index[k];
        const int o = (p.x[i] >= cx ? 1 : 0) | (p.y[i] >= cy ? 2 : 0) | (p.z[i] >= cz ? 4 : 0);
        t.scratch[at[o]++] = i;
    }
    for (std::size_t k = first; k < first + count; ++k) {
        t.index[k] = t.scratch[k];
    }

    // Children for the non-empty octants, next to each other, then fill each one.
    const double q = 0.5 * h;
    std::size_t children = 0;
    std::size_t start = first;
    const std::size_t child_first = t.cx.size();
    for (int o = 0; o < 8; ++o) {
        if (in_octant[o] > 0) {
            add_node(t, cx + ((o & 1) ? q : -q), cy + ((o & 2) ? q : -q), cz + ((o & 4) ? q : -q),
                     q, start, in_octant[o]);
            ++children;
        }
        start += in_octant[o];
    }
    t.child_first[node] = child_first;
    t.child_count[node] = children;
    for (std::size_t c = 0; c < children; ++c) {
        build_node(t, p, child_first + c, depth + 1);
    }
}

void build_tree(BhTree &t, const Particles &p) {
    const std::size_t n = p.size();
    for (std::vector<double> *v : {&t.cx, &t.cy, &t.cz, &t.half, &t.mass, &t.mx, &t.my, &t.mz}) {
        v->clear();
    }
    t.child_first.clear();
    t.child_count.clear();
    t.first.clear();
    t.count.clear();
    t.index.resize(n);
    t.scratch.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        t.index[i] = i;
    }
    // Root: a cube around every particle, slightly enlarged so the ones on its faces are
    // inside.
    double lo[3] = {p.x[0], p.y[0], p.z[0]}, hi[3] = {p.x[0], p.y[0], p.z[0]};
    for (std::size_t i = 1; i < n; ++i) {
        const double r[3] = {p.x[i], p.y[i], p.z[i]};
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::fmin(lo[a], r[a]);
            hi[a] = std::fmax(hi[a], r[a]);
        }
    }
    double half = 0.0;
    for (int a = 0; a < 3; ++a) {
        half = std::fmax(half, 0.5 * (hi[a] - lo[a]));
    }
    half = half * (1.0 + 1e-12) + 1e-300;
    add_node(t, 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]), half, 0, n);
    build_node(t, p, 0, 0);
    // Where each particle ended up, so the walk can tell exactly whether a node holds it.
    t.slot.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        t.slot[t.index[k]] = k;
    }
}

// True if node's particles include the one at slot k of index (exact: no rounding, unlike
// testing the position against the node's cube, whose center is rounded).
inline bool holds(const BhTree &t, std::size_t node, std::size_t k) {
    return k >= t.first[node] && k < t.first[node] + t.count[node];
}

// Acceleration on particle i from the whole tree (overwrites p.ax/ay/az[i]).
void walk(Particles &p, const BhTree &t, std::size_t i, double theta2, double eps2) {
    const double xi = p.x[i], yi = p.y[i], zi = p.z[i];
    const std::size_t ki = t.slot[i];
    double axi = 0.0, ayi = 0.0, azi = 0.0;
    // At most 7 waiting siblings per level plus 8 children at the deepest: 7 * 39 + 8 =
    // 281 entries, under 8 * (BH_MAX_DEPTH + 1) = 328.
    std::size_t stack[8 * (BH_MAX_DEPTH + 1)];
    std::size_t top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const std::size_t node = stack[--top];
        if (t.child_count[node] == 0) { // leaf: every particle, like gravity_serial.cpp
            const std::size_t end = t.first[node] + t.count[node];
            for (std::size_t k = t.first[node]; k < end; ++k) {
                const std::size_t j = t.index[k];
                if (j == i) {
                    continue;
                }
                double dx = p.x[j] - xi;
                double dy = p.y[j] - yi;
                double dz = p.z[j] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + eps2;
                double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
                axi += p.mass[j] * dx * inv_r3;
                ayi += p.mass[j] * dy * inv_r3;
                azi += p.mass[j] * dz * inv_r3;
            }
            continue;
        }
        double dx = t.mx[node] - xi;
        double dy = t.my[node] - yi;
        double dz = t.mz[node] - zi;
        double d2 = dx * dx + dy * dy + dz * dz;
        double side = 2.0 * t.half[node];
        // Far enough (side < theta * distance) and not holding i: one mass.
        if (side * side < theta2 * d2 && !holds(t, node, ki)) {
            double r2 = d2 + eps2;
            double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            axi += t.mass[node] * dx * inv_r3;
            ayi += t.mass[node] * dy * inv_r3;
            azi += t.mass[node] * dz * inv_r3;
            continue;
        }
        const std::size_t c0 = t.child_first[node];
        for (std::size_t c = t.child_count[node]; c > 0; --c) {
            stack[top++] = c0 + c - 1;
        }
    }
    p.ax[i] = axi;
    p.ay[i] = ayi;
    p.az[i] = azi;
}

} // namespace

void compute_gravity_bh(Particles &p, const SimParams &params) {
    const std::size_t n = p.size();
    if (n == 0) {
        return;
    }
    build_tree(g_tree, p); // one thread (#35 allows it); O(N log N)
    const BhTree &t = g_tree;
    const double theta2 = params.bh_theta * params.bh_theta;
    const double eps2 = params.softening * params.softening;
    // Each i writes only its own ax/ay/az; the tree is only read. Work per particle is
    // uneven (particles in dense regions open more nodes), which is what the scheduling
    // study in docs/notes.md measures: OMP_SCHEDULE's schedule when it is set, otherwise
    // the default chosen there.
    if (omp_schedule_from_env()) {
#pragma omp parallel for schedule(runtime) default(none) shared(p, t, n, theta2, eps2)
        for (std::size_t i = 0; i < n; ++i) {
            walk(p, t, i, theta2, eps2);
        }
    } else {
#pragma omp parallel for schedule(dynamic, 64) default(none) shared(p, t, n, theta2, eps2)
        for (std::size_t i = 0; i < n; ++i) {
            walk(p, t, i, theta2, eps2);
        }
    }
}
