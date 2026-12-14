// Times one contact evaluation: all pairs (compute_contact_bruteforce) against the
// hashed grid (compute_contact_grid), on planets of N = 1000, 2000, 4000, ... up to
// N_max. Both run on one thread. Usage: bench_contact [N_max=32000] [rounds=5]
// Build with the `release` preset for real numbers:
//   ./build/release/bench_contact 32000
// With a third argument, a list of thread counts, it instead times the grid on one
// thread (compute_contact_grid) against the OpenMP grid (compute_contact_grid_omp, #27)
// at each thread count, under the schedule OMP_SCHEDULE sets (or the default), plus the
// grid build alone (build_cell_list against build_cell_list_omp); with a fourth argument
// it also appends CSV rows to that file (versions grid, grid_omp, build, build_omp):
//   OMP_PROC_BIND=close OMP_PLACES=cores OMP_SCHEDULE=dynamic,64
//   ./build/release/bench_contact 32000 5 1,2,4,8 bench/results/contact.csv
// Each planet has the head-on planets' packing (particle radius 0.065, radius scaled so
// the density stays the same), squeezed by 8% so every particle overlaps its neighbors
// (larger planets come out of make_planet a little less tightly packed), with random
// velocities so the dampers work too. Rounds interleave the two versions, so CPU clock
// changes hit both alike. The grid time includes building the grid.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <omp.h>

#include "contact.hpp"
#include "grid.hpp"
#include "init.hpp"
#include "timer.hpp"

namespace {

bool parse_arg(int argc, char **argv, int index, long min_value, long fallback, long *out) {
    if (argc <= index) {
        *out = fallback;
        return true;
    }
    char *end = nullptr;
    long value = std::strtol(argv[index], &end, 10);
    if (end == argv[index] || *end != '\0' || value < min_value) {
        std::fprintf(stderr, "bad argument '%s' (need an integer >= %ld)\n", argv[index],
                     min_value);
        return false;
    }
    *out = value;
    return true;
}

Particles packed_planet(int n) {
    PlanetSpec s;
    s.n = n;
    s.radius = std::cbrt(n / 2000.0); // 2,000 particles fill radius 1 (configs/head_on.cfg)
    s.particle_radius = 0.065;
    s.mass = 2.0 * n / 2000.0;
    s.seed = 1;
    Particles p;
    make_planet(p, s);
    std::mt19937_64 rng(2);
    std::uniform_real_distribution<double> v(-0.1, 0.1);
    for (std::size_t i = 0; i < p.size(); ++i) {
        p.x[i] *= 0.92;
        p.y[i] *= 0.92;
        p.z[i] *= 0.92;
        p.vx[i] = v(rng);
        p.vy[i] = v(rng);
        p.vz[i] = v(rng);
    }
    return p;
}

double time_once(Particles &p, const SimParams &params, bool grid) {
    for (std::size_t i = 0; i < p.size(); ++i) {
        p.ax[i] = p.ay[i] = p.az[i] = 0.0;
    }
    double t0 = now_seconds();
    if (grid) {
        compute_contact_grid(p, params);
    } else {
        compute_contact_bruteforce(p, params);
    }
    return now_seconds() - t0;
}

double median(std::vector<double> v); // below

// One evaluation of the OpenMP grid on `threads` threads (0 = the one-thread grid).
// The versions alternate thread counts, and OpenMP reshapes its thread team when the
// count changes, which cost up to about 4 ms per call here. A real run keeps one count
// for thousands of steps, so each timed call comes right after an untimed one with the
// same thread count.
double time_grid(Particles &p, const SimParams &params, int threads) {
    if (threads > 0) {
        omp_set_num_threads(threads);
    }
    double t = 0.0;
    for (int call = 0; call < 2; ++call) { // call 0 settles the team, call 1 is timed
        for (std::size_t i = 0; i < p.size(); ++i) {
            p.ax[i] = p.ay[i] = p.az[i] = 0.0;
        }
        double t0 = now_seconds();
        if (threads > 0) {
            compute_contact_grid_omp(p, params);
        } else {
            compute_contact_grid(p, params);
        }
        t = now_seconds() - t0;
    }
    return t;
}

// "1,2,4" -> {1, 2, 4}; false on anything else.
bool parse_threads(const char *text, std::vector<int> *out) {
    const char *at = text;
    while (*at != '\0') {
        char *end = nullptr;
        long v = std::strtol(at, &end, 10);
        if (end == at || v < 1 || v > 1024 || (*end != ',' && *end != '\0')) {
            return false;
        }
        out->push_back(static_cast<int>(v));
        at = *end == ',' ? end + 1 : end;
    }
    return !out->empty();
}

const char *schedule_name(omp_sched_t kind) {
    // OpenMP 5 may report the kind with the monotonic flag set (libgomp does for
    // static); the name is the kind without it.
    const unsigned flag = static_cast<unsigned>(omp_sched_monotonic);
    switch (static_cast<omp_sched_t>(static_cast<unsigned>(kind) & ~flag)) {
    case omp_sched_static:
        return "static";
    case omp_sched_dynamic:
        return "dynamic";
    case omp_sched_guided:
        return "guided";
    default:
        return "auto";
    }
}

// The grid on one thread against the OpenMP grid at each thread count. Each round runs
// every version once (interleaved). Returns 1 if the OpenMP grid's forces or heat rates
// differ from the one-thread grid's by more than 1e-12 of the largest value.
int time_threads(long n_max, int rounds, const std::vector<int> &threads, const char *csv_path,
                 const SimParams &params) {
    FILE *csv = nullptr;
    if (csv_path != nullptr) {
        FILE *probe = std::fopen(csv_path, "r");
        bool fresh = probe == nullptr || std::fgetc(probe) == EOF;
        if (probe != nullptr) {
            std::fclose(probe);
        }
        csv = std::fopen(csv_path, "a");
        if (csv == nullptr) {
            std::fprintf(stderr, "can't write '%s'\n", csv_path);
            return 1;
        }
        if (fresh) {
            std::fprintf(csv, "cpu_model,logical_cpus,proc_bind,schedule,chunk,n,version,threads,"
                              "rounds,seconds_median,seconds_min,seconds_max\n");
        }
    }
    char cpu[256] = "unknown";
    FILE *f = std::fopen("/proc/cpuinfo", "r");
    char line[512];
    while (f != nullptr && std::fgets(line, sizeof line, f) != nullptr) {
        const char *colon = std::strchr(line, ':');
        if (std::strncmp(line, "model name", 10) == 0 && colon != nullptr) {
            std::snprintf(cpu, sizeof cpu, "%s", colon + 2);
            cpu[std::strcspn(cpu, "\n")] = '\0';
            break;
        }
    }
    if (f != nullptr) {
        std::fclose(f);
    }
    const char *bind = std::getenv("OMP_PROC_BIND");

    // The contact loop's schedule: OMP_SCHEDULE's if set, else its own dynamic,64.
    omp_sched_t kind = omp_sched_dynamic;
    int chunk = 64;
    if (contact_schedule_from_env()) {
        omp_get_schedule(&kind, &chunk);
    }
    std::printf("CPU: %s | schedule %s,%d | OMP_PROC_BIND=%s | median of %d interleaved rounds | "
                "grid times include building the grid\n\n",
                cpu, schedule_name(kind), chunk, bind ? bind : "(unset)", rounds);
    std::printf("%8s %12s", "N", "grid 1t s");
    for (int t : threads) {
        std::printf("   omp %2dt s  speedup", t);
    }
    std::printf("\n");
    for (long n = 1000; n <= n_max; n *= 2) {
        Particles base = packed_planet(static_cast<int>(n));
        const std::size_t versions = threads.size() + 1; // 0: one-thread grid
        std::vector<Particles> runs(versions, base);
        std::vector<std::vector<double>> times(versions);
        for (std::size_t v = 0; v < versions; ++v) {
            time_grid(runs[v], params, v == 0 ? 0 : threads[v - 1]); // warm-up
        }
        for (int r = 0; r < rounds; ++r) {
            for (std::size_t v = 0; v < versions; ++v) {
                times[v].push_back(time_grid(runs[v], params, v == 0 ? 0 : threads[v - 1]));
            }
        }
        double f_max = 0.0, q_max = 0.0, f_diff = 0.0, q_diff = 0.0;
        for (std::size_t v = 1; v < versions; ++v) {
            for (std::size_t i = 0; i < base.size(); ++i) {
                const Particles &a = runs[0], &b = runs[v];
                f_max =
                    std::fmax(f_max, std::fabs(a.ax[i]) + std::fabs(a.ay[i]) + std::fabs(a.az[i]));
                q_max = std::fmax(q_max, std::fabs(a.heat_rate[i]));
                f_diff =
                    std::fmax(f_diff, std::fabs(a.ax[i] - b.ax[i]) + std::fabs(a.ay[i] - b.ay[i]) +
                                          std::fabs(a.az[i] - b.az[i]));
                q_diff = std::fmax(q_diff, std::fabs(a.heat_rate[i] - b.heat_rate[i]));
            }
        }
        const double one = median(times[0]);
        std::printf("%8ld %12.6f", n, one);
        for (std::size_t v = 1; v < versions; ++v) {
            double t = median(times[v]);
            std::printf("   %10.6f %7.2fx", t, one / t);
        }
        std::printf("\n");
        for (std::size_t v = 0; csv != nullptr && v < versions; ++v) {
            std::vector<double> sorted = times[v];
            std::sort(sorted.begin(), sorted.end());
            std::fprintf(csv, "\"%s\",%d,%s,%s,%d,%ld,%s,%d,%d,%.6g,%.6g,%.6g\n", cpu,
                         omp_get_num_procs(), bind ? bind : "", schedule_name(kind), chunk, n,
                         v == 0 ? "grid" : "grid_omp", v == 0 ? 1 : threads[v - 1], rounds,
                         median(times[v]), sorted.front(), sorted.back());
        }
        // The grid build on its own: build_cell_list against build_cell_list_omp, with
        // the contact runs' cell size (2 x particle radius 0.065) and table.
        std::vector<std::vector<double>> build(versions);
        std::vector<CellList> grids(versions);
        const std::size_t table = cell_table_size(base.size());
        for (int r = 0; r < rounds; ++r) {
            for (std::size_t v = 0; v < versions; ++v) {
                if (v > 0) {
                    omp_set_num_threads(threads[v - 1]);
                }
                double t = 0.0;
                for (int call = 0; call < 2; ++call) { // as in time_grid: call 1 is timed
                    double t0 = now_seconds();
                    if (v == 0) {
                        build_cell_list(base, 2.0 * 0.065, table, grids[v]);
                    } else {
                        build_cell_list_omp(base, 2.0 * 0.065, table, grids[v]);
                    }
                    t = now_seconds() - t0;
                }
                build[v].push_back(t);
            }
        }
        std::printf("%8s %12.6f", "build", median(build[0]));
        for (std::size_t v = 1; v < versions; ++v) {
            std::printf("   %10.6f %7.2fx", median(build[v]), median(build[0]) / median(build[v]));
        }
        std::printf("\n");
        for (std::size_t v = 0; csv != nullptr && v < versions; ++v) {
            std::vector<double> sorted = build[v];
            std::sort(sorted.begin(), sorted.end());
            std::fprintf(csv, "\"%s\",%d,%s,%s,%d,%ld,%s,%d,%d,%.6g,%.6g,%.6g\n", cpu,
                         omp_get_num_procs(), bind ? bind : "", schedule_name(kind), chunk, n,
                         v == 0 ? "build" : "build_omp", v == 0 ? 1 : threads[v - 1], rounds,
                         median(build[v]), sorted.front(), sorted.back());
        }
        if (!(f_diff <= 1e-12 * f_max) || !(q_diff <= 1e-12 * q_max)) {
            std::fprintf(stderr, "OpenMP grid and one-thread grid disagree at N = %ld\n", n);
            if (csv != nullptr) {
                std::fclose(csv);
            }
            return 1;
        }
    }
    if (csv != nullptr && std::fclose(csv) != 0) {
        std::fprintf(stderr, "writing '%s' failed\n", csv_path);
        return 1;
    }
    return 0;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void print_cpu_model() {
    FILE *f = std::fopen("/proc/cpuinfo", "r");
    char line[512];
    while (f != nullptr && std::fgets(line, sizeof line, f) != nullptr) {
        const char *colon = std::strchr(line, ':');
        if (std::strncmp(line, "model name", 10) == 0 && colon != nullptr) {
            std::printf("CPU:%s", colon + 1);
            break;
        }
    }
    if (f != nullptr) {
        std::fclose(f);
    }
}

} // namespace

int main(int argc, char **argv) {
    long n_arg = 0, rounds_arg = 0;
    if (!parse_arg(argc, argv, 1, 1000, 32000, &n_arg) ||
        !parse_arg(argc, argv, 2, 1, 5, &rounds_arg)) {
        std::fprintf(stderr, "usage: bench_contact [N_max=32000 (>= 1000)] [rounds=5] "
                             "[threads,list [results.csv]]\n");
        return 1;
    }
    const int rounds = static_cast<int>(rounds_arg);
    SimParams params;
    params.dt = 0.002;
    params.contact_enabled = true;
    params.contact_k = 20.0;
    params.contact_c = 0.05;
    if (argc > 3) {
        std::vector<int> threads;
        if (!parse_threads(argv[3], &threads) || argc > 5) {
            std::fprintf(stderr, "usage: bench_contact N_max rounds threads,list [results.csv]\n");
            return 1;
        }
        return time_threads(n_arg, rounds, threads, argc > 4 ? argv[4] : nullptr, params);
    }

    print_cpu_model();
    std::printf("one thread | median of %d interleaved rounds | grid time includes the build\n\n",
                rounds);
    std::printf("%8s %12s %12s %9s %16s %11s %10s\n", "N", "all pairs s", "grid s", "speedup",
                "grid us/particle", "max diff", "touching");
    for (long n = 1000; n <= n_arg; n *= 2) {
        Particles brute = packed_planet(static_cast<int>(n));
        Particles grid = brute;
        time_once(grid, params, true); // warm-up (the grid's arrays get allocated here)
        std::vector<double> tb, tg;
        for (int r = 0; r < rounds; ++r) {
            tb.push_back(time_once(brute, params, false));
            tg.push_back(time_once(grid, params, true));
        }
        // The two must agree (up to summation order), or the timing means nothing: every
        // force component and the heat rate, each relative to its largest value.
        double f_max = 0.0, f_diff = 0.0, q_max = 0.0, q_diff = 0.0;
        std::size_t touching = 0; // particles with a contact force: the timing must have work
        for (std::size_t i = 0; i < brute.size(); ++i) {
            touching += (brute.ax[i] != 0.0 || brute.ay[i] != 0.0 || brute.az[i] != 0.0) ? 1 : 0;
            f_max = std::fmax(f_max, std::fabs(brute.ax[i]));
            f_max = std::fmax(f_max, std::fabs(brute.ay[i]));
            f_max = std::fmax(f_max, std::fabs(brute.az[i]));
            f_diff = std::fmax(f_diff, std::fabs(brute.ax[i] - grid.ax[i]));
            f_diff = std::fmax(f_diff, std::fabs(brute.ay[i] - grid.ay[i]));
            f_diff = std::fmax(f_diff, std::fabs(brute.az[i] - grid.az[i]));
            q_max = std::fmax(q_max, std::fabs(brute.heat_rate[i]));
            q_diff = std::fmax(q_diff, std::fabs(brute.heat_rate[i] - grid.heat_rate[i]));
        }
        double b = median(tb), g = median(tg);
        double rel = f_max > 0.0 ? f_diff / f_max : 0.0;
        double rel_q = q_max > 0.0 ? q_diff / q_max : 0.0;
        std::printf("%8ld %12.5f %12.6f %8.0fx %16.3f %11.1e %10zu\n", n, b, g, b / g,
                    1e6 * g / static_cast<double>(n), std::fmax(rel, rel_q), touching);
        if (!(rel <= 1e-12) || !(rel_q <= 1e-12) || !(q_max > 0.0) || touching < brute.size() / 2) {
            std::fprintf(stderr,
                         "grid and all-pairs contact disagree (or too few contacts) at N = %ld\n",
                         n);
            return 1;
        }
    }
    return 0;
}
