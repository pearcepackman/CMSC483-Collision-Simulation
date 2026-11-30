#include "forces.hpp"

#include <omp.h>

#include "contact.hpp"

namespace {

// The running totals behind force_times(). compute_accelerations is only ever called
// from one thread at a time (the OpenMP loops are inside it), so plain doubles do.
ForceTimes g_times;

} // namespace

void reset_force_times() {
    g_times = ForceTimes();
}

ForceTimes force_times() {
    return g_times;
}

bool contact_on_threads(Backend backend, const SimParams &params) {
    return (backend == BACKEND_OMP || backend == BACKEND_BH) && !params.serial_contact;
}

void compute_accelerations(Particles &p, const SimParams &params, Backend backend) {
    const double t0 = omp_get_wtime();
#ifdef SIM_HAVE_HIP
    if (backend == BACKEND_HIP) {
        // One GPU kernel does gravity, contact and heat_rate (#66): the all-pairs loop
        // already visits every pair, so contact costs almost nothing there, and nothing
        // is left running on one CPU thread.
        compute_forces_hip(p, params);
        g_times.gravity += omp_get_wtime() - t0;
        return;
    }
#endif
    compute_gravity(p, params, backend);
    const double t1 = omp_get_wtime();
    g_times.gravity += t1 - t0;
    if (params.contact_enabled) {
        // Also sets heat_rate. The omp backend splits contact across threads too (#27), so
        // "serial" stays one thread for the whole step and "omp" parallelizes all of it.
        if (contact_on_threads(backend, params)) {
            compute_contact_grid_omp(p, params);
        } else {
            compute_contact_grid(p, params);
        }
        g_times.contact += omp_get_wtime() - t1;
    } else {
        for (std::size_t i = 0; i < p.size(); ++i) {
            p.heat_rate[i] = 0.0; // only contact heats, so no stale rate from earlier
        }
    }
}
