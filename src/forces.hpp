#pragma once

#include "gravity.hpp"
#include "params.hpp"
#include "particles.hpp"

// All forces for one evaluation, in a fixed order: gravity on the chosen backend
// (overwrites ax/ay/az), then contact if enabled (adds to ax/ay/az, sets heat_rate).
// The hip backend does both in one GPU kernel (compute_forces_hip).
void compute_accelerations(Particles &p, const SimParams &params, Backend backend);

// True if compute_accelerations splits contact across OpenMP threads: on the omp and bh
// backends (#27), unless params.serial_contact asks for one thread.
bool contact_on_threads(Backend backend, const SimParams &params);

// Wall time spent in gravity and in contact (with heat_rate) by compute_accelerations,
// summed over every call since the last reset_force_times(). run_simulation reports
// them for --bench (#34: where a step's time goes, Amdahl's law in practice). The hip
// backend computes both in one kernel (#66), so all of its time counts as gravity.
struct ForceTimes {
    double gravity = 0.0;
    double contact = 0.0;
};
void reset_force_times();
ForceTimes force_times();
