#pragma once

#include <string>

#include "params.hpp"
#include "particles.hpp"

// Which implementation computes gravity. Every backend takes the same inputs and
// produces the same outputs (within floating-point tolerance).
// BACKEND_BH is Barnes-Hut tree gravity (#35): approximate, within the tolerance set by
// params.bh_theta (docs/notes.md), so it is compared with a tolerance, not like the others.
enum Backend : int { BACKEND_SERIAL, BACKEND_OMP, BACKEND_HIP, BACKEND_BH };

const char *backend_name(Backend b); // "serial", "omp", "hip" or "bh"

// Parses a backend name (exact, case-sensitive). Returns false and leaves *out
// untouched if the name is unknown or null.
bool backend_from_name(const char *name, Backend *out);

// True if this build includes the backend: serial and OpenMP always, HIP only when
// built with ENABLE_HIP (the `hip` preset). Barnes-Hut always.
bool backend_available(Backend b);

// Gravity on the chosen backend. Overwrites ax/ay/az.
void compute_gravity(Particles &p, const SimParams &params, Backend b);

// Reference all-pairs gravity with softening (G = 1). Overwrites ax/ay/az:
//   a_i = sum_{j != i} m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)
// Every other backend is tested against this one. Softening must be > 0 if two
// particles can sit at the same position (eps = 0 there divides by zero -> NaN).
void compute_gravity_serial(Particles &p, const SimParams &params);

// OpenMP all-pairs gravity. Overwrites ax/ay/az.
void compute_gravity_omp(Particles &p, const SimParams &params);

// Barnes-Hut tree gravity on OpenMP threads (src/gravity_bh.cpp, #35). Overwrites
// ax/ay/az. A node of side s whose center of mass is d away counts as one mass when
// s < params.bh_theta * d; bh_theta = 0 gives the exact all-pairs sum (summed in a
// different order from serial). Same softened formula as compute_gravity_serial. The
// octree is built on one thread each call and kept between calls, so call it from one
// thread at a time; the force walk is split across threads, each writing only its own
// particles. Schedule: OMP_SCHEDULE's when set (schedule(runtime)), otherwise the
// default measured in docs/notes.md.
void compute_gravity_bh(Particles &p, const SimParams &params);

// True if OMP_SCHEDULE is set and not empty. Then compute_gravity_omp and
// compute_gravity_bh use schedule(runtime), so bench.py --schedules can compare
// schedules (#35); otherwise each uses its own default (static for all pairs, where
// every particle does the same work).
bool omp_schedule_from_env();

// Which GPU to run on, as a pure function so it can be tested without a GPU. Among
// `count` devices, the one with the most compute units whose architecture is in
// `built_archs` (comma-separated, e.g. "gfx1200,gfx1036": the GPUs the kernel was
// compiled for). archs[i] may carry feature flags ("gfx1200:xnack-"); only the part
// before ':' must match a listed name exactly. Returns -1 if no device qualifies.
int pick_gpu(int count, const int *compute_units, const char *const *archs,
             const char *built_archs);

// ---- HIP backend: src/gravity_hip.hip, only built with ENABLE_HIP (SIM_HAVE_HIP) ----

// Picks the GPU with pick_gpu() among the visible devices (HIP_VISIBLE_DEVICES is
// respected), so a discrete card wins over a CPU's integrated GPU, and a GPU the kernel
// wasn't compiled for is never chosen. Returns false if there is no usable GPU. *info
// gets the device description, or the error. Safe to call more than once.
bool hip_init(std::string *info);

// GPU precision for the hip backend: float (the default, fast) or double (the reference,
// matches serial to ~1e-12). A plain global setting, like the chosen device; tests set
// and restore it. Relaxation (relax_planet) always uses double.
void hip_set_double(bool use_double);
bool hip_uses_double();

// All-pairs gravity on the GPU, in the precision above, tiled through shared memory.
// Same formula as serial; in double it also sums in the same order. Overwrites
// ax/ay/az. Copies the particles to the GPU and the accelerations back on every call.
// Calls hip_init if needed; aborts on any HIP error.
void compute_gravity_hip(Particles &p, const SimParams &params);

// The hip backend's whole force step in one kernel: gravity plus, when
// params.contact_enabled, contact forces and heat_rate with compute_contact_bruteforce's
// rules. Overwrites ax/ay/az and heat_rate (0 with contact off). compute_accelerations
// uses this for BACKEND_HIP instead of gravity + CPU contact.
void compute_forces_hip(Particles &p, const SimParams &params);

// Frees the GPU buffers compute_gravity_hip and compute_forces_hip keep between calls.
void hip_release();

// Total gravitational potential energy, softened to match the forces above:
//   U = -sum_{i<j} m_i m_j / sqrt(|r_j - r_i|^2 + eps^2)
// O(N^2) and serial, so log it occasionally, not every step. With eps = 0, two
// particles at the same position give -inf.
double potential_energy(const Particles &p, const SimParams &params);
