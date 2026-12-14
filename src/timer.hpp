#pragma once

#include <chrono>

// Wall-clock seconds from a fixed but arbitrary start; only differences mean anything.
// Used for all step and force timings instead of omp_get_wtime(): clang's OpenMP
// runtime (libomp) only ticks once per microsecond, so short calls like a 2-particle
// gravity evaluation measured 0 and summed to 0. steady_clock ticks in nanoseconds with
// both gcc and clang, and never jumps backward.
inline double now_seconds() {
    const auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double>(t).count();
}
