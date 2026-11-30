#pragma once

// Physics and run settings shared by every module. Functions take
// `const SimParams &` so adding a field never changes their signatures.
// Units: simulation units with G = 1. Defaults mean "unset", not physical values:
// a run always sets them from its config or test.
struct SimParams {
    double dt = 0.0;              // timestep
    double softening = 0.0;       // gravity softening length (epsilon)
    bool contact_enabled = false; // false = gravity only (e.g. the two-body orbit test)
    double contact_k = 0.0;       // contact spring stiffness
    double contact_c = 0.0;       // contact damping coefficient
    // Barnes-Hut opening angle (--backend bh, #35): a tree node of side s counts as one
    // mass when s < bh_theta * its distance. Unlike the fields above this default is a
    // real value: 0.5 is the usual choice (docs/notes.md has the measured error).
    double bh_theta = 0.5;
    // A run setting, not physics: compute contact on one thread even on the omp and bh
    // backends (--serial-contact). That was the setup before #27, kept so #34 can time
    // the step before and after parallel contact. The forces are the same either way.
    bool serial_contact = false;
};
