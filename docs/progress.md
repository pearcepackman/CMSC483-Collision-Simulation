# Progress log

What we built and when, what each step taught us about parallel computing, and the numbers behind it. Full design reasoning and measurements are in [notes.md](notes.md). Each PR that changes what the simulator can do or measure adds an entry here, with a screenshot (in [media/](media/)) or a plot (in [figures/](figures/)) when there's something to see.

Hardware for every number below: AMD Ryzen 5 7600X (6 cores, 12 threads), AMD Radeon RX 9060 XT (`gfx1200`), Arch Linux, ROCm 7.2.4.

## Goal

Two planets made of particles collide. The same O(N²) gravity runs on three backends (serial, OpenMP, HIP on the GPU), and the live viewer lets you switch between them mid-collision. Before building the viewer we picked its look with a quick browser prototype running a JavaScript port of the same physics.

Still to do: faster GPU kernels (#32 float, #26 tiling, #30 keeping data on the GPU), the glow look (#47), polished videos from the viewer (#49) and the full scaling plots (#34).

## Oct 22: Build, CI and test setup (#1, #39, #40)

CMake presets, GoogleTest, and CI on every pull request: gcc and clang, AddressSanitizer, and ThreadSanitizer. Particles are stored as separate arrays per field (struct of arrays), so the force loop reads contiguous memory on the CPU and gets coalesced loads on the GPU.

We set up the testing rules before writing any parallel code, because parallel bugs often produce output that looks fine. Every backend is compared against one serial reference with relative tolerances, at 1 and 4 threads, and under ThreadSanitizer. We also switched the GPU plan from CUDA to HIP because our GPU is an AMD card. HIP code is almost identical to CUDA.

## Oct 22: Serial reference gravity (#41, #7)

All-pairs gravity in `gravity_serial.cpp`. It's the reference the other backends are checked against, so it is never optimized. It matches hand-computed 2- and 3-body forces to 1e-14, and the tests caught all 19 broken versions we tried on purpose.

## Oct 22: Leapfrog instead of Euler (#8)

Leapfrog costs the same as Euler (one force evaluation per step) but doesn't drift. Over 1,000 orbits its energy error stays at 3.9e-10, while Euler's orbit spirals out to 6 times its starting radius.

![Leapfrog vs Euler](figures/fig_leapfrog_vs_euler.png)

## Oct 22: OpenMP gravity (#42, #19)

One `#pragma omp parallel for` over particles, with `schedule(static)` and `default(none)`. Each thread writes only its own particles' accelerations, so there are no races and no atomics. At N = 10,000 it's 5.9 times faster on 6 threads (98% efficiency), and ThreadSanitizer with Archer finds no races. It does flag a deliberately racy test program, so we know the checker works.

What the thread counts showed: 8 threads is slower than 6, because static scheduling gives every thread the same amount of work and two cores end up running two threads each. 12 threads is no better than 6, since a core's two hardware threads share its floating-point units. An early "123% efficiency" result turned out to be clock-speed noise, so the benchmark now interleaves its runs.

![OpenMP speedup](figures/fig_openmp_speedup.png)

## Oct 27: The simulation program (#43, #14)

`planet_sim` runs built-in scenarios (two-body orbit, figure-eight, random cloud), has a benchmark mode, writes an energy log, and exits with code 2 if anything becomes NaN. First end-to-end OpenMP result: 5,000 particles at 0.077 s per step serial and 0.012 s with 6 threads (6.4 times faster).

## Oct 30: Project proposal (#44)

The proposal and its figures. The collision image below came from an early prototype, not from our C++ code.

![Prototype collision render](figures/fig_collision.png)

## Oct 30: First GPU backend (#51, #24, #25)

A HIP kernel with one GPU thread per particle, in double precision. HIP is an optional build, and CI compiles it in an AMD ROCm container (the CI machines have no GPU). It matches the serial results to 1e-12.

Compared with OpenMP for a whole step, the GPU is slower at 2,000 particles (0.6x), then 1.3 times faster at 10,000 and 2.1 times at 30,000. That's a modest gain, and the reason is precision: this card runs `double` about 13 times slower than `float`. Timing the kernel alone at N = 10,000 gave 25 ms in double and 2.0 ms in float. Small runs lose because launching the kernel and copying data cost more than the math saves.

Review also found a real bug. ROCm lists the CPU's built-in graphics as a second GPU, and if any visible GPU has no compiled code, the runtime aborts the kernel launch. We now build for both chips and pick the device by architecture.

## Oct 30: Live viewer (#52, #45, #48)

`planet_view` is a 3D window (raylib) that runs the same simulation as `planet_sim`. Keys 1, 2 and 3 switch between serial, OpenMP and the GPU while it runs, and the overlay shows ms per step and fps. CI runs it for 60 frames on a virtual screen.

Same 10,000-particle cloud, same moment, three backends:

| Serial: 277 ms/step, 4 fps | OpenMP (12 threads): 47 ms/step, 21 fps | GPU (double): 28 ms/step, 36 fps |
|---|---|---|
| ![serial](media/viewer_10k_serial.png) | ![omp](media/viewer_10k_omp.png) | ![gpu](media/viewer_10k_hip.png) |

5,000 particles on the GPU at 60 fps, collapsing under their own gravity:

![collapse](media/viewer_5k_hip_collapse.png)

The GPU numbers here come from the first, simple kernel. The float and tiled kernels are next.

## Nov 2: Planet generation (#9)

`make_planet()` builds a planet as a ball of particles on a face-centered cubic lattice (the densest regular packing, like stacked oranges), centered on its center of mass, with a small random nudge per particle from a fixed seed. Generation runs once per planet before the simulation starts, so it stays serial.

Review caught a reproducibility bug that matters for comparing backends: the release build (`-march=native`) rounds floating-point math slightly differently, which made the same seed give a different planet in 1,003 of 2,000 particles. Picking lattice points by exact integer distance fixed it; the two builds now agree to 1e-16.

For 2,000 particles in a unit ball, particles can be up to about 0.0688 in radius before neighbors overlap by more than 10% of a particle radius; past that, `make_planet` stops with an error instead of building a planet that would blow apart on the first step. Nothing renders planets yet; the first pictures come with frame output (#10) and the render script (#11).

## Nov 2: Frame output (#10)

`planet_sim --out <dir>` now saves the particle positions every `--output-every` steps, one CSV file per frame (`frame_00000.csv`, `frame_00001.csv`, ...), next to the energy log. Each row is a particle id, its position and which planet it came from, written with enough digits to read back the exact same numbers. A frame is about 68 bytes per particle, so a 2,000-particle run writes 136 KB per frame. Writing happens on one thread between steps, so it costs time only on the steps that output a frame. The render script (#11) turns these into a video.

## Nov 3: Frames to video (#11)

`scripts/render.py frames/<run> -o run.mp4` turns a run's frames into an MP4, one image per frame, colored by planet. It's a quick-look tool for checking runs; the polished videos will come from the viewer (#49). The camera stays fixed for the whole video and ignores the few particles that fly far away, so the planets don't shrink to a dot. CI renders a short real run on every PR and uploads the video.

The first planets we can see: two generated planets of 2,000 particles each, moving toward each other. This still is `frame_00006.csv` (t = 0.6), from rendering the run's first 7 frames on their own, so the camera box fits the two planets instead of the whole 121-frame run:

![two planets](media/render_two_planets.png)

Contact forces don't exist yet (#12), so in the rest of this video both planets collapse under their own gravity and spray particles outward instead of colliding. That's the expected result without contact. M1 is done with this entry.

## Nov 5: Contact forces (#12)

Particles that overlap now push apart with a spring and lose energy through a damper. For an overlap `δ`, the force is `k·δ − c·v_n` along the line between the two centers, where `v_n` is the relative speed along that line (negative while they approach). This version checks every pair, so it is O(N²) like gravity. The uniform grid (#23) will check only nearby particles.

The loop has the same shape as the reference gravity: each particle adds up the pushes from all the others, so every pair is computed twice. That doubles the arithmetic, but the two sides see exactly negated inputs, so the pair forces cancel bit for bit. A parallel version can also give each thread its own particles, so no two threads ever write to the same particle.

The force is not clamped, so near the end of a damped contact the damper can briefly pull the two particles back together. In the bounce below that pull reaches about 28% of the peak push. This is the standard spring-dashpot model, and the formula that picks `c` for a target bounciness assumes it.

In a head-on bounce of two particles with gravity on, the energy after the bounce matches the energy before to within 1.2e-5 of the starting kinetic energy when there is no damping, and within 3e-6 at smaller timesteps. The error doesn't shrink smoothly as the step gets smaller, because it depends on where the steps land relative to the moment of first touch. With damping set for a restitution of 0.5, the bounce loses 88% of the starting kinetic energy, against 87.5% predicted. That is 75% of the kinetic energy at impact, which gravity raised on the way in. There is no video yet. Planets that hold their shape also need the relaxation phase (#15) and a scenario that turns contact on (#13).

## Nov 7: Scenario files (#13)

A run can now be described in a text file instead of code: `planet_sim --config configs/head_on.cfg`. Each line is `key = value`, and planets are numbered (`planet0.radius = 1.0`). A misspelled or repeated key, a bad number, a planet missing a required value, or a planet that can't be built (say, particles too big for it) stops the run with the file name, the line or planet, and the reason, so a typo can't quietly run the wrong simulation or crash it. Command-line flags like `--steps` still override the file.

There are two files. `head_on.cfg` has two planets of 2,000 particles, for the first collision video (#18). They start at half their escape speed, and gravity speeds them up to about 92% of it by the time they touch. `smoke.cfg` is a 500-particle version that collides within 200 steps, for the CI smoke test (#17).

The smoke run is a small example of when threads don't pay off. Its 200 steps take 0.18 s serial, 0.10 to 0.12 s with OpenMP on 4 threads, and 1.06 to 1.25 s on all 22 threads, about 6x slower than serial. With 500 particles, each of 22 threads gets about 23 particles per step, so starting and joining the threads every step costs more than the work they split. Only gravity is parallel so far, and contact still runs serially.

Running them showed a gap in the energy log. In the first 300 steps of the head-on run, kinetic plus gravitational energy rose twice, by 0.065 and 0.026. Adding the energy stored in compressed contact springs, computed from the frames, removes both rises: that total only falls, from -5.366 to -5.498. The planets aren't relaxed yet (#15), so they sag under their own gravity and spring back, and `energy.csv` doesn't count spring energy yet.

## Nov 18: Planet relaxation (#15)

Before the impact, each planet now settles on its own into a stable ball. The planet takes normal steps with every velocity slowed a little after each one, like moving through syrup, until it has stayed nearly still for about the time a particle needs to cross it. Stopping at the first quiet moment doesn't work: a fresh planet sags under its own gravity and bounces back, and it is briefly still at the bottom of every bounce.

The two head-on planets settle in about 866 steps each and shrink by 3%. This fixes the energy rises found with the scenario files. In the first 300 steps of the head-on run, kinetic plus gravitational energy used to jump by 0.065 and 0.026 as the unrelaxed planets bounced. Now the largest rise is 2e-6.

Relaxation is the same O(N²) force loop as the main run, so it costs real time: about a minute (53 s and 61 s in two runs) for the two 2,000-particle planets on 22 threads. On the small smoke planets, 22 threads are again much slower than serial, because each thread gets only about 11 particles.

## Nov 19: First collision video and energy plot (#18)

The head-on scenario (`configs/head_on.cfg`, two relaxed planets of 2,000 particles each) now runs from start to finish. The planets fall toward each other, touch at about t = 2.4, and merge into one body that is nearly at rest by t = 10. The video isn't committed; it is linked in the PR. The left still is from rendering frames 0 to 52 on their own, the right one is the last frame of the full video:

| t = 2.6, just after contact | t = 10, merged |
|---|---|
| ![impact](media/render_head_on_impact.png) | ![merged](media/render_head_on_merged.png) |

`scripts/plot_energy.py` turns a run's `energy.csv` into the plot below and prints the total change and the largest rise of the total between two rows of the log. Gravity speeds the planets up from a kinetic energy of 0.5 to 1.89 at contact. After that the logged total falls by 2.52, which is 46% of the starting total of -5.53, as the contact dampers turn motion into heat, and the merged body ends with a kinetic energy of 0.0013.

![Head-on energy](figures/fig_head_on_energy.png)

The logged total does rise once, by 0.028 between steps 1250 and 1275, as the two planets push back off each other. This is the gap in the log found with the scenario files: `energy.csv` doesn't count the energy held in compressed contact springs. Computed from the frames, the springs held 0.33 at step 1250 and 0.12 at step 1275. With that energy added, the total never rises by more than 5e-7 between any two of the 201 frames, and those tiny rises all come before contact. Adding spring energy to the log is #59.

The run took 444 s for 5,000 steps (0.089 s per step) on 22 threads with the dev build, plus about a minute of relaxation, and rendering its 201 frames took 26 s. Gravity runs on all threads, but contact is still the serial all-pairs version, so this time is not a scaling result. The contact grid (#23) comes next.

## Nov 19: Contact heat (#46)

The energy the contact dampers remove now goes somewhere: each particle stores it as heat. When two particles are pressed together and moving, the damper's power is split half to each, and the energy log has a new `heat` column. Its `total` is now kinetic + potential + heat, so instead of falling during a collision it should stay flat, which is a much stronger check than "never rises". The heat will also drive the white-hot impact coloring in the viewer (#47).

The same head-on run as above, now with heat. The motion is exactly the same; only the bookkeeping changed. Heat (yellow) climbs to 2.48 while kinetic energy drops, and the total goes from -5.53 to -5.57 instead of to -8.05. The dip of 0.33 at t = 2.5 is the energy held in compressed contact springs, which the log doesn't count yet (#59):

![Head-on energy with heat](figures/fig_head_on_heat.png)

Getting the heat right took one correction. The damper's strength is computed from the velocities halfway through a step, but by the time it has acted, those velocities have already shrunk. Booking the plain `c·vn²·dt` counted about 10% too much heat at the head-on settings. Multiplying by `1 − c·dt/(2·m_eff)` fixes that: in a two-particle bounce, kinetic + potential + heat afterwards matches the start to 1e-5 of the starting kinetic energy, against 2.7e-3 without it. In the head-on run, heat accounts for 98.7% of the energy the dampers removed.

For the parallel versions of contact (#23, #27), each particle's heating rate is written only by the loop iteration that handles that particle, so threads can split the particles without ever writing to the same memory, the same way as for the forces.

## Nov 19: Grid contact (#23)

Contact used to check every pair of particles, so its cost grew with N²: doubling the particles made it 4 times slower. But particles only touch their close neighbors. Now space is cut into small cubes, each about one particle across, and every particle only checks the particles in its own cube and the 26 around it. That makes contact grow with N instead.

Timed on one thread, on planets where every particle touches its neighbors, the grid is 2 times faster at 1,000 particles and 33 times faster at 32,000 (0.072 s instead of 2.38 s per contact step). The two versions give the same forces to about 4e-16:

![Contact: all pairs vs grid](figures/fig_contact_grid.png)

This also matters for parallel computing. Before, gravity ran on all threads but contact checked every pair on one thread, and Amdahl's law says the part that stays serial ends up setting the speed. The grid shrinks that serial part from O(N²) to O(N). The next step (#27) splits it across threads too. Each particle still adds up its own forces from all its neighbors, so threads can share out the particles without ever writing to the same memory. The grid version does have two limits we found in review: one much larger particle makes every cube large and slow (#62), and particles aren't stored in cube order, so the cost per particle creeps up from 1.4 to 2.2 µs as the arrays outgrow the cache.

We'll measure the full head-on run before and after with the benchmark harness (#20).

## Nov 20: Every energy counted, and a real collision in CI (#59, #16, #17)

The energy log now also counts the energy stored in squeezed contact springs. Before, the total dipped by 0.33 in the middle of the head-on impact, which made the log useless as a pass/fail check on collisions. Now kinetic + gravity + springs + heat holds through the whole collision: it never gets more than 1.6e-6 above where it started, and it ends 0.032 (0.57%) below, which is the small share of the dampers' work the heat bookkeeping misses.

![Head-on energy, every term counted](figures/fig_head_on_energy_complete.png)

New tests check that momentum and angular momentum survive a collision (to about 1e-15 of their size; an off-center hit makes the merged planets spin, and the spin is kept), that the total never climbs, and that the same run gives exactly the same numbers twice, and with 1 or 4 OpenMP threads.

CI now runs a small collision on every pull request and fails if anything becomes NaN or the energy total moves more than twice what we measured. The old smoke setup turned out to stop 10 steps before the planets touched, so it now runs 600 steps instead of 200. We checked the check: doubling the spring energy, or not booking heat, both make it fail.

## Nov 20: Fast GPU forces (#26, #32, #66)

The GPU now does the whole force step in one kernel: gravity, contact and heat. It computes in single precision (float) by default, with double still available as the exact reference. On the head-on collision it went from barely beating OpenMP to 9.4 times faster than OpenMP and 48 times faster than serial.

| ms per step | Serial | OpenMP, 6 threads | GPU before | GPU now |
|---|---|---|---|---|
| head-on, 4,000 particles | 52.5 | 10.3 | 9.0 | 1.1 |
| cloud, 50,000 particles | 7,198 | 1,271 | 564 | 29 |

Three changes, measured one at a time. Float was the big one, 15 to 20 times faster, because this gaming card has far less hardware for 64-bit math than for 32-bit. Moving contact into the GPU kernel took the head-on step from 3.7 to 1.1 ms: contact had been running on one CPU thread and was most of the step, which is Amdahl's law. Tiling through shared memory, the classic N-body optimization, made no measurable difference, because the card's caches already serve the repeated reads.

Float has one trap. Far from the origin, float positions are too coarse for the tiny overlaps contact depends on, and some contact forces came out 44% wrong. We store each position as two floats, a main part and a small correction, which keeps the separation between two particles nearly as accurate as double. Over the whole head-on run, float conserves energy as well as double does.

| 50,000 particles on the GPU, 35 fps | Head-on collision on the GPU, 60 fps |
|---|---|
| ![50k](media/viewer_50k_gpu_float.png) | ![impact](media/viewer_head_on_impact_gpu.png) |

## Nov 20: Layered planets (#50)

Planets can now have an iron core inside a rock mantle, like the planets in the giant-impact papers. Every particle stays the same size and the core particles are 2.5 times heavier, so the core of a 2,000-particle planet holds 32% of its mass, about the same as Earth's. After relaxation the core stays in the middle. Each particle also records its material, and the frame files now hold velocities, mass, material and heat too, so the impact analysis (#67) and the replay (#49) can use them. The viewer's material coloring comes with the glow look (#47).

## Nov 21: The glow look (#47)

The viewer now looks like the giant-impact simulations it is modeled on. Particles are soft glowing dots whose light adds up, drawn at their real size, so dense regions glow brighter and debris stays faint at any zoom. The default coloring shows heat on top of material: cold planets show their iron cores inside their rock mantles, and particles glow from dark red to white as collisions heat them. We also added the destruction run, `configs/smash.cfg`: a quarter-mass planet hitting at three times escape speed.

| Before impact (material): iron cores in rock mantles | t = 0.9, impact (heat) | t = 3.0, the debris jet (heat) |
|---|---|---|
| ![layers](media/viewer_smash_layers_material.png) | ![impact](media/viewer_smash_impact_heat.png) | ![debris](media/viewer_smash_debris_heat.png) |

All three are the live viewer on the GPU at 60 fps (10,000 particles, 2.8 to 3.5 ms per step). Three details mattered. The picture is built in a texture with floating-point channels, because in ordinary 8-bit channels the many overlapping particles in a cold planet's core added up to white, which in this coloring means white-hot. Brightness is compressed in a way that keeps each color's hue, which is what lets the orange planet's core stay visible. And hot particles give off more light than cold ones, so the hottest flying debris glows white instead of a dull gray. Drawing 50,000 particles costs about 3 ms a frame, so the frame rate is set by the physics, not the drawing.


## Nov 23: Where the mass goes (#67)

The giant-impact papers don't stop at the video: they report how much of the mass ended up in the final planet, in an orbiting disk that could form a moon, or flying off into space. `scripts/analyze_impact.py` now does that for any run. It finds the largest remnant, follows every other particle's orbit around it, and splits the result by material and by which planet it came from. It also prints a predicted moon mass from the disk.

![Mass fractions over time in the smash run](figures/fig_impact_smash.png)

The smash run is a hit-and-run. The impactor (20% of the mass, green before t = 0.5 because it is on course to hit) strikes at t = 0.5. By the end 65.4% of the mass is in the remnant, 26.9% escapes (three quarters of the impactor and 15% of the target), and 7.7% is still falling back. Almost nothing is left in orbit, so no moon. The stripped mass is mostly rock, so the remnant ends up 41.4% iron against 32.4% for the two planets at the start, the same way the papers explain iron-rich planets like Mercury. The gentle head-on merger comes out at 99.95% remnant, a check that the method doesn't invent debris. Analyzing a 10,000-particle frame takes about half a second, and the plot above, 51 frames, 20 seconds. The Theia-style run (#33) is the one meant to leave a disk; its numbers go in the same table in docs/notes.md.

## Nov 23: Replay and video export (#49)

![The smash replayed from its recorded frames and exported as a video](media/viewer_smash_replay.gif)

The viewer can now play back a recorded run instead of simulating it, and export the playback as a video. The smash run saves only 101 frames, which would play as a jerky 1.7-second flip-book. Replay fills in the moments between saved frames from each particle's position and velocity at both ends, so it plays as smooth slow motion. During the impact the filled-in positions are within 0.4 of a particle spacing of where the simulation really put them. This matters for parallel computing because the simulation and the picture no longer have to run at the same speed: a run too big to watch live (100,000 particles, or a slow CPU backend) can be computed once and then watched smoothly, and reading a 100,000-particle frame takes 63 ms. The GIF above is the smash exported at 1280x720 (201 images in 14.8 s) and shrunk for the README.

## Nov 27: Media for the presentation

Two more GIFs for the README and the slides, both exported from the replay of the smash run: the impact colored by material, and the first flat-square look next to the current glow look. The full-quality videos for the talk are 10-second 1080p60 exports in heat and material colors. They are not committed (video files stay out of git), but they come from these commands on any machine with the repo and a GPU build:

```bash
./build/demo/planet_sim --config configs/smash.cfg --backend hip --out frames/smash
./build/demo/planet_view --replay frames/smash --export out/heat --size 1920x1080 --fps 60 --speed 0.4 --orbit 60
./build/demo/planet_view --replay frames/smash --export out/material --size 1920x1080 --fps 60 --speed 0.4 --orbit 60 --color material
.venv/bin/python scripts/make_video.py out/heat smash_heat_1080p60.mp4 --fps 60
.venv/bin/python scripts/make_video.py out/material smash_material_1080p60.mp4 --fps 60
```

Each export is 601 images and takes about 75 s on the RX 9060 XT. The before/after GIF is two 640x360 exports at speed 0.6 (one with `--color plain --no-bloom`) put side by side with ffmpeg's `hstack` filter.

## Nov 29: Benchmark harness (#20)

Every speedup plot in the talk now comes from one script, `scripts/bench.py`. It runs `planet_sim --bench` for every combination of backend, particle count, thread count and schedule, repeats the whole set a few times in rounds, and writes one row per run to a CSV with the machine it ran on: CPU model, core count, GPU, which build of `planet_sim`, git commit. A second command turns the CSV into plots. So every number can be traced to a run, and anyone can rerun it.

The first sweep ran on Kyle's laptop (an Intel Core Ultra 7 155H, under WSL): 105 runs of the gravity-only cloud from 1,000 to 16,000 particles in about 3 minutes. Gravity checks every pair, so the time per step goes up about 4x each time N doubles:

![Time per step against N](figures/fig_bench_time_vs_n.png)

The speedup is the interesting part, because it's poor. 2 threads are 1.91 times faster than one at 16,000 particles (95% efficiency), but 16 threads only reach 6.0 times (38%), while Pearce's 6-core Ryzen reached 98% efficiency on 6 threads (#19). At 1,000 particles, 22 threads are even 1.8 times slower than one thread:

![OpenMP speedup and efficiency](figures/fig_bench_speedup.png)

We think the laptop's chip is the main reason, but we haven't tested it directly. It mixes 6 fast cores with 10 slower efficiency cores, and the gravity loop splits the particles evenly across threads (`schedule(static)`), so the threads on slow cores finish last and everyone waits for them. WSL also hides the real core layout. For the slow 22-thread runs at small N, the cost of starting and syncing that many threads and the threads competing for WSL's 11 "cores" are both possible; we haven't separated them. This is a lesson about measuring parallel speedup: the same code scales almost perfectly on one machine and poorly on another, which is why the harness records the hardware with every row. The final scaling plots (#34) will come from Pearce's PC, and the scheduling study in #35 can check whether a dynamic schedule helps on chips like this one.

## Nov 29: Contact on threads (#27)

Contact is now parallel too. Before, `--backend omp` ran gravity on all threads but contact on one, so the more threads we added, the more of each step was contact waiting on a single core (Amdahl's law). Now `--backend omp` splits contact across threads as well, and `--backend serial` stays one thread for the whole step, so the two are a fair comparison.

Each particle's cell is found on threads, and each thread computes the contact forces for its share of the particles. As with gravity, each particle adds up its own neighbors, so no two threads write the same particle and nothing needs locks. The threaded results are identical to the one-thread grid, and ThreadSanitizer finds no data races. We tried sorting the particles into cells on threads too, but combining every thread's counts cost more than the sort itself, so that part stays on one thread; it is about 5% of the threaded contact time.

We also copy the particles into cell order before the loop, so a particle's neighbors sit next to each other in memory. On one thread that alone makes contact 1.3 times faster at 64,000 particles.

On Kyle's laptop the threaded contact reaches about 13 times the one-thread speed at 64,000 particles on 16 threads. We compared four ways of handing out the particles to threads. With 4 threads or fewer they all perform the same. At 8 and 16 threads, handing out chunks of 64 particles as threads become free (`dynamic,64`, now the default) or in shrinking chunks (`guided`) takes 1.2 to 1.4 times less time than splitting the particles evenly up front (`static`) at 64,000 particles. Cells hold uneven numbers of particles and this laptop mixes fast and slow cores, so with an even split the slowest thread holds everyone up. Every line is measured against the same one-thread time; the curves start a little above "ideal" because of the cell-order copy:

![Grid contact speedup by schedule](figures/fig_contact_omp_schedules.png)

A mistake in our first measurement is worth knowing about. The benchmark switched between thread counts on every call, and OpenMP has to reshape its team of threads each time, which cost up to 4 ms per call and made 16 threads look like 6 to 9 times instead of 10 to 13. Real runs keep one thread count, so the benchmark now times each call right after one with the same count. 22 threads are still much slower than 16, the same as for gravity on this machine (#20). The final scaling numbers will come from Pearce's PC (#34).

## Nov 29: A Moon-forming impact and a hit-and-run (#33)

Two new scenarios add more kinds of giant impacts: `theia.cfg`, the setup of the Moon-forming impact studies, and `grazing.cfg`, a hit-and-run. With `head_on.cfg` (two planets merge) and `smash.cfg` (an impactor is destroyed), the four configs cover the main outcomes. A small script, `scripts/impact_setup.py`, turns "this speed and this angle at the moment they touch" into starting positions and velocities, so the setups are exact and easy to change.

In the Theia run, a planet a tenth of the target's mass hits it at 45 degrees and the mutual escape speed. The impactor (orange) wraps around the target and throws material out:

| t = 4 | t = 15 |
|---|---|
| ![Theia impact at t = 4](media/render_theia_t4.png) | ![Theia impact at t = 15](media/render_theia_t15.png) |

The impact analysis (#67) shows where the mass ends up: 97.5% in the merged planet and 2.0% in a disk orbiting it, enough for a moon of about 0.8% of the planet's mass by the usual estimate (the real Moon is 1.2% of Earth's). The disk is 96% impactor material and only 4.4% iron, because the impactor's iron core sinks into the planet, which is what the giant-impact papers find too. At 0.9 times escape speed the disk was only 0.8%, and in Pearce's earlier trial at about 1.1 times (on the GPU, a slightly different setup) the impactor didn't stay: it flew on as a long arm of debris. The disk settles after about t = 12. Fractions of the total mass from the analysis at each time (before contact at t = 2.3, the incoming impactor counts as "falling back" or "escaping" because it isn't part of the planet yet):

| t | 2 (before contact) | 3 | 4 | 8 | 12 | 15 |
|---|---|---|---|---|---|---|
| merged planet | 90.9% | 93.6% | 93.5% | 96.0% | 97.3% | 97.5% |
| disk | 0.06% | 2.4% | 3.4% | 2.3% | 2.0% | 2.0% |
| falling back | 6.3% | 2.5% | 2.8% | 1.4% | 0.45% | 0.20% |
| escaping | 2.8% | 1.4% | 0.39% | 0.25% | 0.26% | 0.27% |

In the grazing run, two equal planets meet at 60 degrees, a little faster than escape speed, so only their edges overlap. They scrape past, swap about 1% of their mass and separate for good:

![Grazing hit-and-run at t = 5](media/render_grazing_t5.png)

Each run took 12 to 15 minutes on 16 laptop threads. The videos of both come from the viewer on Pearce's GPU (#49).

## Nov 30: Barnes-Hut tree gravity (#35)

All-pairs gravity checks every pair, so doubling the particles makes it 4 times slower. Barnes-Hut groups far-away particles into a tree (an octree: space cut into cubes, and cubes into 8 smaller cubes) and lets a far group pull like one particle at its center of mass. Each particle then needs about log N interactions instead of N. The cost is a small error that a setting θ controls: at θ = 0.5, the usual choice, a typical particle's force is off by 0.2 to 0.4%. With θ = 0 it opens every group and gives the exact all-pairs answer, which is how the tests check it. It is a new backend, `--backend bh`, running on OpenMP threads.

The payoff is large. On 16 threads, Barnes-Hut is faster than all-pairs at every size we measured and 27 times faster at 128,000 particles (0.25 s per step against 6.75 s). Even on one thread it catches all-pairs on 16 threads at 16,000 particles and is 4 times faster at 128,000: a better algorithm beats 16 threads.

![Barnes-Hut vs all-pairs](figures/fig_bh_crossover.png)

Barnes-Hut is also a different kind of loop to parallelize. In all-pairs every particle does the same work, but in the tree walk a particle in a dense region opens many more cubes than one in empty space. To see what that does, we timed a dense ball of particles inside a sparse halo with four ways of handing out particles to threads. Splitting them evenly up front (`static`) gives the threads that get the dense ball most of the work while the others wait. Handing out chunks of 64 as threads become free (`dynamic,64`, now Barnes-Hut's default) takes about 1.4 times less time on 4 to 16 threads:

![Barnes-Hut by schedule on the clustered workload](figures/fig_bh_schedules_clustered.png)

The all-pairs loop on the same particles barely cares (the schedules are within 7% of each other on 16 threads), because its work is even, so it stays `static`:

![All-pairs by schedule on the clustered workload](figures/fig_omp_schedules_clustered.png)

These are laptop numbers (Core Ultra 7 155H); the GPU comparison comes from Pearce's PC (#34).

## Nov 30: Scaling runs and Amdahl's law in practice (#34)

These are the graphs for the talk, from one script (`scripts/scaling_runs.py`) that runs the same three sweeps on any machine. This entry is Kyle's laptop; Pearce's PC with the GPU comes next.

Time per step against particle count, from 1,000 to 100,000. All-pairs gravity grows 4 times per doubling of N, on one thread or sixteen; threads only move the line down, by about 6x. Barnes-Hut changes the slope instead, and at 100,000 particles it takes 0.17 s per step against 3.84 s for all pairs on the same 16 threads and 24.8 s serial:

![Time per step against N](figures/fig_scaling_time_vs_n.png)

Strong scaling (the same problem on more threads): 1.9x on 2 threads, 3.1 to 3.3x on 4, and 6.2 to 6.4x on 16, where efficiency is down to 40%. 22 threads is no faster than 16. Fitting Amdahl's law to these curves gives a "serial fraction" of 10%, but the gravity loop has almost no serial code. On this laptop the 10% comes mostly from the chip, which mixes fast and slow cores, so it describes the machine more than the program. Pearce's 6 equal cores should show the difference:

![OpenMP speedup and efficiency with the Amdahl fit](figures/fig_scaling_speedup.png)

Amdahl's law in practice. planet_sim now times gravity and contact separately in every step, and `--serial-contact` puts contact back on one thread, as before #27. On the head-on collision's 4,000 particles, contact is only 7.8% of a serial step. Make gravity 5.6 times faster with 16 threads and the same one-thread contact becomes 36.5% of the step; make it 24 times faster with Barnes-Hut and contact is 71.5%. Putting contact on threads too makes the whole step 1.48 times faster for all pairs and 2.66 times faster for Barnes-Hut:

![Where the step time goes](figures/fig_step_breakdown.png)

## Nov 30: Final scaling results on the GPU machine (#34, #35)

The final graphs for the talk, measured on Pearce's PC (Ryzen 5 7600X and RX 9060 XT) with 3 repeats of every run. Every point now shows the mean with the standard deviation as an error bar, as the course asks.

![Time per step against N on every backend](figures/fig_pc_time_vs_n.png)

From 1,000 to 100,000 particles, all-pairs gravity grows as N²: double N and the time goes up four times. The GPU in single precision is 216 times faster than one CPU core at 64,000 particles. Barnes-Hut, which groups far-away particles, beats all pairs on the same 6 cores by 26 times at 100,000.

![OpenMP strong scaling with the Amdahl fit](figures/fig_pc_speedup.png)

OpenMP is 100% efficient up to one thread per core (6.09x on 6 cores), and the second hardware thread on each core adds nothing. The Amdahl fit puts the serial part at 2.5%, against 10% on Kyle's laptop with its mixed fast and slow cores.

![Where the step time goes](figures/fig_pc_breakdown.png)

Amdahl's law in our own program: with contact left on one thread, it takes 24% of an OpenMP step and 52% of a Barnes-Hut step. Threading it made those steps 1.3 and 1.8 times faster. The GPU does the whole step, contact included, in under a millisecond.

![Barnes-Hut on the CPU against all pairs on the GPU](figures/fig_pc_crossover.png)

Better algorithm or better hardware? Barnes-Hut on 6 CPU cores only beats the GPU at 1,000 particles. Its gap to the GPU shrinks as N grows (1.5x at 128,000), so the tree would win somewhere past a million particles, if the trend holds.
