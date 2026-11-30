# Planet Collision Simulator

[![CI](https://github.com/pearcepackman/CMSC483-Collision-Simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/pearcepackman/CMSC483-Collision-Simulation/actions/workflows/ci.yml)

Two planets, each a ball of thousands of particles, collide in a simulation that runs serially, on CPU threads with OpenMP, or on an AMD GPU with HIP. The question behind it: how close can a regular gaming PC get to simulating a planetary impact in real time? CMSC 483 (Parallel and Distributed Processing) project, Fall 2026, by Pearce Packman and Kyle Poudyal.

![A quarter-mass planet hitting a layered planet at three times escape speed, colored by heat: a replay of the recorded run, exported from the viewer](docs/media/viewer_smash_replay.gif)

*A planet a quarter of the target's mass hits at three times escape speed: 10,000 particles, computed on the GPU, colored by the heat of the impact from dark red to white (`configs/smash.cfg`).*

## The answer in numbers

Measured on a Ryzen 5 7600X (6 cores) and a Radeon RX 9060 XT, 3 repeats per point:

| | Result |
|---|---|
| GPU vs one CPU core, all-pairs gravity, 64,000 particles | 216x faster (53.5 ms vs 11.6 s per step) |
| Live in the viewer, 10,000 particles with contact | 60 fps on the GPU at 3.5 ms per step, against 283 ms on one core |
| OpenMP on 6 cores, 16,000 particles | 6.09x, 100% efficient; Amdahl fit: 2.5% serial |
| GPU in single vs double precision | double is 15 to 20x slower on this consumer card |
| Barnes-Hut tree on 6 cores vs all pairs on 6 cores, 100,000 particles | 26x faster |
| A Moon-forming (Theia-style) impact | 2.0% of the mass left in an orbiting disk, a predicted moon of 0.8% of the planet |

So: real time at 10,000 particles, about 35 fps at 50,000, and from there the O(N²) cost of all-pairs gravity takes over.

## Results

Time per step against the number of particles, every backend on log-log axes. Each point is the mean of 3 runs with the standard deviation as an error bar. All-pairs lines have slope 2: double N, four times the work.

![Time per step against N for serial, OpenMP, Barnes-Hut and the GPU in float and double](docs/figures/fig_pc_time_vs_n.png)

OpenMP gives each thread its own block of particles, so no two threads ever write the same value: no locks, no atomics. It scales perfectly to the 6 physical cores, and the second hardware thread on each core adds nothing:

![OpenMP strong scaling and efficiency, with an Amdahl's-law fit](docs/figures/fig_pc_speedup.png)

Amdahl's law in our own program. Left on one thread, contact is 5% of a serial step, but 24% of an OpenMP step and 52% of a Barnes-Hut step once gravity gets faster. Threading it made those steps 1.3 and 1.8 times faster. The GPU computes gravity and contact in one kernel and takes under a millisecond:

![Step time split into gravity, contact and the rest, per backend](docs/figures/fig_pc_breakdown.png)

Better algorithm or better hardware? Barnes-Hut on 6 CPU cores beats all pairs on the GPU only at 1,000 particles. Its gap shrinks as N grows (1.5x at 128,000), so on this hardware the tree would win somewhere past a million particles:

![Barnes-Hut on 6 cores against all pairs on the GPU, 1,000 to 128,000 particles](docs/figures/fig_pc_crossover.png)

Three findings we didn't expect, all explained with their measurements in [docs/notes.md](docs/notes.md): tiling the GPU kernel through shared memory, the textbook optimization, made no measurable difference; single precision did, after we split each position into two floats so touching particles stay accurate; and 8 OpenMP threads were slower than 6, because a static schedule waits for the two cores running two threads.

## What a collision looks like

Each planet has an iron core inside a rock mantle, as in giant-impact studies. Damping in particle contacts turns into heat, and `scripts/analyze_impact.py` measures where the mass ends up: the remnant planet, an orbiting disk, debris falling back, or escaping.

| Before impact: iron cores in rock mantles | t = 0.9: the impact | t = 3.0: the debris jet |
|---|---|---|
| ![layers](docs/media/viewer_smash_layers_material.png) | ![impact](docs/media/viewer_smash_impact_heat.png) | ![debris](docs/media/viewer_smash_debris_heat.png) |

**The Moon-forming impact** (`configs/theia.cfg`): an impactor a tenth of the target's mass hits at 45 degrees and the mutual escape speed. Its rock mantle (blue) is smeared out, and 2.0% of the mass stays in orbit, 95% of it from the impactor, which is the pattern the giant-impact papers find for our Moon:

![The Theia-style impact colored by material, zoomed: the impactor's mantle streams into an orbiting arm](docs/media/viewer_theia_material.gif)

**The smash** is a hit-and-run: 65.4% of the mass ends up in one remnant and 26.9% escapes, mostly mantle rock, so the remnant ends up 41.4% iron against 32.4% at the start. That's how giant-impact papers explain iron-rich planets like Mercury.

![The smash colored by material: iron cores and rock mantles of both planets](docs/media/viewer_smash_material.gif)

![Where the mass goes in the smash: remnant, disk, reimpacting and escaping mass over time](docs/figures/fig_impact_smash.png)

How the viewer evolved, from flat squares of one size to glowing particles at their real size, brighter where they overlap:

![The same replay in the first flat-square look and in the current glow look, side by side](docs/media/viewer_before_after.gif)

The whole project's history, week by week with screenshots, is in [docs/progress.md](docs/progress.md).

## How it works

Each timestep does three things:
1. **Gravity** between every pair of particles, softened so close pairs stay finite. This is the O(N²) part, and what the parallel backends speed up.
2. **Contact:** overlapping particles push apart with a spring and lose energy through a damper, which becomes heat. A hashed uniform grid finds the touching pairs in about O(N).
3. **Leapfrog integration** (kick, drift, kick), which keeps energy errors bounded over long runs where Euler's method drifts.

| Backend | How it's parallel |
|---|---|
| `serial` | The reference every other backend is tested against |
| `omp` | OpenMP over particles, each thread the only writer of its own particles' forces; grid contact on threads too |
| `hip` | One GPU thread per particle, gravity and contact in one kernel, single precision with each position split into two floats (`--gpu-precision double` for the exact reference) |
| `bh` | Barnes-Hut octree on OpenMP: far-away groups of particles act as one mass, O(N log N), dynamic schedule for the uneven tree walk |

Particle data is stored as a Struct-of-Arrays (separate `x[]`, `y[]`, `z[]` arrays) so CPU threads and GPU threads stream through memory.

## How we know it's correct

A fast parallel result is only worth something if it's right. Every pull request has to pass CI before it can merge:
- Each backend matches the serial reference within a tolerance, never `==` (gravity is chaotic, so different summation orders give slightly different numbers): 1e-12 in double, 3.5e-6 for the GPU in float. OpenMP is tested at 1 and 4 threads.
- Energy, momentum and angular momentum are conserved over full collisions; the energy log counts every term, including heat and compressed contact springs.
- ThreadSanitizer with LLVM's Archer (so it understands OpenMP) finds no data races; on a deliberately racy copy it reports 9.
- AddressSanitizer and UBSan, gcc and clang with warnings as errors, a GPU compile check, and the viewer run on a virtual screen.
- Critical code is mutation-tested: we break it on purpose and check that a test fails.

CI machines have no GPU, so the GPU tests run on our own machine with `ctest --preset hip`. Details: [docs/tooling.md](docs/tooling.md).

## Reproduce our results

Everything above comes from committed configs, scripts and CSVs ([bench/results/](bench/results/)), so it can be rebuilt on any machine with ROCm and a supported AMD GPU. Setup for the Python scripts:

```bash
python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
cmake --preset demo && cmake --build --preset demo      # Release, -march=native, GPU backend and viewer
```

The scaling figures (about 10 minutes, on a quiet machine):

```bash
P=build/demo/planet_sim
.venv/bin/python scripts/bench.py run --planet-sim $P -o time_vs_n.csv --n 1000,2000,4000,8000,16000,32000,64000 --backends serial --steps 3 --repeats 3
.venv/bin/python scripts/bench.py run --planet-sim $P -o time_vs_n.csv --n 1000,2000,4000,8000,16000,32000,64000,100000 --backends omp,bh,hip --threads 6 --gpu-precision float,double --steps 3 --repeats 3 --append
.venv/bin/python scripts/bench.py run --planet-sim $P -o strong.csv --n 16000 --backends omp --threads 1,2,3,4,6,12 --steps 3 --repeats 3
.venv/bin/python scripts/bench.py run --planet-sim $P -o breakdown.csv --config configs/head_on.cfg --backends serial,omp,bh,hip --threads 6 --gpu-precision float --steps 20 --repeats 3
.venv/bin/python scripts/bench.py run --planet-sim $P -o breakdown.csv --config configs/head_on.cfg --backends omp,bh --threads 6 --serial-contact --steps 20 --repeats 3 --append
mkdir -p plots && .venv/bin/python scripts/bench.py plot time_vs_n.csv -o plots/   # and the same for the other CSVs
```

The impacts, their analysis and the videos:

```bash
./build/demo/planet_sim --config configs/theia.cfg --backend hip --out frames/theia        # about a minute on the GPU
.venv/bin/python scripts/analyze_impact.py frames/theia                                    # remnant, disk, escaping, predicted moon
./build/demo/planet_view --replay frames/theia --export out/theia --size 1920x1080 --fps 60 --speed 1.5 --orbit 60 --color material
.venv/bin/python scripts/make_video.py out/theia theia.mp4 --fps 60
```

The same works for `configs/smash.cfg` (use `--speed 0.4`) and `configs/grazing.cfg`.

## Using it

**Requirements:** CMake 3.25 or newer, Ninja, a C++17 compiler with OpenMP, Python 3. ROCm/HIP is optional, only for the GPU backend.

```bash
# Ubuntu / Debian (primary platform)
sudo apt install build-essential cmake ninja-build clang libomp-dev python3-venv

# macOS (no GPU backend, no ThreadSanitizer, no AddressSanitizer on current Apple clang)
brew install cmake ninja libomp
```

Build, test, run:

```bash
cmake --preset dev && cmake --build --preset dev
ctest --preset dev
./build/dev/planet_sim --scenario figure8 --steps 20000
```

GoogleTest downloads automatically during the first configure, and raylib with the viewer presets.

### planet_sim

```bash
planet_sim --scenario orbit|figure8|cloud [--n N] [--seed S]   # built-in setups, no files needed
planet_sim --config configs/head_on.cfg --out frames/run       # planets from a scenario file
           [--backend serial|omp|hip|bh] [--gpu-precision float|double] [--steps N] [--dt h] [--output-every k]
planet_sim --scenario cloud --n 10000 --backend omp --bench    # one "bench ..." timing line
```

`--out` writes `frame_NNNNN.csv` files (`id,x,y,z,vx,vy,vz,mass,radius,body,material,heat`, one row per particle) and `energy.csv` (`step,t,kinetic,potential,contact,heat,total,px,py,pz`, where `contact` is the energy held in compressed contact springs, `heat` is the energy contact damping has turned into heat, and `total` is their sum with kinetic and potential). Exit codes: 0 ok, 1 usage or setup error (including a bad config file), 2 the simulation produced NaN/Inf. Scenario files are `key = value` text; [configs/head_on.cfg](configs/head_on.cfg) shows every key.

| Config | What it is |
|---|---|
| `smoke.cfg` | Two small planets that merge; CI's collision test |
| `head_on.cfg` | Two equal planets meeting head-on below escape speed: they merge |
| `smash.cfg` | A quarter-mass impactor at three times escape speed, 15 degrees off center: hit-and-run |
| `theia.cfg` | A tenth-mass impactor at 45 degrees and escape speed: leaves a debris disk |
| `grazing.cfg` | Two equal planets at 60 degrees and 1.1x escape speed: a clean hit-and-run |

### planet_view: the live viewer

A 3D window running the same simulation. Press **1 / 2 / 3** to switch serial / OpenMP / GPU mid-run and watch ms per step and fps change (needs X11/OpenGL):

```bash
cmake --preset demo && cmake --build --preset demo      # no GPU? use the viewer preset
./build/demo/planet_view --config configs/smash.cfg --backend hip
./build/demo/planet_view --scenario cloud --n 10000 --backend omp
```

Keys: `1/2/3` backend, `p` GPU float/double, `c` color (heat, material, planet, speed, plain), `b` bloom, `t` trails, `space` pause, `r` restart, `[ ]` simulation time budget per frame, drag to orbit, mouse wheel to zoom. `--frames N --screenshot out.png` runs N frames and saves the last one; `--color MODE`, `--no-bloom` and `--trails` set the look at start.

Replay a recorded run, smoothly between its saved frames (runs too big to simulate live still play smoothly this way), and export it as a video:

```bash
./build/demo/planet_view --replay frames/smash [--speed S]       # space, left/right, up/down, home
./build/demo/planet_view --replay frames/smash --export out/smash --size 1920x1080 --fps 60 [--orbit 40]
.venv/bin/python scripts/make_video.py out/smash smash.mp4 --fps 60 [--gif smash.gif --gif-width 560 --gif-fps 12]
```

`--speed` is simulation time per second of video (the default plays the whole run in about 8 s). `--export` renders offscreen into a new or empty folder with a slow camera orbit; no window is needed.

### Scripts

| Script | What it does |
|---|---|
| `scripts/bench.py` | Sweeps `planet_sim --bench` over backends, N and thread counts into CSV (one row per run, with the CPU, GPU and git commit), and plots mean and standard deviation |
| `scripts/scaling_runs.py` | The three scaling sweeps in one command, for any machine |
| `scripts/analyze_impact.py` | Remnant, disk, reimpacting and escaping mass of a run, by material and planet, plus a predicted moon mass; `--every k` over time |
| `scripts/impact_setup.py` | Planet positions and velocities for a given impact speed and angle |
| `scripts/make_video.py` | `planet_view --export` images to MP4 or GIF |
| `scripts/plot_energy.py` | A run's energy log as a plot; `--max-rise X` exits 3 if the total rises more than X |
| `scripts/render.py` | Quick-look video of a run's frames with matplotlib |

Micro-benchmarks for one force evaluation: `bench/bench_gravity` (serial vs OpenMP thread counts) and `bench/bench_contact` (all pairs vs the grid, or the grid on threads).

### Build presets

| Preset | Use it for |
|---|---|
| `dev` | Day-to-day work: optimized with debug info, warnings are errors |
| `release` | CPU benchmarks: `-O3 -march=native` |
| `asan` | Memory bugs and undefined behaviour (AddressSanitizer and UBSan, Linux) |
| `tsan` | Data races in parallel code (ThreadSanitizer, Linux) |
| `hip` | The GPU backend: ROCm, built for the RX 9060 XT (`gfx1200`) and the Ryzen's integrated GPU (`gfx1036`) |
| `viewer` | `dev` plus the live viewer `planet_view` (raylib, X11/OpenGL) |
| `demo` | The presentation build: Release, `-march=native`, GPU backend and viewer |

Each preset builds into its own `build/<preset>/` folder: `cmake --preset <name> && cmake --build --preset <name> && ctest --preset <name>`. Code is formatted with a pinned clang-format (`.venv/bin/pip install -r requirements-dev.txt`, then `git ls-files '*.cpp' '*.hpp' '*.hip' | xargs .venv/bin/clang-format -i`).

## Repository layout

```
src/        the simulator: particles, gravity backends (serial, OpenMP, HIP, Barnes-Hut), contact, integrator, I/O, replay
viewer/     planet_view, the live 3D window (raylib)
tests/      GoogleTest suites: physics, backend agreement, GPU tests (tests/gpu/)
configs/    impact scenarios (see the table above)
scripts/    benchmarks, impact analysis, video tools, and their tests
bench/      micro-benchmarks and committed benchmark results (bench/results/)
docs/       progress log, design notes with every measurement, tooling, figures and media
```

## Project status and documents

All planned simulation and measurement work is done; what remains is the presentation on Dec 10. The plan and how it changed: [PLAN.md](PLAN.md). Every design decision with its measurements: [docs/notes.md](docs/notes.md). Week-by-week history: [docs/progress.md](docs/progress.md). How we built and checked the code, including how we used Claude Code: [docs/tooling.md](docs/tooling.md) and PLAN.md section 9.

## Team

| | Main work |
|---|---|
| Pearce Packman | Simulation engine: serial reference, leapfrog, OpenMP gravity, the GPU kernels, the live viewer, replay and video export, impact analysis, CI |
| Kyle Poudyal ([@kpoudyal06](https://github.com/kpoudyal06)) | Simulation world and evaluation: planet generation, contact and heat, the contact grid on threads, impact scenarios, Barnes-Hut, the benchmark harness and scaling study |
