# PROMETHEUS user manual

This manual covers PROMETHEUS 0.1.0 as used for temperature replica-exchange molecular dynamics (REMD) of
residue-level models of disordered proteins and for the heat capacity by MBAR. Every default below is the value in
the source of this release; `prometheus -help` prints the option list.

1. [Workflow](#1-workflow)
2. [Building](#2-building)
3. [Giving options](#3-giving-options)
4. [System specification (.prom)](#4-system-specification-prom)
5. [Force-field file (.pff)](#5-force-field-file-pff)
6. [Building a model: init](#6-building-a-model-init)
7. [Temperature REMD: run](#7-temperature-remd-run)
8. [Output files](#8-output-files)
9. [Checkpoints and resume](#9-checkpoints-and-resume)
10. [Heat capacity by MBAR: analyze](#10-heat-capacity-by-mbar-analyze)
11. [Inspecting and converting files](#11-inspecting-and-converting-files)
12. [Threads and performance](#12-threads-and-performance)
13. [Reading the binary files from your own code](#13-reading-the-binary-files-from-your-own-code)
14. [Other features](#14-other-features)

## 1. Workflow

```text
system.prom + forcefield.pff --init--> system.pmodel --run--> out/ (trajectories, energies, exchanges)
                                                                 |
                                                                 +--analyze--> heat capacity C_V(T)
```

- `init` builds the chains from their sequences, packs them in the box, minimizes the packing and writes a model
  file (`.pmodel`) that holds the topology, the force field and the coordinates.
- `run` minimizes the model again, gives it velocities, warms every replica at its temperature and then runs
  the exchange iterations. It writes one trajectory and one energy file per temperature slot, plus the exchange
  records and checkpoints.
- `resume` continues a run from its last checkpoint.
- `analyze -thermo-only` reads the energy files of a REMD run and computes ⟨U⟩(T) and C_V(T) by MBAR.

Units: nm, ps, K, kJ/mol, g/mol, elementary charges.

## 2. Building

You need a C++23 compiler and GNU make. The default compiler is clang++; g++ also works. The engine is compiled with
`-mavx2 -mfma`, so it needs an x86-64 CPU with AVX2. Apart from the C++ standard library, the only dependency is LZ4,
which ships in `include/lz4-1.10.0`.

Linux:

```bash
make -j8 all                      # or: make -j8 CXX=g++ all
make check                        # smoke tests
```

Windows, with MSYS2 UCRT64 (put `C:\msys64\ucrt64\bin` first in `PATH`), from Git Bash:

```bash
export PATH=/c/msys64/ucrt64/bin:$PATH
export LDFLAGS=-static            # a binary that runs without the MSYS2 DLLs
mingw32-make -j8 CXX=g++ CC=gcc all
mingw32-make CXX=g++ CC=gcc check
```

Set `LDFLAGS` in the environment, not on the make command line: the Makefile appends to it.

| variable | default | meaning |
|---|---|---|
| `CXX` | `clang++` | C++ compiler |
| `CC` | `gcc` | C compiler (LZ4 only) |
| `CONFIG` | `release` | `release` (`-O3 -DNDEBUG`) or `debug` (`-O0 -g3`) |
| `ENABLE_AVX512` | `1` | compile the AVX-512 kernels (chosen at run time with `-simd`) |
| `ENABLE_NUMA` | `0` | compile the NUMA placement hooks |
| `BUILD_DIR` | `build` | output directory |

The binaries are `BUILD_DIR/bin/prometheus` and `BUILD_DIR/bin/prometheus_smoke`. `make check` runs the smoke tests
and writes their files under `out/` in the current directory; on Windows run it from a short path, since some test
paths are long. Make compares file times to the second: after changing compiler or flags, start from an empty
`BUILD_DIR` (`make clean`).

## 3. Giving options

Every command takes options. On the command line an option and its value are separate words:

```bash
prometheus analyze -model system.pmodel -manifest out/remd_manifest.json -thermo-only -out cv
```

Long runs keep their options in a file, one per line, written `-option=value` (or a bare flag such as `-run`); `#`
starts a comment:

```bash
prometheus -a run.arg             # read run.arg
prometheus                        # with no arguments: read ./arg.in
```

`-a FILE` may be mixed with command-line options. Options are applied in order. The command is selected by `-run`,
`-resume`, `-init`, ... in a file, or by the first word on the command line; a file with no command and no
`-restart` runs. Paths are relative to the working directory, except `param_file` in a `.prom` file, which is
relative to the `.prom` file.

## 4. System specification (.prom)

A `.prom` file is an INI-like text file with the sections `[forcefield]`, `[system]`, `[packing]` and one or more
`[species]`. `#` starts a comment. An unknown section or key is an error.

```ini
[forcefield]
param_file=../../forcefield/hps_urry_regy2021_rc2.pff

[system]
name=fus_lcd_c020cube64_hpsurry
bond_k=8368.0                  # harmonic bond constant, kJ mol^-1 nm^-2
bond_r0_nm=0.38
box_x_nm=45.014667
box_y_nm=45.014667
box_z_nm=45.014667

[packing]
chain_builder=zigzag
placement_mode=slab_grid
chain_margin_nm=1.0
grid_margin_nm=13.844942
random_rotate=false
jitter_nm=0.05
slab_thickness_nm=45.014667
slab_center_z_nm=22.507333
minimization_steps=6000
minimization_max_displacement_nm=0.01
minimization_force_tolerance=500.0
overlap_scale=0.9
packing_retry_limit=20000

[species]
name=fus_lcd
sequence=MASNDYTQQATQSYGAYPTQ...
chain_count=64
```

`[forcefield]`

- `param_file`: a `.pff` file (section 5) or a built-in parameter set: `hps_kr`, `hps_urry`, `calvados3` or
  `mpipi2021`. With no `param_file` the built-in `hps_kr` is used.
- Optional overrides of the electrostatics: `ionic_strength_mm`, `electrostatic_temperature_k`,
  `relative_permittivity`, `debye_screening_length_nm`, `electrostatic_scale`, `ph` and `charge_termini`.

`[system]`

- `name`: the system name.
- `bond_k` and `bond_r0_nm`: the bond. If both are absent, the values of the force field are used.
- `box_x_nm`, `box_y_nm`, `box_z_nm`: an orthorhombic periodic box. `box_size_nm` gives a cube.
- `target_total_concentration_mm`: optional.

`[packing]`

- `chain_builder`: the initial chain conformation, `zigzag`, `saw` (self-avoiding walk) or `archimedean_spiral`.
- `placement_mode`:
  - `slab_grid`: chains on a grid inside a slab of thickness `slab_thickness_nm`, centred at `slab_center_z_nm`.
  - `cubic_grid`: chains on a grid filling the box.
  - `random`: chains at random positions in the box.
  - `packed_slab`: a randomly packed slab.

  With `slab_grid` and the slab as thick as the box, `grid_margin_nm` on every side packs the chains into a
  central cube (the droplet starts of the examples).
- `chain_margin_nm`, `grid_margin_nm`, `jitter_nm`, `random_rotate`, `overlap_scale` and `packing_retry_limit`:
  the spacing, the randomization and the overlap test of the packing.
- `minimization_steps`, `minimization_max_displacement_nm` and `minimization_force_tolerance` (kJ mol⁻¹ nm⁻¹):
  the steepest-descent minimization of the packed system.

`[species]` (repeat the section for a mixture)

- `name` and `sequence` (one-letter codes, one bead per residue).
- `chain_count`: the number of chains.
- Further keys describe folded domains held by an elastic network (`structure_file`, `structured_domains`,
  `enm_cutoff_nm`, `enm_k`, ...). They are not covered here (section 14).

## 5. Force-field file (.pff)

A `.pff` file has one `[forcefield]` section, one `[particle_type]` section per residue type and one `[nonbonded]`
section per pair term. `examples/fus_lcd_hpsurry/forcefield/hps_urry_regy2021_rc2.pff` is a complete example,
generated by `make_hps_urry_pff.py` in the same directory.

```ini
[forcefield]
name=hps_urry_rc2
model=hps
parameter_set=hps_urry
representation=ca
charge_policy=fixed_residue_q
mixing_rule=lorentz_berthelot
hps_epsilon_kjmol=0.8368          # epsilon of the Ashbaugh-Hatch term
debye_screening_length_nm=1.0
debye_electrostatic_coeff=1.7367  # e^2 / (4 pi eps0 eps_r), kJ mol^-1 nm
electrostatic_scale=1.0
exclusion_policy=exclude_12_only  # bonded neighbours have no pair terms
chain_bond_k_kjmol_nm2=8368.0
chain_bond_r0_nm=0.38

[particle_type]
name=TYR
residue=Y
mass=163.2                        # g/mol
sigma=0.646                       # nm
hydropathy=0.817059               # lambda
charge=0.0

[nonbonded]
name=hps_urry_ah
kind=hps_kr                       # Ashbaugh-Hatch, lambda_ij clamped to [0, 1]
mixing_rule=lorentz_berthelot     # sigma_ij = (sigma_i + sigma_j)/2, lambda_ij = (lambda_i + lambda_j)/2
cutoff_nm=2.0
shifted=true                      # the energy is shifted to zero at the cutoff
switched=false

[nonbonded]
name=debye
kind=debye_huckel
mixing_rule=pair_table
cutoff_nm=3.5
shifted=true
switched=false
```

- Ashbaugh–Hatch kinds, all with σ_ij and λ_ij the arithmetic means of the bead values and one ε:
  - `hps_kr` clamps λ_ij to [0, 1];
  - `hps_urry` leaves λ_ij unclamped;
  - `ashbaugh_hatch` uses a cutoff of 4σ_ij for each pair.

  With non-negative λ, as for FUS LCD in the example table, `hps_kr` and `hps_urry` give the same energies.
- `debye_huckel` is the screened Coulomb term q_i q_j C exp(−r/κ⁻¹)/r, with C = `debye_electrostatic_coeff` and
  κ⁻¹ = `debye_screening_length_nm`.
- With `shifted=true` a term's energy is shifted to zero at its cutoff.

## 6. Building a model: init

```bash
prometheus init -spec system.prom -out system.pmodel -seed 1234
```

- `-spec`: the `.prom` file.
- `-ff`: replaces the `param_file` of the spec (a `.pff` path or a built-in name).
- `-out`: the model file. `init` also writes `system.pmodel.json`, the model as JSON text (per bead: residue, mass,
  charge, σ, λ and position; the bonds; the force field), and an init report in the log.
- `-seed`: the seed of the random placement and rotation. The same spec, seed and binary give the same model.

## 7. Temperature REMD: run

```bash
prometheus -a run.arg
```

with a file such as `examples/quick_test/run.arg`, or on the command line
`prometheus run -model system.pmodel -out out -replicas 24 -iterations 125000 ...`.

### Protocol

1. The model is minimized by steepest descent (`-minimize-steps`, `-minimize-displacement`,
   `-minimize-force-tol`; `-minimize-steps=0` skips it).
2. The replicas get velocities (`-initial-velocities`: `maxwell-boltzmann` at the slot temperature, or `zero`).
3. Warmup: every replica runs `-warmup` steps at its own temperature, with the collision rate
   `-warmup-collision-rate-ps` and no exchange.
4. Production: `-iterations` iterations. Each iteration is `-steps` MD steps in every replica followed by one
   exchange attempt between neighbouring slots, alternately the even pairs (0–1, 2–3, ...) and the odd pairs (1–2,
   3–4, ...), so each pair is attempted every second iteration.

- The temperatures are a geometric ladder, T_k = T_min (T_max/T_min)^(k/(n−1)), k = 0 ... n−1.
- Slot 0 is the coldest. A slot keeps its temperature, and the configurations move between slots.
- An exchange between slots i and j is accepted with probability min{1, exp[(β_i − β_j)(U_i − U_j)]}, U being the
  potential energy. On acceptance the two configurations swap slots and their velocities are rescaled by
  (T_new/T_old)^½.
- The dynamics is BAOAB Langevin with time step `-timestep-fs` and collision rate `-collision-rate-ps`.
- `-ensemble single` runs plain Langevin MD of one replica.

### Run options

| option | default | meaning |
|---|---|---|
| `-model` | | model file |
| `-out` | `.` | output directory |
| `-replicas` | 24 | number of temperature slots |
| `-tmin`, `-tmax` | 275, 450 | ladder ends (K) |
| `-iterations` | 125000 | exchange iterations |
| `-steps` | 2000 | MD steps per iteration |
| `-timestep-fs` | 0.5 | time step (fs) |
| `-collision-rate-ps` | 5.0 | Langevin collision rate (ps⁻¹) |
| `-warmup` | 100000 | warmup steps |
| `-warmup-collision-rate-ps` | 0 (= `-collision-rate-ps`) | collision rate during the warmup |
| `-initial-velocities` | `maxwell-boltzmann` | or `zero` |
| `-minimize-steps` | 5000 | run-start minimization steps (0 skips it) |
| `-minimize-displacement` | 0.005 | maximum displacement per minimization step (nm) |
| `-minimize-force-tol` | 10 | minimization force tolerance (kJ mol⁻¹ nm⁻¹) |
| `-pairlist-skin-nm` | 0.30 | Verlet-list skin (nm) |
| `-traj-interval-steps` | 0 (= `-steps`) | frame interval |
| `-traj-velocities` | `off` | frames also carry velocities |
| `-stat-interval-steps` | 0 (= `-steps`) | energy-record interval, see below |
| `-checkpoint-steps` | 200000 | checkpoint interval |
| `-finite-check-interval-steps` | 1000 | interval of the NaN/Inf check |
| `-status-log-interval-steps` | 0 (= stat interval) | log line interval |
| `-seed` | 12648430 (0xC0FFEE) | random seed (velocities, noise, exchanges) |
| `-log`, `-traj`, `-stat`, `-global-stat`, `-restart` | see section 8 | output file names |
| `-no-terminal-progress` | | no progress bar (for batch jobs) |

The thread options are in section 12.

Choosing values:

- The defaults are conservative. For the HPS model of the examples, a 10 fs step reproduced the energies of a 2 fs
  step (bond equipartition within 1%, kinetic temperature 0.3% low); the examples use it with a 0.50 nm skin.
- A low collision rate (0.1 ps⁻¹) gives faster chain diffusion than the default.
- Starting a low-friction run from a freshly packed model releases packing strain as heat. Use a warmup at 1 ps⁻¹
  (`-warmup-collision-rate-ps=1.0`), as in the examples.

**Energy records** are taken at iteration ends only, that is at global steps `warmup + k × steps`. A record is
written when that step is a multiple of `-stat-interval-steps`, and at the last step. Choose an interval that is a
multiple or a divisor of `-steps` and a warmup that is a multiple of the interval; otherwise records are skipped,
and the run warns at the start. The examples use `-steps=200`, `-stat-interval-steps=400` and a warmup that is a
multiple of 400, which gives one record every second iteration.

## 8. Output files

```text
out/
  prometheus.log              the log (the -log name)
  run_config.json             every option as resolved
  run_status.json             progress, speed and the latest energies; "status": "final" at the end
  remd_manifest.json          the ladder, the slot-to-configuration map and the current restart files
  remd_global.pstat           exchange records (slot pair, configurations before and after, potential
                              energies, velocity scales, decision)
  remd_performance_review.*   timing summary
  replica_000/                slot 0 (coldest)
    traj.ptraj                frames (positions; velocities with -traj-velocities=on)
    stat.pstat                energy records (potential and its terms, kinetic, temperature, time)
    restart.step<N>.bin       checkpoint of step N
  replica_001/ ...
  .prometheus.lock            stops a second process from writing the same directory
```

- `.ptraj` and `.pstat` are binary, append-only and checksummed. A file cut short by a crash is recovered up to
  its last complete record.
- `prometheus traj-info` and `prometheus stat-info` describe them (section 11).
- Times stored in the files are run times from the start of the warmup.

## 9. Checkpoints and resume

Every `-checkpoint-steps` steps (and at the end) the run flushes all files and writes a restart file per slot and
the manifest. To continue an interrupted run:

```text
-resume                                 # instead of -run
-restart=out/remd_manifest.json
... the other options of the run ...
```

then `prometheus -a resume.arg`.

- The run continues from the last complete checkpoint and appends to the files in the manifest's directory
  (`-out` is ignored).
- Frames and records written after that checkpoint are dropped, so no step appears twice.
- The manifest fixes the replica count, the ladder, the time step, the collision rate, the warmup and the steps
  per iteration; the resume file cannot change them.
- `-iterations` is read from the resume file, so a larger value extends a finished run.

## 10. Heat capacity by MBAR: analyze

```bash
prometheus analyze -model system.pmodel -manifest out/remd_manifest.json -thermo-only \
    -cv-energy potential -cv-blocks 8 -mbar-start-ps 200000 -out cv
```

The analysis reads the production energy records of every slot in the window [`-mbar-start-ps`,
`-mbar-end-ps`]. It solves the MBAR equations for the free energies of the slots and reweights to 200 temperatures
evenly spaced between T_min and T_max, plus the slot temperatures, giving ⟨E⟩(T) and

C_V(T) = (⟨E²⟩ − ⟨E⟩²) / (k_B T²).

| option | default | meaning |
|---|---|---|
| `-thermo-only` | | energies only (no frames are read) |
| `-cv-energy` | `total` | `potential` or `total` (potential + kinetic) |
| `-cv-blocks` | 10 | number of contiguous time blocks analysed separately |
| `-mbar-start-ps`, `-mbar-end-ps` | 0, −1 (end) | the window, in run time (ps, warmup included) |
| `-mbar-target-points` | 200 | evenly spaced temperatures of the output grid |
| `-mbar-stride` | 1 | use every n-th record |
| `-mbar-boots` | 0 | bootstrap resamples for the error columns |
| `-mbar-tol` | 1e-8 | convergence tolerance |
| `-mbar-max-iter` | 10000 | iteration limit |

Two settings matter:

- **Use `-cv-energy potential`.** The default `total` adds the kinetic energy, whose heat capacity is the constant
  (3N/2) k_B, plus its noise. Harmonic bonds also add a nearly flat background to the potential-energy C_V, which
  does not move a maximum.
- **Set `-mbar-start-ps` past the relaxation of the start.** A window that includes the relaxation can show a
  spurious maximum. Check the per-block curves in `mbar_block_cv.dat` before trusting a maximum.

Output in `-out`:

| file | content |
|---|---|
| `mbar_cv.dat` | `T  <E>  sd(E)  C_V  sd(C_V)` on the grid (kJ/mol, kJ mol⁻¹ K⁻¹; sd columns are 0 without `-mbar-boots`) |
| `mbar_block_cv.dat` | the same per block, with the block's convergence, residual and maximum |
| `mbar_log.txt`, `mbar_diagnostics.json` | convergence, residuals, overlap between neighbouring slots, maximum of C_V |
| `direct_cv_by_temperature.csv` | the fluctuation C_V of each slot, without reweighting |
| `block_cv_by_temperature.csv` | the same per block |
| `temperature_energy_summary.csv` | mean energies and sample counts per slot |
| `cv_analysis_summary.json` | settings and a summary |

`analyze` without `-thermo-only` also runs the frame analyses, such as density profiles and diffusion, on a
trajectory (`-traj`) or on all slots (`-manifest`). The slab and droplet analyses of the paper use the tools in
`examples/fus_lcd_hpsurry/analysis` instead.

## 11. Inspecting and converting files

```bash
prometheus traj-info -traj out/replica_000/traj.ptraj      # frames, steps, times, integrity
prometheus stat-info -stat out/replica_000/stat.pstat      # records, last commit, integrity
prometheus convert -model system.pmodel -convert-in out/replica_000/traj.ptraj \
    -convert-out frames.pdb -b 0 -e 1000 -dt 100 -pbc whole-wrap
```

- `convert` writes PDB frames between `-b` and `-e` every `-dt` (ps).
- PDB export is limited to 62 chains (one chain identifier each). For larger systems read the frames with your own
  code (section 13).
- `-pbc` chooses how frames are unwrapped: `raw`, `whole-wrap` (whole chains wrapped into the box) or
  `whole-center-cluster`.

## 12. Threads and performance

| option | default | meaning |
|---|---|---|
| `-threads` | 1 | total worker threads |
| `-threads-per-replica` | 1 | threads per replica (one team) |
| `-active-replicas` | 0 (all that fit) | replicas run at the same time |
| `-min-particles-per-thread` | 256 | caps a team at particles/256 threads (0: no cap) |
| `-pin-threads` | off | pin replica teams to cores |
| `-placement` | `compact` | `compact`, `numa` or `none` |
| `-first-touch` | on | each team initializes its own memory |
| `-simd` | `avx2` | `avx2`, `avx512` or `prefer_avx512`; AVX-512 needs a build with `ENABLE_AVX512=1` and a CPU that has it |
| `-platform` | `auto` | platform tuning preset |

- The replicas run in waves of `min(-active-replicas, threads / threads-per-replica)`, so `threads-per-replica ×
  active-replicas = threads` uses every thread.
- The examples were run with `-threads=192 -threads-per-replica=8 -active-replicas=24`. On a 16-thread workstation
  use, for example, `-threads=16 -threads-per-replica=2 -active-replicas=8`.
- The pair kernel dominates the cost.
- A low collision rate makes the pair list rebuild more often, because beads move ballistically for longer.

## 13. Reading the binary files from your own code

The analysis tools in `examples/fus_lcd_hpsurry/analysis` (`zprofile.cpp`, `droplet.cpp`, `remd_export.cpp`,
`dump_frame.cpp`) read `.ptraj` and `.pstat` files through the engine's own readers, for example
`hpcmd::io::read_ptraj_frames`. They link against the engine's object files (every object in
`BUILD_DIR/obj/src` except `app/main.o`, plus LZ4). Their `Makefile` is a template for a tool of your own.

## 14. Other features

The source also contains features that the paper did not use and that this manual does not document:

- alchemical Hamiltonian replica exchange for transfer free energies (`-ensemble alchemical-hrex`, `-fe-spec`);
- collective-variable restraints and adaptive biasing force (`-cv`, `-bias`);
- the built-in CALVADOS 3 and Mpipi parameter sets;
- folded domains held by elastic networks;
- import from OpenMM (`convert -convert-in openmm_export`) and energy validation against OpenMM (`validate`);
- further analysis suites (`analyze -suite`).

They are part of the code base but are not covered by the tests and checks reported with this release.
