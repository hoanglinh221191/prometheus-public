# FUS LCD with HPS-Urry: the systems of the paper

This directory holds the inputs, the analysis tools and the analysed results of the FUS LCD simulations in

> H. L. Nguyen, P. D. Q. Huy, M. Chwastyk and M. S. Li, *Deciphering Binodal Lines with Replica-Exchange Molecular
> Dynamics Simulations of Heat Capacities: Lennard-Jones Fluid and Protein Condensate*.

Every system is FUS LCD (residues 1–163) with one bead per residue in the HPS-Urry model, simulated by temperature
replica exchange with PROMETHEUS 0.1.0.

## Contents

```text
forcefield/hps_urry_regy2021_rc2.pff    HPS-Urry parameters as run (written by make_hps_urry_pff.py)
systems/<system>/system.prom            system specification (prometheus init)
systems/<system>/system.pmodel          the starting model of the production run
systems/<system>/run.arg                the production run options
systems/<system>/meta.env               chain count, concentration and init seed
systems/c172/system.pmodel.json.gz      model sidecar (particle masses), read by the slab analysis
analysis/                               analysis tools and the two drivers used for the paper
reference/<system>/                     the analysed results of the paper's runs
```

| system | chains | box (nm) | mg/mL | start | ladder (24 slots) | warmup | frames | analysis window |
|---|---|---|---|---|---|---|---|---|
| `c172` | 128 | 20 × 20 × 53.137 (slab) | 171.7 | relaxed slab | 290–370 K | 0.1 ns, no minimization | 200 ps | 200–1000 ns |
| `c020cube` | 128 | cube, 56.715 | 20 | central cluster | 280–345 K | 1 ns | 400 ps | 500–1000 ns |
| `c020cube64` | 64 | cube, 45.015 | 20 | central cluster | 280–345 K | 1 ns | 400 ps | 500–1000 ns |
| `c020cubedisp` | 128 | cube, 56.715 | 20 | dispersed chains | 280–345 K | 1 ns | 400 ps | 500–1000 ns |

Common protocol (`run.arg`): geometric temperature ladder; BAOAB Langevin dynamics with a 10 fs step and a
collision rate of 0.1 ps⁻¹ (1 ps⁻¹ during the warmup); exchange attempts every 200 steps (2 ps), alternately
between the even and the odd pairs of neighbouring slots, so that each pair is attempted every 4 ps;
Maxwell–Boltzmann velocities at the start; 500,000 exchange iterations (1 µs); energies every 400 steps (4 ps); a
checkpoint every 200,000 steps (2 ns).

## Force field

`hps_urry_regy2021_rc2.pff` is HPS-Urry (Regy et al., *Protein Sci.* 2021, doi:10.1002/pro.4094) with μ = 1 and
Δ = 0.08: λ = Urry − 0.08 per residue, ε = 0.8368 kJ/mol, Ashbaugh–Hatch pairs truncated and shifted at 2.0 nm;
Debye–Hückel electrostatics with a screening length of 1.0 nm, truncated and shifted at 3.5 nm; neutral histidine;
harmonic bonds with k = 8368 kJ mol⁻¹ nm⁻² and r₀ = 0.38 nm; bonded neighbours excluded from both pair terms. The
Ashbaugh–Hatch term uses the kind `hps_kr`, which runs on the fused pair kernel and clamps the pair λ to [0, 1]. Only
Glu has a negative λ (−0.08) in this table, and FUS LCD 1–163 contains no Glu, so the clamp changes nothing here.

## Starting models

- `c172`: the 290 K replica of a 110 ps run at 1 ps⁻¹ from the packed slab of `system.prom`, which leaves the
  packing builder's overlap strain behind (the spec documents the system; the model was not rebuilt from it). The
  production run therefore skips the run-start minimization (`-minimize-steps=0`).
- `c020cube`, `c020cube64`, `c020cubedisp`: built by `prometheus init -spec system.prom -out system.pmodel -seed S`
  in the system directory, with S = `INIT_SEED` of `meta.env`; the run starts with the default minimization.
  Rebuilding `c020cube64` this way with a static Windows build gave the shipped model except for coordinates
  differing by at most 4×10⁻¹⁵ nm.

`c020cube` and `c020cube64` start from one central cluster of all chains, `c020cubedisp` from chains placed at
random positions throughout the box (no droplet at the start), so that the transition of the cubic box is reached
from both sides.

## Running

The production options are set for one AMD EPYC node with 192 cores: 24 replicas run at once, eight threads each,
pinned and NUMA-placed. From a system directory:

```bash
../../../../build/bin/prometheus -a run.arg
```

On a smaller machine edit the thread options and keep the rest:

```text
-threads=16              total worker threads
-threads-per-replica=2   threads per replica
-active-replicas=8       replicas run in waves of this size
```

and remove `-placement=numa`, `-platform=amd-epyc` and `-simd=prefer_avx512` if they do not apply.

To continue after an interruption, make `resume.arg` from `run.arg` by replacing the line `-run` with `-resume` and
adding `-restart=out/remd_manifest.json`, then run `prometheus -a resume.arg`. The run continues from its last
complete checkpoint and appends to the same files.

## Analysis

Build the C++ tools (after the engine, with the same compiler), then run the driver for the system:

```bash
cd analysis
make                                   # zprofile, droplet, remd_export, dump_frame
python run_slab_analysis.py    PROMETHEUS ../systems/c172       OUT_c172
python run_droplet_analysis.py PROMETHEUS ../systems/c020cube   OUT_c020cube  [OUT_c172]
```

Python needs numpy and matplotlib. The drivers use the settings of the paper:

- **Heat capacity**: `prometheus analyze -thermo-only -cv-energy potential` (MBAR on the potential energy)
  from 200 ns (`c172`) or 500 ns (cubic boxes) to the end of the run, and per 100 ns block. Times are run times,
  warmup included, as stored in the energy files.
- **Checks**: `fus_gates.py` applies the resolution check (Gate 2: prominence and localization of the smoothed
  maximum) and the exchange check (Gate 3: barrier excess B and mean exponent D at the rung of the maximum,
  bimodality coefficient, measured against Gaussian acceptance) to the energies and exchange records exported by
  `remd_export` (every 20 ps). `fus_interior_maxima.py` lists every interior maximum.
- **Slab** (`c172`): `zprofile` centres each frame on the circular centre of mass along z; `sq_slab.py` gives
  S(q_min) and the dense (|Δz| < 5 nm) and dilute (|Δz| > 20 nm) densities per slot; `tc_fit.py` fits the critical
  point with β = 0.325 and the rectilinear diameter.
- **Droplet** (cubic boxes): `droplet` clusters chains by contact (any bead pair closer than 0.8 nm) and follows the
  largest cluster; `droplet_summary.py` gives the fraction of chains in it, its radius of gyration and the densities
  near and far from its centre per slot.

Standard errors come from contiguous time blocks: 4 blocks of 200 ns for the slab densities, 5 blocks of 100 ns for
the droplet observables.

## Reference results

`reference/c172` (200–1000 ns), `reference/c020cube` and `reference/c020cube64` (500–1000 ns) hold the files the
drivers write, as obtained for the paper: the MBAR heat capacity and its diagnostics (`potential_*/mbar_cv.dat`,
`mbar_block_cv.dat`, `mbar_log.txt`), the checks (`fus_gates*.json`, `fus_interior_maxima*.txt`), the slab densities
and critical-point fits (`sq_slab_200_1000ns.csv`, `tc_fit.txt`) and the droplet observables (`droplet_*.csv`).
Running `run_droplet_analysis.py` on the `c020cube64` trajectories with the tools of this repository (a static
Windows build) gives droplet, gate and maximum files byte-identical to those in `reference/c020cube64`, and MBAR
energies and heat capacities within a relative 1e-9 of them; only the last digits, which depend on the compiler and
its math library, differ. Trajectories and energy files are not included (20 GB for `c020cube`, 13 GB for
`c020cube64`). There is no reference output for `c020cubedisp`.
