# PROMETHEUS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972350.svg)](https://doi.org/10.5281/zenodo.24972350)

**P**arallel **R**eplica-exchange **O**ptimized **M**olecular **E**ngine for **TH**ermodynamics of **U**nstructured
**S**ystems: temperature replica-exchange molecular dynamics of residue-level (one bead per residue) models of
disordered proteins and their condensates, with the heat capacity computed by MBAR.

This repository holds the release of PROMETHEUS used for the protein simulations of

> H. L. Nguyen, P. D. Q. Huy, M. Chwastyk and M. S. Li, *Deciphering Binodal Lines with Replica-Exchange Molecular
> Dynamics Simulations of Heat Capacities: Lennard-Jones Fluid and Protein Condensate*.

The repository also holds the inputs, the analysis tools and the analysed results of those simulations.

Version 0.1.0 contains:

- **Model building.** `init` builds the chains from their sequences, packs them in a periodic box (slab, grid or
  random placement) and minimizes the packing.
- **Force field.** Ashbaugh–Hatch (HPS) and Debye–Hückel pair terms with harmonic bonds, read from a parameter
  file (`.pff`), with AVX2 and AVX-512 pair kernels.
- **Temperature REMD.** BAOAB Langevin dynamics, a geometric temperature ladder and neighbour exchanges with
  velocity rescaling. Replicas run in thread teams.
- **Output and restart.** Binary, checksummed trajectory and energy files that survive a crash; checkpoints and
  resume.
- **Analysis.** `analyze -thermo-only` gives ⟨E⟩(T) and C_V(T) by MBAR over a time window, overall and per
  time block.

## Build

Requirements:

- a C++23 compiler (clang++ by default, or g++) and GNU make;
- an x86-64 CPU with AVX2.

Apart from the C++ standard library, the only dependency is LZ4, which is included.

```bash
make -j8 all && make check                    # Linux (CXX=g++ for GCC)
```

On Windows with MSYS2 UCRT64, from Git Bash:

```bash
export PATH=/c/msys64/ucrt64/bin:$PATH LDFLAGS=-static
mingw32-make -j8 CXX=g++ CC=gcc all
```

The binary is `build/bin/prometheus`. The release page also has prebuilt static binaries for Linux and Windows.

## Quick start

`examples/quick_test` runs a 4-replica, 35 ps REMD of the 64-chain FUS LCD model of the paper, which takes under a
minute on a workstation, and then the MBAR analysis:

```bash
cd examples/quick_test
../../build/bin/prometheus -a run.arg
../../build/bin/prometheus analyze -model ../fus_lcd_hpsurry/systems/c020cube64/system.pmodel \
    -manifest out/remd_manifest.json -thermo-only -cv-energy potential -cv-blocks 2 -out out/cv
```

`out/cv/mbar_cv.dat` then holds ⟨E⟩(T) and C_V(T) between 290 and 320 K. The run only checks the build and the
workflow; 25 ps of production says nothing about the physics.

## The systems of the paper

`examples/fus_lcd_hpsurry` holds everything needed to repeat the FUS LCD simulations of the paper:

- the HPS-Urry parameter file;
- the specification, the starting model and the run options of each system (a slab and three cubic boxes, 1 µs per
  replica);
- the analysis tools and the two drivers that produced the paper's numbers;
- the analysed results (heat capacities, densities and checks).

Its [README](examples/fus_lcd_hpsurry/README.md) gives the details.

## Documentation

[docs/MANUAL.md](docs/MANUAL.md) covers:

- building;
- the input files (`.prom`, `.pff`, option files);
- `init`, `run`, `resume` and `analyze`;
- the options and their defaults;
- the output files;
- checkpoints;
- the MBAR heat capacity and its pitfalls;
- threads;
- reading the binary files from your own code.

## Citation

If you use PROMETHEUS, please cite the paper above and the software release (`CITATION.cff`): PROMETHEUS 0.1.0,
Zenodo, [doi:10.5281/zenodo.24972350](https://doi.org/10.5281/zenodo.24972350). The DOI
[10.5281/zenodo.24972349](https://doi.org/10.5281/zenodo.24972349) always resolves to the latest release.

## License

MIT (see `LICENSE`). The LZ4 files in `include/lz4-1.10.0/lib` are under their own BSD 2-Clause license.
