"""Analysis of a cubic system (c020cube, c020cube64 or c020cubedisp) with the settings of the paper: window
500-1000 ns of a 1 us run, after the droplet has relaxed.

usage: python run_droplet_analysis.py PROMETHEUS SYSTEM_DIR OUT_DIR [C172_ANALYSIS_DIR]

PROMETHEUS         the engine binary.
SYSTEM_DIR         the directory the run was started from (systems/c020cube after the run): system.pmodel, meta.env
                   and the run output out/ (remd_manifest.json, replica_XXX/traj.ptraj, stat.pstat).
OUT_DIR            where the results go; its layout is that of reference/c020cube.
C172_ANALYSIS_DIR  optional: the OUT_DIR of run_slab_analysis.py; compare_c172.py then sets the heat-capacity
                   maximum and the droplet against the dilute branch of the slab binodal.

The C++ tools droplet and remd_export must be built in this directory first (make). The Python steps need numpy
and matplotlib.

Steps:
  1. MBAR heat capacity on the potential energy from the samples with t >= 500 ns, and per 100 ns block
     (prometheus analyze -thermo-only) -> potential_500_1000ns/
  2. Production energies every fifth sample (20 ps) and exchange counts per pair (remd_export)
     -> gates_500_1000ns_energies.csv, gates_500_1000ns_exchange.csv
  3. Chain clusters per frame (two chains in contact when any bead pair is closer than 0.8 nm), the droplet's
     size, radius of gyration and radial density profile per slot in 100 ns windows (droplet) -> droplet/
  4. Droplet observables per slot with standard errors over 5 blocks (droplet_summary.py)
     -> droplet_500_1000ns.csv, droplet_profiles_500_1000ns.csv, droplet_summary_500_1000ns.txt
  5. Gates 2 and 3 at the maximum and every interior maximum (fus_gates.py, fus_interior_maxima.py)
     -> fus_gates_500_1000ns.json/.txt, fus_interior_maxima_500_1000ns.txt
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = '.exe' if sys.platform == 'win32' else ''
PROM, SYS, DST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
C172 = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else None
PY = sys.executable
SLOTS = 24
BEADS_PER_CHAIN = 163
WIN = '500_1000ns'
DST.mkdir(parents=True, exist_ok=True)
for tool in ('droplet', 'remd_export'):
    if not (HERE / (tool + EXE)).exists():
        sys.exit(f'{tool}{EXE} not found in {HERE}: run make there first')


def run(cmd, log, cwd=None):
    with open(log, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    print(f'  exit {r.returncode}: {Path(str(cmd[0])).name} {Path(str(cmd[1])).name}', flush=True)
    return r.returncode


print('MBAR', flush=True)
run([PROM, 'analyze', '-model', 'system.pmodel', '-manifest', 'out/remd_manifest.json', '-thermo-only',
     '-cv-energy', 'potential', '-cv-blocks', '5', '-mbar-start-ps', '500000', '-out', DST / f'potential_{WIN}',
     '-no-terminal-progress'], DST / f'potential_{WIN}.log', cwd=SYS)

print('energies and exchange records', flush=True)
run([HERE / ('remd_export' + EXE), SYS / 'out', '500000', '1e12', '5', DST / f'gates_{WIN}'],
    DST / f'remd_export_{WIN}.log')

print('droplet', flush=True)
(DST / 'droplet').mkdir(exist_ok=True)


def drop(k):
    with open(DST / 'droplet' / f'slot{k:03d}.log', 'w') as log:
        return subprocess.run([str(HERE / ('droplet' + EXE)), str(SYS / 'out' / f'replica_{k:03d}' / 'traj.ptraj'),
                               str(DST / 'droplet' / f'slot{k:03d}'), '100000', str(BEADS_PER_CHAIN), '0.8'],
                              stdout=log, stderr=subprocess.STDOUT).returncode


with ThreadPoolExecutor(4) as ex:
    print(f'  exits {sorted(set(ex.map(drop, range(SLOTS))))}', flush=True)

print('droplet summary, gates', flush=True)
run([PY, HERE / 'droplet_summary.py', DST / 'droplet', SYS / 'out' / 'remd_manifest.json', '500', '1000', '5', DST],
    DST / f'droplet_summary_{WIN}.txt')
run([PY, HERE / 'fus_gates.py', DST, WIN], DST / f'fus_gates_{WIN}.txt')
run([PY, HERE / 'fus_interior_maxima.py', DST, WIN], DST / f'fus_interior_maxima_{WIN}.txt')
if C172 is not None:
    run([PY, HERE / 'compare_c172.py', DST, C172, WIN], DST / f'compare_c172_{WIN}.txt')
