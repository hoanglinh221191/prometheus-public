"""Analysis of the slab system c172 with the settings of the paper (window 200-1000 ns of a 1 us run).

usage: python run_slab_analysis.py PROMETHEUS SYSTEM_DIR OUT_DIR

PROMETHEUS  the engine binary.
SYSTEM_DIR  the directory the run was started from (systems/c172 after the run): system.pmodel,
            system.pmodel.json.gz and the run output out/ (remd_manifest.json, replica_XXX/traj.ptraj, stat.pstat).
OUT_DIR     where the results go; its layout is that of reference/c172.

The C++ tools zprofile and remd_export must be built in this directory first (make). The Python steps need numpy
and matplotlib.

Steps:
  1. MBAR heat capacity on the potential energy from the samples with t >= 200 ns, and per 100 ns block
     (prometheus analyze -thermo-only) -> potential_200_1000ns/mbar_cv.dat, mbar_block_cv.dat, ...
  2. Production energies every fifth sample (20 ps) and exchange counts per pair (remd_export)
     -> gates_200_1000ns_energies.csv, gates_200_1000ns_exchange.csv
  3. Per-frame z profiles per slot, centred profiles in 100 ns windows (zprofile) -> zprofile/
  4. S(q_min), dense and dilute densities per slot with standard errors over 4 blocks (sq_slab.py)
     -> sq_slab_200_1000ns.csv
  5. Critical point from the coexistence densities (tc_fit.py) -> tc_fit.txt
  6. Gates 2 and 3, the two-branch test and the measured acceptance at the maximum (fus_gates.py), and every
     interior maximum (fus_interior_maxima.py) -> fus_gates.json, fus_gates.txt, fus_interior_maxima.txt
  7. Heat capacity per block at probe temperatures (blocks.py) and the figure (plot_phase.py)
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = '.exe' if sys.platform == 'win32' else ''
PROM, SYS, DST = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
PY = sys.executable
SLOTS = 24
DST.mkdir(parents=True, exist_ok=True)
for tool in ('zprofile', 'remd_export'):
    if not (HERE / (tool + EXE)).exists():
        sys.exit(f'{tool}{EXE} not found in {HERE}: run make there first')
model_json = SYS / 'system.pmodel.json'
if not model_json.exists():
    model_json = SYS / 'system.pmodel.json.gz'


def run(cmd, log, cwd=None):
    with open(log, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    print(f'  exit {r.returncode}: {Path(str(cmd[0])).name} {Path(str(cmd[1])).name}', flush=True)
    return r.returncode


print('MBAR', flush=True)
run([PROM, 'analyze', '-model', 'system.pmodel', '-manifest', 'out/remd_manifest.json', '-thermo-only',
     '-cv-energy', 'potential', '-cv-blocks', '8', '-mbar-start-ps', '200000', '-out', DST / 'potential_200_1000ns',
     '-no-terminal-progress'], DST / 'potential_200_1000ns.log', cwd=SYS)

print('energies and exchange records', flush=True)
run([HERE / ('remd_export' + EXE), SYS / 'out', '200000', '1e12', '5', DST / 'gates_200_1000ns'],
    DST / 'remd_export.log')

print('z profiles', flush=True)
(DST / 'zprofile').mkdir(exist_ok=True)


def zprof(k):
    with open(DST / 'zprofile' / f'slot{k:03d}.log', 'w') as log:
        return subprocess.run([str(HERE / ('zprofile' + EXE)), str(SYS / 'out' / f'replica_{k:03d}' / 'traj.ptraj'),
                               str(DST / 'zprofile' / f'slot{k:03d}'), '100000'],
                              stdout=log, stderr=subprocess.STDOUT).returncode


with ThreadPoolExecutor(4) as ex:
    print(f'  exits {sorted(set(ex.map(zprof, range(SLOTS))))}', flush=True)

print('slab densities, critical point, gates', flush=True)
run([PY, HERE / 'sq_slab.py', DST / 'zprofile', SYS / 'out' / 'remd_manifest.json', model_json, '200', '1000', '4',
     DST / 'sq_slab_200_1000ns.csv'], DST / 'sq_slab_200_1000ns.txt')
run([PY, HERE / 'tc_fit.py', DST / 'sq_slab_200_1000ns.csv'], DST / 'tc_fit.txt')
run([PY, HERE / 'fus_gates.py', DST], DST / 'fus_gates.txt')
run([PY, HERE / 'fus_interior_maxima.py', DST], DST / 'fus_interior_maxima.txt')
run([PY, HERE / 'blocks.py', DST / 'potential_200_1000ns' / 'mbar_block_cv.dat'], DST / 'blocks.txt')
run([PY, HERE / 'plot_phase.py', DST], DST / 'plot_phase.txt')
