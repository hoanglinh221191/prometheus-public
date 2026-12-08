"""Droplet observables per temperature slot from tools/droplet output, over a time window.

usage: python droplet_summary.py DROPLET_DIR MANIFEST T0_NS T1_NS BLOCKS OUT_DIR
Writes OUT_DIR/droplet_{T0}_{T1}ns.csv: per slot the fraction of chains in the largest cluster, the second
cluster, the free chains, the droplet's radius of gyration, and the bead densities within 5 nm of the droplet
centre (rho_r5, dense) and beyond 22 nm (rho_r22, dilute), in mg/mL; each with the standard error over BLOCKS
equal time blocks. And OUT_DIR/droplet_profiles_{T0}_{T1}ns.csv: the radial profile per slot, the mean of the
100 ns windows inside [T0, T1).
"""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ddir, manifest, t0, t1, nblocks, out = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), \
    int(sys.argv[5]), Path(sys.argv[6])
MG = 174.874           # mg/mL per bead/nm^3 (105.31 g/mol per bead, as in sq_slab.py for this model)
# number of chains from the system's meta.env (SYSTEM/out/remd_manifest.json -> SYSTEM/meta.env)
CHAINS = int(next(l.split('=', 1)[1] for l in open(Path(manifest).parent.parent / 'meta.env')
                  if l.startswith('CHAINS=')))


def find(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find(v, key)
            if r is not None:
                return r
    return None


temps = find(json.load(open(manifest)), 'temperatures_k')
lo_ps, hi_ps = t0 * 1000, t1 * 1000
width = (hi_ps - lo_ps) / nblocks


def blocked(rows, key):
    means = [st.mean(key(r) for r in rows if lo_ps + b * width <= float(r['time_ps']) < lo_ps + (b + 1) * width)
             for b in range(nblocks)]
    return st.mean(means), st.stdev(means) / nblocks ** 0.5


cols = [('f_largest', lambda r: float(r['largest_chains']) / CHAINS),
        ('second_chains', lambda r: float(r['second_chains'])),
        ('free_chains', lambda r: float(r['free_chains'])),
        ('rg_nm', lambda r: float(r['rg_largest_nm'])),
        ('rho_r5_mg_ml', lambda r: float(r['rho_r5']) * MG),
        ('rho_r22_mg_ml', lambda r: float(r['rho_r22']) * MG)]
table = []
print(' slot     T   f_largest  2nd   free   Rg nm   rho(r<5) mg/mL   rho(r>22) mg/mL')
for k, T in enumerate(temps):
    rows = [r for r in csv.DictReader(open(ddir / f'slot{k:03d}_frames.csv')) if lo_ps <= float(r['time_ps']) < hi_ps]
    vals = [blocked(rows, f) for _, f in cols]
    table.append([k, T, len(rows)] + [x for v in vals for x in v])
    (fl, fle), (s2, _), (fr, _), (rg, _), (r5, r5e), (r22, r22e) = vals
    print(f'{k:4d}  {T:6.1f}  {fl:6.3f}±{fle:5.3f} {s2:5.1f} {fr:6.1f}  {rg:6.2f}  {r5:7.1f} ±{r5e:5.1f}   {r22:7.2f} ±{r22e:5.2f}')

tag = f'{t0:g}_{t1:g}ns'
with open(out / f'droplet_{tag}.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['slot', 'T_K', 'frames'] + [x for name, _ in cols for x in (name, name + '_sem')])
    w.writerows(table)

with open(out / f'droplet_profiles_{tag}.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['slot', 'T_K', 'windows', 'r_nm', 'shell_volume_nm3', 'rho_mg_ml', 'rho_outside_droplet_mg_ml'])
    for k, T in enumerate(temps):
        acc = defaultdict(lambda: [0.0, 0.0, 0.0])
        wins = set()
        for r in csv.DictReader(open(ddir / f'slot{k:03d}_profile.csv')):
            ws = float(r['window_start_ps'])
            if lo_ps <= ws and ws + 100000 <= hi_ps:
                wins.add(ws)
                a = acc[float(r['r_nm'])]
                a[0] = float(r['shell_volume_nm3'])
                a[1] += float(r['bead_density_nm3'])
                a[2] += float(r['outside_density_nm3'])
        for rr in sorted(acc):
            v, rho, rho_out = acc[rr]
            w.writerow([k, T, len(wins), rr, v, rho / len(wins) * MG, rho_out / len(wins) * MG])
print(f'wrote droplet_{tag}.csv and droplet_profiles_{tag}.csv')
