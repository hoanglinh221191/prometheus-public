"""S(q_min) and slab densities per temperature slot from zprofile frames.

usage: python sq_slab.py ZPROFILE_DIR MANIFEST MODEL_JSON T0_NS T1_NS BLOCKS OUT_CSV
S(q_min) = |sum_j exp(2 pi i z_j / Lz)|^2 / N = N * order^2, q_min = 2 pi / Lz, over all beads.
rho_core (|dz| < 5 nm from the slab centre) and rho_far (|dz| > 20 nm) are bead densities; they
read as dense and dilute densities only where a slab exists (order >> 1/sqrt(chains)).
Uncertainty: standard error over BLOCKS equal time blocks of [T0, T1).
"""
import csv
import gzip
import json
import statistics as st
import sys

zdir, manifest, model_json, t0, t1, nblocks, out = sys.argv[1:8]
t0, t1, nblocks = float(t0) * 1000, float(t1) * 1000, int(nblocks)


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
model = json.load(gzip.open(model_json) if model_json.endswith('.gz') else open(model_json))['model']
masses = [p['mass'] for p in model['particles']]
n = len(masses)
bead_mass = sum(masses) / n                      # g/mol per bead
to_mg_ml = bead_mass / 602.214076               # beads/nm^3 -> g/L (= mg/mL)
print(f'{n} beads, mean bead mass {bead_mass:.2f} g/mol; 1 bead/nm^3 = {to_mg_ml * 1000:.1f} mg/mL')


def blocked(rows, key):
    width = (t1 - t0) / nblocks
    means = []
    for b in range(nblocks):
        lo, hi = t0 + b * width, t0 + (b + 1) * width
        vals = [key(r) for r in rows if lo <= float(r['time_ps']) < hi]
        means.append(st.mean(vals))
    return st.mean(means), st.stdev(means) / nblocks ** 0.5


table = []
print(' slot     T     S(q_min)    sem    order   rho_core mg/mL  rho_far mg/mL')
for k, T in enumerate(temps):
    rows = list(csv.DictReader(open(f'{zdir}/slot{k:03d}_frames.csv')))
    sq, sq_e = blocked(rows, lambda r: n * float(r['order_param']) ** 2)
    order, _ = blocked(rows, lambda r: float(r['order_param']))
    rc, rc_e = blocked(rows, lambda r: float(r['rho_core']))
    rf, rf_e = blocked(rows, lambda r: float(r['rho_far']))
    table.append([k, T, sq, sq_e, order, rc * to_mg_ml * 1000, rc_e * to_mg_ml * 1000,
                  rf * to_mg_ml * 1000, rf_e * to_mg_ml * 1000])
    print(f'{k:4d}  {T:6.1f}  {sq:10.1f} {sq_e:7.1f}  {order:6.3f}  {table[-1][5]:8.1f} ±{table[-1][6]:4.1f}'
          f'  {table[-1][7]:7.2f} ±{table[-1][8]:5.2f}')

with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['slot', 'T_K', 'S_qmin', 'S_qmin_sem', 'order', 'rho_core_mg_ml', 'rho_core_sem',
                'rho_far_mg_ml', 'rho_far_sem'])
    w.writerows(table)
