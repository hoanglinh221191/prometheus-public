"""Critical point from slab coexistence densities (sq_slab.py output).

usage: python tc_fit.py SQ_SLAB_CSV
Fits rho_dense - rho_dilute = A (Tc - T)^beta with beta = 0.325 (3D Ising), linearised as
(delta rho)^(1/beta) = a - b T, so Tc = a / b; then the rectilinear diameter
(rho_dense + rho_dilute) / 2 = rho_c + B (Tc - T) gives rho_c. Several fit ranges show how much
the result depends on the choice; only slots with a clear slab are used.
"""
import csv
import sys

BETA = 0.325
rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(sys.argv[1]))]


def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b  # intercept, slope


print('fit range (K)        n    Tc (K)   rho_c (mg/mL)')
for lo, hi in [(290, 310), (290, 316), (290, 320), (296, 320), (302, 323)]:
    sel = [r for r in rows if lo <= r['T_K'] <= hi]
    ts = [r['T_K'] for r in sel]
    dr = [(r['rho_core_mg_ml'] - r['rho_far_mg_ml']) ** (1 / BETA) for r in sel]
    a, b = linfit(ts, dr)          # dr = a + b T, b < 0
    tc = -a / b
    diam = [(r['rho_core_mg_ml'] + r['rho_far_mg_ml']) / 2 for r in sel]
    c0, c1 = linfit(ts, diam)      # diameter = c0 + c1 T
    rho_c = c0 + c1 * tc
    print(f'{lo:5.0f}-{hi:<5.0f}        {len(sel):3d}   {tc:7.1f}   {rho_c:7.1f}')
