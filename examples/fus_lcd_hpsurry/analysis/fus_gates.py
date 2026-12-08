"""Apply the LJ paper's checks (Gates 2 and 3, two-branch test, measured acceptance) to the FUS LCD
HPS-Urry REMD run, with the definitions of manuscript_vdw_mbar/v4/analysis_cloud/gates.py.

usage: python fus_gates.py ANALYSIS_DIR [WINDOW]
Inputs: potential_200_1000ns/mbar_cv.dat (MBAR on the potential energy, 200-1000 ns),
gates_200_1000ns_energies.csv and _exchange.csv (tools/remd_export, 20 ps sampling).
Gate 2 smoothing: Gaussian of 2% of the ladder range (4 grid points of 0.40 K), the same fraction as
the LJ analysis (12 points of 0.0015 T* on a 0.911 T* ladder).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

R = 0.0083144621
root = Path(sys.argv[1])
WIN = sys.argv[2] if len(sys.argv) > 2 else '200_1000ns'   # c020cube: 500_1000ns, after the droplet has relaxed


def gaussian_filter1d(y, sigma):
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    yp = np.concatenate([y[r - 1::-1], y, y[:-r - 1:-1]])   # scipy 'reflect'
    return np.convolve(yp, k, mode='valid')


Tg, cv = [], []
for line in open(root / f'potential_{WIN}' / 'mbar_cv.dat'):
    if not line.startswith('#'):
        t, e, se, c, sc = map(float, line.split())
        Tg.append(t); cv.append(c)
Tg, cv = np.array(Tg), np.array(cv)
jraw = int(np.argmax(cv))
# The MBAR grid is a uniform grid of 200 points with the ladder temperatures inserted. The smoothing runs on the
# uniform points only, so that the Gaussian has the same width in temperature everywhere (as in the heat-capacity
# engine's peak rule and in the LJ analysis).
step = (Tg.max() - Tg.min()) / 199
on = np.abs((Tg - Tg.min()) / step - np.round((Tg - Tg.min()) / step)) < 1e-6
Tu, cu = Tg[on], cv[on]
assert len(Tu) == 200, len(Tu)
sigma = 0.02 * (len(Tu) - 1)
sm = gaussian_filter1d(cu, sigma)
A = np.percentile(np.abs(cu - sm), 95)
j = int(np.argmax(sm))
prom = (sm[j] - max(sm[:j + 1].min(), sm[j:].min())) / A
band = Tu[sm >= sm[j] - A]
dTloc = (band.max() - band.min()) / (Tu.max() - Tu.min())


rows = list(csv.reader(open(root / f'gates_{WIN}_energies.csv')))
X = np.array([[float(v) for v in r[1:]] for r in rows[1:]]).T          # (K, n)
ex = [r for r in csv.DictReader(open(root / f'gates_{WIN}_exchange.csv'))]
T = np.array([float(r['T_lower']) for r in ex] + [float(ex[-1]['T_upper'])])
K, n = X.shape
beta = 1 / (R * T)
Em = X.mean(axis=1)
D = (beta[:-1] - beta[1:]) * (Em[1:] - Em[:-1])
mid = 0.5 * (T[1:] + T[:-1])
pair = int(np.argmin(np.abs(mid - Tg[jraw])))      # rung of the maximum as it would be reported
med = np.median(D)

nb, nboot = 24, 4000
L = n // nb
bm = X[:, :L * nb].reshape(K, nb, L).mean(axis=2)
rng = np.random.default_rng(0)
Bs, Ds = np.empty(nboot), np.empty(nboot)
for b in range(nboot):
    e = bm[:, rng.integers(0, nb, nb)].mean(axis=1)
    d = (beta[:-1] - beta[1:]) * (e[1:] - e[:-1])
    Ds[b], Bs[b] = d[pair], d[pair] / np.median(d)


def bc(x):
    x = np.asarray(x); m = len(x)
    g = ((x - x.mean()) ** 3).mean() / x.std() ** 3
    k = ((x - x.mean()) ** 4).mean() / x.std() ** 4 - 3
    return (g ** 2 + 1) / (k + 3 * (m - 1) ** 2 / ((m - 2) * (m - 3)))


acc = [int(r['accepted']) / int(r['attempts']) for r in ex]
res = {
    'gate2': {'smoothing_sigma_K': round(sigma * step, 3), 'ripple_A': round(A, 2),
              'A_rel_peak': round(A / sm[j], 4), 'T_max_smoothed_K': round(Tu[j], 2),
              'T_max_raw_K': round(Tg[jraw], 2), 'prominence_A': round(prom, 2),
              'dTloc_fraction': round(dTloc, 4), 'peak_cv': round(sm[j], 1)},
    'gate3': {'pair': pair, 'T_pair_K': [round(T[pair], 2), round(T[pair + 1], 2)],
              'D_at_max': round(D[pair], 3), 'D_se': round(Ds.std(ddof=1), 3), 'median_D': round(med, 3),
              'B': round(D[pair] / med, 3), 'B_se': round(Bs.std(ddof=1), 3),
              'B_max_over_ladder': round(float((D / med).max()), 3),
              'p_both_ge_3': float(np.mean((Bs >= 3) & (Ds >= 3)))},
    'two_branch': {'BC_lower': round(bc(X[pair]), 3), 'BC_upper': round(bc(X[pair + 1]), 3),
                   'BC_all_slots': [round(bc(X[s]), 3) for s in range(K)]},
    'acceptance': {'measured_at_pair': round(acc[pair], 4),
                   'erfc_expectation': round(math.erfc(math.sqrt(D[pair]) / 2), 4),
                   'R_acc': round(acc[pair] / math.erfc(math.sqrt(D[pair]) / 2), 3),
                   'per_pair': [round(a, 4) for a in acc]},
    'D_per_pair': [round(d, 3) for d in D],
    'samples_per_slot': n,
}
(root / ('fus_gates.json' if WIN == '200_1000ns' else f'fus_gates_{WIN}.json')).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ('D_per_pair',)}, indent=1)[:3000])
print('D per pair:', res['D_per_pair'])
