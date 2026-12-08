"""Every interior maximum of the FUS MBAR Cv (smoothed as in fus_gates.py) with its prominence, Gate 3
at its rung, and whether the 100-ns block curves reproduce it.  usage: python fus_interior_maxima.py ANALYSIS_DIR"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
WIN = sys.argv[2] if len(sys.argv) > 2 else '200_1000ns'   # c020cube: 500_1000ns, after the droplet has relaxed
R = 0.0083144621


def gf(y, sigma):
    r = int(4 * sigma + 0.5); x = np.arange(-r, r + 1); k = np.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
    return np.convolve(np.concatenate([y[r - 1::-1], y, y[:-r - 1:-1]]), k, mode='valid')


def maxima(Tg, cv, sigma):
    sm = gf(cv, sigma); A = np.percentile(np.abs(cv - sm), 95); out = []
    for j in range(1, len(sm) - 1):
        if sm[j] >= sm[j - 1] and sm[j] > sm[j + 1]:
            left, right = sm[:j + 1], sm[j:]
            hl = np.nonzero(left > sm[j])[0]; lmin = left[(hl[-1] if len(hl) else 0):].min()
            hr = np.nonzero(right > sm[j])[0]; rmin = right[:(hr[0] if len(hr) else len(right))].min()
            out.append((float(Tg[j]), float(sm[j]), float((sm[j] - max(lmin, rmin)) / A)))
    return out, A, sm


d = root / f'potential_{WIN}'
Tg = np.array([float(l.split()[0]) for l in open(d / 'mbar_cv.dat') if not l.startswith('#')])
cv = np.array([float(l.split()[3]) for l in open(d / 'mbar_cv.dat') if not l.startswith('#')])
# smoothing on the uniform 200-point grid only (the ladder temperatures inserted in it are left out), as fus_gates.py
step = (Tg.max() - Tg.min()) / 199
on = np.abs((Tg - Tg.min()) / step - np.round((Tg - Tg.min()) / step)) < 1e-6
sigma = 0.02 * 199
mx, A, sm = maxima(Tg[on], cv[on], sigma)
G = json.load(open(root / ('fus_gates.json' if WIN == '200_1000ns' else f'fus_gates_{WIN}.json')))
D = np.array(G['D_per_pair']); med = np.median(D)
ex = list(csv.DictReader(open(root / f'gates_{WIN}_exchange.csv')))
mid = np.array([0.5 * (float(r['T_lower']) + float(r['T_upper'])) for r in ex])
blocks = defaultdict(list)
for l in open(d / 'mbar_block_cv.dat'):
    if l.startswith('#') or not l.strip():
        continue
    b, t, e, c, *_ = l.split(); blocks[int(b)].append(float(c))
print(f'ripple A = {A:.2f}; interior maxima of the smoothed curve with prominence >= 1 A:')
for T, h, p in mx:
    if p < 1:
        continue
    pair = int(np.argmin(np.abs(mid - T)))
    found = []
    for b in sorted(blocks):
        bm, bA, bsm = maxima(Tg[on], np.array(blocks[b])[on], sigma)
        near = [x for x in bm if abs(x[0] - T) <= 3.0 and x[2] >= 1]
        found.append(f'{near[0][0]:.1f}' if near else '-')
    print(f'  T {T:6.1f} K  Cv {h:6.1f}  prominence {p:5.2f} A  rung {pair} D {D[pair]:.2f} B {D[pair] / med:.2f}'
          f'  BC {G["two_branch"]["BC_all_slots"][pair]:.3f}/{G["two_branch"]["BC_all_slots"][pair + 1]:.3f}'
          f'  blocks: {" ".join(found)}')
