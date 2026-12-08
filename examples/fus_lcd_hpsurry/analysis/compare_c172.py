"""c020cube against the c172 slab binodal: does the heat-capacity maximum at 20 mg/mL sit where the droplet
dissolves, and where the c172 dilute branch reaches 20 mg/mL?

usage: python compare_c172.py C020CUBE_ANALYSIS_DIR C172_ANALYSIS_DIR [WINDOW]
WINDOW of c020cube, default 200_1000ns (500_1000ns: after its relaxation). Reads potential_WINDOW/mbar_cv.dat and mbar_block_cv.dat and droplet_WINDOW.csv of c020cube, and
sq_slab_200_1000ns.csv of c172 (dense |dz| < 5 nm, dilute |dz| > 20 nm, slots below its T_c). Writes
figures/c020cube_vs_c172_WINDOW.{png,pdf} and prints the numbers.
"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

cube, slab = Path(sys.argv[1]), Path(sys.argv[2])
win = sys.argv[3] if len(sys.argv) > 3 else '200_1000ns'
C_BOX = 20.0                      # mg/mL
TC_SLAB = 327.0                   # coexistence fit of c172 (fus_joint_bootstrap.py, T <= 320 K)


def mbar(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]
    return np.array([[float(r[0]), float(r[3])] for r in rows])


cv = mbar(cube / f'potential_{win}' / 'mbar_cv.dat')
blocks = {}
for l in open(cube / f'potential_{win}' / 'mbar_block_cv.dat'):
    if l.startswith('#') or not l.strip():
        continue
    f = l.split()
    blocks.setdefault(int(f[0]), []).append((float(f[1]), float(f[3])))
interior = (cv[:, 0] > cv[0, 0] + 1.0) & (cv[:, 0] < cv[-1, 0] - 1.0)
j = np.argmax(np.where(interior, cv[:, 1], -np.inf))
block_peaks = []
for b in sorted(blocks):
    a = np.array(blocks[b])
    m = (a[:, 0] > a[0, 0] + 1.0) & (a[:, 0] < a[-1, 0] - 1.0)
    block_peaks.append(a[np.argmax(np.where(m, a[:, 1], -np.inf)), 0])
print(f'c020cube MBAR Cv: interior maximum {cv[j, 1]:.1f} kJ/mol/K at {cv[j, 0]:.2f} K; '
      f'global maximum at {cv[np.argmax(cv[:, 1]), 0]:.2f} K')
print('  block maxima (interior):', ' '.join(f'{t:.1f}' for t in block_peaks))

d = list(csv.DictReader(open(cube / f'droplet_{win}.csv')))
T = np.array([float(r['T_K']) for r in d])
fl = np.array([float(r['f_largest']) for r in d])
fle = np.array([float(r['f_largest_sem']) for r in d])
r5 = np.array([float(r['rho_r5_mg_ml']) for r in d])
r5e = np.array([float(r['rho_r5_mg_ml_sem']) for r in d])
r22 = np.array([float(r['rho_r22_mg_ml']) for r in d])
r22e = np.array([float(r['rho_r22_mg_ml_sem']) for r in d])

s = list(csv.DictReader(open(slab / 'sq_slab_200_1000ns.csv')))
Ts = np.array([float(r['T_K']) for r in s])
dense = np.array([float(r['rho_core_mg_ml']) for r in s])
dil = np.array([float(r['rho_far_mg_ml']) for r in s])
ok = Ts < TC_SLAB - 2.0
# where the c172 dilute branch reaches the box concentration (linear in log c between slots)
k = np.nonzero(dil[ok] >= C_BOX)[0][0]
t_b = Ts[ok][k - 1] + (np.log(C_BOX) - np.log(dil[ok][k - 1])) / (np.log(dil[ok][k]) - np.log(dil[ok][k - 1])) * \
    (Ts[ok][k] - Ts[ok][k - 1])
half = np.nonzero(fl < 0.5)[0]
t_half = None
if len(half) and half[0] > 0:
    i = half[0]
    t_half = T[i - 1] + (0.5 - fl[i - 1]) / (fl[i] - fl[i - 1]) * (T[i] - T[i - 1])
print(f'c172 dilute branch reaches {C_BOX:g} mg/mL at {t_b:.1f} K (log-linear between slots)')
print(f'c020cube droplet holds half of the chains up to {t_half:.1f} K' if t_half else 'no half-dissolution crossing')

print('\n   T     f_largest      rho(r<5)       rho(r>22)     c172 at this T: dense  dilute')
for i in range(len(T)):
    dn = np.interp(T[i], Ts[ok], dense[ok]) if Ts[ok][0] <= T[i] <= Ts[ok][-1] else np.nan
    dl = np.exp(np.interp(T[i], Ts[ok], np.log(dil[ok]))) if Ts[ok][0] <= T[i] <= Ts[ok][-1] else np.nan
    print(f'{T[i]:6.1f}  {fl[i]:5.3f}±{fle[i]:5.3f}  {r5[i]:6.1f}±{r5e[i]:4.1f}  {r22[i]:7.2f}±{r22e[i]:5.2f}'
          f'          {dn:6.1f}  {dl:6.2f}')

out = cube / 'figures'
out.mkdir(exist_ok=True)
INK, MUTED, BLUE, ORANGE, RED = '#0b0b0b', '#898781', '#2a78d6', '#eb6834', '#c0392b'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK, 'xtick.direction': 'in', 'ytick.direction': 'in'})
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))

a = ax[0]
a.plot(cv[:, 0], cv[:, 1], color=BLUE, lw=1.6, label='MBAR, ' + win.replace('_', '-').replace('ns', ' ns'))
a.axvline(t_b, color=RED, ls=':', lw=1.2, label=f'c172 dilute branch = {C_BOX:g} mg/mL')
a.plot(cv[j, 0], cv[j, 1], 'o', color=BLUE)
a.annotate(f'{cv[j, 0]:.1f} K', (cv[j, 0], cv[j, 1]), xytext=(-55, -4), textcoords='offset points')
a.set_xlabel('T (K)'); a.set_ylabel('$C_V$ (kJ mol$^{-1}$ K$^{-1}$)'); a.set_title('A. Heat capacity, 20 mg/mL cube', loc='left')
a.legend(frameon=False, fontsize=7.5, loc='lower left')

a = ax[1]
a.errorbar(T, fl, yerr=fle, fmt='o-', color=BLUE, ms=3.5, lw=1.2, label='chains in largest cluster')
a.axvline(t_b, color=RED, ls=':', lw=1.2)
a.axvline(cv[j, 0], color=BLUE, ls='--', lw=1.0, label='$C_V$ maximum')
a.set_xlabel('T (K)'); a.set_ylabel('fraction of chains'); a.set_ylim(-0.02, 1.05)
a.set_title('B. Droplet size', loc='left'); a.legend(frameon=False, fontsize=7.5, loc='lower left')

a = ax[2]
a.plot(dense[ok], Ts[ok], 'o', color=MUTED, ms=4, label='c172 slab, dense')
a.plot(dil[ok], Ts[ok], 's', mfc='none', color=MUTED, ms=4, label='c172 slab, dilute')
drop = fl > 0.5
a.plot(r5[drop], T[drop], 'o', color=BLUE, ms=4, label='c020cube droplet, r < 5 nm')
a.plot(r22[drop], T[drop], 's', mfc='none', color=BLUE, ms=4, label='c020cube, r > 22 nm')
a.axvline(C_BOX, color=ORANGE, lw=1.0, label='box concentration')
a.axhline(cv[j, 0], color=BLUE, ls='--', lw=1.0)
a.set_xscale('symlog', linthresh=1.0); a.set_xlim(0, 800)
a.set_xlabel('concentration (mg/mL)'); a.set_ylabel('T (K)'); a.set_title('C. Coexistence', loc='left')
a.legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out / f'c020cube_vs_c172_{win}.{ext}', dpi=200)
print(f'wrote {out}/c020cube_vs_c172_{win}.png')
