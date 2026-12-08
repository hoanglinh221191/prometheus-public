"""Figure: Cv(T), S(q_min)(T) and the coexistence curve of the HPS-Urry FUS LCD slab REMD run.

usage: python plot_phase.py ANALYSIS_DIR
Reads potential_200_1000ns/mbar_cv.dat and mbar_block_cv.dat (MBAR, potential energy, 200-1000 ns)
and sq_slab_200_1000ns.csv (sq_slab.py). Writes figures/phase_cv_sq.{png,svg,pdf} and the plotted
numbers as figures/phase_cv_sq_*.csv.
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
mbar = root / 'potential_200_1000ns'
out = root / 'figures'
out.mkdir(exist_ok=True)

INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE = '#2a78d6', '#eb6834'
BETA = 0.325
BOX_MG_ML = 20864 / (20.0 * 20.0 * 53.13725) * 105.31 / 0.602214076  # total concentration

# --- Cv: MBAR curve and the spread of the per-block curves (standard error)
curve = []
for line in open(mbar / 'mbar_cv.dat'):
    if not line.startswith('#'):
        t, e, se, cv, scv = map(float, line.split())
        curve.append((t, cv))
blocks = defaultdict(list)
peaks = {}
for line in open(mbar / 'mbar_block_cv.dat'):
    if line.startswith('#') or not line.strip():
        continue
    b, t, e, cv, conv, res, pt, pcv = line.split()
    blocks[int(b)].append((float(t), float(cv)))
    peaks[int(b)] = float(pt)
nb = len(blocks)
sem = [st.stdev(blocks[b][i][1] for b in blocks) / nb ** 0.5 for i in range(len(curve))]
tpk, cvpk = max(curve, key=lambda r: r[1])
tpk_sem = st.stdev(peaks.values()) / nb ** 0.5

# --- S(q_min) and slab densities
rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(root / 'sq_slab_200_1000ns.csv'))]

# --- coexistence fit on slots with a clear slab (T <= 320 K)
fit = [r for r in rows if r['T_K'] <= 320]
xs = [r['T_K'] for r in fit]
ys = [(r['rho_core_mg_ml'] - r['rho_far_mg_ml']) ** (1 / BETA) for r in fit]
mx, my = st.mean(xs), st.mean(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
tc = mx - my / slope
amp = (-slope) ** BETA                       # delta rho = amp (Tc - T)^beta
ds = [(r['rho_core_mg_ml'] + r['rho_far_mg_ml']) / 2 for r in fit]
md = st.mean(ds)
dslope = sum((x - mx) * (d - md) for x, d in zip(xs, ds)) / sum((x - mx) ** 2 for x in xs)
rho_c = md + dslope * (tc - mx)

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.titlecolor': INK, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'legend.fontsize': 8})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
for ax in axes:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.set_xlim(288, 372)
    ax.set_xlabel('Temperature (K)')
    ax.axvline(tpk, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)

ax = axes[0]
ts = [t for t, _ in curve]
cv = [c for _, c in curve]
ax.fill_between(ts, [c - s for c, s in zip(cv, sem)], [c + s for c, s in zip(cv, sem)], color=BLUE,
                alpha=0.18, linewidth=0)
ax.plot(ts, cv, color=BLUE, linewidth=1.6)
ax.set_title('a  Heat capacity (MBAR)')
ax.set_ylabel('$C_V$ (kJ mol$^{-1}$ K$^{-1}$)')
ax.annotate(f'peak {tpk:.1f} ± {tpk_sem:.1f} K', xy=(tpk, cvpk), xytext=(tpk + 6, cvpk - 10), color=INK,
            fontsize=8, arrowprops={'arrowstyle': '-', 'color': MUTED, 'linewidth': 0.8})

ax = axes[1]
T = [r['T_K'] for r in rows]
ax.errorbar(T, [r['S_qmin'] for r in rows], yerr=[r['S_qmin_sem'] for r in rows], color=BLUE, marker='o',
            markersize=4, linewidth=1.4, elinewidth=0.8, capsize=0)
ax.set_yscale('log')
ax.set_title('b  Slab order, $S(q_{min})$')
ax.set_ylabel('$S(q_{min})$, $q_{min} = 2\\pi/L_z$')

ax = axes[2]
two = [r for r in rows if r['order'] > 0.3]   # slab present
ax.errorbar([r['T_K'] for r in two], [r['rho_core_mg_ml'] for r in two], yerr=[r['rho_core_sem'] for r in two],
            color=BLUE, marker='o', markersize=4, linestyle='none', elinewidth=0.8, label='dense phase')
ax.errorbar([r['T_K'] for r in two], [r['rho_far_mg_ml'] for r in two], yerr=[r['rho_far_sem'] for r in two],
            color=ORANGE, marker='s', markersize=4, linestyle='none', elinewidth=0.8, label='dilute phase')
tt = [290 + i * (tc - 290) / 200 for i in range(201)]
dia = [rho_c + dslope * (t - tc) for t in tt]
half = [amp * max(tc - t, 0) ** BETA / 2 for t in tt]
ax.plot(tt, [d + h for d, h in zip(dia, half)], color=BLUE, linewidth=1.0, alpha=0.7)
ax.plot(tt, [d - h for d, h in zip(dia, half)], color=ORANGE, linewidth=1.0, alpha=0.7)
ax.plot([tc], [rho_c], marker='*', markersize=10, color=INK, linestyle='none', label='critical point (fit)')
ax.axhline(BOX_MG_ML, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
ax.text(291, BOX_MG_ML + 8, f'box {BOX_MG_ML:.0f} mg/mL', color=INK2, fontsize=7.5)
ax.set_title('c  Coexistence densities')
ax.set_ylabel('Concentration (mg/mL)')
ax.annotate(f'$T_c$ = {tc:.1f} K\n$\\rho_c$ = {rho_c:.0f} mg/mL', xy=(tc, rho_c), xytext=(338, 270), color=INK,
            fontsize=8, arrowprops={'arrowstyle': '-', 'color': MUTED, 'linewidth': 0.8})
ax.legend(loc='upper right')

for ext in ('png', 'svg', 'pdf'):
    fig.savefig(out / f'phase_cv_sq.{ext}', dpi=300 if ext == 'png' else None)

with open(out / 'phase_cv_sq_cv.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['T_K', 'Cv_kJmol_K', 'Cv_block_sem'])
    w.writerows([[t, c, s] for (t, c), s in zip(curve, sem)])
print(f'Cv peak {cvpk:.1f} kJ/mol/K at {tpk:.2f} K; block peak T sem {tpk_sem:.2f} K over {nb} blocks')
print(f'coexistence fit (T <= 320 K): Tc = {tc:.2f} K, rho_c = {rho_c:.1f} mg/mL; box {BOX_MG_ML:.1f} mg/mL')
print('block peak temperatures:', ', '.join(f'{peaks[b]:.1f}' for b in sorted(peaks)))
