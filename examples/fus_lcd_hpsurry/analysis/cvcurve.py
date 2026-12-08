import statistics as st
import sys
from collections import defaultdict

base = sys.argv[1]
KB = 0.008314462618
BONDS = 20736
BOND_BASELINE = 0.5 * KB * BONDS  # harmonic bonds: k_B/2 each

curve = []
for line in open(f'{base}/mbar_cv.dat'):
    if line.startswith('#'):
        continue
    T, E, sE, cv, scv = map(float, line.split())
    curve.append((T, E, cv))

blocks = defaultdict(list)
for line in open(f'{base}/mbar_block_cv.dat'):
    if line.startswith('#') or not line.strip():
        continue
    b, T, E, cv, *_ = line.split()
    blocks[int(b)].append((float(T), float(cv)))


def at(c, T, k=-1):
    return min(c, key=lambda r: abs(r[0] - T))[k]


probe = [290, 292, 295, 300, 305, 310, 320, 330, 340, 350, 355, 360, 365, 370]
print(f'bond baseline (k_B/2 x {BONDS}) = {BOND_BASELINE:.1f} kJ/mol/K')
print('   T    Cv_MBAR  block_mean  block_sd  block_sem   Cv-bond')
for T in probe:
    cv = at(curve, T)
    bv = [at(blocks[b], T) for b in sorted(blocks)]
    sd = st.stdev(bv)
    print(f'{T:5d}  {cv:8.2f}  {st.mean(bv):9.2f}  {sd:8.2f}  {sd/len(bv)**0.5:8.2f}  {cv-BOND_BASELINE:8.2f}')

ts = [r[0] for r in curve]
cvs = [r[2] for r in curve]
imax = max(range(len(cvs)), key=cvs.__getitem__)
imin = min(range(len(cvs)), key=cvs.__getitem__)
print(f'\nfull curve: max {cvs[imax]:.2f} at {ts[imax]:.1f} K, min {cvs[imin]:.2f} at {ts[imin]:.1f} K')
interior = [i for i in range(1, len(cvs) - 1) if cvs[i] > cvs[i - 1] and cvs[i] > cvs[i + 1]]
print('interior local maxima:', [(round(ts[i], 1), round(cvs[i], 2)) for i in interior])


def slope(c, t0, t1):
    return (at(c, t1) - at(c, t0)) / (t1 - t0)


print('\nslope dCv/dT (kJ/mol/K^2) on full curve:')
for a, b in [(290, 300), (300, 310), (310, 320), (320, 330), (330, 340), (340, 350), (350, 360), (360, 370)]:
    print(f'  {a}-{b}: {slope(curve, a, b):+.3f}')

print('\nper block: Cv(290), Cv(370), argmax T, slope 290-300, slope 300-310')
for b in sorted(blocks):
    c = blocks[b]
    tm = max(c, key=lambda r: r[1])[0]
    print(f'  block {b}: {at(c, 290):7.2f} {at(c, 370):7.2f}  {tm:6.1f}  {slope([(t, 0, v) for t, v in c], 290, 300):+.3f}  {slope([(t, 0, v) for t, v in c], 300, 310):+.3f}')

# consistency: d<U>/dT from MBAR mean energy vs fluctuation Cv
print('\nd<U>/dT (finite difference) vs fluctuation Cv:')
for T in (295, 330, 365):
    dE = (at(curve, T + 5, 1) - at(curve, T - 5, 1)) / (at(curve, T + 5, 0) - at(curve, T - 5, 0))
    print(f'  {T} K: dU/dT = {dE:.2f}, Cv = {at(curve, T):.2f}')
