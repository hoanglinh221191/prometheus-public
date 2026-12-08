import sys
from collections import defaultdict

path = sys.argv[1]
rows = defaultdict(list)
with open(path) as f:
    for line in f:
        if line.startswith('#') or not line.strip():
            continue
        b, T, E, cv, conv, res, pT, pcv = line.split()
        rows[int(b)].append((float(T), float(E), float(cv)))

probe = [290, 295, 300, 310, 320, 330, 340, 350, 360, 370]


def at(curve, T):
    return min(curve, key=lambda r: abs(r[0] - T))


print('Cv (kJ/mol/K) per 100-ns block at probe temperatures')
print('blk ' + ' '.join(f'{t:7d}' for t in probe) + '   argmin_T  argmax_T(T>=300)')
for b in sorted(rows):
    c = rows[b]
    vals = [at(c, t)[2] for t in probe]
    tmin = min(c, key=lambda r: r[2])[0]
    tmax = max((r for r in c if r[0] >= 300), key=lambda r: r[2])[0]
    print(f'{b:3d} ' + ' '.join(f'{v:7.2f}' for v in vals) + f'   {tmin:7.1f}  {tmax:7.1f}')

print()
print('<U> (kJ/mol) per block at probe temperatures')
print('blk ' + ' '.join(f'{t:8d}' for t in probe))
for b in sorted(rows):
    c = rows[b]
    print(f'{b:3d} ' + ' '.join(f'{at(c, t)[1]:8.1f}' for t in probe))
