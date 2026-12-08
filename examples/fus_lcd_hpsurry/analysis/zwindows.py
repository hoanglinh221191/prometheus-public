"""Order parameter and slab densities per 100 ns window for every slot (from zprofile frames).

usage: python zwindows.py ZPROFILE_DIR MANIFEST
Order = |<exp(2 pi i z / Lz)>| over all beads: ~0.01 for a homogeneous box (1/sqrt(N)), large for
one slab. rho_core / rho_far are bead densities within 5 nm of the slab centre and beyond 20 nm.
"""
import csv
import json
import sys
from collections import defaultdict

zdir, manifest = sys.argv[1], sys.argv[2]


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
print('mean order parameter per 100 ns window (slot: T)')
print('slot    T   ' + ' '.join(f'{w:>5d}' for w in range(0, 1000, 100)) + '   rho_core  rho_far (last 500 ns)')
for k, T in enumerate(temps):
    rows = list(csv.DictReader(open(f'{zdir}/slot{k:03d}_frames.csv')))
    win = defaultdict(list)
    for r in rows:
        win[min(int(float(r['time_ps']) // 100000), 9)].append(float(r['order_param']))
    late = [r for r in rows if float(r['time_ps']) >= 500000]
    rc = sum(float(r['rho_core']) for r in late) / len(late)
    rf = sum(float(r['rho_far']) for r in late) / len(late)
    print(f'{k:4d} {T:6.1f} ' + ' '.join(f'{sum(win[w]) / len(win[w]):5.3f}' for w in range(10))
          + f'   {rc:8.3f} {rf:8.3f}')
