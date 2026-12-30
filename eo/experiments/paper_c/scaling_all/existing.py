"""The runs that existed before the plan, unrounded, from their stored reads (validation, K = 8). p400_s42 comes from C16.4's official read, never from my early count. Writes existing.json."""
import json
from pathlib import Path
T = Path('/data/enric/reports/paper_c/thread1/c16'); ROWS = ('ben/S2', 'ben/S1S2', 'pastis/map', 'cloudsen12/map', 'kurosiwo/map'); R = {}; src = {}
c1, c2 = T / 'c161/result/20261222_0303/c16.json', T / 'c162/result/20261224_075507/c162.json'; c, d = json.load(open(c1)), json.load(open(c2))
for s in (42, 43, 44, 45, 46): R[f'today_s{s}'] = {r: c['m1']['rows'][r]['values'][str(s)] for r in ROWS}; src[f'today_s{s}'] = str(c1)
R['len2_s42'] = {r: c['arms']['eeq']['cells'][r]['value'] for r in ROWS}; src['len2_s42'] = str(c1)
for s in (42, 43, 44): R[f'same_s{s}'] = {r: d['rows'][r]['seeds'][str(s)] for r in ROWS}; src[f'same_s{s}'] = str(c2)
for r in ROWS:
    for s in (42, 43, 44): assert abs(d['rows'][r]['m1_seeds'][str(s)] - R[f'today_s{s}'][r]) < 1e-9
json.dump({'runs': R, 'source': src, 'missing': ['p400_s42: waits for the official read']}, open(Path(__file__).with_name('existing.json'), 'w'), indent=1); print({k: round(sum(v.values()) / 5, 3) for k, v in R.items()})
