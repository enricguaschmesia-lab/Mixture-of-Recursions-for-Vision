"""Noise of the one model's downstream scores and what each planned curve can resolve (validation, K = 8; processor only).
Reads only stored scores: M1' at five seeds (c16.json 'm1'), the share-halved arm at three seeds and the arm with twice the task passes
(their decode records), and the 393M one model at seed 42. Writes noise.json beside this file."""
import json, math, glob
from pathlib import Path
import numpy as np
from scipy import stats
OUT = Path(__file__).resolve().parent
R = Path('/data/enric/reports/paper_c/thread1/c16')
ROWS = ['ben/S2', 'ben/S1S2', 'pastis/map', 'cloudsen12/map', 'kurosiwo/map']
c16 = json.load(open(R / 'c161/result/20261222_0303/c16.json'))
m1 = np.array([[c16['m1']['rows'][r]['values'][str(s)] for r in ROWS] for s in (42, 43, 44, 45, 46)])
eh = [[c16['arms']['ehalf']['cells'][r]['value'] for r in ROWS]]
eeq = np.array([c16['arms']['eeq']['cells'][r]['value'] for r in ROWS])
files = sorted(glob.glob(str(R / 'c162/result/**/*.json'), recursive=True))
out = {'rows': ROWS, 'c162_result_files': files}
for f in files:
    d = json.load(open(f))
    out.setdefault('c162_keys', {})[f] = list(d)[:20] if isinstance(d, dict) else str(type(d))
mean5 = m1.mean(1)
out['m1_mean_over_rows_by_seed'] = mean5.tolist()
out['m1_mean'] = float(mean5.mean()); out['m1_sd_of_mean'] = float(mean5.std(ddof=1))
out['m1_row_sd'] = dict(zip(ROWS, m1.std(0, ddof=1).tolist()))
out['m1_row_corr'] = np.corrcoef(m1.T).round(2).tolist()
out['if_rows_independent_sd_of_mean'] = float(np.sqrt((m1.var(0, ddof=1)).sum()) / 5)
out['eeq_minus_m1'] = dict(zip(ROWS, (eeq - m1.mean(0)).tolist())); out['eeq_mean_minus_m1'] = float((eeq - m1.mean(0)).mean())
print(json.dumps(out, indent=1))
json.dump(out, open(OUT / 'noise.json', 'w'), indent=1)
