"""BigEarthNet v2's public index (Zenodo 10891137, metadata.parquet) against the 28,000 patches GEO-Bench-2 gives us (processor only).
How many training patches exist, are ours among them, do the labels agree, and does any validation or test patch of ours lie in the training split?
Test labels are not compared or read (ours are -1; the index's own are never looked at for our test patches). Writes reben_index.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
O = Path(__file__).resolve().parent
m = pd.read_parquet('/data/enric/data/reben/metadata_20261230/metadata.parquet'); print(list(m.columns)); print(m.drop(columns=['labels']).head(2).T)
R = Path('/data/enric/data/geobench2/benv2/tok'); idx = pd.read_parquet(R / 'index.parquet'); print(list(idx.columns)); print(idx.head(2).T)
y = np.load(R / 'labels19.npy'); out = {'patches in the release': len(m), 'by split': m['split'].value_counts().to_dict()}
full = dict(zip(m['patch_id'], m['split'])); ours = idx['patch_id'].astype(str)
out['ours by split'] = idx['split'].value_counts().to_dict()
for s in ('train', 'val', 'test'):
    sel = ours[idx['split'] == s]; got = [full.get(p) for p in sel]
    out[f'our {s} patches: the split the release gives them'] = pd.Series(got, dtype=object).value_counts(dropna=False).to_dict()
lab = m.loc[m['patch_id'].isin(set(ours[idx['split'] != 'test'])), ['patch_id', 'labels']]; lab = dict(zip(lab['patch_id'], lab['labels']))
names = sorted({c for v in lab.values() for c in v}); out['class names'] = names
tv = np.flatnonzero((idx['split'] != 'test').to_numpy())
A = np.zeros((len(tv), len(names)), np.int8); pos = {c: i for i, c in enumerate(names)}
for i, r in enumerate(tv):
    for c in lab.get(ours.iloc[r], []): A[i, pos[c]] = 1
Y = (y[tv] > 0).astype(np.int8); match = (A.T.astype(np.int64) @ Y + (1 - A).T.astype(np.int64) @ (1 - Y))   # agreeing patches, name x our class
best = match.argmax(1); out['each name maps to one of our classes'] = len(set(best.tolist())) == len(names) == Y.shape[1]
out['patches whose whole label set agrees'] = int((A == Y[:, best]).all(1).sum()); out['patches compared'] = len(tv)
rng = np.random.default_rng(0); out['control: the same with the patches shuffled'] = int((A == Y[rng.permutation(len(tv))][:, best]).all(1).sum())
ov = m[m['split'] == 'train']; per = pd.Series([c for v in ov['labels'] for c in v]).value_counts(); out['training patches by class in the release'] = per.to_dict()
yt = y[(idx['split'] == 'train').to_numpy()]; out['ours by class (same order as names)'] = {n: int(yt[:, b].sum()) for n, b in zip(names, best)}
for c in ('contains_seasonal_snow', 'contains_cloud_or_shadow'):
    if c in m.columns: out[c + ' in the training split'] = int(ov[c].sum())
print(json.dumps(out, indent=1, default=int)); json.dump(out, open(O / 'reben_index.json', 'w'), indent=1, default=int)
