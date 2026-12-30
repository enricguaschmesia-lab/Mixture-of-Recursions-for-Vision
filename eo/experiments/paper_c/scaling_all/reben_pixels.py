"""Why do 31% of the optical tokens differ between the two versions of BigEarthNet? (processor only)
On 600 of our 20,000 training patches: the stored pixels of the four bands with 10 m pixels, which neither version resamples, old against new.
Equal pixels there would leave only the resampling of the coarser bands as a reason. Control: the same on another patch's pixels. Also counts where
the pixels of the 237,871 training patches lie. Writes reben_pixels.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
O = Path(__file__).resolve().parent; V1, V2 = Path('/data/enric/data/BigEarthNet'), Path('/data/enric/data/geobench2/benv2')
m = pd.read_parquet('/data/enric/data/reben/metadata_20261230/metadata.parquet', columns=['patch_id', 'split', 's1_name', 's2v1_name'])
i1 = pq.read_table(V1 / 'index_v1.parquet', columns=['row', 's2', 's1']).to_pandas(); r1 = dict(zip(i1['s2'], i1['row'])); out = {}
where = {}
for d in ('v1_stream', 'v1_stream_l8', 'v1_stream_l11'):
    p = json.load(open(V1 / d / 'pack_S2.json')); o2, o1 = np.load(V1 / d / 'order_S2.npy'), np.load(V1 / d / 'order_S1.npy'); shape = np.load(V1 / d / 'S2_10m.npy', mmap_mode='r').shape
    out[d] = {'rows': int(len(o2)), 'S2_10m': list(shape), 'pack': p, 'S1 rows': int(len(o1))}; where[d] = (set(o2.tolist()), set(o1.tolist()))
tr = m[m['split'] == 'train']; rows = set(tr['s2v1_name'].map(r1).astype(int))
out['training patches whose optical pixels are stored'] = len(rows & set().union(*(w[0] for w in where.values()))); out['training patches whose radar pixels are stored'] = len(rows & set().union(*(w[1] for w in where.values())))
out['control: rows beyond the index found'] = len({r + 519339 for r in rows} & set().union(*(w[0] for w in where.values())))
i2 = pd.read_parquet(V2 / 'tok/index.parquet'); j = i2[i2['split'] == 'train'].merge(m, on='patch_id'); j['r1'] = j['s2v1_name'].map(r1).astype(int)
meta = json.load(open(V2 / 'packed/metadata.json')); out['new version, stored bands'] = {k: v for k, v in meta.items() if 'band' in k.lower() or 'order' in k.lower()}
rng = np.random.default_rng(0); P2 = np.load(V2 / 'packed/S2.npy', mmap_mode='r'); res = []; ctl = []
D = {d: ({int(r): k for k, r in enumerate(np.load(V1 / d / 'order_S2.npy'))}, np.load(V1 / d / 'S2_10m.npy', mmap_mode='r')) for d in where}
def old(r):
    for idx, a in D.values():
        if r in idx: return np.asarray(a[idx[r]]).astype(np.int64)
pick = j.sample(600, random_state=0); best = None
for n, (row, r) in enumerate(zip(pick['row'], pick['r1'])):
    a = old(int(r)); b = np.asarray(P2[int(row)]).astype(np.int64)
    if best is None:                                                # which of the 12 bands are the four 10 m ones: nearest by mean difference
        q = np.array([[np.abs(a[x] - b[y]).mean() for y in range(12)] for x in range(a.shape[0])]); best = q.argmin(1); out['bands matched (old index -> new index)'] = best.tolist()
    c = b[best]; res.append([(a == c).mean(), np.abs(a - c).mean(), (a - c).mean(), a.mean()])
    if n: ctl.append([(prev == c).mean(), np.abs(prev - c).mean()])
    prev = a
R = np.array(res); C = np.array(ctl); out['10 m bands, 600 patches'] = {'share of equal pixels': float(R[:, 0].mean()), 'mean absolute difference (DN)': float(R[:, 1].mean()), 'median over patches (DN)': float(np.median(R[:, 1])),
    'mean difference old minus new (DN)': float(R[:, 2].mean()), 'mean pixel value, old (DN)': float(R[:, 3].mean()), 'patches with every pixel equal': int((R[:, 0] == 1).sum()),
    'control, another patch: share of equal pixels': float(C[:, 0].mean()), 'control, another patch: mean absolute difference': float(C[:, 1].mean())}
print(json.dumps(out, indent=1, default=str)); json.dump(out, open(O / 'reben_pixels.json', 'w'), indent=1, default=str)
