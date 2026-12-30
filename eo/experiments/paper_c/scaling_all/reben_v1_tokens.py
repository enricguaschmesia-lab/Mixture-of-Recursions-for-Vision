"""Could the BigEarthNet v1 tokens we already hold (519,339 patches, view 0) serve as extra labelled patches of the v2 task? (processor only)
For the 20,000 training patches we hold in both versions: the share of equal tokens per input, against the same measure on shuffled patches,
and against the change a token suffers anyway between neighbouring codes. Counts how many v2 training patches have a v1 row. Writes reben_v1_tokens.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
O = Path(__file__).resolve().parent
m = pd.read_parquet('/data/enric/data/reben/metadata_20261230/metadata.parquet', columns=['patch_id', 'split', 's1_name', 's2v1_name'])
V1, V2 = Path('/data/enric/data/BigEarthNet'), Path('/data/enric/data/geobench2/benv2/tok')
i1 = pq.read_table(V1 / 'index_v1.parquet', columns=['row', 's2', 's1', 'labels19', 'date']).to_pandas(); i2 = pd.read_parquet(V2 / 'index.parquet')
r1 = dict(zip(i1['s2'], i1['row'])); s1 = dict(zip(i1['s2'], i1['s1'])); out = {}
for s in ('train', 'validation'):
    sel = m[m['split'] == s]; have = sel['s2v1_name'].map(r1); out[f'v2 {s} patches'] = len(sel); out[f'v2 {s} patches with a v1 row'] = int(have.notna().sum())
j = i2[i2['split'] == 'train'].merge(m, on='patch_id'); j['r1'] = j['s2v1_name'].map(r1); j = j[j['r1'].notna()]; out['our training patches with a v1 row'] = len(j)
out['example S1 names (v1, v2)'] = [s1[j['s2v1_name'].iloc[0]], j['s1_name'].iloc[0]]
a2, a1 = j['row'].to_numpy(np.int64), j['r1'].to_numpy(np.int64); rng = np.random.default_rng(0); sh = rng.permutation(len(j))
fsq = np.array([8, 8, 8, 6, 5]); div = np.cumprod(np.r_[1, fsq[:-1]])
dig = lambda t: (t.astype(np.int64)[..., None] // div) % fsq
for mod in ('S2L2A', 'S1GRD'):
    t1 = np.load(V1 / f'{mod}_tok224/tokens.npy', mmap_mode='r'); t2 = np.load(V2 / f'{mod}_tok224/tokens.npy', mmap_mode='r')
    o = np.argsort(a1); x1 = np.empty((len(a1), 196), t1.dtype); x1[o] = t1[a1[o]]; x2 = np.asarray(t2[a2])
    e = x1 == x2; d = np.abs(dig(x1) - dig(x2)); c = np.abs(dig(x1) - dig(x2[sh]))
    out[mod] = {'share of equal tokens': float(e.mean()), 'patches with every token equal': int(e.all(1).sum()), 'mean steps between the five digits of a token': float(d.sum(-1).mean()),
                'share of tokens at most one step apart': float((d.sum(-1) <= 1).mean()),
                'control, shuffled patches: equal': float((x1 == x2[sh]).mean()), 'control, shuffled patches: steps': float(c.sum(-1).mean())}
print(json.dumps(out, indent=1)); json.dump(out, open(O / 'reben_v1_tokens.json', 'w'), indent=1)
