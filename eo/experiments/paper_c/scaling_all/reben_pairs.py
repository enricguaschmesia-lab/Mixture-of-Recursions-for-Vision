"""Is the pairing of the release's training patches with our older token rows one to one, and does it stay clear of validation and test? (processor only)"""
import json
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
O = Path(__file__).resolve().parent
m = pd.read_parquet('/data/enric/data/reben/metadata_20261230/metadata.parquet'); i1 = pq.read_table('/data/enric/data/BigEarthNet/index_v1.parquet', columns=['row', 's2', 's1']).to_pandas()
i2 = pd.read_parquet('/data/enric/data/geobench2/benv2/tok/index.parquet'); r = m['s2v1_name'].map(dict(zip(i1['s2'], i1['row']))); tr = m['split'] == 'train'
s1 = m['s1_name'].eq(m['s2v1_name'].map(dict(zip(i1['s2'], i1['s1']))))
out = {'training patches': int(tr.sum()), 'distinct older rows for them': int(r[tr].nunique()), 'older rows shared with validation or test': len(set(r[tr]) & set(r[~tr].dropna())),
       'training patches whose radar name agrees too': int(s1[tr].sum()), 'ours in validation or test found among the training patches': int(m.loc[tr, 'patch_id'].isin(set(i2.loc[i2['split'] != 'train', 'patch_id'])).sum()),
       'control, pairing shifted by one patch: radar names that agree': int(m['s1_name'].eq(m['s2v1_name'].shift(1).map(dict(zip(i1['s2'], i1['s1']))))[tr].sum())}
print(json.dumps(out, indent=1)); json.dump(out, open(O / 'reben_pairs.json', 'w'), indent=1)
