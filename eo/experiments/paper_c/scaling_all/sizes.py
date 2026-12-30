"""Parameters of the three sizes (one table of 85,680 ids, tied; Llama blocks with grouped keys and values, gated MLP). The two trained
sizes are checked against the stored weights; the small one is the same formula. Writes sizes.json."""
import json
from pathlib import Path
from safetensors import safe_open
def body(h, m, n, heads, kv):
    d = h // heads
    per = h * heads * d + 2 * h * kv * d + heads * d * h + 3 * h * m + 2 * h
    return n * per + h
V = 85680
S = {'small': (576, 1536, 11, 9, 3), '153M': (576, 1536, 29, 9, 3), '393M': (960, 2560, 32, 15, 5)}
out = {k: {'shape(hidden, mlp, layers, heads, kv)': v, 'body': body(*v), 'table': V * v[0], 'total': body(*v) + V * v[0]} for k, v in S.items()}
def count(p):
    n = 0
    with safe_open(p, 'pt') as f:
        for k in f.keys():
            c = 1
            for s in f.get_slice(k).get_shape(): c *= s
            n += c
    return n
import glob
for k, pat in {'153M': '/data/enric/runs/pretrain/paper_c/t1m1r_s42_20261208_1943/checkpoint-*/model.safetensors', '393M': '/data/enric/runs/pretrain/paper_c/t1c164_m1x_s42_20261229_1403/checkpoint-*/model.safetensors'}.items():
    f = sorted(glob.glob(pat))[-1]; out[k]['stored weights'] = count(f); out[k]['file'] = f
    out[k]['formula equals the file'] = out[k]['stored weights'] == out[k]['total']
for a, b in (('small', '153M'), ('153M', '393M'), ('small', '393M')):
    out[f'{b} over {a}'] = {'body': out[b]['body'] / out[a]['body'], 'total': out[b]['total'] / out[a]['total']}
print(json.dumps(out, indent=1)); json.dump(out, open(Path(__file__).with_name('sizes.json'), 'w'), indent=1)
