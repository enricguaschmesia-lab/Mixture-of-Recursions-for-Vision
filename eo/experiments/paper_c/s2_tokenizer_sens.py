#!/usr/bin/env python
"""After the result: does built-up's ratio (s2_tokenizer_recon.py score) hold with finer cells, without the open top contrast
bin, and with error divided by contrast inside each cell? CPU, cached patches; decides nothing. (`mor` env)"""
import json
import numpy as np
import pandas as pd
import s2_tokenizer_recon as R

sel = pd.read_parquet(R.OUT / "val_sel.parquet")
con, fine, err, _, _ = np.load(R.OUT / "val_patches.npy")
cls = np.where(np.isfinite(err) & (con > 0), R.purity(np.load(R.OUT / "val_lulc.npy"), 10, (0, 8)), -1)
corp = np.repeat(np.asarray(sel.corpus, dtype=str)[:, None], 196, 1)
b, o = cls == R.BUILT, np.isin(cls, R.OTHERS)
out = {}
for tag, nq, nf, top, rel in (("as scored", 12, 5, 1, 0), ("finer cells", 40, 8, 1, 0), ("no top contrast bin", 12, 5, 0, 0), ("error over contrast", 12, 5, 1, 1), ("finer, over contrast", 40, 8, 1, 1)):
    ce, fe = np.quantile(con[b], np.linspace(0, 1, nq + 1))[1:-1], np.quantile(fine[b], np.linspace(0, 1, nf + 1))[1:-1]
    q = np.digitize(con, ce)
    K, keep = q * nf + np.digitize(fine, fe), (q < nq - 1) | bool(top)
    e = err / con if rel else err
    out[tag] = {c: round(float(R.ratio(*[(K[m & keep & (corp == c)], e[m & keep & (corp == c)]) for m in (b, o)], nq * nf)[0]), 3) for c in R.CORPORA}
(R.OUT / "sensitivity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
# How much of built-up's larger error is its contrast and fine texture? Error over the others': raw, at equal contrast, and
# at equal contrast and fineness. And MM-5B's man-made share of the labelled training pixels.
ce, fe = np.quantile(con[b], np.linspace(0, 1, 13))[1:-1], np.quantile(fine[b], np.linspace(0, 1, 6))[1:-1]
Q, F = np.digitize(con, ce), np.digitize(fine, fe)
out = {}
for c in R.CORPORA:
    m, k = b & (corp == c), o & (corp == c)
    out[c] = {"raw": err[m].mean() / err[k].mean(), "equal contrast": R.ratio((Q[m], err[m]), (Q[k], err[k]), 12)[0],
              "equal contrast and fineness": R.ratio(((Q * 5 + F)[m], err[m]), ((Q * 5 + F)[k], err[k]), 60)[0]}
    out[c] = {n: round(float(v), 3) for n, v in out[c].items()}
_, cr = R.PX.crops()
for split in ("train",):                             # the test role holds no labels here, on purpose
    ds, h = R.PX.e6_dataset(split), np.zeros(19, np.int64)
    for v in cr.view[cr.split == split].values[::4]:
        h += np.bincount(ds.view_label(v).reshape(-1), minlength=19)
    s = h[1:] / h[1:].sum()
    out[f"MM-5B {split}"] = {"classes 9-12, 14-17": round(float(sum(s[i - 1] for i in R.MM_URBAN)), 4), "all man-made, 9-17": round(float(s[8:17].sum()), 4)}
(R.OUT / "texture_and_mm5b.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
