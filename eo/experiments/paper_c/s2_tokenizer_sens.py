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
