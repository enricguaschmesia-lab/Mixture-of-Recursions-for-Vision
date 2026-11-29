#!/usr/bin/env python
"""A2 Step 7.0j3's beside numbers (docs/plans/a2_segmentation.md, Step 7, "7.0j3"; descriptive, deciding nothing;
`.venv`, CPU): learnability on CloudSen12 for the three arms, from the stored map tokens.

    python eo/experiments/segmentation/step70j3_beside.py [--out <dir>]

  per arm (aligned = R0's, b4375_224 = C196's, c4375_224 = the 784 arm's): codes in the book; codes used over the
  288,000 training views (4,000 tiles x 9 crops x 8 dihedral variants); training tokens per used code; map targets per
  used code per epoch (one view of each of the 4,000 training tiles an epoch x tokens per map / used codes); the share of
  val tokens whose code no training view uses. (PASTIS-7's are in step70j/beside.json.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOK = Path("/data/enric/data/geobench2/cloudsen12/tok")
OUT = Path("/data/enric/reports/a2_seg/step70j3")
ARMS = {"aligned": (196, 64_000), "b4375_224": (196, 4_375), "c4375_224": (784, 4_375)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    v = pd.read_parquet(TOK / "views.parquet")
    tr, va = v[v.split == "train"], v[v.split == "val"]
    per_epoch = int(tr.sample_id.nunique())          # one view of each training tile an epoch (4,000; the seg train line)
    res = {"train_views": int(len(tr)), "val_views": int(len(va)), "views_per_epoch": per_epoch, "arms": {}}
    for arm, (T, n) in ARMS.items():
        tok = np.load(TOK / f"MAP_{arm}" / "tokens.npy", mmap_mode="r")
        cnt = np.zeros(65536, np.int64)
        idx = tr.view.values
        for i in range(0, len(idx), 20000):
            cnt += np.bincount(np.asarray(tok[np.sort(idx[i:i + 20000])]).ravel().astype(np.int64), minlength=65536)
        used = int((cnt > 0).sum())
        vt = np.asarray(tok[va.view.values]).ravel().astype(np.int64)
        res["arms"][arm] = {"tokens_per_map": T, "codes_in_book": n, "codes_used_train": used,
                            "train_tokens": int(cnt.sum()), "train_tokens_per_used_code": float(cnt.sum() / used),
                            "map_targets_per_used_code_per_epoch": float(per_epoch * T / used),
                            "val_tokens_unseen_in_training": float((cnt[vt] == 0).mean())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "beside.json").write_text(json.dumps(res, indent=1))
    L = ["# A2 Step 7.0j3 beside: learnability on CloudSen12 (descriptive)", "",
         f"- {res['train_views']:,} training views ({per_epoch:,} an epoch), {res['val_views']:,} val views", "",
         "| | R0: aligned (196 x 64,000) | C196: b4375_224 (196 x 4,375) | 784: c4375_224 (784 x 4,375) |", "|---|---|---|---|"]
    rows = [("codes used in training", lambda x: f"{x['codes_used_train']:,} of {x['codes_in_book']:,}"),
            ("training tokens per used code", lambda x: f"{x['train_tokens_per_used_code']:,.0f}"),
            ("map targets per used code per epoch", lambda x: f"{x['map_targets_per_used_code_per_epoch']:,.1f}"),
            ("val tokens whose code no training view uses", lambda x: f"{x['val_tokens_unseen_in_training'] * 100:.3f}%")]
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(fn(res["arms"][k]) for k in ARMS) + " |")
    (out / "beside.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
