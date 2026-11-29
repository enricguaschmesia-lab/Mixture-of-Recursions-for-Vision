#!/usr/bin/env python
"""A2 Step 7.0j, gate Z39c: re-encode some of today's MAP_<arm> rows with the frozen tokenizer and compare (`a2seg`, on
the card the artifact was written on; run under timeout -s ABRT, the TITAN V stalls).

    python eo/experiments/segmentation/step70j_maps_check.py --arm b4375_224 [--task pastis|cloudsen12] [--n 16]
        [--expect-gpu "TITAN V"]          (7.0j3: --task cloudsen12; the default stays PASTIS, 7.0j's)

The first n val views and the first n pinned training views (k = 0 and their dihedral variants alike, as stored) are
re-encoded by tokenize_maps.py's own encode_maps; equal must be True. Control: the same rows compared with the encoding
of the NEXT view's labels (another view's map) must differ.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))

SEG = Path("/data/enric/data/geobench2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--task", default="pastis", choices=["pastis", "cloudsen12"])
    ap.add_argument("--all-val", action="store_true", help="7.0j3: every val row instead of the first n")
    ap.add_argument("--random", type=int, default=0, help="7.0j3: n random training rows (seed 0) instead of the first n")
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    import torch
    import tokenize_maps as TM
    from eo.maps import frozen
    gpu = torch.cuda.get_device_name(0)
    TOK = SEG / a.task / "tok"
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    meta = json.loads((TOK / f"MAP_{a.arm}" / "metadata.json").read_text())
    views = pd.read_parquet(TOK / "views.parquet")
    pres = np.load(TOK / f"MAP_{a.arm}" / "present.npy")
    stored_all = np.load(TOK / f"MAP_{a.arm}" / "tokens.npy", mmap_mode="r")
    va = views[(views.split == "val") & pres[views.view.values]]
    va = va if a.all_val else va.iloc[:a.n]
    tr = views[(views.split == "train") & pres[views.view.values]]
    tr = tr.sample(n=a.random, random_state=0).sort_values("view") if a.random else tr.iloc[:a.n]
    sel = pd.concat([va, tr])
    tok = frozen.load(a.arm)
    stored = np.asarray(stored_all[sel.view.values])
    enc = lambda df: np.concatenate([TM.encode_maps(tok, a.task, TM.view_labels(a.task, df.iloc[i:i + 2048]))   # noqa: E731
                                     for i in range(0, len(df), 2048)])    # tokenize_maps.py's chunk; the encoder batches by 16
    again = enc(sel)
    nxt = pd.concat([va.iloc[1:], va.iloc[:1], tr.iloc[1:], tr.iloc[:1]])
    ctl = enc(nxt)
    print(json.dumps({"task": a.task, "arm": a.arm, "rows": int(len(sel)), "val": int(len(va)), "train": int(len(tr)),
                      "equal": bool(np.array_equal(stored, again)),
                      "control_next_view_equal": bool(np.array_equal(stored, ctl)),
                      "control_token_share_equal": float((stored == ctl).mean()),
                      "artifact_gpu": meta.get("gpu"), "gpu": gpu}))


if __name__ == "__main__":
    main()
