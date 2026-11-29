#!/usr/bin/env python
"""A2 Step 7.0j3, gate Z40b's control: the true CloudSen12 val map tokens of an arm, shifted by one tile (9 crop views),
scored through the same path as the ceiling (step52_score.score_codes: eval/seg.score, the stitching, the arm's rule).
It must fall far below the ceiling. `a2seg`, the GTX Titan X (run through score_locked.sh or with the card named).

    python eo/experiments/segmentation/step70j3_ceiling_ctl.py --arm b4375_224 --out <dir> [--expect-gpu "GTX TITAN X"]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    import torch
    from eo.data import seg_dataset as SD
    from eo.maps import frozen
    from step52_score import score_codes
    if a.expect_gpu and a.expect_gpu not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {torch.cuda.get_device_name(0)}")
    ds = SD.SegDataset(SD.SegSpec("cloudsen12", a.arm, "single", "val"))
    views = ds.views
    codes = np.asarray(ds.maps[views.view.values])
    codes = np.roll(codes, 9, axis=0)[:, None]                       # each view gets the previous tile's same crop
    res = score_codes("cloudsen12", a.arm, codes, views, frozen.load(a.arm, "cuda"), "cuda",
                      {"ceiling_control": "true tokens shifted by one tile (9 views)", "arm": a.arm, "split": "val"},
                      Path(a.out))
    print(json.dumps({"arm": a.arm, "mIoU_shifted": res["result"]["mIoU"]}))


if __name__ == "__main__":
    main()
