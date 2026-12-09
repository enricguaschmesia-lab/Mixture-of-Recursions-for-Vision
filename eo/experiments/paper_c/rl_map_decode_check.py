#!/usr/bin/env python
"""Paper C flagship 2: can the RL loop decode PASTIS-7's sampled maps in the training environment (`.venv`)?
(docs/plans/paper_c_rl.md, "Map decoder in `.venv`"; descriptive, CPU.)

The universal map tokenizer's decoder (arm b4375_224, `b224_4375_long`), loaded by `eo.maps.frozen.load`, turns each
sample's 196 codes into class scores (`harness.class_scores`) and a native-grid class map (`decode.apply_rule`, the
arm's frozen rule). A2 decoded T1's stored K = 8 val codes in its own process. Here the same path runs in `.venv` on
CPU, and its class maps are compared with the stored ones, pixel by pixel. Control: each decoded map against the
stored map of the NEXT sample of the same view, which must disagree on a large share of pixels.

    CUDA_VISIBLE_DEVICES= python eo/experiments/paper_c/rl_map_decode_check.py --out <json> [--n 16]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

RUN = "p7j196_s42_20261128_141935"
GEN = f"/data/enric/reports/a2_seg/step70e/gen/{RUN}/full_k8"                  # codes.npy (482, 8, 196)
STORED = f"/data/enric/reports/a2_seg/step70e/votes/{RUN}_k8/classmaps.npy"     # (482, 8, 128, 128)
ARM, TASK = "b4375_224", "pastis"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16, help="views decoded (all 8 samples of each)")
    a = ap.parse_args()
    from eo.maps import decode as D, frozen, harness as H, palette as P

    codes = np.load(f"{GEN}/codes.npy", mmap_mode="r")
    stored = np.load(STORED, mmap_mode="r")
    t0 = time.time()
    tok = frozen.load(ARM, "cpu")
    rule = frozen.record(ARM)["rule"]
    t = P.TASKS[TASK]
    K = codes.shape[1]
    eq = tot = 0
    ctl_eq = ctl_tot = 0
    with torch.no_grad():
        for j in range(K):
            ib = torch.as_tensor(codes[: a.n, j].astype(np.int64))
            sc = H.class_scores(tok, ib.view(-1, 14, 14), TASK, P.arm_palette(ARM), "crop224")
            cm = D.apply_rule(sc, t.ignore, rule, tok.output).to(torch.uint8).numpy()
            eq += int((cm == stored[: a.n, j]).sum())
            tot += cm.size
            nxt = stored[: a.n, (j + 1) % K]                       # control: the next sample's stored map
            ctl_eq += int((cm == nxt).sum())
            ctl_tot += cm.size
    frac, ctl = eq / tot, ctl_eq / ctl_tot
    res = {"run": RUN, "arm": ARM, "rule": rule, "codes": GEN, "stored": STORED, "views": a.n, "samples": K,
           "device": "cpu", "env": sys.prefix, "equal_pixel_share": frac, "control_next_sample_share": ctl,
           "seconds": round(time.time() - t0, 1), "maps": a.n * K,
           "reading": "descriptive: the decode reproduces the stored maps if the share is >= 0.9999 and the control "
                      "is far below it"}
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
