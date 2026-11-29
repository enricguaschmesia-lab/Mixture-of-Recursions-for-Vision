#!/usr/bin/env python
"""A2 Step 7.0j's beside numbers (docs/plans/a2_segmentation.md, Step 7, "7.0j"; descriptive, deciding nothing; `.venv`,
CPU). "Why 784 beats 196"'s item 4 and item 3 with the third arm added, through step70_why784's own functions.

    python eo/experiments/segmentation/step70j_beside.py --cell <S196 run> [--out <dir>]

  codes     per arm (aligned = B1's, c4375_224 = E784's, b4375_224 = S196's): codes in the book and used over the 9,600
            pinned training views (all 8 dihedral variants), training tokens per used code, map targets per used code
            per epoch (1,200 views x tokens per map / used codes), the share of fold-4 tokens whose code no training view
            uses, single-label ("pure") tokens and, per class, the share of its pixels inside them;
  training  each run's held-out map CE curve: the best (its epoch) and the training loss there, the plateau record;
  depth     the K8 plain votes of B1, E784-s42 and S196 on the pixels with no label change within r = 2 and 4 native
            pixels, and on the rest (item 3's table).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70_read as S70                           # noqa: E402
import step70_why784 as W                           # noqa: E402
import step70e_read as RD                           # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/step70j")
EPOCH_STEPS = 37                                    # 1,200 pinned patches at batch 32 (s70_p7's schedule)
RUNS = {"B1": "p7b1_s42_20261126_084434", "E784 s42": "p7e784_s42_20261127_004451"}


def training(run: str, gen: Path) -> dict:
    R = S70.read_run(run, gen)
    ev = [(int(s), float(c)) for s, c in R["curve"]["eval"] if s > 0]
    tr = [(int(t[0]), float(t[1])) for t in R["curve"]["train"]]
    s_best, c_best = min(ev, key=lambda x: x[1])
    near = [l for s, l in tr if abs(s - s_best) <= EPOCH_STEPS]
    return {"best_ce": c_best, "best_step": s_best, "best_epoch": s_best / EPOCH_STEPS,
            "train_loss_near_best": float(np.mean(near)) if near else None, "selected": R["selected"],
            "plateau": R.get("plateau_stop"), "last_step": max(s for s, _ in ev),
            "eval_curve": [(s, c) for s, c in ev]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from eo.maps import sets
    W.ARMS = {"aligned": (14, 16), "c4375_224": (28, 8), "b4375_224": (14, 16)}
    W.RUNS = {"B1 K8": "b1_k8", "E784 K8": "p7e784_s42_20261127_004451_k8", "S196 K8": f"{a.cell}_k8"}
    views = pd.read_parquet(W.TOK / "views.parquet")
    lab_tr, ids_tr = sets.load("pastis", "train")
    lab_va, ids_va = sets.load("pastis", "val")
    g = W.geometry_and_codes(lab_tr, ids_tr, lab_va, ids_va, views)
    n_train_views = int(((views.split == "train") & views.in_pinned & (views.k == 0)).sum())
    for arm, x in g.items():
        x["map_targets_per_used_code_per_epoch"] = n_train_views * x["tokens_per_map"] / x["distinct_codes_train_all_variants"]
    tr = {k: training(r, W.RD.GEN if k != "B1" else __import__("step70k_read").gen_root(r)) for k, r in RUNS.items()}
    tr["S196"] = training(a.cell, RD.GEN)
    depth = W.depth_read()
    res = {"what": __doc__.split("\n")[0], "cell": a.cell, "train_views_k0": n_train_views, "codes": g,
           "training": tr, "depth": depth}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "beside.json").write_text(json.dumps(res, indent=1, default=float))
    L = ["# A2 Step 7.0j beside (descriptive)", "", "| | B1: aligned (196 x 64,000) | S196: b4375_224 (196 x 4,375) | "
         "E784: c4375_224 (784 x 4,375) |", "|---|---|---|---|"]
    arms = ("aligned", "b4375_224", "c4375_224")
    rows = [("codes in the book / used in training", lambda x: f"{x['codes_in_book']:,} / {x['distinct_codes_train_all_variants']:,}"),
            ("training tokens per used code", lambda x: f"{x['occurrences_per_used_code']:.0f}"),
            ("map targets per used code per epoch", lambda x: f"{x['map_targets_per_used_code_per_epoch']:.1f}"),
            ("single-label tokens (training)", lambda x: f"{x['pure_token_share_train'] * 100:.1f}%"),
            ("fold-4 tokens whose code no training view uses", lambda x: f"{x['val_tokens_unseen_in_training'] * 100:.2f}%")]
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(fn(g[k]) for k in arms) + " |")
    trs = (tr["B1"], tr["S196"], tr["E784 s42"])
    L.append("| best held-out map CE (epoch); training loss near it | " + " | ".join(
        f"{t['best_ce']:.3f} ({t['best_epoch']:.0f}); {t['train_loss_near_best']:.2f}" for t in trs) + " |")
    L.append("| last evaluated epoch | " + " | ".join(f"{t['last_step'] / EPOCH_STEPS:.0f}" for t in trs) + " |")
    L += ["", "| pixels | share | " + " | ".join(W.RUNS) + " |", "|---|---|" + "---|" * len(W.RUNS)]
    for m in depth["B1 K8"]:
        if m == "pixel_share":
            continue
        L.append(f"| {m} | {depth['pixel_share'][m] * 100:.1f}% | " + " | ".join(f"{depth[k][m]['mIoU']:.2f}" for k in W.RUNS) + " |")
    (out / "beside.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
