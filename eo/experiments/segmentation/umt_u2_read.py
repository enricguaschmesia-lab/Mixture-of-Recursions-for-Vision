#!/usr/bin/env python
"""A2 universal map tokenizer, U2's read (docs/plans/a2_universal_map_tokenizer.md, "U2", the rule pre-registered
2026-11-28 before any of its numbers). `.venv`, CPU; 7.0e-7.0j's functions and decoded maps.

    python eo/experiments/segmentation/umt_u2_read.py --stamp <stamp> [--seed 42] [--cells "a b c"] [--out <dir>]

  validity  7.0e's items for each cell (training, the plateau record, Z8 by the precision rule, Z9, B1's base), its
            decoded K8 plain vote equal to the scorer's matrices;
  measures  K8 plain and K8 corrected (alpha cross-fitted on 7.0e's grid with its fixed prior), each a paired difference
            over fold 4's 482 patches (7.0c's bootstrap) called by B1's 1.2 bar (step70k_read.call);
  U2a       S196-CP - S196-s42: the canonical lever works iff it gains at K8 plain, hurts iff it costs, else level;
            against S196-s43 and B1 beside;
  U2b       S15360 - S196-s42 and S15360 - B1: (i) costs vs S196 -> K <= 4,375; (ii) level -> a broad optimum, the
            floor picks the larger; (iii) gains -> K > 4,375;
  U2c       S15360-CP - S15360 and S15360-CP - S196-CP;
  signals   U0's statistics predicted S196-CP > S196 and S15360 < S196 (reported, deciding nothing).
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

import step70_read as S70                           # noqa: E402
import step70e_read as RD                           # noqa: E402
import step70k_read as K                            # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/umt/u2")
S196 = {42: "p7j196_s42_20261128_141935", 43: "p7j196_s43_20261128_165455"}
B1_K8_VOTES = "b1_k8"
N_FULL = 482
CELL_ARM = {"a": "b4375_224", "b": "b15360_224", "c": "b15360_224"}


def curve_call(c: str) -> str:
    """U2b's rule on S15360 - S196's call at K8 plain."""
    return {"costs": "(i) learnability still binds at 15,360: K <= 4,375",
            "level": "(ii) a broad optimum from 4,375 to 15,360: the floor (the higher ceiling) picks",
            "gains": "(iii) the ceiling binds at 4,375: K > 4,375"}.get(c, "hole")


def lever_call(c: str) -> str:
    return {"gains": "works", "costs": "hurts", "level": "level"}.get(c, "hole")


def load_cell(run: str, prior: dict, why: list, label: str):
    """(K8 plain per-patch matrices, K8 corrected cross-fitted matrices, record) of one cell; None where missing."""
    k8 = t2 = None
    rec = {"run": run}
    try:
        R = S70.read_run(run, RD.GEN)
        prec, w = K.validity(R)
        w += K.lineage(run, None, K.B1_BASE_SHA)
        why += [f"{label}: {x}" for x in w]
        k8 = S70.cm_of(RD.GEN / (run if prec == "bf16" else run + "_fp32") / "full_k8")
        rec.update({"precision": prec, "selected": R["selected"], "plateau": R.get("plateau_stop"), "z9": R.get("z9"),
                    "selected_step": R.get("selected_step"), "selected_ce": R.get("selected_ce"),
                    "curve_eval": R["curve"]["eval"], "k8_seconds": R[prec].get("k8_seconds")})
        if prec != "bf16":
            why.append(f"{label}'s Z8 fails at bf16: its corrected K8 (decoded from bf16 maps) is not read")
        else:
            t2 = RD.test2_of(f"{run}_k8", prior)
            if not RD.stored_plain_equal(f"{run}_k8", RD.GEN / run / "full_k8", t2):
                why.append(f"{label}'s decoded K8 plain vote differs from the scorer's matrices")
            rec["alpha"] = t2.get("chosen")
    except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
        why.append(f"{label} records: {type(e).__name__}: {e}")
    if k8 is not None and len(k8) != N_FULL:
        why.append(f"{label}'s K8 covers {len(k8)} patches, not {N_FULL} (a smoke)")
    return k8, (t2["_cf"] if t2 else None), rec


def pair(x, y):
    if x is None or y is None:
        return None
    n = min(len(x), len(y))
    return S70.pair(x[:n], y[:n]) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells", default="a b c")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    prior = json.loads(RD.PRIOR.read_text())
    smk = "smk" if a.smoke else ""
    cells = a.cells.split()
    why: list = []
    M = {}
    res = {"rule": "A2 universal map tokenizer plan, U2 (pre-registered 2026-11-28)", "stamp": a.stamp, "seed": a.seed,
           "cells": {}}
    for c in cells:
        run = f"umt2{c}{smk}_s{a.seed}_{a.stamp}"
        k8, cf, rec = load_cell(run, prior, why, f"U2{c}")
        M[c] = {"k8_plain": k8, "k8_corrected": cf}
        res["cells"][c] = {**rec, "arm": CELL_ARM[c]}
    for s, run in S196.items():
        k8, cf, rec = load_cell(run, prior, [], f"S196-s{s}")
        M[f"s196_{s}"] = {"k8_plain": k8, "k8_corrected": cf}
    b1_k8 = np.load(K.gen_dir(K.B1_RUN) / "full_k8" / "per_patch_cm.npy")
    M["b1"] = {"k8_plain": b1_k8, "k8_corrected": RD.test2_of(B1_K8_VOTES, prior)["_cf"]}
    res["valid"], res["why"] = not why, why
    comps = {"a": [("U2a - S196-s42", "a", "s196_42", True), ("U2a - S196-s43", "a", "s196_43", False),
                   ("U2a - B1", "a", "b1", False)],
             "b": [("U2b - S196-s42", "b", "s196_42", True), ("U2b - B1", "b", "b1", True)],
             "c": [("U2c - U2b", "c", "b", True), ("U2c - U2a", "c", "a", True)]}
    res["pairs"] = {}
    for c in cells:
        for name, x, y, called in comps[c]:
            if y in ("a", "b") and y not in cells:
                continue
            res["pairs"][name] = {}
            for m in ("k8_plain", "k8_corrected"):
                p = pair(M[x][m], M[y][m])
                res["pairs"][name][m] = {"pair": p, "call": K.call(p), "deciding": called}
    verdict = {}
    if "a" in cells:
        verdict["U2a"] = lever_call(res["pairs"]["U2a - S196-s42"]["k8_plain"]["call"])
    if "b" in cells:
        verdict["U2b"] = curve_call(res["pairs"]["U2b - S196-s42"]["k8_plain"]["call"])
    if "c" in cells:
        verdict["U2c"] = {k: res["pairs"][k]["k8_plain"]["call"] for k in ("U2c - U2b", "U2c - U2a") if k in res["pairs"]}
    res["verdict"] = verdict if res["valid"] else "not read"
    res["signals"] = {"U0 predicted": "S196-CP > S196 (U2a) and S15360 < S196 (U2b)"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str))
    L = ["# A2 universal map tokenizer, U2's read (PASTIS-7 pilots, fold 4, seed %d)" % a.seed, "",
         f"- valid {res['valid']} {why}", "", "| comparison | measure | x | y | Δ [95%] | call | deciding |",
         "|---|---|---|---|---|---|---|"]
    for name, d in res["pairs"].items():
        for m, v in d.items():
            p = v["pair"]
            if p is None:
                L.append(f"| {name} | {m} | - | - | hole | hole | {v['deciding']} |")
            else:
                L.append(f"| {name} | {m} | {p['x']:.2f} | {p['y']:.2f} | {p['delta']:+.2f} [{p['lo95']:+.2f}, "
                         f"{p['hi95']:+.2f}] | {v['call']} | {v['deciding']} |")
    L += ["", f"- **verdict:** {res['verdict']}", f"- signals (deciding nothing): {res['signals']}"]
    for c, r in res["cells"].items():
        L.append(f"- U2{c} ({r['arm']}): precision {r.get('precision')}, kept {r.get('selected')} (step "
                 f"{r.get('selected_step')}, CE {r.get('selected_ce')}), plateau {r.get('plateau')}, alpha {r.get('alpha')}")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
