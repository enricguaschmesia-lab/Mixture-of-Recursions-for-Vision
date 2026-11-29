#!/usr/bin/env python
"""A2 universal map tokenizer, G1's read (docs/plans/a2_universal_map_tokenizer.md, "G1", pre-registered 2026-11-29
before any of its numbers): the held-out fine-tune. CPU; the scored maps (step52_score.py), the K = 8 vote counts
(step70i_c12_votes.py) and the cell's records, read by 7.0j3's own functions (step70j3_read: cell_validity, dirs_of,
arm_read, call) so the held-out cell is read exactly as C196 was.

    python eo/experiments/segmentation/umt_g1_read.py --cell <c12lo12 run> [--expect-gpu ignored]

  validity  lo12's cell as 7.0j3 checks C196's: the plateau record, Z8 by the precision rule, the maps from the kept save,
            Z9, R0's base by hash; the pair reads at lo12's precision (bf16 if its Z8 passes there), so C196's maps at that
            precision must exist; the plain vote of each K = 8 count = the scorer's matrices; both cover the 535 tiles in
            one order; the CloudSen12 map tokens' ceiling through the scorer = lo12's frozen val ceiling within 1e-4
  primary   K = 8 plain, lo12 - C196, paired over the 535 val tiles (1,000 resamples, seed 0), CloudSen12's bar 1.0:
            costs iff delta <= -1.0 and the upper end < 0; gains iff delta >= +1.0 and the lower end > 0; else level
  beside    K = 8 corrected (7.0i's vote, alpha cross-fitted over 7.0i's fixed halves with its fixed prior); per class;
            prior and wrong; lo12's ceilings (PASTIS fold 4, CloudSen12 val, LULC val, KuroSiwo val) against
            b224_4375_long's; Q1 on CloudSen12's training views for both tokenizers
Output: /data/enric/reports/a2_seg/umt/g1/{read.json, read.md}.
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

import step70i_c12_read as C                        # noqa: E402
import step70j3_read as J                           # noqa: E402
from step53_verdict import iou_per_class, miou      # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/umt/g1")
GEN, VOTES = OUT / "gen", OUT / "c12_votes"
C196 = "c12j196_s42_20261128_230103"
C196_REF = {"run": C196, "k8": J.GEN, "k40": J.GEN, "votes": J.VOTES}     # step70j3/gen and step70j3/c12_votes
B_LONG_CEIL = {"pastis": 0.8733873245957184, "cloudsen12": 0.9600603207072154, "lulc": 0.9376403055599165,
               "kurosiwo": 0.9677755559384027}
B_LONG_Q1_C12 = 4.132346483240099                   # U0's stats_cloudsen12.json, b4375_224
BAR = 1.0
MEANING = {"level": "level: a task's maps need not be in the tokenizer's training (no redesign needed for a task like "
                    "CloudSen12)",
           "gains": "gains: the held-out tokenizer serves CloudSen12 better; a task's maps need not be in its training",
           "costs": "costs: the tokenizer serves a task better when it trained on its maps; the universal tokenizer "
                    "must be retrained on broad map sources",
           "hole": "not read"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    run, why = a.cell, []
    prior, half = json.loads(C.PRIOR.read_text()), json.loads(C.HALVES.read_text())["half"]
    res = {"rule": "A2 universal map tokenizer plan, G1 (pre-registered 2026-11-29)", "cell": run, "c196": C196,
           "bar": BAR}
    J.GEN = GEN                                     # cell_validity reads the cell's maps from G1's own tree
    w0 = []
    res["lo12"] = J.cell_validity(run, w0)
    why += [x.replace("C196", "lo12") for x in w0]
    J.GEN = C196_REF["k8"]
    prec = res["lo12"]["precision"]
    res["precision"] = prec
    A = {}
    dd = {"name": run, "k8": GEN / (run if prec == "bf16" else f"{run}_fp32") / "full_k8", "k40": None,
          "votes": VOTES / (run if prec == "bf16" else f"{run}_fp32")}
    A["lo12"] = J.arm_read(dd, prior, half, why, "lo12")
    dc = J.dirs_of(C196_REF, prec)
    if dc is None or not (dc["k8"] / "per_patch_cm.npy").exists():
        why.append(f"C196 has no K = 8 maps at {prec}: the pair is a hole until they are generated")
        A["C196"] = None
    else:
        A["C196"] = J.arm_read(dc, prior, half, why, "C196")
    if A["C196"] and (A["lo12"]["tiles"] != A["C196"]["tiles"] or len(A["lo12"]["tiles"]) != 535):
        why.append("the two cells' tiles differ (or are not the 535 val tiles)")
    cj = OUT / "ceilings.json"
    res["ceilings"] = json.loads(cj.read_text()) if cj.exists() else None
    if res["ceilings"] is None:
        why.append(f"{cj} is missing")
    elif abs(res["ceilings"]["cloudsen12_scorer"] - res["ceilings"]["frozen"]["cloudsen12"]) > 1e-4:
        why.append("the CloudSen12 map tokens' ceiling through the scorer differs from the frozen record's")
    res["valid"], res["why"] = not why, why
    pair = lambda k: C.pair_task(A["lo12"][k], A["C196"][k], None) if A["C196"] else None   # noqa: E731
    P = {k: pair(k) for k in ("k8_plain", "k8_corrected")}
    res["pairs"] = P
    res["calls"] = {k: J.call(p, BAR) for k, p in P.items()}
    prim = res["calls"]["k8_plain"] if res["valid"] else "hole"
    res["primary"] = {"measure": f"K = 8 plain, lo12 - C196, at {prec}", "call": prim, "meaning": MEANING[prim]}
    res["mIoU"] = {arm: {k: miou(v[k].sum(0), None) * 100 for k in ("k8_plain", "k8_corrected")}
                   for arm, v in A.items() if v}
    res["per_class"] = {arm: {k: (iou_per_class(v[k].sum(0), None) * 100).tolist()
                              for k in ("k8_plain", "k8_corrected")} for arm, v in A.items() if v}
    res["alphas"] = {arm: v.get("alphas_k8") for arm, v in A.items() if v}
    res["z9"] = res["lo12"].get("z9")
    res["b224_4375_long_ceilings"] = B_LONG_CEIL
    q = OUT / "q1_cloudsen12.json"
    res["q1_cloudsen12"] = {"lo12": json.loads(q.read_text()) if q.exists() else None, "b224_4375_long": B_LONG_Q1_C12}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda p: f"{p['delta']:+.2f} [{p['lo95']:+.2f}, {p['hi95']:+.2f}]" if p else "-"     # noqa: E731
    L = ["# A2 universal map tokenizer, G1's read: the held-out fine-tune on CloudSen12 (val)", "",
         f"- lo12 {run}; C196 {C196}; precision {prec}; valid {res['valid']} {why}", "",
         "| measure | lo12 (CloudSen12 held out) | C196 (b224_4375_long) | lo12 - C196 [95%] | call |", "|---|---|---|---|---|"]
    for k in ("k8_plain", "k8_corrected"):
        mi = res["mIoU"]
        L.append(f"| {k}{' (primary)' if k == 'k8_plain' else ''} | {mi.get('lo12', {}).get(k, float('nan')):.2f} | "
                 f"{mi.get('C196', {}).get(k, float('nan')):.2f} | {f(P[k])} | {res['calls'][k]} |")
    L += ["", f"- **primary:** {res['primary']['meaning']}",
          f"- per class (clear, thick cloud, thin cloud, shadow): " + "; ".join(
              f"{arm} {k} " + ", ".join(f"{x:.1f}" for x in v) for arm, d in res["per_class"].items()
              for k, v in d.items()),
          f"- Z9 {res['z9']}", f"- alphas {res['alphas']}",
          f"- ceilings: lo12 {res['ceilings']}; b224_4375_long {B_LONG_CEIL}",
          f"- Q1 on CloudSen12's training views: {res['q1_cloudsen12']}"]
    (OUT / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
