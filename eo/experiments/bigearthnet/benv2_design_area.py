#!/usr/bin/env python
"""Where the current design loses, by how much of the patch a class covers (A4 output designs; descriptive, deciding
nothing; `.venv`). Val only: T6's stored decodes (the final configuration: S2 at checkpoint-3443, K = 64; S1+S2 at
checkpoint-3756, K = 8) against reBEN's reference maps of the same val patches.

For every present (patch, class) pair: the class's area fraction of the patch (from the 120-px map), whether it dominates a
cell of the 14 x 14 token grid, and whether the final configuration predicts it (marginal > 0.5). Recall by area bin, per
row; and for absent pairs, the false-positive rate. Also the share of the macro F1's misses that sit in pairs covering
under 5% of the patch.

    .venv/bin/python eo/experiments/bigearthnet/benv2_design_area.py
Writes /data/enric/reports/benv2/design/area/area.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.ben import labels as L  # noqa: E402

K64 = Path("/data/enric/reports/benv2/step6/val_k/k64/a4bt6_s42_20261130_1423/checkpoint-3443/val/S2.npz")
K8 = Path("/data/enric/reports/benv2/step6/val/a4bt6_s42_20261130_1423/checkpoint-3756/val/S1S2.npz")
AREA = Path("/data/enric/reports/benv2/design/refmaps/area_train_val.npy")      # (24,000, 19), rows as maps' rows.npy
ROWS = Path("/data/enric/data/reben/benv2_refmaps/rows.npy")
CELLS = Path("/data/enric/data/reben/benv2_refmaps/cells19.npy")
OUT = Path("/data/enric/reports/benv2/design/area")
BINS = [(0, 0.01), (0.01, 0.05), (0.05, 0.25), (0.25, 1.01)]


def main():
    area_all = np.load(AREA)
    rows_maps = np.load(ROWS)
    pos_of = {int(r): i for i, r in enumerate(rows_maps)}
    cells = np.load(CELLS)
    res, lines = {}, ["# Where the current design loses, by area (val; T6's final decodes)", ""]
    for name, f in (("S2", K64), ("S1S2", K8)):
        z = np.load(f)
        rows, truth, pred = z["rows"], z["truth"].astype(bool), z["marginal"] > 0.5
        area = area_all[[pos_of[int(r)] for r in rows]]
        dom = np.stack([(cells[rows] == c).any(1) for c in range(19)], 1)
        if not ((area > 0) == truth).all():
            sys.exit(f"{name}: the maps' area and the decodes' truth disagree")
        out = {"n": int(len(rows)), "recall_by_area": {}, "dominates_no_cell": {}}
        for lo, hi in BINS:
            m = truth & (area >= lo) & (area < hi)
            out["recall_by_area"][f"[{lo}, {hi})"] = {"pairs": int(m.sum()), "recall": float(pred[m].mean()) if m.any() else None}
        for d in (True, False):
            m = truth & (dom == d)
            out["dominates_no_cell" if not d else "dominates_a_cell"] = {"pairs": int(m.sum()), "recall": float(pred[m].mean())}
        miss = truth & ~pred
        out["misses"] = int(miss.sum())
        out["misses_under_5pct_area"] = float((miss & (area < 0.05)).sum() / max(miss.sum(), 1))
        out["present_under_5pct_area"] = float((truth & (area < 0.05)).sum() / truth.sum())
        out["false_positive_rate"] = float((pred & ~truth).sum() / (~truth).sum())
        # per class: recall on pairs >= 25% of the patch vs < 5%
        pc = {}
        for c in range(19):
            big = truth[:, c] & (area[:, c] >= 0.25)
            small = truth[:, c] & (area[:, c] < 0.05)
            pc[L.SHORT[c]] = {"recall_big": float(pred[big, c].mean()) if big.any() else None, "n_big": int(big.sum()),
                              "recall_small": float(pred[small, c].mean()) if small.any() else None, "n_small": int(small.sum())}
        out["per_class"] = pc
        res[name] = out
        lines += [f"## {name} ({f.parent.parent.name}, {len(rows)} patches)", "",
                  "| area of the patch | present pairs | recall |", "|---|---|---|"]
        for k, v in out["recall_by_area"].items():
            lines.append(f"| {k} | {v['pairs']} | {'' if v['recall'] is None else round(v['recall'], 3)} |")
        lines += ["", f"Dominates a cell: recall {out['dominates_a_cell']['recall']:.3f} ({out['dominates_a_cell']['pairs']} pairs); "
                      f"dominates no cell: {out['dominates_no_cell']['recall']:.3f} ({out['dominates_no_cell']['pairs']}). "
                      f"{100 * out['misses_under_5pct_area']:.1f}% of the {out['misses']} misses cover under 5% of the patch "
                      f"(such pairs are {100 * out['present_under_5pct_area']:.1f}% of present pairs). False-positive rate "
                      f"{out['false_positive_rate']:.4f}.", "",
                  "| class | recall at >= 25% (n) | recall at < 5% (n) |", "|---|---|---|"]
        for c, v in pc.items():
            rb = "" if v["recall_big"] is None else f"{v['recall_big']:.2f}"
            rs = "" if v["recall_small"] is None else f"{v['recall_small']:.2f}"
            lines.append(f"| {c} | {rb} ({v['n_big']}) | {rs} ({v['n_small']}) |")
        lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "area.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT / "area.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
