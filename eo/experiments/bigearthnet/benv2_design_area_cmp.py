#!/usr/bin/env python
"""Recall by area, compared across runs (A4 output designs; descriptive, deciding nothing; `.venv`). Added 2026-12-01 17:55,
after P-R's first epoch-1 number and before any pilot's read (docs/plans/a4_ben_v2_design.md, D0.7's extension).

For each run's stored val decodes (an npz with rows, truth, marginal: eval_ben.py's or eval_ben_design.py's), against
reBEN's reference maps of the same val patches: recall of a present (patch, class) pair by the class's area of the patch,
for pairs that dominate a cell of the 14 x 14 token grid and for those that dominate none; the false-positive rate; and the
macro F1 at 0.5 split into the 6 rarest classes and the other 13 (by val positives). A design that reads the image cell by
cell should gain most where the set design loses most: small pairs and pairs that dominate no cell.

    .venv/bin/python eo/experiments/bigearthnet/benv2_design_area_cmp.py LABEL=path/to/S2.npz [LABEL=...] [--out DIR]
    .venv/bin/python eo/experiments/bigearthnet/benv2_design_area_cmp.py --from-read /data/enric/reports/benv2/design/pilot_read/read.json
Writes <out>/area_cmp.{json,md} (default /data/enric/reports/benv2/design/area_cmp).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.ben import labels as L  # noqa: E402
from eo.eval.ben import f1_macro_tm  # noqa: E402

AREA = Path("/data/enric/reports/benv2/design/refmaps/area_train_val.npy")      # (24,000, 19), rows as maps' rows.npy
ROWS = Path("/data/enric/data/reben/benv2_refmaps/rows.npy")
CELLS = Path("/data/enric/data/reben/benv2_refmaps/cells19.npy")
VAL = Path("/data/enric/reports/benv2/design/val")
STEP6 = Path("/data/enric/reports/benv2/step6/val")
BINS = [(0, 0.01), (0.01, 0.05), (0.05, 0.25), (0.25, 1.01)]
T1 = "a4bt1_s42_20261130_1423"


def load_refs():
    area_all, rows_maps, cells = np.load(AREA), np.load(ROWS), np.load(CELLS)
    return area_all, {int(r): i for i, r in enumerate(rows_maps)}, cells


def describe(npz: Path, refs) -> dict:
    area_all, pos_of, cells = refs
    z = np.load(npz)
    rows, truth, pred = z["rows"], z["truth"].astype(bool), z["marginal"] > 0.5
    area = area_all[[pos_of[int(r)] for r in rows]]
    if not ((area > 0) == truth).all():
        raise SystemExit(f"{npz}: the maps' area and the decodes' truth disagree")
    dom = np.stack([(cells[rows] == c).any(1) for c in range(19)], 1)
    out = {"npz": str(npz), "n": int(len(rows)), "macro_f1": round(100 * f1_macro_tm(truth, pred)["macro_f1"], 2)}
    for lo, hi in BINS:
        m = truth & (area >= lo) & (area < hi)
        out[f"recall [{lo}, {hi})"] = round(float(pred[m].mean()), 4)
    for d, nm in ((True, "recall, dominates a cell"), (False, "recall, dominates no cell")):
        m = truth & (dom == d)
        out[nm] = round(float(pred[m].mean()), 4)
    out["false_positive_rate"] = round(float((pred & ~truth).sum() / (~truth).sum()), 4)
    pos = truth.sum(0)
    rare = np.argsort(pos)[:6]
    pc = np.array(f1_macro_tm(truth, pred)["per_class_f1"])
    out["macro_f1_rare6"] = round(100 * float(pc[rare].mean()), 2)
    out["macro_f1_other13"] = round(100 * float(np.delete(pc, rare).mean()), 2)
    out["rare6"] = [L.SHORT[c] for c in rare]
    return out


def from_read(path: Path):
    """The baseline T1 and each read pilot at its selected checkpoint, per row."""
    r = json.loads(path.read_text())
    pairs = []
    for row in ("S2", "S1S2"):
        st = r["baseline"]["selected"][row]
        pairs.append((f"T1 {row}", STEP6 / T1 / f"checkpoint-{st}" / "val" / f"{row}.npz"))
        for kind in ("pilots", "confirmations"):
            for nm, v in r.get(kind, {}).items():
                if "selected" in v:
                    pairs.append((f"{nm}{' (C)' if kind == 'confirmations' else ''} {row}",
                                  VAL / v["run"] / f"checkpoint-{v['selected'][row]}" / "val" / f"{row}.npz"))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="*", help="LABEL=path.npz")
    ap.add_argument("--from-read", type=Path)
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/design/area_cmp"))
    a = ap.parse_args()
    pairs = [(p.split("=", 1)[0], Path(p.split("=", 1)[1])) for p in a.pairs]
    if a.from_read:
        pairs += from_read(a.from_read)
    if not pairs:
        sys.exit("no runs given")
    refs = load_refs()
    res = {lab: describe(f, refs) for lab, f in pairs}
    cols = [f"recall [{lo}, {hi})" for lo, hi in BINS] + ["recall, dominates a cell", "recall, dominates no cell",
                                                         "false_positive_rate", "macro_f1", "macro_f1_rare6", "macro_f1_other13"]
    heads = ["< 1%", "1–5%", "5–25%", "≥ 25%", "dominates a cell", "dominates none", "false-positive rate", "macro F1",
             "rare 6", "other 13"]
    lines = ["# Recall by area of the patch, across runs (val; descriptive)", "",
             "Recall of a present (patch, class) pair by the class's area of the patch, and by whether it dominates a cell of "
             "the 14 × 14 token grid; macro F1 at 0.5 over the 6 rarest classes and the other 13.", "",
             "| Run | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    for lab, v in res.items():
        lines.append(f"| {lab} | " + " | ".join(str(v[c]) for c in cols) + " |")
    lines += ["", f"Rare 6 (by val positives): {next(iter(res.values()))['rare6']}"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "area_cmp.json").write_text(json.dumps(res, indent=2) + "\n")
    (a.out / "area_cmp.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
