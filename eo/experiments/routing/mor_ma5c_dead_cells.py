"""Paper C, MoR analyses, M-A5 (c): dead cells. Per modality, at which of the 196 cells does a depth never occur over
E1's 4,416 rows? (`.venv`, CPU only.)

Written 2026-12-10 23:34 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A5 (c), from R0: MoR's
expert-choice routing left positions that never reach some depth).

DATA. M-A1's router-only captures of A42 and A43 on E1, all ten saves, fp32 and fp16; R42's depths from Read-1 at
checkpoint-3300 (the same draw at every save, M-A1). Input frame (the position whose input is patch j), with the
label frame beside. Slots: S2L2A, S1 (S1GRD or S1RTC), DEM, NDVI, LULC.

MEASURE. For each slot, cell j and depth d in {1, 2, 3}: n(j, d), the number of the 4,416 rows in which cell j's token
is at depth d. A cell is DEAD for d if n(j, d) = 0. Reported per slot: the count of cells dead for each d, and beside
it the count of NEAR-DEAD cells, n(j, d) / 4,416 < 1% while the slot's overall share of d is >= 5% (a depth the slot
uses, missing at that cell). Across seeds: the Jaccard overlap of A42's and A43's dead (and near-dead) cell sets.

CONTROLS.
  * R42 must read 0 dead and 0 near-dead cells in every slot (its depths are a uniform draw; the chance that a cell
    misses a depth over 4,416 rows is about 3 x (2/3)^4416). If it does not, the read is VOID.
  * Planted control, which must fire: in a copy of A43's fp32 capture at checkpoint-3300, every depth-3 token at 10
    cells of each slot (drawn with default_rng(0) before anything is looked at) is set to depth 2. The count must find
    those 10 cells dead for depth 3, in every slot where depth 3 occurred at all 10 before the plant, and no other
    cell newly dead.
RULE (fp32, saves 990, 1980 and 3300, both seeds):
  * a slot HAS DEAD CELLS for depth d iff >= 1 cell is dead for d at every one of the six seed x save units;
  * they are REPRODUCIBLE iff in addition the dead sets of A42 and A43 overlap (Jaccard >= 0.5) at every save;
  * otherwise "no dead cells" (if 0 at every unit) or "sometimes" (anything else), reported save by save.
  The same rule on near-dead cells, beside. fp16 by the same rule; all ten saves shown beside.
  PREDICTION (a signal): none, except DEM's shallow cells (dead or near-dead for depth 3 on A43).
Outputs: /data/enric/reports/paper_c/mor_meeting/ma5c/{ma5c.json, verdicts.md}, figs/ma5c_*.png.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma5c")
FIGS = Path("/data/enric/reports/paper_c/mor_meeting/figs")
SAVES = [330 * k for k in range(1, 11)]
VSAVES = (990, 1980, 3300)
SEEDS = ("A42", "A43")
PRECS = ("fp32", "fp16")
FRAMES = ("input", "label")
SLOTS = ["S2L2A", "S1", "DEM", "NDVI", "LULC"]
SLOT_MODS = {0: (1,), 1: (2, 3), 2: (4,), 3: (5,), 4: (6,)}
NEAR, USED, JACC, N_PLANT = 0.01, 0.05, 0.5, 10


def blocks(depth, mods):
    """[R, L] -> depth per row, slot and cell [R, 5, 196]."""
    R = depth.shape[0]
    idx = np.full((R, 5, 196), -1, np.int64)
    for r in range(R):
        for s, ms in SLOT_MODS.items():
            p = np.flatnonzero(np.isin(mods[r], ms))
            assert p.size == 196 and np.all(np.diff(p) == 1), (r, s, p.size)
            idx[r, s] = p
    return np.take_along_axis(depth, idx.reshape(R, -1), axis=1).reshape(R, 5, 196)


def load(run, ckpt, prec, frame):
    if run == "R42":
        z = np.load(READ1 / f"e1_{prec}" / "e1_R42" / "checkpoint-3300" / "tokens_router.npz")
    else:
        z = np.load(CAP / run / f"checkpoint-{ckpt}" / prec / "router.npz")
    return blocks(z["depth"], z["input_mod" if frame == "input" else "label_mod"])


def counts(d):
    """[R, 5, 196] -> n [5, 196, 3]."""
    return np.stack([(d == k).sum(0) for k in (1, 2, 3)], -1)


def read(n):
    R = n[0].sum(-1)[0]
    out = {}
    for s in range(5):
        share = n[s].sum(0) / n[s].sum()
        out[SLOTS[s]] = {"share": share.round(4).tolist()}
        for k in range(3):
            dead = np.flatnonzero(n[s][:, k] == 0)
            near = np.flatnonzero((n[s][:, k] / R < NEAR) & (share[k] >= USED))
            out[SLOTS[s]][f"d{k + 1}"] = {"dead": dead.tolist(), "near": near.tolist()}
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def verdict(units, kind, k):
    """units: {(seed, save): slot read} -> verdict for depth k on 'dead' or 'near'."""
    n = {u: len(v[f"d{k}"][kind]) for u, v in units.items()}
    j = {c: jaccard(units[("A42", c)][f"d{k}"][kind], units[("A43", c)][f"d{k}"][kind]) for c in VSAVES}
    if all(x >= 1 for x in n.values()):
        v = "reproducible" if all(x >= JACC for x in j.values()) else "has dead cells, not reproducible"
    elif all(x == 0 for x in n.values()):
        v = "none"
    else:
        v = "sometimes"
    return {"verdict": v, "cells": {f"{a}@{c}": n[(a, c)] for a, c in n}, "jaccard": {c: round(x, 3) for c, x in j.items()}}


def planted_control():
    d = load("A43", 3300, "fp32", "input").copy()
    rng = np.random.default_rng(0)
    cells = {s: np.sort(rng.choice(196, N_PLANT, replace=False)) for s in range(5)}
    before = counts(d)
    for s, cs in cells.items():
        blk = d[:, s, :]
        for c in cs:
            col = blk[:, c]
            col[col == 3] = 2
    after = counts(d)
    res = {}
    for s in range(5):
        had = [int(c) for c in cells[s] if before[s][c, 2] > 0]
        newly = set(np.flatnonzero((after[s][:, 2] == 0) & (before[s][:, 2] > 0)).tolist())
        res[SLOTS[s]] = {"planted": cells[s].tolist(), "had_depth3": had, "newly_dead": sorted(newly),
                         "pass": newly == set(had)}
    return {"slots": res, "pass": all(v["pass"] for v in res.values())
            and sum(len(v["had_depth3"]) for v in res.values()) > 0}


def figure(reads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    cols = [(a, c) for a in SEEDS for c in VSAVES] + [("R42", 3300)]
    fig, ax = plt.subplots(5 * 3, len(cols), figsize=(1.6 * len(cols), 1.7 * 15))
    for ci, (a, c) in enumerate(cols):
        n = reads[(a, c, "fp32", "input")]["n"]
        for s in range(5):
            for k in range(3):
                m = (n[s][:, k] / n[s].sum(-1)).reshape(14, 14)
                x = ax[s * 3 + k, ci]
                x.imshow(m, vmin=0, vmax=1, cmap="magma"); x.set_xticks([]); x.set_yticks([])
                x.set_title(f"{a}@{c} {SLOTS[s]} d{k + 1}\ndead {int((n[s][:, k] == 0).sum())}", fontsize=5)
    fig.suptitle("Share of E1's 4,416 rows at each depth, per cell (input frame, fp32)", fontsize=9)
    fig.savefig(FIGS / "ma5c_depth_share_maps.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    plant = planted_control()
    print("planted control", "PASS" if plant["pass"] else "FAIL", flush=True)
    reads = {}
    for run in SEEDS + ("R42",):
        for c in (SAVES if run != "R42" else (3300,)):
            for p in PRECS:
                for f in FRAMES:
                    n = counts(load(run, c, p, f))
                    reads[(run, c, p, f)] = {"n": n, "read": read(n)}
        print(run, round(time.time() - t0), "s", flush=True)
    r42_bad = {f"{p}|{f}|{s}|d{k}": (len(reads[("R42", 3300, p, f)]["read"][s][f"d{k}"]["dead"]),
                                     len(reads[("R42", 3300, p, f)]["read"][s][f"d{k}"]["near"]))
               for p in PRECS for f in FRAMES for s in SLOTS for k in (1, 2, 3)}
    r42_ok = all(v == (0, 0) for v in r42_bad.values())
    verdicts = {}
    for p in PRECS:
        for f in FRAMES:
            for s in SLOTS:
                units = {(a, c): reads[(a, c, p, f)]["read"][s] for a in SEEDS for c in VSAVES}
                for kind in ("dead", "near"):
                    for k in (1, 2, 3):
                        v = verdict(units, kind, k)
                        if not (r42_ok and plant["pass"]):
                            v["verdict"] = "void (" + ("random router" if not r42_ok else "planted control") + ")"
                        v["ten_saves"] = {f"{a}@{c}": len(reads[(a, c, p, f)]["read"][s][f"d{k}"][kind])
                                          for a in SEEDS for c in SAVES}
                        verdicts[f"{p}|{f}|{kind}|{s}|d{k}"] = v
    meta = {"written": "2026-12-10 23:34 CET", "ran": time.strftime("%F %T"), "seconds": round(time.time() - t0),
            "planted_control": plant, "r42_dead_near": r42_bad, "r42_ok": r42_ok}
    full = {f"{a}|{c}|{p}|{f}": v["read"] for (a, c, p, f), v in reads.items()}
    (OUT / "ma5c.json").write_text(json.dumps({"meta": meta, "verdicts": verdicts, "reads": full}, indent=1) + "\n")
    lines = [f"# M-A5 (c) verdicts ({meta['ran']})", "", f"planted control: {plant['pass']}; R42 clean: {r42_ok}", ""]
    for k, v in verdicts.items():
        lines.append(f"- {k}: **{v['verdict']}**  {v['cells']}  J {v['jaccard']}")
    (OUT / "verdicts.md").write_text("\n".join(lines) + "\n")
    figure(reads)
    print("wrote", OUT, round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.exit(main())
