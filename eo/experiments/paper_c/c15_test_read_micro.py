#!/usr/bin/env python
"""Paper C Thread 1: C1.5's BEN test cells in a micro F1 beside the macro F1 that C1.5 read (26 Dec 2026; `a2seg` env, CPU).

GEO-Bench-2's BigEarthNet score is very likely a micro F1 (terratorch 1.0.2's Multilabel_F1_Score), and C1.5 read a macro
F1. This scores the same stored test predictions, on the same rows, in micro: S and M1', seeds 42-46, K = 64 at view 0,
marginal > 0.5. The models, the validity rules and the labels are c15_test_read's, imported, not copied. The bootstrap is
C1.5's: 1,000 sample resamples, seed 0, the five models resampled together (t1_test_read.boot_idx). The read covers all test
samples and the no-overlap samples (the same subsets file, by SHA-256). It also gives the mean over the four tasks
(PASTIS-7, CloudSen12, KuroSiwo, BEN S2) of M1' minus S, in both scores. The three map cells come from C1.5's stored
read.json, unchanged.

    python eo/experiments/paper_c/c15_test_read_micro.py check     no test label is read: on val, and with controls
    python eo/experiments/paper_c/c15_test_read_micro.py read --subsets FILE --subsets-sha SHA

micro F1 = 2 sum TP / (2 sum TP + sum FP + sum FN), over every (sample, class) cell, with marginal > 0.5; checked against
torchmetrics' MultilabelF1Score(average="micro") on that thresholded set.

check (each case has a control that must fail):
  M1  on S s42's stored val K = 64 decodes (both conditions), this micro equals torchmetrics' micro within 1e-4 points, and
      the macro path (c15_test_read.ben_value) equals torchmetrics' macro within 1e-4 points (torchmetrics sums in float32:
      measured 8.6e-7 and 4.6e-6) and the stored macro within 1e-9;
      control: micro and macro differ by more than 1 point;
  M2  control: labels one row off move the micro by more than 1 point;
  M3  every one of the 20 BEN test decodes passes c15_test_read's validity rules (no label opened), and a planted fault
      (another npz hash) is refused;
  M4  the four-task mean on C1.5's stored read.json reproduces M1' - S = -0.82 (2 decimals) in macro.
read: it refuses unless check_micro.json passes for this very script, and unless GO_micro names this script's SHA-256
(written by the orchestrator after Enric's yes: worklog §4, item 118). It reads once: it refuses if read_micro.json exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import c15_test_read as R                     # noqa: E402  (its own sys.path set-up imports t1_test_read)

T1 = R.T1
OUT = R.T / "c15t/read_micro"
GO = R.T / "c15t/GO_micro"
STORED = R.OUT / "read.json"
FOUR = ("pastis", "cloudsen12", "kurosiwo", "ben_S2")


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def micro_f1(y: np.ndarray, marginal: np.ndarray) -> float:
    y, p = np.asarray(y, bool), np.asarray(marginal) > 0.5
    tp, fp, fn = float((y & p).sum()), float((~y & p).sum()), float((y & ~p).sum())
    d = 2 * tp + fp + fn
    return (2 * tp / d if d else 0.0) * 100


def tm_f1(y: np.ndarray, marginal: np.ndarray, average: str) -> float:
    import torch
    from torchmetrics.classification import MultilabelF1Score
    # The marginals can exceed 1 (up to 1.22 on S s42's val S2), and torchmetrics then applies a sigmoid before its threshold.
    # So it gets the thresholded set (marginal > 0.5, C1.5's rule) as 0/1 floats, which it keeps as they are.
    f = MultilabelF1Score(num_labels=y.shape[1], average=average, threshold=0.5, zero_division=0)
    pred = torch.from_numpy((np.asarray(marginal) > 0.5).astype(np.float32))
    return float(f(pred, torch.from_numpy(np.asarray(y, np.int64)))) * 100


def row_stats(ys_ms: list, value, sel: np.ndarray = None) -> dict:
    """c15_test_read.ben_row with the value function given: the five models on the same rows, resampled together."""
    pairs = [(y if sel is None else y[sel], m if sel is None else m[sel]) for y, m in ys_ms]
    vals = [value(y, m) for y, m in pairs]
    n = len(pairs[0][0])
    v = np.array([np.mean([value(y[i], m[i]) for y, m in pairs]) for i in T1.boot_idx(n)])
    return {"mean": float(np.mean(vals)), "sd": float(st.stdev(vals)), "values": vals,
            "lo95": float(np.percentile(v, 2.5)), "hi95": float(np.percentile(v, 97.5)), "n": int(n)}


def ben_units(M: dict) -> dict:
    """c15_test_read's BEN units alone (its ben_unit and validity rules), without hashing the map decodes."""
    return {f"{c}/{r}{s}": R.ben_unit(r, s, c, M) for c in R.BEN_CONDS for r in R.ROWS for s in R.SEEDS}


def four_mean(cells: dict, ben_s2_diff: float) -> float:
    """M1' - S averaged over the four tasks: the maps' headline from C1.5's read, BEN S2 as given."""
    d = [cells[t]["rows"]["headline"]["m_minus_s_all"] for t in FOUR[:3]] + [ben_s2_diff]
    return float(np.mean(d))


def cmd_check(a) -> int:
    cases = []
    case = lambda n, ok, why: cases.append({"case": n, "ok": bool(ok), "detail": why})  # noqa: E731
    worst_mi, worst_ma, worst_st, gap, ctl = 0.0, 0.0, 0.0, 1e9, 0.0
    for cond in R.BEN_CONDS:
        z = np.load(R.BEN_VAL_REF / f"{cond}.npz")
        ref = json.loads((R.BEN_VAL_REF / f"{cond}.json").read_text())["marginal_macro_f1_at_0.5"] * 100
        y, m = R.ben_labels(z["rows"], "val"), z["marginal"].astype(np.float64)
        mi, ma = micro_f1(y, m), R.ben_value(y, m)
        worst_mi = max(worst_mi, abs(mi - tm_f1(y, m, "micro")))
        worst_ma = max(worst_ma, abs(ma - tm_f1(y, m, "macro")))
        worst_st = max(worst_st, abs(ma - ref))
        gap = min(gap, abs(mi - ma))
        ctl = max(ctl, abs(micro_f1(np.roll(y, 1, axis=0), m) - mi))
        print(f"val S s42 {cond}: micro {mi:.2f}, macro {ma:.2f}", flush=True)
    case("M1 micro = torchmetrics micro; macro = torchmetrics macro = stored", worst_mi < 1e-4 and worst_ma < 1e-4 and worst_st < 1e-9,
         f"micro {worst_mi:.1e}, macro {worst_ma:.1e}, stored {worst_st:.1e}")
    case("M1 control: micro and macro differ", gap > 1.0, f"smallest gap {gap:.2f} points")
    case("M2 control: labels one row off move the micro", ctl > 1.0, f"{ctl:.2f} points")
    M = R.kit_models()
    ben = ben_units(M)
    faults = [f"{k}: {f}" for k, u in ben.items() for f in u["faults"]]
    case("M3 the 20 BEN test decodes pass validity", len(ben) == 20 and not faults, f"{len(ben)} decodes; {faults[:3]}")
    k0 = sorted(ben)[0]
    planted = R.ben_faults(ben[k0]["json"], k0.split("/")[0], R.checkpoint_of(M, k0.split("/")[1][0], int(k0.split("/")[1][1:]), f"ben{k0.split('/')[0]}"), "0" * 64)
    case("M3 control: another npz hash is refused", bool(planted), f"{planted[:2]}")
    st_ = json.loads(STORED.read_text())["cells"]
    fm = four_mean(st_, st_["ben_S2"]["m_minus_s_all"])
    case("M4 the four-task mean in macro from C1.5's read", round(fm, 2) == -0.82, f"{fm:+.4f}")
    res = {"pass": all(c["ok"] for c in cases), "cases": cases, "script_sha256": sha_file(HERE), "made": time.strftime("%F %T")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_micro.json").write_text(json.dumps(res, indent=1) + "\n")
    for c in cases:
        print(("ok  " if c["ok"] else "FAIL") + f" {c['case']}: {c['detail']}")
    print("check", "passed" if res["pass"] else "FAILED")
    return 0 if res["pass"] else 1


def cmd_read(a) -> int:
    me = sha_file(HERE)
    ck = json.loads((OUT / "check_micro.json").read_text()) if (OUT / "check_micro.json").exists() else {}
    if ck.get("pass") is not True or ck.get("script_sha256") != me:
        raise SystemExit("check_micro.json does not pass for this script: the read stays closed")
    if not GO.exists() or me not in GO.read_text():
        raise SystemExit(f"{GO} does not name this script's SHA-256: no go (worklog §4, item 118)")
    if (OUT / "read_micro.json").exists():
        raise SystemExit("read_micro.json exists: the test is read once")
    if sha_file(Path(a.subsets)) != a.subsets_sha:
        raise SystemExit("the subsets file's SHA-256 differs from the one given")
    sub = json.loads(Path(a.subsets).read_text())
    M = R.kit_models()
    units = {"ben": ben_units(M)}
    faults = [f"{k}: {f}" for k, u in units["ben"].items() for f in u["faults"]]
    if faults:
        raise SystemExit("validity: " + " | ".join(faults))
    import pandas as pd
    ix = pd.read_parquet(R.BEN_INDEX)
    test_rows = ix[ix.split == "test"].row.to_numpy()
    if not np.array_equal(test_rows, np.arange(*R.BEN_ROWS)):
        raise SystemExit("BEN's test rows are not 24000-27999")
    y = R.ben_labels(test_rows, "test")              # ---- test labels are opened from here on
    stored = json.loads(STORED.read_text())
    res = {"what": "C1.5's BEN test cells in micro F1 beside macro (26 Dec); the macro is recomputed and must equal C1.5's read",
           "script_sha256": me, "stored_read": str(STORED), "stored_read_sha256": sha_file(STORED), "cells": {}}
    for cond in R.BEN_CONDS:
        ym = {}
        for row in R.ROWS:
            for seed in R.SEEDS:
                z = np.load(units["ben"][f"{cond}/{row}{seed}"]["npz"])
                if not np.array_equal(z["rows"], test_rows):
                    raise SystemExit(f"{cond}/{row}{seed}: its rows are not the test rows in order")
                ym[f"{row}{seed}"] = (y, z["marginal"].astype(np.float64))
        keep = R.subset_index([str(r) for r in test_rows], [str(r) for r in sub["benv2"]["no_overlap"]])
        cell = {"n_all": int(len(test_rows)), "n_no_overlap": int(len(keep)), "micro": {}, "macro": {}}
        for score, fn in (("micro", micro_f1), ("macro", R.ben_value)):
            for row in R.ROWS:
                five = [ym[f"{row}{s}"] for s in R.SEEDS]
                cell[score][row] = {"all": row_stats(five, fn), "no_overlap": row_stats(five, fn, keep)}
            for setn in ("all", "no_overlap"):
                cell[score][f"m_minus_s_{setn}"] = cell[score]["m"][setn]["mean"] - cell[score]["s"][setn]["mean"]
        old = stored["cells"][f"ben_{cond}"]
        same = all(abs(cell["macro"][r][s][k] - old["rows"][r][s][k]) < 1e-9 for r in R.ROWS for s in ("all", "no_overlap")
                   for k in ("mean", "lo95", "hi95"))
        if not same:
            raise SystemExit(f"ben_{cond}: the macro recomputed here differs from C1.5's read: not reported")
        res["cells"][f"ben_{cond}"] = cell
    res["four_task_mean_m_minus_s"] = {"macro": four_mean(stored["cells"], res["cells"]["ben_S2"]["macro"]["m_minus_s_all"]),
                                       "micro": four_mean(stored["cells"], res["cells"]["ben_S2"]["micro"]["m_minus_s_all"]),
                                       "tasks": list(FOUR), "maps": "mIoU headline from C1.5's read, unchanged"}
    res["made"] = time.strftime("%F %T")
    (OUT / "read_micro.json").write_text(json.dumps(res, indent=1) + "\n")
    for c, cell in res["cells"].items():
        for score in ("macro", "micro"):
            s, m = cell[score]["s"]["all"], cell[score]["m"]["all"]
            print(f"{c} {score}: S {s['mean']:.2f} [{s['lo95']:.2f}, {s['hi95']:.2f}]  M1′ {m['mean']:.2f} [{m['lo95']:.2f}, {m['hi95']:.2f}]"
                  f"  M1′ − S {cell[score]['m_minus_s_all']:+.2f} (no overlap {cell[score]['m_minus_s_no_overlap']:+.2f})")
    print("four-task mean M1′ − S:", {k: round(v, 2) for k, v in res["four_task_mean_m_minus_s"].items() if k in ("macro", "micro")})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    r = sp.add_parser("read"); r.add_argument("--subsets", required=True); r.add_argument("--subsets-sha", required=True)
    a = ap.parse_args()
    return {"check": cmd_check, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
