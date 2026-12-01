#!/usr/bin/env python
"""Read A4's output-design pilots by the rule pre-registered on 2026-12-01 at 14:45 (docs/plans/a4_ben_v2_design.md). `.venv`.

    .venv/bin/python eo/experiments/bigearthnet/benv2_design_read.py [--state /data/enric/rcp_a4bd/state]
                                                                     [--out /data/enric/reports/benv2/design/pilot_read]
    .venv/bin/python eo/experiments/bigearthnet/benv2_design_read.py --selftest

For each pilot D (P-Q a4bdq, P-R a4bdr, P-M a4bdm; seed 42): a row's score is its best epoch's macro F1 at 0.5 on val
(eval_ben_design.py's `marginal_macro_f1_at_0.5`, in points); the search score is the mean of the two rows. Against the
matched baseline T1 (a4bt1_s42_20261130_1423, read from Step 6's stored decodes: S2 60.06, S1+S2 62.01, 61.03):
    (P) Delta >= +1.5 and both rows above T1's: promising, to the confirmation (C)
    (L) -1.5 < Delta < +1.5 (or rows that disagree in sign, read each on its own: (L) at best)
    (W) Delta <= -1.5
The wrong-input control at each row's selected checkpoint must read <= 25, or the pilot is not read. A pilot whose state
says failed is excluded and reported. The confirmations (a4bd<x>c, T6's recipe) are read against T6 when present:
real chance of surpassing iff search >= 64.43 and S2 >= 63.53 and S1+S2 >= 63.84.
Beside, deciding nothing: per-class F1, micro/macro-mAP, the labels predicted per patch, the slot mass, the teacher-forced
val loss curve; map: the greedy map's classes and cells, and the sampled maps' class frequency above 0.5; mil: its cells
against cells19.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

VAL = Path("/data/enric/reports/benv2/design/val")
STEP6 = Path("/data/enric/reports/benv2/step6/val")
RUNS = Path("/data/enric/runs/pretrain/phase6")
T1 = "a4bt1_s42_20261130_1423"
T6 = "a4bt6_s42_20261130_1423"
T1_ROWS = {"S2": 60.06, "S1S2": 62.01}            # Step 6's read (K = 8), reproduced from the stored decodes below
FINAL_ROWS = {"S2": 63.53, "S1S2": 63.84}         # the final configuration's reported rows (S2 at K = 64)
T6_SEARCH = 63.43
BAND = 1.5
WRONG_MAX = 25.0
NAMES = {"q": "P-Q", "r": "P-R", "m": "P-M"}


def row_scores(root: Path, row: str):
    """{checkpoint step: points} of marginal_macro_f1_at_0.5 for one row, and the JSONs."""
    out, js = {}, {}
    for j in sorted(root.glob(f"checkpoint-*/val/{row}.json")):
        m = json.loads(j.read_text())
        step = int(j.parts[-3].split("-")[1])
        out[step] = 100 * m["marginal_macro_f1_at_0.5"]
        js[step] = m
    return out, js


def best(sc: dict):
    """The best epoch's (step, score); ties go to the later step (the job's selection)."""
    step = max(sc, key=lambda k: (sc[k], k))
    return step, sc[step]


def band(delta: float, rows_d: dict) -> str:
    signs = {np.sign(v) for v in rows_d.values()}
    if len(signs) > 1 and 0 not in signs:
        return "L" if -BAND < delta < BAND or delta >= BAND else "W"
    if delta >= BAND and all(v > 0 for v in rows_d.values()):
        return "P"
    if delta <= -BAND:
        return "W"
    return "L"


def read_run(run: str, root: Path = VAL):
    rows, sel, beside = {}, {}, {}
    for row in ("S2", "S1S2"):
        sc, js = row_scores(root / run, row)
        if not sc:
            return None
        st, v = best(sc)
        rows[row], sel[row] = v, st
        m = js[st]
        wrong = root / run / f"checkpoint-{st}" / "val" / f"{row}_wrong.json"
        wm = json.loads(wrong.read_text()) if wrong.is_file() else None
        b = {"curve": {k: round(x, 2) for k, x in sorted(sc.items())},
             "per_class_f1": [round(100 * x, 1) for x in m["marginal_per_class_f1_at_0.5"]],
             "micro_map": m.get("micro_map"), "macro_map": m.get("macro_map"),
             "labels_at_0.5": m.get("mean_labels_at_0.5"), "labels_true": m.get("mean_labels_true"),
             "slot_mass": m.get("mean_slot_mass"),
             "wrong_input": None if wm is None else round(100 * wm["marginal_macro_f1_at_0.5"], 2)}
        if m.get("design") == "map":
            b["greedy_map_classes"] = round(100 * m["greedy_macro_f1_tm"], 2)
            b["greedy_cells"] = m.get("greedy_cells")
            npz = root / run / f"checkpoint-{st}" / "val" / f"{row}.npz"
            if npz.is_file():
                from eo.eval.ben import f1_macro_tm
                z = np.load(npz)
                b["sample_freq_above_0.5"] = round(100 * f1_macro_tm(z["truth"], z["sample_freq"] > 0.5)["macro_f1"], 2)
                b["marginal_above_1_share"] = float((z["marginal"] > 1).mean())
        if m.get("design") == "mil":
            b["cells_vs_refmap"] = m.get("cells_vs_refmap")
        beside[row] = b
    return {"rows": rows, "selected": sel, "search": float(np.mean(list(rows.values()))), "beside": beside}


def val_curve(run: str):
    st = RUNS / run / "trainer_state.json"
    if not st.is_file():
        return None
    return [(h["step"], round(h["eval_loss"], 4)) for h in json.loads(st.read_text())["log_history"] if "eval_loss" in h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=Path("/data/enric/rcp_a4bd/state"))
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/design/pilot_read"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    base = read_run(T1, STEP6)
    if base is None or any(abs(round(base["rows"][r], 2) - T1_ROWS[r]) > 0.005 for r in T1_ROWS):
        sys.exit(f"T1 does not reproduce Step 6's read: {None if base is None else base['rows']}")
    res = {"rule": "docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-01 14:45", "baseline": {"run": T1, **base},
           "pilots": {}, "confirmations": {}}
    lines = ["# A4 output-design pilots: the read", "",
             f"Baseline T1 ({T1}): S2 {base['rows']['S2']:.2f}, S1+S2 {base['rows']['S1S2']:.2f}, search {base['search']:.2f}.", "",
             "| Pilot | Run | S2 (step) | S1+S2 (step) | Search | Δ | Band | Wrong input S2 / S1+S2 |", "|---|---|---|---|---|---|---|---|"]
    q = (a.state / "queue.txt").read_text().split("\n") if (a.state / "queue.txt").is_file() else []
    runs = {}
    for line in q:
        if not line.strip():
            continue
        name, run = line.split()
        run_f = a.state / f"{name}.run"
        runs[name] = run_f.read_text().strip() if run_f.is_file() else run
    for name, run in runs.items():
        if name == "S0":
            continue
        d = re.match(r"^a4bd([qrm])(c)?_", run)
        if not d:
            continue
        x, conf = d.group(1), bool(d.group(2))
        failed = (a.state / f"{name}.failed").is_file()
        r = None if failed else read_run(run)
        if r is None:
            res["pilots" if not conf else "confirmations"][NAMES[x]] = {"run": run, "excluded": "failed" if failed else "no scores"}
            lines.append(f"| {NAMES[x]}{' (C)' if conf else ''} | {run} | — | — | — | — | excluded ({'failed' if failed else 'no scores'}) | |")
            continue
        wr = {k: r["beside"][k]["wrong_input"] for k in ("S2", "S1S2")}
        ctrl_ok = all(v is not None and v <= WRONG_MAX for v in wr.values())
        if not conf:
            rows_d = {k: r["rows"][k] - base["rows"][k] for k in r["rows"]}
            delta = r["search"] - base["search"]
            b = band(delta, rows_d) if ctrl_ok else "not read (control)"
            res["pilots"][NAMES[x]] = {"run": run, **r, "delta": delta, "rows_delta": rows_d, "band": b,
                                       "wrong_input_ok": ctrl_ok, "val_loss": val_curve(run)}
        else:
            delta = r["search"] - T6_SEARCH
            surpass = (r["search"] >= T6_SEARCH + 1.0 and all(r["rows"][k] >= FINAL_ROWS[k] for k in FINAL_ROWS))
            b = ("surpasses" if surpass else "does not surpass") if ctrl_ok else "not read (control)"
            res["confirmations"][NAMES[x]] = {"run": run, **r, "delta_vs_t6": delta, "verdict": b,
                                              "wrong_input_ok": ctrl_ok, "val_loss": val_curve(run)}
        lines.append(f"| {NAMES[x]}{' (C)' if conf else ''} | {run} | {r['rows']['S2']:.2f} ({r['selected']['S2']}) | "
                     f"{r['rows']['S1S2']:.2f} ({r['selected']['S1S2']}) | {r['search']:.2f} | {delta:+.2f} | {b} | "
                     f"{wr['S2']} / {wr['S1S2']} |")
    lines += ["", "Beside, deciding nothing:", ""]
    for kind in ("pilots", "confirmations"):
        for nm, v in res[kind].items():
            if "beside" not in v:
                continue
            for row in ("S2", "S1S2"):
                bz = v["beside"][row]
                extra = {k: bz[k] for k in ("greedy_map_classes", "greedy_cells", "sample_freq_above_0.5",
                                             "marginal_above_1_share", "cells_vs_refmap") if k in bz}
                lines.append(f"- {nm} {row}: curve {bz['curve']}; micro-mAP {bz['micro_map']:.3f}, macro-mAP {bz['macro_map']:.3f}; "
                             f"labels at 0.5 {bz['labels_at_0.5']:.2f} (true {bz['labels_true']:.2f}); slot {bz['slot_mass']:.3f}; {extra}")
                lines.append(f"  per class: {bz['per_class_f1']}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    (a.out / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    cases = [(2.0, {"S2": 1.0, "S1S2": 3.0}, "P"), (2.0, {"S2": -0.5, "S1S2": 4.5}, "L"), (1.49, {"S2": 1.0, "S1S2": 2.0}, "L"),
             (-1.5, {"S2": -1.0, "S1S2": -2.0}, "W"), (-1.0, {"S2": -1.0, "S1S2": -1.0}, "L"), (1.5, {"S2": 0.0, "S1S2": 3.0}, "L"),
             (-2.0, {"S2": 0.5, "S1S2": -4.5}, "W")]
    ok = True
    for dl, rd, want in cases:
        got = band(dl, rd)
        ok &= got == want
        print(f"band({dl}, {rd}) = {got} (want {want})")
    assert best({313: 50.0, 626: 52.0, 939: 52.0}) == (939, 52.0)
    print("selftest", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
