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
against cells19. For both, `localisation` (added 2026-12-01 16:34, before any pilot number; RCP's mil scoring has no cells): the
predicted cell map (map's greedy cells, mil's best class per cell) against cells19 as aligned, against the same map with
the grid turned 180 degrees (each patch keeps its classes, which move in space: the control), and against the patch's top
class at every cell (no localisation at all), on all patches and on those whose cells19 holds two classes or more.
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
# (D), M with O4b's dihedral views (a4bdmv; docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-02): (C)'s rule with the
# current model, O4b at the matched seed 42, in T6's place. Both numbers are checked against the stored reads before use.
O7_READ = Path("/data/enric/reports/benv2/opt/reads/o7/read.json")
O4B = "a4bo4_s42_20261201_1430"
O4B_SEARCH = 65.33                                 # O4b seed 42's search score at K = 8 (each row's save chosen at K = 8)
O4B_ROWS = {"S2": 65.48, "S1S2": 66.94}            # O4b seed 42 at K = 64 at those saves: its reported rows
C_RUN = "a4bdmc_s42_20261201_2154_2"
C_SEARCH = 64.23                                   # (C): M at T6's recipe, without the views
SET_VIEWS_GAIN = O4B_SEARCH - T6_SEARCH            # what the views gave the set at K = 8: +1.90


def verdict_d(search: float, rows: dict) -> bool:
    """(D)'s rule: a real chance of surpassing the current model iff search >= O4b's + 1.0 and each row >= O4b's row."""
    return search >= O4B_SEARCH + 1.0 and all(rows[k] >= O4B_ROWS[k] for k in O4B_ROWS)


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


CELLS_ROOT = "/data/enric/data/reben/benv2_refmaps"
_CELLS = {}


def cells19():
    if "a" not in _CELLS:
        from eo.data.ben_design import load_cells
        _CELLS["a"] = load_cells(CELLS_ROOT)
    return _CELLS["a"]


def localisation(pred: np.ndarray, marginal: np.ndarray, true: np.ndarray) -> dict:
    """Beside: (N, 196) predicted cell classes against cells19's (N, 196): aligned, turned 180 degrees (the control), and
    the patch's top class everywhere; on all patches and on those whose true cells hold >= 2 classes."""
    n = len(pred)
    turned = pred.reshape(n, 14, 14)[:, ::-1, ::-1].reshape(n, -1)
    top = np.repeat(np.asarray(marginal).argmax(1)[:, None], pred.shape[1], 1)
    multi = np.array([len(np.unique(t)) >= 2 for t in true])
    out = {"n": int(n), "n_multi": int(multi.sum())}
    for nm, p in (("aligned", pred), ("turned_180", turned), ("top_class", top)):
        eq = np.asarray(p, np.int64) == np.asarray(true, np.int64)
        out[nm] = round(float(eq.mean()), 4)
        out[nm + "_multi"] = round(float(eq[multi].mean()), 4) if multi.any() else None
    return out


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
        npz = root / run / f"checkpoint-{st}" / "val" / f"{row}.npz"
        if m.get("design") in ("map", "mil") and npz.is_file():
            z = np.load(npz)
            b["localisation"] = localisation(z["greedy_cells" if m["design"] == "map" else "cell_class"], z["marginal"],
                                             cells19()[z["rows"]])
        beside[row] = b
    return {"rows": rows, "selected": sel, "search": float(np.mean(list(rows.values()))), "beside": beside}


def val_curve(run: str):
    st = RUNS / run / "trainer_state.json"
    if not st.is_file():
        return None
    return [(h["step"], round(h["eval_loss"], 4)) for h in json.loads(st.read_text())["log_history"] if "eval_loss" in h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, action="append", default=None,
                    help="a runner's state dir (repeatable: the pilots' state/, the confirmations' state_c/)")
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/design/pilot_read"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    states = a.state or [Path("/data/enric/rcp_a4bd/state")]
    base = read_run(T1, STEP6)
    if base is None or any(abs(round(base["rows"][r], 2) - T1_ROWS[r]) > 0.005 for r in T1_ROWS):
        sys.exit(f"T1 does not reproduce Step 6's read: {None if base is None else base['rows']}")
    res = {"rule": "docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-01 14:45 ((D): 2026-12-02)",
           "baseline": {"run": T1, **base}, "pilots": {}, "confirmations": {}, "views": {}}
    lines = ["# A4 output-design pilots: the read", "",
             f"Baseline T1 ({T1}): S2 {base['rows']['S2']:.2f}, S1+S2 {base['rows']['S1S2']:.2f}, search {base['search']:.2f}.", "",
             "| Pilot | Run | S2 (step) | S1+S2 (step) | Search | Δ | Band | Wrong input S2 / S1+S2 |", "|---|---|---|---|---|---|---|---|"]
    runs = {}
    for sd in states:
        q = (sd / "queue.txt").read_text().split("\n") if (sd / "queue.txt").is_file() else []
        for line in q:
            if not line.strip():
                continue
            name, run = line.split()
            run_f = sd / f"{name}.run"
            runs[name] = (run_f.read_text().strip() if run_f.is_file() else run, sd)
    d_lines = []
    for name, (run, sd) in runs.items():
        if name == "S0":
            continue
        if re.match(r"^a4bdmv_", run):                    # (D): M with the views, against O4b seed 42
            d_lines += read_d(run, (sd / f"{name}.failed").is_file(), res)
            continue
        d = re.match(r"^a4bd([qrm])(c)?_", run)
        if not d:
            continue
        x, conf = d.group(1), bool(d.group(2))
        failed = (sd / f"{name}.failed").is_file()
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
    lines += d_lines
    lines += ["", "Beside, deciding nothing:", ""]
    for kind in ("pilots", "confirmations", "views"):
        for nm, v in res[kind].items():
            if "beside" not in v:
                continue
            for row in ("S2", "S1S2"):
                bz = v["beside"][row]
                extra = {k: bz[k] for k in ("greedy_map_classes", "greedy_cells", "sample_freq_above_0.5",
                                             "marginal_above_1_share", "cells_vs_refmap", "localisation") if k in bz}
                lines.append(f"- {nm} {row}: curve {bz['curve']}; micro-mAP {bz['micro_map']:.3f}, macro-mAP {bz['macro_map']:.3f}; "
                             f"labels at 0.5 {bz['labels_at_0.5']:.2f} (true {bz['labels_true']:.2f}); slot {bz['slot_mass']:.3f}; {extra}")
                lines.append(f"  per class: {bz['per_class_f1']}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    (a.out / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def read_d(run: str, failed: bool, res: dict) -> list:
    """(D), M with the views (a4bdmv): read by verdict_d against O4b seed 42, after checking O4b's numbers against O7's
    stored read and (C)'s against its decodes. Beside: what the views gave M against what they gave the set, and the rows
    against O7's five seeds of O4b."""
    o7 = json.loads(O7_READ.read_text())
    p = o7["per_run"][O4B]
    if round(p["search_k8"], 2) != O4B_SEARCH or any(round(p[k]["k64"], 2) != v for k, v in O4B_ROWS.items()):
        sys.exit(f"O4b seed 42 does not reproduce from {O7_READ}: {p['search_k8']}, {p['S2']['k64']}, {p['S1S2']['k64']}")
    c = read_run(C_RUN)
    if c is None or round(c["search"], 2) != C_SEARCH:
        sys.exit(f"(C) does not reproduce from its decodes: {None if c is None else c['search']}")
    r = None if failed else read_run(run)
    lines = ["", f"(D), M with the views, against O4b seed 42 ({O4B}: search {O4B_SEARCH:.2f} at K = 8; rows at K = 64 "
             f"S2 {O4B_ROWS['S2']:.2f}, S1+S2 {O4B_ROWS['S1S2']:.2f}); a real chance iff search >= {O4B_SEARCH + 1:.2f} "
             f"and each row >= O4b's.", "",
             "| Run | S2 (step) | S1+S2 (step) | Search | vs O4b's search | Views' gain on M (set: +1.90) | Verdict | "
             "Wrong input S2 / S1+S2 |", "|---|---|---|---|---|---|---|---|"]
    if r is None:
        res["views"]["M + views"] = {"run": run, "excluded": "failed" if failed else "no scores"}
        return lines + [f"| {run} | — | — | — | — | — | excluded ({'failed' if failed else 'no scores'}) | |"]
    wr = {k: r["beside"][k]["wrong_input"] for k in ("S2", "S1S2")}
    ctrl_ok = all(v is not None and v <= WRONG_MAX for v in wr.values())
    verdict = ("real chance" if verdict_d(r["search"], r["rows"]) else "no real chance") if ctrl_ok else "not read (control)"
    seeds = {k: {m: o7["rows"][k][m] for m in ("k64_mean", "k64_sd", "k64_min", "k64_max")} for k in ("S2", "S1S2")}
    res["views"]["M + views"] = {"run": run, **r, "delta_vs_o4b_search": r["search"] - O4B_SEARCH,
                                 "rows_vs_o4b": {k: r["rows"][k] - O4B_ROWS[k] for k in O4B_ROWS},
                                 "views_gain_on_m": r["search"] - c["search"], "views_gain_on_set": SET_VIEWS_GAIN,
                                 "rows_vs_o7_seeds": {k: {"mean": seeds[k]["k64_mean"],
                                                          "delta_vs_mean": r["rows"][k] - seeds[k]["k64_mean"],
                                                          "z_vs_seed_sd": (r["rows"][k] - seeds[k]["k64_mean"]) / seeds[k]["k64_sd"],
                                                          "range": [seeds[k]["k64_min"], seeds[k]["k64_max"]]} for k in seeds},
                                 "verdict": verdict, "wrong_input_ok": ctrl_ok, "val_loss": val_curve(run)}
    lines.append(f"| {run} | {r['rows']['S2']:.2f} ({r['selected']['S2']}) | {r['rows']['S1S2']:.2f} ({r['selected']['S1S2']}) | "
                 f"{r['search']:.2f} | {r['search'] - O4B_SEARCH:+.2f} | {r['search'] - c['search']:+.2f} | {verdict} | "
                 f"{wr['S2']} / {wr['S1S2']} |")
    lines += ["", "Beside: against O7's five seeds of O4b at K = 64 (mean, sd, range): "
              + "; ".join(f"{k} {r['rows'][k]:.2f} vs {seeds[k]['k64_mean']:.2f} (sd {seeds[k]['k64_sd']:.2f}, "
                          f"{seeds[k]['k64_min']:.2f}–{seeds[k]['k64_max']:.2f})" for k in seeds)]
    return lines


def selftest():
    dcases = [(66.33, {"S2": 65.48, "S1S2": 66.94}, True), (66.32, {"S2": 66.0, "S1S2": 67.0}, False),
              (67.0, {"S2": 65.47, "S1S2": 68.53}, False), (66.5, {"S2": 65.6, "S1S2": 66.93}, False)]
    dok = all(verdict_d(s, rw) == want for s, rw, want in dcases)
    print(f"verdict_d on {len(dcases)} cases: {'ok' if dok else 'WRONG'}")
    cases = [(2.0, {"S2": 1.0, "S1S2": 3.0}, "P"), (2.0, {"S2": -0.5, "S1S2": 4.5}, "L"), (1.49, {"S2": 1.0, "S1S2": 2.0}, "L"),
             (-1.5, {"S2": -1.0, "S1S2": -2.0}, "W"), (-1.0, {"S2": -1.0, "S1S2": -1.0}, "L"), (1.5, {"S2": 0.0, "S1S2": 3.0}, "L"),
             (-2.0, {"S2": 0.5, "S1S2": -4.5}, "W")]
    ok = dok
    for dl, rd, want in cases:
        got = band(dl, rd)
        ok &= got == want
        print(f"band({dl}, {rd}) = {got} (want {want})")
    assert best({313: 50.0, 626: 52.0, 939: 52.0}) == (939, 52.0)
    # localisation: a two-class patch split top/bottom, predicted exactly: aligned 1, turned 0; a one-class patch: both 1
    t = np.zeros((2, 196), np.int8)
    t[0, 98:] = 3
    mg = np.zeros((2, 19))
    mg[:, 0] = 1
    lo = localisation(t.copy(), mg, t)
    want = {"aligned": 1.0, "turned_180": 0.5, "aligned_multi": 1.0, "turned_180_multi": 0.0, "top_class": 0.75,
            "top_class_multi": 0.5, "n_multi": 1}
    lok = all(lo[k] == v for k, v in want.items())
    ok &= lok
    print(f"localisation {lo} ({'ok' if lok else 'WRONG'})")
    print("selftest", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
