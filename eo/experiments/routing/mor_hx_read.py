#!/usr/bin/env python
"""mor-warmup's read of the honest-exits arm HX (CPU, .venv), by the rule of docs/plans/paper_c_mor_analyses.md §6.1.4
(written 2026-12-20 14:01, revised 14:03, before any HX code, run or number; the seed-42 screen cleared 16:09), applied
as written. Built on mor_warmup_read.py (§6.1.1's count rule, C2, E1, map3, the comparators' seed gaps).

    python eo/experiments/routing/mor_hx_read.py selftest
    python eo/experiments/routing/mor_hx_read.py read --runs '{"HX990_42": DIR}' --joblogs DIR [DIR ...] \
        [--e1 E1_ROOT] [--units DIR ...] [--d42 DIR] --out DIR

Per run (6.1.4.4-6.1.4.6):
  counts      §6.1.1's rule (warm records, the in-pod check hxcheck-<run>.json, the sentinel mxhx-<run>.sentinel.log never
              stopped it, train_done and SHA256SUMS, finite logs after the switch, depth_shares S+1..3300 with
              row_trigger), every dense.check <= 0.05, the honest share of the body 0.10 +- 0.02 in every 330-update
              window to 2970 and 0 (no position, active false) from 2971; the abort rule's reading (router-dense 1.3)
  table       per update, the nine primary slots' mean depth over ROUTER-ROUTED positions (counts - honest.counts)
  D2          the share of router-routed body positions at depth 2, late (1980-3300) and anneal (2971-3300) windows
  U1          the share of router-routed body positions at their class's majority depth, anneal window (router-dense's)
  coverage    honest positions per (primary slot, depth) per 330-update window from S+1 to 2970; every cell >= 1,000,
              else the run reads "not a test"
  outcome     anneal window: uniform if D2 >= 0.90; mixed if D2 <= 0.50 and at least two slots' mean depth >= 0.7 from 2;
              partial otherwise. Equality at the reported 2 decimals does not pass "uniform" or "mixed".
  screen      HX-s42 only: HX-s43 may run (with Enric's go) iff HX-s42 counts, has coverage and reads uniform or partial;
              mixed closes the arm at one seed ("lock-in survives honest exits (one seed)")
  two seeds   (when both are given) the mechanism verdict "a dense router warm-started from R, with honest exits, chooses
              uniform depth" iff both read uniform; C1 between the seeds; gain, level or behind against A, R, V5, V8
              on E1 and map3 by each comparator's seed gap on both seeds; the label "learned not to route" iff the arm
              carries §6.0's claim and both read uniform. With one seed these are not read: the per-seed differences
              are reported beside, descriptive only.
Descriptive, never a gate: C2 per run; HX - U2; the switch's cost at the first eval after the switch (1155) against R's
logged eval; the first 50 updates; the table in 330-update windows; staleness per slot (on explored positions, the mean
exit CE at the non-routed depths minus at the routed depth, from dense.by_class) against D42 over the same windows; M2
per-row map CE against A and R; the price trace.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import mor_warmup_read as WR  # noqa: E402
import paper_b_criteria as PB  # noqa: E402
from eo.routing import mx_classes as MX  # noqa: E402

SLOTS = list(MX.SLOTS)
S_SWITCH = 990
UNTIF = 2970
COVER_MIN = 1000
SHARE, SHARE_TOL = 0.10, 0.02
CHECK_MAX = 0.05
D42 = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-dense/pull/mxdense_rd_s42_20261215_2215")


# ------------------------------------------------------------------------------------------------ loading
def load(run_dir: Path) -> dict:
    """The run's depth-shares lines (each step's last), reshaped (T, streams, classes, Nr): counts, honest counts, and
    the per-line ct, dense, honest and row_trigger."""
    p = Path(run_dir) / "depth_shares.jsonl"
    hdr, rows = None, {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "header" in r:
            hdr = r["header"]
        elif "step" in r:
            rows[int(r["step"])] = r
    if hdr is None or "honest" not in hdr:
        raise SystemExit(f"{p}: no header with the honest exits' rule")
    S_, C_ = list(hdr["streams"]), list(hdr["stream_classes"])
    steps = np.array(sorted(rows))
    D = len(rows[int(steps[0])]["counts"][0])
    cnt = np.array([rows[int(s)]["counts"] for s in steps], dtype=np.float64).reshape(len(steps), len(S_), len(C_), D)
    hon = np.array([rows[int(s)]["honest"]["counts"] if "honest" in rows[int(s)] else np.zeros((len(S_) * len(C_), D))
                    for s in steps], dtype=np.float64).reshape(cnt.shape)
    return {"hdr": hdr, "streams": S_, "classes": C_, "steps": steps, "counts": cnt, "honest": hon, "rows": rows, "D": D}


def body_mask(L: dict) -> np.ndarray:
    from eo.train import compute_target as CT
    names = [f"{s}/{c}" for s in L["streams"] for c in L["classes"]]
    return np.asarray(CT.body_classes(names), dtype=bool).reshape(len(L["streams"]), len(L["classes"]))


def table(L: dict, which: str = "router") -> dict:
    """mor_warmup_read.table's measure on router-routed (counts - honest), honest or all counts."""
    c = {"router": L["counts"] - L["honest"], "honest": L["honest"], "all": L["counts"]}[which]
    sc, _ = PB.mx_slot_counts(L["streams"], L["classes"], c)
    d = np.arange(1, sc.shape[2] + 1)
    n = sc.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        md = (sc * d).sum(2) / n
    body = c.sum(axis=(1, 2))
    trig = [L["rows"][int(s)].get("row_trigger") for s in L["steps"]]
    return {"steps": L["steps"], "md": md, "n": n, "body": body, "trig": trig, "sc": sc}


def sel(L, a, b):
    return (L["steps"] >= a) & (L["steps"] <= b)


# ------------------------------------------------------------------------------------------------ measures
def d2_share(L: dict, a: int, b: int) -> float:
    bm = body_mask(L)
    r = (L["counts"] - L["honest"])[sel(L, a, b)][:, bm]           # (T, n_body_classes, D)
    tot = r.sum()
    return float(r[..., 1].sum() / tot) if tot > 0 else float("nan")


def u1(L: dict, a: int, b: int) -> float:
    bm = body_mask(L)
    r = (L["counts"] - L["honest"])[sel(L, a, b)].sum(0)[bm]        # pooled, (n_body_classes, D)
    return float(r.max(1).sum() / r.sum()) if r.sum() > 0 else float("nan")


def coverage(L: dict, s: int = S_SWITCH) -> dict:
    """honest positions per (slot, depth) per 330-update window from s+1 to 2970."""
    t = table(L, "honest")
    out, a, worst = {}, s + 1, None
    while a <= UNTIF:
        b = min(a + 329, UNTIF)
        m = sel(L, a, b)
        cells = t["sc"][m].sum(0)                                   # (9, D)
        out[f"{a}-{b}"] = {SLOTS[k]: [int(x) for x in cells[k]] for k in range(len(SLOTS))}
        lo = float(cells.min())
        if worst is None or lo < worst[0]:
            k, d = np.unravel_index(int(cells.argmin()), cells.shape)
            worst = (lo, f"{a}-{b}", SLOTS[k], int(d) + 1)
        a = b + 1
    return {"windows": out, "min": worst[0] if worst else None, "min_at": worst[1:] if worst else None,
            "holds": bool(worst is not None and worst[0] >= COVER_MIN)}


def honest_share(L: dict, s: int = S_SWITCH) -> dict:
    """the honest share of the body per 330-update window to 2970, and the anneal's honest positions and active flags."""
    bm = body_mask(L)
    out, a, ok = {}, s + 1, True
    while a <= UNTIF:
        b = min(a + 329, UNTIF)
        m = sel(L, a, b)
        sh = float(L["honest"][m][:, bm].sum() / L["counts"][m][:, bm].sum())
        out[f"{a}-{b}"] = round(sh, 4)
        ok &= abs(sh - SHARE) <= SHARE_TOL
        a = b + 1
    act = [L["rows"][int(x)]["honest"]["active"] for x in L["steps"] if "honest" in L["rows"][int(x)]]
    m = sel(L, UNTIF + 1, 3300)
    ann_n = int(L["honest"][m].sum())
    ann_act = [L["rows"][int(x)].get("honest", {}).get("active") for x in L["steps"][m]]
    pre_act = [L["rows"][int(x)].get("honest", {}).get("active") for x in L["steps"][sel(L, s + 1, UNTIF)]]
    ok &= ann_n == 0 and all(x is False for x in ann_act) and all(x is True for x in pre_act) and len(act) == len(L["steps"])
    return {"windows": out, "anneal_positions": ann_n, "anneal_all_inactive": all(x is False for x in ann_act),
            "drawing_all_active": all(x is True for x in pre_act), "holds": bool(ok)}


def honest_none(L: dict) -> dict:
    """HX0 (6.1.4.6, rate 0): every line's honest block draws nothing (n 0, active false), from the switch to 3300."""
    rows = [L["rows"][int(x)].get("honest") for x in L["steps"]]
    ok = bool(rows) and all(h is not None and int(h.get("n", -1)) == 0 and h.get("active") is False for h in rows)
    return {"lines": len(rows), "positions": int(L["honest"].sum()), "holds": bool(ok and int(L["honest"].sum()) == 0)}


def dense_check(L: dict) -> dict:
    ch = [float(L["rows"][int(x)]["dense"]["check"]) for x in L["steps"] if "dense" in L["rows"][int(x)]]
    return {"max": max(ch) if ch else None, "lines": len(ch),
            "holds": bool(ch and len(ch) == len(L["steps"]) and max(ch) <= CHECK_MAX)}


def abort_reading(run_dir: Path, L: dict, s: int = S_SWITCH) -> dict:
    p = Path(run_dir) / "abort_rule.json"
    if p.exists():
        return {"source": "abort_rule.json (the sentinel's)", **json.loads(p.read_text())}
    w = [L["rows"].get(u, {}).get("ct", {}).get("hard_mean") for u in range(s + 201, s + 401)]
    if any(v is None for v in w):
        return {"source": "recomputed", "error": "missing ct lines"}
    g = [v - 2.0 for v in w]
    sg = [x > 0 for x in g if x != 0]
    flips = sum(a != b for a, b in zip(sg, sg[1:]))
    far = sum(abs(x) > 0.15 for x in g) / len(g)
    mean = float(np.mean(w))
    return {"source": "recomputed", "time_mean": round(mean, 4), "share_far": round(far, 4), "sign_changes": flips,
            "fires": bool(abs(mean - 2.0) > 0.2 or (far > 0.5 and flips >= 10))}


def outcome(d2: float, slot_md: dict, covered: bool) -> dict:
    """6.1.4.6: uniform / mixed / partial on the anneal window; "not a test" without coverage. Equality at the reported 2
    decimals does not pass uniform or mixed."""
    far = [m for m in SLOTS if slot_md.get(m) is not None and round(abs(slot_md[m] - 2.0), 2) > 0.70 + 1e-12]
    far_ge = [m for m in SLOTS if slot_md.get(m) is not None and abs(slot_md[m] - 2.0) >= 0.7]
    if not covered:
        return {"outcome": "not a test", "D2": d2, "slots_far": far_ge}
    r = round(d2, 2)
    if r > 0.90 + 1e-12:
        o = "uniform"
    elif r < 0.50 - 1e-12 and len(far) >= 2:
        o = "mixed"
    else:
        o = "partial"
    return {"outcome": o, "D2": d2, "D2_2dp": r, "slots_far_0.7": far_ge, "slots_far_0.7_2dp_strict": far}


def staleness(L: dict, a: int, b: int) -> dict:
    """per primary slot, on explored positions: mean exit CE at the two non-routed depths minus at the routed depth."""
    acc = {}
    S_, C_ = L["streams"], L["classes"]
    for x in L["steps"][sel(L, a, b)]:
        bc = (L["rows"][int(x)].get("dense") or {}).get("by_class", {})
        for k, v in bc.items():
            si, ci = divmod(int(k), len(C_))
            slot = MX.primary_slot(S_[si], C_[ci])
            if slot is None:
                continue
            v = np.asarray(v, dtype=np.float64)
            D = (len(v) - 2) // 2
            n, ces, ce_r = v[0], v[1:1 + D].sum(), v[1 + 2 * D]
            t = acc.setdefault(slot, np.zeros(3))
            t += [n, (ces - ce_r) / (D - 1), ce_r]
    return {m: round(float((acc[m][1] - acc[m][2]) / acc[m][0]), 5) if m in acc and acc[m][0] > 0 else None for m in SLOTS}


def load_d42(path: Path):
    """D42's lines through router_dense_read's loader shape: rows by step (for staleness over the same windows)."""
    p = Path(path) / "depth_shares.jsonl"
    if not p.exists():
        return None
    hdr, rows = None, {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if "header" in r:
            hdr = r["header"]
        elif "step" in r:
            rows[int(r["step"])] = r
    return {"streams": list(hdr["streams"]), "classes": list(hdr["stream_classes"]), "steps": np.array(sorted(rows)),
            "rows": rows}


def price_trace(L: dict, s: int = S_SWITCH) -> dict:
    out, a = {}, s + 1
    while a <= 3300:
        b = min(a + 329, 3300)
        m = [L["rows"][int(x)]["ct"] for x in L["steps"][sel(L, a, b)] if "ct" in L["rows"][int(x)]]
        out[f"{a}-{b}"] = {"price": round(float(np.mean([c["price"] for c in m])), 5),
                           "hard_mean": round(float(np.mean([c["hard_mean"] for c in m])), 4)} if m else None
        a = b + 1
    return out


# ------------------------------------------------------------------------------------------------ counting
def counts_ok(tag: str, run_dir: Path, joblogs, seed: int, L: dict, t: dict) -> dict:
    """§6.1.1's count rule through mor_warmup_read.counts_ok with HX's job-log names, plus 6.1.4.4's lines."""
    rd = Path(run_dir)
    run = rd.name
    shim = []
    for j in joblogs:
        j = Path(j)
        if (j / f"hxcheck-{run}.json").exists() or (j / f"mxhx-{run}.sentinel.log").exists():
            shim.append(j)
    keep = (WR.SRC_RUN,)
    tmp = Path("/tmp") / f"mor_hx_read_{run}"
    tmp.mkdir(exist_ok=True)
    for j in shim:                                       # WR reads wucheck-/mxwu- names: link HX's under them
        for a, b in ((f"hxcheck-{run}.json", f"wucheck-{run}.json"), (f"mxhx-{run}.sentinel.log", f"mxwu-{run}.sentinel.log")):
            if (j / a).exists():
                q = tmp / b
                if q.exists() or q.is_symlink():
                    q.unlink()
                q.symlink_to(j / a)
    base = WR.counts_ok(tag, rd, [tmp], S_SWITCH, seed, t)
    del keep
    ck = dict(base["checks"])
    dc = dense_check(L)
    hs = honest_none(L) if tag.startswith("HX0") else honest_share(L)
    ck["dense_check_le_0.05"] = dc["holds"]
    ck["honest_none" if tag.startswith("HX0") else "honest_share"] = hs["holds"]
    return {"checks": ck, "counts": all(ck.values()), "dense_check": dc, "honest_share": hs}


# ------------------------------------------------------------------------------------------------ read
def read_run(tag, run_dir, a, comps) -> dict:
    seed = int(tag.split("_")[1])
    L = load(run_dir)
    t = table(L, "router")
    w = WR.windows(S_SWITCH)
    res = {"run": str(run_dir), "seed": seed}
    res["count"] = counts_ok(tag, run_dir, a.joblogs, seed, L, t)
    res["abort_rule"] = abort_reading(run_dir, L)
    cov = coverage(L) if not tag.startswith("HX0") else {"holds": True, "not_applicable": "HX0: rate 0, no honest position"}
    res["coverage"] = cov
    res["table"] = {k: WR.win_table(t, *w[k]) for k in ("plateau", "late", "anneal")}
    res["D2"] = {"late": d2_share(L, *w["late"]), "anneal": d2_share(L, *w["anneal"])}
    res["U1_anneal"] = u1(L, *w["anneal"])
    res["outcome"] = outcome(res["D2"]["anneal"], res["table"]["anneal"], cov["holds"])
    res["C2"] = WR.c2_run(t, S_SWITCH)
    # descriptive
    res["first_50"] = WR.first_updates(t, S_SWITCH)
    res["trajectory"] = WR.trajectory(t, S_SWITCH)
    res["price"] = price_trace(L)
    res["staleness"] = {}
    d42 = load_d42(a.d42) if a.d42 else None
    for nm, (x, y) in (("late", w["late"]), ("anneal", w["anneal"]), ("first_after_switch", (S_SWITCH + 1, 1320))):
        res["staleness"][nm] = {"HX": staleness(L, x, y), "D42": staleness(d42, x, y) if d42 else None}
    lg = WR.logged(run_dir, 3300)
    res["logged_3300"] = lg
    res["map3"] = WR.map3(lg) if lg else None
    c1155, r1155 = WR.logged(run_dir, 1155), WR.logged(WR.COMP_RUNS[f"R{seed}"], 1155)
    res["switch_cost_1155"] = ({k: round(c1155[k] - r1155[k], 5) for k in c1155 if k in r1155}
                               if c1155 and r1155 else None)
    if a.e1:
        p = Path(a.e1) / f"e1_{tag}"
        if p.exists():
            x = WR.e1_load(p)
            res["E1"] = x["e1"]
            res["E1_precision"] = x["precision"]
            res["E1_vs"] = {}
            for X in (f"A{seed}", f"R{seed}", "V5", f"V8{seed}", f"U2{seed}"):
                if X in comps.get("e1_arrays", {}):
                    res["E1_vs"][X] = WR.e1_paired(x, comps["e1_arrays"][X])
    return res


def comparators() -> dict:
    out = {"e1_arrays": {}, "meas": {}}
    for X, p in WR.E1_STORE.items():
        try:
            out["e1_arrays"][X] = WR.e1_load(p)
        except Exception:                                  # noqa: BLE001 - a missing comparator is reported, not read
            continue
    for X, p in WR.COMP_RUNS.items():
        lg = WR.logged(p, 3300)
        if lg is None:
            continue
        out["meas"][X] = {"map3": WR.map3(lg)}
        if X in out["e1_arrays"]:
            out["meas"][X]["E1"] = out["e1_arrays"][X]["e1"]
    return out


def hx0_attribution(hx: dict | None, h0: dict | None, seed: int) -> dict | None:
    """6.1.4.6's attribution for one seed: HX0 against the same seed's HX."""
    if hx is None or h0 is None:
        return None
    o, o0 = hx["outcome"]["outcome"], h0["outcome"]["outcome"]
    if not h0["count"]["counts"]:
        a = f"HX0-s{seed} does not count: back to mor-orch"
    elif o == "uniform":
        a = {"uniform": "the warm start alone does it (honest exits at the switch are enough)",
             "mixed": "the ongoing honest positions do it"}.get(o0, "not attributed")
    else:
        a = f"HX-s{seed} reads {o}: HX0-s{seed} reported beside it, descriptive only"
    return {"HX": o, "HX0": o0, "counts": h0["count"]["counts"], "attribution": a}


def hx0_two_seeds(a42: dict, a43: dict) -> str:
    """6.1.4.11's table (written 22 Dec 17:11, before HX0-s43's code, run or number)."""
    if not (a42["counts"] and a43["counts"]):
        return "not read: a run does not count (back to mor-orch)"
    if not (a42["HX"] == a43["HX"] == a42["HX0"] == "uniform"):
        return "not read by 6.1.4.11: it assumes HX uniform on both seeds and HX0-s42 uniform"
    return {"uniform": "holds on two seeds: the warm start alone does it (honest exits at the switch are enough)",
            "mixed": ("the seeds disagree: on seed 43 the ongoing honest positions are needed; the attribution is withdrawn "
                      "as a general statement and reported per seed; only the combination is claimed"),
            }.get(a43["HX0"], "not attributed on seed 43, so not shown on two seeds; only the combination is claimed")


def read(a) -> int:
    runs = {k: Path(v) for k, v in json.loads(a.runs).items()}
    comps = comparators()
    res = {"rule": "docs/plans/paper_c_mor_analyses.md §6.1.4 (2026-12-20 14:01/14:03; cleared 16:09 for the seed-42 screen)",
           "read_at": time.strftime("%F %T %Z"), "runs": {}}
    for tag, rd in runs.items():
        res["runs"][tag] = read_run(tag, rd, a, comps)
    r42 = res["runs"].get("HX990_42")
    if r42 is not None:
        ok = r42["count"]["counts"] and r42["coverage"]["holds"]
        o = r42["outcome"]["outcome"]
        res["screen"] = {"counts": r42["count"]["counts"], "coverage": r42["coverage"]["holds"], "outcome": o,
                         "HX_s43_may_run": bool(ok and o in ("uniform", "partial")),
                         "closes": ("lock-in survives honest exits (one seed)" if ok and o == "mixed" else None),
                         "back_to_mor_orch": (None if ok else "the run does not count or has no coverage")}
    # HX0 (6.1.4.6, fixed 20 Dec 14:03; per seed, 6.1.4.11): when that seed's HX reads uniform, HX0 uniform: the warm
    # start alone does it; HX0 mixed: the ongoing honest positions do it; HX0 partial: not attributed. Then the two seeds.
    att = {k: hx0_attribution(res["runs"].get(f"HX990_{k}"), res["runs"].get(f"HX0990_{k}"), k) for k in (42, 43)}
    att = {k: v for k, v in att.items() if v is not None}
    if att:
        res["HX0"] = {str(k): v for k, v in att.items()}
    if len(att) == 2:
        res["HX0"]["two_seeds"] = hx0_two_seeds(att[42], att[43])
    # single-seed differences beside (descriptive); the two-seed verdicts only when both seeds are read
    meas = comps["meas"]
    gp = None
    try:
        gp = WR.gaps(meas)
    except KeyError:
        pass
    for tag, r in res["runs"].items():
        k = r["seed"]
        d = {}
        for X, key in (("A", f"A{k}"), ("R", f"R{k}"), ("V5", "V5"), ("V8", f"V8{k}"), ("U2", f"U2{k}")):
            if key in meas:
                d[X] = {m: (None if r.get(m if m != "map3" else "map3") is None or m not in meas[key]
                            else round(r[m] - meas[key][m], 5)) for m in ("E1", "map3")}
                if gp and X in ("A", "R", "V5", "V8"):
                    d[X]["gap"] = {m: round(gp[m][X], 5) for m in ("E1", "map3")}
                if gp and X == "V5":
                    # V5 has one seed: its gap is §6.1.1's max of A's, R's and V8's, per measure; name whose it is
                    d[X]["gap_rule"] = "V5 has one seed: max(gap_A, gap_R, gap_V8) per measure (plan 6.1.1)"
                    d[X]["gap_from"] = {m: max(("A", "R", "V8"), key=lambda Y: gp[m][Y]) for m in ("E1", "map3")}
        r["vs_comparators_one_seed_descriptive"] = d
    # M2 (descriptive, plan 6.1.4.5): the routed per-row map CE at 3300 against A and R (each seed's own; R43 has no stored
    # unit, as for the warm-up's read); bootstrap 95% CI over rows; the A42 cross-card check from the units' dirs
    m2 = {}
    for tag, r in res["runs"].items():
        k = r["seed"]
        u = WR.m2_units(a.units, tag)
        if u is None:
            continue
        for X in (f"A{k}", f"R{k}"):
            v = WR.m2_units(a.units, X)
            if v is None:
                m2[f"{tag} - {X}"] = "no stored unit"
                continue
            for st in WR.MAPS:
                assert np.array_equal(u[st][1], v[st][1]), f"M2 {tag} vs {X} {st}: not the same rows"
                m2[f"{tag} - {X} {st}"] = WR.boot(u[st][0] - v[st][0])
    cc = {}
    for d in (a.units or []):
        q = Path(d) / "A42_3300_check.json"
        if q.exists():
            j = json.loads(q.read_text())
            cc[str(d)] = {"card": j.get("card"), "pass": str(j.get("cross_card_pass")) == "True",
                          "check": j.get("cross_card_check")}
    res["M2"] = {"pairs": m2, "cross_card_check_A42": cc}
    if {"HX990_42", "HX990_43"} <= set(res["runs"]):
        a42, a43 = res["runs"]["HX990_42"], res["runs"]["HX990_43"]
        uni = a42["outcome"]["outcome"] == "uniform" and a43["outcome"]["outcome"] == "uniform"
        res["two_seeds"] = {
            "mechanism": ("a dense router warm-started from R, with honest exits, chooses uniform depth" if uni
                          else "not shown; reported part by part"),
            "C1": {w: WR.c1_pair(a42["table"][w], a43["table"][w]) for w in ("plateau", "late")},
        }
        if uni:
            # mor-orch, 21 Dec: state C1's degeneracy under a uniform outcome plainly; a remark that changes no verdict
            c1 = res["two_seeds"]["C1"]
            per = {m: {w: (None if "delta" not in c1[w] else round(abs(c1[w]["delta"][m]), 5)) for w in ("plateau", "late")}
                   for m in WR.SLOTS}
            for m in per:
                xs = [x for x in per[m].values() if x is not None]
                per[m]["max"] = max(xs) if xs else None
            res["two_seeds"]["C1_remark"] = {
                "text": ("Both seeds read uniform: every slot sits at depth 2.000, so Spearman's rho ranks differences "
                         "of thousandths between the seeds and is undefined in substance. C1's other half, every "
                         "|delta| <= 0.3, holds by a wide margin (each slot's max |delta| below). C1 fails as written, "
                         "so §6.0's claim is not carried and the label 'learned not to route' is not given; the "
                         "mechanism verdict is defined by D2 on both seeds, not by C1, and stands. This edge was "
                         "missed in the design: plan §6.1.3 ('passes C1 almost by construction') and mor-orch's "
                         "review of §6.1.4. C1 is not amended; treating identical uniform tables as passing C1 would "
                         "be post hoc and is Enric's decision."),
                "max_abs_delta_per_slot": per,
                "band": WR.C1_BAND, "band_holds": all(per[m]["max"] is not None and per[m]["max"] <= WR.C1_BAND
                                                       for m in per),
                "changes_no_verdict": True}
        if gp is not None and all(r.get("E1") is not None and r.get("map3") is not None for r in (a42, a43)):
            hx = {42: {"E1": a42["E1"], "map3": a42["map3"]}, 43: {"E1": a43["E1"], "map3": a43["map3"]}}
            cmp = {X: {m: WR.compare(hx, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8")}
            c2 = {42: a42["C2"], 43: a43["C2"]}
            v = WR.verdict_s(res["two_seeds"]["C1"], c2, cmp)
            res["two_seeds"].update({"compare": cmp, "verdict": v,
                                     "label": "learned not to route" if (v["carries_claim"] and uni) else None})
            # as written (§6.1.1's C1), kept; beside it, the amended reading (added 21 Dec after the two-seed read, post
            # hoc, Enric's decision put to him by mor-orch): when both seeds read uniform, C1 is read on its |delta| half
            # alone (every slot's |delta| <= 0.3 in the plateau and late windows); rho and p are reported, not gating.
            # Everywhere else C1 stays as §6.1.1 wrote it. The rest is §6.0's/§6.1.1's letter (WR.verdict_s).
            c1w = res["two_seeds"]["C1"]
            ts = res["two_seeds"]
            ts["c1_as_written"] = v["C1_verdict"]
            ts["works_as_written"] = v["works"]
            ts["carries_claim_as_written"] = v["carries_claim"]
            ts["label_as_written"] = ts["label"]
            if uni:
                c1a = all("max_abs" in c1w[w] and c1w[w]["max_abs"] <= WR.C1_BAND + 1e-12 for w in ("plateau", "late"))
                amended = {w: {**c1w[w], "passes": bool("max_abs" in c1w[w] and c1w[w]["max_abs"] <= WR.C1_BAND + 1e-12)}
                           for w in ("plateau", "late")}
                va = WR.verdict_s(amended, c2, cmp)
                ts["c1_amended"] = "pass on two seeds (|delta| half alone)" if c1a else "fail"
                ts["works_amended"] = va["works"]
                ts["carries_claim_amended"] = va["carries_claim"]
                ts["label_amended"] = ("learned not to route (C1 amended post hoc for uniform tables)"
                                       if va["carries_claim"] else None)
                ts["verdict_amended"] = va
                ts["amendment"] = ("added 21 Dec after the two-seed read: post hoc, Enric's decision, put to him by "
                                   "mor-orch. C1 under a uniform outcome is read on its |delta| half alone; rho and p "
                                   "beside, not gating. Everywhere else C1 stays as §6.1.1 wrote it.")
            else:
                ts["c1_amended"] = "not applicable: the amendment covers only both seeds uniform"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "read.md").write_text(report(res))
    print(report(res))
    return 0


def report(res: dict) -> str:
    L = [f"# HX read ({res['read_at']})", f"Rule: {res['rule']}", ""]
    for tag, r in res["runs"].items():
        c = r["count"]
        L.append(f"## {tag}: counts {c['counts']} ({', '.join(k for k, v in c['checks'].items() if not v) or 'every check'}"
                 f"{' fails' if not c['counts'] else ' holds'})")
        L.append(f"- abort rule: {json.dumps(r['abort_rule'])}")
        hs = c["honest_share"]
        if "windows" in hs:
            L.append(f"- honest share per window: {hs['windows']}; anneal positions "
                     f"{hs['anneal_positions']}; dense.check max {c['dense_check']['max']}")
            L.append(f"- coverage: min {r['coverage']['min']} at {r['coverage']['min_at']} (bar {COVER_MIN}): "
                     f"{'holds' if r['coverage']['holds'] else 'FAILS'}")
        else:
            L.append(f"- honest positions: {hs['positions']} over {hs['lines']} lines (rate 0: none drawn: "
                     f"{'holds' if hs['holds'] else 'FAILS'}); dense.check max {c['dense_check']['max']}; coverage n/a")
        o = r["outcome"]
        L.append(f"- **outcome (anneal): {o['outcome']}**; D2 anneal {r['D2']['anneal']:.4f}, late {r['D2']['late']:.4f}; "
                 f"slots >= 0.7 from 2: {o.get('slots_far_0.7')}; U1 anneal {r['U1_anneal']:.4f}")
        L.append("- table (router-routed), anneal: " + ", ".join(f"{m} {v:.3f}" for m, v in r["table"]["anneal"].items()
                                                                 if v is not None))
        L.append("- table, late: " + ", ".join(f"{m} {v:.3f}" for m, v in r["table"]["late"].items() if v is not None))
        L.append(f"- C2 (descriptive here): {r['C2']['verdict']}")
        L.append(f"- E1 {r.get('E1')}, map3 {r.get('map3')}; switch cost at 1155 vs R: {r.get('switch_cost_1155')}")
        L.append(f"- one-seed differences (descriptive): {json.dumps(r.get('vs_comparators_one_seed_descriptive'))}")
        L.append(f"- staleness (late): HX {r['staleness']['late']['HX']}; D42 {r['staleness']['late']['D42']}")
        L.append("")
    if "screen" in res:
        s = res["screen"]
        L.append(f"## The screen: HX-s43 may run (with Enric's go): {s['HX_s43_may_run']}; closes: {s['closes']}; "
                 f"back to mor-orch: {s['back_to_mor_orch']}")
    if "HX0" in res:
        for k in ("42", "43"):
            if k in res["HX0"]:
                h = res["HX0"][k]
                L.append(f"## HX0-s{k} (6.1.4.6): HX-s{k} {h['HX']}, HX0-s{k} {h['HX0']}: **{h['attribution']}**")
        if "two_seeds" in res["HX0"]:
            L.append(f"## HX0, two seeds (6.1.4.11): **{res['HX0']['two_seeds']}**")
    if res.get("M2", {}).get("pairs"):
        L.append("## M2 (descriptive): routed per-row map CE at 3300, HX - X, mean [95% CI over rows]")
        for kk, v in res["M2"]["pairs"].items():
            L.append(f"- {kk}: " + (v if isinstance(v, str) else f"{v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]"))
        for d, c in res["M2"]["cross_card_check_A42"].items():
            L.append(f"- A42 cross-card check ({c['card']}): pass {c['pass']}; {c['check']}")
    if "two_seeds" in res:
        ts = res["two_seeds"]
        L.append("## Two seeds")
        L.append(f"- **mechanism verdict:** {ts['mechanism']}")
        for w, c in ts["C1"].items():
            L.append(f"- C1 {w}: passes {c.get('passes')}; rho {c.get('rho')}, p_exact {c.get('p_exact')}, "
                     f"max |delta| {c.get('max_abs')} ({c.get('argmax')}), mean |delta| {c.get('mean_abs')}")
        if "C1_remark" in ts:
            rk = ts["C1_remark"]
            L.append(f"- *Remark (changes no verdict):* {rk['text']}")
            L.append("  - max |delta| per slot between the seeds (plateau, late; max): " + "; ".join(
                f"{m} {v['plateau']}, {v['late']}; {v['max']}" for m, v in rk["max_abs_delta_per_slot"].items())
                + f". Every |delta| <= {rk['band']}: {rk['band_holds']}")
        if "compare" in ts:
            for X, c in ts["compare"].items():
                L.append(f"- vs {X}: " + json.dumps(c, default=float))
            L.append(f"- verdict (§6.0's reading): {json.dumps(ts['verdict'], default=float)}")
            L.append(f"- **as written:** C1 {ts['c1_as_written']}, works {ts['works_as_written']}, carries the claim "
                     f"{ts['carries_claim_as_written']}, label {ts['label_as_written']}")
            if "works_amended" in ts:
                L.append(f"- **with C1 amended post hoc** ({ts['amendment']}): C1 {ts['c1_amended']}, works "
                         f"{ts['works_amended']}, carries the claim {ts['carries_claim_amended']}, label "
                         f"{ts['label_amended']}")
                u2 = {k: r.get("vs_comparators_one_seed_descriptive", {}).get("U2") for k, r in res["runs"].items()
                      if k in ("HX990_42", "HX990_43")}
                L.append(f"  - HX - U2 beside it (descriptive): {json.dumps(u2)}")
                L.append(f"  - amended verdict detail: {json.dumps(ts['verdict_amended'], default=float)}")
        else:
            L.append("- the comparisons on E1 and map3 wait for both seeds' E1")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ selftest
def selftest() -> int:
    ok = True

    def rec(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok ' if cond else 'FAIL'}] {name}")
    base = {m: 2.0 for m in SLOTS}
    far = dict(base, **{SLOTS[0]: 1.2, SLOTS[1]: 2.8})
    rec("uniform at D2 0.95", outcome(0.95, base, True)["outcome"] == "uniform")
    rec("D2 0.904 rounds to 0.90: partial (edge)", outcome(0.904, base, True)["outcome"] == "partial")
    rec("D2 0.906 rounds to 0.91: uniform", outcome(0.906, base, True)["outcome"] == "uniform")
    rec("mixed at D2 0.40 with two slots 0.8 away", outcome(0.40, far, True)["outcome"] == "mixed")
    rec("D2 0.40 with one slot far: partial", outcome(0.40, dict(base, **{SLOTS[0]: 1.2}), True)["outcome"] == "partial")
    rec("D2 0.496 rounds to 0.50: partial (edge)", outcome(0.496, far, True)["outcome"] == "partial")
    edge = dict(base, **{SLOTS[0]: 1.3, SLOTS[1]: 2.7})
    rec("two slots exactly 0.70 away: partial (edge)", outcome(0.40, edge, True)["outcome"] == "partial")
    rec("no coverage: not a test", outcome(0.95, base, False)["outcome"] == "not a test")
    # coverage and honest share on a planted log
    T, S_, C_ = 3300 - S_SWITCH, list(MX.STREAMS), list(MX.CLASSES)
    rng = np.random.default_rng(0)
    cnt = rng.integers(200, 300, size=(T, len(S_), len(C_), 3)).astype(float)
    hon = np.round(cnt * 0.1)
    steps = np.arange(S_SWITCH + 1, 3301)
    hon[steps > UNTIF] = 0
    rows = {int(s): {"honest": {"active": bool(s <= UNTIF)}, "dense": {"check": 1e-4}} for s in steps}
    L = {"streams": S_, "classes": C_, "steps": steps, "counts": cnt, "honest": hon, "rows": rows, "D": 3}
    hs = honest_share(L)
    rec("honest share 0.10 holds on the planted log", hs["holds"])
    L2 = dict(L, honest=hon * 1.3)
    rec("honest share 0.13: fails", not honest_share(L2)["holds"])
    rows3 = {k: dict(v, honest={"active": True}) for k, v in rows.items()}
    rec("drawing in the anneal (active true): fails", not honest_share(dict(L, rows=rows3))["holds"])
    cv = coverage(L)
    rec("coverage on the planted log is reported", cv["min"] is not None)
    L4 = dict(L, honest=hon * 0.0)
    rec("no honest positions: coverage fails", not coverage(L4)["holds"])
    rows5 = {k: dict(v, dense={"check": 0.06}) for k, v in rows.items()}
    rec("a dense.check 0.06: fails", not dense_check(dict(L, rows=rows5))["holds"])
    # D2 counts router-routed positions only
    c = np.zeros((2, len(S_), len(C_), 3))
    c[..., 1] = 100
    h = np.zeros_like(c)
    h[..., 0] = 50
    c[..., 0] = 50
    Ld = {"streams": S_, "classes": C_, "steps": np.array([2971, 2972]), "counts": c, "honest": h, "rows": {}, "D": 3}
    rec("D2 over router-routed positions is 1.0 when only the honest sit at depth 1",
        abs(d2_share(Ld, 2971, 2972) - 1.0) < 1e-12)
    rec("control: D2 over every position is below 1", float(c[..., 1].sum() / c.sum()) < 1.0)
    # HX0's attribution per seed (6.1.4.6) and over the two seeds (6.1.4.11)
    def rr(o, c=True):
        return {"outcome": {"outcome": o}, "count": {"counts": c}}
    U = hx0_attribution(rr("uniform"), rr("uniform"), 42)
    at = {o: hx0_attribution(rr("uniform"), rr(o), 43) for o in ("uniform", "mixed", "partial")}
    rec("HX0 uniform / mixed / partial attribute as 6.1.4.6", [at[o]["attribution"][:12] for o in at]
        == ["the warm sta", "the ongoing ", "not attribut"])
    rec("HX0 two seeds: uniform holds", hx0_two_seeds(U, at["uniform"]).startswith("holds on two seeds"))
    rec("HX0 two seeds: mixed disagrees", hx0_two_seeds(U, at["mixed"]).startswith("the seeds disagree"))
    rec("HX0 two seeds: partial not attributed", hx0_two_seeds(U, at["partial"]).startswith("not attributed on seed 43"))
    rec("HX0 two seeds: a run that does not count is not read",
        hx0_two_seeds(U, hx0_attribution(rr("uniform"), rr("uniform", False), 43)).startswith("not read: a run"))
    rec("HX0 two seeds: HX partial on a seed is not read by 6.1.4.11",
        hx0_two_seeds(U, hx0_attribution(rr("partial"), rr("uniform"), 43)).startswith("not read by 6.1.4.11"))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("read")
    r.add_argument("--runs", required=True)
    r.add_argument("--joblogs", nargs="+", required=True)
    r.add_argument("--e1", default=None)
    r.add_argument("--units", nargs="*", default=[])
    r.add_argument("--d42", default=str(D42))
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    return selftest() if a.cmd == "selftest" else read(a)


if __name__ == "__main__":
    sys.exit(main())
