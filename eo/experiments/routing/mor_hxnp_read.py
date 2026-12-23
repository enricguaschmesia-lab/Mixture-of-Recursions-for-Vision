#!/usr/bin/env python
"""mor-warmup's read of the no-price follow-up HXNP and the depths at the switch DC (CPU, .venv), by the rule of
docs/plans/paper_c_mor_analyses.md §6.1.4.10 (written 2026-12-22 12:44, before any code, run or number of either), applied
as written. Built on mor_hx_read.py (its loader, table, staleness) and mor_warmup_read.py (records, logged evals).

    python eo/experiments/routing/mor_hxnp_read.py selftest
    python eo/experiments/routing/mor_hxnp_read.py dc [--dc990 DIR] [--dc3300 DIR] --out DIR
    python eo/experiments/routing/mor_hxnp_read.py read --runs '{"NP42": DIR, "NP43": DIR}' --joblogs DIR [DIR ...] \
        [--hx0 DIR] [--dc DIR] --out DIR
    python eo/experiments/routing/mor_hxnp_read.py read-nr --runs '{"NR42": DIR, "NR43": DIR}' --joblogs DIR [DIR ...] \
        --done '{"NP42": DIR, "NP43": DIR}' --out DIR
    python eo/experiments/routing/mor_hxnp_read.py read-nc --runs '{"HX0NC_42": DIR, "HX0NC_43": DIR}' \
        --hx0-runs '{"HX0990_42": DIR, "HX0990_43": DIR}' --done '{"NP42": DIR, "NP43": DIR}' --joblogs DIR [DIR ...] \
        --e1 E1_ROOT --units DIR [DIR ...] --out DIR

DC (descriptive, read by no verdict): router-info's captures of R42 and R43 (every position forced to depth 1, 2, 3, gate
seeds 0 and 1, E1's 256 rows and PASTIS's 482) at checkpoint-990 (<model>_<set>_ck990) and, beside, the existing 3300
ones. Per E1 modality and PASTIS: the mean CE at each depth (the two gate draws averaged per token), d1 - d2 and d3 - d2
with a 95% bootstrap over rows (2,000 draws), the best depth, and "tied" with every depth whose difference to the best
has an interval across 0.

HXNP, per run (6.1.4.10):
  counts    warm records; the in-pod check (hxcheck-<run>.json) passes; the sentinel never stopped it; train_done.json and
            SHA256SUMS; the run's trainer_state.json at global step 1390 with finite logs after the switch;
            depth_shares.jsonl with a line for every update 991-1390 and row_trigger; every dense.check <= 0.05; no
            honest position on any line; the price exactly 0.0 on every ct line (price and next)
  shares    Dd, the share of router-routed body positions at depth d in W2 = 1291-1390
  outcome   "one depth (d)" if max Dd >= 0.90; "mixed" if max Dd <= 0.50; "partial" otherwise; equality at the reported
            2 decimals passes neither
  settled   every slot's mean depth moves by at most 0.10 (at 2 decimals) from W1 = 1191-1290 to W2
  two seeds A: both one depth, the same d; B: both one depth, different d; C: otherwise. "Still moving" beside.
Descriptive, never a gate: the first 50 updates, the table in 100-update windows, the hard mean, the exits' CE per depth
per slot on explored positions (991-1020 and W2), staleness, seed 42 against HX0-s42 over the same updates, the logged
evals at 1155 and 1320 against HX0-s42's and R's.

HXNP-R (read-nr; §6.1.4.12, written 2026-12-22 22:10 before any code, run or number of it): HXNP with the fresh router's
draw crossed, NR42 = R42's checkpoint with router draw 43, NR43 = R43's with draw 42; with NP42 and NP43 a 2x2 of
checkpoint and draw. A run counts by HXNP's rule and its warm_start.json names the intended router seed. Its class, over
W2, each body modality pooled over the streams: "split" (S1GRD's share at depth 1 > 0.90, every other's at depth 2
> 0.90), "one depth (2)" (every modality's share at depth 2 > 0.90), else "other"; equality at 2 decimals passes neither.
Settled also needs every modality's mean depth to move by at most 0.10 from W1 to W2 (the nine slots hide S1GRD).

HXNP-C (read-nc; §6.1.4.13, written 2026-12-22 22:30 before any code of it and any number after update 1390): HXNP
resumed from checkpoint-1320 to 3300, the price still 0 (tags HX0NC_<seed>: mor_hx_read's HX0 rules apply). Class over the
anneal window: "one depth (d)" (more than 0.90 of all body positions at d), "split" (S1GRD > 0.90 at depth 1, the other
modalities pooled > 0.90 at depth 2), else "other"; equality at 2 decimals passes nothing. Then what both seeds together
do to the condition "with a compute budget", and quality against A, R, V5, V8 and the same seed's HX0 by the seed-gap rule.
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

import mor_hx_read as H  # noqa: E402
import mor_warmup_read as WR  # noqa: E402
from eo.routing import mx_classes as MX  # noqa: E402

S_SWITCH, STOP = 990, 1390
W1, W2 = (1191, 1290), (1291, 1390)
ONE, MIXED, SETTLE = 0.90, 0.50, 0.10
CHECK_MAX = 0.05
SLOTS = H.SLOTS
RI = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-info")
DC990 = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hxnp/dc")
HX0 = Path("/data/enric/runs/pretrain/phase3/mxhx990_hx0_s42_20261221_1453")
E1_MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
PASTIS_MOD = 10
N_BOOT = 2000


# ================================================================================================ DC
def dc_unit(d: Path) -> dict:
    """One capture: per E1 modality (or PASTIS) the per-row sums of CE at each depth (gate draws averaged per token)."""
    cap = json.loads((d / "capture.json").read_text())
    m = np.load(d / "meta_arrays.npz")
    z = np.load(d / "ce.npz")
    scored, mods = m["scored"].astype(bool), m["mods"]
    assert mods.shape == scored.shape and not scored[:, -1].any(), (mods.shape, scored.shape)
    lab = np.zeros(scored.shape, dtype=np.int16)          # the label_mod frame: position t predicts t + 1
    lab[:, :-1] = mods[:, 1:]
    ce = {}
    for dd in (1, 2, 3):
        ks = [k for k in z.files if k.startswith(f"d{dd}_s")]
        ce[dd] = np.mean([np.where(scored, z[k], 0.0).astype(np.float64) for k in ks], 0)
    groups = {}
    for mid in sorted(set(int(x) for x in np.unique(lab[scored]))):
        name = E1_MODS.get(mid) or ("PASTIS" if mid == PASTIS_MOD else f"mod{mid}")
        w = scored & (lab == mid)
        groups[name] = {"n": w.sum(1).astype(np.float64), **{dd: np.where(w, ce[dd], 0.0).sum(1) for dd in (1, 2, 3)}}
    w = scored
    groups["all"] = {"n": w.sum(1).astype(np.float64), **{dd: ce[dd].sum(1) for dd in (1, 2, 3)}}
    return {"checkpoint": cap.get("checkpoint"), "card": cap.get("card"), "gate_seeds": sorted(
        {int(k.split("_s")[1]) for k in z.files if "_s" in k and "None" not in k}), "checks": cap.get("checks", {}),
        "groups": groups}


def boot_diff(g: dict, a: int, b: int, seed: int) -> dict:
    """mean CE at depth a minus at depth b, token-weighted, with a 95% bootstrap over rows."""
    n, x = g["n"], g[a] - g[b]
    keep = n > 0
    n, x = n[keep], x[keep]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (N_BOOT, len(n)))
    bs = x[idx].sum(1) / n[idx].sum(1)
    return {"mean": float(x.sum() / n.sum()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "rows": int(len(n))}


def dc_group(g: dict, seed: int) -> dict:
    n = g["n"].sum()
    ce = {d: float(g[d].sum() / n) for d in (1, 2, 3)}
    best = min(ce, key=ce.get)
    diffs = {f"d{a}-d2": boot_diff(g, a, 2, seed + a) for a in (1, 3)}
    to_best = {d: (boot_diff(g, d, best, seed + 10 + d) if d != best else None) for d in (1, 2, 3)}
    tied = sorted([best] + [d for d, v in to_best.items() if v is not None and v["lo"] <= 0.0 <= v["hi"]])
    return {"tokens": int(n), "ce": ce, "diffs": diffs, "best": best, "tied_with_best": tied}


def dc_read(dc990: Path, dc3300: Path) -> dict:
    out = {}
    for model in ("R42", "R43"):
        for st in ("e1", "pastis"):
            for ck, base, sfx in ((990, dc990, "_ck990"), (3300, dc3300, "")):
                d = Path(base) / f"{model}_{st}{sfx}"
                if not (d / "capture.json").exists():
                    out[f"{model}_{st}_{ck}"] = {"missing": str(d)}
                    continue
                u = dc_unit(d)
                if u["checkpoint"] != ck:
                    raise SystemExit(f"{d}: capture.json says checkpoint {u['checkpoint']}, not {ck}")
                seed = 20261222 + (0 if model == "R42" else 1000) + (0 if st == "e1" else 100) + (0 if ck == 990 else 10)
                out[f"{model}_{st}_{ck}"] = {"card": u["card"], "gate_seeds": u["gate_seeds"],
                                             "C1_pass": u["checks"].get("C1_pass"), "C2_pass": u["checks"].get("C2_pass"),
                                             "groups": {k: dc_group(v, seed) for k, v in u["groups"].items()}}
    return out


def dc_report(r: dict) -> str:
    L = ["# DC: the depths at the switch (descriptive; plan 6.1.4.10)",
         "Mean CE per forced depth (gate draws averaged), d1 - d2 and d3 - d2 with 95% row-bootstrap intervals; best depth "
         "and the depths tied with it (interval of the difference to the best across 0).", ""]
    for k, v in r.items():
        if "missing" in v:
            L.append(f"- {k}: missing ({v['missing']})")
            continue
        L.append(f"## {k} ({v['card']}, gate seeds {v['gate_seeds']}, C1 {v['C1_pass']}, C2 {v['C2_pass']})")
        L.append("| group | tokens | d1 | d2 | d3 | d1 - d2 [95%] | d3 - d2 [95%] | best | tied |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for g, x in v["groups"].items():
            a, b = x["diffs"]["d1-d2"], x["diffs"]["d3-d2"]
            L.append(f"| {g} | {x['tokens']} | {x['ce'][1]:.4f} | {x['ce'][2]:.4f} | {x['ce'][3]:.4f} | "
                     f"{a['mean']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] | {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] | "
                     f"{x['best']} | {x['tied_with_best']} |")
        L.append("")
    return "\n".join(L)


# ================================================================================================ HXNP
def depth_shares(L: dict, a: int, b: int) -> list:
    bm = H.body_mask(L)
    r = (L["counts"] - L["honest"])[H.sel(L, a, b)][:, bm].sum(axis=(0, 1))
    return [float(x) for x in r / r.sum()] if r.sum() > 0 else [float("nan")] * L["D"]


def np_outcome(shares: list) -> dict:
    """6.1.4.10: one depth (d) if max Dd >= 0.90, mixed if max Dd <= 0.50, partial otherwise; equality at the reported 2
    decimals passes neither."""
    m = max(shares)
    d = int(np.argmax(shares)) + 1
    r = round(m, 2)
    if r > ONE + 1e-12:
        o = f"one depth ({d})"
    elif r < MIXED - 1e-12:
        o = "mixed"
    else:
        o = "partial"
    return {"outcome": o, "depth": d if o.startswith("one") else None, "max_share": m, "max_share_2dp": r,
            "shares": shares}


def settled(t1: dict, t2: dict) -> dict:
    moves = {m: (round(abs(t2[m] - t1[m]), 4) if t1.get(m) is not None and t2.get(m) is not None else None) for m in SLOTS}
    known = [v for v in moves.values() if v is not None]
    ok = bool(known) and all(round(v, 2) <= SETTLE + 1e-12 for v in known)
    return {"settled": ok, "moves": moves, "slots_missing": [m for m, v in moves.items() if v is None]}


def price_zero(L: dict) -> dict:
    ct = [L["rows"][int(x)].get("ct") for x in L["steps"]]
    bad = [int(x) for x, c in zip(L["steps"], ct) if c is None or c.get("price") != 0.0 or c.get("next") != 0.0]
    return {"lines": len(ct), "nonzero_or_missing": bad[:10], "n_bad": len(bad), "holds": bool(ct) and not bad}


def trainer_state(run_dir: Path) -> dict | None:
    for p in [Path(run_dir) / "trainer_state.json"] + sorted(Path(run_dir).glob("checkpoint-*/trainer_state.json"),
                                                             key=lambda q: -int(q.parent.name.split("-")[1])):
        if p.exists():
            return json.loads(p.read_text())
    return None


def logged_at(ts: dict | None, step: int) -> dict | None:
    if not ts:
        return None
    out = {k[5:-5]: v for e in ts["log_history"] if e.get("step") == step
           for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")}
    return out or None


def counts_np(run_dir: Path, joblogs, seed: int, L: dict, t: dict) -> dict:
    rd = Path(run_dir)
    run = rd.name
    ck = {}
    ws, br = rd / "warm_start.json", rd / "branch.json"
    ck["warm_records"] = (ws.exists() and br.exists() and WR.SRC_RUN[seed] in ws.read_text()
                          and f"checkpoint-{S_SWITCH}" in ws.read_text())
    hc = [Path(j) / f"hxcheck-{run}.json" for j in joblogs if (Path(j) / f"hxcheck-{run}.json").exists()]
    ck["in_pod_check"] = bool(hc) and WR._check_passed(hc[0])
    sl = [Path(j) / f"mxhx-{run}.sentinel.log" for j in joblogs if (Path(j) / f"mxhx-{run}.sentinel.log").exists()]
    ck["sentinel_never_stopped"] = bool(sl) and not (rd / "sentinel_stop.json").exists() and not any(
        " STOP" in ln for p in sl for ln in p.read_text().splitlines())
    ck["done_and_sums"] = (rd / "train_done.json").exists() and (rd / "SHA256SUMS").exists()
    ts = trainer_state(rd)
    ck["global_step_1390"] = bool(ts) and ts.get("global_step") == STOP
    lg = [v for e in (ts or {}).get("log_history", []) if e.get("step", 0) > S_SWITCH
          for k, v in e.items() if k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))]
    ck["finite"] = bool(lg) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in lg)
    st = t["steps"]
    ck["depth_shares_span"] = bool(len(st) and int(st[0]) == S_SWITCH + 1 and int(st[-1]) == STOP
                                   and len(st) == STOP - S_SWITCH and all(x is not None for x in t["trig"]))
    dc = H.dense_check(L)
    ck["dense_check_le_0.05"] = dc["holds"]
    hn = H.honest_none(L)
    ck["honest_none"] = hn["holds"]
    pz = price_zero(L)
    ck["price_exactly_0"] = pz["holds"]
    return {"checks": ck, "counts": all(ck.values()), "dense_check": dc, "honest": hn, "price": pz}


def exit_ce(L: dict, a: int, b: int) -> dict:
    """per primary slot, on explored positions: the mean exit CE at each depth (dense.by_class)."""
    acc = {}
    S_, C_ = L["streams"], L["classes"]
    for x in L["steps"][H.sel(L, a, b)]:
        for k, v in ((L["rows"][int(x)].get("dense") or {}).get("by_class", {})).items():
            si, ci = divmod(int(k), len(C_))
            slot = MX.primary_slot(S_[si], C_[ci])
            if slot is None:
                continue
            v = np.asarray(v, dtype=np.float64)
            D = (len(v) - 2) // 2
            t = acc.setdefault(slot, np.zeros(1 + D))
            t += np.concatenate([[v[0]], v[1:1 + D]])
    return {m: [round(float(x / acc[m][0]), 4) for x in acc[m][1:]] if m in acc and acc[m][0] > 0 else None
            for m in SLOTS}


def hard_trace(L: dict, a: int, b: int, w: int = 50) -> dict:
    out = {}
    for x in range(a, b + 1, w):
        m = [L["rows"][int(s)]["ct"] for s in L["steps"][H.sel(L, x, min(x + w - 1, b))] if "ct" in L["rows"][int(s)]]
        out[f"{x}-{min(x + w - 1, b)}"] = round(float(np.mean([c["hard_mean"] for c in m])), 4) if m else None
    return out


def read_run(tag: str, run_dir: Path, a) -> dict:
    seed = int(tag[-2:])
    L = H.load(run_dir)
    t = H.table(L, "router")
    res = {"run": str(run_dir), "seed": seed}
    res["count"] = counts_np(run_dir, a.joblogs, seed, L, t)
    res["table"] = {"W1": WR.win_table(t, *W1), "W2": WR.win_table(t, *W2)}
    res["shares_W2"] = depth_shares(L, *W2)
    res["outcome"] = np_outcome(res["shares_W2"])
    res["settled"] = settled(res["table"]["W1"], res["table"]["W2"])
    # descriptive
    res["first_50"] = WR.first_updates(t, S_SWITCH)
    res["windows_100"] = {f"{x}-{x + 99}": WR.win_table(t, x, x + 99) for x in range(S_SWITCH + 1, STOP, 100)}
    res["shares_100"] = {f"{x}-{x + 99}": [round(v, 4) for v in depth_shares(L, x, x + 99)]
                         for x in range(S_SWITCH + 1, STOP, 100)}
    res["hard_mean"] = hard_trace(L, S_SWITCH + 1, STOP)
    res["exit_ce"] = {"991-1020": exit_ce(L, S_SWITCH + 1, 1020), "W2": exit_ce(L, *W2)}
    res["staleness"] = {"991-1020": H.staleness(L, S_SWITCH + 1, 1020), "W2": H.staleness(L, *W2)}
    ts = trainer_state(run_dir)
    res["logged"] = {}
    for c in (1155, 1320):
        x, r = logged_at(ts, c), WR.logged(WR.COMP_RUNS[f"R{seed}"], c)
        res["logged"][c] = {"run": x, "minus_R": ({k: round(x[k] - r[k], 5) for k in x if k in r} if x and r else None)}
    if seed == 42 and a.hx0 and Path(a.hx0).exists():
        L0 = H.load(a.hx0)
        t0 = H.table(L0, "router")
        res["vs_HX0_s42"] = {"table_W1": WR.win_table(t0, *W1), "table_W2": WR.win_table(t0, *W2),
                             "shares_W2": [round(v, 4) for v in depth_shares(L0, *W2)],
                             "hard_mean": hard_trace(L0, S_SWITCH + 1, STOP)}
        for c in (1155, 1320):
            x0 = WR.logged(a.hx0, c)
            x = res["logged"][c]["run"]
            res["logged"][c]["minus_HX0"] = ({k: round(x[k] - x0[k], 5) for k in x if k in x0} if x and x0 else None)
    return res


def two_seeds(r42: dict, r43: dict) -> dict:
    if not (r42["count"]["counts"] and r43["count"]["counts"]):
        return {"reading": "not read: a run does not count (back to mor-orch)",
                "counts": {"42": r42["count"]["counts"], "43": r43["count"]["counts"]}}
    o42, o43 = r42["outcome"], r43["outcome"]
    moving = [s for s, r in (("42", r42), ("43", r43)) if not r["settled"]["settled"]]
    if o42["depth"] is not None and o43["depth"] is not None:
        if o42["depth"] == o43["depth"]:
            d = o42["depth"]
            rd = (f"A: without a price, the router picks one depth for every slot within 400 updates: depth {d}"
                  + ("" if d == 2 else " (so 'depth 2' in HX was the price's)"))
            letter = "A"
        else:
            rd, letter = (f"B: one depth, which depth depends on the seed (s42 {o42['depth']}, s43 {o43['depth']})", "B")
    else:
        rd, letter = ("C: without a price the router does not settle on one depth in 400 updates; the paper keeps "
                      "'with a compute price at mean depth 2'", "C")
    if moving and letter in ("A", "B"):
        rd += f"; at 1390, still moving on seed(s) {', '.join(moving)}"
    elif moving:
        rd += f" (still moving on seed(s) {', '.join(moving)})"
    return {"reading": rd, "letter": letter, "still_moving": moving,
            "outcomes": {"42": o42["outcome"], "43": o43["outcome"]}}


# ================================================================================================ HXNP-R (6.1.4.12)
NR_DRAW = {"NR42": 43, "NR43": 42}      # tag (its checkpoint's seed) -> the fresh router's draw
SPLIT_MOD = "S1GRD"


def by_modality(L: dict, a: int, b: int) -> dict:
    """{body modality: {n, shares per depth, mean depth}}, router-routed positions pooled over the streams."""
    bm = H.body_mask(L)
    c = (L["counts"] - L["honest"])[H.sel(L, a, b)].sum(0) * bm[:, :, None]
    out = {}
    for i, m in enumerate(L["classes"]):
        v = c[:, i].sum(0)
        if v.sum() > 0:
            s = v / v.sum()
            out[m] = {"n": int(v.sum()), "shares": [float(x) for x in s],
                      "mean": float((s * np.arange(1, L["D"] + 1)).sum())}
    return out


def nr_class(mods: dict) -> dict:
    """6.1.4.12's class of one run from W2's shares per modality."""
    def over(m, d):
        return round(mods[m]["shares"][d - 1], 2) > ONE + 1e-12
    if SPLIT_MOD not in mods or len(mods) < 2:
        return {"class": "other", "off": {"missing": SPLIT_MOD}}
    rest = [m for m in mods if m != SPLIT_MOD]
    rest2 = all(over(m, 2) for m in rest)
    k = "split" if rest2 and over(SPLIT_MOD, 1) else "one depth (2)" if rest2 and over(SPLIT_MOD, 2) else "other"
    return {"class": k, "off": {m: [round(x, 4) for x in v["shares"]] for m, v in mods.items()
                                if round(v["shares"][1], 2) <= ONE + 1e-12}}


def nr_settled(m1: dict, m2: dict, slots: dict) -> dict:
    mv = {m: round(abs(m2[m]["mean"] - m1[m]["mean"]), 4) for m in m2 if m in m1}
    return {"settled": bool(mv) and slots["settled"] and set(m1) == set(m2)
            and all(round(v, 2) <= SETTLE + 1e-12 for v in mv.values()), "moves": mv}


def nr_reading(r42: dict, r43: dict) -> dict:
    """The two runs together; r = {counts, class, settled}. NR42 = R42 with draw 43, NR43 = R43 with draw 42."""
    if not (r42["counts"] and r43["counts"]):
        return {"letter": None, "reading": "not read: a run does not count (back to mor-orch)"}
    ONE2 = "one depth (2)"
    k, rd = {("split", ONE2): ("checkpoint", "the split follows the checkpoint (with its data order), in all four cells"),
             (ONE2, "split"): ("draw", "the split follows the router's draw, in all four cells"),
             (ONE2, ONE2): ("both", "the split needs both R42's checkpoint and draw 42 (1 cell of 4)"),
             ("split", "split"): ("either", "either one is enough: only R43's checkpoint with draw 43 gives one depth "
                                            "(3 cells of 4)")}.get(
        (r42["class"], r43["class"]), ("third", "a third behaviour; neither factor is named"))
    mv = [t for t, r in (("NR42", r42), ("NR43", r43)) if not r["settled"]]
    return {"letter": k, "reading": rd + (f"; at 1390, still moving: {', '.join(mv)}" if mv else ""),
            "classes": {"NR42": r42["class"], "NR43": r43["class"]}, "still_moving": mv}


def s1grd_gap(L: dict, a: int, b: int):
    """S1GRD's exit CE at depth 1 minus at depth 2 on explored positions, pooled over the streams."""
    acc = np.zeros(1 + L["D"])
    for x in L["steps"][H.sel(L, a, b)]:
        for k, v in ((L["rows"][int(x)].get("dense") or {}).get("by_class", {})).items():
            if L["classes"][int(k) % len(L["classes"])] == SPLIT_MOD:
                acc += np.asarray(v[:1 + L["D"]], dtype=np.float64)
    return round(float((acc[1] - acc[2]) / acc[0]), 4) if acc[0] > 0 else None


NR_WINDOWS = {"991-1000": (991, 1000), "1001-1020": (1001, 1020), "W1": W1, "W2": W2}


def nr_cell(run_dir: Path) -> dict:
    L = H.load(run_dir)
    t = H.table(L, "router")
    mods = {k: by_modality(L, *w) for k, w in NR_WINDOWS.items()}
    st = settled(WR.win_table(t, *W1), WR.win_table(t, *W2))
    return {"run": str(run_dir), "router_seed": json.loads((Path(run_dir) / "warm_start.json").read_text())["router_seed"],
            "modalities": mods, **nr_class(mods["W2"]), "settled": nr_settled(mods["W1"], mods["W2"], st),
            "S1GRD_d1_minus_d2": {"991-1020": s1grd_gap(L, 991, 1020), "W2": s1grd_gap(L, *W2)},
            "hard_mean": hard_trace(L, S_SWITCH + 1, STOP)}


def cmd_read_nr(a) -> int:
    runs, done = json.loads(a.runs), json.loads(a.done)
    if set(runs) != set(NR_DRAW) or set(done) != {"NP42", "NP43"}:
        raise SystemExit("read-nr needs --runs NR42 and NR43 and --done NP42 and NP43")
    cells = {t: nr_cell(Path(d)) for t, d in {**done, **runs}.items()}
    want = {"NP42": ("split", 42), "NP43": ("one depth (2)", 43)}
    for t, (k, s) in want.items():
        if cells[t]["class"] != k or cells[t]["router_seed"] != s:
            raise SystemExit(f"{t} reads {cells[t]['class']} with draw {cells[t]['router_seed']}, not {k} with {s}")
    res = {"rule": "plan 6.1.4.12 (2026-12-22 22:10)", "cells": cells, "hxnp": {}}
    v = {}
    for t, d in runs.items():
        r = read_run(t, Path(d), a)
        ok = cells[t]["router_seed"] == NR_DRAW[t]
        r["count"]["checks"]["router_seed"] = ok
        r["count"]["counts"] = r["count"]["counts"] and ok
        x = {c: logged_at(trainer_state(Path(done["NP" + t[2:]])), c) for c in (1155, 1320)}
        for c in x:
            y = r["logged"][c]["run"]
            r["logged"][c]["minus_NP"] = {k: round(y[k] - x[c][k], 5) for k in y if k in x[c]} if y and x[c] else None
        res["hxnp"][t] = r
        v[t] = {"counts": r["count"]["counts"], "class": cells[t]["class"], "settled": cells[t]["settled"]["settled"]}
    res["reading"] = nr_reading(v["NR42"], v["NR43"])
    L = [f"# HXNP-R read ({time.strftime('%Y-%m-%d %H:%M:%S %Z')})",
         "Rule: docs/plans/paper_c_mor_analyses.md 6.1.4.12 (2026-12-22 22:10, before any code, run or number)", "",
         f"**Reading: {res['reading']['reading']}**", "",
         "| cell | checkpoint | router draw | counts | class | settled | S1GRD d1/d2/d3 in W2 | S1GRD d1 - d2, 991-1020 / W2 |",
         "|---|---|---|---|---|---|---|---|"]
    for t in ("NP42", "NR42", "NR43", "NP43"):
        c = cells[t]
        g = c["modalities"]["W2"].get(SPLIT_MOD, {"shares": []})
        L.append(f"| {t} | R{t[2:]} | {c['router_seed']} | {v[t]['counts'] if t in v else 'read in 6.1.4.10'} | {c['class']} | "
                 f"{c['settled']['settled']} | {' / '.join(f'{x:.3f}' for x in g['shares'])} | "
                 f"{c['S1GRD_d1_minus_d2']['991-1020']} / {c['S1GRD_d1_minus_d2']['W2']} |")
    for t in runs:
        r = res["hxnp"][t]
        L += ["", f"## {t}", f"- checks failing: {[k for k, x in r['count']['checks'].items() if not x] or 'none'}",
              f"- 6.1.4.10's outcome: {r['outcome']['outcome']}, shares {[round(x, 4) for x in r['shares_W2']]}",
              f"- modalities not at depth 2 in W2: {cells[t]['off']}",
              f"- hard mean per 50 updates: {cells[t]['hard_mean']}",
              f"- logged evals: {json.dumps(r['logged'])}"]
    L += ["", "## Shares at depth 1 / 2 / 3 per modality"]
    for w in NR_WINDOWS:
        L += ["", f"| {w} | " + " | ".join(("NP42", "NR42", "NR43", "NP43")) + " |", "|---|---|---|---|---|"]
        for m in cells["NP42"]["modalities"][w]:
            L.append(f"| {m} | " + " | ".join(" / ".join(f"{x:.3f}" for x in cells[t]["modalities"][w][m]["shares"])
                     if m in cells[t]["modalities"][w] else "-" for t in ("NP42", "NR42", "NR43", "NP43")) + " |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


# ================================================================================================ HXNP-C (6.1.4.13)
ANNEAL = (2971, 3300)
LATE = (1981, 2970)
AT_1390 = {42: "split", 43: "one depth (2)"}
CONT_STEP = 1320


def nc_class(mods: dict) -> dict:
    """6.1.4.13's class of one run from a window's shares per modality (n and shares)."""
    def pooled(ms):
        c = sum(np.asarray(mods[m]["shares"]) * mods[m]["n"] for m in ms)
        return c / c.sum()

    def over(x):
        return round(float(x), 2) > ONE + 1e-12
    al = pooled(mods)
    d = int(np.argmax(al)) + 1
    rest = [m for m in mods if m != SPLIT_MOD]
    if over(al[d - 1]):
        k = f"one depth ({d})"
    elif SPLIT_MOD in mods and rest and over(mods[SPLIT_MOD]["shares"][0]) and over(pooled(rest)[1]):
        k = "split"
    else:
        k = "other"
    return {"class": k, "shares": [round(float(x), 4) for x in al],
            "not_at_2": {m: [round(x, 4) for x in v["shares"]] for m, v in mods.items() if round(v["shares"][1], 2) < 0.995}}


def nc_sentence(k42: str, k43: str) -> dict:
    """What the two seeds together do to the closing sentence's condition "with a compute budget"."""
    ks, ONE2 = (k42, k43), "one depth (2)"
    if "other" in ks:
        return {"condition": "stays", "text": "what the router does without a budget is described by modality; no general sentence"}
    if ks == (ONE2, ONE2):
        return {"condition": "goes", "text": "a router trained fairly ends up giving nearly every token the same depth, with or "
                                             "without a compute budget; at 1390 seed 42 still kept S1GRD at depth 1, so the "
                                             "budget changes how fast, not where it ends"}
    if "split" not in ks:
        return {"condition": "changes", "text": "one depth needs no budget; two passes does, or depends on the seed"}
    if ks == ("split", ONE2):
        return {"condition": "stays", "text": "for full training: without it, one modality, on one of two seeds, stays at one pass"}
    if set(ks) <= {"split", ONE2}:
        return {"condition": "stays, stronger", "text": "without a budget the router can split by modality on either seed"}
    return {"condition": "stays", "text": "one seed splits by modality, the other takes one depth other than 2"}


def nc_late(sentence: dict, late: dict, anneal: dict) -> dict:
    """The late window's class (1981-2970) beside the anneal's, per seed (6.1.4.13, added 22 Dec 22:45 before any number
    after update 1390). If one differs, the sentence must say the table changed in the anneal; under "goes" the text about
    how fast, not where, is withdrawn: the split was there until the learning rate fell."""
    ch = {s: f"{late[s]} -> {anneal[s]}" for s in sorted(anneal) if late[s] != anneal[s]}
    out = {**sentence, "late": dict(late), "changed_in_anneal": ch}
    if ch:
        say = "the table changed in the anneal (" + "; ".join(f"seed {s}: {v}" for s, v in ch.items()) + ")"
        out["text"] = (f"{say}: before it, the router without a budget had not reached one depth of 2 on every seed; the final "
                       f"depths are one depth on both, and the sentence must say when" if sentence["condition"] == "goes"
                       else f"{sentence['text']}; {say}, and the sentence must say so")
    return out


def nc_quality(k42: str, k43: str, cmp: dict) -> dict:
    """cmp[X][measure]["state"] over X in A, R, V5, V8, HX0. "Routing doesn't pay" is contradicted only if neither seed reads
    one depth and the arm is a gain over both HX0 and V8 on one measure without being behind on the other, on both seeds."""
    one = [k.startswith("one depth") for k in (k42, k43)]
    st = {X: {m: cmp[X][m]["state"] for m in ("E1", "map3")} for X in cmp}
    if one[0] != one[1]:
        return {"contradicts": False, "states": st, "text": "the classes differ between the seeds: quality is said per seed and "
                                                            "carries nothing; a split seed better than its HX0 is a signal that needs a seed"}
    g = any(all(st[X][m] == "gain" and st[X][o] != "behind" for X in ("HX0", "V8")) for m, o in (("E1", "map3"), ("map3", "E1")))
    if g and not any(one):
        return {"contradicts": True, "states": st, "text": "routing without a budget beats HX0 and V8 on both seeds: back to the "
                                                           "orchestrator and Enric before anything is written"}
    h = st["HX0"]
    w = ("worse than" if "behind" in h.values() and "gain" not in h.values() else "better than" if "gain" in h.values()
         and "behind" not in h.values() else "mixed against" if "gain" in h.values() else "level with")
    return {"contradicts": False, "states": st, "text": f"without a budget the model is {w} the same model with it"}


def nc_bar(k: dict, late: dict, c1: dict, c2: dict, cmp: dict) -> dict:
    """Addition 3 of 6.1.4.13 (23 Dec 03:14, before NC43's restart; seed 42 known): the pair against section 6.0's bar. C1 and
    C2 as 6.1.1 writes them (WR.verdict_s); the class beside them. It changes no outcome of nc_sentence or nc_quality."""
    v = WR.verdict_s(c1, c2, cmp)
    same, c1p, kept = k[42] == k[43], v["C1_verdict"] != "fail", all(late[s] == k[s] for s in k)
    settled = v["C2_verdict"] == "pass" and kept
    met = bool(same and c1p and settled and v["carries_claim"])
    if not same:
        text = "the bar is not met: the table depends on the seed"
    elif not c1p:
        text = "the bar is not met: the same table by class, not by C1; whether the class is enough goes to Enric"
    elif not settled:
        text = "the bar is not met: the table is not settled within each run"
    elif not met:
        text = "the bar is not met: no gain over A with one over R, V5 or V8"
    else:
        text = "the bar is met: the router converges, and beats the baselines through its training"
        if k[42] == "split":
            text += "; without a budget it settles on one table on two seeds: S1GRD at one pass, the rest at two"
    hx = [cmp["HX0"][m]["state"] for m in ("E1", "map3")]
    pays = "gain" in hx and "behind" not in hx
    return {"met": met, "text": text, "same_class": same, "C1": c1, "class_kept_from_late_window": kept, "gain_belongs_to_routing": pays, **v}


def nc_compute(state: dict, ci: dict, passes: dict) -> str:
    """state: HX0's per measure; ci: the paired E1 interval against HX0 per seed; passes: (arm, HX0) mean passes per seed."""
    if not all(a < h for a, h in passes.values()):
        return "not fewer passes than HX0 on both seeds"
    if any(x == "behind" for x in state.values()):
        return "fewer passes, behind HX0"
    if all(lo > 0 for lo, _ in ci.values()):
        return "fewer passes for a small loss"
    return "fewer passes at equal quality"


def repeat_check(cont: Path, done: Path, step: int = CONT_STEP, stop: int = STOP) -> dict:
    """Updates step+1..stop ran twice from the same save: the positions whose depth differs, per window."""
    a, b = H.load(cont), H.load(done)
    out = {}
    for w in ((step + 1, step + 1), (step + 1, step + 10), W2):
        x, y = a["counts"][H.sel(a, max(w[0], step + 1), min(w[1], stop))], b["counts"][H.sel(b, max(w[0], step + 1), min(w[1], stop))]
        out[f"{max(w[0], step + 1)}-{min(w[1], stop)}"] = {"net_moved": int(np.abs(x - y).sum() / 2), "of": int(x.sum())}
    la, lb = by_modality(a, step + 1, stop), by_modality(b, step + 1, stop)
    return {"moved": out, "class_1291_1390": nc_class(by_modality(a, *W2))["class"],
            "class_1291_1390_hxnp": nc_class(by_modality(b, *W2))["class"],
            "max_share_change": round(max(abs(p - q) for m in la if m in lb for p, q in zip(la[m]["shares"], lb[m]["shares"])), 4)}


def cmd_read_nc(a) -> int:
    runs, hx0, done = json.loads(a.runs), json.loads(a.hx0_runs), json.loads(a.done)
    if set(runs) != {"HX0NC_42", "HX0NC_43"} and not a.partial:
        raise SystemExit("read-nc reads both seeds together; --partial for one seed's numbers (no reading)")
    comps = H.comparators()
    a.d42 = str(H.D42)
    R = {t: H.read_run(t, Path(d), a, comps) for t, d in {**runs, **hx0}.items()}
    res = {"rule": "plan 6.1.4.13 (2026-12-22 22:30)", "runs": {}}
    for t, d in {**runs, **hx0}.items():
        L = H.load(d)
        r = R[t]
        r["modalities"] = {"anneal": by_modality(L, *ANNEAL), "late": by_modality(L, *LATE)}
        r["windows_330"] = {f"{x}-{x + 329}": {m: [round(s, 3) for s in v["shares"]] for m, v in by_modality(L, x, x + 329).items()}
                            for x in range(S_SWITCH + 1, 3300, 330)}
        r["class"] = nc_class(r["modalities"]["anneal"])
        r["class_late"] = nc_class(r["modalities"]["late"])
        r["S1GRD_d1_minus_d2"] = {f"{x}-{x + 329}": s1grd_gap(L, x, x + 329) for x in range(S_SWITCH + 1, 3300, 330)}
        if t in runs:
            s = r["seed"]
            pz = {"lines": len(L["steps"]), **price_zero(L)}
            cr = Path(d) / "continued.json"
            c = json.loads(cr.read_text()) if cr.exists() else {}
            r["count"]["checks"].update({"price_exactly_0": pz["holds"], "continued_from_hxnp": Path(c.get("source_run", "")).name
                                         == Path(done[f"NP{s}"]).name and c.get("step") == CONT_STEP})
            r["count"]["counts"] = all(r["count"]["checks"].values())
            r["price"] = pz
            r["holds_from_1390"] = r["class"]["class"] == AT_1390[s]
            r["repeat"] = repeat_check(Path(d), Path(done[f"NP{s}"]))
            h = f"HX0990_{s}"
            r["minus_HX0"] = {"E1": WR.e1_paired(WR.e1_load(Path(a.e1) / f"e1_{t}"), WR.e1_load(Path(a.e1) / f"e1_{h}"))
                              if a.e1 and (Path(a.e1) / f"e1_{t}").exists() else None,
                              "map3": round(r["map3"] - R[h]["map3"], 5) if r["map3"] is not None else None,
                              "logged_3300": {k: round(v - R[h]["logged_3300"][k], 5) for k, v in (r["logged_3300"] or {}).items()}}
            u = WR.m2_units(a.units, t)
            z = WR.e1_load(Path(a.e1) / f"e1_{t}") if r["minus_HX0"]["E1"] else None
            r["E1_paired_bars"] = {X: WR.e1_paired(z, comps["e1_arrays"][X]) for X in (f"A{s}", f"R{s}", "V5", f"V8{s}")
                                   if z is not None and X in comps["e1_arrays"]}
            r["M2"] = {}
            for X in (h, f"A{s}", f"R{s}", f"V8{s}", "V5") if u else ():
                v = WR.m2_units(a.units, X)
                r["M2"][X] = "no stored unit" if v is None else {st: WR.boot(u[st][0] - v[st][0]) for st in WR.MAPS
                                                                 if np.array_equal(u[st][1], v[st][1])}
        res["runs"][t] = r
    L = [f"# HXNP-C read ({time.strftime('%Y-%m-%d %H:%M:%S %Z')})", "Rule: docs/plans/paper_c_mor_analyses.md 6.1.4.13 "
         "(2026-12-22 22:30, before any code of it and any number after update 1390)", ""]
    both = set(runs) == {"HX0NC_42", "HX0NC_43"}
    if both and all(R[t]["count"]["counts"] for t in runs):
        k = [R[f"HX0NC_{s}"]["class"]["class"] for s in (42, 43)]
        res["sentence"] = nc_late(nc_sentence(*k), {s: R[f"HX0NC_{s}"]["class_late"]["class"] for s in (42, 43)},
                                  dict(zip((42, 43), k)))
        L.append(f"**The condition \"with a compute budget\" {res['sentence']['condition']}**: {res['sentence']['text']}")
        if all(R[t].get("E1") is not None and R[t]["map3"] is not None for t in {**runs, **hx0}):
            meas = dict(comps["meas"])
            meas.update({f"HX0{s}": {m: R[f"HX0990_{s}"][m] for m in ("E1", "map3")} for s in (42, 43)})
            gp = WR.gaps(meas)
            for m in gp:
                gp[m]["HX0"] = abs(meas["HX043"][m] - meas["HX042"][m])
            me = {s: {m: R[f"HX0NC_{s}"][m] for m in ("E1", "map3")} for s in (42, 43)}
            res["compare"] = {X: {m: WR.compare(me, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8", "HX0")}
            res["quality"] = nc_quality(*k, res["compare"])
            res["bar"] = nc_bar(dict(zip((42, 43), k)), {s: R[f"HX0NC_{s}"]["class_late"]["class"] for s in (42, 43)},
                                {w: WR.c1_pair(R["HX0NC_42"]["table"][w], R["HX0NC_43"]["table"][w]) for w in ("plateau", "late")},
                                {s: R[f"HX0NC_{s}"]["C2"] for s in (42, 43)}, res["compare"])
            b = res["bar"]
            L.append(f"**The bar (6.0):** {b['text']}. Same class {b['same_class']}; C1 {b['C1_verdict']} (rho, max |d|: "
                     + ", ".join(f"{w} {c.get('rho', float('nan')):.2f}, {c.get('max_abs', float('nan')):.3f}" for w, c in b["C1"].items())
                     + f"); C2 {b['C2_verdict']}; over A {b['over_A']}; the gain belongs to the routing: {b['gain_belongs_to_routing']}")
            res["passes"] = {s: [sum((i + 1) * x for i, x in enumerate(R[t]["class"]["shares"])) for t in (f"HX0NC_{s}", f"HX0990_{s}")]
                             for s in (42, 43)}
            res["compute"] = nc_compute({m: res["compare"]["HX0"][m]["state"] for m in ("E1", "map3")},
                                        {s: R[f"HX0NC_{s}"]["minus_HX0"]["E1"]["ci95"] for s in (42, 43)}, res["passes"])
            L.append(f"**Compute (anneal, mean passes: arm, HX0):** {res['passes']}: {res['compute']}")
            L.append(f"**Quality:** {res['quality']['text']}; contradicts \"routing doesn't pay\": {res['quality']['contradicts']}")
            L += ["", "| against | E1 d42 / d43 (gap) | E1 | map3 d42 / d43 (gap) | map3 |", "|---|---|---|---|---|"]
            for X, c in res["compare"].items():
                L.append(f"| {X} | " + " | ".join(f"{c[m]['d'][42]:+.4f} / {c[m]['d'][43]:+.4f} ({c[m]['gap']:.4f}) | {c[m]['state']}"
                                                  for m in ("E1", "map3")) + " |")
            res["U2"] = {s: {m: round(me[s][m] - meas[f"U2{s}"][m], 5) for m in ("E1", "map3")} for s in (42, 43)}
            L.append(f"- minus fixed depth 2 (U2), descriptive: {res['U2']}")
        else:
            L.append("**Quality:** not read, an E1 or a map3 is missing")
    else:
        L.append("**Not read:** " + ("a run does not count (back to the orchestrator)" if both else "one seed alone carries no reading"))
    for t, r in res["runs"].items():
        L += ["", f"## {t}: counts {r['count']['counts']} (failing: {[k for k, v in r['count']['checks'].items() if not v] or 'none'})",
              f"- **class, anneal: {r['class']['class']}**; shares {r['class']['shares']}; modalities not wholly at 2: {r['class']['not_at_2']}",
              f"- class, late (1981-2970): {r['class_late']['class']}; shares {r['class_late']['shares']}; not wholly at 2: {r['class_late']['not_at_2']}",
              f"- E1 {r.get('E1')}, map3 {r['map3']}; C2 {'stable' if r['C2']['stable'] else 'not stable'}",
              f"- S1GRD exit CE d1 - d2 per 330 updates: {r['S1GRD_d1_minus_d2']}"]
        if t in runs:
            L += [f"- the class at 1390 ({AT_1390[r['seed']]}) holds: {r['holds_from_1390']}; price nonzero lines {r['price']['n_bad']} of {r['price']['lines']}",
                  f"- minus HX0 of the same seed: {r['minus_HX0']}", f"- E1 minus A, R, V5, V8, paired: {r['E1_paired_bars']}",
                  f"- updates 1321-1390 run twice: {r['repeat']}",
                  f"- M2, routed map CE per row: {r['M2']}"]
        L.append("- shares at depth 1 / 2 / 3 per 330 updates, S1GRD: " + str({w: v.get(SPLIT_MOD) for w, v in r["windows_330"].items()}))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def report(res: dict) -> str:
    L = [f"# HXNP read ({time.strftime('%Y-%m-%d %H:%M:%S %Z')})",
         "Rule: docs/plans/paper_c_mor_analyses.md §6.1.4.10 (2026-12-22 12:44, before any code, run or number)", ""]
    for tag, r in res["runs"].items():
        c = r["count"]
        L.append(f"## {tag}: counts {c['counts']} ({'every check holds' if c['counts'] else [k for k, v in c['checks'].items() if not v]})")
        L.append(f"- price: {c['price']['lines']} lines, nonzero or missing {c['price']['n_bad']}; dense.check max "
                 f"{c['dense_check']['max']}; honest positions {c['honest']['positions']}")
        o = r["outcome"]
        L.append(f"- **outcome (W2 {W2[0]}-{W2[1]}): {o['outcome']}**; shares d1/d2/d3 "
                 + " / ".join(f"{x:.4f}" for x in o["shares"]) + f"; settled {r['settled']['settled']} "
                 f"(max move {max([v for v in r['settled']['moves'].values() if v is not None], default=None)})")
        L.append("- table W1: " + ", ".join(f"{m} {v:.3f}" for m, v in r["table"]["W1"].items() if v is not None))
        L.append("- table W2: " + ", ".join(f"{m} {v:.3f}" for m, v in r["table"]["W2"].items() if v is not None))
        L.append(f"- shares per 100 updates: {r['shares_100']}")
        L.append(f"- hard mean per 50 updates: {r['hard_mean']}")
        L.append(f"- exit CE per depth (explored positions), 991-1020: {r['exit_ce']['991-1020']}")
        L.append(f"- exit CE per depth, W2: {r['exit_ce']['W2']}")
        L.append(f"- staleness 991-1020: {r['staleness']['991-1020']}; W2: {r['staleness']['W2']}")
        L.append(f"- logged evals: {json.dumps(r['logged'])}")
        if "vs_HX0_s42" in r:
            v = r["vs_HX0_s42"]
            L.append(f"- HX0-s42 over the same updates (with the price): shares W2 {v['shares_W2']}; table W2 "
                     + ", ".join(f"{m} {x:.3f}" for m, x in v["table_W2"].items() if x is not None)
                     + f"; hard mean {v['hard_mean']}")
        L.append("")
    if "two_seeds" in res:
        L.append(f"## Two seeds: **{res['two_seeds']['reading']}**")
    return "\n".join(L)


def cmd_read(a) -> int:
    runs = json.loads(a.runs)
    res = {"rule": "plan 6.1.4.10 (2026-12-22 12:44)", "runs": {}}
    for tag, d in runs.items():
        res["runs"][tag] = read_run(tag, Path(d), a)
    if "NP42" in res["runs"] and "NP43" in res["runs"]:
        res["two_seeds"] = two_seeds(res["runs"]["NP42"], res["runs"]["NP43"])
    if a.dc and (Path(a.dc) / "dc.json").exists():
        res["dc"] = json.loads((Path(a.dc) / "dc.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "read.md").write_text(report(res))
    print(report(res))
    return 0


def cmd_dc(a) -> int:
    r = dc_read(Path(a.dc990), Path(a.dc3300))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dc.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "dc.md").write_text(dc_report(r))
    print(dc_report(r))
    return 0


# ================================================================================================ selftest
def selftest() -> int:
    res = []

    def rec(name, cond):
        res.append((name, bool(cond)))
        print(("PASS " if cond else "FAIL ") + name)
    rec("one depth (2) at 0.95", np_outcome([0.02, 0.95, 0.03])["outcome"] == "one depth (2)")
    rec("one depth (1) at 0.97", np_outcome([0.97, 0.02, 0.01])["outcome"] == "one depth (1)")
    rec("0.904 rounds to 0.90: partial (edge)", np_outcome([0.05, 0.904, 0.046])["outcome"] == "partial")
    rec("0.906 rounds to 0.91: one depth", np_outcome([0.05, 0.906, 0.044])["outcome"] == "one depth (2)")
    rec("mixed at max 0.45", np_outcome([0.45, 0.10, 0.45])["outcome"] == "mixed")
    rec("0.496 rounds to 0.50: partial (edge)", np_outcome([0.496, 0.008, 0.496])["outcome"] == "partial")
    rec("partial at 0.70", np_outcome([0.20, 0.70, 0.10])["outcome"] == "partial")
    t1 = {m: 2.0 for m in SLOTS}
    rec("settled at a 0.10 move", settled(t1, dict(t1, S2L2A=2.10))["settled"])
    rec("settled at 0.104 (rounds to 0.10)", settled(t1, dict(t1, S2L2A=2.104))["settled"])
    rec("not settled at 0.106", not settled(t1, dict(t1, S2L2A=2.106))["settled"])
    rec("a slot missing in one window is listed, not read", settled(t1, dict(t1, BEN=None))["slots_missing"] == ["BEN"])
    ok = {"count": {"counts": True}, "settled": {"settled": True}}
    r2 = dict(ok, outcome=np_outcome([0.01, 0.98, 0.01]))
    r1 = dict(ok, outcome=np_outcome([0.98, 0.01, 0.01]))
    rp = dict(ok, outcome=np_outcome([0.30, 0.60, 0.10]))
    rec("A when both one depth 2", two_seeds(r2, r2)["letter"] == "A" and "depth 2" in two_seeds(r2, r2)["reading"])
    rec("A at depth 1 says the price set depth 2", "price's" in two_seeds(r1, r1)["reading"])
    rec("B when the depths differ", two_seeds(r2, r1)["letter"] == "B")
    rec("C when one seed is partial", two_seeds(r2, rp)["letter"] == "C")
    mv = dict(r2, settled={"settled": False})
    rec("still moving said beside A", "still moving on seed(s) 43" in two_seeds(r2, mv)["reading"])
    nc = dict(r2, count={"counts": False})
    rec("not read when a run does not count", two_seeds(r2, nc)["reading"].startswith("not read"))
    # price_zero
    L = {"steps": np.array([991, 992]), "rows": {991: {"ct": {"price": 0.0, "next": 0.0}},
                                                 992: {"ct": {"price": 0.0, "next": 0.0}}}}
    rec("price 0 on every line holds", price_zero(L)["holds"])
    L["rows"][992]["ct"]["next"] = -1e-12
    rec("control: a price of -1e-12 fails", not price_zero(L)["holds"])
    del L["rows"][992]["ct"]
    rec("control: a missing ct line fails", not price_zero(L)["holds"])
    # boot_diff on a planted difference
    g = {"n": np.full(200, 10.0), 1: np.full(200, 51.0), 2: np.full(200, 50.0), 3: np.full(200, 50.0)}
    g[3] = g[3] + np.random.default_rng(0).normal(0, 0.5, 200)
    dg = dc_group(g, 1)
    rec("DC: planted d1 - d2 = 0.1 read exactly", abs(dg["diffs"]["d1-d2"]["mean"] - 0.1) < 1e-12)
    rec("DC: d3 tied with d2 (noise only), d1 not", 3 in dg["tied_with_best"] and 1 not in dg["tied_with_best"])
    # HXNP-R (6.1.4.12)
    def mm(g, r=(0.0, 1.0, 0.0), **kw):
        return {m: {"shares": list(s), "mean": s[0] + 2 * s[1] + 3 * s[2]}
                for m, s in {"S1GRD": g, "S2L2A": r, "DEM": r, **kw}.items()}
    d1, d2, d3 = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    rec("NR: S1GRD at 1, the rest at 2: split", nr_class(mm(d1))["class"] == "split")
    rec("NR: everything at 2: one depth (2)", nr_class(mm(d2))["class"] == "one depth (2)")
    rec("NR: another modality at 1 too: other", nr_class(mm(d1, DEM=d1))["class"] == "other")
    rec("NR: another modality at 1 alone: other", nr_class(mm(d2, DEM=d1))["class"] == "other")
    rec("NR: everything at 1: other", nr_class(mm(d1, d1))["class"] == "other")
    rec("NR: S1GRD at 3: other", nr_class(mm(d3))["class"] == "other")
    rec("NR: S1GRD 0.904 at 1 rounds to 0.90: other", nr_class(mm((0.904, 0.096, 0.0)))["class"] == "other")
    rec("NR: S1GRD 0.906 at 1: split", nr_class(mm((0.906, 0.094, 0.0)))["class"] == "split")
    rec("NR: a rest modality at 0.90 at 2: other", nr_class(mm(d1, DEM=(0.1, 0.9, 0.0)))["class"] == "other")
    rec("NR: no S1GRD counted: other", nr_class({"DEM": {"shares": list(d2)}, "S2L2A": {"shares": list(d2)}})["class"] == "other")
    sl = {"settled": True}
    rec("NR: S1GRD moving 0.3 is not settled though the slots are", not nr_settled(mm((0.3, 0.7, 0.0)), mm(d2), sl)["settled"])
    rec("NR: no move is settled", nr_settled(mm(d1), mm(d1), sl)["settled"])
    q = {k: {"counts": True, "class": k, "settled": True} for k in ("split", "one depth (2)", "other")}
    s_, o_, x_ = q["split"], q["one depth (2)"], q["other"]
    for a_, b_, want in ((s_, o_, "checkpoint"), (o_, s_, "draw"), (o_, o_, "both"), (s_, s_, "either"), (x_, o_, "third"),
                         (s_, x_, "third"), (x_, x_, "third")):
        rec(f"NR reading: {a_['class']} + {b_['class']} = {want}", nr_reading(a_, b_)["letter"] == want)
    rec("NR reading: a run that does not count is not read", nr_reading(dict(s_, counts=False), o_)["letter"] is None)
    rec("NR reading: still moving is said", "still moving: NR43" in nr_reading(s_, dict(o_, settled=False))["reading"])
    # HXNP-C (6.1.4.13); n in the proportions of the mixture (S1GRD 22%)
    def mc(g, r=d2, km=d2):
        return {m: {"n": n, "shares": list(s)} for m, n, s in (("S1GRD", 22, g), ("S2L2A", 74, r), ("MAP_KUROSIWO", 4, km))}
    rec("NC: all at 2: one depth (2)", nc_class(mc(d2))["class"] == "one depth (2)")
    rec("NC: S1GRD at 1: split", nc_class(mc(d1))["class"] == "split")
    rec("NC: HX0-s43's table (S1GRD 12% and a map 35% at 3) is one depth (2)",
        nc_class(mc((0, .88, .12), km=(0, .65, .35)))["class"] == "one depth (2)")
    rec("NC: all at 1: one depth (1)", nc_class(mc(d1, d1, d1))["class"] == "one depth (1)")
    rec("NC: S1GRD half at 1: other", nc_class(mc((.5, .5, 0)))["class"] == "other")
    rec("NC: S1GRD at 3: other", nc_class(mc(d3))["class"] == "other")
    rec("NC: S1GRD 0.904 at 1 rounds to 0.90: other", nc_class(mc((.904, .096, 0)))["class"] == "other")
    rec("NC: S1GRD at 1 and the rest 80% at 2: other", nc_class(mc(d1, (0, .8, .2)))["class"] == "other")
    o2, o1, sp_, ot = "one depth (2)", "one depth (1)", "split", "other"
    for x, y, want in ((o2, o2, "goes"), (sp_, o2, "stays"), (sp_, sp_, "stays, stronger"), (o2, sp_, "stays, stronger"),
                       (o2, o1, "changes"), (o1, o1, "changes"), (ot, o2, "stays"), (sp_, ot, "stays"), (o1, sp_, "stays")):
        rec(f"NC sentence: {x} / {y}: {want}", nc_sentence(x, y)["condition"] == want)
    same = nc_late(nc_sentence(o2, o2), {42: o2, 43: o2}, {42: o2, 43: o2})
    rec("NC late: equal classes leave the sentence as it is", same["text"] == nc_sentence(o2, o2)["text"] and not same["changed_in_anneal"])
    van = nc_late(nc_sentence(o2, o2), {42: sp_, 43: o2}, {42: o2, 43: o2})
    rec("NC late: a split gone only in the anneal: 'how fast, not where' is withdrawn", "how fast" not in van["text"]
        and "changed in the anneal (seed 42: split -> one depth (2))" in van["text"] and list(van["changed_in_anneal"]) == [42])
    app = nc_late(nc_sentence(sp_, o2), {42: o2, 43: o2}, {42: sp_, 43: o2})
    rec("NC late: a split that appears in the anneal is said too", app["condition"] == "stays" and "changed in the anneal" in app["text"])

    def cq(h, v, h3="level", v3="level"):
        c = {X: {m: {"state": "level"} for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8", "HX0")}
        c["HX0"], c["V8"] = {"E1": {"state": h}, "map3": {"state": h3}}, {"E1": {"state": v}, "map3": {"state": v3}}
        return c
    rec("NC quality: split on both, gain over HX0 and V8: contradicts", nc_quality(sp_, sp_, cq("gain", "gain"))["contradicts"])
    rec("NC quality: gain over HX0 only: does not", not nc_quality(sp_, sp_, cq("gain", "level"))["contradicts"])
    rec("NC quality: gain on E1, behind on map3: does not", not nc_quality(sp_, sp_, cq("gain", "gain", "behind"))["contradicts"])
    rec("NC quality: one depth on both cannot contradict", not nc_quality(o2, o2, cq("gain", "gain"))["contradicts"])
    rec("NC quality: classes that differ carry nothing", not nc_quality(sp_, o2, cq("gain", "gain"))["contradicts"]
        and "carries nothing" in nc_quality(sp_, o2, cq("gain", "gain"))["text"])
    rec("NC quality: behind HX0 says worse", "worse than" in nc_quality(sp_, sp_, cq("behind", "level"))["text"])
    good, bad = {"passes": True, "rho": 1.0, "max_abs": 0.0}, {"passes": False, "rho": 0.2, "max_abs": 0.01}
    st_, un = {42: {"stable": True}, 43: {"stable": True}}, {42: {"stable": True}, 43: {"stable": False}}

    def cb(a="gain", o="gain", h="level", a_map="level"):
        return {X: {"E1": {"state": q}, "map3": {"state": a_map if X == "A" else q}} for X, q in
                (("A", a), ("R", o), ("V5", o), ("V8", o), ("HX0", h))}
    two, mix = {42: sp_, 43: sp_}, {42: sp_, 43: o2}
    g2, b2 = {"plateau": good, "late": good}, {"plateau": good, "late": bad}
    x = nc_bar(two, two, g2, st_, cb())
    rec("NC bar: split on both, every part holds: met, and not because of the routing", x["met"] and not x["gain_belongs_to_routing"])
    rec("NC bar: a gain over HX0 is the routing's", nc_bar(two, two, g2, st_, cb(h="gain"))["gain_belongs_to_routing"])
    x = nc_bar(two, two, b2, st_, cb())
    rec("NC bar: same class, C1 fails: not met, to Enric", not x["met"] and "goes to Enric" in x["text"])
    rec("NC bar: classes differ: not met whatever the rest", not nc_bar(mix, mix, g2, st_, cb(h="gain"))["met"])
    rec("NC bar: C2 fails on one run: not met", not nc_bar(two, two, g2, un, cb())["met"])
    rec("NC bar: the class moved in the anneal: not met", not nc_bar(two, mix, g2, st_, cb())["met"])
    rec("NC bar: level with A: not met", not nc_bar(two, two, g2, st_, cb(a="level"))["met"])
    rec("NC bar: gain over A on E1 but behind on map3: not met", not nc_bar(two, two, g2, st_, cb(a_map="behind"))["met"])
    rec("NC bar: gain over A only: not met", not nc_bar(two, two, g2, st_, cb(o="level"))["met"])
    lv, up, ze, ps = {"E1": "level", "map3": "level"}, (.004, .006), (-.001, .002), {42: (1.77, 2.02), 43: (1.77, 2.0)}
    rec("NC compute: both intervals above 0: a small loss", nc_compute(lv, {42: up, 43: up}, ps) == "fewer passes for a small loss")
    rec("NC compute: one interval reaches 0: equal quality", nc_compute(lv, {42: up, 43: ze}, ps) == "fewer passes at equal quality")
    rec("NC compute: behind on a measure", nc_compute({"E1": "level", "map3": "behind"}, {42: up, 43: ze}, ps) == "fewer passes, behind HX0")
    rec("NC compute: one seed uses as many passes", nc_compute(lv, {42: up, 43: ze}, {**ps, 43: (2.0, 2.0)}).startswith("not fewer"))
    n_ok = sum(ok for _, ok in res)
    print(f"selftest: {n_ok}/{len(res)}")
    return 0 if n_ok == len(res) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    d = sp.add_parser("dc")
    d.add_argument("--dc990", default=str(DC990))
    d.add_argument("--dc3300", default=str(RI))
    d.add_argument("--out", required=True)
    r = sp.add_parser("read")
    r.add_argument("--runs", required=True)
    r.add_argument("--joblogs", nargs="+", required=True)
    r.add_argument("--hx0", default=str(HX0))
    r.add_argument("--dc", default=None)
    r.add_argument("--out", required=True)
    n = sp.add_parser("read-nr")
    n.add_argument("--runs", required=True)
    n.add_argument("--done", required=True)
    n.add_argument("--joblogs", nargs="+", required=True)
    n.add_argument("--hx0", default=str(HX0))
    n.add_argument("--out", required=True)
    c = sp.add_parser("read-nc")
    for f in ("--runs", "--hx0-runs", "--done", "--out"):
        c.add_argument(f, required=True)
    c.add_argument("--joblogs", nargs="+", required=True)
    c.add_argument("--e1", default=None)
    c.add_argument("--units", nargs="*", default=[])
    c.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    if a.cmd == "read-nc":
        return cmd_read_nc(a)
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "read-nr":
        return cmd_read_nr(a)
    return cmd_dc(a) if a.cmd == "dc" else cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
