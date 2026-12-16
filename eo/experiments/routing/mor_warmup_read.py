#!/usr/bin/env python
"""mor-warmup's read (CPU, .venv): Paper B's arm C rerun in the MoR task mixture, read by the rule of
docs/plans/paper_c_mor_analyses.md §6.1.1 (written 2026-12-16 14:52 CET, before any warm-up run), applied as written.

    python eo/experiments/routing/mor_warmup_read.py selftest
    python eo/experiments/routing/mor_warmup_read.py read --runs '{"WU990_42": DIR, "WU990_43": DIR, ...}' \
        --e1 E1_ROOT --units DIR [DIR ...] --joblogs DIR [DIR ...] --out DIR

Inputs:
  --runs      the pulled warm-up runs: depth_shares.jsonl, train_done.json, SHA256SUMS, warm_start.json, branch.json, and
              trainer_state.json under checkpoint-3300 (the logged evals);
  --e1        E1 at 3300 (eval_checkpoint.py's per-token arrays, fp32, GTX Titan X) as <E1_ROOT>/e1_<TAG>/checkpoint-3300;
              the comparators' stored arrays are E1_STORE below;
  --units     router_pe_units.py's routed map units at 3300 (<TAG>_3300.npz; the first dir holding a tag's), for M2
              (descriptive);
  --joblogs   the jobs' logs: wucheck-<run>.json (the in-pod check), mxwu-<run>.sentinel.log.
Writes read.json and read.md. Verdicts per switch point s: C1 (WU s-42 against WU s-43), C2 (each run), gain/level/behind
over A, R, V5 and V8 on E1 and map3, "works" and "carries the learned router's claim". Descriptive beside, never a gate.

The windows are the rule's, by step, from the switch s: plateau max(990, s+1)-2970, late max(1980, s+1)-3300, anneal
2971-3300, C2's first window max(1981, s+1)-2640. (paper_b_criteria's C2 reads 1980-2640 and 2970-3300, one update more at
each start; the rule's numbers are applied, and paper_b_criteria's are reported beside.)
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

import paper_b_criteria as PB  # noqa: E402
from eo.routing import mx_classes as MX  # noqa: E402
from eo.routing import stats as ST  # noqa: E402

SLOTS = list(MX.SLOTS)
C1_RHO, C1_BAND, C2_BAND = 0.9, 0.3, 0.3
SWITCHES = (990, 1980)
SEEDS = (42, 43)

W, P3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
COMP_RUNS = {"A42": W / "mxa_m1_s42_20261208_0325", "A43": W / "mxa_m2_s43_20261208_1608",
             "R42": P3 / "mxr_m1_s42_20261208_1133", "R43": P3 / "mxr_m2_s43_20261208_2049",
             "V5": P3 / "mxv5_m2_s42_20261208_2210",
             "V842": P3 / "mxv8_m3_s42_20261215_1922", "V843": P3 / "mxv8_m3_s43_20261216_0304",
             "U242": P3 / "mxu2_m2_s42_20261208_1613", "U243": P3 / "mxu2_m3_s43_20261215_2232"}
R1, M3 = Path("/data/enric/reports/mor_mix/read1/e1_fp32"), Path("/data/enric/reports/mor_mix/m3/e1_fp32")
E1_STORE = {"A42": R1 / "e1_A42", "A43": R1 / "e1_A43", "R42": R1 / "e1_R42", "R43": R1 / "e1_R43", "V5": R1 / "e1_V5",
            "U242": R1 / "e1_U2", "V842": M3 / "e1_V8_42", "V843": M3 / "e1_V8_43", "U243": M3 / "e1_U2_43"}
# the comparators' depth shares (pulled), for "does a run land on A's table"
A_SHARES = {"A42": Path("/data/enric/reports/mor_mix/m1/runs/mxa_m1_s42_20261208_0325"),
            "A43": Path("/data/enric/reports/mor_mix/m2/runs/mxa_m2_s43_20261208_1608")}
MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
MAPS = ("pastis", "cloudsen12", "kurosiwo")
SRC_RUN = {42: "mxr_m1_s42_20261208_1133", 43: "mxr_m2_s43_20261208_2049"}


def windows(s: int) -> dict:
    return {"plateau": (max(990, s + 1), 2970), "late": (max(1980, s + 1), 3300), "anneal": (2971, 3300),
            "c2_first": (max(1981, s + 1), 2640)}


# ------------------------------------------------------------------------------------------------ the table
def table(run_dir: Path) -> dict:
    """Per update, each primary slot's mean depth from the top-1 counts (read_m2.slot_table's measure, through
    paper_b_criteria's mixture loader), the body's mean depth over every counted position, and the row_trigger lines."""
    streams, classes, steps, counts, _ = PB.load_mx_run(run_dir)
    sc, _ = PB.mx_slot_counts(streams, classes, counts)
    d = np.arange(1, sc.shape[2] + 1)
    n = sc.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        md = (sc * d).sum(2) / n
    body = counts.sum(axis=(1, 2))                       # (T, Nr) every position of every stream and class
    by_step = {}                                         # a resume appends: each step's last line, as DS.load keeps
    for line in (Path(run_dir) / "depth_shares.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "header" in r or "step" not in r:
            continue
        by_step[int(r["step"])] = r.get("row_trigger")
    trig = [by_step[int(x)] for x in steps]
    return {"steps": steps, "md": md, "n": n, "body": body, "trig": trig, "sc": sc}


def win_table(t: dict, a: int, b: int) -> dict:
    sel = (t["steps"] >= a) & (t["steps"] <= b)
    out = {}
    for k, m in enumerate(SLOTS):
        ok = sel & (t["n"][:, k] > 0)
        out[m] = float(t["md"][ok, k].mean()) if ok.any() else None
    return out


def per_update(t: dict, k: int, a: int, b: int) -> np.ndarray:
    sel = (t["steps"] >= a) & (t["steps"] <= b) & (t["n"][:, k] > 0)
    return t["md"][sel, k]


def c1_pair(ta: dict, tb: dict) -> dict:
    """rho >= 0.9 and every |d| <= 0.3 over the nine slots; exact permutation p and mean |d| beside."""
    if any(ta[m] is None or tb[m] is None for m in SLOTS):
        return {"passes": False, "why": "a slot with no positions in the window"}
    a = [ta[m] for m in SLOTS]
    b = [tb[m] for m in SLOTS]
    dl = np.subtract(a, b)
    rho = float(ST.spearman(a, b))
    mx = float(np.max(np.abs(dl)))
    return {"rho": rho, "p_exact": float(ST.exact_p(a, b)), "max_abs": mx, "mean_abs": float(np.abs(dl).mean()),
            "argmax": SLOTS[int(np.argmax(np.abs(dl)))], "delta": dict(zip(SLOTS, map(float, dl))),
            "passes": bool(rho >= C1_RHO - 1e-12 and mx <= C1_BAND + 1e-12)}


def c2_run(t: dict, s: int) -> dict:
    w = windows(s)
    out = {m: PB._c2_interval(per_update(t, k, *w["c2_first"]), per_update(t, k, *w["anneal"]))
           for k, m in enumerate(SLOTS)}
    out_pb = {m: PB._c2_interval(per_update(t, k, max(PB.C2_A[0], s + 1), PB.C2_A[1]), per_update(t, k, *PB.C2_B))
              for k, m in enumerate(SLOTS)}
    st = [out[m]["state"] for m in SLOTS]
    return {"slots": out, "stable": all(x == "stable" for x in st),
            "verdict": "stable" if all(x == "stable" for x in st) else "unstable" if "unstable" in st else "undetermined",
            "beside_paper_b_criteria_windows": {m: out_pb[m].get("state") for m in SLOTS}}


# ------------------------------------------------------------------------------------------------ E1 and map3
def e1_load(d: Path):
    d = Path(d) / "checkpoint-3300"
    z = np.load(d / "tokens_router.npz")
    m = json.loads((d / "metrics.json").read_text())
    lm = z["label_mod"].astype(np.int64)
    ce = z["ce"].astype(np.float64)
    img = lm > 0
    return {"s": (ce * img).sum(1), "n": img.sum(1), "rows": np.load(d / "eval_rows.npy"), "precision": m.get("precision"),
            "e1": float((ce * img).sum() / img.sum())}


def e1_paired(x: dict, y: dict, seed=0) -> dict:
    assert np.array_equal(x["rows"], y["rows"]) and np.array_equal(x["n"], y["n"]), "E1: not the same rows"
    d = x["s"] - y["s"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (2000, len(d)))
    bs = d[idx].sum(1) / x["n"][idx].sum(1)
    return {"diff": float(d.sum() / x["n"].sum()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


def logged(run_dir: Path, c: int) -> dict | None:
    """The logged eval losses at step c (mor_ma4d_kv.logged's reading, all saves' trainer states searched)."""
    for st in sorted(Path(run_dir).glob("checkpoint-*/trainer_state.json"), key=lambda p: -int(p.parent.name.split("-")[1])):
        out = {}
        for e in json.loads(st.read_text())["log_history"]:
            if e.get("step") == c:
                out.update({k[5:-5]: v for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")})
        if out:
            return out
    return None


def map3(lg: dict) -> float:
    return float(np.mean([lg[t] for t in MAPS]))


# ------------------------------------------------------------------------------------------------ the verdicts
def gaps(meas: dict) -> dict:
    """gap_X(m) = |X43 - X42| for A, R, V8; V5's = the max of the three, per measure."""
    g = {}
    for m in ("E1", "map3"):
        g[m] = {X: abs(meas[f"{X}43"][m] - meas[f"{X}42"][m]) for X in ("A", "R", "V8")}
        g[m]["V5"] = max(g[m].values())
    return g


def compare(wu: dict, meas: dict, gp: dict, X: str, m: str) -> dict:
    """gain: WU_k - X_k < -gap for both seeds; behind: > +gap for both; level otherwise. Equality at 4 decimals does not
    pass (the margin is rounded to 4 decimals and must be strictly beyond 0)."""
    d = {k: wu[k][m] - (meas["V5"][m] if X == "V5" else meas[f"{X}{k}"][m]) for k in SEEDS}
    g = gp[m][X]
    gain = all(round(d[k] + g, 4) < 0 for k in SEEDS)
    behind = all(round(d[k] - g, 4) > 0 for k in SEEDS)
    return {"d": d, "gap": g, "state": "gain" if gain else "behind" if behind else "level",
            "seed_mean_d": float(np.mean(list(d.values())))}


def verdict_s(c1: dict, c2: dict, cmp: dict) -> dict:
    c1p = c1["plateau"].get("passes", False) and c1["late"].get("passes", False)
    c2p = all(c2[k]["stable"] for k in SEEDS)
    A = {m: cmp["A"][m]["state"] for m in ("E1", "map3")}
    over_a = any(A[m] == "gain" and A[o] != "behind" for m, o in (("E1", "map3"), ("map3", "E1")))
    works = bool(c1p and c2p and over_a)
    claim = bool(works and any(cmp[X][m]["state"] == "gain" for X in ("R", "V5", "V8") for m in ("E1", "map3")))
    return {"C1_verdict": "pass on two seeds" if c1p else "fail", "C2_verdict": "pass" if c2p else "fail", "over_A": A,
            "gain_over_A_without_behind": over_a, "works": works, "carries_claim": claim}


# ------------------------------------------------------------------------------------------------ counting
def counts_ok(tag: str, run_dir: Path, joblogs, s: int, seed: int, t: dict) -> dict:
    rd = Path(run_dir)
    chk = {}
    ws = rd / "warm_start.json"
    br = rd / "branch.json"
    chk["warm_records"] = ws.exists() and br.exists() and SRC_RUN[seed] in ws.read_text() and f"checkpoint-{s}" in ws.read_text()
    run = rd.name
    wc = [Path(j) / f"wucheck-{run}.json" for j in joblogs if (Path(j) / f"wucheck-{run}.json").exists()]
    chk["in_pod_check"] = bool(wc) and _check_passed(wc[0])
    sl = [Path(j) / f"mxwu-{run}.sentinel.log" for j in joblogs if (Path(j) / f"mxwu-{run}.sentinel.log").exists()]
    chk["sentinel_never_stopped"] = not (rd / "sentinel_stop.json").exists() and not any(
        " STOP" in ln for p in sl for ln in p.read_text().splitlines())
    chk["done_and_sums"] = (rd / "train_done.json").exists() and (rd / "SHA256SUMS").exists()
    lg = []
    for st in sorted(rd.glob("checkpoint-*/trainer_state.json"), key=lambda p: -int(p.parent.name.split("-")[1]))[:1]:
        h = json.loads(st.read_text())
        chk["global_step_3300"] = h.get("global_step") == 3300
        for e in h["log_history"]:
            if e.get("step", 0) > s:
                lg += [v for k, v in e.items() if k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))]
    chk["finite"] = bool(lg) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in lg)
    st = t["steps"]
    chk["depth_shares_span"] = bool(len(st) and int(st[0]) == s + 1 and int(st[-1]) == 3300
                                    and len(st) == 3300 - s and all(x is not None for x in t["trig"]))
    chk.setdefault("global_step_3300", False)
    return {"checks": chk, "counts": all(chk.values())}


def _check_passed(p: Path) -> bool:
    try:
        j = json.loads(p.read_text())
    except Exception:
        return False
    if isinstance(j, dict) and "passes" in j:
        return bool(j["passes"])
    rs = j.get("results", j) if isinstance(j, dict) else j
    return bool(rs) and all(r.get("ok") for r in rs)


# ------------------------------------------------------------------------------------------------ descriptive
def first_updates(t: dict, s: int, n=50) -> dict:
    sel = (t["steps"] > s) & (t["steps"] <= s + n)
    b = t["body"][sel]
    sh = b / b.sum(1, keepdims=True)
    return {"steps": [int(x) for x in t["steps"][sel]], "shares_d1_d2_d3": np.round(sh, 4).tolist(),
            "mean_depth": np.round((sh * np.arange(1, sh.shape[1] + 1)).sum(1), 4).tolist()}


def trajectory(t: dict, s: int) -> dict:
    out, a = {}, s + 1
    while a <= 3300:
        b = min(a + 329, 3300)
        out[f"{a}-{b}"] = win_table(t, a, b)
        a = b + 1
    return out


def body_mean(t: dict, a: int, b: int) -> float:
    sel = (t["steps"] >= a) & (t["steps"] <= b)
    sh = t["body"][sel] / t["body"][sel].sum(1, keepdims=True)
    return float((sh * np.arange(1, sh.shape[1] + 1)).sum(1).mean())


def ties(t: dict, s: int) -> dict | None:
    """B0's ring read per slot in the late window (read_p2.ring_slots, the workstation's P2 reader), if importable."""
    try:
        sys.path.insert(0, "/data/enric/rcp_mormx/p2")
        import read_p2 as P2
    except Exception as e:                                   # descriptive only
        return {"unavailable": repr(e)}
    old = P2.WIN
    try:
        P2.WIN = windows(s)["late"]
        r = P2.ring_slots(SLOTS, t["steps"], t["sc"])
    finally:
        P2.WIN = old
    return {m: {"rings": r[m].get("rings"), "state": r[m].get("state"), "n_updates": r[m].get("n_updates")} for m in SLOTS}


def m2_units(units_dirs, tag: str):
    """routed per-row map CE at 3300 (router_pe_units.py; the first of units_dirs that holds the tag's unit), or M-A4c's
    stored unit for the comparators."""
    for d in (units_dirs or []):
        p = Path(d) / f"{tag}_3300.npz"
        if p.exists():
            with np.load(p) as z:
                return {s: (z[f"{s}_ce"].astype(np.float64).mean(1), z[f"{s}_mapids"]) for s in MAPS}
    q = MA4C / f"{tag}_3300.npz"
    if q.exists():
        with np.load(q) as z:
            return {s: (z[f"{s}_ce"][0].astype(np.float64).mean(1), z[f"{s}_mapids"]) for s in MAPS}
    return None


def boot(x, seed=0, n=10000):
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for k in range(0, n, 500):
        idx = rng.integers(0, len(x), size=(min(500, n - k), len(x)))
        means[k:k + idx.shape[0]] = x[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


# ------------------------------------------------------------------------------------------------ read
def read(a) -> int:
    runs = {k: Path(v) for k, v in json.loads(a.runs).items()}
    want = [f"WU{s}_{k}" for s in SWITCHES for k in SEEDS]
    res = {"rule": "docs/plans/paper_c_mor_analyses.md §6.1.1 (2026-12-16 14:52 CET)", "read_at": time.strftime("%F %T %Z"),
           "runs": {k: str(v) for k, v in runs.items()}, "counts": {}, "verdict": {}, "descriptive": {}}
    T = {}
    for tag in want:
        if tag not in runs:
            res["counts"][tag] = {"counts": False, "why": "not given"}
            continue
        s, k = int(tag[2:].split("_")[0]), int(tag.split("_")[1])
        T[tag] = table(runs[tag])
        res["counts"][tag] = counts_ok(tag, runs[tag], a.joblogs, s, k, T[tag])
    # measures
    meas = {}
    e1 = {X: e1_load(d) for X, d in E1_STORE.items()}
    for tag in want:
        p = Path(a.e1) / f"e1_{tag}"
        if (p / "checkpoint-3300" / "metrics.json").exists():
            e1[tag] = e1_load(p)
    prec = {X: v["precision"] for X, v in e1.items()}
    res["e1_precision"] = prec
    for X in list(COMP_RUNS) + [t for t in want if t in runs]:
        rd = COMP_RUNS.get(X, runs.get(X))
        lg = logged(rd, 3300)
        meas[X] = {"E1": e1[X]["e1"] if X in e1 else None, "map3": map3(lg) if lg else None,
                   "single_logged": lg.get("single") if lg else None}
    res["measures"] = meas
    gp = gaps(meas)
    res["gaps"] = gp
    for s in SWITCHES:
        tags = {k: f"WU{s}_{k}" for k in SEEDS}
        if not all(res["counts"].get(t, {}).get("counts") for t in tags.values()):
            res["verdict"][s] = {"read": False, "why": "a run does not count: " + ", ".join(
                f"{t} {res['counts'].get(t)}" for t in tags.values() if not res["counts"].get(t, {}).get("counts"))}
            continue
        if not all(meas[t]["E1"] is not None and meas[t]["map3"] is not None for t in tags.values()):
            res["verdict"][s] = {"read": False, "why": "E1 or map3 missing"}
            continue
        w = windows(s)
        tb = {k: {wn: win_table(T[tags[k]], *w[wn]) for wn in ("plateau", "late")} for k in SEEDS}
        c1 = {wn: c1_pair(tb[42][wn], tb[43][wn]) for wn in ("plateau", "late")}
        c2 = {k: c2_run(T[tags[k]], s) for k in SEEDS}
        wu = {k: meas[tags[k]] for k in SEEDS}
        cmp = {X: {m: compare(wu, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8")}
        paired = {f"{tags[k]} - {X if X == 'V5' else X + str(k)}": e1_paired(e1[tags[k]], e1[X if X == "V5" else f"{X}{k}"])
                  for k in SEEDS for X in ("A", "R", "V5", "V8", "U2")}
        res["verdict"][s] = {"read": True, "windows": w, "tables": tb, "C1": c1, "C2": c2, "compare": cmp,
                             "e1_paired": paired, **verdict_s(c1, c2, cmp)}
        # descriptive
        dsc = {}
        dsc["U2"] = {k: {m: wu[k][m] - meas[f"U2{k}"][m] for m in ("E1", "map3")} for k in SEEDS}
        cost = {}
        first_eval = s + 165
        for k in SEEDS:
            lw, lr = logged(runs[tags[k]], first_eval), logged(COMP_RUNS[f"R{k}"], first_eval)
            if lw and lr:
                cost[k] = {"step": first_eval, "single": lw["single"] - lr["single"], "map3": map3(lw) - map3(lr)}
        gR_single = abs(meas["R43"]["single_logged"] - meas["R42"]["single_logged"])
        dsc["switch_cost"] = {"vs_source_R": cost, "gap_R_3300": {"single": gR_single, "map3": gp["map3"]["R"]}}
        dsc["first_50"] = {k: first_updates(T[tags[k]], s) for k in SEEDS}
        dsc["trajectory"] = {k: trajectory(T[tags[k]], s) for k in SEEDS}
        At = {X: table(A_SHARES[X]) for X in A_SHARES if (A_SHARES[X] / "depth_shares.jsonl").exists()}
        dsc["lands_on_A"] = {f"{tags[k]} vs {X}": c1_pair(tb[k]["late"], win_table(At[X], *w["late"]))
                             for k in SEEDS for X in At}
        dsc["ties_late"] = {k: ties(T[tags[k]], s) for k in SEEDS}
        diff_slots = [m for m in SLOTS if abs(c1["late"].get("delta", {}).get(m, 0)) > C1_BAND]
        dsc["differing_slots_late"] = diff_slots
        dsc["body_mean_depth_late"] = {k: body_mean(T[tags[k]], *w["late"]) for k in SEEDS}
        dsc["row_trigger"] = {k: {"lines": len(T[tags[k]]["trig"]),
                                  "triggered_microbatches": int(sum(x[0] for x in T[tags[k]]["trig"] if x)),
                                  "microbatches": int(sum(x[1] for x in T[tags[k]]["trig"] if x))} for k in SEEDS}
        m2 = {}
        for k in SEEDS:
            u = m2_units(a.units, tags[k])
            for X in (f"A{k}", f"R{k}"):
                v = m2_units(a.units, X)
                if u is None or v is None:
                    continue
                for st in MAPS:
                    assert np.array_equal(u[st][1], v[st][1]), f"M2 {tags[k]} vs {X} {st}: not the same rows"
                    m2[f"{tags[k]} - {X} {st}"] = boot(u[st][0] - v[st][0])
        dsc["M2"] = m2
        res["descriptive"][s] = dsc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    md = report(res)
    (out / "read.md").write_text(md)
    print(md)
    return 0


def report(res: dict) -> str:
    L = [f"# mor-warmup read ({res['read_at']}); rule {res['rule']}", ""]
    L.append("## Counting")
    for t, c in res["counts"].items():
        L.append(f"- {t}: {'counts' if c.get('counts') else 'DOES NOT COUNT'} {c.get('checks', c.get('why'))}")
    L.append("\n## Measures at 3300 (E1 fp32 Titan X; map3 logged)")
    L.append("| run | E1 | map3 | single (logged) |\n|---|---|---|---|")
    for X, v in res["measures"].items():
        f = lambda x: "-" if x is None else f"{x:.4f}"
        L.append(f"| {X} | {f(v['E1'])} | {f(v['map3'])} | {f(v['single_logged'])} |")
    L.append("\nGaps: " + json.dumps({m: {X: round(g, 4) for X, g in v.items()} for m, v in res["gaps"].items()}))
    for s, v in res["verdict"].items():
        L.append(f"\n## Switch {s}")
        if not v.get("read"):
            L.append(f"NOT READ: {v.get('why')}")
            continue
        for wn in ("plateau", "late"):
            c = v["C1"][wn]
            L.append(f"- C1 {wn} {v['windows'][wn]}: rho {c.get('rho', float('nan')):+.3f} (p {c.get('p_exact', float('nan')):.4f}), "
                     f"max|d| {c.get('max_abs', float('nan')):.3f} ({c.get('argmax')}), mean|d| {c.get('mean_abs', float('nan')):.3f} -> "
                     f"{'passes' if c.get('passes') else 'fails'}")
        for k, c in v["C2"].items():
            L.append(f"- C2 s{k}: {c['verdict']}; " + "  ".join(
                f"{m} {c['slots'][m].get('diff', float('nan')):+.3f} [{c['slots'][m].get('lo', float('nan')):+.3f}, "
                f"{c['slots'][m].get('hi', float('nan')):+.3f}] {c['slots'][m]['state'][0].upper()}" for m in SLOTS))
        for X, cm in v["compare"].items():
            L.append(f"- vs {X}: " + "; ".join(
                f"{m} {cm[m]['state']} (d42 {cm[m]['d'][42]:+.4f}, d43 {cm[m]['d'][43]:+.4f}, gap {cm[m]['gap']:.4f})"
                for m in ("E1", "map3")))
        L.append(f"- **Verdict at {s}: C1 {v['C1_verdict']}; C2 {v['C2_verdict']}; over A {v['over_A']}; works: {v['works']}; "
                 f"carries the learned router's claim: {v['carries_claim']}**")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ selftest
def selftest() -> int:
    ok = []

    def rec(name, cond):
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name)

    meas = {"A42": {"E1": 5.6518, "map3": 3.0}, "A43": {"E1": 5.6593, "map3": 3.0078},
            "R42": {"E1": 5.6681, "map3": 3.01}, "R43": {"E1": 5.6851, "map3": 3.02},
            "V842": {"E1": 5.6184, "map3": 2.99}, "V843": {"E1": 5.6355, "map3": 2.995}, "V5": {"E1": 5.6933, "map3": 3.05}}
    gp = gaps(meas)
    rec("gap_A on E1 = 0.0075", abs(gp["E1"]["A"] - 0.0075) < 1e-9)
    rec("gap_V5 = max of A, R, V8", gp["E1"]["V5"] == max(gp["E1"]["A"], gp["E1"]["R"], gp["E1"]["V8"]))
    g = gp["E1"]["A"]
    wu = {42: {"E1": 5.6518 - g - 0.0002, "map3": 3.0}, 43: {"E1": 5.6593 - g - 0.0002, "map3": 3.0078}}
    rec("gain over A on E1 beyond the gap", compare(wu, meas, gp, "A", "E1")["state"] == "gain")
    rec("map3 equal to A: level", compare(wu, meas, gp, "A", "map3")["state"] == "level")
    wu_edge = {42: {"E1": 5.6518 - g, "map3": 3.0}, 43: {"E1": 5.6593 - g, "map3": 3.0078}}
    rec("control: exactly the gap (equal at 4 decimals) is not a gain", compare(wu_edge, meas, gp, "A", "E1")["state"] == "level")
    wu_one = {42: {"E1": 5.6518 - g - 0.001, "map3": 3.0}, 43: {"E1": 5.6593, "map3": 3.0078}}
    rec("control: a gain on one seed only is level", compare(wu_one, meas, gp, "A", "E1")["state"] == "level")
    wu_b = {42: {"E1": 5.6518 + g + 0.001, "map3": 3.0}, 43: {"E1": 5.6593 + g + 0.001, "map3": 3.0078}}
    rec("behind A beyond the gap on both seeds", compare(wu_b, meas, gp, "A", "E1")["state"] == "behind")
    rec("V5's one seed serves both", compare(wu, meas, gp, "V5", "E1")["d"][43] == wu[43]["E1"] - meas["V5"]["E1"])
    # C1 on synthetic tables
    ta = dict(zip(SLOTS, np.linspace(1.2, 2.8, 9)))
    tb = {m: v + 0.05 for m, v in ta.items()}
    rec("C1: a shifted-by-0.05 table passes", c1_pair(ta, tb)["passes"])
    tc = {m: ta[SLOTS[(i + 1) % 9]] for i, m in enumerate(SLOTS)}
    rec("control: slot labels rotated fails C1", not c1_pair(ta, tc)["passes"])
    td = dict(tb)
    td[SLOTS[0]] = ta[SLOTS[0]] + 0.31
    rec("control: one slot 0.31 off fails C1 (rho may hold)", not c1_pair(ta, td)["passes"])
    # verdict logic
    c1p = {"plateau": {"passes": True}, "late": {"passes": True}}
    c2p = {42: {"stable": True}, 43: {"stable": True}}
    mk = lambda st: {"E1": {"state": st[0]}, "map3": {"state": st[1]}}
    cmp = {"A": mk(("gain", "level")), "R": mk(("level", "level")), "V5": mk(("level", "level")), "V8": mk(("behind", "behind"))}
    v = verdict_s(c1p, c2p, cmp)
    rec("works: gain on E1, level on map3; no claim without a gain over R/V5/V8", v["works"] and not v["carries_claim"])
    cmp["A"] = mk(("gain", "behind"))
    rec("control: gain on E1 but behind on map3 does not work", not verdict_s(c1p, c2p, cmp)["works"])
    cmp["A"] = mk(("gain", "gain")); cmp["R"] = mk(("level", "gain"))
    v = verdict_s(c1p, c2p, cmp)
    rec("carries the claim with a gain over R on map3", v["works"] and v["carries_claim"])
    rec("control: C2 unstable on one run fails", not verdict_s(c1p, {42: {"stable": True}, 43: {"stable": False}}, cmp)["works"])
    # C2 on synthetic per-update series through the real interval
    t = {"steps": np.arange(991, 3301), "n": np.ones((2310, 9)), "md": np.full((2310, 9), 2.0)}
    rng = np.random.default_rng(0)
    t["md"] = t["md"] + rng.normal(0, 0.05, t["md"].shape)
    rec("C2: a flat series is stable on every slot", c2_run(t, 990)["stable"])
    t2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()}
    t2["md"][t2["steps"] >= 2971, 3] += 0.6
    r2 = c2_run(t2, 990)
    rec("control: a 0.6 step in the anneal is unstable on that slot", r2["slots"][SLOTS[3]]["state"] == "unstable" and not r2["stable"])
    rec("windows at 1980: plateau and C2 start at the switch + 1",
        windows(1980)["plateau"] == (1981, 2970) and windows(1980)["c2_first"] == (1981, 2640) and windows(990)["c2_first"] == (1981, 2640))
    # E1 pairing on the stored arrays, if present: A43 - A42 reproduces Read-1's +0.0075
    if all((E1_STORE[X] / "checkpoint-3300" / "metrics.json").exists() for X in ("A42", "A43")):
        p = e1_paired(e1_load(E1_STORE["A43"]), e1_load(E1_STORE["A42"]))
        rec(f"E1: A43 - A42 = {p['diff']:+.4f} reproduces Read-1's +0.0075", round(p["diff"], 4) == 0.0075)
    print(f"{sum(ok)} of {len(ok)} pass")
    return 0 if all(ok) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("read")
    r.add_argument("--runs", required=True)
    r.add_argument("--e1", required=True)
    r.add_argument("--units", nargs="+", default=[])
    r.add_argument("--joblogs", nargs="+", default=[])
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    return selftest() if a.cmd == "selftest" else read(a)


if __name__ == "__main__":
    sys.exit(main())
