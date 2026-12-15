"""router-ctxbias's read (CPU): the rule of notes/router-ctxbias.md §3 (written 2026-12-15 18:50 CET, before any run),
applied as written. Called by `router_ctx_units.py read --units DIR [DIR ...] --runs JSON --out DIR`.

--runs: {"C42": pulled run dir, "CD42": ..., "C43": ..., "CD43": ...} (the seed-43 pair only if it ran). A pulled run
dir holds checkpoint-1980/ and checkpoint-3300/ trainer_state.json and depth_shares.jsonl (pull_cb.sh's layout).
--units: dirs holding the C/CD/U2/A42-check units (router_ctx_units.py run); A42/A43/R42/R43 come from M-A4c's stored
units (arm 0), K42/K43 from M-A4d's.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import mor_ma4d_kv as K

MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
MA4D = Path("/data/enric/reports/paper_c/mor_meeting/ma4d/units")
SAVES = (1980, 3300)
TASKS4 = ("ben", "pastis", "cloudsen12", "kurosiwo")
MAP3 = ("pastis", "cloudsen12", "kurosiwo")
PRIMARY = ("single", "map3")
REF_RUNS = {"A42": "/data/enric/runs/mor_ma1_weights/mxa_m1_s42_20261208_0325",
            "A43": "/data/enric/runs/mor_ma1_weights/mxa_m2_s43_20261208_1608",
            "R42": "/data/enric/runs/pretrain/phase3/mxr_m1_s42_20261208_1133",
            "R43": "/data/enric/runs/pretrain/phase3/mxr_m2_s43_20261208_2049",
            "U2": "/data/enric/runs/pretrain/phase3/mxu2_m2_s42_20261208_1613",
            "K42": "/data/enric/runs/pretrain/phase3/mxk_kv_s42_20261213_1704",
            "K43": "/data/enric/runs/pretrain/phase3/mxk_kv_s43_20261213_1726"}
REF_SHARES = {"A42": "/data/enric/reports/mor_mix/m1/runs/mxa_m1_s42_20261208_0325/depth_shares.jsonl",
              "A43": "/data/enric/reports/mor_mix/m2/runs/mxa_m2_s43_20261208_1608/depth_shares.jsonl"}
EQUAL_COMPUTE = 2.05
TAU_END = 0.05


def measures(lg):
    """single, map3 (primaries), pooled-4, temporal, ben (beside) from a save's logged eval losses."""
    return {"single": float(lg["single"]), "map3": float(np.mean([lg[t] for t in MAP3])),
            "pooled4": float(np.mean([lg[t] for t in TASKS4])), "temporal": float(lg["temporal"]), "ben": float(lg["ben"])}


def logged(run_dir, c):
    out = K.logged(run_dir, c)
    if out is None:
        raise SystemExit(f"{run_dir}: no logged eval losses at {c}")
    return out


def unit(dirs, tag, c, s, suffix=""):
    for d in dirs:
        p = Path(d) / f"{tag}_{c}{suffix}.npz"
        if p.exists():
            with np.load(p) as z:
                return {k: z[f"{s}_{k}"] for k in ("ce", "dq", "dsrc", "mapids")}
    if suffix:
        return None
    p = MA4C / f"{tag}_{c}.npz"
    if p.exists():
        with np.load(p) as z:
            return {"ce": z[f"{s}_ce"][0], "dq": None, "dsrc": None, "mapids": z[f"{s}_mapids"]}
    p = MA4D / f"{tag}_{c}.npz"
    if p.exists():
        with np.load(p) as z:
            return {k: z[f"{s}_{k}"] for k in ("ce", "dq", "dsrc", "mapids")}
    return None


def shares(path, last):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    head = next(r["header"] for r in rows if "header" in r)
    rows = [r for r in rows if "counts" in r][-last:]
    cnt = np.sum([np.asarray(r["counts"], dtype=np.int64) for r in rows], axis=0)
    return head["classes"], cnt, [r["step"] for r in rows]


def mean_depth(path, last=33):
    cls, cnt, steps = shares(path, last)
    d = np.arange(1, cnt.shape[1] + 1)
    nonpad = np.array([not c.endswith("/pad") for c in cls])
    return {"all": float((cnt * d).sum() / cnt.sum()), "non_pad": float((cnt[nonpad] * d).sum() / cnt[nonpad].sum()),
            "share": (cnt.sum(0) / cnt.sum()).tolist(), "steps": [steps[0], steps[-1]]}


def table_share(path):
    _, cnt, _ = shares(path, 1)
    return float(cnt.max(1).sum() / cnt.sum())


def read(a):
    runs = json.loads(Path(a.runs).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in (42, 43) if f"C{s}" in runs]
    assert 42 in seeds and f"CD42" in runs, "the read needs C42 and CD42"
    for s in seeds:
        assert f"CD{s}" in runs, f"C{s} without CD{s}: the rule runs them as a pair"
    res = {"rule": "notes/router-ctxbias.md §3 (2026-12-15 18:50 CET)", "seeds": seeds, "runs": runs}
    # ---------------------------------------------------------------- validity
    val = {}
    for m, d in runs.items():
        d = Path(d)
        td = d / "train_done.json"
        fin = all(np.isfinite(v) for c in SAVES for v in logged(d, c).values())
        val[m] = {"train_done": td.exists(), "sha256sums": (d / "SHA256SUMS").exists(), "logged_finite": fin,
                  "sentinel_stop": (d / "sentinel_stop.json").exists()}
        val[m]["counts"] = val[m]["train_done"] and val[m]["sha256sums"] and fin and not val[m]["sentinel_stop"]
    res["validity"] = val
    # ---------------------------------------------------------------- M1
    M = {}
    for m, d in list(REF_RUNS.items()) + list(runs.items()):
        M[m] = {c: measures(logged(d, c)) for c in SAVES}
    res["M1"] = M
    gap = {c: {k: abs(M["A42"][c][k] - M["A43"][c][k]) for k in M["A42"][c]} for c in SAVES}
    gapR = {c: {k: abs(M["R42"][c][k] - M["R43"][c][k]) for k in M["R42"][c]} for c in SAVES}
    gapK = {c: {k: abs(M["K42"][c][k] - M["K43"][c][k]) for k in M["K42"][c]} for c in SAVES}
    res["gaps"] = {"A": gap, "R": gapR, "K": gapK}

    def beats(x, y, k):
        """x beats y on measure k: x - y < -(noise unit) at 3300 and at 1980."""
        ref = y.rstrip("0123456789")
        ds = {c: M[x][c][k] - M[y][c][k] for c in SAVES}
        u = {c: (max(gap[c][k], gapR[c][k]) if ref == "R" else max(gap[c][k], gapK[c][k]) if ref == "K" else gap[c][k])
             for c in SAVES}
        return all(ds[c] < -u[c] for c in SAVES), {str(c): round(ds[c], 5) for c in SAVES}, {str(c): round(u[c], 5) for c in SAVES}

    comp = {}
    for s in seeds:
        for x in (f"C{s}", f"CD{s}"):
            for y in (f"A{s}", f"R{s}", "U2", f"K{s}") + ((f"CD{s}",) if x.startswith("C") and not x.startswith("CD") else ()):
                for k in PRIMARY + ("pooled4", "temporal"):
                    if y == "U2" and k == "pooled4":
                        continue                                  # U2's BEN leak (rule 3.2)
                    b, d, u = beats(x, y, k)
                    comp[f"{x}-{y}:{k}"] = {"beats": b, "d": d, "unit": u}
    res["M1_comparisons"] = comp
    # screen (3.5): C42 at 3300
    sc = {}
    for k in PRIMARY:
        c42 = M["C42"][3300][k]
        g = gap[3300][k]
        r4 = lambda v: round(v, 4)
        vsU = r4(c42) < r4(M["U2"][3300][k] - g)
        vsA = r4(c42) < r4((M["A42"][3300][k] + M["A43"][3300][k]) / 2 - g)
        vsR = r4(c42) < r4((M["R42"][3300][k] + M["R43"][3300][k]) / 2 - max(g, gapR[3300][k]))
        sc[k] = {"C42": c42, "vsU2": vsU, "vsA": vsA, "vsR": vsR}
    res["screen"] = {"per_measure": sc, "pass": any(v["vsU2"] or (v["vsA"] and v["vsR"]) for v in sc.values())}
    # ---------------------------------------------------------------- M2
    dirs = a.units
    M2 = {}
    for t in K.SETS:
        T = {}
        rows = {}
        for c in SAVES:
            for m in ["A42", "A43", "R42", "R43", "K42", "K43", "U2"] + [f"{p}{s}" for s in seeds for p in ("C", "CD")]:
                u = unit(dirs, m, c, t)
                if u is not None:
                    rows[m, c] = u
        ref_ids = rows["A42", 3300]["mapids"]
        for (m, c), u in rows.items():
            assert np.array_equal(u["mapids"], ref_ids), f"{m} {c} {t}: map ids differ from A42's"
        ce = {k: v["ce"].astype(np.float64).mean(1) for k, v in rows.items()}
        for c in SAVES:
            e = {"mean": {m: float(ce[m, c2].mean()) for (m, c2) in ce if c2 == c}}
            e["gap_A"] = abs(e["mean"]["A42"] - e["mean"]["A43"])
            e["gap_R"] = abs(e["mean"]["R42"] - e["mean"]["R43"])
            for s in seeds:
                for y in (f"A{s}", f"R{s}", f"K{s}", "U2", f"CD{s}"):
                    if (y, c) in ce and (f"C{s}", c) in ce:
                        e[f"C{s}-{y}"] = K.boot(ce[f"C{s}", c] - ce[y, c])
                    if y != f"CD{s}" and (y, c) in ce and (f"CD{s}", c) in ce:
                        e[f"CD{s}-{y}"] = K.boot(ce[f"CD{s}", c] - ce[y, c])
            T[c] = e
        v = {}
        for y, gk in (("A", "gap_A"), ("K", "gap_A"), ("CD", "gap_A"), ("U2", "gap_A"), ("R", "R")):
            keys = [(c, f"C{s}-{y if y == 'U2' else y + str(s)}") for c in SAVES for s in seeds]
            if not all(k in T[c] for c, k in keys):
                v[f"C-{y}"] = "not read (missing units)"
                continue
            gaps = [max(T[c]["gap_A"], T[c]["gap_R"]) if gk == "R" else T[c]["gap_A"] for c, _ in keys]
            v[f"C-{y}"] = K.verdict([T[c][k] for c, k in keys], gaps)
        for y in ("A", "U2"):
            keys = [(c, f"CD{s}-{y if y == 'U2' else y + str(s)}") for c in SAVES for s in seeds]
            if all(k in T[c] for c, k in keys):
                v[f"CD-{y}"] = K.verdict([T[c][k] for c, k in keys], [T[c]["gap_A"] for c, _ in keys])
        M2[t] = {"saves": {str(c): T[c] for c in SAVES}, "verdict": v}
        # descriptive: the train/eval gap (soft forward at tau_end against hard) and the allocation
        tg = {}
        for s in seeds:
            for p in ("C", "CD"):
                soft = unit(dirs, f"{p}{s}", 3300, t, suffix=f"_tau{TAU_END:g}")
                if soft is not None and (f"{p}{s}", 3300) in ce:
                    tg[f"{p}{s}"] = float(soft["ce"].astype(np.float64).mean(1).mean() - ce[f"{p}{s}", 3300].mean())
        M2[t]["train_eval_gap_soft_minus_hard"] = tg
        al = {}
        for (m, c), u in rows.items():
            if c == 3300 and u["dq"] is not None:
                al[m] = {"query_mean_depth": float(u["dq"].mean()), "source_mean_depth": float(u["dsrc"].mean()),
                         "source_minus_query": float(u["dsrc"].mean() - u["dq"].mean())}
        M2[t]["allocation_3300"] = al
    res["M2"] = M2
    caveat = any(abs(g) > M2[t]["saves"]["3300"]["gap_A"] for t in K.SETS
                 for g in M2[t]["train_eval_gap_soft_minus_hard"].values())
    res["train_eval_caveat"] = caveat
    # ---------------------------------------------------------------- compute and table share
    dep = {}
    for m, d in runs.items():
        p = Path(d) / "depth_shares.jsonl"
        dep[m] = {**mean_depth(p), "table_share": table_share(p)}
    for m, p in REF_SHARES.items():
        dep[m] = {**mean_depth(p), "table_share": table_share(p)}
    res["depth"] = dep
    # ---------------------------------------------------------------- verdicts (3.4)
    two = len(seeds) == 2
    eq = all(dep[f"C{s}"]["all"] <= EQUAL_COMPUTE for s in seeds)
    ctx_for = {k: all(comp[f"C{s}-U2:{k}"]["beats"] and comp[f"C{s}-R{s}:{k}"]["beats"] and comp[f"C{s}-K{s}:{k}"]["beats"]
                      for s in seeds) for k in PRIMARY}
    ctx_against = all(comp[f"C{s}-U2:{k}"]["d"]["3300"] > -gap[3300][k] for s in seeds for k in PRIMARY)
    if not two:
        h_ctx = "not shown (one seed)"
    elif any(ctx_for.values()):
        h_ctx = "supported" if eq else "C leads U2 but not at equal compute"
    elif ctx_against:
        h_ctx = "against"
    else:
        h_ctx = "not shown"
    learn_for = {k: all(comp[f"C{s}-CD{s}:{k}"]["beats"] and comp[f"C{s}-A{s}:{k}"]["beats"] for s in seeds) for k in PRIMARY}
    m2_cd = [M2[t]["verdict"].get("C-CD") for t in K.SETS]
    learn_against = (all(abs(M["C" + str(s)][3300][k] - M["CD" + str(s)][3300][k]) < gap[3300][k] for s in seeds
                         for k in PRIMARY) and all(v == "no effect shown" for v in m2_cd))
    if not two:
        h_learn = "not shown (one seed)"
    elif any(learn_for.values()) and "helps" in m2_cd:
        h_learn = "supported"
    elif learn_against:
        h_learn = "against"
    else:
        h_learn = "not shown"
    fwd = {f"CD-{y}:{k}": all(comp[f"CD{s}-{y if y == 'U2' else y + str(s)}:{k}"]["beats"] for s in seeds)
           for y in ("A", "U2") for k in PRIMARY}
    res["verdicts"] = {"H-ctx": h_ctx, "H-learn": h_learn, "forward_alone": fwd, "equal_compute": eq,
                       "ctx_for": ctx_for, "learn_for": learn_for, "train_eval_caveat": caveat,
                       "counts": {m: v["counts"] for m, v in val.items()}}
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    # ---------------------------------------------------------------- the table
    L = [f"# router-ctxbias read ({res['time']})", "", f"Seeds: {seeds}. H-ctx: **{h_ctx}**. H-learn: **{h_learn}**. "
         f"Screen (C42): {'pass' if res['screen']['pass'] else 'fail'}. Train/eval caveat: {caveat}.", "",
         "## M1 (logged eval losses)", "", "| model | save | single | map3 | pooled4 | temporal | ben |", "|---|---|---|---|---|---|---|"]
    for m in M:
        for c in SAVES:
            e = M[m][c]
            L.append(f"| {m} | {c} | {e['single']:.4f} | {e['map3']:.4f} | {e['pooled4']:.4f} | {e['temporal']:.4f} | {e['ben']:.4f} |")
    L += ["", "gap_A at 3300: " + ", ".join(f"{k} {v:.4f}" for k, v in gap[3300].items()), "",
          "| comparison | d 3300 | d 1980 | unit 3300 | beats |", "|---|---|---|---|---|"]
    for k, v in comp.items():
        L.append(f"| {k} | {v['d']['3300']:+.4f} | {v['d']['1980']:+.4f} | {v['unit']['3300']:.4f} | {v['beats']} |")
    L += ["", "## M2 (routed map CE per row, paired bootstrap)", ""]
    f3 = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    for t in K.SETS:
        L.append(f"**{t}**: verdicts {json.dumps(M2[t]['verdict'])}; soft − hard at 3300 {json.dumps({k: round(v, 5) for k, v in M2[t]['train_eval_gap_soft_minus_hard'].items()})}")
        L.append("")
        for c in SAVES:
            e = M2[t]["saves"][str(c)]
            ds = [f"{k} {f3(v)}" for k, v in e.items() if isinstance(v, dict) and "lo" in v]
            L.append(f"- {c} (gap_A {e['gap_A']:.4f}, gap_R {e['gap_R']:.4f}): " + "; ".join(ds))
        L.append("")
    L += ["## Depth", "", "| model | mean depth (all) | non-pad | shares | table share |", "|---|---|---|---|---|"]
    for m, v in dep.items():
        L.append(f"| {m} | {v['all']:.3f} | {v['non_pad']:.3f} | {[round(x, 3) for x in v['share']]} | {v['table_share']:.3f} |")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0
