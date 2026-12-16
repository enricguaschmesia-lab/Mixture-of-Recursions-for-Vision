#!/usr/bin/env python
"""router-passemb's read (CPU): the reading rule of /data/enric/reports/paper_c/mor_router_inputs/notes/router-passemb.md
§3, written 2026-12-15 19:42 CET before any pass-signal run, applied as written. Called through router_pe_units.py:

    python router_pe_units.py read --units DIR [DIR ...] --runs '{"U2PE42": "<pulled run dir>", ...}' --out DIR

Inputs: the units (router_pe_units.py run: <TAG>_<ckpt>[_d<D>].npz/.json) found in --units, in order; M-A4c's stored
routed units for A42/A43 (ma4c/units, arm 0) when a job did not score them; the logged eval losses from each run's
trainer_state.json (the references' run dirs are fixed below, the PE runs' come from --runs).
Writes read.json and read.md. Every pair of units is checked to hold the same rows (map ids equal), or the read stops.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import mor_ma4d_kv as K       # boot, verdict, logged, SETS

W, P3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
REF_RUNS = {"A42": W / "mxa_m1_s42_20261208_0325", "A43": W / "mxa_m2_s43_20261208_1608",
            "R42": P3 / "mxr_m1_s42_20261208_1133", "R43": P3 / "mxr_m2_s43_20261208_2049",
            "U2": P3 / "mxu2_m2_s42_20261208_1613", "U2S43": P3 / "mxu2_m3_s43_20261215_2232"}
MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
SAVES = (1980, 3300)
# §3.4: M1 noise units (gap_A at 3300, used at both saves), the span's seed gap, M2's gaps (ma4d/read.json)
GAP_M1 = {"single": 0.0065, "map3": 0.0078}
SEED_GAP_SPAN = 0.0124
GAP_M2 = {1980: {"pastis": 0.0137, "cloudsen12": 0.0111, "kurosiwo": 0.0039},
          3300: {"pastis": 0.0092, "cloudsen12": 0.0102, "kurosiwo": 0.0038}}


def unit(dirs, tag, ckpt, d=None):
    name = f"{tag}_{ckpt}" + (f"_d{d}" if d else "")
    for u in dirs:
        p = Path(u) / f"{name}.npz"
        if p.exists():
            j = json.loads(p.with_suffix(".json").read_text())
            assert j["tag"] == tag and j["ckpt"] == ckpt and j.get("force_depth") == d and "cross_card_check" not in j, p
            with np.load(p) as z:
                return {s: (z[f"{s}_ce"].astype(np.float64).mean(1), z[f"{s}_mapids"]) for s in K.SETS}, j
    if d is None and tag in ("A42", "A43", "R42", "R43"):
        p = MA4C / f"{tag}_{ckpt}.npz"
        if p.exists():
            with np.load(p) as z:
                return {s: (z[f"{s}_ce"][0].astype(np.float64).mean(1), z[f"{s}_mapids"]) for s in K.SETS}, {"source": str(p)}
    return None, None


def m1(run_dir):
    out = {}
    for c in SAVES:
        lg = K.logged(run_dir, c)
        if not lg:
            out[c] = None
            continue
        out[c] = {"single": lg["single"], "map3": float(np.mean([lg[t] for t in ("pastis", "cloudsen12", "kurosiwo")])),
                  "pooled4": float(np.mean([lg[t] for t in ("ben", "pastis", "cloudsen12", "kurosiwo")])),
                  "temporal": lg.get("temporal")}
    return out


def read(a):
    dirs = list(a.units)
    runs = dict(REF_RUNS, **json.loads(a.runs))
    res = {"rule": "notes/router-passemb.md §3 (2026-12-15 19:42 CET)", "units": dirs, "runs": {k: str(v) for k, v in runs.items()}}
    # ---------------------------------------------------------------- M1
    M1 = {m: m1(d) for m, d in runs.items()}
    for m, v in M1.items():
        for c in SAVES:
            assert v[c] is None or all(np.isfinite(v[c][k]) for k in ("single", "map3")), (m, c)
    res["M1"] = M1
    have = lambda m: m in M1 and all(M1[m][c] is not None for c in SAVES)
    meanA = {c: {k: (M1["A42"][c][k] + M1["A43"][c][k]) / 2 for k in GAP_M1} for c in SAVES}
    # ---------------------------------------------------------------- M2 and M3
    ids_ref = {}

    def rows(tag, c, d=None):
        u, j = unit(dirs, tag, c, d)
        if u is None:
            return None
        for s in K.SETS:
            ids_ref.setdefault(s, u[s][1])
            assert np.array_equal(u[s][1], ids_ref[s]), f"{tag} {c} d{d} {s}: map ids differ"
        return {s: u[s][0] for s in K.SETS}

    M2 = {}
    for pe, refs in (("U2PE42", ("U2",)), ("U2PE43", ("U2S43",)), ("APE42", ("A42", "A43")), ("RPE42", ("R42", "R43"))):
        if not have(pe):
            continue
        for ref in refs:
            T = {}
            for s in K.SETS:
                T[s] = {}
                for c in SAVES:
                    x, y = rows(pe, c), rows(ref, c)
                    if x is None or y is None:
                        continue
                    T[s][c] = dict(K.boot(x[s] - y[s]), gap_A=GAP_M2[c][s])
                ds = [T[s][c] for c in SAVES if c in T[s]]
                T[s]["verdict"] = (K.verdict(ds, [GAP_M2[c][s] for c in SAVES if c in T[s]]) if len(ds) == 2
                                   else "not read (a unit is missing)")
            M2[f"{pe}-{ref}"] = T
    res["M2"] = M2
    M3 = {}
    for tag in ("U2PE42", "U2", "U2PE43", "U2S43", "APE42", "A42", "A43", "RPE42", "R42", "R43"):
        f = {d: rows(tag, 3300, d) for d in (1, 2, 3)}
        if any(v is None for v in f.values()):
            continue
        e = {}
        for s in K.SETS:
            ce = {d: float(f[d][s].mean()) for d in (1, 2, 3)}
            e[s] = {"ce": ce, "span": ce[1] - ce[3], "v2": ce[1] - ce[2], "v3": ce[2] - ce[3]}
        e["map3"] = {k: float(np.mean([e[s][k] for s in K.SETS])) for k in ("span", "v2", "v3")}
        e["map3"]["ce2"] = float(np.mean([e[s]["ce"][2] for s in K.SETS]))
        e["_rows"] = f
        M3[tag] = e
    for a_, b_ in (("U2PE42", "U2"), ("U2PE43", "U2S43"), ("RPE42", "R42"), ("RPE42", "R43"), ("APE42", "A42"), ("APE42", "A43")):
        if a_ in M3 and b_ in M3:
            M3[f"{a_}-{b_}"] = {s: K.boot((M3[a_]["_rows"][1][s] - M3[a_]["_rows"][3][s])
                                          - (M3[b_]["_rows"][1][s] - M3[b_]["_rows"][3][s])) for s in K.SETS}
    for v in M3.values():
        v.pop("_rows", None)
    res["M3"] = M3
    # ---------------------------------------------------------------- §3.5 Q1 and the Stage-2 screen
    V = {}
    if have("U2PE42"):
        d = {k: {c: M1["U2PE42"][c][k] - M1["U2"][c][k] for c in SAVES} for k in GAP_M1}
        beats = {k: all(d[k][c] < -GAP_M1[k] for c in SAVES) for k in GAP_M1}
        V["Q1"] = {"d_vs_U2": d, "beats_U2": beats,
                   "verdict": "shown on one seed" if any(beats.values()) else "not shown",
                   "beside_gap_R_3300": {"single": 0.0171, "map3": 0.0124}}
        s1 = any(round(M1["U2PE42"][3300][k], 4) < round(M1["U2"][3300][k] - GAP_M1[k], 4) for k in GAP_M1)
        s2 = None
        if "U2PE42" in M3 and "U2" in M3:
            dspan = M3["U2PE42"]["map3"]["span"] - M3["U2"]["map3"]["span"]
            dce2 = M3["U2PE42"]["map3"]["ce2"] - M3["U2"]["map3"]["ce2"]
            s2 = {"d_span_map3": dspan, "d_ce2_map3": dce2,
                  "pass": bool(round(dspan, 4) > 2 * SEED_GAP_SPAN and dce2 <= GAP_M1["map3"])}
        V["stage2_screen"] = {"i_U2PE_beats_U2_3300": s1, "ii_span": s2,
                              "pass": bool(s1 or (s2 is not None and s2["pass"])),
                              "complete": s2 is not None}
    # ---------------------------------------------------------------- §3.9 Q1 at seed 43 (U2-PE43, mor-orch's deviation)
    if have("U2PE43") and have("U2S43") and have("U2PE42"):
        d43 = {k: {c: M1["U2PE43"][c][k] - M1["U2S43"][c][k] for c in SAVES} for k in GAP_M1}
        d42 = {k: {c: M1["U2PE42"][c][k] - M1["U2"][c][k] for c in SAVES} for k in GAP_M1}
        out = {}
        for k in GAP_M1:
            g = GAP_M1[k]
            s42 = all(d42[k][c] < -g for c in SAVES)
            s43 = all(d43[k][c] < -g for c in SAVES)
            if s42 and s43:
                v = "For on two seeds"
            elif s43:
                v = "shown at seed 43 only"
            elif all(abs(d43[k][c]) <= g for c in SAVES):
                v = "no effect at seed 43"
            elif any(d43[k][c] > g for c in SAVES):
                v = "reversed at seed 43"
            else:
                v = "not replicated"
            out[k] = {"d43": d43[k], "d42": d42[k], "seed_mean": {c: (d42[k][c] + d43[k][c]) / 2 for c in SAVES},
                      "u2_seed_gap": {c: abs(M1["U2S43"][c][k] - M1["U2"][c][k]) for c in SAVES}, "gap_A": g, "verdict": v}
        V["Q1_seed43"] = out
    # ---------------------------------------------------------------- §3.6 Q2
    if have("APE42") and "RPE42" in M3 and "R42" in M3 and "R43" in M3:
        sp = M3["RPE42"]["map3"]["span"]
        sp_ref = [M3["R42"]["map3"]["span"], M3["R43"]["map3"]["span"]]
        gapA_to_U2 = {k: (M1["APE42"][3300][k] - M1["U2"][3300][k]) - (meanA[3300][k] - M1["U2"][3300][k]) for k in GAP_M1}
        span_for = sp > 2 * SEED_GAP_SPAN and sp > max(sp_ref) + SEED_GAP_SPAN
        a_for = any(gapA_to_U2[k] < -GAP_M1[k] for k in GAP_M1)
        span_against = abs(sp - np.mean(sp_ref)) <= SEED_GAP_SPAN
        a_against = all(abs(gapA_to_U2[k]) <= GAP_M1[k] for k in GAP_M1)
        V["Q2"] = {"span_RPE42": sp, "span_R42_R43": sp_ref, "A_minus_U2_change": gapA_to_U2,
                   "span_for": bool(span_for), "a_for": bool(a_for),
                   "verdict": ("For on one seed" if span_for and a_for else
                               "Against" if span_against and a_against else "not shown")}
    res["verdicts"] = V
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    L = ["# router-passemb read", "", f"Rule: {res['rule']}. Time {res['time']}.", "", "## M1 (logged)", "",
         "| model | save | single | map3 | pooled4 | temporal |", "|---|---|---|---|---|---|"]
    for m, v in M1.items():
        for c in SAVES:
            if v[c]:
                L.append(f"| {m} | {c} | {v[c]['single']:.4f} | {v[c]['map3']:.4f} | {v[c]['pooled4']:.4f} | "
                         f"{(v[c]['temporal'] or float('nan')):.4f} |")
    L += ["", "## M2 (routed map CE per row, paired)", "", "| pair | task | save | mean [CI] | gap_A | verdict |",
          "|---|---|---|---|---|---|"]
    for pr, T in M2.items():
        for s in K.SETS:
            for c in SAVES:
                if c in T[s]:
                    e = T[s][c]
                    L.append(f"| {pr} | {s} | {c} | {e['mean']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}] | {e['gap_A']:.4f} | "
                             f"{T[s]['verdict']} |")
    L += ["", "## M3 (forced-depth curve at 3300)", "", "| model | task | CE1 | CE2 | CE3 | span | v2 | v3 |",
          "|---|---|---|---|---|---|---|---|"]
    for m, e in M3.items():
        if "-" in m:
            continue
        for s in K.SETS:
            x = e[s]
            L.append(f"| {m} | {s} | {x['ce'][1]:.4f} | {x['ce'][2]:.4f} | {x['ce'][3]:.4f} | {x['span']:+.4f} | "
                     f"{x['v2']:+.4f} | {x['v3']:+.4f} |")
        L.append(f"| {m} | map3 | | {e['map3']['ce2']:.4f} | | {e['map3']['span']:+.4f} | {e['map3']['v2']:+.4f} | "
                 f"{e['map3']['v3']:+.4f} |")
    L += ["", "Span differences (paired per row):", ""]
    for m, e in M3.items():
        if "-" in m:
            L.append(f"- {m}: " + "; ".join(f"{s} {e[s]['mean']:+.4f} [{e[s]['lo']:+.4f}, {e[s]['hi']:+.4f}]" for s in K.SETS))
    L += ["", "## Verdicts", "", "```", json.dumps(V, indent=1, default=str), "```", ""]
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0
