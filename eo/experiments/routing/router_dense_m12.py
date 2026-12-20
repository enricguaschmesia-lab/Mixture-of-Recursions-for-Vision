#!/usr/bin/env python
"""router-dense (MoR router inputs, 2026-12-15): the read of the dense arms by the rule in
/data/enric/reports/paper_c/mor_router_inputs/notes/router-dense.md §3 (written 18:50, addendum §3.6 at 21:59, before any
run). CPU. Pieces reused unchanged: router_attn_units (logged M1, the baselines, the per-row map units and their map-id
check, U1), mor_ma4d_kv (the paired bootstrap and the M2 verdict), router_dense_read (M3-M6 from depth_shares.jsonl).

    python router_dense_m12.py --runs '{"D42": PULLED_DIR}' --units UNIT_DIR [...] --out DIR [--arm D|DL]

PULLED_DIR holds train_done.json, SHA256SUMS, depth_shares.jsonl and checkpoint-{1980,3300}/trainer_state.json
(pull_rd.sh). Unit tags are <arm><seed>_<ckpt>.npz, e.g. DENSE42_3300 (mx_rd2.sh's TAG); A42, A43, R42 come from
M-A4c's units and R43 from M-A4d's (router_attn_units.unit_rows' fallbacks).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[2] / "eo/scripts"))

import mor_ma4d_kv as K  # noqa: E402
import router_attn_units as RA  # noqa: E402
import router_dense_read as RD  # noqa: E402

SAVES = RA.SAVES
UNIT_TAG = {"D": "DENSE", "DL": "DLATE"}


def counts(run_dir, lg):
    """§3.1: the run counts (full 3300, records, finite logged losses, every dense.check <= 0.05)."""
    d = Path(run_dir)
    hdr, rows = RD.load(d / "depth_shares.jsonl")
    chk = max((r["dense"]["check"] for r in rows if r.get("dense")), default=None)
    out = {"train_done": (d / "train_done.json").exists(), "sha256sums": (d / "SHA256SUMS").exists(),
           "last_update": rows[-1]["step"] if rows else None,
           "logged_finite": all(lg[c] is not None and all(np.isfinite(v) for v in lg[c].values()) for c in SAVES),
           "max_check": chk}
    out["counts"] = bool(out["train_done"] and out["sha256sums"] and out["last_update"] == 3300 and out["logged_finite"]
                         and chk is not None and chk <= 0.05)
    trig = [(r["dense"].get("row_trigger"), r["dense"].get("micro")) for r in rows if r.get("dense")]
    out["row_trigger"] = {"micro_batches": int(sum(t for t, _ in trig if t is not None)),
                          "of": int(sum(m for _, m in trig if m is not None)),
                          "updates_with_any": int(sum(1 for t, _ in trig if t)), "updates": len(trig)}
    return out, hdr, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help='JSON {"D42": pulled dir, "D43": ...}')
    ap.add_argument("--units", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="D", choices=sorted(UNIT_TAG))
    a = ap.parse_args()
    runs = json.loads(a.runs)
    arm = a.arm
    seeds = [s for s in (42, 43) if f"{arm}{s}" in runs]
    res = {"rule": "notes/router-dense.md §3 (2026-12-15 18:50; §3.6 21:59)", "runs": runs, "arm": arm, "seeds": seeds}
    lg = {m: {c: K.logged(d, c) for c in SAVES} for m, d in {**RA.BASE_RUNS, **runs}.items()}
    base = {m: {c: RA.m1_of(lg[m][c]) for c in SAVES} for m in RA.BASE_RUNS}
    gaps = {c: {m: {"A": abs(base["A42"][c][m] - base["A43"][c][m]), "R": abs(base["R42"][c][m] - base["R43"][c][m])}
                for m in ("pooled", "single")} for c in SAVES}
    res["gaps_logged"] = gaps
    L = [f"# router-dense read: arm {arm}", "", f"Rule: {res['rule']}. Runs: {runs}. Units: {a.units}.", ""]

    # §3.1
    val, dsr = {}, {}
    for s in seeds:
        val[s], hdr, rows = counts(runs[f"{arm}{s}"], lg[f"{arm}{s}"])
        dsr[s] = (hdr, rows)
    res["counts"] = val
    L += ["## Does each run count (§3.1)", ""] + [f"- {arm}{s}: {json.dumps(val[s])}" for s in seeds] + [""]
    ok = [s for s in seeds if val[s]["counts"]]

    # M3-M6 (router_dense_read), window 2971-3300
    mm = {}
    for s in seeds:
        hdr, rows = dsr[s]
        w = RD.window(rows, 2971, 3300)
        r = {"M3": RD.m3(rows), "M4": RD.m4(w)}
        r["M5"] = RD.m5(hdr, w)
        r["M6"] = RD.m6(hdr, w, r["M5"]["per_class"])
        r["U1_last330"] = RA.table_share(Path(runs[f"{arm}{s}"]) / "depth_shares.jsonl", 330)[0]
        mm[s] = r
    res["m3_m6"] = mm
    base_u1 = {m: RA.table_share(p, 330)[0] for m, p in RA.BASE_SHARES.items()}
    res["base_U1_last330"] = base_u1

    # M1 and the screen (§3.5)
    N = {s: {c: RA.m1_of(lg[f"{arm}{s}"][c]) for c in SAVES} for s in seeds}
    m1 = {}
    for c in SAVES:
        for m in ("pooled", "single"):
            e = {"N": {s: N[s][c][m] for s in seeds}, **{k: base[k][c][m] for k in base},
                 "gap_A": gaps[c][m]["A"], "gap_R": gaps[c][m]["R"]}
            for s in seeds:
                e[f"d_A{s}"] = N[s][c][m] - base[f"A{s}"][c][m]
                e[f"d_R{s}"] = N[s][c][m] - base[f"R{s}"][c][m]
                e[f"d_U2_{s}"] = N[s][c][m] - base["U2"][c][m]
            m1[f"{c}/{m}"] = e
    res["m1"] = m1
    r4 = lambda v: round(v, 4)
    if 42 in seeds:
        scr = {}
        for m in ("pooled", "single"):
            e, n = m1[f"3300/{m}"], N[42][3300][m]
            scr[m] = {"thresholds": {"R": (e["R42"] + e["R43"]) / 2 - e["gap_R"], "A": (e["A42"] + e["A43"]) / 2 - e["gap_A"],
                                     "U": e["U2"] - e["gap_A"]}, "D42": n,
                      "vsR": r4(n) < r4((e["R42"] + e["R43"]) / 2 - e["gap_R"]),
                      "vsA": r4(n) < r4((e["A42"] + e["A43"]) / 2 - e["gap_A"]),
                      "vsU": r4(n) < r4(e["U2"] - e["gap_A"])}
        m5 = mm[42]["M5"]
        per_token = (mm[42]["U1_last330"] is not None and mm[42]["U1_last330"] < 0.95
                     and r4(m5["v_token"]) >= 0.002)
        passed = any((v["vsR"] and v["vsA"]) or v["vsU"] for v in scr.values()) or per_token
        res["screen"] = {"per_measure": scr, "per_token_use": per_token, "pass": passed,
                         "decision": ("D43 first (H-learn's mechanism active)" if passed else
                                      "D43 after DL42 (table reproducibility only)")}

    # M2 (per-row map CE)
    m2 = {}
    for t in K.SETS:
        T = {}
        for c in SAVES:
            rows = {m: RA.unit_rows(a.units, m, c, t) for m in ("A42", "A43", "R42", "R43", "U2")}
            for s in seeds:
                rows[f"N{s}"] = RA.unit_rows(a.units, f"{UNIT_TAG[arm]}{s}", c, t)
            have = {m: r for m, r in rows.items() if r is not None}
            ref = have["A42"]["mapids"]
            for m, r in have.items():
                if not np.array_equal(r["mapids"], ref):
                    raise SystemExit(f"{t} {c}: {m}'s map ids differ from A42's; not read")
            ce = {m: r["ce"].astype(np.float64).mean(1) for m, r in have.items()}
            e = {"mean": {m: float(v.mean()) for m, v in ce.items()},
                 "gap_A": abs(float(ce["A42"].mean() - ce["A43"].mean())),
                 "gap_R": abs(float(ce["R42"].mean() - ce["R43"].mean())), "missing": sorted(set(rows) - set(have))}
            for s in seeds:
                if f"N{s}" not in ce:
                    continue
                e[f"dA{s}"] = K.boot(ce[f"N{s}"] - ce[f"A{s}"])
                e[f"dR{s}"] = K.boot(ce[f"N{s}"] - ce[f"R{s}"])
                if "U2" in ce:
                    e[f"dU2_{s}"] = K.boot(ce[f"N{s}"] - ce["U2"])
            T[c] = e
        m2[t] = T
    res["m2"] = m2

    # verdicts (§3.4)
    # M1, M3, M4 and M5 decide H-learn / H-worth (§3.4); M2's per-task verdict needs the units and is read apart
    v = {}
    have_units = bool(ok) and all(f"dA{s}" in m2[t][c] for t in K.SETS for c in SAVES for s in ok)
    if ok:
        beats = lambda key, gap: {m: all(m1[f"{c}/{m}"][f"{key}{s}"] < -m1[f"{c}/{m}"][gap] for c in SAVES for s in ok)
                                  for m in ("pooled", "single")}
        late = {s: mm[s]["M3"]["1651-3300"]["mean"] for s in ok}
        on_compute = {s: late[s] is not None and 1.95 <= late[s] <= 2.05 for s in ok}
        bU = {m: all(m1[f"{c}/{m}"][f"d_U2_{s}"] < -m1[f"{c}/{m}"]["gap_A"] for c in SAVES for s in ok)
              and all(late[s] is not None and late[s] <= 2.05 for s in ok) for m in ("pooled", "single")}
        v["m1_beats_R"], v["m1_beats_A"], v["m1_beats_U2"] = beats("d_R", "gap_R"), beats("d_A", "gap_A"), bU
        v["late_hard_mean"], v["on_compute"] = late, on_compute
        v["m2"] = ({t: {"vs_A": K.verdict([m2[t][c][f"dA{s}"] for c in SAVES for s in ok],
                                          [m2[t][c]["gap_A"] for c in SAVES for s in ok]),
                        "vs_R": K.verdict([m2[t][c][f"dR{s}"] for c in SAVES for s in ok],
                                          [m2[t][c]["gap_R"] for c in SAVES for s in ok])} for t in K.SETS}
                   if have_units else "units missing")
        fits = {s: mm[s]["M4"]["fit"]["mean"] > 0 and mm[s]["M4"]["fit"]["lo"] > 0
                and mm[s]["M5"]["v_route"] >= mm[s]["M5"]["v_table"] - 0.002 for s in ok}
        table = {s: (mm[s]["U1_last330"] is not None and mm[s]["U1_last330"] >= 0.95) or abs(mm[s]["M5"]["v_token"]) < 0.002
                 for s in ok}
        v["fits"], v["table_signature"] = fits, table
        # §3.6: per-token only with v_token >= 0.002 and its block-bootstrap lower bound > 0
        v["per_token"] = {s: bool(mm[s]["M5"]["v_token"] >= 0.002 and (mm[s]["M5"].get("v_token_boot") or {}).get("lo", -1) > 0)
                          for s in ok}
        # §3.5: the table's reproducibility, |Δ router mean depth| <= 0.3 per primary slot between the seeds
        if len(ok) == 2:
            sl = mm[ok[0]]["M6"]["slots"]
            dd = {k: (None if sl[k]["router"] is None or mm[ok[1]]["M6"]["slots"][k]["router"] is None
                      else mm[ok[1]]["M6"]["slots"][k]["router"] - sl[k]["router"]) for k in sl}
            v["table_repro"] = {"delta_router_depth": dd,
                                "agree": all(x is not None and abs(x) <= 0.3 for x in dd.values()),
                                "slots_over_0.3": [k for k, x in dd.items() if x is None or abs(x) > 0.3]}
        h_learn = any(bU.values())
        h_worth = all(fits.values()) and all(table.values()) and not any(bU.values())
        v["H_learn"], v["H_worth"] = h_learn, h_worth
        scope = "on both seeds" if ok == [42, 43] else f"at seed {ok[0]} only (not a finding, README §5)"
        if not all(on_compute.values()):
            ans = f"off the compute ({late}): reported on the FLOPs axis, no verdict on U2 ({scope})"
        elif not all(mm[s]["M4"]["fit"]["mean"] > 0 for s in ok):
            ans = f"the router does not fit: a failure of learning, not H-worth ({scope})"
        elif h_learn:
            ans = f"H-learn: For ({scope})"
        elif h_worth:
            ans = f"H-worth: For ({scope})"
        else:
            ans = f"not shown ({scope})"
        v["answer"] = ans
        if not have_units:
            v["answer"] += "; M2 not read (units missing)"
    else:
        v["answer"] = "not read: no run counts"
    res["verdict"] = v

    # markdown
    f4 = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    L += [f"## Verdict: **{v['answer']}**", ""]
    if "screen" in res:
        L += [f"Seed-43 screen (§3.5): {json.dumps(res['screen'])}", ""]
    L += ["## M1 (logged eval losses)", "",
          "| save | measure | " + " | ".join(f"{arm}{s}" for s in seeds) + " | A42 | A43 | R42 | R43 | U2 | gap A | gap R | "
          + " | ".join(f"Δ{k}{s}" for s in seeds for k in ("A", "R", "U2")) + " |",
          "|---|---|" + "---|" * (len(seeds) + 7 + 3 * len(seeds))]
    for c in SAVES:
        for m in ("pooled", "single"):
            e = m1[f"{c}/{m}"]
            L.append(f"| {c} | {m} | " + " | ".join(f"{e['N'][s]:.4f}" for s in seeds) +
                     f" | {e['A42']:.4f} | {e['A43']:.4f} | {e['R42']:.4f} | {e['R43']:.4f} | {e['U2']:.4f} | "
                     f"{e['gap_A']:.4f} | {e['gap_R']:.4f} | " +
                     " | ".join(f"{e[k]:+.4f}" for s in seeds for k in (f"d_A{s}", f"d_R{s}", f"d_U2_{s}")) + " |")
    L += ["", "## M2 (routed per-row map CE, paired bootstrap)", "",
          "| task | save | gap A | gap R | " + " | ".join(f"Δ{k}{s} [CI]" for s in seeds for k in ("A", "R")) + " |",
          "|---|---|---|---|" + "---|" * (2 * len(seeds))]
    for t in K.SETS:
        for c in SAVES:
            e = m2[t][c]
            cells = [f4(e[k]) if k in e else "—" for s in seeds for k in (f"dA{s}", f"dR{s}")]
            L.append(f"| {t} | {c} | {e['gap_A']:.4f} | {e['gap_R']:.4f} | " + " | ".join(cells) + " |")
    L += ["", "## M3-M6 (depth_shares.jsonl, 2971-3300; M3 also 1651-3300)", ""]
    for s in seeds:
        r = mm[s]
        m5 = r["M5"]
        L += [f"- {arm}{s}: M3 {json.dumps(r['M3'])}",
              f"  M4 fit {f4(r['M4']['fit'])}, v_route(all) {f4(r['M4']['v_route_all'])}, oracle per token "
              f"{r['M4']['oracle_per_token_all']['mean']:+.4f}; exits' CE {r['M4']['ce_exits']}, π {r['M4']['pi']}, routed {r['M4']['routed']}",
              f"  M5 body: v_route {m5['v_route']:+.4f}, v_table {m5['v_table']:+.4f}, v_token {f4(m5['v_token_boot']) if m5.get('v_token_boot') else format(m5['v_token'], '+.4f')} (per-token §3.6: {v.get('per_token', {}).get(s)}), U1 {m5['U1']:.3f} "
              f"(counts, last 330: {r['U1_last330']:.3f}; A42/A43/R42 {json.dumps({k: round(x, 3) for k, x in base_u1.items()})}), "
              f"table signature {m5['table_signature']}",
              f"  M6 Spearman over primary slots {r['M6']['spearman']}; router/table per slot "
              + ", ".join(f"{k} {x['router']:.2f}/{x['table']:.2f}" for k, x in r["M6"]["slots"].items()
                          if x["router"] is not None and x["table"] is not None),
              f"  row-index trigger: {json.dumps(val[s]['row_trigger'])}"]
    if "table_repro" in v:
        L += ["", f"Table reproducibility (§3.5, |Δ router mean depth| ≤ 0.3 per primary slot): agree {v['table_repro']['agree']}; "
              + ", ".join(f"{k} {x:+.2f}" if x is not None else f"{k} —" for k, x in v["table_repro"]["delta_router_depth"].items())]
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
