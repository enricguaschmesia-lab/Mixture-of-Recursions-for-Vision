#!/usr/bin/env python
"""Paper C, MoR, image features: S8, the summary. Mapping: /data/enric/reports/paper_c/mor_router_inputs/notes/
mor-features.md §R16 (amendment F-A10), fixed before this code ran. S8 adds no test: it reads the stored JSONs of every
stage (S1-S7, F-A6 to F-A9, the clouds' steps 2-4) and maps each rule's verdict, as that rule gave it, onto
    - one card per cell: the 12 primary cells (F1-F7) and clouds in S2L2A and NDVI as reference rows;
    - one row per hypothesis (H-difficulty, H-novel, H-gain, H-code, H-context, H-uniform, H-signal, H-frequency);
    - one claims table (supported / partly / not supported / open / descriptive), each line naming its evidence.
No model, capture or new statistic; numbers are copied from the JSONs by code, never by hand.

    build   features/s8/{cards.json, summary.json, s8.md, fig_s8.png}; T28-T30 appended to features/tables.md after T27

Runs in .venv (numpy, matplotlib), on the CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mor_p3_freq as FQ      # noqa: E402  features/ paths, tables.md's put_section, the colours

FEAT = FQ.FEAT
PT2 = FEAT.parent                                   # /data/enric/reports/paper_c/mor_point2
OUT = FEAT / "s8"
A_ = ("A42", "A43")
PRIMARY = ("water|S2L2A", "water|S1GRD", "water|NDVI", "trees|S1GRD", "trees|S2L2A", "uniform|S2L2A", "uniform|LULC",
           "shadow|S2L2A", "rare|S1GRD", "rare|S2L2A", "homog|S2L2A", "built|S2L2A")
CLOUDS = ("cloud|S2L2A", "cloud|NDVI")
NAMES = {"water": "F1 water", "trees": "F2 trees", "uniform": "F3 uniform", "shadow": "F4 shadow",
         "rare": "F5 rare codes", "homog": "F6 homogeneous", "built": "F7 built", "cloud": "clouds"}
SIGN = {"water": -1, "trees": 1, "uniform": 1, "shadow": -1, "rare": -1, "homog": -1, "built": 1}   # F-A1 §2
PARTIAL = {"water": ("water", 1), "trees": ("trees", 1), "built": ("built", 1), "shadow": ("shadow", 1),
           "cloud": ("cloud", 1), "rare": ("logfreq", -1), "homog": ("hetero", -1), "uniform": ("top_share", 1)}
MAJ = 6                                             # F-A10: "a majority" of the 11 confirmed cells
COUPLED = ("S2L2A", "S1GRD", "DEM", "LULC")         # F-A6
LOW_SIGNAL = ("water|S2L2A", "water|S1GRD", "water|NDVI", "shadow|S2L2A", "homog|S2L2A")
C1, C2, TX, TX2, GR = FQ.C1, FQ.C2, FQ.TX, FQ.TX2, FQ.GR


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    def j(p):
        return json.loads((PT2 / p).read_text())
    s990 = FEAT / "swap" / "s990" / "read.json"
    return {"s13": j("features/s1_s3_s6.json"), "robust": j("features/robust.json"),
            "s5ts": j("features/s5_full.json"), "s5e1": j("features/s5_e1.json"), "s3b": j("features/s3b.json"),
            "freq": j("features/freq/read.json"), "swap": j("features/swap/read.json"),
            "swap990": json.loads(s990.read_text()) if s990.exists() else None,
            "value": j("features/value/read.json"), "kappa": j("features/kappa/read.json"),
            "dates": j("features/s5_dates.json"),
            "clouds": j("clouds/read.json"), "step3": j("step3/step3.json"), "tcap": j("tcapture/read.json"),
            "tdesc": j("tcapture/descriptive.json")}


def pts(st):
    return [float(st["A42-R"]["point"]), float(st["A43-R"]["point"])]


def nan_ci(s5, tag):
    """E1's two cells whose interval-based verdicts are not read (§R7: an empty bootstrap draw makes the interval NaN)."""
    st = s5["stat"]
    return any(not np.all(np.isfinite(s5["contrasts"][f"CE2|{r}"][f"{st}_ci"])) for r in ("R42", "R43"))


# ================================================================================================= the cards

def card(J, cell):
    feat, mod = cell.split("|")
    s13 = J["s13"]
    e1 = s13["E1"].get(mod, {}).get(feat)
    ts = s13["TS"]["read"].get(mod, {}).get(feat)
    conf = {c["cell"]: c for c in s13["S3_confirmation"]["cells"]}.get(cell)
    c = {"cell": cell, "feature": NAMES[feat], "modality": mod, "predicted_sign": SIGN.get(feat)}
    # ---- Q1 and Q9
    c["Q1_e1"] = pts(e1[e1["primary_stat"]]) if e1 else None
    if feat == "cloud":
        st = ts[ts["primary_stat"]]
        c["Q1_ts_points"], c["Q1_ts"] = pts(st), ("passes" if st["pass"] else "fails")
    elif conf is None or not conf.get("readable"):
        c["Q1_ts_points"], c["Q1_ts"] = None, "not readable"
    else:
        perm = J["robust"]["F_A2_permutation_null_temporal"][cell]
        c["Q1_ts_points"] = [float(v) for v in conf["ts_points"]]
        c["Q1_perm_p"] = float(perm["p_one_sided_both"])
        c["Q1_ts"] = "confirmed" if conf["confirmed"] else "not confirmed"
    s3b = J["s3b"]["confirmation"]["per_feature"].get(cell)
    c["Q9"] = s3b["verdict"] if s3b else "–"
    c["Q9_sets"] = s3b["sets"] if s3b else {}
    # ---- Q2, Q3
    c["Q2"] = (ts.get("Q2", "block" if feat == "uniform" else None)) if ts else None       # T2 prints "block"
    c["Q3"] = ts.get("Q3") if ts else None
    reg, flip = PARTIAL[feat]
    level = "image" if feat == "uniform" else "cell"
    pe = s13["TS"]["read"].get(mod, {}).get(f"S2_partial_{level}", {}).get(reg)
    if pe is not None and c["Q1_ts"] != "not readable":
        c["Q3_own_points"] = [flip * v for v in pts(pe)]
        want = SIGN.get(feat)
        c["Q3_own"] = bool(pe["pass"] and (want is None or flip * pe["sign"] == want))
        c["Q3_own_sign"] = int(flip * pe["sign"])
    else:
        c["Q3_own_points"], c["Q3_own"], c["Q3_own_sign"] = None, None, None
    # ---- Q4-Q7 on the time series (S4 at 3300) and on E1
    for tag, key in (("ts", "s5ts"), ("e1", "s5e1")):
        s5 = J[key]["modalities"].get(mod, {}).get(feat)
        if s5 is None:
            continue
        dag = tag == "e1" and nan_ci(s5, tag)
        q6 = s5["Q6_within_feature"]
        c[f"Q4_{tag}"] = "not read (†)" if dag else s5["Q4"]
        c[f"Q5g12_{tag}"] = "not read (†)" if dag else s5["Q5_g12"]
        c[f"Q5g23_{tag}"] = "not read (†)" if dag else s5["Q5_g23"]
        c[f"CE2_{tag}"] = [float(s5["contrasts"][f"CE2|{r}"][s5["stat"]]) for r in ("R42", "R43")]
        c[f"g12_{tag}"] = [float(s5["contrasts"][f"g12|{r}"][s5["stat"]]) for r in ("R42", "R43")]
        c[f"depth_shift_{tag}"] = pts(s5["depth_shift"])
        c[f"Q6d_points_{tag}"] = pts(q6["CE2"])
        c[f"Q6g_points_{tag}"] = pts(q6["g12"])
        c[f"Q6d_{tag}"] = ("not read (C3)" if not q6["CE2"]["C3_pass"] else
                           "not read (†)" if dag else bool(q6["CE2"]["follows"]))
        c[f"Q6g_{tag}"] = ("not read (C3)" if not q6["g12"]["C3_pass"] else
                           "not read (†)" if dag else bool(q6["g12"]["follows"]))
        c[f"Q7_{tag}"] = [bool(s5["Q7_value"][b]["worth_pursuing"]) for b in A_]
        c[f"Q7h_{tag}"] = [float(s5["Q7_value"][b]["headroom"]) for b in A_]
    s6 = s13["S6_time_course"].get(cell)
    c["Q8"] = bool(s6["settled"]) if s6 else None
    # ---- the card's claims (F-A10 §1)
    moved = c["Q1_ts"] in ("confirmed", "passes")

    def both_sets(k):
        v = [c.get(f"{k}_{t}") for t in ("ts", "e1")]
        ok = [x is True for x in v]
        return "supported" if all(ok) else ("one set" if any(ok) else "not supported")
    w = [all(c.get(f"Q7_{t}", [False])) for t in ("ts", "e1")]
    c["claims"] = {"moves": "supported" if moved else ("not readable" if c["Q1_ts"] == "not readable"
                                                        else "not supported"),
                   "carried_by": c["Q3"], "own_effect": "supported" if c["Q3_own"] else "not supported",
                   "follows_difficulty": both_sets("Q6d"), "follows_gain": both_sets("Q6g"),
                   "worth_pursuing": "supported" if all(w) else ("one set" if any(w) else "not supported"),
                   "settled": c["Q8"]}
    return c


# ================================================================================================= hypotheses

def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def hypotheses(J, cards):
    conf = [c for c in cards if c["cell"] in PRIMARY and c["Q1_ts"] == "confirmed"]
    n = len(conf)
    H = {}
    # ---- H-difficulty
    cnt = {t: sum(c.get(f"Q6d_{t}") is True for c in conf) for t in ("ts", "e1")}
    iii = bool(J["tcap"]["iii"]["difficulty"]["pass"])
    across = {t: {b: spearman([c[f"depth_shift_{t}"][i] for c in conf], [np.mean(c[f"CE2_{t}"]) for c in conf])
                  for i, b in enumerate(A_)} for t in ("ts", "e1")}
    t1 = {m: (bool(v["own"]["pass"]), int(v["own"]["sign"])) for m, v in J["step3"]["T1"].items()}
    st = ("fits" if all(v >= MAJ for v in cnt.values()) and iii else
          "does not fit" if all(v < MAJ for v in cnt.values()) and not iii else "mixed")
    H["H-difficulty"] = {"status": st, "within_feature_follows": cnt, "of": n, "clouds_iii_pass": iii,
                         "across_features_spearman_descriptive": across, "step3_T1_own": t1,
                         "cells_following_ts": [c["cell"] for c in conf if c.get("Q6d_ts") is True],
                         "cells_following_e1": [c["cell"] for c in conf if c.get("Q6d_e1") is True]}
    # ---- H-novel (clouds' step 3)
    nv = J["step3"]["T4_temporal"]["novelty_all"]
    H["H-novel"] = {"status": "fits" if nv["pass"] and nv["sign"] > 0 else "does not fit",
                    "novelty_points": pts(nv), "pass": bool(nv["pass"]), "sign": int(nv["sign"])}
    # ---- H-gain
    tracks = {t: bool(J[k]["Q6_across_features"]["a_confirmed"]["tracks"]) for t, k in (("ts", "s5ts"), ("e1", "s5e1"))}
    acr = {t: {b: J[k]["Q6_across_features"]["a_confirmed"][b]["spearman"] for b in A_}
           for t, k in (("ts", "s5ts"), ("e1", "s5e1"))}
    fa8 = {m: J["value"]["per_modality"][m]["verdict_F"] for m in COUPLED}
    gcnt = {t: sum(c.get(f"Q6g_{t}") is True for c in conf) for t in ("ts", "e1")}
    wcnt = {t: sum(all(c.get(f"Q7_{t}", [False])) for c in conf) for t in ("ts", "e1")}
    st = ("fits" if all(tracks.values()) else
          "does not fit" if not any(tracks.values()) and not any(v == "beats chance" for v in fa8.values()) else "mixed")
    H["H-gain"] = {"status": st, "across_features_tracks": tracks, "across_features_spearman": acr,
                   "within_feature_follows_gain": gcnt, "worth_pursuing_both_seeds": wcnt, "of": n,
                   "F_A8_frequent_deep": fa8,
                   "F_A8_gamma12": {m: J["value"]["per_modality"][m]["gamma_g12_verdict"] for m in COUPLED},
                   "clouds_iv_headroom": {b: J["tcap"]["iv_value"][b]["headroom"] for b in ("R42", "R43")},
                   "clouds_step2_c_headroom_S2L2A": J["clouds"]["c"]["R42"]["S2L2A"]["headroom"]}
    # ---- H-code
    ccnt = sum(c["Q3"] == "code" for c in conf)
    sw = {m: J["swap"]["per_modality"][m]["verdict"] for m in COUPLED}
    r2 = {m: {b: J["s13"]["TS"]["read"][m]["S2_variance"][b]["code_table_r2_crossfit"] for b in ("A42", "A43", "R42")}
          for m in J["s13"]["TS"]["read"]}
    t3 = {m: {b: J["step3"]["T3_E1"][m][b]["share_tmean"] for b in A_} for m in J["step3"]["T3_E1"]}
    fits = ccnt >= MAJ and all(v == "code" for v in sw.values())
    st = "fits" if fits else ("does not fit" if ccnt < MAJ and not any(v == "code" for v in sw.values()) else "mixed")
    H["H-code"] = {"status": st, "Q3_code": ccnt, "of": n, "F_A7": sw, "code_table_r2_ts": r2,
                   "clouds_step3_T3_share": t3,
                   "cells_not_code": {c["cell"]: c["Q3"] for c in conf if c["Q3"] != "code"}}
    # ---- H-context
    xcnt = sum(c["Q3"] == "context" for c in conf)
    cloud_img = J["step3"]["T4_temporal"]["cloudy_date_vs_clear_date_same_location"]
    img = {c["cell"]: c["Q2"] for c in conf if c["Q2"] in ("image-level", "both")}
    st = ("fits" if xcnt >= MAJ else "partly" if xcnt > 0 or (cloud_img["pass"] and cloud_img["sign"] > 0)
          else "does not fit")
    H["H-context"] = {"status": st, "Q3_context": xcnt, "of": n,
                      "cells_context": [c["cell"] for c in conf if c["Q3"] == "context"],
                      "Q2_image_parts": img, "clouds_cloudy_date_vs_clear": {"points": pts(cloud_img),
                                                                            "pass": bool(cloud_img["pass"]),
                                                                            "sign": int(cloud_img["sign"])},
                      "clouds_S2L2A_Q3": next(c["Q3"] for c in cards if c["cell"] == "cloud|S2L2A"),
                      "F_A7_company_share": {m: [J["swap"]["per_modality"][m][b]["s_comp"] for b in A_] for m in COUPLED}}
    # ---- H-uniform
    tsu = J["s13"]["TS"]["read"]["LULC"]["S2_partial_image"]["top_share"]
    uni = next(c for c in cards if c["cell"] == "uniform|LULC")
    H["H-uniform"] = {"status": "fits" if tsu["pass"] and tsu["sign"] > 0 else "does not fit",
                      "top_share_own_points": pts(tsu), "top_share_pass": bool(tsu["pass"]), "sign": int(tsu["sign"]),
                      "uniform_LULC_shift_ts": uni["Q1_ts_points"], "uniform_LULC": uni["Q1_ts"]}
    # ---- H-signal
    ls = [c for c in cards if c["cell"] in LOW_SIGNAL]
    conf_ok = all(c["Q1_ts"] == "confirmed" and c["Q1_ts_points"][0] < 0 and c["Q1_ts_points"][1] < 0 for c in ls)
    own_ok = {c["cell"]: bool(c["Q3_own"]) for c in ls}
    fe = J["tdesc"]["fixed_effects"]
    overcast = {b: fe[b]["depth_own"] for b in A_}
    over_deeper = all(overcast[b]["ci"][0] > 0 for b in A_)
    uni_deeper = uni["Q1_ts"] == "confirmed" and min(uni["Q1_ts_points"]) > 0
    st = ("does not fit" if not conf_ok else
          "fits" if all(own_ok.values()) and not (over_deeper or uni_deeper) else "partly")
    H["H-signal"] = {"status": st, "low_signal_confirmed_shallower": conf_ok, "own_effects": own_ok,
                     "overcast_depth_per_fully_cloudy_date": overcast, "overcast_deeper_both_seeds": over_deeper,
                     "uniform_LULC_deeper_both_seeds": uni_deeper}
    # ---- H-frequency
    fr = {m: v for m, v in J["freq"]["per_modality"].items() if not m.startswith("_")}
    kp = J["kappa"]
    s990 = None
    if J["swap990"] is not None:
        s990 = {}
        for m, r in J["swap990"]["per_modality"].items():
            s990[m] = {}
            for b in A_:
                x = r[b]
                lab = ("D1: the code carries it" if x["D1"]["code_carries"] else "D1: not the code alone") \
                    if "D1" in x else ("D2: a hidden push" if x["D2"]["hidden_push"] else
                                       "D2: no push yet" if x["D2"]["no_push_yet"] else "D2: neither")
                s990[m][b] = {"k_real": x["k_real"], "k_own": x["k_own"], "k_comp": x["k_comp"], "reading": lab}
    cpl = tuple(m for m in fr if fr[m]["coupled"] == 1)
    assert set(cpl) == set(COUPLED), (cpl, COUPLED)              # F-A6's coupled set, as the constant says
    H["H-frequency"] = {
        "status": f"fits in {len(cpl)} of {len(fr)} modalities (F-A6's coupling rule)",
        "coupled": {m: int(fr[m]["coupled"]) for m in fr},
        "kappa_3300": {m: [fr[m][b]["k_real"] for b in A_] for m in fr},
        "through_frequency_direction": {m: bool(fr[m]["through_dir"]) for m in COUPLED},
        "through_norm": {m: bool(fr[m]["through_norm"]) for m in COUPLED},
        "F_A6_carrier": {m: fr[m]["carrier"] for m in COUPLED},
        "F_A7_code_or_company": sw,
        "learned_beyond_random_routers": {m: bool(fr[m]["learned"]) for m in COUPLED},
        "F_A8_frequent_deep": fa8,
        "F_A8_value_F": {m: [J["value"]["per_modality"][m]["value"][p]["value_F"] for p in ("R42|A42", "R43|A43")]
                         for m in COUPLED},
        "F_A8_pooled_per_image_token": {p: J["value"]["pooled_per_image_token"][p] for p in ("R42|A42", "R43|A43")},
        "F_A9_link_changes_in": kp["link_changes_in"], "F_A9_changed_at_990_in": kp["changed_at_990_in"],
        "F_A9_settled_from": {m: kp["per_modality"][m]["onset"] for m in COUPLED},
        "F_A9_kappa_330": {m: [kp["per_modality"][m]["by_seed"][b]["saves"]["330"]["kappa"] for b in A_]
                           for m in COUPLED},
        "F_A9_kappa_990": {m: [kp["per_modality"][m]["by_seed"][b]["saves"]["990"]["kappa"] for b in A_]
                           for m in COUPLED},
        "F_A9_table_stability_990": {m: [kp["per_modality"][m]["by_seed"][b]["saves"]["990"]["table_rho_to_3300"]
                                         for b in A_] for m in kp["per_modality"]},
        "swap_at_990": s990}
    return H


# ================================================================================================= claims

def f2(x):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2f}"


def pair(v, f=f2):
    return "–" if v is None else f"{f(v[0])} / {f(v[1])}"


def claims(J, cards, H):
    byc = {c["cell"]: c for c in cards}
    conf = [c for c in cards if c["cell"] in PRIMARY and c["Q1_ts"] == "confirmed"]
    readable = [c for c in cards if c["cell"] in PRIMARY and c["Q1_ts"] != "not readable"]
    s3b = J["s3b"]["confirmation"]
    opposite = [c["cell"] for c in s3b["cells"] if c.get("opposite")]
    holds = [k for k, v in s3b["per_feature"].items() if v["verdict"] == "holds"]
    other = {k: v["verdict"] for k, v in s3b["per_feature"].items() if v["verdict"] != "holds"}
    hd, hg, hc, hx = H["H-difficulty"], H["H-gain"], H["H-code"], H["H-context"]
    hf = H["H-frequency"]
    L = []

    def add(claim, status, evidence):
        L.append({"id": len(L) + 1, "claim": claim, "status": status, "evidence": evidence})

    sh = ", ".join(f"{c['cell'].replace('|', ' ')} {pair(c['Q1_ts_points'])}" for c in conf)

    def listing(sign):
        out = {}
        for c in conf:
            if all(sign * v > 0 for v in c["Q1_ts_points"]):
                out.setdefault(c["feature"], []).append(c["modality"])
        return "; ".join(f"{f} ({', '.join(m)})" for f, m in out.items())
    add(f"Both learned seeds give image features reproducible depths against the random router. Shallower: "
        f"{listing(-1)}. Deeper: {listing(+1)}.",
        "supported" if len(conf) == len(readable) else "partly",
        f"§R1, T1: {len(conf)} of {len(readable)} readable primary cells confirmed on the time series' 502 locations "
        f"without E1 rows (pair rule, predicted sign, Holm); F-A2's 2,000-transplant null withdraws none. A42 − R / "
        f"A43 − R, passes: {sh}. Trees S2L2A is the weakest.")
    add(f"{len(holds)} of the {len(s3b['per_feature'])} feature cells readable on independent task sets (BEN, "
        "KuroSiwo, CloudSen12, PASTIS; independent labels) recur there; none is contradicted.",
        "supported" if holds and not opposite else "partly",
        f"§R5, T12: {len(holds)} of {len(s3b['per_feature'])} feature cells hold ({', '.join(holds)}); "
        + "; ".join(f"{k} {v}" for k, v in other.items()) + f"; {len(opposite)} opposite.")
    r2 = hc["code_table_r2_ts"]
    r2s = ", ".join(f"{m} {r2[m]['A42']:.2f} / {r2[m]['A43']:.2f}" for m in ("S2L2A", "S1GRD", "NDVI"))
    add("The structure is mostly a per-code table: a code's depth is about the same wherever it occurs, and the "
        "feature label adds little within a code (H-code).",
        {"fits": "supported", "mixed": "partly"}.get(hc["status"], "not supported"),
        f"§R1 (T2, T3), §R5 (T13, T14): within-code verdict 'code' in {hc['Q3_code']} of {hc['of']} confirmed cells "
        f"(else: {', '.join(f'{k} {v}' for k, v in hc['cells_not_code'].items())}); code table's cross-fitted R² "
        f"(A42 / A43) {r2s}; R42 ≤ {max(r2[m]['R42'] for m in r2):.2f}.")
    add("Context moves depth beyond the code in a few cells, and for clouds at the level of the image (H-context).",
        {"fits": "supported", "partly": "partly"}.get(hx["status"], "not supported"),
        f"§R1, clouds §5.1: within-code verdict 'context' in {hx['Q3_context']} of {hx['of']} confirmed cells "
        f"({', '.join(hx['cells_context']) or 'none'}); clouds in S2L2A read '{hx['clouds_S2L2A_Q3']}'; a cloudy date "
        f"against the same location's clear dates {pair(hx['clouds_cloudy_date_vs_clear']['points'])} "
        f"({'passes' if hx['clouds_cloudy_date_vs_clear']['pass'] else 'fails'}); image-level parts: "
        f"{', '.join(f'{k} {v}' for k, v in hx['Q2_image_parts'].items()) or 'none'}.")
    cs = byc["cloud|S2L2A"]
    oc = H["H-signal"]["overcast_depth_per_fully_cloudy_date"]
    cdc = hx["clouds_cloudy_date_vs_clear"]
    win = "shallower" if max(cs["Q1_ts_points"]) < 0 else "deeper" if min(cs["Q1_ts_points"]) > 0 else "mixed"
    add(f"Clouds: on both seeds a cloudy date of a place gets more depth than its clear dates, and depth rises with the "
        f"date's cloud cover; within an image, cloud cells go {win} than clear cells. The depth tracks 'this image is "
        f"cloudy', not 'this cell is cloud'.",
        "supported" if cdc["pass"] and cdc["sign"] > 0 and cs["Q1_ts"] == "passes" and H["H-signal"][
            "overcast_deeper_both_seeds"] else "partly",
        f"clouds §5.1 (step 3, T4): a cloudy date against the same location's clear dates "
        f"{pair(cdc['points'])} (A42 − R / A43 − R, passes); clouds §7.2 (fixed effects): depth per fully cloudy date "
        f"A42 {oc['A42']['per_fully_cloudy_date']:+.2f} [{oc['A42']['ci'][0]:+.2f}, {oc['A42']['ci'][1]:+.2f}], A43 "
        f"{oc['A43']['per_fully_cloudy_date']:+.2f} [{oc['A43']['ci'][0]:+.2f}, {oc['A43']['ci'][1]:+.2f}]; features "
        f"T1: cloud cells within the image {pair(cs['Q1_ts_points'])} (pair rule passes).")
    gap = [d["cloud_minus_clear"] for d in J["tdesc"]["per_date"]["R"]]
    bins = J["tdesc"]["by_cloud_fraction_dates_2_4"]
    add("Cloud tokens are hard in a time series, not on single dates: context makes clear land predictable and "
        "clouds are not. The hardest are isolated clouds in clear scenes; overcast dates are easy.", "descriptive",
        "clouds §7.2 (post hoc, recomputed by mor_p2_tcapture.py descriptive; R's bodies at depth 2): cloud − clear "
        "CE2 at dates 1 (no history) to 4: " + ", ".join(f"{g:+.2f}" for g in gap) + " nats; cloud-cell CE2 by the "
        "date's cloud fraction (dates 2–4) " + ", ".join(f"{b['bin']} {b['cloud_cell_ce']:.2f}" for b in bins
                                                         if b["cloud_cell_ce"] is not None)
        + ", clear dates' cells " + f"{bins[0]['clear_cell_ce']:.2f}" + ". Step 4's rule (i), cloudy dates harder than "
        "the same location's clear dates, reads about 0: its cloudy dates mix hard partly cloudy dates with easy "
        "overcast ones. §7.3 called the first sentence supported; it was post hoc, so it is descriptive here.")
    add("The router gives depth where tokens are hard (H-difficulty, the clouds' H-hard).",
        {"fits": "supported", "mixed": "partly"}.get(hd["status"], "not supported"),
        f"§R3, §R7, clouds §7.1: within the feature, depth follows difficulty in {hd['within_feature_follows']['ts']} "
        f"of {hd['of']} confirmed cells on the time series ({', '.join(hd['cells_following_ts'])}) and "
        f"{hd['within_feature_follows']['e1']} on E1 ({', '.join(hd['cells_following_e1'])}), with ρ (A − R) at most "
        f"{max(max(byc[x][f'Q6d_points_{t}']) for t in ('ts', 'e1') for x in hd[f'cells_following_{t}']):+.3f}; the "
        f"clouds' step 4 (iii) {'passes' if hd['clouds_iii_pass'] else 'fails'}; across features (descriptive) "
        f"Spearman of depth shift with CE2 shift "
        f"{hd['across_features_spearman_descriptive']['ts']['A42']:+.2f} / "
        f"{hd['across_features_spearman_descriptive']['ts']['A43']:+.2f} (time series), "
        f"{hd['across_features_spearman_descriptive']['e1']['A42']:+.2f} / "
        f"{hd['across_features_spearman_descriptive']['e1']['A43']:+.2f} (E1); LULC runs against it (step 3 T1).")
    hn = H["H-novel"]
    add("The router gives depth where a token differs from the same cell at the previous date (H-novel).",
        "supported" if hn["status"] == "fits" else "not supported",
        f"clouds §5.1 (step 3, T4): A42 − R / A43 − R {pair(hn['novelty_points'], lambda x: f'{x:+.3f}')}, "
        f"{'passes' if hn['pass'] else 'fails'} with sign {hn['sign']:+d}: changed cells go shallower.")
    acr = hg["across_features_spearman"]
    add("The router gives depth where an extra pass gains most (H-gain).",
        {"fits": "supported", "mixed": "partly"}.get(hg["status"], "not supported"),
        f"§R3, §R7, §R14: across the confirmed cells depth does not track g12 (rule fails on both sets; Spearman "
        f"{acr['ts']['A42']:+.2f} / {acr['ts']['A43']:+.2f} time series, {acr['e1']['A42']:+.2f} / "
        f"{acr['e1']['A43']:+.2f} E1, negative on both); within the feature it follows gain in "
        f"{hg['within_feature_follows_gain']['ts']} / {hg['within_feature_follows_gain']['e1']} of {hg['of']}; F-A8's "
        f"'frequent deep' table: {', '.join(f'{m} {v}' for m, v in hg['F_A8_frequent_deep'].items())}.")
    vg = {t: J[k]["modalities"] for t, k in (("ts", "s5ts"), ("e1", "s5e1"))}
    cand = {f"veg {m} ({t})": [vg[t][m]["veg"]["Q7_value"][b]["headroom"] for b in A_]
            for t, m in (("e1", "S1GRD"), ("ts", "NDVI"))}
    candR = {f"veg {m} ({t})": [vg[t][m]["veg"]["Q7_value"][b]["headroom"] for b in ("R42", "R43")]
             for t, m in (("e1", "S1GRD"), ("ts", "NDVI"))}
    assert all(all(vg[t][m]["veg"]["Q7_value"][b]["worth_pursuing"] for b in A_)
               for t, m in (("e1", "S1GRD"), ("ts", "NDVI")))
    add("A depth rule built on a confirmed feature would be worth pursuing (S5's bar, 0.002 nats) at the routers' own "
        "load.",
        "not supported" if not any(all(c.get(f"Q7_{t}", [False])) for c in conf for t in ("ts", "e1"))
        else "partly",
        f"§R3, §R7 (T8, T17): no confirmed cell reaches the bar on both seeds on either set; clouds' headroom "
        f"{hg['clouds_iv_headroom']['R42']:.5f} / {hg['clouds_iv_headroom']['R43']:.5f} per S2L2A target. Two "
        f"secondary cells pass on A's own (adapted) bodies, below the bar on R's (headroom A42 / A43; R42 / R43): "
        + "; ".join(f"{k} {v[0]:.4f} / {v[1]:.4f}; {candR[k][0]:.4f} / {candR[k][1]:.4f}" for k, v in cand.items())
        + ". Their GPU test was dropped by mor-orch (21 Dec): it would mostly measure adaptation to the router.")
    hu = H["H-uniform"]
    add("Repeated tokens get depth (H-uniform).", "supported" if hu["status"] == "fits" else "not supported",
        f"§R1: uniform LULC blocks are deeper {pair(hu['uniform_LULC_shift_ts'])} ({hu['uniform_LULC']}), but the top "
        f"code's share has an own image-level effect of {pair(hu['top_share_own_points'])} passes per SD once code "
        f"frequency is in the model; a uniform block takes its code's table entry, shallow or deep (S7, T16).")
    hs = H["H-signal"]
    add("Low-signal surfaces go shallow (H-signal).", {"fits": "supported", "partly": "partly"}.get(hs["status"],
                                                                                                   "not supported"),
        f"§R1, clouds §7.2: water (S2L2A, S1GRD, NDVI), shadow and homogeneous are confirmed shallower; own effects "
        f"{', '.join(f'{k} {yn(v)}' for k, v in hs['own_effects'].items())}; but overcast dates go deeper on both seeds "
        f"({'yes' if hs['overcast_deeper_both_seeds'] else 'no'}) and uniform LULC blocks too "
        f"({'yes' if hs['uniform_LULC_deeper_both_seeds'] else 'no'}).")
    ch = J["dates"]["change_0_to_3"]
    i = int(np.argmax(np.abs(ch["A42"]["dCE2"])))
    dd = {b: float(np.max(np.abs(ch[b]["ddepth"]))) for b in A_}
    add("The routers do not respond to history: a feature's depth stays nearly fixed across dates while history moves "
        "its difficulty by up to a nat.", "descriptive",
        f"§R3 (T11; post hoc): from date 0 to date 3, over {ch['A42']['n']} cells, the CE2 contrast moves by up to "
        f"{ch['A42']['dCE2'][i]:+.2f} nats ({ch['A42']['cells'][i]}), the depth contrast by at most {dd['A42']:.2f} / "
        f"{dd['A43']:.2f} passes; Spearman of the two changes {ch['A42']['spearman']:+.2f} / {ch['A43']['spearman']:+.2f}.")
    s1rtc = J["s5e1"]["modalities"]["S1RTC"]
    mx = max(abs(v) for f in s1rtc.values() for v in pts(f["depth_shift"]))
    mg = max(abs(v) for f in J["s5e1"]["modalities"]["S1GRD"].values() for v in pts(f["depth_shift"]))
    add("The learned routers barely move feature depth in S1RTC.", "descriptive",
        f"§R7: every feature shift in S1RTC within ±{mx:.2f} passes on E1, against up to {mg:.2f} in S1GRD.")
    kp = hf["kappa_3300"]
    cpl = [m for m, v in hf["coupled"].items() if v == 1]
    add(f"Frequent codes go deeper (H-frequency) in {', '.join(cpl)}.", "supported" if cpl else "not supported",
        f"§R9, T19 (F-A6: κ ≥ 0.1 on both seeds, intervals above 0): coupled in {', '.join(cpl)} (κ at 3300 "
        + ", ".join(f"{m} {kp[m][0]:+.2f} / {kp[m][1]:+.2f}" for m in cpl) + "); not in "
        + ", ".join(f"{m} ({kp[m][0]:+.2f} / {kp[m][1]:+.2f})" for m in kp if m not in cpl) + ".")
    ok = not any(hf["through_frequency_direction"].values()) and not any(hf["through_norm"].values())
    fq = J["freq"]["per_modality"]
    rng = lambda k: (min(fq[m][b][k] for m in COUPLED for b in A_), max(fq[m][b][k] for m in COUPLED for b in A_))  # noqa
    ne = [fq[m][b]["normE_over_normx"]["all"] for m in COUPLED for b in A_]
    add("It is not the router reading the frequency stamp in the tied embedding, nor the input's norm.",
        "supported" if ok else "partly",
        f"§R9, T19–T20: the stamp is written on every body in "
        f"{sum(fq['_written_every_body'].values())} of 6 modalities (W1: cross-fitted R² ≥ 0.25 on all four bodies, "
        f"the random-router bodies included), but the "
        f"embedding row is {min(ne):.1%}–{max(ne):.1%} of the router input's norm (median); removing the stamp's "
        f"direction keeps {rng('s_dir')[0]:.0%}–{rng('s_dir')[1]:.0%} of κ, equalising the norm "
        f"{rng('s_norm')[0]:.0%}–{rng('s_norm')[1]:.0%}.")
    sw = hf["F_A7_code_or_company"]
    comp = J["swap"]["per_modality"]["S2L2A"]
    add("It comes from how layer 0 transforms the code itself, in any context of its modality, not from the code's "
        "usual company.", "supported" if all(v == "code" for v in sw.values()) else "partly",
        f"§R11, T22: F-A7's verdict {', '.join(f'{m} {v}' for m, v in sw.items())}; in S2L2A the company pulls the "
        f"other way (κ company {comp['A42']['k_comp']:+.2f} / {comp['A43']['k_comp']:+.2f}).")
    gr = {m: J["swap"]["per_modality"][m] for m in J["swap"]["per_modality"]}
    code_m = [m for m in gr if all(gr[m][b]["own_grid"]["code"] >= 0.5 for b in A_)]
    ctx_m = [m for m in gr if all(gr[m][b]["own_grid"]["code"] < 0.5 for b in A_)]
    add(f"How much of the router's decision is the token itself (F-A7's own-design grid): the code's main effect is "
        f"most of the depth's variance on both seeds in {', '.join(code_m)}; in {', '.join(ctx_m)} the context and its "
        f"interaction with the code are most of it, though in "
        f"{', '.join(m for m in ctx_m if m in COUPLED and sw.get(m) == 'code')} the frequency coupling is still "
        f"carried by the code (F-A7).",
        "descriptive",
        "§R11, T23 (shares of the expected depth's variance on the own grid: code / context / rest, A42 ; A43): "
        + ", ".join(f"{m} {gr[m]['A42']['own_grid']['code']:.2f} / {gr[m]['A42']['own_grid']['context']:.2f} / "
                    f"{gr[m]['A42']['own_grid']['rest']:.2f} ; {gr[m]['A43']['own_grid']['code']:.2f} / "
                    f"{gr[m]['A43']['own_grid']['context']:.2f} / {gr[m]['A43']['own_grid']['rest']:.2f}" for m in gr)
        + "; 0.5 is a display threshold.")
    ln = hf["learned_beyond_random_routers"]
    lrn = [m for m, v in ln.items() if v]
    gen = [m for m, v in ln.items() if not v]
    add(f"The coupling is the learned router's own (beyond 200 random routers) in {', '.join(lrn) or 'none'}; in "
        f"{', '.join(gen) or 'none'} random routers reading layer 0's output show it too.", "supported",
        "§R9, T19 (F-A6's W5: κ above the 97.5th percentile of 200 random routers on the same inputs, on both seeds; "
        "the rotation check agrees).")
    vf = hf["F_A8_value_F"]
    fd = hf["F_A8_frequent_deep"]
    g12 = hg["F_A8_gamma12"]
    rare = [m for m, v in g12.items() if v == "rare codes gain more" or v == "rare more"]
    add(f"Sending frequent codes deep is worth nothing on a body that did not adapt to it: at the learned routers' own "
        f"load it is worse than random code tables in {', '.join(m for m, v in fd.items() if v == 'worse than chance')}"
        f" and no better in the rest; a second pass helps rare codes more in {', '.join(rare) or 'none'}, and "
        f"frequent codes more nowhere.",
        "supported" if not any(v == "beats chance" for v in fd.values()) and not any(
            "frequent" in v for v in g12.values()) else "not supported",
        "§R14, T24–T25 (R's bodies at A's own loads, against 1,000 chance code tables, bar 0.002): "
        + ", ".join(f"{m} {hf['F_A8_frequent_deep'][m]} ({vf[m][0]:+.4f} / {vf[m][1]:+.4f})" for m in COUPLED)
        + "; γ12: " + ", ".join(f"{m} {v}" for m, v in hg["F_A8_gamma12"].items()) + ".")
    po = hf["F_A8_pooled_per_image_token"]
    own = J["value"]["pooled_per_image_token"]
    add("The learned allocation as a whole costs CE on a neutral body and gains on its own: router and body are "
        "consistent through adaptation, not because the router found where depth helps.", "descriptive",
        f"§R14: A's real allocation per E1 image token on R's body {po['R42|A42']['own_value_vs_chance']:+.4f} / "
        f"{po['R43|A43']['own_value_vs_chance']:+.4f}; on A's own body {own['A42|A42']['own_value_vs_chance']:+.4f} / "
        f"{own['A43|A43']['own_value_vs_chance']:+.4f} nats, against chance code tables.")
    k3 = hf["F_A9_kappa_330"]
    settled = [m for m, v in hf["F_A9_settled_from"].items() if v]
    absent = all(max(k3[m]) < 0.1 for m in COUPLED)
    add(f"The frequency coupling forms during training: at the first save (330) it is reversed (rare codes deeper) or "
        f"absent in every coupled modality, and by 3300 it has settled only in {', '.join(settled) or 'none'}.",
        "supported" if set(hf["F_A9_link_changes_in"]) == set(COUPLED) and absent else "partly",
        f"§R15, T26: the link changes (F-A9's rule) in {', '.join(hf['F_A9_link_changes_in'])}; κ at 330 "
        + ", ".join(f"{m} {k3[m][0]:+.2f} / {k3[m][1]:+.2f}" for m in COUPLED) + "; settled from "
        + ", ".join(f"{m} {v if v else 'never'}" for m, v in hf["F_A9_settled_from"].items()) + ".")
    stb = hf["F_A9_table_stability_990"]
    TH = 0.7                                                      # display threshold only (descriptive)
    both = [m for m, v in stb.items() if min(v) >= TH]
    one = [f"{m} ({A_[int(np.argmax(v))]})" for m, v in stb.items() if max(v) >= TH > min(v)]
    neither = [m for m, v in stb.items() if max(v) < TH]
    add(f"Unlike OpenMoE's routers, whose token-to-expert assignment is fixed early, the per-code depth table is fixed "
        f"early only in places: at 990 it is already close to its final form (Spearman ≥ {TH}) on both seeds in "
        f"{', '.join(both) or 'none'}, on one seed in {', '.join(one) or 'none'}, and on neither in "
        f"{', '.join(neither) or 'none'}.", "descriptive",
        "§R15, T26: the code table at 990 against 3300 (Spearman over E1 codes, A42 / A43) "
        + ", ".join(f"{m} {v[0]:+.2f} / {v[1]:+.2f}" for m, v in stb.items()) + f"; {TH} is a display threshold.")
    s9 = hf["swap_at_990"]
    if s9 is None:
        add("At checkpoint 990: what carries the coupling, and whether layer 0's code effect comes before the "
            "router's coupling (the swap at 990).", "open",
            "§R15: the swap at 990 is running; F-A7's rules read nothing there (no modality coupled on both seeds), "
            "so it is descriptive (D1–D3).")
    else:
        # fixed before the 990 numbers (21 Dec 20:50): list each seed's D1/D2 readings in the coupled modalities
        def group(b):
            out = {}
            for m in COUPLED:
                out.setdefault(s9[m][b]["reading"], []).append(m)
            return "; ".join(f"{k.split(': ', 1)[1]} in {', '.join(v)}" for k, v in out.items())
        txt = "; ".join(f"{m}: A42 {s9[m]['A42']['reading']} (κ real {s9[m]['A42']['k_real']:+.2f}, κ own "
                        f"{s9[m]['A42']['k_own']:+.2f}, κ company {s9[m]['A42']['k_comp']:+.2f}), A43 "
                        f"{s9[m]['A43']['reading']} (κ real {s9[m]['A43']['k_real']:+.2f}, κ own "
                        f"{s9[m]['A43']['k_own']:+.2f}, κ company {s9[m]['A43']['k_comp']:+.2f})" for m in COUPLED)
        add(f"The swap at checkpoint 990, in the coupled modalities (D1 where the seed's κ at 990 is beyond ±0.1, D2 "
            f"where it is within): A42, {group('A42')}; A43, {group('A43')}.", "descriptive",
            f"§R17, T27 (D1–D3 of §R15, fixed before the run): {txt}.")
    return L


# ================================================================================================= tables and figure

def yn(v):
    return {True: "yes", False: "no", None: "–"}.get(v, v) if not isinstance(v, str) else v


def esc(t):
    """A markdown table cell: escape the cell names' '|' (as T1 and T2 do)."""
    return str(t).replace("|", "\\|")


def tables(doc):
    cards, H, C = doc["cards"], doc["hypotheses"], doc["claims"]
    L = ["### T28. S8's cards (F-A10): one row per cell, every entry the stage's own verdict (§R1–§R15). Q1: E1's "
         "selection (A42 − R / A43 − R, passes) and the time series' confirmation (F-A1, F-A2; clouds: the pair rule); "
         "Q9: the task sets (S3b). Q2 cell or image; Q3 within-code verdict and the own partial effect (S2); Q4 "
         "difficulty, Q5 gain from a second pass, Q6 depth follows difficulty / gain within the feature, Q7 worth "
         "pursuing on both seeds (bar 0.002): time series / E1 (S5); Q8 settled (S6). † E1's undefined intervals (§R7).",
         "", "| cell | Q1 E1 | Q1 time series | Q9 task sets | Q2 | Q3 | own effect | Q4 | Q5 g12 | Q6 difficulty | "
         "Q6 gain | Q7 | Q8 settled |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cards:
        q1 = c["Q1_ts"] + (f" ({pair(c['Q1_ts_points'])})" if c.get("Q1_ts_points") else "")
        own = ("–" if c["Q3_own"] is None else
               f"{'yes' if c['Q3_own'] else 'no'} ({pair(c['Q3_own_points'])})")
        two = lambda k: f"{yn(c.get(k + '_ts', '–'))} / {yn(c.get(k + '_e1', '–'))}"           # noqa: E731
        q7 = " / ".join("–" if f"Q7_{t}" not in c else "yes" if all(c[f"Q7_{t}"]) else
                        ("one seed" if any(c[f"Q7_{t}"]) else "no") for t in ("ts", "e1"))
        L.append(f"| {c['feature']} · {c['modality']} | {pair(c['Q1_e1'])} | {q1} | {c['Q9']} | {c['Q2'] or '–'} | "
                 f"{c['Q3'] or '–'} | {own} | {two('Q4')} | {two('Q5g12')} | {two('Q6d')} | {two('Q6g')} | {q7} | "
                 f"{yn(c['Q8'])} |")
    L += ["", "### T29. S8's hypotheses (F-A10 §2): each status computed from the stored verdicts named; 'of' counts "
          "the confirmed cells.", "", "| hypothesis | status | what decides it |", "|---|---|---|"]
    hd, hg, hc, hx, hu, hs, hn, hf = (H[k] for k in ("H-difficulty", "H-gain", "H-code", "H-context", "H-uniform",
                                                    "H-signal", "H-novel", "H-frequency"))
    rows = [
        ("H-difficulty (clouds' H-hard): depth where tokens are hard", hd["status"],
         f"within-feature 'follows difficulty' in {hd['within_feature_follows']['ts']} / "
         f"{hd['within_feature_follows']['e1']} of {hd['of']} (time series / E1; needs ≥ {MAJ} on both); clouds' "
         f"step 4 (iii) {'passes' if hd['clouds_iii_pass'] else 'fails'}"),
        ("H-novel (clouds): depth where a cell changed since the previous date", hn["status"],
         f"step 3's novelty {pair(hn['novelty_points'], lambda x: f'{x:+.3f}')}, "
         f"{'passes' if hn['pass'] else 'fails'} with sign {hn['sign']:+d}"),
        ("H-gain: depth where an extra pass gains most", hg["status"],
         f"across-feature rule {'passes' if hg['across_features_tracks']['ts'] else 'fails'} (time series) / "
         f"{'passes' if hg['across_features_tracks']['e1'] else 'fails'} (E1); F-A8 'frequent deep' beats chance in "
         f"{sum(v == 'beats chance' for v in hg['F_A8_frequent_deep'].values())} of 4 coupled modalities"),
        ("H-code: depth is a per-code table", hc["status"],
         f"Q3 'code' in {hc['Q3_code']} of {hc['of']} (needs ≥ {MAJ}); F-A7 'code' in "
         f"{sum(v == 'code' for v in hc['F_A7'].values())} of 4 coupled modalities"),
        ("H-context: the image context moves depth beyond the code", hx["status"],
         f"Q3 'context' in {hx['Q3_context']} of {hx['of']}; clouds' cloudy date against clear dates "
         f"{'passes' if hx['clouds_cloudy_date_vs_clear']['pass'] else 'fails'}"),
        ("H-uniform: repeated tokens get depth", hu["status"],
         f"top code's share, own image-level effect {pair(hu['top_share_own_points'])} "
         f"({'passes' if hu['top_share_pass'] else 'fails'}, sign {hu['sign']:+d})"),
        ("H-signal: low-signal surfaces go shallow", hs["status"],
         f"water ×3, shadow, homogeneous confirmed shallower: {'yes' if hs['low_signal_confirmed_shallower'] else 'no'};"
         f" own effects {sum(hs['own_effects'].values())} of {len(hs['own_effects'])}; overcast deeper on both seeds: "
         f"{'yes' if hs['overcast_deeper_both_seeds'] else 'no'}; uniform LULC deeper: "
         f"{'yes' if hs['uniform_LULC_deeper_both_seeds'] else 'no'}"),
        ("H-frequency: frequent codes go deeper", hf["status"],
         f"coupled in {', '.join(m for m, v in hf['coupled'].items() if v == 1)} (F-A6); carried by the code "
         f"(F-A7: {sum(v == 'code' for v in hf['F_A7_code_or_company'].values())} of 4); worth: "
         f"{', '.join(f'{m} {v}' for m, v in hf['F_A8_frequent_deep'].items())} (F-A8); forms in training in "
         f"{', '.join(hf['F_A9_link_changes_in'])} (F-A9)"),
    ]
    for h, st, ev in rows:
        L.append(f"| {esc(h)} | **{esc(st)}** | {esc(ev)} |")
    L += ["", "### T30. S8's claims table (F-A10 §3): status as each claim's own rule gave it (supported / partly / not "
          "supported / open / descriptive: no rule).", "", "| # | claim | status | evidence |", "|---|---|---|---|"]
    for c in C:
        L.append(f"| {c['id']} | {esc(c['claim'])} | **{c['status']}** | {esc(c['evidence'])} |")
    text = "\n".join(L) + "\n"
    (OUT / "s8.md").write_text(text)
    FQ.put_section("\n### T28.", text)


def q7(c, t):
    """Q7 on one set: True on both seeds, 'one seed', False, or None where the cell was not read."""
    if f"Q7_{t}" not in c:
        return None
    return True if all(c[f"Q7_{t}"]) else ("one seed" if any(c[f"Q7_{t}"]) else False)


def figure(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cards = doc["cards"]
    cols = [("Q1 time series", lambda c: c["Q1_ts"]), ("Q9 task sets", lambda c: c["Q9"]),
            ("Q2", lambda c: c["Q2"]), ("Q3 carried by", lambda c: c["Q3"]),
            ("own effect", lambda c: c["Q3_own"]), ("Q4 (TS)", lambda c: c.get("Q4_ts")),
            ("Q5 g12 (TS)", lambda c: c.get("Q5g12_ts")),
            ("Q6 diff. TS", lambda c: c.get("Q6d_ts")), ("Q6 diff. E1", lambda c: c.get("Q6d_e1")),
            ("Q6 gain TS", lambda c: c.get("Q6g_ts")), ("Q6 gain E1", lambda c: c.get("Q6g_e1")),
            ("Q7 TS", lambda c: q7(c, "ts")), ("Q7 E1", lambda c: q7(c, "e1")), ("Q8 settled", lambda c: c["Q8"])]
    FIRE = {"confirmed", "passes", "holds", "code", "context", "cell-level", "image-level", "both", "easier", "harder",
            "more", "less", "block", True}
    SHORT = {"block-level (by definition)": "block (def.)", "not confirmed": "not conf.", "seeds disagree": "seeds differ"}
    fig, ax = plt.subplots(figsize=(15.5, 0.42 * len(cards) + 2.2))
    for i, c in enumerate(cards):
        for j, (_, fn) in enumerate(cols):
            v = fn(c)
            lab = "–" if v is None else ("yes" if v is True else "no" if v is False else str(v))
            fill = "white" if v is None or lab in ("–", "not readable") or lab.startswith("not read") else \
                (C1 if v in FIRE else "#e6e6e6")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=fill, alpha=0.32 if fill == C1 else 1.0,
                                       edgecolor="white", lw=2))
            ax.text(j + 0.5, i + 0.5, SHORT.get(lab, lab), ha="center", va="center", fontsize=7.6, color=TX)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(cards), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels([n for n, _ in cols], fontsize=8.5, color=TX, rotation=0)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(cards)) + 0.5)
    ax.set_yticklabels([f"{c['feature']} · {c['modality']}" for c in cards], fontsize=9, color=TX)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(len(PRIMARY), color=TX2, lw=1)
    fig.suptitle("S8: every cell's verdicts, as each stage's rule gave them", x=0.01, y=0.985, ha="left",
                 fontsize=12.5, color=TX)
    fig.text(0.01, 0.952, "Shaded: the rule fires, or a verdict other than 'neither' (Q7: worth pursuing on both seeds). "
             "Grey: it does not ('one seed' included). White: not readable or not run.\nTS: the time series; E1: "
             "single-date held-out rows. Below the line: clouds, reference rows outside the Holm family.",
             ha="left", va="top", fontsize=9, color=TX2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.905))
    fig.savefig(OUT / "fig_s8.png", dpi=150)
    plt.close(fig)


# ================================================================================================= main

def cmd_build(a):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    J = load()
    cards = [card(J, c) for c in PRIMARY + CLOUDS]
    H = hypotheses(J, cards)
    C = claims(J, cards, H)
    doc = {"rule": "mor-features.md §R16 (F-A10)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"),
           "swap_at_990_read": J["swap990"] is not None, "cards": cards, "hypotheses": H, "claims": C}
    (OUT / "cards.json").write_text(json.dumps(cards, indent=1) + "\n")
    (OUT / "summary.json").write_text(json.dumps({k: v for k, v in doc.items() if k != "cards"}, indent=1) + "\n")
    tables(doc)
    figure(doc)
    for c in C:
        say(f"{c['id']:2d} {c['status']:14s} {c['claim'][:90]}")
    say("hypotheses:", {k: v["status"] for k, v in H.items()})
    say(f"build done in {time.time() - t0:.1f}s; the swap at 990 {'read' if J['swap990'] else 'not read yet'}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    a = ap.parse_args()
    return {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
