#!/usr/bin/env python
"""Paper C, MoR, image features: is "frequent codes go deep" worth anything? Design, rules and gates:
/data/enric/reports/paper_c/mor_router_inputs/notes/mor-features.md §R12 (amendment F-A8, 2026-12-21 19:39 CET),
fixed before any number of it. Runs in the a2seg env (numpy, scipy), on the CPU; no model is loaded.

The learned routers send frequent codes deep (F-A6, F-A7: layer 0 maps the code itself to a region the router sends
deeper). On the random-router bodies R42 and R43, forced to depths 1, 2 and 3 on E1 (S4, F-A5), this asks
  (gain)  whether an extra pass helps frequent codes more than rare ones: gamma = Spearman(log f, the code's mean gain);
  (value) whether a code table that sends frequent codes deep, at the learned router's own load, lowers the CE against
          1,000 chance code tables at that load, and against the reverse (rare deep).
Positions are E1's cells 0..194 of each modality, labelled by their input code (the code the router reads there). A
position's cost at depth d is its own CE with the whole row forced to depth d (R: the mean of gate seeds 0 and 1).

    gates     GV1 (S4's E1 units pass F-A5's gates), GV2 (the frame reproduces T18's context means and A's loads;
              control: rows rolled by one), GV3 (every table at its load; the in-sample optimum below every table)
    selftest  planted costs on the real frame, codes, groups and loads: the read's verdicts come out (F-A8's selftest)
    read      the rules and the descriptive reads -> value/read.json; tables T24-T25 (features/tables.md, after T23)
              and value/fig_value.png
    tables    T24-T25 and the figure again, from the stored read.json

Outputs: /data/enric/reports/paper_c/mor_point2/features/value/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mor_p3_freq as FQ          # noqa: E402  F-A6: the E1 frame, frequencies, Spearman, tables.md's sections
import mor_p3_features as FX      # noqa: E402  S4's E1 units and their gates (F-A5)
import mor_p2_clouds as P2        # noqa: E402  the bar and the group bootstrap

OUT = FQ.FEAT / "value"
MODS, A_ = FQ.MODS, FQ.A_
RB = ("R42", "R43")
PAIRS = (("R42", "A42"), ("R43", "A43"))         # (body, load), one seed's data order each: the rules read these
CROSS = (("R42", "A43"), ("R43", "A42"))         # reported
OWNB = (("A42", "A42"), ("A43", "A43"))          # descriptive: A's bodies at their own loads (adapted to A's routing)
SEED = FQ.SEED                                    # 20261221: the group bootstraps
N_CH, CH_SEED, HALF_SEED, N_GAMMA = 1000, 20261225, 20261226, 2000
BAR = P2.BAR_HEAD                                 # max(0.002, gap_A / 4)
TOL_CTX, TOL_LOAD, CTRL_CTX, TOL_OPT, TOL_EQ = 1e-9, 1e-12, 1e-3, 1e-9, 1e-12
C1, C2, TX, TX2, GR = FQ.C1, FQ.C2, FQ.TX, FQ.TX2, FQ.GR


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def coupled_mods():
    """F-A6's coupled modalities, from freq/read.json: frequent codes deeper on both seeds."""
    rd = json.loads((FQ.OUT / "read.json").read_text())["per_modality"]
    cm = tuple(m for m, n in MODS.items() if rd[n]["coupled"] == 1)
    assert cm == (1, 2, 4, 6) and all(rd[MODS[m]]["coupled"] in (0, 1) for m in MODS), cm
    return cm


# ================================================================================================= data

def frame_data(units=True):
    """Per modality: the frame's rows, positions and input codes (F-A6's frame), log f and train counts, E1 codes, the
    spatial groups (0..G-1), A's own depths (Read-1) and, if units, every body's costs C (N, 3): R the mean of gate
    seeds 0 and 1, A its forced units."""
    from eo.routing import stats as RS
    off, K = FQ.vocab()
    cnt, lf = FQ.freqs()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    rows = np.load(FX.READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    grp = RS.eval_groups(rows)
    dep = {b: FX.e1_tokens("read1:" + b)["depth"] for b in A_}
    ce = {}
    if units:
        for b in RB:
            ce[b] = {d: np.mean([FX.e1_tokens(f"{b}_d{d}_g{g}")["ce"].astype(np.float64) for g in (0, 1)], 0)
                     for d in (1, 2, 3)}
        for b in A_:
            ce[b] = {d: FX.e1_tokens(f"{b}_d{d}")["ce"].astype(np.float64) for d in (1, 2, 3)}
    D = {}
    for m, (r, p, c) in frame.items():
        gu, gi = np.unique(grp[r], return_inverse=True)
        D[m] = {"m": m, "r": r, "p": p, "c": c, "lf": lf[m], "cnt": cnt[m], "K": K[m], "e1": e1c[m][0],
                "g": gi, "G": len(gu), "dep": {b: dep[b][r, p].astype(np.int64) for b in A_},
                "C": {b: np.stack([ce[b][d][r, p] for d in (1, 2, 3)], 1) for b in ce}}
        for b in A_:
            assert D[m]["dep"][b].min() >= 1 and D[m]["dep"][b].max() <= 3, (MODS[m], b)
    return D, ce


def load_counts(Dm, b):
    """A_b's own depth counts (N1, N2, N3) over the modality's frame positions: the load."""
    return np.bincount(Dm["dep"][b] - 1, minlength=3).astype(np.float64)


# ================================================================================================= tables

def fill(order, size, Nd):
    """Fill depth 3, then 2, then 1 with the units in `order` (unit sizes in positions), so that the depth counts are
    Nd = (N1, N2, N3); a unit on a boundary is split. Returns every unit's mix (n_units, 3), in the units' indexing."""
    s = size[order].astype(np.float64)
    end = np.cumsum(s)
    start = end - s
    N1, N2, N3 = Nd
    mix = np.zeros((len(order), 3))
    for d, lo, hi in ((3, 0.0, N3), (2, N3, N3 + N2), (1, N3 + N2, N1 + N2 + N3)):
        mix[:, d - 1] = np.clip(np.minimum(end, hi) - np.maximum(start, lo), 0.0, None) / s
    out = np.empty_like(mix)
    out[order] = mix
    return out


def code_tables(Dm, Nd):
    """F (frequent deep: codes with equal train counts are one group and share one mix) and Rv (rare deep), as mixes of
    the codes present in the frame (n_pres, 3); and the present codes and their position counts."""
    n = np.bincount(Dm["c"], minlength=Dm["K"])
    pres = np.flatnonzero(n)
    vals, gi = np.unique(Dm["cnt"][pres], return_inverse=True)          # ascending train counts
    gsize = np.bincount(gi, weights=n[pres].astype(np.float64))
    F = fill(np.arange(len(vals))[::-1], gsize, Nd)[gi]                  # most frequent first: depth 3
    Rv = fill(np.arange(len(vals)), gsize, Nd)[gi]                       # rarest first: depth 3
    return pres, n[pres].astype(np.float64), F, Rv


def chance_mixes(npres, size, Nd, k):
    """The k-th chance table: the present codes in random order (seed CH_SEED + k), the code on a boundary split."""
    return fill(np.random.default_rng(CH_SEED + k).permutation(npres), size, Nd)


def lp_codes(Kc, n, Nd):
    """The best code table at the load: min sum_cd x_cd Kc_cd / n_c, sum_d x_cd = n_c, sum_c x_cd = Nd_d, x >= 0.
    Returns the mixes x / n (len(n), 3)."""
    from scipy import sparse
    from scipy.optimize import linprog
    m = len(n)
    cols = np.arange(3 * m)
    A1 = sparse.csr_matrix((np.ones(3 * m), (np.repeat(np.arange(m), 3), cols)), shape=(m, 3 * m))
    A2 = sparse.csr_matrix((np.ones(3 * m), (np.tile(np.arange(3), m), cols)), shape=(3, 3 * m))
    A = sparse.vstack([A1, A2[:2]]).tocsr()
    b = np.concatenate([n, np.asarray(Nd, np.float64)[:2] * n.sum() / np.sum(Nd)])
    r = linprog((Kc / n[:, None]).ravel(), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    assert r.status == 0, r.message
    return np.clip(r.x.reshape(m, 3), 0.0, None) / n[:, None]


# ================================================================================================= measures

def per_pos(mix_of_code, ci, C):
    """Each position's cost under a code table: sum_d T(c_p, d) C_d(p). ci: the position's index into the mixes."""
    return (mix_of_code[ci] * C).sum(1)


def gsum(v, g, G):
    return np.bincount(g, weights=v, minlength=G)


def boot_ce(W, sv, Ng):
    return (W @ sv) / (W @ Ng)


def gamma(Dm, C, n_draws=N_GAMMA, keys=("g12", "g23")):
    """Gain by frequency: gamma = Spearman(log f, the code's mean gain) over E1 codes, with a bootstrap over the spatial
    groups (n_draws, seed SEED; every draw recomputes the code means over the codes present in it)."""
    codes = Dm["e1"]
    y = Dm["lf"][codes]
    idx = np.full(Dm["K"], -1)
    idx[codes] = np.arange(len(codes))
    ci = idx[Dm["c"]]
    ok = ci >= 0
    G, g = Dm["G"], Dm["g"][ok]
    gains = {"g12": C[:, 0] - C[:, 1], "g23": C[:, 1] - C[:, 2]}
    Ng = np.zeros((G, len(codes)))
    np.add.at(Ng, (g, ci[ok]), 1.0)
    W = P2.boot_w(G, n=n_draws, seed=SEED)
    out = {}
    for k in keys:
        v = gains[k][ok]
        Sg = np.zeros((G, len(codes)))
        np.add.at(Sg, (g, ci[ok]), v)
        point = FQ.spearman(y, Sg.sum(0) / Ng.sum(0), floor=False)
        draws = np.empty(n_draws)
        for j0 in range(0, n_draws, 250):
            Wc = W[j0:j0 + 250]
            S, N = Wc @ Sg, Wc @ Ng
            for i in range(len(Wc)):
                h = N[i] > 0
                draws[j0 + i] = FQ.spearman(y[h], S[i, h] / N[i, h], floor=False)
        out[k] = {"point": float(point), "ci": P2.ci(draws)}
    return out


def gamma_verdict(g2):
    """g2 = {body: {"point", "ci"}} for the two bodies: the rule of F-A8."""
    cis = [v["ci"] for v in g2.values()]
    if all(c[0] > 0 for c in cis):
        return "frequent more"
    if all(c[1] < 0 for c in cis):
        return "rare more"
    return "no relation"


def deciles(Dm, C):
    """Descriptive: mean g12 and g23 by decile of log f over the frame's positions."""
    x = Dm["lf"][Dm["c"]]
    edges = np.quantile(x, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 9)
    n = np.bincount(b, minlength=10)
    g12, g23 = C[:, 0] - C[:, 1], C[:, 1] - C[:, 2]
    return {"edges": edges.tolist(), "n": n.tolist(),
            "g12": (np.bincount(b, weights=g12, minlength=10) / np.maximum(n, 1)).tolist(),
            "g23": (np.bincount(b, weights=g23, minlength=10) / np.maximum(n, 1)).tolist()}


def value_block(Dm, bodies, Nd, opt=True, n_boot=None):
    """For one load Nd: F, Rv and the 1,000 chance tables; per body (C in `bodies`), their CE, F's and Rv's values
    against the chance mean with group-bootstrap intervals, the ranks, the pool, A's own allocation (bodies' "own"
    depths, if given), and the best code table (in-sample and cross-fitted over halves of the spatial groups)."""
    pres, size, F, Rv = code_tables(Dm, Nd)
    pidx = np.full(Dm["K"], -1)
    pidx[pres] = np.arange(len(pres))
    ci = pidx[Dm["c"]]
    N = float(len(ci))
    L = np.asarray(Nd) / N
    G, g = Dm["G"], Dm["g"]
    Ng = gsum(np.ones(len(ci)), g, G)
    W = P2.boot_w(G, seed=SEED) if n_boot is None else P2.boot_w(G, n=n_boot, seed=SEED)
    Kc = {b: np.stack([np.bincount(ci, weights=C[:, d], minlength=len(pres)) for d in range(3)], 1)
          for b, C in bodies.items()}
    # the chance tables: point CEs per body, their mean table, and their loads (GV3)
    ch = {b: np.empty(N_CH) for b in bodies}
    Tbar = np.zeros_like(F)
    load_dev = 0.0
    for k in range(N_CH):
        mx = chance_mixes(len(pres), size, Nd, k)
        Tbar += mx
        load_dev = max(load_dev, float(np.abs((mx * size[:, None]).sum(0) / N - L).max()))
        for b in bodies:
            ch[b][k] = (mx * Kc[b]).sum() / N
    Tbar /= N_CH
    for T in (F, Rv):
        load_dev = max(load_dev, float(np.abs((T * size[:, None]).sum(0) / N - L).max()))
    half = np.random.default_rng(HALF_SEED).permutation(G)
    halves = (np.isin(g, half[:G // 2]), np.isin(g, half[G // 2:]))
    out = {"load": L.tolist(), "N": int(N), "n_present_codes": int(len(pres)), "GV3_load_max_dev": load_dev}
    for b, C in bodies.items():
        e = {}
        ceF, ceR = (F * Kc[b]).sum() / N, (Rv * Kc[b]).sum() / N
        cm = float(ch[b].mean())
        p25, p975 = (float(np.percentile(ch[b], q)) for q in (2.5, 97.5))
        sF, sR, sM = (gsum(per_pos(T, ci, C), g, G) for T in (F, Rv, Tbar))
        bF, bR, bM = (boot_ce(W, s, Ng) for s in (sF, sR, sM))
        e.update({"ce_F": float(ceF), "ce_Rv": float(ceR), "ce_chance_mean": cm, "ce_chance_p2.5": p25,
                  "ce_chance_p97.5": p975, "ce_chance_min": float(ch[b].min()), "ce_chance_max": float(ch[b].max()),
                  "p_F": float((1 + (ch[b] <= ceF).sum()) / (N_CH + 1)),
                  "p_Rv": float((1 + (ch[b] <= ceR).sum()) / (N_CH + 1)),
                  "value_F": float(cm - ceF), "value_F_ci": P2.ci(bM - bF),
                  "value_Rv": float(cm - ceR), "value_Rv_ci": P2.ci(bM - bR)})
        for t in ("F", "Rv"):
            ce_t, ci_t = e[f"ce_{t}"], e[f"value_{t}_ci"]
            e[f"beats_{t}"] = bool(ce_t < p25 and ci_t[0] > 0)
            e[f"worse_{t}"] = bool(ce_t > p975 and ci_t[1] < 0)
        e["worth_F_bar"] = bool(e["value_F"] >= BAR)
        pool = float((L * C.mean(0)).sum())
        e["pool"] = pool
        e["pool_minus_chance_mean"] = float(pool - cm)
        e["chance_mean_table_ce"] = float((Tbar * Kc[b]).sum() / N)
        if opt:
            xo = lp_codes(Kc[b], size, Nd)
            ce_o = float((xo * Kc[b]).sum() / N)
            e["opt_in_sample_ce"] = ce_o
            e["opt_in_sample_value"] = float(cm - ce_o)
            e["GV3_opt_below_all"] = bool(ce_o <= min(ceF, ceR, ch[b].min()) + TOL_OPT)
            cf, cfF, shares = [], [], []
            for fit, sc in ((0, 1), (1, 0)):
                hf, hs = halves[fit], halves[sc]
                nf = np.bincount(ci[hf], minlength=len(pres)).astype(np.float64)
                okc = nf > 0
                Kf = np.stack([np.bincount(ci[hf], weights=C[hf, d], minlength=len(pres)) for d in range(3)], 1)
                T = np.tile(L, (len(pres), 1))
                T[okc] = lp_codes(Kf[okc], nf[okc], Nd)
                ce_T = per_pos(T, ci[hs], C[hs]).mean()
                ce_M = per_pos(Tbar, ci[hs], C[hs]).mean()
                ce_Fh = per_pos(F, ci[hs], C[hs]).mean()
                cf.append(float(ce_M - ce_T))
                cfF.append(float(ce_M - ce_Fh))
                shares.append(T[ci[hs]].mean(0).tolist())
            e["opt_cf_value"] = float(np.mean(cf))
            e["opt_cf_value_halves"] = cf
            e["F_value_same_halves"] = cfF
            e["opt_cf_realised_shares"] = shares
        out[b] = e
    return out, (pres, ci, F, Rv, Tbar)


# ================================================================================================= gates

def cmd_gates(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g1 = FX.s4e1_gates()
    se = json.loads((FQ.FEAT / "s5_e1.json").read_text())
    D, ce = frame_data()
    ctx_dev, load_dev, ctrl = 0.0, 0.0, {}
    for m, Dm in D.items():
        c = se["context"][MODS[m]]
        for b in ("R42", "R43", "A42", "A43"):
            for d in (1, 2, 3):
                ctx_dev = max(ctx_dev, abs(float(Dm["C"][b][:, d - 1].mean()) - c["mean_CE"][b][str(d)]))
        for b in A_:
            load_dev = max(load_dev, float(np.abs(load_counts(Dm, b) / len(Dm["c"]) - np.array(c["own_shares"][b])).max()))
        rr = (Dm["r"] - 1) % ce["R42"][2].shape[0]
        rolled = float(ce["R42"][2][rr, Dm["p"]].mean())
        ctrl[MODS[m]] = {"rolled_mean_CE2_R42": rolled, "stored": c["mean_CE"]["R42"]["2"],
                         "differs": bool(not np.isfinite(rolled) or abs(rolled - c["mean_CE"]["R42"]["2"]) > CTRL_CTX)}
    doc = {"rule": "mor-features.md §R12 (F-A8)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"),
           "GV1": bool(g1["all_pass"]), "GV1_stored": bool(se["S4E1_gates"]["all_pass"]),
           "GV2_context_max_abs_dev": ctx_dev, "GV2_load_max_abs_dev": load_dev,
           "GV2": bool(ctx_dev <= TOL_CTX and load_dev <= TOL_LOAD),
           "GV2_control": ctrl, "GV2_control_fires": bool(all(v["differs"] for v in ctrl.values())),
           "seconds": round(time.time() - t0, 1)}
    doc["all_pass"] = bool(doc["GV1"] and doc["GV1_stored"] and doc["GV2"] and doc["GV2_control_fires"])
    (OUT / "gates.json").write_text(json.dumps(doc, indent=1) + "\n")
    say("gates", {k: v for k, v in doc.items() if k not in ("GV2_control",)})
    return 0 if doc["all_pass"] else 1


# ================================================================================================= selftest

def planted(Dm, a_, seed, k, equal=False):
    """Planted costs on the real frame: C2 = C3 = base, C1 = C2 + g, g = 0.02 + a z(log f) + noise (SD 0.02)."""
    rng = np.random.default_rng([seed, Dm["m"], k])
    n = len(Dm["c"])
    base = 6.0 + rng.normal(0.0, 1.0, n)
    if equal:
        return np.stack([base, base, base], 1)
    z = Dm["lf"][Dm["c"]]
    z = (z - z.mean()) / z.std()
    g = 0.02 + a_ * z + rng.normal(0.0, 0.02, n)
    return np.stack([base + g, base, base], 1)


def verdict_pairs(blocks, t, pairs):
    """blocks[load][body] -> the rule of F-A8 for table t over the (body, load) pairs."""
    es = [blocks[ld][bd] for bd, ld in pairs]
    if all(e[f"beats_{t}"] for e in es):
        return "beats chance"
    if all(e[f"worse_{t}"] for e in es):
        return "worse than chance"
    return "no different from chance"


def cmd_selftest(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, _ = frame_data(units=False)
    cm = coupled_mods()
    res, ok = {}, []
    pp = (("P1", "A42"), ("P2", "A43"))
    for a_, name in ((0.03, "frequent_gain_more"), (-0.03, "rare_gain_more")):
        for m in cm:
            Dm = D[m]
            bodies = {"P1": planted(Dm, a_, 1, 1), "P2": planted(Dm, a_, 1, 2)}
            gam = {b: gamma(Dm, C, keys=("g12",))["g12"] for b, C in bodies.items()}
            gv = gamma_verdict(gam)
            blocks = {ld: value_block(Dm, bodies, load_counts(Dm, ld), opt=True)[0] for ld in A_}
            vF, vR = verdict_pairs(blocks, "F", pp), verdict_pairs(blocks, "Rv", pp)
            worth = {f"{bd}|{ld}": (blocks[ld][bd]["value_F"], blocks[ld]["load"][0]) for bd, ld in pp}
            if a_ > 0:
                want = (gv == "frequent more" and vF == "beats chance" and vR == "worse than chance"
                        and all(v >= BAR for v, l1 in worth.values() if l1 >= 0.1))
            else:
                want = gv == "rare more" and vF == "worse than chance" and vR == "beats chance"
            gv3 = all(blocks[ld][bd]["GV3_opt_below_all"] and blocks[ld]["GV3_load_max_dev"] <= TOL_LOAD
                      for bd, ld in pp)
            res[f"{name}|{MODS[m]}"] = {"gamma": gv, "gamma_points": {b: v["point"] for b, v in gam.items()},
                                        "F": vF, "Rv": vR, "value_F_and_L1": worth, "GV3": gv3,
                                        "pass": bool(want and gv3)}
            ok.append(res[f"{name}|{MODS[m]}"]["pass"])
            say(name, MODS[m], res[f"{name}|{MODS[m]}"])
    # the null: 20 noise seeds; F "no different from chance" and gamma12 "no relation" in >= 90% of seed x modality
    nF = nG = tot = 0
    for s in range(20):
        for m in cm:
            Dm = D[m]
            bodies = {"P1": planted(Dm, 0.0, 100 + s, 1), "P2": planted(Dm, 0.0, 100 + s, 2)}
            gam = {b: gamma(Dm, C, n_draws=500, keys=("g12",))["g12"] for b, C in bodies.items()}
            blocks = {ld: value_block(Dm, bodies, load_counts(Dm, ld), opt=False, n_boot=2000)[0] for ld in A_}
            nF += verdict_pairs(blocks, "F", pp) == "no different from chance"
            nG += gamma_verdict(gam) == "no relation"
            tot += 1
    res["null"] = {"F_no_different": nF, "gamma_no_relation": nG, "of": tot,
                   "pass": bool(nF >= 0.9 * tot and nG >= 0.9 * tot)}
    ok.append(res["null"]["pass"])
    say("null", res["null"])
    # equal costs: every value is 0
    worst = 0.0
    for m in cm:
        Dm = D[m]
        bodies = {"P1": planted(Dm, 0.0, 7, 1, equal=True), "P2": planted(Dm, 0.0, 7, 2, equal=True)}
        for ld in A_:
            blk = value_block(Dm, bodies, load_counts(Dm, ld), opt=True, n_boot=200)[0]
            for bd in bodies:
                e = blk[bd]
                own = Dm["dep"][ld] - 1
                own_v = e["ce_chance_mean"] - float(bodies[bd][np.arange(len(own)), own].mean())
                worst = max(worst, *(abs(x) for x in (e["value_F"], e["value_Rv"], e["pool_minus_chance_mean"],
                                                       e["opt_in_sample_value"], e["opt_cf_value"], own_v)))
    res["equal_costs"] = {"max_abs_value": worst, "pass": bool(worst <= TOL_EQ)}
    ok.append(res["equal_costs"]["pass"])
    say("equal costs", res["equal_costs"])
    doc = {"rule": "mor-features.md §R12 (F-A8)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": res,
           "all_pass": bool(all(ok)), "n_pass": int(sum(ok)), "of": len(ok), "seconds": round(time.time() - t0, 1)}
    (OUT / "selftest.json").write_text(json.dumps(doc, indent=1) + "\n")
    say(f"selftest {'PASS' if doc['all_pass'] else 'FAIL'} {doc['n_pass']}/{doc['of']}")
    return 0 if doc["all_pass"] else 1


# ================================================================================================= read

def cmd_read(a):
    t0 = time.time()
    gt = json.loads((OUT / "gates.json").read_text())
    st = json.loads((OUT / "selftest.json").read_text())
    if not (gt["all_pass"] and st["all_pass"]):
        raise SystemExit("a gate or the selftest fails: no read")
    cm = coupled_mods()
    D, _ = frame_data()
    res, gv3 = {}, True
    for m, Dm in D.items():
        say("read", MODS[m])
        bodies = {b: Dm["C"][b] for b in ("R42", "R43", "A42", "A43")}
        row = {"n_positions": int(len(Dm["c"])), "n_e1_codes": int(len(Dm["e1"])), "G": int(Dm["G"]),
               "coupled": bool(m in cm), "loads": {b: (load_counts(Dm, b) / len(Dm["c"])).tolist() for b in A_}}
        row["gamma"] = {b: gamma(Dm, Dm["C"][b]) for b in ("R42", "R43", "A42", "A43")}
        for k in ("g12", "g23"):
            row[f"gamma_{k}_verdict"] = gamma_verdict({b: row["gamma"][b][k] for b in RB})
        row["deciles"] = {b: deciles(Dm, Dm["C"][b]) for b in ("R42", "R43")}
        blocks = {}
        for ld in A_:
            bd = {b: bodies[b] for b in ("R42", "R43", ld)}
            blk, _ = value_block(Dm, bd, load_counts(Dm, ld), opt=True)
            for b in bd:
                e = blk[b]
                own = float(bd[b][np.arange(len(Dm["c"])), Dm["dep"][ld] - 1].mean())
                e["own_ce"] = own
                e["own_value_vs_chance"] = float(e["ce_chance_mean"] - own)
                e["own_value_vs_pool"] = float(e["pool"] - own)
                gv3 = gv3 and e["GV3_opt_below_all"]
            gv3 = gv3 and blk["GV3_load_max_dev"] <= TOL_LOAD
            blocks[ld] = blk
        row["value"] = {f"{bd}|{ld}": blocks[ld][bd] for bd, ld in PAIRS + CROSS + OWNB}
        row["value_load_meta"] = {ld: {k: blocks[ld][k] for k in ("load", "N", "n_present_codes", "GV3_load_max_dev")}
                                  for ld in A_}
        for t in ("F", "Rv"):
            row[f"verdict_{t}"] = verdict_pairs(blocks, t, PAIRS)
        row["worth_F"] = bool(row["verdict_F"] == "beats chance" and all(blocks[ld][bd]["value_F"] >= BAR
                                                                          for bd, ld in PAIRS))
        res[MODS[m]] = row
        say(MODS[m], {"gamma_g12": row["gamma_g12_verdict"], "gamma_g23": row["gamma_g23_verdict"],
                      "F": row["verdict_F"], "Rv": row["verdict_Rv"], "worth_F": row["worth_F"],
                      "value_F": [round(row["value"][f"{bd}|{ld}"]["value_F"], 5) for bd, ld in PAIRS]})
    pooled = {}
    Ntot = sum(r["n_positions"] for r in res.values())
    for key in [f"{bd}|{ld}" for bd, ld in PAIRS + CROSS + OWNB]:
        pooled[key] = {f: float(sum(r["n_positions"] * r["value"][key][f] for r in res.values()) / Ntot)
                       for f in ("value_F", "value_Rv", "own_value_vs_chance", "opt_cf_value", "opt_in_sample_value",
                                 "pool_minus_chance_mean")}
    doc = {"rule": "mor-features.md §R12 (F-A8)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "bar": BAR,
           "pairs": [list(p) for p in PAIRS], "cross": [list(p) for p in CROSS], "own_bodies": [list(p) for p in OWNB],
           "per_modality": res, "pooled_per_image_token": pooled, "n_image_tokens": Ntot,
           "gates": {"gates": gt["all_pass"], "selftest": st["all_pass"], "GV3": bool(gv3)},
           "seconds": round(time.time() - t0, 1)}
    (OUT / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    if not gv3:
        raise SystemExit("GV3 fails: the read is stored but not to be read")
    tables(doc)
    figure(doc)
    say("read done")
    return 0


def cmd_tables(a):
    doc = json.loads((OUT / "read.json").read_text())
    tables(doc)
    figure(doc)
    return 0


def f4(x):
    return f"{x:+.4f}"


def tables(doc):
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6, 3, 5)]
    L = ["### T24. Does an extra pass help frequent codes more? (F-A8; E1's cells 0..194 labelled by their input code; "
         "costs from R's bodies forced to depth 1, 2, 3, each the mean of gate seeds 0 and 1; γ = Spearman(log f, "
         "the code's mean gain) over E1 codes, 95% bootstrap over E1's spatial groups)", "",
         "| modality | γ12 R42 | γ12 R43 | g12 | γ23 R42 | γ23 R43 | g23 | mean g12, rarest → most frequent decile "
         "(R42 / R43) |", "|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        gm = r["gamma"]
        dc = r["deciles"]
        tag = "" if r["coupled"] else " (not coupled)"
        L.append(f"| {n}{tag} | " + " | ".join(
            [f"{gm['R42'][k]['point']:+.3f} [{gm['R42'][k]['ci'][0]:+.3f}, {gm['R42'][k]['ci'][1]:+.3f}] | "
             f"{gm['R43'][k]['point']:+.3f} [{gm['R43'][k]['ci'][0]:+.3f}, {gm['R43'][k]['ci'][1]:+.3f}] | "
             f"{r[f'gamma_{k}_verdict']}" for k in ("g12", "g23")])
            + f" | {dc['R42']['g12'][0]:.4f} → {dc['R42']['g12'][-1]:.4f} / "
              f"{dc['R43']['g12'][0]:.4f} → {dc['R43']['g12'][-1]:.4f} |")
    L.append("")
    L.append("On A's own bodies (descriptive; trained under A's routing), γ12: " + "; ".join(
        f"{n} {P[n]['gamma']['A42']['g12']['point']:+.3f} / {P[n]['gamma']['A43']['g12']['point']:+.3f}"
        for n in order) + ".")
    L += ["", "### T25. What \"frequent codes deep\" is worth at the learned router's own load (F-A8; nats per frame "
          "position of the modality; value = the mean CE of 1,000 chance code tables at the same load − the table's "
          f"CE; bar {doc['bar']:.3f}; R42's body at A42's load / R43's body at A43's load; p = the table's rank among "
          "the chance tables)", "",
          "| modality | load A42 / A43 (depth 1, 2, 3) | frequent deep: value [95% CI] (p) | verdict | worth "
          "pursuing | rare deep: value (p) | A's own allocation on R's body | best code table, cross-fitted | "
          "in-sample |", "|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        v = [r["value"][f"{bd}|{ld}"] for bd, ld in PAIRS]
        lo = " / ".join(", ".join(f"{x:.2f}" for x in r["loads"][b]) for b in A_)
        tag = "" if r["coupled"] else " (not coupled)"
        L.append(f"| {n}{tag} | {lo} | " + " / ".join(
            f"{e['value_F']:+.4f} [{e['value_F_ci'][0]:+.4f}, {e['value_F_ci'][1]:+.4f}] ({e['p_F']:.3f})" for e in v)
            + f" | {r['verdict_F']} | {'yes' if r['worth_F'] else 'no'} | "
            + " / ".join(f"{e['value_Rv']:+.4f} ({e['p_Rv']:.3f})" for e in v) + " | "
            + " / ".join(f4(e["own_value_vs_chance"]) for e in v) + " | "
            + " / ".join(f4(e["opt_cf_value"]) for e in v) + " | "
            + " / ".join(f4(e["opt_in_sample_value"]) for e in v) + " |")
    pl = doc["pooled_per_image_token"]
    L.append("| all six, per E1 image token | | " + " / ".join(f4(pl[f"{bd}|{ld}"]["value_F"]) for bd, ld in PAIRS)
             + " | | | " + " / ".join(f4(pl[f"{bd}|{ld}"]["value_Rv"]) for bd, ld in PAIRS) + " | "
             + " / ".join(f4(pl[f"{bd}|{ld}"]["own_value_vs_chance"]) for bd, ld in PAIRS) + " | "
             + " / ".join(f4(pl[f"{bd}|{ld}"]["opt_cf_value"]) for bd, ld in PAIRS) + " | "
             + " / ".join(f4(pl[f"{bd}|{ld}"]["opt_in_sample_value"]) for bd, ld in PAIRS) + " |")
    L += ["", "Crossed pairs (R42 at A43's load / R43 at A42's load), frequent deep: " + "; ".join(
        f"{n} {P[n]['value']['R42|A43']['value_F']:+.4f} / {P[n]['value']['R43|A42']['value_F']:+.4f}" for n in order)
        + ".", "",
        "A's own bodies at their own loads (descriptive; these bodies adapted to A's routing), frequent deep / A's "
        "own allocation, against the chance tables: " + "; ".join(
            f"{n} A42 {P[n]['value']['A42|A42']['value_F']:+.4f} / {P[n]['value']['A42|A42']['own_value_vs_chance']:+.4f}"
            f", A43 {P[n]['value']['A43|A43']['value_F']:+.4f} / {P[n]['value']['A43|A43']['own_value_vs_chance']:+.4f}"
            for n in order) + ".", "",
        "The pool (each position at the load's mix) against the chance tables' mean, largest |difference|: "
        f"{max(abs(P[n]['value'][k]['pool_minus_chance_mean']) for n in order for k in P[n]['value']):.1e}. "
        "Gates: " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + "."]
    text = "\n".join(L) + "\n"
    (OUT / "tables_value.md").write_text(text)
    FQ.put_section("\n### T24.", text)


def figure(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6)]
    fig, ax = plt.subplots(2, 4, figsize=(15.5, 7.8), gridspec_kw={"height_ratios": [1, 1.05]})
    for j, n in enumerate(order):
        r = P[n]
        a0 = ax[0, j]
        for b, col in (("R42", C1), ("R43", C2)):
            y = np.array(r["deciles"][b]["g12"])
            a0.plot(np.arange(1, 11), y, "-o", color=col, lw=2, ms=4, label=f"{b}'s body")
        a0.set_title(f"{n}: gain from a second pass", fontsize=11, color=TX, loc="left")
        a0.set_xlabel("train frequency decile (rare → frequent)", fontsize=9, color=TX2)
        if j == 0:
            a0.set_ylabel("mean g12 = CE(d1) − CE(d2), nats", fontsize=9, color=TX2)
            a0.legend(frameon=False, fontsize=9)
        a0.set_xticks(range(1, 11))
        a1 = ax[1, j]
        labs = ["frequent\ndeep", "rare\ndeep", "A's\nown", "best code\ntable (cf)"]
        keys = ("value_F", "value_Rv", "own_value_vs_chance", "opt_cf_value")
        x = np.arange(len(labs))
        for i, ((bd, ld), col) in enumerate(zip(PAIRS, (C1, C2))):
            e = r["value"][f"{bd}|{ld}"]
            vals = [e[k] for k in keys]
            a1.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=col, label=f"{bd}'s body, {ld}'s load")
            for t, k in ((0, "value_F_ci"), (1, "value_Rv_ci")):
                lo, hi = e[k]
                a1.plot([x[t] + (i - 0.5) * 0.36] * 2, [lo, hi], color=TX, lw=1)
        a1.axhline(0, color=GR, lw=1)
        for s in (1, -1):
            a1.axhline(s * doc["bar"], color=TX2, lw=1, ls="--")
        a1.set_xticks(x)
        a1.set_xticklabels(labs, fontsize=8.5, color=TX)
        a1.set_title(f"{n}: value", fontsize=11, color=TX, loc="left")
        if j == 0:
            a1.set_ylabel("against 1,000 chance code tables,\nnats per position (dashes: ±0.002)", fontsize=9,
                          color=TX2)
            a1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2)
        for a_ in (a0, a1):
            for s in ("top", "right"):
                a_.spines[s].set_visible(False)
            a_.tick_params(colors=TX2, labelsize=8.5)
    fig.suptitle("Is \"frequent codes go deep\" worth anything? R's bodies, E1, at the learned routers' own loads "
                 "(F-A8)", fontsize=12.5, color=TX, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "fig_value.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gates", "selftest", "read", "tables"):
        sp.add_parser(name)
    a = ap.parse_args()
    return {"gates": cmd_gates, "selftest": cmd_selftest, "read": cmd_read, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
