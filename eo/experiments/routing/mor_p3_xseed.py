#!/usr/bin/env python
"""Paper C, MoR, image features: is each learned body bound to its own router's per-code depth table? Design, rules and
gates: /data/enric/reports/paper_c/mor_router_inputs/notes/mor-xseed.md §X0 (2026-12-21 23:00 CET) and §X0' (23:03 CET),
fixed before any number of it. Runs in the a2seg env (numpy, scipy), on the CPU; no model is loaded.

S8's claim 21 (descriptive): router and body agree through adaptation, not because the router found where depth helps.
On each learned body A_b (b = 42, 43) at its own load L_b, in F-A8's forced-depth frame (E1's cells 0..194, positions
labelled by their input code; a table's CE is costed from whole-row forced depths), this compares
  O_b  its own router's per-code table: E1 codes ranked by the code's mean expected depth at 3300 (F-A6's measure), cut
       to L_b; codes with fewer than 5 cells take the load's mix,
  X_b  the other seed's table, built the same way from the other router and cut to L_b,
  F, Rv and F-A8's 1,000 chance code tables, and A_b's real per-position allocation;
and the same O_b and X_b on R_b's body (the random-router body with A_b's data order), the neutral reference.

    gates     GX0 (the stored gates read here), GX1 (the tables' inputs reproduce F-A6's kappa, and M-A1's capture agrees
              with Tier X; controls: rows rolled by one), GX2 (F-A8's stored read reproduced for A42|A42, A43|A43,
              R42|A42 and R43|A43; control: chance seeds shifted by one), GX3's fill check (control: ascending order)
    selftest  planted tables and costs on the real frame: X0's eight cases
    read      the rules and the descriptive reads -> xseed/read.json; GX3's loads and LP floor; tables XS1-XS3
              (xseed/tables_xseed.md)
    tables    XS1-XS3 again, from the stored read.json

Outputs: /data/enric/reports/paper_c/mor_point2/features/xseed/. features/tables.md is not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mor_p3_freq as FQ          # noqa: E402  F-A6: the E1 frame, E1 codes, log f, Spearman, Tier X's D
import mor_p3_value as MV         # noqa: E402  F-A8: costs, loads, fill, F and Rv, chance tables, the LP, the bootstrap
import mor_p3_kappa as MK         # noqa: E402  F-A9: M-A1's fp32 capture -> D

P2 = MV.P2
OUT = FQ.FEAT / "xseed"
RULE = "mor-xseed.md §X0 (2026-12-21 23:00 CET) and §X0' (23:03 CET)"
MODS, A_ = FQ.MODS, FQ.A_
OTHER = {"A42": "A43", "A43": "A42"}
RREF = {"A42": "R42", "A43": "R43"}                # A_b's data order: F-A8's pairs
ORDER = (1, 2, 4, 6, 3, 5)                         # the four coupled modalities first
SEED, N_CH, HALF_SEED, BAR = MV.SEED, MV.N_CH, MV.HALF_SEED, MV.BAR
MIN_CELLS = FQ.MIN_CELLS
TOL_K, CTRL_K, TOL_CAP, CTRL_CAP = 1e-9, 1e-6, 1e-4, 0.5
TOL_EQ, TOL_OPT, TOL_LOAD = 1e-12, 1e-9, 1e-12
A_PLANT, N_NULL, NULL_BOOT, NULL_SHARE = 0.03, 20, 2000, 0.9
POOL = ("vO", "vX", "vAlloc", "vF", "vRv", "dA", "dR", "did")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jf(x):
    """JSON-safe: numpy scalars and arrays to Python."""
    if isinstance(x, dict):
        return {str(k): jf(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jf(v) for v in x]
    if isinstance(x, np.ndarray):
        return jf(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


# ================================================================================================= data

def tierx_D(b):
    """F-A6's D_real: Tier X's CPU pass at checkpoint-3300, D = sum_d d softmax(logits), (4416, 989)."""
    return np.load(FQ.OUT / f"x_{b}.npz")["D_real"]


def capture_D(b):
    """v2: M-A1's fp32 capture at checkpoint-3300, D as mor_p3_kappa computes it."""
    return MK.capture(b, 3300)[1]


def code_mean(V, r, p, c, K, roll=0):
    """Every code's mean of V over its frame positions (F-A6's code_means: non-finite values dropped); NaN where absent.
    roll: read each position from the row `roll` rows before (a control)."""
    v = V[(r - roll) % V.shape[0], p].astype(np.float64)
    ok = np.isfinite(v)
    s = np.bincount(c[ok], weights=v[ok], minlength=K)
    n = np.bincount(c[ok], minlength=K)
    out = np.full(K, np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


def raw_groups():
    """Every E1 row's spatial group by its raw id (0..255), for the pooled bootstrap."""
    from eo.routing import stats as RS
    rows = np.load(MV.FX.READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    return RS.eval_groups(rows)


def bundle(Dm, graw=None):
    """The modality's present codes (F-A8's order), their position counts, each position's index into them, the E1
    mask, and the spatial groups."""
    n = np.bincount(Dm["c"], minlength=Dm["K"])
    pres = np.flatnonzero(n)
    pidx = np.full(Dm["K"], -1)
    pidx[pres] = np.arange(len(pres))
    ci = pidx[Dm["c"]]
    fb = {"m": Dm["m"], "pres": pres, "n": n[pres].astype(np.float64), "ci": ci, "N": float(len(ci)),
          "e1": np.isin(pres, Dm["e1"]), "g": Dm["g"], "G": int(Dm["G"]),
          "Ng": MV.gsum(np.ones(len(ci)), Dm["g"], Dm["G"])}
    if graw is not None:
        fb["graw"] = graw[Dm["r"]]
        fb["G_all"] = int(graw.max()) + 1
    return fb


def kcost(fb, C):
    """Per present code, the sum of C_d over its positions (n_present, 3): F-A8's Kc."""
    return np.stack([np.bincount(fb["ci"], weights=C[:, d], minlength=len(fb["pres"])) for d in range(3)], 1)


# ================================================================================================= tables

def score_table(score, size, Nd, rank):
    """A code table at the depth counts Nd = (N1, N2, N3) over units of `size` positions: the units in `rank`, ordered
    by `score` (highest first), fill depth 3, then 2, then 1 (MV.fill; equal scores are one group with one mix, the group
    on a boundary split); every other unit gets the load's mix, so that the table holds the load exactly. Returns the
    mixes (len(size), 3)."""
    size = np.asarray(size, np.float64)
    L = np.asarray(Nd, np.float64) / size.sum()
    mix = np.tile(L, (len(size), 1))
    idx = np.flatnonzero(rank)
    if len(idx):
        s = np.asarray(score, np.float64)[idx]
        assert np.isfinite(s).all(), "a ranked code has no score"
        vals, gi = np.unique(s, return_inverse=True)                      # ascending
        gsize = np.bincount(gi, weights=size[idx])
        mix[idx] = MV.fill(np.arange(len(vals))[::-1], gsize, L * gsize.sum())[gi]
    return mix


def load_dev(T, size, Nd):
    size = np.asarray(size, np.float64)
    return float(np.abs((T * size[:, None]).sum(0) / size.sum() - np.asarray(Nd, np.float64) / size.sum()).max())


def deep_first(T, score, size, rank):
    """Among the ranked units, the position-weighted mean score at each depth that holds any of them (3, 2, 1): True
    iff it falls strictly from each depth to the next shallower one."""
    w = T[rank] * np.asarray(size, np.float64)[rank][:, None]
    mass = w.sum(0)
    md = [float((w[:, d] * np.asarray(score)[rank]).sum() / mass[d]) for d in (2, 1, 0) if mass[d] > 1e-9]
    return bool(len(md) >= 2 and all(x > y for x, y in zip(md, md[1:]))), md


def overlap(T1, T2, size):
    """The share of positions two tables give the same depth mix: sum_c n_c sum_d min(T1, T2) / N."""
    return float((np.minimum(T1, T2).sum(1) * size).sum() / size.sum())


# ================================================================================================= measures

def chance(fb, Nd, Kcs, shift=0):
    """F-A8's 1,000 chance tables at Nd (seeds CH_SEED + k + shift): each body's CE per table, the mean table and the
    largest load deviation (as MV.value_block)."""
    N = fb["N"]
    L = np.asarray(Nd, np.float64) / N
    ch = {b: np.empty(N_CH) for b in Kcs}
    Tbar = np.zeros((len(fb["pres"]), 3))
    dev = 0.0
    for k in range(N_CH):
        mx = MV.chance_mixes(len(fb["pres"]), fb["n"], Nd, k + shift)
        Tbar += mx
        dev = max(dev, float(np.abs((mx * fb["n"][:, None]).sum(0) / N - L).max()))
        for b, Kc in Kcs.items():
            ch[b][k] = (mx * Kc).sum() / N
    return ch, Tbar / N_CH, dev


def series(fb, T, C):
    """A table's per-position cost on a body."""
    return MV.per_pos(T, fb["ci"], C)


def draws(fb, x, W):
    """F-A8's group bootstrap of a per-position mean: (W @ group sums) / (W @ group counts)."""
    return MV.boot_ce(W, MV.gsum(x, fb["g"], fb["G"]), fb["Ng"])


def vs_chance(ce, b_t, ch, b_m):
    """F-A8's rule for one table on one body: value = chance mean - CE, its interval (paired draws), its rank."""
    cm = float(ch.mean())
    p25, p975 = (float(np.percentile(ch, q)) for q in (2.5, 97.5))
    civ = P2.ci(b_m - b_t)
    beats = bool(ce < p25 - TOL_EQ and civ[0] > TOL_EQ)               # X0'': every comparison clears 1e-12
    worse = bool(ce > p975 + TOL_EQ and civ[1] < -TOL_EQ)
    return {"ce": float(ce), "value": float(cm - ce), "value_ci": civ,
            "p": float((1 + (ch <= ce).sum()) / (N_CH + 1)),
            "verdict": "beats" if beats else ("worse" if worse else "no different")}


def bound_of(ci_a, ci_d):
    if ci_a[0] > TOL_EQ and ci_d[0] > TOL_EQ:
        return "own"
    if ci_a[1] < -TOL_EQ and ci_d[1] < -TOL_EQ:
        return "other"
    return "none"


def seed_read(fb, Nd, sc_own, sc_oth, CA, CR, W, rank=None, extra=None, depA=None, pre=None, pool=False):
    """One seed: A_b's body CA and R_b's body CR at A_b's load Nd. The own and the other table from the per-code scores
    (over the present codes; ranked where `rank`, by default the E1 codes); F-A8's chance tables. Returns X0's atoms,
    the numbers, the tables, and (pool) the raw-group sums of the pooled series. extra: {name: mixes}, read against
    chance on A's body; depA: A_b's real per-position depths; pre: a previous call's chance part, reused."""
    rank = fb["e1"] if rank is None else rank
    O = score_table(sc_own, fb["n"], Nd, rank)
    X = score_table(sc_oth, fb["n"], Nd, rank)
    if pre is None:
        KA, KR = kcost(fb, CA), kcost(fb, CR)
        ch, Tbar, cdev = chance(fb, Nd, {"A": KA, "R": KR})
        sMA, sMR = series(fb, Tbar, CA), series(fb, Tbar, CR)
        pre = {"KA": KA, "KR": KR, "ch": ch, "Tbar": Tbar, "cdev": cdev, "sMA": sMA,
               "bMA": draws(fb, sMA, W), "bMR": draws(fb, sMR, W)}
    KA, KR, ch = pre["KA"], pre["KR"], pre["ch"]
    N = fb["N"]
    s = {(t, k): series(fb, T, C) for t, T in (("O", O), ("X", X)) for k, C in (("A", CA), ("R", CR))}
    ce = {("O", "A"): (O * KA).sum() / N, ("X", "A"): (X * KA).sum() / N,
          ("O", "R"): (O * KR).sum() / N, ("X", "R"): (X * KR).sum() / N}
    bd = {k: draws(fb, v, W) for k, v in s.items()}
    res = {"O": vs_chance(ce[("O", "A")], bd[("O", "A")], ch["A"], pre["bMA"]),
           "X": vs_chance(ce[("X", "A")], bd[("X", "A")], ch["A"], pre["bMA"]),
           "O_on_R": vs_chance(ce[("O", "R")], bd[("O", "R")], ch["R"], pre["bMR"]),
           "X_on_R": vs_chance(ce[("X", "R")], bd[("X", "R")], ch["R"], pre["bMR"])}
    dA_d = bd[("X", "A")] - bd[("O", "A")]
    dR_d = bd[("X", "R")] - bd[("O", "R")]
    res.update({"dA": float(ce[("X", "A")] - ce[("O", "A")]), "dA_ci": P2.ci(dA_d),
                "dR": float(ce[("X", "R")] - ce[("O", "R")]), "dR_ci": P2.ci(dR_d)})
    res["did"] = res["dA"] - res["dR"]
    res["did_ci"] = P2.ci(dA_d - dR_d)
    res["bound"] = bound_of(res["dA_ci"], res["did_ci"])
    res["flag"] = res["O_on_R"]["verdict"] == "beats"
    cmA, cmR = float(ch["A"].mean()), float(ch["R"].mean())
    res["chance"] = {k: {"mean": float(ch[k].mean()), "p2.5": float(np.percentile(ch[k], 2.5)),
                         "p97.5": float(np.percentile(ch[k], 97.5)), "min": float(ch[k].min()),
                         "max": float(ch[k].max())} for k in ("A", "R")}
    devs = {"chance": pre["cdev"], "O": load_dev(O, fb["n"], Nd), "X": load_dev(X, fb["n"], Nd)}
    ser = {}
    for name, T in (extra or {}).items():
        devs[name] = load_dev(T, fb["n"], Nd)
        xa = series(fb, T, CA)
        res[name] = vs_chance((T * KA).sum() / N, draws(fb, xa, W), ch["A"], pre["bMA"])
        xr = series(fb, T, CR)
        res[name + "_on_R"] = vs_chance((T * KR).sum() / N, draws(fb, xr, W), ch["R"], pre["bMR"])
        ser[name] = xa
    if depA is not None:
        ar = np.arange(len(fb["ci"]))
        xa, xr = CA[ar, depA - 1], CR[ar, depA - 1]
        res["alloc"] = vs_chance(float(xa.mean()), draws(fb, xa, W), ch["A"], pre["bMA"])
        res["alloc_on_R"] = vs_chance(float(xr.mean()), draws(fb, xr, W), ch["R"], pre["bMR"])
        res["table_keeps"] = (res["O"]["value"] / res["alloc"]["value"]) if res["alloc"]["value"] else None
        ser["alloc"] = xa
    res["load_dev"] = devs
    res["pool_minus_chance_mean"] = {"A": float((Nd / N * KA.sum(0) / N).sum() - cmA),
                                     "R": float((Nd / N * KR.sum(0) / N).sum() - cmR)}
    out = {"atoms": res, "O": O, "X": X, "pre": pre}
    if pool:
        sMA = pre["sMA"]
        pp = {"vO": sMA - s[("O", "A")], "vX": sMA - s[("X", "A")], "dA": s[("X", "A")] - s[("O", "A")],
              "dR": s[("X", "R")] - s[("O", "R")]}
        pp["did"] = pp["dA"] - pp["dR"]
        for name, key in (("alloc", "vAlloc"), ("F", "vF"), ("Rv", "vRv")):
            if name in ser:
                pp[key] = sMA - ser[name]
        out["pool"] = {k: np.bincount(fb["graw"], weights=v, minlength=fb["G_all"]) for k, v in pp.items()}
    return out


def verdict(at):
    """X0's verdict, claim reading (with X0''s order) and worth pursuing, from the two seeds' atoms."""
    a = [at[b] for b in A_]
    ob = [x["O"]["verdict"] == "beats" for x in a]
    xb = [x["X"]["verdict"] == "beats" for x in a]
    own = [x["bound"] == "own" for x in a]
    if not any(ob):
        v = "neither"
    elif not all(ob):
        v = "mixed"
    elif all(own):
        v = "bound and shared" if all(xb) else "bound per seed"
    elif all(xb):
        v = "shared"
    else:
        v = "mixed"
    flags = [bool(x["flag"]) for x in a]
    if all(flags):
        c = "not supported"
    elif v == "neither":
        c = "not per code"
    elif v in ("bound per seed", "bound and shared", "shared") and not any(flags):
        c = "supported"
    else:
        c = "no reading"
    if v in ("bound per seed", "bound and shared"):
        worth = bool(all(x["dA"] >= BAR and x["did"] >= BAR for x in a))
    elif v == "shared":
        worth = bool(all(x["X"]["value"] >= BAR for x in a))
    else:
        worth = None
    return {"verdict": v, "claim21": c, "worth": worth, "flags": flags, "bound": [x["bound"] for x in a],
            "O": [x["O"]["verdict"] for x in a], "X": [x["X"]["verdict"] for x in a]}


def claim_overall(readings):
    """Claim 21 at the code level, over the four primary modalities' readings."""
    s = sum(r == "supported" for r in readings)
    n = sum(r == "not supported" for r in readings)
    if s >= 3 and n == 0:
        return "supported"
    if n >= 2:
        return "not supported"
    return "partly"


def crossfit(fb, Dm, Dpos, b, Nd, CA, CR):
    """v3: in each direction, both routers' D-bar from the fitting half's positions (codes with >= 5 cells there are
    ranked), the tables cut to L_b over the scoring half's positions, and Delta_A, Delta_R and DiD scored there."""
    G, g = fb["G"], fb["g"]
    half = np.random.default_rng(HALF_SEED).permutation(G)
    halves = (np.isin(g, half[:G // 2]), np.isin(g, half[G // 2:]))
    L = np.asarray(Nd, np.float64) / fb["N"]
    r, p, c, K = Dm["r"], Dm["p"], Dm["c"], Dm["K"]
    dirs, dev = [], 0.0
    for fit, sc in ((0, 1), (1, 0)):
        hf, hs = halves[fit], halves[sc]
        cnt_f = np.bincount(c[hf], minlength=K)
        dbar = {k: code_mean(Dpos[k], r[hf], p[hf], c[hf], K) for k in A_}
        ns = np.bincount(c[hs], minlength=K)
        ps = np.flatnonzero(ns)
        pidx = np.full(K, -1)
        pidx[ps] = np.arange(len(ps))
        cs = pidx[c[hs]]
        size = ns[ps].astype(np.float64)
        Nd_s = L * size.sum()
        rank = cnt_f[ps] >= MIN_CELLS
        O = score_table(dbar[b][ps], size, Nd_s, rank)
        X = score_table(dbar[OTHER[b]][ps], size, Nd_s, rank)
        dev = max(dev, load_dev(O, size, Nd_s), load_dev(X, size, Nd_s))
        ce = {(t, k): float(MV.per_pos(T, cs, C[hs]).mean()) for t, T in (("O", O), ("X", X))
              for k, C in (("A", CA), ("R", CR))}
        dA, dR = ce[("X", "A")] - ce[("O", "A")], ce[("X", "R")] - ce[("O", "R")]
        dirs.append({"fit_half": fit, "dA": dA, "dR": dR, "did": dA - dR, "ranked_share": float(size[rank].sum() / size.sum())})
    return {"dA": float(np.mean([d["dA"] for d in dirs])), "dR": float(np.mean([d["dR"] for d in dirs])),
            "did": float(np.mean([d["did"] for d in dirs])), "directions": dirs, "load_dev": dev}


def xalloc(fb, Dm, b, CA, W):
    """The other seed's real allocation on A_b's body, against F-A8's chance tables at the other seed's load on it."""
    bo = OTHER[b]
    Nd = MV.load_counts(Dm, bo)
    KA = kcost(fb, CA)
    ch, Tbar, dev = chance(fb, Nd, {"A": KA})
    bM = draws(fb, series(fb, Tbar, CA), W)
    x = CA[np.arange(len(fb["ci"])), Dm["dep"][bo] - 1]
    r = vs_chance(float(x.mean()), draws(fb, x, W), ch["A"], bM)
    r["load"] = (np.asarray(Nd) / fb["N"]).tolist()
    r["chance_load_dev"] = dev
    return r


# ================================================================================================= gates

def stored():
    return {"value": json.loads((MV.OUT / "read.json").read_text()),
            "freq": json.loads((FQ.OUT / "read.json").read_text())}


def cmd_gates(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vg = json.loads((MV.OUT / "gates.json").read_text())
    vs = json.loads((MV.OUT / "selftest.json").read_text())
    kg = json.loads((MK.OUT / "gates.json").read_text())
    S = stored()
    gx0 = {"F-A8 gates": bool(vg["all_pass"]), "F-A8 selftest": bool(vs["all_pass"]),
           "F-A8 read gates": bool(all(S["value"]["gates"].values())),
           "F-A6 read gates": bool(all(S["freq"]["gates"].values())), "F-A9 gates": bool(kg["all_pass"])}
    say("GX0", gx0)
    off, K = FQ.vocab()
    _, lf = FQ.freqs()
    D, _ = MV.frame_data()
    Dx = {b: tierx_D(b) for b in A_}
    Dc = {b: capture_D(b) for b in A_}
    gx1, gx2, gx3 = {}, {}, {}
    for m in ORDER:
        Dm, n = D[m], MODS[m]
        r, p, c = Dm["r"], Dm["p"], Dm["c"]
        codes = Dm["e1"]
        fb = bundle(Dm)
        W = P2.boot_w(fb["G"], seed=SEED)
        dbar = {}
        for b in A_:
            # GX1: the tables' inputs
            db = code_mean(Dx[b], r, p, c, K[m])
            dbar[b] = db
            k = FQ.spearman(lf[m][codes], db[codes])
            ks = S["freq"]["per_modality"][n][b]["k_real"]
            dr = code_mean(Dx[b], r, p, c, K[m], roll=1)
            kr = FQ.spearman(lf[m][codes], dr[codes]) if np.isfinite(dr[codes]).all() else float("nan")
            dcap = code_mean(Dc[b], r, p, c, K[m])
            dcr = code_mean(Dc[b], r, p, c, K[m], roll=1)
            pres = fb["pres"]
            capdev = float(np.abs(dcap[pres] - db[pres]).max())
            cshare = float(np.mean(~(np.abs(dcr[pres] - db[pres]) <= TOL_CAP)))
            gx1[f"{n}|{b}"] = {"kappa": k, "kappa_stored": ks, "abs_diff": abs(k - ks), "pass_kappa": bool(abs(k - ks) <= TOL_K),
                               "rolled_kappa": kr, "control_kappa_fires": bool(not np.isfinite(kr) or abs(kr - ks) > CTRL_K),
                               "capture_max_abs_dev": capdev, "pass_capture": bool(capdev <= TOL_CAP),
                               "rolled_capture_share_differs": cshare, "control_capture_fires": bool(cshare >= CTRL_CAP)}
        for b in A_:
            # GX2: F-A8's stored read, for A_b|A_b and R_b|A_b
            Nd = MV.load_counts(Dm, b)
            rb = RREF[b]
            CA, CR = Dm["C"][b], Dm["C"][rb]
            KA, KR = kcost(fb, CA), kcost(fb, CR)
            ch, Tbar, cdev = chance(fb, Nd, {"A": KA, "R": KR})
            pres, size, F, Rv = MV.code_tables(Dm, Nd)
            assert np.array_equal(pres, fb["pres"]) and np.array_equal(size, fb["n"])
            bMA, bMR = draws(fb, series(fb, Tbar, CA), W), draws(fb, series(fb, Tbar, CR), W)
            ar = np.arange(len(c))
            for body, Kc, C, bM, key in (("A", KA, CA, bMA, f"{b}|{b}"), ("R", KR, CR, bMR, f"{rb}|{b}")):
                st = S["value"]["per_modality"][n]["value"][key]
                cs = ch[body]
                ceF, ceR = (F * Kc).sum() / fb["N"], (Rv * Kc).sum() / fb["N"]
                bF, bR = draws(fb, series(fb, F, C), W), draws(fb, series(fb, Rv, C), W)
                xo = MV.lp_codes(Kc, size, Nd)
                mine = {"ce_chance_mean": float(cs.mean()), "ce_chance_p2.5": float(np.percentile(cs, 2.5)),
                        "ce_chance_p97.5": float(np.percentile(cs, 97.5)), "ce_chance_min": float(cs.min()),
                        "ce_chance_max": float(cs.max()), "ce_F": float(ceF), "ce_Rv": float(ceR),
                        "p_F": float((1 + (cs <= ceF).sum()) / (N_CH + 1)),
                        "p_Rv": float((1 + (cs <= ceR).sum()) / (N_CH + 1)),
                        "own_ce": float(C[ar, Dm["dep"][b] - 1].mean())}
                devs = {k: abs(v - st[k]) for k, v in mine.items()}
                for k2, bt in (("value_F_ci", bF), ("value_Rv_ci", bR)):
                    civ = P2.ci(bM - bt)
                    devs[k2] = max(abs(civ[0] - st[k2][0]), abs(civ[1] - st[k2][1]))
                dopt = abs(float((xo * Kc).sum() / fb["N"]) - st["opt_in_sample_ce"])
                chs, _, _ = chance(fb, Nd, {body: Kc}, shift=1)
                cdiff = abs(float(chs[body].mean()) - st["ce_chance_mean"])
                gx2[f"{n}|{key}"] = {"max_abs_dev": max(devs.values()), "devs": devs, "opt_abs_dev": dopt,
                                     "pass": bool(max(devs.values()) <= TOL_EQ and dopt <= TOL_OPT),
                                     "shifted_chance_mean_abs_diff": cdiff, "control_fires": bool(cdiff > TOL_EQ)}
            # GX3: the fill runs deep-first (O, X); control: O in ascending order
            O = score_table(dbar[b][fb["pres"]], fb["n"], Nd, fb["e1"])
            X = score_table(dbar[OTHER[b]][fb["pres"]], fb["n"], Nd, fb["e1"])
            Oa = score_table(-dbar[b][fb["pres"]], fb["n"], Nd, fb["e1"])
            okO, mdO = deep_first(O, dbar[b][fb["pres"]], fb["n"], fb["e1"])
            okX, mdX = deep_first(X, dbar[OTHER[b]][fb["pres"]], fb["n"], fb["e1"])
            okA, mdA = deep_first(Oa, dbar[b][fb["pres"]], fb["n"], fb["e1"])
            gx3[f"{n}|{b}"] = {"O_deep_first": okO, "O_mean_dbar_by_depth_3_2_1": mdO, "X_deep_first": okX,
                               "X_mean_dbar_by_depth_3_2_1": mdX, "control_ascending_fails": bool(not okA),
                               "ascending_mean_dbar_by_depth": mdA,
                               "load_dev": max(load_dev(O, fb["n"], Nd), load_dev(X, fb["n"], Nd), cdev)}
            say(n, b, "GX1", {k: gx1[f"{n}|{b}"][k] for k in ("pass_kappa", "control_kappa_fires", "pass_capture",
                                                               "control_capture_fires")},
                "GX2", {k: (gx2[f"{n}|{k}"]["pass"], gx2[f"{n}|{k}"]["control_fires"]) for k in (f"{b}|{b}", f"{rb}|{b}")},
                "GX3", (okO, okX, not okA))
    doc = {"rule": RULE, "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "GX0": gx0, "GX1": gx1, "GX2": gx2, "GX3_fill": gx3}
    doc["pass"] = {
        "GX0": bool(all(gx0.values())),
        "GX1": bool(all(v["pass_kappa"] and v["pass_capture"] for v in gx1.values())),
        "GX1_controls": bool(all(v["control_kappa_fires"] and v["control_capture_fires"] for v in gx1.values())),
        "GX2": bool(all(v["pass"] for v in gx2.values())),
        "GX2_control": bool(all(v["control_fires"] for v in gx2.values())),
        "GX3_fill": bool(all(v["O_deep_first"] and v["X_deep_first"] and v["load_dev"] <= TOL_LOAD for v in gx3.values())),
        "GX3_control": bool(all(v["control_ascending_fails"] for v in gx3.values()))}
    doc["all_pass"] = bool(all(doc["pass"].values()))
    doc["seconds"] = round(time.time() - t0, 1)
    (OUT / "gates.json").write_text(json.dumps(jf(doc), indent=1) + "\n")
    say("gates", "PASS" if doc["all_pass"] else "FAIL", doc["pass"])
    return 0 if doc["all_pass"] else 1


# ================================================================================================= selftest

def plant(fb, h, a_, seed, equal=False):
    """Planted costs on the real frame: C_3 = base (N(6, 1)), C_2 = C_3 + g23, C_1 = C_2 + g12, with g12 = 0.02 +
    a z(h) + noise and g23 = 0.01 + a z(h) + noise (noise SD 0.02), z = the code score h standardised over positions;
    equal: C_1 = C_2 = C_3 = base."""
    rng = np.random.default_rng(seed)
    n = len(fb["ci"])
    base = 6.0 + rng.normal(0.0, 1.0, n)
    if equal:
        return np.stack([base, base, base], 1)
    z = np.zeros(n) if h is None else h[fb["ci"]]
    if h is not None:
        z = (z - z.mean()) / z.std()
    g12 = 0.02 + a_ * z + rng.normal(0.0, 0.02, n)
    g23 = 0.01 + a_ * z + rng.normal(0.0, 0.02, n)
    return np.stack([base + g23 + g12, base + g23, base], 1)


CASES = ("bound", "bound_shared", "shared_better", "identical", "mixed", "found", "equal")


def case_inputs(fb, m, case, seed=SEED):
    """X0's planted case: per seed (A42, A43) the own score, the A-like body's costs and the R-like body's costs."""
    rng = np.random.default_rng([seed, m, CASES.index(case) if case in CASES else 99])
    u, v, w, r42, r43 = rng.normal(size=(5, len(fb["pres"])))
    tab = {"bound": (u, v), "bound_shared": (u, 0.6 * u + 0.8 * v), "shared_better": (w, 0.8 * w + 0.6 * v),
           "identical": (u, u), "mixed": (u, v), "found": (u, v), "equal": (u, v), "null": (u, v)}[case]
    sc = dict(zip(A_, tab))
    out = {}
    for i, b in enumerate(A_):
        hP = {"bound": sc[b], "bound_shared": sc[b], "shared_better": w, "identical": u,
              "mixed": (u if b == "A42" else -v), "found": sc[b], "equal": None, "null": (r42, r43)[i]}[case]
        sP = [seed, m, 7, i, CASES.index(case) if case in CASES else 99]
        sQ = [seed, m, 8, i, CASES.index(case) if case in CASES else 99]
        CA = plant(fb, hP, A_PLANT, sP, equal=(case == "equal"))
        CR = plant(fb, sc[b], A_PLANT, sQ) if case == "found" else plant(fb, None, 0.0, sQ, equal=True)
        out[b] = (sc[b], sc[OTHER[b]], CA, CR)
    return out


def run_case(fb, Dm, m, case, W, seed=SEED):
    ins = case_inputs(fb, m, case, seed)
    at = {}
    for b in A_:
        s_own, s_oth, CA, CR = ins[b]
        at[b] = seed_read(fb, MV.load_counts(Dm, b), s_own, s_oth, CA, CR, W)["atoms"]
    return at, verdict(at)


def cmd_selftest(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, _ = MV.frame_data(units=False)
    cm = MV.coupled_mods()
    res, ok = {}, []
    for m in cm:
        Dm = D[m]
        fb = bundle(Dm)
        W = P2.boot_w(fb["G"], seed=SEED)
        L1 = {b: MV.load_counts(Dm, b)[0] / fb["N"] for b in A_}
        for case in CASES:
            at, vd = run_case(fb, Dm, m, case, W)
            num = {b: {k: at[b][k] for k in ("dA", "dA_ci", "dR", "did", "did_ci", "bound", "flag")} for b in A_}
            for b in A_:
                num[b].update({"O": (at[b]["O"]["verdict"], at[b]["O"]["value"]),
                               "X": (at[b]["X"]["verdict"], at[b]["X"]["value"])})
            if case == "bound":
                want = (vd["verdict"] == "bound per seed" and vd["claim21"] == "supported"
                        and (vd["worth"] or not all(L1[b] >= 0.1 for b in A_)))
            elif case == "bound_shared":
                want = vd["verdict"] == "bound and shared" and vd["claim21"] == "supported"
            elif case == "shared_better":
                want = (vd["verdict"] == "shared" and vd["claim21"] == "supported"
                        and vd["bound"] == ["own", "other"])
            elif case == "identical":
                zero = all(at[b][k] == 0.0 for b in A_ for k in ("dA", "dR", "did")) and all(
                    at[b][k] == [0.0, 0.0] for b in A_ for k in ("dA_ci", "did_ci"))
                want = vd["verdict"] == "shared" and zero
            elif case == "mixed":
                want = vd["verdict"] == "mixed"
            elif case == "found":
                want = vd["flags"] == [True, True] and vd["claim21"] == "not supported"
            else:                                                    # equal costs
                vals = [abs(at[b][t][k]) for b in A_ for t in ("O", "X", "O_on_R", "X_on_R") for k in ("value",)]
                vals += [abs(x) for b in A_ for t in ("O", "X") for x in at[b][t]["value_ci"]]
                vals += [abs(at[b][k]) for b in A_ for k in ("dA", "dR", "did")]
                vals += [abs(x) for b in A_ for k in ("dA_ci", "dR_ci", "did_ci") for x in at[b][k]]
                num["max_abs"] = max(vals)
                want = vd["verdict"] == "neither" and max(vals) <= TOL_EQ
            res[f"{case}|{MODS[m]}"] = {"verdict": vd, "numbers": num, "pass": bool(want)}
            ok.append(bool(want))
            say(case, MODS[m], "PASS" if want else "FAIL", vd["verdict"], vd["claim21"], vd["worth"], vd["bound"],
                {b: (round(at[b]["dA"], 5), round(at[b]["did"], 5), at[b]["O"]["verdict"], at[b]["X"]["verdict"])
                 for b in A_})
    # the null: tables u and v; A-like bodies gain along scores independent of both; R-like bodies equal costs
    cnt = {"neither": 0, "bound": 0, "of": 0, "verdicts": {}}
    for s in range(N_NULL):
        for m in cm:
            Dm = D[m]
            fb = bundle(Dm)
            W = P2.boot_w(fb["G"], n=NULL_BOOT, seed=SEED)
            _, vd = run_case(fb, Dm, m, "null", W, seed=100 + s)
            cnt["of"] += 1
            cnt["neither"] += vd["verdict"] == "neither"
            cnt["bound"] += vd["verdict"] in ("bound per seed", "bound and shared")
            cnt["verdicts"][vd["verdict"]] = cnt["verdicts"].get(vd["verdict"], 0) + 1
        say("null seed", s, cnt)
    cnt["pass"] = bool(cnt["neither"] >= NULL_SHARE * cnt["of"] and cnt["bound"] == 0)
    res["null"] = cnt
    ok.append(cnt["pass"])
    doc = {"rule": RULE, "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": res, "all_pass": bool(all(ok)),
           "n_pass": int(sum(ok)), "of": len(ok), "seconds": round(time.time() - t0, 1)}
    (OUT / "selftest.json").write_text(json.dumps(jf(doc), indent=1) + "\n")
    say(f"selftest {'PASS' if doc['all_pass'] else 'FAIL'} {doc['n_pass']}/{doc['of']}")
    return 0 if doc["all_pass"] else 1


# ================================================================================================= read

def cmd_read(a):
    t0 = time.time()
    gt = json.loads((OUT / "gates.json").read_text())
    st = json.loads((OUT / "selftest.json").read_text())
    if not (gt["all_pass"] and st["all_pass"]):
        raise SystemExit("a gate or the selftest fails: no read")
    S = stored()
    cm = MV.coupled_mods()
    off, K = FQ.vocab()
    D, _ = MV.frame_data()
    graw = raw_groups()
    G_all = int(graw.max()) + 1
    Dx = {b: tierx_D(b) for b in A_}
    Dc = {b: capture_D(b) for b in A_}
    res, gx3 = {}, {"load_max_dev": 0.0, "opt_floor": True, "opt_floor_margins": {}}
    pool = {b: {k: np.zeros(G_all) for k in POOL} for b in A_}
    ng_all = np.zeros(G_all)
    for m in ORDER:
        Dm, n = D[m], MODS[m]
        say("read", n)
        r, p, c = Dm["r"], Dm["p"], Dm["c"]
        fb = bundle(Dm, graw)
        ng_all += np.bincount(fb["graw"], minlength=G_all)
        W = P2.boot_w(fb["G"], seed=SEED)
        pres = fb["pres"]
        dbar = {b: code_mean(Dx[b], r, p, c, K[m]) for b in A_}
        dcap = {b: code_mean(Dc[b], r, p, c, K[m]) for b in A_}
        allr = np.isfinite(dbar["A42"][pres]) & np.isfinite(dbar["A43"][pres])
        row = {"primary": bool(m in cm), "n_positions": int(fb["N"]), "n_present_codes": int(len(pres)),
               "n_e1_codes": int(fb["e1"].sum()), "e1_position_share": float(fb["n"][fb["e1"]].sum() / fb["N"]),
               "G": fb["G"], "loads": {b: (MV.load_counts(Dm, b) / fb["N"]).tolist() for b in A_},
               "tables_spearman_e1": FQ.spearman(dbar["A42"][Dm["e1"]], dbar["A43"][Dm["e1"]], floor=False),
               "seeds": {}}
        at, at1, at2 = {}, {}, {}
        for b in A_:
            Nd = MV.load_counts(Dm, b)
            rb = RREF[b]
            CA, CR = Dm["C"][b], Dm["C"][rb]
            _, _, F, Rv = MV.code_tables(Dm, Nd)
            Orev = score_table(-dbar[b][pres], fb["n"], Nd, fb["e1"])
            o = seed_read(fb, Nd, dbar[b][pres], dbar[OTHER[b]][pres], CA, CR, W,
                          extra={"Orev": Orev, "F": F, "Rv": Rv}, depA=Dm["dep"][b], pool=True)
            e = o["atoms"]
            for k in POOL:
                pool[b][k] += o["pool"][k]
            e["overlap_O_X"] = overlap(o["O"], o["X"], fb["n"])
            ok3, md3 = deep_first(o["O"], dbar[b][pres], fb["n"], fb["e1"])
            okx, mdx = deep_first(o["X"], dbar[OTHER[b]][pres], fb["n"], fb["e1"])
            e["deep_first"] = {"O": ok3, "X": okx, "O_mean_dbar_3_2_1": md3}
            # v1: every present code ranked; v2: M-A1's capture as the source (both reuse the chance part)
            o1 = seed_read(fb, Nd, dbar[b][pres], dbar[OTHER[b]][pres], CA, CR, W, rank=allr, pre=o["pre"])
            o2 = seed_read(fb, Nd, dcap[b][pres], dcap[OTHER[b]][pres], CA, CR, W, pre=o["pre"])
            at[b], at1[b], at2[b] = e, o1["atoms"], o2["atoms"]
            e["v1"] = {k: o1["atoms"][k] for k in ("O", "X", "dA", "dA_ci", "dR", "did", "did_ci", "bound", "flag")}
            e["v2"] = {k: o2["atoms"][k] for k in ("O", "X", "dA", "dA_ci", "dR", "did", "did_ci", "bound", "flag")}
            e["v3"] = crossfit(fb, Dm, Dx, b, Nd, CA, CR)
            e["xalloc"] = xalloc(fb, Dm, b, CA, W)
            # GX3: loads, and the in-sample optimum (F-A8's, reproduced by GX2) at or below every code table here
            for oo in (o, o1, o2):
                gx3["load_max_dev"] = max(gx3["load_max_dev"], *oo["atoms"]["load_dev"].values())
            gx3["load_max_dev"] = max(gx3["load_max_dev"], e["v3"]["load_dev"], e["xalloc"]["chance_load_dev"])
            for body, key in (("A", f"{b}|{b}"), ("R", f"{rb}|{b}")):
                opt = S["value"]["per_modality"][n]["value"][key]["opt_in_sample_ce"]
                sfx = "" if body == "A" else "_on_R"
                ces = [oo["atoms"][t + sfx]["ce"] for oo in (o, o1, o2) for t in ("O", "X")]
                ces += [e[t + sfx]["ce"] for t in ("Orev", "F", "Rv")]
                marg = min(ces) - opt
                gx3["opt_floor_margins"][f"{n}|{key}"] = marg
                gx3["opt_floor"] = gx3["opt_floor"] and marg >= -TOL_OPT
            row["seeds"][b] = e
            say(n, b, {"O": (e["O"]["verdict"], round(e["O"]["value"], 5)), "X": (e["X"]["verdict"], round(e["X"]["value"], 5)),
                       "dA": round(e["dA"], 5), "did": round(e["did"], 5), "bound": e["bound"], "flag": e["flag"]})
        vd = verdict(at)
        row.update(vd)
        row["v1"] = verdict(at1)
        row["v2"] = verdict(at2)
        sg = lambda x: int(np.sign(x))                                         # noqa: E731
        row["v3_not_robust"] = bool(row["primary"] and any(
            sg(at[b]["v3"]["dA"]) != sg(at[b]["dA"]) or sg(at[b]["v3"]["did"]) != sg(at[b]["did"]) for b in A_))
        res[n] = row
        say(n, {k: vd[k] for k in ("verdict", "claim21", "worth", "bound", "flags")},
            "v1", row["v1"]["verdict"], "v2", row["v2"]["verdict"], "v3 not robust", row["v3_not_robust"])
    W_all = P2.boot_w(G_all, seed=SEED)
    Ntot = float(ng_all.sum())
    pooled = {}
    for b in A_:
        pooled[b] = {}
        for k in POOL:
            dr = (W_all @ pool[b][k]) / (W_all @ ng_all)
            pooled[b][k] = {"point": float(pool[b][k].sum() / Ntot), "ci": P2.ci(dr)}
    readings = [res[MODS[m]]["claim21"] for m in cm]
    doc = {"rule": RULE, "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "bar": BAR, "per_modality": res,
           "pooled_per_image_token": pooled, "n_image_tokens": int(Ntot),
           "claim21_code_level": claim_overall(readings),
           "claim21_readings_primary": {MODS[m]: res[MODS[m]]["claim21"] for m in cm},
           "gates": {"gates": gt["all_pass"], "selftest": st["all_pass"],
                     "GX3": bool(gx3["load_max_dev"] <= TOL_LOAD and gx3["opt_floor"]
                                 and all(res[n]["seeds"][b]["deep_first"]["O"] and res[n]["seeds"][b]["deep_first"]["X"]
                                         for n in res for b in A_))},
           "GX3": gx3, "seconds": round(time.time() - t0, 1)}
    (OUT / "read.json").write_text(json.dumps(jf(doc), indent=1) + "\n")
    if not doc["gates"]["GX3"]:
        raise SystemExit("GX3 fails: the read is stored but not to be read")
    tables(doc)
    say("read done:", doc["claim21_code_level"], doc["claim21_readings_primary"])
    return 0


def cmd_tables(a):
    tables(json.loads((OUT / "read.json").read_text()))
    return 0


# ================================================================================================= tables

def f4(x):
    return f"{x:+.4f}"


def civ(iv):
    return f"[{iv[0]:+.4f}, {iv[1]:+.4f}]"


def vp(e):
    return f"{e['value']:+.4f} ({e['p']:.3f})"


def tables(doc):
    P = doc["per_modality"]
    order = [MODS[m] for m in ORDER]
    L = ["### XS1. Is each learned body bound to its own router's code table? (mor-xseed §X0; E1's cells 0..194 "
         "labelled by their input code; A_b's body at its own load; costs from rows forced to depth 1, 2, 3; nats per "
         "frame position of the modality; A42 / A43; 95% paired bootstrap over E1's spatial groups)", "",
         "| modality | own table vs chance: value (p) | other seed's table vs chance | own − other on A's body, Δ_A "
         "[95% CI] | on R's body, Δ_R | adapted margin, DiD [95% CI] | bound | own table on R's body (flag) | verdict | "
         "claim 21 | worth pursuing |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        s = [r["seeds"][b] for b in A_]
        tag = "" if r["primary"] else " (not coupled)"
        w = "—" if r["worth"] is None else ("yes" if r["worth"] else "no")
        L.append(f"| {n}{tag} | " + " / ".join(vp(e["O"]) for e in s) + " | " + " / ".join(vp(e["X"]) for e in s)
                 + " | " + " / ".join(f"{f4(e['dA'])} {civ(e['dA_ci'])}" for e in s)
                 + " | " + " / ".join(f4(e["dR"]) for e in s)
                 + " | " + " / ".join(f"{f4(e['did'])} {civ(e['did_ci'])}" for e in s)
                 + " | " + " / ".join(e["bound"] for e in s)
                 + " | " + " / ".join(f"{vp(e['O_on_R'])}{' on' if e['flag'] else ''}" for e in s)
                 + f" | **{r['verdict']}** | {r['claim21']} | {w} |")
    L += ["", f"Claim 21 at the code level (the four coupled modalities): **{doc['claim21_code_level']}** "
          f"({'; '.join(f'{k} {v}' for k, v in doc['claim21_readings_primary'].items())}). Bar {doc['bar']:.3f}. "
          "Gates: " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + ".", ""]
    L += ["### XS2. Values against 1,000 chance code tables on each learned body at its own load (descriptive; nats per "
          "frame position; A42's body / A43's body; value (p))", "",
          "| modality | own table | other seed's table | own reversed | frequent deep | rare deep | real allocation | "
          "the table keeps | other seed's real allocation (its load) | overlap of the two tables | Spearman of the "
          "two routers' code depths (E1 codes) | E1 codes' share of positions |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        s = [r["seeds"][b] for b in A_]
        keep = " / ".join("—" if e["table_keeps"] is None else f"{e['table_keeps']:.2f}" for e in s)
        L.append(f"| {n} | " + " | ".join(" / ".join(vp(e[t]) for e in s) for t in ("O", "X", "Orev", "F", "Rv", "alloc"))
                 + f" | {keep} | " + " / ".join(vp(e["xalloc"]) for e in s)
                 + " | " + " / ".join(f"{e['overlap_O_X']:.2f}" for e in s)
                 + f" | {r['tables_spearman_e1']:+.2f} | {r['e1_position_share']:.3f} |")
    L += ["", "On R's bodies (the same tables at the same loads; R42 at A42's load / R43 at A43's): own table "
          + "; ".join(f"{n} " + " / ".join(vp(P[n]['seeds'][b]['O_on_R']) for b in A_) for n in order)
          + ". Other seed's table: " + "; ".join(f"{n} " + " / ".join(vp(P[n]['seeds'][b]['X_on_R']) for b in A_)
                                                 for n in order) + ".", ""]
    L += ["### XS3. Variants and the pooled read (descriptive; A42 / A43)", "",
          "| modality | v1 all codes ranked: verdict (Δ_A, DiD) | v2 M-A1's capture: verdict (Δ_A, DiD) | v3 cross-fitted: "
          "Δ_A, DiD | v3 flag |", "|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        s = [r["seeds"][b] for b in A_]
        L.append(f"| {n} | {r['v1']['verdict']} (" + " / ".join(f"{f4(e['v1']['dA'])}, {f4(e['v1']['did'])}" for e in s)
                 + f") | {r['v2']['verdict']} (" + " / ".join(f"{f4(e['v2']['dA'])}, {f4(e['v2']['did'])}" for e in s)
                 + ") | " + " / ".join(f"{f4(e['v3']['dA'])}, {f4(e['v3']['did'])}" for e in s)
                 + f" | {'not robust' if r['v3_not_robust'] else '—'} |")
    pl = doc["pooled_per_image_token"]
    names = {"vO": "own table vs chance", "vX": "other seed's table vs chance", "dA": "Δ_A (own − other, A's body)",
             "dR": "Δ_R (R's body)", "did": "DiD", "vAlloc": "real allocation vs chance", "vF": "frequent deep vs chance",
             "vRv": "rare deep vs chance"}
    L += ["", f"Per E1 image token (all six modalities, {doc['n_image_tokens']:,} positions; pooled bootstrap over the "
          "256 spatial groups): " + "; ".join(
              f"{names[k]} " + " / ".join(f"{f4(pl[b][k]['point'])} {civ(pl[b][k]['ci'])}" for b in A_)
              for k in ("vO", "vX", "dA", "dR", "did", "vAlloc", "vF", "vRv")) + "."]
    text = "\n".join(L) + "\n"
    (OUT / "tables_xseed.md").write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gates", "selftest", "read", "tables"):
        sp.add_parser(name)
    a = ap.parse_args()
    return {"gates": cmd_gates, "selftest": cmd_selftest, "read": cmd_read, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
