#!/usr/bin/env python
"""Reader for L15, HX at a budget of 1.5 passes (Paper C MoR analyses plan 6.1.4.14; written before any L15 number).
`.venv`, CPU. It applies the plan's rule: which seeds count (the budget held, no ringing), what each seed did (chooses by
kind, chooses within kinds, or a named failure), the two seeds' sentence, the tie reading beside C1, and early lock-in.
The quality test (own routing against a shuffle) is read elsewhere.

    python eo/experiments/routing/mor_hx15_read.py selftest
    python eo/experiments/routing/mor_hx15_read.py read --run42 DIR --run43 DIR --cap42 DIR --cap43 DIR --out DIR

A capture directory holds one <set>_<update>.npz per set and save (updates SAVES), all in the same position order, with
one entry per router-routed body position: `kind` (index into KINDS), `code` (the token the router reads there), `row`,
`depth` (1..3, the router's top depth) and `gap` (its highest probability minus the second).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import mor_hx_read as HR  # noqa: E402
import paper_b_criteria as PB  # noqa: E402

KINDS = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "BEN", "MAP_PASTIS", "MAP_CLOUDSEN12", "MAP_KUROSIWO")
IMAGE = KINDS[:6]
TARGET = 1.5
BUDGET_W = [(a, a + 329) for a in range(1321, 3301, 330)]       # the six windows of rule 1
TABLE_W = BUDGET_W[2:]                                          # the four windows of rule 2, from 1,981
# uneven gaps: saves 20 apart all hit the same point of a 4-update swing (point 5's finding; the plan, 23 Dec)
SAVES = {"plateau": (2891, 2910, 2933, 2950, 2970), "end": (3221, 3240, 3263, 3280, 3300)}
TIES = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hx15/gain_ties.json")
MOVE = 0.20       # a depth's share that differs by more between two of the four windows is movement, not sampling noise
KEEP, GAP, KAPPA, KAPPA_LO, RHO, RHO_P, MIN_SEEN, MIN_CODES = 0.90, 0.10, 0.60, 0.40, 0.50, 0.01, 20, 30


def r4(x):
    return round(float(x), 4)


def kinds_of(L) -> np.ndarray:
    """(T, kinds, 3): router-routed positions (honest ones left out) per update, token kind and depth."""
    c = (L["counts"] - L["honest"]).sum(1)
    return np.stack([c[:, L["classes"].index(k)] for k in KINDS], 1)


# --------------------------------------------------------------------------------------------- 1. does a seed count
def counts(steps, K) -> dict:
    d = np.arange(1, 4)
    hard = (K * d).sum((1, 2)) / K.sum((1, 2))
    if len(steps) != steps[-1] - steps[0] + 1 or steps[0] > BUDGET_W[0][0] or steps[-1] < BUDGET_W[-1][1]:
        return {"counts": False, "why": "updates are missing", "windows": []}
    n = K.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        md = np.where(n > 0, (K * d).sum(2) / n, np.nan)
    out, why = [], []
    for a, b in BUDGET_W:
        i = (steps >= a) & (steps <= b)
        gap, far = abs(r4(hard[i].mean() - TARGET)), r4((np.abs(hard[i] - TARGET) > 0.15).mean())
        j = (steps > b - 100) & (steps <= b)
        swing = np.nansum(np.abs(md[j] - np.nanmean(md[j], 0)) * n[j], 1) / n[j].sum(1)
        calm = int((swing <= 0.05).sum())
        held = gap < 0.05 and far <= 0.10
        out.append({"window": [a, b], "mean": r4(hard[i].mean()), "far": far, "held": held, "calm": calm, "swing": r4(swing.mean())})
        if not held:
            why.append(f"the budget is not held over {a}-{b}")
        if calm < 90:
            why.append(f"the controller rings over {b - 99}-{b}")
    return {"counts": not why, "why": "; ".join(why), "windows": out}


# ---------------------------------------------------------------------------------------------- 2. what a seed did
def load_cap(d: Path) -> dict:
    """{field: positions} with depth and gap stacked over the ten saves (saves, positions)."""
    d, ups = Path(d), [u for v in SAVES.values() for u in v]
    sets = sorted({p.name.rsplit("_", 1)[0] for p in d.glob("*.npz")})
    if not sets:
        raise SystemExit(f"{d}: no capture")
    parts, off = [], 0
    for s in sets:
        Z = [dict(np.load(d / f"{s}_{u}.npz")) for u in ups]
        if any(not np.array_equal(Z[0][k], z[k]) for z in Z for k in ("kind", "code", "row")):
            raise SystemExit(f"{d}/{s}: the saves do not hold the same positions")
        parts.append({"kind": Z[0]["kind"], "code": Z[0]["code"], "row": Z[0]["row"] + off,
                      "depth": np.stack([z["depth"] for z in Z]), "gap": np.stack([z["gap"] for z in Z])})
        off += int(Z[0]["row"].max()) + 1
    return {k: np.concatenate([p[k] for p in parts], -1) for k in parts[0]}


def mode(depth) -> np.ndarray:
    return np.stack([(depth == d).sum(0) for d in (1, 2, 3)]).argmax(0) + 1


def _kappa(T):
    """Cohen's kappa of (..., 3, 3) joint counts: agreement beyond what the two saves' shares give by chance."""
    T = T / T.sum((-1, -2), keepdims=True)
    po = np.trace(T, axis1=-2, axis2=-1)
    pe = (T.sum(-1) * T.sum(-2)).sum(-1)
    return np.where(pe < 1, (po - pe) / np.maximum(1 - pe, 1e-12), 1.0)


def agreement(a, b, row, draws=2000) -> dict:
    u, r = np.unique(row, return_inverse=True)
    J = np.zeros((len(u), 9))
    np.add.at(J, (r, (a - 1) * 3 + b - 1), 1)
    w = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), draws)
    B = _kappa((w @ J).reshape(draws, 3, 3))
    s = np.random.default_rng(1).permutation(len(b))
    return {"kappa": r4(_kappa(J.sum(0).reshape(3, 3))), "lo": r4(np.percentile(B, 2.5)),
            "shuffled": r4(_kappa(np.histogram2d(a, b[s], bins=[[.5, 1.5, 2.5, 3.5]] * 2)[0]))}


def seed(steps, K, cap) -> dict:
    out, fails = {}, {}
    five = len(SAVES["plateau"])
    for k, name in enumerate(KINDS):
        W = np.stack([K[(steps >= a) & (steps <= b), k].sum(0) for a, b in TABLE_W])
        if (W.sum(1) == 0).any():
            raise SystemExit(f"{name} has no router-routed position in a window")
        sh = W / W.sum(1, keepdims=True)
        top = sh.argmax(1) + 1
        i = (steps >= TABLE_W[0][0]) & (steps <= TABLE_W[-1][1]) & (K[:, k].sum(1) > 0)
        within = r4((K[i, k].max(1) / K[i, k].sum(1)).mean())
        m = cap["kind"] == k
        x = {"depth": int(np.bincount(top).argmax()), "share_min": r4(sh.max(1).min()), "within_updates": within,
             "window_move": r4((sh.max(0) - sh.min(0)).max()), "mean_depth": r4((W.sum(0) * [1, 2, 3]).sum() / W.sum()), "positions": int(m.sum())}
        stays = len(set(top.tolist())) == 1 and x["share_min"] > KEEP
        if not m.any():      # 23 Dec: a kind that is not measured must stop the reading, not count as a kind that fails
            raise SystemExit(f"{name} is not in the capture; BEN comes from mor_hx15_units.py's set `ben`")
        x["gap"] = r4(np.median(cap["gap"][:, m].mean(0)))
        A, B = mode(cap["depth"][:five, m]), mode(cap["depth"][five:, m])
        x["top_saves"] = [int(np.bincount(A).argmax()), int(np.bincount(B).argmax())]
        if stays and x["gap"] > GAP and x["top_saves"] == [x["depth"]] * 2:
            x["state"] = "keeps"
        elif stays:
            x["state"] = "near tie"
        elif within > KEEP or r4((sh.max(0) - sh.min(0)).max()) > MOVE:
            x["state"] = "moves over time"
        else:
            ag = agreement(A, B, cap["row"][m])
            x.update(ag)
            ok = ag["kappa"] > KAPPA and ag["lo"] > KAPPA_LO
            x["state"] = "near tie" if x["gap"] <= GAP else "splits, a choice" if ok else "splits without agreement"
        if x["state"] != "keeps":
            fails[name] = x["state"]
        out[name] = x
    img = {out[k]["depth"] for k in IMAGE if out[k]["state"] == "keeps"}
    if len(fails) <= 1 and 1 in img and img & {2, 3}:
        o = "chooses by kind"
    elif len(fails) >= 2 and set(fails.values()) == {"splits, a choice"}:
        o = "chooses within kinds"
    elif not fails:
        o = "one depth"
    elif len(set(fails.values())) > 1:
        o = "mixed"
    else:
        o = next(iter(fails.values()))
    note = [f"the budget is met partly by moving {k}" for k, v in fails.items() if o == "chooses by kind" and v == "moves over time"]
    note += [f"{k} fails: {v}" for k, v in fails.items() if o == "chooses by kind"]
    return {"outcome": o, "kinds": out, "fails": fails, "notes": note}


# ------------------------------------------------------------------------------------------------- 3. the two seeds
def spearman(a, b):
    ra, rb = (np.unique(v, return_inverse=True, return_counts=True) for v in (a, b))
    rank = lambda u: (np.cumsum(u[2]) - (u[2] - 1) / 2)[u[1]]  # noqa: E731
    x, y = rank(ra) - (len(a) + 1) / 2, rank(rb) - (len(b) + 1) / 2
    s = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / s) if s > 0 else 0.0


def codes_agree(c42, c43, name) -> dict:
    k = KINDS.index(name)
    if any(not np.array_equal(c42[f], c43[f]) for f in ("kind", "code", "row")):
        raise SystemExit("the two seeds' captures do not hold the same positions")
    m = c42["kind"] == k
    u, i, n = np.unique(c42["code"][m], return_inverse=True, return_counts=True)
    ok = n >= MIN_SEEN
    if ok.sum() < MIN_CODES:
        return {"state": "not measured", "codes": int(ok.sum())}
    D = [(np.bincount(i, c["depth"][5:, m].mean(0)) / n)[ok] for c in (c42, c43)]
    rho, g = spearman(*D), np.random.default_rng(0)
    p = (1 + sum(spearman(D[0], g.permutation(D[1])) >= rho for _ in range(999))) / 1000
    return {"state": "agree" if round(rho, 4) > RHO and p < RHO_P else "differ", "rho": r4(rho), "p": p, "codes": int(ok.sum())}


def tied(ties, a, b) -> bool:
    s = {k.replace("MAP_", "") for k in (a, b)}
    return any(set(p.split("-")) == s for p in ties)


def tie_reading(a, b, ties) -> dict:
    """"The same order, except where the gains are tied" (beside C1, never in its place)."""
    A, B = ({k: v["mean_depth"] for k, v in s["kinds"].items()} for s in (a, b))
    rev = [f"{i}-{j}" for i, j in itertools.combinations(KINDS, 2) if not tied(ties, i, j)
           and (A[i] - A[j]) * (B[i] - B[j]) < 0 and min(abs(A[i] - A[j]), abs(B[i] - B[j])) >= 0.1]
    far = {k: B[k] - A[k] for k in KINDS if abs(B[k] - A[k]) > 0.3}
    alone = [k for k, d in far.items() if not any(tied(ties, k, j) and d * e < 0 for j, e in far.items() if j != k)]
    return {"holds": not rev and not alone, "reversed": rev, "unexplained": alone}


def two(a, b, c42, c43, ties) -> dict:
    """a, b: seed() results of seeds that count, or None."""
    if a is None or b is None:
        return {"sentence": "not a test of choice on at least one seed; no claim"}
    T, oo = tie_reading(a, b, ties), (a["outcome"], b["outcome"])
    ch = [o.startswith("chooses") for o in oo]
    out = {"outcomes": oo, "tie_reading": T}
    if oo == ("chooses by kind",) * 2:
        diff = [k for k in KINDS if a["kinds"][k]["state"] == b["kinds"][k]["state"] == "keeps" and a["kinds"][k]["depth"] != b["kinds"][k]["depth"]]
        out["different"] = diff
        s = ("with a budget no single depth meets, a fairly trained router gives each token kind its own depth" if not diff else
             "it chooses by kind on both seeds, in the same order except where the gains are tied" if T["holds"] else
             "it chooses, but which kind gets the second pass depends on the seed")
    elif oo == ("chooses within kinds",) * 2:
        both = [k for k in KINDS if a["kinds"][k]["state"] == b["kinds"][k]["state"] == "splits, a choice"]
        out["codes"] = C = {k: codes_agree(c42, c43, k) for k in both}
        st = {v["state"] for v in C.values()} - {"not measured"}
        s = "it chooses token by token, " + ("and the seeds agree" if st == {"agree"} else
                                             "but which tokens get the second pass depends on the seed" if st else "and whether the seeds agree is not measured")
    elif all(ch):
        s = "it chooses on both seeds, but not at the same level; no claim of a shared table"
    elif any(ch):
        s = "one seed chooses; reported per seed, no claim"
    else:
        s = "not even a budget of 1.5 makes it choose"
    return {**out, "sentence": s}


# ----------------------------------------------------------------------------------------------- 4. early lock-in
def exit_gain(L) -> np.ndarray:
    """(T, kinds): mean exit loss at depth 1 minus depth 2 on explored positions, per update."""
    G, C = np.full((len(L["steps"]), len(KINDS)), np.nan), len(L["classes"])
    for t, u in enumerate(L["steps"]):
        acc = np.zeros((len(KINDS), 2))
        for i, v in (L["rows"][int(u)].get("dense") or {}).get("by_class", {}).items():
            c = L["classes"][int(i) % C]
            if c in KINDS:
                acc[KINDS.index(c)] += [v[0], v[1] - v[2]]
        with np.errstate(invalid="ignore", divide="ignore"):
            G[t] = np.where(acc[:, 0] > 0, acc[:, 1] / acc[:, 0], np.nan)
    return G


def lockin(steps, K, G) -> dict:
    def tab(a, b):
        return K[(steps >= a) & (steps <= b)].sum(0).argmax(1) + 1
    early, end = tab(1291, 1390), tab(2971, 3300)
    g = G[(steps >= 2971) & (steps <= 3300)]
    pairs = [(i, j) for i in range(len(KINDS)) for j in range(len(KINDS)) if end[i] == 1 and end[j] > 1]
    hit = []
    for i, j in pairs:
        B = np.array([np.nanmean(x) for x in np.split((g[:, i] - g[:, j])[:330], 11)])
        h = PB.t_quantile(1 - 0.05 / len(pairs) / 2, len(B) - 1) * B.std(ddof=1) / np.sqrt(len(B))
        if B.mean() - h > 0:
            hit.append(f"{KINDS[i]} (1 pass) gains {B.mean() - h:.4f} or more over {KINDS[j]}")
    same = bool((early == end).all())
    return {"same_table_as_1291_1390": same, "pairs": len(pairs), "against_the_gain": hit, "locked_in": same and bool(hit),
            "gain": {k: r4(np.nanmean(g[:, i])) for i, k in enumerate(KINDS)}}


# ------------------------------------------------------------------------------------------------------- self-test
SHARE = np.array([.3038, .2383, .0646, .1195, .1162, .0775, .002, .02, .0474, .0252])


def plant(table, g, steps=np.arange(991, 3301), split=None, move=None, drift=None):
    """Counts (T, kinds, 3) for a table {kind: share at depth 2}; `move`: kinds that flip between 1 and 2 passes."""
    p = np.tile(np.array([table[k] for k in KINDS]), (len(steps), 1)) + g.normal(0, .002, (len(steps), len(KINDS)))
    for k, period in (move or {}).items():
        p[:, KINDS.index(k)] = (steps // period) % 2
    if drift is not None:
        p = p + drift
    p, n = p.clip(0, 1), np.round(SHARE * 250000)
    return steps, np.stack([(1 - p) * n, p * n, 0 * p], -1)


def plant_cap(table, g, gap=.6, same=.97, code_table=None, n=9000, base=None):
    """Positions whose depth is a fixed function of their code (or of the kind), repeated over the saves with prob `same`."""
    b = base or {"kind": np.repeat(np.arange(len(KINDS)), n), "code": g.integers(0, 120, n * len(KINDS)), "row": np.tile(np.arange(n) // 45, len(KINDS))}
    q = np.array([table[k] for k in KINDS])[b["kind"]]
    u = (code_table if code_table is not None else g.random(120))[b["code"]]
    d = 1 + (u < q)
    D = np.stack([np.where(g.random(len(d)) < same, d, 1 + (g.random(len(d)) < q)) for _ in range(10)])
    return {**b, "depth": D, "gap": np.full(D.shape, gap)}


def selftest() -> int:
    g, bad, n = np.random.default_rng(0), [], 0

    def ck(name, ok, got=""):
        nonlocal n
        n += 1
        if not ok:
            bad.append(name)
            print("FAIL", name, got)
    ties = json.loads(TIES.read_text())["tied at 3300 on a seed"]
    ck("tie list: S2L2A-LULC tied, S2L2A-DEM not, CloudSen12 never", tied(ties, "S2L2A", "LULC") and not tied(ties, "S2L2A", "DEM")
       and tied(ties, "MAP_PASTIS", "LULC") and not any(tied(ties, "MAP_CLOUDSEN12", k) for k in KINDS))
    one = dict.fromkeys(KINDS, 0.0)
    kind = {**one, "S2L2A": 1., "NDVI": 1., "LULC": 1.}
    swap = {**one, "S2L2A": 1., "NDVI": 1., "MAP_CLOUDSEN12": 1., "MAP_KUROSIWO": 1.}          # LULC out, two maps in
    grd = {**one, "S1GRD": 1., "NDVI": 1., "LULC": 1., "MAP_CLOUDSEN12": 1., "MAP_KUROSIWO": 1.}
    half = {**one, "S2L2A": .5, "S1GRD": .5, "S1RTC": .5, "DEM": .5, "NDVI": .5, "LULC": .5, **{k: .5 for k in KINDS[6:]}}

    def S(table, **kw):
        cap = {k: kw.pop(k) for k in ("gap", "same", "code_table", "base") if k in kw}
        st, K = plant(table, g, **kw)
        c = plant_cap(table, g, **cap)
        return counts(st, K), seed(st, K, c), c, (st, K)
    cn, s1, c1, (st, K1) = S(kind)
    ck("by kind counts", cn["counts"], cn["why"]); ck("by kind", s1["outcome"] == "chooses by kind", s1["fails"])
    _, s2, c2, _ = S(kind, base={k: c1[k] for k in ("kind", "code", "row")})
    ck("same table on both", two(s1, s2, c1, c2, ties)["sentence"].startswith("with a budget"))
    ck("two passes everywhere is not the budget", not S(dict.fromkeys(KINDS, 1.))[0]["counts"])
    ck("one pass everywhere is not the budget", not S(one)[0]["counts"])
    w = np.where((st // 10) % 2 == 0, .3, -.3)[:, None] * np.ones((1, len(KINDS)))
    r = S(half, drift=w)[0]
    ck("ringing at a held mean does not count", not r["counts"] and "rings" in r["why"] and all(x["held"] or x["far"] > .1 for x in r["windows"]), r["why"])
    r = S(half, drift=np.where((st // 10) % 2 == 0, .14, -.14)[:, None] * np.ones((1, len(KINDS))))[0]
    ck("ringing inside the far limit is still caught", not r["counts"] and all(x["held"] for x in r["windows"]) and "rings" in r["why"], r)
    slow = {**kind, "S1GRD": 0., "LULC": 0.}
    r = S(slow, move={"S1GRD": 330, "LULC": 330})[1]
    ck("two kinds moving over time is a failure", r["outcome"] == "moves over time", r["fails"])
    r = S(kind, move={"MAP_PASTIS": 330})[1]
    ck("one kind moving is named", r["outcome"] == "chooses by kind" and any("partly by moving MAP_PASTIS" in x for x in r["notes"]), r["notes"])
    ramp = np.zeros((len(st), len(KINDS)))
    ramp[:, KINDS.index("S2L2A")] = np.linspace(-.4, .4, len(st))
    ramp[:, KINDS.index("S1GRD")] = -np.linspace(-.4, .4, len(st)) * SHARE[0] / SHARE[1]
    r = S(half, drift=ramp, code_table=np.linspace(0, 1, 120))[1]
    ck("a split that drifts across windows is movement", {r["fails"].get(k) for k in ("S2L2A", "S1GRD")} == {"moves over time"}, r["fails"])
    ck("near ties are a failure", S(kind, gap=.05)[1]["outcome"] == "near tie")
    ct = g.random(120)
    _, h1, d1, _ = S(half, code_table=ct)
    ck("within kinds", h1["outcome"] == "chooses within kinds", h1["fails"])
    ck("within kinds: the shuffled control is near 0", all(abs(x["shuffled"]) < .05 for x in h1["kinds"].values()))
    B = {k: d1[k] for k in ("kind", "code", "row")}
    _, h2, d2, _ = S(half, code_table=ct, base=B)
    ck("token by token, seeds agree", two(h1, h2, d1, d2, ties)["sentence"].endswith("and the seeds agree"))
    _, h3, d3, _ = S(half, code_table=g.random(120), base=B)
    ck("token by token, seeds differ", "depends on the seed" in two(h1, h3, d1, d3, ties)["sentence"])
    few = {**d1, "code": d1["code"] % 7}
    ck("too few codes is not measured", "not measured" in two(h1, h1, few, few, ties)["sentence"])
    r = S(half, same=.1)[1]
    ck("a split without agreement is a failure", r["outcome"] == "splits without agreement", r["fails"])
    ck("a split at a near tie is a near tie", S(half, gap=.05)[1]["outcome"] == "near tie")
    # BEN at the size its capture has (mor-orch, 23 Dec: it had no capture at all, and three outcomes could not be reached)
    def as_ben(c, codes=19, n=11988):
        k = KINDS.index("BEN")
        z = np.concatenate([np.flatnonzero(c["kind"] != k), np.flatnonzero(c["kind"] == k)[:n]])
        c = {f: v[..., z] for f, v in c.items()}
        return {**c, "code": np.where(c["kind"] == k, c["code"] % codes, c["code"])}

    def cap_seed(table, **kw):
        st_, K_ = plant(table, g, move=kw.pop("move", None))
        c = as_ben(plant_cap(table, g, n=12000, **kw))
        return seed(st_, K_, c), c

    def refuses(f):
        try:
            f()
            return False
        except SystemExit as e:
            return "BEN is not in the capture" in str(e)
    b1, bc = cap_seed(dict.fromkeys(KINDS, 1.))
    ck("BEN measured, all at one depth: one depth", b1["outcome"] == "one depth" and not b1["fails"], b1["fails"])
    st_, K_ = plant(dict.fromkeys(KINDS, 1.), g)
    ck("control: a capture without BEN is refused", refuses(lambda: seed(st_, K_, {f: v[..., bc["kind"] != KINDS.index("BEN")] for f, v in bc.items()})))
    duo = {**kind, "S2L2A": .5, "S1GRD": .5}
    b2, bc2 = cap_seed(duo, code_table=ct)
    ck("two kinds split with agreement, BEN steady: within kinds", b2["outcome"] == "chooses within kinds" and set(b2["fails"]) == {"S2L2A", "S1GRD"}, b2["fails"])
    ck("... and so on both seeds", two(b2, b2, bc2, bc2, ties)["sentence"].startswith("it chooses token by token"))
    b3 = cap_seed(duo, code_table=ct, move={"BEN": 330})[0]
    ck("two kinds split, BEN moves: a failure", b3["outcome"] == "mixed" and b3["fails"]["BEN"] == "moves over time", b3["fails"])
    b4 = cap_seed({**kind, "S1RTC": .5}, code_table=ct, move={"BEN": 330})[0]
    ck("one kind splits, BEN moves: not by kind", not b4["outcome"].startswith("chooses") and len(b4["fails"]) == 2, b4["fails"])
    b5 = cap_seed(kind, move={"BEN": 330})[0]
    ck("only BEN moves: by kind, and the sentence names it", b5["outcome"] == "chooses by kind" and any("partly by moving BEN" in x for x in b5["notes"]), b5["notes"])
    b6, bc6 = cap_seed({**duo, "BEN": .5}, code_table=ct)
    t = two(b6, b6, bc6, bc6, ties)
    ck("BEN splits too: a choice, its 19 codes too few to compare", b6["fails"].get("BEN") == "splits, a choice" and t["codes"]["BEN"]["state"] == "not measured" and t["sentence"].endswith("the seeds agree"), (b6["fails"], t.get("codes")))
    b7, bc7 = cap_seed({**kind, "BEN": 1.})
    t = two(cap_seed(kind)[0], b7, bc7, bc7, ties)
    ck("two(): BEN at another depth on the second seed is named", t["different"] == ["BEN"] and "depends on the seed" in t["sentence"], t)
    ck("neither chooses", two(r, r, d1, d1, ties)["sentence"].startswith("not even"))
    ck("one chooses", two(s1, r, c1, c1, ties)["sentence"].startswith("one seed"))
    ck("different levels", "same level" in two(s1, h1, c1, d1, ties)["sentence"])
    ck("a seed that does not count", "no claim" in two(None, s1, None, c1, ties)["sentence"])
    s4 = S(swap)[1]
    t = two(s1, s4, c1, c1, ties)
    ck("LULC against two unmeasured maps is not excused", "depends on the seed" in t["sentence"] and "MAP_CLOUDSEN12" in t["tie_reading"]["unexplained"], t)
    lone = {**kind, "S2L2A": 0., "S1GRD": 1.}
    t = two(s1, S(lone)[1], c1, c1, ties)
    ck("S2L2A against S1GRD, tied: excused only if no untied pair turns", t["tie_reading"]["holds"] == (not t["tie_reading"]["reversed"]), t)
    d5 = {**kind, "S2L2A": 0., "DEM": 1.}
    t = two(s1, S(d5)[1], c1, c1, ties)
    ck("S2L2A against DEM is a real reversal", not t["tie_reading"]["holds"] and "S2L2A-DEM" in t["tie_reading"]["reversed"], t)
    lu = {**kind, "LULC": 0., "MAP_PASTIS": 1.}
    t = two(s1, S(lu)[1], c1, c1, ties)
    ck("LULC for PASTIS, tied: the tie sentence", "gains are tied" in t["sentence"], t)
    ck("S1GRD table is planted at the budget", S(grd)[0]["counts"])
    G = np.where(np.array([kind[k] for k in KINDS]) > 0, .025, .015) + g.normal(0, .004, (len(st), len(KINDS)))
    ck("no lock-in when depth follows the gain", not lockin(st, K1, G)["locked_in"])
    ck("lock-in when it does not", lockin(st, K1, .04 - G)["locked_in"])
    ck("equal gains do not fire over 200 draws", sum(lockin(st, K1, .02 + g.normal(0, .004, G.shape))["locked_in"] for _ in range(200)) <= 20)
    late = K1.copy(); late[st <= 1390] = late[st <= 1390][..., [1, 0, 2]]
    ck("a table that changed after 1,390 is not early", not lockin(st, late, .04 - G)["locked_in"])
    print(f"selftest {n - len(bad)}/{n}", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("read")
    for k in ("run42", "run43", "cap42", "cap43", "out"):
        r.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    res, S, C = {}, {}, {}
    for s, run, cap in ((42, a.run42, a.cap42), (43, a.run43, a.cap43)):
        L = HR.load(run)
        t = float(((L["rows"][int(L["steps"][0])]).get("ct") or {}).get("hard_mean", np.nan))
        K = kinds_of(L)
        if abs((K[0] * [1, 2, 3]).sum() / K[0].sum() - t) > 1e-6:
            raise SystemExit(f"{run}: the logged hard mean is not the one over the token kinds")
        cn, C[s] = counts(L["steps"], K), load_cap(cap)
        S[s] = seed(L["steps"], K, C[s]) if cn["counts"] else None
        res[s] = {"run": str(run), **cn, "seed": S[s], "lock_in": lockin(L["steps"], K, exit_gain(L)), "dense_check": HR.dense_check(L)}
    res["two"] = two(S[42], S[43], C[42], C[43], json.loads(TIES.read_text())["tied at 3300 on a seed"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    for s in (42, 43):
        print(s, "counts" if res[s]["counts"] else "not a test of choice: " + res[s]["why"], S[s] and (S[s]["outcome"], S[s]["fails"], S[s]["notes"]))
    print(res["two"]["sentence"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
