#!/usr/bin/env python
"""What is choosing worth at a budget of 1.5 passes? Offline, on the random-router models' stored losses (22 Dec 2026).

Why. Every priced router we trained had a budget of 2.0 passes, which "every token takes two" meets exactly, so those
runs never forced a choice. At 1.5 no single depth meets the budget. Before training a router at 1.5 (arm L15) and a
random one at the same mean (R15), this asks how much a choice could save at all, on weights that are fair to every
depth: R42 and R43, the random-router models, at checkpoint-3300.

Data. router-info's captures (router_info.py capture): the CE of every scored position with all positions forced to
depth 1, 2 and 3, under two gate seeds, on E1 (256 rows, image targets) and PASTIS (482 rows, map cells); and its
cross-fitted predictions of the gains (fit_preds.npz), fitted on gate seed 0. Everything here is read on gate seed 1.

Measure. Saving against a random router of the same mean, which gives each token 1 or 2 passes with probability 1/2:
    delta_i = (CE_1 + CE_2)/2 - CE_assigned, averaged over tokens, with a 95% bootstrap over rows.
Allocations, each at a mean of 1.5 within every fold:
    table    one depth per target modality, the modalities ranked by their mean gain g12 on the other folds (gate
             seed 0), filled from the top, the modality on the threshold split at random;
    F0       the half with the highest gain predicted from x0, which is all the router reads today;
    F1..F3   the same with more inputs that a causal router could be given (positions, the token's identity, what it
             attends to, its neighbours); F2p adds the state after pass 1, for a router that decides after it;
    priced   F0 with three depths: each token takes the depth with the best predicted CE minus a price per pass, and
             the price is set so that the mean is 1.5. This is the budget rule of the trained runs;
    label    the half with the highest gain predicted from the answer itself: not a router, a ceiling for reading it;
    oracle   the half with the highest realised gain on gate seed 0: unreachable, a ceiling for the whole test.
"best legal" is the largest of table, F0..F3, F2p and priced. It is picked on the numbers it reports, so it reads high.

What is concluded, fixed at 23:46 on 22 Dec before any number of this script:
    V = best legal on E1, for R42 and for R43. A trained comparison has to beat the seed gaps on E1: 0.005 for the
    learned router (three seeds), 0.017 for the random one (two seeds).
    - V < 0.005 on both models: on fixed weights a good choice is worth less than our seeds differ. L15 against R15
      cannot be expected to show it between models. L15 is then trained for its choice (is the table the same on both
      seeds?), and R15 is not trained for that comparison alone.
    - V >= 0.005 on both: the comparison is worth training once L15 has settled.
    - otherwise: said per model, no conclusion.
    Limit: the weights are fixed here. A trained model adapts to its router, so this bounds the choice, not the arm.

Limits added after the read, from a second session's review (22 Dec, 23:50; the rule above is as it was fixed):
    - Small on fixed weights does not mean small once trained. The same kind of test said the learned router's allocation
      was worth nothing on R's weights, and the trained learned router still leads R by 0.020 on E1. So this does not
      say that L15 against R15 would show nothing.
    - The losses come from rows where every token takes the same depth, and are added up token by token. In a mixed row a
      second pass sees only the tokens that also take it. B0 found the sum good to about a fifth, on another model.
    - Read F0 first: it is what the router sees today, and its interval stays at or below 0.0038 on both models. F2p, the
      best legal row, needs the state after pass 1, and on R43 its interval reaches 0.0056.
    - A router that follows the gain need not give the same table on both seeds: NDVI comes first on both, but S2L2A and
      LULC are close and swap places at the threshold.

Controls. K1: router-info's own values at a mean of 2 come back from the stored predictions (fit_main.json) within
1e-9. K2: random scores save nothing (interval across 0). K3: scores equal to the gain that is read (gate seed 1) save
exactly half the mean absolute deviation from the fold medians. K4: the priced allocation's mean depth is 1.5 +- 0.001.

    .venv/bin/python eo/experiments/routing/mor_budget15_offline.py      (CPU, about a minute)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_info as RI  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/orchestrator/budget15")
UNITS = [("R42", "e1"), ("R43", "e1"), ("R42", "pastis"), ("R43", "pastis")]
LEGAL = ("F0", "F1", "F2", "F2p", "F3")
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
BUDGET = 1.5
N_BOOT = 4000
BAR = 0.005


def names_of(U):
    """Modality names from the EO registry when it can be imported, else the ids."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from eo.data import eo_vocab_nc as V
        for attr in ("MODALITY_TO_ID", "MODALITY_IDS", "MOD_ID"):
            d = getattr(V, attr, None)
            if isinstance(d, dict):
                return {int(v): str(k) for k, v in d.items()}
    except Exception:
        pass
    return MODS


def boot(row, R, delta, seed=0):
    s = np.bincount(row, weights=delta, minlength=R)
    n = np.bincount(row, minlength=R).astype(float)
    W = np.random.default_rng(seed).multinomial(R, [1.0 / R] * R, size=N_BOOT).astype(np.float64)
    b = (W @ s) / (W @ n)
    return [float(delta.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def top_half(score, fold):
    """a_i in {0, 1/2, 1}: the top half of each fold by score takes a second pass (the middle token of an odd fold
    counts half), so the mean is exactly 1.5."""
    a = np.zeros(len(score))
    for k in range(RI.N_FOLDS):
        idx = np.flatnonzero(fold == k)
        o = idx[np.argsort(-score[idx], kind="stable")]
        m = len(o) // 2
        a[o[:m]] = 1.0
        if len(o) % 2:
            a[o[m]] = 0.5
    return a


def table_alloc(cls, g_fit, fold):
    """One depth per class: classes ranked by mean gain on the other folds, filled to half the fold's tokens; the
    class on the threshold takes the second pass with the probability that is left."""
    a, order = np.zeros(len(cls)), []
    for k in range(RI.N_FOLDS):
        tr, te = fold != k, fold == k
        cs = np.unique(cls)
        mg = {c: g_fit[tr & (cls == c)].mean() for c in cs}
        left = te.sum() / 2
        rank = sorted(cs, key=lambda c: -mg[c])
        order.append([int(c) for c in rank])
        for c in rank:
            n = int((te & (cls == c)).sum())
            p = min(1.0, max(0.0, left / n)) if n else 0.0
            a[te & (cls == c)] = p
            left -= p * n
    return a, order


def priced(p12, p13, fold):
    """Depth = argmax over k of predicted saving(k) - price * (k - 1), the price bisected per fold to a mean of 1.5."""
    d = np.zeros(len(p12), int)
    for k in range(RI.N_FOLDS):
        idx = np.flatnonzero(fold == k)
        v = np.stack([np.zeros(len(idx)), p12[idx], p13[idx]], 1)
        lo, hi = -5.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            m = (v - mid * np.arange(3)).argmax(1).mean() + 1
            lo, hi = (mid, hi) if m > BUDGET else (lo, mid)
        d[idx] = (v - hi * np.arange(3)).argmax(1) + 1
    return d


def unit(model, sset, names):
    t0 = time.time()
    U = RI.load_unit(model, sset)
    z = np.load(U["dir"] / "fit_preds.npz")
    old = json.loads((U["dir"] / "fit_main.json").read_text())
    row, R, fold, s = U["row"], U["R"], U["fold"], old["value_seed"]
    G0, G = RI.gains(U, 0), RI.gains(U, s)
    c1, c2, c3 = (U[f"ce{d}_s{s}"] for d in (1, 2, 3))
    assert s == 1, "read on gate seed 1, fitted on gate seed 0"
    val = lambda a: (a - 0.5) * G["g12"]                                   # noqa: E731  (c1 + c2)/2 - CE_assigned
    r = {"model": model, "set": sset, "tokens": U["N"], "rows": R, "allocations": {}, "controls": {}}
    A = r["allocations"]
    # K1: the stored predictions and losses are the ones router-info read
    worst = 0.0
    for fs in LEGAL:
        for pm in ("ridge", "hgb"):
            _, head, _ = RI.value_tokens(U, z[f"{fs}|{pm}|g12"].astype(np.float64), z[f"{fs}|{pm}|g23"].astype(np.float64), s)
            worst = max(worst, abs(float(head.mean()) - old["fsets"][fs][pm]["value"][0]))
    r["controls"]["K1_worst_difference"] = worst
    # allocations
    cls = U["lmod"]
    a, order = table_alloc(cls, G0["g12"], fold)
    A["table"] = boot(row, R, val(a))
    r["table_rank_by_fold"] = [[names.get(c, str(c)) for c in o] for o in order]
    r["table_share_of_second_passes"] = {names.get(int(c), str(int(c))): round(float(a[cls == c].mean()), 3) for c in np.unique(cls)}
    r["gain_by_modality"] = {names.get(int(c), str(int(c))): {
        "tokens": int((cls == c).sum()), "g12": boot(row[cls == c], R, G["g12"][cls == c]) if (cls == c).any() else None,
        "g23": float(G["g23"][cls == c].mean())} for c in np.unique(cls)}
    for fs in LEGAL:
        for pm in ("ridge", "hgb"):
            A[f"{fs}|{pm}"] = boot(row, R, val(top_half(z[f"{fs}|{pm}|g12"].astype(np.float64), fold)))
    d = priced(z["F0|ridge|g12"].astype(np.float64), z["F0|ridge|g13"].astype(np.float64), fold)
    A["priced (F0)"] = boot(row, R, (c1 + c2) / 2 - np.choose(d - 1, [c1, c2, c3]))
    r["priced_shares"] = [float((d == k).mean()) for k in (1, 2, 3)]
    r["controls"]["K4_priced_mean_depth"] = float(d.mean())
    A["label (not legal)"] = boot(row, R, val(top_half(z["O|ridge|g12"].astype(np.float64), fold)))
    A["oracle (not legal)"] = boot(row, R, val(top_half(G0["g12"], fold)))
    r["two_passes_for_all_minus_random_1.5"] = boot(row, R, 0.5 * G["g12"])
    # K2, K3
    rnd = np.random.default_rng(20261222).standard_normal(U["N"])
    r["controls"]["K2_random_scores"] = boot(row, R, val(top_half(rnd, fold)))
    got = float(val(top_half(G["g12"], fold)).mean())
    want = sum(np.abs(G["g12"][fold == k] - np.median(G["g12"][fold == k])).sum() for k in range(RI.N_FOLDS)) / U["N"] / 2
    r["controls"]["K3_planted"] = {"got": got, "want": float(want)}
    legal = {k: v for k, v in A.items() if "not legal" not in k}
    best = max(legal, key=lambda k: legal[k][0])
    r["best_legal"] = {"which": best, "value": legal[best]}
    ok = (worst < 1e-9 and r["controls"]["K2_random_scores"][1] < 0 < r["controls"]["K2_random_scores"][2]
          and abs(got - want) < 1e-9 and abs(d.mean() - BUDGET) <= 1e-3)
    r["controls"]["pass"] = bool(ok)
    r["seconds"] = round(time.time() - t0, 1)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = names_of(None)
    want = sys.argv[1:] or [f"{m}_{s}" for m, s in UNITS]
    for m, s in UNITS:
        if f"{m}_{s}" not in want:
            continue
        r = unit(m, s, names)
        (OUT / f"{m}_{s}.json").write_text(json.dumps(r, indent=1))
        f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"            # noqa: E731
        print(f"== {m} {s}: {r['tokens']} tokens, controls {'pass' if r['controls']['pass'] else 'FAIL'} {json.dumps(r['controls'])}")
        for k, v in r["allocations"].items():
            print(f"   {k:20} {f(v)}")
        print(f"   two passes for all, against random at 1.5: {f(r['two_passes_for_all_minus_random_1.5'])}")
        print(f"   gains g12: " + ", ".join(f"{k} {f(v['g12'])}" for k, v in r["gain_by_modality"].items()))
        print(f"   second passes by the table: {r['table_share_of_second_passes']}; priced shares {r['priced_shares']}")
        print(f"   best legal: {r['best_legal']['which']} {f(r['best_legal']['value'])}   ({r['seconds']} s)", flush=True)
    V = {m: json.loads((OUT / f"{m}_e1.json").read_text()) for m in ("R42", "R43") if (OUT / f"{m}_e1.json").exists()}
    if len(V) == 2:
        v = [V[m]["best_legal"]["value"][0] for m in ("R42", "R43")]
        good = all(V[m]["controls"]["pass"] for m in V)
        say = ("controls failed: nothing is concluded" if not good else
               "below 0.005 on both: a good choice is worth less than our seeds differ" if max(v) < BAR else
               "at or above 0.005 on both: worth a trained comparison" if min(v) >= BAR else "split: no conclusion")
        print(f"E1, best legal: R42 {v[0]:+.4f}, R43 {v[1]:+.4f} -> {say}")


if __name__ == "__main__":
    main()
