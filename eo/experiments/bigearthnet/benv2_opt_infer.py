#!/usr/bin/env python
"""BEN v2 optimisation, the inference-side tests on stored val decodes (docs/plans/a4_ben_v2_optimize.md; `.venv`, CPU).

    python eo/experiments/bigearthnet/benv2_opt_infer.py o3     # O3a per-class thresholds, O3b the frequency-corrected
                                                                 # threshold, each by the decode rule
    python eo/experiments/bigearthnet/benv2_opt_infer.py o4a    # the stored-decode stack (E3, C2, O3's correction)
    python eo/experiments/bigearthnet/benv2_opt_infer.py any --decodes <run-dir> ...   # (helpers for later runs)

Everything fitted at inference is CROSS-FITTED: val's patches are split in two halves by sorted patch id, alternating;
each half's parameters are chosen on that half and applied to the other, and the macro F1 (torchmetrics' definition,
eo/eval/ben.f1_macro_tm) is computed once over all 4,000 patches. Differences are read with a paired bootstrap over
patches (1,000 resamples, seed 0), each patch's prediction held fixed. Test labels are never opened.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eo.eval import ben as E  # noqa: E402

STEP6 = Path("/data/enric/reports/benv2/step6")
OPT = Path("/data/enric/reports/benv2/opt")
TOK = Path("/data/enric/data/geobench2/benv2/tok")
STAMP = "s42_20261130_1423"
PRIOR = OPT / "class_prior.json"
SHORT = ["urban", "industrial", "arable", "perm.crops", "pastures", "complex", "agri+nat", "agro-forestry",
         "broad-leaved", "coniferous", "mixed", "nat.grassland", "moors", "transitional", "beaches",
         "inland wetl.", "coastal wetl.", "inland waters", "marine"]
#: O3a's grid, O3b's grids and its extension (read beside only)
T_GRID_A = np.round(np.arange(0.05, 0.951, 0.05), 2)
T_GRID_B = np.round(np.arange(0.30, 0.601, 0.05), 2)
A_GRID_B = np.round(np.arange(0.0, 0.301, 0.05), 2)
T_GRID_X = np.round(np.arange(0.15, 0.601, 0.05), 2)
A_GRID_X = np.round(np.arange(0.0, 0.601, 0.05), 2)


# ------------------------------------------------------------------ data
def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


_PID = None


def patch_ids():
    global _PID
    if _PID is None:
        import pandas as pd
        _PID = pd.read_parquet(TOK / "index.parquet")["patch_id"].astype(str).to_numpy()
    return _PID


def halves(rows):
    """Half 0 / 1 of the patches in `rows` (index rows): sorted by patch id, alternating (A2 7.0e's rule)."""
    pid = patch_ids()[np.asarray(rows)]
    o = np.argsort(pid, kind="mergesort")
    h = np.empty(len(rows), int)
    h[o] = np.arange(len(rows)) % 2
    return h


def prior_f():
    js = json.loads(PRIOR.read_text())
    return np.asarray(js["f"], float)


# ------------------------------------------------------------------ scores
def per_class_f1(y, pred):
    tp = (y & pred).sum(0).astype(float)
    fp = (~y & pred).sum(0).astype(float)
    fn = (y & ~pred).sum(0).astype(float)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def macro(y, pred):
    return 100 * E.f1_macro_tm(y, pred)["macro_f1"]


def boot_delta(y, pa, pb, n=1000, seed=0):
    """Paired bootstrap of macro(pa) - macro(pb) over patches: (2.5%, 97.5%) and the point estimate."""
    rng = np.random.default_rng(seed)
    N = len(y)
    d = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        d.append(macro(y[i], pa[i]) - macro(y[i], pb[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], macro(y, pa) - macro(y, pb)


# ------------------------------------------------------------------ O3a: per-class thresholds
def fit_perclass(y, s):
    """Per class, the grid threshold maximising that class's F1; ties to the value closest to 0.5, then the larger."""
    th = np.empty(y.shape[1])
    order = sorted(range(len(T_GRID_A)), key=lambda j: (abs(T_GRID_A[j] - 0.5), -T_GRID_A[j]))
    for c in range(y.shape[1]):
        f = np.array([per_class_f1(y[:, c:c + 1], s[:, c:c + 1] > t)[0] for t in T_GRID_A])
        best = f.max()
        th[c] = next(T_GRID_A[j] for j in order if f[j] == best)
    return th


def crossfit(y, s, h, fit, apply):
    pred = np.zeros_like(y, dtype=bool)
    params = {}
    for k in (0, 1):
        p = fit(y[h == k], s[h == k])
        params[k] = p
        m = h == 1 - k
        pred[m] = apply(s[m], p)
    return pred, params


def perclass_apply(s, th):
    return s > th[None, :]


# ------------------------------------------------------------------ O3b: frequency-corrected threshold
def fit_prior(y, s, f, tg=T_GRID_B, ag=A_GRID_B):
    """(t, alpha) maximising macro F1 of s > t f^alpha; ties to the smaller alpha, then t closest to 0.5, then larger t."""
    cands = []
    for a in ag:
        thr_c = f ** a
        for t in tg:
            cands.append((macro(y, s > t * thr_c[None, :]), -a, -abs(t - 0.5), t, float(t), float(a)))
    best = max(cands)
    return best[4], best[5]


def prior_apply(f):
    return lambda s, p: s > p[0] * (f ** p[1])[None, :]


def edge(p, tg=T_GRID_B, ag=A_GRID_B):
    t, a = p
    return bool(t in (tg[0], tg[-1]) or a == ag[-1])


# ------------------------------------------------------------------ the decode rule
def decode_rule(main, reps):
    """main: (ci, delta) on the row's model; reps: deltas on the replication models."""
    (lo, hi), d = main
    if lo > 0 and all(r > 0 for r in reps):
        return "gains"
    if hi < 0 and all(r < 0 for r in reps):
        return "costs"
    return "level"


# ------------------------------------------------------------------ inputs
def final_reads():
    """T6's final reads: row -> (y, s, rows)."""
    run = f"a4bt6_{STAMP}"
    out = {}
    z = load(STEP6 / "val_k/k64" / run / "checkpoint-3443/val/S2.npz")
    out["S2"] = (z["truth"].astype(bool), z["marginal"].astype(np.float64), z["rows"])
    z = load(STEP6 / "val" / run / "checkpoint-3756/val/S1S2.npz")
    out["S1S2"] = (z["truth"].astype(bool), z["marginal"].astype(np.float64), z["rows"])
    return out


def epochs(run, root=STEP6 / "val"):
    d = root / run
    return sorted((p for p in d.glob("checkpoint-*")), key=lambda p: int(p.name.split("-")[1]))


def best_epoch(run, row, root=STEP6 / "val"):
    best = None
    for ck in epochs(run, root):
        p = ck / "val" / f"{row}.npz"
        if p.exists():
            z = load(p)
            y, s = z["truth"].astype(bool), z["marginal"].astype(np.float64)
            m = macro(y, s > 0.5)
            if best is None or m > best[0]:
                best = (m, ck.name, y, s, z["rows"])
    return best


# ------------------------------------------------------------------ O3
def run_o3(out: Path):
    f = prior_f()
    res, md = {}, ["# BEN v2 optimisation, O3a and O3b: cross-fitted threshold corrections (val)\n",
                   "Decode rule: gains iff the paired bootstrap's lower end > 0 and Δ > 0 on T3's and T1's best epochs "
                   "(same row); costs on the mirror; else level. Each row on its own.\n"]
    finals = final_reads()
    reps = {r: {t: best_epoch(f"a4bt{t}_{STAMP}", r) for t in (3, 1)} for r in ("S2", "S1S2")}
    for row in ("S2", "S1S2"):
        y, s, rows = finals[row]
        h = halves(rows)
        plain = s > 0.5
        base = macro(y, plain)
        res[row] = {"plain": base, "halves_sizes": [int((h == 0).sum()), int((h == 1).sum())]}
        for name, fit, app in (("O3a", fit_perclass, perclass_apply),
                               ("O3b", lambda yy, ss: fit_prior(yy, ss, f), prior_apply(f))):
            pred, params = crossfit(y, s, h, fit, app)
            ci, d = boot_delta(y, pred, plain)
            rd = {}
            for t, (m, ck, yr, sr, rr) in reps[row].items():
                hr = halves(rr)
                pr, _ = crossfit(yr, sr, hr, fit, app)
                rd[f"T{t}"] = dict(checkpoint=ck, plain=m, crossfit=macro(yr, pr), delta=macro(yr, pr) - m)
            verdict = decode_rule((ci, d), [v["delta"] for v in rd.values()])
            pcf = per_class_f1(y, pred) - per_class_f1(y, plain)
            entry = dict(crossfit=macro(y, pred), delta=d, boot95=ci, verdict=verdict, replications=rd,
                         per_class_delta={SHORT[c]: float(100 * pcf[c]) for c in range(19)},
                         pred_pos=pred.sum(0).tolist(), true_pos=y.sum(0).tolist())
            if name == "O3a":
                entry["thresholds"] = {str(k): [float(v) for v in p] for k, p in params.items()}
            else:
                entry["params"] = {str(k): list(p) for k, p in params.items()}
                entry["edge"] = any(edge(p) for p in params.values())
                # beside: each grid point on all of val, and the extension
                entry["grid_all_val"] = {f"t{t:.2f}_a{a:.2f}": macro(y, s > t * (f ** a)[None, :])
                                         for a in A_GRID_B for t in T_GRID_B}
                predx, px = crossfit(y, s, h, lambda yy, ss: fit_prior(yy, ss, f, T_GRID_X, A_GRID_X), prior_apply(f))
                entry["extension_beside"] = dict(crossfit=macro(y, predx), params={str(k): list(p) for k, p in px.items()},
                                                 delta=macro(y, predx) - base)
            res[row][name] = entry
            md.append(f"## {name}, row {row}\n")
            md.append(f"plain {base:.2f} → cross-fitted {entry['crossfit']:.2f}: Δ {d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]; "
                      + "; ".join(f"{k} ({v['checkpoint']}) {v['plain']:.2f} → {v['crossfit']:.2f} ({v['delta']:+.2f})"
                                  for k, v in rd.items()) + f". **Verdict: {verdict}.**\n")
            if name == "O3b":
                md.append(f"Each half's (t, α): {entry['params']}; at an edge: {entry['edge']}. Extension, beside: "
                          f"{entry['extension_beside']['crossfit']:.2f} ({entry['extension_beside']['params']}).\n")
            else:
                md.append("Thresholds (half 0 / half 1): " + ", ".join(
                    f"{SHORT[c]} {params[0][c]:.2f}/{params[1][c]:.2f}" for c in range(19)) + "\n")
            md.append("Per class Δ: " + ", ".join(f"{k} {v:+.1f}" for k, v in entry["per_class_delta"].items()) + "\n")
        # which correction the stack uses (O3's last rule)
        g = {k: res[row][k]["delta"] for k in ("O3a", "O3b") if res[row][k]["verdict"] == "gains"}
        res[row]["stack_correction"] = max(g, key=g.get) if g else None
        md.append(f"**Row {row}: the stack's correction is {res[row]['stack_correction']}.**\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


# ------------------------------------------------------------------ O4a
def stacked(run, row, cks, root=STEP6 / "val", c2=False):
    """Mean marginal over checkpoints `cks` (names), for `row`; with c2 (S1+S2 only) also over the S2 decodes."""
    ss, y0, r0 = [], None, None
    conds = [row] + (["S2"] if c2 else [])
    for ck in cks:
        for cond in conds:
            z = load(root / run / ck / "val" / f"{cond}.npz")
            if y0 is None:
                y0, r0 = z["truth"].astype(bool), z["rows"]
            assert (z["rows"] == r0).all() and (z["truth"].astype(bool) == y0).all()
            ss.append(z["marginal"].astype(np.float64))
    return y0, np.mean(ss, 0), r0


def run_o4a(out: Path, o3: dict):
    f = prior_f()
    corr = {"O3a": (fit_perclass, perclass_apply), "O3b": (lambda yy, ss: fit_prior(yy, ss, f), prior_apply(f))}
    finals = final_reads()
    last3 = {6: ["checkpoint-3130", "checkpoint-3443", "checkpoint-3756"],
             3: ["checkpoint-3130", "checkpoint-3443", "checkpoint-3756"],
             1: ["checkpoint-1252", "checkpoint-1565", "checkpoint-1878"]}
    res, md = {}, ["# BEN v2 optimisation, O4a: the stored-decode stack (val)\n",
                   "The stack: E3 (the last three saves' marginals averaged, K = 8 each) + C2 on S1+S2 (with the S2 "
                   "marginals of the same saves) + the row's O3 correction, cross-fitted on the stacked score; against "
                   "the plain final read. Decode rule as O3's, with T3's and T1's stacks against their best epochs.\n"]
    for row in ("S2", "S1S2"):
        cname = o3[row]["stack_correction"]
        y, s0, rows = finals[row]
        plain = s0 > 0.5

        def build(t, row=row, cname=cname):
            ys, ss, rr = stacked(f"a4bt{t}_{STAMP}", row, last3[t], c2=(row == "S1S2"))
            if cname:
                fit, app = corr[cname]
                pred, params = crossfit(ys, ss, halves(rr), fit, app)
            else:
                pred, params = ss > 0.5, None
            return ys, ss, rr, pred, params
        ys, ss, rr, pred, params = build(6)
        assert (rr == rows).all() and (ys == y).all()
        ci, d = boot_delta(y, pred, plain)
        reps = {}
        for t in (3, 1):
            m, ck, *_ = best_epoch(f"a4bt{t}_{STAMP}", row)
            yt, st, rt, pt, _ = build(t)
            reps[f"T{t}"] = dict(best=ck, plain=m, stack=macro(yt, pt), delta=macro(yt, pt) - m)
        verdict = decode_rule((ci, d), [v["delta"] for v in reps.values()])
        # beside: the pieces
        run6 = f"a4bt6_{STAMP}"
        pieces = {}
        e3 = stacked(run6, row, last3[6])[1]
        pieces["E3"] = macro(y, e3 > 0.5)
        if row == "S1S2":
            pieces["C2 at checkpoint-3756"] = macro(y, stacked(run6, row, ["checkpoint-3756"], c2=True)[1] > 0.5)
            pieces["E3+C2"] = macro(y, ss > 0.5)
        for n_ in (2, 4, 5):
            cks = [p.name for p in epochs(run6)][-n_:]
            pieces[f"E{n_}"] = macro(y, stacked(run6, row, cks, c2=(row == "S1S2"))[1] > 0.5)
        pc = per_class_f1(y, pred) - per_class_f1(y, plain)
        res[row] = dict(plain=macro(y, plain), stack=macro(y, pred), delta=d, boot95=ci, verdict=verdict,
                        correction=cname, params=None if params is None else {str(k): (list(v) if isinstance(v, tuple)
                                                                                   else [float(x) for x in v])
                                                                              for k, v in params.items()},
                        replications=reps, pieces_beside=pieces,
                        per_class_delta={SHORT[c]: float(100 * pc[c]) for c in range(19)})
        md.append(f"## Row {row} (correction: {cname})\n")
        md.append(f"plain {res[row]['plain']:.2f} → stack {res[row]['stack']:.2f}: Δ {d:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]; "
                  + "; ".join(f"{k}: best {v['plain']:.2f} → stack {v['stack']:.2f} ({v['delta']:+.2f})"
                              for k, v in reps.items()) + f". **Verdict: {verdict}.**\n")
        md.append("Pieces (beside, at 0.5): " + ", ".join(f"{k} {v:.2f}" for k, v in pieces.items()) + "\n")
        md.append("Per class Δ: " + ", ".join(f"{k} {v:+.1f}" for k, v in res[row]["per_class_delta"].items()) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("o3", "o4a"))
    a = ap.parse_args()
    if a.what == "o3":
        run_o3(OPT / "o3_read")
    else:
        o3 = json.loads((OPT / "o3_read/read.json").read_text())
        run_o4a(OPT / "o4a_read", o3)


if __name__ == "__main__":
    main()
