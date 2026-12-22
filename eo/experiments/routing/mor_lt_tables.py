#!/usr/bin/env python
"""LT, the frozen learned table (Paper C's MoR thread, mor-codetable, 2026-12-22): A_k's own per-code depths at
checkpoint-3300, assigned under CT_k's realised train-split shares, for `mor.token.depth_table`'s code mode
(eo/train/depth_table.py). The design and its rule: /data/enric/reports/paper_c/mor_router_inputs/notes/mor-codetable.md
§23, written before any LT run.

THE QUESTION. CT (a table fixed at random per code, at A's load) falls short of A on three seeds. Is A's final per-code
table good in itself, or only because it developed together with A's body? LT is CT's recipe trained from scratch with
A_k's own table frozen instead of a random one: same seed, same load, no router, map codes on R's per-position draw.

THE RULE (`build`), for seed k and each image modality m:
  * n_c(d): A_k's positions on E1 (the 4,416 held-out val_clean nc rows; checkpoint-3300, fp32, GTX Titan X; the stored
    tokens_router.npz) whose INPUT is code c (the label at t - 1) and whose top-1 depth is d;
  * w_c: the train split's code counts (S0's codefreq.npz, as CT), per modality;
  * S_d: CT_k's realised train shares, the shares of ct_s<k>.json's depths under w.
  The table t maximises the agreement sum_c n_c(t(c)) subject to |sum_{c: t(c) = d} w_c / sum w - S_d| <= TOL for each d:
    1. the LP relaxation's prices: code c takes argmax(n_c1 - p w_c, n_c2 - q w_c, n_c3); the dual
       g(p, q) = sum_c max(..) + p S_1 + q S_2 is convex, q*(p) is exact from the sorted switching points and
       G(p) = g(p, q*(p)) is convex in p, so p* is found by bisection (`prices`); g(p*, q*) bounds the agreement;
    2. each code at its argmax there, the codes at a tie (those the LP splits) in each of their tied placements; then,
       while a share is more than TOL off, codes move from the fullest depth to the emptiest in order of their loss per
       unit mass at those prices, each only if it fits (`_repair`); the placement with the most agreement is kept
       (`assign`).
  Codes A_k never shows on E1 (n_c = 0) keep CT_k's depth; ties go to CT_k's depth (a bonus of 1 / (2 size) per code at
  CT_k's depth: less than one position in all, so it never trades agreement). Deterministic; numpy only.

THE FILE: code_table's format (eo/train/code_table.py: kind mor_code_table, version 1, n 3, one character per code),
order "learned", with the provenance under "build". A run names it and its sha256, as CT's.

  python eo/experiments/routing/mor_lt_tables.py build --seed 42 --out eo/train/code_tables/lt_s42.json
  python eo/experiments/routing/mor_lt_tables.py check eo/train/code_tables/lt_s42.json   # rebuild, byte for byte

Runs in `.venv` (numpy, torch for code_table's codebooks). CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from eo.train import code_table as CT  # noqa: E402

MODS = CT.MODALITIES
TOL = 5e-5
BASE_SEED = 20261222
#: A_k's E1 at checkpoint-3300 (fp32, GTX Titan X): Read-1's for A42 / A43, mor-codetable's for A44
E1 = {42: "/data/enric/reports/mor_mix/read1/e1_fp32/e1_A42/checkpoint-3300/tokens_router.npz",
      43: "/data/enric/reports/mor_mix/read1/e1_fp32/e1_A43/checkpoint-3300/tokens_router.npz",
      44: "/data/enric/reports/paper_c/mor_router_inputs/runs/mor-codetable/e1_fp32/e1_A44/checkpoint-3300/tokens_router.npz"}
CT_TABLE = {k: f"eo/train/code_tables/ct_s{k}.json" for k in (42, 43, 44)}
RULE = ("per modality: maximise A_k's E1 positions (checkpoint-3300, top-1, keyed by the input code) at the table's depth, "
        "subject to every depth's train share within TOL of CT_k's realised share; LP prices by bisection, argmax, then "
        "the cheapest codes per unit mass move until the shares fit; codes A_k never shows keep CT_k's depth; ties to CT_k")


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- A's counts per code
def e1_inputs(path):
    """(input code (rows, L) int64, -1 where none; input modality 1..6, 0 otherwise; top-1 depth 1..3) of an E1
    tokens_router.npz. The input at position t is the label at t - 1; asserted through the modality arrays."""
    z = np.load(path)
    lab, im, lm = z["label"], z["input_mod"], z["label_mod"]
    if not (im[:, 1:] == lm[:, :-1]).all():
        raise ValueError(f"{path}: input_mod is not label_mod shifted by one")
    inp = np.full(lab.shape, -1, dtype=np.int64)
    inp[:, 1:] = lab[:, :-1]
    return inp, im.astype(np.int64), z["depth"].astype(np.int64)


def counts_by_code(inp, im, dep, rows=None) -> Dict[str, np.ndarray]:
    """{modality: (codebook size, 3) counts of the depth (1..3) at the positions whose input is each code}, over all
    rows or the given ones."""
    books = CT.codebooks()
    out = {}
    for i, m in enumerate(MODS):
        off, size = books[m]
        sel = im == (i + 1)
        if rows is not None:
            rm = np.zeros(im.shape[0], dtype=bool)
            rm[rows] = True
            sel &= rm[:, None]
        c, d = inp[sel] - off, dep[sel]
        if c.size and (c.min() < 0 or c.max() >= size or d.min() < 1 or d.max() > 3):
            raise ValueError(f"{m}: an input code or depth out of range")
        n = np.zeros((size, 3), dtype=np.int64)
        np.add.at(n, (c, d - 1), 1)
        out[m] = n
    return out


def train_counts(path=CT.COUNTS_NPZ) -> Dict[str, np.ndarray]:
    z = np.load(path)
    return {m: np.asarray(z[m], dtype=np.int64) for m in MODS}


# ----------------------------------------------------------------------------------------------------- the assignment
def _qstar(v, w, S2, p):
    a = np.maximum(v[:, 0] - p * w, v[:, 2])
    r = (v[:, 1] - a) / w                                   # depth 2 iff q < r
    if not S2 > 0:
        return float(r.max() + 1.0)
    order = np.argsort(-r, kind="stable")
    cm = np.cumsum(w[order])
    j = min(int(np.searchsorted(cm, S2 - 1e-15)), len(r) - 1)   # the first j with cm[j] >= S2
    return float(r[order[j]])


def _net(v, w, p, q):
    u = np.stack([v[:, 0] - p * w, v[:, 1] - q * w, v[:, 2]], 1)
    t = u.argmax(1)
    return np.array([w[t == d].sum() for d in range(3)]), t, u


def prices(v, w, S, iters=400):
    """The LP's prices (p*, q*) on depths 1 and 2 (depth 3's is 0) and its bound g(p*, q*), for codes with w > 0."""
    B = float(np.max(np.abs(v[:, :, None] - v[:, None, :]).max((1, 2)) / w)) + 1.0
    lo, hi = -B, B
    for _ in range(iters):
        p = 0.5 * (lo + hi)
        D, _, _ = _net(v, w, p, _qstar(v, w, S[1], p))
        if S[0] - D[0] < 0:                                 # too much at depth 1: raise its price
            lo = p
        else:
            hi = p
        if hi - lo <= 1e-12 * max(1.0, abs(p)):
            break
    p = 0.5 * (lo + hi)
    q = _qstar(v, w, S[1], p)
    _, _, u = _net(v, w, p, q)
    return p, q, float(u.max(1).sum() + p * S[0] + q * S[1])


def _repair(ti, D, S, u, wi, eps):
    """Move codes until every share is within eps of S: from the fullest depth a to the emptiest b, in order of their loss
    per unit mass at the prices, (u_a - u_b) / w (stable on ties), each only if it fits what is left (+ eps); when none
    fits, the lightest moves (cheapest on ties) and later rounds even out. Returns (ti, moves, overshoots)."""
    ti, D = ti.copy(), D.copy()
    moves = overshoots = 0
    for _ in range(200):
        dev = D - S
        if np.abs(dev).max() <= eps:
            return ti, moves, overshoots
        a, b = int(dev.argmax()), int(dev.argmin())
        room = min(dev[a], -dev[b]) + eps
        cand = np.flatnonzero(ti == a)
        order = cand[np.argsort((u[cand, a] - u[cand, b]) / wi[cand], kind="stable")]
        moved = 0
        for c in order:
            if wi[c] <= room:
                ti[c] = b
                D[a] -= wi[c]
                D[b] += wi[c]
                room -= wi[c]
                moved += 1
                if D[a] - S[a] <= eps or S[b] - D[b] <= eps:
                    break
        if not moved:
            c = order[np.lexsort((u[order, a] - u[order, b], wi[order]))[0]]
            ti[c] = b
            D[a] -= wi[c]
            D[b] += wi[c]
            moved = 1
            overshoots += 1
        moves += moved
    raise RuntimeError("the share repair did not converge")


def assign(v, w, S, ct, eps, max_tied=4):
    """v (n, 3) values, w (n,) masses >= 0, S (3,) target masses, ct (n,) tie / fallback depths (0-based), eps the
    tolerance in mass. Returns (t 0-based, info). The codes the LP splits sit at a tie at its prices (up to max_tied of
    them, the smallest net gaps): every placement of them among their tied depths is repaired (`_repair`) and the one
    with the most agreement kept (the first, in itertools.product order, on ties)."""
    import itertools
    n = len(w)
    pos = w > 0
    t = np.where(v.max(1) > v[np.arange(n), ct], v.argmax(1), ct)          # no mass: argmax, ties to ct
    vi, wi = v[pos], w[pos]
    p, q, bound = prices(vi, wi, S)
    _, t0, u = _net(vi, wi, p, q)
    us = np.sort(u, 1)
    gap = us[:, 2] - us[:, 1]
    scale = np.abs(us[:, 2]) + 1.0
    tied = [int(c) for c in np.argsort(gap / scale, kind="stable")[:max_tied] if gap[c] <= 1e-9 * scale[c]]
    opts = [[int(d) for d in np.flatnonzero(u[c] >= us[c, 2] - 1e-9 * scale[c])] for c in tied]
    best = None
    for combo in itertools.product(*opts):
        ti = t0.copy()
        for c, d in zip(tied, combo):
            ti[c] = d
        D = np.array([wi[ti == d].sum() for d in range(3)])
        ti, moves, over = _repair(ti, D, S, u, wi, eps)
        obj = float(vi[np.arange(len(wi)), ti].sum())
        if best is None or obj > best[0]:
            best = (obj, ti, moves, over, combo)
    obj, ti, moves, over, combo = best
    t[pos] = ti
    return t, {"p": p, "q": q, "lp_bound": bound, "objective": float(v[np.arange(n), t].sum()), "moves": int(moves),
               "overshoots": int(over), "tied": len(tied), "placements": int(np.prod([len(o) for o in opts]))}


def lt_modality(n, w, ctd, tol=TOL):
    """One modality's LT depths (0-based) and its record. n (size, 3) A's counts, w (size,) train counts, ctd (size,)
    CT's depths (0-based)."""
    n = np.asarray(n, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    size = len(w)
    S = np.array([w[ctd == d].sum() for d in range(3)])
    seen = n.sum(1) > 0
    Sf = S - np.array([w[~seen & (ctd == d)].sum() for d in range(3)])
    bonus = np.zeros((size, 3))
    bonus[np.arange(size), ctd] = 1.0 / (2 * size)
    ts, info = assign((n + bonus)[seen], w[seen], Sf, ctd[seen], tol)
    t = ctd.copy()
    t[seen] = ts
    D = np.array([w[t == d].sum() for d in range(3)])
    if np.abs(D - S).max() > tol + 1e-12:
        raise RuntimeError(f"shares {D} miss CT's {S} by more than {tol}")
    info.update({"targets": [float(x) for x in S], "realised": [float(x) for x in D],
                 "max_dev": float(np.abs(D - S).max()), "codes_seen": int(seen.sum()),
                 "unseen_train_mass": float(w[~seen].sum())})
    return t, info


def agreement(depths0: np.ndarray, n: np.ndarray) -> float:
    """The share of A's positions (counts n, (size, 3)) at which a table (0-based depths) gives A's depth."""
    tot = n.sum()
    return float(n[np.arange(len(depths0)), depths0].sum() / tot) if tot else float("nan")


def tables(cnt: Dict[str, np.ndarray], ct_depths: Dict[str, np.ndarray], wcounts: Dict[str, np.ndarray],
           tol: float = TOL):
    """{m: 0-based depths}, {m: record} for counts cnt at CT's depths (1-based arrays, as code_table.parse gives)."""
    out, rec = {}, {}
    for m in MODS:
        ctd = np.asarray(ct_depths[m], dtype=np.int64) - 1
        out[m], rec[m] = lt_modality(cnt[m], wcounts[m], ctd, tol)
    return out, rec


def shuffled(cnt: Dict[str, np.ndarray], k: int) -> Dict[str, np.ndarray]:
    """A control: each modality's count rows permuted over the codes A shows (n > 0; default_rng([BASE_SEED, k, 99,
    i_m])), so the same codes carry evidence, each another code's."""
    out = {}
    for i, m in enumerate(MODS):
        seen = np.flatnonzero(cnt[m].sum(1) > 0)
        c = cnt[m].copy()
        c[seen] = cnt[m][seen[np.random.default_rng([BASE_SEED, int(k), 99, i]).permutation(len(seen))]]
        out[m] = c
    return out


# ----------------------------------------------------------------------------------------------------------- the file
def build(k: int, capture: Optional[str] = None, ct_path: Optional[str] = None, counts_npz: str = CT.COUNTS_NPZ,
          tol: float = TOL) -> dict:
    """LT_k's table document (code_table's format, order "learned")."""
    capture = capture or E1[int(k)]
    ct_path = ct_path or CT_TABLE[int(k)]
    ctp = Path(ct_path) if Path(ct_path).is_absolute() else REPO / ct_path
    ctab = CT.read(ctp, n=3)
    inp, im, dep = e1_inputs(capture)
    cnt = counts_by_code(inp, im, dep)
    w = train_counts(counts_npz)
    t0, rec = tables(cnt, ctab["depths"], w, tol)
    for m in MODS:
        ctd = ctab["depths"][m].astype(np.int64) - 1
        rec[m]["agree_lt"] = agreement(t0[m], cnt[m])
        rec[m]["agree_ct"] = agreement(ctd, cnt[m])
        rec[m]["e1_positions"] = int(cnt[m].sum())
    pooled = {key: float(sum(rec[m][key] * rec[m]["e1_positions"] for m in MODS) /
                         sum(rec[m]["e1_positions"] for m in MODS)) for key in ("agree_lt", "agree_ct")}
    depths = {m: (t0[m].astype(np.uint8) + 49).tobytes().decode("ascii") for m in MODS}
    return {"version": CT.VERSION, "kind": CT.KIND, "n": 3, "modalities": list(MODS), "order": "learned",
            "depths": depths,
            "build": {"rule": RULE, "seed": int(k), "tol": float(tol),
                      "a_capture": {"path": str(capture), "sha256": sha256_file(capture),
                                    "what": f"A{k}'s E1 at checkpoint-3300, fp32, top-1 depth by input code"},
                      "ct_table": {"path": str(ct_path), "sha256": ctab["sha256"]},
                      "counts": {"path": str(counts_npz), "sha256": sha256_file(counts_npz)},
                      "pooled": pooled, "per_modality": rec}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        doc = build(a.seed)
        h = CT.write(a.out, doc)
        print(f"{a.out}: sha256 {h}")
        for m in MODS:
            r = doc["build"]["per_modality"][m]
            print(f"  {m:6s} agree LT {r['agree_lt']:.4f} CT {r['agree_ct']:.4f}  shares {[round(x, 5) for x in r['realised']]}"
                  f" CT {[round(x, 5) for x in r['targets']]}  dev {r['max_dev']:.1e}  LP bound {r['lp_bound']:.1f} "
                  f"objective {r['objective']:.1f}")
        print(f"  pooled agree LT {doc['build']['pooled']['agree_lt']:.4f} CT {doc['build']['pooled']['agree_ct']:.4f}")
        return 0
    raw = Path(a.path).read_bytes()
    bd = json.loads(raw)["build"]
    doc = build(int(bd["seed"]), bd["a_capture"]["path"], bd["ct_table"]["path"], bd["counts"]["path"], float(bd["tol"]))
    same = CT.dumps(doc).encode() == raw
    print(f"{a.path}: rebuilt {'byte for byte' if same else 'DIFFERS'} (sha256 {CT.sha256_bytes(raw)})")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
