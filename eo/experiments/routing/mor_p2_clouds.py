"""Paper C, MoR, meeting point 2, step 2: do cloudy tokens get a different depth from the learned router, and should
they? (docs plans/paper_c_mor_analyses.md §6.2; the rule is in the mor-clouds notes,
/data/enric/reports/paper_c/mor_router_inputs/notes/mor-clouds.md §2, written 2026-12-17 16:16 CET before any number.)

  labels   (`mor` env, CPU) per E1 row and 16 x 16 cell of the 224 centre crop, the counts of TerraMesh's SEnSeI
           cloud_mask classes (0 land, 1 water, 2 snow, 3 thin cloud, 4 thick cloud, 5 shadow, 6+ other), from
           val/'s S2L2A tars. -> labels.npz
  read     (`a2seg` env, CPU) gates G1/G2, (a) the router's depth on cloudy vs clear positions (A42, A43 against R42,
           R43; 990/1980/3300), (b) the forced-depth gains on router-info's 256 rows, (c) the regret / value /
           headroom of a cloudy/clear split, every check with its control. -> read.json, read.md
  pastis   (`a2seg` env, CPU) descriptive: PASTIS-7 frames labelled by step 1's bright-white score, the router's
           depth on cloudy vs clear frames (A42, A43, R42). -> pastis.json
  selftest (`a2seg`) the two-group transport LP against a brute-force grid.

Outputs: /data/enric/reports/paper_c/mor_point2/clouds/.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

OUT = Path("/data/enric/reports/paper_c/mor_point2/clouds")
VAL = Path("/data/enric/data/TerraMesh/val")
CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
FULL = Path("/data/enric/reports/paper_c/mor_meeting/captures/full_fp32")
READ1 = Path("/data/enric/reports/mor_mix/read1/e1_fp32")
RI = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-info")
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")
RUNS = ("A42", "A43", "R42", "R43")
SAVES = (990, 1980, 3300)
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
PRIMARY = (1, 5)
N_BOOT, SEED = 10_000, 20261217
NC = 196
GAP_A, GAP_R = 0.0075, 0.0170          # E1 seed gaps (Read-1), quoted
BAR_HEAD = max(0.002, GAP_A / 4)


# ------------------------------------------------------------------ labels (mor env)

def _cells(a):
    s = a.shape[:-2]
    x = a.reshape(*s, 14, 16, 14, 16)
    return np.moveaxis(x, -3, -2).reshape(*s, NC, 256)


def _job(args):
    from eo.terramesh_tok import io as tio, preprocess as P
    shard, items = args
    want = {s for _, s in items}
    got = {}
    with tarfile.open(VAL / "S2L2A" / shard) as tf:
        for m in tf:
            if m.name.endswith(".zarr.zip") and m.name[:-9] in want:
                got[m.name[:-9]] = tio._decode_zarr_zip(tf.extractfile(m).read(), "cloud_mask")
    assert set(got) == want, (shard, len(want - set(got)))
    out = []
    for i, s in items:
        cm = P.center_crop(got[s][0])
        c = _cells(cm.astype(np.int64))
        out.append((i, np.stack([(c == k).sum(-1) for k in range(7)], -1).astype(np.uint16)))
    return out


def cmd_labels():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = np.load(READ1 / "e1_A42/checkpoint-3300/eval_rows.npy")
    idx = pd.read_parquet(VAL / "tok_index.parquet").set_index("row")
    sub = pd.DataFrame({"i": np.arange(len(rows)), "stem": idx.loc[rows, "stem"].values,
                        "shard": idx.loc[rows, "source_shard"].values})
    jobs = [(sh, list(zip(g.i, g.stem))) for sh, g in sub.groupby("shard")]
    counts = np.zeros((len(rows), NC, 7), np.uint16)
    done = np.zeros(len(rows), bool)
    with Pool(8) as pool:
        for k, res in enumerate(pool.imap_unordered(_job, jobs)):
            for i, c in res:
                counts[i], done[i] = c, True
            print("shard", k + 1, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    assert done.all() and (counts.sum(-1) == 256).all()
    np.savez_compressed(OUT / "labels.npz", rows=rows, counts=counts)
    print("labels written", round(time.time() - t0), "s")


# ------------------------------------------------------------------ label logic

def cell_labels(counts):
    """(rows, 196, 7) -> (rows, 196) int8: 1 cloudy, 0 clear, -1 neither; and thick-cloudy (bool)."""
    cloud = counts[..., 3].astype(int) + counts[..., 4]
    lab = np.full(counts.shape[:2], -1, np.int8)
    lab[cloud >= 128] = 1
    lab[(counts[..., 0].astype(int) + counts[..., 1]) == 256] = 0
    return lab, counts[..., 4] >= 128


def block_starts(mods_row):
    """{modality: first input position of its 196-run} from an input-modality row."""
    out = {}
    for m in MODS:
        p = np.flatnonzero(mods_row == m)
        if p.size:
            assert p.size == NC and p[-1] - p[0] == NC - 1, (m, p.size)
            out[m] = int(p[0])
    return out


def position_labels(mods, cl, L):
    """(rows, L) int8 position labels per modality: dict m -> (rows, L) with 1 cloudy, 0 clear, -1 excluded.
    Position start + j (j = 0..194) has input cell j and target cell j + 1; both must carry the label."""
    pair = np.where(cl[:, :-1] == cl[:, 1:], cl[:, :-1], -1)       # (rows, 195)
    out = {m: np.full((mods.shape[0], L), -1, np.int8) for m in MODS}
    for r in range(mods.shape[0]):
        for m, s in block_starts(mods[r]).items():
            out[m][r, s:s + NC - 1] = pair[r]
    return out


# ------------------------------------------------------------------ statistics

def boot_w(G, n=N_BOOT, seed=SEED):
    return np.random.default_rng(seed).multinomial(G, [1.0 / G] * G, size=n).astype(np.float64)


def gsum(x, g, G):
    out = np.zeros((G,) + np.shape(x)[1:])
    np.add.at(out, g, np.asarray(x, np.float64))
    return out


def ci(d):
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def excl0(iv):
    return iv[0] > 0 or iv[1] < 0


def stats_depth(depth, plab, g, G, W):
    """Per-row sums -> point and draws of Δ_pool and Δ_within (rows mixed: >= 5 of each)."""
    dep = depth.astype(np.float64)
    c, l = plab == 1, plab == 0
    nc, nl = c.sum(1), l.sum(1)
    dc, dl = np.where(c, dep, 0).sum(1), np.where(l, dep, 0).sum(1)
    S = gsum(np.stack([dc, nc, dl, nl], 1), g, G)
    pt = S.sum(0)
    pool_pt = pt[0] / max(pt[1], 1) - pt[2] / max(pt[3], 1)
    B = W @ S
    with np.errstate(invalid="ignore", divide="ignore"):
        pool_b = B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3]
    mix = (nc >= 5) & (nl >= 5)
    n = np.where(mix, np.minimum(nc, nl), 0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.where(mix, dc / np.maximum(nc, 1) - dl / np.maximum(nl, 1), 0.0)
    S2 = gsum(np.stack([n * diff, n], 1), g, G)
    within_pt = S2[:, 0].sum() / max(S2[:, 1].sum(), 1)
    B2 = W @ S2
    with np.errstate(invalid="ignore", divide="ignore"):
        within_b = B2[:, 0] / B2[:, 1]
    return dict(pool=pool_pt, pool_b=pool_b, within=within_pt, within_b=within_b, n_cloudy=int(nc.sum()),
                n_clear=int(nl.sum()), mixed_rows=int(mix.sum()), groups_10=int((gsum(nc, g, G) >= 10).sum()),
                mean_cloudy=pt[0] / max(pt[1], 1), mean_clear=pt[2] / max(pt[3], 1))


def verdict_a(D, key):
    """D[run] -> dict with key, key+'_b' (time means). Pass: A_k - R_k excludes 0 on both seeds, same sign."""
    out = {}
    for k in ("42", "43"):
        d = D["A" + k][key + "_b"] - D["R" + k][key + "_b"]
        out["A-R_" + k] = dict(point=float(D["A" + k][key] - D["R" + k][key]), ci=ci(d))
    s = [np.sign(out["A-R_" + k]["point"]) for k in ("42", "43")]
    out["pass"] = bool(all(excl0(out["A-R_" + k]["ci"]) for k in ("42", "43")) and s[0] == s[1] != 0)
    out["direction"] = "deeper" if s[0] > 0 else "shallower"
    return out


# ------------------------------------------------------------------ LP for (c)

def lp_two(w, L, C):
    """min Σ x_gd C_gd, x >= 0, Σ_d x_gd = w_g, Σ_g x_gd = L_d. w (2,), L (3,), C (2, 3) -> (cost, x)."""
    from scipy.optimize import linprog
    A = np.zeros((5, 6))
    A[0, :3] = 1
    A[1, 3:] = 1
    for d in range(3):
        A[2 + d, d] = A[2 + d, 3 + d] = 1
    b = np.concatenate([w, L])
    r = linprog(C.ravel(), A_eq=A[:-1], b_eq=b[:-1], bounds=(0, None), method="highs")
    assert r.status == 0, r.message
    return float(r.fun), r.x.reshape(2, 3)


def split_numbers(w, mix, C):
    """w (2,) group shares; mix (2, 3) depth mixes; C (2, 3) costs -> regret, value, headroom (per token of m)."""
    L = (w[:, None] * mix).sum(0)
    v_r = float((w[:, None] * mix * C).sum())
    v_o, _ = lp_two(w, L, C)
    pool = L / L.sum()
    v_p = float((w[:, None] * pool[None, :] * C).sum())
    v_swap = float((w[:, None] * mix[::-1] * C).sum()) if np.allclose(w, w[::-1]) else None
    return dict(regret=v_r - v_o, value=v_p - v_r, headroom=v_p - v_o, v_router=v_r, v_opt=v_o, v_pool=v_p,
                v_swap=v_swap)


def cmd_selftest():
    rng = np.random.default_rng(0)
    worst, n_ok = 0.0, 0
    for _ in range(300):
        w = rng.dirichlet([1, 1])
        L = rng.dirichlet([1, 1, 1])
        C = rng.normal(size=(2, 3))
        c, x = lp_two(w, L, C)
        best = np.inf                      # brute force over the 2-dof plan x_00, x_01 on a grid
        for a in np.linspace(0, 1, 201):
            for b in np.linspace(0, 1, 201):
                x0 = np.array([a * w[0], b * w[0], 0.0])
                x0[2] = w[0] - x0[0] - x0[1]
                x1 = L - x0
                if x0[2] < -1e-12 or (x1 < -1e-12).any():
                    continue
                best = min(best, float((x0 * C[0]).sum() + (x1 * C[1]).sum()))
        assert c <= best + 1e-9, (c, best)
        if np.isfinite(best):
            n_ok += 1
            worst = max(worst, best - c)
    assert n_ok >= 250 and worst < 0.05, (n_ok, worst)
    print(f"LP selftest: {n_ok} of 300 random problems with a feasible grid point; LP never above the grid; "
          f"max grid-minus-LP {worst:.4f}")
    # known answer: equal costs -> zero regret/value/headroom
    s = split_numbers(np.array([.3, .7]), np.array([[.2, .5, .3], [.4, .4, .2]]), np.array([[1., 2, 3]] * 2) * 0 +
                      np.array([3.0, 2.5, 2.4]))
    assert max(abs(s["regret"]), abs(s["value"]), abs(s["headroom"])) < 1e-9, s
    print("selftest PASS")
    return 0


# ------------------------------------------------------------------ read

def _shuffle(pl, seed):
    rg = np.random.default_rng(seed)
    pl = pl.copy()
    for r in range(pl.shape[0]):
        ix = np.flatnonzero(pl[r] >= 0)
        pl[r, ix] = pl[r, rg.permutation(ix)]
    return pl


_DEP = {}


def load_depths(run, save):
    if (run, save) in _DEP:
        return _DEP[(run, save)]
    p = (READ1 / f"e1_{run}/checkpoint-3300") if save == 3300 else (FULL / run / f"checkpoint-{save}")
    z = np.load(p / "tokens_router.npz")
    _DEP[(run, save)] = (np.load(p / "eval_rows.npy"), {k: z[k] for k in ("depth", "input_mod", "label_mod", "label")})
    return _DEP[(run, save)]


def cmd_read():
    from eo.routing import stats as RS
    t0 = time.time()
    L0 = np.load(OUT / "labels.npz")
    rows, counts = L0["rows"], L0["counts"]
    cl, thick = cell_labels(counts)
    g = RS.eval_groups(rows)
    G = int(g.max()) + 1
    W = boot_w(G)
    doc = {"rule": "mor-clouds notes §2, 2026-12-17 16:16 CET", "ran": time.strftime("%F %T"), "n_rows": len(rows),
           "n_groups": G, "cells": {"cloudy": int((cl == 1).sum()), "clear": int((cl == 0).sum()),
                                    "neither": int((cl == -1).sum()), "thick": int(thick.sum()),
                                    "rows_with_cloudy_cell": int((cl == 1).any(1).sum())}}

    # -------- G1 row map
    from eo.terramesh_tok import contract as C
    _, z = load_depths("A42", 3300)
    lab, lm = z["label"], z["label_mod"]
    s2 = np.stack([lab[r, lm[r] == 1] for r in range(len(rows))]).astype(np.int64)
    tok = np.load(CLEAN / C.tok_dir_name("S2L2A") / "tokens.npy", mmap_mode="r")
    d = np.unique(s2 - tok[rows].astype(np.int64))
    dc = np.unique(s2 - tok[np.roll(rows, 1)].astype(np.int64))
    doc["G1"] = {"n_offsets": int(d.size), "offset": int(d[0]), "control_n_offsets": int(dc.size),
                 "pass": bool(d.size == 1 and dc.size > 1)}
    mods = z["input_mod"]
    for r in range(len(rows)):
        assert all(np.array_equal(np.flatnonzero(mods[r] == m), np.flatnonzero(lm[r] == m) + 1)
                   for m in block_starts(mods[r]))

    # -------- G2 cell alignment (S2L2A code -> cloudy/clear)
    code = tok[rows].astype(np.int64)

    def acc(labgrid):
        ok = labgrid >= 0
        tr, te = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
        tr[0::2], te[1::2] = True, True
        c_tr, y_tr = code[tr][ok[tr]], labgrid[tr][ok[tr]]
        tab = {}
        for c_, y_ in zip(c_tr.tolist(), y_tr.tolist()):
            tab.setdefault(c_, [0, 0])[y_] += 1
        glob = int(np.mean(y_tr) >= 0.5)
        pred = np.array([(int(tab[c_][1] > tab[c_][0]) if c_ in tab else glob) for c_ in code[te][ok[te]].tolist()])
        return float((pred == labgrid[te][ok[te]]).mean())

    def maps(grid):
        g2 = grid.reshape(-1, 14, 14)
        out = {}
        for k in range(4):
            for f in (False, True):
                x = np.rot90(g2, k, axes=(1, 2))
                x = x[:, :, ::-1] if f else x
                out[f"rot{k}{'f' if f else ''}"] = x.reshape(-1, NC)
        for dy, dx in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]:
            x = np.full_like(g2, -1)
            ys, xs = slice(max(dy, 0), 14 + min(dy, 0)), slice(max(dx, 0), 14 + min(dx, 0))
            yd, xd = slice(max(-dy, 0), 14 + min(-dy, 0)), slice(max(-dx, 0), 14 + min(-dx, 0))
            x[:, yd, xd] = g2[:, ys, xs]
            out[f"shift{dy},{dx}"] = x.reshape(-1, NC)
        return out

    def g2_rank(grid):
        a = {k: acc(v) for k, v in maps(grid).items()}
        best = max(a, key=a.get)
        second = max(v for k, v in a.items() if k != best)
        return a, best, a[best] - second
    a_id, best, margin = g2_rank(cl)
    tr = cl.reshape(-1, 14, 14).transpose(0, 2, 1).reshape(-1, NC)
    a_ctrl, best_c, _ = g2_rank(tr)
    ar = np.arange(NC).reshape(1, NC)
    tkey = [k for k, v in maps(ar).items() if np.array_equal(v, ar.reshape(1, 14, 14).transpose(0, 2, 1).reshape(1, NC))]
    doc["G2"] = {"acc": a_id, "best": best, "margin": margin, "control_best": best_c, "transpose_key": tkey,
                 "pass": bool(best == "rot0" and margin >= 0.005 and best_c in tkey)}
    # G2b (amendment 2026-12-17 16:24, after G2 failed for want of discrimination): the cell's cloud fraction (classes
    # 3 + 4) predicted by its S2L2A code's mean fraction (fit on even rows, 20 pseudo-counts toward the mean), read as
    # Pearson r on odd rows, over all cells. Identity must be highest by >= 0.005; with the grid transposed, the
    # transpose must win.
    frac = (counts[..., 3].astype(np.float64) + counts[..., 4]) / 256.0

    def r_of(grid):
        ok = grid >= 0
        trm = np.zeros(len(rows), bool)
        trm[0::2] = True
        c_, y_ = code[trm][ok[trm]], grid[trm][ok[trm]]
        V = int(code.max()) + 1
        sm, nn = np.bincount(c_, y_, minlength=V), np.bincount(c_, minlength=V)
        mu = (sm + 20 * y_.mean()) / (nn + 20)
        return float(np.corrcoef(mu[code[~trm][ok[~trm]]], grid[~trm][ok[~trm]])[0, 1])

    def g2b_rank(grid):
        a = {k: r_of(v.astype(np.float64)) for k, v in maps(grid).items()}
        bst = max(a, key=a.get)
        return a, bst, a[bst] - max(v for k, v in a.items() if k != bst)
    rb, bb, mb = g2b_rank(frac)
    _, bbc, _ = g2b_rank(frac.reshape(-1, 14, 14).transpose(0, 2, 1).reshape(-1, NC))
    doc["G2b"] = {"r": rb, "best": bb, "margin": mb, "control_best": bbc,
                  "pass": bool(bb == "rot0" and mb >= 0.005 and bbc in tkey)}
    print("G1", doc["G1"], "\nG2 best", best, round(margin, 4), "control", best_c, "\nG2b", bb, round(mb, 4), bbc,
          flush=True)

    # -------- (a)
    _PL = {}

    def plabs_of(md, grid=cl, tag="main"):
        k = (md.tobytes().__hash__(), tag)
        if k not in _PL:
            _PL[k] = position_labels(md, grid, md.shape[1])
        return _PL[k]
    plabs = plabs_of(mods)
    rng = np.random.default_rng(1)
    shuf = cl.copy()
    perm_lab = {}
    for m in MODS:                    # C-a1: within (modality, row), on position labels
        pl = plabs[m].copy()
        for r in range(len(rows)):
            ix = np.flatnonzero(pl[r] >= 0)
            pl[r, ix] = pl[r, rng.permutation(ix)]
        perm_lab[m] = pl
    rng2 = np.random.default_rng(2)
    der = rng2.permutation(len(rows))
    while (der == np.arange(len(rows))).any():
        der = rng2.permutation(len(rows))
    plab_der = position_labels(mods, cl[der], mods.shape[1])       # C-a2
    # each run's modality layout differs by row? the order is fixed by the loader (same rows, same workers): check
    res_a = {}
    planted = {}
    for run in RUNS:
        for s in SAVES:
            rws, zz = load_depths(run, s)
            assert np.array_equal(rws, rows), (run, s)
            same = np.array_equal(zz["input_mod"], mods)
            layouts_same = locals().setdefault("layouts_same", {})
            layouts_same[f"{run}@{s}"] = bool(same)
            if not same:      # the shuffles are defined on Read-1 A42's layout; another layout gets its own labels
                assert all(set(block_starts(zz["input_mod"][r])) == set(block_starts(mods[r])) for r in range(len(rows)))
            pl_main = plabs_of(zz["input_mod"])
            dep = zz["depth"]
            for m in MODS:
                res_a[(run, s, m, "main")] = stats_depth(dep, pl_main[m], g, G, W)
                if same:
                    res_a[(run, s, m, "Ca1")] = stats_depth(dep, perm_lab[m], g, G, W)
                    res_a[(run, s, m, "Ca2")] = stats_depth(dep, plab_der[m], g, G, W)
                else:
                    res_a[(run, s, m, "Ca1")] = stats_depth(dep, _shuffle(pl_main[m], 1 + m), g, G, W)
                    res_a[(run, s, m, "Ca2")] = stats_depth(dep, plabs_of(zz["input_mod"], cl[der], "der")[m], g, G, W)
                if run.startswith("R") and m in PRIMARY:
                    rp = np.random.default_rng(3 + s + m)
                    dp = dep.copy()
                    hit = (pl_main[m] == 1) & (rp.random(dep.shape) < 0.10)
                    dp[hit] = 3
                    res_a[(run, s, m, "Ca3")] = stats_depth(dp, pl_main[m], g, G, W)
        print("a:", run, round(time.time() - t0), "s", flush=True)

    def tmean(run, m, var):
        xs = [res_a[(run, s, m, var)] for s in SAVES]
        return {k: (np.mean([x[k] for x in xs], 0) if k in ("pool", "within", "pool_b", "within_b", "mean_cloudy",
                                                              "mean_clear") else xs[-1][k]) for k in xs[0]}
    A = {}
    for m in MODS:
        D = {run: tmean(run, m, "main") for run in RUNS}
        e = {"counts": {k: D["A42"][k] for k in ("n_cloudy", "n_clear", "mixed_rows", "groups_10")}}
        e["underpowered"] = bool(D["A42"]["groups_10"] < 20)
        for run in RUNS:
            e[run] = {"pool": float(D[run]["pool"]), "pool_ci": ci(D[run]["pool_b"]),
                      "within": float(D[run]["within"]), "within_ci": ci(D[run]["within_b"]),
                      "mean_cloudy": float(D[run]["mean_cloudy"]), "mean_clear": float(D[run]["mean_clear"]),
                      "per_save_pool": [float(res_a[(run, s, m, "main")]["pool"]) for s in SAVES],
                      "per_save_within": [float(res_a[(run, s, m, "main")]["within"]) for s in SAVES]}
        e["verdict_pool"] = verdict_a(D, "pool")
        e["verdict_within"] = verdict_a(D, "within")
        # controls
        ca1 = {f"{run}@{s}": ci(res_a[(run, s, m, "Ca1")]["within_b"]) for run in RUNS for s in SAVES}
        e["C-a1"] = {"ci": ca1, "pass": bool(not any(excl0(v) for v in ca1.values()))}
        ca2 = {run: ci(tmean(run, m, "Ca2")["pool_b"]) for run in RUNS}
        e["C-a2"] = {"ci": ca2, "points": {run: float(tmean(run, m, "Ca2")["pool"]) for run in RUNS},
                     "pass": bool(not any(excl0(v) for v in ca2.values()))}
        if m in PRIMARY:
            Dp = {"A42": tmean("R42", m, "Ca3"), "A43": tmean("R43", m, "Ca3"), "R42": D["R42"], "R43": D["R43"]}
            v = verdict_a(Dp, "pool")
            e["C-a3"] = {"verdict": v, "pass": v["pass"]}
        A[MODS[m]] = e
    doc["a"] = A
    doc["layouts_same_as_A42_3300"] = locals().get("layouts_same")
    print("a done", round(time.time() - t0), "s", flush=True)

    # -------- (b) and (c): router-info's 256 rows
    B, Cc = {}, {}
    ri_rows = {}
    for body in ("R42", "R43", "A42", "U2"):
        cap = json.load(open(RI / f"{body}_e1/capture.json"))
        sel = np.asarray(cap["rows_sel_dataset_index"])
        meta = np.load(RI / f"{body}_e1/meta_arrays.npz")
        ce = np.load(RI / f"{body}_e1/ce.npz")
        mm = meta["mods"].astype(np.int64)
        # G1 on these rows: labels of S2L2A positions equal Read-1's labels of the same dataset rows
        lab_ri = meta["labels"]
        ok = True
        for i, r in enumerate(sel):
            p_ri = np.flatnonzero(mm[i] == 1)
            p_r1 = np.flatnonzero(mods[r] == 1)
            # router-info stores labels unshifted, and masks EO: compare cells 1..195
            ok &= np.array_equal(lab_ri[i, p_ri[:-1] + 1], lab[r, p_r1[:-1]])
        okc = all(np.array_equal(lab_ri[i, np.flatnonzero(mm[i] == 1)[:-1] + 1], lab[sel[(i + 1) % len(sel)],
                  np.flatnonzero(mods[sel[(i + 1) % len(sel)]] == 1)[:-1]]) for i in range(len(sel)))
        ri_rows[body] = sel
        pl = position_labels(mm, cl[sel], mm.shape[1])
        pl_der = position_labels(mm, cl[der][sel], mm.shape[1])
        seeds = ("s0", "s1") if body.startswith("R") else ("s0",)
        CE = {d: np.mean([ce[f"d{d}_{s}"].astype(np.float64) for s in seeds], 0) for d in (1, 2, 3)}
        CEs = {s: {d: ce[f"d{d}_{s}"].astype(np.float64) for d in (1, 2, 3)} for s in seeds}
        n = len(sel)
        gi = np.arange(n)
        Wr = boot_w(n)
        eb = {"G1_rows": {"pass": bool(ok and not okc), "match": bool(ok), "control_match": bool(okc)}}
        for m in MODS:
            e = {}
            c, l = pl[m] == 1, pl[m] == 0
            e["n_cloudy"], e["n_clear"] = int(c.sum()), int(l.sum())
            e["rows_10"] = int((c.sum(1) >= 10).sum())
            e["ce_mean"] = {lbl: [float(CE[d][msk].mean()) if msk.any() else None for d in (1, 2, 3)]
                            for lbl, msk in (("cloudy", c), ("clear", l))}
            for gn, (a_, b_) in {"g12": (1, 2), "g23": (2, 3), "g13": (1, 3)}.items():
                gg = CE[a_] - CE[b_]
                st = stats_depth(gg, pl[m], gi, n, Wr)
                e[gn] = {"delta": float(st["pool"]), "ci": ci(st["pool_b"]), "within": float(st["within"]),
                         "within_ci": ci(st["within_b"]), "mean_cloudy": float(st["mean_cloudy"]),
                         "mean_clear": float(st["mean_clear"])}
                if len(seeds) == 2:
                    e[gn]["per_gate_seed"] = [float(stats_depth(CEs[s][a_] - CEs[s][b_], pl[m], gi, n, Wr)["pool"])
                                              for s in seeds]
                # controls
                plw = pl[m].copy()
                rg = np.random.default_rng(11 + m)
                for r in range(n):
                    ix = np.flatnonzero(plw[r] >= 0)
                    plw[r, ix] = plw[r, rg.permutation(ix)]
                e[gn]["C-b1_within_ci"] = ci(stats_depth(gg, plw, gi, n, Wr)["within_b"])
                e[gn]["C-b2_ci"] = ci(stats_depth(gg, pl_der[m], gi, n, Wr)["pool_b"])
            if m in PRIMARY:
                gp = np.where(c, CE[1] - 0.05, CE[1]) - CE[2]
                stp = stats_depth(gp, pl[m], gi, n, Wr)
                e["C-b3_planted_g12_ci"] = ci(stp["pool_b"])
            # the cloud rule against uniform 2 (descriptive, additive): cloudy -> 1, the saved passes to random clear
            # positions of m at 3
            if c.any() and l.any():
                N_img = float(meta["scored"].sum())
                rule = (-(CE[1] - CE[2])[c].sum() + c.sum() * (CE[2] - CE[3])[l].mean())
                e["cloud_rule_vs_u2"] = {"per_token_m": float(rule / (c.sum() + l.sum())),
                                         "per_e1_image_token": float(rule / N_img)}
            eb[MODS[m]] = e
        B[body] = eb
        print("b:", body, round(time.time() - t0), "s", flush=True)

        # (c)
        cc = {}
        for m in MODS:
            c, l = pl[m] == 1, pl[m] == 0
            if c.sum() < 10:
                continue
            N_img = float(meta["scored"].sum())
            share = (c.sum() + l.sum()) / N_img
            w = np.array([c.sum(), l.sum()], float)
            w /= w.sum()
            Cm = np.array([[CE[d][msk].mean() for d in (1, 2, 3)] for msk in (c, l)])
            if body in ("A42", "R42", "R43"):
                if body.startswith("A"):
                    mixes = []
                    for s in SAVES:
                        _, zz = load_depths(body, s)
                        dep, plz = zz["depth"], plabs_of(zz["input_mod"])[m]
                        mixes.append([[(dep[plz == k] == d).mean() for d in (1, 2, 3)] for k in (1, 0)])
                    mix = np.mean(mixes, 0)
                else:
                    mixes = []
                    for s in SAVES:
                        _, zz = load_depths(body, s)
                        dep = zz["depth"][plabs_of(zz["input_mod"])[m] >= 0]
                        mixes.append([(dep == d).mean() for d in (1, 2, 3)])
                    mix = np.repeat(np.mean(mixes, 0)[None], 2, 0)
                sn = split_numbers(w, mix, Cm)
                # bootstrap over rows: C and w
                rs = np.random.default_rng(SEED)
                per_row = np.stack([np.stack([np.where(msk, CE[d], 0).sum(1) for d in (1, 2, 3)], 1)
                                    for msk in (c, l)], 1)          # (rows, 2, 3)
                cnt = np.stack([c.sum(1), l.sum(1)], 1).astype(float)  # (rows, 2)
                draws = {"regret": [], "value": [], "headroom": []}
                for _ in range(2000):
                    wr = rs.multinomial(n, [1.0 / n] * n).astype(float)
                    sc = (wr[:, None, None] * per_row).sum(0)
                    nn = (wr[:, None] * cnt).sum(0)
                    if (nn == 0).any():
                        continue
                    x = split_numbers(nn / nn.sum(), mix, sc / nn[:, None])
                    for k in draws:
                        draws[k].append(x[k])
                ent = {k: float(sn[k]) for k in ("regret", "value", "headroom", "v_router", "v_opt", "v_pool")}
                ent.update({f"{k}_ci": ci(np.array(v)) for k, v in draws.items()})
                ent.update({"share_of_e1_image": float(share), "mix_cloudy": mix[0].tolist(),
                            "mix_clear": mix[1].tolist(), "C_cloudy": Cm[0].tolist(), "C_clear": Cm[1].tolist(),
                            "w_cloudy": float(w[0])})
                ent["headroom_per_e1_image"] = float(sn["headroom"] * share)
                ent["headroom_per_e1_image_ci"] = [v * share for v in ent["headroom_ci"]]
                ent["value_per_e1_image"] = float(sn["value"] * share)
                # controls
                eq = split_numbers(w, mix, np.repeat((w[:, None] * Cm).sum(0)[None], 2, 0))
                ent["C-c1"] = {"max_abs": float(max(abs(eq["regret"]), abs(eq["value"]), abs(eq["headroom"]))),
                               "pass": bool(max(abs(eq["regret"]), abs(eq["value"]), abs(eq["headroom"])) < 1e-9)}
                Cp = Cm.copy()
                Cp[0, 1:] += 0.2
                pp = split_numbers(w, mix, Cp)
                ent["C-c2"] = {"headroom_per_e1_image": float(pp["headroom"] * share), "bar": BAR_HEAD,
                               "fires": bool(pp["headroom"] * share >= BAR_HEAD),
                               "headroom_per_token_m": float(pp["headroom"])}
                cc[MODS[m]] = ent
        if cc:
            Cc[body] = cc
    doc["b"], doc["c"] = B, Cc

    # -------- (b) verdicts
    vb = {}
    for m in PRIMARY + (6,):
        nm = MODS[m]
        for gn in ("g12", "g23"):
            ivs = {b: B[b][nm][gn]["ci"] for b in ("R42", "R43")}
            vb[f"{nm}|{gn}"] = {"ci": ivs, "pass": bool(all(v[1] < 0 for v in ivs.values())),
                                "C-b1": bool(all(not excl0(B[b][nm][gn]["C-b1_within_ci"]) for b in ("R42", "R43"))),
                                "C-b2": bool(all(not excl0(B[b][nm][gn]["C-b2_ci"]) for b in ("R42", "R43"))),
                                "underpowered": bool(min(B[b][nm]["rows_10"] for b in ("R42", "R43")) < 20)}
        if m in PRIMARY:
            vb[f"{nm}|C-b3"] = bool(all(B[b][nm]["C-b3_planted_g12_ci"][1] < 0 for b in ("R42", "R43")))
    doc["verdict_b"] = vb
    doc["verdict"] = {
        "a_pass_primary": {MODS[m]: A[MODS[m]]["verdict_pool"]["pass"] for m in PRIMARY},
        "a_within_primary": {MODS[m]: A[MODS[m]]["verdict_within"]["pass"] for m in PRIMARY},
        "b_g12_pass_primary": {MODS[m]: vb[f"{MODS[m]}|g12"]["pass"] for m in PRIMARY},
        "c_headroom_pass": {MODS[m]: bool(all(Cc.get(b, {}).get(MODS[m], {}).get("headroom_per_e1_image", 0)
                                              >= BAR_HEAD for b in ("R42", "R43"))) for m in PRIMARY},
    }
    doc["seconds"] = round(time.time() - t0)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    (OUT / "read.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print(json.dumps(clean(doc["verdict"]), indent=1))
    print("done", doc["seconds"], "s")
    return 0


# ------------------------------------------------------------------ PASTIS (descriptive)

def cmd_pastis():
    import pandas as pd
    from eo.geobench import sources as GS
    TOK = Path("/data/enric/data/geobench2/pastis/tok")
    inputs = pd.read_parquet(TOK / "inputs.parquet")
    views = pd.read_parquet(TOK / "views.parquet").set_index("view")
    toks = np.load(TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    p7 = inputs[inputs.frame.str.startswith("p7")]
    key = {toks[int(r)].tobytes(): (int(v), int(t)) for r, v, t in zip(p7.row, p7.view, p7.t)}
    sys.path.insert(0, str(ROOT / "eo/experiments/routing"))
    from mor_p2_row243 import cut_rows, cloud_numbers
    res = {}
    rows_view = None
    cache = {}
    for run in ("A42", "A43", "R42"):
        for s in SAVES:
            rr = cut_rows(np.load(CAPS / run / f"checkpoint-{s}" / "fp32" / "tasks_pastis.npz"))
            per = []
            for i, r in enumerate(rr):
                s2b = [(k, p) for k, p in r["blocks"] if k == 1]
                vt = [key.get(np.asarray(r["ids"][p:p + NC], np.uint16).tobytes()) for _, p in s2b]
                assert all(x is not None for x in vt), i
                per.append([(v, t, float(r["depth"][p:p + NC].mean())) for (v, t), (_, p) in zip(vt, s2b)])
            if rows_view is None:
                rows_view = [[(v, t) for v, t, _ in p] for p in per]
            assert rows_view == [[(v, t) for v, t, _ in p] for p in per], (run, s)
            res[(run, s)] = np.array([[d for _, _, d in p] for p in per])
    share = np.zeros((len(rows_view), 7))
    for i, fr in enumerate(rows_view):
        v = views.loc[fr[0][0]]
        si = int(v.sample_idx)
        if si not in cache:
            cache[si] = GS.pastis_sample(si, ("s2",))["s2"]
        s2 = cache[si][:, :, int(v.y0):int(v.y0) + int(v["size"]), int(v.x0):int(v.x0) + int(v["size"])]
        cs = cloud_numbers(s2)["cloud_share"]
        share[i] = [cs[t] for _, t in fr]
    lab = np.where(share >= 0.5, 1, np.where(share == 0, 0, -1))
    n = len(rows_view)
    Wr = boot_w(n)
    out = {"n_rows": n, "frames_cloudy": int((lab == 1).sum()), "frames_clear": int((lab == 0).sum()),
           "rows_with_cloudy": int((lab == 1).any(1).sum())}
    for run in ("A42", "A43", "R42"):
        st = [stats_depth(res[(run, s)], lab, np.arange(n), n, Wr) for s in SAVES]
        out[run] = {"pool": float(np.mean([x["pool"] for x in st])), "pool_ci": ci(np.mean([x["pool_b"] for x in st], 0)),
                    "per_save": [float(x["pool"]) for x in st],
                    "mean_cloudy": float(np.mean([x["mean_cloudy"] for x in st])),
                    "mean_clear": float(np.mean([x["mean_clear"] for x in st]))}
    for k in ("42",):
        d = np.mean([stats_depth(res[("A" + k, s)], lab, np.arange(n), n, Wr)["pool_b"] -
                     stats_depth(res[("R" + k, s)], lab, np.arange(n), n, Wr)["pool_b"] for s in SAVES], 0)
        out["A42-R42_ci"] = ci(d)
    (OUT / "pastis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "read"
    sys.exit({"labels": cmd_labels, "read": cmd_read, "pastis": cmd_pastis, "selftest": cmd_selftest}[cmd]() or 0)
