"""Paper C, MoR, meeting point 2 reopened (Enric, 18 Dec), step 3: what the learned router does with clouds and other
image features, and why. The rule is in the mor-clouds notes
(/data/enric/reports/paper_c/mor_router_inputs/notes/mor-clouds.md §4.2), written 2026-12-18 12:31 CET before any
number of this script.

  tmap     (`a2seg`) the temporal S2L2A capture's blocks -> val rows (token match), checked equal over runs and saves.
  tpix     (`mor`)   per mapped val row: SEnSeI class counts per cell; per consecutive pair in a sequence, the cell's
                     novelty = mean over bands and pixels of |x_t - x_{t-1}| / the band's standardisation SD.
  read     (`a2seg`) T1 (difficulty), T2 (feature screen), T3 (code table), T4 (novelty), T5 (gains), each with its
                     controls. -> step3.json

Outputs: /data/enric/reports/paper_c/mor_point2/step3/.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eo/experiments/routing"))
import mor_p2_clouds as P2  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/mor_point2/step3")
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")
VAL = Path("/data/enric/data/TerraMesh/val")
CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
MA3 = Path("/data/enric/reports/paper_c/mor_meeting/ma3/pixels.npz")
RUNS_A, R = ("A42", "A43"), "R42"
SAVES = P2.SAVES
NC = 196
MODS = P2.MODS
N_BOOT = 10_000


def cut(z, mod=1):
    """Rows of a tasks capture -> list of (depth row, ids row, [start of each `mod` block])."""
    out, off = [], 0
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        d, m, ids = (z[k][off:off + n].reshape(B, L) for k in ("depth", "modality_ids", "input_ids"))
        for r in range(B):
            st, p = [], 0
            for k, g in groupby(m[r].tolist()):
                ln = len(list(g))
                if k == mod:
                    assert ln == NC
                    st.append(p)
                p += ln
            out.append((d[r], ids[r], st))
        off += n
    return out


# ------------------------------------------------------------------ tmap / tpix

def cmd_tmap():
    from eo.terramesh_tok import contract as C
    OUT.mkdir(parents=True, exist_ok=True)
    tok = np.asarray(np.load(CLEAN / C.tok_dir_name("S2L2A") / "tokens.npy", mmap_mode="r"))
    key = {}
    for i in range(len(tok)):
        key.setdefault(tok[i].tobytes(), []).append(i)
    ref = None
    for run in RUNS_A:                                     # no R42 capture of this set (amendment A1)
        for s in SAVES:
            rows = cut(np.load(CAPS / run / f"checkpoint-{s}" / "fp32" / "tasks_temporal_S2L2A.npz"))
            m = [[key[ids[p:p + NC].astype(np.uint16).tobytes()] for p in st] for _, ids, st in rows]
            assert all(len(h) == 1 for r in m for h in r)
            m = np.array([[h[0] for h in r] for r in m])
            assert ref is None or np.array_equal(m, ref), (run, s)
            ref = m
    np.save(OUT / "tmap.npy", ref)
    print("tmap", ref.shape, "unique rows", len(np.unique(ref)))


def _cells(a):
    return P2._cells(a)


def _tjob(args):
    from eo.terramesh_tok import clean as CL, contract as C, io as tio, preprocess as PP
    shard, rows_stems, off = args
    std = np.array(C.V1_TOK_STD["S2L2A"], np.float64)[:, None, None]
    want = {s for _, s in rows_stems}
    raw = {}
    with tarfile.open(VAL / "S2L2A" / shard) as tf:
        for m in tf:
            if m.name.endswith(".zarr.zip") and m.name[:-9] in want:
                raw[m.name[:-9]] = tf.extractfile(m).read()
    out = {}
    for r, s in rows_stems:
        b = tio._decode_zarr_zip(raw[s])
        cm = tio._decode_zarr_zip(raw[s], "cloud_mask")[0]
        x = PP.center_crop(CL.correct_s2(b, bool(off[r]))[0]).astype(np.float32) / std.astype(np.float32)
        c = _cells(PP.center_crop(cm).astype(np.int64))
        out[r] = (np.stack([(c == k).sum(-1) for k in range(7)], -1).astype(np.uint16), x.astype(np.float16))
    return shard, out


def cmd_tpix():
    import pandas as pd
    from eo.terramesh_tok import clean as CL
    tm = np.load(OUT / "tmap.npy")                       # (seq, 4) val rows
    idx = pd.read_parquet(VAL / "tok_index.parquet").set_index("row")
    lab = CL.load_labels(CLEAN).set_index("row")
    rows = np.unique(tm)
    off = {int(r): bool(lab.loc[r, "offset"]) for r in rows}
    sub = pd.DataFrame({"row": rows, "stem": idx.loc[rows, "stem"].values, "shard": idx.loc[rows, "source_shard"].values})
    t0 = time.time()
    counts, pix = {}, {}
    with Pool(3) as pool:
        for sh, res in pool.imap_unordered(_tjob, [(sh, list(zip(g.row, g.stem)), off) for sh, g in sub.groupby("shard")]):
            for r, (c, x) in res.items():
                counts[r], pix[r] = c, x
            print("shard", sh, round(time.time() - t0), "s", flush=True)
    nov = np.zeros((tm.shape[0], tm.shape[1], NC), np.float32)      # date 0 left at 0 (undefined)
    for q in range(tm.shape[0]):
        for t in range(1, tm.shape[1]):
            d = np.abs(pix[int(tm[q, t])].astype(np.float32) - pix[int(tm[q, t - 1])].astype(np.float32))  # (12,224,224)
            nov[q, t] = _cells(d).mean(-1).mean(0)
    cnt = np.stack([counts[int(r)] for r in tm.ravel()]).reshape(tm.shape[0], tm.shape[1], NC, 7)
    np.savez_compressed(OUT / "tpix.npz", tmap=tm, counts=cnt, novelty=nov)
    print("tpix written", round(time.time() - t0), "s")


# ------------------------------------------------------------------ helpers

def block_rho(D, X, M=None):
    """Spearman per block between D and X over the mask M (blocks, K) -> (rho (blocks,), valid (blocks,))."""
    from scipy.stats import rankdata
    nb = D.shape[0]
    rho = np.zeros(nb)
    ok = np.zeros(nb, bool)
    if M is None:
        rd, rx = rankdata(D, axis=1), rankdata(X, axis=1)
        rd -= rd.mean(1, keepdims=True)
        rx -= rx.mean(1, keepdims=True)
        den = np.sqrt((rd ** 2).sum(1) * (rx ** 2).sum(1))
        ok = den > 0
        rho[ok] = (rd * rx).sum(1)[ok] / den[ok]
        return rho, ok
    for b in range(nb):
        mk = M[b]
        if mk.sum() < 10:
            continue
        d, x = rankdata(D[b, mk]), rankdata(X[b, mk])
        d -= d.mean()
        x -= x.mean()
        den = np.sqrt((d ** 2).sum() * (x ** 2).sum())
        if den > 0:
            rho[b], ok[b] = (d * x).sum() / den, True
    return rho, ok


def rho_stat(rho, ok, unit, G, W):
    S = P2.gsum(np.stack([np.where(ok, rho, 0.0), ok.astype(float)], 1), unit, G)
    pt = S[:, 0].sum() / max(S[:, 1].sum(), 1)
    B = W @ S
    with np.errstate(invalid="ignore", divide="ignore"):
        return pt, B[:, 0] / B[:, 1]


def pair_verdict(stats, key="pt", bkey="b"):
    """stats[run] = (pt, draws). Pass iff A_k - R excludes 0 for both seeds with the same sign."""
    out = {}
    for a in RUNS_A:
        d = stats[a][1] - stats[R][1]
        out[f"{a}-R"] = dict(point=float(stats[a][0] - stats[R][0]), ci=P2.ci(d))
    sg = [np.sign(out[f"{a}-R"]["point"]) for a in RUNS_A]
    out["pass"] = bool(all(P2.excl0(out[f"{a}-R"]["ci"]) for a in RUNS_A) and sg[0] == sg[1] != 0)
    out["sign"] = int(sg[0]) if out["pass"] else 0
    out["each"] = {k: dict(point=float(v[0]), ci=P2.ci(v[1])) for k, v in stats.items()}
    return out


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


# ------------------------------------------------------------------ read

def cmd_read():
    from eo.routing import stats as RS
    t0 = time.time()
    doc = {"rule": "mor-clouds notes §4.2, 2026-12-18 12:31 CET", "ran": time.strftime("%F %T")}
    L0 = np.load(P2.OUT / "labels.npz")
    rows, counts = L0["rows"], L0["counts"]
    cl, _ = P2.cell_labels(counts)
    g = RS.eval_groups(rows)
    G = int(g.max()) + 1
    W = P2.boot_w(G)
    n = len(rows)
    _, zr = P2.load_depths(R, 3300)
    mods = zr["input_mod"]
    lab = zr["label"].astype(np.int64)
    ce_r42 = np.load(P2.READ1 / "e1_R42/checkpoint-3300/tokens_router.npz")["ce"].astype(np.float64)
    ce_r43 = np.load(P2.READ1 / "e1_R43/checkpoint-3300/tokens_router.npz")["ce"].astype(np.float64)
    starts = [P2.block_starts(mods[r]) for r in range(n)]
    for run in RUNS_A + (R,):
        for s in SAVES:
            assert np.array_equal(P2.load_depths(run, s)[1]["input_mod"], mods)

    def gather(arr, m, j0, j1):
        """(rows, j1 - j0) values of `arr` at the input positions of cells j0..j1-1 of modality m."""
        out = np.empty((n, j1 - j0), arr.dtype)
        for r in range(n):
            s0 = starts[r][m]
            out[r] = arr[r, s0 + j0:s0 + j1]
        return out

    # ---------------- T1 difficulty
    T1 = {}
    rng = np.random.default_rng(5)
    for m in MODS:
        has = np.array([m in st for st in starts])
        if has.sum() < 100:
            continue
        idx = np.flatnonzero(has)
        unit = g[idx]
        Gm = G

        def sub(arr, j0, j1):
            out = np.empty((len(idx), j1 - j0), arr.dtype)
            for i, r in enumerate(idx):
                s0 = starts[r][m]
                out[i] = arr[r, s0 + j0:s0 + j1]
            return out
        own = sub(np.concatenate([np.zeros((n, 1)), ce_r42[:, :-1]], 1), 1, 195)   # CE at p-1, cells 1..194
        nxt = sub(ce_r42, 1, 195)
        own43 = sub(np.concatenate([np.zeros((n, 1)), ce_r43[:, :-1]], 1), 1, 195)
        nxt43 = sub(ce_r43, 1, 195)
        e = {}
        for dname, X in (("own", own), ("next", nxt), ("own_R43ce", own43), ("next_R43ce", nxt43)):
            st = {}
            for run in RUNS_A + (R,):
                pts, bs = [], []
                for s in SAVES:
                    D = sub(P2.load_depths(run, s)[1]["depth"].astype(np.float64), 1, 195)
                    rho, ok = block_rho(D, X)
                    pt, b = rho_stat(rho, ok, unit, Gm, W)
                    pts.append(pt)
                    bs.append(b)
                st[run] = (np.mean(pts), np.mean(bs, 0))
            e[dname] = pair_verdict(st)
            if dname in ("own", "next"):
                # control: difficulty shuffled within block
                Xs = np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)
                cst = {}
                for run in RUNS_A + (R,):
                    D = sub(P2.load_depths(run, 3300)[1]["depth"].astype(np.float64), 1, 195)
                    rho, ok = block_rho(D, Xs)
                    cst[run] = rho_stat(rho, ok, unit, Gm, W)
                e[dname]["C-shuffle"] = {k: P2.ci(v[1]) for k, v in cst.items()}
                e[dname]["C-shuffle_pass"] = bool(not any(P2.excl0(P2.ci(v[1])) for v in cst.values()))
                # planted on R
                D = sub(P2.load_depths(R, 3300)[1]["depth"].astype(np.float64), 1, 195)
                top = X >= np.quantile(X, 0.9, axis=1, keepdims=True)
                Dp = np.where(top & (rng.random(D.shape) < 0.3), 3.0, D)
                rho, ok = block_rho(Dp, X)
                pp = rho_stat(rho, ok, unit, Gm, W)
                rr = rho_stat(*block_rho(D, X), unit, Gm, W)
                e[dname]["C-planted"] = {"ci": P2.ci(pp[1] - rr[1]), "fires": bool(P2.ci(pp[1] - rr[1])[0] > 0)}
                # deciles (descriptive), 3300
                dec = np.floor(10 * (np.argsort(np.argsort(X, 1), 1)) / X.shape[1]).astype(int)
                e[dname]["deciles_3300"] = {run: [float(sub(P2.load_depths(run, 3300)[1]["depth"].astype(float), 1, 195)
                                                        [dec == k].mean()) for k in range(10)] for run in RUNS_A + (R,)}
                e[dname]["difficulty_decile_means"] = [float(X[dec == k].mean()) for k in range(10)]
        T1[MODS[m]] = e
        print("T1", MODS[m], round(time.time() - t0), "s", flush=True)
    doc["T1"] = T1

    # ---------------- T2 feature screen (input cells 0..194)
    px = np.load(MA3)
    assert np.array_equal(px["rows"], rows)
    lulc, het = px["lulc_major"].astype(int), px["hetero"].astype(np.float64)
    q10, q90 = np.quantile(het, [0.1, 0.9])
    cellfeat = {"thick": counts[..., 4] >= 128, "thin": counts[..., 3] >= 128, "shadow": counts[..., 5] >= 128,
                "snow": counts[..., 2] >= 128, "water": counts[..., 1] >= 128,
                "hetero_top": het >= q90, "hetero_bottom": het <= q10}
    names = ["nodata", "water", "trees", "flooded", "crops", "built", "bare", "snow", "clouds", "rangeland"]
    for k in range(10):
        cellfeat[f"lulc_{names[k]}"] = lulc == k

    def feat_plab(m, F, rowmap=None):
        """position labels (n, L): 1 feature, 0 not, -1 outside input cells 0..194 of modality m."""
        pl = np.full(mods.shape, -1, np.int8)
        src = F if rowmap is None else F[rowmap]
        for r in range(n):
            if m in starts[r]:
                s0 = starts[r][m]
                pl[r, s0:s0 + NC - 1] = src[r, :NC - 1].astype(np.int8)
        return pl

    def code_feats(m):
        ids = np.full((n, NC), -1, np.int64)
        for r in range(n):
            if m in starts[r]:
                s0 = starts[r][m]
                ids[r] = lab[r, s0 - 1:s0 + NC - 1]          # the input token at cells 0..195
        ok = ids >= 0
        vals, cnt = np.unique(ids[ok], return_counts=True)
        freq = dict(zip(vals.tolist(), cnt.tolist()))
        f = np.zeros((n, NC))
        f[ok] = [freq[v] for v in ids[ok].tolist()]
        thr = np.quantile(f[ok], 0.1)
        rare = ok & (f <= thr)
        uni = np.zeros((n, NC), bool)
        for r in range(n):
            if ok[r].all():
                _, c = np.unique(ids[r], return_counts=True)
                uni[r] = c.max() >= NC // 2
        return ids, rare, uni

    rng2 = np.random.default_rng(2)
    der = rng2.permutation(n)
    while (der == np.arange(n)).any():
        der = rng2.permutation(n)
    depths = {(run, s): P2.load_depths(run, s)[1]["depth"] for run in RUNS_A + (R,) for s in SAVES}

    def screen(rowmap):
        res = {}
        for m in MODS:
            ids, rare, uni = code_feats(m)
            feats = dict(cellfeat)
            feats["code_rare"] = rare
            feats["block_uniform"] = uni
            for fn, F in feats.items():
                pl = feat_plab(m, F, rowmap)
                if (pl == 1).sum() < 200:
                    continue
                stp, stw = {}, {}
                for run in RUNS_A + (R,):
                    xs = [P2.stats_depth(depths[(run, s)], pl, g, G, W) for s in SAVES]
                    stp[run] = (np.mean([x["pool"] for x in xs]), np.mean([x["pool_b"] for x in xs], 0))
                    stw[run] = (np.mean([x["within"] for x in xs]), np.mean([x["within_b"] for x in xs], 0))
                    mixed = xs[-1]["mixed_rows"]
                vp, vw = pair_verdict(stp), pair_verdict(stw)
                use = vp if fn == "block_uniform" or mixed < 20 else vw
                res[f"{fn}|{MODS[m]}"] = {"n_feature": int((pl == 1).sum()), "mixed_rows": int(mixed),
                                          "stat": "pool" if use is vp else "within", "pool": vp, "within": vw,
                                          "pass": use["pass"], "sign": use["sign"],
                                          "both_sig": bool(all(P2.excl0(use[f"{a}-R"]["ci"]) for a in RUNS_A)),
                                          "same_sign": bool(np.sign(use["A42-R"]["point"]) == np.sign(use["A43-R"]["point"]))}
        return res
    T2 = screen(None)
    print("T2 real", round(time.time() - t0), "s", flush=True)
    T2c = screen(der)
    print("T2 control", round(time.time() - t0), "s", flush=True)
    from scipy.stats import binomtest
    both = [v for v in T2.values() if v["both_sig"]]
    k_same = sum(v["same_sign"] for v in both)
    doc["T2"] = {"cells": T2, "n_reproducible": sum(v["pass"] for v in T2.values()),
                 "n_both_sig": len(both), "n_same_sign": k_same,
                 "binom_p": float(binomtest(k_same, len(both), 0.5, alternative="greater").pvalue) if both else None,
                 "control_n_reproducible": sum(v["pass"] for v in T2c.values()),
                 "control_cells": {k: v["pass"] for k, v in T2c.items()}}
    doc["T2"]["logic_beyond_chance"] = bool(len(both) >= 10 and doc["T2"]["binom_p"] < 0.05)
    doc["T2"]["screen_not_noise"] = bool(doc["T2"]["control_n_reproducible"] <= doc["T2"]["n_reproducible"] / 3)

    # ---------------- T3 code table (E1)
    T3 = {}
    for m in P2.PRIMARY:
        ids, _, _ = code_feats(m)
        plabs = P2.position_labels(mods, cl, mods.shape[1])[m]
        pos_ids = np.full(mods.shape, -1, np.int64)
        for r in range(n):
            s0 = starts[r][m]
            pos_ids[r, s0:s0 + NC] = ids[r]
        e = {}
        for run in RUNS_A:
            per = []
            for s in SAVES:
                d = depths[(run, s)].astype(np.float64)
                sel = pos_ids >= 0
                non = sel & (plabs != 1)
                cld = plabs == 1
                clr = plabs == 0

                def share(idv):
                    V = int(idv[sel].max()) + 1
                    sm = np.bincount(idv[non], d[non], minlength=V)
                    nn = np.bincount(idv[non], minlength=V)
                    cov = nn[idv[cld]] >= 5
                    pred = sm[idv[cld][cov]] / nn[idv[cld][cov]]
                    obs = d[cld][cov]
                    base = d[clr].mean()
                    return dict(coverage=float(cov.mean()), obs=float(obs.mean()), pred=float(pred.mean()),
                                clear=float(base), share=float((pred.mean() - base) / (obs.mean() - base))
                                if abs(obs.mean() - base) >= 0.05 else None)
                x = share(pos_ids)
                perm = pos_ids.copy()
                perm[sel] = np.random.default_rng(7 + s).permutation(pos_ids[sel])
                x["control_permuted"] = share(perm)["share"] if abs(x["obs"] - x["clear"]) >= 0.05 else None
                per.append(x)
            e[run] = {"per_save": per,
                      "obs_minus_clear_tmean": float(np.mean([p["obs"] - p["clear"] for p in per])),
                      "pred_minus_clear_tmean": float(np.mean([p["pred"] - p["clear"] for p in per]))}
            ob, pr = e[run]["obs_minus_clear_tmean"], e[run]["pred_minus_clear_tmean"]
            e[run]["share_tmean"] = float(pr / ob) if abs(ob) >= 0.05 else None
        sh = [e[a]["share_tmean"] for a in RUNS_A]
        e["code_table"] = bool(all(v is not None and v >= 0.8 for v in sh))
        T3[MODS[m]] = e
    doc["T3_E1"] = T3
    print("T3", round(time.time() - t0), "s", flush=True)

    # ---------------- T4 temporal novelty
    tp = np.load(OUT / "tpix.npz")
    tm, tcnt, nov = tp["tmap"], tp["counts"], tp["novelty"]
    Q, T = tm.shape
    tcl, _ = P2.cell_labels(tcnt.reshape(Q * T, NC, 7))
    tcl = tcl.reshape(Q, T, NC)
    tdep = {}
    for run in RUNS_A:
        for s in SAVES:
            rr = cut(np.load(CAPS / run / f"checkpoint-{s}" / "fp32" / "tasks_temporal_S2L2A.npz"))
            tdep[(run, s)] = np.stack([np.stack([d[p:p + NC] for p in st]) for d, _, st in rr]).astype(np.float64)
    # amendment A1: R simulated, i.i.d. at R42's E1 shares at 3300, one draw (seed 4) for every save
    dr = depths[(R, 3300)][mods > 0]
    shares = np.array([(dr == d).mean() for d in (1, 2, 3)])
    simr = np.random.default_rng(4).choice([1.0, 2.0, 3.0], size=tdep[(RUNS_A[0], 3300)].shape, p=shares / shares.sum())
    for s in SAVES:
        tdep[(R, s)] = simr
    doc["T4_R_shares"] = shares.tolist()
    unitq = np.arange(Q)
    Wq = P2.boot_w(Q)
    T4 = {}
    later = (slice(None), slice(1, None))
    Xn = nov[:, 1:].reshape(-1, NC)
    clear_both = ((tcl[:, 1:] == 0) & (tcl[:, :-1] == 0)).reshape(-1, NC)
    ub = np.repeat(unitq, T - 1)
    for name, M in (("all", None), ("clear_both", clear_both)):
        st = {}
        for run in RUNS_A + (R,):
            pts, bs = [], []
            for s in SAVES:
                D = tdep[(run, s)][:, 1:].reshape(-1, NC)
                rho, ok = block_rho(D, Xn, M)
                pt, b = rho_stat(rho, ok, ub, Q, Wq)
                pts.append(pt)
                bs.append(b)
            st[run] = (np.mean(pts), np.mean(bs, 0))
        T4[f"novelty_{name}"] = pair_verdict(st)
        T4[f"novelty_{name}"]["blocks"] = int(block_rho(tdep[(R, 3300)][:, 1:].reshape(-1, NC), Xn, M)[1].sum())
    rng4 = np.random.default_rng(9)
    Xs = np.take_along_axis(Xn, np.argsort(rng4.random(Xn.shape), 1), 1)
    cst = {run: rho_stat(*block_rho(tdep[(run, 3300)][:, 1:].reshape(-1, NC), Xs), ub, Q, Wq) for run in RUNS_A + (R,)}
    T4["C-shuffle"] = {k: P2.ci(v[1]) for k, v in cst.items()}
    T4["C-shuffle_pass"] = bool(not any(P2.excl0(P2.ci(v[1])) for v in cst.values()))
    Dr = tdep[(R, 3300)][:, 1:].reshape(-1, NC)
    top = Xn >= np.quantile(Xn, 0.9, axis=1, keepdims=True)
    Dp = np.where(top & (rng4.random(Dr.shape) < 0.3), 3.0, Dr)
    pp, rr_ = rho_stat(*block_rho(Dp, Xn), ub, Q, Wq), rho_stat(*block_rho(Dr, Xn), ub, Q, Wq)
    T4["C-planted"] = {"ci": P2.ci(pp[1] - rr_[1]), "fires": bool(P2.ci(pp[1] - rr_[1])[0] > 0)}
    # novelty deciles (descriptive)
    dec = np.floor(10 * np.argsort(np.argsort(Xn.ravel())) / Xn.size).astype(int).reshape(Xn.shape)
    T4["novelty_deciles"] = {run: [float(tdep[(run, 3300)][:, 1:].reshape(-1, NC)[dec == k].mean()) for k in range(10)]
                             for run in RUNS_A + (R,)}
    T4["novelty_decile_values"] = [float(Xn[dec == k].mean()) for k in range(10)]
    # cloudy vs clear on this set (pair rule of §2.2 along the block)
    pair = np.where(tcl[..., :-1] == tcl[..., 1:], tcl[..., :-1], -1)        # (Q, T, 195)
    plq = np.full((Q * T, NC), -1, np.int8)
    plq[:, :NC - 1] = pair.reshape(Q * T, NC - 1)
    uq = np.repeat(unitq, T)
    stp, stw = {}, {}
    for run in RUNS_A + (R,):
        xs = [P2.stats_depth(tdep[(run, s)].reshape(Q * T, NC), plq, uq, Q, Wq) for s in SAVES]
        stp[run] = (np.mean([x["pool"] for x in xs]), np.mean([x["pool_b"] for x in xs], 0))
        stw[run] = (np.mean([x["within"] for x in xs]), np.mean([x["within_b"] for x in xs], 0))
        if run == R:
            T4["cloud_counts"] = {k: xs[-1][k] for k in ("n_cloudy", "n_clear", "mixed_rows")}
    T4["cloud_pool"], T4["cloud_within"] = pair_verdict(stp), pair_verdict(stw)
    # whole-date cloud, location-level: dates with >= 50% cloudy cells against the same location's clear dates
    frac = (tcl == 1).mean(-1)
    clr = (tcl == 0).mean(-1)
    cd, cr = frac >= 0.5, clr >= 0.9
    loc = (cd.any(1) & cr.any(1))
    st = {}
    for run in RUNS_A + (R,):
        vals = []
        for s in SAVES:
            md = tdep[(run, s)].mean(-1)                                       # (Q, T)
            dlt = np.array([md[q, cd[q]].mean() - md[q, cr[q]].mean() for q in np.flatnonzero(loc)])
            vals.append(dlt)
        v = np.mean(vals, 0)
        bw = P2.boot_w(len(v))
        st[run] = (float(v.mean()), (bw @ v) / len(v))
    T4["cloudy_date_vs_clear_date_same_location"] = pair_verdict(st)
    T4["cloudy_date_vs_clear_date_same_location"]["n_locations"] = int(loc.sum())
    # first date against the later ones, and cloudy dates by the previous date's state
    T4["first_vs_later"] = {run: float(np.mean([tdep[(run, s)][:, 0].mean() - tdep[(run, s)][:, 1:].mean()
                                                for s in SAVES])) for run in RUNS_A + (R,)}
    prev_state = {}
    for run in RUNS_A + (R,):
        md = np.mean([tdep[(run, s)].mean(-1) for s in SAVES], 0)
        a = [md[q, t] for q in range(Q) for t in range(1, T) if cd[q, t] and cr[q, t - 1]]
        b = [md[q, t] for q in range(Q) for t in range(1, T) if cd[q, t] and cd[q, t - 1]]
        prev_state[run] = {"cloudy_after_clear": [float(np.mean(a)) if a else None, len(a)],
                           "cloudy_after_cloudy": [float(np.mean(b)) if b else None, len(b)]}
    T4["cloudy_by_previous"] = prev_state
    doc["T4_temporal"] = T4
    print("T4", round(time.time() - t0), "s", flush=True)

    # ---------------- T5 gains on R bodies for reproducible T2 cells (descriptive)
    T5 = {}
    for body in ("R42", "R43"):
        cap = json.load(open(P2.RI / f"{body}_e1/capture.json"))
        sel = np.asarray(cap["rows_sel_dataset_index"])
        meta = np.load(P2.RI / f"{body}_e1/meta_arrays.npz")
        ce = np.load(P2.RI / f"{body}_e1/ce.npz")
        mm = meta["mods"].astype(np.int64)
        CE = {d: np.mean([ce[f"d{d}_s{k}"].astype(np.float64) for k in (0, 1)], 0) for d in (1, 2, 3)}
        Wr = P2.boot_w(len(sel))
        for key, v in T2.items():
            if not v["pass"]:
                continue
            fn, mname = key.split("|")
            m = [k for k, x in MODS.items() if x == mname][0]
            if fn in ("code_rare", "block_uniform"):
                ids, rare, uni = code_feats(m)
                F = {"code_rare": rare, "block_uniform": uni}[fn]
            else:
                F = cellfeat[fn]
            pl = np.full(mm.shape, -1, np.int8)
            for i, r in enumerate(sel):
                st_ = P2.block_starts(mm[i])
                if m in st_:
                    pl[i, st_[m]:st_[m] + NC - 1] = F[r, :NC - 1].astype(np.int8)
            if (pl == 1).sum() < 20:
                continue
            e = {}
            for gn, (a_, b_) in {"g12": (1, 2), "g23": (2, 3)}.items():
                sx = P2.stats_depth(CE[a_] - CE[b_], pl, np.arange(len(sel)), len(sel), Wr)
                e[gn] = {"delta": float(sx["pool"]), "ci": P2.ci(sx["pool_b"]), "within": float(sx["within"]),
                         "within_ci": P2.ci(sx["within_b"])}
            e["n_feature"] = int((pl == 1).sum())
            T5.setdefault(key, {})[body] = e
    doc["T5"] = T5
    doc["seconds"] = round(time.time() - t0)
    (OUT / "step3.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("done", doc["seconds"], "s")
    return 0


# ------------------------------------------------------------------ extra: corrected T3 and T6 (amendment A2)

RUNDIR = {"A42": Path("/data/enric/runs/pretrain/phase3/mxa_m1_s42_20261208_0325/checkpoint-3300"),
          "A43": Path("/data/enric/runs/pretrain/phase3/mxa_m2_s43_20261208_1608/checkpoint-3300")}


def cmd_extra():
    import torch
    from scipy.stats import spearmanr
    L0 = np.load(P2.OUT / "labels.npz")
    rows, counts = L0["rows"], L0["counts"]
    cl, _ = P2.cell_labels(counts)
    n = len(rows)
    _, zr = P2.load_depths(R, 3300)
    mods, lab = zr["input_mod"], zr["label"].astype(np.int64)
    starts = [P2.block_starts(mods[r]) for r in range(n)]
    depths = {(run, s): P2.load_depths(run, s)[1]["depth"].astype(np.float64) for run in RUNS_A for s in SAVES}
    out = {"amendment": "A2, 2026-12-18 12:38 CET"}

    def pos_ids_of(m):
        pid = np.full(mods.shape, -1, np.int64)
        for r in range(n):
            if m in starts[r]:
                s0 = starts[r][m]
                pid[r, s0:s0 + NC] = lab[r, s0 - 1:s0 + NC - 1]
        return pid
    # corrected T3
    T3 = {}
    for m in P2.PRIMARY:
        pid = pos_ids_of(m)
        pl = P2.position_labels(mods, cl, mods.shape[1])[m]
        sel = pid >= 0
        non, cld, clr = sel & (pl != 1), pl == 1, pl == 0
        e = {}
        for run in RUNS_A:
            num, den, numc = [], [], []
            for s in SAVES:
                d = depths[(run, s)]

                def pred(idv):
                    V = int(idv[sel].max()) + 1
                    sm, nn = np.bincount(idv[non], d[non], minlength=V), np.bincount(idv[non], minlength=V)
                    mu = np.where(nn >= 5, sm / np.maximum(nn, 1), np.nan)
                    return np.nanmean(mu[idv[cld]]) - np.nanmean(mu[idv[clr]])
                num.append(pred(pid))
                den.append(d[cld].mean() - d[clr].mean())
                perm = pid.copy()
                perm[sel] = np.random.default_rng(17 + s).permutation(pid[sel])
                numc.append(pred(perm))
            ob, pr, pc = np.mean(den), np.mean(num), np.mean(numc)
            e[run] = {"obs": float(ob), "pred": float(pr), "share": float(pr / ob) if abs(ob) >= 0.05 else None,
                      "control_share": float(pc / ob) if abs(ob) >= 0.05 else None}
        e["code_table"] = bool(all(e[a]["share"] is not None and e[a]["share"] >= 0.8 for a in RUNS_A))
        e["controls_pass"] = bool(all(e[a]["control_share"] is None or abs(e[a]["control_share"]) <= 0.2 for a in RUNS_A))
        T3[MODS[m]] = e
    out["T3_corrected"] = T3
    # T6
    emb = {a: torch.load(RUNDIR[a] / "pytorch_model.bin", map_location="cpu", weights_only=True)
           ["model.embed_tokens.weight"].float().norm(dim=1).numpy() for a in RUNS_A}
    T6 = {}
    for m in (1, 5, 6):
        pid = pos_ids_of(m)
        sel = pid >= 0
        V = int(pid[sel].max()) + 1
        nn = np.bincount(pid[sel], minlength=V)
        codes = np.flatnonzero(nn >= 20)
        e = {"n_codes": int(len(codes))}
        for a in RUNS_A:
            dm = np.mean([np.bincount(pid[sel], depths[(a, s)][sel], minlength=V)[codes] / nn[codes] for s in SAVES], 0)
            rn = spearmanr(dm, emb[a][codes]).statistic
            rf = spearmanr(dm, np.log(nn[codes])).statistic
            rc = spearmanr(np.random.default_rng(3).permutation(dm), emb[a][codes]).statistic
            e[a] = {"rho_norm": float(rn), "rho_logfreq": float(rf), "control_rho": float(rc),
                    "rho_norm_logfreq": float(spearmanr(emb[a][codes], np.log(nn[codes])).statistic)}
        e["norm_mechanism"] = bool(all(abs(e[a]["rho_norm"]) >= 0.3 for a in RUNS_A) and
                                   np.sign(e["A42"]["rho_norm"]) == np.sign(e["A43"]["rho_norm"]))
        e["controls_pass"] = bool(all(abs(e[a]["control_rho"]) < 0.1 for a in RUNS_A))
        dma = {a: np.mean([np.bincount(pid[sel], depths[(a, s)][sel], minlength=V)[codes] / nn[codes] for s in SAVES], 0)
               for a in RUNS_A}
        e["rho_depth_A42_A43_per_code"] = float(spearmanr(dma["A42"], dma["A43"]).statistic)
        T6[MODS[m]] = e
    out["T6"] = T6
    (OUT / "extra.json").write_text(json.dumps(clean(out), indent=1) + "\n")
    print(json.dumps(clean(out), indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "read"
    sys.exit({"tmap": cmd_tmap, "tpix": cmd_tpix, "read": cmd_read, "extra": cmd_extra}[cmd]() or 0)
