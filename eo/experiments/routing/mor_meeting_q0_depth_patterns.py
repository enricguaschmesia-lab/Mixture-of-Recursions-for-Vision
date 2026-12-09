"""Meeting of 9 Dec 2026, takeaways 4 and 6: a first, DESCRIPTIVE look at MoR depth patterns (Q0).

Written 2026-12-09 19:08-19:11 CET, before any of its numbers. It decides nothing: it informs the step plan
`docs/plans/paper_c_mor_analyses.md`, which pre-registers the real tests.

Data: Read-1's E1 captures (`/data/enric/reports/mor_mix/read1/e1_{fp32,fp16}/e1_<RUN>/checkpoint-3300/tokens_router.npz`):
4,416 held-out val_clean nc rows, single-date, five image blocks per row (S2L2A, S1GRD or S1RTC, DEM, NDVI, LULC) in a
random order, each block BO + 196 tokens (14 x 14 raster) + EO. Per position: depth, gate (the router's top-1 weight),
CE, label id, input/label modality.

Limits, stated before the numbers (B0's rules): one checkpoint, the FINAL save (after the anneal, where ties are
rounding-decided), so every number is one draw; fp16 beside fp32 shows how much rounding moves it. The random
router (R42, R43) is the null for every statistic, and A42 against A43 is the reproducibility check.

Frames. Input frame: depth of the position whose INPUT is patch j (the router reads that token's state after layer 0).
Label frame: depth of the position whose LABEL is patch j (the position that predicts patch j).

Statistics (each with its control):
 (a) Cross-modality, same patch: pooled Pearson r between block-centred depths of two modalities at the same patch.
     Null: the second modality's 14 x 14 map torus-shifted by a random non-zero offset per row (keeps its spatial
     autocorrelation), 20 draws. Can-fail: a planted copy (half the patches of b replaced by a's) must read r > 0.3.
     Scene level beside it: correlation across rows of block-mean depths; null: rows of b shuffled.
 (b) Within modality: share of depth variance inside blocks; out-of-sample R^2 (fit on even rows, read on odd rows)
     of block-centred depth on patch position (196 cells), on token identity (label id), and Spearman with the token's
     own CE (label frame). Null: the same on R42/R43, and patch position with the cells permuted.
 (c) The same (a)-(b) on the gate (continuous), as a secondary read.
Outputs: /data/enric/reports/paper_c/mor_meeting/q0/{q0.json, figs/*.png}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/data/enric/reports/mor_mix/read1")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/q0")
RUNS = ["A42", "A43", "R42", "R43", "U2"]
PRECS = ["fp32", "fp16"]
SLOTS = ["S2L2A", "S1", "DEM", "NDVI", "LULC"]
MOD2SLOT = {1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4}  # 1 S2L2A, 2 S1GRD, 3 S1RTC, 4 DEM, 5 NDVI, 6 LULC
N_NULL = 20


def load(run: str, prec: str):
    z = np.load(ROOT / f"e1_{prec}" / f"e1_{run}" / "checkpoint-3300" / "tokens_router.npz")
    return {k: z[k] for k in z.files}


def blocks(z, frame: str):
    """Per row and slot, the 196 positions of the block in the given frame -> arrays [R, 5, 196]."""
    mods = z["input_mod"] if frame == "input" else z["label_mod"]
    R, L = mods.shape
    idx = np.full((R, 5, 196), -1, dtype=np.int64)
    for r in range(R):
        m = mods[r]
        for mod, slot in MOD2SLOT.items():
            pos = np.flatnonzero(m == mod)
            if pos.size == 0:
                continue
            assert pos.size == 196 and np.all(np.diff(pos) == 1), (r, mod, pos.size)
            idx[r, slot] = pos
    assert (idx >= 0).all(), "a row lacks a slot"
    take = lambda a: np.take_along_axis(a, idx.reshape(R, -1), axis=1).reshape(R, 5, 196)
    return {k: take(z[k]) for k in ("depth", "gate", "ce", "label") if k in z}  # random/table runs have no gate


def centred(x):
    x = x.astype(np.float64)
    return x - x.mean(axis=-1, keepdims=True)


def pooled_r(x, y):
    num = (x * y).sum()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float(num / den) if den > 0 else float("nan")


def torus_shift(maps, rng):
    """maps [R, 196] -> each row's 14x14 map rolled by a random non-zero (dy, dx)."""
    R = maps.shape[0]
    k = rng.integers(1, 196, size=R)  # a non-zero offset in 0..195, as (dy, dx) = divmod(k, 14)
    dy, dx = (k // 14)[:, None], (k % 14)[:, None]
    j = np.arange(196)[None, :]
    src = ((j // 14 + dy) % 14) * 14 + ((j % 14 + dx) % 14)
    return np.take_along_axis(maps, src, axis=1)


def cross_modality(v, rng):
    """v [R, 5, 196] (depth or gate) -> pair stats."""
    c = centred(v)
    res = {}
    for a in range(5):
        for b in range(a + 1, 5):
            r_obs = pooled_r(c[:, a], c[:, b])
            nulls = [pooled_r(c[:, a], torus_shift(c[:, b], rng)) for _ in range(N_NULL)]
            # can-fail: plant a's values on a random half of b's patches
            planted = c[:, b].copy()
            mask = rng.random(planted.shape) < 0.5
            planted[mask] = c[:, a][mask]
            r_plant = pooled_r(c[:, a], planted) if np.abs(c[:, a]).sum() > 0 else float("nan")
            bm_a, bm_b = v[:, a].mean(-1), v[:, b].mean(-1)
            sc = float(np.corrcoef(bm_a, bm_b)[0, 1]) if bm_a.std() > 0 and bm_b.std() > 0 else float("nan")
            sc_null = [float(np.corrcoef(bm_a, rng.permutation(bm_b))[0, 1]) if bm_a.std() > 0 and bm_b.std() > 0
                       else float("nan") for _ in range(N_NULL)]
            res[f"{SLOTS[a]}|{SLOTS[b]}"] = {
                "r_patch": r_obs, "null_mean": float(np.mean(nulls)), "null_sd": float(np.std(nulls)),
                "z": float((r_obs - np.mean(nulls)) / np.std(nulls)) if np.std(nulls) > 0 else float("nan"),
                "r_planted": r_plant, "r_scene": sc,
                "scene_null_sd": float(np.nanstd(sc_null)),
            }
    return res


def r2_oos(y, keys):
    """Out-of-sample R^2 of y [R, 196] predicted by per-key means fit on even rows, read on odd rows."""
    ytr, yte = y[0::2].ravel(), y[1::2].ravel()
    ktr, kte = keys[0::2].ravel(), keys[1::2].ravel()
    uniq, inv = np.unique(ktr, return_inverse=True)
    sums = np.bincount(inv, weights=ytr)
    cnt = np.bincount(inv)
    means = sums / np.maximum(cnt, 1)
    pos = np.searchsorted(uniq, kte)
    pos = np.clip(pos, 0, len(uniq) - 1)
    hit = uniq[pos] == kte
    pred = np.where(hit, means[pos], 0.0)
    ss_res = ((yte - pred) ** 2).sum()
    ss_tot = (yte ** 2).sum()  # y is block-centred, so its mean is 0
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def spearman(x, y):
    from scipy.stats import spearmanr
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def within_modality(b, rng, key="depth"):
    v = b[key]
    res = {}
    for s in range(5):
        x = v[:, s].astype(np.float64)
        tot = x.var()
        c = x - x.mean(-1, keepdims=True)
        within = (c ** 2).mean()
        posk = np.broadcast_to(np.arange(196), c.shape)
        perm = np.argsort(rng.random(c.shape), axis=1)
        ce_c = centred(b["ce"][:, s])
        sub = rng.choice(c.size, size=min(200_000, c.size), replace=False)
        res[SLOTS[s]] = {
            "mean": float(x.mean()),
            "shares": {str(d): float((x == d).mean()) for d in (1, 2, 3)} if key == "depth" else None,
            "var_total": float(tot), "within_block_share": float(within / tot) if tot > 0 else float("nan"),
            "blocks_with_variation": float((x.std(-1) > 0).mean()),
            "r2_position": r2_oos(c, posk), "r2_position_permuted": r2_oos(c, perm),
            "r2_token_id": r2_oos(c, b["label"][:, s].astype(np.int64)),
            "spearman_ce": spearman(c.ravel()[sub], ce_c.ravel()[sub]),
            "map_mean": x.mean(0).reshape(14, 14).round(4).tolist(),
            "map_centred": c.mean(0).reshape(14, 14).round(5).tolist(),
        }
    return res


def figs(allres):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figs"
    fd.mkdir(parents=True, exist_ok=True)
    show = [("A42", "fp32"), ("A43", "fp32"), ("A42", "fp16"), ("A43", "fp16"), ("R42", "fp32")]
    for frame in ("input", "label"):
        fig, ax = plt.subplots(len(show), 5, figsize=(13, 2.6 * len(show)))
        for i, (run, prec) in enumerate(show):
            w = allres[run][prec][frame]["within_depth"]
            for s, name in enumerate(SLOTS):
                m = np.array(w[name]["map_mean"])
                im = ax[i, s].imshow(m, vmin=1, vmax=3, cmap="viridis")
                ax[i, s].set_xticks([]); ax[i, s].set_yticks([])
                ax[i, s].set_title(f"{run} {prec} {name}\nmean {w[name]['mean']:.2f}", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.5, label="mean depth over 4,416 rows")
        fig.suptitle(f"Mean depth per patch (14x14), {frame} frame, checkpoint-3300", fontsize=10)
        fig.savefig(fd / f"depth_maps_{frame}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    # cross-modality r matrices
    fig, ax = plt.subplots(2, 4, figsize=(14, 6.5))
    for i, prec in enumerate(PRECS):
        for j, run in enumerate(["A42", "A43", "R42", "R43"]):
            cm = allres[run][prec]["input"]["cross_depth"]
            M = np.full((5, 5), np.nan)
            for a in range(5):
                M[a, a] = 1.0
                for b in range(a + 1, 5):
                    M[a, b] = M[b, a] = cm[f"{SLOTS[a]}|{SLOTS[b]}"]["r_patch"]
            im = ax[i, j].imshow(M, vmin=-0.3, vmax=0.3, cmap="RdBu_r")
            for a in range(5):
                for b in range(5):
                    if a != b and np.isfinite(M[a, b]):
                        ax[i, j].text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7)
            ax[i, j].set_xticks(range(5)); ax[i, j].set_xticklabels(SLOTS, fontsize=7, rotation=45)
            ax[i, j].set_yticks(range(5)); ax[i, j].set_yticklabels(SLOTS, fontsize=7)
            ax[i, j].set_title(f"{run} {prec}", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.6, label="r, block-centred depth at the same patch")
    fig.suptitle("Depth across modalities at the same patch (input frame); off-diagonal r", fontsize=10)
    fig.savefig(fd / "cross_modality_r.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    allres = {}
    for run in RUNS:
        allres[run] = {}
        for prec in PRECS:
            z = load(run, prec)
            allres[run][prec] = {}
            for frame in ("input", "label"):
                b = blocks(z, frame)
                allres[run][prec][frame] = {
                    "cross_depth": cross_modality(b["depth"], rng),
                    "within_depth": within_modality(b, rng, "depth"),
                }
                if "gate" in b:
                    allres[run][prec][frame]["cross_gate"] = cross_modality(b["gate"], rng)
                    allres[run][prec][frame]["within_gate"] = within_modality(b, rng, "gate")
            print(run, prec, "done", flush=True)
    (OUT / "q0.json").write_text(json.dumps(allres, indent=1))
    figs(allres)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
