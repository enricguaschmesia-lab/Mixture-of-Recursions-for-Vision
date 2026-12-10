"""Paper C, MoR analyses, M-A3: within a modality, what sets a token's depth, and does it reproduce across seeds?
With the pictures (`mor` env, CPU only).

Written 2026-12-10 23:07 CET, before any of its numbers. Its rule is the plan's (docs plans/paper_c_mor_analyses.md,
M-A3); details the plan leaves open are fixed here, before running. The plan's two undefined keys (a cloud key, and
B0's per-pass gain, which needs forced GPU passes) are NOT run.

DATA. Depth: M-A1's router-only captures of A42 and A43 on E1 (4,416 rows), all ten saves, fp32 and fp16; R42's from
Read-1 at checkpoint-3300 (the same draw at every save, M-A1). CE and token ids: full E1 passes, M-A1's at 990 and 1980
(`captures/full_<prec>/<run>/`) and Read-1's at 3300 (`/data/enric/reports/mor_mix/read1/e1_<prec>/e1_<run>/`), for
A42, A43 and R42. Pixel keys: `ma3/pixels.npz` (mor_ma3_pixels.py, gated).

FRAME. Input frame: the depth of the position whose input token is patch j of the modality's block (what the router
reads). Target: that depth centred on its block's mean (Q0b), per slot S2L2A, S1 (S1GRD or S1RTC), DEM, NDVI, LULC.

KEYS (each discrete; out-of-sample R^2 by per-level means fit on even rows, read on odd rows, as Q0b):
  code     the input token's own id;
  position the cell, 0..195;
  lulc     the cell's majority raw ESRI LULC class (10 levels);
  hetero   the cell's S2L2A heterogeneity, in deciles over all E1 cells;
  ce_next  the CE at the position (it predicts patch j + 1), in deciles within the slot, per run, save and precision;
  ce_own   the CE of the token itself (at the position that predicts patch j), deciles likewise.
  ce_* exist at 990, 1980 and 3300 only; the others at all ten saves.
CONTROLS, per key: R42's R^2 on the same key (its own CE for ce_*); the key with its values permuted across the cells
of each block (`perm`); and a planted key, the depth itself (3 levels), whose R^2 must read >= 0.3 for the slot to be
readable at that unit.

RULE (fixed here, from the plan):
  * a key SETS DEPTH in a slot iff, at each of 990, 1980 and 3300 (fp32) on both A42 and A43: R^2 >= 0.05,
    R^2 >= R42's + 0.05 and R^2 >= perm's + 0.05;
  * it sets depth REPRODUCIBLY iff in addition, at each of those saves, the per-level means of centred depth on A42
    and A43 have Spearman >= 0.8 over the levels holding >= 200 tokens in both;
  * otherwise "does not set depth"; VOID if the planted key reads < 0.3 at any of the six units.
  fp16 by the same rule beside.
  ADDED 23:14, after the first run and before any LULC key number was read: that run voided the LULC slot (the
  planted key read 0.243 at A42@990, where 85% of LULC tokens sit at depth 1 and most blocks are uniform, so the
  raw depth level says little about the centred depth; the other five units read 0.34-0.59, every other slot
  >= 0.36). The verdicts as written stand (verdicts.md). Beside them, verdicts_plant2.md applies the same rule with
  a second planted key, the sign of the centred depth (below, at or above its block's mean), which sets the target
  by construction in any slot, at the same bar 0.3. Nothing else changes, and the permutations draw the same. Ten saves shown beside for code, position, lulc and hetero.
  PREDICTION (a signal): the code sets depth, not reproducibly; position sets nothing, except DEM.

BESIDE (descriptive, after R0): per slot and save, MaxVio (max_d share_d - 1/3) / (1/3); the batch entropy, the
entropy of the mean router probability over the slot's positions (MoR's Table 14 kind); the mean per-token
entropy beside it; histograms of the router's probability for the chosen depth and for the unchosen ones.
PICTURES (into mor_meeting/figs/): the 12 gallery scenes (pixels.npz; drawn with default_rng(0) before anything was
looked at), each with RGB, LULC and the five depth maps for A42, A43 at fp32 and fp16 and R42 at 3300, and A42, A43
at 990 and 1980 (fp32); the mean depth map per slot at each save; depth shares per LULC class.
Outputs: /data/enric/reports/paper_c/mor_meeting/ma3/{ma3.json, verdicts.md}, figs in ../figs/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma3")
FIGS = Path("/data/enric/reports/paper_c/mor_meeting/figs")
SAVES = [330 * k for k in range(1, 11)]
VSAVES = (990, 1980, 3300)
SEEDS = ("A42", "A43")
PRECS = ("fp32", "fp16")
SLOTS = ["S2L2A", "S1", "DEM", "NDVI", "LULC"]
SLOT_MODS = {0: (1,), 1: (2, 3), 2: (4,), 3: (5,), 4: (6,)}
KEYS = ("code", "position", "lulc", "hetero", "ce_next", "ce_own")
CE_KEYS = ("ce_next", "ce_own")
BAR, PLANT_BAR, RHO_BAR, MIN_LEVEL = 0.05, 0.3, 0.8, 200


# ---------------------------------------------------------------- loading
def input_positions(input_mod):
    """[R, L] -> [R, 5, 196] input positions of each slot's block (input frame)."""
    R = input_mod.shape[0]
    idx = np.full((R, 5, 196), -1, np.int64)
    for r in range(R):
        m = input_mod[r]
        for s, mods in SLOT_MODS.items():
            p = np.flatnonzero(np.isin(m, mods))
            assert p.size == 196 and np.all(np.diff(p) == 1), (r, s, p.size)
            idx[r, s] = p
    return idx


def take(a, idx):
    R = a.shape[0]
    return np.take_along_axis(a, idx.reshape(R, -1), axis=1).reshape(idx.shape)


def router(run, ckpt, prec):
    if run == "R42":
        z = np.load(READ1 / f"e1_{prec}" / "e1_R42" / "checkpoint-3300" / "tokens_router.npz")
        return {"depth": z["depth"], "input_mod": z["input_mod"], "logits": None}
    z = np.load(CAP / run / f"checkpoint-{ckpt}" / prec / "router.npz")
    return {k: z[k] for k in ("depth", "input_mod", "logits")}


def full(run, ckpt, prec):
    p = (READ1 / f"e1_{prec}" / f"e1_{run}" / "checkpoint-3300" if ckpt == 3300
         else CAP / f"full_{prec}" / run / f"checkpoint-{ckpt}")
    z = np.load(p / "tokens_router.npz")
    return {k: z[k] for k in ("ce", "label", "depth", "input_mod")}


# ---------------------------------------------------------------- statistics
def r2_oos(y, keys):
    """y [R, 196] centred; keys [R, 196] int -> out-of-sample R^2 (fit even rows, read odd)."""
    ytr, yte = y[0::2].ravel(), y[1::2].ravel()
    ktr, kte = keys[0::2].ravel(), keys[1::2].ravel()
    uniq, inv = np.unique(ktr, return_inverse=True)
    means = np.bincount(inv, weights=ytr) / np.maximum(np.bincount(inv), 1)
    pos = np.clip(np.searchsorted(uniq, kte), 0, len(uniq) - 1)
    pred = np.where(uniq[pos] == kte, means[pos], 0.0)
    ss = (yte ** 2).sum()
    return float(1 - ((yte - pred) ** 2).sum() / ss) if ss > 0 else float("nan")


def level_means(y, keys):
    uniq, inv = np.unique(keys.ravel(), return_inverse=True)
    cnt = np.bincount(inv)
    return dict(zip(uniq.tolist(), (np.bincount(inv, weights=y.ravel()) / cnt).tolist())), dict(
        zip(uniq.tolist(), cnt.tolist()))


def deciles(x):
    q = np.quantile(x, np.linspace(0.1, 0.9, 9))
    return np.searchsorted(q, x, side="right").astype(np.int64)


def permute_within_rows(k, rng):
    return np.take_along_axis(k, np.argsort(rng.random(k.shape), axis=1), axis=1)


# ---------------------------------------------------------------- one unit
def unit(run, ckpt, prec, px, rng, ref_idx):
    rt = router(run, ckpt, prec)
    idx = input_positions(rt["input_mod"])
    assert np.array_equal(idx, ref_idx), "the rows' layout differs between captures"
    d = take(rt["depth"], idx).astype(np.float64)
    keys = {"position": np.broadcast_to(np.arange(196), (d.shape[0], 196)),
            "lulc": px["lulc_major"].astype(np.int64), "hetero": px["hetero_dec"]}
    have_full = ckpt in VSAVES
    if have_full:
        f = full(run, ckpt, prec)
        assert np.array_equal(f["input_mod"], rt["input_mod"])
        assert np.array_equal(f["depth"], rt["depth"]), "full pass and router capture disagree on depth"
        code = take(f["label"], idx - 1)  # the input token at p is the label of p - 1
        ce_next = take(f["ce"].astype(np.float64), idx)
        ce_own = take(f["ce"].astype(np.float64), idx - 1)
    out = {}
    for s in range(5):
        y = d[:, s] - d[:, s].mean(-1, keepdims=True)
        ks = dict(keys)
        if have_full:
            ks |= {"code": code[:, s].astype(np.int64), "ce_next": deciles(ce_next[:, s]).reshape(y.shape),
                   "ce_own": deciles(ce_own[:, s]).reshape(y.shape)}
        res = {"mean": float(d[:, s].mean()),
               "shares": [float((d[:, s] == k).mean()) for k in (1, 2, 3)],
               "planted": r2_oos(y, d[:, s].astype(np.int64)),
               "planted2": r2_oos(y, (np.sign(y) + 1).astype(np.int64))}
        for k, kv in ks.items():
            lm, lc = level_means(y, kv)
            res[k] = {"r2": r2_oos(y, kv), "r2_perm": r2_oos(y, permute_within_rows(kv, rng)),
                      "level_means": lm, "level_counts": lc}
        if rt["logits"] is not None:
            lg = np.take_along_axis(rt["logits"], idx[:, s, :, None], axis=1).astype(np.float64).reshape(-1, 3)
            p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            sh = np.array(res["shares"])
            pm = p.mean(0)
            chosen = d[:, s].ravel().astype(np.int64) - 1
            pc = p[np.arange(len(p)), chosen]
            pu = np.where(np.eye(3, dtype=bool)[chosen], np.nan, p)
            res["router"] = {"maxvio": float((sh.max() - 1 / 3) / (1 / 3)),
                             "batch_entropy": float(-(pm * np.log(pm)).sum()),
                             "token_entropy": float(-(p * np.log(np.clip(p, 1e-30, None))).sum(-1).mean()),
                             "argmax_is_depth": float((p.argmax(-1) == chosen).mean()),
                             "hist_chosen": np.histogram(pc, bins=20, range=(0, 1))[0].tolist(),
                             "hist_unchosen": np.histogram(pu[np.isfinite(pu)], bins=20, range=(0, 1))[0].tolist()}
        out[SLOTS[s]] = res
    return out, d


def verdict(units, rmaps, plant="planted"):
    """units: {(seed, save): slot result}; rmaps: {save: R42's slot result} -> verdict per key."""
    out = {}
    for k in KEYS:
        if any(units[u][plant] < PLANT_BAR for u in units):
            out[k] = {"verdict": "void (planted key)"}
            continue
        r2 = {f"{a}@{c}": units[(a, c)][k]["r2"] for a in SEEDS for c in VSAVES}
        ok = all(units[(a, c)][k]["r2"] >= BAR
                 and units[(a, c)][k]["r2"] >= rmaps[c][k]["r2"] + BAR
                 and units[(a, c)][k]["r2"] >= units[(a, c)][k]["r2_perm"] + BAR for a in SEEDS for c in VSAVES)
        rhos = {}
        for c in VSAVES:
            m1, n1 = units[("A42", c)][k]["level_means"], units[("A42", c)][k]["level_counts"]
            m2, n2 = units[("A43", c)][k]["level_means"], units[("A43", c)][k]["level_counts"]
            lv = [l for l in m1 if l in m2 and n1[l] >= MIN_LEVEL and n2[l] >= MIN_LEVEL]
            rhos[c] = (float(spearmanr([m1[l] for l in lv], [m2[l] for l in lv]).correlation)
                       if len(lv) >= 3 else float("nan"), len(lv))
        rep = ok and all(np.isfinite(r) and r >= RHO_BAR for r, _ in rhos.values())
        out[k] = {"verdict": "sets depth reproducibly" if rep else ("sets depth" if ok else "does not set depth"),
                  "r2": {u: round(v, 4) for u, v in r2.items()},
                  "r2_R42": {c: round(rmaps[c][k]["r2"], 4) for c in VSAVES},
                  "r2_perm_max": round(max(units[u][k]["r2_perm"] for u in units), 4),
                  "spearman_levels": {c: (round(r, 3), n) for c, (r, n) in rhos.items()}}
    return out


# ---------------------------------------------------------------- figures
def figures(res, depth_maps, px, rmaps_d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    # gallery
    cols = [("A42", 3300, "fp32"), ("A42", 3300, "fp16"), ("A43", 3300, "fp32"), ("A43", 3300, "fp16"),
            ("R42", 3300, "fp32"), ("A42", 1980, "fp32"), ("A43", 1980, "fp32"), ("A42", 990, "fp32"),
            ("A43", 990, "fp32")]
    for gi, row in enumerate(px["gallery"]):
        fig, ax = plt.subplots(len(cols) + 1, 5, figsize=(10, 2.0 * (len(cols) + 1)))
        rgb = px["gallery_rgb"][gi].transpose(1, 2, 0)
        ax[0, 0].imshow(np.clip(rgb / 3000.0, 0, 1)); ax[0, 0].set_title(f"E1 row {row}: RGB", fontsize=7)
        ax[0, 1].imshow(px["gallery_lulc"][gi], cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
        ax[0, 1].set_title("LULC (raw)", fontsize=7)
        for j in range(2, 5):
            ax[0, j].axis("off")
        for i, (run, c, p) in enumerate(cols, start=1):
            dm = depth_maps[(run, c, p)][row]
            for s in range(5):
                ax[i, s].imshow(dm[s].reshape(14, 14), vmin=1, vmax=3, cmap="viridis", interpolation="nearest")
                ax[i, s].set_title(f"{run}@{c} {p} {SLOTS[s]} {dm[s].mean():.2f}", fontsize=6)
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(FIGS / f"ma3_gallery_{gi:02d}_row{row}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
    # mean maps over saves
    for p in PRECS:
        fig, ax = plt.subplots(2 * 5, len(SAVES), figsize=(1.4 * len(SAVES), 1.5 * 10))
        for ri, run in enumerate(SEEDS):
            for s in range(5):
                for ci, c in enumerate(SAVES):
                    m = depth_maps[(run, c, p)][:, s].mean(0).reshape(14, 14)
                    a = ax[ri * 5 + s, ci]
                    a.imshow(m, vmin=1, vmax=3, cmap="viridis"); a.set_xticks([]); a.set_yticks([])
                    a.set_title(f"{run} {SLOTS[s]} {c}\n{m.mean():.2f}", fontsize=5)
        fig.suptitle(f"Mean depth per cell over E1, every save, {p}", fontsize=9)
        fig.savefig(FIGS / f"ma3_mean_maps_{p}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
    # depth shares per LULC class
    fig, ax = plt.subplots(len(SEEDS) * 2, 5, figsize=(14, 9), sharey=True)
    for ri, (run, c) in enumerate([(a, c) for a in SEEDS for c in (1980, 3300)]):
        dm = depth_maps[(run, c, "fp32")]
        for s in range(5):
            sh = np.array([[(dm[:, s][px["lulc_major"] == k] == d).mean() if (px["lulc_major"] == k).any() else 0
                            for d in (1, 2, 3)] for k in range(10)])
            bottom = np.zeros(10)
            for d in range(3):
                ax[ri, s].bar(range(10), sh[:, d], bottom=bottom, label=f"depth {d + 1}")
                bottom += sh[:, d]
            ax[ri, s].set_title(f"{run}@{c} {SLOTS[s]}", fontsize=7); ax[ri, s].set_xticks(range(10))
    ax[0, 0].legend(fontsize=6)
    fig.suptitle("Depth shares per cell's majority LULC class (0-9), fp32", fontsize=9)
    fig.savefig(FIGS / "ma3_depth_by_lulc.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    # router probability histograms
    fig, ax = plt.subplots(len(SEEDS) * len(VSAVES), 5, figsize=(14, 12))
    for ri, (run, c) in enumerate([(a, c) for a in SEEDS for c in VSAVES]):
        for s in range(5):
            h = res[run][c]["fp32"][SLOTS[s]]["router"]
            x = np.linspace(0.025, 0.975, 20)
            ax[ri, s].bar(x, np.array(h["hist_chosen"]) / max(1, sum(h["hist_chosen"])), width=0.045, alpha=0.6,
                          label="chosen")
            ax[ri, s].bar(x, np.array(h["hist_unchosen"]) / max(1, sum(h["hist_unchosen"])), width=0.045,
                          alpha=0.6, label="unchosen")
            ax[ri, s].set_title(f"{run}@{c} {SLOTS[s]}", fontsize=7)
    ax[0, 0].legend(fontsize=6)
    fig.suptitle("Router probability of the chosen and unchosen depths (fp32)", fontsize=9)
    fig.savefig(FIGS / "ma3_router_scores.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    z = np.load(OUT / "pixels.npz")
    gate = json.loads((OUT / "pixels.json").read_text())
    assert gate["pass"], "the pixel keys' gates failed"
    px = {k: z[k] for k in z.files}
    assert np.array_equal(px["rows"], np.load(CAP / "full_fp32" / "A42" / "checkpoint-990" / "eval_rows.npy"))
    px["hetero_dec"] = deciles(px["hetero"].ravel()).reshape(px["hetero"].shape)
    ref_idx = input_positions(np.load(READ1 / "e1_fp32" / "e1_A42" / "checkpoint-3300" / "tokens_router.npz")
                              ["input_mod"])
    res, maps = {}, {}
    for run in SEEDS + ("R42",):
        res[run] = {}
        for c in (SAVES if run != "R42" else VSAVES):
            res[run][c] = {}
            for p in PRECS:
                res[run][c][p], maps[(run, c, p)] = unit(run, c, p, px, rng, ref_idx)
            print(run, c, round(time.time() - t0), "s", flush=True)
    verdicts, verdicts2 = {}, {}
    for p in PRECS:
        for s in SLOTS:
            units = {(a, c): res[a][c][p][s] for a in SEEDS for c in VSAVES}
            verdicts[f"{p}|{s}"] = verdict(units, {c: res["R42"][c][p][s] for c in VSAVES})
            verdicts2[f"{p}|{s}"] = verdict(units, {c: res["R42"][c][p][s] for c in VSAVES}, "planted2")
    meta = {"written": "2026-12-10 23:07 CET", "ran": time.strftime("%F %T"), "seconds": round(time.time() - t0)}
    slim = {run: {c: {p: {s: {k: ({kk: vv for kk, vv in v.items() if kk not in ("level_means", "level_counts")}
                                  if isinstance(v, dict) and "r2" in v else v) for k, v in sv.items()}
                          for s, sv in pv.items()} for p, pv in cv.items()} for c, cv in rv.items()}
            for run, rv in res.items()}
    (OUT / "ma3.json").write_text(json.dumps({"meta": meta, "verdicts": verdicts, "verdicts_plant2": verdicts2,
                                              "units": slim}, indent=1,
                                             default=float) + "\n")
    for name, vd in (("verdicts.md", verdicts), ("verdicts_plant2.md", verdicts2)):
        lines = [f"# M-A3 {name[:-3]} ({meta['ran']})", ""]
        for k, v in vd.items():
            lines.append(f"## {k}")
            for key, vv in v.items():
                lines.append(f"- {key}: **{vv['verdict']}**  "
                             + json.dumps({a: b for a, b in vv.items() if a != 'verdict'}))
            lines.append("")
        (OUT / name).write_text("\n".join(lines))
    figures(res, maps, px, None)
    print("wrote", OUT, round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.exit(main())
