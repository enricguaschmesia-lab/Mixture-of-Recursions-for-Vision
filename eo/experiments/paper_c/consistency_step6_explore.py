"""Paper C consistency, Step 6's 6.7: the CPU steps of the levers' exploration (the step plan, "6.7", its details written
before any of their numbers). a2seg env. Outputs under /data/enric/reports/paper_c/consistency/step6/explore/.

    python consistency_step6_explore.py e4pa     E4 P-a: the 2x zoom projected from 6.6's recall by area; the
                                                  cell-majority map at 8 and 16 px cells (control: 1 px cells give 1)
    python consistency_step6_explore.py e1a      E1a: the prior-corrected vote over the stored samples, tau in
                                                  {0, .25, .5, .75, 1}; gate: tau 0 equals the read's confusions
                                                  (control: the previous crop's votes differ)
    python consistency_step6_explore.py e2pre    E2's precheck: repeat factors at t in {0.05, 0.1, 0.2}, the epoch's
                                                  growth, each class's effective pixels (control: r = 1 gives 6.2's)
    python consistency_step6_explore.py e3       E3: bare land's spectra, NDVI, separability, train against test,
                                                  surroundings and 24 looked-at segments (each with its control)
    python consistency_step6_explore.py pb --expect-gpu "TITAN V"
                                                 E4 P-b: the S2 round trip of 2x-upsampled quadrants against native
                                                  (gate: R5's 24 crops reproduce B4; control: "10 m first"), and the
                                                  universal map tokenizer's ceiling at 2x, stitched (four gates)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import consistency_step6_read as R  # noqa: E402

READ = R.OUT
STEP6 = READ.parent
OUT = STEP6 / "explore"
DIAG = STEP6 / "diag" / "diag.json"
CLASSES = STEP6 / "root" / "classes.json"
MODELS = ("s5_42", "s5_43", "s42", "s43")
GROUPS = {"S'": ("s5_42", "s5_43"), "S": ("s42", "s43")}
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
TAU_FIXED = 0.5
NAMES = {1: ["vegetation", "water", "man-made", "bare land"],
         2: ["cropland", "forest", "grassland", "water", "industrial/commercial", "residential", "public facilities",
             "transport", "bare land"],
         3: ["paddy field", "other field", "forest", "natural meadow", "artificial meadow", "river", "lake", "pond",
             "factory/storage/commercial", "urban residential", "rural residential", "stadium", "park/square", "road",
             "overpass", "railway station", "airport", "bare land"]}
NB = 6


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamp() -> dict:
    return {"when": R.now(), "code_sha256": sha(Path(__file__)), "read_code_sha256": R.code_sha()}


def save(name: str, rec: dict, md: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"wrote {OUT / name}.md", flush=True)


def pct(x) -> str:
    return f"{100 * x:.1f}"


def test_setup():
    views = R.test_views()
    pos = R.positions(False, views, "all")
    scene, names = R.scene_index(views, pos)
    return views, pos, scene, names, R.boot_weights(len(names))


# ----------------------------------------------------------------------------------------------------- E4 P-a
def cell_majority(t: np.ndarray, n: int, cell: int) -> np.ndarray:
    h, w = t.shape
    c = t.reshape(h // cell, cell, w // cell, cell).transpose(0, 2, 1, 3).reshape(h // cell, w // cell, -1)
    cnt = np.stack([(c == k).sum(-1) for k in range(1, n + 1)], -1)
    maj = np.where(cnt.max(-1) > 0, cnt.argmax(-1) + 1, 0).astype(np.uint8)
    return np.repeat(np.repeat(maj, cell, 0), cell, 1)


def project(px: np.ndarray, rec: np.ndarray, shift: int, min_px: int = 1000) -> np.ndarray:
    """(n, NB) pixels and recall per class and bin -> (n,) projected recall: each bin's pixels at the recall `shift`
    bins up (the last bin stays), where that bin holds >= min_px of the class; else at the bin's own recall."""
    out = np.zeros(px.shape[0])
    for c in range(px.shape[0]):
        tot = px[c].sum()
        if tot == 0:
            continue
        acc = 0.0
        for b in range(NB):
            up = min(b + shift, NB - 1)
            r = rec[c, up] if px[c, up] >= min_px else rec[c, b]
            acc += px[c, b] * r
        out[c] = acc / tot
    return out


def cmd_e4pa(a) -> int:
    d = json.loads(DIAG.read_text())
    rec = {**stamp(), "diag_code_sha256": d["code_sha256"], "levels": {}}
    md = ["# 6.7 E4 P-a: the 2x zoom projected from scale alone, and the cell-majority map at 8 and 16 px", "",
          f"{rec['when']}; code {rec['code_sha256'][:12]}; from 6.6's {DIAG.name} ({d['code_sha256'][:12]}).", ""]
    ok = True
    for lv in ("3", "1"):
        L = d["levels"][lv]
        out = {}
        for axis, key_px, key_rec in (("area", "pixels_area", "recall_area"),):
            per = {}
            for m in GROUPS["S'"]:
                px = np.asarray(L["per_class"][m][key_px], np.float64)
                rc = np.asarray(L["per_class"][m][key_rec], np.float64)
                meas = (px * rc).sum(1) / np.maximum(px.sum(1), 1)
                p0 = project(px, rc, 0)
                p1 = project(px, rc, 1)
                per[m] = {"measured": meas, "shift0": p0, "projected": p1, "px": px.sum(1)}
            px = per["s5_42"]["px"]
            meas = np.mean([per[m]["measured"] for m in per], 0)
            p0 = np.mean([per[m]["shift0"] for m in per], 0)
            proj = np.mean([per[m]["projected"] for m in per], 0)
            ctl = bool(np.allclose(p0, meas, atol=1e-12))
            ok &= ctl
            pooled_m = float((px * meas).sum() / px.sum())
            pooled_p = float((px * proj).sum() / px.sum())
            out[axis] = {"per_class_measured": meas.tolist(), "per_class_projected": proj.tolist(),
                         "pooled_measured": pooled_m, "pooled_projected": pooled_p,
                         "mean_class_measured": float(meas.mean()), "mean_class_projected": float(proj.mean()),
                         "control_shift0_equals_measured": ctl}
        # the distance bins (factor 2): pooled only, from the pooled tables of 6.6 (descriptive)
        dist = {}
        for m in GROUPS["S'"]:
            r = L["recall"][m]["dist"]
            px_d, rc_d = np.asarray(r["pixels"], np.float64), np.asarray(r["recall"], np.float64)
            up = np.minimum(np.arange(NB) + 1, NB - 1)
            dist[m] = (float((px_d * rc_d).sum() / px_d.sum()), float((px_d * rc_d[up]).sum() / px_d.sum()))
        out["dist_pooled"] = {"measured": float(np.mean([v[0] for v in dist.values()])),
                              "projected": float(np.mean([v[1] for v in dist.values()]))}
        out["worth_pursuing"] = bool(out["area"]["pooled_projected"] - out["area"]["pooled_measured"] >= 0.02)
        rec["levels"][lv] = out
        A = out["area"]
        md += [f"## L{lv}", "",
               f"- Pooled recall (S' seed mean): measured {pct(A['pooled_measured'])}, projected at 2x "
               f"{pct(A['pooled_projected'])} (+{100 * (A['pooled_projected'] - A['pooled_measured']):.2f}); "
               f"worth pursuing (>= +2): {out['worth_pursuing']}.",
               f"- Mean class recall: measured {pct(A['mean_class_measured'])}, projected {pct(A['mean_class_projected'])}.",
               f"- From the distance bins instead (descriptive): {pct(out['dist_pooled']['measured'])} -> "
               f"{pct(out['dist_pooled']['projected'])}.",
               f"- Control (a zero shift reproduces the measured recall): {A['control_shift0_equals_measured']}.", "",
               "| class | measured | projected |", "|---|---|---|"]
        md += [f"| {nm} | {pct(x)} | {pct(y)} |" for nm, x, y in
               zip(NAMES[int(lv)], A["per_class_measured"], A["per_class_projected"])]
        md.append("")
    # the cell-majority map at 8 and 16 px cells, mIoU per level (and 1 px: the control)
    views, pos, scene, names, W = test_setup()
    S = len(names)
    truth = {lv: np.load(READ / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in R.LEVELS}
    cms = {(c, lv): np.zeros((S, R.NCLS[lv], R.NCLS[lv]), np.int64) for c in (1, 8, 16) for lv in R.LEVELS}
    for i in range(len(pos)):
        lab = np.asarray(truth[3][i]) > 0
        for lv in R.LEVELS:
            n = R.NCLS[lv]
            t = np.asarray(truth[lv][i])
            tl = t[lab].astype(np.int64) - 1
            for c in (1, 8, 16):
                p = t if c == 1 else cell_majority(t, n, c)
                pl = p[lab].astype(np.int64) - 1
                g = pl >= 0
                cms[(c, lv)][scene[i]] += np.bincount(tl[g] * n + pl[g], minlength=n * n).reshape(n, n)
    cm_out = {}
    for c in (1, 8, 16):
        cm_out[c] = {lv: R.miou_stat(cms[(c, lv)], W) for lv in R.LEVELS}
    ctl1 = all(abs(cm_out[1][lv][0] - 1.0) < 1e-12 for lv in R.LEVELS)
    ok &= ctl1
    rec["cell_majority"] = {str(c): {str(lv): {"point": cm_out[c][lv][0], "ci": R.interval(cm_out[c][lv][1])}
                                     for lv in R.LEVELS} for c in (8, 16)}
    rec["cell_majority_control_1px_is_1"] = ctl1
    md += ["## The cell-majority map (the truth known only at the cell), mIoU x100 on all 3,389 crops", "",
           "| cell | L1 | L2 | L3 |", "|---|---|---|---|"]
    for c in (16, 8):
        md.append(f"| {c} px | " + " | ".join(pct(cm_out[c][lv][0]) for lv in R.LEVELS) + " |")
    md += ["", f"Control (1 px cells give mIoU 1 at every level): {ctl1}.", ""]
    rec["ok"] = bool(ok)
    save("e4pa", rec, md)
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------- E1a
def priors() -> dict:
    c = json.loads(CLASSES.read_text())["counts"]
    out = {}
    for lv in R.LEVELS:
        x = np.asarray(c[f"05/train/L{lv}"][1:], np.float64)
        out[lv] = x / x.sum()
    return out


def wvote(cnt: np.ndarray, w: np.ndarray) -> np.ndarray:
    """cnt (n + 1, H, W) per-class sample counts (row 0: class 0), w (n,) -> the class 1..n with the largest weighted
    count, ties to the lower class. With w all ones it is the read's vote."""
    s = cnt[1:].astype(np.float64) * w[:, None, None]
    return (s.argmax(0) + 1).astype(np.uint8)


def cmd_e1a(a) -> int:
    t0 = time.time()
    views, pos, scene, names, W = test_setup()
    S, N = len(names), len(pos)
    if a.crops:
        N = a.crops
    pi = priors()
    wts = {(lv, tau): pi[lv] ** (-tau) for lv in R.LEVELS for tau in TAUS}
    truth = {lv: np.load(READ / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in R.LEVELS}
    maps = {(m, lv): np.load(READ / "maps" / m / f"dir{lv}_L{lv}.npy", mmap_mode="r") for m in MODELS for lv in R.LEVELS}
    stored = np.load(READ / "read_all_cms.npz")
    # confusions: (model, decision, level, tau) -> (S, n, n); decision dir (each level its own path) or derive (L3's)
    cms = {}

    def add(key, s, t, p, lab, n):
        tl = t[lab].astype(np.int64) - 1
        pl = p[lab].astype(np.int64) - 1
        cms.setdefault(key, np.zeros((S, n, n), np.int64))[s] += np.bincount(tl * n + pl, minlength=n * n).reshape(n, n)

    prev = {}
    for i in range(N):
        s = int(scene[i])
        lab = np.asarray(truth[3][i]) > 0
        tr = {lv: np.asarray(truth[lv][i]) for lv in R.LEVELS}
        for m in MODELS:
            dec3 = {}
            for lv in R.LEVELS:
                n = R.NCLS[lv]
                cnt = R.counts(np.asarray(maps[(m, lv)][i]), n)
                for tau in TAUS:
                    p = wvote(cnt, wts[(lv, tau)])
                    add((m, "dir", lv, tau), s, tr[lv], p, lab, n)
                    if lv == 3:
                        dec3[tau] = p
                if lv == 3 and m == "s5_42":            # control: crop i's truth against crop i-1's tau-0 votes
                    if i > 0:
                        add(("ctl_prev", "dir", 3, 0.0), s, tr[3], prev["p"], lab, n)
                    prev["p"] = dec3[0.0]
            for tau in TAUS:
                for lv, P in ((1, R.P1), (2, R.P2)):
                    add((m, "derive", lv, tau), s, tr[lv], P[dec3[tau]], lab, R.NCLS[lv])
                add((m, "derive", 3, tau), s, tr[3], dec3[tau], lab, 18)
        if i % 250 == 0:
            print(f"{i}/{N} crops, {time.time() - t0:.0f} s", flush=True)
    rec = {**stamp(), "crops": N, "taus": TAUS, "tau_fixed": TAU_FIXED, "priors": {lv: pi[lv].tolist() for lv in R.LEVELS},
           "models": {}, "groups": {}, "classes": {}}
    gate = {}
    if not a.crops:
        for m in MODELS:
            for dname in ("dir", "derive"):
                for lv in R.LEVELS:
                    gate[f"{m}/{dname}/{lv}"] = bool(np.array_equal(cms[(m, dname, lv, 0.0)].astype(np.float64),
                                                                    stored[f"{m}__{dname}_{lv}"]))
        gate["control_prev_differs"] = bool(not np.array_equal(cms[("ctl_prev", "dir", 3, 0.0)].astype(np.float64),
                                                               stored["s5_42__dir_3"]))
    rec["gate"] = gate
    rec["ok"] = bool(gate and all(gate.values()))
    for m in MODELS:
        rec["models"][m] = {f"{d}/{lv}/{tau}": R.miou_stat(cms[(m, d, lv, tau)], W)[0]
                            for d in ("dir", "derive") for lv in R.LEVELS for tau in TAUS}
    for g, ms in GROUPS.items():
        G = {}
        for d in ("dir", "derive"):
            for lv in R.LEVELS:
                base = [R.miou_stat(cms[(m, d, lv, 0.0)], W) for m in ms]
                for tau in TAUS:
                    cur = [R.miou_stat(cms[(m, d, lv, tau)], W) for m in ms]
                    pt = float(np.mean([c[0] for c in cur]))
                    diff = np.mean([c[1] - b[1] for c, b in zip(cur, base)], 0)
                    G[f"{d}/{lv}/{tau}"] = {"point": pt, "minus_tau0": float(pt - np.mean([b[0] for b in base])),
                                            "minus_tau0_ci": R.interval(diff)}
        rec["groups"][g] = G
    for tau in (0.0, TAU_FIXED):
        for lv in R.LEVELS:
            for g, ms in GROUPS.items():
                cm = sum(cms[(m, "dir", lv, tau)].sum(0) for m in ms).astype(np.float64)
                tp = np.diag(cm)
                rec["classes"][f"{g}/{lv}/{tau}"] = {
                    "iou": (tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)).tolist(),
                    "precision": (tp / np.maximum(cm.sum(0), 1)).tolist(),
                    "recall": (tp / np.maximum(cm.sum(1), 1)).tolist()}
    rec["seconds"] = time.time() - t0
    md = ["# 6.7 E1a: the prior-corrected vote over the stored samples", "",
          f"{rec['when']}; code {rec['code_sha256'][:12]}; {N} crops; gate ok: {rec['ok']}; {rec['seconds']:.0f} s.", "",
          f"A pixel's class: argmax over c of (c's count among the 8 samples) x pi_c^-tau, pi_c the class's share of "
          f"labelled training pixels at 5%. tau = 0 is the read's vote. The result is tau = {TAU_FIXED}, fixed before "
          f"any number; the other cells are an upper bound chosen on test.", ""]
    for g in GROUPS:
        md += [f"## {g}: mIoU x100 (seed mean), and minus tau 0 with its paired 95% interval", "",
               "| decision | level | " + " | ".join(f"tau {t}" for t in TAUS) + " |", "|---|---|" + "---|" * len(TAUS)]
        for d in ("dir", "derive"):
            for lv in R.LEVELS:
                cells = []
                for tau in TAUS:
                    x = rec["groups"][g][f"{d}/{lv}/{tau}"]
                    cells.append(pct(x["point"]) if tau == 0 else
                                 f"{pct(x['point'])} ({100 * x['minus_tau0']:+.2f} [{100 * x['minus_tau0_ci'][0]:+.2f}, "
                                 f"{100 * x['minus_tau0_ci'][1]:+.2f}])")
                md.append(f"| {d} | L{lv} | " + " | ".join(cells) + " |")
        md.append("")
    for lv in (3, 1):
        md += [f"## L{lv} per class, S' (P-dir): IoU, precision, recall at tau 0 -> {TAU_FIXED}", "",
               "| class | IoU | precision | recall |", "|---|---|---|---|"]
        a0, a1 = rec["classes"][f"S'/{lv}/0.0"], rec["classes"][f"S'/{lv}/{TAU_FIXED}"]
        for c, nm in enumerate(NAMES[lv]):
            md.append(f"| {nm} | {pct(a0['iou'][c])} -> {pct(a1['iou'][c])} | {pct(a0['precision'][c])} -> "
                      f"{pct(a1['precision'][c])} | {pct(a0['recall'][c])} -> {pct(a1['recall'][c])} |")
        md.append("")
    md += ["## Gate", "", "```", json.dumps(gate, indent=1), "```"]
    save("e1a" + (f"_test{N}" if a.crops else ""), rec, md)
    return 0 if (rec["ok"] or a.crops) else 1


# ----------------------------------------------------------------------------------------------------- E2 precheck
def train_l3_crops():
    import consistency_step6_root as R6
    import mm5b_root as MR
    import pandas as pd
    v = pd.read_parquet(R6.TOK / "views.parquet")
    rows = v[(v.split == "train") & (v.k == 0)].sort_values(["scene", "view"]).reset_index(drop=True)
    labs = MR.label_crops(rows, "L3", MR.Scenes())
    return rows, labs


def cmd_e2pre(a) -> int:
    rows, labs = train_l3_crops()
    n = 18
    px = np.stack([np.bincount(l.ravel(), minlength=n + 1)[1:] for l in labs]).astype(np.int64)   # (crops, 18)
    want = np.asarray(json.loads(CLASSES.read_text())["counts"]["05/train/L3"][1:], np.int64)
    ctl = bool(np.array_equal(px.sum(0), want))
    has = px >= 64
    f = has.mean(0)
    rec = {**stamp(), "crops": int(len(rows)), "control_r1_equals_classes_json": ctl, "f_c": f.tolist(), "t": {}}
    md = ["# 6.7 E2 precheck: repeat-factor sampling (LVIS's rule) on the 10,116 training crops (k = 0)", "",
          f"{rec['when']}; code {rec['code_sha256'][:12]}. Control (r = 1 gives 6.2's train L3 pixels): {ctl}.", "",
          "f_c: the share of crops holding >= 64 px of c; r_c = max(1, sqrt(t / f_c)); a crop's factor = max over its "
          "classes.", ""]
    for t in (0.05, 0.1, 0.2):
        rc = np.where(f > 0, np.maximum(1.0, np.sqrt(t / np.maximum(f, 1e-12))), 1.0)
        r = np.where(has.any(1), (has * rc[None]).max(1), 1.0)
        r = np.maximum(r, 1.0)
        eff = (px * r[:, None]).sum(0)
        rec["t"][str(t)] = {"r_c": rc.tolist(), "growth": float(r.mean()), "crops_repeated": int((r > 1).sum()),
                            "effective_px": eff.tolist(), "gain": (eff / np.maximum(px.sum(0), 1)).tolist()}
    T = rec["t"]["0.1"]
    rarest = [11, 12, 14, 15, 16]                          # stadium, park/square, overpass, railway station, airport
    rec["growth_over_1_5_at_0_1"] = bool(T["growth"] > 1.5)
    rec["rarest_under_half_million_at_0_1"] = [NAMES[3][c] for c in rarest if T["effective_px"][c] < 5e5]
    md += ["| class | crops holding it | px (M) | r_c t=0.05 | r_c t=0.1 | r_c t=0.2 | effective px t=0.1 (M) | x |",
           "|---|---|---|---|---|---|---|---|"]
    for c, nm in enumerate(NAMES[3]):
        md.append(f"| {nm} | {pct(f[c])}% | {px[:, c].sum() / 1e6:.2f} | {rec['t']['0.05']['r_c'][c]:.2f} | "
                  f"{T['r_c'][c]:.2f} | {rec['t']['0.2']['r_c'][c]:.2f} | {T['effective_px'][c] / 1e6:.2f} | "
                  f"{T['gain'][c]:.2f} |")
    md += ["", "| t | epoch growth | crops repeated |", "|---|---|---|"]
    md += [f"| {t} | {rec['t'][t]['growth']:.3f} | {rec['t'][t]['crops_repeated']} |" for t in rec["t"]]
    md += ["", f"- Growth past 1.5 at t = 0.1 (the rule's trigger for t = 0.05): {rec['growth_over_1_5_at_0_1']}.",
           f"- Of the five rarest, under 0.5 M effective px at t = 0.1: {rec['rarest_under_half_million_at_0_1']}.", ""]
    rec["ok"] = ctl
    save("e2pre", rec, md)
    return 0 if ctl else 1


# ----------------------------------------------------------------------------------------------------- E3
def reflectance(rows, Sc):
    """(n, 10, 224, 224) float32 reflectance (raw - the scene's offset) / 10,000, and the no-data mask."""
    import mm5b_root as MR
    raw, sub = MR.raw_crops(rows, Sc)
    x = raw.astype(np.float32)
    nod = (raw == 0).all(1)
    x = np.where(nod[:, None], 0.0, x - sub[:, None, None, None]) / 10000.0
    return x, nod


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def cmd_e3(a) -> int:
    import pandas as pd
    import consistency_step6_root as R6
    import mm5b_root as MR
    from scipy import ndimage
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    rng = np.random.default_rng(0)
    v = pd.read_parquet(R6.TOK / "views.parquet")
    splits = {"train": v[(v.split == "train") & (v.k == 0)].sort_values(["scene", "view"]).reset_index(drop=True),
              "test": v[v.split == "test"].sort_values("view").reset_index(drop=True)}
    # class keys: (level, class id)
    K = {"bare land": (3, 18), "other field": (3, 2), "urban residential": (3, 10), "factory": (3, 9), "road": (3, 14),
         "man-made (L1)": (1, 3), "water (L1)": (1, 2), "vegetation (L1)": (1, 1)}
    CAP = 200_000
    samples = {sp: {k: [] for k in K} for sp in splits}
    ring = {sp: {"bare land": np.zeros(4), "other field": np.zeros(4)} for sp in splits}
    segs = {sp: [] for sp in splits}                       # (row index, y, x, area) of bare segments >= 256 px
    st = np.ones((3, 3), bool)
    counts = json.loads(CLASSES.read_text())["counts"]
    keep_p = {(sp, k): min(1.0, 2.0 * CAP / max(counts[f"05/{sp}/L{lv}"][c], 1)) for sp in splits for k, (lv, c) in K.items()}
    for sp, rows in splits.items():
        Sc, S3, S1 = MR.Scenes(), MR.Scenes(), MR.Scenes()
        for j0 in range(0, len(rows), 64):
            rr = rows.iloc[j0:j0 + 64]
            x, nod = reflectance(rr, Sc)
            l3 = MR.label_crops(rr, "L3", S3)
            l1 = MR.label_crops(rr, "L1", S1)
            for q in range(len(rr)):
                lab = {3: l3[q], 1: l1[q]}
                ok = ~nod[q]
                for k, (lv, c) in K.items():
                    m = (lab[lv] == c) & ok
                    if keep_p[(sp, k)] < 1.0:
                        m &= rng.random(m.shape) < keep_p[(sp, k)]   # thinned as read (seed 0), then capped below
                    if m.any():
                        samples[sp][k].append(x[q][:, m].T)
                for k, c in (("bare land", 18), ("other field", 2)):
                    lb, ns = ndimage.label(l3[q] == c, structure=st)
                    if ns == 0:
                        continue
                    area = np.bincount(lb.ravel())
                    for sid in np.flatnonzero(area[1:] >= 64) + 1:
                        seg = lb == sid
                        rg = ndimage.binary_dilation(seg, iterations=32) & ~seg & (l1[q] > 0)
                        ring[sp][k] += np.bincount(l1[q][rg], minlength=5)[1:5]
                        if k == "bare land" and area[sid] >= 256:
                            yy, xx = np.argwhere(seg).mean(0)
                            segs[sp].append((j0 + q, int(yy), int(xx), int(area[sid])))
            print(f"{sp}: {min(j0 + 64, len(rows))}/{len(rows)}", flush=True)
    # sample down to CAP per class and split, seed 0
    X = {}
    for sp in splits:
        for k in K:
            a_ = np.concatenate(samples[sp][k]) if samples[sp][k] else np.zeros((0, 10), np.float32)
            if len(a_) > CAP:
                a_ = a_[rng.choice(len(a_), CAP, replace=False)]
            X[(sp, k)] = a_
    B = list(R.MC.BANDS) if hasattr(R, "MC") else ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    i4, i8 = B.index("B04"), B.index("B08")

    def ndvi(z):
        return (z[:, i8] - z[:, i4]) / np.maximum(z[:, i8] + z[:, i4], 1e-6)
    rec = {**stamp(), "cap": CAP, "classes": list(K), "spectra": {}, "ndvi_over_0_4": {}, "lda": {}, "ring": {},
           "segments": {}}
    for sp in splits:
        for k in K:
            z = X[(sp, k)]
            rec["spectra"][f"{sp}/{k}"] = {"n": int(len(z)), "median": np.median(z, 0).tolist() if len(z) else None,
                                           "ndvi_median": float(np.median(ndvi(z))) if len(z) else None}
            rec["ndvi_over_0_4"][f"{sp}/{k}"] = float((ndvi(z) > 0.4).mean()) if len(z) else None

    def lda_auc(pa, na, pb, nb):
        f = LDA().fit(np.r_[pa, na], np.r_[np.ones(len(pa)), np.zeros(len(na))])
        return auc(f.decision_function(pb), f.decision_function(nb))
    for name, (p_, n_) in {"bare vs man-made (L1)": ("bare land", "man-made (L1)"),
                           "bare vs other field": ("bare land", "other field"),
                           "bare vs urban residential": ("bare land", "urban residential"),
                           "bare vs factory": ("bare land", "factory"),
                           "control: water vs vegetation (L1)": ("water (L1)", "vegetation (L1)")}.items():
        rec["lda"][name] = lda_auc(X[("train", p_)], X[("train", n_)], X[("test", p_)], X[("test", n_)])
    # train against test, on halves; control: two random halves of train
    tr, te = X[("train", "bare land")], X[("test", "bare land")]
    pt, pe = rng.permutation(len(tr)), rng.permutation(len(te))
    h_tr, h_te = len(tr) // 2, len(te) // 2
    rec["lda"]["bare: train vs test (halves)"] = lda_auc(tr[pt[:h_tr]], te[pe[:h_te]], tr[pt[h_tr:]], te[pe[h_te:]])
    q4 = len(tr) // 4
    rec["lda"]["control: train vs train (random halves)"] = lda_auc(tr[pt[:q4]], tr[pt[q4:2 * q4]], tr[pt[2 * q4:3 * q4]],
                                                                     tr[pt[3 * q4:]])
    for sp in splits:
        for k in ring[sp]:
            r_ = ring[sp][k]
            rec["ring"][f"{sp}/{k}"] = (r_ / max(r_.sum(), 1)).tolist()
    ctl_ok = bool(rec["lda"]["control: water vs vegetation (L1)"] > 0.95 and
                  abs(rec["lda"]["control: train vs train (random halves)"] - 0.5) < 0.03)
    rec["controls_ok"] = ctl_ok
    # 24 looked-at segments (12 train, 12 test), seed 0; test with S' s42's vote
    picks = {sp: [segs[sp][j] for j in rng.choice(len(segs[sp]), min(12, len(segs[sp])), replace=False)]
             for sp in splits}
    rec["segments"] = {sp: {"available": len(segs[sp]), "picked": picks[sp]} for sp in splits}
    figure(splits, picks)
    md = ["# 6.7 E3: what bare land is", "", f"{rec['when']}; code {rec['code_sha256'][:12]}; controls ok: {ctl_ok}.", "",
          "Up to 200,000 labelled pixels per class and split (seed 0) from the k = 0 crops (train 10,116, test 3,389); "
          "reflectance = (raw - the scene's offset) / 10,000.", "",
          "| class | split | pixels | NDVI median | NDVI > 0.4 | " + " | ".join(B) + " |",
          "|---|---|---|---|---|" + "---|" * len(B)]
    for k in K:
        for sp in splits:
            s_ = rec["spectra"][f"{sp}/{k}"]
            if s_["median"] is None:
                continue
            md.append(f"| {k} | {sp} | {s_['n']:,} | {s_['ndvi_median']:.3f} | {pct(rec['ndvi_over_0_4'][f'{sp}/{k}'])}% | "
                      + " | ".join(f"{x:.3f}" for x in s_["median"]) + " |")
    md += ["", "## Separability (a linear discriminant on the 10 bands, fit on train, AUC on test)", ""]
    md += [f"- {k}: {v_:.3f}" for k, v_ in rec["lda"].items()]
    md += ["", "## Surroundings: the L1 composition of the labelled pixels in a 32 px ring around segments >= 64 px", "",
           "| segments | split | vegetation | water | man-made | bare land |", "|---|---|---|---|---|---|"]
    for k in ("bare land", "other field"):
        for sp in splits:
            md.append(f"| {k} | {sp} | " + " | ".join(pct(x) for x in rec["ring"][f"{sp}/{k}"]) + " |")
    md += ["", f"Segments >= 256 px available: train {len(segs['train'])}, test {len(segs['test'])}; the figure: "
           f"{OUT / 'e3_bare_segments.png'}.", ""]
    save("e3", rec, md)
    return 0 if ctl_ok else 1


def figure(splits, picks) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mm5b_root as MR
    from matplotlib.colors import ListedColormap
    cols = ["#ffffff", "#9fd17a", "#e0d26a", "#1f6b2a", "#b7e08a", "#6fbf4a", "#4aa3df", "#1f5fa8", "#7fc8f8",
            "#c0392b", "#e67e22", "#f5b7a8", "#8e44ad", "#d7bde2", "#555555", "#999999", "#34495e", "#2c3e50", "#a0522d"]
    cmap = ListedColormap(cols)
    vt = np.load(READ / "maps" / "s5_42" / "dir3_L3.npy", mmap_mode="r")
    views = R.test_views()
    fig, axes = plt.subplots(8, 9, figsize=(27, 24))
    k = 0
    for sp in ("train", "test"):
        rows = splits[sp]
        for (j, y, x, area) in picks[sp]:
            rr = rows.iloc[[j]]
            raw, sub = MR.raw_crops(rr, MR.Scenes())
            img = (raw[0][[2, 1, 0]].astype(np.float32) - sub[0]) / 10000.0
            img = np.clip(img.transpose(1, 2, 0) / 0.25, 0, 1)
            l3 = MR.label_crops(rr, "L3", MR.Scenes())[0]
            r0, c0 = (k // 3), (k % 3) * 3
            axes[r0, c0].imshow(img)
            axes[r0, c0].set_title(f"{sp} {rr.scene.iloc[0][-14:]} ({area} px)", fontsize=9)
            axes[r0, c0 + 1].imshow(l3, cmap=cmap, vmin=0, vmax=18, interpolation="nearest")
            axes[r0, c0 + 1].contour(l3 == 18, levels=[0.5], colors="k", linewidths=1.2)
            axes[r0, c0 + 1].set_title("truth L3 (bare land outlined)", fontsize=9)
            if sp == "test":
                vi = int(np.flatnonzero(views.view.to_numpy() == rr.view.iloc[0])[0])
                p = R.vote(np.asarray(vt[vi]), 18)
                axes[r0, c0 + 2].imshow(p, cmap=cmap, vmin=0, vmax=18, interpolation="nearest")
                axes[r0, c0 + 2].contour(l3 == 18, levels=[0.5], colors="k", linewidths=1.2)
                axes[r0, c0 + 2].set_title("S' s42 vote", fontsize=9)
            k += 1
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "e3_bare_segments.png", dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------- E4 P-b
PB_N, PB_TOL, PB_FLAG = 48, 0.005, 1.5
HALF = 112


def quadrant(a: np.ndarray, q: int) -> np.ndarray:
    r, c = divmod(int(q), 2)
    return a[..., HALF * r:HALF * (r + 1), HALF * c:HALF * (c + 1)]


def up2_nearest(a: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(a, 2, -2), 2, -1)


def mode2(m: np.ndarray, n: int) -> np.ndarray:
    """(N, 224, 224) classes 0..n -> (N, 112, 112): each 2 x 2 block's most common class, ties to the lower class."""
    N = len(m)
    b = m.reshape(N, HALF, 2, HALF, 2).transpose(0, 1, 3, 2, 4).reshape(N, HALF, HALF, 4)
    cnt = np.stack([(b == k).sum(-1) for k in range(n + 1)], -1)
    return cnt.argmax(-1).astype(np.uint8)


def stitch(quads: np.ndarray, shift: int = 0) -> np.ndarray:
    """(4, N, 112, 112), quadrant q at index q -> (N, 224, 224); `shift` places quadrant q at (q + shift) % 4 (control)."""
    out = np.zeros((quads.shape[1], 2 * HALF, 2 * HALF), quads.dtype)
    for q in range(4):
        r, c = divmod((q + shift) % 4, 2)
        out[:, HALF * r:HALF * (r + 1), HALF * c:HALF * (c + 1)] = quads[q]
    return out


def pb_imports():
    REPO = HERE.parents[2]
    for p in ("eo", "eo/scripts", "eo/experiments/bigearthnet", "eo/experiments/segmentation"):
        sys.path.insert(0, str(REPO / p))


def mode2_t(m, n: int):
    """mode2 on the card: (N, 224, 224) uint8 tensor -> (N, 112, 112) uint8, ties to the lower class (torch.argmax
    returns the first maximum)."""
    import torch
    import torch.nn.functional as F
    outs = []
    for s in range(0, m.shape[0], 64):                       # 64 crops at a time: the one-hot stays under 0.5 GB
        x = m[s:s + 64]
        N = x.shape[0]
        b = x.reshape(N, HALF, 2, HALF, 2).permute(0, 1, 3, 2, 4).reshape(N, HALF, HALF, 4).long()
        outs.append(F.one_hot(b, n + 1).sum(-2).argmax(-1).to(m.dtype))
    return torch.cat(outs)


def cms_t(truth, pred, scene, S: int, n: int, chunk: int = 256) -> np.ndarray:
    """Per-scene confusions (S, n, n), rows the truth, over the labelled pixels (truth > 0), on the card."""
    import torch
    out = torch.zeros(S * n * n, dtype=torch.int64, device="cuda")
    sc = torch.as_tensor(np.asarray(scene), device="cuda")
    for s in range(0, len(truth), chunk):
        t = torch.as_tensor(np.asarray(truth[s:s + chunk]), device="cuda").long()
        p = torch.as_tensor(np.asarray(pred[s:s + chunk]), device="cuda").long()
        m = t > 0
        idx = sc[s:s + chunk].view(-1, 1, 1).expand_as(t)[m] * n * n + (t[m] - 1) * n + (p[m] - 1)
        out += torch.bincount(idx, minlength=S * n * n)
    return out.view(S, n, n).cpu().numpy()


def cmd_pb(a) -> int:
    """E4 P-b in units, each its own process and resumable (the launcher skips a unit whose json exists):
    --part s2 (the S2 round trip), --part map --level L (the map ceiling at 2x for one level), --part report (CPU)."""
    out = OUT / "pb"
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "report":
        return pb_report(out)
    import torch
    import mm5b_root as MR                       # never repointed here: R5's crops are the 60% root's (read only)
    assert str(MR.TOK) == "/data/enric/data/mm5b/tok", MR.TOK
    if not a.expect_gpu:
        raise SystemExit("P-b names its card: --expect-gpu \"TITAN V\"")
    gpu = MR.expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rec = {**stamp(), "gpu": gpu, "limit": a.limit, "part": a.part}
    t0 = time.time()
    if a.part == "s2":
        rec.update(pb_s2(a, MR))
        name = "s2"
    else:
        rec.update(pb_map(a, MR, int(a.level)))
        name = f"map_L{a.level}"
    rec["seconds"] = time.time() - t0
    print(json.dumps({k: v for k, v in rec.items() if k in ("gates", "summary", "seconds")}, indent=1, default=str))
    if a.limit:
        return 0
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"wrote {out / name}.json", flush=True)
    return 0


def pb_s2(a, MR) -> dict:
    import torch
    import torch.nn.functional as F
    import mm5b_audit as MA
    pb_imports()
    import step2_contract as SC  # noqa: E402
    import decode_eo as D  # noqa: E402
    from eo.geobench import s2 as G
    from eo.terramesh_tok import contract as C, tokenizers as T
    dev = "cuda"
    tok = T.build("S2L2A", dev)
    torch.set_float32_matmul_precision("highest")            # terratorch's import sets "medium"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    excl = [G.ORDER.index(b) for b in G.MISSING]
    gate = json.loads((MR.REPORT / "gate.json").read_text())["R5"]
    r5 = gate["roundtrip"]["production"]["rmse_z_ml7"]["median"]
    _, inputs = MR.load_index()
    tr = inputs[(inputs.split == "train") & (inputs.k == 0)].reset_index(drop=True)
    pk = np.sort(np.random.default_rng(0).choice(len(tr), SC.N_RT, replace=False))
    if tr.sample_id[pk].tolist() != gate["crops"]:
        raise SystemExit("the 24 crops are not R5's")
    pk = pk[: a.limit] if a.limit else pk
    raw24, sub24 = MR.raw_crops(tr.iloc[pk], MR.Scenes())
    x24, _ = MR.physical(raw24, sub24, dev)
    rt24 = MA.per_band_rt(T, SC, D, C, tok, G._finish(x24, True, None, 1.0), x24.cpu().numpy(), G.destandardize, excl)
    gates = {"s2_plumbing_r5": {"median": rt24["overall"]["median"], "r5": r5,
                                "ok": bool(abs(rt24["overall"]["median"] - r5) <= PB_TOL)}}
    views = R.test_views()
    pos = R.positions(False, views, "all")
    rows = views.iloc[pos].reset_index(drop=True)
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(rows), PB_N, replace=False))
    qs = rng.integers(0, 4, PB_N)
    if a.limit:
        pick, qs = pick[: a.limit], qs[: a.limit]
    raw, sub = MR.raw_crops(rows.iloc[pick], MR.Scenes())

    def two_x(rw):
        q = np.stack([quadrant(rw[i], qs[i]) for i in range(len(rw))])
        x, _ = MR.physical(q, sub, dev)
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    xn, _ = MR.physical(raw, sub, dev)
    x2 = two_x(raw)
    H = MA.ALTS["ten_m_first"]
    x2c = two_x(np.ascontiguousarray(raw[:, [H.index(b) for b in MA.BANDS]]))
    rt = {}
    for name, x in (("native", xn), ("2x", x2), ("2x_ten_m_first", x2c)):
        rt[name] = MA.per_band_rt(T, SC, D, C, tok, G._finish(x, True, None, 1.0), x.cpu().numpy(), G.destandardize, excl)
    codes = {}
    for name, x in (("native", xn), ("2x", x2)):
        cs = []
        for i in range(0, len(x), 8):
            cs.append(T.encode(tok, G._finish(x[i:i + 8], True, None, 1.0)).reshape(min(8, len(x) - i), -1).cpu().numpy())
        codes[name] = np.concatenate(cs)
    h = len(codes["native"]) // 2
    novel = {"2x_vs_native_first_half": float(np.mean(~np.isin(codes["2x"][h:], codes["native"][:h]))),
             "control_native_second_vs_first_half": float(np.mean(~np.isin(codes["native"][h:], codes["native"][:h]))),
             "distinct_codes_native": int(len(np.unique(codes["native"]))), "distinct_codes_2x": int(len(np.unique(codes["2x"])))}
    ratio = rt["2x"]["overall"]["median"] / rt["native"]["overall"]["median"]
    bands10 = [list(C.BAND_ORDER["S2L2A"]).index(b) for b in MA.BANDS]
    gates["s2_control_ten_m_first_worsens"] = bool(rt["2x_ten_m_first"]["overall"]["median"] > rt["2x"]["overall"]["median"])
    s2 = {"crops": rows.view.values[pick].tolist(), "quadrants": qs.tolist(), "r5_plumbing_median": rt24["overall"]["median"],
          "median": {k: v["overall"]["median"] for k, v in rt.items()}, "ratio_2x_over_native": ratio,
          "flag_out_of_distribution": bool(ratio > PB_FLAG),
          "per_band_median": {k: {b: v["per_band_median"][i] for b, i in zip(MA.BANDS, bands10)} for k, v in rt.items()},
          "novel_codes": novel}
    return {"s2": s2, "gates": gates, "summary": {"native": s2["median"]["native"], "2x": s2["median"]["2x"], "ratio": ratio}}


def pb_map(a, MR, lv: int) -> dict:
    import torch
    import mm5b_checks as MC
    from eo.maps import frozen, palette as PAL
    from eo.maps.tokenizers import run_fixed
    mt = frozen.load(MR.ARM_12, "cuda")
    rule = mt.frozen["rule"]
    views = R.test_views()
    pos = R.positions(False, views, "all")
    N = a.limit * 8 if a.limit else len(pos)
    scene, names = R.scene_index(views, pos)
    scene = scene[:N]
    W = R.boot_weights(len(names))
    S, n = len(names), R.NCLS[lv]
    asg = MC.palette_assign(f"L{lv}")
    t = np.asarray(np.load(READ / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[:N])
    t3 = np.asarray(np.load(READ / "labels" / "truth_L3.npy", mmap_mode="r")[:N])
    lab_t = np.where(t3 > 0, t, 0).astype(np.uint8)            # the read's pixels: labelled at L3
    floor = np.asarray(np.load(READ / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")[:N])
    g3 = json.loads((READ / "gate" / "G3.json").read_text())["levels"]
    gates = {}

    def encode(labels, assign):                               # labels: a uint8 tensor on the card
        cs = []
        for s in range(0, len(labels), 32):
            x = PAL.render(labels[s:s + 32], assign, mt.input_size, PAL.UNIVERSAL)
            cs.append(run_fixed(mt.encode, x, mt.batch).reshape(len(x), -1))
        return torch.cat(cs)

    def decode(codes):                                        # codes: a tensor on the card -> uint8 tensor
        return torch.cat([MR.decode_chunk(mt, codes[s:s + 32].cpu().numpy(), asg, rule).to(torch.uint8)
                          for s in range(0, len(codes), 32)])
    fl = R.miou_stat(cms_t(lab_t, floor, scene, S, n), W)
    if not a.limit:
        gates["floor_equals_g3"] = {"floor": fl[0], "g3": g3[str(lv)]["miou_all"],
                                    "ok": bool(abs(fl[0] - g3[str(lv)]["miou_all"]) <= 1e-6)}
    # the stitch path with no tokenizer returns the truth (control: quadrants one place over); mode2_t equals mode2
    k = min(64, N)
    tq = torch.as_tensor(t[:k], device="cuda")
    qd = np.stack([mode2_t(tq[:, HALF * (q // 2):HALF * (q // 2 + 1), HALF * (q % 2):HALF * (q % 2 + 1)]
                           .repeat_interleave(2, 1).repeat_interleave(2, 2), n).cpu().numpy() for q in range(4)])
    rnd = torch.randint(0, n + 1, (k, 224, 224), device="cuda", dtype=torch.uint8, generator=torch.Generator("cuda").manual_seed(0))
    gates["stitch_identity"] = bool(np.array_equal(stitch(qd), t[:k]) and not np.array_equal(stitch(qd, 1), t[:k])
                                    and np.array_equal(mode2_t(rnd, n).cpu().numpy(), mode2(rnd.cpu().numpy(), n)))
    # this card's native encode equals the stored tokens on the first 64 crops; control: a shifted assignment
    stored = np.asarray(np.load(R.TOK / f"MAP_b4375_224_L{lv}" / "tokens.npy", mmap_mode="r")[views.view.values[pos[:k]]])
    same = float((encode(tq, asg).cpu().numpy() == stored).mean())
    wrong = float((encode(tq, MR.shifted_assignment(asg)).cpu().numpy() == stored).mean())
    gates["native_encode"] = {"match": same, "control_match": wrong, "ok": bool(same >= 0.999 and wrong < 0.9)}
    # the 2x ceiling, in chunks of 256 crops: quadrant -> nearest 2x -> encode -> decode -> 2 x 2 mode -> stitch
    m2 = np.zeros((N, 224, 224), np.uint8)
    for s in range(0, N, 256):
        tc = torch.as_tensor(t[s:s + 256], device="cuda")
        for q in range(4):
            r_, c_ = divmod(q, 2)
            up = tc[:, HALF * r_:HALF * (r_ + 1), HALF * c_:HALF * (c_ + 1)].repeat_interleave(2, 1).repeat_interleave(2, 2)
            m2[s:s + 256, HALF * r_:HALF * (r_ + 1), HALF * c_:HALF * (c_ + 1)] = mode2_t(decode(encode(up, asg)), n).cpu().numpy()
        print(f"L{lv}: {min(s + 256, N)}/{N}", flush=True)
    cm2 = cms_t(lab_t, m2, scene, S, n)
    c2 = R.miou_stat(cm2, W)
    ctl = R.miou_stat(cms_t(lab_t, np.roll(m2, 1, axis=0), scene, S, n), W)[0]
    gates["next_crop_control"] = {"miou": ctl, "ok": bool(ctl < 0.5)}
    cmf = cms_t(lab_t, floor, scene, S, n)

    def ciou(cm):
        cm = cm.sum(0).astype(np.float64)
        tp = np.diag(cm)
        return (tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)).tolist()
    if not a.limit:
        np.save(OUT / "pb" / f"ceiling2x_L{lv}.npy", m2)
    return {"level": lv, "gates": gates,
            "map": {"floor": {"point": fl[0], "ci": R.interval(fl[1])}, "ceiling_2x": {"point": c2[0], "ci": R.interval(c2[1])},
                    "minus_floor": {"point": c2[0] - fl[0], "ci": R.interval(c2[1] - fl[1])}, "control_next_crop": ctl,
                    "class_iou_floor": ciou(cmf), "class_iou_2x": ciou(cm2)},
            "summary": {"floor": fl[0], "2x": c2[0]}}


def pb_report(out: Path) -> int:
    s2r = json.loads((out / "s2.json").read_text())
    mp = {lv: json.loads((out / f"map_L{lv}.json").read_text()) for lv in R.LEVELS}
    gates = {"s2/" + k: v for k, v in s2r["gates"].items()}
    for lv in R.LEVELS:
        gates.update({f"L{lv}/{k}": v for k, v in mp[lv]["gates"].items()})
    ok = all((v["ok"] if isinstance(v, dict) else v) for v in gates.values())
    s2 = s2r["s2"]
    nv = s2["novel_codes"]
    md = ["# 6.7 E4 P-b: the 2x input through the S2 tokenizer, and the map tokenizer's ceiling at 2x", "",
          f"Units: s2 {s2r['when']} ({s2r['gpu']}, code {s2r['code_sha256'][:12]}); "
          + "; ".join(f"L{lv} {mp[lv]['when']} (code {mp[lv]['code_sha256'][:12]})" for lv in R.LEVELS)
          + f". **Every gate: {ok}.**", "",
          "## S2 round trip (rmse_z_ml7, B4's measure; 48 test crops, one quadrant each, seed 0)", "",
          f"- Median: native {s2['median']['native']:.4f}, 2x {s2['median']['2x']:.4f}: ratio {s2['ratio_2x_over_native']:.2f}; "
          f"**flag (> {PB_FLAG}): {s2['flag_out_of_distribution']}**.",
          f"- Control, 2x in the \"10 m first\" order: {s2['median']['2x_ten_m_first']:.4f}. Plumbing, R5's 24 train crops: "
          f"{s2['r5_plumbing_median']:.4f} against 0.1609.",
          f"- Codes never seen among the first half's native codes: 2x {pct(nv['2x_vs_native_first_half'])}%, against "
          f"{pct(nv['control_native_second_vs_first_half'])}% for native's second half. Distinct codes: native "
          f"{nv['distinct_codes_native']}, 2x {nv['distinct_codes_2x']}.", "",
          "| band | native | 2x | ratio |", "|---|---|---|---|"]
    for b, x in s2["per_band_median"]["native"].items():
        y = s2["per_band_median"]["2x"][b]
        md.append(f"| {b} | {x:.4f} | {y:.4f} | {y / x:.2f} |")
    md += ["", "## The map tokenizer's ceiling at 2x (all 3,389 test crops, stitched), mIoU x100 with the scene bootstrap", "",
           "| level | floor (native) | 2x | 2x - floor | control (next crop) |", "|---|---|---|---|---|"]
    for lv in R.LEVELS:
        r_ = mp[lv]["map"]
        md.append(f"| L{lv} | {pct(r_['floor']['point'])} | {pct(r_['ceiling_2x']['point'])} "
                  f"[{pct(r_['ceiling_2x']['ci'][0])}, {pct(r_['ceiling_2x']['ci'][1])}] | "
                  f"{100 * r_['minus_floor']['point']:+.2f} [{100 * r_['minus_floor']['ci'][0]:+.2f}, "
                  f"{100 * r_['minus_floor']['ci'][1]:+.2f}] | {pct(r_['control_next_crop'])} |")
    md += ["", "| L3 class | floor | 2x |", "|---|---|---|"]
    md += [f"| {nm} | {pct(x)} | {pct(y)} |" for nm, x, y in
           zip(NAMES[3], mp[3]["map"]["class_iou_floor"], mp[3]["map"]["class_iou_2x"])]
    md += ["", "## Gates", "", "```", json.dumps(gates, indent=1), "```"]
    (out / "pb.json").write_text(json.dumps({"ok": ok, "gates": gates, "s2": s2r, "maps": mp}, indent=1, default=str))
    (out / "pb.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'pb.md'}; every gate {ok}", flush=True)
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("e4pa", "e2pre", "e3"):
        sub.add_parser(name)
    p = sub.add_parser("pb")
    p.add_argument("--part", required=True, choices=("s2", "map", "report"))
    p.add_argument("--level", type=int, choices=(1, 2, 3))
    p.add_argument("--expect-gpu", default="")
    p.add_argument("--limit", type=int, default=0, help="a test: N S2 crops and 8N map crops; nothing written")
    p = sub.add_parser("e1a")
    p.add_argument("--crops", type=int, default=0, help="the first N crops only (a test; no gate)")
    a = ap.parse_args()
    return {"e4pa": cmd_e4pa, "e1a": cmd_e1a, "e2pre": cmd_e2pre, "e3": cmd_e3, "pb": cmd_pb}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
