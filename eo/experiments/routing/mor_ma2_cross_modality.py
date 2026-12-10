"""Paper C, MoR analyses, M-A2: does a patch's depth move together across modalities (direct), against (inverse), or
neither, and is that reproducible across seeds and saves? (`.venv`, CPU only.)

Written 2026-12-10 23:01 CET, before any of its numbers. Its rule is the plan's (docs plans/paper_c_mor_analyses.md,
M-A2, revised 10 Dec 14:13), restated here; where the plan leaves a detail open, the choice below was fixed before
running.

DATA. M-A1's router-only captures of A42 and A43 on E1 (4,416 held-out val_clean nc rows, single-date, five image
blocks per row in a random order, each 196 patches, 14 x 14): `captures/<run>/checkpoint-<N>/<prec>/router.npz`, all
ten saves, fp32 (GTX Titan X) and fp16 (TITAN V). R42's depths are Read-1's at checkpoint-3300
(`/data/enric/reports/mor_mix/read1/e1_<prec>/e1_R42/`): M-A1 showed they are the same draw at every save, so one
array is R42 at every save. R43's are identical to R42's and add nothing.

FRAMES. Input frame (primary): the depth of the position whose input token is patch j. Label frame (beside): the
depth of the position that predicts patch j.

TWO LEVELS, per pair of the five slots (S2L2A, S1 = S1GRD or S1RTC, DEM, NDVI, LULC; 10 pairs):
  * patch: the pooled Pearson r of the two blocks' depths at the same patch, each centred on its block's mean (Q0a).
    Null: b's 14 x 14 map rolled by a random non-zero torus shift per row, 20 draws (mean and SD reported).
  * scene: the r, across rows, of the two blocks' mean depths, each centred within its stratum, pooled over strata.
    A stratum is the row's modality order (the five image modality ids in the order they appear, S1GRD and S1RTC
    told apart). Strata with fewer than 5 rows are dropped and their count reported. Null: b's block means
    permuted within each stratum, 200 draws.
TWO MEASURES, read by the same rule: raw depth (1, 2, 3; primary, gives the verdict) and "deeper than 1" (the
indicator depth >= 2; beside it, because precision moves tokens between depths 2 and 3 and hardly ever across 1).

PLANTED CONTROL (each pair, level, measure, run, save, precision). The two value sets as the statistic sees them
(block-centred patch values; stratum-centred block means) are standardised to mean 0 and variance 1, pooled. A
random half of b's values is replaced by a's, and r(a, planted b) must read > 0.3 (expected 0.5 + r/2).

RULE. For each pair, level, measure and frame, read r at checkpoints 990, 1980 and 3300, fp32, on A42 and A43 (six
values):
  * direct strong: all six >= +0.30;  direct weak: all six >= +0.05 and not strong;
  * inverse strong / weak: the same bars with r negative;
  * none: all six |r| < 0.05;
  * unstable: anything else.
  * VOID (no verdict): patch level if R42's r has |r| >= 0.01, scene level if |r| >= 0.05; either level if any of the
    six planted controls reads <= 0.3, or any r is undefined (a block with no variance anywhere).
fp16 gets its verdict by the same rule (R42 at fp16). All ten saves are shown beside the verdict.

PREDICTION (a signal, not a criterion): patch level, S2L2A-NDVI direct and weak on A42, unstable on A43, every other
pair none. Scene level, DEM-NDVI and DEM-LULC negative on both seeds at 3300; none for 990 and 1980.

TASK EXTENSION (takeaway 5). On PASTIS (the mixture's PASTIS-7: seven S2L2A dates), CloudSen12 (one S2L2A crop) and
KuroSiwo (DEM, then three S1GRD: pre 1, pre 2, post), whose maps are 196 tokens aligned with the inputs' 14 x 14
cells: the patch-level r between the map block's depth at cell j and a source block's depth at cell j, from M-A1's
task captures (`tasks_<set>.npz`; 990, 1980, 3300; fp32 and fp16). Sources are read one role at a time: PASTIS's
seven dates pooled as one role (each date block paired with the row's map), and the last date alone beside it;
CloudSen12's S2L2A; KuroSiwo's DEM, pre 1, pre 2 and post, each its own role. Same torus null, planted control and
rule. No random-router null exists for these sets (M-A1 captured the learned routers only), so the void rule there
is the planted control and undefined r alone, and that is reported. Prediction: none, on every source role.

Outputs: /data/enric/reports/paper_c/mor_meeting/ma2/{ma2.json, verdicts.md, figs/*.png}.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import groupby
from pathlib import Path

import numpy as np

CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma2")
SAVES = [330 * k for k in range(1, 11)]
VERDICT_SAVES = (990, 1980, 3300)
SEEDS = ("A42", "A43")
PRECS = ("fp32", "fp16")
FRAMES = ("input", "label")
MEASURES = ("depth", "deeper1")
SLOTS = ["S2L2A", "S1", "DEM", "NDVI", "LULC"]
MOD2SLOT = {1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4}
PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 5)]
N_TORUS, N_PERM, MIN_STRATUM = 20, 200, 5
BAR = {"patch": 0.01, "scene": 0.05}
STRONG, WEAK, PLANT_BAR = 0.30, 0.05, 0.3
TASK_SAVES = (990, 1980, 3300)
TASK_SETS = ("pastis", "cloudsen12", "kurosiwo")


# ---------------------------------------------------------------- statistics
def pooled_r(x, y):
    x = x.ravel(); y = y.ravel()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def torus_shift(maps, rng):
    """maps [R, 196] -> each row's 14 x 14 map rolled by a random non-zero (dy, dx)."""
    R = maps.shape[0]
    k = rng.integers(1, 196, size=R)
    dy, dx = (k // 14)[:, None], (k % 14)[:, None]
    j = np.arange(196)[None, :]
    src = ((j // 14 + dy) % 14) * 14 + ((j % 14 + dx) % 14)
    return np.take_along_axis(maps, src, axis=1)


def planted(a, b, rng):
    """Standardise a and b (pooled; both are already centred), put a's values on a random half of b's, read r."""
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return float("nan")
    za, zb = a / sa, b / sb
    pb = zb.copy()
    m = rng.random(pb.shape) < 0.5
    pb[m] = za[m]
    return pooled_r(za, pb)


def patch_stats(va, vb, rng, nulls: bool):
    """va, vb [R, 196] values at the same patch -> r, torus null, planted."""
    ca = va - va.mean(-1, keepdims=True)
    cb = vb - vb.mean(-1, keepdims=True)
    out = {"r": pooled_r(ca, cb), "planted": planted(ca, cb, rng)}
    if nulls:
        nl = [pooled_r(ca, torus_shift(cb, rng)) for _ in range(N_TORUS)]
        out |= {"null_mean": float(np.mean(nl)), "null_sd": float(np.std(nl))}
    return out


def stratum_centre(m, strata):
    out = np.empty_like(m)
    for s in np.unique(strata):
        k = strata == s
        out[k] = m[k] - m[k].mean()
    return out


def scene_stats(ma, mb, strata, keep, rng, nulls: bool):
    """ma, mb [R] block means; strata [R] ids; keep [R] rows in strata of >= MIN_STRATUM rows."""
    st = strata[keep]
    ca, cb = stratum_centre(ma[keep], st), stratum_centre(mb[keep], st)
    out = {"r": pooled_r(ca, cb), "planted": planted(ca, cb, rng)}
    if nulls:
        base = np.argsort(st, kind="stable")  # rows grouped by stratum
        nl = []
        for _ in range(N_PERM):
            shuf = np.lexsort((rng.random(st.size), st))  # same grouping, random order within each stratum
            pb = np.empty_like(cb)
            pb[base] = cb[shuf]
            nl.append(pooled_r(ca, pb))
        out |= {"null_mean": float(np.mean(nl)), "null_sd": float(np.std(nl))}
    return out


# ---------------------------------------------------------------- E1
def e1_blocks(depth, mods):
    """depth, mods [R, L] -> depth per row, slot and patch [R, 5, 196] in that frame, and each row's order."""
    R = depth.shape[0]
    idx = np.full((R, 5, 196), -1, dtype=np.int64)
    order = np.zeros((R, 5), dtype=np.int64)
    for r in range(R):
        m = mods[r]
        first = []
        for mod, slot in MOD2SLOT.items():
            pos = np.flatnonzero(m == mod)
            if pos.size == 0:
                continue
            assert pos.size == 196 and np.all(np.diff(pos) == 1), (r, mod, pos.size)
            idx[r, slot] = pos
            first.append((pos[0], mod))
        assert len(first) == 5, r
        order[r] = [mod for _, mod in sorted(first)]
    assert (idx >= 0).all()
    d = np.take_along_axis(depth, idx.reshape(R, -1), axis=1).reshape(R, 5, 196)
    return d.astype(np.float64), order


def load_e1(run, ckpt, prec):
    if run == "R42":
        z = np.load(READ1 / f"e1_{prec}" / "e1_R42" / "checkpoint-3300" / "tokens_router.npz")
    else:
        z = np.load(CAP / run / f"checkpoint-{ckpt}" / prec / "router.npz")
    return {k: z[k] for k in ("depth", "input_mod", "label_mod")}


def measure(d, which):
    return d if which == "depth" else (d >= 2).astype(np.float64)


def e1_unit(run, ckpt, prec, rng, nulls, strata_ref):
    z = load_e1(run, ckpt, prec)
    res = {}
    for frame in FRAMES:
        d, order = e1_blocks(z["depth"], z["input_mod" if frame == "input" else "label_mod"])
        if frame == "input":
            sid = np.unique(order, axis=0, return_inverse=True)[1].ravel()
            cnt = np.bincount(sid)
            keep = cnt[sid] >= MIN_STRATUM
            if strata_ref.get("sid") is None:
                strata_ref |= {"sid": sid, "keep": keep, "n_strata": int(len(cnt)),
                               "n_dropped_strata": int((cnt < MIN_STRATUM).sum()),
                               "rows_dropped": int((~keep).sum()), "rows_kept": int(keep.sum())}
            assert np.array_equal(sid, strata_ref["sid"]), "the rows' modality orders differ between captures"
        sid, keep = strata_ref["sid"], strata_ref["keep"]
        res[frame] = {}
        for ms in MEASURES:
            v = measure(d, ms)
            res[frame][ms] = {}
            for a, b in PAIRS:
                res[frame][ms][f"{SLOTS[a]}|{SLOTS[b]}"] = {
                    "patch": patch_stats(v[:, a], v[:, b], rng, nulls),
                    "scene": scene_stats(v[:, a].mean(-1), v[:, b].mean(-1), sid, keep, rng, nulls),
                }
    return res


# ---------------------------------------------------------------- tasks
def task_blocks(z):
    """-> per row: the map's input positions (196) and each source block's, from the input modality ids.
    Rows are read micro-batch by micro-batch from `shapes`."""
    rows = []
    off = 0
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        m = z["modality_ids"][off:off + n].reshape(B, L)
        d = z["depth"][off:off + n].reshape(B, L)
        for r in range(B):
            runs, p = [], 0
            for k, g in groupby(m[r].tolist()):
                ln = len(list(g))
                if k != 0 and ln >= 2:
                    assert ln == 196, (k, ln)
                    runs.append((k, p))
                p += ln
            rows.append((d[r], runs))
        off += n
    assert off == z["depth"].size
    return rows


def task_pairs(set_name, rows, frame):
    """-> {role: (map depths [n, 196], source depths [n, 196])} for the set's source roles."""
    sh = 0 if frame == "input" else -1  # label frame: the position that predicts the cell
    acc = {}
    for d, runs in rows:
        mp = [p for k, p in runs if k == 10]
        src = [(k, p) for k, p in runs if k != 10]
        assert len(mp) == 1, runs
        mdep = d[mp[0] + sh: mp[0] + sh + 196]
        if set_name == "pastis":
            assert [k for k, _ in src] == [1] * 7, src
            roles = [("dates_pooled", p) for _, p in src] + [("last_date", src[-1][1])]
        elif set_name == "cloudsen12":
            assert [k for k, _ in src] == [1], src
            roles = [("S2L2A", src[0][1])]
        else:
            assert [k for k, _ in src] == [4, 2, 2, 2], src
            roles = list(zip(("DEM", "S1_pre1", "S1_pre2", "S1_post"), [p for _, p in src]))
        for role, p in roles:
            acc.setdefault(role, ([], []))
            acc[role][0].append(mdep)
            acc[role][1].append(d[p + sh: p + sh + 196])
    return {k: (np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)) for k, (a, b) in acc.items()}


def task_unit(run, ckpt, prec, rng):
    res = {}
    for s in TASK_SETS:
        z = np.load(CAP / run / f"checkpoint-{ckpt}" / prec / f"tasks_{s}.npz")
        rows = task_blocks(z)
        res[s] = {"rows": len(rows)}
        for frame in FRAMES:
            res[s][frame] = {}
            for role, (mp, sr) in task_pairs(s, rows, frame).items():
                res[s][frame][role] = {ms: patch_stats(measure(mp, ms), measure(sr, ms), rng, True)
                                       for ms in MEASURES}
                res[s][frame][role]["n_pairs"] = int(mp.shape[0])
    return res


# ---------------------------------------------------------------- the rule
def verdict(vals, plants, r_null, bar):
    """vals, plants: the six (seed x save) r and planted r; r_null: R42's r or None (not available)."""
    vals = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(vals).all():
        return "void (r undefined)"
    if not (np.asarray(plants) > PLANT_BAR).all():
        return "void (planted control)"
    if r_null is not None and not (abs(r_null) < bar):
        return "void (random router)"
    if (vals >= STRONG).all():
        return "direct strong"
    if (vals >= WEAK).all():
        return "direct weak"
    if (vals <= -STRONG).all():
        return "inverse strong"
    if (vals <= -WEAK).all():
        return "inverse weak"
    if (np.abs(vals) < WEAK).all():
        return "none"
    return "unstable"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()
    strata = {}
    e1 = {}
    for run in SEEDS:
        e1[run] = {}
        for ckpt in SAVES:
            e1[run][ckpt] = {p: e1_unit(run, ckpt, p, rng, ckpt in VERDICT_SAVES, strata) for p in PRECS}
            print(run, ckpt, round(time.time() - t0), "s", flush=True)
    e1["R42"] = {"all": {p: e1_unit("R42", 3300, p, rng, True, strata) for p in PRECS}}
    tasks = {run: {ckpt: {p: task_unit(run, ckpt, p, rng) for p in PRECS} for ckpt in TASK_SAVES} for run in SEEDS}
    print("tasks", round(time.time() - t0), "s", flush=True)

    verdicts = {"e1": {}, "tasks": {}}
    for prec in PRECS:
        for frame in FRAMES:
            for ms in MEASURES:
                for a, b in PAIRS:
                    pair = f"{SLOTS[a]}|{SLOTS[b]}"
                    for lvl in ("patch", "scene"):
                        cells = [e1[run][c][prec][frame][ms][pair][lvl] for run in SEEDS for c in VERDICT_SAVES]
                        rn = e1["R42"]["all"][prec][frame][ms][pair][lvl]["r"]
                        v = verdict([c["r"] for c in cells], [c["planted"] for c in cells], rn, BAR[lvl])
                        verdicts["e1"][f"{prec}|{frame}|{ms}|{lvl}|{pair}"] = {
                            "verdict": v, "r": {f"{run}@{c}": round(e1[run][c][prec][frame][ms][pair][lvl]["r"], 4)
                                                for run in SEEDS for c in VERDICT_SAVES},
                            "r_R42": round(rn, 4)}
                for s in TASK_SETS:
                    for role in tasks["A42"][990][prec][s][frame]:
                        if role in ("rows",):
                            continue
                        cells = [tasks[run][c][prec][s][frame][role][ms] for run in SEEDS for c in TASK_SAVES]
                        v = verdict([c["r"] for c in cells], [c["planted"] for c in cells], None, BAR["patch"])
                        verdicts["tasks"][f"{prec}|{frame}|{ms}|{s}|{role}"] = {
                            "verdict": v, "r": {f"{run}@{c}": round(tasks[run][c][prec][s][frame][role][ms]["r"], 4)
                                                for run in SEEDS for c in TASK_SAVES}}
    meta = {"written": "2026-12-10 23:01 CET", "ran": time.strftime("%F %T"), "seconds": round(time.time() - t0),
            "strata": {k: v for k, v in strata.items() if k not in ("sid", "keep")}}
    (OUT / "ma2.json").write_text(json.dumps({"meta": meta, "verdicts": verdicts, "e1": e1, "tasks": tasks},
                                             indent=1, default=float) + "\n")
    lines = [f"# M-A2 verdicts ({meta['ran']})", "", f"strata: {meta['strata']}", ""]
    for part in ("e1", "tasks"):
        lines.append(f"## {part}")
        for k, v in verdicts[part].items():
            lines.append(f"- {k}: **{v['verdict']}**  {v['r']}" + (f"  R42 {v['r_R42']}" if "r_R42" in v else ""))
        lines.append("")
    (OUT / "verdicts.md").write_text("\n".join(lines))
    print("wrote", OUT, round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.exit(main())
