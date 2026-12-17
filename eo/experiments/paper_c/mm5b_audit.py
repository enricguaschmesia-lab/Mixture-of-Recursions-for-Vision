#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy; meeting of 16 Dec, point 6), 6.1: the audit.
Plan: docs/plans/paper_c_mm5b_accuracy.md, 6.1 and "6.1 revised before any audit number" (16 Dec, 15:11). Every check
has a control that must fail; the rules below are the plan's, written before any number of this script.

    python eo/experiments/paper_c/mm5b_audit.py a2                     # A2 exposure                    (.venv, CPU)
    python eo/experiments/paper_c/mm5b_audit.py terramesh              # B2's calibration on TerraMesh  (mor, CPU)
    python eo/experiments/paper_c/mm5b_audit.py scan [--workers 2]     # one pass over the 136 scenes    (mor, CPU)
    python eo/experiments/paper_c/mm5b_audit.py data                   # A3, B1, B2, B3, B8 from the scan (mor, CPU)
    python eo/experiments/paper_c/mm5b_audit.py scoring                # B5, B6 on step 7's decodes      (.venv, CPU)
    python eo/experiments/paper_c/mm5b_audit.py void                   # B7, the void the model writes   (a2seg, CPU)
    python eo/experiments/paper_c/mm5b_audit.py cells                  # the map-token cells over void    (mor, CPU)
    python eo/experiments/paper_c/mm5b_audit.py classes                # 6.2's report: pixels per class   (mor, CPU)
    python eo/experiments/paper_c/mm5b_audit.py b4 --expect-gpu "GTX TITAN X"   # B4 (a2seg, GPU; on Enric's go only)

Reads: MM-5B's release (/data/enric/data/mm5b/download), its 60% root (/data/enric/data/mm5b/tok, read-only), step 7's
frozen script, decodes and codes (/data/enric/reports/paper_c/consistency/step7, read-only), TerraMesh val; `classes`
also the 5% root (/data/enric/data/mm5b_r5/mm5b/tok, read-only).
Writes only /data/enric/reports/paper_c/consistency/audit6/, and `classes` (6.2's report) step6/root/classes.*.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
import mm5b_checks as MC  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/consistency/audit6")
STEP7 = Path("/data/enric/reports/paper_c/consistency/step7")
FROZEN_SCRIPT = STEP7 / "code/eo/experiments/paper_c/consistency_step4.py"
FROZEN_SHA = "73a802ef"
TM_VAL = Path("/data/enric/data/TerraMesh/val")
CEILING = Path("/data/enric/reports/paper_c/mm5b/ceiling.json")
OFFSET = 1000.0                          # 1.1: every scene of the release carries ESA's +1000 DN
NB = 20001                               # AUC bins on [-1, 1] at 1e-4 (ties within a bin count half)
NB1 = 2001                               # B1's median bins at 1e-3
R = 6                                    # B3's offsets: -R .. R px on each axis
MIN_SIDE = 2000                          # B3: sampled pixels each side of a test
BANDS = MC.BANDS
#: B2's hypotheses: under H, the stored channel j holds band H[j].
ALTS = {"assumed": BANDS,
        "ten_m_first": ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12"),
        "B08_B8A": ("B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B08", "B11", "B12"),
        "B11_B12": ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B12", "B11"),
        "reversed": tuple(reversed(BANDS))}
TEN_M = ("B02", "B03", "B04", "B08")
#: B2 (a): (lower, higher) in a class mean; forest on TerraMesh's trees, water (lake and river) on its water.
ORDERINGS = {"forest": [("B04", "B05"), ("B05", "B06"), ("B06", "B07"), ("B04", "B08"), ("B04", "B8A"), ("B12", "B11")],
             "water": [("B08", "B04"), ("B8A", "B04"), ("B11", "B04"), ("B12", "B04")]}
#: B2's classes: MM-5B's L3 ids, and TerraMesh's LULC (eo.maps.palette.LULC_NAMES: 1 water, 2 trees, 4 crops, 5 built)
CLASSES_B2 = {"forest": (3,), "other_field": (2,), "water": (6, 7), "urban_residential": (10,)}
TM_CLASS = {"forest": 2, "other_field": 4, "water": 1, "urban_residential": 5}
MIN_CLASS_PX = 200
#: B1 (i): the release's class lists (mask2RGB_{18,9,4}.py, in mask order 1..n) and our reading of each.
TRANSLATION = {
    "L3": {"Paddy field": "paddy field", "Other Field": "other field", "Forest": "forest",
           "Natural meadow": "natural meadow", "Artificial meadow": "artificial meadow", "River": "river",
           "Lake": "lake", "Pond": "pond", "Factory-Storage-Shopping malls": "factory/storage/commercial",
           "Urban residential": "urban residential", "Rural residential": "rural residential", "Stadium": "stadium",
           "Park Square": "park/square", "Road": "road", "Overpass": "overpass", "Railway station": "railway station",
           "Airport": "airport", "Bare land": "bare land"},
    # 耕地 cultivated land; 林地 forest land; 草地 grassland; 水体 water body; 仓储工矿商业地，大面积的那种 warehousing,
    # industrial-mining and commercial land, the large-area kind; 住宅用地 residential land; 公共设施 public facilities;
    # 交通设施 transport facilities; 裸地 bare land
    "L2": {"耕地": "cropland", "林地": "forest", "草地": "grassland", "水体": "water",
           "仓储工矿商业地，大面积的那种": "industrial/commercial", "住宅用地": "residential", "公共设施": "public facilities",
           "交通设施": "transport", "裸地": "bare land"},
    # 植被 vegetation; 水体 water body; 人造地表 artificial (man-made) surface; 裸地 bare land
    "L1": {"植被": "vegetation", "水体": "water", "人造地表": "man-made", "裸地": "bare land"},
}
RELEASE_LISTS = {"L3": "mask2RGB_18.py", "L2": "mask2RGB_9.py", "L1": "mask2RGB_4.py"}


# ------------------------------------------------------------------------------------------------------- helpers
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def write(name: str, rec: dict, md: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = sha256(Path(__file__))
    rec["written"] = now()
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def index_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), clipped to [-1, 1]; a sum below 1 DN is taken as 1 (dark pixels after the offset)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    den = a + b
    return np.clip((a - b) / np.where(den > 1.0, den, 1.0), -1.0, 1.0)


def bins_of(s: np.ndarray, nb: int = NB) -> np.ndarray:
    return np.clip(np.rint((s + 1.0) * ((nb - 1) / 2.0)), 0, nb - 1).astype(np.int64)


def auc_hist(hp: np.ndarray, hn: np.ndarray) -> float:
    """P(score_pos > score_neg) + P(equal) / 2 from two histograms over the same bins."""
    hp = hp.astype(np.float64)
    hn = hn.astype(np.float64)
    n_p, n_n = hp.sum(), hn.sum()
    if n_p == 0 or n_n == 0:
        return float("nan")
    below = np.cumsum(hn) - hn
    return float((hp * (below + 0.5 * hn)).sum() / (n_p * n_n))


def median_hist(h: np.ndarray, nb: int) -> float:
    if h.sum() == 0:
        return float("nan")
    c = np.cumsum(h)
    i = int(np.searchsorted(c, c[-1] / 2.0))
    return -1.0 + 2.0 * i / (nb - 1)


def scene_parts() -> dict:
    """Every release scene -> its role in the 60% root: train, selection, val or conflict (mm5b_root.parts)."""
    import mm5b_root as MR
    P = MR.parts()
    out = {}
    for s in P["release"]["train"] + P["release"]["val"]:
        out[s] = ("conflict" if s in P["conflicts"] else "val" if s in P["release"]["val"]
                  else "selection" if s in P["selection_13"] else "train")
    assert sum(v == "train" for v in out.values()) == 86 and sum(v == "selection" for v in out.values()) == 15
    assert sum(v == "val" for v in out.values()) == 29 and sum(v == "conflict" for v in out.values()) == 6
    return out


# ============================================================================================ A2: exposure (.venv)
def cmd_a2(a) -> int:
    import pandas as pd
    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as M
    lay = MV.for_total(85680)
    runs = {"s42": Path("/data/enric/runs/pretrain/a2_seg/mm5bs_s42_20261212_1020"),
            "s43": Path("/data/enric/runs/pretrain/a2_seg/mm5bs_s43_20261212_1020")}
    hfull = {42: Path("/data/enric/runs/pretrain/paper_c/hfull_s42_20261212_1514"),
             43: Path("/data/enric/runs/pretrain/paper_c/hfull_s43_20261212_1514")}
    views = pd.read_parquet(MC.ROOT / "tok" / "views.parquet")
    tr = views[views.split == "train"]
    lab_px = (tr[tr.k == 0].set_index("sample_idx").labelled * 224 * 224)         # per crop, labelled pixels
    rec = {"rule": "plan 6.1 revised (16 Dec 15:11), A2", "runs": {}}
    md = ["# Step 6, 6.1 A2: exposure (the specialist S and H-full)", ""]

    def check_epoch(order: np.ndarray, samples: np.ndarray, size: int) -> dict:
        u = np.unique(order)
        return {"served": int(len(order)), "distinct": int(len(u)), "once": bool(len(u) == len(order)),
                "size_ok": bool(len(order) == size), "subset": bool(np.isin(u, samples).all())}

    for seed in (42, 43):
        tag = f"s{seed}"
        sel = json.loads((runs[tag] / "select41.json").read_text())
        E_s = int(sel["global_step"]) // int(sel["steps_per_epoch"])
        assert E_s * int(sel["steps_per_epoch"]) == int(sel["global_step"]), sel["global_step"]
        hf = json.loads((hfull[seed] / "temporal_data.json").read_text())["thread1"]["tasks"]["mm5b"]["exposure"]
        spec = M.MM5BSpec(split="train", root=Path("/data/enric/data"), base_vocab=lay.base_vocab,
                          map_layout=lay.name, fmt="mix")
        ds = M.MM5BDataset(spec, max_length=792, seed=seed, batch=32)
        n_crops, size = len(ds.samples), len(ds)
        E_h = int(hf) // size
        assert E_h * size == int(hf), (hf, size)
        E = max(E_s, E_h)
        served = {int(s): 0 for s in ds.samples}
        served_h = {int(s): 0 for s in ds.samples}
        views_seen = {int(s): set() for s in ds.samples}
        fmt_counts: dict = {}
        epochs_ok, bad = True, []
        lab_s = lab_h = 0.0
        l3_first_s = l3_any_s = 0
        for e in range(E):
            order = ds.order(e)
            ce = check_epoch(order, ds.samples, size)
            if not (ce["once"] and ce["size_ok"] and ce["subset"]):
                epochs_ok = False
                bad.append(e)
            for s in order:
                served[int(s)] += 1 if e < E_s else 0
                served_h[int(s)] += 1 if e < E_h else 0
                if e < E_s:
                    views_seen[int(s)].add(ds.draw_view(int(s), e))
            ep_lab = float(lab_px.loc[order].sum())
            if e < E_s:
                lab_s += ep_lab
            lab_h += ep_lab
            if e < E_s:
                d = ds._epoch_deal(e)[0]
                names, cnt = np.unique(d, return_counts=True)
                for nm, c in zip(names, cnt):
                    fmt = M.SLOTS[int(nm)][1]
                    fmt_counts[fmt] = fmt_counts.get(fmt, 0) + int(c)
        for fmt, c in fmt_counts.items():
            if "3" in fmt:
                l3_any_s += c
                if fmt.startswith("3"):
                    l3_first_s += c
        cnt = np.array(list(served.values()))
        nviews = np.array([len(v) for v in views_seen.values()])
        # controls: one crop doubled in an epoch; an epoch cut to 5,279
        o0 = ds.order(0).copy()
        dbl = o0.copy()
        dbl[1] = dbl[0]
        c_dbl = check_epoch(dbl, ds.samples, size)
        c_cut = check_epoch(o0[:-1], ds.samples, size)
        r = {"specialist_epochs": E_s, "specialist_examples": E_s * size, "hfull_exposure": int(hf), "hfull_epochs": E_h,
             "crops": n_crops, "epoch_size": size, "every_epoch_ok": epochs_ok, "bad_epochs": bad,
             "never_served": int((cnt == 0).sum()),
             "never_served_hfull": int((np.array(list(served_h.values())) == 0).sum()), "served_min": int(cnt.min()), "served_median": float(np.median(cnt)),
             "served_max": int(cnt.max()), "views_min": int(nviews.min()), "views_median": float(np.median(nviews)),
             "views_max": int(nviews.max()), "format_examples": fmt_counts,
             "l3_written_examples": l3_any_s, "l3_written_first_examples": l3_first_s,
             "l3_first_share": l3_first_s / (E_s * size),
             "labelled_pixel_views_specialist": lab_s, "labelled_pixel_views_hfull": lab_h,
             "pixel_views_specialist": E_s * size * 224 * 224,
             "control_doubled_fails": not (c_dbl["once"] and c_dbl["size_ok"]),
             "control_cut_fails": not (c_cut["once"] and c_cut["size_ok"])}
        r["passes"] = bool(epochs_ok and r["never_served"] == 0 and r["never_served_hfull"] == 0)
        r["controls_fail"] = bool(r["control_doubled_fails"] and r["control_cut_fails"])
        rec["runs"][tag] = r
        md += [f"## seed {seed}", "",
               f"- S kept epoch {E_s} ({E_s * size:,} examples); H-full's MM-5B exposure {int(hf):,} = {E_h} epochs.",
               f"- Every epoch serves each crop at most once and exactly {size:,} of {n_crops:,}: {epochs_ok}"
               f" (epochs checked: {E}). Never served: over S's run {r['never_served']}, over H-full's "
               f"{r['never_served_hfull']}.",
               f"- Epochs served per crop over S's run: min {r['served_min']}, median {r['served_median']:.0f}, max "
               f"{r['served_max']}; distinct views drawn of 8: min {r['views_min']}, median {r['views_median']:.0f}, "
               f"max {r['views_max']}.",
               f"- Examples per format (S): " + ", ".join(f"{k} {v:,}" for k, v in sorted(fmt_counts.items(), key=lambda kv: (len(kv[0]), kv[0]))),
               f"- L3 written in {l3_any_s:,} examples ({l3_any_s / (E_s * size):.3f}); first, with no level given, in "
               f"{l3_first_s:,} ({r['l3_first_share']:.3f}).",
               f"- Labelled pixel-views: S {lab_s:.4g}, H-full {lab_h:.4g}; pixel-views S {r['pixel_views_specialist']:.4g}.",
               f"- Controls: one crop doubled fails {r['control_doubled_fails']}; cut to {size - 1:,} fails "
               f"{r['control_cut_fails']}.", f"- **Passes: {r['passes']}; controls fail: {r['controls_fail']}.**", ""]
    hie = {"iterations": 80000, "batch": 8, "patch_iterations": 640000, "patches": 2370,
           "labelled_px_in_patches": 345112310, "epochs": 640000 / 2370,
           "pixel_views": 640000 * 512 * 512, "labelled_pixel_views": 640000 * 345112310 / 2370}
    rec["hierars"] = hie
    s43 = rec["runs"]["s43"]
    md += ["## Beside it: HieraRS (§V-A, §V-B: batch 8 × 80k iterations, 2,370 patches of 512 px at ≥ 5%)", "",
           f"- {hie['patch_iterations']:,} patch-iterations, {hie['epochs']:.0f} epochs; pixel-views {hie['pixel_views']:.4g}, "
           f"labelled {hie['labelled_pixel_views']:.4g} (if patches are drawn uniformly).",
           f"- Ours, S s43 (39 epochs): pixel-views {s43['pixel_views_specialist']:.4g} "
           f"({s43['pixel_views_specialist'] / hie['pixel_views']:.3f} of HieraRS's), labelled "
           f"{s43['labelled_pixel_views_specialist']:.4g} ({s43['labelled_pixel_views_specialist'] / hie['labelled_pixel_views']:.3f}).",
           f"- L3 is written in {s43['l3_written_examples'] / s43['specialist_examples']:.2f} of our examples, and from the "
           f"input alone in {s43['l3_first_share']:.2f}.", ""]
    rec["passes"] = all(r["passes"] for r in rec["runs"].values())
    rec["controls_fail"] = all(r["controls_fail"] for r in rec["runs"].values())
    md.insert(2, f"**A2: passes {rec['passes']}; every control fails {rec['controls_fail']}.** Rule: in every epoch "
                 f"each crop at most once and exactly 5,280 served; over the run, no crop unserved.")
    md.insert(3, "")
    write("a2", rec, md)
    return 0 if rec["passes"] and rec["controls_fail"] else 1


# =================================================================================== B2's calibration (mor, CPU)
def gamma_ratio(x: np.ndarray, valid: np.ndarray) -> float:
    """gamma(1) / gamma(2): mean squared difference of pixels 1 px apart over 2 px apart, rows and columns, valid
    pairs only. Lower where a band was upsampled."""
    g = []
    for lag in (1, 2):
        vr = valid[:, :-lag] & valid[:, lag:]
        vc = valid[:-lag, :] & valid[lag:, :]
        dr = (x[:, lag:] - x[:, :-lag])[vr].astype(np.float64)
        dc = (x[lag:, :] - x[:-lag, :])[vc].astype(np.float64)
        g.append(((dr ** 2).sum() + (dc ** 2).sum()) / max(int(vr.sum() + vc.sum()), 1))
    return float(g[0] / g[1]) if g[1] > 0 else float("nan")


def orderings_hold(mean_by_band: dict, cls: str) -> dict:
    return {f"{lo}<{hi}": bool(mean_by_band[lo] < mean_by_band[hi]) for lo, hi in ORDERINGS[cls]}


def cmd_terramesh(a) -> int:
    import pandas as pd
    from scipy.ndimage import binary_erosion
    for p in (REPO / "eo", REPO / "eo/scripts"):
        sys.path.insert(0, str(p))
    import decode_eo as DE  # noqa: E402
    from terramesh_tok import contract as C  # noqa: E402
    order12 = list(C.BAND_ORDER["S2L2A"])
    ix = [order12.index(b) for b in BANDS]
    tidx = pd.read_parquet(TM_VAL / "tok_index.parquet")
    rng = np.random.default_rng(0)
    shards = []
    for corpus in sorted(tidx.corpus.unique()):
        sh = sorted(tidx[tidx.corpus == corpus].source_shard.unique())
        take = np.linspace(0, len(sh) - 1, num=min(5, len(sh))).round().astype(int)
        shards += [sh[i] for i in sorted(set(take))]
    rows = []
    for sh in shards:
        r = tidx[tidx.source_shard == sh].row.values
        rows += sorted(rng.choice(r, min(a.per_shard, len(r)), replace=False).tolist())
    rows = np.asarray(rows)
    t0 = time.time()
    s2 = DE.read_rasters("S2L2A", rows, token_set="clean")
    lc = DE.read_rasters("LULC", rows)
    print(f"read {len(rows)} TerraMesh rows from {len(shards)} shards in {time.time() - t0:.0f} s", flush=True)
    lulc_values = set()
    per_row, sums = [], {k: np.zeros(10) for k in TM_CLASS}
    counts = {k: 0 for k in TM_CLASS}
    for r, x, l in zip(rows, s2, lc):
        x = np.asarray(x, np.float32)
        x = x[0] if x.ndim == 4 else x
        l = np.asarray(l)
        l = l.reshape(l.shape[-2:]) if l.ndim > 2 else l
        x10 = x[ix]
        lulc_values |= set(np.unique(l).tolist())
        valid = (x10 > 0).all(0) & np.isfinite(x10).all(0)
        rec = {"row": int(r), "gamma": [gamma_ratio(x10[c], valid) for c in range(10)]}
        g = np.asarray(rec["gamma"])
        rec["top4"] = sorted(BANDS[i] for i in np.argsort(-g)[:4])
        for name, code in TM_CLASS.items():
            m = (l == code)
            if name == "water":
                m = binary_erosion(m, structure=np.ones((3, 3), bool))
            m &= valid
            n = int(m.sum())
            sums[name] += x10[:, m].sum(1, dtype=np.float64)
            counts[name] += n
            if name in ORDERINGS and n >= MIN_CLASS_PX:
                rec[f"order_{name}"] = orderings_hold(dict(zip(BANDS, x10[:, m].mean(1))), name)
        per_row.append(rec)
    if not lulc_values <= set(range(10)):
        raise SystemExit(f"TerraMesh LULC holds {sorted(lulc_values)}, not the 0..9 of eo.maps.palette.LULC_NAMES")
    hold = {}
    for cls, pairs in ORDERINGS.items():
        have = [p[f"order_{cls}"] for p in per_row if f"order_{cls}" in p]
        for lo, hi in pairs:
            k = f"{lo}<{hi}"
            share = float(np.mean([h[k] for h in have])) if have else float("nan")
            hold[f"{cls}:{k}"] = {"rows": len(have), "share": share, "enters": bool(have and share >= 0.9)}
    top4_ok = float(np.mean([p["top4"] == sorted(TEN_M) for p in per_row]))
    ref = {k: (sums[k] / counts[k]).tolist() for k in TM_CLASS if counts[k]}
    rec = {"rule": "plan 6.1 revised (16 Dec 15:11), B2's calibration", "rows": len(per_row), "shards": shards,
           "orderings": hold, "c_top4_is_ten_m_share": top4_ok, "c_enters": bool(top4_ok >= 0.9),
           "class_means_reference": ref, "class_px": counts, "lulc_values": sorted(lulc_values),
           "gamma_median_by_band": dict(zip(BANDS, np.median([p["gamma"] for p in per_row], 0).tolist())),
           "per_row": per_row}
    md = ["# Step 6, 6.1 B2's calibration on TerraMesh val S2L2A (clean set, known band order)", "",
          f"{len(per_row)} rows from {len(shards)} shards ({', '.join(map(str, shards))}).", "",
          "| ordering (class) | rows with the class | share holding | enters (≥ 0.9) |", "|---|---|---|---|"]
    for k, v in hold.items():
        md.append(f"| {k} | {v['rows']} | {v['share']:.3f} | {v['enters']} |")
    md += ["", f"- (c) the four highest γ(1)/γ(2) are B02, B03, B04 and B08 on {top4_ok:.3f} of rows: enters "
               f"{rec['c_enters']}.",
           "- γ(1)/γ(2), median by band: " + ", ".join(f"{b} {v:.3f}" for b, v in rec["gamma_median_by_band"].items()),
           "- Reference class means (DN): " + "; ".join(f"{k}: " + " ".join(f"{v:.0f}" for v in vals)
                                                         for k, vals in ref.items())]
    write("b2_terramesh", rec, md)
    return 0


# ======================================================================================== the scan (mor, CPU)
def offset_grid(flat: dict, idx: np.ndarray, pos: np.ndarray, W: int, test: str) -> np.ndarray:
    """(2R+1, 2R+1) AUC of the test's index at the image shifted by (dy, dx) (rows dy, columns dx)."""
    grid = np.full((2 * R + 1, 2 * R + 1), np.nan)
    for i, dy in enumerate(range(-R, R + 1)):
        for j, dx in enumerate(range(-R, R + 1)):
            f = idx + dy * W + dx
            s = (index_ratio(flat["b03"][f], flat["b08"][f]) if test == "water"
                 else index_ratio(flat["b08"][f], flat["b04"][f]))
            b = bins_of(s)
            grid[i, j] = auc_hist(np.bincount(b[pos], minlength=NB), np.bincount(b[~pos], minlength=NB))
    return grid


def sample_tests(l3: np.ndarray, l1: np.ndarray, ok: np.ndarray, n: int, seed: int = 0):
    cand = np.flatnonzero(((l3 > 0) & ok).ravel())
    if len(cand) == 0:
        return cand, {}
    pick = np.sort(np.random.default_rng(seed).choice(cand, min(n, len(cand)), replace=False))
    return pick, {"water": np.isin(l3.ravel()[pick], (6, 7, 8)), "vegetation": l1.ravel()[pick] == 1}


def control_k() -> tuple:
    """(kc, k_undo): kc the dihedral that transposes a square crop; k_undo the one that maps it back."""
    import mm5b_root as MR
    A = np.random.default_rng(1).integers(0, 255, (8, 8))
    kc = next(k for k in range(8) if np.array_equal(MR.dihedral(A, k), A.T))
    ku = next(k for k in range(8) if np.array_equal(MR.dihedral(MR.dihedral(A, kc), k), A))
    return kc, ku


def scan_one(st: str, part: str, n_sample: int, n_ctrl: int) -> str:
    import mm5b_root as MR
    from scipy.ndimage import binary_erosion
    f = OUT / "scan" / f"{st}.npz"
    if f.exists():
        return f"{st}: kept"
    t0 = time.time()
    img = MC.read_img(st)[0]
    l3 = MC.read_mask(st, "L3")[0]
    l1 = MC.read_mask(st, "L1")[0]
    if not (l3.shape == l1.shape == img.shape[1:]):
        raise SystemExit(f"{st}: shapes {img.shape} {l3.shape} {l1.shape}")
    H, W = l3.shape
    valid = (img > 0).all(0)
    lab = l3 > 0
    x = img.astype(np.float32) - OFFSET
    del img
    rec = {"scene": st, "part": part, "H": int(H), "W": int(W), "valid": int(valid.sum()),
           "labelled": int(lab.sum()), "labelled_nodata": int((lab & ~valid).sum())}
    # A3 / B8: crops at 60% and 5%
    for thr, key in ((0.6, "c60"), (0.05, "c05")):
        wins = MR.windows(l3, thr)
        nl = nd = 0
        for (y0, x0, _) in wins:
            lb, vd = lab[y0:y0 + 224, x0:x0 + 224], valid[y0:y0 + 224, x0:x0 + 224]
            nl += int(lb.sum())
            nd += int((lb & ~vd).sum())
        rec[key] = {"crops": len(wins), "labelled": nl, "labelled_nodata": nd}
    b03, b04, b08 = x[1], x[2], x[6]
    # B1 (iii): per L3 class, NDWI and NDVI histograms over labelled pixels with data
    m = lab & valid
    cls = l3[m].astype(np.int64)
    h_ndwi = np.bincount(cls * NB1 + bins_of(index_ratio(b03[m], b08[m]), NB1), minlength=19 * NB1).reshape(19, NB1)
    h_ndvi = np.bincount(cls * NB1 + bins_of(index_ratio(b08[m], b04[m]), NB1), minlength=19 * NB1).reshape(19, NB1)
    # B2 (a), (b): class sums over pixels with data (water eroded by one pixel, as 1.1's)
    rec["b2_class"] = {}
    for name, cl in CLASSES_B2.items():
        mk = np.isin(l3, cl)
        if name == "water":
            mk = binary_erosion(mk, structure=np.ones((3, 3), bool))
        mk &= valid
        rec["b2_class"][name] = {"n": int(mk.sum()), "sum": [float(x[c][mk].sum(dtype=np.float64)) for c in range(10)]}
    # B2 (c)
    rec["gamma"] = [gamma_ratio(x[c], valid) for c in range(10)]
    # B3: the offset scan, and its planted control (labels moved by +3 px on both axes)
    ok = binary_erosion(valid, structure=np.ones((2 * R + 1, 2 * R + 1), bool), border_value=0)
    flat = {"b03": b03.ravel(), "b04": b04.ravel(), "b08": b08.ravel()}
    grids, rec["b3"] = {}, {}
    for tag, (L3, L1, n) in {"stored": (l3, l1, n_sample),
                             "planted": (np.pad(l3, ((3, 0), (3, 0)))[:H, :W], np.pad(l1, ((3, 0), (3, 0)))[:H, :W],
                                         n_ctrl)}.items():
        pick, tests = sample_tests(L3, L1, ok, n)
        for name, pos in tests.items():
            npos, nneg = int(pos.sum()), int((~pos).sum())
            key = f"{tag}_{name}"
            rec["b3"][key] = {"pos": npos, "neg": nneg, "tested": bool(npos >= MIN_SIDE and nneg >= MIN_SIDE)}
            if rec["b3"][key]["tested"]:
                grids[key] = offset_grid(flat, pick, pos, W, name)
    # B3 beside: the dihedral test on the kept crops at 60%, and its control (labels transposed)
    kc, ku = control_k()
    hp = np.zeros((2, 2, 8, NB), np.int64)
    hn = np.zeros((2, 2, 8, NB), np.int64)
    for (y0, x0, _) in MR.windows(l3, 0.6):
        sl = (slice(y0, y0 + 224), slice(x0, x0 + 224))
        vd = valid[sl]
        s = (bins_of(index_ratio(b03[sl], b08[sl])), bins_of(index_ratio(b08[sl], b04[sl])))
        for ctl in (0, 1):
            a3 = MR.dihedral(l3[sl], kc) if ctl else l3[sl]
            a1 = MR.dihedral(l1[sl], kc) if ctl else l1[sl]
            for k in range(8):
                t3, t1 = MR.dihedral(a3, k), MR.dihedral(a1, k)
                mm = (t3 > 0) & vd
                for ti, p in enumerate((np.isin(t3, (6, 7, 8)), t1 == 1)):
                    hp[ti, ctl, k] += np.bincount(s[ti][mm & p], minlength=NB)
                    hn[ti, ctl, k] += np.bincount(s[ti][mm & ~p], minlength=NB)
    dih = np.full((2, 2, 8), np.nan)
    dih_n = np.zeros((2, 2), np.int64)
    for ti in range(2):
        for ctl in range(2):
            dih_n[ti, ctl] = min(hp[ti, ctl, 0].sum(), hn[ti, ctl, 0].sum())
            for k in range(8):
                dih[ti, ctl, k] = auc_hist(hp[ti, ctl, k], hn[ti, ctl, k])
    rec["dihedral"] = {"kc": int(kc), "k_undo": int(ku), "min_side": dih_n.tolist()}
    rec["seconds"] = time.time() - t0
    (OUT / "scan").mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=np.array(json.dumps(rec)), h_ndwi=h_ndwi, h_ndvi=h_ndvi, dih=dih,
                        **{f"grid_{k}": v for k, v in grids.items()})
    tmp.replace(f)
    return f"{st} ({part}): {rec['seconds']:.0f} s"


def _scan_job(args):
    return scan_one(*args)


def cmd_scan(a) -> int:
    parts = scene_parts()
    todo = sorted(parts) if not a.limit else sorted(parts)[: a.limit]
    jobs = [(st, parts[st], a.n_sample, a.n_ctrl) for st in todo]
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            for i, msg in enumerate(p.imap_unordered(_scan_job, jobs), 1):
                print(f"[{i}/{len(jobs)} {time.time() - t0:.0f} s] {msg}", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)} {time.time() - t0:.0f} s] {_scan_job(j)}", flush=True)
    return 0


# =============================================================================== A3, B1, B2, B3, B8 (mor, CPU)
def load_scan() -> dict:
    out = {}
    for f in sorted((OUT / "scan").glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        rec = json.loads(str(z["rec"]))
        rec["_arr"] = {k: z[k] for k in z.files if k != "rec"}
        out[rec["scene"]] = rec
    return out


def b1_release_lists() -> dict:
    out = {}
    for lv, fn in RELEASE_LISTS.items():
        tree = ast.parse((MC.META / "prepare_code" / fn).read_text())
        found = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict":
                for kw in node.keywords:
                    if kw.arg == "classes":
                        found = tuple(ast.literal_eval(kw.value))
        if found is None:
            raise SystemExit(f"{fn}: no METAINFO classes")
        out[lv] = found
    return out


def b1_names_ok(names: dict, release: dict) -> dict:
    return {lv: bool(len(names[lv]) == len(release[lv])
                     and all(TRANSLATION[lv].get(r) == n for r, n in zip(release[lv], names[lv]))) for lv in release}


def b1_semantic(med_ndwi: np.ndarray, med_ndvi: np.ndarray, l3_names: tuple) -> dict:
    """(iii): the classes NAMED river, lake and pond hold the three highest median NDWI; the one named forest is among
    the three highest median NDVI. Medians indexed by L3 id 1..18."""
    idx = {n: i + 1 for i, n in enumerate(l3_names)}
    top_w = set((np.argsort(-med_ndwi[1:])[:3] + 1).tolist())
    top_v = set((np.argsort(-med_ndvi[1:])[:3] + 1).tolist())
    water = {idx["river"], idx["lake"], idx["pond"]}
    return {"top3_ndwi": sorted(top_w), "named_water": sorted(water), "water_ok": top_w == water,
            "top3_ndvi": sorted(top_v), "named_forest": idx["forest"], "forest_ok": idx["forest"] in top_v,
            "ok": bool(top_w == water and idx["forest"] in top_v)}


def b2_scores(scan: dict, perm: tuple, calib: dict) -> dict:
    """B2's scores for every hypothesis on the scan's statistics, the stored channels first re-ordered by `perm`
    (perm[j] = the stored channel that becomes channel j; the identity for the data as stored)."""
    perm = list(perm)
    entering = {k for k, v in calib["orderings"].items() if v["enters"]}
    ref = {k: np.asarray(v) for k, v in calib["class_means_reference"].items()}
    out = {}
    for hname, H in ALTS.items():
        held = tot = 0
        top_hits = n_sc = 0
        cors = []
        ten_pos = sorted(H.index(b) for b in TEN_M)
        for st, r in scan.items():
            g = np.asarray(r["gamma"])[perm]
            top4 = sorted(np.argsort(-g)[:4].tolist())
            top_hits += int(top4 == ten_pos)
            n_sc += 1
            means = {}
            for cls, d in r["b2_class"].items():
                if d["n"] >= MIN_CLASS_PX:
                    v = (np.asarray(d["sum"]) / d["n"])[perm]
                    means[cls] = {b: float(v[H.index(b)]) for b in BANDS}
            for cls in ORDERINGS:
                if cls in means:
                    for lo, hi in ORDERINGS[cls]:
                        if f"{cls}:{lo}<{hi}" in entering:
                            tot += 1
                            held += int(means[cls][lo] < means[cls][hi])
            cs = []
            for cls, mv in means.items():
                if cls in ref:
                    cs.append(float(np.corrcoef([mv[b] for b in BANDS], ref[cls])[0, 1]))
            if cs:
                cors.append(float(np.mean(cs)))
        out[hname] = {"a": held / tot if tot else float("nan"), "a_pairs": tot,
                      "c": top_hits / n_sc if n_sc else float("nan"), "b": float(np.mean(cors)) if cors else float("nan")}
    return out


def b2_rule(sc: dict, use_c: bool) -> dict:
    """The assumed order at least as high as each alternative on (a) and (c), strictly higher on one of them."""
    me = sc["assumed"]
    res = {}
    for h, v in sc.items():
        if h == "assumed":
            continue
        geq = me["a"] >= v["a"] and (not use_c or me["c"] >= v["c"])
        gt = me["a"] > v["a"] or (use_c and me["c"] > v["c"])
        res[h] = {"at_least": bool(geq), "strictly_on_one": bool(gt), "beaten": bool(geq and gt)}
    return {"per_alternative": res, "passes": all(v["beaten"] for v in res.values())}


def peak(grid: np.ndarray) -> tuple:
    i, j = np.unravel_index(np.nanargmax(grid), grid.shape)
    return int(i) - R, int(j) - R


def cmd_data(a) -> int:
    scan = load_scan()
    parts = scene_parts()
    if set(scan) != set(parts):
        raise SystemExit(f"the scan holds {len(scan)} of {len(parts)} scenes")
    calib = json.loads((OUT / "b2_terramesh.json").read_text())
    rec = {"rule": "plan 6.1 revised (16 Dec 15:11)", "scenes": len(scan)}
    md = ["# Step 6, 6.1: A3, B1, B2, B3 and B8 (the release's 136 scenes, CPU)", ""]
    # ---------------------------------------------------------------- A3
    held = {st: r for st, r in scan.items() if r["part"] in ("selection", "conflict")}
    a3 = {"scenes": {st: {"part": r["part"], "labelled": r["labelled"], "c60": r["c60"], "c05": r["c05"]}
                     for st, r in sorted(held.items())}}
    for p in ("train", "selection", "conflict", "val"):
        rs = [r for r in scan.values() if r["part"] == p]
        a3[p] = {"scenes": len(rs), "labelled": sum(r["labelled"] for r in rs),
                 "c60_crops": sum(r["c60"]["crops"] for r in rs), "c60_labelled": sum(r["c60"]["labelled"] for r in rs),
                 "c05_crops": sum(r["c05"]["crops"] for r in rs), "c05_labelled": sum(r["c05"]["labelled"] for r in rs)}
    rec["a3"] = a3
    md += ["## A3: the scenes held out of training (descriptive)", "",
           "| part | scenes | labelled px | crops ≥ 60% | their labelled px | crops ≥ 5% | their labelled px |",
           "|---|---|---|---|---|---|---|"]
    for p in ("train", "selection", "conflict", "val"):
        v = a3[p]
        md.append(f"| {p} | {v['scenes']} | {v['labelled'] / 1e6:.1f} M | {v['c60_crops']:,} | {v['c60_labelled'] / 1e6:.1f} M | "
                  f"{v['c05_crops']:,} | {v['c05_labelled'] / 1e6:.1f} M |")
    md += ["", "Conflict scenes: " + ", ".join(f"{st.split('__')[-1]} ({r['part']}, {r['labelled'] / 1e6:.1f} M)"
                                                for st, r in sorted(held.items()) if r["part"] == "conflict"), ""]
    # ---------------------------------------------------------------- B1
    release = b1_release_lists()
    names = {"L1": MC.L1_NAMES, "L2": MC.L2_NAMES, "L3": MC.L3_NAMES}
    h_w = sum(r["_arr"]["h_ndwi"] for r in scan.values())
    h_v = sum(r["_arr"]["h_ndvi"] for r in scan.values())
    med_w = np.array([median_hist(h_w[c], NB1) for c in range(19)])
    med_v = np.array([median_hist(h_v[c], NB1) for c in range(19)])
    b1 = {"release": {k: list(v) for k, v in release.items()}, "names_ok": b1_names_ok(names, release),
          "median_ndwi": dict(zip(MC.L3_NAMES, med_w[1:].tolist())), "median_ndvi": dict(zip(MC.L3_NAMES, med_v[1:].tolist())),
          "semantic": b1_semantic(med_w, med_v, MC.L3_NAMES)}
    sw = list(MC.L3_NAMES)
    i_f, i_l = sw.index("forest"), sw.index("lake")
    sw[i_f], sw[i_l] = sw[i_l], sw[i_f]
    pf = list(MC.L3_NAMES)
    i_p, i_o = pf.index("paddy field"), pf.index("other field")
    pf[i_p], pf[i_o] = pf[i_o], pf[i_p]
    b1["control_forest_lake"] = {"names_ok": b1_names_ok({**names, "L3": tuple(sw)}, release)["L3"],
                                 "semantic_ok": b1_semantic(med_w, med_v, tuple(sw))["ok"]}
    b1["control_paddy_other"] = {"names_ok": b1_names_ok({**names, "L3": tuple(pf)}, release)["L3"]}
    b1["passes"] = bool(all(b1["names_ok"].values()) and b1["semantic"]["ok"])
    b1["controls_fail"] = bool(not b1["control_forest_lake"]["names_ok"] and not b1["control_forest_lake"]["semantic_ok"]
                               and not b1["control_paddy_other"]["names_ok"])
    rec["b1"] = b1
    md += ["## B1: class ids and names", "", f"**Passes: {b1['passes']}; controls fail: {b1['controls_fail']}.**", "",
           f"- (i) our names against the release's `mask2RGB_*.py` lists, through the recorded translation: "
           + ", ".join(f"{lv} {ok}" for lv, ok in b1["names_ok"].items()) + ".",
           f"- (iii) top three median NDWI: L3 {b1['semantic']['top3_ndwi']} (river, lake, pond are "
           f"{b1['semantic']['named_water']}); top three median NDVI: {b1['semantic']['top3_ndvi']} (forest is "
           f"{b1['semantic']['named_forest']}).",
           "- Median NDWI / NDVI by L3 class: " + "; ".join(
               f"{n} {b1['median_ndwi'][n]:+.2f} / {b1['median_ndvi'][n]:+.2f}" for n in MC.L3_NAMES),
           f"- Controls: forest and lake swapped: (i) {b1['control_forest_lake']['names_ok']}, (iii) "
           f"{b1['control_forest_lake']['semantic_ok']}; paddy field and other field swapped: (i) "
           f"{b1['control_paddy_other']['names_ok']}.", ""]
    # ---------------------------------------------------------------- B2
    use_c = bool(calib["c_enters"])
    sc = b2_scores(scan, tuple(range(10)), calib)
    rule = b2_rule(sc, use_c)
    to10 = tuple(BANDS.index(b) for b in ALTS["ten_m_first"])       # channel j of the control holds ten_m_first[j]
    sc_c = b2_scores(scan, to10, calib)
    best_a = max(sc_c, key=lambda h: sc_c[h]["a"])
    best_c = max(sc_c, key=lambda h: sc_c[h]["c"])
    rule_c = b2_rule(sc_c, use_c)
    undo_wins = bool(sc_c["ten_m_first"]["a"] >= max(v["a"] for v in sc_c.values())
                     and (not use_c or sc_c["ten_m_first"]["c"] >= max(v["c"] for v in sc_c.values())))
    b2 = {"c_enters": use_c, "orderings_entering": [k for k, v in calib["orderings"].items() if v["enters"]],
          "scores": sc, "rule": rule, "control_scores": sc_c, "control_rule": rule_c,
          "control_undo_wins": undo_wins, "control_best_a": best_a, "control_best_c": best_c,
          "passes": rule["passes"], "controls_fail": bool(not rule_c["passes"] and undo_wins)}
    rec["b2"] = b2
    md += ["## B2: band order (the pixels against the names)", "",
           f"**Passes: {b2['passes']}; the control fails and its undoing order wins: {b2['controls_fail']}.** "
           f"(c) enters: {use_c}. Orderings entering: {len(b2['orderings_entering'])} of "
           f"{sum(len(v) for v in ORDERINGS.values())}.", "",
           "| hypothesis | (a) orderings held | (c) 10 m channels on top | (b) corr. with TerraMesh (reported) | "
           "control (a) | control (c) |", "|---|---|---|---|---|---|"]
    for h in ALTS:
        md.append(f"| {h} | {sc[h]['a']:.3f} ({sc[h]['a_pairs']}) | {sc[h]['c']:.3f} | {sc[h]['b']:.4f} | "
                  f"{sc_c[h]['a']:.3f} | {sc_c[h]['c']:.3f} |")
    md += ["", "Against each alternative: " + "; ".join(f"{h} beaten {v['beaten']}" for h, v in rule["per_alternative"].items()),
           ""]
    # ---------------------------------------------------------------- B3
    b3 = {"scenes": {}, "fails": [], "control_found": 0, "control_tested": 0}
    mean_grid = {}
    for st, r in sorted(scan.items()):
        s = {}
        for name in ("water", "vegetation"):
            g = r["_arr"].get(f"grid_stored_{name}")
            if g is not None:
                dy, dx = peak(g)
                c = R
                s[name] = {"peak": [dy, dx], "auc0": float(g[c, c]),
                           "drop": {str(d): float(g[c, c] - np.nanmax([g[c + d, c], g[c - d, c], g[c, c + d], g[c, c - d]]))
                                    for d in (1, 2, 4)}}
                mean_grid.setdefault(name, []).append(g)
                if max(abs(dy), abs(dx)) > 1:
                    b3["fails"].append([st, name, dy, dx])
            gp = r["_arr"].get(f"grid_planted_{name}")
            if gp is not None:
                pdy, pdx = peak(gp)
                b3["control_tested"] += 1
                b3["control_found"] += int(abs(pdy + 3) <= 1 and abs(pdx + 3) <= 1)
                s[f"planted_{name}"] = [pdy, pdx]
        d = r["_arr"]["dih"]
        mins = r["dihedral"]["min_side"]
        for ti, name in enumerate(("water", "vegetation")):
            if mins[ti][0] >= MIN_SIDE:
                s[f"dihedral_{name}"] = {"argmax": int(np.nanargmax(d[ti, 0])), "auc": d[ti, 0].tolist()}
            if mins[ti][1] >= MIN_SIDE:
                s[f"dihedral_ctl_{name}"] = {"argmax": int(np.nanargmax(d[ti, 1])), "want": r["dihedral"]["k_undo"]}
        b3["scenes"][st] = s
    mg = {k: np.nanmean(np.stack(v), 0) for k, v in mean_grid.items()}
    b3["mean_peak"] = {k: list(peak(g)) for k, g in mg.items()}
    b3["mean_grid_centre_rows"] = {k: g[R].tolist() for k, g in mg.items()}
    b3["tested"] = {k: len(v) for k, v in mean_grid.items()}
    b3["exact_zero"] = {k: sum(1 for s in b3["scenes"].values() if k in s and s[k]["peak"] == [0, 0]) for k in mean_grid}
    dih_ok = [s[f"dihedral_{n}"]["argmax"] == 0 for s in b3["scenes"].values() for n in ("water", "vegetation")
              if f"dihedral_{n}" in s]
    dih_ctl = [s[f"dihedral_ctl_{n}"]["argmax"] == s[f"dihedral_ctl_{n}"]["want"] for s in b3["scenes"].values()
               for n in ("water", "vegetation") if f"dihedral_ctl_{n}" in s]
    b3["dihedral_identity_top"] = [int(sum(dih_ok)), len(dih_ok)]
    b3["dihedral_control_found"] = [int(sum(dih_ctl)), len(dih_ctl)]
    b3["passes"] = bool(not b3["fails"] and all(v == [0, 0] for v in b3["mean_peak"].values()) and all(dih_ok))
    planted_share = b3["control_found"] / max(b3["control_tested"], 1)
    b3["planted_found_share"] = planted_share
    b3["controls_fail"] = bool(planted_share >= 0.9 and all(dih_ctl) and len(dih_ctl) > 0)
    drops = {n: {d: float(np.median([s[n]["drop"][d] for s in b3["scenes"].values() if n in s])) for d in ("1", "2", "4")}
             for n in mean_grid}
    b3["median_drop"] = drops
    rec["b3"] = b3
    md += ["## B3: image and labels on the same pixels", "",
           f"**Passes: {b3['passes']}; controls fail: {b3['controls_fail']}.**", "",
           f"- Offset scan (−{R} … {R} px): scenes tested " + ", ".join(f"{k} {v}" for k, v in b3["tested"].items())
           + f"; peaks beyond 1 px: {len(b3['fails'])} {b3['fails'][:10]}; exactly at (0, 0): "
           + ", ".join(f"{k} {v}" for k, v in b3["exact_zero"].items()) + ".",
           f"- Mean over scenes peaks at " + ", ".join(f"{k} {tuple(v)}" for k, v in b3["mean_peak"].items()) + ".",
           f"- Median AUC drop from (0, 0) to the best shift at 1, 2 and 4 px: " + "; ".join(
               f"{n} " + ", ".join(f"{drops[n][d]:.4f}" for d in ("1", "2", "4")) for n in drops) + ".",
           f"- Dihedral test on the crops at 60%: identity highest in {b3['dihedral_identity_top'][0]} of "
           f"{b3['dihedral_identity_top'][1]} (scene, test) pairs.",
           f"- Controls: planted (+3, +3) found within 1 px of (−3, −3) in {b3['control_found']} of "
           f"{b3['control_tested']} ({planted_share:.3f}); transposed labels pick the undoing transform in "
           f"{b3['dihedral_control_found'][0]} of {b3['dihedral_control_found'][1]}.", ""]
    # ---------------------------------------------------------------- B8
    b8 = {}
    for p in ("train", "selection", "conflict", "val"):
        rs = [r for r in scan.values() if r["part"] == p]
        b8[p] = {k: {"labelled": sum(r[k]["labelled"] for r in rs), "labelled_nodata": sum(r[k]["labelled_nodata"] for r in rs)}
                 for k in ("c60", "c05")}
        b8[p]["scene"] = {"labelled": sum(r["labelled"] for r in rs), "labelled_nodata": sum(r["labelled_nodata"] for r in rs)}
    rec["b8"] = b8
    md += ["## B8: labelled pixels with no image data (descriptive)", "",
           "| part | whole scenes | crops ≥ 60% | crops ≥ 5% |", "|---|---|---|---|"]
    for p, v in b8.items():
        md.append(f"| {p} | " + " | ".join(f"{v[k]['labelled_nodata']:,} ({v[k]['labelled_nodata'] / max(v[k]['labelled'], 1):.4f})"
                                           for k in ("scene", "c60", "c05")) + " |")
    rec["passes"] = {"b1": b1["passes"], "b2": b2["passes"], "b3": b3["passes"]}
    rec["controls_fail"] = {"b1": b1["controls_fail"], "b2": b2["controls_fail"], "b3": b3["controls_fail"]}
    md.insert(2, f"**Passes: {rec['passes']}; controls fail: {rec['controls_fail']}.**")
    md.insert(3, "")
    write("data", rec, md)
    return 0


# ================================================================================ B5, B6 (.venv, CPU)
def load_frozen():
    import importlib.util
    spec = importlib.util.spec_from_file_location("consistency_step4", FROZEN_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not m.code_sha().startswith(FROZEN_SHA):
        raise SystemExit(f"the frozen script's sha256 is {m.code_sha()[:12]}, not {FROZEN_SHA}")
    return m


def mmseg_accumulate(acc: dict, key, gt: np.ndarray, pred: np.ndarray, m: np.ndarray, n: int) -> None:
    """MMSeg's IoUMetric, from its definition: per class, the intersection and the union over the whole set."""
    I, U = acc.setdefault(key, (np.zeros(n + 1), np.zeros(n + 1)))
    g, p = gt[m], pred[m]
    for c in range(1, n + 1):
        gc, pc = g == c, p == c
        I[c] += float((gc & pc).sum())
        U[c] += float((gc | pc).sum())


def mmseg_miou(I: np.ndarray, U: np.ndarray) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = I[1:] / U[1:]
    return float(np.nanmean(np.where(U[1:] > 0, iou, np.nan)))


def geobench_confusion(SC):
    """GEO-Bench-2's Confusion (eo/maps/scoring.py) with its confusion lines only: the boundary counts it also keeps
    cost 0.13 s a map and never enter its mIoU. Checked against the original on the first crops (cmd_scoring)."""
    import torch

    class FastConfusion(SC.Confusion):
        def update(self, gt, pred) -> None:
            gt, pred = gt.long(), pred.long().to(gt.device)
            if self.ignore is not None and bool((pred == self.ignore).any()):
                raise ValueError("a prediction is the ignored class, which is never predicted")
            valid = gt != self.ignore if self.ignore is not None else torch.ones_like(gt, dtype=torch.bool)
            self.cm += torch.bincount((gt[valid] * self.n + pred[valid]).to(self.cm.device), minlength=self.n * self.n)
    return FastConfusion


DECISIONS = ("dir", "chain", "rev", "derive", "vpr")


def score_model(job) -> tuple:
    """One model's B5 and B6 (a worker of cmd_scoring): (tag, its record)."""
    tag, limit, threads = job
    import torch
    import importlib.util
    torch.set_num_threads(threads)
    spec = importlib.util.spec_from_file_location("repo_scoring", REPO / "eo/maps/scoring.py")
    SC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SC)
    FC = geobench_confusion(SC)
    C = load_frozen()
    read = json.loads((STEP7 / "read.json").read_text())
    if read["code_sha256"] != C.code_sha() or read["smoke"]:
        raise SystemExit("read.json was not written by the frozen script's full run")
    views = C.test_views()
    pos = C.positions(False, views)
    scene, names = C.scene_index(views, pos)
    S, N = len(names), len(pos) if not limit else min(limit, len(pos))
    truth = {lv: np.asarray(np.load(C.OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos]) for lv in C.LEVELS}
    lab = truth[3] > 0
    ceil = json.loads(CEILING.read_text())
    decisions = DECISIONS
    t0 = time.time()
    md_ = C.base_dir(False) / "maps" / tag
    draws = {nm: {lv: np.load(md_ / (f"dir{lv}_L{lv}.npy" if nm == "dir" else f"{nm}_L{lv}.npy"), mmap_mode="r")
                  for lv in C.LEVELS} for nm in ("dir", "chain", "rev")}
    cm = {(nm, lv): np.zeros((S, C.NCLS[lv], C.NCLS[lv]), np.float64) for nm in decisions for lv in C.LEVELS}
    gb = {(nm, lv): FC(C.NCLS[lv] + 1, 0, "cpu") for nm in decisions for lv in C.LEVELS}
    mm: dict = {}
    gb_sw = FC(C.NCLS[3] + 1, 0, "cpu")
    orig = {lv: SC.Confusion(C.NCLS[lv] + 1, 0, "cpu") for lv in C.LEVELS}      # the self-check: P-dir, crops 0-2
    cm_sw = np.zeros((C.NCLS[3], C.NCLS[3]))
    for i in range(N):
        m = lab[i]
        raw = {nm: {lv: np.asarray(draws[nm][lv][i]) for lv in C.LEVELS} for nm in draws}
        dl = {nm: {lv: C.vote(raw[nm][lv], C.NCLS[lv]) for lv in C.LEVELS} for nm in raw}
        dv3 = dl["dir"][3]
        dl["derive"] = {1: C.P1[dv3], 2: C.P2[dv3], 3: dv3}
        v1, v2, v3 = C.valid_path_rule(raw["dir"][1], raw["dir"][2], raw["dir"][3])
        dl["vpr"] = {1: v1, 2: v2, 3: v3}
        for nm in decisions:
            for lv in C.LEVELS:
                n = C.NCLS[lv]
                g, p = truth[lv][i], dl[nm][lv]
                cm[(nm, lv)][scene[i]] += np.bincount((g[m].astype(np.int64) - 1) * n + (p[m].astype(np.int64) - 1),
                                                      minlength=n * n).reshape(n, n)
                gb[(nm, lv)].update(torch.as_tensor(g.astype(np.int64)), torch.as_tensor(p.astype(np.int64)))
                mmseg_accumulate(mm, (nm, lv), g, p, m, n)
                if nm == "dir" and i < 3:
                    orig[lv].update(torch.as_tensor(g.astype(np.int64)), torch.as_tensor(p.astype(np.int64)))
        sw = dv3.copy()
        sw[dv3 == 1], sw[dv3 == 2] = 2, 1
        gb_sw.update(torch.as_tensor(truth[3][i].astype(np.int64)), torch.as_tensor(sw.astype(np.int64)))
        n3 = C.NCLS[3]
        cm_sw += np.bincount((truth[3][i][m].astype(np.int64) - 1) * n3 + (sw[m].astype(np.int64) - 1),
                             minlength=n3 * n3).reshape(n3, n3)
        mmseg_accumulate(mm, ("swap", 3), truth[3][i], sw, m, n3)
        if i == 2:
            for lv in C.LEVELS:
                if not np.array_equal(orig[lv].matrix(), gb[("dir", lv)].matrix()):
                    raise SystemExit(f"L{lv}: the fast confusion differs from GEO-Bench-2's own on crops 0-2")
        if (i + 1) % 400 == 0:
            print(f"{tag}: {i + 1}/{N} crops ({time.time() - t0:.0f} s)", flush=True)
    r = {"b5": {}, "b6": {}}
    worst = 0.0
    for nm in decisions:
        for lv in C.LEVELS:
            tot = cm[(nm, lv)].sum(0)
            frozen_v = float(C.miou(tot))
            gb_v = gb[(nm, lv)].result()["mIoU"]
            mm_v = mmseg_miou(*mm[(nm, lv)])
            rj = None if limit else read["models"][tag]["miou"][nm][str(lv)]["point"]    # a missing key raises
            vals = [v for v in (frozen_v, gb_v, mm_v, rj) if v is not None]
            spread = float(max(vals) - min(vals))
            worst = max(worst, spread)
            r["b5"][f"{nm}_L{lv}"] = {"read_json": rj, "frozen": frozen_v, "geobench2": gb_v, "mmseg": mm_v,
                                      "spread": spread}
            cmx = tot
            tp = np.diag(cmx)
            den = cmx.sum(0) + cmx.sum(1) - tp
            iou = np.where(den > 0, tp / np.where(den > 0, den, 1), np.nan)
            share = cmx.sum(1) / cmx.sum()
            lvname = f"L{lv}"
            cpc = ceil["levels"][lvname]["universal"]["per_class"]
            cvec = np.array([cpc[n] if cpc[n] is not None else np.nan for n in MC.NAMES[lvname]])
            r["b6"][f"{nm}_L{lv}"] = {"iou": dict(zip(MC.NAMES[lvname], iou.tolist())),
                                      "share": dict(zip(MC.NAMES[lvname], share.tolist())),
                                      "ceiling": dict(zip(MC.NAMES[lvname], cvec.tolist())),
                                      "shortfall_contrib": dict(zip(MC.NAMES[lvname], ((cvec - iou) / len(iou)).tolist())),
                                      "pixel_acc": float(tp.sum() / cmx.sum())}
    base = (float(C.miou(cm[("dir", 3)].sum(0))), gb[("dir", 3)].result()["mIoU"], mmseg_miou(*mm[("dir", 3)]))
    swv = (float(C.miou(cm_sw)), gb_sw.result()["mIoU"], mmseg_miou(*mm[("swap", 3)]))
    deltas = [s - b for s, b in zip(swv, base)]
    r["b5_control"] = {"base": base, "swapped": swv, "deltas": deltas,
                       "same_delta": bool(max(deltas) - min(deltas) <= 1e-9), "moved": bool(min(abs(d) for d in deltas) > 1e-3)}
    r["b5_worst_spread"] = worst
    r["b5_passes"] = bool(worst <= 1e-9)
    r["b5_control_fails"] = bool(r["b5_control"]["same_delta"] and r["b5_control"]["moved"])
    r["seconds"] = time.time() - t0
    print(f"{tag}: B5 worst spread {worst:.2e}, control deltas {deltas} ({r['seconds']:.0f} s)", flush=True)
    return tag, r


def cmd_scoring(a) -> int:
    C = load_frozen()
    N = len(C.positions(False, C.test_views()))
    N = N if not a.limit else min(a.limit, N)
    rec = {"rule": "plan 6.1 revised (16 Dec 15:11), B5 and B6", "crops": N, "frozen_sha": C.code_sha(), "models": {}}
    jobs = [(t, a.limit, 1) for t in a.models]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(min(a.workers, len(jobs))) as p:
            got = dict(p.imap_unordered(score_model, jobs))
    else:
        got = dict(map(score_model, jobs))
    rec["models"] = {t: got[t] for t in a.models}
    if a.limit:
        print("a plumbing run (--limit): nothing written")
        return 0
    rec["b5_passes"] = all(r["b5_passes"] for r in rec["models"].values())
    rec["b5_controls_fail"] = all(r["b5_control_fails"] for r in rec["models"].values())
    md = ["# Step 6, 6.1 B5 and B6: scoring and per-class IoU on step 7's stored decodes (60% crops)", "",
          f"**B5 passes: {rec['b5_passes']}; control: {rec['b5_controls_fail']}.** Worst spread over read.json, the "
          f"frozen script's confusions, GEO-Bench-2's `Confusion` and MMSeg's formula: "
          + ", ".join(f"{t} {r['b5_worst_spread']:.1e}" for t, r in rec["models"].items()) + ".", ""]
    for lv in (1, 2, 3):
        lvname = f"L{lv}"
        md += [f"## B6, {lvname}: IoU per class (×100), P-dir / P-derive / the valid-path rule, mean of the 4 models; "
               f"the class's labelled share; 1.2's ceiling", "",
               "| class | share | ceiling | P-dir | P-derive | vpr | P-chain | shortfall from the ceiling (P-dir, points of mIoU) |",
               "|---|---|---|---|---|---|---|---|"]
        for cname in MC.NAMES[lvname]:
            def mean_of(nm, key="iou"):
                return float(np.mean([rec["models"][t]["b6"][f"{nm}_L{lv}"][key][cname] for t in rec["models"]]))
            md.append(f"| {cname} | {mean_of('dir', 'share'):.3f} | {100 * mean_of('dir', 'ceiling'):.1f} | "
                      f"{100 * mean_of('dir'):.1f} | {100 * mean_of('derive'):.1f} | {100 * mean_of('vpr'):.1f} | "
                      f"{100 * mean_of('chain'):.1f} | {100 * mean_of('dir', 'shortfall_contrib'):.2f} |")
        md.append("")
    write("scoring", rec, md)
    return 0 if rec["b5_passes"] and rec["b5_controls_fail"] else 1


# ==================================================================================== B7: the void (a2seg, CPU)
def decode_cpu(tok, codes: np.ndarray, asg, rule, n_cls: int):
    """codes (n, 196) -> (void allowed, void masked): (n, 224, 224) each, by 1.2's path on the CPU."""
    import torch
    from eo.maps import decode as D
    from eo.maps.tokenizers import run_fixed
    allowed, masked = [], []
    for s in range(0, len(codes), 32):
        idx = torch.as_tensor(np.asarray(codes[s:s + 32]).astype(np.int64)).view(-1, 14, 14)
        with torch.no_grad():
            out = run_fixed(tok.decode, idx, tok.batch)
            sc = D.to_native(D.logit_scores(out, asg), 224)
            allowed.append(sc.argmax(1).to(torch.uint8).numpy())
            masked.append(D.apply_rule(sc, 0, rule, tok.output).to(torch.uint8).numpy())
    return np.concatenate(allowed), np.concatenate(masked)


def cmd_void(a) -> int:
    import torch
    import mm5b_root as MR
    from eo.maps import frozen
    torch.set_num_threads(a.threads)
    C = load_frozen()
    views = C.test_views()
    pos = C.positions(False, views)
    N = len(pos) if not a.limit else min(a.limit, len(pos))
    truth = {lv: np.asarray(np.load(C.OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos][:N]) for lv in C.LEVELS}
    lab = truth[3] > 0
    tok = frozen.load(MR.ARM_12, "cpu")
    rule = tok.frozen["rule"]
    rec = {"rule": "plan 6.1 revised (16 Dec 15:11), B7", "crops": N, "draw": 0, "threads": a.threads, "units": {}}
    out_dir = OUT / "void"
    out_dir.mkdir(parents=True, exist_ok=True)
    for unit in ["floor"] + a.models:
        for lv in C.LEVELS:
            t0 = time.time()
            asg = MC.palette_assign(f"L{lv}")
            if unit == "floor":
                codes = np.asarray(np.load(MC.ROOT / "tok" / f"MAP_b4375_224_L{lv}" / "tokens.npy",
                                           mmap_mode="r")[views.view.values[pos]])[:N]
                stored = np.asarray(np.load(STEP7 / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")[:N])
            else:
                chunks = sorted((STEP7 / "gen" / unit / f"dir{lv}").glob("chunk_[0-9][0-9][0-9][0-9].npz"))
                zs = [np.load(c) for c in chunks]
                vs = np.concatenate([z["views"] for z in zs])
                if not np.array_equal(vs, views.view.values[pos]):
                    raise SystemExit(f"{unit} dir{lv}: the chunks' views are not the read's crops in order")
                codes = np.concatenate([z[f"L{lv}"][:, 0] for z in zs])[:N]
                stored = np.asarray(np.load(STEP7 / "maps" / unit / f"dir{lv}_L{lv}.npy", mmap_mode="r")[:N, 0])
            allowed, masked = decode_cpu(tok, codes, asg, rule, C.NCLS[lv])
            agree = float((masked == stored).mean())
            void = allowed == 0
            g = truth[lv]
            ok = masked == g
            lv_rec = {"agree_with_stored": agree, "control_ok": bool(agree >= 0.999),
                      "void_share_labelled": float(void[lab].mean()), "void_share_unlabelled": float(void[~lab].mean()),
                      "acc_labelled_void": float(ok[lab & void].mean()) if (lab & void).any() else None,
                      "acc_labelled_not_void": float(ok[lab & ~void].mean()),
                      "errors_on_void_share": float((~ok & lab & void).sum() / max((~ok & lab).sum(), 1)),
                      "seconds": time.time() - t0}
            rec["units"].setdefault(unit, {})[f"L{lv}"] = lv_rec
            if not a.limit:
                np.save(out_dir / f"{unit}_L{lv}_void_share_per_crop.npy",
                        np.array([void[i][lab[i]].mean() if lab[i].any() else np.nan for i in range(N)], np.float32))
            print(f"{unit} L{lv}: agree {agree:.5f}; void on labelled {lv_rec['void_share_labelled']:.4f}, on unlabelled "
                  f"{lv_rec['void_share_unlabelled']:.4f}; acc void {lv_rec['acc_labelled_void']} vs "
                  f"{lv_rec['acc_labelled_not_void']:.4f} ({lv_rec['seconds']:.0f} s)", flush=True)
    if a.limit:
        print("a plumbing run (--limit): nothing written")
        return 0
    rec["control_ok"] = all(v["control_ok"] for u in rec["units"].values() for v in u.values())
    md = ["# Step 6, 6.1 B7: the void the model writes (draw 0 of P-dir, decoded again with the void allowed; CPU)", "",
          f"**Control (the masked CPU decode equals step 7's stored maps on ≥ 99.9% of pixels at every level): "
          f"{rec['control_ok']}.** {N} read crops (60%).", "",
          "| unit | level | agrees with stored | void on labelled px | void on unlabelled px | accuracy where void | "
          "accuracy elsewhere | errors on void px |", "|---|---|---|---|---|---|---|---|"]
    for unit, lvs in rec["units"].items():
        for lvn, v in lvs.items():
            av = "-" if v["acc_labelled_void"] is None else f"{v['acc_labelled_void']:.3f}"
            md.append(f"| {unit} | {lvn} | {v['agree_with_stored']:.5f} | {v['void_share_labelled']:.4f} | "
                      f"{v['void_share_unlabelled']:.4f} | {av} | {v['acc_labelled_not_void']:.3f} | "
                      f"{v['errors_on_void_share']:.3f} |")
    if not rec["control_ok"]:
        md.insert(2, "**The control failed: B7 reports nothing (its numbers below are not read).**")
    write("void", rec, md)
    return 0 if rec["control_ok"] else 1


# ===================================================================== the 15:50 addition: token cells (mor, CPU)
def cell_frac(lab: np.ndarray) -> np.ndarray:
    """(224, 224) labelled mask -> (196,) labelled fraction of each map token's 16 x 16 cell, row-major (the root's
    "flatten": "row-major")."""
    return lab.reshape(14, 16, 14, 16).mean((1, 3)).ravel()


def cmd_cells(a) -> int:
    """Plan, "B7's first finding, and one descriptive addition" (16 Dec 15:50): the map-token cells over unlabelled
    pixels. Every level is labelled on the same pixels (the root's R1), so L3's mask stands for all three."""
    import pandas as pd
    import mm5b_root as MR
    parts = scene_parts()
    views = pd.read_parquet(MC.ROOT / "tok" / "views.parquet")
    toks = np.load(MC.ROOT / "tok" / "MAP_b4375_224_L3" / "tokens.npy", mmap_mode="r")
    sets = {"train_60": [], "train_05": [], "read_60": []}
    void_codes = []
    t0 = time.time()
    tr0 = views[(views.split == "train") & (views.k == 0)]
    te0 = views[(views.split == "test") & (views.k == 0)]
    for st, part in sorted(parts.items()):
        if part not in ("train", "val"):
            continue
        lab = MC.read_mask(st, "L3")[0] > 0
        if part == "train":
            rows = tr0[tr0.scene == st]
            for r in rows.itertuples():
                f = cell_frac(lab[r.y0:r.y0 + 224, r.x0:r.x0 + 224])
                sets["train_60"].append(f)
                void_codes.append(np.asarray(toks[r.view])[f == 0])
            for (y0, x0, _) in MR.windows(MC.read_mask(st, "L3")[0], 0.05):
                sets["train_05"].append(cell_frac(lab[y0:y0 + 224, x0:x0 + 224]))
        else:
            for r in te0[te0.scene == st].itertuples():
                sets["read_60"].append(cell_frac(lab[r.y0:r.y0 + 224, r.x0:r.x0 + 224]))
    rec = {"rule": "plan 16 Dec 15:50 (descriptive)", "sets": {}}
    md = ["# Step 6, 6.1: the map-token cells over unlabelled pixels (descriptive; informs open item 2)", "",
          "| crops | n | pixels unlabelled | cells fully unlabelled | mixed | fully labelled |", "|---|---|---|---|---|---|"]
    expect = {"train_60": 5297, "train_05": 10116, "read_60": 1953}
    for k, v in sets.items():
        F = np.stack(v)
        if len(F) != expect[k]:
            raise SystemExit(f"{k}: {len(F)} crops, not {expect[k]}")
        r = {"crops": len(F), "unlabelled_px": float(1 - F.mean()), "cells_void": float((F == 0).mean()),
             "cells_mixed": float(((F > 0) & (F < 1)).mean()), "cells_labelled": float((F == 1).mean()),
             "crops_with_a_void_cell": float((F == 0).any(1).mean())}
        rec["sets"][k] = r
        md.append(f"| {k} | {len(F):,} | {r['unlabelled_px']:.3f} | {r['cells_void']:.3f} | {r['cells_mixed']:.3f} | "
                  f"{r['cells_labelled']:.3f} |")
    vc = np.concatenate(void_codes) if void_codes else np.zeros(0, np.uint16)
    u, c = np.unique(vc, return_counts=True)
    order = np.argsort(-c)
    rec["void_codes_train_60"] = {"cells": int(len(vc)), "distinct": int(len(u)),
                                  "top": [[int(u[i]), int(c[i]), float(c[i] / len(vc))] for i in order[:10]]}
    md += ["", f"Codes of the fully unlabelled cells (60% train crops, k = 0, L3): {len(vc):,} cells, {len(u):,} distinct "
               f"codes; the most common " + ", ".join(f"{int(u[i])} ({c[i] / len(vc):.3f})" for i in order[:5]) + ".",
           f"({time.time() - t0:.0f} s)"]
    write("cells", rec, md)
    return 0



# ============================================================================================= 6.2's report (mor, CPU)
ROOT_05 = Path("/data/enric/data/mm5b_r5/mm5b/tok")
STEP6_ROOT = Path("/data/enric/reports/paper_c/consistency/step6/root")


def cmd_classes(a) -> int:
    """6.2's report (plan, "6.2's rules and controls", 16 Dec 16:08: "Reported: each class's labelled pixels at 60% and
    at 5% (train, selection, test), and the void share per role"; descriptive, it decides nothing). For each root (the
    60% root, the 5% root) and role (the views' split: train, val = the selection scenes, test = the released val
    scenes), each level's pixels per class over the k = 0 views' crops, from the release's masks.
    Checks: (i) per role and root, the classes sum to the audit's labelled totals (data.json's A3, counted on its own
    windows) at every level; (ii) L1's and L2's counts equal L3's merged by the release's tree (MC.L3_TO_L1, L3_TO_L2);
    (iii) every count of the 60% root is at most the 5% root's (its crops are a subset, 6.2's R1'). Control: the same
    labelled count with every crop moved down one row must miss the audit's totals. The void share per role is read
    from the 5% root's VOID_224 when it exists (6.2's void stage)."""
    import pandas as pd
    roots = {"60": MC.ROOT / "tok", "05": ROOT_05}
    a3 = json.loads((OUT / "data.json").read_text())["a3"]
    part_of = {"train": "train", "val": "selection", "test": "val"}
    t0 = time.time()
    views = {r: pd.read_parquet(p / "views.parquet") for r, p in roots.items()}
    k0 = {r: v[v.k == 0] for r, v in views.items()}
    counts, shifted, bad_len = {}, {}, []
    for st in sorted(set(k0["05"].scene) | set(k0["60"].scene)):
        masks = {lv: MC.read_mask(st, lv)[0] for lv in ("L1", "L2", "L3")}
        for r, v in k0.items():
            for row in v[v.scene == st].itertuples():
                for lv, m in masks.items():
                    c = np.bincount(m[row.y0:row.y0 + 224, row.x0:row.x0 + 224].ravel().astype(np.int64))
                    n = len(MC.NAMES[lv]) + 1
                    if len(c) > n:
                        bad_len.append((st, lv, len(c)))
                        c = c[:n]
                    key = (r, row.split, lv)
                    counts[key] = counts.get(key, np.zeros(n, np.int64)) + np.pad(c, (0, n - len(c)))
                sh = masks["L3"][row.y0 + 1:row.y0 + 225, row.x0:row.x0 + 224]
                shifted[(r, row.split)] = shifted.get((r, row.split), 0) + int((sh > 0).sum())
    checks = {"no_class_beyond_the_names": not bad_len, "sums": {}, "tree": {}, "subset": {}, "ctrl_shifted_equal": {}}
    for r in roots:
        for sp, part in part_of.items():
            want = a3[part][f"c{r}_labelled"]
            checks["sums"][f"{r}/{sp}"] = all(int(counts[(r, sp, lv)][1:].sum()) == want for lv in ("L1", "L2", "L3"))
            l3 = counts[(r, sp, "L3")]
            ok = True
            for lv, tree in (("L1", MC.L3_TO_L1), ("L2", MC.L3_TO_L2)):
                merged = np.zeros(len(MC.NAMES[lv]) + 1, np.int64)
                merged[0] = l3[0]
                for i, j in tree.items():
                    merged[j] += l3[i]
                ok = ok and bool(np.array_equal(merged, counts[(r, sp, lv)]))
            checks["tree"][f"{r}/{sp}"] = ok
            checks["ctrl_shifted_equal"][f"{r}/{sp}"] = shifted[(r, sp)] == want
    for sp in part_of:
        checks["subset"][sp] = all(bool((counts[("60", sp, lv)] <= counts[("05", sp, lv)]).all())
                                   for lv in ("L1", "L2", "L3"))
    passes = (checks["no_class_beyond_the_names"] and all(checks["sums"].values()) and all(checks["tree"].values())
              and all(checks["subset"].values()))
    controls_fail = not any(checks["ctrl_shifted_equal"].values())
    void = None
    vf = ROOT_05 / "VOID_224" / "void.npy"
    if vf.exists():
        vm = np.load(vf)
        v5 = views["05"]
        void = {sp: {"k0": float(vm[v5.view.values[(v5.split == sp) & (v5.k == 0)]].mean()),
                     "all_views": float(vm[v5.view.values[v5.split == sp]].mean()),
                     "in_60_k0": float(vm[v5.view.values[(v5.split == sp) & (v5.k == 0) & v5.in_60]].mean()),
                     "not_in_60_k0": float(vm[v5.view.values[(v5.split == sp) & (v5.k == 0) & ~v5.in_60]].mean())}
                for sp in part_of}
    rec = {"rule": "plan 6.2's rules (16 Dec 16:08), reported items; descriptive", "passes": passes,
           "controls_fail": controls_fail, "checks": checks, "bad_len": bad_len, "void_share": void,
           "crops_k0": {f"{r}/{sp}": int(((k0[r].split == sp)).sum()) for r in roots for sp in part_of},
           "counts": {f"{r}/{sp}/{lv}": counts[(r, sp, lv)].tolist() for r in roots for sp in part_of
                      for lv in ("L1", "L2", "L3")}}
    role = {"train": "train", "val": "selection", "test": "test"}
    md = ["# Step 6, 6.2: each class's labelled pixels at 60% and at 5%, and the void share per role (descriptive)", "",
          f"**Checks pass: {passes}** (the classes sum to the audit's totals {all(checks['sums'].values())}; L1 and L2 "
          f"are L3 merged by the release's tree {all(checks['tree'].values())}; the 60% root's counts are at most the "
          f"5% root's {all(checks['subset'].values())}; no class id beyond the names {checks['no_class_beyond_the_names']}). "
          f"**Control fails: {controls_fail}** (crops moved down one row reproduce the totals: "
          f"{checks['ctrl_shifted_equal']}).", "",
          "Crops at k = 0: " + ", ".join(f"{role[sp]} {rec['crops_k0']['60/' + sp]:,} at 60% and "
                                          f"{rec['crops_k0']['05/' + sp]:,} at 5%" for sp in part_of) + "."]
    for lv in ("L1", "L2", "L3"):
        md += ["", f"## {lv}: labelled pixels (millions) per class", "",
               "| class | train 60% | train 5% | × | selection 60% | selection 5% | × | test 60% | test 5% | × |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for i, name in enumerate(MC.NAMES[lv], start=1):
            cells = []
            for sp in part_of:
                c6, c5 = int(counts[("60", sp, lv)][i]), int(counts[("05", sp, lv)][i])
                cells += [f"{c6 / 1e6:.2f}", f"{c5 / 1e6:.2f}", f"{c5 / c6:.2f}" if c6 else "–"]
            md.append(f"| {i} {name} | " + " | ".join(cells) + " |")
        cells = []
        for sp in part_of:
            c6, c5 = int(counts[("60", sp, lv)][1:].sum()), int(counts[("05", sp, lv)][1:].sum())
            cells += [f"{c6 / 1e6:.1f}", f"{c5 / 1e6:.1f}", f"{c5 / c6:.2f}"]
        md.append("| all labelled | " + " | ".join(cells) + " |")
    if void:
        md += ["", "## The void share per role (the 5% root's VOID_224: the share of map cells with no labelled pixel)",
               "", "| role | k = 0 | all views | its 60% crops (k = 0) | the crops new at 5% (k = 0) |", "|---|---|---|---|---|"]
        for sp in part_of:
            d = void[sp]
            md.append(f"| {role[sp]} | {d['k0']:.4f} | {d['all_views']:.4f} | {d['in_60_k0']:.4f} | "
                      f"{d['not_in_60_k0']:.4f} |")
    else:
        md += ["", "The void share per role: the 5% root has no VOID_224 yet (6.2's void stage)."]
    md += ["", f"({time.time() - t0:.0f} s)"]
    STEP6_ROOT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = sha256(Path(__file__))
    rec["written"] = now()
    (STEP6_ROOT / "classes.json").write_text(json.dumps(rec, indent=1, default=float))
    (STEP6_ROOT / "classes.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0 if passes and controls_fail else 1


# ============================================================================================= B4 (a2seg, GPU)
B4_TOL = 0.005          # the overall medians must reproduce R5's recorded ones within this (another card), or no read


def per_band_rt(T, SC, D, C, tok, x_in, ref_phys: np.ndarray, to_phys, exclude=()) -> dict:
    """step2_contract.roundtrip's measure (rmse_z_ml7: both images v1-standardized, a 7 x 7 box filter per channel,
    pixels with a finite reference), kept per channel as well as overall. Channels are filtered independently, so the
    per-band mean squares recompose the overall one exactly (checked here against continuous_metrics' own number)."""
    import torch
    from scipy.ndimage import uniform_filter
    recs = []
    for i in range(0, len(x_in), 8):
        with torch.no_grad():
            t = T.encode(tok, x_in[i:i + 8])
            y = T.decode(tok, t, timesteps=SC.TIMESTEPS, seed=SC.SEED).float()
        recs.append(to_phys(y).cpu().numpy())
    rec_phys = np.concatenate(recs)
    mean = np.array(C.V1_TOK_MEAN["S2L2A"], np.float32)[:, None, None]
    std = np.array(C.V1_TOK_STD["S2L2A"], np.float32)[:, None, None]
    win = (1, D.ML_WINDOW, D.ML_WINDOW)
    overall, worst_recompose = [], 0.0
    per = np.full((len(ref_phys), 12), np.nan)
    for n, (ref, rp) in enumerate(zip(ref_phys, rec_phys)):
        ref = ref.copy()
        if exclude:
            ref[list(exclude)] = np.nan
        rz = (rp - mean) / std
        overall.append(D.continuous_metrics(rz, rp, ref, "S2L2A")["rmse_z_ml7"])
        ref_z = (ref - mean) / std
        ok = ~np.isnan(ref_z)
        ref_ml = uniform_filter(np.where(ok, ref_z, 0.0), size=win)
        rec_ml = uniform_filter(rz, size=win)
        se, cnt = 0.0, 0
        for c in range(12):
            if ok[c].any():
                d2 = (ref_ml[c][ok[c]] - rec_ml[c][ok[c]]) ** 2
                per[n, c] = float(np.sqrt(d2.mean()))
                se += float(d2.sum())
                cnt += int(ok[c].sum())
        worst_recompose = max(worst_recompose, abs(np.sqrt(se / cnt) - overall[-1]))
    msq = np.nanmean(per ** 2, 0)
    return {"overall": {"median": float(np.median(overall)), "mean": float(np.mean(overall))},
            "per_band_median": np.nanmedian(per, 0).tolist(), "per_band_mean": np.nanmean(per, 0).tolist(),
            "share_of_squared_error": (msq / np.nansum(msq)).tolist(), "per_crop": per.tolist(),
            "recompose_worst": worst_recompose}


def cmd_b4(a) -> int:
    """B4 (plan 6.1, and its revision of 16 Dec 15:11): R5's round trip split by band on R5's 24 MM-5B train crops,
    and the 24 TerraMesh rows of R5's reference decoded in the same process. Flag: a band more than 50% worse than
    TerraMesh's same band. Control: the crops read in the "10 m first" order worsen the overall round trip."""
    import pandas as pd
    import torch
    import mm5b_root as MR
    for p in ("eo", "eo/scripts", "eo/experiments/bigearthnet", "eo/experiments/segmentation"):
        sys.path.insert(0, str(REPO / p))
    import step2_contract as SC  # noqa: E402
    import decode_eo as D  # noqa: E402
    from eo.geobench import s2 as G
    from eo.terramesh_tok import contract as C, preprocess as P, tokenizers as T
    dev = a.device
    if dev == "cuda" and not a.expect_gpu:
        raise SystemExit("B4 on a GPU names its card: --expect-gpu \"GTX TITAN X\"")
    gpu = MR.expect_gpu(a.expect_gpu) if dev == "cuda" else "cpu (plumbing)"
    if dev != "cuda" and not a.limit:
        raise SystemExit("B4 on the CPU is a plumbing run only: pass --limit")
    t0 = time.time()
    tok = T.build("S2L2A", dev)
    torch.set_float32_matmul_precision("highest")            # terratorch's import sets "medium"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    gate = json.loads((MR.REPORT / "gate.json").read_text())["R5"]
    r5_prod = gate["roundtrip"]["production"]["rmse_z_ml7"]["median"]
    r5_tm = gate["references"]["terramesh_rt_ml7_median"]
    order12 = list(C.BAND_ORDER["S2L2A"])
    assert order12 == list(G.ORDER), (order12, G.ORDER)
    excl = [G.ORDER.index(b) for b in G.MISSING]
    # MM-5B: R5's 24 crops, exactly as gate_r5 drew them
    _, inputs = MR.load_index()
    tr = inputs[(inputs.split == "train") & (inputs.k == 0)].reset_index(drop=True)
    pk = np.sort(np.random.default_rng(0).choice(len(tr), SC.N_RT, replace=False))
    if tr.sample_id[pk].tolist() != gate["crops"]:
        raise SystemExit("the 24 crops are not R5's")
    if a.limit:
        pk = pk[: a.limit]
    raw24, sub24 = MR.raw_crops(tr.iloc[pk], MR.Scenes())
    x12, _ = MR.physical(raw24, sub24, dev)
    prod = per_band_rt(T, SC, D, C, tok, G._finish(x12, True, None, 1.0), x12.cpu().numpy(), G.destandardize, excl)
    # the control: the stored channels read as if they were in the "10 m first" order
    H = ALTS["ten_m_first"]
    perm = [H.index(b) for b in BANDS]                       # BANDS[i] is held by stored channel H.index(BANDS[i])
    x12c, _ = MR.physical(np.ascontiguousarray(raw24[:, perm]), sub24, dev)
    ctrl = per_band_rt(T, SC, D, C, tok, G._finish(x12c, True, None, 1.0), x12c.cpu().numpy(), G.destandardize, excl)
    # TerraMesh: R5's reference rows (step2_contract.terramesh_reference), decoded here
    tidx = pd.read_parquet(SC.TM_VAL / "tok_index.parquet")
    shard = tidx[tidx.corpus == "majortom"].source_shard.iloc[0]
    trows = tidx[tidx.source_shard == shard].row.values[:SC.N_RT]
    if a.limit:
        trows = trows[: a.limit]
    raw = D.read_rasters("S2L2A", trows)
    ref = np.stack([P.center_crop((r[0] if r.ndim == 4 else r).astype(np.float32)) for r in raw])
    z = torch.cat([P.prepare(r, "S2L2A", device=dev)[0] for r in raw])
    tm = per_band_rt(T, SC, D, C, tok, z, ref, G.destandardize)
    bands10 = [order12.index(b) for b in BANDS]
    ratio = {b: prod["per_band_median"][i] / tm["per_band_median"][i] for b, i in zip(BANDS, bands10)}
    flags = [b for b, v in ratio.items() if v > 1.5]
    plumbing = {"mm5b_vs_r5": abs(prod["overall"]["median"] - r5_prod), "terramesh_vs_r5": abs(tm["overall"]["median"] - r5_tm),
                "recompose_worst": max(prod["recompose_worst"], tm["recompose_worst"], ctrl["recompose_worst"])}
    plumbing_ok = bool(plumbing["mm5b_vs_r5"] <= B4_TOL and plumbing["terramesh_vs_r5"] <= B4_TOL
                       and plumbing["recompose_worst"] <= 1e-4)
    rec = {"rule": "plan 6.1 (B4) and its revision of 16 Dec 15:11", "gpu": gpu, "crops": gate["crops"],
           "terramesh_rows": trows.tolist(), "r5_recorded": {"mm5b": r5_prod, "terramesh": r5_tm},
           "plumbing": plumbing, "plumbing_ok": plumbing_ok, "mm5b": prod, "terramesh": tm, "control_ten_m_first": ctrl,
           "ratio_per_band": ratio, "flagged": flags,
           "control_worsens": bool(ctrl["overall"]["median"] > prod["overall"]["median"]), "seconds": time.time() - t0}
    md = ["# Step 6, 6.1 B4: the S2 round trip by band (R5's 24 MM-5B crops; R5's 24 TerraMesh rows, same process)", "",
          f"**Flagged bands (more than 50% worse than TerraMesh's): {flags or 'none'}. Control (\"10 m first\" worsens the "
          f"round trip): {rec['control_worsens']}. Plumbing (overall medians within {B4_TOL} of R5's, per-band recomposition "
          f"within 1e-4): {plumbing_ok}.**" + ("" if plumbing_ok else " **Plumbing failed: nothing below is read.**"), "",
          f"Overall rmse_z_ml7 median: MM-5B {prod['overall']['median']:.4f} (R5 recorded {r5_prod:.4f}), TerraMesh "
          f"{tm['overall']['median']:.4f} (recorded {r5_tm:.4f}), control {ctrl['overall']['median']:.4f}. Card: {gpu}.", "",
          "| band | MM-5B median | TerraMesh median | ratio | flag (> 1.5) | MM-5B share of squared error | control median |",
          "|---|---|---|---|---|---|---|"]
    for b, i in zip(BANDS, bands10):
        md.append(f"| {b} | {prod['per_band_median'][i]:.4f} | {tm['per_band_median'][i]:.4f} | {ratio[b]:.2f} | "
                  f"{ratio[b] > 1.5} | {prod['share_of_squared_error'][i]:.3f} | {ctrl['per_band_median'][i]:.4f} |")
    if a.limit:
        print("\n".join(md[4:]))
        print(f"a plumbing run (--limit {a.limit}, {dev}): nothing written; recomposition worst "
              f"{plumbing['recompose_worst']:.2e}; {time.time() - t0:.0f} s")
        return 0
    write("b4", rec, md)
    return 0 if plumbing_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("a2")
    p = sub.add_parser("terramesh")
    p.add_argument("--per-shard", type=int, default=40)
    p = sub.add_parser("scan")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n-sample", type=int, default=1_000_000)
    p.add_argument("--n-ctrl", type=int, default=200_000)
    sub.add_parser("data")
    p = sub.add_parser("scoring")
    p.add_argument("--models", nargs="+", default=["hfull42", "hfull43", "s42", "s43"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("void")
    p.add_argument("--models", nargs="+", default=["s42", "hfull42"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    sub.add_parser("cells")
    sub.add_parser("classes")
    p = sub.add_parser("b4")
    p.add_argument("--expect-gpu", default="")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    return {"a2": cmd_a2, "terramesh": cmd_terramesh, "scan": cmd_scan, "data": cmd_data, "scoring": cmd_scoring,
            "void": cmd_void, "cells": cmd_cells, "classes": cmd_classes, "b4": cmd_b4}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
