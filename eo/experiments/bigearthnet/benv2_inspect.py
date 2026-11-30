#!/usr/bin/env python
"""A4, BEN v2 Step 1: inspect GEO-Bench-2's BigEarthNet v2 before any input contract is written (`a2seg`, CPU).

    python eo/experiments/bigearthnet/benv2_inspect.py [--n-train 2000 --n-val 1000] [--out /data/enric/reports/benv2/step1]

The file is the one GeoBenchV2 0.9 pins (`datasets/benv2.py`): aialliance/benv2 at 20ac9131, one tortilla,
sha256 821c2f42... (checked by /data/enric/data/geobench2/benv2/download.sh). GEO-Bench-2 built it with
`generate_benchmark/benv2.py`: random 20,000 / 4,000 / 4,000 subsets (random_state 24) of reBEN's official
train / validation / test splits; S1 written as (VH, VV), whereas the loader names band 0 "VV"; all 12 S2 bands
read at 120 x 120 with bilinear resampling (so the 20 m and 60 m bands arrive already upsampled), int32.

What it reports, and the control that shows each check can fail:
  - rows per split and the metadata columns; test rows are only COUNTED: no test raster or label is opened;
  - labels (train, val): per-class counts, labels per patch, the names against eo/ben/labels.NEW_LABELS;
  - S1 band identity: band 0 and band 1 means over the sampled patches, and the share of patches where band 1 > band 0
    (VV is brighter than VH over land; the contract's S1GRD means are VV -12.6, VH -20.3 dB).
    Control: the same statistic on the bands swapped must flip;
  - S1 units: dB if the values sit in about [-50, +10]; non-finite counts;
  - S2 BOA offset: clean.py's cross-check, every band's 1st percentile > 900 DN (96% of offset scenes, 1-8% of clean
    ones, by the evidence in eo/terramesh_tok/clean.py). Control: the same rule on the patches + 1,000 DN must fire on
    nearly all of them;
  - S2: dtype, shape, per-band percentiles, zero (no-data) pixels; dates (from patch_id), countries, snow/cloud flags.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.ben import labels as L                     # noqa: E402
from eo.terramesh_tok import contract as C          # noqa: E402

FILE = Path("/data/enric/data/geobench2/benv2/geobench_benv2.tortilla")
SHA256 = "821c2f429c3e85c158c758bbb215bf61170a2451a11284efaf0f89cef97e468a"
REV = "20ac91314d2959d585faef744e07a2beb219759d"
OUT = Path("/data/enric/reports/benv2/step1")
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")   # generator order
S1_FILE_ORDER = ("VH", "VV")                        # generator: s1_bands = ["VH", "VV"]
P1_LIMIT = 900                                      # clean.py's cross-check: every band's 1st percentile above it
ALIAS = {"Transitional woodland, shrub": "Transitional woodland/shrub"}   # GEO-Bench-2 spelling -> SMARTIES'


def date_of(patch_id: str) -> str | None:
    seg = patch_id.split("_")
    return seg[2][:8] if len(seg) > 2 and seg[2][:8].isdigit() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    import rasterio
    import tacoreader

    df = tacoreader.load(str(FILE))
    cols = list(df.columns)
    split = np.asarray(df["tortilla:data_split"].values)
    counts = {str(k): int(v) for k, v in zip(*np.unique(split, return_counts=True))}
    res = {"file": str(FILE), "sha256_expected": SHA256, "revision": REV, "columns": cols, "rows_per_split": counts}
    print("rows per split:", counts, "\ncolumns:", cols, flush=True)

    # ---- metadata of train and val only (test rows: counted above, nothing else) ----
    meta = {}
    for s in ("train", "validation"):
        pos = np.flatnonzero(split == s)
        sub = df.iloc[pos]
        labs = [list(x) for x in sub["labels"].values]
        names = collections.Counter(n for l in labs for n in l)
        ids = [str(x) for x in sub["patch_id"].values]
        dates = collections.Counter(d[:6] for d in (date_of(i) for i in ids) if d)
        tiles = collections.Counter(i.split("_")[5] if len(i.split("_")) > 5 else "?" for i in ids)
        baselines = collections.Counter(i.split("_")[3] if len(i.split("_")) > 3 else "?" for i in ids)
        m = {"n": int(len(pos)), "label_counts": dict(sorted(names.items(), key=lambda kv: -kv[1])),
             "labels_per_patch": {"mean": float(np.mean([len(l) for l in labs])),
                                  "hist": dict(collections.Counter(len(l) for l in labs))},
             "months": dict(sorted(dates.items())), "n_tiles": len(tiles), "baselines": dict(baselines),
             "patch_id_examples": ids[:3]}
        for c in ("country", "contains_seasonal_snow", "contains_cloud_or_shadow", "add_test_split"):
            if c in cols:
                m[c] = {str(k): int(v) for k, v in collections.Counter(sub[c].values).items()}
        meta[s] = m
    gb2_names = set(n for s in meta for n in meta[s]["label_counts"])
    mapped = {ALIAS.get(n, n) for n in gb2_names}
    res["labels"] = {"names_seen": sorted(gb2_names), "all_in_NEW_LABELS_after_alias": sorted(mapped) == sorted(
        set(L.NEW_LABELS) & mapped), "missing_from_data": sorted(set(L.NEW_LABELS) - mapped),
        "unknown": sorted(mapped - set(L.NEW_LABELS))}
    res["meta"] = meta
    print("labels:", res["labels"], flush=True)

    # ---- rasters of a seeded sample of train and val ----
    rng = np.random.default_rng(a.seed)
    pick = np.concatenate([rng.choice(np.flatnonzero(split == "train"), a.n_train, replace=False),
                           rng.choice(np.flatnonzero(split == "validation"), a.n_val, replace=False)])
    s1_means, s1_brighter, s1_nonfinite, s1_minmax = [], [], 0, [np.inf, -np.inf]
    s2_p1, s2_zero, s2_dtype, s2_shape, s1_dtype, s1_shape = [], 0, set(), set(), set(), set()
    band_q = {b: [] for b in S2_BANDS}
    for k, p in enumerate(pick):
        row = df.read(int(p))
        with rasterio.open(row.read(0)) as src:            # s1 (the loader's read(0))
            s1 = src.read().astype(np.float64)
            s1_dtype.add(str(src.dtypes[0])); s1_shape.add(tuple(s1.shape))
        with rasterio.open(row.read(1)) as src:            # s2
            s2 = src.read()
            s2_dtype.add(str(src.dtypes[0])); s2_shape.add(tuple(s2.shape))
        fin = np.isfinite(s1)
        s1_nonfinite += int((~fin).sum())
        if fin.any():
            s1_minmax = [min(s1_minmax[0], float(s1[fin].min())), max(s1_minmax[1], float(s1[fin].max()))]
        s1_means.append([float(np.nanmean(np.where(fin[j], s1[j], np.nan))) for j in range(2)])
        s1_brighter.append(s1_means[-1][1] > s1_means[-1][0])
        s2f = s2.reshape(12, -1).astype(np.float64)
        s2_zero += int((s2f == 0).all(axis=0).sum())
        s2_p1.append(np.percentile(s2f, 1, axis=1))
        for j, b in enumerate(S2_BANDS):
            band_q[b].append(np.percentile(s2f[j], [1, 50, 99]))
        if k % 500 == 0:
            print(f"  read {k}/{len(pick)}", flush=True)
    s1_means = np.asarray(s1_means)
    s2_p1 = np.asarray(s2_p1)
    rule = (s2_p1 > P1_LIMIT).all(axis=1)
    rule_ctrl = ((s2_p1 + 1000) > P1_LIMIT).all(axis=1)
    swapped = s1_means[:, ::-1]
    res["s1"] = {
        "file_order_by_generator": S1_FILE_ORDER, "dtype": sorted(s1_dtype), "shape": [list(x) for x in s1_shape],
        "band0_mean": float(np.nanmean(s1_means[:, 0])), "band1_mean": float(np.nanmean(s1_means[:, 1])),
        "share_band1_brighter": float(np.mean(s1_brighter)),
        "control_swapped_share_band1_brighter": float(np.mean(swapped[:, 1] > swapped[:, 0])),
        "contract_S1GRD_mean_vv_vh": list(C.V1_TOK_MEAN["S1GRD"]), "finite_min_max": s1_minmax,
        "nonfinite_pixels": s1_nonfinite}
    res["s2"] = {
        "dtype": sorted(s2_dtype), "shape": [list(x) for x in s2_shape], "all_zero_pixels": s2_zero,
        "offset_rule_share": float(rule.mean()), "offset_rule_control_plus1000_share": float(rule_ctrl.mean()),
        "offset_rule": f"every band's 1st percentile > {P1_LIMIT} DN (clean.py: 96% of offset scenes, 1-8% of clean)",
        "band_percentiles_median_over_patches": {b: [float(x) for x in np.median(np.asarray(v), axis=0)]
                                                for b, v in band_q.items()},
        "contract_S2L2A_mean": [float(x) for x in C.V1_TOK_MEAN["S2L2A"]]}
    res["sample"] = {"n_train": a.n_train, "n_val": a.n_val, "seed": a.seed}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inspect.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("rows_per_split", "labels", "s1", "s2")}, indent=1, default=str))
    print("wrote", out / "inspect.json")


if __name__ == "__main__":
    main()
