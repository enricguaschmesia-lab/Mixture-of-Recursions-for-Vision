#!/usr/bin/env python
"""reBEN's pixel-level reference maps for GEO-Bench-2's BigEarthNet v2, train and val only (A4 output design, `a2seg`).

    python -I eo/experiments/bigearthnet/benv2_design_refmaps.py pack     # stream the archive, keep train + val maps
    python -I eo/experiments/bigearthnet/benv2_design_refmaps.py check    # labels from maps, the token-grid ceilings

THE SOURCE. reBEN (BigEarthNet v2.0, Zenodo record 10891137, v2.0.0, CDLA-Permissive-1.0): `Reference_Maps.tar.zst`,
282,391,301 bytes, md5 95d85a22…, fetched by /data/enric/data/reben/download.sh. Members are
`Reference_Maps/<tile>/<patch id>/<patch id>_reference_map.tif`: 120 x 120 uint16 GeoTIFFs at 10 m holding CORINE Land
Cover 2018 Level-3 codes (111 … 523), nodata 0. GEO-Bench-2's BEN v2 is a subset of reBEN, joined here by S2 patch id.

TEST MAPS ARE NEVER READ. `pack` decodes a member only if its patch id is in GEO-Bench-2's train or val split
(index.parquet); a test patch's map passes through the decompressor as bytes and is neither decoded nor stored. The
packed array holds train and val rows only, and `meta.json` records that no test id was decoded.

`pack` writes /data/enric/data/reben/benv2_refmaps/{maps.npy (N, 120, 120) uint16, rows.npy (N,) BEN v2 index rows,
meta.json}, rows in index order (train then val as they occur in the index).

`check` (deciding nothing; it informs the designs of docs/plans/a4_ben_v2_design.md):
  * the 19-class labels from each map: a class is present iff at least t of its pixels are (CORINE code -> v1's 43
    names -> SMARTIES' grouping, eo/ben/labels.to_19, so codes outside the 19 classes drop as they do for v1), against
    labels19, per t; controls: another patch's map (the next row), and a mapping with two classes swapped;
  * the token grid: the map's area fractions on the 14 x 14 grid of the input tokens (cell (r, c) covers original pixels
    [r * 120/14, (r + 1) * 120/14), exactly area-weighted), the dominant category per cell (19 classes, "other" =
    codes outside the 19 classes and nodata), and the macro F1 at 0.5 (eo/eval/ben.f1_macro_tm) of the label set read
    as the union of dominant classes: the ceiling of a design whose output is one class token per cell;
  * per class: area fractions of present classes, and the share of present (patch, class) pairs that dominate no cell.

Writes /data/enric/reports/benv2/design/refmaps/check.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))                     # run with python -I: the repo root, explicitly
from eo.ben import labels as L  # noqa: E402

ARCHIVE = Path("/data/enric/data/reben/download/Reference_Maps.tar.zst")
ARCHIVE_MD5 = "95d85a222fa983faddcac51a19f28917"
ARCHIVE_BYTES = 282_391_301
INDEX = Path("/data/enric/data/geobench2/benv2/tok/index.parquet")
LABELS19 = Path("/data/enric/data/geobench2/benv2/tok/labels19.npy")
OUT = Path("/data/enric/data/reben/benv2_refmaps")
REPORT = Path("/data/enric/reports/benv2/design/refmaps")
NATIVE = 120
GRID = 14

#: CORINE Land Cover Level-3 codes -> BigEarthNet v1's 43 label names (v1's label_indices.json), plus 335, which v1
#: never met. eo/ben/labels.to_19 then groups or drops each name exactly as it does for v1.
CLC_NAME = {
    111: "Continuous urban fabric", 112: "Discontinuous urban fabric", 121: "Industrial or commercial units",
    122: "Road and rail networks and associated land", 123: "Port areas", 124: "Airports",
    131: "Mineral extraction sites", 132: "Dump sites", 133: "Construction sites", 141: "Green urban areas",
    142: "Sport and leisure facilities", 211: "Non-irrigated arable land", 212: "Permanently irrigated land",
    213: "Rice fields", 221: "Vineyards", 222: "Fruit trees and berry plantations", 223: "Olive groves",
    231: "Pastures", 241: "Annual crops associated with permanent crops", 242: "Complex cultivation patterns",
    243: "Land principally occupied by agriculture, with significant areas of natural vegetation",
    244: "Agro-forestry areas", 311: "Broad-leaved forest", 312: "Coniferous forest", 313: "Mixed forest",
    321: "Natural grassland", 322: "Moors and heathland", 323: "Sclerophyllous vegetation",
    324: "Transitional woodland/shrub", 331: "Beaches, dunes, sands", 332: "Bare rock", 333: "Sparsely vegetated areas",
    334: "Burnt areas", 335: "Glaciers and perpetual snow", 411: "Inland marshes", 412: "Peatbogs",
    421: "Salt marshes", 422: "Salines", 423: "Intertidal flats", 511: "Water courses", 512: "Water bodies",
    521: "Coastal lagoons", 522: "Estuaries", 523: "Sea and ocean",
}
OTHER = L.N_CLASSES          # category 19: a code outside the 19 classes, or nodata (0)
N_CAT = L.N_CLASSES + 1


def code_to_class() -> np.ndarray:
    """(1024,) int: CORINE code -> 19-class index, or OTHER (dropped codes, nodata, anything unknown)."""
    lut = np.full(1024, OTHER, dtype=np.int64)
    for code, name in CLC_NAME.items():
        idx, dropped = L.to_19([name])
        if idx:
            lut[code] = idx[0]
    return lut


def split_ids():
    import pandas as pd
    idx = pd.read_parquet(INDEX)
    keep = idx[idx["split"].isin(["train", "val"])]
    test = set(idx.loc[idx["split"] == "test", "patch_id"].astype(str))
    return idx, keep, test


# ------------------------------------------------------------------------------------------------------------ pack
def pack(a):
    from rasterio.io import MemoryFile
    if ARCHIVE.stat().st_size != ARCHIVE_BYTES:
        sys.exit(f"{ARCHIVE}: {ARCHIVE.stat().st_size} bytes, expected {ARCHIVE_BYTES}")
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with open(ARCHIVE, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            md5.update(b)
            sha.update(b)
    if md5.hexdigest() != ARCHIVE_MD5:
        sys.exit(f"{ARCHIVE}: md5 {md5.hexdigest()}, expected {ARCHIVE_MD5}")
    idx, keep, test = split_ids()
    want = {pid: i for i, pid in enumerate(keep["patch_id"].astype(str))}
    if len(want) != len(keep):
        sys.exit("duplicate patch ids among train + val")
    maps = np.zeros((len(keep), NATIVE, NATIVE), dtype=np.uint16)
    found = np.zeros(len(keep), dtype=bool)
    n_members = n_files = n_test_seen = 0
    decoded_test = 0
    profiles = set()
    t0 = time.time()
    p = subprocess.Popen(["zstd", "-dc", str(ARCHIVE)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
        for m in tf:
            n_members += 1
            if not m.isfile():
                continue
            n_files += 1
            parts = m.name.split("/")
            pid = parts[2] if len(parts) >= 4 else None
            if pid is None or not parts[-1].endswith("_reference_map.tif") or parts[-1] != f"{pid}_reference_map.tif":
                sys.exit(f"unexpected member {m.name}")
            if pid in test:
                n_test_seen += 1            # its bytes pass by; never decoded
                continue
            j = want.get(pid)
            if j is None:
                continue
            if found[j]:
                sys.exit(f"{pid}: two maps")
            with MemoryFile(tf.extractfile(m).read()) as mf, mf.open() as ds:
                arr = ds.read()
                profiles.add((arr.shape, str(arr.dtype), ds.nodata, round(float(ds.transform[0]), 3)))
            if arr.shape != (1, NATIVE, NATIVE) or arr.dtype != np.uint16:
                sys.exit(f"{pid}: {arr.shape} {arr.dtype}")
            maps[j] = arr[0]
            found[j] = True
    if p.wait() != 0:
        sys.exit("zstd failed")
    rows = keep["row"].to_numpy(np.int64)
    missing = [str(x) for x in keep["patch_id"][~found]]
    assert decoded_test == 0
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "maps.npy", maps[found])
    np.save(OUT / "rows.npy", rows[found])
    codes, counts = np.unique(maps[found], return_counts=True)
    meta = {"archive": str(ARCHIVE), "bytes": ARCHIVE_BYTES, "md5": md5.hexdigest(), "sha256": sha.hexdigest(),
            "zenodo_record": 10891137, "version": "2.0.0", "license": "CDLA-Permissive-1.0",
            "members": n_members, "files": n_files, "test_members_passed_undecoded": n_test_seen,
            "test_maps_decoded": decoded_test, "wanted_train_val": len(want), "found": int(found.sum()),
            "missing": missing[:50], "n_missing": len(missing),
            "found_by_split": {s: int(found[(keep["split"] == s).to_numpy()].sum()) for s in ("train", "val")},
            "profiles": sorted(str(x) for x in profiles),
            "codes": {int(c): int(n) for c, n in zip(codes, counts)},
            "unknown_codes": [int(c) for c in codes if c != 0 and int(c) not in CLC_NAME],
            "maps_sha256": hashlib.sha256(np.ascontiguousarray(maps[found]).tobytes()).hexdigest(),
            "rows_sha256": hashlib.sha256(np.ascontiguousarray(rows[found]).tobytes()).hexdigest(),
            "seconds": round(time.time() - t0, 1), "script": "eo/experiments/bigearthnet/benv2_design_refmaps.py"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("codes", "missing")}, indent=2))


# ----------------------------------------------------------------------------------------------------------- check
def overlap_matrix(n_in: int = NATIVE, n_out: int = GRID) -> np.ndarray:
    """(n_out, n_in): the length of original pixel j's interval [j, j+1) inside cell i's [i n_in/n_out, (i+1) n_in/n_out)."""
    w = np.zeros((n_out, n_in))
    step = n_in / n_out
    for i in range(n_out):
        lo, hi = i * step, (i + 1) * step
        for j in range(int(np.floor(lo)), min(int(np.ceil(hi)), n_in)):
            w[i, j] = max(0.0, min(hi, j + 1) - max(lo, j))
    return w


def cell_fractions(cat: np.ndarray) -> np.ndarray:
    """cat (N, 120, 120) category ids 0..N_CAT-1 -> (N, N_CAT, 14, 14) area fractions per cell (each cell sums to 1)."""
    w = overlap_matrix()
    area = w.sum(1)[:, None] * w.sum(1)[None, :]
    out = np.zeros((cat.shape[0], N_CAT, GRID, GRID), dtype=np.float32)
    for k in range(N_CAT):
        oh = (cat == k).astype(np.float64)
        out[:, k] = (w @ oh @ w.T) / area                         # (14, 120) @ (N, 120, 120) @ (120, 14)
    return out


def labels_from_map(cat: np.ndarray, min_pixels: int = 1) -> np.ndarray:
    """(N, 120, 120) categories -> (N, 19) bool: class c present iff at least min_pixels of its pixels are."""
    cnt = np.stack([(cat == c).sum((1, 2)) for c in range(L.N_CLASSES)], 1)
    return cnt >= min_pixels


def check(a):
    import pandas as pd
    from eo.eval.ben import f1_macro_tm
    maps = np.load(OUT / "maps.npy")
    rows = np.load(OUT / "rows.npy")
    meta = json.loads((OUT / "meta.json").read_text())
    idx = pd.read_parquet(INDEX)
    y_all = np.load(LABELS19)
    split = idx["split"].astype(str).to_numpy()[rows]
    if (split == "test").any():
        sys.exit("a test row among the packed maps")
    y = y_all[rows].astype(bool)
    if (y_all[rows] < 0).any():
        sys.exit("an unlabelled row among train + val")
    lut = code_to_class()
    cat = lut[maps.astype(np.int64)]
    res = {"n": int(len(rows)), "n_by_split": {s: int((split == s).sum()) for s in ("train", "val")},
           "meta_found": meta["found"], "other_pixel_share": float((cat == OTHER).mean()),
           "nodata_pixel_share": float((maps == 0).mean())}

    # 1. labels from maps, by minimum pixel count
    rep = {}
    for t in (1, 2, 5, 10, 20, 50, 100):
        pred = labels_from_map(cat, t)
        rep[t] = {"exact_match": float((pred == y).all(1).mean()),
                  "pair_agreement": float((pred == y).mean()),
                  "map_only_pairs": int((pred & ~y).sum()), "label_only_pairs": int((~pred & y).sum()),
                  "macro_f1_tm": f1_macro_tm(y, pred)["macro_f1"]}
    res["labels_from_map"] = rep
    best_t = max(rep, key=lambda t: rep[t]["exact_match"])
    res["best_min_pixels"] = best_t
    pred1 = labels_from_map(cat, best_t)
    # controls: another patch's map (next row), and two classes' codes swapped (arable <-> coniferous)
    res["control_next_row"] = {"exact_match": float((np.roll(pred1, 1, 0) == y).all(1).mean()),
                               "macro_f1_tm": f1_macro_tm(y, np.roll(pred1, 1, 0))["macro_f1"]}
    lut_bad = lut.copy()
    a_, b_ = L.NEW_LABELS.index("Arable land"), L.NEW_LABELS.index("Coniferous forest")
    sw = lut_bad == a_
    lut_bad[lut_bad == b_] = a_
    lut_bad[sw] = b_
    pred_bad = labels_from_map(lut_bad[maps.astype(np.int64)], best_t)
    res["control_swapped_mapping"] = {"exact_match": float((pred_bad == y).all(1).mean()),
                                      "macro_f1_tm": f1_macro_tm(y, pred_bad)["macro_f1"]}
    # per class: disagreements at the best t
    res["per_class_at_best_t"] = {L.SHORT[c]: {"labels": int(y[:, c].sum()), "map": int(pred1[:, c].sum()),
                                               "both": int((y[:, c] & pred1[:, c]).sum())}
                                  for c in range(L.N_CLASSES)}

    # 2. the token grid
    t0 = time.time()
    fr = np.concatenate([cell_fractions(cat[i:i + 2000]) for i in range(0, len(cat), 2000)])
    res["grid_seconds"] = round(time.time() - t0, 1)
    if not np.allclose(fr.sum(1), 1.0, atol=1e-5):
        sys.exit("cell fractions do not sum to 1")
    dom = fr.argmax(1)                                              # (N, 14, 14) in 0..19
    dom_union = np.stack([(dom == c).any((1, 2)) for c in range(L.N_CLASSES)], 1)
    pres_union = {tau: np.stack([(fr[:, c] >= tau).any((1, 2)) for c in range(L.N_CLASSES)], 1)
                  for tau in (0.05, 0.1, 0.25, 0.5)}
    area = fr[:, :L.N_CLASSES].mean((2, 3))                         # (N, 19) area fraction of the patch
    grid = {}
    for s in ("train", "val"):
        m = split == s
        g = {"dominant_union": f1_macro_tm(y[m], dom_union[m]),
             "dominant_union_exact": float((dom_union[m] == y[m]).all(1).mean())}
        for tau, pu in pres_union.items():
            g[f"presence_union_tau{tau}"] = f1_macro_tm(y[m], pu[m])["macro_f1"]
        # a present class that dominates no cell
        g["present_not_dominant_share"] = float((y[m] & ~dom_union[m]).sum() / y[m].sum())
        g["dominant_not_labelled_share"] = float((~y[m] & dom_union[m]).sum() / max(dom_union[m].sum(), 1))
        g["per_class_recall_dominant"] = {L.SHORT[c]: float((y[m][:, c] & dom_union[m][:, c]).sum() / max(y[m][:, c].sum(), 1))
                                          for c in range(L.N_CLASSES)}
        g["per_class_f1_dominant"] = dict(zip(L.SHORT, g["dominant_union"]["per_class_f1"]))
        g["dominant_union"] = g["dominant_union"]["macro_f1"]
        # cells whose dominant category is "other"
        g["other_cell_share"] = float((dom[m] == OTHER).mean())
        # area of present classes, per class: median fraction of the patch
        g["median_area_of_present"] = {L.SHORT[c]: float(np.median(area[m][y[m][:, c], c])) if y[m][:, c].any() else None
                                       for c in range(L.N_CLASSES)}
        grid[s] = g
    res["grid"] = grid
    # the area-fraction targets a "confidence bin" design would read: how many present classes have area >= q
    res["area_quantiles_present"] = {str(q): float(np.quantile(area[y], q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75)}
    REPORT.mkdir(parents=True, exist_ok=True)
    np.save(REPORT / "dominant_train_val.npy", dom.astype(np.uint8))
    np.save(REPORT / "area_train_val.npy", area.astype(np.float32))
    (REPORT / "check.json").write_text(json.dumps(res, indent=2) + "\n")
    lines = ["# reBEN reference maps on GEO-Bench-2's BEN v2 (train + val)", "",
             f"{res['n']} maps ({res['n_by_split']}); 'other' pixels {res['other_pixel_share']:.4f}, nodata {res['nodata_pixel_share']:.4f}", "",
             "| min pixels | exact match | pair agreement | map-only pairs | label-only pairs | macro F1 |", "|---|---|---|---|---|---|"]
    for t, r in rep.items():
        lines.append(f"| {t} | {r['exact_match']:.4f} | {r['pair_agreement']:.5f} | {r['map_only_pairs']} | {r['label_only_pairs']} | {100 * r['macro_f1_tm']:.2f} |")
    lines += ["", f"Controls at t = {best_t}: next row {res['control_next_row']}, swapped mapping {res['control_swapped_mapping']}", "",
              "| split | dominant-class union macro F1 | exact | present but dominating no cell | presence tau 0.05 / 0.1 / 0.25 / 0.5 |", "|---|---|---|---|---|"]
    for s, g in grid.items():
        lines.append(f"| {s} | {100 * g['dominant_union']:.2f} | {g['dominant_union_exact']:.4f} | {g['present_not_dominant_share']:.4f} | "
                     + " / ".join(f"{100 * g[f'presence_union_tau{t}']:.2f}" for t in (0.05, 0.1, 0.25, 0.5)) + " |")
    lines += ["", "Per class, val: recall of the dominant-class union, and the median area of the patch a present class covers:", "",
              "| class | recall | median area |", "|---|---|---|"]
    for c in L.SHORT:
        mv = grid["val"]["median_area_of_present"][c]
        lines.append(f"| {c} | {grid['val']['per_class_recall_dominant'][c]:.3f} | {'' if mv is None else f'{mv:.3f}'} |")
    (REPORT / "check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def dominant19(maps: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """(N, 120, 120) CORINE codes -> (N, 196) int8 class targets in the tokens' raster order (cell 14 r + c): per cell, the
    19-class with the largest area (codes outside the 19 classes ignored); a cell with no 19-class area at all takes the
    patch's most frequent 19-class (so the cells' union stays inside the patch's labels)."""
    cat = lut[maps.astype(np.int64)]
    out = np.empty((len(maps), GRID * GRID), dtype=np.int8)
    for i in range(0, len(maps), 2000):
        fr = cell_fractions(cat[i:i + 2000])[:, :L.N_CLASSES]                  # (n, 19, 14, 14)
        dom = fr.argmax(1)
        empty = fr.sum(1) < 1e-9
        if empty.any():
            cnt = np.stack([(cat[i:i + 2000] == c).sum((1, 2)) for c in range(L.N_CLASSES)], 1)
            top = cnt.argmax(1)
            dom = np.where(empty, top[:, None, None], dom)
        out[i:i + 2000] = dom.reshape(len(dom), -1)
    return out


def cells(a):
    """The per-cell targets of the aligned map design (P-R): CELLS = /data/enric/data/reben/benv2_refmaps/cells19.npy,
    (rows of the BEN v2 index, 196) int8, -1 on every row without a map (the test split), with meta beside it."""
    import pandas as pd
    from eo.eval.ben import f1_macro_tm
    maps = np.load(OUT / "maps.npy")
    rows = np.load(OUT / "rows.npy")
    idx = pd.read_parquet(INDEX)
    y_all = np.load(LABELS19)
    lut = code_to_class()
    dom = dominant19(maps, lut)
    full = np.full((len(idx), GRID * GRID), -1, dtype=np.int8)
    full[rows] = dom
    split = idx["split"].astype(str).to_numpy()
    if (full[split == "test"] >= 0).any() or (full[split != "test"] < 0).any():
        sys.exit("cells: a test row holds targets, or a train/val row has none")
    y = y_all[rows].astype(bool)
    union = np.stack([(dom == c).any(1) for c in range(L.N_CLASSES)], 1)
    if (union & ~y).any():
        sys.exit(f"cells: {int((union & ~y).sum())} (patch, class) pairs in a map's cells but not in its labels")
    res = {"rule": "per cell (14 x 14 grid of the input tokens, area-weighted on the 120-px map): the 19-class with the "
                   "largest area, codes outside the 19 classes ignored; a cell with no 19-class area takes the patch's most "
                   "frequent 19-class", "raster": "cell index 14 r + c, the tokenizer's order",
           "rows_with_targets": int((full[:, 0] >= 0).sum()), "test_rows_with_targets": 0,
           "cells_sha256": hashlib.sha256(np.ascontiguousarray(full).tobytes()).hexdigest(),
           "source_maps_sha256": json.loads((OUT / "meta.json").read_text())["maps_sha256"],
           "union_subset_of_labels": True}
    for s in ("train", "val"):
        m = split[rows] == s
        f = f1_macro_tm(y[m], union[m])
        res[f"{s}_union_macro_f1"] = f["macro_f1"]
        res[f"{s}_union_exact"] = float((union[m] == y[m]).all(1).mean())
        res[f"{s}_per_class_recall"] = dict(zip(L.SHORT, (union[m] & y[m]).sum(0).astype(float) / np.maximum(y[m].sum(0), 1)))
        res[f"{s}_cell_class_share"] = dict(zip(L.SHORT, np.bincount(dom[m].ravel(), minlength=L.N_CLASSES) / dom[m].size))
    np.save(OUT / "cells19.npy", full)
    (OUT / "cells19.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if "per_class" not in k and "share" not in k}, indent=2))


def align(a):
    """Are the maps on the S2 pixels' grid, the right way round? Per cell, the mean B08 (NIR) of the stored S2 against the
    cell being water (Inland or Marine waters dominant): AUC of low NIR for water, on train patches holding both water and
    land cells. Controls, each must read lower: the map transposed, flipped top-bottom, and shifted by 2 cells."""
    import pandas as pd
    maps = np.load(OUT / "maps.npy", mmap_mode="r")
    rows = np.load(OUT / "rows.npy")
    idx = pd.read_parquet(INDEX)
    if not (idx["pos"].to_numpy() == idx["row"].to_numpy()).all():
        sys.exit("index pos != row: the packed S2 order is not the index's")
    s2 = np.load("/data/enric/data/geobench2/benv2/packed/S2.npy", mmap_mode="r")
    lut = code_to_class()
    water = {L.NEW_LABELS.index("Inland waters"), L.NEW_LABELS.index("Marine waters")}
    split = idx["split"].astype(str).to_numpy()[rows]
    w = overlap_matrix()
    area = w.sum(1)[:, None] * w.sum(1)[None, :]
    sel = []
    for j in np.flatnonzero(split == "train"):
        d = dominant19(np.asarray(maps[j:j + 1]), lut)[0]
        isw = np.isin(d, list(water))
        if 20 <= isw.sum() <= 176:
            sel.append(j)
        if len(sel) >= 300:
            break

    def auc(score, pos):                       # P(score of a positive < score of a negative): low NIR = water
        s_p, s_n = score[pos], score[~pos]
        if not len(s_p) or not len(s_n):
            return float("nan")
        r = np.argsort(np.argsort(np.r_[s_p, s_n])) + 1
        return float(1 - (r[:len(s_p)].sum() - len(s_p) * (len(s_p) + 1) / 2) / (len(s_p) * len(s_n)))

    out = {}
    for name, tf in {"true": lambda m: m, "transposed": lambda m: m.T, "flipped_tb": lambda m: m[::-1],
                     "shifted_2_cells": lambda m: np.roll(m, 2 * 120 // 14, 1)}.items():
        nir, wat = [], []
        for j in sel:
            m = tf(np.asarray(maps[j]))
            d = dominant19(np.ascontiguousarray(m)[None], lut)[0]
            b8 = np.asarray(s2[rows[j], 7], dtype=np.float64)
            nir.append(((w @ b8 @ w.T) / area).ravel())
            wat.append(np.isin(d, list(water)))
        out[name] = auc(np.concatenate(nir), np.concatenate(wat))
    out["patches"] = len(sel)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "align.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("pack", "check", "cells", "align"):
        sub.add_parser(c)
    a = ap.parse_args()
    {"pack": pack, "check": check, "cells": cells, "align": align}[a.cmd](a)


if __name__ == "__main__":
    main()
