#!/usr/bin/env python
"""Paper C, the consistency test's data: MM-5B's Sentinel-2 release (HieraRS, arXiv 2507.08741), checked before use.
Step plan: docs/plans/paper_c_consistency.md, Step 1 (rules written 2026-12-09, 15:05, before any MM-5B number).

    python eo/experiments/paper_c/mm5b_checks.py data       # 1.0  pairs, the tree per pixel, splits, dates   (mor, CPU)
    python eo/experiments/paper_c/mm5b_checks.py offset     # 1.1  BOA offset per scene, L1C or L2A           (mor, CPU)
    python eo/experiments/paper_c/mm5b_checks.py ceiling --expect-gpu "TITAN V"   # 1.2  map tokenizer ceiling (a2seg, GPU)
    python eo/experiments/paper_c/mm5b_checks.py protocol   # 1.3  selection split, overlap with TerraMesh     (mor, CPU)

Data: /data/enric/data/mm5b/download/ (fetched by /data/enric/data/mm5b/download.py; SHA256SUMS beside it). The images
are uint16, 10 bands B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 (PASTIS's order), nodata 0. The masks hold 0 for
unlabelled and 1..n for the level's classes, in the order of the release's mask2RGB_{18,9,4}.py.
Reports: /data/enric/reports/paper_c/mm5b/<check>.json and .md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

ROOT = Path("/data/enric/data/mm5b")
DL = ROOT / "download"
META = ROOT / "meta"
OUT = Path("/data/enric/reports/paper_c/mm5b")
IMG = DL / "1-MM5B-S2-IMG"
MASK = DL / "2-MM5B-S2-Label-mask"
LEVEL_DIR = {"L1": "MM5B-S2-Label-L1-4classes-mask", "L2": "MM5B-S2-Label-L2-9classes-mask",
             "L3": "MM5B-S2-Label-L3-18classes-mask"}
LEVEL_SUFFIX = {"L1": "_4label.tif", "L2": "_9label.tif", "L3": "_18label.tif"}
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")

# Class names in mask order 1..n (the release's mask2RGB_18.py and mask2RGB_9.py; L1 from mask2RGB_4.py, translated).
L3_NAMES = ("paddy field", "other field", "forest", "natural meadow", "artificial meadow", "river", "lake", "pond",
            "factory/storage/commercial", "urban residential", "rural residential", "stadium", "park/square", "road",
            "overpass", "railway station", "airport", "bare land")
L2_NAMES = ("cropland", "forest", "grassland", "water", "industrial/commercial", "residential", "public facilities",
            "transport", "bare land")
L1_NAMES = ("vegetation", "water", "man-made", "bare land")
NAMES = {"L1": L1_NAMES, "L2": L2_NAMES, "L3": L3_NAMES}
# The release's own merges (convert_18_to_9.py, convert_18_to_5.py), L3 class -> parent class. Their dicts also map a
# class 19 that no L3 mask holds; it is checked, not assumed.
L3_TO_L2 = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4, 8: 4, 9: 5, 10: 6, 11: 6, 12: 7, 13: 7, 14: 8, 15: 8, 16: 8,
            17: 8, 18: 9}
L3_TO_L1 = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 3, 13: 3, 14: 3, 15: 3, 16: 3,
            17: 3, 18: 4}
WATER_L3 = (6, 7, 8)

# 1.1's rule (fixed before any MM-5B number).
OFFSET_WATER_B12 = 500.0
FLOOR_DN = 900.0
MIN_WATER = 200


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def scenes() -> list[str]:
    return sorted(p.stem for p in IMG.glob("*.tif"))


def split_lists() -> dict[str, list[str]]:
    d = META / "prepare_code"
    return {s: [l.strip()[:-4] for l in open(d / f"{s}_list_new.txt") if l.strip()] for s in ("train", "val")}


def read_img(stem: str):
    import rasterio
    with rasterio.open(IMG / f"{stem}.tif") as s:
        assert s.count == 10 and s.dtypes[0] == "uint16", (stem, s.count, s.dtypes)
        desc = tuple(s.descriptions)
        if desc != BANDS:
            raise SystemExit(f"{stem}: bands {desc} != {BANDS}")
        return s.read(), s.transform, s.crs, s.bounds


def read_mask(stem: str, level: str):
    import rasterio
    with rasterio.open(MASK / LEVEL_DIR[level] / f"{stem}{LEVEL_SUFFIX[level]}") as s:
        return s.read(1), s.transform


def dates() -> dict[str, dict]:
    """MM5B-S2-time-info.xlsx, read without openpyxl: stem -> GF-2 date, S2 date, gap in days."""
    import datetime as dt
    z = zipfile.ZipFile(META / "prepare_code" / "MM5B-S2-time-info.xlsx")
    ss = re.findall(r"<t[^>]*>(.*?)</t>", z.read("xl/sharedStrings.xml").decode())
    out = {}
    for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode())[1:]:
        cells = re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(?:<f>.*?</f>)?<v>(.*?)</v></c>', row)
        vals = {c: (ss[int(v)] if 't="s"' in a else v) for c, a, v in cells}
        if "B" not in vals:
            continue
        g, s = (dt.date(*map(int, vals[k].split("-"))) for k in ("C", "D"))     # some dates are not zero-padded
        out[vals["B"]] = {"gf2": str(g), "s2": str(s), "gap_days": (s - g).days}
    return out


def write(name: str, rec: dict, md: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------------------------------------------------------------------------------------------- 1.0 the data
def tree_violations(l3, l2, l1, shift: int = 0) -> tuple[int, int, int]:
    lab = l3 > 0
    x = l3[lab].astype(np.int64)
    if shift:
        x = (x - 1 + shift) % 18 + 1
    p2 = np.zeros(20, np.int64); p1 = np.zeros(20, np.int64)
    for k, v in L3_TO_L2.items():
        p2[k] = v
    for k, v in L3_TO_L1.items():
        p1[k] = v
    return int(lab.sum()), int((p2[x] != l2[lab]).sum()), int((p1[x] != l1[lab]).sum())


def cmd_data(a):
    sc = scenes()
    sums = {l.split("  ", 1)[1].strip(): l.split()[0] for l in open(DL / "SHA256SUMS")}
    spl = split_lists()
    tr, va = set(spl["train"]), set(spl["val"])
    rec = {"n_images": len(sc), "n_sha256": len(sums), "train": len(tr), "val": len(va),
           "splits_disjoint": not (tr & va), "unlisted": sorted(set(sc) - tr - va), "listed_missing": sorted((tr | va) - set(sc)),
           "scenes": {}}
    tot = {"lab": 0, "v2": 0, "v1": 0, "lab_shift": 0, "v2_shift": 0, "v1_shift": 0, "unlab_mismatch": 0}
    counts = {s: {lv: np.zeros(20, np.int64) for lv in NAMES} for s in ("train", "val")}
    dts = dates()
    for i, st in enumerate(sc):
        img, tfm, crs, bounds = read_img(st)
        m = {}
        for lv in NAMES:
            # The release wrote L1 and L2 without georeferencing (convert_18_to_*.py, with_geo=False), so their grid is
            # the image's by shape; L3 keeps the image's geotransform, which is checked.
            m[lv], mt = read_mask(st, lv)
            bad = m[lv].shape != img.shape[1:] or (lv == "L3" and not np.allclose(tuple(mt), tuple(tfm)))
            if bad:
                raise SystemExit(f"{st} {lv}: mask {m[lv].shape} {tuple(mt)} against image {img.shape} {tuple(tfm)}")
        n, v2, v1 = tree_violations(m["L3"], m["L2"], m["L1"])
        _, v2s, v1s = tree_violations(m["L3"], m["L2"], m["L1"], shift=1)
        unl = int(((m["L3"] == 0) != (m["L2"] == 0)).sum() + ((m["L3"] == 0) != (m["L1"] == 0)).sum())
        for k, v in zip(("lab", "v2", "v1", "v2_shift", "v1_shift", "unlab_mismatch"), (n, v2, v1, v2s, v1s, unl)):
            tot[k] += v
        sp = "train" if st in tr else "val"
        for lv in NAMES:
            counts[sp][lv] += np.bincount(m[lv].ravel(), minlength=20)[:20]
        valid = (img > 0).all(0)
        rec["scenes"][st] = {"split": sp, "shape": list(img.shape[1:]), "crs": str(crs), "bounds": list(bounds),
                             "labelled": float((m["L3"] > 0).mean()), "valid_pixels": float(valid.mean()),
                             "max_label": {lv: int(m[lv].max()) for lv in NAMES}, "sha256": sums.get(f"1-MM5B-S2-IMG/{st}.tif"),
                             **dts.get(st, {})}
        print(f"[{i + 1}/{len(sc)}] {st} {sp} {img.shape} lab {rec['scenes'][st]['labelled']:.3f} viol {v2}/{v1}", flush=True)
    rec["tree"] = {"labelled": tot["lab"], "L2_violations": tot["v2"], "L1_violations": tot["v1"],
                   "rate": (tot["v2"] + tot["v1"]) / max(1, tot["lab"]), "unlabelled_mismatch": tot["unlab_mismatch"],
                   "control_shift_rate": (tot["v2_shift"] + tot["v1_shift"]) / max(1, tot["lab"])}
    rec["gate_pass"] = (rec["n_images"] == 136 and not rec["listed_missing"] and rec["splits_disjoint"]
                        and rec["tree"]["rate"] <= 1e-3)
    rec["control_fails"] = rec["tree"]["control_shift_rate"] > 1e-3
    shares = {}
    for sp in counts:
        shares[sp] = {}
        for lv, names in NAMES.items():
            c = counts[sp][lv]
            lab = c[1:].sum()
            shares[sp][lv] = {names[k - 1]: float(c[k] / lab) for k in range(1, len(names) + 1)}
            shares[sp][lv]["_unlabelled_share"] = float(c[0] / c.sum())
            shares[sp][lv]["_other_values"] = {int(k): int(c[k]) for k in range(len(names) + 1, 20) if c[k]}
    rec["class_shares"] = shares
    gaps = np.array([abs(v["gap_days"]) for v in rec["scenes"].values() if "gap_days" in v])
    s2y = [v["s2"][:4] for v in rec["scenes"].values() if "s2" in v]
    rec["dates"] = {"n": int(len(gaps)), "gap_days_abs": {q: float(np.percentile(gaps, p)) for q, p in
                                                          (("min", 0), ("median", 50), ("p90", 90), ("max", 100))},
                    "over_365": int((gaps > 365).sum()), "over_730": int((gaps > 730).sum()),
                    "s2_years": {y: s2y.count(y) for y in sorted(set(s2y))}}
    md = ["# MM-5B check 1.0: the data as released", "",
          f"- images {rec['n_images']}, SHA-256 recorded {rec['n_sha256']}; train {rec['train']}, val {rec['val']}, "
          f"disjoint {rec['splits_disjoint']}; unlisted {len(rec['unlisted'])}, listed but missing {len(rec['listed_missing'])}",
          f"- tree per pixel: {tot['lab']:,} labelled pixels, L2 violations {tot['v2']:,}, L1 violations {tot['v1']:,} "
          f"(rate {rec['tree']['rate']:.2e}); labelled/unlabelled disagreement between levels {tot['unlab_mismatch']:,}",
          f"- control (L3 shifted by one class): violation rate {rec['tree']['control_shift_rate']:.3f} -> fails: {rec['control_fails']}",
          f"- **gate: {'PASS' if rec['gate_pass'] else 'FAIL'}**",
          f"- dates: S2 years {rec['dates']['s2_years']}; |S2 - GF-2| days {rec['dates']['gap_days_abs']}; "
          f"> 1 year {rec['dates']['over_365']}, > 2 years {rec['dates']['over_730']}", ""]
    for sp in shares:
        for lv in NAMES:
            s = shares[sp][lv]
            md.append(f"- {sp} {lv} (unlabelled {s['_unlabelled_share']:.3f}; other values {s['_other_values']}): " +
                      ", ".join(f"{k} {100 * v:.2f}%" for k, v in s.items() if not k.startswith("_")))
    write("data", rec, md)


# -------------------------------------------------------------------------------------------------- 1.1 the offset
def water_mask(l3: np.ndarray, valid: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion
    w = np.isin(l3, WATER_L3)
    return binary_erosion(w, structure=np.ones((3, 3), bool)) & valid


def offset_stats(img: np.ndarray, l3: np.ndarray, delta: float = 0.0) -> dict:
    valid = (img > 0).all(0)
    x = img.astype(np.float32) + delta
    w = water_mask(l3, valid)
    nv = int(valid.sum())
    p1 = np.percentile(x[:, valid], 1, axis=1) if nv else np.full(10, np.nan)
    r = {"valid": nv, "water_px": int(w.sum()), "floor": float(np.min(p1)), "p1": dict(zip(BANDS, map(float, p1)))}
    if w.sum() >= MIN_WATER:
        b02, b12 = x[0][w], x[9][w]
        r.update(water_B12=float(np.median(b12)), water_B02=float(np.median(b02)),
                 water_B02_minus_B12=float(np.median(b02 - b12)))
    return r


def verdict(r: dict) -> str:
    fl = r["floor"] > FLOOR_DN
    if "water_B12" not in r:
        return "offset (floor only)" if fl else "clean (floor only)"
    wv = r["water_B12"] > OFFSET_WATER_B12
    if wv == fl:
        return "offset" if wv else "clean"
    return "conflict"


def terramesh_reference(n_each: int = 100) -> dict:
    """The rule on TerraMesh val rows of known label (the stored scan, cloud-mask water), and B02 - B12 over water in
    S2L1C against S2L2A on the same scenes (the product-level reference)."""
    import pandas as pd
    import tarfile
    from eo.terramesh_tok import io as tio
    scan = pd.read_parquet("/data/enric/reports/s2_offset/val_scan_step10.parquet")
    lab = pd.read_parquet("/data/enric/data/TerraMesh/val_clean/s2_offset_labels.parquet")[["stem", "offset"]]
    scan["stem"] = scan.zarr.str.replace(".zarr.zip", "", regex=False)
    d = scan.merge(lab, on="stem")
    d = d[(d.water_frac * 224 * 224 >= MIN_WATER) & d.water_B12.notna()]
    rng = np.random.default_rng(0)
    pick = pd.concat([g.iloc[np.sort(rng.choice(len(g), min(n_each, len(g)), replace=False))]
                      for _, g in d.groupby("offset")])
    floor = pick[[f"p1_{b}" for b in BANDS]].min(1)
    pred_w = pick.water_B12 > OFFSET_WATER_B12
    pred_f = floor > FLOOR_DN
    ref = {"n": int(len(pick)), "n_offset": int(pick.offset.sum()),
           "water_rule_correct": float((pred_w == pick.offset).mean()),
           "floor_rule_correct": float((pred_f == pick.offset).mean()),
           "both_agree_and_correct": float(((pred_w == pred_f) & (pred_w == pick.offset)).mean()),
           "water_B12_median": {"offset": float(pick[pick.offset].water_B12.median()),
                                "clean": float(pick[~pick.offset].water_B12.median())}}
    # Product level: same scenes, S2L2A and S2L1C, water from the L2A cloud mask (class 1), 224 centre crop.
    diffs = {"L2A": [], "L1C": []}
    wmask = {}
    for tar, g in pick.groupby("tar"):
        stems = set(g.stem)
        for mod in ("S2L2A", "S2L1C"):                  # L2A first: its cloud mask gives the water pixels
            with tarfile.open(f"/data/enric/data/TerraMesh/val/{mod}/{tar}") as tf:
                for m in tf:
                    st = m.name.replace(".zarr.zip", "")
                    if st not in stems:
                        continue
                    raw = tf.extractfile(m).read()
                    names = [str(x) for x in tio._decode_zarr_zip(raw, "band")]   # L1C has B10, L2A does not
                    b = tio._decode_zarr_zip(raw, "bands")[0][:, 20:244, 20:244].astype(np.float32)
                    if mod == "S2L2A":
                        wmask[st] = tio._decode_zarr_zip(raw, "cloud_mask")[0][20:244, 20:244] == 1
                    w = wmask.get(st)
                    if w is None or w.sum() < MIN_WATER:
                        continue
                    i02, i12 = names.index("B02"), names.index("B12")
                    diffs[mod[2:]].append(float(np.median(b[i02][w] - b[i12][w])))
    ref["B02_minus_B12"] = {k: {"n": len(v), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                                "p90": float(np.percentile(v, 90))} for k, v in diffs.items()}
    m2a, m1c = ref["B02_minus_B12"]["L2A"]["median"], ref["B02_minus_B12"]["L1C"]["median"]
    near = lambda v: "L2A" if abs(v - m2a) < abs(v - m1c) else "L1C"            # noqa: E731
    ref["self_check"] = {k: float(np.mean([near(v) == k for v in diffs[k]])) for k in diffs}
    return ref


def cmd_offset(a):
    sc = scenes()
    ref = terramesh_reference()
    m2a, m1c = ref["B02_minus_B12"]["L2A"]["median"], ref["B02_minus_B12"]["L1C"]["median"]
    mid = (m2a + m1c) / 2
    rec = {"rule": {"water_B12": OFFSET_WATER_B12, "floor": FLOOR_DN, "min_water": MIN_WATER}, "reference": ref, "scenes": {}}
    for i, st in enumerate(sc):
        img, *_ = read_img(st)
        l3, _ = read_mask(st, "L3")
        r = offset_stats(img, l3)
        r["verdict"] = verdict(r)
        sub = offset_stats(img, l3, -1000.0) if r["verdict"].startswith("offset") else None
        add = offset_stats(img, l3, +1000.0) if r["verdict"].startswith("clean") else None
        if sub or add:
            r["control"] = verdict(sub) if sub else verdict(add)
            r["control_fires"] = r["control"].startswith("clean") if sub else r["control"].startswith("offset")
        else:                                           # a conflict has no direction to flip; it is excluded anyway
            r["control"], r["control_fires"] = "n/a (conflict)", False
        if "water_B02_minus_B12" in r:
            v = r["water_B02_minus_B12"]
            r["product"] = "L2A-like" if abs(v - m2a) < abs(v - m1c) else "L1C-like"
        rec["scenes"][st] = r
        print(f"[{i + 1}/{len(sc)}] {st}: {r['verdict']} floor {r['floor']:.0f} water {r['water_px']} "
              f"B12 {r.get('water_B12', float('nan')):.0f} B02-B12 {r.get('water_B02_minus_B12', float('nan')):.0f} "
              f"{r.get('product', '-')}; control {r['control']}", flush=True)
    S = rec["scenes"].values()
    ver = {}
    for r in S:
        ver[r["verdict"]] = ver.get(r["verdict"], 0) + 1
    prods = [r["product"] for r in S if "product" in r]
    l2a = prods.count("L2A-like") / max(1, len(prods))
    rec["summary"] = {"verdicts": ver, "controls_fire": sum(r["control_fires"] for r in S), "n": len(sc),
                      "conflicts": sorted(k for k, r in rec["scenes"].items() if r["verdict"] == "conflict"),
                      "water_scenes": len(prods), "share_L2A_like": l2a,
                      "product": "L2A" if l2a >= 0.9 else "L1C" if l2a <= 0.1 else "mixed",
                      "reference_L1C_rows_read_L1C": ref["self_check"]["L1C"],
                      "reference_L2A_rows_read_L2A": ref["self_check"]["L2A"],
                      "reference_control_passes": ref["self_check"]["L1C"] >= 0.9,
                      "terramesh_control_passes": ref["water_rule_correct"] >= 0.95}
    md = ["# MM-5B check 1.1: the BOA offset per scene, and the product level", "",
          f"- rule: offset iff water B12 median > {OFFSET_WATER_B12:.0f} DN (≥ {MIN_WATER} eroded water px); cross-check floor > {FLOOR_DN:.0f}",
          f"- TerraMesh control, {ref['n']} rows ({ref['n_offset']} offset): water rule right {100 * ref['water_rule_correct']:.1f}%, "
          f"floor rule {100 * ref['floor_rule_correct']:.1f}%; water B12 medians offset {ref['water_B12_median']['offset']:.0f}, "
          f"clean {ref['water_B12_median']['clean']:.0f}",
          f"- product reference, water B02 - B12 on the same TerraMesh scenes: L2A {ref['B02_minus_B12']['L2A']}, "
          f"L1C {ref['B02_minus_B12']['L1C']}; midpoint {mid:.0f}; the reference's own rows read right: "
          f"L1C {100 * ref['self_check']['L1C']:.1f}%, L2A {100 * ref['self_check']['L2A']:.1f}%",
          f"- **MM-5B verdicts: {ver}**; ±1000 controls fire on {rec['summary']['controls_fire']} of {len(sc)}",
          f"- **product: {rec['summary']['product']}** ({100 * l2a:.1f}% of {len(prods)} water scenes L2A-like)", "",
          "| scene | split | verdict | floor | water px | water B12 | water B02-B12 | product |", "|---|---|---|---|---|---|---|---|"]
    spl = split_lists()
    for st, r in rec["scenes"].items():
        md.append(f"| {st} | {'val' if st in spl['val'] else 'train'} | {r['verdict']} | {r['floor']:.0f} | {r['water_px']} | "
                  f"{r.get('water_B12', float('nan')):.0f} | {r.get('water_B02_minus_B12', float('nan')):.0f} | {r.get('product', '-')} |")
    write("offset", rec, md)


# ------------------------------------------------------------------------------------------------- 1.2 the ceiling
def palette_assign(level: str):
    from eo.maps import palette as P
    # Class 0 (unlabelled) is the ignored class; classes 1..n follow NAMES. Matches by decision 6 (plan 1.2).
    matches = {"L1": {2: 1, 3: 5, 4: 6}, "L2": {1: 4, 2: 2, 4: 1, 9: 6}, "L3": {7: 1, 3: 2, 18: 6}}[level]
    return P._assign(len(NAMES[level]) + 1, 0, matches)


def crops_of(stem: str, level: str, size: int = 224, min_labelled: float = 0.6) -> np.ndarray:
    m, _ = read_mask(stem, level)
    H, W = m.shape
    out = []
    for y in range(0, H - size + 1, size):
        for x in range(0, W - size + 1, size):
            c = m[y:y + size, x:x + size]
            if (c > 0).mean() >= min_labelled:
                out.append(c)
    return np.stack(out).astype(np.uint8) if out else np.zeros((0, size, size), np.uint8)


def cmd_ceiling(a):
    import time
    import torch
    import torch.nn.functional as F
    from eo.maps import decode as D, frozen, palette as P, scoring as S
    from eo.maps.tokenizers import run_fixed
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    val = split_lists()["val"]
    rec = {"gpu": gpu, "levels": {}}
    labels = {lv: np.concatenate([crops_of(st, lv) for st in val]) for lv in NAMES}
    n = {lv: len(v) for lv, v in labels.items()}
    assert len(set(n.values())) == 1, n             # the 60% rule is on labelled pixels, the same at every level
    rec["n_crops"] = n["L3"]
    floors = {"L1": 0.95, "L2": 0.85, "L3": 0.85}
    for arm in ("universal", "c4375_224"):
        tok = frozen.load(arm, "cuda")
        rule = tok.frozen["rule"]
        for lv, lab in labels.items():
            t0 = time.time()
            asg = palette_assign(lv)
            ncls = len(NAMES[lv]) + 1

            def score(target: np.ndarray) -> dict:
                conf = S.Confusion(ncls, 0, "cuda")
                for s in range(0, len(lab), 32):
                    x = P.render(torch.as_tensor(lab[s:s + 32], device="cuda"), asg, tok.input_size, P.UNIVERSAL)
                    with torch.no_grad():
                        codes = run_fixed(tok.encode, x, tok.batch)
                        out = run_fixed(tok.decode, codes, tok.batch)
                    sc = D.to_native(D.logit_scores(out, asg), 224)
                    conf.update(torch.as_tensor(target[s:s + 32], device="cuda").long(), D.apply_rule(sc, 0, rule, tok.output))
                return conf.result()
            r = score(lab)
            ctl = score(np.roll(lab, 1, axis=0))
            pc = r["iou_per_class"][1:]
            low = int(np.nanargmin([np.nan if v is None else v for v in pc]))
            rec["levels"].setdefault(lv, {})[arm] = {
                "ceiling": r["mIoU"], "per_class": dict(zip(NAMES[lv], pc)), "lowest": [NAMES[lv][low], pc[low]],
                "pixel_acc": r["pixel_acc"], "control_next_crop": ctl["mIoU"], "control_fires": ctl["mIoU"] < 0.5,
                "floor": floors[lv], "passes": r["mIoU"] >= floors[lv], "seconds": time.time() - t0}
            print(f"{arm} {lv}: ceiling {r['mIoU']:.4f} (floor {floors[lv]}), lowest {NAMES[lv][low]} {pc[low]}, "
                  f"control {ctl['mIoU']:.3f}", flush=True)
    for lv, lab in labels.items():
        x = torch.from_numpy(lab.astype(np.int64))
        ncls = len(NAMES[lv]) + 1
        for g in (14, 28):
            s = 224 // g
            b = x.reshape(len(x), g, s, g, s).permute(0, 1, 3, 2, 4).reshape(len(x), g, g, s * s)
            oh = F.one_hot(b, ncls).sum(-2)
            oh[..., 0] = -1                                            # majority over labelled pixels; never class 0
            pred = oh.argmax(-1).repeat_interleave(s, 1).repeat_interleave(s, 2)
            conf = S.Confusion(ncls, 0, "cpu")
            conf.update(x, pred)
            rec["levels"][lv][f"cells_{g}x{g}"] = conf.result()["mIoU"]
    md = ["# MM-5B check 1.2: the map tokenizer's ceiling per level (val, 224-px crops, ≥ 60% labelled)", "",
          f"{rec['n_crops']} crops from {len(val)} val scenes; GPU {gpu}.", "",
          "| level | floor | universal (196 × 4,375) | passes | lowest class | c4375_224 (784) | cells 14² / 28² | control (next crop) |",
          "|---|---|---|---|---|---|---|---|"]
    for lv, r in rec["levels"].items():
        u, c = r["universal"], r["c4375_224"]
        md.append(f"| {lv} | {u['floor']} | {u['ceiling']:.4f} | {u['passes']} | {u['lowest'][0]} {u['lowest'][1]:.3f} | "
                  f"{c['ceiling']:.4f} | {r['cells_14x14']:.4f} / {r['cells_28x28']:.4f} | {u['control_next_crop']:.3f} |")
    for lv, r in rec["levels"].items():
        md.append(f"- {lv} per class (universal): " + ", ".join(
            f"{k} {'-' if v is None else f'{100 * v:.1f}'}" for k, v in r["universal"]["per_class"].items()))
    write("ceiling", rec, md)


# ------------------------------------------------------------------------------------------------ 1.3 the protocol
def cmd_protocol(a):
    import pandas as pd
    import rasterio
    spl = split_lists()
    rng = np.random.default_rng(0)
    tr = sorted(spl["train"])
    sel = sorted(np.array(tr)[np.sort(rng.choice(len(tr), 16, replace=False))].tolist())
    boxes = {}
    for st in scenes():
        with rasterio.open(IMG / f"{st}.tif") as s:
            assert s.crs.to_epsg() == 4326, (st, s.crs)
            boxes[st] = tuple(s.bounds)
    cols = ["sample_id", "split", "bounds", "crs", "center_lon", "center_lat"]
    tm = pd.concat([pd.read_parquet("/data/enric/data/TerraMesh/train_meta/train_metadata.parquet", columns=cols)
                    .assign(tm_split="train"),
                    pd.read_parquet("/data/enric/data/TerraMesh/val_metadata.parquet", columns=cols).assign(tm_split="val")])
    lon, lat = tm.center_lon.to_numpy(), tm.center_lat.to_numpy()
    # A TerraMesh sample is 264 px at 10 m (2.64 km); its footprint in degrees from its centre, generously (1.5 km).
    half_lat = 1.5 / 111.0
    rec = {"selection_scenes": sel, "train_rest": len(tr) - len(sel), "val": len(spl["val"]), "scenes": {}}
    for st, (w, s, e, n) in boxes.items():
        half_lon = half_lat / max(np.cos(np.radians((s + n) / 2)), 1e-3)
        hit = (lon + half_lon > w) & (lon - half_lon < e) & (lat + half_lat > s) & (lat - half_lat < n)
        h = tm[hit]
        # Area share of the scene covered by the overlapping footprints (union on a 0.005° raster).
        res = 0.005
        nx, ny = max(1, int((e - w) / res)), max(1, int((n - s) / res))
        cov = np.zeros((ny, nx), bool)
        for lo, la in zip(h.center_lon, h.center_lat):
            x0, x1 = int((lo - half_lon - w) / res), int((lo + half_lon - w) / res) + 1
            y0, y1 = int((la - half_lat - s) / res), int((la + half_lat - s) / res) + 1
            cov[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        rec["scenes"][st] = {"split": "val" if st in spl["val"] else ("selection" if st in sel else "train"),
                             "bounds": [w, s, e, n], "tm_train": int((h.tm_split == "train").sum()),
                             "tm_val": int((h.tm_split == "val").sum()), "covered_share": float(cov.mean())}
    v = [r for r in rec["scenes"].values() if r["split"] == "val"]
    rec["summary"] = {"val_scenes_with_overlap": sum((r["tm_train"] + r["tm_val"]) > 0 for r in v),
                      "val_mean_covered_share": float(np.mean([r["covered_share"] for r in v])),
                      "all_scenes_with_overlap": sum((r["tm_train"] + r["tm_val"]) > 0 for r in rec["scenes"].values())}
    md = ["# MM-5B check 1.3: selection split and overlap with TerraMesh", "",
          f"- selection: 16 of {len(tr)} train scenes (rng 0): {sel}",
          f"- val scenes overlapping any TerraMesh sample: {rec['summary']['val_scenes_with_overlap']} of {len(v)}; "
          f"mean share of a val scene's area covered: {rec['summary']['val_mean_covered_share']:.3f}",
          f"- all scenes with overlap: {rec['summary']['all_scenes_with_overlap']} of {len(rec['scenes'])}", "",
          "| scene | split | TerraMesh train | TerraMesh val | share covered |", "|---|---|---|---|---|"]
    for st, r in rec["scenes"].items():
        md.append(f"| {st} | {r['split']} | {r['tm_train']} | {r['tm_val']} | {r['covered_share']:.3f} |")
    write("protocol", rec, md)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("data", "offset", "protocol"):
        sp.add_parser(c)
    c = sp.add_parser("ceiling")
    c.add_argument("--expect-gpu", required=True)
    a = ap.parse_args()
    {"data": cmd_data, "offset": cmd_offset, "ceiling": cmd_ceiling, "protocol": cmd_protocol}[a.cmd](a)


if __name__ == "__main__":
    main()
