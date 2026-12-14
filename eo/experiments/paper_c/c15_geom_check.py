#!/usr/bin/env python
"""C1.5's spatial-overlap check, step 2: the checks on geom_build.py's footprint tables, each with a deliberately broken
control that must FAIL (a2seg env, CPU). Reads metadata and ids only: the tables, the vote records' `samples` lists,
the `rows` member of BEN's test decodes (no other member), views.parquet id columns, BEN's index.parquet id columns,
GEO-Bench-2's KuroSiwo split lists, Natural Earth 1:110m countries (pyogrio's test fixture). No label, mask, target or
score is read or computed.

    source /data/enric/miniforge3/etc/profile.d/conda.sh && conda activate a2seg
    nice -n 10 python /data/enric/reports/paper_c/thread1/c15/overlap/code/geom_check.py

Writes geom/checks.json and geom/kurosiwo_events.csv; exits 1 if a check fails or a control passes.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GEOM = Path("/data/enric/reports/paper_c/thread1/c15/overlap/geom")
T1 = Path("/data/enric/reports/paper_c/thread1")
NE = "/data/enric/miniforge3/envs/a2seg/lib/python3.11/site-packages/pyogrio/tests/fixtures/naturalearth_lowres/naturalearth_lowres.shp"
GB2 = "/data/enric/miniforge3/envs/a2seg/lib/python3.11/site-packages/geobench_v2/generate_benchmark/kuro_siwo.py"
EXPECTED = {"pastis": {"train": 1455, "val": 482, "test": 496}, "cloudsen12": {"train": 4000, "val": 535, "test": 975},
            "kurosiwo": {"train": 4000, "val": 1000, "test": 2000}, "benv2": {"train": 20000, "val": 4000, "test": 4000}}
GRP = {"pastis": ("p7ben", "p7"), "cloudsen12": ("c12", "c12"), "kurosiwo": ("ks", "ks")}
SIDE = {"pastis": 1280.0, "cloudsen12": 5120.0, "benv2": 1200.0}        # px x 10 m; KuroSiwo: 2240 x cos(lat)
TOL_SIDE = 0.10
TOL_CENTRE_M = 100.0
COLS = ["task", "split", "sample_id", "lon_min", "lat_min", "lon_max", "lat_max", "lon_c", "lat_c", "source"]

RESULTS = []


def record(name: str, ok: bool, control_ok: bool | None, detail: dict, control: str | None = None):
    """A check holds iff it passes on the data and its control (if any) fails."""
    holds = bool(ok) and (control_ok is None or not control_ok)
    RESULTS.append({"check": name, "passes": bool(ok), "control": control,
                    "control_fails": None if control_ok is None else (not control_ok), "holds": holds, **detail})
    c = "" if control_ok is None else f" | control ({control}) {'FAILS as it must' if not control_ok else 'PASSES: BAD'}"
    print(f"[{'OK ' if holds else 'BAD'}] {name}: {'pass' if ok else 'FAIL'}{c} | "
          + ", ".join(f"{k}={v}" for k, v in detail.items() if not isinstance(v, (list, dict)))[:400], flush=True)


def geod_m(lon1, lat1, lon2, lat2):
    from pyproj import Geod
    _, _, d = Geod(ellps="WGS84").inv(np.asarray(lon1, float), np.asarray(lat1, float),
                                      np.asarray(lon2, float), np.asarray(lat2, float))
    return np.asarray(d)


def to_ll(crs, x, y):
    from pyproj import Transformer
    tr = Transformer.from_crs(str(crs), "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(lon), np.asarray(lat)


def from_ll(crs, lon, lat):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", str(crs), always_xy=True)
    x, y = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def centres_in(det: pd.DataFrame, crs_of=lambda c: c):
    """Grid centres recomputed from the native centre with each row's CRS mapped through `crs_of` (the controls)."""
    lon, lat = np.full(len(det), np.nan), np.full(len(det), np.nan)
    for c in det.crs.unique():
        sel = (det.crs == c).to_numpy()
        lon[sel], lat[sel] = to_ll(crs_of(c), det.cx[sel], det.cy[sel])
    return lon, lat


def wrong_zone(c: str) -> str:
    m = re.fullmatch(r"EPSG:(32[67])(\d\d)", c)
    if not m:
        raise ValueError(c)
    z = int(m.group(2)) % 60 + 1
    return f"EPSG:{m.group(1)}{z:02d}"


# ---------------------------------------------------------------- MGRS: the 100 km square a product id names
COLSETS = {1: "ABCDEFGH", 2: "JKLMNPQR", 0: "STUVWXYZ"}
ROWS = "ABCDEFGHJKLMNPQRSTUV"
BANDS = "CDEFGHJKLMNPQRSTUVWX"


def in_mgrs_tile(tile: str, lon: np.ndarray, lat: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """True where (lon, lat) lies inside Sentinel-2 tile `tile` (e.g. '35VNK'): the MGRS 100 km square, widened as S2
    tiles are (109.8 km: [e0 - 40, e0 + 109,800] x [n0 - 9,800, n0 + 100,040], mod 2,000 km in northing) and the point
    within its latitude band +-1.5 deg. Independent of the stac geotransform: it reads the tile name only."""
    zone, band, cl, rl = int(tile[:2]), tile[2], tile[3], tile[4]
    south = BANDS.index(band) < BANDS.index("N")
    x, y = from_ll(f"EPSG:{327 if south else 326}{zone:02d}", lon, lat)
    e0 = (COLSETS[zone % 3].index(cl) + 1) * 100_000.0
    n0 = ((ROWS.index(rl) - (5 if zone % 2 == 0 else 0)) % 20) * 100_000.0
    ok_x = (x >= e0 - 40 - margin) & (x <= e0 + 109_800 + margin)
    dy = (y - n0) % 2_000_000.0
    dy = np.where(dy > 1_000_000, dy - 2_000_000, dy)
    ok_y = (dy >= -9_800 - margin) & (dy <= 100_040 + margin)
    b = BANDS.index(band)
    lo, hi = -80 + 8 * b, (84 if band == "X" else -80 + 8 * (b + 1))
    ok_b = (lat >= lo - 1.5) & (lat <= hi + 1.5)
    return ok_x & ok_y & ok_b


def mgrs_ok(det, lon, lat, tile_col):
    ok = np.zeros(len(det), bool)
    for tl in det[tile_col].unique():
        sel = (det[tile_col] == tl).to_numpy()
        ok[sel] = in_mgrs_tile(tl, lon[sel], lat[sel])
    return ok


# ---------------------------------------------------------------- id references
def counts_samples(task: str, split: str) -> dict:
    grp_t, grp_v = GRP[task]
    pat = (T1 / "c15t/votes" / f"*-{grp_t}" / task / "counts.json") if split == "test" else \
          (T1 / "c15v/votes" / f"v*-{grp_v}" / task / "counts.json")
    out = {}
    for p in sorted(glob.glob(str(pat))):
        d = json.load(open(p))
        if d.get("task") != task or d.get("split") != split:
            raise ValueError(f"{p}: task/split {d.get('task')}/{d.get('split')}")
        out[p] = list(d["samples"])
    return out


def views_ids(root: str, task: str, split: str) -> list:
    v = pd.read_parquet(f"{root}/{task}/tok/views.parquet", columns=["split", "sample_idx", "sample_id"])
    v = v[v.split == split]
    return [str(s) for s in dict.fromkeys(v.sample_id.tolist())], v


def ben_rows(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern)):
        with np.load(p) as f:                    # only the `rows` member is read
            out[p] = np.asarray(f["rows"]).astype(np.int64)
    return out


def same_set(ours, ref) -> bool:
    ref = list(ref)
    return len(ref) == len(set(ref)) and set(ref) == set(ours) and len(ref) == len(ours)


# ---------------------------------------------------------------- the checks
def check_table(task, m, det):
    exp = EXPECTED[task]
    got = m.split.value_counts().to_dict()
    bad = dict(exp, test=exp["test"] + 1)
    record(f"{task}: per-split counts {exp}", got == exp, got == bad, {"got": got}, "expected test + 1")
    record(f"{task}: columns", list(m.columns) == COLS and len(det) == len(m)
           and (det.sample_id.to_numpy() == m.sample_id.to_numpy()).all(), None, {"columns": list(m.columns)})
    fin = np.isfinite(m[["lon_min", "lat_min", "lon_max", "lat_max", "lon_c", "lat_c"]].to_numpy()).all()
    inside = ((m.lon_min <= m.lon_c) & (m.lon_c <= m.lon_max) & (m.lat_min <= m.lat_c) & (m.lat_c <= m.lat_max)).all()
    record(f"{task}: every sample has a finite footprint containing its centre, none crosses the antimeridian",
           bool(fin and inside and not det.wraps_antimeridian.any()), None,
           {"n_without_geometry": int((~np.isfinite(m.lon_c)).sum()), "n_wrap": int(det.wraps_antimeridian.sum())})

    def uniq_disjoint(t):
        u = t.sample_id.is_unique
        sets = {s: set(t.sample_id[t.split == s]) for s in ("train", "val", "test")}
        dis = all(not (sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
        return u and dis
    ctl = m.copy()
    i_te, i_tr = np.flatnonzero(ctl.split == "test")[0], np.flatnonzero(ctl.split == "train")[0]
    ctl.loc[i_te, "sample_id"] = ctl.loc[i_tr, "sample_id"]
    record(f"{task}: ids unique, splits disjoint", uniq_disjoint(m), uniq_disjoint(ctl), {},
           "one test id replaced by a train id")


def check_ids_maps(task, m):
    for split in ("test", "val"):
        ours = m.sample_id[m.split == split].tolist()
        refs = counts_samples(task, split)
        ok = len(refs) > 0 and all(same_set(ours, r) for r in refs.values())
        first = next(iter(refs.values()))
        if task == "pastis":
            ctl_ref, ctl_name = [f"sample_{i}" for i in range(len(first))], "tortilla ids sample_N instead of patch ids"
        elif task == "kurosiwo":
            ctl_ref, ctl_name = [str(int(s) + 1) for s in first], "positions off by one"
        else:
            ctl_ref, ctl_name = first[1:] + ["ROI_99999__x"], "one id dropped, one foreign id added"
        record(f"{task}: {split} ids == the `samples` of every C1.5 vote record ({len(refs)} records)", ok,
               same_set(ours, ctl_ref), {"n_ours": len(ours), "n_records": len(refs),
                                         "records": sorted({str(Path(p).parents[1].name) for p in refs})}, ctl_name)
    for split, root in (("test", "/data/enric/data/geobench2_test"), ("val", "/data/enric/data/geobench2"),
                        ("train", "/data/enric/data/geobench2")):
        ours = m.sample_id[m.split == split].tolist()
        ids, v = views_ids(root, task, split)
        ok = same_set(ours, ids)
        record(f"{task}: {split} ids == the sample_ids of {root}/{task}/tok/views.parquet", ok,
               same_set(ours, ids[:-1]), {"n_views_ids": len(ids)}, "last id dropped")
    if task == "pastis":
        ids, _ = views_ids("/data/enric/data/geobench2_tta", task, "val")
        ours = m.sample_id[m.split == "val"].tolist()
        record(f"{task}: val ids == geobench2_tta's views (the root C1.5's PASTIS val votes used)", same_set(ours, ids),
               same_set(ours, ids[1:]), {"n_views_ids": len(ids)}, "first id dropped")
    if task == "kurosiwo":
        for split, root in (("test", "/data/enric/data/geobench2_test"), ("val", "/data/enric/data/geobench2")):
            _, v = views_ids(root, task, split)
            ok = bool((v.sample_id.astype(int) == v.sample_idx.astype(int)).all())
            record(f"kurosiwo: {split} views' sample_id == sample_idx (= tortilla position)", ok, None, {})


def check_ids_ben(m):
    ours_te = m.sample_id[m.split == "test"].tolist()
    refs = ben_rows(str(T1 / "c15t/dec/*/ben/*/checkpoint-*/test_k64/*.npz"))
    ok = len(refs) > 0 and all(same_set(ours_te, r.tolist()) for r in refs.values())
    first = next(iter(refs.values())).tolist()
    record(f"benv2: test ids == the `rows` of every C1.5 BEN test decode ({len(refs)} npz)", ok,
           same_set(ours_te, [r - 4000 for r in first]), {"n_npz": len(refs), "rows_min": int(min(first)),
                                                          "rows_max": int(max(first))}, "rows shifted by -4000 (val)")
    idx = pd.read_parquet("/data/enric/data/geobench2/benv2/tok/index.parquet", columns=["row", "split", "patch_id"])
    det = pd.read_parquet(GEOM / "benv2_corners.parquet", columns=["sample_id", "patch_id"])
    ok = all(same_set(m.sample_id[m.split == s].tolist(), idx.row[idx.split == s].tolist()) for s in ("train", "val", "test"))
    ok_pid = bool((det.set_index("sample_id").patch_id.reindex(idx.row).to_numpy() == idx.patch_id.to_numpy()).all())
    pid_ctl = bool((det.set_index("sample_id").patch_id.reindex(idx.row).to_numpy()
                    == np.roll(idx.patch_id.to_numpy(), 1)).all())
    record("benv2: every split's ids == index.parquet's rows of that split; patch ids equal row by row",
           ok and ok_pid, pid_ctl, {}, "index patch ids rolled by one row")
    vref = ben_rows(str(T1 / "c14/dec/t1ml_ben_s42_20261210_1851/ben/*/checkpoint-*/val/*.npz"))
    ours_va = m.sample_id[m.split == "val"].tolist()
    if vref:
        record(f"benv2: val ids == the `rows` of C1.4's BEN val decodes ({len(vref)} npz, same row scheme)",
               all(same_set(ours_va, r.tolist()) for r in vref.values()),
               same_set(ours_va, next(iter(vref.values())).tolist()[1:]), {"n_npz": len(vref)}, "first row dropped")


def check_centres(task, m, det):
    """Our centres against the metadata's own (GEO-Bench-2's lon/lat; tacotoolbox's stac:centroid)."""
    for pre, what in (("meta", "the tortilla's lon/lat"), ("stac", "stac:centroid")):
        if f"{pre}_lon" not in det:
            continue
        have = det[f"{pre}_lon"].notna().to_numpy()
        d = geod_m(m.lon_c[have], m.lat_c[have], det[f"{pre}_lon"][have], det[f"{pre}_lat"][have])
        if task == "pastis":
            # control: each patch compared with the next patch id's metadata centre
            ctl_d = geod_m(m.lon_c[have], m.lat_c[have], np.roll(det[f"{pre}_lon"][have].to_numpy(), 1),
                           np.roll(det[f"{pre}_lat"][have].to_numpy(), 1))
            cname = "metadata centres shifted by one patch"
        elif task == "kurosiwo":
            lon, lat = centres_in(det, lambda c: "EPSG:3395")
            ctl_d = geod_m(lon[have], lat[have], det[f"{pre}_lon"][have], det[f"{pre}_lat"][have])
            cname = "grid read as EPSG:3395 (World Mercator) instead of 3857"
        else:
            lon, lat = centres_in(det, wrong_zone)
            ctl_d = geod_m(lon[have], lat[have], det[f"{pre}_lon"][have], det[f"{pre}_lat"][have])
            cname = "grid read in UTM zone + 1"
        record(f"{task}: centres within {TOL_CENTRE_M:g} m of {what} (n = {int(have.sum())})",
               bool((d <= TOL_CENTRE_M).all()), bool((ctl_d <= TOL_CENTRE_M).all()),
               {"max_m": round(float(d.max()), 3), "median_m": round(float(np.median(d)), 3),
                "control_median_km": round(float(np.median(ctl_d)) / 1000, 1)}, cname)


def check_sizes(task, m, det):
    s = det[["side_top_m", "side_right_m", "side_bottom_m", "side_left_m"]].to_numpy()
    if task == "kurosiwo":
        exp = (2240.0 * np.cos(np.radians(m.lat_c.to_numpy())))[:, None]
        what = "2,240 EPSG:3857 units x cos(lat) on the ground"
    else:
        exp = np.full((len(m), 1), SIDE[task])
        what = f"{SIDE[task]:g} m"
    r = s / exp
    ok = bool((np.abs(r - 1) <= TOL_SIDE).all())
    ctl = bool((np.abs(s / (2 * exp) - 1) <= TOL_SIDE).all())
    det_ = {"side_min_m": round(float(s.min()), 1), "side_max_m": round(float(s.max()), 1),
            "ratio_min": round(float(r.min()), 4), "ratio_max": round(float(r.max()), 4)}
    if task == "kurosiwo":
        det_["n_off_by_10pct_from_naive_2240m"] = int((np.abs(s / 2240.0 - 1) > TOL_SIDE).any(1).sum())
    record(f"{task}: every side within {TOL_SIDE:.0%} of {what}", ok, ctl, det_, "expected size at 20 m pixels")


def ne_frame():
    import geopandas as gpd
    return gpd.read_file(NE)


def dist_km_3035(geom, lon, lat):
    import shapely
    import shapely.ops
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    g = shapely.ops.transform(lambda a, b, z=None: tr.transform(a, b), geom)
    return shapely.distance(shapely.points(np.asarray(x), np.asarray(y)), g) / 1000.0


def nearest_country(ne, lon, lat):
    """Name and continent of the Natural Earth 1:110m country nearest each point (the containing one if any)."""
    import shapely
    geoms = ne.geometry.to_numpy()
    tree = shapely.STRtree(geoms)
    pts = shapely.points(np.asarray(lon, float), np.asarray(lat, float))
    pairs = tree.query_nearest(pts, all_matches=False)
    j = np.full(len(pts), -1)
    j[pairs[0]] = pairs[1]
    if (j < 0).any():
        raise RuntimeError("a point without a nearest country")
    return ne.name.to_numpy()[j], ne.continent.to_numpy()[j]


def info(name, out):
    RESULTS.append({"check": name, "info": out})
    print(f"[inf] {name}: " + ", ".join(f"{k}={v}" for k, v in out.items())[:600], flush=True)


def check_plausible_pastis(m, det, ne):
    import shapely.ops  # noqa: F401
    fr = ne[ne.name == "France"].geometry.iloc[0]
    corners = [(det[f"{c}_lon"].to_numpy(), det[f"{c}_lat"].to_numpy()) for c in ("ul", "ur", "lr", "ll")]
    # control for both: the polygon coordinates read in UTM 31N instead of Lambert-93
    wrong = [to_ll("EPSG:32631", det[f"{c}_x"], det[f"{c}_y"]) for c in ("ul", "ur", "lr", "ll")]

    def in_france(lonlat_list, km=25.0):
        ok = np.ones(len(det), bool)
        for lon, lat in lonlat_list:
            ok &= (dist_km_3035(fr, lon, lat) <= km) & (lat > 41) & (lat < 51.5) & (lon > -5.5) & (lon < 10)
        return ok
    ok, ctl = in_france(corners), in_france(wrong)
    # 25 km: set after the 15 km version failed on the Cotentin coast (15.8 km), as 1:110m's generalisation margin
    record("pastis: inside metropolitan France (every corner within 25 km of Natural Earth 1:110m France, lat 41-51.5, "
           "lon -5.5-10)", bool(ok.all()), bool(ctl.all()),
           {"n_outside": int((~ok).sum()), "control_n_inside": int(ctl.sum())}, "corners read in EPSG:32631")
    nb = np.zeros(len(det), bool)
    for lon, lat in corners:
        nb |= nearest_country(ne, lon, lat)[0] != "France"
    info("pastis: corners whose nearest 1:110m country is not France (info)",
         {"n_patches": int(nb.sum()), "per_split": {k: int(v) for k, v in m.split[nb].value_counts().items()},
          "tiles": sorted(det.tile[nb].unique()), "max_km_from_france": round(float(np.max(
              [dist_km_3035(fr, lon[nb], lat[nb]) for lon, lat in corners])), 2) if nb.any() else 0.0,
          "why": "the Rhine border strip (t32ulu, lon 7.5-7.75): nearer Germany at 1:110m, too coarse to adjudicate"})
    tile = det.tile.str.upper().str[1:]
    ok = mgrs_ok(det.assign(t=tile), m.lon_c.to_numpy(), m.lat_c.to_numpy(), "t")
    tiles = sorted(tile.unique())
    rot = {t: tiles[(i + 1) % len(tiles)] for i, t in enumerate(tiles)}
    ctl = mgrs_ok(det.assign(t=tile.map(rot)), m.lon_c.to_numpy(), m.lat_c.to_numpy(), "t")
    record("pastis: every centre inside the S2 tile PASTIS-R's TILE names (MGRS square, independent of the polygon)",
           bool(ok.all()), bool(ctl.all()), {"tiles": tiles, "n_outside": int((~ok).sum()),
                                              "control_n_inside": int(ctl.sum())}, "tile names rotated among the four")
    dmax = np.max([dist_km_3035(fr, lon, lat) for lon, lat in corners], 0)
    far = dmax > 15
    info("pastis: STRICT version, failed as a check: every corner within 15 km of 1:110m France (now info)",
         {"n_beyond_15km": int(far.sum()), "max_km": round(float(dmax.max()), 2),
          "beyond": [f"{s} {i} ({t})" for s, i, t in zip(m.split[far], m.sample_id[far], det.tile[far])],
          "why": "Cotentin peninsula (tile t30uxv): the 1:110m coastline is simplified; nearest country France"})
    fold_of = {"train": {1, 2, 3}, "val": {4}, "test": {5}}
    ok = all(det.fold[det.split == s].isin(f).all() for s, f in fold_of.items())
    ctl = all(det.fold[det.split == s].isin(f).all() for s, f in {"train": {1, 2, 3}, "val": {5}, "test": {4}}.items())
    record("pastis: splits are PASTIS-R's folds (train 1-3, val 4, test 5)", ok, ctl, {}, "val and test folds swapped")
    a = np.stack([det.ur_x - det.ul_x, det.ur_y - det.ul_y], 1)
    b = np.stack([det.ll_x - det.ul_x, det.ll_y - det.ul_y], 1)
    rot = np.degrees(np.arctan2(a[:, 1], a[:, 0]))
    ok = bool(((a[:, 0] > 0) & (np.abs(a[:, 1]) < a[:, 0]) & (b[:, 1] < 0) & (np.abs(b[:, 0]) < -b[:, 1])).all())
    record("pastis: each geojson ring runs UL, UR, LR, LL", ok, None,
           {"grid_rotation_deg_min": round(float(rot.min()), 2), "grid_rotation_deg_max": round(float(rot.max()), 2)})


def check_plausible_ben(m, det, ne):
    import shapely.ops  # noqa: F401
    eu = set(ne.name[ne.continent == "Europe"])
    countries = sorted(det.country.unique())
    ok_c = all(c in eu for c in countries)

    lon_c, lat_c = m.lon_c.to_numpy(), m.lat_c.to_numpy()
    nm, cont = nearest_country(ne, lon_c, lat_c)
    hl, ha = centres_in(det, lambda c: c.replace("EPSG:326", "EPSG:327"))
    _, cont_c = nearest_country(ne, hl, ha)
    record("benv2: inside Europe (every centre's nearest Natural Earth 1:110m country is in Europe; the `country` "
           "values all European)", bool((cont == "Europe").all() and ok_c), bool((cont_c == "Europe").all()),
           {"countries": countries, "n_outside": int((cont != "Europe").sum()),
            "control_n_inside": int((cont_c == "Europe").sum())}, "grid read in the southern hemisphere (EPSG:327zz)")
    d = np.zeros(len(det))
    for c in countries:
        sel = (det.country == c).to_numpy()
        d[sel] = dist_km_3035(ne[ne.name == c].geometry.iloc[0], lon_c[sel], lat_c[sel])
    far = d > 15
    tab = pd.DataFrame({"country": det.country[far], "nearest": nm[far]}).value_counts().to_dict()
    info("benv2: STRICT version, failed as a check: every centre within 15 km of its `country` at 1:110m (now info)",
         {"n_beyond_15km": int(far.sum()), "max_km": round(float(d.max()), 1),
          "by_country_and_nearest": {f"{a} / nearest {b}": int(v) for (a, b), v in tab.items()},
          "n_nearest_is_labelled_country": int((nm == det.country.to_numpy()).sum()),
          "why": "coast, archipelago and border patches the 1:110m map simplifies or omits (Aland and the Finnish "
                 "west coast, the Irish border region, the Curonian Spit, Belgium's East Cantons, the Alentejo coast)"})
    lon, lat = centres_in(det, wrong_zone)
    ok = mgrs_ok(det, m.lon_c.to_numpy(), m.lat_c.to_numpy(), "mgrs_tile")
    ctl = mgrs_ok(det, lon, lat, "mgrs_tile")
    record("benv2: every centre inside the S2 tile its patch id names (MGRS square, independent of the geotransform)",
           bool(ok.all()), bool(ctl.all()), {"n_outside": int((~ok).sum()), "control_n_inside": int(ctl.sum())},
           "grid read in UTM zone + 1")

    def grid(a, b):
        g = det.assign(ox=det.ul_x - 1200 * a, oy=det.ul_y + 1200 * b)
        k = g.groupby("mgrs_tile").agg(nx=("ox", "nunique"), ny=("oy", "nunique"))
        return bool(((k.nx == 1) & (k.ny == 1)).all()), g.groupby("mgrs_tile")[["ox", "oy"]].first()
    ok, org = grid(det.id_a, det.id_b)
    ctl, _ = grid(det.id_b, det.id_a)
    zone_ok = bool((det.crs.str[-2:].astype(int) == det.mgrs_tile.str[:2].astype(int)).all())
    tile_ok = all(in_mgrs_tile(tl, *to_ll(f"EPSG:326{tl[:2]}", [r.ox + 1], [r.oy - 1]))[0] for tl, r in org.iterrows())
    record("benv2: per S2 tile, UL = tile origin + 1,200 m x (a, -b) from the patch id; CRS zone = tile zone",
           ok and zone_ok and tile_ok, ctl, {"n_tiles": int(len(org)), "zone_ok": zone_ok, "origin_in_tile": tile_ok},
           "a and b swapped")


def check_plausible_cloudsen12(m, det, ne):
    import shapely
    land = shapely.union_all(ne.geometry.to_numpy())
    lon, lat = m.lon_c.to_numpy(), m.lat_c.to_numpy()
    dland = shapely.distance(shapely.points(lon, lat), land)
    ok_land = dland <= 0.5
    ok = mgrs_ok(det, lon, lat, "id_tile")
    wl, wa = centres_in(det, wrong_zone)
    ctl = mgrs_ok(det, wl, wa, "id_tile")
    _, cont = nearest_country(ne, lon, lat)
    record("cloudsen12: global; every centre inside the S2 tile its id names (MGRS square, independent of the "
           "geotransform)", bool(ok.all()), bool(ctl.all()),
           {"n_outside": int((~ok).sum()), "control_n_inside": int(ctl.sum()),
            "lat_range": [round(float(lat.min()), 2), round(float(lat.max()), 2)],
            "lon_range": [round(float(lon.min()), 2), round(float(lon.max()), 2)],
            "nearest_continent": {k: int(v) for k, v in pd.Series(cont).value_counts().items()},
            "n_rois": int(det.roi_id.nunique()), "n_admin0": int(det.admin0.nunique())}, "grid read in UTM zone + 1")
    far = ~ok_land
    miss = (det.admin0 == "missing").to_numpy()
    info("cloudsen12: STRICT version, failed as a check: every centre within 0.5 deg of 1:110m land (now info)",
         {"n_beyond": int(far.sum()), "n_rois_beyond": int(det.roi_id[far].nunique()),
          "beyond_with_admin0_missing": int((far & miss).sum()),
          "beyond_with_a_country": {k: int(v) for k, v in det.admin0[far & ~miss].value_counts().items()},
          "max_deg": round(float(dland.max()), 2),
          "why": "admin0 'missing' = offshore by the dataset's own metadata (Caspian Sea, Persian Gulf, Azores, "
                 "Timor/Arafura Seas, South China Sea, open coast); the rest are islands absent at 1:110m "
                 "(South Georgia, Mallorca, Saaremaa, Akimiski, Baranof)"})
    g = det.assign(k=det.ul_x.round(3).astype(str) + det.ul_y.round(3).astype(str) + det.crs)
    per = g.groupby("roi_id").agg(n=("k", "size"), nk=("k", "nunique"))
    record("cloudsen12: one footprint per ROI (all of a ROI's dates share its grid)", bool((per.nk == 1).all()), None,
           {"n_rois": int(len(per)), "dates_per_roi_max": int(per.n.max())})


def kurosiwo_split_lists():
    src = Path(GB2).read_text()
    out = {}
    for nm, sp in (("train_acts", "train"), ("val_acts", "val"), ("test_acts", "test")):
        body = re.search(nm + r"\s*=\s*\[([^\]]*)\]", src).group(1)
        for a in re.findall(r"\d+", body):
            out[int(a)] = sp
    return out


def check_plausible_kurosiwo(m, det, ne):
    import shapely
    acts = kurosiwo_split_lists()
    sp = det.actid.map(acts)
    ok = bool((sp.notna() & (sp.to_numpy() == m.split.to_numpy())).all())
    rng = np.random.default_rng(0)
    ctl_sp = pd.Series(rng.permutation(det.actid.to_numpy())).map(acts)
    record("kurosiwo: each sample's split is its flood event's (GEO-Bench-2's train/val/test_acts)", ok,
           bool((ctl_sp.notna() & (ctl_sp.to_numpy() == m.split.to_numpy())).all()),
           {"events": {s: int(det.actid[m.split == s].nunique()) for s in ("train", "val", "test")}},
           "event ids permuted across samples")
    land = shapely.union_all(ne.geometry.to_numpy())
    lon, lat = m.lon_c.to_numpy(), m.lat_c.to_numpy()
    med = det.assign(lon=lon, lat=lat).groupby("actid")[["lon", "lat"]].median()
    d_ev = geod_m(lon, lat, med.lon.reindex(det.actid).to_numpy(), med.lat.reindex(det.actid).to_numpy()) / 1000

    def plausible(lo, la, d):
        on = shapely.distance(shapely.points(lo, la), land) <= 0.5
        return on & (d <= 500)
    ok = plausible(lon, lat, d_ev)
    # control: one sample of each test event given another (far) test event's id
    ctl_act = det.actid.to_numpy().copy()
    te = sorted(det.actid[m.split == "test"].unique())
    for i, a in enumerate(te):
        j = np.flatnonzero(ctl_act == a)[0]
        ctl_act[j] = te[(i + 1) % len(te)]
    med_c = det.assign(lon=lon, lat=lat, a=ctl_act).groupby("a")[["lon", "lat"]].median()
    d_c = geod_m(lon, lat, med_c.lon.reindex(ctl_act).to_numpy(), med_c.lat.reindex(ctl_act).to_numpy()) / 1000
    ctl = plausible(lon, lat, d_c)
    ev = []
    for a, r in med.iterrows():
        pt = shapely.points(r.lon, r.lat)
        hit = ne.name[shapely.contains(ne.geometry.to_numpy(), pt)].tolist()
        near = ne.name.iloc[int(np.argmin(shapely.distance(ne.geometry.to_numpy(), pt)))]
        sel = (det.actid == a).to_numpy()
        ev.append({"actid": int(a), "split": m.split[sel].iloc[0], "n": int(sel.sum()),
                   "n_aoi": int(det.aoiid[sel].nunique()), "flood_dates": ",".join(sorted(det.flood_date[sel].unique())),
                   "lon_median": round(float(r.lon), 4), "lat_median": round(float(r.lat), 4),
                   "country_ne": hit[0] if hit else f"near {near}", "max_km_from_median": round(float(d_ev[sel].max()), 1),
                   "side_m_min": round(float(det.loc[sel, ["side_top_m", "side_left_m"]].min().min()), 0),
                   "side_m_max": round(float(det.loc[sel, ["side_top_m", "side_left_m"]].max().max()), 0)})
    ev = pd.DataFrame(ev).sort_values(["split", "actid"])
    ev.to_csv(GEOM / "kurosiwo_events.csv", index=False)
    record("kurosiwo: every centre on land (within 0.5 deg) and within 500 km of its event's median",
           bool(ok.all()), bool(ctl.all()),
           {"n_bad": int((~ok).sum()), "max_km_from_event_median": round(float(d_ev.max()), 1),
            "n_events": int(len(ev)), "events_csv": str(GEOM / "kurosiwo_events.csv")},
           "one sample per test event relabelled to the next test event")


def info_utm(task, m, det):
    """Not a check: zone facts for the report."""
    utm = det.crs.str.fullmatch(r"EPSG:32[67]\d\d")
    z = det.crs.str[-2:].astype(int)
    cm = -183 + 6 * z
    off = (m.lon_c - cm + 180) % 360 - 180
    lo, hi = m.lon_min, m.lon_max
    cross = np.floor((lo + 180) / 6) != np.floor((hi + 180) / 6)
    out = {"utm": bool(utm.all()), "n_crs": int(det.crs.nunique()), "max_abs_lon_from_cm_deg": round(float(off.abs().max()), 2),
           "n_centre_outside_own_zone": int((off.abs() > 3).sum()), "n_bbox_straddles_zone_boundary": int(cross.sum())}
    if "id_tile" in det:
        out["n_crs_zone_ne_id_tile_zone"] = int((z != det.id_tile.str[:2].astype(int)).sum())
    if "mgrs_tile" in det:
        out["n_crs_zone_ne_tile_zone"] = int((z != det.mgrs_tile.str[:2].astype(int)).sum())
    # grid convergence: angle of the top edge to the parallel
    from pyproj import Geod
    az, _, _ = Geod(ellps="WGS84").inv(det.ul_lon.to_numpy(), det.ul_lat.to_numpy(), det.ur_lon.to_numpy(),
                                        det.ur_lat.to_numpy())
    out["max_grid_rotation_deg"] = round(float(np.abs(np.asarray(az) - 90).max()), 2)
    w = (m.lon_max - m.lon_min) * np.cos(np.radians(m.lat_c)) * 111.32
    out["max_bbox_over_side"] = round(float((w * 1000 / det[["side_top_m", "side_bottom_m"]].max(axis=1)).max()), 4)
    RESULTS.append({"check": f"{task}: UTM facts (info)", "info": out})
    print(f"[inf] {task}: {out}", flush=True)


def main():
    t0 = time.time()
    ne = ne_frame()
    for task in ("pastis", "cloudsen12", "kurosiwo", "benv2"):
        m = pd.read_parquet(GEOM / f"{task}.parquet")
        det = pd.read_parquet(GEOM / f"{task}_corners.parquet")
        check_table(task, m, det)
        if task == "benv2":
            check_ids_ben(m)
        else:
            check_ids_maps(task, m)
        check_centres(task, m, det)
        check_sizes(task, m, det)
        {"pastis": check_plausible_pastis, "cloudsen12": check_plausible_cloudsen12,
         "kurosiwo": check_plausible_kurosiwo, "benv2": check_plausible_ben}[task](m, det, ne)
        if task in ("cloudsen12", "benv2"):
            info_utm(task, m, det)
        if task == "pastis":
            from pyproj import Geod
            az, _, _ = Geod(ellps="WGS84").inv(det.ul_lon.to_numpy(), det.ul_lat.to_numpy(), det.ur_lon.to_numpy(),
                                                det.ur_lat.to_numpy())
            RESULTS.append({"check": "pastis: facts (info)", "info": {"max_grid_rotation_deg": round(float(np.abs(np.asarray(az) - 90).max()), 2)}})
    bad = [r for r in RESULTS if "holds" in r and not r["holds"]]
    me = Path(__file__).resolve()
    out = {"script": str(me), "script_sha256": hashlib.sha256(me.read_bytes()).hexdigest(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "n_checks": sum("holds" in r for r in RESULTS),
           "n_hold": sum(bool(r.get("holds")) for r in RESULTS), "all_hold": not bad,
           "seconds": round(time.time() - t0, 1), "results": RESULTS}
    (GEOM / "checks.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(f"{out['n_hold']}/{out['n_checks']} checks hold; {GEOM / 'checks.json'}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
