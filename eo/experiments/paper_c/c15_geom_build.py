#!/usr/bin/env python
"""C1.5's spatial-overlap check, step 1: per-sample WGS84 footprints of GEO-Bench-2's PASTIS, CloudSen12, KuroSiwo and
BEN v2, from METADATA ONLY (a2seg env, CPU).

    source /data/enric/miniforge3/etc/profile.d/conda.sh && conda activate a2seg
    nice -n 10 python /data/enric/reports/paper_c/thread1/c15/overlap/code/geom_build.py

Nothing here opens a sample, a label, a mask or a target of any split:
  - the tortillas are read through tacoreader.load (the metadata table); no row is ever .read(). Columns are selected
    by name right after loading, and the label-derived ones are never selected (CloudSen12 thick/thin/cloud_shadow/
    clear_percentage and label_type; KuroSiwo pcovered/pwater/pflood; BEN v2 labels, contains_seasonal_snow,
    contains_cloud_or_shadow). benv2.table() and cloudsen12_table() are NOT called (they read labels / clear_percentage);
  - PASTIS: eo.geobench.sources.pastis_table() (split, patch id, GEO-Bench-2's lon/lat) and PASTIS-R's metadata.geojson
    (one 4-corner polygon per patch, EPSG:2154); only ID_PATCH, Fold, TILE and the geometry are used;
  - BEN v2's row ids: the token root's index.parquet, columns row, pos, split, patch_id (never labels19.npy).

Footprints:
  raster tasks  the 4 corners of the stored raster grid, (x0, y0) + (W, H) x pixel size from stac:geotransform (GDAL
                order, corner convention) in stac:crs, transformed with pyproj to EPSG:4326; the bbox is taken over the
                4 edges densified (16 points each), the centre is the grid centre transformed.
  pastis        PASTIS-R's polygon (ring of 4 corners + closure, EPSG:2154): bbox over its densified edges, centre the
                mean of the 4 corners in EPSG:2154, transformed.
Writes under /data/enric/reports/paper_c/thread1/c15/overlap/geom/:
  <task>.parquet          task, split, sample_id, lon_min, lat_min, lon_max, lat_max, lon_c, lat_c, source
  <task>_corners.parquet  split, sample_id, crs, corners c0..c3 (UL, UR, LR, LL) in lon/lat and in the native CRS,
                          geodesic side lengths, the metadata's own centre(s) and group keys (for the checks)
  build.json              provenance
sample_id is the id the C1.5 test read uses: pastis str(patch_id); cloudsen12 the tortilla id; kurosiwo str(tortilla
position); benv2 the int64 row of the BEN v2 token index (= tortilla position), the `rows` of the test decodes.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/enric/code/Mixture-of-Recursions-for-Vision")
sys.path.insert(0, str(REPO))
from eo.geobench import sources as S  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/thread1/c15/overlap/geom")
BEN_FILE = Path("/data/enric/data/geobench2/benv2/geobench_benv2.tortilla")      # = eo.geobench.benv2.FILE
BEN_INDEX = Path("/data/enric/data/geobench2/benv2/tok/index.parquet")
GEOJSON = S.PASTIS_R / "metadata.geojson"
SPLITS = {"train": "train", "validation": "val", "test": "test"}
ORDER = {"train": 0, "val": 1, "test": 2}
COLS = ["task", "split", "sample_id", "lon_min", "lat_min", "lon_max", "lat_max", "lon_c", "lat_c", "source"]
NDENS = 16                      # points per edge for the bbox
#: metadata columns a raster task may select (never a label-derived one)
STAC = ["tortilla:id", "tortilla:data_split", "stac:crs", "stac:geotransform", "stac:raster_shape", "stac:centroid"]
FORBIDDEN = {"labels", "contains_seasonal_snow", "contains_cloud_or_shadow", "pcovered", "pwater", "pflood",
             "thick_percentage", "thin_percentage", "cloud_shadow_percentage", "clear_percentage", "label_type"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def select(df, cols):
    """The metadata columns `cols` of a tortilla table, as a plain DataFrame; refuses a label-derived column."""
    bad = FORBIDDEN & set(cols)
    if bad:
        raise PermissionError(f"label-derived metadata columns requested: {sorted(bad)}")
    return pd.DataFrame({c: df[c].values for c in cols})


def parse_point(s: str):
    m = re.fullmatch(r"POINT \(([-0-9.eE]+) ([-0-9.eE]+)\)", s.strip())
    if not m:
        raise ValueError(f"not a POINT: {s!r}")
    return float(m.group(1)), float(m.group(2))


def densify(c: np.ndarray, n: int = NDENS) -> np.ndarray:
    """(N, 4, 2) corners -> (N, 4n, 2) points along the 4 edges c0-c1-c2-c3-c0."""
    t = (np.arange(n) / n)[None, None, :, None]
    a = c[:, :, None, :]
    b = np.roll(c, -1, axis=1)[:, :, None, :]
    return (a + t * (b - a)).reshape(len(c), 4 * n, 2)


def to_lonlat(crs: str, xy: np.ndarray) -> np.ndarray:
    from pyproj import Transformer
    tr = Transformer.from_crs(str(crs), "EPSG:4326", always_xy=True)    # str(): pyproj misreads a numpy.str_
    lon, lat = tr.transform(xy[..., 0].ravel(), xy[..., 1].ravel())
    out = np.stack([np.asarray(lon), np.asarray(lat)], -1).reshape(xy.shape)
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite coordinates transforming from {crs}")
    return out


def footprints(crs: np.ndarray, corners: np.ndarray, centre: np.ndarray) -> dict:
    """Per sample: corners (N, 4, 2) and centre (N, 2) in their native CRS -> lon/lat bbox, centre, corners, sides."""
    from pyproj import Geod
    n = len(crs)
    cll = np.full((n, 4, 2), np.nan)
    ctr = np.full((n, 2), np.nan)
    bb = np.full((n, 4), np.nan)
    wrap = np.zeros(n, bool)
    for c in np.unique(crs):
        sel = np.flatnonzero(crs == c)
        cll[sel] = to_lonlat(c, corners[sel])
        ctr[sel] = to_lonlat(c, centre[sel][:, None, :])[:, 0]
        pts = to_lonlat(c, densify(corners[sel]))
        lon, lat = pts[..., 0], pts[..., 1]
        wrap[sel] = (lon.max(1) - lon.min(1)) > 180          # an antimeridian crossing; none is expected
        bb[sel] = np.stack([lon.min(1), lat.min(1), lon.max(1), lat.max(1)], 1)
    g = Geod(ellps="WGS84")
    nxt = np.roll(cll, -1, axis=1)
    _, _, d = g.inv(cll[..., 0].ravel(), cll[..., 1].ravel(), nxt[..., 0].ravel(), nxt[..., 1].ravel())
    sides = np.asarray(d).reshape(n, 4)
    return {"corners_ll": cll, "centre": ctr, "bbox": bb, "wrap": wrap, "sides": sides}


def raster_geometry(t: pd.DataFrame):
    """stac:geotransform/raster_shape -> corners (N, 4, 2) UL, UR, LR, LL and centre (N, 2), native CRS."""
    gt = np.stack([np.asarray(g, dtype=np.float64) for g in t["stac:geotransform"]])
    hw = np.stack([np.asarray(s, dtype=np.int64) for s in t["stac:raster_shape"]])
    if gt.shape[1] != 6 or (gt[:, 2] != 0).any() or (gt[:, 4] != 0).any():
        raise ValueError("a rotated or malformed geotransform")
    x0, dx, y0, dy = gt[:, 0], gt[:, 1], gt[:, 3], gt[:, 5]
    h, w = hw[:, 0].astype(float), hw[:, 1].astype(float)
    x1, y1 = x0 + w * dx, y0 + h * dy
    corners = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1), np.stack([x0, y1], 1)], 1)
    centre = np.stack([x0 + w * dx / 2, y0 + h * dy / 2], 1)
    return corners, centre, gt, hw


def assemble(task, split, sample_id, crs, corners, centre, source, extra: dict):
    f = footprints(np.asarray(crs), corners, centre)
    main = pd.DataFrame({"task": task, "split": split, "sample_id": sample_id,
                         "lon_min": f["bbox"][:, 0], "lat_min": f["bbox"][:, 1],
                         "lon_max": f["bbox"][:, 2], "lat_max": f["bbox"][:, 3],
                         "lon_c": f["centre"][:, 0], "lat_c": f["centre"][:, 1], "source": source})
    det = pd.DataFrame({"split": split, "sample_id": sample_id, "crs": crs})
    for k, nm in enumerate(("ul", "ur", "lr", "ll")):
        det[f"{nm}_lon"], det[f"{nm}_lat"] = f["corners_ll"][:, k, 0], f["corners_ll"][:, k, 1]
    for k, nm in enumerate(("ul", "ur", "lr", "ll")):
        det[f"{nm}_x"], det[f"{nm}_y"] = corners[:, k, 0], corners[:, k, 1]
    det["cx"], det["cy"] = centre[:, 0], centre[:, 1]
    for k, nm in enumerate(("top", "right", "bottom", "left")):
        det[f"side_{nm}_m"] = f["sides"][:, k]
    det["wraps_antimeridian"] = f["wrap"]
    for k, v in extra.items():
        det[k] = v
    key = main.split.map(ORDER)
    o = np.argsort(key.to_numpy(), kind="stable")
    return main.iloc[o].reset_index(drop=True)[COLS], det.iloc[o].reset_index(drop=True)


def build_pastis():
    t = S.pastis_table()                                   # split, patch_id, lon/lat (NaN for 255 PASTIS-R patches)
    g = json.loads(GEOJSON.read_text())
    crs = g["crs"]["properties"]["name"]
    if not crs.endswith("EPSG::2154"):
        raise ValueError(f"PASTIS-R geojson CRS {crs}")
    feats = {}
    for ft in g["features"]:
        p, geom = ft["properties"], ft["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        if len(polys) != 1 or len(polys[0]) != 1 or len(polys[0][0]) != 5:
            raise ValueError(f"patch {p['ID_PATCH']}: not one 4-corner ring")
        ring = np.asarray(polys[0][0], dtype=np.float64)
        if not np.allclose(ring[0], ring[4]):
            raise ValueError(f"patch {p['ID_PATCH']}: ring not closed")
        pid = int(p["ID_PATCH"])
        if pid in feats:
            raise ValueError(f"patch {pid} twice in the geojson")
        feats[pid] = (ring[:4], int(p["Fold"]), str(p["TILE"]))
    t = t.sort_values(["split", "patch_id"], key=lambda c: c.map(ORDER) if c.name == "split" else c).reset_index(drop=True)
    miss = sorted(set(t.patch_id) - set(feats))
    if miss:
        raise ValueError(f"{len(miss)} patches without a polygon: {miss[:5]}")
    corners = np.stack([feats[int(p)][0] for p in t.patch_id])
    centre = corners.mean(1)
    extra = {"patch_id": t.patch_id.astype(np.int64).to_numpy(), "fold": [feats[int(p)][1] for p in t.patch_id],
             "tile": [feats[int(p)][2] for p in t.patch_id], "in_pinned": t.in_pinned.to_numpy(),
             "meta_lon": t.lon.to_numpy(float), "meta_lat": t.lat.to_numpy(float)}
    src = "PASTIS-R metadata.geojson polygon (EPSG:2154, 128x128 px at 10 m) -> EPSG:4326"
    return assemble("pastis", t.split.to_numpy(), t.patch_id.astype(int).astype(str).to_numpy(),
                    np.full(len(t), "EPSG:2154"), corners, centre, src, extra)


def _split(v):
    s = pd.Series(v).map(SPLITS)
    if s.isna().any():
        raise ValueError(f"unknown split names {sorted(set(v) - set(SPLITS))}")
    return s.to_numpy()


def _src(t, gt, hw, unit):
    px = sorted(set(np.abs(gt[:, 1]).tolist()) | set(np.abs(gt[:, 5]).tolist()))
    shp = sorted({f"{a}x{b}" for a, b in hw.tolist()})
    fam = sorted({"UTM" if re.fullmatch(r"EPSG:32[67]\d\d", c) else c for c in t["stac:crs"]})
    return (f"tortilla stac:crs+stac:geotransform ({'/'.join(fam)}), {'/'.join(shp)} px at "
            f"{'/'.join(f'{p:g}' for p in px)} {unit} -> EPSG:4326")


def build_cloudsen12():
    import tacoreader
    df = tacoreader.load(str(S.CLOUDSEN12_FILE))
    t = select(df, STAC + ["roi_id", "s2_id", "rai:admin0", "lon", "lat"])
    corners, centre, gt, hw = raster_geometry(t)
    stac = np.array([parse_point(s) for s in t["stac:centroid"]])
    extra = {"tortilla_pos": np.arange(len(t)), "roi_id": t.roi_id.to_numpy(),
             "id_tile": t["tortilla:id"].str.extract(r"_T(\d\d[A-Z]{3})$")[0].to_numpy(),
             "admin0": t["rai:admin0"].to_numpy(), "stac_lon": stac[:, 0], "stac_lat": stac[:, 1],
             "meta_lon": t.lon.to_numpy(float), "meta_lat": t.lat.to_numpy(float)}
    return assemble("cloudsen12", _split(t["tortilla:data_split"]), t["tortilla:id"].astype(str).to_numpy(),
                    t["stac:crs"].to_numpy(), corners, centre, _src(t, gt, hw, "m"), extra)


def build_kurosiwo():
    import tacoreader
    df = tacoreader.load(str(S.KUROSIWO_FILE))          # the metadata table only; kurosiwo_sample() is never called
    t = select(df, STAC + ["actid", "aoiid", "flood_date"])
    if not (t["tortilla:id"].astype(str).to_numpy() == np.arange(len(t)).astype(str)).all():
        raise ValueError("KuroSiwo's tortilla ids are not its positions")
    corners, centre, gt, hw = raster_geometry(t)
    stac = np.array([parse_point(s) for s in t["stac:centroid"]])
    extra = {"tortilla_pos": np.arange(len(t)), "actid": t.actid.to_numpy(np.int64), "aoiid": t.aoiid.astype(str).to_numpy(),
             "flood_date": pd.to_datetime(t.flood_date).dt.strftime("%Y-%m-%d").to_numpy(),
             "stac_lon": stac[:, 0], "stac_lat": stac[:, 1]}
    return assemble("kurosiwo", _split(t["tortilla:data_split"]), np.arange(len(t)).astype(str),
                    t["stac:crs"].to_numpy(), corners, centre, _src(t, gt, hw, "EPSG:3857 units"), extra)


def build_benv2():
    import tacoreader
    df = tacoreader.load(str(BEN_FILE))
    t = select(df, STAC + ["lon", "lat", "patch_id", "country"])
    idx = pd.read_parquet(BEN_INDEX, columns=["row", "pos", "split", "patch_id"])     # never labels19.npy
    if not ((idx.row.to_numpy() == np.arange(len(t))).all() and (idx.pos.to_numpy() == idx.row.to_numpy()).all()):
        raise ValueError("BEN v2's index rows are not the tortilla positions")
    if not (idx.patch_id.astype(str).to_numpy() == t.patch_id.astype(str).to_numpy()).all():
        raise ValueError("BEN v2's index patch ids differ from the tortilla's")
    sp = _split(t["tortilla:data_split"])
    if not (idx.split.astype(str).to_numpy() == sp).all():
        raise ValueError("BEN v2's index splits differ from the tortilla's")
    corners, centre, gt, hw = raster_geometry(t)
    stac = np.array([parse_point(s) for s in t["stac:centroid"]])
    pid = t.patch_id.astype(str)
    m = pid.str.extract(r"_T(\d\d[A-Z]{3})_(\d+)_(\d+)$")
    if m.isna().any().any():
        raise ValueError("a BEN v2 patch id without _T<tile>_<a>_<b>")
    extra = {"tortilla_pos": np.arange(len(t)), "patch_id": pid.to_numpy(), "mgrs_tile": m[0].to_numpy(),
             "id_a": m[1].astype(int).to_numpy(), "id_b": m[2].astype(int).to_numpy(),
             "country": t.country.astype(str).to_numpy(), "stac_lon": stac[:, 0], "stac_lat": stac[:, 1],
             "meta_lon": t.lon.to_numpy(float), "meta_lat": t.lat.to_numpy(float)}
    return assemble("benv2", sp, np.arange(len(t), dtype=np.int64), t["stac:crs"].to_numpy(), corners, centre,
                    _src(t, gt, hw, "m") + " (S1 part's profile)", extra)


BUILD = {"pastis": build_pastis, "cloudsen12": build_cloudsen12, "kurosiwo": build_kurosiwo, "benv2": build_benv2}


def main():
    import pyproj
    import tacoreader
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = sys.argv[1:] or list(BUILD)
    prov = {"script": str(Path(__file__).resolve()), "script_sha256": sha256(Path(__file__).resolve()),
            "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "tacoreader": tacoreader.__version__,
            "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str, "fork_head": None, "tasks": {}}
    try:
        import subprocess
        prov["fork_head"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip()
    except Exception:
        pass
    inputs = {"pastis": {"tortillas": [str(S.PASTIS_DIR / f) for f in S.PASTIS_FILES], "revision": S.PASTIS_REV,
                         "geojson": str(GEOJSON), "geojson_sha256": sha256(GEOJSON)},
              "cloudsen12": {"tortilla": str(S.CLOUDSEN12_FILE), "revision": S.CLOUDSEN12_REV,
                             "pinned_sha256": S.CLOUDSEN12_SHA256},
              "kurosiwo": {"tortilla": str(S.KUROSIWO_FILE), "revision": S.KUROSIWO_REV,
                           "pinned_sha256": S.KUROSIWO_SHA256},
              "benv2": {"tortilla": str(BEN_FILE), "index": str(BEN_INDEX), "index_sha256": sha256(BEN_INDEX)}}
    for task in tasks:
        t0 = time.time()
        main_df, det = BUILD[task]()
        p, q = OUT / f"{task}.parquet", OUT / f"{task}_corners.parquet"
        main_df.to_parquet(p, index=False)
        det.to_parquet(q, index=False)
        prov["tasks"][task] = {"inputs": inputs[task], "rows": int(len(main_df)),
                               "per_split": {k: int(v) for k, v in main_df.split.value_counts().items()},
                               "sample_id_dtype": str(main_df.sample_id.dtype), "source": sorted(set(main_df.source)),
                               "parquet": str(p), "parquet_sha256": sha256(p), "corners": str(q),
                               "corners_sha256": sha256(q), "seconds": round(time.time() - t0, 1)}
        print(task, prov["tasks"][task]["per_split"], f"{time.time() - t0:.0f} s", flush=True)
    bj = OUT / "build.json"
    old = json.loads(bj.read_text()) if bj.exists() else {"tasks": {}}
    old_tasks = {k: v for k, v in old.get("tasks", {}).items() if k not in prov["tasks"]}
    prov["tasks"] = {**old_tasks, **prov["tasks"]}
    bj.write_text(json.dumps(prov, indent=1) + "\n")


if __name__ == "__main__":
    main()
