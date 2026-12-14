#!/usr/bin/env python
"""Paper C Thread 1, C1.5's spatial-overlap check, before the test read (docs/plans/paper_c_thread1.md, C1.5, "The
spatial-overlap check, before the read", rule written 14 Dec 2026, 18:25; PAPER_C_PLAN §4). `a2seg` env, CPU.

    python eo/experiments/paper_c/c15_overlap.py check [--out DIR]
    python eo/experiments/paper_c/c15_overlap.py run   [--out DIR]

THE RULE (the plan's, summarised): every C1.5 test sample's footprint is a rectangle in longitude/latitude, the
bounding box of its raster's own extent from metadata (the tables under c15/overlap/geom, built and checked by
c15_geom_build.py and c15_geom_check.py: PASTIS 128 px, BEN 120 px, CloudSen12 512 px at 10 m, KuroSiwo 224 px of
EPSG:3857's 10 units, i.e. 10·cos(lat) m on the ground). A TerraMesh sample's rectangle is its centre ± 1.5 km
(half_lat = 1.5/111 degrees, half_lon = half_lat / cos(its latitude)). A test sample overlaps when its rectangle meets
(intersects with positive area) a TerraMesh train or val rectangle, or a training-split rectangle of another of the four
tasks. Its own task's train split does not count (reported beside, not ruled). No further buffer.
Reported: the count per source, and the no-overlap subset: its ids go to subsets.json, whose SHA-256 is fixed (in the
worklog and the plan) before the read. Ids are the vote records' sample ids (maps) and the BEN token index's rows.

check   each case with a control that must fail:
  O1  the inputs: every task's splits and sizes; each map task's test ids equal the samples of all 10 test vote records,
      and BEN's test rows are 24000-27999 and the rows of all 20 BEN test decodes; TerraMesh's metadata has every train
      row (8,929,841) and every val row, with finite centres. Control: a vote record's samples with one id changed.
  O2  the rectangle test: two rectangles sharing an edge do not overlap, moved 1 m into each other they do; a rectangle
      across the antimeridian from a TerraMesh centre is caught.
  O3  a test sample moved onto a TerraMesh centre (one per task, at a random train centre, and one at the highest
      TerraMesh latitude) is caught; one moved to open ocean (no TerraMesh centre within 2 degrees) is not.
  O4  the banded search agrees with an exhaustive pairwise check against all 9.0 M TerraMesh rectangles on 50 test
      samples per task (25 the search flags, 25 it does not, where there are so many). Control: the exhaustive check
      with TerraMesh's half-size at 1.0 km, not 1.5, disagrees on some of them.
run     writes overlap.json (counts per source, per task) and subsets.json (the no-overlap ids per task).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GEO = Path("/data/enric/reports/paper_c/thread1/c15/overlap/geom")
OUT = Path("/data/enric/reports/paper_c/thread1/c15/overlap")
TM_TRAIN = Path("/data/enric/data/TerraMesh/train_meta/train_metadata.parquet")
TM_VAL = Path("/data/enric/data/TerraMesh/val_metadata.parquet")
TVOTES = Path("/data/enric/reports/paper_c/thread1/c15t/votes")
TDEC = Path("/data/enric/reports/paper_c/thread1/c15t/dec")
TASKS = ("pastis", "cloudsen12", "kurosiwo", "benv2")
MAPS = {"pastis": "p7ben", "cloudsen12": "c12", "kurosiwo": "ks"}
N_SPLIT = {"pastis": {"train": 1455, "val": 482, "test": 496}, "cloudsen12": {"train": 4000, "val": 535, "test": 975},
           "kurosiwo": {"train": 4000, "val": 1000, "test": 2000}, "benv2": {"train": 20000, "val": 4000, "test": 4000}}
N_TM = {"train": 8929841, "val": 89088}
HALF_KM = 1.5
KM_PER_DEG = 111.0
SEEDS = (42, 43, 44, 45, 46)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ================================================================================================ geometry
def tm_rects(lon: np.ndarray, lat: np.ndarray, half_km: float = HALF_KM):
    """TerraMesh rectangles as intervals (x0, x1, y0, y1) in degrees: centre ± half_km."""
    hl = half_km / KM_PER_DEG
    hw = hl / np.maximum(np.cos(np.radians(lat)), 1e-3)
    return lon - hw, lon + hw, lat - hl, lat + hl


def task_rects(d: pd.DataFrame):
    """A task's rectangles as intervals (x0, x1, y0, y1): the table's bbox, exactly."""
    return d.lon_min.to_numpy(), d.lon_max.to_numpy(), d.lat_min.to_numpy(), d.lat_max.to_numpy()


def meets(a, b):
    """Positive-area intersection of rectangles given as intervals (x0, x1, y0, y1), broadcasting; strict, so two
    rectangles sharing an edge (equal floats) do not meet. b is shifted by the multiple of 360 degrees nearest to a
    (0 unless they straddle the antimeridian, so the comparison is then exact)."""
    ax0, ax1, ay0, ay1 = map(np.asarray, a)
    bx0, bx1, by0, by1 = map(np.asarray, b)
    sh = np.round(((bx0 + bx1) - (ax0 + ax1)) / 720.0) * 360.0
    return (ay0 < by1) & (by0 < ay1) & (ax0 < bx1 - sh) & (bx0 - sh < ax1)


def sub(r, i):
    """Rows i of a rectangle tuple."""
    return tuple(np.asarray(v)[i] for v in r)


def col(r):
    return tuple(np.asarray(v)[:, None] for v in r)


def row(r):
    return tuple(np.asarray(v)[None, :] for v in r)


class Banded:
    """TerraMesh's rectangles sorted by latitude, searched in the latitude band of each query rectangle."""

    def __init__(self, lon, lat, half_km=HALF_KM):
        o = np.argsort(lat, kind="stable")
        self.order = o
        self.lat = lat[o]
        self.r = tm_rects(lon[o], lat[o], half_km)
        self.hl = half_km / KM_PER_DEG

    def hits(self, q) -> np.ndarray:
        """Indices (into the unsorted input) of the rectangles meeting the query rectangle q = (x0, x1, y0, y1).
        The latitude band is a superset (a 1e-6 degree margin); meets() decides."""
        lo = np.searchsorted(self.lat, q[2] - self.hl - 1e-6, side="left")
        hi = np.searchsorted(self.lat, q[3] + self.hl + 1e-6, side="right")
        m = meets(q, tuple(v[lo:hi] for v in self.r))
        return self.order[lo:hi][m]


def exhaustive(q, lon, lat, half_km=HALF_KM, chunk=250_000) -> list:
    """For each query rectangle, the indices of every TerraMesh rectangle meeting it, by a pairwise test over all rows."""
    out = [[] for _ in range(len(q[0]))]
    for a in range(0, len(lon), chunk):
        m = meets(col(q), row(tm_rects(lon[a:a + chunk], lat[a:a + chunk], half_km)))
        for i, j in zip(*np.nonzero(m)):
            out[i].append(a + j)
    return [np.sort(np.asarray(v, dtype=np.int64)) for v in out]


# ================================================================================================ inputs
def load_inputs():
    geo = {t: pd.read_parquet(GEO / f"{t}.parquet") for t in TASKS}
    tm = {s: pd.read_parquet(p, columns=["center_lon", "center_lat"]) for s, p in
          (("train", TM_TRAIN), ("val", TM_VAL))}
    return geo, tm


def input_faults(geo: dict, tm: dict, samples_override: dict = None) -> list:
    f = []
    for t in TASKS:
        d = geo[t]
        got = d.split.value_counts().to_dict()
        if got != N_SPLIT[t]:
            f.append(f"{t}: splits {got}")
        if d[["lon_min", "lat_min", "lon_max", "lat_max"]].isna().any().any() or not d.sample_id.is_unique:
            f.append(f"{t}: missing geometry or repeated ids")
    for t, g in MAPS.items():
        test = set(map(str, geo[t].loc[geo[t].split == "test", "sample_id"]))
        for row in ("s", "m"):
            for seed in SEEDS:
                p = TVOTES / f"{row}{seed}-{g}" / t / "counts.json"
                s = (samples_override or {}).get(str(p)) or json.loads(p.read_text())["samples"]
                if set(map(str, s)) != test or len(s) != len(test):
                    f.append(f"{p}: samples differ from the table's test ids")
    test = geo["benv2"].loc[geo["benv2"].split == "test", "sample_id"].to_numpy()
    if not np.array_equal(np.sort(test), np.arange(24000, 28000)):
        f.append("benv2: test rows are not 24000-27999")
    npz = sorted(TDEC.glob("[sm]4[2-6]-p7ben/ben/*/checkpoint-*/test_k64/*.npz"))
    if len(npz) != 20:
        f.append(f"benv2: {len(npz)} test decodes, not 20")
    for p in npz:
        if not np.array_equal(np.load(p)["rows"], np.arange(24000, 28000)):
            f.append(f"{p}: rows are not 24000-27999")
    for s, n in N_TM.items():
        d = tm[s]
        if len(d) != n or not np.isfinite(d[["center_lon", "center_lat"]].to_numpy()).all():
            f.append(f"TerraMesh {s}: {len(d)} rows (want {n}) or a non-finite centre")
    return f


# ================================================================================================ the overlap
def overlap(geo: dict, tm: dict) -> tuple:
    bands = {s: Banded(tm[s].center_lon.to_numpy(), tm[s].center_lat.to_numpy()) for s in tm}
    train = {t: task_rects(geo[t][geo[t].split == "train"]) for t in TASKS}
    res, subsets, flags = {}, {}, {}
    for t in TASKS:
        d = geo[t][geo[t].split == "test"].reset_index(drop=True)
        q = task_rects(d)
        src = {}
        for s, b in bands.items():
            src[f"terramesh_{s}"] = np.array([len(b.hits(sub(q, i))) > 0 for i in range(len(d))])
        for u in TASKS:
            hit = np.zeros(len(d), bool)
            for a in range(0, len(d), 500):
                hit[a:a + 500] = meets(col(sub(q, slice(a, a + 500))), row(train[u])).any(1)
            src[f"{u}_train"] = hit
        ruled = [k for k in src if k != f"{t}_train"]
        anyhit = np.logical_or.reduce([src[k] for k in ruled])
        ids = d.sample_id.to_numpy()
        keep = ids[~anyhit]
        res[t] = {"n_test": int(len(d)), "per_source": {k: int(v.sum()) for k, v in src.items() if k in ruled},
                  "own_train_info": int(src[f"{t}_train"].sum()), "n_overlap": int(anyhit.sum()),
                  "n_no_overlap": int((~anyhit).sum())}
        subsets[t] = {"no_overlap": [int(x) for x in keep] if t == "benv2" else [str(x) for x in keep],
                      "n": int(len(keep)), "of": int(len(d))}
        flags[t] = anyhit
        print(f"{t}: {res[t]}", flush=True)
    return res, subsets, flags


# ================================================================================================ commands
def cmd_run(a) -> int:
    out = Path(a.out)
    ck = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
    if ck.get("pass") is not True or ck.get("script_sha256") != sha_file(Path(__file__)):
        raise SystemExit("check.json does not pass for this script")
    geo, tm = load_inputs()
    f = input_faults(geo, tm)
    if f:
        raise SystemExit("inputs: " + " | ".join(f))
    t0 = time.time()
    res, subsets, _ = overlap(geo, tm)
    sub = {"rule": "docs/plans/paper_c_thread1.md, C1.5, The spatial-overlap check, before the read (14 Dec 2026, 18:25)",
           **subsets}
    out.mkdir(parents=True, exist_ok=True)
    (out / "subsets.json").write_text(json.dumps(sub, indent=0) + "\n")
    rec = {"rule": sub["rule"], "script_sha256": sha_file(Path(__file__)), "tasks": res,
           "subsets": str(out / "subsets.json"), "subsets_sha256": sha_file(out / "subsets.json"),
           "inputs": {**{f"geom_{t}": sha_file(GEO / f"{t}.parquet") for t in TASKS},
                      "terramesh_train_meta": sha_file(TM_TRAIN), "terramesh_val_meta": sha_file(TM_VAL)},
           "terramesh_half_km": HALF_KM, "seconds": round(time.time() - t0, 1),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "overlap.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"subsets.json sha256 {rec['subsets_sha256']}", flush=True)
    return 0


def cmd_check(a) -> int:
    out = Path(a.out)
    cases, ok = [], True

    def case(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        cases.append({"case": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'} {name}: {detail}", flush=True)

    geo, tm = load_inputs()
    f = input_faults(geo, tm)
    case("O1 the inputs", not f, "; ".join(f[:3]) or "splits, ids, decodes' rows and TerraMesh rows all as expected")
    p = TVOTES / "m42-ks" / "kurosiwo" / "counts.json"
    s = json.loads(p.read_text())["samples"]
    case("O1 control: a vote record with one id changed is refused",
         bool(input_faults(geo, tm, {str(p): s[:-1] + ["99999"]})))

    # O2: the rectangle test
    lat0, lon0 = 46.0, 7.0
    t = tm_rects(np.array([lon0]), np.array([lat0]))
    one_m = 0.001 / (KM_PER_DEG * np.cos(np.radians(lat0)))
    east = (t[1], t[1] + 0.01, t[2] + 0.001, t[3] - 0.001)               # shares TerraMesh's east edge
    north = (t[0] + 0.001, t[1] - 0.001, t[3], t[3] + 0.01)              # shares its north edge
    edge = bool(meets(east, t)[0]) or bool(meets(north, t)[0])
    inside = bool(meets((east[0] - one_m, east[1] - one_m, east[2], east[3]), t)[0])
    gap = bool(meets((east[0] + one_m, east[1] + one_m, east[2], east[3]), t)[0])
    case("O2 rectangles sharing an edge do not meet; 1 m into each other they do; 1 m apart they do not",
         (not edge) and inside and not gap, f"edge {edge}, 1 m in {inside}, 1 m apart {gap}")
    near = tm_rects(np.array([-179.995]), np.array([10.0]))
    far = tm_rects(np.array([-179.4]), np.array([10.0]))
    q = (np.array([179.985]), np.array([179.995]), np.array([9.995]), np.array([10.005]))
    case("O2 across the antimeridian: caught when near, not when far",
         bool(meets(q, near)[0]) and not bool(meets(q, far)[0]))

    # O3: moved samples
    band_tr = Banded(tm["train"].center_lon.to_numpy(), tm["train"].center_lat.to_numpy())
    rng = np.random.default_rng(0)
    caught = []
    for t in TASKS:
        d = geo[t][geo[t].split == "test"]
        r = task_rects(d.iloc[:1])
        hx, hy = (r[1][0] - r[0][0]) / 2, (r[3][0] - r[2][0]) / 2
        j = int(rng.integers(0, N_TM["train"]))
        x, y = tm["train"].center_lon.iat[j], tm["train"].center_lat.iat[j]
        caught.append(j in set(band_tr.hits((x - hx, x + hx, y - hy, y + hy)).tolist()))
    j = int(np.argmax(tm["train"].center_lat.to_numpy()))
    x, y = tm["train"].center_lon.iat[j], tm["train"].center_lat.iat[j]
    caught.append(j in set(band_tr.hits((x - 0.03, x + 0.03, y - 0.005, y + 0.005)).tolist()))
    case("O3 a test sample moved onto a TerraMesh centre is caught (4 tasks, and the highest latitude)", all(caught),
         str(caught))
    ocean = [(-30.0, -40.0), (-140.0, 0.0), (75.0, -30.0)]
    near = [int(((np.abs(tm["train"].center_lon - x) < 2) & (np.abs(tm["train"].center_lat - y) < 2)).sum()) for x, y in ocean]
    free = [len(band_tr.hits((x - 0.03, x + 0.03, y - 0.03, y + 0.03))) == 0 for x, y in ocean]
    case("O3 control: moved to open ocean (no TerraMesh centre within 2 degrees), not caught",
         all(free) and not any(near), f"centres within 2 degrees {near}")

    # O4: banded against exhaustive
    agree, n_q, n_hit, ctl_dis = True, 0, 0, 0
    lon, lat = tm["train"].center_lon.to_numpy(), tm["train"].center_lat.to_numpy()
    for t in TASKS:
        d = geo[t][geo[t].split == "test"].reset_index(drop=True)
        q = task_rects(d)
        flag = np.array([len(band_tr.hits(sub(q, i))) > 0 for i in range(len(d))])
        pick = np.concatenate([rng.permutation(np.nonzero(flag)[0])[:25], rng.permutation(np.nonzero(~flag)[0])[:25]])
        ex = exhaustive(sub(q, pick), lon, lat)
        for k, i in enumerate(pick):
            agree &= bool(np.array_equal(np.sort(band_tr.hits(sub(q, i))), ex[k]))
        n_q += len(pick)
        n_hit += int(flag[pick].sum())
        ex1 = exhaustive(sub(q, pick), lon, lat, half_km=1.0)
        ctl_dis += sum(not np.array_equal(ex1[k], ex[k]) for k in range(len(pick)))
        print(f"  O4 {t}: {len(pick)} samples ({int(flag[pick].sum())} flagged)", flush=True)
    case("O4 the banded search equals the exhaustive pairwise check", agree, f"{n_q} samples, {n_hit} flagged")
    case("O4 control: TerraMesh at 1.0 km instead of 1.5 differs on some", ctl_dis > 0, f"{ctl_dis} of {n_q} differ")

    rec = {"pass": bool(ok), "cases": cases, "script_sha256": sha_file(Path(__file__)),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"check: {'PASS' if ok else 'FAIL'} ({sum(c['pass'] for c in cases)} of {len(cases)})", flush=True)
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    for n in ("check", "run"):
        sp.add_parser(n).add_argument("--out", default=str(OUT))
    a = p.parse_args()
    return {"check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
