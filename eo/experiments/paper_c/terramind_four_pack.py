#!/usr/bin/env python
"""Paper C, C16.T: the four tasks' images and labels as plain arrays, for TerraMind-B's runs. `a2seg` env, CPU.

    pack  --task T --split train|val     <PACK>/<T>_<split>_{x,y,rows}.npy: images as stored (nothing resampled or standardized),
                                         labels on the native grid, and the row each sample has in its own table
    check --task T --split S             C1-C3 below, on a sample of rows
    pack  --task T --split test          refused unless <OUT>/GO_TEST names this script's hash; into <PACK>_test

Images: ben (n, 12, 120, 120) DN | cloudsen12 (n, 512, 512, 12) DN, bands last so that a crop is one read | pastis (n, 7, 10, 128,
128) DN, the seven frames | kurosiwo (n, 7, 224, 224) float32: DEM (m), then VV and VH in dB of pre_1, pre_2, post; NaN = no data.
Training and validation files hold no test row, and the runs read these files only.

CHECKS, each with a control that must fail
C1  images equal the source readers' (eo/geobench), row by row (control: the next row)
C2  labels equal the fixed sets our own scorer reads (eo/maps/sets for PASTIS and CloudSen12, tok/labels19 for BEN, the reader for
    KuroSiwo) (control: the next row)
C3  no test row, the split's full count, rows in ascending order (control: a test row planted)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO)]
OUT = Path("/data/enric/reports/paper_c/thread1/tm_shared/tmft4")
PACK = Path("/data/enric/data/tmft4/pack")
SHAPE = {"ben": ((12, 120, 120), np.uint16), "cloudsen12": ((512, 512, 12), np.uint16), "pastis": ((7, 10, 128, 128), np.int16),
         "kurosiwo": ((7, 224, 224), np.float32)}
LABEL = {"ben": (19,), "cloudsen12": (512, 512), "pastis": (128, 128), "kurosiwo": (224, 224)}
COUNT = {"ben": (20000, 4000, 4000), "cloudsen12": (4000, 535, 975), "pastis": (1200, 482, 496), "kurosiwo": (4000, 1000, 2000)}
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SPLITS = ("train", "val", "test")


def split_of(task: str):
    """(split per table row, is the row used) for a task."""
    import pandas as pd
    from eo.geobench import sources as S
    if task == "ben":
        s = pd.read_parquet("/data/enric/data/geobench2/benv2/tok/index.parquet").split.to_numpy()
        return s, np.ones(len(s), bool)
    t = {"cloudsen12": S.cloudsen12_table, "pastis": S.pastis_table, "kurosiwo": S.kurosiwo_table}[task]()
    return t.split.to_numpy(), (t.in_pinned.to_numpy(bool) if task == "pastis" else np.ones(len(t), bool))


def rows(task: str, split: str) -> np.ndarray:
    s, use = split_of(task)
    r = np.flatnonzero((s == split) & use)
    assert len(r) == COUNT[task][SPLITS.index(split)], (task, split, len(r))
    return r


def allowed_test() -> bool:
    g = OUT / "GO_TEST"
    return g.exists() and CODE in g.read_text()


def one(task: str, row: int, split: str):
    """One sample's (image, label) from the source readers. A row of another split is refused."""
    from eo.geobench import benv2 as B, kurosiwo as K, sources as S
    if split_cached(task)[row] != split or (split == "test" and not allowed_test()):
        raise PermissionError(f"{task} row {row} is {split_cached(task)[row]}, asked as {split}")
    if task == "ben":
        x = np.load("/data/enric/data/geobench2/benv2/packed/S2.npy", mmap_mode="r")[row]
        if split == "test":
            y = B.multi_hot(list(B._taco()["labels"].values[row]))
        else:
            y = np.load("/data/enric/data/geobench2/benv2/tok/labels19.npy", mmap_mode="r")[row]
        return np.asarray(x), np.asarray(y, np.uint8)
    if task == "cloudsen12":
        x, y = S.cloudsen12_sample(row)
        return np.moveaxis(x[:12], 0, -1), y
    if task == "pastis":
        s = S.pastis_sample(row)
        return s["s2"][S.pastis_frames_p7(len(s["s2"]))], s["semantic"]
    s = S.kurosiwo_sample(row, allow_test=split == "test")
    return np.concatenate([K.physical(s, f) for f in K.FRAMES]), s["mask"]


_SPLIT: dict = {}


def split_cached(task):
    if task not in _SPLIT:
        _SPLIT[task] = split_of(task)[0]
    return _SPLIT[task]


def _fill(a):
    task, split, part, base = a
    sh, dt = SHAPE[task]
    x = np.lib.format.open_memmap(f"{base}_x.npy.part", mode="r+")
    y = np.lib.format.open_memmap(f"{base}_y.npy.part", mode="r+")
    for i, r in part:
        im, lb = one(task, int(r), split)
        assert im.shape == sh and lb.shape == LABEL[task] and (im.dtype == dt or (im.min() >= np.iinfo(dt).min and im.max() <= np.iinfo(dt).max)), (task, r, im.shape, im.dtype)
        x[i], y[i] = im, lb
    x.flush(), y.flush()
    return len(part)


def pack(task: str, split: str, workers: int) -> None:
    if split == "test" and not allowed_test():
        raise PermissionError("the test split is packed only for the final read, on its own go")
    d = PACK if split != "test" else Path(f"{PACK}_test")
    d.mkdir(parents=True, exist_ok=True)
    base = d / f"{task}_{split}"
    if (d / f"{task}_{split}.json").exists():
        print("packed already")
        return
    r = rows(task, split)
    sh, dt = SHAPE[task]
    np.lib.format.open_memmap(f"{base}_x.npy.part", mode="w+", dtype=dt, shape=(len(r), *sh)).flush()
    np.lib.format.open_memmap(f"{base}_y.npy.part", mode="w+", dtype=np.uint8, shape=(len(r), *LABEL[task])).flush()
    parts = [[(i, r[i]) for i in range(j, min(j + 40, len(r)))] for j in range(0, len(r), 40)]
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for n in ex.map(_fill, [(task, split, p, str(base)) for p in parts]):
            done += n
            if done % 1000 < 40:
                print(f"{task} {split}: {done} of {len(r)}, {time.time() - t0:.0f} s", flush=True)
    np.save(f"{base}_rows.npy", r)
    for k in "xy":
        os.replace(f"{base}_{k}.npy.part", f"{base}_{k}.npy")
    (d / f"{task}_{split}.json").write_text(json.dumps({"task": task, "split": split, "n": len(r), "code_sha256": CODE, "when": time.strftime("%F %T")}))


def true_labels(task: str, split: str, row: int):
    """The label our own scorer reads for this row (train and val)."""
    from eo.geobench import sources as S
    from eo.maps import sets
    if task in ("pastis", "cloudsen12"):
        lab, ids = sets.load(task, split, check=False)
        t = (S.pastis_table().patch_id if task == "pastis" else S.cloudsen12_table().id).iloc[row]
        return np.asarray(lab[[str(i) for i in ids].index(str(t))])
    return one(task, row, split)[1]


def check(task: str, split: str, n: int = 24) -> dict:
    d = PACK if split != "test" else Path(f"{PACK}_test")
    x, y, r = (np.load(d / f"{task}_{split}_{k}.npy", mmap_mode="r") for k in ("x", "y", "rows"))
    ix = np.linspace(0, len(r) - 2, n).astype(int)
    same = lambda a, b: np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind == "f")
    src = [one(task, int(r[i]), split)[0] for i in ix]
    lab = [true_labels(task, split, int(r[i])) for i in ix]
    s = split_cached(task)
    legal = lambda q: bool((s[q] == split).all() and len(q) == COUNT[task][SPLITS.index(split)] and (np.diff(q) > 0).all() and len(x) == len(y) == len(q))
    bad = np.array(r)
    bad[-1] = np.flatnonzero(s == ("test" if split != "test" else "val"))[-1]
    differ = sum(not same(y[i + 1], b) for i, b in zip(ix, lab))
    out = {"task": task, "split": split, "C1": {"ok": all(same(x[i], a) for i, a in zip(ix, src)), "ctrl": not any(same(x[i + 1], a) for i, a in zip(ix, src))},
           "C2": {"ok": all(same(y[i], b) for i, b in zip(ix, lab)), "ctrl": differ > n // 2, "next_row_differs": differ},
           "C3": {"ok": legal(np.asarray(r)), "ctrl": not legal(bad)}}
    out["ok"] = all(out[k]["ok"] and out[k]["ctrl"] for k in ("C1", "C2", "C3"))
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("pack", "check"))
    p.add_argument("--task", choices=sorted(SHAPE), required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "pack":
        pack(a.task, a.split, a.workers)
        return 0
    r = check(a.task, a.split)
    print(json.dumps(r))
    (OUT / "pack_checks").mkdir(parents=True, exist_ok=True)
    (OUT / "pack_checks" / f"{a.task}_{a.split}.json").write_text(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
