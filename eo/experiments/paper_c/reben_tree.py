#!/usr/bin/env python
"""Paper C, consistency thread, Step 5, build step 5.1: reBEN's CORINE tree and its three levels' labels (`a2seg`, CPU).

    python -I eo/experiments/paper_c/reben_tree.py tree                  # the pruned tree, from train's counts alone
    python -I eo/experiments/paper_c/reben_tree.py check --part tree     # T1, T6 and the tree's recount; freezes it
    python -I eo/experiments/paper_c/reben_tree.py labels                # the level maps; decodes the TEST maps, once
    python -I eo/experiments/paper_c/reben_tree.py check --part labels   # T2-T5 and the descriptive report

The rules are the step plan's 5.1 (docs/plans/paper_c_reben_hierarchy.md, private; written 16 Dec 2026, 15:23, before
any of these numbers). In short:

THE TREE, on train's counts only. CORINE Land Cover 2018's Level 1 (5 classes) and Level 2 (15) as they are; Level 3
pruned to fit the universal map tokenizer's 31 class colours (Enric's item 1, 16 Dec). A code is kept iff it holds at
least b of train's labelled pixels, b = 0.1%. A Level-2 class with at least 2 kept children keeps each as a leaf, and
its other children make one more leaf ("p, other"); with at most 1 kept child it is one leaf, holding all its children.
Above 31 leaves b rises by 0.05% and the rule runs again. A pixel is labelled iff its code is one of CORINE's 44
Level-3 codes; 0 and 999 ("no CLC data") are unlabelled at every level, and any other code stops the build.
Indices: 0 unlabelled at every level; L1 1-5 (CORINE's first digit), L2 1-15 (its Level-2 codes in order), L3 1-n (the
leaves, by their lowest member code). Also fixed here: the masking baseline's fallback (per L1 and L2 class, the leaf
below it with the most train pixels, ties to the lower index) and each leaf's BEN-19 class for item 7 (its members
grouped by A4's CORINE -> BEN-19 grouping, "none" outside the 19; the group with the most train pixels, ties to a class
before "none", then to the lower index).

THE LABELS. Train and val come from A4's packed reference maps (`benv2_refmaps`, read-only); test from reBEN's archive,
decoded here ONCE, after the tree is frozen (`labels` refuses a tree whose check has not passed). The read is on test
(Enric's item 2), and a map's classes determine its patch's BEN v2 labels, so the test maps sit apart (labels/test/),
`load` refuses them unless allow_test, and nothing here reads labels19's test rows or any BEN decode.

THE GATE (`check`): T1 the rule on known answers, T2 a strict tree on every labelled pixel, T3 the sources, T4 BEN's
labels through this path (A4's D0.3, train and val only), T5 the test guard, T6 the fallback and the BEN grouping on
known answers; each with a control that must fail. Then the descriptive report: occurrence per split and level, leaves
per patch (item 6), tiles (item 4), classes absent from test, and the pruned tree's ceiling for item 7.

Writes /data/enric/data/reben_hier/{tree.json, labels/} and /data/enric/reports/paper_c/consistency/reben/tree/.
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

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))                     # run with python -I: the repo root, explicitly
from eo.ben import labels as BL  # noqa: E402
from eo.experiments.bigearthnet import benv2_design_refmaps as R  # noqa: E402  (A4's, read-only: imported, never edited)

SRC = R.OUT                                       # A4's packed train + val maps: maps.npy, rows.npy, meta.json
INDEX, LABELS19 = R.INDEX, R.LABELS19
DATA = Path("/data/enric/data/reben_hier")
TREE = DATA / "tree.json"
LAB = DATA / "labels"
REPORT = Path("/data/enric/reports/paper_c/consistency/reben/tree")
NATIVE = 120
BAR_BP, STEP_BP, MAX_LEAVES = 10, 5, 31           # hundredths of a percent: b = 0.1%, steps of 0.05%; the 31 colours
UNLABELLED = (0, 999)
CODES = tuple(sorted(R.CLC_NAME))                 # CORINE's 44 Level-3 codes
L1_NAMES = {1: "Artificial surfaces", 2: "Agricultural areas", 3: "Forest and semi-natural areas", 4: "Wetlands",
            5: "Water bodies"}
L2_NAMES = {11: "Urban fabric", 12: "Industrial, commercial and transport units",
            13: "Mine, dump and construction sites", 14: "Artificial, non-agricultural vegetated areas",
            21: "Arable land", 22: "Permanent crops", 23: "Pastures", 24: "Heterogeneous agricultural areas",
            31: "Forests", 32: "Scrub and/or herbaceous vegetation associations",
            33: "Open spaces with little or no vegetation", 41: "Inland wetlands", 42: "Maritime wetlands",
            51: "Inland waters", 52: "Marine waters"}
L1_CODES, L2_CODES = tuple(sorted(L1_NAMES)), tuple(sorted(L2_NAMES))
assert len(CODES) == 44 and sorted({c // 10 for c in CODES}) == list(L2_CODES), "CORINE's 44 codes under its 15 classes"
assert sorted({c // 100 for c in CODES}) == list(L1_CODES)
LEVELS = ("L1", "L2", "L3")
NONE = -1                                         # a leaf whose BEN-19 group is "none" (codes outside the 19)


# ------------------------------------------------------------------------------------------------------------ utils
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def write(name: str, rec: dict, md: list[str]) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=_json_default) + "\n")
    (REPORT / f"{name}.md").write_text("\n".join(md) + "\n")
    print(f"wrote {REPORT / name}.json and .md")


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def index_table():
    import pandas as pd
    idx = pd.read_parquet(INDEX)
    if not np.array_equal(idx["row"].to_numpy(), np.arange(len(idx))):
        raise RuntimeError(f"{INDEX}: rows are not 0..n-1")
    idx["tile"] = idx["patch_id"].astype(str).str.extract(r"_(T\d\d[A-Z]{3})_", expand=False)
    if idx["tile"].isna().any():
        raise RuntimeError("a patch id without an MGRS tile")
    return idx


def split_rows(idx, split: str) -> np.ndarray:
    """BEN v2 index rows of a split, in index order."""
    return idx.loc[idx["split"] == split, "row"].to_numpy(np.int64)


# ------------------------------------------------------------------------------------------------------------- rule
def leaves_at(counts: dict, total: int, bar_bp: int, above: bool = False) -> list[dict]:
    """The leaves at bar `bar_bp` (hundredths of a percent of `total` labelled pixels), ordered by lowest member code.
    `above` is T1's control: kept only strictly above the bar."""
    def kept(c: int) -> bool:
        lhs, rhs = int(counts.get(c, 0)) * 10_000, int(bar_bp) * int(total)
        return lhs > rhs if above else lhs >= rhs

    out = []
    for p in L2_CODES:
        ch = [c for c in CODES if c // 10 == p]
        k = [c for c in ch if kept(c)]
        if len(k) <= 1:
            out.append({"kind": "parent", "parent2": p, "members": ch, "name": L2_NAMES[p]})
        else:
            out += [{"kind": "code", "parent2": p, "members": [c], "name": R.CLC_NAME[c]} for c in k]
            rest = [c for c in ch if c not in k]
            if rest:
                out.append({"kind": "other", "parent2": p, "members": rest, "name": f"{L2_NAMES[p]}, other"})
    return sorted(out, key=lambda leaf: min(leaf["members"]))


def prune(counts: dict, bar_bp: int = BAR_BP, step_bp: int = STEP_BP, max_leaves: int = MAX_LEAVES,
          above: bool = False) -> dict:
    """The rule: the bar starts at bar_bp and rises by step_bp until there are at most max_leaves leaves."""
    total = sum(int(counts.get(c, 0)) for c in CODES)
    if total <= 0:
        raise ValueError("no labelled pixels")
    b, steps = int(bar_bp), []
    while True:
        lv = leaves_at(counts, total, b, above)
        steps.append({"bar_bp": b, "n_leaves": len(lv)})
        if len(lv) <= max_leaves:
            return {"bar_bp": b, "steps": steps, "leaves": lv, "total": total}
        b += int(step_bp)
        if b > 10_000:
            raise ValueError("no bar fits")


def fallbacks(leaves: list[dict], tie: str = "low") -> dict:
    """Per L1 and per L2 class, the leaf below it with the most train pixels; ties to the lower index ("low"), or to the
    higher (T6's control). Leaves carry index, parent1_index, parent2_index and train_pixels."""
    out = {}
    for lvl, key, n in (("L1", "parent1_index", len(L1_CODES)), ("L2", "parent2_index", len(L2_CODES))):
        out[lvl] = {}
        for i in range(1, n + 1):
            below = [lf for lf in leaves if lf[key] == i]
            sgn = 1 if tie == "low" else -1
            best = min(below, key=lambda lf: (-lf["train_pixels"], sgn * lf["index"]))
            out[lvl][i] = best["index"]
    return out


def ben_group(members: list[int], counts: dict, lut19: np.ndarray, tie: str = "class_low") -> int:
    """A leaf's BEN-19 class: its members grouped by BEN-19 class (NONE outside the 19), the group with the most train
    pixels; ties to a class before NONE, then to the lower index ("class_low"). T6's control: "none_high", ties to NONE
    first, then to the higher index."""
    groups: dict[int, int] = {}
    for c in members:
        g = int(lut19[c])
        g = NONE if g == R.OTHER else g
        groups[g] = groups.get(g, 0) + int(counts.get(c, 0))
    if tie == "class_low":
        key = lambda g: (-groups[g], g == NONE, g)                      # noqa: E731
    else:
        key = lambda g: (-groups[g], g != NONE, -g)                     # noqa: E731
    return min(groups, key=key)


def build_tree(counts: dict, tie: str = "low", ben_tie: str = "class_low", above: bool = False) -> dict:
    """The whole tree from counts: leaves with indices and parents, lookup tables, parent tables, fallbacks, BEN groups."""
    pr = prune(counts, above=above)
    l1i = {p: i + 1 for i, p in enumerate(L1_CODES)}
    l2i = {p: i + 1 for i, p in enumerate(L2_CODES)}
    lut19 = R.code_to_class()
    leaves = []
    for i, lf in enumerate(pr["leaves"]):
        px = sum(int(counts.get(c, 0)) for c in lf["members"])
        leaves.append({"index": i + 1, "name": lf["name"], "kind": lf["kind"], "members": list(lf["members"]),
                       "parent2": lf["parent2"], "parent2_index": l2i[lf["parent2"]], "parent1": lf["parent2"] // 10,
                       "parent1_index": l1i[lf["parent2"] // 10], "train_pixels": px,
                       "train_share": px / pr["total"]})
    for lf in leaves:
        g = ben_group(lf["members"], counts, lut19, ben_tie)
        lf["ben19"] = g
        lf["ben19_name"] = None if g == NONE else BL.NEW_LABELS[g]
    lut = {lv: [0] * 1024 for lv in LEVELS}
    for c in CODES:
        lut["L1"][c] = l1i[c // 100]
        lut["L2"][c] = l2i[c // 10]
        lut["L3"][c] = next(lf["index"] for lf in leaves if c in lf["members"])
    par32 = [0] + [lf["parent2_index"] for lf in leaves]
    par21 = [0] + [l1i[p // 10] for p in L2_CODES]
    return {"bar_bp": pr["bar_bp"], "bar_percent": pr["bar_bp"] / 100, "steps": pr["steps"],
            "total_train_labelled": pr["total"], "n_leaves": len(leaves), "leaves": leaves,
            "L1": [{"index": l1i[p], "code": p, "name": L1_NAMES[p]} for p in L1_CODES],
            "L2": [{"index": l2i[p], "code": p, "name": L2_NAMES[p], "parent1_index": l1i[p // 10]} for p in L2_CODES],
            "lut": lut, "parent_L3_to_L2": par32, "parent_L2_to_L1": par21,
            "fallback": fallbacks(leaves, tie)}


# ----------------------------------------------------------------------------------------------------------- counts
def a4_arrays():
    """A4's packed maps (mmap) and their BEN v2 index rows, checked against A4's meta.json."""
    meta = json.loads((SRC / "meta.json").read_text())
    maps = np.load(SRC / "maps.npy", mmap_mode="r")
    rows = np.load(SRC / "rows.npy")
    if maps.shape != (len(rows), NATIVE, NATIVE) or maps.dtype != np.uint16:
        raise RuntimeError(f"{SRC}/maps.npy: {maps.shape} {maps.dtype}")
    if sha256_array(rows) != meta["rows_sha256"]:
        raise RuntimeError(f"{SRC}/rows.npy is not A4's (sha256)")
    return maps, rows, meta


def bincount_codes(codes: np.ndarray) -> np.ndarray:
    """(65536,) counts of every uint16 value: nothing above 1023 is cut off."""
    return np.bincount(np.asarray(codes, dtype=np.uint16).ravel(), minlength=65536)


def code_counts(maps: np.ndarray, pos: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """(65536,) pixel counts of every code over maps[pos]."""
    out = np.zeros(65536, dtype=np.int64)
    for s in range(0, len(pos), chunk):
        out += bincount_codes(np.asarray(maps[np.sort(pos[s:s + chunk])]))
    return out


def check_codes(cnt: np.ndarray, what: str) -> None:
    """Stops on any code outside CORINE's 44 and the unlabelled ones (cnt: counts over all 65,536 values)."""
    bad = [int(c) for c in np.nonzero(cnt)[0] if int(c) not in CODES and int(c) not in UNLABELLED]
    if bad:
        raise RuntimeError(f"{what}: codes outside CORINE's 44 and the unlabelled {UNLABELLED}: {bad}")


# ------------------------------------------------------------------------------------------------------------- tree
def cmd_tree(a) -> None:
    idx = index_table()
    maps, rows, meta = a4_arrays()
    pos_of = {int(r): i for i, r in enumerate(rows)}
    tr = split_rows(idx, "train")
    pos = np.asarray([pos_of[int(r)] for r in tr], dtype=np.int64)
    t0 = time.time()
    cnt = code_counts(maps, pos)
    check_codes(cnt, "train")
    counts = {c: int(cnt[c]) for c in CODES}
    tree = build_tree(counts)
    tree.update({
        "rule": "docs/plans/paper_c_reben_hierarchy.md 5.1 (16 Dec 2026, 15:23): a CORINE Level-3 code is kept iff it "
                "holds >= b of train's labelled pixels (b = 0.1%); a Level-2 class with >= 2 kept children keeps each "
                "as a leaf plus one 'other' leaf for its other children, with <= 1 it is one leaf; above 31 leaves b "
                "rises by 0.05%",
        "train_patches": int(len(tr)), "train_counts": counts,
        "train_unlabelled": {str(c): int(cnt[c]) for c in UNLABELLED},
        "sources": {"a4_maps_sha256": meta["maps_sha256"], "a4_rows_sha256": meta["rows_sha256"],
                    "index_sha256": sha256_file(INDEX)},
        "script_sha256": script_sha256(), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1)})
    DATA.mkdir(parents=True, exist_ok=True)
    if TREE.exists():
        raise SystemExit(f"{TREE} exists: the tree is written once (move it aside to rebuild)")
    TREE.write_text(json.dumps(tree, indent=1) + "\n")
    print(f"tree: bar {tree['bar_percent']}% after {len(tree['steps'])} step(s) {tree['steps']}, {tree['n_leaves']} "
          f"leaves; sha256 {sha256_file(TREE)}")
    for lf in tree["leaves"]:
        print(f"  L3 {lf['index']:2d} {lf['kind']:6s} {str(lf['members']):28s} {100 * lf['train_share']:8.4f}%  "
              f"{lf['name']}  -> BEN {lf['ben19_name']}")


def load_tree(require_gate: bool = True) -> dict:
    """tree.json, refused unless check --part tree passed on exactly this file."""
    tree = json.loads(TREE.read_text())
    if require_gate:
        g = REPORT / "gate_tree.json"
        if not g.exists():
            raise SystemExit("check --part tree has not run: the tree is not frozen")
        gate = json.loads(g.read_text())
        if not gate.get("pass") or gate.get("tree_sha256") != sha256_file(TREE):
            raise SystemExit(f"{g}: the tree gate did not pass on this tree.json")
    return tree


def luts(tree: dict) -> dict:
    """The code -> class lookup tables, padded to all 65,536 uint16 values (0 above CORINE's codes)."""
    out = {}
    for lv in LEVELS:
        t = np.zeros(65536, dtype=np.uint8)
        t[:1024] = np.asarray(tree["lut"][lv], dtype=np.uint8)
        out[lv] = t
    return out


def apply_lut(t: np.ndarray, codes: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """t[codes] for (N, 120, 120) uint16 codes, chunk by chunk."""
    out = np.empty(codes.shape, dtype=t.dtype)
    for s in range(0, len(codes), chunk):
        out[s:s + chunk] = t[np.asarray(codes[s:s + chunk])]
    return out


# ----------------------------------------------------------------------------------------------------------- labels
def stream_test_members(want: set, decode: bool = True):
    """Yield (patch id, (120, 120) uint16 codes) for the archive's members whose patch id is in `want`. The archive's
    size and md5 are checked first, as A4's pack checks them. Members of other patches pass by undecoded."""
    from rasterio.io import MemoryFile
    if R.ARCHIVE.stat().st_size != R.ARCHIVE_BYTES:
        raise RuntimeError(f"{R.ARCHIVE}: {R.ARCHIVE.stat().st_size} bytes, expected {R.ARCHIVE_BYTES}")
    md5 = hashlib.md5()
    with open(R.ARCHIVE, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            md5.update(b)
    if md5.hexdigest() != R.ARCHIVE_MD5:
        raise RuntimeError(f"{R.ARCHIVE}: md5 {md5.hexdigest()}, expected {R.ARCHIVE_MD5}")
    p = subprocess.Popen(["zstd", "-dc", str(R.ARCHIVE)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                parts = m.name.split("/")
                pid = parts[2] if len(parts) >= 4 else None
                if pid is None or parts[-1] != f"{pid}_reference_map.tif":
                    raise RuntimeError(f"unexpected member {m.name}")
                if pid not in want:
                    continue
                with MemoryFile(tf.extractfile(m).read()) as mf, mf.open() as ds:
                    arr = ds.read()
                    px = (round(float(ds.transform[0]), 3), round(float(-ds.transform[4]), 3))
                if arr.shape != (1, NATIVE, NATIVE) or arr.dtype != np.uint16 or px != (10.0, 10.0):
                    raise RuntimeError(f"{pid}: {arr.shape} {arr.dtype} at {px} m")
                yield pid, arr[0]
    finally:
        p.stdout.close()
        if p.wait() not in (0, -13):                     # -13: SIGPIPE when a caller stops early
            raise RuntimeError("zstd failed")


def cmd_labels(a) -> None:
    import pandas as pd
    tree = load_tree()
    lut = luts(tree)
    idx = index_table()
    maps, rows, meta = a4_arrays()
    pos_of = {int(r): i for i, r in enumerate(rows)}
    out_meta = {"tree_sha256": sha256_file(TREE), "script_sha256": script_sha256(), "splits": {}}
    t0 = time.time()
    shares = {}
    for s in ("train", "val"):
        sr = split_rows(idx, s)
        codes = np.asarray(maps[np.asarray([pos_of[int(r)] for r in sr], dtype=np.int64)])
        check_codes(bincount_codes(codes), s)
        d = LAB / s
        d.mkdir(parents=True, exist_ok=True)
        rec = {"n": int(len(sr)), "rows_sha256": sha256_array(sr), "codes_sha256": sha256_array(codes)}
        for lv in LEVELS:
            arr = apply_lut(lut[lv], codes)
            np.save(d / f"{lv}.npy", arr)
            rec[f"{lv}_sha256"] = sha256_array(arr)
        np.save(d / "rows.npy", sr)
        shares[s] = (~np.isin(codes, UNLABELLED)).mean((1, 2))
        out_meta["splits"][s] = rec
        print(f"labels {s}: {len(sr)} patches", flush=True)
    # --- test: decoded here, once, after the tree's gate (Enric's item 2)
    te = split_rows(idx, "test")
    pid_row = {str(p): int(r) for p, r in zip(idx.loc[idx["split"] == "test", "patch_id"], te)}
    at = {r: i for i, r in enumerate(te)}
    codes = np.zeros((len(te), NATIVE, NATIVE), dtype=np.uint16)
    seen = np.zeros(len(te), dtype=bool)
    t1 = time.time()
    for pid, arr in stream_test_members(set(pid_row)):
        i = at[pid_row[pid]]
        if seen[i]:
            raise RuntimeError(f"{pid}: two test maps")
        codes[i], seen[i] = arr, True
    if not seen.all():
        raise RuntimeError(f"{int((~seen).sum())} test patches have no map")
    check_codes(bincount_codes(codes), "test")
    d = LAB / "test"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "codes.npy", codes)
    np.save(d / "rows.npy", te)
    rec = {"n": int(len(te)), "rows_sha256": sha256_array(te), "codes_sha256": sha256_array(codes),
           "decoded": int(seen.sum()), "decode_seconds": round(time.time() - t1, 1),
           "decoded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "reBEN's test reference maps, decoded once for Step 5's read (Enric's item 2, 16 Dec). They also "
                   "determine BEN v2's test labels: never joined to labels19's test rows or to any BEN decode."}
    for lv in LEVELS:
        arr = apply_lut(lut[lv], codes)
        np.save(d / f"{lv}.npy", arr)
        rec[f"{lv}_sha256"] = sha256_array(arr)
    shares["test"] = (~np.isin(codes, UNLABELLED)).mean((1, 2))
    out_meta["splits"]["test"] = rec
    print(f"labels test: {len(te)} patches decoded in {rec['decode_seconds']} s", flush=True)
    tab = []
    for s in ("train", "val", "test"):
        sr = split_rows(idx, s)
        sub = idx.set_index("row").loc[sr]
        tab.append(pd.DataFrame({"split": s, "row": sr, "patch_id": sub["patch_id"].astype(str).to_numpy(),
                                 "tile": sub["tile"].to_numpy(), "labelled_share": shares[s]}))
    tab = pd.concat(tab, ignore_index=True)
    tab.to_parquet(LAB / "index.parquet", index=False)
    out_meta["index_sha256"] = sha256_file(LAB / "index.parquet")
    out_meta["seconds"] = round(time.time() - t0, 1)
    out_meta["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (LAB / "meta.json").write_text(json.dumps(out_meta, indent=1) + "\n")
    print(f"wrote {LAB}")


def load(split: str, level: str = "L3", allow_test: bool = False) -> np.ndarray:
    """A split's level maps ((N, 120, 120) uint8, index order) or, with level "codes", test's CORINE codes. The test
    split is refused unless allow_test: only Step 5's read opens it."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("reBEN's test maps are refused: only Step 5's read opens them (allow_test)")
    if level == "codes" and split != "test":
        raise ValueError("train and val codes are A4's (benv2_refmaps)")
    if level not in LEVELS + ("codes",):
        raise ValueError(f"level {level!r}")
    return np.load(LAB / split / f"{level}.npy")


# ------------------------------------------------------------------------------------------------------------ check
def planted(values: dict, total: int | None = None, filler: int = 211) -> dict:
    """Counts over CORINE's 44 codes: `values`, every other code 0, and `filler` topped up to `total`."""
    c = {code: 0 for code in CODES}
    c.update({int(k): int(v) for k, v in values.items()})
    if total is not None:
        c[filler] += int(total) - sum(c.values())
        assert c[filler] >= 0
    return c


def members_of(tree_or_leaves, parent2: int) -> list[list[int]]:
    leaves = tree_or_leaves["leaves"] if isinstance(tree_or_leaves, dict) else tree_or_leaves
    return [lf["members"] for lf in leaves if lf["parent2"] == parent2]


def t1_rule(counts_train: dict) -> dict:
    """The rule on known answers, its control, and the leaf count on train's counts."""
    res = {}
    # (a) exactly at b kept, one pixel less merged; 21 gains an "other" leaf. Total 1,000,000: b is 1,000 pixels.
    ex = planted({212: 1_000, 213: 999}, total=1_000_000)
    t = prune(ex)
    got = [lf["members"] for lf in t["leaves"] if lf["parent2"] == 21]
    res["a_exact_bar"] = {"want": [[211], [212], [213]], "got": got, "ok": got == [[211], [212], [213]]}
    tc = prune(ex, above=True)                                          # control: strictly above the bar
    gotc = [lf["members"] for lf in tc["leaves"] if lf["parent2"] == 21]
    res["a_control_above"] = {"got": gotc, "fires": gotc != got}
    # (b) one kept child: the parent is one leaf; (c) two kept and a rare one: an "other" leaf
    bc = planted({121: 10_000, 122: 10, 123: 10, 124: 10, 521: 5_000, 522: 500, 523: 100_000}, total=1_000_000)
    t = prune(bc)
    g12, g52 = members_of(t["leaves"], 12), members_of(t["leaves"], 52)
    res["b_collapse"] = {"got": g12, "ok": g12 == [[121, 122, 123, 124]]}
    res["c_other"] = {"got": g52, "ok": g52 == [[521], [522], [523]]
                      and [lf["kind"] for lf in t["leaves"] if lf["parent2"] == 52] == ["code", "other", "code"]}
    # (d) 32 leaves at 0.10% -> the bar rises once, to 0.15%, and 31 remain
    big = {c: 20_000 for c in CODES if c // 10 in (21, 22, 24, 31, 32, 41, 51, 52)}
    rare = {c: 500 for c in CODES if c // 10 in (12, 13, 14, 33, 42)}
    rs = planted({**big, **rare, 231: 20_000, 112: 20_000, 111: 1_200}, total=1_000_000)
    t = prune(rs)
    res["d_raise"] = {"steps": t["steps"], "ok": t["steps"] == [{"bar_bp": 10, "n_leaves": 32},
                                                                {"bar_bp": 15, "n_leaves": 31}]}
    # on train's counts
    tt = prune(counts_train)
    res["train"] = {"bar_bp": tt["bar_bp"], "steps": tt["steps"], "n_leaves": len(tt["leaves"]),
                    "ok": len(tt["leaves"]) <= MAX_LEAVES}
    res["pass"] = all(v.get("ok", True) for k, v in res.items() if k not in ("a_control_above",)) \
        and res["a_control_above"]["fires"]
    return res


def t6_fallback_ben() -> dict:
    """The fallback and the BEN grouping on known answers, ties included; each with its control."""
    res = {}
    # 11 and 12 single leaves of 50,000 pixels each: the L1 fallback ties, and goes to 11's leaf (index 1).
    # 211 and 212 tie at 30,000 under 21 (213 kept at 2,000): the L2 fallback goes to 211's leaf.
    # 33 holds 331, 332 and 333 at 300 each (all rare): Beaches, "none" and Natural grassland tie, and the grouping
    # goes to Natural grassland (a class before "none", then the lower index: 11 < 14).
    ct = planted({112: 50_000, 121: 50_000, 211: 30_000, 212: 30_000, 213: 2_000, 331: 300, 332: 300, 333: 300,
                  131: 100, 132: 100}, total=1_000_000, filler=312)
    t = build_tree(ct)
    leaf = {tuple(lf["members"]): lf for lf in t["leaves"]}
    i11 = leaf[(111, 112)]["index"]
    i211 = leaf[(211,)]["index"]
    l33 = leaf[(331, 332, 333, 334, 335)]
    l13 = leaf[(131, 132, 133)]
    ng, beach = BL.NEW_LABELS.index("Natural grassland and sparsely vegetated areas"), \
        BL.NEW_LABELS.index("Beaches, dunes, sands")
    res["fallback_L1_tie"] = {"got": t["fallback"]["L1"][1], "want": i11, "ok": t["fallback"]["L1"][1] == i11}
    res["fallback_L2_tie"] = {"got": t["fallback"]["L2"][5], "want": i211, "ok": t["fallback"]["L2"][5] == i211}
    res["ben_tie"] = {"got": l33["ben19"], "want": ng, "ok": l33["ben19"] == ng}
    res["ben_none"] = {"got": l13["ben19"], "ok": l13["ben19"] == NONE}
    res["ben_plain"] = {"got": leaf[(211,)]["ben19"], "ok": leaf[(211,)]["ben19"] == BL.NEW_LABELS.index("Arable land")}
    # controls: ties to the higher index; ties to "none" first, then the higher index
    tc = build_tree(ct, tie="high", ben_tie="none_high")
    leafc = {tuple(lf["members"]): lf for lf in tc["leaves"]}
    res["control_fallback_high"] = {"got": [tc["fallback"]["L1"][1], tc["fallback"]["L2"][5]],
                                    "fires": tc["fallback"]["L1"][1] != i11 and tc["fallback"]["L2"][5] != i211}
    res["control_ben_none_high"] = {"got": leafc[(331, 332, 333, 334, 335)]["ben19"],
                                    "fires": leafc[(331, 332, 333, 334, 335)]["ben19"] != ng}
    res["beaches_index"], res["grassland_index"] = beach, ng
    res["pass"] = all(v["ok"] for k, v in res.items() if isinstance(v, dict) and "ok" in v) \
        and all(v["fires"] for k, v in res.items() if isinstance(v, dict) and "fires" in v)
    return res


def cmd_check_tree(a) -> None:
    tree = json.loads(TREE.read_text())
    idx = index_table()
    maps, rows, meta = a4_arrays()
    pos_of = {int(r): i for i, r in enumerate(rows)}
    pos = np.asarray([pos_of[int(r)] for r in split_rows(idx, "train")], dtype=np.int64)
    cnt = code_counts(maps, pos)
    counts = {c: int(cnt[c]) for c in CODES}
    rec = {"tree_sha256": sha256_file(TREE), "script_sha256": script_sha256()}
    # the recount: the tree rebuilt from a fresh count equals tree.json
    rebuilt = build_tree(counts)
    keys = ("bar_bp", "steps", "n_leaves", "leaves", "lut", "parent_L3_to_L2", "parent_L2_to_L1", "L1", "L2")
    same = all(json.loads(json.dumps(rebuilt[k])) == tree[k] for k in keys) \
        and json.loads(json.dumps(rebuilt["fallback"])) == tree["fallback"] \
        and {int(k): v for k, v in tree["train_counts"].items()} == counts
    rec["recount_equal"] = same
    rec["T1"] = t1_rule(counts)
    rec["T6"] = t6_fallback_ben()
    # the tree's own structure: strict parents, every code in one leaf, n <= 31, every leaf has train pixels
    mem = sorted(c for lf in tree["leaves"] for c in lf["members"])
    rec["structure"] = {"every_code_once": mem == list(CODES), "n_leaves": tree["n_leaves"],
                        "leaves_with_no_train_pixels": [lf["index"] for lf in tree["leaves"] if lf["train_pixels"] == 0],
                        "ok": mem == list(CODES) and tree["n_leaves"] <= MAX_LEAVES
                        and all(lf["parent2"] == min(lf["members"]) // 10 for lf in tree["leaves"])}
    rec["pass"] = bool(same and rec["T1"]["pass"] and rec["T6"]["pass"] and rec["structure"]["ok"])
    md = [f"# Step 5, 5.1: the tree's gate (T1, T6, recount) — {'PASS' if rec['pass'] else 'FAIL'}", "",
          f"tree.json sha256 `{rec['tree_sha256']}`; script `{rec['script_sha256'][:12]}…`", "",
          f"- recount equal: {same}",
          f"- T1 the rule: {rec['T1']['pass']} (exact bar {rec['T1']['a_exact_bar']['ok']}, its control fires "
          f"{rec['T1']['a_control_above']['fires']}; collapse {rec['T1']['b_collapse']['ok']}; other leaf "
          f"{rec['T1']['c_other']['ok']}; bar raise {rec['T1']['d_raise']['ok']}; train: bar {rec['T1']['train']['bar_bp'] / 100}% "
          f"steps {rec['T1']['train']['steps']}, {rec['T1']['train']['n_leaves']} leaves)",
          f"- T6 fallback and BEN grouping: {rec['T6']['pass']} (controls fire: "
          f"{rec['T6']['control_fallback_high']['fires']}, {rec['T6']['control_ben_none_high']['fires']})",
          f"- structure: {rec['structure']}", "", "## The tree", "",
          "| L3 | kind | members | train share | L2 parent | L1 parent | BEN-19 (item 7) |", "|---|---|---|---|---|---|---|"]
    for lf in tree["leaves"]:
        md.append(f"| {lf['index']} {lf['name']} | {lf['kind']} | {', '.join(map(str, lf['members']))} | "
                  f"{100 * lf['train_share']:.4f}% | {lf['parent2']} | {lf['parent1']} | {lf['ben19_name'] or 'none'} |")
    md += ["", "Fallback (masking baseline): L1 " + ", ".join(f"{k}→{v}" for k, v in tree["fallback"]["L1"].items())
           + "; L2 " + ", ".join(f"{k}→{v}" for k, v in tree["fallback"]["L2"].items())]
    write("gate_tree", rec, md)
    print(f"tree gate: {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


def valid_share(l1: np.ndarray, l2: np.ndarray, l3: np.ndarray, par32: np.ndarray, par21: np.ndarray,
                chunk: int = 2000) -> tuple:
    """(valid labelled pixels, labelled pixels): L1 = parent(L2) and L2 = parent(L3), on pixels labelled at L3.
    par32 and par21 are uint8 parent tables; the maps any integer dtype."""
    v = n = 0
    for s in range(0, len(l3), chunk):
        a, b, c = l1[s:s + chunk], l2[s:s + chunk], l3[s:s + chunk]
        lab = c > 0
        ok = (par32[c] == b) & (par21[b] == a) & lab
        v, n = v + int(ok.sum()), n + int(lab.sum())
    return v, n


def cmd_check_labels(a) -> None:
    from eo.eval.ben import f1_macro_tm
    tree = load_tree()
    lut = luts(tree)
    par32 = np.asarray(tree["parent_L3_to_L2"], dtype=np.uint8)
    par21 = np.asarray(tree["parent_L2_to_L1"], dtype=np.uint8)
    idx = index_table()
    maps, rows, meta = a4_arrays()
    pos_of = {int(r): i for i, r in enumerate(rows)}
    y19 = np.load(LABELS19)
    lut19 = R.code_to_class().astype(np.uint8)                          # OTHER = 19 fits
    n3 = tree["n_leaves"]
    rec = {"tree_sha256": sha256_file(TREE), "script_sha256": script_sha256(),
           "labels_meta_sha256": sha256_file(LAB / "meta.json")}
    lv = {s: {k: load(s, k, allow_test=True) for k in LEVELS} for s in ("train", "val", "test")}
    # --- T2: a strict tree on every labelled pixel, the same pixels labelled at every level
    t2 = {}
    for s, m in lv.items():
        v, n = valid_share(m["L1"], m["L2"], m["L3"], par32, par21)
        same_px = bool(((m["L1"] > 0) == (m["L2"] > 0)).all() and ((m["L2"] > 0) == (m["L3"] > 0)).all())
        t2[s] = {"valid": v, "labelled": n, "all_valid": v == n, "same_pixels": same_px}
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(lv["train"]["L3"]), 64, replace=False))
    l1, l2, l3 = (lv["train"][k][pick].astype(np.int64) for k in LEVELS)
    flat = np.flatnonzero(l3.ravel() > 0)
    move = rng.permutation(flat)[: len(flat) // 2]
    l2m = l2.copy().ravel()
    l2m[move] = (l2m[move] - 1 + rng.integers(1, 15, len(move))) % 15 + 1      # another Level-2 class, never its own
    v, n = valid_share(l1, l2m.reshape(l2.shape), l3, par32, par21)
    t2["control_half_moved"] = {"valid_share": v / n, "fires": abs(v / n - 0.5) <= 0.001}
    t2["pass"] = all(t2[s]["all_valid"] and t2[s]["same_pixels"] for s in ("train", "val", "test")) \
        and t2["control_half_moved"]["fires"]
    rec["T2"] = t2
    # --- T3: the sources. train/val: the tree's tables applied to A4's codes, rows joined by patch id
    t3 = {}
    pid = idx.set_index("row")["patch_id"].astype(str)
    a4_pid = pid.loc[rows].to_numpy()
    for s in ("train", "val"):
        sr = np.load(LAB / s / "rows.npy")
        if not np.array_equal(sr, split_rows(idx, s)):
            raise SystemExit(f"{s}: rows.npy is not the split's index rows")
        by_pid = {p: i for i, p in enumerate(a4_pid)}
        pos = np.asarray([by_pid[p] for p in pid.loc[sr].to_numpy()], dtype=np.int64)
        codes = np.asarray(maps[np.sort(pos)])[np.argsort(np.argsort(pos))]        # uint16, in sr's order
        lut2 = {k: np.asarray(json.loads(TREE.read_text())["lut"][k], dtype=np.uint8) for k in LEVELS}  # re-read
        eq = {k: bool(np.array_equal(lut2[k][codes], lv[s][k])) for k in LEVELS}
        nxt = (lut2["L3"][np.roll(codes, 1, 0)] != lv[s]["L3"]).any((1, 2)).mean()
        t3[s] = {"equal": eq, "control_next_patch_differs": float(nxt), "fires": nxt >= 0.9}
    # test: a second, independent decode of 64 seeded members
    te = split_rows(idx, "test")
    tcodes = load("test", "codes", allow_test=True)
    sel = np.sort(np.random.default_rng(1).choice(len(te), 64, replace=False))
    want = {str(pid.loc[int(te[i])]): int(i) for i in sel}
    nb = {str(pid.loc[int(te[(i + 1) % len(te)])]): int(i) for i in sel}   # the next patch's member, for the control
    got, gotn = {}, {}
    for p, arr in stream_test_members(set(want) | set(nb)):
        if p in want:
            got[want[p]] = arr
        if p in nb:
            gotn[nb[p]] = arr
    eq = all(np.array_equal(got[i], tcodes[i]) for i in want.values()) and len(got) == 64
    ctl = np.mean([not np.array_equal(gotn[i], tcodes[i]) for i in nb.values()])
    t3["test"] = {"second_decode_equal": bool(eq), "n": len(got), "control_next_member_differs": float(ctl),
                  "fires": ctl >= 0.9, "levels_equal": {k: bool(np.array_equal(apply_lut(lut[k], tcodes), lv["test"][k]))
                                                        for k in LEVELS}}
    t3["pass"] = all(all(t3[s]["equal"].values()) and t3[s]["fires"] for s in ("train", "val")) \
        and t3["test"]["second_decode_equal"] and t3["test"]["fires"] and all(t3["test"]["levels_equal"].values())
    rec["T3"] = t3
    # --- T4: BEN's labels through this path (A4's D0.3), train and val only
    t4 = {}
    for s in ("train", "val"):
        sr = np.load(LAB / s / "rows.npy")
        by_pid = {p: i for i, p in enumerate(a4_pid)}
        codes = np.asarray(maps[np.asarray([by_pid[p] for p in pid.loc[sr].to_numpy()])])
        cat = apply_lut(lut19, codes)
        pred = R.labels_from_map(cat, 1)
        y = y19[sr]
        if (y < 0).any():
            raise SystemExit(f"{s}: an unlabelled row")
        y = y.astype(bool)
        ex = float((pred == y).all(1).mean())
        exn = float((np.roll(pred, 1, 0) == y).all(1).mean())
        t4[s] = {"exact": ex, "control_next_patch_exact": exn, "fires": exn < 0.1}
    t4["pass"] = all(t4[s]["exact"] == 1.0 and t4[s]["fires"] for s in ("train", "val"))
    rec["T4"] = t4
    # --- T5: the guard
    try:
        load("test", "L3")
        refused = False
    except PermissionError:
        refused = True
    t5 = {"refused_without_allow_test": refused, "n_with": int(len(load("test", "L3", allow_test=True))),
          "rows_in_index_order": bool(np.array_equal(np.load(LAB / "test" / "rows.npy"), te))}
    t5["pass"] = refused and t5["n_with"] == 4000 and t5["rows_in_index_order"]
    rec["T5"] = t5
    rec["pass"] = bool(t2["pass"] and t3["pass"] and t4["pass"] and t5["pass"])
    # --- the descriptive report (deciding nothing)
    import pandas as pd
    tab = pd.read_parquet(LAB / "index.parquet")
    names = {"L1": [x["name"] for x in tree["L1"]], "L2": [x["name"] for x in tree["L2"]],
             "L3": [x["name"] for x in tree["leaves"]]}
    occ = {}
    for s, m in lv.items():
        occ[s] = {}
        for k in LEVELS:
            nc = len(names[k]) + 1
            px = np.bincount(m[k].ravel(), minlength=nc)[:nc]
            pat = np.stack([(m[k] == c).any((1, 2)) for c in range(1, nc)], 1).sum(0)
            occ[s][k] = {"pixels": px[1:].tolist(), "patches": pat.tolist(), "unlabelled_pixels": int(px[0]),
                         "absent": [names[k][c - 1] for c in range(1, nc) if px[c] == 0]}
    rec["occurrence"] = occ
    per_patch = {}
    for s, m in lv.items():
        k3 = np.stack([(m["L3"] == c).any((1, 2)) for c in range(1, n3 + 1)], 1).sum(1)
        per_patch[s] = {"n": int(len(k3)), "one": float((k3 == 1).mean()), "at_least_2": float((k3 >= 2).mean()),
                        "at_least_3": float((k3 >= 3).mean()), "mean": float(k3.mean()),
                        "none_labelled": int((k3 == 0).sum())}
    rec["leaves_per_patch"] = per_patch
    tiles = {}
    for s in ("train", "val", "test"):
        vc = tab.loc[tab.split == s, "tile"].value_counts()
        tiles[s] = {"n_tiles": int(len(vc)), "min": int(vc.min()), "median": float(vc.median()), "max": int(vc.max()),
                    "top5_share": float(vc.head(5).sum() / vc.sum()), "patches": {str(t): int(c) for t, c in vc.items()}}
    rec["tiles"] = tiles
    ben_of_leaf = np.full(n3 + 1, NONE, dtype=np.int64)
    for lf in tree["leaves"]:
        ben_of_leaf[lf["index"]] = lf["ben19"]
    ceil = {}
    for s in ("train", "val"):
        m3 = lv[s]["L3"]
        pres = np.stack([(m3 == c).any((1, 2)) for c in range(1, n3 + 1)], 1)          # (N, n3)
        pred = np.zeros((len(m3), BL.N_CLASSES), dtype=bool)
        for c in range(1, n3 + 1):
            if ben_of_leaf[c] != NONE:
                pred[:, ben_of_leaf[c]] |= pres[:, c - 1]
        y = y19[np.load(LAB / s / "rows.npy")].astype(bool)
        f = f1_macro_tm(y, pred)
        ceil[s] = {"macro_f1": 100 * f["macro_f1"], "exact": float((pred == y).all(1).mean()),
                   "per_class_f1": {BL.SHORT[c]: round(100 * v, 2) for c, v in enumerate(f["per_class_f1"])}}
    rec["item7_ceiling"] = ceil
    md = [f"# Step 5, 5.1: the labels' gate (T2–T5) and the descriptive report — {'PASS' if rec['pass'] else 'FAIL'}", "",
          f"tree.json `{rec['tree_sha256'][:12]}…`; labels/meta.json `{rec['labels_meta_sha256'][:12]}…`; "
          f"script `{rec['script_sha256'][:12]}…`", "",
          "## Gate", "",
          f"- T2 strict tree: " + "; ".join(f"{s} {t2[s]['valid']:,} of {t2[s]['labelled']:,} valid, same pixels "
                                            f"{t2[s]['same_pixels']}" for s in ("train", "val", "test"))
          + f"; control (half moved) {t2['control_half_moved']['valid_share']:.5f}, fires {t2['control_half_moved']['fires']}",
          f"- T3 sources: train {t3['train']['equal']}, val {t3['val']['equal']}; next-patch control "
          f"{t3['train']['control_next_patch_differs']:.3f} / {t3['val']['control_next_patch_differs']:.3f}; test second "
          f"decode {t3['test']['second_decode_equal']} on {t3['test']['n']}, next member differs "
          f"{t3['test']['control_next_member_differs']:.3f}, levels {t3['test']['levels_equal']}",
          f"- T4 BEN labels: train exact {t4['train']['exact']:.4f} (control {t4['train']['control_next_patch_exact']:.4f}), "
          f"val {t4['val']['exact']:.4f} (control {t4['val']['control_next_patch_exact']:.4f})",
          f"- T5 guard: refused {t5['refused_without_allow_test']}, {t5['n_with']} with allow_test, index order "
          f"{t5['rows_in_index_order']}", "",
          "## Leaves per patch (item 6; deciding nothing)", "",
          "| split | patches | one leaf | ≥ 2 | ≥ 3 | mean |", "|---|---|---|---|---|---|"]
    for s, r in per_patch.items():
        md.append(f"| {s} | {r['n']} | {r['one']:.3f} | {r['at_least_2']:.3f} | {r['at_least_3']:.3f} | {r['mean']:.2f} |")
    md += ["", "## Tiles (item 4)", "", "| split | tiles | patches a tile (min / median / max) | top-5 share |",
           "|---|---|---|---|"]
    for s, r in tiles.items():
        md.append(f"| {s} | {r['n_tiles']} | {r['min']} / {r['median']:.0f} / {r['max']} | {r['top5_share']:.2f} |")
    md += ["", "## Occurrence (pixels; patches)", ""]
    for k in LEVELS:
        md += [f"### {k}", "", "| class | train | val | test |", "|---|---|---|---|"]
        for c, nm in enumerate(names[k]):
            md.append(f"| {c + 1} {nm} | " + " | ".join(
                f"{occ[s][k]['pixels'][c]:,}; {occ[s][k]['patches'][c]:,}" for s in ("train", "val", "test")) + " |")
        md += ["", f"Absent from test: {occ['test'][k]['absent'] or 'none'}; unlabelled pixels train / val / test: "
               f"{occ['train'][k]['unlabelled_pixels']:,} / {occ['val'][k]['unlabelled_pixels']:,} / "
               f"{occ['test'][k]['unlabelled_pixels']:,}", ""]
    md += ["## The pruned tree's ceiling for item 7 (train and val; deciding nothing)", "",
           "Each patch's true L3 map, through the leaves' BEN classes, against labels19 (macro F1 at 0.5).", ""]
    for s in ("train", "val"):
        md.append(f"- {s}: macro F1 {ceil[s]['macro_f1']:.2f}, exact {ceil[s]['exact']:.4f}; per class "
                  + ", ".join(f"{k} {v}" for k, v in ceil[s]["per_class_f1"].items()))
    write("gate_labels", rec, md)
    print(f"labels gate: {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tree")
    sub.add_parser("labels")
    c = sub.add_parser("check")
    c.add_argument("--part", choices=("tree", "labels"), required=True)
    a = ap.parse_args()
    if a.cmd == "tree":
        cmd_tree(a)
    elif a.cmd == "labels":
        cmd_labels(a)
    elif a.part == "tree":
        cmd_check_tree(a)
    else:
        cmd_check_labels(a)


if __name__ == "__main__":
    main()
