#!/usr/bin/env python
"""Paper C, consistency thread, Step 5, build step 5.2: reBEN's map tokens (`a2seg`).

    python -I eo/experiments/paper_c/reben_root.py index                                       # views.parquet (CPU)
    python -I eo/experiments/paper_c/reben_root.py gate --part cpu                             # M1-M3 (CPU)
    python -I -X faulthandler eo/experiments/paper_c/reben_root.py maps --level L1 --expect-gpu "TITAN V"   # (GPU)
    python -I eo/experiments/paper_c/reben_root.py gate --part gpu --expect-gpu "TITAN V"      # M4-M5 (GPU)
    python -I eo/experiments/paper_c/reben_root.py inputs                                      # 5.3's inputs (CPU)

The rules are the step plan's 5.2 (docs/plans/paper_c_reben_hierarchy.md, private; written 16 Dec 2026, 15:46, before
any of these numbers). MM-5B's eo/experiments/paper_c/mm5b_root.py is the model: read, never edited.

THE VIEWS (`tok/views.parquet`). Train is 5.1's 20,000 patches x k = 0..7, patch-major (view 8 i + k for the split's
i-th patch); then val and test, 4,000 patches each at k = 0: 168,000 views. A view's input row is 8 row + k in A4's
dihedral roots (geobench2_tta) for train, and the row in BEN v2's roots for val and test. Test is refused unless
allow_test, as 5.1's labels are.
THE PALETTES (decision 6, with an overflow rule). CORINE's L1 classes name LULC classes: artificial surfaces -> built
area (5), agricultural areas -> crops (4), forest and semi-natural areas -> trees (2), wetlands -> flooded vegetation
(3), water bodies -> water (1). At L2 and L3 the L1 class's largest class (5.1's train pixels; ties to the lower index)
takes its colour. Every other class takes 10, 11, ... in class order, and past 31 the colours of 1-9 no class took, in
index order. Class 0 (unlabelled: codes 999 and 0) takes the void colour.
THE MAPS. Each level's native 120 x 120 map turned by eo/geobench/s2.dihedral(x, k) at native resolution (as A4 turned
the inputs before their resize), rendered by palette.render (nearest) to the tokenizer's 224, encoded by the frozen
b4375_224 with run_fixed at its batch (cuDNN deterministic, TF32 off): each split one block in view order, in chunks
that are multiples of the batch, resumable by present.npy, the whole artifact on one card.
THE GATE. CPU: M1 the index, M2 the palettes, M3 the views' orientation (our dihedral on a marker; A4's convention read
from its S2 token grids). GPU, on the artifact's card: M4 the tokens (a fresh encode equals the stored rows), M5 the
ceiling on val (1.2's floors). Each check has a control that must fail.

THE INPUTS (5.3, `inputs`, after the GPU gate). The root made self-contained, as MM-5B's: inputs.parquet (one row per
view) and S2L2A_tok224 and S1GRD_tok224 in view order, copied from each view's source row; then tok/manifest.json,
every artifact's SHA-256 beside 5.2's gates' records. eo/data/reben_dataset.py reads the root; the gate
eo/scripts/verify_reben_formats.py (R5) holds the copy equal to its sources.

Writes /data/enric/data/reben_hier/tok/ and /data/enric/reports/paper_c/consistency/reben/root/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))                       # run with python -I: the repo root, explicitly
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reben_tree as T  # noqa: E402  (5.1's: the tree, the labels and their loaders)

TOK = T.DATA / "tok"
VIEWS = TOK / "views.parquet"
REPORT = Path("/data/enric/reports/paper_c/consistency/reben/root")
ARM = "b4375_224"
BEN_ROOT = Path("/data/enric/data/geobench2/benv2/tok")         # BEN v2's tokens, one row per index row
TTA_ROOT = Path("/data/enric/data/geobench2_tta/benv2/tok")     # A4's O4b dihedral views: row 8 i + k
MODS = ("S2L2A", "S1GRD")
SPLITS = ("train", "val", "test")
KS = {"train": tuple(range(8)), "val": (0,), "test": (0,)}
N_PATCHES = {"train": 20_000, "val": 4_000, "test": 4_000}
N_VIEWS = sum(N_PATCHES[s] * len(KS[s]) for s in SPLITS)       # 168,000
LEVELS = T.LEVELS
MAP_CHUNK = 2048
FLOORS = {"L1": 0.95, "L2": 0.85, "L3": 0.85}                   # MM-5B's 1.2
GRID = 14
#: CORINE L1 index -> the LULC class it names, which is that class's palette colour (palette.LULC_NAMES)
L1_LULC = {1: 5, 2: 4, 3: 2, 4: 3, 5: 1}
L1_LULC_NAMES = {1: "built area", 2: "crops", 3: "trees", 4: "flooded vegetation", 5: "water"}


# ------------------------------------------------------------------------------------------------------- helpers
def commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def code_sha256() -> str:
    return T.sha256_file(Path(__file__).resolve())


def write_report(name: str, rec: dict, md: list) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = code_sha256()
    rec["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (REPORT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=T._json_default) + "\n")
    (REPORT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def expect_gpu(name: str) -> str:
    import torch
    gpu = torch.cuda.get_device_name(0)
    if name not in gpu:
        raise SystemExit(f"expected {name}, CUDA returned {gpu}")
    return gpu


def gates_51() -> dict:
    """5.1's two gates must have passed on exactly the tree and the labels on disk."""
    gt = json.loads((T.REPORT / "gate_tree.json").read_text())
    gl = json.loads((T.REPORT / "gate_labels.json").read_text())
    tsha, lsha = T.sha256_file(T.TREE), T.sha256_file(T.LAB / "meta.json")
    if not (gt.get("pass") and gt.get("tree_sha256") == tsha):
        raise SystemExit("5.1's tree gate did not pass on this tree.json")
    if not (gl.get("pass") and gl.get("tree_sha256") == tsha and gl.get("labels_meta_sha256") == lsha):
        raise SystemExit("5.1's labels gate did not pass on these labels")
    return {"tree_sha256": tsha, "labels_meta_sha256": lsha}


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    from eo.geobench import s2 as G                 # the one definition of the 8 variants, the one A4's views used
    return G.dihedral(a, k)


def undihedral(a: np.ndarray, k: int) -> np.ndarray:
    """The inverse of dihedral(., k) on the last two axes (mm5b_root's)."""
    if k >= 4:
        a = a[..., ::-1]
    return np.ascontiguousarray(np.rot90(a, -(k % 4), axes=(-2, -1)))


def view_maps(labels: np.ndarray, pos: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """(n, 120, 120): labels[pos[j]] turned by dihedral(., ks[j]). The one place the maps take their views."""
    out = np.empty((len(pos), T.NATIVE, T.NATIVE), dtype=labels.dtype)
    for j, (p, k) in enumerate(zip(np.asarray(pos), np.asarray(ks))):
        out[j] = dihedral(labels[int(p)], int(k))
    return out


# ------------------------------------------------------------------------------------------------------ palettes
def level_classes(tree: dict, level: str) -> list:
    """[{index, name, parent1_index, train_pixels}] of a level in index order; train pixels from 5.1's leaves."""
    leaves = tree["leaves"]
    if level == "L3":
        return [{"index": lf["index"], "name": lf["name"], "parent1_index": lf["parent1_index"],
                 "train_pixels": int(lf["train_pixels"])} for lf in leaves]
    if level == "L2":
        return [{"index": c["index"], "name": c["name"], "parent1_index": c["parent1_index"],
                 "train_pixels": int(sum(lf["train_pixels"] for lf in leaves if lf["parent2_index"] == c["index"]))}
                for c in tree["L2"]]
    if level == "L1":
        return [{"index": c["index"], "name": c["name"], "parent1_index": c["index"],
                 "train_pixels": int(sum(lf["train_pixels"] for lf in leaves if lf["parent1_index"] == c["index"]))}
                for c in tree["L1"]]
    raise ValueError(level)


def assign(tree: dict, level: str) -> tuple:
    """The level's class -> palette colour table (5.2's rule; module docstring)."""
    from eo.maps import palette as PAL
    cl = level_classes(tree, level)
    if [c["index"] for c in cl] != list(range(1, len(cl) + 1)):
        raise ValueError(f"{level}: classes are not 1..n")
    out = [None] * (len(cl) + 1)
    out[0] = PAL.VOID_COLOUR
    for p1, colour in L1_LULC.items():
        best = min((c for c in cl if c["parent1_index"] == p1), key=lambda c: (-c["train_pixels"], c["index"]))
        out[best["index"]] = colour
    free = [c for c in list(range(10, PAL.N_COLOURS)) + list(range(1, 10)) if c not in out]
    for i in range(1, len(out)):
        if out[i] is None:
            out[i] = free.pop(0)
    return tuple(int(c) for c in out)


def shifted_assignment(asg) -> tuple:
    """M4's control (MM-5B's R3): classes 1..n moved one colour on; class 0 keeps the void."""
    a = list(asg)
    return tuple([a[0]] + a[2:] + [a[1]])


# --------------------------------------------------------------------------------------------------------- index
def build_views():
    import pandas as pd
    tab = pd.read_parquet(T.LAB / "index.parquet")
    parts, base = [], 0
    for s in SPLITS:
        sub = tab[tab["split"] == s].reset_index(drop=True)
        rows = np.load(T.LAB / s / "rows.npy")
        if not np.array_equal(sub["row"].to_numpy(), rows):
            raise SystemExit(f"{s}: labels/index.parquet and rows.npy disagree")
        ks, n = KS[s], len(sub)
        pos = np.repeat(np.arange(n), len(ks))
        k = np.tile(np.asarray(ks, dtype=np.int64), n)
        r = rows[pos].astype(np.int64)
        parts.append(pd.DataFrame({
            "view": base + np.arange(n * len(ks)), "split": s, "pos": pos, "row": r,
            "patch_id": sub["patch_id"].to_numpy()[pos], "tile": sub["tile"].to_numpy()[pos], "k": k,
            "in_root": "tta" if s == "train" else "ben", "in_row": 8 * r + k if s == "train" else r}))
        base += n * len(ks)
    return pd.concat(parts, ignore_index=True)


def check_views(views, idx) -> list:
    """M1's index rules. Empty = valid. `idx` is BEN v2's index (row -> split)."""
    out = []
    if len(views) != N_VIEWS:
        out.append(f"{len(views)} views, not {N_VIEWS}")
    if not np.array_equal(views["view"].to_numpy(), np.arange(len(views))):
        out.append("views are not numbered 0..n-1 in order")
    if views.duplicated(["row", "k"]).any():
        out.append("a (row, k) twice")
    split_of = idx.set_index("row")["split"].astype(str)
    if (split_of.loc[views["row"].to_numpy()].to_numpy() != views["split"].to_numpy()).any():
        out.append("a view's split is not its row's split in BEN v2's index")
    for s in SPLITS:
        v = views[views["split"] == s]
        ks = KS[s]
        if len(v) != N_PATCHES[s] * len(ks):
            out.append(f"{s}: {len(v)} views, not {N_PATCHES[s] * len(ks)}")
            continue
        rows = np.load(T.LAB / s / "rows.npy")
        if not np.array_equal(v["pos"].to_numpy(), np.repeat(np.arange(N_PATCHES[s]), len(ks))) \
                or not np.array_equal(v["row"].to_numpy(), rows[v["pos"].to_numpy()]):
            out.append(f"{s}: rows are not 5.1's, patch-major in index order")
        if not np.array_equal(v["k"].to_numpy(), np.tile(np.asarray(ks), N_PATCHES[s])):
            out.append(f"{s}: views are not k = {ks} in order")
        want = 8 * v["row"].to_numpy() + v["k"].to_numpy() if s == "train" else v["row"].to_numpy()
        if not np.array_equal(v["in_row"].to_numpy(), want) or (v["in_root"] != ("tta" if s == "train" else "ben")).any():
            out.append(f"{s}: input rows are not the rule's")
    return out


def load_views(allow_test: bool = False):
    import pandas as pd
    v = pd.read_parquet(VIEWS)
    meta = json.loads((TOK / "views.json").read_text())
    if meta["views_sha256"] != T.sha256_file(VIEWS) or meta["tree_sha256"] != T.sha256_file(T.TREE):
        raise SystemExit("views.parquet is not the one `index` wrote on this tree")
    return v if allow_test else v[v["split"] != "test"]


def cmd_index(a) -> None:
    import pandas as pd
    src = gates_51()
    views = build_views()
    idx = pd.read_parquet(T.INDEX)
    bad = check_views(views, idx)
    if bad:
        raise SystemExit(f"views: {bad}")
    TOK.mkdir(parents=True, exist_ok=True)
    if VIEWS.exists():
        raise SystemExit(f"{VIEWS} exists: the index is written once (move it aside to rebuild)")
    views.to_parquet(VIEWS, index=False)
    meta = {**src, "views_sha256": T.sha256_file(VIEWS), "n_views": int(len(views)),
            "by_split": {s: int((views["split"] == s).sum()) for s in SPLITS},
            "layout": "train patch-major (view 8 i + k for the split's i-th patch, k = 0..7), then val and test at k = 0",
            "inputs": {"train": str(TTA_ROOT) + " row 8 row + k", "val": str(BEN_ROOT) + " row", "test": str(BEN_ROOT) + " row"},
            "code_sha256": code_sha256(), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (TOK / "views.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_views", "by_split", "views_sha256")}))


# ---------------------------------------------------------------------------------------------- gate, CPU: M1-M3
def root_arrays(root: Path, mod: str):
    d = root / f"{mod}_tok224"
    return np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy")


def gate_m1(views_all, idx) -> dict:
    import pandas as pd  # noqa: F401
    rec = {"problems": check_views(views_all, idx)}
    # controls: one train view dropped; a test row moved into val
    drop = views_all.drop(index=5).reset_index(drop=True)
    moved = views_all.copy()
    j = int(np.flatnonzero(moved["split"].to_numpy() == "test")[0])
    moved.loc[j, "split"] = "val"
    rec["control_dropped"] = check_views(drop, idx)
    rec["control_test_in_val"] = check_views(moved, idx)
    # the inputs: present in their roots, and view 0 of A4's roots equal to BEN v2's, row for row
    rec["inputs"] = {}
    for mod in MODS:
        tb, pb = root_arrays(BEN_ROOT, mod)
        tt, pt = root_arrays(TTA_ROOT, mod)
        r = {"ben_rows": int(len(tb)), "tta_rows": int(len(tt)), "ben_present_all": bool(pb.all()),
             "tta_present_all": bool(pt.all())}
        v_tr = views_all[views_all["in_root"] == "tta"]["in_row"].to_numpy()
        v_be = views_all[views_all["in_root"] == "ben"]["in_row"].to_numpy()
        r["views_present"] = bool(pt[v_tr].all() and pb[v_be].all())
        r["tta_view0_equals_ben"] = bool(len(tt) == 8 * len(tb)
                                         and np.array_equal(np.asarray(tt[0::8]), np.asarray(tb)))
        rec["inputs"][mod] = r
    rec["pass"] = (not rec["problems"] and bool(rec["control_dropped"]) and bool(rec["control_test_in_val"])
                   and all(r["views_present"] and r["tta_view0_equals_ben"] and r["ben_rows"] == 28_000
                           for r in rec["inputs"].values()))
    return rec


def gate_m2(tree) -> dict:
    from eo.maps import palette as PAL
    assert [PAL.LULC_NAMES[c] for c in L1_LULC.values()] == [L1_LULC_NAMES[p] for p in L1_LULC], "LULC's colours"
    rec = {"levels": {}}
    want_match = {"L1": {1: 5, 2: 4, 3: 2, 4: 3, 5: 1},
                  "L2": {1: 5, 5: 4, 9: 2, 12: 3, 15: 1},      # urban fabric, arable, forests, inland wetl., marine w.
                  "L3": {1: 5, 5: 4, 17: 2, 25: 3, 31: 1}}     # urban fabric, non-irr. arable, coniferous, peatbogs, sea
    ok = True
    for lv in LEVELS:
        asg = assign(tree, lv)
        n = len(level_classes(tree, lv)) + 1
        try:
            PAL.validate(PAL.UNIVERSAL, asg, 0, n)
            valid = True
        except PAL.PaletteError as e:
            valid = str(e)
        matched = {i: c for i, c in enumerate(asg) if 1 <= c <= 5}
        r = {"assignment": list(asg), "validates": valid is True, "matched": matched,
             "matched_is_rule": matched == want_match[lv],
             "min_rgb_distance": float(min(np.sqrt(((PAL.UNIVERSAL[a] - PAL.UNIVERSAL[b]) ** 2).sum())
                                           for i, a in enumerate(asg[1:]) for b in asg[1:][i + 1:]))}
        if lv == "L1":
            r["is_0_5_4_2_3_1"] = tuple(asg) == (0, 5, 4, 2, 3, 1)
            ok &= r["is_0_5_4_2_3_1"]
        if lv == "L3":
            r["overflow"] = {i: c for i, c in enumerate(asg) if 6 <= c <= 9}
            r["overflow_is_rule"] = r["overflow"] == {27: 6, 28: 7, 29: 8, 30: 9}
            ok &= r["overflow_is_rule"]
        ok &= r["validates"] and r["matched_is_rule"]
        rec["levels"][lv] = r
    # controls: two classes on one colour; a scored class on the void
    a3 = list(assign(tree, "L3"))
    two, void = a3.copy(), a3.copy()
    two[2] = two[1]
    void[1] = PAL.VOID_COLOUR
    ctl = {}
    for name, bad in (("two_on_one_colour", two), ("scored_on_void", void)):
        try:
            PAL.validate(PAL.UNIVERSAL, bad, 0, len(bad))
            ctl[name] = False
        except PAL.PaletteError:
            ctl[name] = True
    rec["controls_refused"] = ctl
    rec["pass"] = bool(ok and all(ctl.values()))
    return rec


def marker_expected(y: int, x: int, k: int, n: int = T.NATIVE) -> tuple:
    """Where dihedral(., k) puts pixel (y, x), from the convention written out (np.rot90 turns counter-clockwise k % 4
    times, then k >= 4 flips left-right), not from the function itself."""
    for _ in range(k % 4):
        y, x = n - 1 - x, y
    if k >= 4:
        x = n - 1 - x
    return y, x


def gate_m3(views_all) -> dict:
    from eo.geobench import s2 as G
    rec = {}
    # (a) our pipeline's views on a marker map
    m = np.ones((1, T.NATIVE, T.NATIVE), np.uint8)
    y0, x0 = 37, 91                                        # off-centre, off every symmetry axis
    m[0, y0, x0] = 2
    ok, inv, ctl_hits = True, True, 0
    for k in range(8):
        v = view_maps(m, np.zeros(1, np.int64), np.asarray([k]))[0]
        got = tuple(int(t) for t in np.argwhere(v == 2)[0])
        ok &= got == marker_expected(y0, x0, k)
        inv &= bool(np.array_equal(undihedral(v, k), m[0]))
        v1 = view_maps(m, np.zeros(1, np.int64), np.asarray([(k + 1) % 8]))[0]
        ctl_hits += tuple(int(t) for t in np.argwhere(v1 == 2)[0]) == marker_expected(y0, x0, k)
    rec["a_marker"] = {"positions_as_convention": bool(ok), "undihedral_inverts": bool(inv),
                       "control_k_plus_1_hits": int(ctl_hits), "fires": ctl_hits == 0}
    # (b) A4's convention, read from its S2 token grids
    tt, _ = root_arrays(TTA_ROOT, "S2L2A")
    tr = views_all[views_all["split"] == "train"]
    rows = np.unique(tr["row"].to_numpy())
    pick = np.sort(np.random.default_rng(0).choice(len(rows), 256, replace=False))

    def agreement(own: bool) -> np.ndarray:
        ag = np.zeros((8, 8))
        for i in pick:
            r, rn = int(rows[i]), int(rows[(i + 1) % len(rows)])
            g = np.asarray(tt[8 * r: 8 * r + 8]).reshape(8, GRID, GRID)
            g0 = g[0] if own else np.asarray(tt[8 * rn]).reshape(GRID, GRID)
            for j in range(8):
                gj = G.dihedral(g0, j)
                ag[:, j] += (g == gj[None]).mean((1, 2))
        return ag / len(pick)
    own, nxt = agreement(True), agreement(False)
    am, amn = own.argmax(1), nxt.argmax(1)
    rec["b_proxy"] = {"patches": int(len(pick)), "agreement": own.round(4).tolist(),
                           "argmax_j": am.tolist(), "every_k_recovered": bool((am == np.arange(8)).all()),
                           "margin_min": float(min(own[k, k] - np.delete(own[k], k).max() for k in range(8))),
                           "control_agreement": nxt.round(4).tolist(), "control_argmax_j": amn.tolist(),
                           "control_recovered": int((amn == np.arange(8)).sum()),
                           "fires": not bool((amn == np.arange(8)).all()),
                           "note": "deciding nothing since 16 Dec 16:14 (Enric): the S2 tokenizer's codes carry a "
                                   "positional component, so the unturned grid agrees with every view"}
    # (b) as decided (Enric, 16 Dec, read 16:14): A4's own re-encode gate, read from its check.json. Each of 64 rows x 8
    # views re-encoded from the packed pixels through s2.dihedral(x, k) equals the stored row 8 i + k bit for bit, for S2
    # and S1, and its controls (the next view's rows; view 1 in view 0's place) fail. The roots' files must predate it.
    ck = json.loads((TTA_ROOT / "check.json").read_text())
    at = time.mktime(time.strptime(ck["at"], "%Y-%m-%d %H:%M:%S"))
    a4 = {"at": ck["at"], "gpu": ck.get("gpu"), "all_pass": bool(ck.get("all_pass")), "rows": len(ck.get("rows", []))}
    for mod in MODS:
        r, d = ck[mod], TTA_ROOT / f"{mod}_tok224"
        a4[mod] = {"complete": bool(r["complete"]), "view0_equal_step2": bool(r["view0_equal_step2"]),
                   "control_view1_not_step2": not r["control_view1_equal_step2"],
                   "reencoded_equal_every_k": len(r["reencoded_equal"]) == 8 and all(r["reencoded_equal"]),
                   "control_next_view_never_equal": len(r["control_next_view_equal"]) == 8
                   and not any(r["control_next_view_equal"]),
                   "files_older_than_check": all(os.path.getmtime(d / f) <= at for f in ("tokens.npy", "present.npy"))}
    a4["pass"] = bool(a4["all_pass"] and a4["rows"] == 64 and all(all(a4[m].values()) for m in MODS))
    rec["b_a4_gate"] = a4
    rec["pass"] = bool(rec["a_marker"]["positions_as_convention"] and rec["a_marker"]["undihedral_inverts"]
                       and rec["a_marker"]["fires"] and a4["pass"])
    return rec


def cmd_gate_cpu(a) -> None:
    import pandas as pd
    src = gates_51()
    tree = T.load_tree()
    views_all = load_views(allow_test=True)
    idx = pd.read_parquet(T.INDEX)
    rec = {**src, "views_sha256": T.sha256_file(VIEWS)}
    rec["M1"] = gate_m1(views_all, idx)
    rec["M2"] = gate_m2(tree)
    rec["M3"] = gate_m3(views_all)
    rec["pass"] = bool(rec["M1"]["pass"] and rec["M2"]["pass"] and rec["M3"]["pass"])
    m1, m2, m3 = rec["M1"], rec["M2"], rec["M3"]
    md = [f"# Step 5, 5.2: the CPU gate (M1-M3) — {'PASS' if rec['pass'] else 'FAIL'}", "",
          f"tree `{src['tree_sha256'][:12]}…`, labels meta `{src['labels_meta_sha256'][:12]}…`, views "
          f"`{rec['views_sha256'][:12]}…`", "",
          f"- **M1 the index:** problems {m1['problems'] or 'none'}; controls refused: dropped view "
          f"{bool(m1['control_dropped'])}, test row in val {bool(m1['control_test_in_val'])}; inputs {m1['inputs']}",
          f"- **M2 the palettes:** " + "; ".join(
              f"{lv} validates {r['validates']}, matches the rule {r['matched_is_rule']} {r['matched']}, min RGB distance "
              f"{r['min_rgb_distance']:.3f}" for lv, r in m2["levels"].items())
          + f"; L1 = (0, 5, 4, 2, 3, 1) {m2['levels']['L1']['is_0_5_4_2_3_1']}; L3 overflow {m2['levels']['L3']['overflow']} "
            f"as the rule {m2['levels']['L3']['overflow_is_rule']}; controls refused {m2['controls_refused']}",
          f"- **M3 (a) our views:** marker as the convention {m3['a_marker']['positions_as_convention']}, undone "
          f"{m3['a_marker']['undihedral_inverts']}, k + 1 control hits {m3['a_marker']['control_k_plus_1_hits']} of 8",
          f"- **M3 (b) A4's convention, by A4's re-encode gate** (Enric, 16 Dec 16:14): pass {m3['b_a4_gate']['pass']} "
          f"(check.json {m3['b_a4_gate']['at']} on {m3['b_a4_gate']['gpu']}, {m3['b_a4_gate']['rows']} rows x 8 views; "
          + "; ".join(f"{m}: {m3['b_a4_gate'][m]}" for m in MODS) + ")",
          f"- *Beside, deciding nothing — the token proxy as first written:* argmax j per k {m3['b_proxy']['argmax_j']} "
          f"(every k recovered {m3['b_proxy']['every_k_recovered']}, least margin {m3['b_proxy']['margin_min']:.4f}); "
          f"control (next patch's view 0) argmax {m3['b_proxy']['control_argmax_j']}, {m3['b_proxy']['control_recovered']} "
          f"of 8 recovered", "",
          "Assignments: " + "; ".join(f"{lv} {r['assignment']}" for lv, r in m2["levels"].items()), "",
          "Agreement (rows k = A4's view, columns j = the view-0 grid turned by j):", ""]
    md += ["| k \\ j | " + " | ".join(str(j) for j in range(8)) + " |", "|---" * 9 + "|"]
    for k, row in enumerate(m3["b_proxy"]["agreement"]):
        md.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    write_report("gate_cpu", rec, md)
    if not rec["pass"]:
        raise SystemExit(1)


# --------------------------------------------------------------------------------------------------- maps (GPU)
def load_levels(level: str) -> dict:
    """Each split's (N, 120, 120) uint8 maps at `level`: the test split opened for the map tokens, which the read uses."""
    return {s: T.load(s, level, allow_test=True) for s in SPLITS}


def cmd_maps(a) -> None:
    import torch
    from eo.maps import frozen, palette as PAL
    from eo.maps.tokenizers import run_fixed
    gpu = expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    gates_51()
    cpu_gate = json.loads((REPORT / "gate_cpu.json").read_text())
    if not cpu_gate.get("pass") or cpu_gate.get("views_sha256") != T.sha256_file(VIEWS):
        raise SystemExit("the CPU gate (M1-M3) has not passed on these views")
    tree = T.load_tree()
    views = load_views(allow_test=True)
    tok = frozen.load(ARM, "cuda")
    ntok = tok.frozen["tokens"]
    assert MAP_CHUNK % tok.batch == 0, (MAP_CHUNK, tok.batch)
    assert PAL.palette_record()["sha256"] == tok.frozen["palette_sha256"], "palette differs from the frozen record"
    for lv in a.level.split(","):
        asg = assign(tree, lv)
        labels = load_levels(lv)
        out = TOK / f"MAP_{ARM}_{lv}"
        out.mkdir(parents=True, exist_ok=True)
        tpath, ppath, mpath = out / "tokens.npy", out / "present.npy", out / "metadata.json"
        if mpath.exists():
            prev = json.loads(mpath.read_text()).get("gpu")
            if prev and prev != gpu:
                raise SystemExit(f"{out} was written on {prev}; refusing to add rows from {gpu}")
        n = len(views)
        if tpath.exists():
            tokens = np.load(tpath, mmap_mode="r+")
            assert tokens.shape == (n, ntok) and tokens.dtype == np.uint16, tokens.shape
        else:
            tokens = np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(n, ntok))
        present = np.load(ppath) if ppath.exists() else np.zeros(n, bool)
        t0, left = time.time(), a.limit
        for role in ("test", "val", "train"):                 # each split one block, in view order
            blk = views[views["split"] == role]
            todo = blk[~present[blk["view"].to_numpy()]]
            off = len(blk) - len(todo)
            assert np.array_equal(todo["view"].to_numpy(), blk["view"].to_numpy()[off:]), f"{lv} {role}: not a suffix"
            assert len(todo) == 0 or off % tok.batch == 0, f"{lv} {role}: resumes {off} views in, not at a batch boundary"
            if left is not None:
                todo = todo.iloc[:left]
                left -= len(todo)
            print(f"reben MAP_{ARM}_{lv} {role}: {len(blk)} views, {len(todo)} to go, on {gpu}", flush=True)
            for c0 in range(0, len(todo), MAP_CHUNK):
                ch = todo.iloc[c0:c0 + MAP_CHUNK]
                maps = view_maps(labels[role], ch["pos"].to_numpy(), ch["k"].to_numpy())
                x = PAL.render(torch.as_tensor(maps, device="cuda"), asg, tok.input_size, PAL.UNIVERSAL)
                codes = run_fixed(tok.encode, x, tok.batch).reshape(len(ch), -1).cpu().numpy()
                assert codes.shape == (len(ch), ntok) and codes.min() >= 0 and codes.max() < tok.n_codes
                tokens[ch["view"].to_numpy()] = codes.astype(np.uint16)
                tokens.flush()
                present[ch["view"].to_numpy()] = True
                with open(str(ppath) + ".tmp", "wb") as fh:
                    np.save(fh, present)
                os.replace(str(ppath) + ".tmp", ppath)
                print(f"  {lv} {role} {c0 + len(ch)}/{len(todo)}  {(c0 + len(ch)) / (time.time() - t0):.1f} maps/s",
                      flush=True)
            if left == 0:
                break
        tk = np.asarray(tokens[present])
        meta = {"task": "reben", "level": lv, "arm": ARM, "views": str(VIEWS), "views_sha256": T.sha256_file(VIEWS),
                "tree_sha256": T.sha256_file(T.TREE), "n_views": n, "n_present": int(present.sum()),
                "present_by_split": {s: int(present[views["view"].to_numpy()[views["split"].to_numpy() == s]].sum())
                                     for s in SPLITS},
                "frozen": tok.frozen, "tokenizer_record": tok.record(), "palette": "eo.maps.palette.UNIVERSAL",
                "palette_sha256": PAL.palette_record()["sha256"], "assignment": [int(v) for v in asg],
                "classes": ["unlabelled"] + [c["name"] for c in level_classes(tree, lv)], "ignore": 0,
                "render": "dihedral(., k) at native 120, then nearest to the tokenizer's input size",
                "batch": tok.batch, "run_fixed": "cuDNN deterministic, TF32 off, tail padded with zeros",
                "flatten": "row-major", "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu,
                "fork_commit": commit(), "code_sha256": code_sha256(), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(str(mpath) + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1, default=str)
        os.replace(str(mpath) + ".tmp", mpath)
        print(json.dumps({k: meta[k] for k in ("level", "n_present", "present_by_split", "codes_used")}),
              f"{time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- gate, GPU: M4-M5
def encode_views(tok, asg, labels: np.ndarray, pos: np.ndarray, ks: np.ndarray) -> np.ndarray:
    import torch
    from eo.maps import palette as PAL
    from eo.maps.tokenizers import run_fixed
    x = PAL.render(torch.as_tensor(view_maps(labels, pos, ks), device="cuda"), asg, tok.input_size, PAL.UNIVERSAL)
    return run_fixed(tok.encode, x, tok.batch).reshape(len(pos), -1).cpu().numpy()


def decode_native(tok, codes: np.ndarray, asg) -> "torch.Tensor":
    """Stored maps (n, 196) -> (n, 120, 120) classes: decode at the fixed batch, the level's logit scores, to the native
    grid by the render's adjoint, the frozen rule (1.2's path, at reBEN's native 120)."""
    import torch
    from eo.maps import decode as D
    from eo.maps.tokenizers import run_fixed
    idx = torch.as_tensor(np.asarray(codes).astype(np.int64), device="cuda").view(-1, GRID, GRID)
    out = run_fixed(tok.decode, idx, tok.batch)
    return D.apply_rule(D.to_native(D.logit_scores(out, asg), T.NATIVE), 0, tok.frozen["rule"], tok.output)


def cmd_gate_gpu(a) -> None:
    import torch
    from eo.maps import frozen, scoring as S
    gpu = expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    src = gates_51()
    tree = T.load_tree()
    views = load_views(allow_test=True)
    tok = frozen.load(ARM, "cuda")
    rec = {**src, "views_sha256": T.sha256_file(VIEWS), "gpu": gpu, "M4": {}, "M5": {}}
    rng = np.random.default_rng(0)
    for lv in LEVELS:
        d = TOK / f"MAP_{ARM}_{lv}"
        meta = json.loads((d / "metadata.json").read_text())
        if meta["gpu"] != gpu:
            raise SystemExit(f"{lv}: M4 and M5 run on the artifact's card ({meta['gpu']})")
        asg = assign(tree, lv)
        if meta["assignment"] != list(asg) or meta["views_sha256"] != rec["views_sha256"]:
            raise SystemExit(f"{lv}: the stored tokens are not this rule's or these views'")
        tokens = np.load(d / "tokens.npy", mmap_mode="r")
        present = np.load(d / "present.npy")
        labels = load_levels(lv)
        # --- M4: every view present, codes in range; a fresh encode of 64 seeded views a split equals the stored rows
        m4 = {"all_present": bool(present.all()), "codes_in_range": bool(int(np.asarray(tokens).max()) < tok.n_codes)}
        for s in SPLITS:
            v = views[views["split"] == s]
            sel = np.sort(rng.choice(len(v), 64, replace=False))
            vv = v.iloc[sel]
            fresh = encode_views(tok, asg, labels[s], vv["pos"].to_numpy(), vv["k"].to_numpy())
            stored = np.asarray(tokens[vv["view"].to_numpy()])
            wrong = encode_views(tok, shifted_assignment(asg), labels[s], vv["pos"].to_numpy(), vv["k"].to_numpy())
            m4[s] = {"n": 64, "ks": sorted(set(vv["k"].tolist())), "equal": bool(np.array_equal(fresh, stored)),
                     "control_shifted_differs": float((wrong != stored).any(1).mean())}
        m4["pass"] = bool(m4["all_present"] and m4["codes_in_range"]
                          and all(m4[s]["equal"] and m4[s]["control_shifted_differs"] >= 0.9 for s in SPLITS))
        rec["M4"][lv] = m4
        # --- M5: the ceiling on val (k = 0), 1.2's floors; the next patch's labels as the control
        v = views[views["split"] == "val"]
        lab = labels["val"][v["pos"].to_numpy()]
        stored = np.asarray(tokens[v["view"].to_numpy()])
        n = len(level_classes(tree, lv)) + 1
        conf, ctl = S.Confusion(n, 0, "cuda"), S.Confusion(n, 0, "cuda")
        nxt = np.roll(lab, 1, axis=0)
        for s0 in range(0, len(lab), 64):                    # 64 maps: about 0.4 GB of palette logits
            pred = decode_native(tok, stored[s0:s0 + 64], asg)
            conf.update(torch.as_tensor(lab[s0:s0 + 64], device="cuda").long(), pred)
            ctl.update(torch.as_tensor(nxt[s0:s0 + 64], device="cuda").long(), pred)
        r, rc = conf.result(), ctl.result()
        pc = r["iou_per_class"][1:]
        names = [c["name"] for c in level_classes(tree, lv)]
        vals = [np.nan if x is None else x for x in pc]
        low = int(np.nanargmin(vals))
        rec["M5"][lv] = {"ceiling": r["mIoU"], "floor": FLOORS[lv], "passes": r["mIoU"] >= FLOORS[lv],
                         "per_class": dict(zip(names, pc)), "lowest": [names[low], pc[low]],
                         "pixel_acc": r.get("pixel_acc"), "control_next_patch": rc["mIoU"],
                         "control_fires": rc["mIoU"] < 0.5}
    rec["pass"] = bool(all(rec["M4"][lv]["pass"] for lv in LEVELS)
                       and all(rec["M5"][lv]["passes"] and rec["M5"][lv]["control_fires"] for lv in LEVELS))
    md = [f"# Step 5, 5.2: the GPU gate (M4-M5) — {'PASS' if rec['pass'] else 'FAIL'}", "", f"Card {gpu}.", "",
          "| level | fresh = stored (train / val / test) | shifted control differs | ceiling (val) | floor | lowest class | "
          "next-patch control |", "|---|---|---|---|---|---|---|"]
    for lv in LEVELS:
        m4, m5 = rec["M4"][lv], rec["M5"][lv]
        md.append(f"| {lv} | {m4['train']['equal']} / {m4['val']['equal']} / {m4['test']['equal']} | "
                  f"{min(m4[s]['control_shifted_differs'] for s in SPLITS):.3f} | {m5['ceiling']:.4f} | {m5['floor']} | "
                  f"{m5['lowest'][0]} {m5['lowest'][1]:.3f} | {m5['control_next_patch']:.3f} |")
    for lv in LEVELS:
        md.append(f"- {lv} per class: " + ", ".join(
            f"{k} {'-' if v is None else f'{100 * v:.1f}'}" for k, v in rec["M5"][lv]["per_class"].items()))
    write_report("gate_gpu", rec, md)
    if not rec["pass"]:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------- 5.3: the inputs
def cmd_inputs(a) -> None:
    """5.3 (the plan's "What it builds"): the root made self-contained for lts4, as MM-5B's. inputs.parquet (one row
    per view, row-aligned with views.parquet) and S2L2A_tok224 / S1GRD_tok224 in view order, copied from A4's dihedral
    roots (train: row 8 row + k) and BEN v2's roots (val, test: row); then tok/manifest.json: every artifact's SHA-256
    with 5.2's gates' records. Refused unless 5.2's GPU gate passed on these views. Written once."""
    import pandas as pd
    gate = json.loads((REPORT / "gate_gpu.json").read_text())
    vsha = T.sha256_file(VIEWS)
    if not (gate.get("pass") and gate.get("views_sha256") == vsha):
        raise SystemExit("5.2's GPU gate has not passed on these views")
    views = load_views(allow_test=True)
    if not np.array_equal(views["view"].to_numpy(), np.arange(N_VIEWS)):
        raise SystemExit("views.parquet is not numbered 0..n-1")
    tr = (views["split"] == "train").to_numpy()
    rows_rule = np.where(tr, 8 * views["row"].to_numpy() + views["k"].to_numpy(), views["row"].to_numpy())
    if not (np.array_equal(views["in_row"].to_numpy(), rows_rule)
            and set(views["in_root"][tr]) == {"tta"} and set(views["in_root"][~tr]) == {"ben"}):
        raise SystemExit("views.parquet's input rows do not follow the rule")
    outs = [TOK / "inputs.parquet", TOK / "manifest.json"] + [TOK / f"{m}_tok224" for m in MODS]
    if any(p.exists() for p in outs):
        raise SystemExit(f"{[str(p) for p in outs if p.exists()]} exist: the inputs are written once (move them aside)")
    roots = {"tta": TTA_ROOT, "ben": BEN_ROOT}
    for m in MODS:
        out = np.zeros((N_VIEWS, GRID * GRID), dtype=np.uint16)
        filled = np.zeros(N_VIEWS, dtype=bool)
        sources = {}
        for r, root in roots.items():
            arr, pres = root_arrays(root, m)
            if arr.dtype != np.uint16 or arr.shape[1] != GRID * GRID:
                raise SystemExit(f"{root}/{m}_tok224: {arr.dtype} {arr.shape}")
            sel = (views["in_root"] == r).to_numpy()
            rows = views["in_row"].to_numpy()[sel]
            if not pres[rows].all():
                raise SystemExit(f"{root}/{m}_tok224: {int((~pres[rows]).sum())} rows absent")
            out[sel] = np.asarray(arr)[rows]
            filled[sel] = True
            d = root / f"{m}_tok224"
            smeta = json.loads((d / "metadata.json").read_text())
            sources[r] = {"dir": str(d), "tokens_sha256": T.sha256_file(d / "tokens.npy"),
                          "present_sha256": T.sha256_file(d / "present.npy"),
                          "metadata_sha256": T.sha256_file(d / "metadata.json"), "n_rows": int(arr.shape[0]),
                          "tokenizer": smeta.get("tokenizer"), "gpu": smeta.get("gpu"), "views": int(sel.sum())}
        if not filled.all():
            raise SystemExit(f"{m}: {int((~filled).sum())} views have no source")
        d = TOK / f"{m}_tok224"
        d.mkdir()
        np.save(d / "tokens.npy", out)
        np.save(d / "present.npy", filled)
        meta = {"task": "reben", "modality": m, "n_rows": N_VIEWS, "n_present": int(filled.sum()),
                "tokens_per_sample": GRID * GRID, "crop": 224,
                "rows": "one per view, in views.parquet's order (inputs.parquet's row)",
                "rule": "train: A4's dihedral root at row 8 row + k; val and test: BEN v2's root at row",
                "sources": sources, "views_sha256": vsha, "fork_commit": commit(), "code_sha256": code_sha256(),
                "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    pd.DataFrame({"view": views["view"].to_numpy(np.int64),
                  "row": np.arange(N_VIEWS, dtype=np.int64)}).to_parquet(TOK / "inputs.parquet", index=False)
    rels = (["views.parquet", "views.json", "inputs.parquet"]
            + [f"MAP_{ARM}_{lv}/{n}" for lv in LEVELS for n in ("tokens.npy", "present.npy", "metadata.json")]
            + [f"{m}_tok224/{n}" for m in MODS for n in ("tokens.npy", "present.npy", "metadata.json")])
    man = {"files": {r: T.sha256_file(TOK / r) for r in rels},
           "gate_gpu": {"sha256": T.sha256_file(REPORT / "gate_gpu.json"), "pass": True, "written": gate.get("written"),
                        "gpu": gate.get("gpu")},
           "gate_cpu_sha256": T.sha256_file(REPORT / "gate_cpu.json"),
           "maps_code_sha256": sorted({json.loads((TOK / f"MAP_{ARM}_{lv}/metadata.json").read_text())["code_sha256"]
                                       for lv in LEVELS}),
           "fork_commit": commit(), "code_sha256": code_sha256(), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (TOK / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"inputs": N_VIEWS, "manifest_files": len(rels), "written": man["written"]}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    sub.add_parser("inputs")
    m = sub.add_parser("maps")
    m.add_argument("--level", required=True, help="L1, L2, L3, or a comma list")
    m.add_argument("--expect-gpu", required=True)
    m.add_argument("--limit", type=int, default=None, help="a smoke: at most this many views")
    g = sub.add_parser("gate")
    g.add_argument("--part", choices=("cpu", "gpu"), required=True)
    g.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    if a.cmd == "index":
        cmd_index(a)
    elif a.cmd == "inputs":
        cmd_inputs(a)
    elif a.cmd == "maps":
        cmd_maps(a)
    elif a.part == "cpu":
        cmd_gate_cpu(a)
    else:
        if not a.expect_gpu:
            raise SystemExit("gate --part gpu needs --expect-gpu")
        cmd_gate_gpu(a)


if __name__ == "__main__":
    main()
