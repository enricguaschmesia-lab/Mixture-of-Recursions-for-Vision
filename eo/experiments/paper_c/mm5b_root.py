#!/usr/bin/env python
"""Paper C, the consistency test's Step 4, build step 1: MM-5B's token root (`a2seg` env).
Step plan: docs/plans/paper_c_consistency.md, 4.12 (rules and controls written 2026-12-11, 15:34, before any number).

    python eo/experiments/paper_c/mm5b_root.py index                                   # the index; gates R1-R2 (CPU)
    python eo/experiments/paper_c/mm5b_root.py s2 --expect-gpu "TITAN V" [--limit N]   # S2L2A_tok224 (GPU)
    python eo/experiments/paper_c/mm5b_root.py maps --expect-gpu "TITAN V" [--levels L1,L2,L3] [--limit N]   # (GPU)
    python eo/experiments/paper_c/mm5b_root.py gate --expect-gpu "TITAN V"             # gates R3-R5 (GPU)

THE ROOT, /data/enric/data/mm5b/tok/, in the format eo/data/seg_dataset.py reads for CloudSen12 (one input row per
view; a config names it with seg.root /data/enric/data and task mm5b):
  views.parquet, inputs.parquet   one row per view (a 224-px crop of a scene and a dihedral k), row-aligned
  S2L2A_tok224/                   TerraMind's S2L2A tokens: tokens.npy (n_rows, 196) uint16, present.npy, metadata.json
  MAP_b4375_224_<L1|L2|L3>/       each level's map through the universal map tokenizer: (n_views, 196) uint16, ...
SPLITS BY ROLE, so that seg_dataset's guards hold unchanged (`part` keeps the release's names):
  train  the 86 training scenes (the release's 107 less 1.3's 16 selection scenes and the other 5 conflict scenes),
         k = 0..7: one example per crop an epoch, its view drawn among the 8
  val    the 15 selection scenes (1.3's 16 less its conflict scene), k = 0: every choice is made here
  test   the release's 29 val scenes, k = 0, refused unless allow_test: only Step 4's read opens it. Exactly 1.2's
         1,953 crops, in 1.2's order.
CROPS: non-overlapping 224 px from each scene's top-left, kept at >= 60% labelled on L3 (1.2's crops_of). A sample is a
crop.
THE S2 CONTRACT, per crop: the dihedral on the raw crop (image and labels alike); pixels with all ten bands 0 (no-data)
-> the contract mean in all 12 bands, i.e. 0 after standardization; every other pixel loses 1,000 DN once on the ten
bands (1.1: every kept scene is offset; values below 0 stay, as TerraMesh's correction keeps them); B01/B09 by
eo/geobench/s2.py's linear fill from the ten bands in DN; no resampling (the grid is about 10 m); v1 standardization.
Batch 32, the tail padded with the first row (tokenize_geobench.encode_fixed), TF32 off after terratorch's import, one
card for the whole artifact.
THE MAPS: each level's crop at its k, rendered with 1.2's assignment (mm5b_checks.palette_assign; unlabelled pixels are
the ignored class's white), encoded by arm b4375_224 (the universal map tokenizer's weights, which 1.2 loaded as
`universal`) with run_fixed at its batch (cuDNN deterministic, TF32 off), on one card. Each split is encoded as one block
in view order, in chunks that are multiples of the batch, so test's batches are 1.2's.
GATES (4.12; every check has a control that must fail): R1 the index and R2 the physical contract (CPU, `index`); R3 the
map tokens are 1.2's, R4 the dihedral maps and R5 the S2 contract (GPU, `gate`).
Reports: /data/enric/reports/paper_c/consistency/step4/root/<stage>.json and .md.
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
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mm5b_checks as MC  # noqa: E402

TOK = Path("/data/enric/data/mm5b/tok")
REPORT = Path("/data/enric/reports/paper_c/consistency/step4/root")
CROP, MIN_LAB, OFFSET_DN, FLOOR_MIN = 224, 0.6, 1000.0, -500.0
ARM, ARM_12 = "b4375_224", "universal"          # the same weights; 1.2 loaded the second
LEVELS = ("L1", "L2", "L3")
PARTS = ("train", "selection", "val")
ROLE = {"train": "train", "selection": "val", "val": "test"}
KS = {"train": tuple(range(8)), "selection": (0,), "val": (0,)}
S2_CHUNK, MAP_CHUNK = 512, 2048
EXPECT = {"test": 1953, "release_train": 6817}  # 1.4's counts at >= 0.6 (/data/enric/reports/paper_c/mm5b/crop_count.txt)
VIEW_COLS = ["view", "split", "part", "sample_idx", "sample_id", "scene", "y0", "x0", "size", "k", "labelled"]


# ------------------------------------------------------------------------------------------------------- helpers
def commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def write_report(name: str, rec: dict, md: list) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = MC.sha256(Path(__file__))
    (REPORT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    (REPORT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def expect_gpu(name: str) -> str:
    import torch
    gpu = torch.cuda.get_device_name(0)
    if name not in gpu:
        raise SystemExit(f"expected {name}, CUDA returned {gpu}")
    return gpu


def parts() -> dict:
    """The three parts, each in the release's list order (val's is 1.2's), from 1.1's and 1.3's reports."""
    spl = MC.split_lists()
    off = json.loads((MC.OUT / "offset.json").read_text())
    prot = json.loads((MC.OUT / "protocol.json").read_text())
    conflicts = set(off["summary"]["conflicts"])
    sel = set(prot["selection_scenes"])
    return {"train": [s for s in spl["train"] if s not in sel and s not in conflicts],
            "selection": [s for s in spl["train"] if s in sel and s not in conflicts],
            "val": [s for s in spl["val"] if s not in conflicts],
            "conflicts": sorted(conflicts), "selection_13": sorted(sel), "release": spl,
            "verdicts": {st: r["verdict"] for st, r in off["scenes"].items()},
            "sources": {f: MC.sha256(MC.OUT / f) for f in ("offset.json", "protocol.json", "ceiling.json")}}


def subtraction(verdict: str) -> float:
    """1.1's verdict -> the DN subtracted from the scene's ten bands. A conflict scene is never read."""
    if verdict == "conflict":
        raise ValueError("a conflict scene is excluded (1.1's rule; Enric, 11 Dec)")
    return OFFSET_DN if verdict.startswith("offset") else 0.0


def windows(l3: np.ndarray, thr: float = MIN_LAB) -> list:
    """(y0, x0, labelled share) of the non-overlapping crops from the top-left kept at >= thr (1.2's crops_of)."""
    H, W = l3.shape
    out = []
    for y in range(0, H - CROP + 1, CROP):
        for x in range(0, W - CROP + 1, CROP):
            f = float((l3[y:y + CROP, x:x + CROP] > 0).mean())
            if f >= thr:
                out.append((y, x, f))
    return out


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    from eo.geobench import s2 as G                 # one definition of the 8 variants, A2's
    return G.dihedral(a, k)


def undihedral(a: np.ndarray, k: int) -> np.ndarray:
    """The inverse of dihedral(., k) on the last two axes."""
    if k >= 4:
        a = a[..., ::-1]
    return np.ascontiguousarray(np.rot90(a, -(k % 4), axes=(-2, -1)))


def physical(raw, sub, device: str = "cpu", fill: str = "contract"):
    """raw (n, 10, H, W) DN in MC.BANDS order, sub (n,) DN to subtract -> (x12 (n, 12, H, W) float32 DN in contract
    order, nodata (n, H, W) bool). No-data = all ten bands 0: never offset, and set to the contract mean in all 12 bands
    after B01/B09 are filled (fill "contract"). fill "s2_fill_nodata" is R2's control: s2.fill_nodata on the 12
    assembled bands, which misses them (the linear fill's intercept is not 0)."""
    import torch
    from eo.geobench import s2 as G
    assert tuple(MC.BANDS) == tuple(G.PASTIS_BANDS)
    x = torch.as_tensor(np.asarray(raw).astype(np.float32), device=device)
    s = torch.as_tensor(np.asarray(sub, np.float32), device=device).view(-1, 1, 1, 1)
    nod = (x == 0).all(1)
    x = torch.where(nod[:, None], x, x - s)
    x12 = G.assemble_pastis(x, G.CHOSEN_IMPUTATION)
    if fill == "contract":
        m = torch.tensor(G._MEAN, device=device).view(1, -1, 1, 1).expand_as(x12)
        x12 = torch.where(nod[:, None].expand_as(x12), m, x12)
    elif fill == "s2_fill_nodata":
        x12, _ = G.fill_nodata(x12)
    else:
        raise ValueError(fill)
    return x12, nod


def encoder_input(raw, sub, device: str = "cuda", *, standardize_: bool = True, band_perm=None, scale: float = 1.0):
    """The tokenizer's input (n, 12, 224, 224); the overrides are A2 Step 2.4's broken controls only."""
    from eo.geobench import s2 as G
    x12, _ = physical(raw, sub, device)
    return G._finish(x12, standardize_, band_perm, scale)


def load_index():
    import pandas as pd
    views, inputs = pd.read_parquet(TOK / "views.parquet"), pd.read_parquet(TOK / "inputs.parquet")
    assert np.array_equal(views.view.values, np.arange(len(views))) and np.array_equal(inputs.view.values,
                                                                                       views.view.values)
    return views, inputs


class Scenes:
    """One scene's image or masks at a time (a scene is read once while its rows are consecutive)."""

    def __init__(self):
        self.key, self.val = None, None

    def img(self, st: str) -> np.ndarray:
        if self.key != ("img", st):
            self.key, self.val = ("img", st), MC.read_img(st)[0]
        return self.val

    def mask(self, st: str, lv: str) -> np.ndarray:
        if self.key != (lv, st):
            self.key, self.val = (lv, st), MC.read_mask(st, lv)[0]
        return self.val


def raw_crops(rows, cache: Scenes) -> tuple:
    """(n, 10, 224, 224) uint16 raw crops of `rows` (a DataFrame slice) at their k, and their subtraction (n,)."""
    verd = parts()["verdicts"] if not hasattr(raw_crops, "_v") else raw_crops._v
    raw_crops._v = verd
    xs, sub = [], []
    for r in rows.itertuples():
        a = cache.img(r.scene)
        xs.append(dihedral(a[:, r.y0:r.y0 + CROP, r.x0:r.x0 + CROP], int(r.k)))
        sub.append(subtraction(verd[r.scene]))
    return np.stack(xs), np.asarray(sub, np.float32)


def label_crops(rows, lv: str, cache: Scenes) -> np.ndarray:
    out = []
    for r in rows.itertuples():
        m = cache.mask(r.scene, lv)
        out.append(dihedral(m[r.y0:r.y0 + CROP, r.x0:r.x0 + CROP], int(r.k)))
    return np.stack(out).astype(np.uint8)


# ------------------------------------------------------------------------------------------- index: R1 and R2
def check_splits(views, P: dict) -> bool:
    by_scene = views.groupby("scene").part.agg(lambda s: set(s))
    one_part = bool((by_scene.map(len) == 1).all())
    got = {p: set(views.scene[views.part == p]) for p in PARTS}
    want = {"train": set(P["release"]["train"]) - set(P["selection_13"]) - set(P["conflicts"]),
            "selection": set(P["selection_13"]) - set(P["conflicts"]),
            "val": set(P["release"]["val"])}
    roles = all(set(views.split[views.part == p]) == {ROLE[p]} for p in PARTS)
    ks = all(set(views.k[views.part == p]) == set(KS[p]) for p in PARTS)
    no_conflict = not (set(views.scene) & set(P["conflicts"]))
    return bool(one_part and got == want and roles and ks and no_conflict)


def check_alignment(views, inputs) -> bool:
    cols = ["split", "sample_idx", "sample_id", "scene", "y0", "x0", "size", "k"]
    return bool(np.array_equal(inputs.row.values, inputs.view.values)
                and np.array_equal(inputs.view.values, views.view.values)
                and all(np.array_equal(inputs[c].values, views[c].values) for c in cols))


def offset_read(raw: np.ndarray, x10: np.ndarray, l3: np.ndarray) -> dict:
    """1.1's verdict on a scene's ten bands x10 (DN, float), with the data pixels and water taken from the raw image."""
    valid = (raw > 0).all(0)
    w = MC.water_mask(l3, valid)
    p1 = np.percentile(x10[:, valid], 1, axis=1)
    r = {"water_px": int(w.sum()), "floor": float(np.min(p1))}
    if w.sum() >= MC.MIN_WATER:
        r["water_B12"] = float(np.median(x10[9][w]))
    r["verdict"] = MC.verdict(r)
    return r


def offset_once(raw: np.ndarray, x12, sub: np.ndarray) -> bool:
    """The ten real bands of x12 equal raw - sub exactly wherever a pixel has data."""
    from eo.geobench import s2 as G
    idx = [G.ORDER.index(b) for b in G.PASTIS_BANDS]
    x10 = x12.cpu().numpy()[:, idx]
    data = ~(raw == 0).all(1)
    want = raw.astype(np.float32) - sub.reshape(-1, 1, 1, 1)
    return bool(np.array_equal(x10.transpose(1, 0, 2, 3)[:, data], want.transpose(1, 0, 2, 3)[:, data]))


def nodata_ok(raw: np.ndarray, x12) -> bool:
    """Exactly the pixels with all ten bands 0 hold the contract mean in all 12 bands."""
    from eo.geobench import s2 as G
    m = np.asarray(G._MEAN, np.float32).reshape(1, -1, 1, 1)
    at_mean = (x12.cpu().numpy() == m).all(1)
    return bool(np.array_equal(at_mean, (raw == 0).all(1)))


def dihedral_marker() -> dict:
    """R2's dihedral check on a synthetic scene: one marked pixel, off-centre, in the image and in every level."""
    rng = np.random.default_rng(0)
    img = (1500 + rng.integers(0, 50, (10, 2 * CROP, 2 * CROP))).astype(np.uint16)
    lab = np.ones((2 * CROP, 2 * CROP), np.uint8)
    y, x = CROP + 37, CROP + 151                       # inside the crop at (CROP, CROP), off every symmetry axis
    img[:, y, x] = 9000
    lab[y, x] = 2
    ok, ctl_any, inv = True, False, True
    for k in range(8):
        a = physical(dihedral(img[:, CROP:2 * CROP, CROP:2 * CROP], k)[None], np.zeros(1))[0][0, 1].numpy()
        b = dihedral(lab[CROP:2 * CROP, CROP:2 * CROP], k)
        b1 = dihedral(lab[CROP:2 * CROP, CROP:2 * CROP], (k + 1) % 8)
        pa = np.unravel_index(np.argmax(a), a.shape)            # channel 1 is B02, marked at 9,000 DN
        ok &= tuple(np.argwhere(b == 2)[0]) == tuple(pa)
        ctl_any |= tuple(np.argwhere(b1 == 2)[0]) == tuple(pa)
        inv &= bool(np.array_equal(undihedral(b, k), lab[CROP:2 * CROP, CROP:2 * CROP]))
    # the control fails only if the labels at k + 1 miss the image's mark at every k
    return {"check": bool(ok and inv), "undihedral_inverts": bool(inv), "control_k_plus_1_fails": not ctl_any}


def cmd_index(a):
    import pandas as pd
    t0 = time.time()
    P = parts()
    rows, sample, scene_rec = [], 0, {}
    counts = {"release_train": {}, "test": 0}
    r2 = {"offset_once": True, "ctrl_no_sub": True, "ctrl_twice": True, "nodata": True, "ctrl_fill_order": True,
          "nodata_crops_checked": 0, "nodata_pixels_checked": 0}
    reads = {}
    # The 107 release train scenes and the 29 val scenes, in list order; conflict scenes are counted, never kept.
    for split_name, names in (("train", P["release"]["train"]), ("val", P["release"]["val"])):
        for st in names:
            part = ("val" if split_name == "val" else "selection" if st in P["selection_13"] else "train")
            m = {lv: MC.read_mask(st, lv)[0] for lv in LEVELS}
            win = windows(m["L3"])
            ref = MC.crops_of(st, "L3")                                   # 1.2's own function
            same_as_12 = len(ref) == len(win) and all(np.array_equal(ref[i], m["L3"][y:y + CROP, x:x + CROP])
                                                      for i, (y, x, _) in enumerate(win))
            lab_same = bool(((m["L1"] > 0) == (m["L3"] > 0)).all() and ((m["L2"] > 0) == (m["L3"] > 0)).all())
            n59 = len(windows(m["L3"], 0.59))
            if split_name == "train":
                counts["release_train"][st] = (len(win), n59)
            else:
                counts["test"] += len(win)
            scene_rec[st] = {"part": part, "conflict": st in P["conflicts"], "crops": len(win), "crops_at_0.59": n59,
                             "same_as_crops_of": bool(same_as_12), "levels_labelled_alike": lab_same,
                             "verdict": P["verdicts"][st]}
            if st in P["conflicts"]:
                print(f"  {st}: conflict, {len(win)} crops counted, not kept", flush=True)
                continue
            for (y, x, f) in win:
                for k in KS[part]:
                    rows.append((ROLE[part], part, sample, f"{st}|{y}|{x}", st, y, x, CROP, k, f))
                sample += 1
            # R2 on this scene: the whole scene by 1.1's rule, then three crops (and every crop with no-data)
            img = MC.read_img(st)[0]
            sub = subtraction(P["verdicts"][st])
            data = ~(img == 0).all(0)
            raw10 = img.astype(np.float32)
            reads[st] = {"once": offset_read(img, np.where(data, raw10 - sub, raw10), m["L3"]),
                         "raw": offset_read(img, raw10, m["L3"]),
                         "twice": offset_read(img, np.where(data, raw10 - 2 * sub, raw10), m["L3"])}
            nd_share = [float((img[:, y:y + CROP, x:x + CROP] == 0).all(0).mean()) for (y, x, _) in win]
            pick = sorted({0, len(win) // 2, len(win) - 1} | {i for i, s in enumerate(nd_share) if s > 0})
            crops = np.stack([img[:, win[i][0]:win[i][0] + CROP, win[i][1]:win[i][1] + CROP] for i in pick])
            subs = np.full(len(crops), sub, np.float32)
            x12, nod = physical(crops, subs)
            r2["offset_once"] &= offset_once(crops, x12, subs)
            r2["ctrl_no_sub"] &= offset_once(crops, physical(crops, 0 * subs)[0], subs)
            r2["ctrl_twice"] &= offset_once(crops, physical(crops, 2 * subs)[0], subs)
            r2["nodata"] &= nodata_ok(crops, x12)
            r2["nodata_crops_checked"] += int(sum(s > 0 for s in nd_share))
            r2["nodata_pixels_checked"] += int(nod.sum())
            scene_rec[st].update(nodata_crops=int(sum(s > 0 for s in nd_share)), checked_crops=len(pick),
                                 floor_once=reads[st]["once"]["floor"], verdict_once=reads[st]["once"]["verdict"])
            print(f"  {st} {part}: {len(win)} crops, verdict after correction {reads[st]['once']['verdict']}, "
                  f"floor {reads[st]['once']['floor']:.0f} ({time.time() - t0:.0f} s)", flush=True)
    # The no-data control on a crop with a planted no-data block (real crops may hold none)
    st0 = P["train"][0]
    w0 = windows(MC.read_mask(st0, "L3")[0])[0]
    c = MC.read_img(st0)[0][:, w0[0]:w0[0] + CROP, w0[1]:w0[1] + CROP][None].copy()
    c[:, :, 10:20, 30:40] = 0
    s1 = np.full(1, OFFSET_DN, np.float32)
    r2["planted_nodata"] = nodata_ok(c, physical(c, s1)[0])
    r2["ctrl_fill_order"] = nodata_ok(c, physical(c, s1, fill="s2_fill_nodata")[0])

    views = pd.DataFrame(rows, columns=VIEW_COLS[1:])
    views.insert(0, "view", np.arange(len(views)))
    views = views.astype({"sample_idx": np.int64, "y0": np.int64, "x0": np.int64, "size": np.int64, "k": np.int64,
                          "labelled": np.float32})
    inputs = views[["view", "split", "part", "sample_idx", "sample_id", "scene", "y0", "x0", "size", "k"]].copy()
    inputs.insert(0, "row", inputs.view.values)

    # R1
    kept = {p: int(views[(views.part == p) & (views.k == 0)].shape[0]) for p in PARTS}
    rt_total = sum(v[0] for v in counts["release_train"].values())
    rt_59 = sum(v[1] for v in counts["release_train"].values())
    test_59 = sum(scene_rec[s]["crops_at_0.59"] for s in P["release"]["val"])
    bad = views.copy()
    first_sel = P["selection"][0]
    bad.loc[bad.scene == first_sel, ["split", "part"]] = ["train", "train"]
    shifted = inputs.copy()
    for col in ("y0", "x0", "k", "scene", "sample_id", "sample_idx", "split"):
        shifted[col] = np.roll(shifted[col].values, 1)
    r1 = {"splits": check_splits(views, P), "ctrl_selection_scene_as_train": check_splits(bad, P),
          "crops_same_as_crops_of": all(r["same_as_crops_of"] for r in scene_rec.values()),
          "levels_labelled_alike": all(r["levels_labelled_alike"] for r in scene_rec.values()),
          "labelled_ge_0.6": bool((views.labelled >= MIN_LAB).all()),
          "counts": {"test": counts["test"], "release_train": rt_total, "expected": EXPECT},
          "counts_equal_14": counts["test"] == EXPECT["test"] and rt_total == EXPECT["release_train"],
          "ctrl_counts_at_0.59_equal_14": test_59 == EXPECT["test"] and rt_59 == EXPECT["release_train"],
          "alignment": check_alignment(views, inputs), "ctrl_shifted_inputs": check_alignment(views, shifted)}
    r2["dihedral"] = dihedral_marker()
    kept_scenes = [s for s in reads]
    # R2's whole-scene check, revised 2026-12-11 15:50 after run 1 failed it (plan 4.12): the corrected scenes reproduce
    # 1.1's own -1,000 control exactly (its recorded verdict per scene, and a floor exactly 1,000 DN below 1.1's), with
    # every floor above FLOOR_MIN. Run 1 asked every scene to read clean, which 1.1's control had already shown 12
    # turbid-water scenes cannot (index_run1.json). Kept beside it, deciding nothing: the first wording's outcome.
    s11 = json.loads((MC.OUT / "offset.json").read_text())["scenes"]

    def as_11_control(rd: dict, s: str) -> bool:
        return rd["verdict"] == s11[s]["control"] and abs(rd["floor"] - (s11[s]["floor"] - OFFSET_DN)) < 1e-3

    r2["reads_as_11_control"] = all(as_11_control(reads[s]["once"], s) for s in kept_scenes)
    r2["floor_above_min"] = all(reads[s]["once"]["floor"] > FLOOR_MIN for s in kept_scenes)
    r2["ctrl_raw_as_11_control"] = all(as_11_control(reads[s]["raw"], s) for s in kept_scenes)
    r2["ctrl_twice_as_11_control"] = all(as_11_control(reads[s]["twice"], s) for s in kept_scenes)
    r2["ctrl_twice_floor_above_min"] = all(reads[s]["twice"]["floor"] > FLOOR_MIN for s in kept_scenes)
    r2["first_wording_every_scene_clean"] = all(reads[s]["once"]["verdict"].startswith("clean") for s in kept_scenes)
    r2["verdicts_after_correction"] = {v: sum(reads[s]["once"]["verdict"] == v for s in kept_scenes)
                                       for v in sorted({reads[s]["once"]["verdict"] for s in kept_scenes})}
    passes = {"R1": (r1["splits"] and r1["crops_same_as_crops_of"] and r1["levels_labelled_alike"]
                     and r1["labelled_ge_0.6"] and r1["counts_equal_14"] and r1["alignment"]),
              "R2": (r2["offset_once"] and r2["nodata"] and r2["planted_nodata"] and r2["dihedral"]["check"]
                     and r2["reads_as_11_control"] and r2["floor_above_min"])}
    controls_fail = {"R1": not (r1["ctrl_selection_scene_as_train"] or r1["ctrl_counts_at_0.59_equal_14"]
                                or r1["ctrl_shifted_inputs"]),
                     "R2": not (r2["ctrl_no_sub"] or r2["ctrl_twice"] or r2["ctrl_fill_order"]
                                or not r2["dihedral"]["control_k_plus_1_fails"] or r2["ctrl_raw_as_11_control"]
                                or r2["ctrl_twice_as_11_control"] or r2["ctrl_twice_floor_above_min"])}
    gate = all(passes.values()) and all(controls_fail.values())
    if gate:
        TOK.mkdir(parents=True, exist_ok=True)
        for name, df in (("views", views), ("inputs", inputs)):
            tmp = TOK / f"{name}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, TOK / f"{name}.parquet")
    rec = {"gate_pass": gate, "passes": passes, "controls_fail": controls_fail, "R1": r1, "R2": r2,
           "kept_crops_k0": kept, "views": {p: int((views.part == p).sum()) for p in PARTS},
           "n_views": len(views), "parts": {p: P[p] for p in PARTS}, "conflicts": P["conflicts"],
           "sources": P["sources"], "scenes": scene_rec, "reads": reads, "commit": commit(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": time.time() - t0,
           "root": str(TOK) if gate else None}
    md = ["# MM-5B's token root, the index (Step 4, build step 1; plan 4.12)", "",
          f"- parts (scenes): train {len(P['train'])}, selection {len(P['selection'])}, val {len(P['val'])}; "
          f"conflict scenes left out: {len(P['conflicts'])}",
          f"- crops at >= 0.6 (k = 0): {kept}; views {rec['views']} ({len(views):,} in all)",
          f"- **R1 {'PASS' if passes['R1'] else 'FAIL'}**: splits {r1['splits']}, crops = crops_of "
          f"{r1['crops_same_as_crops_of']}, levels labelled alike {r1['levels_labelled_alike']}, counts "
          f"{r1['counts']['test']} / {r1['counts']['release_train']} against 1.4's {EXPECT['test']} / "
          f"{EXPECT['release_train']}: {r1['counts_equal_14']}, alignment {r1['alignment']}",
          f"  - controls (each must be False): selection scene as train {r1['ctrl_selection_scene_as_train']}, "
          f"counts at 0.59 equal {r1['ctrl_counts_at_0.59_equal_14']}, shifted inputs {r1['ctrl_shifted_inputs']}",
          f"- **R2 {'PASS' if passes['R2'] else 'FAIL'}**: offset once {r2['offset_once']}, no-data {r2['nodata']} "
          f"({r2['nodata_crops_checked']} crops with no-data, {r2['nodata_pixels_checked']:,} px) and planted "
          f"{r2['planted_nodata']}, dihedral {r2['dihedral']}, every kept scene as 1.1's -1,000 control "
          f"{r2['reads_as_11_control']} (verdicts {r2['verdicts_after_correction']}), floors above {FLOOR_MIN:.0f} "
          f"{r2['floor_above_min']} (lowest {min(reads[s]['once']['floor'] for s in kept_scenes):.0f})",
          f"  - controls (each must be False): no subtraction {r2['ctrl_no_sub']}, twice {r2['ctrl_twice']}, "
          f"fill before the mean {r2['ctrl_fill_order']}, raw scenes as 1.1's control {r2['ctrl_raw_as_11_control']}, "
          f"twice-corrected as 1.1's control {r2['ctrl_twice_as_11_control']}, twice-corrected floors above "
          f"{FLOOR_MIN:.0f} {r2['ctrl_twice_floor_above_min']} (lowest "
          f"{min(reads[s]['twice']['floor'] for s in kept_scenes):.0f})",
          f"  - beside it, deciding nothing (run 1's wording, revised): every kept scene clean after correction "
          f"{r2['first_wording_every_scene_clean']}",
          f"- **gate: {'PASS' if gate else 'FAIL'}**" + (f"; written to {TOK}" if gate else "; nothing written")]
    write_report("index", rec, md)
    if not gate:
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------------- S2 (GPU)
def cmd_s2(a):
    import torch
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_geobench import BATCH, encode_fixed  # noqa: E402  (A2's batch-32 contract, tail = first row)
    from eo.terramesh_tok import contract as C, tokenizers as T
    assert BATCH == 32
    gpu = expect_gpu(a.expect_gpu)
    views, inputs = load_index()
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = TOK / C.tok_dir_name("S2L2A")
    out.mkdir(parents=True, exist_ok=True)
    tpath, ppath, mpath = out / "tokens.npy", out / "present.npy", out / "metadata.json"
    if mpath.exists():                                  # one card per artifact: codes can differ across cards
        prev = json.loads(mpath.read_text()).get("gpu")
        if prev and prev != gpu:
            raise SystemExit(f"{out} was written on {prev}; refusing to add rows from {gpu}")
    n = len(inputs)
    if tpath.exists():
        tokens = np.load(tpath, mmap_mode="r+")
        assert tokens.shape == (n, C.TOKENS_PER_SAMPLE) and tokens.dtype == np.uint16
    else:
        tokens = np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(n, C.TOKENS_PER_SAMPLE))
    present = np.load(ppath) if ppath.exists() else np.zeros(n, bool)
    todo = inputs[~present[inputs.row.values]]
    if a.limit:
        todo = todo.iloc[: a.limit]
    print(f"mm5b S2: {n} rows, {len(todo)} to go, on {gpu}", flush=True)
    cache, t0, done = Scenes(), time.time(), 0
    for _, g in todo.groupby("scene", sort=False):
        for c0 in range(0, len(g), S2_CHUNK):
            ch = g.iloc[c0:c0 + S2_CHUNK]
            raw, sub = raw_crops(ch, cache)
            assert torch.get_float32_matmul_precision() == "highest"
            t = encode_fixed(tok, encoder_input(raw, sub, "cuda"))
            assert t.shape == (len(ch), C.TOKENS_PER_SAMPLE) and t.min() >= 0 and t.max() < C.CODEBOOK["S2L2A"]
            tokens[ch.row.values] = t.astype(np.uint16)
            tokens.flush()
            present[ch.row.values] = True
            with open(str(ppath) + ".tmp", "wb") as fh:
                np.save(fh, present)
            os.replace(str(ppath) + ".tmp", ppath)
            done += len(ch)
            print(f"  {done}/{len(todo)}  {done / (time.time() - t0):.1f} rows/s", flush=True)
    tk = np.asarray(tokens[present])
    P = parts()
    meta = {"task": "mm5b", "inputs": str(TOK / "inputs.parquet"), "n_rows": n, "n_present": int(present.sum()),
            "tokenizer": C.TOKENIZER["S2L2A"], "crop": CROP, "tokens_per_sample": C.TOKENS_PER_SAMPLE,
            "contract": "mm5b_root.py's physical(): no-data (all ten bands 0) -> the contract mean; 1,000 DN "
                        "subtracted once elsewhere (1.1's verdicts); B01/B09 linear (s2.LINEAR); no resampling; "
                        "v1 standardization; the dihedral on the raw crop first",
            "offset_verdicts": str(MC.OUT / "offset.json"), "sources": P["sources"],
            "imputation": "linear", "linear_coef": __import__("eo.geobench.s2", fromlist=["LINEAR"]).LINEAR,
            "batch": 32, "tail_padding": "first row repeated", "tf32": False, "flatten_order": C.FLATTEN_ORDER,
            "token_min": int(tk.min()) if len(tk) else None, "token_max": int(tk.max()) if len(tk) else None,
            "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": commit(),
            "code_sha256": MC.sha256(Path(__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(str(mpath) + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(str(mpath) + ".tmp", mpath)
    print(json.dumps({k: meta[k] for k in ("n_present", "codes_used")}), f"{time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------------- maps (GPU)
def cmd_maps(a):
    import torch
    from eo.maps import frozen, palette as PAL
    from eo.maps.tokenizers import run_fixed
    gpu = expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    views, _ = load_index()
    tok = frozen.load(ARM, "cuda")
    T = tok.frozen["tokens"]
    assert MAP_CHUNK % tok.batch == 0, (MAP_CHUNK, tok.batch)
    assert PAL.palette_record()["sha256"] == tok.frozen["palette_sha256"], "palette differs from the frozen record"
    for lv in a.levels.split(","):
        asg = MC.palette_assign(lv)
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
            assert tokens.shape == (n, T) and tokens.dtype == np.uint16, tokens.shape
        else:
            tokens = np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(n, T))
        present = np.load(ppath) if ppath.exists() else np.zeros(n, bool)
        cache, t0, left = Scenes(), time.time(), a.limit
        for role in ("test", "val", "train"):                 # each split one block, in view order
            blk = views[views.split == role]
            todo = blk[~present[blk.view.values]]
            off = len(blk) - len(todo)
            assert np.array_equal(todo.view.values, blk.view.values[off:]), f"{lv} {role}: not a suffix"
            assert len(todo) == 0 or off % tok.batch == 0, f"{lv} {role}: resumes {off} views in, not at a batch boundary"
            if left is not None:
                todo = todo.iloc[:left]
                left -= len(todo)
            print(f"mm5b MAP_{ARM}_{lv} {role}: {len(blk)} views, {len(todo)} to go, on {gpu}", flush=True)
            for c0 in range(0, len(todo), MAP_CHUNK):
                ch = todo.iloc[c0:c0 + MAP_CHUNK]
                x = PAL.render(torch.as_tensor(label_crops(ch, lv, cache), device="cuda"), asg, tok.input_size,
                               PAL.UNIVERSAL)
                codes = run_fixed(tok.encode, x, tok.batch).reshape(len(ch), -1).cpu().numpy()
                assert codes.shape == (len(ch), T) and codes.min() >= 0 and codes.max() < tok.n_codes
                tokens[ch.view.values] = codes.astype(np.uint16)
                tokens.flush()
                present[ch.view.values] = True
                with open(str(ppath) + ".tmp", "wb") as fh:
                    np.save(fh, present)
                os.replace(str(ppath) + ".tmp", ppath)
                print(f"  {lv} {role} {c0 + len(ch)}/{len(todo)}  {(c0 + len(ch)) / (time.time() - t0):.1f} maps/s",
                      flush=True)
            if left == 0:
                break
        tk = np.asarray(tokens[present])
        meta = {"task": "mm5b", "level": lv, "arm": ARM, "views": str(TOK / "views.parquet"), "n_views": n,
                "n_present": int(present.sum()),
                "present_by_split": {s: int(present[views.view.values[views.split == s]].sum())
                                     for s in ("train", "val", "test")},
                "frozen": tok.frozen, "tokenizer_record": tok.record(), "palette": "eo.maps.palette.UNIVERSAL",
                "palette_sha256": PAL.palette_record()["sha256"], "assignment": [int(v) for v in asg],
                "classes": ["unlabelled"] + list(MC.NAMES[lv]), "ignore": 0,
                "render": "nearest to the tokenizer's input size", "batch": tok.batch,
                "run_fixed": "cuDNN deterministic, TF32 off, tail padded with zeros", "flatten": "row-major",
                "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": commit(),
                "code_sha256": MC.sha256(Path(__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(str(mpath) + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1, default=str)
        os.replace(str(mpath) + ".tmp", mpath)
        print(json.dumps({k: meta[k] for k in ("level", "n_present", "present_by_split", "codes_used")}),
              f"{time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------- gate (GPU): R3-R5
def decode_chunk(tok, codes: np.ndarray, asg, rule) -> "torch.Tensor":
    """At most 32 stored maps (n, 196) -> (n, 224, 224) classes, by 1.2's path: decode at the fixed batch, logit scores
    over the level's assignment, to the native grid, the rule (1.2 decoded 32 at a time)."""
    import torch
    from eo.maps import decode as D
    from eo.maps.tokenizers import run_fixed
    assert len(codes) <= 32
    g = int(round(codes.shape[1] ** 0.5))
    idx = torch.as_tensor(np.asarray(codes).astype(np.int64), device="cuda").view(-1, g, g)
    out = run_fixed(tok.decode, idx, tok.batch)
    return D.apply_rule(D.to_native(D.logit_scores(out, asg), CROP), 0, rule, tok.output)


def shifted_assignment(asg) -> tuple:
    """R3's control: the level's own assignment with classes 1..n moved one colour on (class 0 keeps the void)."""
    a = list(asg)
    return tuple([a[0]] + a[2:] + [a[1]])


def gate_r3(views) -> dict:
    import torch
    from eo.maps import frozen, palette as PAL, scoring as S
    from eo.maps.tokenizers import run_fixed
    ceil = json.loads((MC.OUT / "ceiling.json").read_text())
    val = parts()["val"]
    tok = frozen.load(ARM_12, "cuda")                   # 1.2's arm and loader
    test = views[views.split == "test"]
    out = {}
    for lv in LEVELS:
        asg = MC.palette_assign(lv)
        ncls = len(MC.NAMES[lv]) + 1
        lab = np.concatenate([MC.crops_of(st, lv) for st in val])     # 1.2's crops, in 1.2's order
        assert len(lab) == len(test), (len(lab), len(test))

        def encode(labels, assign):
            ref = []
            for s in range(0, len(labels), 32):                      # 1.2 rendered and encoded 32 at a time
                x = PAL.render(torch.as_tensor(labels[s:s + 32], device="cuda"), assign, tok.input_size,
                               PAL.UNIVERSAL)
                ref.append(run_fixed(tok.encode, x, tok.batch).reshape(len(x), -1).cpu().numpy())
            return np.concatenate(ref)

        def miou(codes):
            conf = S.Confusion(ncls, 0, "cuda")
            for s in range(0, len(lab), 32):
                conf.update(torch.as_tensor(lab[s:s + 32], device="cuda").long(),
                            decode_chunk(tok, codes[s:s + 32], asg, tok.frozen["rule"]))
            return conf.result()["mIoU"]
        card = json.loads((TOK / f"MAP_{ARM}_{lv}" / "metadata.json").read_text())["gpu"]
        assert card == torch.cuda.get_device_name(0), f"R3 compares on the artifact's card ({card})"
        ref = encode(lab, asg)
        wrong = encode(lab, shifted_assignment(asg))
        stored = np.asarray(np.load(TOK / f"MAP_{ARM}_{lv}" / "tokens.npy", mmap_mode="r")[test.view.values])
        m = miou(stored)
        m_next = miou(np.roll(stored, 1, axis=0))
        want = ceil["levels"][lv]["universal"]["ceiling"]
        out[lv] = {"tokens_equal_12": bool(np.array_equal(ref, stored)), "mIoU": m, "ceiling_12": want,
                   "ceiling_equal": abs(m - want) <= 1e-6, "ctrl_next_crop_mIoU": m_next,
                   "ctrl_next_crop_below_0.5": m_next < 0.5,
                   "ctrl_shifted_assignment_equal": bool(np.array_equal(wrong, stored)),
                   "token_share_equal": float((ref == stored).mean())}
        print(f"R3 {lv}: tokens equal 1.2's {out[lv]['tokens_equal_12']}, mIoU {m:.6f} (1.2 {want:.6f}), next crop "
              f"{m_next:.3f}, shifted assignment equal {out[lv]['ctrl_shifted_assignment_equal']}", flush=True)
    out["passes"] = all(out[lv]["tokens_equal_12"] and out[lv]["ceiling_equal"] for lv in LEVELS)
    out["controls_fail"] = all(out[lv]["ctrl_next_crop_below_0.5"] and not out[lv]["ctrl_shifted_assignment_equal"]
                               for lv in LEVELS)
    return out


def gate_r4(views) -> dict:
    import torch
    from eo.maps import frozen
    tok = frozen.load(ARM, "cuda")
    tr = views[views.split == "train"]
    crops = np.sort(np.random.default_rng(0).choice(tr.sample_idx.unique(), 64, replace=False))
    sel = tr[tr.sample_idx.isin(crops)].sort_values(["sample_idx", "k"])
    assert len(sel) == 64 * 8
    cache = Scenes()
    out = {}
    for lv in LEVELS:
        asg = MC.palette_assign(lv)
        codes = np.asarray(np.load(TOK / f"MAP_{ARM}_{lv}" / "tokens.npy", mmap_mode="r")[sel.view.values])
        pred = np.concatenate([decode_chunk(tok, codes[s:s + 32], asg, tok.frozen["rule"]).cpu().numpy()
                               for s in range(0, len(codes), 32)]).reshape(64, 8, CROP, CROP)
        lab0 = label_crops(sel[sel.k == 0], lv, cache)
        lab_ok = lab0 > 0
        acc, acc_raw = np.zeros(8), np.zeros(8)
        for k in range(8):
            und = np.stack([undihedral(pred[i, k], k) for i in range(64)])
            acc[k] = float(((und == lab0) & lab_ok).sum() / lab_ok.sum())
            acc_raw[k] = float(((pred[:, k] == lab0) & lab_ok).sum() / lab_ok.sum())
        out[lv] = {"acc_undone": acc.tolist(), "acc_not_undone": acc_raw.tolist(),
                   "max_gap_to_k0": float(np.max(np.abs(acc - acc[0]))),
                   "min_drop_not_undone": float(np.min(acc[0] - acc_raw[1:]))}
        print(f"R4 {lv}: pixel acc undone {np.round(acc, 4).tolist()}, not undone {np.round(acc_raw, 3).tolist()}",
              flush=True)
    out["passes"] = all(out[lv]["max_gap_to_k0"] <= 0.01 for lv in LEVELS)
    # The control, revised 2026-12-11 after the first gate (gate_run1.json) and on Enric's go ("Yes, revise"; plan 4.12):
    # not undoing the dihedral must fail the check itself, costing more than its tolerance (0.01) at every level and
    # k != 0. The first wording asked for a 0.2 margin, set without estimating what a flip costs on L1's four-class
    # maps (0.168-0.210 there). Kept beside it, deciding nothing: the first wording's outcome.
    out["controls_fail"] = all(out[lv]["min_drop_not_undone"] > 0.01 for lv in LEVELS)
    out["first_wording_margin_0.2"] = all(out[lv]["min_drop_not_undone"] > 0.2 for lv in LEVELS)
    return out


def gate_r5(inputs) -> dict:
    import torch
    for p in ("eo", "eo/scripts", "eo/experiments/bigearthnet", "eo/experiments/segmentation"):
        sys.path.insert(0, str(REPO / p))
    from tokenize_geobench import encode_fixed  # noqa: E402
    import step2_contract as SC  # noqa: E402
    from eo.geobench import s2 as G
    from eo.terramesh_tok import contract as C, tokenizers as T
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = TOK / C.tok_dir_name("S2L2A")
    tokens, present = np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy")
    meta = json.loads((d / "metadata.json").read_text())
    assert meta["gpu"] == torch.cuda.get_device_name(0), f"R5 re-encodes on the artifact's card ({meta['gpu']})"
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(inputs), 512, replace=False))
    order = rng.permutation(pick)                       # another order and other batch neighbours
    rows = inputs.iloc[order]
    raw, sub = raw_crops(rows.sort_values("scene", kind="stable"), Scenes())
    pos = rows.reset_index(drop=True).sort_values("scene", kind="stable").index.values
    inv = np.empty_like(pos)
    inv[pos] = np.arange(len(pos))
    raw, sub = raw[inv], sub[inv]                        # back to `order`
    stored = np.asarray(tokens[rows.row.values])
    again = encode_fixed(tok, encoder_input(raw, sub, "cuda"))
    left_in = encode_fixed(tok, encoder_input(raw, 0 * sub, "cuda"))
    out = {"bit_identical": bool(np.array_equal(again, stored)), "token_share_equal": float((again == stored).mean()),
           "ctrl_offset_left_in_share_differing": float((left_in != stored).mean())}
    print(f"R5 bit-identical {out['bit_identical']} ({out['token_share_equal']:.6f}); offset left in differs on "
          f"{out['ctrl_offset_left_in_share_differing']:.3f}", flush=True)
    tr = inputs[(inputs.split == "train") & (inputs.k == 0)].reset_index(drop=True)
    pk = np.sort(np.random.default_rng(0).choice(len(tr), SC.N_RT, replace=False))
    raw24, sub24 = raw_crops(tr.iloc[pk], Scenes())
    x12, _ = physical(raw24, sub24, "cuda")
    ref_phys = x12.cpu().numpy()
    excl = [G.ORDER.index(b) for b in G.MISSING]
    rt = {"production": SC.roundtrip(tok, G._finish(x12, True, None, 1.0), ref_phys, G.destandardize, excl),
          "ctrl_reversed_bands": SC.roundtrip(tok, G._finish(x12, True, SC.REV, 1.0), ref_phys,
                                              lambda z: G.destandardize(z)[:, SC.REV], excl),
          "ctrl_raw_dn": SC.roundtrip(tok, G._finish(x12, False, None, 1.0), ref_phys, lambda z: z, excl),
          "ctrl_x1e4": SC.roundtrip(tok, G._finish(x12, True, None, 1e4), ref_phys,
                                    lambda z: G.destandardize(z) / 1e4, excl)}
    toks = np.asarray(tokens[tr.row.values])
    use = SC.usage(toks, np.random.default_rng(0), "mm5b")
    ref = SC.references()
    prod = rt["production"]["rmse_z_ml7"]["median"]
    out.update(roundtrip=rt, usage=use, references=ref,
               scale_fails=bool(use["jsd_mm5b_vs_terramesh"] > ref["jsd_limit"] and prod > ref["rt_limit"]),
               controls_worsen={c: rt[c]["rmse_z_ml7"]["median"] > prod
                                for c in ("ctrl_reversed_bands", "ctrl_raw_dn", "ctrl_x1e4")},
               all_present=bool(present.all()), codes_in_range=bool(int(np.asarray(tokens).max()) < C.CODEBOOK["S2L2A"]),
               one_card=meta.get("gpu"), crops=tr.sample_id[pk].tolist())
    print(f"R5 scale: JSD {use['jsd_mm5b_vs_terramesh']:.4f} (limit {ref['jsd_limit']:.4f}), round trip ml7 {prod:.4f} "
          f"(limit {ref['rt_limit']:.4f}); controls worsen {out['controls_worsen']}", flush=True)
    out["passes"] = out["bit_identical"] and not out["scale_fails"] and out["all_present"] and out["codes_in_range"]
    out["controls_fail"] = out["ctrl_offset_left_in_share_differing"] > 0.5 and all(out["controls_worsen"].values())
    return out


def cmd_gate(a):
    t0 = time.time()
    gpu = expect_gpu(a.expect_gpu)
    views, inputs = load_index()
    rec = {"gpu": gpu, "commit": commit(), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["R3"] = gate_r3(views)
    rec["R4"] = gate_r4(views)
    rec["R5"] = gate_r5(inputs)
    rec["gate_pass"] = all(rec[g]["passes"] and rec[g]["controls_fail"] for g in ("R3", "R4", "R5"))
    rec["seconds"] = time.time() - t0
    r3, r4, r5 = rec["R3"], rec["R4"], rec["R5"]
    md = ["# MM-5B's token root, the GPU gates (Step 4, build step 1; plan 4.12)", "", f"GPU {gpu}.", ""]
    for lv in LEVELS:
        x = r3[lv]
        md.append(f"- R3 {lv}: tokens equal 1.2's {x['tokens_equal_12']}; mIoU {x['mIoU']:.6f} against 1.2's "
                  f"{x['ceiling_12']:.6f} ({x['ceiling_equal']}); controls: next crop {x['ctrl_next_crop_mIoU']:.3f}, "
                  f"shifted assignment equal {x['ctrl_shifted_assignment_equal']}")
    for lv in LEVELS:
        x = r4[lv]
        md.append(f"- R4 {lv}: largest gap to k = 0 undone {x['max_gap_to_k0']:.4f} (≤ 0.01); smallest drop not undone "
                  f"{x['min_drop_not_undone']:.3f} (control: fails the check, > 0.01; revised from > 0.2)")
    md.append(f"  - beside it, deciding nothing (R4's control as first worded): every level's smallest drop above 0.2 "
              f"{r4['first_wording_margin_0.2']}")
    md += [f"- R5: bit-identical at batch 32 {r5['bit_identical']} (share equal {r5['token_share_equal']:.6f}); "
           f"offset left in differs on {r5['ctrl_offset_left_in_share_differing']:.3f} (control, > 0.5)",
           f"- R5 scale: JSD {r5['usage']['jsd_mm5b_vs_terramesh']:.4f} (2.4's limit {r5['references']['jsd_limit']:.4f}); "
           f"round trip ml7 {r5['roundtrip']['production']['rmse_z_ml7']['median']:.4f} (limit "
           f"{r5['references']['rt_limit']:.4f}); fails by 2.4's rule {r5['scale_fails']}; controls worsen "
           f"{r5['controls_worsen']}; all present {r5['all_present']}, codes in range {r5['codes_in_range']}, card "
           f"{r5['one_card']}",
           f"- **R3 {r3['passes']}/{r3['controls_fail']}, R4 {r4['passes']}/{r4['controls_fail']}, R5 {r5['passes']}/"
           f"{r5['controls_fail']} (passes / controls fail); gate: {'PASS' if rec['gate_pass'] else 'FAIL'}**"]
    write_report("gate", rec, md)
    if not rec["gate_pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("index")
    for c in ("s2", "maps", "gate"):
        p = sp.add_parser(c)
        p.add_argument("--expect-gpu", required=True)
        if c != "gate":
            p.add_argument("--limit", type=int, default=None)
        if c == "maps":
            p.add_argument("--levels", default=",".join(LEVELS))
    a = ap.parse_args()
    {"index": cmd_index, "s2": cmd_s2, "maps": cmd_maps, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
