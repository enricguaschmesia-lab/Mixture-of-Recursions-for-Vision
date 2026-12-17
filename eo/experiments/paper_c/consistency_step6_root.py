#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.2: MM-5B's token root at HieraRS's crop rule (a crop is
kept at >= 5% labelled), with each view's void-cell mask (`a2seg` env).
Plan: docs/plans/paper_c_mm5b_accuracy.md, "6.2's rules and controls" (16 Dec, 16:08, before any number of 6.2), and
Enric's decisions of 16:06 (the 21 held-out train scenes stay out; S' takes the token-level void rule).

    python eo/experiments/paper_c/consistency_step6_root.py index [--dry]                       # R1', R2 (CPU)
    python eo/experiments/paper_c/consistency_step6_root.py s2 --expect-gpu "TITAN V" [--limit N]
    python eo/experiments/paper_c/consistency_step6_root.py maps --expect-gpu "TITAN V" [--levels L1,L2,L3] [--limit N]
    python eo/experiments/paper_c/consistency_step6_root.py void [--dry]                        # VOID_224 (CPU)
    python eo/experiments/paper_c/consistency_step6_root.py gate --expect-gpu "TITAN V"          # R3', R4, R5, V

THE CONTRACT is mm5b_root.py's (the 60% root's, plan 4.12), reused unchanged: the S2 path (offset once, no-data fill,
B01/B09, v1 standardization, batch 32, TF32 off), the dihedral on the raw crop, the map render with 1.2's assignment and
the universal map tokenizer at its batch, one card for the whole root. Only these change:
  * the crop rule: non-overlapping 224 px from each scene's top-left, kept at >= 5% labelled on L3 (HieraRS's executed
    rule, the fact-check of 16 Dec 14:07);
  * the root, /data/enric/data/mm5b_r5/mm5b/tok, and the reports, /data/enric/reports/paper_c/consistency/step6/root;
  * views.parquet gains `in_60`: the crop is one of the 60% root's (same scene, y0, x0);
  * VOID_224/void.npy, (n_views, 196) bool: True where the view's 16 x 16 cell, after its dihedral, holds no labelled
    pixel (every level is labelled on the same pixels, R1), for eo/data/mm5b_dataset.py's void rule.
The roles are the 60% root's: train the 86 scenes (k = 0..7), val the 15 selection scenes (k = 0), test the 29 released
val scenes (k = 0); the 6 conflict scenes stay out (Enric, 16:06). mm5b_root's S2 and map stages run here unchanged
with its TOK and REPORT bound to this root; the index and the gate are this script's.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mm5b_checks as MC  # noqa: E402
import mm5b_root as MR  # noqa: E402

OLD = Path("/data/enric/data/mm5b/tok")                         # the 60% root: read only, never written
TOK = Path("/data/enric/data/mm5b_r5/mm5b/tok")
REPORT = Path("/data/enric/reports/paper_c/consistency/step6/root")
COUNT = Path("/data/enric/reports/paper_c/consistency/audit6/count_hierars_rule.json")
MIN_LAB, CTRL_LAB = 0.05, 0.04
CROP, G, CELL = MR.CROP, 14, 16
assert G * CELL == CROP
MR.TOK, MR.REPORT = TOK, REPORT                                # mm5b_root's S2 and map stages write here
assert OLD != TOK


def write_report(name: str, rec: dict, md: list) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = MC.sha256(Path(__file__))
    rec["mm5b_root_sha256"] = MC.sha256(Path(MR.__file__))
    (REPORT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    (REPORT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def fact_check_counts() -> dict:
    """The fact-check's own count at 224 px and 5% (its tiling, not this script's): train 'ours' = the 86 scenes."""
    c = json.loads(COUNT.read_text())
    return {"train_86": int(c["train"]["224_at_0.05"]["ours"]["tiles"]),
            "release_train_107": int(c["train"]["224_at_0.05"]["all"]["tiles"]),
            "test_29": int(c["val"]["224_at_0.05"]["all"]["tiles"])}


def void_cells(lab: np.ndarray) -> np.ndarray:
    """(n, 224, 224) label crops (0 = unlabelled) -> (n, 196) bool: the cell holds no labelled pixel; row-major, the map
    tokens' order (the root's "flatten": "row-major")."""
    lab = np.asarray(lab) > 0
    return ~lab.reshape(len(lab), G, CELL, G, CELL).any((2, 4)).reshape(len(lab), G * G)


# ------------------------------------------------------------------------------------------------ index (CPU)
def cmd_index(a):
    """mm5b_root.cmd_index's rows and R2, at >= 5%, with R1' (plan 6.2)."""
    import pandas as pd
    t0 = time.time()
    P = MR.parts()
    want = fact_check_counts()
    old_views = pd.read_parquet(OLD / "views.parquet")
    old_keys = set(zip(old_views.scene, old_views.y0, old_views.x0))
    rows, sample, scene_rec = [], 0, {}
    counts = {"release_train": 0, "train": 0, "test": 0, "ctrl_release_train": 0, "ctrl_test": 0}
    r2 = {"offset_once": True, "ctrl_no_sub": True, "ctrl_twice": True, "nodata": True,
          "nodata_crops_checked": 0, "nodata_pixels_checked": 0}
    reads = {}
    for split_name, names in (("train", P["release"]["train"]), ("val", P["release"]["val"])):
        for st in names:
            part = ("val" if split_name == "val" else "selection" if st in P["selection_13"] else "train")
            m = {lv: MC.read_mask(st, lv)[0] for lv in MR.LEVELS}
            win = MR.windows(m["L3"], MIN_LAB)
            ref = MC.crops_of(st, "L3", CROP, MIN_LAB)                    # 1.2's own function, at 5%
            same = len(ref) == len(win) and all(np.array_equal(ref[i], m["L3"][y:y + CROP, x:x + CROP])
                                                for i, (y, x, _) in enumerate(win))
            lab_same = bool(((m["L1"] > 0) == (m["L3"] > 0)).all() and ((m["L2"] > 0) == (m["L3"] > 0)).all())
            n_ctrl = len(MR.windows(m["L3"], CTRL_LAB))
            if split_name == "train":
                counts["release_train"] += len(win)
                counts["ctrl_release_train"] += n_ctrl
                if part == "train" and st not in P["conflicts"]:
                    counts["train"] += len(win)
            else:
                counts["test"] += len(win)
                counts["ctrl_test"] += n_ctrl
            scene_rec[st] = {"part": part, "conflict": st in P["conflicts"], "crops": len(win),
                             f"crops_at_{CTRL_LAB}": n_ctrl, "same_as_crops_of": bool(same),
                             "levels_labelled_alike": lab_same, "verdict": P["verdicts"][st]}
            if st in P["conflicts"]:
                print(f"  {st}: conflict, {len(win)} crops counted, not kept (Enric, 16 Dec 16:06)", flush=True)
                continue
            for (y, x, f) in win:
                for k in MR.KS[part]:
                    rows.append((MR.ROLE[part], part, sample, f"{st}|{y}|{x}", st, y, x, CROP, k, f,
                                 (st, y, x) in old_keys))
                sample += 1
            img = MC.read_img(st)[0]
            sub = MR.subtraction(P["verdicts"][st])
            data = ~(img == 0).all(0)
            raw10 = img.astype(np.float32)
            reads[st] = {"once": MR.offset_read(img, np.where(data, raw10 - sub, raw10), m["L3"]),
                         "raw": MR.offset_read(img, raw10, m["L3"]),
                         "twice": MR.offset_read(img, np.where(data, raw10 - 2 * sub, raw10), m["L3"])}
            nd_share = [float((img[:, y:y + CROP, x:x + CROP] == 0).all(0).mean()) for (y, x, _) in win]
            pick = sorted({0, len(win) // 2, len(win) - 1} | {i for i, s in enumerate(nd_share) if s > 0})
            crops = np.stack([img[:, win[i][0]:win[i][0] + CROP, win[i][1]:win[i][1] + CROP] for i in pick])
            subs = np.full(len(crops), sub, np.float32)
            x12, nod = MR.physical(crops, subs)
            r2["offset_once"] &= MR.offset_once(crops, x12, subs)
            r2["ctrl_no_sub"] &= MR.offset_once(crops, MR.physical(crops, 0 * subs)[0], subs)
            r2["ctrl_twice"] &= MR.offset_once(crops, MR.physical(crops, 2 * subs)[0], subs)
            r2["nodata"] &= MR.nodata_ok(crops, x12)
            r2["nodata_crops_checked"] += int(sum(s > 0 for s in nd_share))
            r2["nodata_pixels_checked"] += int(nod.sum())
            scene_rec[st].update(nodata_crops=int(sum(s > 0 for s in nd_share)), checked_crops=len(pick),
                                 floor_once=reads[st]["once"]["floor"], verdict_once=reads[st]["once"]["verdict"])
            print(f"  {st} {part}: {len(win)} crops, verdict after correction {reads[st]['once']['verdict']} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    st0 = P["train"][0]
    w0 = MR.windows(MC.read_mask(st0, "L3")[0], MIN_LAB)[0]
    c = MC.read_img(st0)[0][:, w0[0]:w0[0] + CROP, w0[1]:w0[1] + CROP][None].copy()
    c[:, :, 10:20, 30:40] = 0
    s1 = np.full(1, MR.OFFSET_DN, np.float32)
    r2["planted_nodata"] = MR.nodata_ok(c, MR.physical(c, s1)[0])
    r2["ctrl_fill_order"] = MR.nodata_ok(c, MR.physical(c, s1, fill="s2_fill_nodata")[0])

    cols = MR.VIEW_COLS[1:] + ["in_60"]
    views = pd.DataFrame(rows, columns=cols)
    views.insert(0, "view", np.arange(len(views)))
    views = views.astype({"sample_idx": np.int64, "y0": np.int64, "x0": np.int64, "size": np.int64, "k": np.int64,
                          "labelled": np.float32, "in_60": bool})
    inputs = views[["view", "split", "part", "sample_idx", "sample_id", "scene", "y0", "x0", "size", "k"]].copy()
    inputs.insert(0, "row", inputs.view.values)

    # R1': the counts against the fact-check's own tiling, the crops against crops_of, the splits, the alignment
    kept = {p: int(views[(views.part == p) & (views.k == 0)].shape[0]) for p in MR.PARTS}
    bad = views.copy()
    first_sel = P["selection"][0]
    bad.loc[bad.scene == first_sel, ["split", "part"]] = ["train", "train"]
    shifted = inputs.copy()
    for col in ("y0", "x0", "k", "scene", "sample_id", "sample_idx", "split"):
        shifted[col] = np.roll(shifted[col].values, 1)
    got = {"train_86": counts["train"], "release_train_107": counts["release_train"], "test_29": counts["test"]}
    ctrl = {"train_86": None, "release_train_107": counts["ctrl_release_train"], "test_29": counts["ctrl_test"]}
    old_k0 = old_views[old_views.k == 0]
    in60 = views[views.k == 0].groupby("split").in_60.sum().to_dict()
    old_by_split = old_k0.groupby("split").size().to_dict()
    test_new = views[(views.split == "test")]
    test_60_order = list(zip(test_new[test_new.in_60].scene, test_new[test_new.in_60].y0, test_new[test_new.in_60].x0))
    test_old = old_views[old_views.split == "test"]
    r1 = {"splits": MR.check_splits(views, P), "ctrl_selection_scene_as_train": MR.check_splits(bad, P),
          "crops_same_as_crops_of": all(r["same_as_crops_of"] for r in scene_rec.values()),
          "levels_labelled_alike": all(r["levels_labelled_alike"] for r in scene_rec.values()),
          f"labelled_ge_{MIN_LAB}": bool((views.labelled >= MIN_LAB).all()),
          "counts": got, "fact_check": want, "counts_equal_fact_check": got == want,
          f"ctrl_counts_at_{CTRL_LAB}": ctrl,
          f"ctrl_counts_at_{CTRL_LAB}_equal": (ctrl["release_train_107"] == want["release_train_107"]
                                              and ctrl["test_29"] == want["test_29"]),
          "alignment": MR.check_alignment(views, inputs), "ctrl_shifted_inputs": MR.check_alignment(views, shifted),
          "in_60_k0_by_split": {k: int(v) for k, v in in60.items()},
          "old_k0_by_split": {k: int(v) for k, v in old_by_split.items()},
          "every_60_crop_kept": all(int(in60.get(s, 0)) == int(old_by_split.get(s, 0)) for s in old_by_split),
          "test_60_in_12_order": test_60_order == list(zip(test_old.scene, test_old.y0, test_old.x0))}
    r2["dihedral"] = MR.dihedral_marker()
    kept_scenes = list(reads)
    s11 = json.loads((MC.OUT / "offset.json").read_text())["scenes"]

    def as_11_control(rd: dict, s: str) -> bool:
        return rd["verdict"] == s11[s]["control"] and abs(rd["floor"] - (s11[s]["floor"] - MR.OFFSET_DN)) < 1e-3

    r2["reads_as_11_control"] = all(as_11_control(reads[s]["once"], s) for s in kept_scenes)
    r2["floor_above_min"] = all(reads[s]["once"]["floor"] > MR.FLOOR_MIN for s in kept_scenes)
    r2["ctrl_raw_as_11_control"] = all(as_11_control(reads[s]["raw"], s) for s in kept_scenes)
    r2["ctrl_twice_as_11_control"] = all(as_11_control(reads[s]["twice"], s) for s in kept_scenes)
    r2["ctrl_twice_floor_above_min"] = all(reads[s]["twice"]["floor"] > MR.FLOOR_MIN for s in kept_scenes)
    passes = {"R1": (r1["splits"] and r1["crops_same_as_crops_of"] and r1["levels_labelled_alike"]
                     and r1[f"labelled_ge_{MIN_LAB}"] and r1["counts_equal_fact_check"] and r1["alignment"]
                     and r1["every_60_crop_kept"] and r1["test_60_in_12_order"]),
              "R2": (r2["offset_once"] and r2["nodata"] and r2["planted_nodata"] and r2["dihedral"]["check"]
                     and r2["reads_as_11_control"] and r2["floor_above_min"])}
    controls_fail = {"R1": not (r1["ctrl_selection_scene_as_train"] or r1[f"ctrl_counts_at_{CTRL_LAB}_equal"]
                                or r1["ctrl_shifted_inputs"]),
                     "R2": not (r2["ctrl_no_sub"] or r2["ctrl_twice"] or r2["ctrl_fill_order"]
                                or not r2["dihedral"]["control_k_plus_1_fails"] or r2["ctrl_raw_as_11_control"]
                                or r2["ctrl_twice_as_11_control"] or r2["ctrl_twice_floor_above_min"])}
    gate = all(passes.values()) and all(controls_fail.values())
    written = gate and not a.dry
    if written:
        TOK.mkdir(parents=True, exist_ok=True)
        for name, df in (("views", views), ("inputs", inputs)):
            tmp = TOK / f"{name}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, TOK / f"{name}.parquet")
    rec = {"gate_pass": gate, "dry": bool(a.dry), "written": written, "passes": passes, "controls_fail": controls_fail,
           "R1": r1, "R2": r2, "kept_crops_k0": kept, "views": {p: int((views.part == p).sum()) for p in MR.PARTS},
           "n_views": len(views), "conflicts": P["conflicts"], "sources": P["sources"], "scenes": scene_rec,
           "reads": reads, "commit": MR.commit(), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
           "seconds": time.time() - t0, "root": str(TOK) if written else None}
    md = ["# MM-5B's token root at 5% (Step 6, 6.2), the index", "",
          f"- crops at >= {MIN_LAB} (k = 0): {kept}; views {rec['views']} ({len(views):,} in all); conflict scenes "
          f"left out: {len(P['conflicts'])}",
          f"- **R1' {'PASS' if passes['R1'] else 'FAIL'}**: counts {got} against the fact-check's {want}: "
          f"{r1['counts_equal_fact_check']}; crops = crops_of at {MIN_LAB} {r1['crops_same_as_crops_of']}; splits "
          f"{r1['splits']}; alignment {r1['alignment']}; every 60% crop kept {r1['every_60_crop_kept']} "
          f"(in_60 at k = 0 {r1['in_60_k0_by_split']} against {r1['old_k0_by_split']}); test's 60% crops in 1.2's "
          f"order {r1['test_60_in_12_order']}",
          f"  - controls (each must be False): selection scene as train {r1['ctrl_selection_scene_as_train']}, counts "
          f"at {CTRL_LAB} equal {r1[f'ctrl_counts_at_{CTRL_LAB}_equal']} ({ctrl}), shifted inputs "
          f"{r1['ctrl_shifted_inputs']}",
          f"- **R2 {'PASS' if passes['R2'] else 'FAIL'}**: offset once {r2['offset_once']}, no-data {r2['nodata']} "
          f"({r2['nodata_crops_checked']} crops, {r2['nodata_pixels_checked']:,} px) and planted {r2['planted_nodata']}, "
          f"dihedral {r2['dihedral']['check']}, as 1.1's control {r2['reads_as_11_control']}, floors above "
          f"{MR.FLOOR_MIN:.0f} {r2['floor_above_min']}",
          f"  - controls (each must be False): no subtraction {r2['ctrl_no_sub']}, twice {r2['ctrl_twice']}, fill "
          f"order {r2['ctrl_fill_order']}, raw as 1.1's control {r2['ctrl_raw_as_11_control']}, twice as 1.1's "
          f"control {r2['ctrl_twice_as_11_control']}, twice floors above {r2['ctrl_twice_floor_above_min']}",
          f"- **gate: {'PASS' if gate else 'FAIL'}**" + (f"; written to {TOK}" if written else
                                                         "; dry run, nothing written" if gate else "; nothing written")]
    write_report("index_dry" if a.dry else "index", rec, md)
    if not gate:
        raise SystemExit(1)


# ------------------------------------------------------------------------------------------- the void mask (CPU)
def void_of_rows(rows, cache) -> np.ndarray:
    return void_cells(MR.label_crops(rows, "L3", cache))


def cmd_void(a):
    """VOID_224/void.npy from each view's L3 crop at its k (MR.label_crops applies the dihedral)."""
    views, _ = MR.load_index()
    t0 = time.time()
    out = np.zeros((len(views), G * G), bool)
    cache = MR.Scenes()
    for _, g in views.groupby("scene", sort=False):
        out[g.view.values] = void_of_rows(g, cache)
    rec = {"task": "mm5b", "n_views": int(len(views)), "cells": G * G, "cell_px": CELL, "true_means": "no labelled pixel",
           "from": "L3 (every level is labelled on the same pixels: the index's R1)", "flatten": "row-major",
           "share_void_by_split": {s: float(out[views.view.values[views.split == s]].mean()) for s in ("train", "val", "test")},
           "share_void_train_k0": float(out[views.view.values[(views.split == "train") & (views.k == 0)]].mean()),
           "code_sha256": MC.sha256(Path(__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "seconds": time.time() - t0}
    print(json.dumps({k: rec[k] for k in ("n_views", "share_void_by_split", "share_void_train_k0")}), flush=True)
    if a.dry:
        print("dry run: nothing written")
        return
    d = TOK / "VOID_224"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "void.npy.tmp.npy", out)
    os.replace(d / "void.npy.tmp.npy", d / "void.npy")
    (d / "metadata.json").write_text(json.dumps(rec, indent=1))


# ------------------------------------------------------------------------------------------- gate (GPU): R3', R4, R5, V
def gate_r3p(views) -> dict:
    """R3': the views the 60% root holds carry the same (scene, y0, x0, k) here, and their S2 and map tokens equal the
    60% root's bit for bit. Control: one view's k changed is caught."""
    import pandas as pd
    from eo.terramesh_tok import contract as C
    old = pd.read_parquet(OLD / "views.parquet")
    key = ["scene", "y0", "x0", "k"]
    m = old.merge(views[key + ["view"]], on=key, how="left", suffixes=("_old", "_new"))
    found = bool(m.view_new.notna().all())
    out = {"old_views": int(len(old)), "found": found}
    if not found:
        out.update(passes=False, controls_fail=False)
        return out
    vo, vn = m.view_old.to_numpy(np.int64), m.view_new.to_numpy(np.int64)
    eq = {}
    for name in [C.tok_dir_name("S2L2A")] + [f"MAP_{MR.ARM}_{lv}" for lv in MR.LEVELS]:
        a_ = np.load(OLD / name / "tokens.npy", mmap_mode="r")
        b_ = np.load(TOK / name / "tokens.npy", mmap_mode="r")
        eq[name] = bool(np.array_equal(np.asarray(a_[vo]), np.asarray(b_[vn])))
    # the control: view 0's k moved on by one within its crop (its sibling view), on L3's map
    ctrl_v = vn.copy()
    sib = views[(views.sample_idx == views.sample_idx[vn[0]]) & (views.k != views.k[vn[0]])].view.values
    ctrl_ok = True
    if len(sib):
        ctrl_v[0] = sib[0]
        a3 = np.load(OLD / f"MAP_{MR.ARM}_L3" / "tokens.npy", mmap_mode="r")
        b3 = np.load(TOK / f"MAP_{MR.ARM}_L3" / "tokens.npy", mmap_mode="r")
        ctrl_ok = bool(np.array_equal(np.asarray(a3[vo]), np.asarray(b3[ctrl_v])))
    out.update(equal=eq, passes=bool(all(eq.values())), ctrl_k_changed_equal=ctrl_ok, controls_fail=not ctrl_ok)
    return out


def gate_v(views) -> dict:
    """V: the stored mask equals one recomputed from the release's masks for every view; for k != 0 it equals the
    crop's k = 0 mask moved by the same dihedral on the 14 x 14 grid; train's k = 0 share equals the audit's.
    Controls: a mask built without the dihedral fails on the k != 0 views; one cell flipped fails."""
    v = np.load(TOK / "VOID_224" / "void.npy")
    cache = MR.Scenes()
    again = np.zeros_like(v)
    undone = np.zeros_like(v)                            # the control: every view's crop at k = 0, no dihedral
    for _, g in views.groupby("scene", sort=False):
        again[g.view.values] = void_of_rows(g, cache)
        g0 = g.copy()
        g0["k"] = 0
        undone[g.view.values] = void_of_rows(g0, cache)
    k0 = views[views.k == 0].set_index("sample_idx").view
    moved_ok = True
    for r in views[views.k != 0].itertuples():
        base = v[int(k0[r.sample_idx])].reshape(G, G)
        if not np.array_equal(MR.dihedral(base, int(r.k)).ravel(), v[r.view]):
            moved_ok = False
            break
    audit = json.loads((Path("/data/enric/reports/paper_c/consistency/audit6") / "cells.json").read_text())
    share_k0 = float(v[views.view.values[(views.split == "train") & (views.k == 0)]].mean())
    flip = v.copy()
    flip[0, 0] = ~flip[0, 0]
    kn = views.k.values != 0
    out = {"recomputed_equal": bool(np.array_equal(again, v)), "dihedral_consistent": moved_ok,
           "share_train_k0": share_k0, "audit_share": audit["sets"]["train_05"]["cells_void"],
           "share_equal_audit": abs(share_k0 - audit["sets"]["train_05"]["cells_void"]) < 1e-12,
           "ctrl_no_dihedral_equal_on_k_ne_0": bool(np.array_equal(undone[kn], v[kn])),
           "ctrl_flip_equal": bool(np.array_equal(again, flip))}
    out["passes"] = out["recomputed_equal"] and out["dihedral_consistent"] and out["share_equal_audit"]
    out["controls_fail"] = not out["ctrl_no_dihedral_equal_on_k_ne_0"] and not out["ctrl_flip_equal"]
    return out


def cmd_gate(a):
    t0 = time.time()
    gpu = MR.expect_gpu(a.expect_gpu)
    views, inputs = MR.load_index()
    rec = {"gpu": gpu, "commit": MR.commit(), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["R3p"] = gate_r3p(views)
    rec["R4"] = MR.gate_r4(views)
    rec["R5"] = MR.gate_r5(inputs)
    rec["V"] = gate_v(views)
    rec["gate_pass"] = all(rec[g]["passes"] and rec[g]["controls_fail"] for g in ("R3p", "R4", "R5", "V"))
    rec["seconds"] = time.time() - t0
    r3, r4, r5, v = rec["R3p"], rec["R4"], rec["R5"], rec["V"]
    md = ["# MM-5B's token root at 5% (Step 6, 6.2), the gate", "",
          f"- **R3' {r3['passes']}/{r3['controls_fail']}**: the 60% root's {r3['old_views']:,} views found here "
          f"{r3['found']}, tokens equal {r3.get('equal')}; control (one view's k changed) equal "
          f"{r3.get('ctrl_k_changed_equal')}",
          f"- **R4 {r4['passes']}/{r4['controls_fail']}**: the dihedral maps, max gap to k = 0 "
          + ", ".join(f"{lv} {r4[lv]['max_gap_to_k0']:.4f}" for lv in MR.LEVELS),
          f"- **R5 {r5['passes']}/{r5['controls_fail']}**: bit-identical {r5['bit_identical']}, round trip ml7 "
          f"{r5['roundtrip']['production']['rmse_z_ml7']['median']:.4f} (limit {r5['references']['rt_limit']:.4f})",
          f"- **V {v['passes']}/{v['controls_fail']}**: recomputed equal {v['recomputed_equal']}, dihedral-consistent "
          f"{v['dihedral_consistent']}, train k = 0 void share {v['share_train_k0']:.4f} (audit {v['audit_share']:.4f}); "
          f"controls (must be False): no dihedral equal {v['ctrl_no_dihedral_equal_on_k_ne_0']}, one cell flipped "
          f"equal {v['ctrl_flip_equal']}",
          f"- **gate: {'PASS' if rec['gate_pass'] else 'FAIL'}** ({rec['seconds']:.0f} s on {gpu})"]
    write_report("gate", rec, md)
    if not rec["gate_pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--dry", action="store_true")
    for name in ("s2", "maps"):
        p = sub.add_parser(name)
        p.add_argument("--expect-gpu", required=True)
        p.add_argument("--limit", type=int, default=None)
        if name == "maps":
            p.add_argument("--levels", default="L1,L2,L3")
    p = sub.add_parser("void")
    p.add_argument("--dry", action="store_true")
    p = sub.add_parser("gate")
    p.add_argument("--expect-gpu", required=True)
    a = ap.parse_args()
    if a.cmd in ("s2", "maps", "void", "gate") and not (TOK / "views.parquet").exists():
        raise SystemExit(f"{TOK} has no index: run `index` first (6.2 runs only on Enric's go)")
    {"index": cmd_index, "s2": MR.cmd_s2, "maps": MR.cmd_maps, "void": cmd_void, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
