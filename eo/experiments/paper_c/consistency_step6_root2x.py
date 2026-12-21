#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.7 E4's main run: MM-5B's token root at 2x zoom (`a2seg`).
Plan: docs/plans/paper_c_mm5b_accuracy.md, E4, "The main run's rules" (Enric's go of 20 Dec; written 17:46, before any
number of the main run).

    python eo/experiments/paper_c/consistency_step6_root2x.py index [--dry]                     # R1x (CPU)
    python eo/experiments/paper_c/consistency_step6_root2x.py s2 --expect-gpu "TITAN V" [--limit N]
    python eo/experiments/paper_c/consistency_step6_root2x.py maps --expect-gpu "TITAN V" --levels L1 [--limit N]
    python eo/experiments/paper_c/consistency_step6_root2x.py void [--dry]                      # VOID_224 (CPU)
    python eo/experiments/paper_c/consistency_step6_root2x.py gate --expect-gpu "TITAN V"        # R2x, R3x, R4x, V

Each crop of the 5% root (/data/enric/data/mm5b_r5/mm5b/tok, read only) splits into its four 112 px quadrants,
q = 2r + c at (y0 + 112 r, x0 + 112 c). A quadrant is a row of this root, upsampled 2x to the 224 px the tokenizers
take, so one S2 token and one map code cover an 8 x 8 native px cell (80 m):
  * S2: the raw 112 px quadrant, its dihedral, mm5b_root.physical (offset once, no-data fill, B01/B09), bilinear 2x
    (align_corners False), v1 standardization, encoded at batch 32 with TF32 off (the contract's path, one step added);
  * maps: the quadrant's L1-L3 crop, its dihedral, nearest 2x, rendered with 1.2's assignment and encoded by the
    universal map tokenizer at its batch (E4 P-b's path); VOID_224 from the 2x L3 crop at 16 px cells;
  * roles: train keeps a quadrant iff >= 5% of it is labelled on L3, with all 8 dihedral views; selection keeps ONE
    quadrant per crop (seed 0, among those >= 5% labelled) at k = 0, so the stop reads as many sequences as S''s;
    test keeps all four quadrants of all 3,389 crops at k = 0, parent-major then q (test row i: parent i // 4, q i % 4),
    so the stitch is exact.
The views carry mm5b_root's columns plus quad, parent_sample_idx, parent_view, parent_y0, parent_x0, scale (2) and
in_60 (the parent's); size is 112, the native extent. The 5% and 60% roots are read, never written.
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
import mm5b_root as MR  # noqa: E402   (never repointed: its TOK stays the 60% root's, which is never written)

SRC = Path("/data/enric/data/mm5b_r5/mm5b/tok")                  # the 5% root: read only
TOK = Path("/data/enric/data/mm5b_r5x2/mm5b/tok")
REPORT = Path("/data/enric/reports/paper_c/consistency/step6/root2x")
PB = Path("/data/enric/reports/paper_c/consistency/step6/explore/pb")
HALF, SCALE, CROP, G, CELL, MIN_LAB = 112, 2, 224, 14, 16, 0.05
LEVELS = MR.LEVELS
KS = {"train": tuple(range(8)), "selection": (0,), "val": (0,)}
S2_CHUNK, MAP_CHUNK = 512, 2048
COLS = MR.VIEW_COLS + ["quad", "parent_sample_idx", "parent_view", "parent_y0", "parent_x0", "scale", "in_60"]
assert TOK not in (SRC, MR.TOK) and HALF * SCALE == CROP and G * CELL == CROP


def write_report(name: str, rec: dict, md: list) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rec["code_sha256"] = MC.sha256(Path(__file__))
    rec["mm5b_root_sha256"] = MC.sha256(Path(MR.__file__))
    (REPORT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str))
    (REPORT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def load_index():
    import pandas as pd
    views, inputs = pd.read_parquet(TOK / "views.parquet"), pd.read_parquet(TOK / "inputs.parquet")
    assert np.array_equal(views.view.values, np.arange(len(views))) and np.array_equal(inputs.view.values, views.view.values)
    return views, inputs


def quad_origin(y0: int, x0: int, q: int) -> tuple:
    return int(y0) + HALF * (int(q) // 2), int(x0) + HALF * (int(q) % 2)


def raw_quads(rows, cache) -> tuple:
    """(n, 10, 112, 112) uint16 raw quadrants of `rows` at their k, and their subtraction (n,)."""
    verd = MR.parts()["verdicts"] if not hasattr(raw_quads, "_v") else raw_quads._v
    raw_quads._v = verd
    xs, sub = [], []
    for r in rows.itertuples():
        a = cache.img(r.scene)
        xs.append(MR.dihedral(a[:, r.y0:r.y0 + HALF, r.x0:r.x0 + HALF], int(r.k)))
        sub.append(MR.subtraction(verd[r.scene]))
    return np.stack(xs), np.asarray(sub, np.float32)


def label_quads(rows, lv: str, cache) -> np.ndarray:
    """(n, 112, 112) uint8 label quadrants at their k (0 = unlabelled)."""
    return np.stack([MR.dihedral(cache.mask(r.scene, lv)[r.y0:r.y0 + HALF, r.x0:r.x0 + HALF], int(r.k))
                     for r in rows.itertuples()]).astype(np.uint8)


def up_nearest(a: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(a, SCALE, -2), SCALE, -1)


def physical_2x(raw, sub, device: str = "cuda"):
    """The physical image (n, 12, 224, 224), bilinear 2x of mm5b_root.physical on the quadrant."""
    import torch.nn.functional as F
    x12, _ = MR.physical(raw, sub, device)
    return F.interpolate(x12, scale_factor=SCALE, mode="bilinear", align_corners=False)


def encoder_input_2x(raw, sub, device: str = "cuda"):
    from eo.geobench import s2 as G_
    return G_._finish(physical_2x(raw, sub, device), True, None, 1.0)


def void_cells(lab: np.ndarray) -> np.ndarray:
    """(n, 224, 224) labels -> (n, 196) bool, the cell holds no labelled pixel; row-major."""
    lab = np.asarray(lab) > 0
    return ~lab.reshape(len(lab), G, CELL, G, CELL).any((2, 4)).reshape(len(lab), G * G)


def mode2(m: np.ndarray, n: int) -> np.ndarray:
    """(N, 224, 224) classes 0..n -> (N, 112, 112): each 2 x 2 block's most common class, ties to the lower class."""
    N = len(m)
    b = m.reshape(N, HALF, 2, HALF, 2).transpose(0, 1, 3, 2, 4).reshape(N, HALF, HALF, 4)
    return np.stack([(b == k).sum(-1) for k in range(n + 1)], -1).argmax(-1).astype(np.uint8)


def stitch(q4: np.ndarray, shift: int = 0) -> np.ndarray:
    """(N * 4, 112, 112), parent-major then q -> (N, 224, 224); `shift` places quadrant q at (q + shift) % 4."""
    N = len(q4) // 4
    out = np.zeros((N, CROP, CROP), q4.dtype)
    for q in range(4):
        r, c = divmod((q + shift) % 4, 2)
        out[:, HALF * r:HALF * (r + 1), HALF * c:HALF * (c + 1)] = q4[q::4]
    return out


# ------------------------------------------------------------------------------------------------ index (CPU)
def cmd_index(a):
    import pandas as pd
    t0 = time.time()
    P = MR.parts()
    src = pd.read_parquet(SRC / "views.parquet")
    rng = np.random.default_rng(0)
    rows, sample, kept, lab_share = [], 0, {}, {}
    tiling_ok, tiling_ctrl = True, True
    cache = MR.Scenes()
    for part in MR.PARTS:                                 # train, selection, val (test)
        par = src[(src.part == part) & (src.k == 0)].sort_values("view")
        n_kept = 0
        for r in par.itertuples():
            m3 = cache.mask(r.scene, "L3")
            parent = m3[r.y0:r.y0 + CROP, r.x0:r.x0 + CROP]
            org = [quad_origin(r.y0, r.x0, q) for q in range(4)]
            shares = [float((m3[y:y + HALF, x:x + HALF] > 0).mean()) for (y, x) in org]
            # R1x: the four quadrants tile the parent exactly; control: one origin moved by 1 px does not
            rebuilt = np.zeros_like(parent)
            for (y, x) in org:
                rebuilt[y - r.y0:y - r.y0 + HALF, x - r.x0:x - r.x0 + HALF] = m3[y:y + HALF, x:x + HALF]
            tiling_ok &= bool(np.array_equal(rebuilt, parent))
            y_, x_ = org[3]
            bad = rebuilt.copy()
            bad[HALF:, HALF:] = m3[y_ - 1:y_ - 1 + HALF, x_:x_ + HALF]          # moved up 1 px (in the scene)
            tiling_ctrl &= bool(np.array_equal(bad, parent))
            if part == "train":
                qs = [q for q in range(4) if shares[q] >= MIN_LAB]
            elif part == "selection":
                ok = [q for q in range(4) if shares[q] >= MIN_LAB]
                qs = [int(rng.choice(ok))] if ok else []
            else:
                qs = [0, 1, 2, 3]
            for q in qs:
                y, x = org[q]
                for k in KS[part]:
                    rows.append((MR.ROLE[part], part, sample, f"{r.scene}|{y}|{x}", r.scene, y, x, HALF, k, shares[q],
                                 q, int(r.sample_idx), int(r.view), int(r.y0), int(r.x0), SCALE, bool(r.in_60)))
                lab_share.setdefault(part, []).append(shares[q])
                sample += 1
                n_kept += 1
        kept[part] = n_kept
        print(f"  {part}: {len(par)} parent crops -> {n_kept} quadrants ({time.time() - t0:.0f} s)", flush=True)
    views = pd.DataFrame(rows, columns=COLS[1:])
    views.insert(0, "view", np.arange(len(views)))
    views = views.astype({"sample_idx": np.int64, "y0": np.int64, "x0": np.int64, "size": np.int64, "k": np.int64,
                          "labelled": np.float32, "quad": np.int64, "parent_sample_idx": np.int64, "parent_view": np.int64,
                          "parent_y0": np.int64, "parent_x0": np.int64, "scale": np.int64, "in_60": bool})
    inputs = views[["view", "split", "part", "sample_idx", "sample_id", "scene", "y0", "x0", "size", "k"]].copy()
    inputs.insert(0, "row", inputs.view.values)
    test = views[views.split == "test"]
    src_test = src[src.split == "test"].sort_values("view")
    bad = views.copy()
    bad.loc[bad.scene == P["selection"][0], ["split", "part"]] = ["train", "train"]
    shifted = inputs.copy()
    for col in ("y0", "x0", "k", "scene", "sample_id", "sample_idx", "split"):
        shifted[col] = np.roll(shifted[col].values, 1)
    r1 = {"tiling": tiling_ok, "ctrl_tiling_moved_1px": tiling_ctrl,
          "splits": check_splits(views, P),
          "ctrl_selection_scene_as_train": check_splits(bad, P),
          "alignment": MR.check_alignment(views, inputs), "ctrl_shifted_inputs": MR.check_alignment(views, shifted),
          "quadrants": kept, "views": {p: int((views.part == p).sum()) for p in MR.PARTS},
          "labelled_ge_min_train_selection": bool((views[views.part != "val"].labelled >= MIN_LAB).all()),
          "test_parent_major": bool(np.array_equal(test.parent_view.values, np.repeat(src_test.view.values, 4))
                                    and np.array_equal(test.quad.values, np.tile(np.arange(4), len(src_test)))),
          "test_parents": int(len(src_test)), "selection_one_per_crop": bool(
              views[views.part == "selection"].parent_sample_idx.is_unique),
          "selection_parents": int((src.part == "selection").sum()),
          "labelled_share_mean": {p: float(np.mean(v)) for p, v in lab_share.items()}}
    passes = (r1["tiling"] and r1["splits"] and r1["alignment"] and r1["labelled_ge_min_train_selection"]
              and r1["test_parent_major"] and r1["selection_one_per_crop"] and kept["val"] == 4 * len(src_test))
    controls_fail = not (r1["ctrl_tiling_moved_1px"] or r1["ctrl_selection_scene_as_train"] or r1["ctrl_shifted_inputs"])
    gate = bool(passes and controls_fail)
    written = gate and not a.dry
    if written:
        TOK.mkdir(parents=True, exist_ok=True)
        for name, df in (("views", views), ("inputs", inputs)):
            tmp = TOK / f"{name}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            os.replace(tmp, TOK / f"{name}.parquet")
    rec = {"gate_pass": gate, "dry": bool(a.dry), "written": written, "passes": passes, "controls_fail": controls_fail,
           "R1x": r1, "n_views": len(views), "source": str(SRC), "sources": P["sources"], "commit": MR.commit(),
           "when": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": time.time() - t0, "root": str(TOK) if written else None}
    md = ["# MM-5B's token root at 2x (Step 6, 6.7 E4), the index", "",
          f"- quadrants by part: {kept}; views {r1['views']} ({len(views):,} in all); selection one per crop "
          f"{r1['selection_one_per_crop']} (of {r1['selection_parents']} parents); test parent-major {r1['test_parent_major']} "
          f"({r1['test_parents']} parents)",
          f"- **R1x {'PASS' if passes else 'FAIL'}**: tiling {r1['tiling']}, splits {r1['splits']}, alignment "
          f"{r1['alignment']}, labelled >= {MIN_LAB} (train, selection) {r1['labelled_ge_min_train_selection']}; "
          f"mean labelled share {r1['labelled_share_mean']}",
          f"  - controls (each must be False): one origin moved 1 px {r1['ctrl_tiling_moved_1px']}, selection scene as "
          f"train {r1['ctrl_selection_scene_as_train']}, shifted inputs {r1['ctrl_shifted_inputs']}",
          f"- **gate: {'PASS' if gate else 'FAIL'}**" + (f"; written to {TOK}" if written else
                                                         "; dry run, nothing written" if gate else "; nothing written")]
    write_report("index_dry" if a.dry else "index", rec, md)
    if not gate:
        raise SystemExit(1)


def check_splits(views, P: dict) -> bool:
    """mm5b_root.check_splits with this root's k sets (selection and test at k = 0, train at 0..7)."""
    by_scene = views.groupby("scene").part.agg(lambda s: set(s))
    one_part = bool((by_scene.map(len) == 1).all())
    got = {p: set(views.scene[views.part == p]) for p in MR.PARTS}
    want = {"train": set(P["release"]["train"]) - set(P["selection_13"]) - set(P["conflicts"]),
            "selection": set(P["selection_13"]) - set(P["conflicts"]), "val": set(P["release"]["val"])}
    roles = all(set(views.split[views.part == p]) == {MR.ROLE[p]} for p in MR.PARTS)
    ks = all(set(views.k[views.part == p]) == set(KS[p]) for p in MR.PARTS)
    return bool(one_part and got == want and roles and ks and not (set(views.scene) & set(P["conflicts"])))


# --------------------------------------------------------------------------------------------------- S2 (GPU)
def cmd_s2(a):
    import torch
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_geobench import BATCH, encode_fixed  # noqa: E402
    from eo.terramesh_tok import contract as C, tokenizers as T
    assert BATCH == 32
    gpu = MR.expect_gpu(a.expect_gpu)
    views, inputs = load_index()
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = TOK / C.tok_dir_name("S2L2A")
    out.mkdir(parents=True, exist_ok=True)
    tpath, ppath, mpath = out / "tokens.npy", out / "present.npy", out / "metadata.json"
    if mpath.exists():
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
    print(f"mm5b 2x S2: {n} rows, {len(todo)} to go, on {gpu}", flush=True)
    cache, t0, done = MR.Scenes(), time.time(), 0
    for _, g in todo.groupby("scene", sort=False):
        for c0 in range(0, len(g), S2_CHUNK):
            ch = g.iloc[c0:c0 + S2_CHUNK]
            raw, sub = raw_quads(ch, cache)
            assert torch.get_float32_matmul_precision() == "highest"
            t = encode_fixed(tok, encoder_input_2x(raw, sub, "cuda"))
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
    meta = {"task": "mm5b", "inputs": str(TOK / "inputs.parquet"), "n_rows": n, "n_present": int(present.sum()),
            "tokenizer": C.TOKENIZER["S2L2A"], "crop": CROP, "native_extent": HALF, "scale": SCALE,
            "tokens_per_sample": C.TOKENS_PER_SAMPLE,
            "contract": "mm5b_root.py's physical() on the raw 112 px quadrant after its dihedral (no-data -> the contract "
                        "mean; 1,000 DN subtracted once elsewhere; B01/B09 linear), then bilinear 2x (align_corners "
                        "False), then v1 standardization",
            "batch": 32, "tail_padding": "first row repeated", "tf32": False, "flatten_order": C.FLATTEN_ORDER,
            "token_min": int(tk.min()) if len(tk) else None, "token_max": int(tk.max()) if len(tk) else None,
            "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": MR.commit(),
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
    gpu = MR.expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    views, _ = load_index()
    tok = frozen.load(MR.ARM, "cuda")
    T = tok.frozen["tokens"]
    assert MAP_CHUNK % tok.batch == 0, (MAP_CHUNK, tok.batch)
    assert PAL.palette_record()["sha256"] == tok.frozen["palette_sha256"], "palette differs from the frozen record"
    for lv in a.levels.split(","):
        asg = MC.palette_assign(lv)
        out = TOK / f"MAP_{MR.ARM}_{lv}"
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
        cache, t0, left = MR.Scenes(), time.time(), a.limit
        for role in ("test", "val", "train"):
            blk = views[views.split == role]
            todo = blk[~present[blk.view.values]]
            off = len(blk) - len(todo)
            assert np.array_equal(todo.view.values, blk.view.values[off:]), f"{lv} {role}: not a suffix"
            assert len(todo) == 0 or off % tok.batch == 0, f"{lv} {role}: resumes {off} views in, not at a batch boundary"
            if left is not None:
                todo = todo.iloc[:left]
                left -= len(todo)
            print(f"mm5b 2x MAP_{MR.ARM}_{lv} {role}: {len(blk)} views, {len(todo)} to go, on {gpu}", flush=True)
            for c0 in range(0, len(todo), MAP_CHUNK):
                ch = todo.iloc[c0:c0 + MAP_CHUNK]
                x = PAL.render(torch.as_tensor(up_nearest(label_quads(ch, lv, cache)), device="cuda"), asg,
                               tok.input_size, PAL.UNIVERSAL)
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
        meta = {"task": "mm5b", "level": lv, "arm": MR.ARM, "views": str(TOK / "views.parquet"), "n_views": n,
                "n_present": int(present.sum()),
                "present_by_split": {s: int(present[views.view.values[views.split == s]].sum())
                                     for s in ("train", "val", "test")},
                "frozen": tok.frozen, "tokenizer_record": tok.record(), "palette": "eo.maps.palette.UNIVERSAL",
                "palette_sha256": PAL.palette_record()["sha256"], "assignment": [int(v) for v in asg],
                "classes": ["unlabelled"] + list(MC.NAMES[lv]), "ignore": 0,
                "render": "the 112 px quadrant at its dihedral, nearest 2x to 224, then nearest to the tokenizer's input "
                          "size", "native_extent": HALF, "scale": SCALE, "batch": tok.batch,
                "run_fixed": "cuDNN deterministic, TF32 off, tail padded with zeros", "flatten": "row-major",
                "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": MR.commit(),
                "code_sha256": MC.sha256(Path(__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(str(mpath) + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1, default=str)
        os.replace(str(mpath) + ".tmp", mpath)
        print(json.dumps({k: meta[k] for k in ("level", "n_present", "present_by_split", "codes_used")}),
              f"{time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------- void (CPU)
def void_of_rows(rows, cache) -> np.ndarray:
    return void_cells(up_nearest(label_quads(rows, "L3", cache)))


def cmd_void(a):
    views, _ = load_index()
    t0 = time.time()
    out = np.zeros((len(views), G * G), bool)
    cache = MR.Scenes()
    for _, g in views.groupby("scene", sort=False):
        out[g.view.values] = void_of_rows(g, cache)
    rec = {"task": "mm5b", "n_views": int(len(views)), "cells": G * G, "cell_px": CELL, "native_cell_px": CELL // SCALE,
           "true_means": "no labelled pixel", "from": "L3 at 2x (every level is labelled on the same pixels)",
           "flatten": "row-major",
           "share_void_by_split": {s: float(out[views.view.values[views.split == s]].mean()) for s in ("train", "val", "test")},
           "code_sha256": MC.sha256(Path(__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "seconds": time.time() - t0}
    print(json.dumps({k: rec[k] for k in ("n_views", "share_void_by_split")}), flush=True)
    if a.dry:
        print("dry run: nothing written")
        return
    d = TOK / "VOID_224"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "void.npy.tmp.npy", out)
    os.replace(d / "void.npy.tmp.npy", d / "void.npy")
    (d / "metadata.json").write_text(json.dumps(rec, indent=1))


# ------------------------------------------------------------------------------------- gate (GPU): R2x, R3x, R4x, V
def gate_r2x(inputs) -> dict:
    """R2x: 64 stored rows equal a recomputation (another order and batch neighbours); the dihedral commutes with the
    upsampling within 1e-4 on the physical image (control: k + 1); the round trip on P-b's 48 test quadrants equals
    P-b's 2x median within 0.005 (the same quadrants, read from this root's rows)."""
    import torch
    for p in ("eo", "eo/scripts", "eo/experiments/bigearthnet", "eo/experiments/segmentation"):
        sys.path.insert(0, str(REPO / p))
    from tokenize_geobench import encode_fixed  # noqa: E402
    import step2_contract as SC  # noqa: E402
    import decode_eo as D  # noqa: E402
    import mm5b_audit as MA
    from eo.geobench import s2 as G_
    from eo.terramesh_tok import contract as C, tokenizers as T
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = TOK / C.tok_dir_name("S2L2A")
    tokens, present = np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy")
    meta = json.loads((d / "metadata.json").read_text())
    assert meta["gpu"] == torch.cuda.get_device_name(0), f"R2x re-encodes on the artifact's card ({meta['gpu']})"
    rng = np.random.default_rng(0)
    rows = inputs.iloc[rng.permutation(np.sort(rng.choice(len(inputs), 64, replace=False)))]
    cache = MR.Scenes()
    raw, sub = zip(*[raw_quads(rows.iloc[[i]], cache) for i in range(len(rows))])
    raw, sub = np.concatenate(raw), np.concatenate(sub)
    stored = np.asarray(tokens[rows.row.values])
    again = encode_fixed(tok, encoder_input_2x(raw, sub, "cuda"))
    left_in = encode_fixed(tok, encoder_input_2x(raw, 0 * sub, "cuda"))
    out = {"bit_identical": bool(np.array_equal(again, stored)), "token_share_equal": float((again == stored).mean()),
           "ctrl_offset_left_in_share_differing": float((left_in != stored).mean())}
    # the dihedral commutes with the upsampling: physical_2x(dihedral_k(raw)) = dihedral_k(physical_2x(raw))
    r0 = rows[rows.k == 0].iloc[:4] if (rows.k == 0).sum() >= 4 else inputs[inputs.k == 0].iloc[:4]
    base, sb = raw_quads(r0, cache)
    up0 = physical_2x(base, sb, "cuda").cpu().numpy()
    gap, ctrl = 0.0, np.inf
    for k in range(8):
        dk = np.stack([MR.dihedral(b, k) for b in base])
        upk = physical_2x(dk, sb, "cuda").cpu().numpy()
        gap = max(gap, float(np.abs(upk - np.stack([MR.dihedral(u, k) for u in up0])).max()))
        if k < 7:
            ctrl = min(ctrl, float(np.abs(upk - np.stack([MR.dihedral(u, k + 1) for u in up0])).max()))
    out.update(dihedral_commutes_max_gap=gap, dihedral_commutes=bool(gap <= 1e-4 * np.abs(up0).max()),
               ctrl_k_plus_1_min_gap=ctrl, ctrl_k_plus_1_fails=bool(ctrl > 1.0))
    # the round trip on P-b's 48 quadrants: this root's test rows (parent, quad) in P-b's order
    pb = json.loads((PB / "s2.json").read_text())["s2"]
    t = inputs.merge(load_index()[0][["view", "parent_view", "quad"]], on="view")
    t = t[t.split == "test"]
    key = {(int(p), int(q)): i for i, (p, q) in enumerate(zip(t.parent_view, t.quad))}
    src = __import__("pandas").read_parquet(SRC / "views.parquet")
    pv = src.set_index("view")
    idx = [key[(int(v), int(q))] for v, q in zip(pb["crops"], pb["quadrants"])]
    assert all(pv.loc[int(v)].split == "test" for v in pb["crops"])
    rr = t.iloc[idx]
    raw48, sub48 = zip(*[raw_quads(rr.iloc[[i]], cache) for i in range(len(rr))])
    raw48, sub48 = np.concatenate(raw48), np.concatenate(sub48)
    x = physical_2x(raw48, sub48, "cuda")
    excl = [G_.ORDER.index(b) for b in G_.MISSING]
    rt = MA.per_band_rt(T, SC, D, C, tok, G_._finish(x, True, None, 1.0), x.cpu().numpy(), G_.destandardize, excl)
    out.update(roundtrip_2x_median=rt["overall"]["median"], pb_2x_median=pb["median"]["2x"],
               roundtrip_equals_pb=bool(abs(rt["overall"]["median"] - pb["median"]["2x"]) <= 0.005),
               all_present=bool(present.all()))
    out["passes"] = out["bit_identical"] and out["dihedral_commutes"] and out["roundtrip_equals_pb"] and out["all_present"]
    out["controls_fail"] = out["ctrl_offset_left_in_share_differing"] > 0.5 and out["ctrl_k_plus_1_fails"]
    print(f"R2x: bit-identical {out['bit_identical']}, dihedral gap {gap:.2e} (control {ctrl:.1f}), round trip "
          f"{rt['overall']['median']:.4f} vs P-b {pb['median']['2x']:.4f}", flush=True)
    return out


def gate_r3x(views) -> dict:
    """R3x: the test quadrants' stored codes, decoded, taken back by the 2 x 2 mode and stitched, match P-b's
    ceiling2x_L*.npy: at most 1e-5 of the pixels differ (revised 20 Dec after the first run: P-b's own two runs, batched
    differently, differ by 93 and 401 pixels at L1 and L2, the FSQ flips at a batch change; their difference is recorded
    beside). Control: quadrants one place over differ on more than 10% of the pixels."""
    import torch
    from eo.maps import frozen
    tok = frozen.load(MR.ARM_12, "cuda")
    rule = tok.frozen["rule"]
    test = views[views.split == "test"]
    out = {}
    for lv in LEVELS:
        n = len(MC.NAMES[lv])
        asg = MC.palette_assign(lv)
        codes = np.asarray(np.load(TOK / f"MAP_{MR.ARM}_{lv}" / "tokens.npy", mmap_mode="r")[test.view.values])
        q4 = np.zeros((len(codes), HALF, HALF), np.uint8)
        for s in range(0, len(codes), 256):
            dec = np.concatenate([MR.decode_chunk(tok, codes[c:c + 32], asg, rule).to(torch.uint8).cpu().numpy()
                                  for c in range(s, min(s + 256, len(codes)), 32)])
            q4[s:s + len(dec)] = mode2(dec, n)
        m = stitch(q4)
        ref = np.asarray(np.load(PB / f"ceiling2x_L{lv[1]}.npy", mmap_mode="r"))
        if m.shape != ref.shape:
            raise RuntimeError(f"R3x {lv}: stitched {m.shape}, P-b's {ref.shape}")
        diff = m != ref
        per = diff.reshape(len(m), -1).sum(1)
        ctl_share = float((stitch(q4, 1) != ref).mean())
        v1 = PB / f"v1_ceiling2x_L{lv[1]}.npy"
        pb_own = int((np.asarray(np.load(v1, mmap_mode="r")) != ref).sum()) if v1.exists() else None
        out[lv] = {"equal_pb": bool(not diff.any()), "pixels_differ": int(diff.sum()), "share_differ": float(diff.mean()),
                   "crops_touched": int((per > 0).sum()), "max_pixels_a_crop": int(per.max()),
                   "pb_own_v1_v2_pixels_differ": pb_own, "within_1e5": bool(diff.mean() <= 1e-5),
                   "ctrl_shifted_share_differ": ctl_share, "ctrl_fails": bool(ctl_share > 0.1)}
        print(f"R3x {lv}: {int(diff.sum())} pixels differ from P-b ({diff.mean():.2e}; {int((per > 0).sum())} crops, at most "
              f"{int(per.max())} a crop; P-b's own v1-v2 {pb_own}); control differs on {ctl_share:.3f}", flush=True)
    out["passes"] = all(out[lv]["within_1e5"] for lv in LEVELS)
    out["controls_fail"] = all(out[lv]["ctrl_fails"] for lv in LEVELS)
    return out


def gate_r4x(views) -> dict:
    """mm5b_root.gate_r4 on this root's train quadrants: each k view decoded and its dihedral undone matches k = 0."""
    import torch
    from eo.maps import frozen
    tok = frozen.load(MR.ARM, "cuda")
    tr = views[views.split == "train"]
    crops = np.sort(np.random.default_rng(0).choice(tr.sample_idx.unique(), 64, replace=False))
    sel = tr[tr.sample_idx.isin(crops)].sort_values(["sample_idx", "k"])
    assert len(sel) == 64 * 8
    cache = MR.Scenes()
    out = {}
    for lv in LEVELS:
        asg = MC.palette_assign(lv)
        codes = np.asarray(np.load(TOK / f"MAP_{MR.ARM}_{lv}" / "tokens.npy", mmap_mode="r")[sel.view.values])
        pred = np.concatenate([MR.decode_chunk(tok, codes[s:s + 32], asg, tok.frozen["rule"]).cpu().numpy()
                               for s in range(0, len(codes), 32)]).reshape(64, 8, CROP, CROP)
        lab0 = up_nearest(label_quads(sel[sel.k == 0], lv, cache))
        lab_ok = lab0 > 0
        acc, acc_raw = np.zeros(8), np.zeros(8)
        for k in range(8):
            und = np.stack([MR.undihedral(pred[i, k], k) for i in range(64)])
            acc[k] = float(((und == lab0) & lab_ok).sum() / lab_ok.sum())
            acc_raw[k] = float(((pred[:, k] == lab0) & lab_ok).sum() / lab_ok.sum())
        out[lv] = {"acc_undone": acc.tolist(), "acc_not_undone": acc_raw.tolist(),
                   "max_gap_to_k0": float(np.max(np.abs(acc - acc[0]))),
                   "min_drop_not_undone": float(np.min(acc[0] - acc_raw[1:]))}
        print(f"R4x {lv}: undone {np.round(acc, 4).tolist()}, not undone {np.round(acc_raw, 3).tolist()}", flush=True)
    out["passes"] = all(out[lv]["max_gap_to_k0"] <= 0.01 for lv in LEVELS)
    out["controls_fail"] = all(out[lv]["min_drop_not_undone"] > 0.01 for lv in LEVELS)
    return out


def gate_v(views) -> dict:
    v = np.load(TOK / "VOID_224" / "void.npy")
    cache = MR.Scenes()
    again = np.zeros_like(v)
    for _, g in views.groupby("scene", sort=False):
        again[g.view.values] = void_of_rows(g, cache)
    k0 = views[views.k == 0].set_index("sample_idx").view
    moved_ok = True
    for r in views[views.k != 0].itertuples():
        if not np.array_equal(MR.dihedral(v[int(k0[r.sample_idx])].reshape(G, G), int(r.k)).ravel(), v[r.view]):
            moved_ok = False
            break
    flip = v.copy()
    flip[0, 0] = ~flip[0, 0]
    out = {"recomputed_equal": bool(np.array_equal(again, v)), "dihedral_consistent": moved_ok,
           "ctrl_flip_equal": bool(np.array_equal(again, flip)),
           "share_void_by_split": {s: float(v[views.view.values[views.split == s]].mean()) for s in ("train", "val", "test")}}
    out["passes"] = out["recomputed_equal"] and out["dihedral_consistent"]
    out["controls_fail"] = not out["ctrl_flip_equal"]
    return out


def cmd_gate(a):
    t0 = time.time()
    gpu = MR.expect_gpu(a.expect_gpu)
    views, inputs = load_index()
    rec = {"gpu": gpu, "commit": MR.commit(), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec["R2x"] = gate_r2x(inputs)
    rec["R3x"] = gate_r3x(views)
    rec["R4x"] = gate_r4x(views)
    rec["V"] = gate_v(views)
    rec["gate_pass"] = all(rec[g]["passes"] and rec[g]["controls_fail"] for g in ("R2x", "R3x", "R4x", "V"))
    rec["seconds"] = time.time() - t0
    r2, r3, r4, v = rec["R2x"], rec["R3x"], rec["R4x"], rec["V"]
    md = ["# MM-5B's token root at 2x (Step 6, 6.7 E4), the gate", "",
          f"- **R2x {r2['passes']}/{r2['controls_fail']}**: 64 rows bit-identical {r2['bit_identical']} "
          f"({r2['token_share_equal']:.6f}); offset left in differs on {r2['ctrl_offset_left_in_share_differing']:.3f}; "
          f"the dihedral commutes with 2x (max gap {r2['dihedral_commutes_max_gap']:.2e}; k + 1 control "
          f"{r2['ctrl_k_plus_1_min_gap']:.1f}); round trip {r2['roundtrip_2x_median']:.4f} against P-b's "
          f"{r2['pb_2x_median']:.4f}",
          f"- **R3x {r3['passes']}/{r3['controls_fail']}**: stitched test codes against P-b's ceiling maps, pixels differing "
          + ", ".join(f"{lv} {r3[lv]['pixels_differ']} ({r3[lv]['share_differ']:.1e}; P-b's own v1-v2 "
                      f"{r3[lv]['pb_own_v1_v2_pixels_differ']}; control {r3[lv]['ctrl_shifted_share_differ']:.3f})"
                      for lv in LEVELS),
          f"- **R4x {r4['passes']}/{r4['controls_fail']}**: the dihedral maps, max gap to k = 0 "
          + ", ".join(f"{lv} {r4[lv]['max_gap_to_k0']:.4f}" for lv in LEVELS),
          f"- **V {v['passes']}/{v['controls_fail']}**: recomputed equal {v['recomputed_equal']}, dihedral-consistent "
          f"{v['dihedral_consistent']}; void share {v['share_void_by_split']}; control (one cell flipped) equal "
          f"{v['ctrl_flip_equal']}",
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
        raise SystemExit(f"{TOK} has no index: run `index` first")
    {"index": cmd_index, "s2": cmd_s2, "maps": cmd_maps, "void": cmd_void, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
