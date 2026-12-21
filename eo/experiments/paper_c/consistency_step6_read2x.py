#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 6's 6.7, E4's main run: the read of S'-2x (S''s config trained on the 2x
root) against S', on P-dir's three paths (docs/plans/paper_c_mm5b_accuracy.md, E4, "The main run's rules", 20 Dec).

6.4's consistency_step6_read.py, gated at sha256 c5fa3326, is loaded by path, refused unless it is that file, and
left unchanged. This file replaces named constants and functions of the loaded module, and adds the 2x root's decoding
and the paired read. Nothing else differs:
ROOT     the 2x root (/data/enric/data/mm5b_r5x2, holding mm5b/tok; consistency_step6_root2x.py): each 5% test crop
         split into its four 112 px quadrants, upsampled 2x. The test role is 13,556 quadrants at k = 0, parent-major
         then q, the parents in 6.4's crop order (test_views).
MODELS   x42, x43       S'-2x at the save its run selected (selected_sha256.txt), LoRA as trained, P-dir's paths
         s5_42, s5_43   S', read from 6.4's decoded maps (read only), P-dir's paths
         G1's control for x<s> is S' at the same seed.
DECODE   (TITAN V, under its locks) each generated quadrant code map decoded by 1.2's path (mm5b_root.decode_chunk) to
         224 px, taken back to 112 px by the 2 x 2 mode (ties to the lower class) and stitched into its parent crop:
         (3,389, K, 224, 224), the shape of 6.4's maps. `--model floor` does it for the quadrants' stored true codes.
READ     6.4's read_model on the 3,389 crops for each model, S'-2x with the 2x floor and S' with 6.4's floor; 6.4's
         gap_read with its groups renamed: "x2" (x42, x43) and "sprime" (s5_42, s5_43), x2 - sprime on the seed means,
         paired on one scene resampling (10,000, default_rng(0)) with its 95% interval.
GATES    P1  (layout, 6.4's code on the 2x root): every path's prompts are the training sequence's prefix
         P5x (readcheck, CPU, before any 2x number): this file's read of 6.4's stored S' maps reproduces 6.4's
             read_all.json and read_all_cms.npz for s5_42 and s5_43 (every confusion and every mIoU with its
             interval, dir, derive and vpr, L1-L3); control: dir3's draws one crop over change them
         T   (selftest, CPU): the quadrant order against the 5% root's crops (control: two quadrants swapped), the
             decode stitch on planted maps (control: one draw's quadrants shifted), the group renaming
         G1  per model, 6.4's code: the built model holds its save's tensors, S' differs, the weights are the selected
         G2  6.4's cache gate, in gen
         G3x (decode floor): the stitched floor equals P-b's ceiling2x_L*.npy bit for bit (the same card), with its
             mIoU against 6.4's truth beside; control: quadrants one place over differ
On another machine (lts4), only `gen` runs: STEP6X_SITE_DATA names the folder holding mm5b/tok, STEP6X_SITE_RUNS the
runs root; --ckpt and --init-from are refused, so G1's check runs.

    python consistency_step6_read2x.py selftest | readcheck | layout               (.venv, CPU)
    python consistency_step6_read2x.py weights --models x42 x43                    (.venv, CPU)
    python consistency_step6_read2x.py gen --model x42 --path dir3 --expect-gpu A100 --precision bf16 --batch 256
    python consistency_step6_read2x.py decode --model floor|x42 [--path dir3] --expect-gpu "TITAN V"   (a2seg)
    python consistency_step6_read2x.py read                                         (.venv, CPU)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SCRIPT = HERE / "consistency_step6_read.py"
SCRIPT_SHA256 = "c5fa33260c472d86cf4fae9d5a4710691027b39f14794d345eefdcfcb37344e3"   # 6.4's gated file
STEP6 = Path("/data/enric/reports/paper_c/consistency/step6")
READ6 = STEP6 / "read"                                   # 6.4's records: labels, S''s maps, the floor (read only)
PB = STEP6 / "explore" / "pb"                            # P-b's 2x ceiling maps (G3x)
ROOT5 = Path("/data/enric/data/mm5b_r5")                 # the 5% root: the parents' order (read only)
SITE = bool(os.environ.get("STEP6X_SITE_DATA"))
OUT = Path(os.environ.get("STEP6X_READ_OUT", str(STEP6 / "read2x")))
ROOT2X = Path(os.environ.get("STEP6X_SITE_DATA", "/data/enric/data/mm5b_r5x2"))
RUNS = Path(os.environ.get("STEP6X_SITE_RUNS", "/data/enric/runs/pretrain"))
BASE_REL = "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"           # N6's map base: S''s and S'-2x's start
#: S'-2x's runs (step6/s5x2's kit), named once they exist
X_RUNS = {42: "a2_seg/mm5bx2_s42_20261220_1925_2", 43: "a2_seg/mm5bx2_s43_20261220_1925"}
XS, SP = ("x42", "x43"), ("s5_42", "s5_43")
N_CROPS, N_QUADS, HALF = 3389, 13556, 112


def code_sha() -> str:
    """Both files: 6.4's gated script and this one."""
    h = hashlib.sha256()
    h.update(SCRIPT.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def head_commit() -> str:
    head = (REPO / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        head = (REPO / ".git" / head[5:]).read_text().strip()
    return head[:7]


def load():
    """6.4's script as a module, with this file's replacements."""
    sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    if sha != SCRIPT_SHA256:
        raise SystemExit(f"{SCRIPT} is not 6.4's gated file: sha256 {sha[:12]}, not {SCRIPT_SHA256[:12]}")
    os.environ["STEP6_READ_OUT"] = str(OUT)
    spec = importlib.util.spec_from_file_location("consistency_step6_read", SCRIPT)
    C = importlib.util.module_from_spec(spec)
    sys.modules["consistency_step6_read"] = C
    spec.loader.exec_module(C)
    if C.OUT != OUT:
        raise SystemExit(f"the loaded script reads its OUT as {C.OUT}, not {OUT}")
    C.ROOT, C.TOK, C.RUNS = ROOT2X, ROOT2X / "mm5b" / "tok", RUNS
    base = RUNS / BASE_REL
    models = {}
    for s, tag in zip((42, 43), XS):
        run = RUNS / X_RUNS[s]
        models[tag] = {"kind": "lora", "config": "eo_seg/mm5b_s5", "seed": s, "run": run,
                       "ckpt": C.selected_save(run), "init_from": base}
    for tag in SP:                                       # S': G1's control; its maps are 6.4's
        models[tag] = dict(C.MODELS[tag], init_from=base)
    C.MODELS = models
    C.CONTROL_OF = {"x42": "s5_42", "x43": "s5_43"}
    C.MODEL_PATHS = {t: C.DIR_PATHS for t in models}
    C.SPRIME, C.SPEC = XS, SP                            # gap_read's groups "sprime" and "s": renamed in the read
    C.CROPS = ("all",)
    C.CPU_GATES = ("P1",)                                # P3 and P4 test 6.4's code, unchanged (6.4's records)
    C.test_views = quad_test_views
    C.code_sha = code_sha
    C.fork_commit = head_commit if SITE else C.fork_commit
    return C


def crop_views():
    """6.4's crops: the 5% root's test role in view order (3,389 at k = 0)."""
    import pandas as pd
    v = pd.read_parquet(ROOT5 / "mm5b" / "tok" / "views.parquet")
    v = v[v.split == "test"].sort_values("view").reset_index(drop=True)
    if len(v) != N_CROPS or (v.k != 0).any():
        raise RuntimeError(f"the 5% root's test role is not {N_CROPS} crops at k = 0")
    return v


def check_quad_order(q, parents) -> None:
    """q: the 2x test views in view order; parents: 6.4's crops in order. Each crop's four quadrants, q = 0..3."""
    if (len(q) != 4 * len(parents) or not np.array_equal(q.quad.to_numpy(), np.tile(np.arange(4), len(parents)))
            or not np.array_equal(q.parent_view.to_numpy()[::4], parents.view.to_numpy())
            or not all(np.array_equal(q.parent_view.to_numpy()[i::4], parents.view.to_numpy()) for i in range(4))):
        raise RuntimeError("the 2x test quadrants are not 6.4's crops in order, each with q = 0..3")


def quad_test_views():
    """The 2x root's test role in view order: 13,556 quadrants at k = 0 over 29 scenes, parent-major then q. On the
    workstation, the parents are checked to be 6.4's crops in 6.4's order."""
    import pandas as pd
    v = pd.read_parquet(ROOT2X / "mm5b" / "tok" / "views.parquet")
    v = v[v.split == "test"].sort_values("view").reset_index(drop=True)
    if len(v) != N_QUADS or (v.k != 0).any() or v.scene.nunique() != 29 or (v["size"] != HALF).any():
        raise RuntimeError(f"the 2x test role is not {N_QUADS} quadrants of {HALF} px at k = 0 over 29 scenes")
    if not np.array_equal(v.quad.to_numpy(), np.tile(np.arange(4), N_CROPS)):
        raise RuntimeError("the 2x test quadrants are not parent-major with q = 0..3")
    if not SITE:
        check_quad_order(v, crop_views())
    return v


# ================================================================================================== decoding (a2seg)
def stitch_draws(q, mode2, stitch, n: int) -> np.ndarray:
    """q: (4M, K, 224, 224) decoded quadrant maps, parent-major -> (M, K, 224, 224): the 2 x 2 mode, then the stitch."""
    Q, K = q.shape[:2]
    m = mode2(q.reshape(Q * K, 224, 224), n).reshape(Q, K, HALF, HALF)
    return np.stack([stitch(m[:, k]) for k in range(K)], 1)


def cmd_decode(C, a) -> int:
    import torch
    import mm5b_root as MR
    import consistency_step6_root2x as R2
    from eo.maps import frozen
    from eo.maps import scoring as SC
    dev, gpu = C.device(a)
    tok = frozen.load(MR.ARM_12, "cuda")
    rule = tok.frozen["rule"]
    asg = {lv: C.MC.palette_assign(f"L{lv}") for lv in C.LEVELS}
    views = quad_test_views()
    pos = C.positions(a.smoke, views)
    if len(pos) % 4 or not np.array_equal(views.quad.to_numpy()[pos], np.tile(np.arange(4), len(pos) // 4)):
        raise SystemExit("the decoded quadrants are not whole parents")
    bd = C.base_dir(a.smoke)
    t0 = time.time()

    def dec(codes: np.ndarray, lv: int) -> np.ndarray:
        flat = np.asarray(codes).reshape(-1, C.G)
        out = np.zeros((len(flat), 224, 224), np.uint8)
        for s in range(0, len(flat), 32):
            out[s:s + 32] = MR.decode_chunk(tok, flat[s:s + 32], asg[lv], rule).to(torch.uint8).cpu().numpy()
        if out.min() < 1 or out.max() > C.NCLS[lv]:
            raise SystemExit(f"L{lv}: decoded classes outside 1..{C.NCLS[lv]}")
        return out.reshape(codes.shape[:-1] + (224, 224))

    rec = {"when": C.now(), "gpu": gpu, "tokenizer": frozen.record(MR.ARM_12), "code_sha256": code_sha(),
           "smoke": a.smoke}
    if a.model == "floor":
        md = bd / "maps" / "floor"
        md.mkdir(parents=True, exist_ok=True)
        rows = pos[::4] // 4                                         # the parents' rows among 6.4's crops
        truth = {lv: np.load(READ6 / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in C.LEVELS}
        g3 = {}
        for lv in C.LEVELS:
            codes = np.asarray(np.load(C.TOK / f"MAP_b4375_224_L{lv}" / "tokens.npy",
                                       mmap_mode="r")[views.view.values[pos]])
            q4 = np.zeros((len(codes), HALF, HALF), np.uint8)
            for s in range(0, len(codes), 256):
                q4[s:s + 256] = R2.mode2(dec(codes[s:s + 256], lv), C.NCLS[lv])
            maps, shifted = R2.stitch(q4), R2.stitch(q4, 1)
            np.save(md / f"L{lv}.npy", maps)
            ref = np.load(PB / f"ceiling2x_L{lv}.npy", mmap_mode="r")

            def score(pred):
                conf = SC.Confusion(C.NCLS[lv] + 1, 0, "cpu")
                conf.update(torch.as_tensor(np.asarray(truth[lv][rows]).astype(np.int64)),
                            torch.as_tensor(pred.astype(np.int64)))
                return conf.result()["mIoU"]
            eq = bool(np.array_equal(maps, ref[rows]))
            ctl = bool(np.array_equal(shifted, ref[rows]))
            g3[str(lv)] = {"equal_pb_ceiling2x": eq, "control_shifted_equal": ctl, "miou": score(maps),
                           "ok": bool(eq and not ctl)}
            print(f"G3x L{lv}: equal to P-b's ceiling2x {eq}, control {ctl}, mIoU {g3[str(lv)]['miou']:.6f}",
                  flush=True)
        pbj = json.loads((PB / "map_L3.json").read_text()) if (PB / "map_L3.json").exists() else {}
        rec.update({"levels": g3, "seconds": time.time() - t0, "pb_gpu": pbj.get("gpu")})
        rec["ok"] = bool(all(v["ok"] for v in g3.values()))
        C.dump(bd / "gate" / "G3x.json", rec)
        return 0 if rec["ok"] else 1
    if a.model not in XS:
        raise SystemExit(f"decode runs for {XS} and the floor; S''s maps are 6.4's")
    md = bd / "maps" / a.model
    md.mkdir(parents=True, exist_ok=True)
    paths = [a.path] if a.path else list(C.DIR_PATHS)
    for path in paths:
        unit = bd / "gen" / a.model / path
        meta = json.loads((unit / "metadata.json").read_text())
        if not (meta.get("complete") and meta.get("cache_ok")):
            raise SystemExit(f"{unit}: not complete, or its cache gate did not pass")
        chunks = sorted(unit.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
        vs = np.concatenate([np.load(c)["views"] for c in chunks])
        if not np.array_equal(vs, views.view.values[pos]):
            raise SystemExit(f"{unit}: the chunks' views are not the read's quadrants in order")
        for lv in C.PATHS[path][1]:
            f = md / f"{path}_L{lv}.npy"
            mm = np.lib.format.open_memmap(f.with_suffix(".tmp.npy"), "w+", np.uint8,
                                           (len(vs) // 4, C.K, 224, 224))
            at = 0
            for c in chunks:
                z = np.load(c)[f"L{lv}"]
                if len(z) % 4:
                    raise SystemExit(f"{c}: {len(z)} quadrants, not whole parents")
                mm[at:at + len(z) // 4] = stitch_draws(dec(z, lv), R2.mode2, R2.stitch, C.NCLS[lv])
                at += len(z) // 4
            mm.flush()
            del mm
            f.with_suffix(".tmp.npy").replace(f)
            print(f"{a.model} {path} L{lv}: decoded {len(vs) * C.K} quadrant maps into {len(vs) // 4} crops "
                  f"({time.time() - t0:.0f} s)", flush=True)
        rec.setdefault("paths", {})[path] = {"gen_meta": {k: meta[k] for k in ("weights_sha256", "precision", "gpu",
                                                                              "batch", "code_sha256")}}
    rec["seconds"] = time.time() - t0
    C.dump(md / f"decode_{'_'.join(paths) if a.path else 'all'}.json", rec)
    return 0


# ================================================================================================== the read (CPU)
RENAME = {"sprime": "x2", "s": "sprime"}


def rename_gap(gap: dict) -> dict:
    """gap_read's groups under this read's names: its "sprime" is S'-2x, its "s" is S'."""
    out = dict(gap)
    out["means"] = {RENAME[k]: v for k, v in gap["means"].items()}
    out["class_iou"] = {RENAME.get(k, k): v for k, v in gap["class_iou"].items()}
    out["x2_minus_sprime"] = out.pop("sprime_minus_s")
    return out


def read_core(C, tags: list, maps_of, floor_of, rows=None, shift_dir3: bool = False):
    """6.4's read_model for each model on 6.4's 3,389 crops (or `rows` of them), with its own floor. maps_of(tag) ->
    {path: {lv: array}}; floor_of(tag) -> "6.4" or "2x". Returns (models' reads, confusions, floors' reads, W)."""
    cv = crop_views()
    pos = np.arange(N_CROPS) if rows is None else np.asarray(rows)
    scene, names = C.scene_index(cv, pos)
    S, N = len(names), len(pos)
    truth = {lv: np.asarray(np.load(READ6 / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos]) for lv in C.LEVELS}
    lab = truth[3] > 0
    fb = json.loads((READ6 / "labels" / "children.json").read_text())["fallback_child"]
    fallback = {int(k_): np.asarray(v_, np.uint8) for k_, v_ in fb.items()}
    sig0, sig1 = C.derangement(N, 0), C.derangement(N, 1)
    W = C.boot_weights(S)
    floors, frs = {}, {}
    for f in sorted({floor_of(t) for t in tags}):
        d = READ6 / "maps" / "floor" if f == "6.4" else C.base_dir(False) / "maps" / "floor"
        floors[f] = {lv: np.asarray(np.load(d / f"L{lv}.npy", mmap_mode="r")[pos]) for lv in C.LEVELS}
        fr = C.floor_read(floors[f], truth, lab, scene, S, sig0, sig1, W)
        frs[f] = (fr, {"point": fr.pop("cc_point"), "reps": fr.pop("cc_reps")})
    res, cms = {}, {}
    for tag in tags:
        maps = {p: {lv: C.Rows(arr, pos) for lv, arr in d.items()} for p, d in maps_of(tag).items()}
        if shift_dir3:
            maps["dir3"][3] = C.Rows(maps["dir3"][3].arr, np.roll(pos, 1))
        keep = {}
        f = floor_of(tag)
        t0 = time.time()
        r = C.read_model(maps, truth, lab, scene, S, sig0, sig1, floors[f], fallback, W, frs[f][1], keep)
        r["floor"], r["seconds"] = f, time.time() - t0
        res[tag], cms[tag] = r, keep
        print(f"{tag}: read in {r['seconds']:.0f} s (floor {f})", flush=True)
    return res, cms, {f: v[0] for f, v in frs.items()}, W, names


def maps6(tag: str) -> dict:
    d = READ6 / "maps" / tag
    return {f"dir{lv}": {lv: np.load(d / f"dir{lv}_L{lv}.npy", mmap_mode="r")} for lv in (1, 2, 3)}


def cmd_readcheck(C, a) -> int:
    """P5x: this file's read of 6.4's stored S' maps reproduces 6.4's read_all (every confusion; every mIoU with its
    interval). Control: dir3's draws one crop over change them."""
    ref = json.loads((READ6 / "read_all.json").read_text())
    rcm = np.load(READ6 / "read_all_cms.npz")
    res, cms, _, W, names = read_core(C, list(SP), maps6, lambda t: "6.4")
    if names != ref["scene_order"]:
        raise SystemExit("the scene order is not 6.4's")
    gap = C.gap_read(cms, W)
    rec = {"when": C.now(), "code_sha256": code_sha(), "models": {}}
    ok = True
    for tag in SP:
        cm_eq = {k: bool(np.array_equal(v, rcm[f"{tag}__{k}"])) for k, v in cms[tag].items()}
        st_eq = {f"{n}_{lv}": gap["models"][tag][n][str(lv)] == ref["gap"]["models"][tag][n][str(lv)]
                 for n in C.GAP_NAMES for lv in C.LEVELS}
        mi_eq = {f"{n}_{lv}": res[tag]["miou"][n][str(lv)] == ref["models"][tag]["miou"][n][str(lv)]
                 for n in ("dir",) for lv in C.LEVELS}
        rec["models"][tag] = {"cms_equal": cm_eq, "gap_stats_equal": st_eq, "read_model_dir_miou_equal": mi_eq}
        ok &= all(cm_eq.values()) and all(st_eq.values()) and all(mi_eq.values()) and len(cm_eq) == 9
    res_c, cms_c, _, W_c, _ = read_core(C, ["s5_42"], maps6, lambda t: "6.4", shift_dir3=True)
    gap_c = C.gap_read(cms_c, W_c)
    moved = abs(gap_c["models"]["s5_42"]["dir"]["3"]["point"] - ref["gap"]["models"]["s5_42"]["dir"]["3"]["point"])
    rec["control"] = {"dir3_shifted_one_crop_L3_miou_moves_points": 100 * moved, "fires": bool(moved > 1e-3)}
    rec["ok"] = bool(ok and rec["control"]["fires"])
    C.dump(OUT / "gate" / "P5x.json", rec)
    print(json.dumps({"ok": rec["ok"], "control": rec["control"],
                      "models": {t: {k: all(v.values()) for k, v in r.items()} for t, r in rec["models"].items()}}))
    return 0 if rec["ok"] else 1


def cmd_selftest(C, a) -> int:
    """T: the quadrant order (control: two quadrants swapped), the decode stitch on planted maps (control: one draw's
    quadrants shifted), the group renaming."""
    import consistency_step6_root2x as R2
    t = {}
    q, cv = quad_test_views(), crop_views()
    t["quad_order"] = True                                       # quad_test_views checked it
    q2 = q.copy()
    q2.loc[[0, 1], "parent_view"] = q2.loc[[1, 0], "parent_view"].to_numpy()
    q2.loc[[5, 9], "parent_view"] = q2.loc[[9, 5], "parent_view"].to_numpy()
    try:
        check_quad_order(q2, cv)
        t["quad_order_control_fires"] = False
    except RuntimeError:
        t["quad_order_control_fires"] = True
    rng = np.random.default_rng(3)
    M, K, n = 3, 4, 18
    truth = rng.integers(1, n + 1, (M, K, 224, 224)).astype(np.uint8)
    quads = np.zeros((4 * M, K, 224, 224), np.uint8)             # each quadrant's 112 px, 2x nearest
    for m in range(M):
        for qq in range(4):
            r, c = divmod(qq, 2)
            part = truth[m, :, HALF * r:HALF * (r + 1), HALF * c:HALF * (c + 1)]
            quads[4 * m + qq] = part.repeat(2, -2).repeat(2, -1)
    got = stitch_draws(quads, R2.mode2, R2.stitch, n)
    t["stitch_planted"] = bool(np.array_equal(got, truth))
    bad = quads.copy()
    bad[:, 1] = np.roll(bad[:, 1], 1, axis=0)
    t["stitch_control_fires"] = bool(not np.array_equal(stitch_draws(bad, R2.mode2, R2.stitch, n), truth))
    g = {"means": {"sprime": 1, "s": 2}, "class_iou": {"x42": 0, "sprime": 1, "s": 2}, "sprime_minus_s": 3, "models": 4}
    r = rename_gap(g)
    t["rename"] = bool(r["means"] == {"x2": 1, "sprime": 2} and r["class_iou"] == {"x42": 0, "x2": 1, "sprime": 2}
                       and r["x2_minus_sprime"] == 3 and "sprime_minus_s" not in r)
    rec = {"when": C.now(), "code_sha256": code_sha(), "tests": t, "ok": bool(all(t.values()))}
    C.dump(OUT / "gate" / "T.json", rec)
    print(json.dumps(rec["tests"]), "ok" if rec["ok"] else "FAIL")
    return 0 if rec["ok"] else 1


def gate_ok(name: str) -> bool:
    f = OUT / "gate" / f"{name}.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return bool(r.get("ok")) and r.get("code_sha256") == code_sha()


def cmd_read(C, a) -> int:
    for name in ("P1", "P5x", "T", "G3x"):
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed on this version ({OUT}/gate/{name}.json)")
    for tag in XS:
        if not C.g1_ok(tag):
            raise SystemExit(f"gate G1 has not passed for {tag} on this version")
    bd = C.base_dir(False)
    for tag in XS:
        need = [bd / "maps" / tag / f"dir{lv}_L{lv}.npy" for lv in C.LEVELS]
        if not all(f.exists() for f in need):
            raise SystemExit(f"{tag}: not decoded")
    g1 = json.loads((OUT / "gate" / "G1.json").read_text())["models"]
    metas = {t: {p: json.loads((bd / "gen" / t / p / "metadata.json").read_text()) for p in C.DIR_PATHS} for t in XS}
    for t in XS:
        if any(m["weights_sha256"] != g1[t]["weights_sha256"] for m in metas[t].values()):
            raise SystemExit(f"{t}: a path was generated from weights other than gate G1's")
        if len({(m["precision"], m["gpu"]) for m in metas[t].values()}) != 1:
            raise SystemExit(f"{t}: its paths were generated at different precisions or cards")

    def maps_of(tag):
        if tag in SP:
            return maps6(tag)
        d = bd / "maps" / tag
        return {f"dir{lv}": {lv: np.load(d / f"dir{lv}_L{lv}.npy", mmap_mode="r")} for lv in C.LEVELS}
    tags = list(XS) + list(SP)
    res, cms, frs, W, names = read_core(C, tags, maps_of, lambda t: "2x" if t in XS else "6.4")
    ref = json.loads((READ6 / "read_all.json").read_text())
    if names != ref["scene_order"]:
        raise SystemExit("the scene order is not 6.4's: the resampling would not be one with 6.4's")
    gap = rename_gap(C.gap_read(cms, W))
    for tag in tags:
        res[tag]["generation"] = ({p: {k: m[k] for k in ("precision", "gpu", "weights_sha256", "batch", "code_sha256")}
                                   for p, m in metas[tag].items()} if tag in XS else "6.4's (read_all.json)")
    out = {"when": C.now(), "code_sha256": code_sha(), "crops": N_CROPS, "scenes": len(names), "scene_order": names,
           "boot": C.BOOT, "floors": frs, "models": res, "gap": gap,
           "controls_ok": bool(all(f["controls"]["ok"] for f in frs.values())
                               and all(res[t]["control_sigma1_dir"]["ok"] for t in tags))}
    d = out["gap"]["x2_minus_sprime"]["dir"]["3"]
    out["rule"] = {"x2_minus_sprime_dir_L3": d, "e4_helps": bool(d["ci"][0] > 0),
                   "text": "E4 helps if S'-2x - S' at L3 (P-dir) has its interval above 0; level otherwise"}
    C.dump(OUT / "read.json", out)
    np.savez(OUT / "read_cms.npz", W_sha256=np.array(hashlib.sha256(W.tobytes()).hexdigest()),
             **{f"{t}__{k}": v for t, keep in cms.items() for k, v in keep.items()})
    write_md(C, OUT / "read.md", out)
    print(f"read: {OUT / 'read.md'}", flush=True)
    return 0


def write_md(C, path: Path, r: dict) -> None:
    g = r["gap"]
    pt = lambda s: f"{100 * s['point']:.2f} [{100 * s['ci'][0]:.2f}, {100 * s['ci'][1]:.2f}]"  # noqa: E731
    L = [f"# E4 main: S'-2x against S' (P-dir; {r['crops']} crops, {r['scenes']} scenes)", "",
         f"code {r['code_sha256'][:8]}, {r['when']}; controls ok: {r['controls_ok']}", "",
         "| decision | level | S'-2x s42 | S'-2x s43 | S' s42 | S' s43 | S'-2x mean | S' mean | S'-2x - S' |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in C.GAP_NAMES:
        for lv in C.LEVELS:
            m = [pt(g["models"][t][n][str(lv)]) for t in list(XS) + list(SP)]
            L.append(f"| {n} | L{lv} | " + " | ".join(m) + f" | {pt(g['means']['x2'][n][str(lv)])} | "
                     f"{pt(g['means']['sprime'][n][str(lv)])} | {pt(g['x2_minus_sprime'][n][str(lv)])} |")
    L += ["", f"Rule (P-dir, L3): {pt(r['rule']['x2_minus_sprime_dir_L3'])}: "
          f"{'E4 helps' if r['rule']['e4_helps'] else 'level'}.", "",
          "HieraRS published (L1 / L2 / L3): " + "; ".join(f"{k} {v}" for k, v in g["hierars_published"].items()), "",
          "## Class IoU, P-dir, seed means (S'-2x / S')", ""]
    for lv in C.LEVELS:
        a, b = g["class_iou"]["x2"]["dir"][str(lv)], g["class_iou"]["sprime"]["dir"][str(lv)]
        names = C.MC.NAMES[f"L{lv}"] if hasattr(C.MC, "NAMES") else [str(i) for i in range(len(a))]
        L.append(f"L{lv}: " + "; ".join(
            f"{nm} {'-' if x is None else f'{100 * x:.1f}'} / {'-' if y is None else f'{100 * y:.1f}'}"
            for nm, x, y in zip(names[-len(a):], a, b)))
    path.write_text("\n".join(L) + "\n")


# ================================================================================================== main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("layout", "selftest", "readcheck", "read"):
        sp.add_parser(c)
    w = sp.add_parser("weights")
    w.add_argument("--models", nargs="+", default=list(XS), choices=list(XS))
    g = sp.add_parser("gen")
    g.add_argument("--model", required=True, choices=list(XS))
    g.add_argument("--path", required=True, choices=("dir1", "dir2", "dir3"))
    g.add_argument("--expect-gpu", required=True)
    g.add_argument("--precision", required=True, choices=("fp32", "bf16"))
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--max-minutes", type=float, default=0.0)
    g.add_argument("--smoke", action="store_true")
    d = sp.add_parser("decode")
    d.add_argument("--model", required=True, choices=list(XS) + ["floor"])
    d.add_argument("--path", choices=("dir1", "dir2", "dir3"))
    d.add_argument("--expect-gpu", required=True)
    d.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if SITE and a.cmd != "gen":
        raise SystemExit("only `gen` runs on a site")
    C = load()
    if a.cmd == "gen":
        a.ckpt = a.init_from = None
        meta_f = C.base_dir(a.smoke) / "gen" / a.model / a.path / "metadata.json"
        if meta_f.exists() and json.loads(meta_f.read_text()).get("cache_ok") is not True:
            raise SystemExit(f"{meta_f.parent}: its cache gate (G2) did not pass; a failed gate is never resumed")
        return C.cmd_gen(a)
    return {"layout": lambda: C.cmd_layout(a), "weights": lambda: C.cmd_weights(a),
            "selftest": lambda: cmd_selftest(C, a), "readcheck": lambda: cmd_readcheck(C, a),
            "decode": lambda: cmd_decode(C, a), "read": lambda: cmd_read(C, a)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
