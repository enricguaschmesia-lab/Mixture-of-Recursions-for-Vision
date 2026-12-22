#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 6's 6.7, E2: the read of S''' (S''s config with repeat-factor sampling,
eo_seg/mm5b_s5_rfs) against S', on P-dir's three paths (docs/plans/paper_c_mm5b_accuracy.md, E2, "E2's build", rule
written 21 Dec before any S''' number: E2 helps if S''' - S' at L3 (P-dir) has its 95% interval above 0; level otherwise).

6.4's consistency_step6_read.py, gated at sha256 c5fa3326, is loaded by path, refused unless it is that file, and left
unchanged. This file replaces named constants of the loaded module and adds the floor's and the paired read's commands,
as E4's consistency_step6_read2x.py did. Nothing else differs from 6.4:
ROOT     6.4's: the 5% root (/data/enric/data/mm5b_r5), its test role of 3,389 crops at k = 0 over 29 scenes. On lts4
         the same files (S''s and S'''s copy, $L/a2_seg_r5, checked by the job).
MODELS   r42, r43       S''' at the save its run selected (selected_sha256.txt), LoRA as trained, P-dir's paths;
                        generated on lts4 (A100, bf16, batch 256), as 6.4 generated S'
         s5_42, s5_43   S', P-dir's codes as 6.4 generated them (read/gen, read only; linked in, never written)
         G1's control for r<s> is S' at the same seed.
DECODE   ONE card for everything the read compares: the TITAN V (the GTX Titan X, which decoded 6.4's maps, is Thread 1's).
         Both models' P-dir codes (S''''s and 6.4's S' codes) and the floor (the stored true codes) are decoded there by
         6.4's decode (mm5b_root.decode_chunk, the frozen universal map tokenizer). 6.4's Titan X read of S' is reported
         beside, with the cross-card agreement of S''s maps (descriptive).
READ     6.4's read_model on the 3,389 crops for each model, all against the TITAN V floor; 6.4's gap_read with its groups
         renamed: "rfs" (r42, r43) and "sprime" (s5_42, s5_43), rfs - sprime on the seed means, paired on one scene
         resampling (10,000, default_rng(0)) with its 95% interval.
GATES    P1  (layout, 6.4's code on this OUT): every path's prompts are the training sequence's prefix
         P5r (readcheck, CPU, before any S''' number): this file's read of 6.4's stored S' maps (Titan X) reproduces 6.4's
             read_all.json and read_all_cms.npz for s5_42 and s5_43 (every confusion, every mIoU with its interval);
             control: dir3's draws one crop over change them
         T   (selftest, CPU): the group renaming (planted), the model table (S''''s runs, config and saves; S''s codes are
             6.4's, linked read-only), the link's control (a link to another unit is refused)
         G1  per model, 6.4's code: the built model holds its save's tensors, S' at its seed differs, the weights are the
             selected ones
         G2  6.4's cache gate, in gen
         G3v (decode floor, TITAN V): the floor's in_60 mIoU equals 1.2's TITAN V ceiling within 0.001 per level, 6.4's G3
             criterion on 1.2's own card; control: the floor one crop over reads below 0.5
On another machine (lts4), only `gen` runs: STEP6R_SITE_DATA names the folder holding mm5b/tok, STEP6R_SITE_RUNS the
runs root; --ckpt and --init-from are refused, so G1's check runs.

    python consistency_step6_readrfs.py selftest | readcheck | layout                (.venv, CPU)
    python consistency_step6_readrfs.py weights --models r42 r43                     (.venv, CPU)
    python consistency_step6_readrfs.py gen --model r42 --path dir3 --expect-gpu A100 --precision bf16 --batch 256
    python consistency_step6_readrfs.py decode --model floor|r42|s5_42 [--path dir3] --expect-gpu "TITAN V"   (a2seg)
    python consistency_step6_readrfs.py read                                          (.venv, CPU)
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
READ6 = STEP6 / "read"                                   # 6.4's records: labels, S''s codes and maps (read only)
CEIL12 = Path("/data/enric/reports/paper_c/mm5b/ceiling.json")         # 1.2's ceiling, decoded on the TITAN V
SITE = bool(os.environ.get("STEP6R_SITE_DATA"))
OUT = Path(os.environ.get("STEP6R_READ_OUT", str(STEP6 / "readrfs")))
ROOT5 = Path(os.environ.get("STEP6R_SITE_DATA", "/data/enric/data/mm5b_r5"))
RUNS = Path(os.environ.get("STEP6R_SITE_RUNS", "/data/enric/runs/pretrain"))
BASE_REL = "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"           # N6's map base: S''s and S''''s start
#: S''''s runs (step6/s5rfs's kit)
R_RUNS = {42: "a2_seg/mm5brfs_s42_20261222_0053", 43: "a2_seg/mm5brfs_s43_20261222_0053"}
RS, SP = ("r42", "r43"), ("s5_42", "s5_43")
N_CROPS = 3389
DECODE_GPU = "NVIDIA TITAN V"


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
    C.ROOT, C.TOK, C.RUNS = ROOT5, ROOT5 / "mm5b" / "tok", RUNS
    base = RUNS / BASE_REL
    models = {}
    for s, tag in zip((42, 43), RS):
        run = RUNS / R_RUNS[s]
        models[tag] = {"kind": "lora", "config": "eo_seg/mm5b_s5_rfs", "seed": s, "run": run,
                       "ckpt": C.selected_save(run), "init_from": base}
    for tag in SP:                                       # S': G1's control; its codes are 6.4's
        models[tag] = dict(C.MODELS[tag], init_from=base)
    C.MODELS = models
    C.CONTROL_OF = {"r42": "s5_42", "r43": "s5_43"}
    C.MODEL_PATHS = {t: C.DIR_PATHS for t in models}
    C.SPRIME, C.SPEC = RS, SP                            # gap_read's groups "sprime" and "s": renamed in the read
    C.CROPS = ("all",)
    C.CPU_GATES = ("P1",)                                # P3 and P4 test 6.4's code, unchanged (6.4's records)
    C.code_sha = code_sha
    C.fork_commit = head_commit if SITE else C.fork_commit
    return C


# ================================================================================================== S''s codes, linked
def link_sprime_codes() -> dict:
    """OUT/gen/s5_4x -> 6.4's read/gen/s5_4x (read only): S''s P-dir codes are 6.4's, decoded again here on the TITAN V.
    Refuses a link that names anything else, and a unit 6.4 did not complete."""
    out = {}
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    for tag in SP:
        src, dst = READ6 / "gen" / tag, OUT / "gen" / tag
        if dst.is_symlink():
            if Path(os.readlink(dst)) != src:
                raise SystemExit(f"{dst} links to {os.readlink(dst)}, not 6.4's {src}")
        elif dst.exists():
            raise SystemExit(f"{dst} exists and is not 6.4's codes: S''s codes are never generated here")
        else:
            dst.symlink_to(src)
        for p in ("dir1", "dir2", "dir3"):
            m = json.loads((src / p / "metadata.json").read_text())
            if not (m.get("complete") and m.get("cache_ok")):
                raise SystemExit(f"{src / p}: 6.4 did not complete it")
        out[tag] = str(src)
    return out


# ================================================================================================== decoding (a2seg)
def cmd_floor(C, a) -> int:
    """G3v: the floor (the stored true codes) decoded on the TITAN V; its in_60 mIoU equals 1.2's TITAN V ceiling within
    0.001 per level (6.4's G3 on 1.2's own card). Control: the floor one crop over reads below 0.5. Beside: its
    pixel agreement with 6.4's Titan X floor."""
    import torch
    import mm5b_root as MR
    from eo.maps import frozen
    from eo.maps import scoring as SC
    dev, gpu = C.device(a)
    if gpu != DECODE_GPU:
        raise SystemExit(f"E2 decodes on the {DECODE_GPU} only, not {gpu}")
    tok = frozen.load(MR.ARM_12, "cuda")
    rule = tok.frozen["rule"]
    asg = {lv: C.MC.palette_assign(f"L{lv}") for lv in C.LEVELS}
    views = C.test_views()
    pos = C.positions(False, views)
    md = OUT / "maps" / "floor"
    md.mkdir(parents=True, exist_ok=True)
    truth = {lv: np.load(READ6 / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in C.LEVELS}
    ceil = json.loads(CEIL12.read_text())
    r60 = np.flatnonzero(views.in_60.to_numpy()[pos])
    t0 = time.time()
    g3 = {}
    for lv in C.LEVELS:
        codes = np.asarray(np.load(C.TOK / f"MAP_b4375_224_L{lv}" / "tokens.npy", mmap_mode="r")[views.view.values[pos]])
        maps = np.zeros((len(codes), 224, 224), np.uint8)
        for s in range(0, len(codes), 32):
            maps[s:s + 32] = MR.decode_chunk(tok, codes[s:s + 32], asg[lv], rule).to(torch.uint8).cpu().numpy()
        if maps.min() < 1 or maps.max() > C.NCLS[lv]:
            raise SystemExit(f"L{lv}: decoded classes outside 1..{C.NCLS[lv]}")
        np.save(md / f"L{lv}.npy", maps)

        def score(pred, rows):
            conf = SC.Confusion(C.NCLS[lv] + 1, 0, "cpu")
            conf.update(torch.as_tensor(np.asarray(truth[lv][pos[rows]]).astype(np.int64)),
                        torch.as_tensor(pred[rows].astype(np.int64)))
            return conf.result()["mIoU"]
        mi, ctl = score(maps, r60), score(np.roll(maps, 1, axis=0), r60)
        want = ceil["levels"][f"L{lv}"]["universal"]["ceiling"]
        f64 = np.load(READ6 / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")
        agree = float(np.mean(np.asarray(f64) == maps))
        g3[str(lv)] = {"miou_in60": mi, "ceiling_1_2_titan_v": want, "diff": mi - want, "control_next_crop": ctl,
                       "miou_all": score(maps, np.arange(len(pos))),
                       "pixels_equal_6_4_titan_x_floor": agree,
                       "ok": bool(abs(mi - want) <= 0.001 and ctl < 0.5)}
        print(f"G3v L{lv}: in_60 mIoU {mi:.6f} vs 1.2's {want:.6f}, control {ctl:.3f}; "
              f"pixels equal to 6.4's Titan X floor {agree:.6f}", flush=True)
    rec = {"when": C.now(), "gpu": gpu, "tokenizer": frozen.record(MR.ARM_12), "code_sha256": code_sha(),
           "levels": g3, "seconds": time.time() - t0}
    rec["ok"] = bool(all(v["ok"] for v in g3.values()))
    C.dump(OUT / "gate" / "G3v.json", rec)
    return 0 if rec["ok"] else 1


def cmd_decode(C, a) -> int:
    if a.model == "floor":
        return cmd_floor(C, a)
    _, gpu = C.device(a)
    if gpu != DECODE_GPU:
        raise SystemExit(f"E2 decodes on the {DECODE_GPU} only, not {gpu}")
    if a.model in SP:
        link_sprime_codes()
    return C.cmd_decode(a)


# ================================================================================================== the read (CPU)
RENAME = {"sprime": "rfs", "s": "sprime"}


def rename_gap(gap: dict) -> dict:
    """gap_read's groups under this read's names: its "sprime" is S''', its "s" is S'."""
    out = dict(gap)
    out["means"] = {RENAME[k]: v for k, v in gap["means"].items()}
    out["class_iou"] = {RENAME.get(k, k): v for k, v in gap["class_iou"].items()}
    out["rfs_minus_sprime"] = out.pop("sprime_minus_s")
    return out


def read_core(C, tags: list, maps_of, floor_dir: Path, shift_dir3: bool = False):
    """6.4's read_model for each model on 6.4's 3,389 crops against one floor. maps_of(tag) -> {path: {lv: array}}."""
    views = C.test_views()
    pos = C.positions(False, views)
    scene, names = C.scene_index(views, pos)
    S = len(names)
    truth = {lv: np.asarray(np.load(READ6 / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos]) for lv in C.LEVELS}
    lab = truth[3] > 0
    fb = json.loads((READ6 / "labels" / "children.json").read_text())["fallback_child"]
    fallback = {int(k_): np.asarray(v_, np.uint8) for k_, v_ in fb.items()}
    sig0, sig1 = C.derangement(len(pos), 0), C.derangement(len(pos), 1)
    W = C.boot_weights(S)
    floor = {lv: np.asarray(np.load(floor_dir / f"L{lv}.npy", mmap_mode="r")[pos]) for lv in C.LEVELS}
    fr = C.floor_read(floor, truth, lab, scene, S, sig0, sig1, W)
    fcc = {"point": fr.pop("cc_point"), "reps": fr.pop("cc_reps")}
    res, cms = {}, {}
    for tag in tags:
        maps = {p: {lv: C.Rows(arr, pos) for lv, arr in d.items()} for p, d in maps_of(tag).items()}
        if shift_dir3:
            maps["dir3"][3] = C.Rows(maps["dir3"][3].arr, np.roll(pos, 1))
        keep = {}
        t0 = time.time()
        r = C.read_model(maps, truth, lab, scene, S, sig0, sig1, floor, fallback, W, fcc, keep)
        r["seconds"] = time.time() - t0
        res[tag], cms[tag] = r, keep
        print(f"{tag}: read in {r['seconds']:.0f} s", flush=True)
    return res, cms, fr, W, names


def dir_maps(d: Path) -> dict:
    return {f"dir{lv}": {lv: np.load(d / f"dir{lv}_L{lv}.npy", mmap_mode="r")} for lv in (1, 2, 3)}


def cmd_readcheck(C, a) -> int:
    """P5r: this file's read of 6.4's stored S' maps (Titan X) against 6.4's floor reproduces 6.4's read_all (every
    confusion; every mIoU with its interval). Control: dir3's draws one crop over change them."""
    ref = json.loads((READ6 / "read_all.json").read_text())
    rcm = np.load(READ6 / "read_all_cms.npz")
    m64 = lambda t: dir_maps(READ6 / "maps" / t)  # noqa: E731
    res, cms, _, W, names = read_core(C, list(SP), m64, READ6 / "maps" / "floor")
    if names != ref["scene_order"]:
        raise SystemExit("the scene order is not 6.4's")
    gap = C.gap_read(cms, W)
    rec = {"when": C.now(), "code_sha256": code_sha(), "models": {}}
    ok = True
    for tag in SP:
        cm_eq = {k: bool(np.array_equal(v, rcm[f"{tag}__{k}"])) for k, v in cms[tag].items()}
        st_eq = {f"{n}_{lv}": gap["models"][tag][n][str(lv)] == ref["gap"]["models"][tag][n][str(lv)]
                 for n in C.GAP_NAMES for lv in C.LEVELS}
        mi_eq = {f"dir_{lv}": res[tag]["miou"]["dir"][str(lv)] == ref["models"][tag]["miou"]["dir"][str(lv)]
                 for lv in C.LEVELS}
        rec["models"][tag] = {"cms_equal": cm_eq, "gap_stats_equal": st_eq, "read_model_dir_miou_equal": mi_eq}
        ok &= all(cm_eq.values()) and all(st_eq.values()) and all(mi_eq.values()) and len(cm_eq) == 9
    _, cms_c, _, W_c, _ = read_core(C, ["s5_42"], m64, READ6 / "maps" / "floor", shift_dir3=True)
    gap_c = C.gap_read(cms_c, W_c)
    moved = abs(gap_c["models"]["s5_42"]["dir"]["3"]["point"] - ref["gap"]["models"]["s5_42"]["dir"]["3"]["point"])
    rec["control"] = {"dir3_shifted_one_crop_L3_miou_moves_points": 100 * moved, "fires": bool(moved > 1e-3)}
    rec["ok"] = bool(ok and rec["control"]["fires"])
    C.dump(OUT / "gate" / "P5r.json", rec)
    print(json.dumps({"ok": rec["ok"], "control": rec["control"],
                      "models": {t: {k: all(v.values()) for k, v in r.items()} for t, r in rec["models"].items()}}))
    return 0 if rec["ok"] else 1


def cmd_selftest(C, a) -> int:
    """T: the group renaming (planted), the model table, S''s codes linked read-only (control: a wrong link refused)."""
    t = {}
    g = {"means": {"sprime": 1, "s": 2}, "class_iou": {"r42": 0, "sprime": 1, "s": 2}, "sprime_minus_s": 3, "models": 4}
    r = rename_gap(g)
    t["rename"] = bool(r["means"] == {"rfs": 1, "sprime": 2} and r["class_iou"] == {"r42": 0, "rfs": 1, "sprime": 2}
                       and r["rfs_minus_sprime"] == 3 and "sprime_minus_s" not in r)
    M = C.MODELS
    t["models"] = bool(set(M) == set(RS) | set(SP)
                       and all(M[x]["config"] == "eo_seg/mm5b_s5_rfs" for x in RS)
                       and all(M[x]["config"] == "eo_seg/mm5b_s5" for x in SP)
                       and all(M[x]["ckpt"] is not None and Path(M[x]["ckpt"]).is_dir() for x in M)
                       and all(json.loads((Path(M[x]["run"]) / "train_done.json").read_text()).get("repeat") == "rfs"
                               for x in RS)
                       and [M[x]["seed"] for x in RS] == [42, 43]
                       and C.CONTROL_OF == {"r42": "s5_42", "r43": "s5_43"})
    t["ckpts"] = {x: str(M[x]["ckpt"]) for x in M}
    t["root_is_6_4s"] = bool(C.TOK == Path("/data/enric/data/mm5b_r5/mm5b/tok") and len(C.test_views()) == N_CROPS)
    t["links"] = link_sprime_codes()
    bad = OUT / "gen" / "_control_link"
    if bad.is_symlink():
        bad.unlink()
    bad.symlink_to(READ6 / "gen" / "s5_43")
    try:
        fake = OUT / "gen" / "s5_42"
        real = Path(os.readlink(fake))
        fake.unlink()
        fake.symlink_to(READ6 / "gen" / "s5_43")
        try:
            link_sprime_codes()
            t["link_control_fires"] = False
        except SystemExit:
            t["link_control_fires"] = True
    finally:
        fake.unlink()
        fake.symlink_to(real)
        bad.unlink()
    t["links_restored"] = bool(Path(os.readlink(OUT / "gen" / "s5_42")) == READ6 / "gen" / "s5_42")
    ok = all(v for k, v in t.items() if isinstance(v, bool))
    rec = {"when": C.now(), "code_sha256": code_sha(), "tests": t, "ok": bool(ok)}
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
    for name in ("P1", "P5r", "T", "G3v"):
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed on this version ({OUT}/gate/{name}.json)")
    for tag in RS:
        if not C.g1_ok(tag):
            raise SystemExit(f"gate G1 has not passed for {tag} on this version")
    link_sprime_codes()
    tags = list(RS) + list(SP)
    md = OUT / "maps"
    metas, decs = {}, {}
    for tag in tags:
        if not all((md / tag / f"dir{lv}_L{lv}.npy").exists() for lv in C.LEVELS):
            raise SystemExit(f"{tag}: not decoded")
        metas[tag] = {p: json.loads((OUT / "gen" / tag / p / "metadata.json").read_text()) for p in C.DIR_PATHS}
        decs[tag] = {p: json.loads((md / tag / f"decode_{p}.json").read_text()) for p in C.DIR_PATHS}
        if any(d["gpu"] != DECODE_GPU for d in decs[tag].values()):
            raise SystemExit(f"{tag}: a path was decoded on another card than the {DECODE_GPU}")
        if any(d["code_sha256"] != code_sha() for d in decs[tag].values()):
            raise SystemExit(f"{tag}: a path was decoded by another version of this file")
        if len({(m["precision"], m["gpu"], m["batch"]) for m in metas[tag].values()}) != 1:
            raise SystemExit(f"{tag}: its paths were generated at different precisions, cards or batches")
    g1 = json.loads((OUT / "gate" / "G1.json").read_text())["models"]
    for t in RS:
        if any(m["weights_sha256"] != g1[t]["weights_sha256"] for m in metas[t].values()):
            raise SystemExit(f"{t}: a path was generated from weights other than gate G1's")
    gens = {(m["precision"], m["gpu"], m["batch"]) for t in tags for m in metas[t].values()}
    res, cms, fr, W, names = read_core(C, tags, lambda t: dir_maps(md / t), md / "floor")
    ref = json.loads((READ6 / "read_all.json").read_text())
    if names != ref["scene_order"]:
        raise SystemExit("the scene order is not 6.4's: the resampling would not be one with 6.4's")
    gap = rename_gap(C.gap_read(cms, W))
    # beside: S''s maps decoded on the two cards, and 6.4's Titan X numbers
    cross = {}
    for tag in SP:
        eq = {}
        for lv in C.LEVELS:
            a_, b_ = (np.load(md / tag / f"dir{lv}_L{lv}.npy", mmap_mode="r"),
                      np.load(READ6 / "maps" / tag / f"dir{lv}_L{lv}.npy", mmap_mode="r"))
            eq[str(lv)] = float(np.mean([np.mean(np.asarray(a_[i:i + 256]) == np.asarray(b_[i:i + 256]))
                                         for i in range(0, N_CROPS, 256)]))
        cross[tag] = {"pixels_equal_titan_v_vs_6_4_titan_x": eq,
                      "dir_miou_6_4_titan_x": {lv: ref["gap"]["models"][tag]["dir"][str(lv)]["point"]
                                               for lv in C.LEVELS}}
    for tag in tags:
        res[tag]["generation"] = {p: {k: m[k] for k in ("precision", "gpu", "weights_sha256", "batch")}
                                  for p, m in metas[tag].items()}
    out = {"when": C.now(), "code_sha256": code_sha(), "crops": N_CROPS, "scenes": len(names), "scene_order": names,
           "boot": C.BOOT, "decode_gpu": DECODE_GPU, "generation_settings": sorted(map(list, gens)),
           "floor": fr, "models": res, "gap": gap, "sprime_cross_card": cross,
           "controls_ok": bool(fr["controls"]["ok"] and all(res[t]["control_sigma1_dir"]["ok"] for t in tags))}
    d = out["gap"]["rfs_minus_sprime"]["dir"]["3"]
    out["rule"] = {"rfs_minus_sprime_dir_L3": d, "e2_helps": bool(d["ci"][0] > 0),
                   "text": "E2 helps if S''' - S' at L3 (P-dir) has its 95% interval above 0; level otherwise"}
    C.dump(OUT / "read.json", out)
    np.savez(OUT / "read_cms.npz", W_sha256=np.array(hashlib.sha256(W.tobytes()).hexdigest()),
             **{f"{t}__{k}": v for t, keep in cms.items() for k, v in keep.items()})
    write_md(C, OUT / "read.md", out)
    print(f"read: {OUT / 'read.md'}", flush=True)
    return 0


def write_md(C, path: Path, r: dict) -> None:
    g = r["gap"]
    pt = lambda s: f"{100 * s['point']:.2f} [{100 * s['ci'][0]:.2f}, {100 * s['ci'][1]:.2f}]"  # noqa: E731
    L = [f"# E2: S''' (repeat-factor sampling) against S' (P-dir; {r['crops']} crops, {r['scenes']} scenes)", "",
         f"code {r['code_sha256'][:8]}, {r['when']}; every map decoded on the {r['decode_gpu']}; generation "
         f"{r['generation_settings']}; controls ok: {r['controls_ok']}", "",
         "| decision | level | S''' s42 | S''' s43 | S' s42 | S' s43 | S''' mean | S' mean | S''' - S' |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in C.GAP_NAMES:
        for lv in C.LEVELS:
            m = [pt(g["models"][t][n][str(lv)]) for t in list(RS) + list(SP)]
            L.append(f"| {n} | L{lv} | " + " | ".join(m) + f" | {pt(g['means']['rfs'][n][str(lv)])} | "
                     f"{pt(g['means']['sprime'][n][str(lv)])} | {pt(g['rfs_minus_sprime'][n][str(lv)])} |")
    L += ["", f"Rule (P-dir, L3): {pt(r['rule']['rfs_minus_sprime_dir_L3'])}: "
          f"{'E2 helps' if r['rule']['e2_helps'] else 'level'}.", "",
          "HieraRS published (L1 / L2 / L3): " + "; ".join(f"{k} {v}" for k, v in g["hierars_published"].items()), "",
          "S' across cards (P-dir maps, TITAN V here against 6.4's Titan X): " + "; ".join(
              f"{t}: pixels equal " + ", ".join(f"L{lv} {v:.6f}" for lv, v in c["pixels_equal_titan_v_vs_6_4_titan_x"].items())
              + "; 6.4's mIoU " + ", ".join(f"L{lv} {100 * v:.2f}" for lv, v in c["dir_miou_6_4_titan_x"].items())
              for t, c in r["sprime_cross_card"].items()), "",
          "## Class IoU, P-dir, seed means (S''' / S')", ""]
    for lv in C.LEVELS:
        a, b = g["class_iou"]["rfs"]["dir"][str(lv)], g["class_iou"]["sprime"]["dir"][str(lv)]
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
    w.add_argument("--models", nargs="+", default=list(RS), choices=list(RS))
    g = sp.add_parser("gen")
    g.add_argument("--model", required=True, choices=list(RS))
    g.add_argument("--path", required=True, choices=("dir1", "dir2", "dir3"))
    g.add_argument("--expect-gpu", required=True)
    g.add_argument("--precision", required=True, choices=("fp32", "bf16"))
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--max-minutes", type=float, default=0.0)
    g.add_argument("--smoke", action="store_true")
    d = sp.add_parser("decode")
    d.add_argument("--model", required=True, choices=list(RS) + list(SP) + ["floor"])
    d.add_argument("--path", choices=("dir1", "dir2", "dir3"))
    d.add_argument("--expect-gpu", required=True)
    d.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if SITE and a.cmd != "gen":
        raise SystemExit("only `gen` runs on a site")
    if a.cmd == "decode" and a.smoke:
        raise SystemExit("E2's decode has no smoke")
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
