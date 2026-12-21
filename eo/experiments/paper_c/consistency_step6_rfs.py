#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.7's E2: repeat-factor sampling, its root file and its gate.
Plan: docs/plans/paper_c_mm5b_accuracy.md, E2 (rule fixed 20 Dec 13:23; Enric's go "Run E2", 21 Dec). The sampling
itself is eo/data/mm5b_dataset.py's (module docstring, REPEAT-FACTOR SAMPLING), opt-in by `seg.repeat: rfs`.

    a2seg  python consistency_step6_rfs.py classes          # <5% root>/mm5b/tok/RFS_L3: L3 presence per train crop
    .venv  python consistency_step6_rfs.py gate             # Q1-Q5 (CPU)
    .venv  python consistency_step6_rfs.py digest --tree T  # (Q1's worker: one tree's digests)

classes  The 10,116 training crops at k = 0 (E2's precheck's rows), their L3 labels through mm5b_root.label_crops, each
         class's pixels per crop (px.npy) and presence at >= 64 px (present.npy), with the crop ids (samples.npy).
         Checks: the pixels sum to 6.2's classes.json counts (05/train/L3) (control: one crop left out differs); the
         presence shares equal E2's precheck's f_c exactly (control: at >= 65 px they differ); the crops are the root's
         train crops, each once.
Q1  No other run moves (consistency_step6_void.py's G1, extended): S (eo_seg/mm5b_s) at seeds 42 and 43 through
    seg_dataset.build (first 64 examples of draw epochs 0 and 1) and its selection set; H-full's MM-5B stream as
    thread1_mix builds it (spec_from_cfg, max_length None); H-full's recorded data settings and schedule (thread1_mix.plan
    of eo_consistency/hfull and its CPU smoke); a Thread 1 mixture's map micro-batches (the CPU smoke's task streams,
    the first 8 of each); S' (eo_seg/mm5b_s5, the void rule, the 5% root) at seeds 42 and 43 (epochs 0 and 1) and its
    selection set; step 7's test set, prompts, sequences and positions. Each by SHA-256 under HEAD's code (a `git
    archive` of HEAD) and under this tree. Control: a planted change to the default path (one label of each example set
    to -100 in this tree's digest) is caught.
Q2  Refusals, each with its control: spec_from_cfg refuses seg.repeat rfs without repeat_ok (build applies it, and
    thread1_mix calls spec_from_cfg without it); seg.repeat_t with repeat none; rfs on the selection role (build's
    selection set under rfs equals S''s); a root without RFS_L3 (the 60% root; the 5% root builds); format_of_view
    under rfs (the default answers).
Q3  The sampling, over 400 draw epochs of S''s config at seed 42 under rfs: every epoch's length is epoch_size; each
    crop appears at most ceil(r) times an epoch, and fewer than floor(r) times only where the cut to whole batches drops
    it; each crop's mean count per epoch matches r (scaled by the cut) within |z| < 5.5 over all crops, and each class's
    effective pixels within 1% (control: a planted sampler that rounds every r up fails both); r and r_c equal E2's
    precheck's (t = 0.1) to 1e-9; the views of epochs 0-2 belong to their crops, a first occurrence's view is
    SegDataset's draw, and a repeat's view equals its first occurrence's at about the chance rate 1/8 (control: a repeat
    keyed as its first occurrence equals it always); t = 1e-6 serves each crop once; two builds agree and another seed
    differs.
Q4  The schedule: eo_seg/mm5b_s5_rfs composes to S''s config but for seg.repeat and the schedule's six step counts, and
    those are S''s epochs at the rfs epoch (eval = save = warmup = one epoch, 50 epochs, the last 10 decaying). Control:
    S''s own counts differ from the rfs epoch's.
Q5  The training path: S''s config under rfs through seg_dataset.build serves the closed five keys at max_length for the
    first 64 examples of draw epochs 0 and 1, and the mix's slots split each epoch exactly by the largest remainder.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GIT_REPO = Path(os.environ.get("STEP6_GIT_REPO", str(REPO)))
ROOT5 = Path("/data/enric/data/mm5b_r5")                  # holds mm5b/tok: the 5% root
TOK5 = ROOT5 / "mm5b" / "tok"
ROOT60 = Path("/data/enric/data")                         # the 60% root (read only)
STEP6 = Path("/data/enric/reports/paper_c/consistency/step6")
OUT = STEP6 / "rfs"
E2PRE = STEP6 / "explore" / "e2pre.json"
CLASSES = STEP6 / "root" / "classes.json"
CFG_S, CFG_SP, CFG_RFS = "eo_seg/mm5b_s", "eo_seg/mm5b_s5", "eo_seg/mm5b_s5_rfs"
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
N = 64
EPOCHS = 400


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp() -> dict:
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "code_sha256": sha_file(Path(__file__).resolve())}


# ------------------------------------------------------------------------------------------------- classes (a2seg)
def cmd_classes(a) -> int:
    sys.path.insert(0, str(HERE))
    import consistency_step6_root as R6
    import mm5b_root as MR
    import pandas as pd
    import importlib
    M5 = None
    with contextlib.suppress(Exception):
        sys.path.insert(0, str(REPO))
        M5 = importlib.import_module("eo.data.mm5b_dataset")
    assert R6.TOK == TOK5, (R6.TOK, TOK5)
    v = pd.read_parquet(TOK5 / "views.parquet")
    rows = v[(v.split == "train") & (v.k == 0)].sort_values(["scene", "view"]).reset_index(drop=True)
    labs = MR.label_crops(rows, "L3", MR.Scenes())
    n = 18
    px = np.stack([np.bincount(lab.ravel(), minlength=n + 1)[1:] for lab in labs]).astype(np.int64)
    want = np.asarray(json.loads(CLASSES.read_text())["counts"]["05/train/L3"][1:], np.int64)
    e2 = json.loads(E2PRE.read_text())
    present = px >= 64
    samples = rows.sample_idx.to_numpy(np.int64)
    train_samples = np.unique(v[v.split == "train"].sample_idx.to_numpy(np.int64))
    chk = {
        "px_sum_equals_classes_json": bool(np.array_equal(px.sum(0), want)),
        "control_one_crop_left_out_differs": not bool(np.array_equal(px[1:].sum(0), want)),
        "f_c_equals_e2pre": bool(np.array_equal(present.mean(0), np.asarray(e2["f_c"], np.float64))),
        "control_65px_differs": not bool(np.array_equal((px >= 65).mean(0), np.asarray(e2["f_c"], np.float64))),
        "crops_are_the_train_crops_once": bool(len(np.unique(samples)) == len(samples)
                                               and np.array_equal(np.sort(samples), train_samples)),
        "rfs_constants_agree": M5 is None or (int(M5.RFS_MIN_PX) == 64 and int(M5.RFS_CLASSES) == n),
    }
    ok = all(chk.values())
    rec = {**stamp(), "rows": int(len(rows)), "checks": chk, "ok": ok}
    print(json.dumps(rec, indent=1))
    if not ok:
        print("classes: a check failed; nothing written", file=sys.stderr)
        return 1
    d = TOK5 / "RFS_L3"
    meta = {"task": "mm5b", "level": "L3", "min_px": 64, "split": "train", "k": 0, "n_crops": int(len(rows)),
            "n_classes": n, "made_by": "eo/experiments/paper_c/consistency_step6_rfs.py classes",
            "code_sha256": rec["code_sha256"], "when": rec["when"], "checks": chk}
    arrays = {"samples.npy": samples, "present.npy": present, "px.npy": px}
    if d.exists():                                            # never replaced: equal or refused
        same = all(np.array_equal(np.load(d / k), x) for k, x in arrays.items())
        print(f"{d} exists; its arrays are {'equal' if same else 'DIFFERENT'}: not replaced")
        return 0 if same else 1
    tmp = d.with_name("RFS_L3.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for k, x in arrays.items():
        np.save(tmp / k, x)
    (tmp / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    tmp.rename(d)
    print(f"wrote {d}: {len(rows)} crops; files " + ", ".join(f"{k} {sha_file(d / k)[:12]}" for k in
                                                                   list(arrays) + ["metadata.json"]))
    return 0


# ------------------------------------------------------------------------------------------------- Q1's worker
def _sha(t) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()


def _example_digest(ex: dict) -> str:
    keys = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
    if set(ex) != set(keys):
        raise RuntimeError(f"the example's keys are {sorted(ex)}, not the closed five")
    return hashlib.sha256("".join(_sha(ex[k]) for k in keys).encode()).hexdigest()


def cmd_digest(a) -> int:
    tree = Path(a.tree).resolve()
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    from eo.data import mm5b_dataset as M5, seg_dataset as SD, thread1_mix as TM
    assert Path(M5.__file__).resolve().is_relative_to(tree), M5.__file__
    out = {}
    plant = bool(a.plant)

    def one(ex):
        if plant:                                      # one target of the example (or micro-batch) removed
            lab = ex["labels"].clone()
            flat = lab.view(-1)
            flat[int((flat != -100).nonzero()[0, 0])] = -100
            ex = {**ex, "labels": lab}
        return _example_digest(ex)

    def dig(ds, idx, epoch=None):
        h = hashlib.sha256()
        if epoch is not None:
            ds.set_draw_epoch(epoch)
        for i in idx:
            h.update(one(ds[i]).encode())
        return h.hexdigest()

    with contextlib.redirect_stdout(sys.stderr):
        from util.env import load_dotenv
        load_dotenv()
        os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
        for name in ("eo_consistency/hfull", "eo_consistency/hfull_cpu_smoke"):
            p = TM.plan(TM.compose(name, []))
            h = hashlib.sha256(json.dumps(p.settings, sort_keys=True).encode())
            h.update(p.schedule.codes.tobytes())
            h.update(p.schedule.ordinals.tobytes())
            out[f"{name} settings+schedule"] = h.hexdigest()
            if name.endswith("smoke"):
                for s, st in sorted(p.task_streams.items()):
                    if isinstance(st, TM.SegStream):
                        h = hashlib.sha256()
                        for m in range(min(8, st.total)):
                            mb = st.microbatch(m)
                            h.update(one(mb).encode())
                        out[f"{name} map stream {s} micro-batches 0-7"] = h.hexdigest()
        for seed in (42, 43):
            cfg = TM.compose(CFG_S, [f"seed={seed}"])
            tr = SD.build(cfg, "train")
            for e in (0, 1):
                out[f"S s{seed} train epoch {e}"] = dig(tr, range(N), e)
            hf = M5.MM5BDataset(M5.spec_from_cfg(cfg, "train"), max_length=None, seed=seed,
                                batch=int(cfg.get("total_batch_size") or 1))
            for e in (0, 1):
                out[f"H-full stream s{seed} epoch {e}"] = dig(hf, range(N), e)
            cp = TM.compose(CFG_SP, [f"seed={seed}"])
            tp = SD.build(cp, "train")
            for e in (0, 1):
                out[f"S' s{seed} train epoch {e}"] = dig(tp, range(N), e)
        out["S selection set"] = dig(SD.build(TM.compose(CFG_S, ["seed=42"]), "eval"), range(N))
        out["S' selection set"] = dig(SD.build(TM.compose(CFG_SP, ["seed=42"]), "eval"), range(N))
        from eo.data import map_vocab as MV
        lay = MV.for_total(85680)
        sp = M5.MM5BSpec(split="test", root=ROOT60, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix")
        ts = M5.MM5BDataset(sp, max_length=M5.length_of("123"), seed=42, allow_test=True)
        out["step 7 test set (mix)"] = dig(ts, range(N))
        h = hashlib.sha256()
        for v in ts.views.view.values[:N]:
            v = int(v)
            for fmt in ("1", "2", "3", "123", "321", "13"):
                h.update(_example_digest(ts.sequence(v, fmt=fmt)).encode())
                ids, pos = ts.prompt(v, fmt=fmt)
                h.update((_sha(ids) + _sha(pos)).encode())
            g = {1: np.asarray(ts.maps[1][v])}
            ids, pos = ts.prompt(v, fmt="13", given=g)
            h.update((_sha(ids) + _sha(pos)).encode())
            h.update(_example_digest(ts.sequence(v, fmt="123", given=g)).encode())
        for fmt, b in (("123", 0), ("123", 2), ("3", 0), ("21", 1)):
            h.update(_sha(ts.step_positions(fmt=fmt, block=b)).encode())
        out["step 7 prompts, sequences and positions"] = h.hexdigest()
    print("DIGESTS " + json.dumps(out))
    return 0


def digests(tree: Path, plant: bool = False) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "digest", "--tree", str(tree)] + (["--plant"] if plant else [])
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(tree), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("DIGESTS ")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"digest in {tree} failed: {r.stderr[-2500:]}")
    return json.loads(line[0][8:])


# ------------------------------------------------------------------------------------------------- the gate (.venv)
def refused(f) -> bool:
    try:
        f()
    except (ValueError, RuntimeError):
        return True
    return False


def rfs_counts(ds, epochs) -> np.ndarray:
    """(epochs, crops) each crop's count in each draw epoch."""
    pos = {int(s): i for i, s in enumerate(ds.samples)}
    out = np.zeros((len(epochs), len(ds.samples)), np.int64)
    for k, e in enumerate(epochs):
        samp = ds.order(e)
        np.add.at(out[k], np.fromiter((pos[int(s)] for s in samp), np.int64, len(samp)), 1)
    return out


def z_check(counts: np.ndarray, r: np.ndarray, scale: float) -> float:
    """The largest |z| of each crop's mean count per epoch against r * scale (Bernoulli extras; floor + p)."""
    frac = r - np.floor(r)
    q = 1.0 - scale                                    # the cut's drop rate per occurrence
    mean = counts.mean(0)
    sd = np.sqrt(np.maximum(frac * (1 - frac) + r * q * (1 - q), 1e-4) / counts.shape[0])
    return float(np.max(np.abs(mean - r * scale) / sd))


def cmd_gate(a) -> int:
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from eo.data import mm5b_dataset as M5, seg_dataset as SD, thread1_mix as TM
    from omegaconf import OmegaConf
    rec = {**stamp(), "plan": "6.7 E2, repeat-factor sampling (rule of 20 Dec 13:23; Enric's go 21 Dec)"}
    t0 = time.time()
    e2 = json.loads(E2PRE.read_text())
    # Q1
    if not a.skip_q1:
        with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
            head = Path(td) / "head"
            head.mkdir()
            subprocess.run(f"git -C {GIT_REPO} archive HEAD | tar -x -C {head}", shell=True, check=True)
            rec["head"] = subprocess.run(["git", "-C", str(GIT_REPO), "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip()
            shutil.copy2(REPO / ".env", head / ".env")
            old = digests(head)
        new = digests(REPO)
        planted = digests(REPO, plant=True)
        q1 = {"cases": sorted(old), "equal": {k: old[k] == new.get(k) for k in old},
              "control_planted_caught": all(planted[k] != old[k] for k in old
                                            if "settings" not in k and "prompts" not in k)}
        q1["passes"] = bool(all(q1["equal"].values()) and set(old) == set(new) and q1["control_planted_caught"])
        rec["Q1"] = q1
        print(f"Q1: {sum(q1['equal'].values())} of {len(q1['equal'])} cases equal HEAD's; planted caught "
              f"{q1['control_planted_caught']} ({time.time() - t0:.0f} s)", flush=True)
    with contextlib.redirect_stdout(sys.stderr):
        from util.env import load_dotenv
        load_dotenv()
        cfg = TM.compose(CFG_SP, ["seed=42"])
        cfg_r = TM.compose(CFG_SP, ["seed=42", "+seg.repeat=rfs"])
        cfg_rt = TM.compose(CFG_SP, ["seed=42", "+seg.repeat_t=0.1"])
        cfg_r60 = TM.compose(CFG_S, ["seed=42", "+seg.repeat=rfs"])
        ds_r = SD.build(cfg_r, "train")
        ds_d = SD.build(cfg, "train")
        ev_r, ev_d = SD.build(cfg_r, "eval"), SD.build(cfg, "eval")
    # Q2
    tm_src = Path(TM.__file__).read_text()
    q2 = {
        "spec_from_cfg_refuses_rfs": refused(lambda: M5.spec_from_cfg(cfg_r, "train")),
        "control_build_applies_rfs": ds_r.repeat_rule == "rfs",
        "thread1_mix_calls_spec_from_cfg_without_repeat_ok": ("M5.spec_from_cfg(" in tm_src and "repeat_ok" not in tm_src),
        "repeat_t_without_rfs_refused": refused(lambda: M5.repeat_of(cfg_rt)),
        "control_rfs_with_t_reads": M5.repeat_of(TM.compose(CFG_SP, ["+seg.repeat=rfs", "+seg.repeat_t=0.2"])) == ("rfs", 0.2),
        "rfs_on_selection_role_refused": refused(lambda: M5.MM5BDataset(ev_d.spec, max_length=ev_d.max_length,
                                                                        void=ev_d.void_rule, repeat="rfs")),
        "control_selection_set_under_rfs_cfg_is_sprimes": (ev_r.repeat_rule == "none" and len(ev_r) == len(ev_d)
                                                           and all(_example_digest(ev_r[i]) == _example_digest(ev_d[i])
                                                                   for i in range(N))),
        "root_without_rfs_refused": refused(lambda: SD.build(cfg_r60, "train")),
        "control_5pct_root_builds": ds_r.repeat_factor is not None,
        "format_of_view_refused_under_rfs": refused(lambda: ds_r.format_of_view(int(ds_r.view_at(0)))),
        "control_default_format_of_view": isinstance(ds_d.format_of_view(int(ds_d.view_at(0))), str),
    }
    q2["passes"] = all(q2.values())
    rec["Q2"] = q2
    print(f"Q2: {q2}", flush=True)
    # Q3
    t = e2["t"]["0.1"]
    r = ds_r.repeat_factor
    n_s = len(ds_r.samples)
    eps = list(range(EPOCHS))
    cnt = rfs_counts(ds_r, eps)
    lens = cnt.sum(1)
    S = float(r.sum())
    scale = ds_r.epoch_size / S                        # the cut's share of the expected multiset (exact: the cut is uniform)
    px = np.load(TOK5 / "RFS_L3" / "px.npy")
    smp = np.load(TOK5 / "RFS_L3" / "samples.npy")
    pxs = px[np.argsort(smp)]
    eff = (cnt.mean(0)[:, None] * pxs).sum(0) / scale
    eff_want = np.asarray(t["effective_px"], np.float64)
    rel = np.abs(eff - eff_want) / np.maximum(eff_want, 1)
    planted = np.tile(np.ceil(r).astype(np.int64), (EPOCHS, 1))
    eff_planted = (planted.mean(0)[:, None] * pxs).sum(0)
    under = (cnt < np.floor(r)[None]).sum(1)
    cut = int(np.floor(r).sum()) + int(np.ceil(S - np.floor(r).sum()))   # the multiset's longest: extras ceil
    z = z_check(cnt, r, scale)
    # views
    vw = {"in_crop": True, "first_is_draw": True, "rep_equal": 0, "rep_n": 0, "rep_equal_planted": 0}
    for e in (0, 1, 2):
        samp, occ = ds_r._rfs_epoch(e)
        for i in range(len(samp)):
            s, j = int(samp[i]), int(occ[i])
            v = ds_r.view_at(i, e)
            vw["in_crop"] &= v in set(ds_r._sample_views[s].tolist())
            if j == 0:
                vw["first_is_draw"] &= v == ds_r.draw_view(s, e)
            else:
                vw["rep_n"] += 1
                vw["rep_equal"] += int(v == ds_r.draw_view(s, e))
                vw["rep_equal_planted"] += int(ds_r.draw_view(s, e) == ds_r.draw_view(s, e))
    rate = vw["rep_equal"] / max(vw["rep_n"], 1)
    ds_tiny = M5.MM5BDataset(ds_r.spec, max_length=ds_r.max_length, seed=42, batch=ds_r.batch, void=ds_r.void_rule,
                             repeat="rfs", repeat_t=1e-6)
    tiny = rfs_counts(ds_tiny, [0, 1])
    ds_r2 = SD.build(cfg_r, "train")
    with contextlib.redirect_stdout(sys.stderr):
        ds_r43 = SD.build(TM.compose(CFG_SP, ["seed=43", "+seg.repeat=rfs"]), "train")
    q3 = {
        "epoch_size": int(ds_r.epoch_size), "steps_per_epoch": int(ds_r.epoch_size // ds_r.batch),
        "every_epoch_is_epoch_size": bool((lens == ds_r.epoch_size).all()),
        "at_most_ceil_r": bool((cnt <= np.ceil(r)[None]).all()),
        "under_floor_only_by_the_cut": bool((under <= cut - ds_r.epoch_size).all()),
        "cut_drops": int(cut - ds_r.epoch_size),
        "max_abs_z": z, "z_ok": bool(z < 5.5),
        "control_planted_ceil_z": z_check(planted, r, 1.0), "control_planted_ceil_fails": bool(z_check(planted, r, 1.0) >= 5.5),
        "class_effective_px_max_rel_dev": float(rel.max()), "class_effective_px_ok": bool(rel.max() < 0.01),
        "control_planted_ceil_class_dev": float((np.abs(eff_planted - eff_want) / np.maximum(eff_want, 1)).max()),
        "control_planted_ceil_class_fails": bool((np.abs(eff_planted - eff_want) / np.maximum(eff_want, 1)).max() >= 0.01),
        "r_mean_equals_e2pre_growth": bool(abs(float(r.mean()) - float(t["growth"])) < 1e-9),
        "r_c_equals_e2pre": bool(np.allclose(ds_r.repeat_class_factor, np.asarray(t["r_c"]), rtol=0, atol=1e-9)),
        "crops_repeated_equals_e2pre": int((r > 1).sum()) == int(t["crops_repeated"]),
        "views_in_crop": bool(vw["in_crop"]), "first_occurrence_is_segdatasets_draw": bool(vw["first_is_draw"]),
        "repeat_equals_first_rate": rate, "repeats_seen": int(vw["rep_n"]),
        "repeat_rate_near_chance": bool(0.04 < rate < 0.3),
        "control_keyed_as_first_rate": vw["rep_equal_planted"] / max(vw["rep_n"], 1),
        "t_tiny_each_crop_once": bool((tiny <= 1).all() and ds_tiny.epoch_size == ds_d.epoch_size),
        "two_builds_agree": bool(np.array_equal(ds_r.order(3), ds_r2.order(3))
                                 and np.array_equal(ds_r._rfs_epoch(3)[1], ds_r2._rfs_epoch(3)[1])),
        "another_seed_differs": not bool(np.array_equal(ds_r.order(3), ds_r43.order(3))),
        "growth": float(ds_r.epoch_size / n_s),
    }
    q3["passes"] = bool(q3["every_epoch_is_epoch_size"] and q3["at_most_ceil_r"] and q3["under_floor_only_by_the_cut"]
                        and q3["z_ok"] and q3["control_planted_ceil_fails"] and q3["class_effective_px_ok"]
                        and q3["control_planted_ceil_class_fails"] and q3["r_mean_equals_e2pre_growth"]
                        and q3["r_c_equals_e2pre"] and q3["crops_repeated_equals_e2pre"] and q3["views_in_crop"]
                        and q3["first_occurrence_is_segdatasets_draw"] and q3["repeat_rate_near_chance"]
                        and q3["control_keyed_as_first_rate"] == 1.0 and q3["t_tiny_each_crop_once"]
                        and q3["two_builds_agree"] and q3["another_seed_differs"])
    rec["Q3"] = q3
    print(f"Q3: {json.dumps(q3)}", flush=True)
    # Q4
    spe = int(ds_r.epoch_size // ds_r.batch)
    with contextlib.redirect_stdout(sys.stderr):
        c_rfs = OmegaConf.to_container(TM.compose(CFG_RFS, ["seed=42"]), resolve=True)
        c_sp = OmegaConf.to_container(TM.compose(CFG_SP, ["seed=42"]), resolve=True)

    def flat(d, p=""):
        o = {}
        for k, v in d.items():
            if isinstance(v, dict):
                o.update(flat(v, f"{p}{k}."))
            else:
                o[f"{p}{k}"] = v
        return o
    fr, fs = flat(c_rfs), flat(c_sp)
    diff = sorted(k for k in set(fr) | set(fs) if fr.get(k, "<absent>") != fs.get(k, "<absent>"))
    sched = ("num_train_steps", "stop_steps", "num_warmup_steps", "lr_scheduler_kwargs.num_decay_steps", "save_steps",
             "eval_steps")
    want = {"num_train_steps": 50 * spe, "stop_steps": 50 * spe, "num_warmup_steps": spe,
            "lr_scheduler_kwargs.num_decay_steps": 10 * spe, "save_steps": spe, "eval_steps": spe}
    q4 = {"steps_per_epoch": spe, "differing_keys": diff,
          "differs_only_in_repeat_and_schedule": set(diff) <= set(sched) | {"seg.repeat"} and "seg.repeat" in diff,
          "schedule": {k: fr.get(k) for k in sched}, "schedule_is_sprimes_in_rfs_epochs": all(fr.get(k) == v for k, v in want.items()),
          "plateau_stop_equal": fr.get("plateau_stop.enable") is True and all(
              fr.get(k) == fs.get(k) for k in fr if k.startswith("plateau_stop.")),
          "control_sprimes_counts_differ": any(fs.get(k) != v for k, v in want.items())}
    q4["passes"] = bool(q4["differs_only_in_repeat_and_schedule"] and q4["schedule_is_sprimes_in_rfs_epochs"]
                        and q4["plateau_stop_equal"] and q4["control_sprimes_counts_differ"])
    rec["Q4"] = q4
    print(f"Q4: {json.dumps(q4)}", flush=True)
    # Q5
    from eo.data.mm5b_dataset import SLOTS, apportion
    keys_ok, slots_ok = True, True
    for e in (0, 1):
        ds_r.set_draw_epoch(e)
        for i in range(N):
            ex = ds_r[i]
            keys_ok &= (set(ex) == {"input_ids", "attention_mask", "labels", "position_ids", "modality_ids"}
                        and all(int(x.shape[0]) == ds_r.max_length for x in ex.values()))
        names = [ds_r.slot_at(i, e) for i in range(ds_r.epoch_size)]
        want_n = apportion(ds_r.epoch_size, [s for _, _, s in SLOTS])
        slots_ok &= all(names.count(nm) == int(want_n[k]) for k, (nm, _, _) in enumerate(SLOTS))
    q5 = {"closed_five_at_max_length": bool(keys_ok), "mix_split_exact": bool(slots_ok)}
    q5["passes"] = all(q5.values())
    rec["Q5"] = q5
    print(f"Q5: {q5}", flush=True)
    rec["seconds"] = time.time() - t0
    rec["passes"] = bool((a.skip_q1 or rec["Q1"]["passes"]) and q2["passes"] and q3["passes"] and q4["passes"]
                         and q5["passes"])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("gate_noq1.json" if a.skip_q1 else "gate.json")
    f.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(f"{'PASS' if rec['passes'] else 'FAIL'}: {f} ({rec['seconds']:.0f} s)")
    return 0 if rec["passes"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("classes")
    g = sp.add_parser("gate")
    g.add_argument("--skip-q1", action="store_true", help="the CPU checks without the HEAD comparison (a dry run)")
    d = sp.add_parser("digest")
    d.add_argument("--tree", required=True)
    d.add_argument("--plant", action="store_true")
    a = p.parse_args()
    return {"classes": cmd_classes, "gate": cmd_gate, "digest": cmd_digest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
