#!/usr/bin/env python
"""Gate for A2 Step 7.0l (docs/plans/a2_segmentation.md, Step 7, "7.0l, does the temporal pilot add anything?"): the
overlays, the new control, the packed subset, the kit, the training path, the read and T6's script. Every check has a
control that fails it. `.venv`, CPU.

  Z41a  eo_seg/s70l_b4375_lo differs from s70j_b4375 in exactly seg.in_pinned (false); its training set holds the 255
        pinned-out patches in all four tile calendars, 224 examples an epoch at batch 32; its eval set is fold 4's 482.
        Control: a stray key.
  Z41b  shuffled_order on all 482 fold-4 views: the full sequence's seven groups (each date block with its own image),
        none in its own place, at the full sequence's positions, the map block and labels unchanged, the same on a
        second build, and an order drawn apart from shuffled_dates'. Controls: the identity order; images moved without
        their dates.
  Z41c  eo_seg/s70l_b4375_p0246 differs from s70j_b4375 in exactly seg.dates and max_length; it writes groups 0, 2, 4, 6
        with BO_MAP at 792, each group's tokens the full sequence's, each date's BO_S2L2A 792 / 594 / 396 / 198 before
        BO_MAP (PASTIS-7's offsets of dates 3 / 4 / 5 / 6, not their own). Control: the latest four keep PASTIS-7's own
        offsets, so "not their own" fails there.
  Z41d  the kit: the job scripts' data and base hashes equal the workstation's files; against stub RCP roots the cell
        takes the base and config from the run family (SD196 -> A2's base, T4-pilot -> the pilot's), runs 7.0l's lines
        on an S196 save (shuffled_order, the packed overlay, checkpoint-185) and the stack job finds SD196's save on A2's
        base; submit_p7l.sh and runner_p7l.sh map the kinds in their dry modes; code_p7l's staged files are HEAD plus
        this step's hunks, and build the same PASTIS sequences as the working tree. Controls: a moved base hash; an S196
        run without train_done.json, or naming another base; a family with the wrong config; S196's lines off lts4; a
        stack of a non-SD196 run; a staged line not in the working tree.
  Z41e  SD196 through pretrain.py on CPU, 2 steps from A2's base, and T4's overlay 2 steps (255 patches); the same 2
        steps from B1's base reproduce 7.0j's Z39p losses (14.8603, 12.7959). Control: the two bases' losses differ.
  Z41f  the read's rules: call_bar at 1.0 and 1.2; pair_means and drops_means on known cases; primary_label; S196 read
        against itself reads 0 on every measure. Controls: 1.1 with lo > 0 gains at 1.0, not at 1.2; an interval below 0
        is not a gain; drops_means changes sign when its arms swap.
  Z41h  (amendment, 2026-11-29 16:00, after the smoke's cell wrote its maps under <run>_lim8) with P7_LIMIT a smoke run
        (...smk_...) keeps its own map dirs, and a real run's save writes to <run>_lim<N>; each case is the other's control.
  Z41g  T6's script on 2 views on CPU: date 0's CE equal in `full` and `alone` (<= 1e-4), every group found by its tokens
        (the script raises otherwise), deterministic. Control: labels moved by one raise the CE by > 1 nat.
    python eo/scripts/verify_seg_p7l.py [--only Z41a,Z41b] [--out gate.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

from eo.data import seg_dataset as SD              # noqa: E402

RESULTS: list = []
ARM = "b4375_224"
A2SEG = Path("/data/enric/runs/pretrain/a2_seg")
B1_BASE = A2SEG / "base/b10cltrxnct_ext_map_nc_ckpt2960"
A2_BASE = A2SEG / "base/b10cltrxnc_ext_map_nc_ckpt33000"
OVERLAY, LO, PK = "eo_seg/s70j_b4375", "eo_seg/s70l_b4375_lo", "eo_seg/s70l_b4375_p0246"
CLI = ["learning_rate=3e-3", "seed=42"]
SEG = Path("/data/enric/data/geobench2")
TTA = Path("/data/enric/data/geobench2_tta")
KIT = Path("/data/enric/rcp_a2s4/s70l")
OUT = Path("/data/enric/reports/a2_seg/step70l")
TMP = OUT / "gate_tmp"
HEAD = "f6d2023d0748dfc87cde2cb95a425abb07697dac"
Z39P = [14.8603, 12.7959]
PACKED = {0: 792, 2: 594, 4: 396, 6: 198}         # PASTIS-7's offsets of dates 3, 4, 5, 6 (198 (7 - j))
S42 = "p7j196_s42_20261128_141935"


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _diff(a, b) -> set:
    return {k for k in set(a) | set(b) if (k in a) != (k in b) or a.get(k) != b.get(k)}


def _cfgflat(name, ov=()):
    from omegaconf import OmegaConf
    return _flat(OmegaConf.to_container(_compose(name, list(CLI) + list(ov)), resolve=False))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _calendars() -> dict:
    import pandas as pd
    i = pd.read_parquet(SEG / "pastis/tok/inputs.parquet")
    v = pd.read_parquet(SEG / "pastis/tok/views.parquet")
    p7 = i[i.frame.str.startswith("p7_")]
    cal = p7.pivot(index="view", columns="frame", values="date")
    cal = cal.apply(lambda r: "|".join(str(r[f"p7_{j}"]) for j in range(7)), axis=1)
    k0 = v[v.k == 0].set_index("view")
    return {int(k0.loc[vw, "sample_idx"]): c for vw, c in cal.items() if vw in k0.index}


# ------------------------------------------------------------------ Z41a
def z41a() -> None:
    a, g = _cfgflat(OVERLAY), _cfgflat(LO)
    d = _diff(a, g)
    cfg = _compose(LO, CLI)
    tr = SD.build(cfg, "train")
    ev = SD.build(cfg, "eval")
    samples = sorted(set(int(x) for x in tr.views.sample_idx))
    cals = _calendars()
    per = {}
    for s in samples:
        per[cals[s]] = per.get(cals[s], 0) + 1
    pinned_out = bool((~tr.views.in_pinned.astype(bool)).all())
    ok = (d == {"seg.in_pinned"} and g["seg.in_pinned"] is False and len(samples) == 255 and len(tr) == 224
          and len(per) == 4 and pinned_out and len(ev.views) == 482)
    record("Z41a the T4 overlay = s70j_b4375 but seg.in_pinned: false; 255 patches, 4 calendars", ok,
           f"differs in {sorted(d)}; {len(samples)} patches, {len(tr)} examples an epoch, calendars {sorted(per.values())}, "
           f"all pinned-out {pinned_out}; eval {len(ev.views)} views")
    c = _cfgflat(LO, ["weight_decay=0.01"])
    record("Z41a control: a stray key", _diff(a, c) != {"seg.in_pinned"}, f"differs in {sorted(_diff(a, c))}")


# ------------------------------------------------------------------ Z41b
def _groups(ids: np.ndarray) -> list:
    return [ids[201 * j: 201 * (j + 1)].tobytes() for j in range(7)]


def _order_ok(full: dict, test: dict) -> tuple:
    """(holds every group intact, no group in place, positions/map/labels equal) of a reordered sequence."""
    fi, ti = full["input_ids"].numpy(), test["input_ids"].numpy()
    fg, tg = _groups(fi), _groups(ti)
    intact = sorted(fg) == sorted(tg)
    moved = all(tg[k] != fg[k] for k in range(7))
    rest = (np.array_equal(full["position_ids"].numpy(), test["position_ids"].numpy())
            and np.array_equal(fi[1407:], ti[1407:]) and np.array_equal(full["labels"].numpy(), test["labels"].numpy())
            and np.array_equal(full["modality_ids"].numpy(), test["modality_ids"].numpy()))
    return intact, moved, rest


def z41b() -> None:
    from dataclasses import replace
    cfg = _compose(OVERLAY, CLI)
    spec = SD.spec_from_cfg(cfg, "eval")
    ds = SD.SegDataset(spec, max_length=None, seed=42)
    ds2 = SD.SegDataset(replace(spec), max_length=None, seed=42)
    views = [int(v) for v in ds.views.view.values]
    n_int = n_mov = n_rest = n_det = n_apart = 0
    for v in views:
        f, o = ds.sequence(v, "full"), ds.sequence(v, "shuffled_order")
        i, m, r = _order_ok(f, o)
        n_int += i; n_mov += m; n_rest += r
        n_det += bool(np.array_equal(o["input_ids"].numpy(), ds2.sequence(v, "shuffled_order")["input_ids"].numpy()))
        sd = ds.sequence(v, "shuffled_dates")["input_ids"].numpy()
        fg = _groups(f["input_ids"].numpy())
        perm_o = [fg.index(x) for x in _groups(o["input_ids"].numpy())]
        # shuffled_dates' permutation of the days, read off its date tokens (index 1 of each group)
        fd = [int(f["input_ids"][201 * j + 1]) for j in range(7)]
        perm_d = [fd.index(int(sd[201 * j + 1])) for j in range(7)] if len(set(fd)) == 7 else None
        n_apart += perm_d is None or perm_o != perm_d
    N = len(views)
    ok = N == 482 and n_int == N and n_mov == N and n_rest == N and n_det == N and n_apart >= int(0.9 * N)
    record("Z41b shuffled_order: every group intact, none in place, positions/map/labels unchanged, deterministic", ok,
           f"{N} views: intact {n_int}, none in place {n_mov}, rest equal {n_rest}, deterministic {n_det}, order apart "
           f"from shuffled_dates' {n_apart}")
    v = views[0]
    f = ds.sequence(v, "full")
    i1, m1, r1 = _order_ok(f, f)                                   # control 1: the identity order
    bad = {k: t.clone() for k, t in f.items()}                     # control 2: images moved, dates in place
    ids = bad["input_ids"].numpy().copy()
    imgs = [ids[201 * j + 3: 201 * (j + 1)].copy() for j in range(7)]
    for j in range(7):
        ids[201 * j + 3: 201 * (j + 1)] = imgs[(j + 1) % 7]
    import torch
    bad["input_ids"] = torch.from_numpy(ids)
    i2, m2, r2 = _order_ok(f, bad)
    record("Z41b controls: the identity order; images moved without their dates", (not m1) and (not i2),
           f"identity: none in place {m1}; images without dates: groups intact {i2}")


# ------------------------------------------------------------------ Z41c
def z41c() -> None:
    a, g = _cfgflat(OVERLAY), _cfgflat(PK)
    d = _diff(a, g)
    cp, cf = _compose(PK, CLI), _compose(OVERLAY, CLI)
    sp, sf = SD.spec_from_cfg(cp, "eval"), SD.spec_from_cfg(cf, "eval")
    dp, dfu = SD.SegDataset(sp, max_length=None, seed=42), SD.SegDataset(sf, max_length=None, seed=42)

    def offsets(ds, v, groups):
        s = ds.sequence(v, "full")
        ids, pos = s["input_ids"].numpy(), s["position_ids"].numpy()
        bo = int(pos[201 * len(groups)])
        return bo, {j: bo - int(pos[201 * k + 3]) for k, j in enumerate(groups)}, ids
    ok_all, det = True, ""
    for v in [int(x) for x in dp.views.view.values[:16]]:
        bo, off, ids = offsets(dp, v, (0, 2, 4, 6))
        fids = dfu.sequence(v, "full")["input_ids"].numpy()
        same = all(np.array_equal(ids[201 * k: 201 * (k + 1)], fids[201 * j: 201 * (j + 1)]) for k, j in enumerate((0, 2, 4, 6)))
        good = bo == 792 and off == PACKED and off != {j: 198 * (7 - j) for j in off} and same and len(ids) >= 4 * 201
        ok_all &= good
        det = f"BO_MAP {bo}, each date's BO_S2L2A this far before BO_MAP {off}, tokens = full's {same}"
    ok = d == {"seg.dates", "max_length"} and list(g["seg.dates"]) == [0, 2, 4, 6] and g["max_length"] == 1002 and ok_all
    record("Z41c the packed subset: groups 0/2/4/6 at PASTIS-7's offsets of dates 3/4/5/6", ok,
           f"differs in {sorted(d)}; 16 views; last: {det}")
    cl = _compose(OVERLAY, CLI + ["+seg.dates=[3,4,5,6]", "max_length=1002"])
    dl = SD.SegDataset(SD.spec_from_cfg(cl, "eval"), max_length=None, seed=42)
    bo, off, _ = offsets(dl, int(dl.views.view.values[0]), (3, 4, 5, 6))
    p7 = {j: 198 * (7 - j) for j in (3, 4, 5, 6)}
    fails = not (off != p7)                       # the main check's "not PASTIS-7's offsets" fails on the latest four
    record("Z41c control: the latest four keep PASTIS-7's own offsets", fails and off == p7,
           f"latest four: BO_MAP {bo}, offsets {off} (PASTIS-7's {p7})")


# ------------------------------------------------------------------ Z41d
def _sums_in(script: Path, marker: str) -> list:
    return [(m.group(1), m.group(2)) for m in re.finditer(r"([0-9a-f]{64})  ([^\s']+)", script.read_text())
            if m.group(2).startswith(marker)]


def _base_block(script: Path, var: str) -> dict:
    m = re.search(var + r"='([^']*)'", script.read_text())
    return {} if not m else {p: h for h, p in re.findall(r"([0-9a-f]{64})  (\S+)", m.group(1))}


def _stub(case: str, runs: dict) -> Path:
    """A stub RCP root: real data and bases by symlink, fake runs (id -> {train_done_init, sha_ok, steps})."""
    R = TMP / f"stub_{case}"
    if R.exists():
        shutil.rmtree(R)
    (R / "a2_seg").mkdir(parents=True)
    (R / "a2_seg" / "geobench2").symlink_to(str(SEG))
    (R / "a2_seg" / "geobench2_tta").symlink_to(str(TTA))
    base = R / "runs/pretrain/a2_seg/base"
    base.mkdir(parents=True)
    for b in (B1_BASE, A2_BASE):
        (base / b.name).symlink_to(str(b))
    for rid, o in runs.items():
        run = R / "runs/pretrain/a2_seg" / rid
        for st in o.get("steps", (12,)):
            (run / f"checkpoint-{st}").mkdir(parents=True)
        w = os.urandom(4096)
        (run / "checkpoint-12/model.safetensors").write_bytes(w)
        sha = hashlib.sha256(w).hexdigest()
        (run / "selected_checkpoint.txt").write_text("checkpoint-12\n")
        h = sha if o.get("sha_ok", True) else sha[:-1] + ("0" if sha[-1] != "0" else "1")
        (run / "selected_sha256.txt").write_text(f"{h}  checkpoint-12/model.safetensors\n")
        if o.get("train_done_init"):
            init = R / "runs/pretrain/a2_seg/base" / o["train_done_init"]
            (run / "train_done.json").write_text(json.dumps({"train_done": "x", "run": rid, "init": str(init)}))
    (R / "scripts").mkdir()
    (R / "scripts/rcp_job.sh").write_text('#!/usr/bin/env bash\necho "stub rcp_job: $*"\nexit 0\n')
    return R


def _job(script: Path, R: Path, args: list, env_extra: dict = None, log: str = "") -> tuple:
    env = dict(os.environ, MOR_EO_RCP=str(R), MOR_EO_CODE=str(R), **(env_extra or {}))
    r = subprocess.run(["bash", str(script)] + args, env=env, capture_output=True, text=True, timeout=600)
    lg = (R / "runs/joblogs" / log)
    return r.returncode, (lg.read_text() if lg.exists() else "") + r.stdout + r.stderr


def z41d() -> None:
    cell, stack = KIT / "jobs/p7l_cell.sh", KIT / "jobs/p7l_stack.sh"
    cs, ss = _sums_in(cell, "pastis/"), _sums_in(stack, "pastis/")
    data_ok = (len(cs) == 11 and all(_sha(SEG / p) == h for h, p in cs) and len(ss) == 8
               and all(_sha(TTA / p) == h for h, p in ss))
    b1, a2 = _base_block(cell, "B1_SUMS"), _base_block(cell, "A2_SUMS")
    sb = {p: h for h, p in re.findall(r"([0-9a-f]{64})  (\S+)", stack.read_text()) if not p.startswith("pastis/")}
    base_ok = (len(b1) == 4 and all(_sha(B1_BASE / p) == h for p, h in b1.items()) and len(a2) == 4
               and all(_sha(A2_BASE / p) == h for p, h in a2.items()) and len(sb) == 4
               and all(_sha(A2_BASE / p) == h for p, h in sb.items()))
    record("Z41d the job scripts' data and base hashes = the workstation's files", data_ok and base_ok,
           f"data: cell {len(cs)}, stack {len(ss)} ok {data_ok}; bases: cell B1 {len(b1)}, A2 {len(a2)}, stack A2 {len(sb)} ok {base_ok}")
    # the cell on stub roots
    sd, tp, s196 = "p7lsd196_s42_20990101_000000", "p7ltp255_s42_20990101_000000", S42
    R = _stub("cell", {s196: {"train_done_init": B1_BASE.name, "steps": (12, 185)}})
    rc1, l1 = _job(cell, R, ["p7l", OVERLAY, sd, "seed=42"], log=f"cell-{sd}.log")
    rc2, l2 = _job(cell, R, ["p7l", LO, tp, "seed=42"], log=f"cell-{tp}.log")
    rc3, l3 = _job(cell, R, ["p7l", OVERLAY, s196], {"P7_GEN": "z8,shuffled,order,packed,early"}, log=f"cell-{s196}.log")
    fam = (f"--init-from {R}/runs/pretrain/a2_seg/base/{A2_BASE.name}" in l1 and f"--config {OVERLAY}" in l1
           and f"--init-from {R}/runs/pretrain/a2_seg/base/{B1_BASE.name}" in l2 and f"--config {LO}" in l2
           and "train_eo.sh" in l1 and "train_eo.sh" in l2)
    lines = ("train_eo.sh" not in l3 and "--variant shuffled_order --k 8" in l3 and f"--config {PK} " in l3
             and f"/{s196}/checkpoint-185 --variant full --k 8" in l3 and "--variant shuffled_dates --k 8" in l3
             and f"--init-from {R}/runs/pretrain/a2_seg/base/{B1_BASE.name}" in l3)
    record("Z41d the cell takes base and config from the run family, and runs 7.0l's lines on an S196 save", fam and lines,
           f"SD196 -> A2's base, T4-pilot -> the pilot's base with {LO}: {fam} (exits {rc1}, {rc2}: the stub trains "
           f"nothing); S196's lines (no training, shuffled_order, {PK}, checkpoint-185): {lines} (exit {rc3})")
    # the stack on a stub SD196 run
    Rs = _stub("stack", {sd: {}})
    rc4, l4 = _job(stack, Rs, ["p7lstack_s42_20990101_000000", sd], log="gen-p7lstack_s42_20990101_000000.log")
    st_ok = ("equal the recorded SHA-256" in l4 and f"--init-from {Rs}/runs/pretrain/a2_seg/base/{A2_BASE.name}" in l4
             and "geobench2_tta" in l4 and rc4 == 1)
    record("Z41d the stack job finds SD196's save on A2's base", st_ok, f"exit {rc4} (1 = the stub wrote no record)")
    # dry modes
    dry = lambda rid, site, extra=None: subprocess.run(["bash", str(KIT / "submit_p7l.sh"), rid], capture_output=True,  # noqa: E731
                                                       text=True, timeout=60, env=dict(os.environ, DRY="1", SITE=site, **(extra or {})))
    d1 = dry("p7lsd196_s43_20990101_000000", "course").stdout
    d2 = dry("p7lsd255_s42_20990101_000000", "lts4").stdout
    d3 = dry(S42, "lts4", {"P7_GEN": "z8 order"}).stdout
    d4 = dry("p7lstack_s42_20990101_000000", "lts4", {"SD_RUN": sd}).stdout
    sub_ok = ("p7l_cell.sh p7l eo_seg/s70j_b4375 p7lsd196_s43_20990101_000000 seed=43" in d1
              and "p7l_cell.sh p7l eo_seg/s70l_b4375_lo p7lsd255_s42" in d2 and f"p7l_cell.sh p7l eo_seg/s70j_b4375 {S42}" in d3
              and "job p7llines-s42" in d3 and f"p7l_stack.sh p7lstack_s42_20990101_000000 {sd}" in d4)
    rn = subprocess.run(["bash", str(KIT / "runner_p7l.sh"), "20990101_000000"], capture_output=True, text=True,
                        timeout=60, env=dict(os.environ, DRY="1"))
    run_ok = (rn.returncode == 0 and "CSD43 cell p7lsd196_s43_20990101_000000" in rn.stdout and f"LTP42 lines {S42} - lts4" in rn.stdout
              and "SSD43 stack p7lstack_s43_20990101_000000 CSD43 =CSD43" in rn.stdout and not (KIT / "state_p7l").exists())
    record("Z41d submit_p7l.sh and runner_p7l.sh map the kinds (dry)", sub_ok and run_ok, f"submit {sub_ok}; runner {run_ok}")
    # code_p7l's staged files
    stage = KIT / "stage"
    subprocess.run([sys.executable, str(KIT / "stage_files.py")], check=True, capture_output=True)
    st_ok, det = True, []
    for f in ("eo/data/seg_dataset.py", "eo/data/map_vocab.py", "eo/maps/frozen.py"):
        head = subprocess.run(["git", "-C", str(REPO), "show", f"{HEAD}:{f}"], capture_output=True, text=True).stdout.splitlines()
        stg = (stage / f).read_text().splitlines()
        wt = set((REPO / f).read_text().splitlines())
        added = [x for x in stg if x not in set(head)]
        ok_f = all(x in wt for x in added) and len(added) > 0
        st_ok &= ok_f
        det.append(f"{f.split('/')[-1]}: {len(added)} added lines, all in the working tree {ok_f}")
    spec = importlib.util.spec_from_file_location("seg_dataset_staged", stage / "eo/data/seg_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["seg_dataset_staged"] = mod
    spec.loader.exec_module(mod)
    cfg = _compose(OVERLAY, CLI)
    sw, ss2 = SD.spec_from_cfg(cfg, "eval"), mod.spec_from_cfg(cfg, "eval")
    dw, dst = SD.SegDataset(sw, max_length=None, seed=42), mod.SegDataset(ss2, max_length=None, seed=42)
    same = True
    for v in [int(x) for x in dw.views.view.values[:8]]:
        for var in ("full", "shuffled_order", "shuffled_dates", "wrong_early"):
            a, b = dw.sequence(v, var), dst.sequence(v, var)
            same &= all(np.array_equal(a[k].numpy(), b[k].numpy()) for k in a)
    record("Z41d code_p7l's staged files: HEAD + this step's hunks, the same PASTIS sequences as the working tree",
           st_ok and same, "; ".join(det) + f"; 8 views x 4 variants equal {same}")
    # controls
    Rb = _stub("moved_base", {})
    moved = TMP / "p7l_cell_moved.sh"
    t = cell.read_text()
    h0 = a2["model.safetensors"]
    moved.write_text(t.replace(h0, h0[:-1] + ("0" if h0[-1] != "0" else "1"), 1))
    rc5, l5 = _job(moved, Rb, ["p7l", OVERLAY, sd, "seed=42"], log=f"cell-{sd}.log")
    Rn = _stub("no_train_done", {s196: {}})
    rc6, l6 = _job(cell, Rn, ["p7l", OVERLAY, s196], {"P7_GEN": "order"}, log=f"cell-{s196}.log")
    Ro = _stub("other_base", {s196: {"train_done_init": A2_BASE.name}})
    rc7, l7 = _job(cell, Ro, ["p7l", OVERLAY, s196], {"P7_GEN": "order"}, log=f"cell-{s196}.log")
    rc8, l8 = _job(cell, Rb, ["p7l", OVERLAY, tp, "seed=42"], log=f"cell-{tp}.log")
    rc9 = dry(S42, "course", {"P7_GEN": "z8"}).returncode
    Rs2 = _stub("stack_s196", {S42: {}})
    rc10, l10 = _job(stack, Rs2, ["p7lstack_s42_20990101_000000", S42], log="gen-p7lstack_s42_20990101_000000.log")
    c_ok = {"moved base hash": rc5 == 2 and "train_eo.sh" not in l5, "S196 without train_done": rc6 == 2 and "never trained here" in l6,
            "S196 naming another base": rc7 == 2 and "names another base" in l7, "T4-pilot with SD196's config": rc8 == 2,
            "S196 lines off lts4": rc9 == 2, "stack of a non-SD196 run": rc10 == 2 and "eval_seg.py generate" not in l10}
    extra = stage / "eo/maps/frozen.py"
    keep = extra.read_text()
    extra.write_text(keep + "\nSTRAY_LINE_NOT_IN_THE_WORKING_TREE = 1\n")
    stray = [x for x in extra.read_text().splitlines() if x not in set((REPO / "eo/maps/frozen.py").read_text().splitlines())]
    extra.write_text(keep)
    c_ok["a staged line not in the working tree"] = stray == ["STRAY_LINE_NOT_IN_THE_WORKING_TREE = 1"]
    record("Z41d controls", all(c_ok.values()), str(c_ok))


# ------------------------------------------------------------------ Z41h (amendment, 2026-11-29 16:00)
def z41h() -> None:
    """With P7_LIMIT a smoke run (...smk_...) writes its maps to its own <run>[_fp32]; a real run's save to <run>_lim<N>."""
    cell = KIT / "jobs/p7l_cell.sh"
    smk = "p7lsd196smk_s42_20990101_000000"
    R = _stub("limits", {smk: {"train_done_init": A2_BASE.name}, S42: {"train_done_init": B1_BASE.name, "steps": (12, 185)}})
    rc1, l1 = _job(cell, R, ["p7l", OVERLAY, smk], {"P7_GEN": "z8,k8,order", "P7_LIMIT": "8"}, log=f"cell-{smk}.log")
    rc2, l2 = _job(cell, R, ["p7l", OVERLAY, S42], {"P7_GEN": "z8,order", "P7_LIMIT": "8"}, log=f"cell-{S42}.log")
    own = f"--out {R}/runs/a2_seg_eval/p7e/{smk}/full_k8" in l1 and f"/p7e/{smk}_lim8" not in l1 and "--limit 8" in l1
    lim = f"--out {R}/runs/a2_seg_eval/p7e/{S42}_lim8/shuffled_order_k8" in l2 and f"--out {R}/runs/a2_seg_eval/p7e/{S42}/" not in l2
    record("Z41h P7_LIMIT: a smoke run keeps its own map dirs; a real run's save gets <run>_lim8", own and lim,
           f"smoke run -> own dirs {own} (exit {rc1}); S196's save -> _lim8 {lim} (exit {rc2})")


# ------------------------------------------------------------------ Z41e
def _run(tag: str, config: str, base: Path, extra: dict) -> dict:
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_seg/{time.strftime('%Y%m%d_%H%M%S')}_z41e_{tag}"
    out = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": out.name, "output_dir": rel, "wandb_run_name": out.name, "wandb": "false",
          "finetune.init_from": str(base), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
          "lr_scheduler_kwargs.num_decay_steps": "0", "save_steps": "2", "eval_on_start": "false", "eval_steps": "1000",
          "total_batch_size": "2", "per_device_train_batch_size": "1", "logging_steps": "1",
          "dataloader_num_workers": "0", "precision": "fp32", "plateau_stop.enable": "false", "learning_rate": "3e-3",
          "seed": "42", "hydra.run.dir": f"{out}/hydra"}
    ov.update(extra)
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", config] + \
        [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=7200)
    out.mkdir(parents=True, exist_ok=True)
    log = r.stdout + r.stderr
    (out / "pretrain.log").write_text(log)
    st = out / "trainer_state.json"
    hist = json.loads(st.read_text())["log_history"] if st.exists() else []
    fi = out / "finetune_init.json"
    return {"rc": r.returncode, "out": out, "seconds": time.time() - t0, "log": log,
            "losses": [h["loss"] for h in hist if "loss" in h],
            "base_sha": json.loads(fi.read_text()).get("weights_sha256") if fi.exists() else None,
            "line": next((ln for ln in log.splitlines() if ln.startswith("seg train:")), "")}


def z41e() -> None:
    A = _run("sd196", OVERLAY, A2_BASE, {})
    L = _run("lo", LO, A2_BASE, {})
    B = _run("b1", OVERLAY, B1_BASE, {})
    okA = (A["rc"] == 0 and f"arm {ARM}" in A["line"] and "1605 tokens" in A["line"] and len(A["losses"]) == 2
           and all(math.isfinite(x) for x in A["losses"]) and str(A["base_sha"]).startswith("6ed2e0cd"))
    okL = (L["rc"] == 0 and "255 samples" in L["line"] and len(L["losses"]) == 2 and all(math.isfinite(x) for x in L["losses"]))
    okB = B["rc"] == 0 and [round(x, 4) for x in B["losses"]] == Z39P and str(B["base_sha"]).startswith("e9caba47")
    record("Z41e SD196 and T4's overlay through pretrain.py on CPU; B1's base reproduces 7.0j's Z39p", okA and okL and okB,
           f"SD196 (A2's base {str(A['base_sha'])[:8]}) losses {A['losses']}; T4 losses {L['losses']} '{L['line'][-70:]}'; "
           f"B1's base losses {B['losses']} vs Z39p {Z39P}")
    record("Z41e control: the two bases' losses differ", [round(x, 4) for x in A["losses"]] != [round(x, 4) for x in B["losses"]],
           f"{A['losses']} vs {B['losses']}")


# ------------------------------------------------------------------ Z41f
def z41f() -> None:
    import step70l_read as Lr
    G = lambda d, lo, hi: {"delta": d, "lo95": lo, "hi95": hi}       # noqa: E731
    calls = [Lr.call_bar(G(1.1, 0.2, 2.0), 1.0), Lr.call_bar(G(1.1, 0.2, 2.0), 1.2), Lr.call_bar(G(-1.0, -2.0, -0.1), 1.0),
             Lr.call_bar(None, 1.0)]
    rng = np.random.default_rng(0)
    C = 20
    x = rng.integers(0, 50, size=(30, C, C)).astype(np.int64)
    y = rng.integers(0, 50, size=(30, C, C)).astype(np.int64)
    z0 = Lr.pair_means([x, y], [x, y])
    p1 = Lr.pair_means([x], [y])
    import step70_read as S70
    p1ref = S70.pair(x, y)
    dm = Lr.drops_means([x], [y], [y], [x])
    dm_swap = Lr.drops_means([y], [x], [x], [y])
    lab = Lr.primary_label({"k8_plain": "gains", "k8_corrected": "gains", "stack": "level"})
    ok = (calls == ["gains", "level", "costs", "hole"] and z0["delta"] == 0 and z0["lo95"] == 0 and z0["hi95"] == 0
          and abs(p1["delta"] - p1ref["delta"]) < 1e-9 and abs(p1["lo95"] - p1ref["lo95"]) < 1e-9
          and abs(dm["delta"] - 2 * p1ref["delta"]) < 1e-9 and lab["meaning"] == "the pilot adds value on PASTIS-7"
          and not lab["robust"])
    record("Z41f the read's rules", ok, f"calls {calls}; self 0 {z0['delta']} [{z0['lo95']}, {z0['hi95']}]; one seed = "
           f"step70_read.pair {abs(p1['delta'] - p1ref['delta']) < 1e-9}; drops {dm['delta']:+.3f} = 2 x {p1ref['delta']:+.3f}; "
           f"label {lab['meaning']}, robust {lab['robust']}")
    self_read = OUT / "gate_tmp" / "selfread" / "read.json"
    r = subprocess.run([sys.executable, "eo/experiments/segmentation/step70l_read.py", "--sd196", S42,
                        "p7j196_s43_20261128_165455", "--sd-stacks", "p7jstack_20261128_141935", "p7jstack_20261128_165455",
                        "--zeroshot", "/nonexistent", "--out", str(self_read.parent)], cwd=str(REPO), capture_output=True,
                       text=True, timeout=3600)
    j = json.loads(self_read.read_text()) if self_read.exists() else {}
    m = j.get("M", {}).get("two_seed_means", {})
    zero = bool(m) and all(m[k] and m[k]["delta"] == 0 and m[k]["lo95"] == 0 and m[k]["hi95"] == 0 for k in Lr.MEASURES)
    lineage = any("base" in w for w in j.get("why", []))
    record("Z41f S196 read against itself: 0 on every measure (and the base check flags the wrong base)", zero and lineage,
           f"exit {r.returncode}; two-seed means {[(k, m[k]['delta'] if m.get(k) else None) for k in Lr.MEASURES]}; "
           f"lineage flagged {lineage}")
    c1, c2 = Lr.call_bar(G(1.5, -0.1, 3.1), 1.0), dm_swap["delta"]
    record("Z41f controls: 1.1 gains at 1.0 not at 1.2; an interval below 0; the drops' sign", calls[1] == "level"
           and c1 != "gains" and abs(c2 + dm["delta"]) < 1e-9 and c2 != dm["delta"], f"{calls[:2]}; {c1}; {dm['delta']:+.3f} vs {c2:+.3f}")


# ------------------------------------------------------------------ Z41g
def _zs(out: Path, extra: list) -> dict:
    r = subprocess.run([sys.executable, "eo/experiments/segmentation/step70l_zeroshot.py", "--limit", "2", "--device", "cpu",
                        "--out", str(out)] + extra, cwd=str(REPO), capture_output=True, text=True, timeout=7200,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    (out.parent / f"{out.name}.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f"step70l_zeroshot.py exit {r.returncode}: {r.stderr[-400:]}")
    return json.loads((out / "zeroshot.json").read_text())


def z41g() -> None:
    a = _zs(TMP / "zs_a", [])
    b = _zs(TMP / "zs_b", [])
    ida = all(a[k]["date0_identity_ok"] for k in ("single", "pilot"))
    na, nb = (np.load(TMP / "zs_a/per_view_pilot.npz"), np.load(TMP / "zs_b/per_view_pilot.npz"))
    det = all(np.array_equal(na[k], nb[k]) for k in na.files if k.startswith("ce_"))
    okv = a["views"] == 2 and "T6" in a
    record("Z41g T6's script: date-0 identity, groups found by their tokens, deterministic", ida and det and okv,
           f"date-0 max |diff| single {a['single']['date0_full_minus_alone_max_abs']:.1e}, pilot "
           f"{a['pilot']['date0_full_minus_alone_max_abs']:.1e}; deterministic {det}; mean CE_full "
           f"{np.mean(a['pilot']['ce_full_by_date']):.3f} (pilot)")
    c = _zs(TMP / "zs_shift", ["--shift-labels", "--bases", "pilot"])
    rise = np.mean(c["pilot"]["ce_full_by_date"]) - np.mean(a["pilot"]["ce_full_by_date"])
    record("Z41g control: labels moved by one", rise > 1.0, f"mean CE_full rises by {rise:+.3f} nats")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    checks = {"Z41a": z41a, "Z41b": z41b, "Z41c": z41c, "Z41d": z41d, "Z41e": z41e, "Z41f": z41f, "Z41g": z41g,
              "Z41h": z41h}
    want = a.only.split(",") if a.only else list(checks)
    t0 = time.time()
    for k in want:
        try:
            checks[k]()
        except Exception as e:
            traceback.print_exc()
            record(k, False, f"raised {type(e).__name__}: {e}")
    n_fail = sum(r[1] == "FAIL" for r in RESULTS)
    print(f"\n{len(RESULTS)} checks: {sum(r[1] == 'PASS' for r in RESULTS)} pass, {n_fail} fail ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([{"check": c, "status": s, "detail": d} for c, s, d in RESULTS], indent=1))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
