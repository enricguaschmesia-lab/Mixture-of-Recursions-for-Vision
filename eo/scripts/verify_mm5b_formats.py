#!/usr/bin/env python
"""MM-5B's five formats: the gate (Paper C's consistency thread, Step 4, build step 3; `.venv`, CPU).

    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mm5b_formats.py --parent-tree DIR [--tree DIR] [--out DIR]
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mm5b_formats.py --parent REV [--tree DIR] [--out DIR]

eo/data/mm5b_dataset.py writes MM-5B's crops in the five formats of the consistency plan's 4.3 (D1-D3, C, F), and
eo/data/seg_dataset.build hands it any config whose seg.task is mm5b. `--tree` is the tree under test (default: this
file's repository as it stands). The parent is the tree before build step 3: `--parent-tree`, a directory, or
`--parent`, a commit read with `git archive`. Builds run in subprocesses (`python -I`, their own tree first on sys.path),
so one tree's modules never meet another's. Each check has a control that must fail:

  F1  The existing builds are unchanged.
      - seg_dataset.py's syntax tree equals the parent's except for build()'s new first statement, and lines added to
        the module docstring.
      - Every conf/pretrain_vision/eo_seg config builds the same train and eval sets on both trees: the five keys at
        16 indices of draw epochs 0 and 1, compared by hash. A config that does not build must fail with the same
        error on both.
      - M1's three map specialists build the same sets at 85,680 ids, seeds 42 and 43.
      Control: the parent with the view draw's RNG key changed from 7 to 8 differs in both parts.
  F2  The layout. 32 views of each role (test with allow_test), under all 15 formats and in both map layouts, equal a
      sequence built here from the raw arrays with step 2's pinned ids. C's and F's map blocks equal D's for the same
      view and level. Controls: each of these differs:
      - L1's and L2's tokens swapped;
      - another crop's L3 codes;
      - BO_MAP labelled;
      - the full layout read against map_c's pins.
  F3  The mix. At batch 32, seeds 42 and 43, draw epochs 0, 1 and 17:
      - the exact counts: 880 of each D, 1,320 of C and 88 of each F order;
      - the order and the views equal SegDataset's keys, computed here;
      - the formats differ between epochs and between seeds;
      - __getitem__(i) equals sequence(draw_view(order(e)[i], e)) with the draw epoch set.
      Controls: an i.i.d. draw at the same shares misses the exact counts. With the draw epoch left at e + 1, the
      sequences differ.
  F4  The selection set. Each of val's 1,026 views appears once, with the split's counts, identical at seeds 42 and 43.
      A fixed format puts every view under it. The test role is refused without allow_test.
      Control: the deal keyed on the run's seed differs between 42 and 43.
  F5  The root. train holds 5,297 crops and 42,376 views (k 0-7), val 1,026 and test 1,953 (k 0), and the artifacts'
      metadata is as required. Controls: a copy of the root with L1's and L2's artifacts swapped is refused, and so
      is one with a val view marked absent.
  F6  The builder. A CloudSen12-recipe config with seg.task mm5b builds an MM5BDataset through lm_dataset's train and
      eval loaders (pretrain.py's path), with orders_itself and an epoch callback. Each refusal fires.
      Control: the same config on the parent tree does not build.

The rules and controls were written before any number (the consistency plan, 4.14).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path("/data/enric/reports/paper_c/consistency/step4/formats")
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
MM5B_ROOT = "/data/enric/data"
KEYS = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
#: Step 2's pinned ids (the consistency plan, 4.13, K3; Z4 for PAD): every map id F2's own builder writes.
PINS = {"map_c": {"total": 85_680, "bo": {1: 85_677, 2: 85_672, 3: 85_676}, "eo_map": 85_671, "slot": 81_296},
        "map": {"total": 161_665, "bo": {1: 161_662, 2: 161_657, 3: 161_661}, "eo_map": 161_656, "slot": 81_296}}
PAD = 81_187                       # the nc base's PAD, in both layouts
MAP_MODALITY = 10
NC_BASE = 81_296
MAX_LENGTH = 792
#: CloudSen12's specialist recipe with MM-5B's task, root, length and the compact table (F6, F1's control).
MM5B_CFG = ("eo_seg/s70j3_c12_b4375",
            ["seg.task=mm5b", f"seg.root={MM5B_ROOT}", f"max_length={MAX_LENGTH}", "model_config.vocab_size=85680"])
DRAW_LINE = "_DRAW_STREAM = 7 "
#: The mix's slots and shares, written here as the plan's 4.14 states them (not imported from the code under test).
F_ORDERS = ("1", "2", "3", "12", "13", "21", "23", "31", "32", "123", "132", "213", "231", "312", "321")
SLOT_SHARES = [("D1", "1", Fraction(1, 6)), ("D2", "2", Fraction(1, 6)), ("D3", "3", Fraction(1, 6)),
               ("C", "123", Fraction(1, 4))] + [(f"F{o}", o, Fraction(1, 60)) for o in F_ORDERS]
EPOCH_COUNTS = {"D1": 880, "D2": 880, "D3": 880, "C": 1_320, **{f"F{o}": 88 for o in F_ORDERS}}
FORMAT_KEY, EVAL_KEY, DRAW_KEY = 71, 20_261_119, 7
REFUSALS = {                        # F6: overrides on MM5B_CFG -> the build must raise (++: the key may be absent)
    "frames_p7": ["++seg.frames=p7"], "arm_aligned": ["++seg.arm=aligned"], "map_order_nested": ["++seg.map_order=nested"],
    "subset": ["++seg.subset=/nonexistent/subset.json"], "route_head": ["++seg.route=head"],
    "max_length_791": ["max_length=791"], "in_pinned": ["++seg.in_pinned=true"], "chain": ["++seg.chain=x"],
    "dates": ["++seg.dates=[4,5,6]"], "date_curriculum": ["++seg.date_curriculum=2"], "map_shift": ["++seg.map_shift=99"],
    "s2_crop_128": ["++seg.s2_crop=128"], "format_xyz": ["++seg.format=xyz"], "v1_table": ["model_config.vocab_size=168033"],
}


# ------------------------------------------------------------------------------------------------- shared helpers
def _norm(e: BaseException, tree: str) -> str:
    msg = str(e).replace(tree, "<tree>").strip()
    return f"{type(e).__name__}: {msg.splitlines()[0][:300] if msg else ''}"


def _hash_item(h, item) -> None:
    import torch
    if isinstance(item, dict):
        for k in sorted(item):
            h.update(str(k).encode())
            _hash_item(h, item[k])
    elif isinstance(item, torch.Tensor):
        h.update(f"{item.dtype}{tuple(item.shape)}".encode())
        h.update(item.detach().cpu().contiguous().numpy().tobytes())
    else:
        h.update(repr(item).encode())


def _setup(tree: str, dotenv: str):
    sys.path.insert(0, tree)
    from util.env import load_dotenv
    load_dotenv(dotenv)
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from eo.data import seg_dataset as SD
    if not Path(SD.__file__).resolve().is_relative_to(Path(tree).resolve()):
        raise RuntimeError(f"seg_dataset imported from {SD.__file__}, not from {tree}")


# ------------------------------------------------------------------------------------------------- F1's builds (subprocess)
def _digest_ds(ds, tree: str) -> dict:
    import numpy as np
    n = len(ds)
    idx = sorted(set(np.linspace(0, n - 1, 16).round().astype(int).tolist())) if n else []
    out = {"type": type(ds).__name__, "len": n}
    for e in ((0, 1) if hasattr(ds, "set_draw_epoch") else (None,)):
        h = hashlib.sha256()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if e is not None:
                    ds.set_draw_epoch(e)
                for i in idx:
                    _hash_item(h, ds[i])
            out[f"e{e}"] = h.hexdigest()
        except Exception as ex:                                      # noqa: BLE001 -- a failure is a value here
            out[f"e{e}"] = {"error": _norm(ex, tree)}
    return out


def _digest(build, tree: str) -> dict:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            ds = build()
    except Exception as e:                                           # noqa: BLE001
        return {"error": _norm(e, tree)}
    if ds is None:
        return {"none": True}
    if isinstance(ds, dict):
        return {str(k): _digest_ds(v, tree) for k, v in sorted(ds.items())}
    return _digest_ds(ds, tree)


def dump_builds(tree: str, dotenv: str) -> dict:
    _setup(tree, dotenv)
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    names = sorted(f"eo_seg/{p.stem}" for p in (Path(tree) / "conf/pretrain_vision/eo_seg").glob("*.yaml"))
    out = {"configs": {}, "m1_specialists": {}}
    for name in names:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                cfg = TM.compose(name)
        except Exception as e:                                       # noqa: BLE001
            out["configs"][name] = {"compose": _norm(e, tree)}
            continue
        out["configs"][name] = {"train": _digest(lambda: load_dataset_from_config(cfg), tree),
                                "eval": _digest(lambda: load_eval_dataset_from_config(cfg), tree)}
    with contextlib.redirect_stdout(sys.stderr):
        m1 = TM.compose("eo_thread1/m1")
        tasks = [t for t in TM.Thread1Config.from_cfg(m1).tasks if t.name in TM.SEG_TASKS]
    for entry in tasks:
        for seed in (42, 43):
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    tcfg = TM.task_config(entry, seed, 85_680)
            except Exception as e:                                   # noqa: BLE001
                out["m1_specialists"][f"{entry.name}:{seed}"] = {"compose": _norm(e, tree)}
                continue
            out["m1_specialists"][f"{entry.name}:{seed}"] = {
                "config": entry.config, "train": _digest(lambda: load_dataset_from_config(tcfg), tree),
                "eval": _digest(lambda: load_eval_dataset_from_config(tcfg), tree)}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            mcfg = TM.compose(*MM5B_CFG)
        out["mm5b_cfg"] = {"train": _digest(lambda: load_dataset_from_config(mcfg), tree),
                           "eval": _digest(lambda: load_eval_dataset_from_config(mcfg), tree)}
    except Exception as e:                                           # noqa: BLE001
        out["mm5b_cfg"] = {"compose": _norm(e, tree)}
    return out


# ------------------------------------------------------------------------------------------------- F2-F6 (subprocess)
def _hamilton(n: int):
    """The plan's split, written here independently: Hamilton's largest remainder, ties to the earlier slot."""
    quota = [Fraction(n) * s for _, _, s in SLOT_SHARES]
    counts = [int(q) for q in quota]
    for i in sorted(range(len(quota)), key=lambda i: (-(quota[i] - counts[i]), i))[: n - sum(counts)]:
        counts[i] += 1
    return {name: c for (name, _, _), c in zip(SLOT_SHARES, counts)}


def dump_formats(tree: str, dotenv: str, scratch: str) -> dict:
    _setup(tree, dotenv)
    import numpy as np
    import pandas as pd
    import torch
    from eo.data import mm5b_dataset as M
    from eo.data import seg_dataset as SD
    from eo.data import temporal_vocab_nc as TVNC
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    res = {}
    tok = Path(MM5B_ROOT) / "mm5b" / "tok"
    views = pd.read_parquet(tok / "views.parquet")
    S2 = np.load(tok / "S2L2A_tok224/tokens.npy", mmap_mode="r")
    MAPS = {lv: np.load(tok / f"MAP_b4375_224_L{lv}/tokens.npy", mmap_mode="r") for lv in (1, 2, 3)}
    info = TVNC.get_modality("S2L2A")
    s2 = {"bo": int(info.bo_id), "eo": int(info.eo_id), "off": int(info.codebook_offset),
          "mid": int(TVNC.MODALITY_TO_ID["S2L2A"])}

    def spec(role, layout="map_c", fmt="mix"):
        return M.MM5BSpec(split=role, base_vocab=NC_BASE, map_layout=layout, fmt=fmt)

    def expected(view, fmt, pins, swap12=False, l3_from=None, label_bo=False):
        seq = [s2["bo"]] + (np.asarray(S2[view]).astype(np.int64) + s2["off"]).tolist() + [s2["eo"]]
        mod, lab = [0] + [s2["mid"]] * 196 + [0], [-100] * 198
        bo = dict(pins["bo"])
        if swap12:
            bo[1], bo[2] = bo[2], bo[1]
        for c in fmt:
            lv = int(c)
            src = l3_from if (lv == 3 and l3_from is not None) else view
            codes = (np.asarray(MAPS[lv][src]).astype(np.int64) + pins["slot"]).tolist()
            seq += [bo[lv]] + codes + [pins["eo_map"]]
            mod += [0] + [MAP_MODALITY] * 196 + [0]
            lab += [bo[lv] if label_bo else -100] + codes + [pins["eo_map"]]
        n, pad = len(seq), MAX_LENGTH - len(seq)
        return {"input_ids": torch.tensor(seq + [PAD] * pad), "attention_mask": torch.tensor([1] * n + [0] * pad),
                "labels": torch.tensor(lab + [-100] * pad), "position_ids": torch.arange(MAX_LENGTH),
                "modality_ids": torch.tensor(mod + [0] * pad)}

    def same(a, b):
        return all(torch.equal(a[k].long(), b[k].long()) for k in KEYS) and set(a) == set(KEYS)

    # ---------------- F2: the layout
    f2 = {"pairs": 0, "equal": 0, "blocks_compared": 0, "blocks_equal": 0, "ids_in_table": True,
          "controls": {"swap_l1_l2": [0, 0], "other_crop_l3": [0, 0], "bo_labelled": [0, 0], "full_vs_map_c_pins": [0, 0]}}
    for layout in ("map_c", "map"):
        for role in ("train", "val", "test"):
            ds = M.MM5BDataset(spec(role, layout), max_length=MAX_LENGTH, allow_test=True)
            pick = np.linspace(0, len(ds.views) - 1, 32).round().astype(int)
            vv = ds.views.view.values[pick]
            for j, v in enumerate(vv):
                v = int(v)
                other = int(ds.views.view.values[pick[(j + 1) % len(pick)]])
                if ds._sample_of[other] == ds._sample_of[v]:
                    raise RuntimeError("F2's other crop is the same crop")
                d_blocks = {}
                for f in F_ORDERS:
                    s = ds.sequence(v, fmt=f)
                    f2["pairs"] += 1
                    ok = same(s, expected(v, f, PINS[layout]))
                    f2["equal"] += ok
                    f2["ids_in_table"] &= int(s["input_ids"].max()) < PINS[layout]["total"]
                    for b, c in enumerate(f):
                        blk = {k: s[k][198 * (b + 1): 198 * (b + 2)] for k in ("input_ids", "labels", "modality_ids")}
                        if len(f) == 1:
                            d_blocks[int(c)] = blk
                    cs = f2["controls"]
                    if "1" in f or "2" in f:
                        cs["swap_l1_l2"][0] += 1
                        cs["swap_l1_l2"][1] += not same(s, expected(v, f, PINS[layout], swap12=True))
                    if "3" in f:
                        cs["other_crop_l3"][0] += 1
                        cs["other_crop_l3"][1] += not same(s, expected(v, f, PINS[layout], l3_from=other))
                    cs["bo_labelled"][0] += 1
                    cs["bo_labelled"][1] += not same(s, expected(v, f, PINS[layout], label_bo=True))
                    if layout == "map":
                        cs["full_vs_map_c_pins"][0] += 1
                        cs["full_vs_map_c_pins"][1] += not same(s, expected(v, f, PINS["map_c"]))
                for f in F_ORDERS:                               # C's and F's blocks against D's, level by level
                    s = ds.sequence(v, fmt=f)
                    for b, c in enumerate(f):
                        f2["blocks_compared"] += 1
                        f2["blocks_equal"] += all(torch.equal(s[k][198 * (b + 1): 198 * (b + 2)], d_blocks[int(c)][k])
                                                  for k in ("input_ids", "labels", "modality_ids"))
    cs = f2["controls"]
    f2["passes"] = (f2["equal"] == f2["pairs"] == 2 * 3 * 32 * 15 and f2["blocks_equal"] == f2["blocks_compared"]
                    and f2["ids_in_table"])
    f2["controls_fail"] = all(n > 0 and d > 0 for n, d in cs.values())
    f2["control_share_differing"] = {k: round(d / n, 4) for k, (n, d) in cs.items()}
    res["F2"] = f2

    # ---------------- F3: the mix
    tv = views[views.split == "train"]
    samples = np.unique(tv.sample_idx.values)
    by_sample = {int(s): g.view.to_numpy() for s, g in tv.groupby("sample_idx", sort=True)}
    f3 = {"cases": {}}
    slots = {}
    for seed in (42, 43):
        ds = M.MM5BDataset(spec("train"), max_length=MAX_LENGTH, seed=seed, batch=32)
        for e in (0, 1, 17):
            n = len(ds)
            sl = [ds.slot_at(i, e) for i in range(n)]
            slots[(seed, e)] = sl
            order = samples[np.random.default_rng([seed, e]).permutation(len(samples))][:n]
            want_views = [int(by_sample[int(s)][np.random.default_rng([seed, DRAW_KEY, e, int(s)]).integers(
                len(by_sample[int(s)]))]) for s in order]
            got_views = [ds.view_at(i, e) for i in range(n)]
            probe = np.linspace(0, n - 1, 64).round().astype(int)
            path_ok, ctl_differs = 0, 0
            for i in probe:
                ds.set_draw_epoch(e)
                a = ds[int(i)]
                b = ds.sequence(ds.draw_view(int(ds.order(e)[int(i)]), e))
                path_ok += same(a, b)
                ds.set_draw_epoch(e + 1)                         # the control: the draw epoch not set
                try:
                    c = ds.sequence(ds.draw_view(int(ds.order(e)[int(i)]), e))
                    ctl_differs += not same(a, c)
                except KeyError:
                    ctl_differs += 1
            ds.set_draw_epoch(0)
            iid = Counter(SLOT_SHARES[k][0] for k in np.random.default_rng([seed, 99, e]).choice(
                len(SLOT_SHARES), size=n, p=[float(s) for _, _, s in SLOT_SHARES]))
            f3["cases"][f"{seed}:{e}"] = {
                "n": n, "counts": dict(Counter(sl)), "counts_exact": dict(Counter(sl)) == EPOCH_COUNTS,
                "order_equal": bool(np.array_equal(ds.order(e), order)), "views_equal": got_views == want_views,
                "getitem_path_equal": f"{path_ok}/{len(probe)}", "control_epoch_unset_differs": f"{ctl_differs}/{len(probe)}",
                "control_iid_misses": dict(iid) != EPOCH_COUNTS}
    cases = f3["cases"].values()
    f3["differ_between_epochs"] = all(slots[(s, 0)] != slots[(s, 1)] and slots[(s, 1)] != slots[(s, 17)] for s in (42, 43))
    f3["differ_between_seeds"] = all(slots[(42, e)] != slots[(43, e)] for e in (0, 1, 17))
    f3["passes"] = (all(c["n"] == 5_280 and c["counts_exact"] and c["order_equal"] and c["views_equal"]
                        and c["getitem_path_equal"] == "64/64" for c in cases)
                    and f3["differ_between_epochs"] and f3["differ_between_seeds"])
    f3["controls_fail"] = all(c["control_iid_misses"] and not c["control_epoch_unset_differs"].startswith("0/")
                              for c in cases)
    res["F3"] = f3

    # ---------------- F4: the selection set
    f4 = {}
    vset = views[views.split == "val"].view.tolist()
    sel = {}
    for seed in (42, 43):
        ds = M.MM5BDataset(spec("val"), max_length=MAX_LENGTH, seed=seed)
        sel[seed] = [ds.slot_at(i) for i in range(len(ds))]
        f4[f"views_once_{seed}"] = [ds.view_at(i) for i in range(len(ds))] == vset and len(set(vset)) == len(vset) == 1_026
    want = _hamilton(1_026)
    f4["counts"] = dict(Counter(sel[42]))
    f4["counts_equal_split"] = f4["counts"] == want
    f4["identical_seeds"] = sel[42] == sel[43]
    fixed = {}
    for f in ("3", "123", "321"):
        ds = M.MM5BDataset(spec("val", fmt=f), max_length=None)
        ok = len(ds) == 1_026 and ds.required == 198 * (1 + len(f))
        for i in np.linspace(0, len(ds) - 1, 32).round().astype(int):
            s = ds[int(i)]
            ok &= [int(s["input_ids"][198 * (b + 1)]) for b in range(len(f))] == [PINS["map_c"]["bo"][int(c)] for c in f]
            ok &= int(s["attention_mask"].sum()) == 198 * (1 + len(f))
        fixed[f] = bool(ok)
    f4["fixed_formats"] = fixed
    try:
        M.MM5BDataset(spec("test"), max_length=MAX_LENGTH)
        f4["test_refused"] = False
    except PermissionError:
        f4["test_refused"] = True

    def ctl_deal(seed):
        sl = []
        for name, _, _ in SLOT_SHARES:
            sl += [name] * want[name]
        return [sl[k] for k in np.random.default_rng([seed, FORMAT_KEY]).permutation(1_026)]
    f4["control_run_seed_differs"] = ctl_deal(42) != ctl_deal(43)
    f4["passes"] = (f4["views_once_42"] and f4["views_once_43"] and f4["counts_equal_split"] and f4["identical_seeds"]
                    and all(fixed.values()) and f4["test_refused"])
    f4["controls_fail"] = f4["control_run_seed_differs"]
    res["F4"] = f4

    # ---------------- F5: the root
    f5 = {}
    roles = {}
    for role in ("train", "val", "test"):
        ds = M.MM5BDataset(spec(role), max_length=MAX_LENGTH, allow_test=True)
        roles[role] = {"crops": len(ds.samples), "views": len(ds.views), "k": sorted(set(ds.views.k.tolist()))}
    f5["roles"] = roles
    metas = {lv: json.loads((tok / f"MAP_b4375_224_L{lv}/metadata.json").read_text()) for lv in (1, 2, 3)}
    f5["metadata"] = {lv: {"level": m["level"], "arm": m["arm"], "task": m["task"], "n_views": m["n_views"],
                           "weights": m["frozen"]["weights_sha256"][:12], "palette": m["palette_sha256"][:12]}
                      for lv, m in metas.items()}
    f5["passes"] = (roles == {"train": {"crops": 5_297, "views": 42_376, "k": list(range(8))},
                              "val": {"crops": 1_026, "views": 1_026, "k": [0]},
                              "test": {"crops": 1_953, "views": 1_953, "k": [0]}}
                    and all(m["level"] == f"L{lv}" and m["arm"] == "b4375_224" and m["n_views"] == 45_355
                            for lv, m in metas.items())
                    and len({(m["frozen"]["weights_sha256"], m["palette_sha256"]) for m in metas.values()}) == 1)
    ctl = {}
    for kind in ("swapped", "absent"):
        r = Path(tempfile.mkdtemp(prefix=f"mm5b_root_{kind}_", dir=scratch))
        t = r / "mm5b" / "tok"
        t.mkdir(parents=True)
        for name in ("views.parquet", "inputs.parquet", "S2L2A_tok224"):
            (t / name).symlink_to(tok / name)
        for lv in (1, 2, 3):
            src = {1: 2, 2: 1, 3: 3}[lv] if kind == "swapped" else lv
            if kind == "absent" and lv == 3:
                d = t / "MAP_b4375_224_L3"
                d.mkdir()
                shutil.copy(tok / "MAP_b4375_224_L3/metadata.json", d / "metadata.json")
                (d / "tokens.npy").symlink_to(tok / "MAP_b4375_224_L3/tokens.npy")
                p = np.load(tok / "MAP_b4375_224_L3/present.npy").copy()
                p[int(vset[5])] = False
                np.save(d / "present.npy", p)
            else:
                (t / f"MAP_b4375_224_L{lv}").symlink_to(tok / f"MAP_b4375_224_L{src}")
        try:
            M.MM5BDataset(M.MM5BSpec(split="val", base_vocab=NC_BASE, map_layout="map_c", root=r),
                          max_length=MAX_LENGTH)
            ctl[kind] = "built"
        except RuntimeError as e:
            ctl[kind] = _norm(e, tree)
        shutil.rmtree(r)
    f5["controls"] = ctl
    f5["controls_fail"] = all(v != "built" for v in ctl.values())
    res["F5"] = f5

    # ---------------- F6: the builder
    f6 = {}
    with contextlib.redirect_stdout(sys.stderr):
        cfg = TM.compose(*MM5B_CFG)
        tr = load_dataset_from_config(cfg)
        ev = load_eval_dataset_from_config(cfg)
        direct = SD.build(cfg, "train")
    f6["train"] = {"type": type(tr).__name__, "split": tr.spec.split, "fmt": tr.spec.fmt, "layout": tr.spec.map_layout,
                   "root": str(tr.spec.root), "len": len(tr), "orders_itself": bool(getattr(tr, "orders_itself", False)),
                   "epoch_callback": type(tr.epoch_callback(verbose=False)).__name__, "max_length": tr.max_length}
    f6["eval"] = {"type": type(ev).__name__, "split": ev.spec.split, "fmt": ev.spec.fmt, "len": len(ev)}
    f6["seg_dataset_build"] = type(direct).__name__
    ref = {}
    for k, ov in REFUSALS.items():
        try:
            with contextlib.redirect_stdout(sys.stderr):
                c = TM.compose(MM5B_CFG[0], MM5B_CFG[1] + ov)
                load_dataset_from_config(c)
            ref[k] = "built"
        except Exception as e:                                       # noqa: BLE001
            ref[k] = _norm(e, tree)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            load_eval_dataset_from_config(TM.compose(MM5B_CFG[0], MM5B_CFG[1] + ["++seg.eval_split=test"]))
        ref["eval_split_test"] = "built"
    except Exception as e:                                           # noqa: BLE001
        ref["eval_split_test"] = _norm(e, tree)
    for k, kw in {"variant_wrong": {"variant": "wrong"}, "task_pastis": {"task": "pastis"}}.items():
        try:
            M.MM5BSpec(split="val", base_vocab=NC_BASE, map_layout="map_c", **kw).validate()
            ref[k] = "built"
        except Exception as e:                                       # noqa: BLE001
            ref[k] = _norm(e, tree)
    f6["refusals"] = ref
    # a refusal counts only if the dataset made it: a config that Hydra could not compose proves nothing
    f6["refused_by_hydra"] = sorted(k for k, v in ref.items() if "Could not" in v or "ConfigComposition" in v
                                    or "OverrideParse" in v)
    f6["passes"] = (f6["train"] == {"type": "MM5BDataset", "split": "train", "fmt": "mix", "layout": "map_c",
                                    "root": MM5B_ROOT, "len": 5_280, "orders_itself": True,
                                    "epoch_callback": "SegEpochCallback", "max_length": MAX_LENGTH}
                    and f6["eval"] == {"type": "MM5BDataset", "split": "val", "fmt": "mix", "len": 1_026}
                    and f6["seg_dataset_build"] == "MM5BDataset" and all(v != "built" for v in ref.values())
                    and not f6["refused_by_hydra"])
    res["F6"] = f6
    return res


# ------------------------------------------------------------------------------------------------- the gate (parent process)
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_dump(kind: str, tree: Path, out: Path, scratch: Path) -> subprocess.Popen:
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--dump", kind, "--tree", str(tree), "--dump-out",
           str(out), "--dotenv", str(REPO / ".env"), "--scratch", str(scratch)]
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
           "TMPDIR": str(scratch), "OMP_NUM_THREADS": "4"}
    log = open(out.with_suffix(".log"), "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def ast_check(parent: Path, tree: Path) -> dict:
    """seg_dataset.py: every top-level node equal but build() (whose body may only gain a first statement that hands
    the mm5b task elsewhere) and the module docstring (which may only gain lines)."""
    a = ast.parse((parent / "eo/data/seg_dataset.py").read_text())
    b = ast.parse((tree / "eo/data/seg_dataset.py").read_text())
    out = {"same_node_count": len(a.body) == len(b.body), "differing": [], "build_added": None, "docstring_added_lines": 0}
    if not out["same_node_count"]:
        return out
    for i, (x, y) in enumerate(zip(a.body, b.body)):
        if ast.dump(x) == ast.dump(y):
            continue
        if i == 0 and isinstance(x, ast.Expr) and isinstance(y, ast.Expr):      # the module docstring
            old, new = ast.literal_eval(x.value).splitlines(), ast.literal_eval(y.value).splitlines()
            it = iter(new)
            if all(any(line == n for n in it) for line in old):
                out["docstring_added_lines"] = len(new) - len(old)
                continue
        if isinstance(x, ast.FunctionDef) and isinstance(y, ast.FunctionDef) and x.name == y.name == "build":
            xs, ys = [ast.dump(s) for s in x.body], [ast.dump(s) for s in y.body]
            if (ys[1:] == xs and ast.dump(x.args) == ast.dump(y.args)
                    and isinstance(y.body[0], ast.If) and "mm5b" in ast.unparse(y.body[0].test)):
                out["build_added"] = ast.unparse(y.body[0])
                continue
        out["differing"].append(f"node {i}: {type(x).__name__} {getattr(x, 'name', '')}".strip())
    out["equal_but_the_hook"] = not out["differing"]
    return out


def f1_compare(P: dict, T: dict) -> dict:
    keys = sorted(set(P["configs"]) | set(T["configs"]))
    diff = [k for k in keys if P["configs"].get(k) != T["configs"].get(k)]
    built = [k for k in keys if all(isinstance(T["configs"][k].get(w), dict) and "error" not in T["configs"][k][w]
                                    and "compose" not in T["configs"][k] for w in ("train",))]
    sdiff = [k for k in sorted(set(P["m1_specialists"]) | set(T["m1_specialists"]))
             if P["m1_specialists"].get(k) != T["m1_specialists"].get(k)]
    return {"configs": len(keys), "configs_differing": diff, "configs_built_train": len(built),
            "specialists": sorted(T["m1_specialists"]), "specialists_differing": sdiff,
            "equal": not diff and not sdiff and len(T["m1_specialists"]) == 6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", choices=("builds", "formats"), help=argparse.SUPPRESS)
    ap.add_argument("--dump-out", help=argparse.SUPPRESS)
    ap.add_argument("--dotenv", default=str(REPO / ".env"), help=argparse.SUPPRESS)
    ap.add_argument("--scratch", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tree", default=str(REPO))
    ap.add_argument("--parent-tree", default=None)
    ap.add_argument("--parent", default="HEAD")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.dump:
        doc = dump_builds(a.tree, a.dotenv) if a.dump == "builds" else dump_formats(a.tree, a.dotenv, a.scratch)
        Path(a.dump_out).write_text(json.dumps(doc, sort_keys=True, default=str))
        return 0

    t0 = time.time()
    tree = Path(a.tree).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mm5b_formats_", dir=os.environ.get("TMPDIR")) as td:
        td = Path(td)
        if a.parent_tree:
            parent, parent_id = Path(a.parent_tree).resolve(), f"tree {Path(a.parent_tree).resolve()}"
        else:
            rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", a.parent], capture_output=True, text=True,
                                 check=True).stdout.strip()
            parent, parent_id = td / "parent", f"commit {rev}"
            parent.mkdir()
            arch = subprocess.run(["git", "-C", str(REPO), "archive", rev], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", str(parent)], input=arch, check=True)
        control = td / "control"
        shutil.copytree(parent, control, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        f = control / "eo/data/seg_dataset.py"
        s = f.read_text()
        if s.count(DRAW_LINE) != 1:
            raise SystemExit(f"{f}: the view draw's key is not the line this gate changes")
        f.write_text(s.replace(DRAW_LINE, "_DRAW_STREAM = 8 "))
        jobs = {"parent": run_dump("builds", parent, out / "builds_parent.json", td),
                "tree": run_dump("builds", tree, out / "builds_tree.json", td),
                "control": run_dump("builds", control, out / "builds_control.json", td),
                "formats": run_dump("formats", tree, out / "formats.json", td)}
        codes = {k: p.wait() for k, p in jobs.items()}
        if any(codes.values()):
            raise SystemExit(f"a dump failed: {codes} (logs in {out})")
        D = {k: json.loads((out / f"builds_{k}.json").read_text()) for k in ("parent", "tree", "control")}
        F = json.loads((out / "formats.json").read_text())
        res = {}
        ast_t, ast_c = ast_check(parent, tree), ast_check(parent, control)

    c_tree, c_ctl = f1_compare(D["parent"], D["tree"]), f1_compare(D["parent"], D["control"])
    res["F1"] = {"ast": ast_t, "builds": c_tree, "control_ast": ast_c, "control_builds": c_ctl,
                 "passes": bool(ast_t.get("equal_but_the_hook")) and ast_t.get("build_added") is not None
                 and c_tree["equal"] and c_tree["configs_built_train"] > 0,
                 "controls_fail": bool(ast_c["differing"]) and bool(c_ctl["configs_differing"] or c_ctl["specialists_differing"])}
    mm_t, mm_p = D["tree"].get("mm5b_cfg", {}), D["parent"].get("mm5b_cfg", {})
    res["F6"] = dict(F["F6"], parent_builds=mm_p, tree_builds=mm_t)
    res["F6"]["controls_fail"] = "error" in (mm_p.get("train") or {}) or "compose" in mm_p
    for k in ("F2", "F3", "F4", "F5"):
        res[k] = F[k]
    names = ("F1", "F2", "F3", "F4", "F5", "F6")
    gate = all(res[k]["passes"] and res[k]["controls_fail"] for k in names)
    files = {p: _sha(tree / p) for p in ("eo/data/mm5b_dataset.py", "eo/data/seg_dataset.py", "eo/data/map_vocab.py",
                                         "eo/scripts/verify_mm5b_formats.py")}
    rec = {"gate_pass": gate, "tree": str(tree), "parent": parent_id, "files_sha256": files,
           "seconds": round(time.time() - t0, 1), **res}
    f2, f3, f4, f5, f6 = (res[k] for k in ("F2", "F3", "F4", "F5", "F6"))
    md = ["# MM-5B's five formats: the gate (Step 4, build step 3; plan 4.14)", "",
          f"Tree `{tree}`, parent {parent_id}; mm5b_dataset sha256 `{files['eo/data/mm5b_dataset.py'][:12]}…`, "
          f"seg_dataset `{files['eo/data/seg_dataset.py'][:12]}…`.", ""]
    md += [f"- **{k}** passes {res[k]['passes']}, controls fail {res[k]['controls_fail']}" for k in names]
    md += ["",
           f"- F1: seg_dataset.py equal but the hook {ast_t.get('equal_but_the_hook')} (added: `{ast_t.get('build_added')}`; "
           f"docstring +{ast_t.get('docstring_added_lines')} lines); {c_tree['configs']} eo_seg configs, "
           f"{c_tree['configs_built_train']} building a train set, differing {c_tree['configs_differing']}; M1's "
           f"specialists {c_tree['specialists']} differing {c_tree['specialists_differing']}. Control (draw key 8): "
           f"syntax differs at {ast_c['differing']}, builds differ in {len(c_ctl['configs_differing'])} configs and "
           f"{len(c_ctl['specialists_differing'])} specialist sets",
           f"- F2: {f2['equal']}/{f2['pairs']} sequences equal the pinned builder's; map blocks equal D's "
           f"{f2['blocks_equal']}/{f2['blocks_compared']}; controls differing {f2['controls']} (shares "
           f"{f2['control_share_differing']})",
           f"- F3: " + "; ".join(f"seed:epoch {k} exact {c['counts_exact']}, order {c['order_equal']}, views "
                                 f"{c['views_equal']}, getitem {c['getitem_path_equal']}, control epoch unset "
                                 f"{c['control_epoch_unset_differs']}, iid misses {c['control_iid_misses']}"
                                 for k, c in f3["cases"].items())
           + f"; differ between epochs {f3['differ_between_epochs']}, seeds {f3['differ_between_seeds']}",
           f"- F4: counts {f4['counts']} = the split {f4['counts_equal_split']}; identical at 42 and 43 "
           f"{f4['identical_seeds']}; fixed formats {f4['fixed_formats']}; test refused {f4['test_refused']}; control "
           f"keyed on the run seed differs {f4['control_run_seed_differs']}",
           f"- F5: roles {f5['roles']}; metadata {f5['metadata']}; controls {f5['controls']}",
           f"- F6: train {f6['train']}; eval {f6['eval']}; refusals {f6['refusals']}; parent tree's mm5b config "
           f"{f6['parent_builds']}",
           "", f"**Gate: {'PASS' if gate else 'FAIL'}** ({rec['seconds']} s)"]
    (out / "gate.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    (out / "gate.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
