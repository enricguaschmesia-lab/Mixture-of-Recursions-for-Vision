#!/usr/bin/env python
"""reBEN's five formats: the gate (Paper C's consistency thread, Step 5, 5.3; `.venv`, CPU).

    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_reben_formats.py [--parent REV] [--out DIR]

eo/data/reben_dataset.py writes reBEN's patches in the five formats of the plan's 5.3 (D1-D3, C, F), and
eo/data/seg_dataset.build hands it any config whose seg.task is reben (one added hunk). The gate compares the parent
(HEAD by default, read with `git archive`) with the parent plus this step's files (MINE) laid over it, read from this
checkout: never the checkout itself, which holds other sessions' unfinished edits. Builds run in subprocesses
(`python -I`, their own tree first on sys.path), so one tree's modules never meet another's. Each check has a control
that must fail:

  R1  The existing builds are unchanged (the orchestrator's conditions 1 and 2, 16 Dec).
      (a) seg_dataset.py's syntax tree equals the parent's except for one statement added to build(), an `if` whose
          test names reben; its text diff is one hunk of added lines only.
      (b) Every eo_seg config the parent holds (A2's map tasks and mm5b_s among them), M1's map specialists at seeds 42
          and 43, MM-5B's own gate config, and the mixtures eo_consistency/hfull and hfull_cpu_smoke and eo_thread1/m0,
          m1 and m1k build the same train and eval sets on both trees: the five keys at 16 indices (draw epochs 0 and
          1 where the set has them; for a mixture, also the first 4 indices of each of its streams), by SHA-256. Each
          named mixture builds. The laid-over tree adds eo_seg/reben_s and no other config.
          Added on Thread 1's condition (16 Dec, 18:16, through the orchestrator), before this version ran: U's arms
          eo_thread1/m1u, m0u and m1ku (token set clean_lulcmap, thread1.replay.lulc_rows: map), and the arms as they
          ran under C1.3's R overrides (their done records): m1 and m1k (M1', M1'-K), m1u and m1ku (M1'-U, M1'-U-K).
          R_OVR equals eo/experiments/paper_c/c1u_u4.py's at the parent, read from its syntax tree. U's arms build with
          TERRAMESH_TRAIN_TOK_ROOT naming the gated lulcmap train root, as their runs did and c1u_u4.py's
          lulcmap_train_root does; every other build names the original (the record names each build's root). The first
          run with U's arms (18:22) named the original for them too, so neither tree built their train sets and R1
          failed on "each named mixture builds"; the root rule was added then, the rules and controls unchanged.
      (c) MM-5B's token gate (eo/scripts/verify_mm5b_tokens.py, K1-K5, against its own parent 9d43062) gives the same
          verdicts on the laid-over tree as on the parent, and K5 passes.
      Control: the parent with the view draw's key changed from 7 to 8 differs in (a) and in (b). A second control,
      the parent with each val and test view shifted by one (view_at's non-train branch), differs in every named
      mixture: m0 and m0u reach seg_dataset only through their tasks' val sets, which the draw key never touches.
  R2  The layout. 32 views of each role (test with allow_test), under all 15 formats, equal a sequence built here from
      the raw arrays (the inputs from their SOURCE roots, A4's dihedral roots at 8 i + k for train and BEN v2's at i
      for val and test; the maps from the root) with the pinned ids. C's and F's map blocks equal D's for the same view
      and level. The task rows are HEAD's mm5b_l1-l3 in map_c. Controls, each differing: L1's and L2's task rows
      swapped; L1's and L2's codes swapped; another patch's L3 codes; BO_MAP labelled; S1 before S2; a train view's
      maps with the next turn's inputs.
  R3  The mix. At batch 32, seeds 42 and 43, draw epochs 0, 1 and 17: 20,000 examples with the exact counts (3,334 of
      each D, 5,000 of C, 334 of each of F's orders 1, 2, 3 and 333 of each other); the order and the views equal
      SegDataset's keys computed here; the formats differ between epochs and between seeds; __getitem__(i) equals
      sequence(draw_view(order(e)[i], e)) with the draw epoch set; the copied constants and functions equal
      mm5b_dataset's at the parent (SLOTS, ORDERS, ALIASES, FORMAT_KEY, EVAL_KEY, canonical, apportion, deal).
      Controls: an i.i.d. draw at the same shares misses the exact counts; with the draw epoch left at e + 1 the
      sequences differ; a deal keyed on 72 differs from mm5b_dataset's on 71.
  R4  The selection set. Each of val's 4,000 views once, with the split's counts (667 of each D, 1,000 of C, 67 of
      each of F's first nine orders, 66 of each other), identical at seeds 42 and 43; a fixed format puts every view
      under it; test is refused without allow_test and gives its 4,000 views at k = 0 with it.
      Control: the deal keyed on the run's seed differs between 42 and 43.
  R5  The root. train holds 20,000 patches and 160,000 views (k 0-7), val and test 4,000 each (k 0); the three map
      artifacts are one tokenizer's and palette's over this index; 5.2's GPU gate passed, and every artifact's
      SHA-256 equals the root's manifest (written by reben_root.py inputs after that gate); every view's S2 and S1
      row equals its source root's row, all 168,000 views. Controls: a root copy with L1's and L2's artifacts swapped
      is refused, and so is one with a val view marked absent; the input copy shifted by one view differs.
  R6  The builder. eo_seg/reben_s builds a RebenDataset through lm_dataset's train and eval loaders (pretrain.py's
      path) at seeds 42 and 43, with orders_itself and an epoch callback: 20,000 examples an epoch and 4,000 eval
      views; seg_dataset.build hands it over. Each refusal fires, from the dataset and not from Hydra.
      Control: the same task on the parent tree does not build.

The rules and controls were written before any number (the plan's 5.3, 16 Dec).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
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
OUT = Path("/data/enric/reports/paper_c/consistency/reben/formats")
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
LULCMAP_TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root_lulcmap"   # token set clean_lulcmap (U's arms; c1u_u4.py's)
REBEN_ROOT = "/data/enric/data"                                  # holds reben_hier/tok
TOK = Path(REBEN_ROOT) / "reben_hier" / "tok"
ROOT_REPORT = Path("/data/enric/reports/paper_c/consistency/reben/root")
SOURCES = {"tta": Path("/data/enric/data/geobench2_tta/benv2/tok"), "ben": Path("/data/enric/data/geobench2/benv2/tok")}
MODS = ("S2L2A", "S1GRD")
KEYS = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
#: This step's files, laid over the parent (read from this checkout).
MINE = ("eo/data/reben_dataset.py", "eo/data/seg_dataset.py", "conf/pretrain_vision/eo_seg/reben_s.yaml",
        "eo/scripts/verify_reben_formats.py")
#: The pinned ids (the plan's 5.3, "Ids"): map_c's rows, slot, EO_MAP and PAD; the nc base's S2L2A and S1GRD.
PINS = {"total": 85_680, "bo": {1: 85_677, 2: 85_672, 3: 85_676}, "eo_map": 85_671, "slot": 81_296, "pad": 81_187,
        "inputs": {"S2L2A": (81_175, 81_176, 0, 1), "S1GRD": (81_177, 81_178, 15_360, 2)}}   # (BO, EO, offset, mod id)
MAP_MODALITY = 10
NC_BASE = 81_296
MAX_LENGTH = 990
#: CloudSen12's specialist recipe with reBEN's task, root, length and the compact table (R6's control, as F6's).
REBEN_CFG = ("eo_seg/s70j3_c12_b4375",
             ["seg.task=reben", f"seg.root={REBEN_ROOT}", f"max_length={MAX_LENGTH}", "model_config.vocab_size=85680"])
MM5B_CFG = ("eo_seg/s70j3_c12_b4375",
            ["seg.task=mm5b", "seg.root=/data/enric/data", "max_length=792", "model_config.vocab_size=85680"])
#: C1.3's R overrides, under which M1', M1'-K, M1'-U and M1'-U-K ran (their done records); main() holds them equal to
#: eo/experiments/paper_c/c1u_u4.py's R_OVR at the parent.
R_OVR = ("thread1.task_slots=6", "thread1.updates=3067", "num_train_steps=3067", "stop_steps=3067",
         "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=583", "save_steps=207", "eval_steps=207")
#: R1(b)'s mixtures, by label: (config, overrides). U's arms and the builds under R: Thread 1's condition (16 Dec, 18:16).
MIXTURES = {**{n: (n, ()) for n in ("eo_consistency/hfull", "eo_consistency/hfull_cpu_smoke", "eo_thread1/m0",
                                    "eo_thread1/m1", "eo_thread1/m1k", "eo_thread1/m1u", "eo_thread1/m0u",
                                    "eo_thread1/m1ku")},
            **{f"{n} +R": (n, R_OVR) for n in ("eo_thread1/m1", "eo_thread1/m1k", "eo_thread1/m1u", "eo_thread1/m1ku")}}
EVAL_VIEW_LINE = "            return int(self.views.view.values[i])\n"        # view_at's non-train branch (R1's 2nd control)
MM5B_TOKENS_PARENT = "9d4306274d839ced80c679d181714f46d5380039"   # verify_mm5b_tokens.py's own parent (its gate.json)
DRAW_LINE = "_DRAW_STREAM = 7 "
#: The mix's slots and shares, written here as the plan's 4.14 and 5.3 state them (not imported from the code under test).
F_ORDERS = ("1", "2", "3", "12", "13", "21", "23", "31", "32", "123", "132", "213", "231", "312", "321")
SLOT_SHARES = [("D1", "1", Fraction(1, 6)), ("D2", "2", Fraction(1, 6)), ("D3", "3", Fraction(1, 6)),
               ("C", "123", Fraction(1, 4))] + [(f"F{o}", o, Fraction(1, 60)) for o in F_ORDERS]
EPOCH_COUNTS = {"D1": 3_334, "D2": 3_334, "D3": 3_334, "C": 5_000,
                **{f"F{o}": (334 if j < 3 else 333) for j, o in enumerate(F_ORDERS)}}
EVAL_COUNTS = {"D1": 667, "D2": 667, "D3": 667, "C": 1_000, **{f"F{o}": (67 if j < 9 else 66) for j, o in enumerate(F_ORDERS)}}
FORMAT_KEY, EVAL_KEY, DRAW_KEY = 71, 20_261_119, 7
REFUSALS = {                        # R6: overrides on eo_seg/reben_s -> the build must raise (++: the key may be absent)
    "frames_p7": ["++seg.frames=p7"], "arm_aligned": ["++seg.arm=aligned"], "map_order_nested": ["++seg.map_order=nested"],
    "subset": ["++seg.subset=/nonexistent/subset.json"], "route_head": ["++seg.route=head"],
    "max_length_989": ["max_length=989"], "in_pinned": ["++seg.in_pinned=true"], "chain": ["++seg.chain=x"],
    "dates": ["++seg.dates=[4,5,6]"], "date_curriculum": ["++seg.date_curriculum=2"], "map_shift": ["++seg.map_shift=99"],
    "s2_crop_128": ["++seg.s2_crop=128"], "format_xyz": ["++seg.format=xyz"], "v1_table": ["model_config.vocab_size=168033"],
    "full_layout": ["model_config.vocab_size=161665"], "void_ignored": ["++seg.void=ignored"],
}
assert sum(EPOCH_COUNTS.values()) == 20_000 and sum(EVAL_COUNTS.values()) == 4_000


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


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- R1's builds (subprocess)
def _digest_ds(ds, tree: str) -> dict:
    import numpy as np
    n = len(ds)
    idx = sorted(set(np.linspace(0, n - 1, 16).round().astype(int).tolist())) if n else []
    out = {"type": type(ds).__name__, "len": n}
    if hasattr(ds, "stream_at"):                                     # a mixture: also 4 indices of each stream
        first: dict = {}
        for i in range(n):
            name = ds.stream_at(i)[0]
            if len(first.setdefault(name, [])) < 4:
                first[name].append(i)
        out["streams"] = {k: v for k, v in sorted(first.items())}
        idx = sorted(set(idx) | {i for v in first.values() for i in v})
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
    out["indices"] = len(idx)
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


def _both(TM, name, overrides, tree, load, load_eval) -> dict:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            cfg = TM.compose(name, overrides)
    except Exception as e:                                           # noqa: BLE001
        return {"compose": _norm(e, tree)}
    return {"train": _digest(lambda: load(cfg), tree), "eval": _digest(lambda: load_eval(cfg), tree)}


def dump_builds(tree: str, dotenv: str) -> dict:
    _setup(tree, dotenv)
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    L, LE = load_dataset_from_config, load_eval_dataset_from_config
    names = sorted(f"eo_seg/{p.stem}" for p in (Path(tree) / "conf/pretrain_vision/eo_seg").glob("*.yaml"))
    out = {"configs": {}, "m1_specialists": {}, "mixtures": {}}
    for name in names:
        out["configs"][name] = _both(TM, name, [], tree, L, LE)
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
                "config": entry.config, "train": _digest(lambda: L(tcfg), tree), "eval": _digest(lambda: LE(tcfg), tree)}
    for label, (name, ov) in MIXTURES.items():
        try:
            with contextlib.redirect_stdout(sys.stderr):
                lulcmap = TM.compose(name, list(ov)).multimodal.token_set == "clean_lulcmap"
        except Exception:                                            # noqa: BLE001 -- _both records the compose error
            lulcmap = False
        old = os.environ.get("TERRAMESH_TRAIN_TOK_ROOT")
        os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = LULCMAP_TRAIN_ROOT if lulcmap else (old or TRAIN_ROOT)
        try:
            out["mixtures"][label] = dict(_both(TM, name, list(ov), tree, L, LE),
                                          train_root=os.environ["TERRAMESH_TRAIN_TOK_ROOT"])
        finally:
            if old is None:
                os.environ.pop("TERRAMESH_TRAIN_TOK_ROOT", None)
            else:
                os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = old
    out["mm5b_cfg"] = _both(TM, MM5B_CFG[0], MM5B_CFG[1], tree, L, LE)
    out["reben_cfg"] = _both(TM, REBEN_CFG[0], REBEN_CFG[1], tree, L, LE)
    return out


# ------------------------------------------------------------------------------------------------- R2-R6 (subprocess)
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
    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as M                           # the parent's: R3's faithful-copy check
    from eo.data import reben_dataset as R
    from eo.data import seg_dataset as SD
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    res = {}
    views = pd.read_parquet(TOK / "views.parquet")
    vrec = views.set_index("view")
    SRC = {r: {m: np.load(d / f"{m}_tok224/tokens.npy", mmap_mode="r") for m in MODS} for r, d in SOURCES.items()}
    MAPS = {lv: np.load(TOK / f"MAP_b4375_224_L{lv}/tokens.npy", mmap_mode="r") for lv in (1, 2, 3)}
    turn = {(int(r), int(k)): int(v) for v, r, k in zip(views.view, views.row, views.k)}   # (patch row, k) -> view

    def spec(role, fmt="mix"):
        return R.RebenSpec(split=role, base_vocab=NC_BASE, map_layout="map_c", fmt=fmt)

    def expected(view, fmt, swap_rows=False, swap_codes=False, l3_from=None, label_bo=False, s1_first=False,
                 inputs_from=None):
        r = vrec.loc[int(view if inputs_from is None else inputs_from)]
        blocks = [(m, SRC[str(r["in_root"])][m][int(r["in_row"])]) for m in MODS]
        if s1_first:
            blocks = blocks[::-1]
        seq, mod, lab = [], [], []
        for m, codes in blocks:
            bo, eo, off, mid = PINS["inputs"][m]
            seq += [bo] + (np.asarray(codes).astype(np.int64) + off).tolist() + [eo]
            mod += [0] + [mid] * 196 + [0]
            lab += [-100] * 198
        rows = dict(PINS["bo"])
        if swap_rows:
            rows[1], rows[2] = rows[2], rows[1]
        for c in fmt:
            lv = int(c)
            src_lv = {1: 2, 2: 1}.get(lv, lv) if swap_codes else lv
            src = l3_from if (lv == 3 and l3_from is not None) else view
            codes = (np.asarray(MAPS[src_lv][int(src)]).astype(np.int64) + PINS["slot"]).tolist()
            seq += [rows[lv]] + codes + [PINS["eo_map"]]
            mod += [0] + [MAP_MODALITY] * 196 + [0]
            lab += [rows[lv] if label_bo else -100] + codes + [PINS["eo_map"]]
        n, pad = len(seq), MAX_LENGTH - len(seq)
        return {"input_ids": torch.tensor(seq + [PINS["pad"]] * pad), "attention_mask": torch.tensor([1] * n + [0] * pad),
                "labels": torch.tensor(lab + [-100] * pad), "position_ids": torch.arange(MAX_LENGTH),
                "modality_ids": torch.tensor(mod + [0] * pad)}

    def same(a, b):
        return all(torch.equal(a[k].long(), b[k].long()) for k in KEYS) and set(a) == set(KEYS)

    # ---------------- R2: the layout
    lay = MV.for_total(PINS["total"])
    r2 = {"pairs": 0, "equal": 0, "blocks_compared": 0, "blocks_equal": 0, "ids_in_table": True,
          "task_rows": None, "task_rows_are_mm5b": None,
          "controls": {k: [0, 0] for k in ("swap_task_rows_l1_l2", "swap_codes_l1_l2", "other_patch_l3", "bo_labelled",
                                           "s1_first", "next_turn_inputs")}}
    for role in ("train", "val", "test"):
        ds = R.RebenDataset(spec(role), max_length=MAX_LENGTH, allow_test=True)
        if r2["task_rows"] is None:
            r2["task_rows"] = {int(k): int(v) for k, v in ds.task_tokens.items()}
            r2["task_rows_are_mm5b"] = (r2["task_rows"] == {lv: int(lay.bo(f"mm5b_l{lv}")) for lv in (1, 2, 3)}
                                        == {int(k): int(v) for k, v in PINS["bo"].items()})
        pick = np.linspace(0, len(ds.views) - 1, 32).round().astype(int)
        vv = ds.views.view.values[pick]
        for j, v in enumerate(vv):
            v = int(v)
            other = int(ds.views.view.values[pick[(j + 1) % len(pick)]])
            if ds._sample_of[other] == ds._sample_of[v]:
                raise RuntimeError("R2's other patch is the same patch")
            nxt = turn[(int(vrec.loc[v]["row"]), (int(vrec.loc[v]["k"]) + 1) % 8)] if role == "train" else None
            d_blocks = {}
            for f in F_ORDERS:
                s = ds.sequence(v, fmt=f)
                r2["pairs"] += 1
                r2["equal"] += same(s, expected(v, f))
                r2["ids_in_table"] &= int(s["input_ids"].max()) < PINS["total"]
                if len(f) == 1:
                    d_blocks[int(f)] = {k: s[k][198 * 2: 198 * 3] for k in ("input_ids", "labels", "modality_ids")}
                cs = r2["controls"]
                if "1" in f or "2" in f:
                    for name, kw in (("swap_task_rows_l1_l2", {"swap_rows": True}), ("swap_codes_l1_l2", {"swap_codes": True})):
                        cs[name][0] += 1
                        cs[name][1] += not same(s, expected(v, f, **kw))
                if "3" in f:
                    cs["other_patch_l3"][0] += 1
                    cs["other_patch_l3"][1] += not same(s, expected(v, f, l3_from=other))
                cs["bo_labelled"][0] += 1
                cs["bo_labelled"][1] += not same(s, expected(v, f, label_bo=True))
                cs["s1_first"][0] += 1
                cs["s1_first"][1] += not same(s, expected(v, f, s1_first=True))
                if nxt is not None:
                    cs["next_turn_inputs"][0] += 1
                    cs["next_turn_inputs"][1] += not same(s, expected(v, f, inputs_from=nxt))
            for f in F_ORDERS:                                       # C's and F's blocks against D's, level by level
                s = ds.sequence(v, fmt=f)
                for b, c in enumerate(f):
                    lo = 198 * (2 + b)
                    r2["blocks_compared"] += 1
                    r2["blocks_equal"] += all(torch.equal(s[k][lo: lo + 198], d_blocks[int(c)][k])
                                              for k in ("input_ids", "labels", "modality_ids"))
    cs = r2["controls"]
    r2["passes"] = (r2["equal"] == r2["pairs"] == 3 * 32 * 15 and r2["blocks_equal"] == r2["blocks_compared"]
                    and r2["ids_in_table"] and bool(r2["task_rows_are_mm5b"]))
    r2["controls_fail"] = all(n > 0 and d > 0 for n, d in cs.values())
    r2["control_share_differing"] = {k: round(d / n, 4) if n else None for k, (n, d) in cs.items()}
    res["R2"] = r2

    # ---------------- R3: the mix
    tv = views[views.split == "train"]
    samples = np.unique(tv.row.values)
    by_sample = {int(s): g.view.to_numpy() for s, g in tv.groupby("row", sort=True)}
    r3 = {"cases": {}}
    slots = {}
    for seed in (42, 43):
        ds = R.RebenDataset(spec("train"), max_length=MAX_LENGTH, seed=seed, batch=32)
        for e in (0, 1, 17):
            n = len(ds)
            sl = [ds.slot_at(i, e) for i in range(n)]
            slots[(seed, e)] = sl
            order = samples[np.random.default_rng([seed, e]).permutation(len(samples))][:n]
            want_views = [int(by_sample[int(s)][np.random.default_rng([seed, DRAW_KEY, e, int(s)]).integers(
                len(by_sample[int(s)]))]) for s in order]
            o = ds.order(e)
            got_views = [ds.draw_view(int(o[i]), e) for i in range(n)]
            vprobe = np.linspace(0, n - 1, 2_000).round().astype(int)
            view_at_ok = all(ds.view_at(int(i), e) == want_views[int(i)] for i in vprobe)
            probe = np.linspace(0, n - 1, 64).round().astype(int)
            path_ok, ctl_differs = 0, 0
            for i in probe:
                ds.set_draw_epoch(e)
                a = ds[int(i)]
                b = ds.sequence(ds.draw_view(int(ds.order(e)[int(i)]), e))
                path_ok += same(a, b)
                ds.set_draw_epoch(e + 1)                             # the control: the draw epoch not set
                try:
                    c = ds.sequence(ds.draw_view(int(ds.order(e)[int(i)]), e))
                    ctl_differs += not same(a, c)
                except KeyError:
                    ctl_differs += 1
            ds.set_draw_epoch(0)
            iid = Counter(SLOT_SHARES[k][0] for k in np.random.default_rng([seed, 99, e]).choice(
                len(SLOT_SHARES), size=n, p=[float(s) for _, _, s in SLOT_SHARES]))
            r3["cases"][f"{seed}:{e}"] = {
                "n": n, "counts_exact": dict(Counter(sl)) == EPOCH_COUNTS,
                "order_equal": bool(np.array_equal(o, order)), "views_equal": got_views == want_views,
                "view_at_equal": bool(view_at_ok), "getitem_path_equal": f"{path_ok}/{len(probe)}",
                "control_epoch_unset_differs": f"{ctl_differs}/{len(probe)}", "control_iid_misses": dict(iid) != EPOCH_COUNTS}
    cases = r3["cases"].values()
    r3["counts_42_0"] = dict(Counter(slots[(42, 0)]))
    r3["differ_between_epochs"] = all(slots[(s, 0)] != slots[(s, 1)] and slots[(s, 1)] != slots[(s, 17)] for s in (42, 43))
    r3["differ_between_seeds"] = all(slots[(42, e)] != slots[(43, e)] for e in (0, 1, 17))
    deal_cases = [(20_000, (42, 71, 0)), (20_000, (43, 71, 1)), (20_000, (42, 71, 17)), (4_000, (EVAL_KEY, 71)),
                  (5_280, (42, 71, 0)), (1_026, (EVAL_KEY, 71)), (7, (1, 2, 3))]
    shares = [s for _, _, s in R.SLOTS]
    r3["copy_equal"] = {
        "SLOTS": R.SLOTS == M.SLOTS, "ORDERS": R.ORDERS == M.ORDERS, "ALIASES": R.ALIASES == M.ALIASES,
        "FORMAT_KEY": R.FORMAT_KEY == M.FORMAT_KEY == FORMAT_KEY, "EVAL_KEY": R.EVAL_KEY == M.EVAL_KEY == EVAL_KEY,
        "canonical": all(R.canonical(x) == M.canonical(x) for x in ("mix", "d1", "D2", "c", "C", "123", "321", "3", " 12 ")),
        "apportion": all(np.array_equal(R.apportion(n, shares), M.apportion(n, shares))
                         for n in (0, 1, 7, 19, 60, 1_026, 4_000, 5_280, 20_000)),
        "deal": all(np.array_equal(R.deal(n, k), M.deal(n, k)) for n, k in deal_cases)}
    r3["control_deal_key72_differs"] = not np.array_equal(R.deal(20_000, (42, 72, 0)), M.deal(20_000, (42, 71, 0)))
    r3["passes"] = (all(c["n"] == 20_000 and c["counts_exact"] and c["order_equal"] and c["views_equal"]
                        and c["view_at_equal"] and c["getitem_path_equal"] == "64/64" for c in cases)
                    and r3["differ_between_epochs"] and r3["differ_between_seeds"] and all(r3["copy_equal"].values()))
    r3["controls_fail"] = (all(c["control_iid_misses"] and not c["control_epoch_unset_differs"].startswith("0/")
                               for c in cases) and r3["control_deal_key72_differs"])
    res["R3"] = r3

    # ---------------- R4: the selection set
    r4 = {}
    vset = views[views.split == "val"].view.tolist()
    sel = {}
    for seed in (42, 43):
        ds = R.RebenDataset(spec("val"), max_length=MAX_LENGTH, seed=seed)
        sel[seed] = [ds.slot_at(i) for i in range(len(ds))]
        r4[f"views_once_{seed}"] = [ds.view_at(i) for i in range(len(ds))] == vset and len(set(vset)) == len(vset) == 4_000
    want = _hamilton(4_000)
    r4["counts"] = dict(Counter(sel[42]))
    r4["counts_equal_split"] = r4["counts"] == want == EVAL_COUNTS
    r4["identical_seeds"] = sel[42] == sel[43]
    fixed = {}
    for f in ("3", "123", "321"):
        ds = R.RebenDataset(spec("val", fmt=f), max_length=None)
        ok = len(ds) == 4_000 and ds.required == 198 * (2 + len(f))
        for i in np.linspace(0, len(ds) - 1, 32).round().astype(int):
            s = ds[int(i)]
            ok &= [int(s["input_ids"][198 * (2 + b)]) for b in range(len(f))] == [PINS["bo"][int(c)] for c in f]
            ok &= int(s["attention_mask"].sum()) == 198 * (2 + len(f))
        fixed[f] = bool(ok)
    r4["fixed_formats"] = fixed
    try:
        R.RebenDataset(spec("test"), max_length=MAX_LENGTH)
        r4["test_refused"] = False
    except PermissionError:
        r4["test_refused"] = True
    dt = R.RebenDataset(spec("test"), max_length=MAX_LENGTH, allow_test=True)
    r4["test_with_allow"] = {"len": len(dt), "k": sorted(set(dt.views.k.tolist())),
                             "views_equal": dt.views.view.tolist() == views[views.split == "test"].view.tolist()}

    def ctl_deal(seed):
        sl = []
        for name, _, _ in SLOT_SHARES:
            sl += [name] * want[name]
        return [sl[k] for k in np.random.default_rng([seed, FORMAT_KEY]).permutation(4_000)]
    r4["control_run_seed_differs"] = ctl_deal(42) != ctl_deal(43)
    r4["passes"] = (r4["views_once_42"] and r4["views_once_43"] and r4["counts_equal_split"] and r4["identical_seeds"]
                    and all(fixed.values()) and r4["test_refused"]
                    and r4["test_with_allow"] == {"len": 4_000, "k": [0], "views_equal": True})
    r4["controls_fail"] = r4["control_run_seed_differs"]
    res["R4"] = r4

    # ---------------- R5: the root
    r5 = {}
    roles = {}
    for role in ("train", "val", "test"):
        ds = R.RebenDataset(spec(role), max_length=MAX_LENGTH, allow_test=True)
        roles[role] = {"patches": len(ds.samples), "views": len(ds.views), "k": sorted(set(ds.views.k.tolist()))}
    r5["roles"] = roles
    metas = {lv: json.loads((TOK / f"MAP_b4375_224_L{lv}/metadata.json").read_text()) for lv in (1, 2, 3)}
    r5["metadata"] = {lv: {"level": m["level"], "arm": m["arm"], "task": m["task"], "n_views": m["n_views"],
                           "gpu": m["gpu"], "weights": m["frozen"]["weights_sha256"][:12], "palette": m["palette_sha256"][:12],
                           "views": m["views_sha256"][:12], "written": m["written"]} for lv, m in metas.items()}
    gate = json.loads((ROOT_REPORT / "gate_gpu.json").read_text())
    man = json.loads((TOK / "manifest.json").read_text())
    files = man.get("files", {})
    cur = {rel: _sha(TOK / rel) for rel in files}
    need = {"views.parquet", "inputs.parquet"} | {f"MAP_b4375_224_L{lv}/{n}" for lv in (1, 2, 3)
                                                  for n in ("tokens.npy", "present.npy", "metadata.json")} \
        | {f"{m}_tok224/{n}" for m in MODS for n in ("tokens.npy", "present.npy", "metadata.json")}
    r5["manifest"] = {"covers": sorted(need - set(files)) == [], "equal": cur == files,
                      "gate_sha_equal": man.get("gate_gpu", {}).get("sha256") == _sha(ROOT_REPORT / "gate_gpu.json"),
                      "gate_pass": bool(gate.get("pass")), "gate_gpu": gate.get("gpu"),
                      "gate_after_maps": all(gate.get("written", "") > m["written"] for m in metas.values()),
                      "written": man.get("written")}
    tr = (views.split == "train").to_numpy()
    in_row_rule = bool(np.array_equal(views.in_row.to_numpy(),
                                      np.where(tr, 8 * views.row.to_numpy() + views.k.to_numpy(), views.row.to_numpy()))
                       and set(views.in_root[tr]) == {"tta"} and set(views.in_root[~tr]) == {"ben"})
    inp = pd.read_parquet(TOK / "inputs.parquet")
    inputs_eq, shifted_eq = {}, {}
    for m in MODS:
        A = np.load(TOK / f"{m}_tok224/tokens.npy")
        want_rows = np.empty_like(A)
        want_rows[tr] = np.asarray(SRC["tta"][m])[views.in_row.to_numpy()[tr]]
        want_rows[~tr] = np.asarray(SRC["ben"][m])[views.in_row.to_numpy()[~tr]]
        rows = inp.row.to_numpy()
        inputs_eq[m] = bool(np.array_equal(A[rows], want_rows))
        shifted_eq[m] = float((np.roll(A, 1, axis=0)[rows] == want_rows).all(1).mean())
    r5["inputs"] = {"in_row_rule": in_row_rule, "equal_sources": inputs_eq,
                    "inputs_parquet_aligned": bool(np.array_equal(inp.view.values, views.view.values)
                                                   and np.array_equal(inp.row.values, np.arange(len(inp))))}
    r5["control_shifted_share_equal"] = shifted_eq
    r5["passes"] = (roles == {"train": {"patches": 20_000, "views": 160_000, "k": list(range(8))},
                              "val": {"patches": 4_000, "views": 4_000, "k": [0]},
                              "test": {"patches": 4_000, "views": 4_000, "k": [0]}}
                    and all(m["level"] == f"L{lv}" and m["arm"] == "b4375_224" and m["n_views"] == 168_000
                            and m["task"] == "reben" for lv, m in metas.items())
                    and len({(m["frozen"]["weights_sha256"], m["palette_sha256"], m["views_sha256"], m["gpu"])
                             for m in metas.values()}) == 1
                    and all(v is True for v in r5["manifest"].values() if isinstance(v, bool))
                    and r5["inputs"]["in_row_rule"] and all(inputs_eq.values()) and r5["inputs"]["inputs_parquet_aligned"])
    ctl = {}
    for kind in ("swapped", "absent"):
        rr = Path(tempfile.mkdtemp(prefix=f"reben_root_{kind}_", dir=scratch))
        t = rr / "reben_hier" / "tok"
        t.mkdir(parents=True)
        for name in ("views.parquet", "inputs.parquet", "S2L2A_tok224", "S1GRD_tok224"):
            (t / name).symlink_to(TOK / name)
        for lv in (1, 2, 3):
            src = {1: 2, 2: 1, 3: 3}[lv] if kind == "swapped" else lv
            if kind == "absent" and lv == 3:
                d = t / "MAP_b4375_224_L3"
                d.mkdir()
                shutil.copy(TOK / "MAP_b4375_224_L3/metadata.json", d / "metadata.json")
                (d / "tokens.npy").symlink_to(TOK / "MAP_b4375_224_L3/tokens.npy")
                p = np.load(TOK / "MAP_b4375_224_L3/present.npy").copy()
                p[int(vset[5])] = False
                np.save(d / "present.npy", p)
            else:
                (t / f"MAP_b4375_224_L{lv}").symlink_to(TOK / f"MAP_b4375_224_L{src}")
        try:
            R.RebenDataset(R.RebenSpec(split="val", base_vocab=NC_BASE, map_layout="map_c", root=rr), max_length=MAX_LENGTH)
            ctl[kind] = "built"
        except RuntimeError as e:
            ctl[kind] = _norm(e, tree)
        shutil.rmtree(rr)
    r5["controls"] = ctl
    r5["controls_fail"] = all(v != "built" for v in ctl.values()) and all(x < 1.0 for x in shifted_eq.values())
    res["R5"] = r5

    # ---------------- R6: the builder
    r6 = {}
    trains = {}
    with contextlib.redirect_stdout(sys.stderr):
        for seed in (42, 43):
            cfg = TM.compose("eo_seg/reben_s", [f"seed={seed}"])
            trains[seed] = load_dataset_from_config(cfg)
        ev = load_eval_dataset_from_config(cfg)
        direct = SD.build(cfg, "train")
    r6["train"] = {str(s): {"type": type(t).__name__, "split": t.spec.split, "fmt": t.spec.fmt, "layout": t.spec.map_layout,
                            "root": str(t.spec.root), "len": len(t), "seed": t.seed,
                            "orders_itself": bool(getattr(t, "orders_itself", False)),
                            "epoch_callback": type(t.epoch_callback(verbose=False)).__name__, "max_length": t.max_length}
                   for s, t in trains.items()}
    r6["eval"] = {"type": type(ev).__name__, "split": ev.spec.split, "fmt": ev.spec.fmt, "len": len(ev)}
    r6["seg_dataset_build"] = type(direct).__name__
    ref = {}
    for k, ov in REFUSALS.items():
        try:
            with contextlib.redirect_stdout(sys.stderr):
                load_dataset_from_config(TM.compose("eo_seg/reben_s", ov))
            ref[k] = "built"
        except Exception as e:                                       # noqa: BLE001
            ref[k] = _norm(e, tree)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            load_eval_dataset_from_config(TM.compose("eo_seg/reben_s", ["++seg.eval_split=test"]))
        ref["eval_split_test"] = "built"
    except Exception as e:                                           # noqa: BLE001
        ref["eval_split_test"] = _norm(e, tree)
    for k, kw in {"variant_wrong": {"variant": "wrong"}, "task_pastis": {"task": "pastis"},
                  "layout_full": {"map_layout": MV.FULL}}.items():
        try:
            R.RebenSpec(split="val", base_vocab=NC_BASE, **({"map_layout": "map_c"} | kw)).validate()
            ref[k] = "built"
        except Exception as e:                                       # noqa: BLE001
            ref[k] = _norm(e, tree)
    r6["refusals"] = ref
    # a refusal counts only if the dataset made it: a config that Hydra could not compose proves nothing
    r6["refused_by_hydra"] = sorted(k for k, v in ref.items() if "Could not" in v or "ConfigComposition" in v
                                    or "OverrideParse" in v)
    base = {"type": "RebenDataset", "split": "train", "fmt": "mix", "layout": "map_c", "root": REBEN_ROOT, "len": 20_000,
            "orders_itself": True, "epoch_callback": "SegEpochCallback", "max_length": MAX_LENGTH}
    r6["passes"] = (r6["train"] == {"42": dict(base, seed=42), "43": dict(base, seed=43)}
                    and r6["eval"] == {"type": "RebenDataset", "split": "val", "fmt": "mix", "len": 4_000}
                    and r6["seg_dataset_build"] == "RebenDataset" and all(v != "built" for v in ref.values())
                    and not r6["refused_by_hydra"])
    res["R6"] = r6
    return res


# ------------------------------------------------------------------------------------------------- the gate (parent process)
def run_dump(kind: str, tree: Path, out: Path, scratch: Path) -> subprocess.Popen:
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--dump", kind, "--tree", str(tree), "--dump-out",
           str(out), "--dotenv", str(REPO / ".env"), "--scratch", str(scratch)]
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
           "TMPDIR": str(scratch), "OMP_NUM_THREADS": "4"}
    log = open(out.with_suffix(".log"), "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def run_mm5b_tokens(tree: Path, out: Path, scratch: Path) -> subprocess.Popen:
    """MM-5B's token gate (REPO's copy, equal to the parent's), on `tree`, against its own parent commit."""
    cmd = [sys.executable, "-I", str(REPO / "eo/scripts/verify_mm5b_tokens.py"), "--tree", str(tree), "--parent",
           MM5B_TOKENS_PARENT, "--out", str(out)]
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
           "TMPDIR": str(scratch), "OMP_NUM_THREADS": "4"}
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "run.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))


def ast_check(parent: Path, tree: Path) -> dict:
    """seg_dataset.py: every top-level node equal but build(), whose body may only gain one `if` that hands the reben
    task elsewhere; and the text diff one hunk of added lines."""
    pa, pb = (parent / "eo/data/seg_dataset.py").read_text(), (tree / "eo/data/seg_dataset.py").read_text()
    a, b = ast.parse(pa), ast.parse(pb)
    out = {"same_node_count": len(a.body) == len(b.body), "differing": [], "build_added": None}
    hunks = [ln for ln in difflib.unified_diff(pa.splitlines(), pb.splitlines(), lineterm="", n=0)
             if ln.startswith("@@")]
    body = [ln for ln in difflib.unified_diff(pa.splitlines(), pb.splitlines(), lineterm="", n=0)
            if not ln.startswith(("@@", "---", "+++"))]
    out["diff_hunks"], out["diff_added"] = len(hunks), sum(ln.startswith("+") for ln in body)
    out["diff_removed"] = sum(ln.startswith("-") for ln in body)
    out["one_added_hunk"] = len(hunks) == 1 and out["diff_removed"] == 0 and out["diff_added"] > 0
    if not out["same_node_count"]:
        return out
    for i, (x, y) in enumerate(zip(a.body, b.body)):
        if ast.dump(x) == ast.dump(y):
            continue
        if isinstance(x, ast.FunctionDef) and isinstance(y, ast.FunctionDef) and x.name == y.name == "build":
            xs, ys = [ast.dump(s) for s in x.body], [ast.dump(s) for s in y.body]
            added = [j for j, s in enumerate(y.body) if isinstance(s, ast.If) and "'reben'" in ast.unparse(s.test)]
            if (len(ys) == len(xs) + 1 and len(added) == 1 and ys[:added[0]] + ys[added[0] + 1:] == xs
                    and ast.dump(x.args) == ast.dump(y.args)):
                out["build_added"] = ast.unparse(y.body[added[0]])
                continue
        out["differing"].append(f"node {i}: {type(x).__name__} {getattr(x, 'name', '')}".strip())
    out["equal_but_the_hook"] = not out["differing"] and out["build_added"] is not None
    return out


def parent_r_ovr(parent: Path):
    """eo/experiments/paper_c/c1u_u4.py's R_OVR at the parent, read from its syntax tree (never imported)."""
    f = parent / "eo/experiments/paper_c/c1u_u4.py"
    if not f.is_file():
        return None
    for node in ast.parse(f.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "R_OVR" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    return None


def r1_compare(P: dict, T: dict) -> dict:
    pk, tk = set(P["configs"]), set(T["configs"])
    common = sorted(pk & tk)
    diff = [k for k in common if P["configs"][k] != T["configs"][k]]
    built = [k for k in common if isinstance(T["configs"][k].get("train"), dict)
             and "error" not in T["configs"][k]["train"] and "compose" not in T["configs"][k]]
    sdiff = [k for k in sorted(set(P["m1_specialists"]) | set(T["m1_specialists"]))
             if P["m1_specialists"].get(k) != T["m1_specialists"].get(k)]
    mdiff = [k for k in MIXTURES if P["mixtures"].get(k) != T["mixtures"].get(k)]
    mbuilt = [k for k in MIXTURES if "compose" not in T["mixtures"].get(k, {"compose": 1})
              and all(isinstance(T["mixtures"][k].get(w), dict) and "error" not in T["mixtures"][k][w] for w in ("train", "eval"))
              and "error" not in json.dumps(T["mixtures"][k])]
    return {"configs": len(common), "configs_differing": diff, "configs_built_train": len(built),
            "added_configs": sorted(tk - pk), "removed_configs": sorted(pk - tk),
            "specialists": sorted(T["m1_specialists"]), "specialists_differing": sdiff,
            "mixtures_differing": mdiff, "mixtures_built": mbuilt,
            "mm5b_cfg_equal": P.get("mm5b_cfg") == T.get("mm5b_cfg"),
            "equal": (not diff and not sdiff and not mdiff and len(T["m1_specialists"]) == 6
                      and P.get("mm5b_cfg") == T.get("mm5b_cfg"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", choices=("builds", "formats"), help=argparse.SUPPRESS)
    ap.add_argument("--dump-out", help=argparse.SUPPRESS)
    ap.add_argument("--dotenv", default=str(REPO / ".env"), help=argparse.SUPPRESS)
    ap.add_argument("--scratch", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tree", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--parent", default="HEAD")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.dump:
        doc = dump_builds(a.tree, a.dotenv) if a.dump == "builds" else dump_formats(a.tree, a.dotenv, a.scratch)
        Path(a.dump_out).write_text(json.dumps(doc, sort_keys=True, default=str))
        return 0

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", "eo/scripts/verify_mm5b_tokens.py"]).returncode:
        raise SystemExit("eo/scripts/verify_mm5b_tokens.py differs from HEAD: R1(c) runs HEAD's copy")
    mine = {p: _sha(REPO / p) for p in MINE}
    with tempfile.TemporaryDirectory(prefix="reben_formats_", dir=os.environ.get("TMPDIR")) as td:
        td = Path(td)
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", a.parent], capture_output=True, text=True,
                             check=True).stdout.strip()
        parent = td / "parent"
        parent.mkdir()
        arch = subprocess.run(["git", "-C", str(REPO), "archive", rev], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(parent)], input=arch, check=True)
        tree = td / "tree"
        shutil.copytree(parent, tree, symlinks=True)
        for p in MINE:
            (tree / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / p, tree / p)
        control = td / "control"
        shutil.copytree(parent, control, symlinks=True)
        f = control / "eo/data/seg_dataset.py"
        s = f.read_text()
        if s.count(DRAW_LINE) != 1:
            raise SystemExit(f"{f}: the view draw's key is not the line this gate changes")
        f.write_text(s.replace(DRAW_LINE, "_DRAW_STREAM = 8 "))
        control_eval = td / "control_eval"                          # R1's second control: each val/test view shifted
        shutil.copytree(parent, control_eval, symlinks=True)
        f = control_eval / "eo/data/seg_dataset.py"
        s = f.read_text()
        if s.count(EVAL_VIEW_LINE) != 1:
            raise SystemExit(f"{f}: view_at's non-train branch is not the line this gate changes")
        f.write_text(s.replace(EVAL_VIEW_LINE,
                               "            return int(self.views.view.values[(i + 1) % len(self.views)])\n"))
        r_ovr_parent = parent_r_ovr(parent)
        jobs = {"parent": run_dump("builds", parent, out / "builds_parent.json", td),
                "tree": run_dump("builds", tree, out / "builds_tree.json", td),
                "control": run_dump("builds", control, out / "builds_control.json", td),
                "control_eval": run_dump("builds", control_eval, out / "builds_control_eval.json", td),
                "formats": run_dump("formats", tree, out / "formats.json", td),
                "tokens_parent": run_mm5b_tokens(parent, out / "mm5b_tokens_parent", td),
                "tokens_tree": run_mm5b_tokens(tree, out / "mm5b_tokens_tree", td)}
        codes = {k: p.wait() for k, p in jobs.items()}
        if any(codes[k] for k in ("parent", "tree", "control", "control_eval", "formats")):
            raise SystemExit(f"a dump failed: {codes} (logs in {out})")
        D = {k: json.loads((out / f"builds_{k}.json").read_text()) for k in ("parent", "tree", "control", "control_eval")}
        F = json.loads((out / "formats.json").read_text())
        ast_t, ast_c = ast_check(parent, tree), ast_check(parent, control)
    K = {}
    for k in ("parent", "tree"):
        g = out / f"mm5b_tokens_{k}" / "gate.json"
        doc = json.loads(g.read_text()) if g.is_file() else {}
        K[k] = {"exit": codes[f"tokens_{k}"], "gate_pass": doc.get("gate_pass"),
                "verdicts": {x: [doc.get(x, {}).get("passes"), doc.get(x, {}).get("controls_fail")]
                             for x in ("K1", "K2", "K3", "K4", "K5")}}
    res = {}
    c_tree, c_ctl = r1_compare(D["parent"], D["tree"]), r1_compare(D["parent"], D["control"])
    c_ctl_eval = r1_compare(D["parent"], D["control_eval"])
    r1c = {"parent": K["parent"], "tree": K["tree"],
           "same_verdicts": K["parent"]["verdicts"] == K["tree"]["verdicts"] and K["parent"]["gate_pass"] == K["tree"]["gate_pass"],
           "k5_passes": K["tree"]["verdicts"]["K5"] == [True, True]}
    r_ovr = {"gate": list(R_OVR), "c1u_u4_at_parent": None if r_ovr_parent is None else list(r_ovr_parent),
             "equal": r_ovr_parent == R_OVR}
    res["R1"] = {"ast": ast_t, "builds": c_tree, "mm5b_tokens": r1c, "control_ast": ast_c, "control_builds": c_ctl,
                 "control_eval_builds": c_ctl_eval, "r_overrides": r_ovr,
                 "mixtures": {k: [v[0], list(v[1])] for k, v in MIXTURES.items()},
                 "passes": bool(ast_t.get("equal_but_the_hook")) and ast_t["one_added_hunk"] and c_tree["equal"]
                 and c_tree["configs_built_train"] > 0 and c_tree["added_configs"] == ["eo_seg/reben_s"]
                 and not c_tree["removed_configs"] and sorted(c_tree["mixtures_built"]) == sorted(MIXTURES)
                 and r1c["same_verdicts"] and r1c["k5_passes"] and r_ovr["equal"],
                 "controls_fail": bool(ast_c["differing"]) and not ast_c["one_added_hunk"]
                 and bool(c_ctl["configs_differing"] or c_ctl["specialists_differing"] or c_ctl["mixtures_differing"])
                 and sorted(c_ctl_eval["mixtures_differing"]) == sorted(MIXTURES)}
    rb_t, rb_p = D["tree"].get("reben_cfg", {}), D["parent"].get("reben_cfg", {})
    res["R6"] = dict(F["R6"], parent_builds=rb_p, tree_builds=rb_t)
    res["R6"]["controls_fail"] = "error" in (rb_p.get("train") or {}) or "compose" in rb_p
    for k in ("R2", "R3", "R4", "R5"):
        res[k] = F[k]
    names = ("R1", "R2", "R3", "R4", "R5", "R6")
    gate = all(res[k]["passes"] and res[k]["controls_fail"] for k in names)
    rec = {"gate_pass": gate, "parent": f"commit {rev}", "mine_sha256": mine, "seconds": round(time.time() - t0, 1),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), **res}
    r1, r2, r3, r4, r5, r6 = (res[k] for k in names)
    md = ["# reBEN's five formats: the gate (Step 5, 5.3)", "",
          f"Parent commit `{rev[:12]}`, with this step's files laid over it: "
          + ", ".join(f"`{p}` `{h[:12]}…`" for p, h in mine.items()) + ".", ""]
    md += [f"- **{k}** passes {res[k]['passes']}, controls fail {res[k]['controls_fail']}" for k in names]
    md += ["",
           f"- R1 (a): seg_dataset.py equal but the hook {ast_t.get('equal_but_the_hook')} (added: "
           f"`{ast_t.get('build_added')}`); text diff {ast_t['diff_hunks']} hunk(s), +{ast_t['diff_added']} "
           f"-{ast_t['diff_removed']}. (b) {c_tree['configs']} eo_seg configs, {c_tree['configs_built_train']} building a "
           f"train set, differing {c_tree['configs_differing']}; added {c_tree['added_configs']}; M1's specialists "
           f"{len(c_tree['specialists'])} differing {c_tree['specialists_differing']}; mixtures built "
           f"{c_tree['mixtures_built']} differing {c_tree['mixtures_differing']}; MM-5B's gate config equal "
           f"{c_tree['mm5b_cfg_equal']}. (c) MM-5B's token gate: parent {K['parent']['gate_pass']} "
           f"{K['parent']['verdicts']}, laid-over tree {K['tree']['gate_pass']} {K['tree']['verdicts']}. Control (draw "
           f"key 8): syntax differs at {ast_c['differing']}, one added hunk {ast_c['one_added_hunk']}; builds differ in "
           f"{len(c_ctl['configs_differing'])} configs, {len(c_ctl['specialists_differing'])} specialist sets and "
           f"{len(c_ctl['mixtures_differing'])} mixtures ({c_ctl['mixtures_differing']}). Control (each val and test "
           f"view shifted by one): {len(c_ctl_eval['mixtures_differing'])} of {len(MIXTURES)} mixtures differ "
           f"({sorted(set(MIXTURES) - set(c_ctl_eval['mixtures_differing'])) or 'none'} equal). The R overrides equal "
           f"c1u_u4.py's at the parent {r_ovr['equal']}",
           f"- R2: {r2['equal']}/{r2['pairs']} sequences equal the pinned builder's; map blocks equal D's "
           f"{r2['blocks_equal']}/{r2['blocks_compared']}; task rows {r2['task_rows']} (MM-5B's {r2['task_rows_are_mm5b']}); "
           f"controls differing (share): {r2['control_share_differing']}",
           "- R3: " + "; ".join(f"{k}: exact {c['counts_exact']}, order {c['order_equal']}, views {c['views_equal']}, "
                                f"view_at {c['view_at_equal']}, getitem {c['getitem_path_equal']}, control epoch unset "
                                f"{c['control_epoch_unset_differs']}, iid misses {c['control_iid_misses']}"
                                for k, c in r3["cases"].items())
           + f"; differ between epochs {r3['differ_between_epochs']}, seeds {r3['differ_between_seeds']}; copy equal "
             f"{r3['copy_equal']}; control key 72 differs {r3['control_deal_key72_differs']}",
           f"- R4: counts {r4['counts']} = the split {r4['counts_equal_split']}; identical at 42 and 43 "
           f"{r4['identical_seeds']}; fixed formats {r4['fixed_formats']}; test refused {r4['test_refused']}, with "
           f"allow_test {r4['test_with_allow']}; control keyed on the run seed differs {r4['control_run_seed_differs']}",
           f"- R5: roles {r5['roles']}; metadata {r5['metadata']}; manifest {r5['manifest']}; inputs {r5['inputs']}; "
           f"controls {r5['controls']}, shifted copy's share equal {r5['control_shifted_share_equal']}",
           f"- R6: train {r6['train']}; eval {r6['eval']}; refusals {r6['refusals']}; the parent tree's reben config "
           f"{r6['parent_builds']}",
           "", f"**Gate: {'PASS' if gate else 'FAIL'}** ({rec['seconds']} s)"]
    (out / "gate.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    (out / "gate.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
