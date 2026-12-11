#!/usr/bin/env python
"""Paper C Thread 1's gate (C1.1): the compact map table (T1, T2, T10's table part), N6's map base (T2n6), S's
training path at 85,680 (T2s), and the M arms' mixture (eo/data/thread1_mix.py): its examples, replay, masks, schedule,
loss weighting, resume, branches, preflight and smoke (T3-T9, T11, T12), and item 2's lifted refusals (T10b). Every
check ships with a deliberately broken control that must fail it. `.venv`; on CPU except T10, which runs on one device
at one precision (a card for the record; CPU works). T9 and T10b read T12's run (--t12-run, or T12 in the same call).

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T1,T2,T2n6,T2s --out <dir>/cpu.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T12,T9 --out <dir>/t12_t9.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T6,T3,T4,T5,T7,T10b,T11,T8 \\
        --t12-run <T12's run directory> --out <dir>/t3_t11.json
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<titanx> python eo/scripts/verify_thread1.py --only T10 \\
        --precision fp32 --expect-gpu "GTX TITAN X" --out <dir>/t10.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T10tc --out <dir>/t10tc.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T14,T15,T16,T17,T18 --out <dir>/c14.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1.py --only T19,T19t,T19r,T20 --out <dir>/c15.json
    flock /data/enric/reports/temporal/step9/.titanx.lock env CUDA_DEVICE_ORDER=PCI_BUS_ID \\
        CUDA_VISIBLE_DEVICES=<titanx> python eo/scripts/verify_thread1.py --only T10t --expect-gpu "GTX TITAN X" \\
        --out <dir>/t10t.json

  T10t The eval path, the temporal half (C1.2's reads), on the card: A1's nc tools read an 85,680 model. On the GTX
      Titan X at fp32, N6's map base (N6 final with the map rows appended, the base rows bit-equal) under
      eo_thread1/m1: eval_forgetting.py's means equal N6 final's A1 reading (overall and per modality, within 1e-4;
      the same rows and scored tokens), and eval_temporal.py run's units (4 of them, Step 0's first 32 locations)
      equal N6 final's stored units location by location. forgetting_compare pairs the reading with N6 final's only
      when named (--base, --across-tables: tables [85,680, 81,296]); without --base, or without --across-tables, it
      refuses
                                     | the base rows shifted by one: forgetting and units move
  T10tc T10t's CPU part. eval_temporal.py report pairs an M reading with the nc base's reading only when
      --base-temporal-config names the base's config: N6 final's 90 units relabelled as read under eo_thread1/m1
      then give N6 final's report in every leaf (but run, tag, checkpoint, base_temporal_config) and, through
      pilot_margins, its verdicts. read_ckpt_m.sh (DRY_RUN): every model command names eo_thread1/<arm>; M0 beside
      N6 final across tables, M1 against M0's reading; the report names the base's config
                                     | the report without --base-temporal-config; read_ckpt_m.sh for M1 before M0's
                                       reading, and on an 81,296 checkpoint

  T3  Task examples. For each task, M1's micro-batches (the first three, the three around the stream's first epoch
      boundary, the last; >= 64 examples over >= 2 epochs; BEN's two streams, all three conditions) hold, row by row,
      the specialist's training set (load_dataset_from_config on the task's config at seed 42 and 85,680) at the same
      (epoch, position): all five keys over the micro-batch's width, the rest of the example padding; a map task's
      member is the specialist's order(e)[g % E]
                                     | the specialist at another seed: the view (and BEN's condition) draws move
  T4  Replay. Single- and four-date micro-batches (each kind's first of N6's draw epoch 28, both sides of its boundary
      with 29, its last) equal the temporal dataset built from N6's arm, whose settings equal N6's temporal_data.json,
      at N6's (epoch, index): the q-th of a kind is N6's q-th index of that kind in index order, from epoch 28
                                     | the same N6 index at the next draw epoch
  T5  Loss masks. Replay labels every real token and no padding; BEN its classes and EO_BEN after BO_BEN; each map task
      its 196 codes and EO_MAP after its task token; every label its position's input id
                                     | the labels moved one position on
  T6  Schedule. M1: 2,222 updates of 16; tasks 8 or 9 an update; replay 8,575 + 8,575, the two within one in every
      update; each task's examples its exposure exactly (BEN 240,000, PASTIS-7 28,416, CloudSen12 200,000, KuroSiwo
      108,000), each once, in 4,048 / 2,842 / 4,762 / 6,750 micro-batches; each task's longest gap <= ceil(1/rate) + 1
      updates. M0: 8 single- and 8 four-date every update. M1-K: M1's task slots, KuroSiwo's served as replay (23,900)
                                     | KuroSiwo's exposure off by one example
  T7  Loss weighting. EOTrainer under training.loss_per_microbatch, one update of M1's smoke (16 micro-batches, every
      stream) on a 2-layer model at 85,680 ids, fp32: the gradient HF steps on equals sum grad(mean_m) / 16 to 1e-6
                                     | HF's default (every labelled token alike): off by more, and equal to its own
                                       per-token reference
  T8  Resume. HF's loop (the production trainer mixin, the mixture's callback, 2 loader workers) on M1's smoke: the
      uninterrupted run is the mixture's index order; resumed from checkpoint-300, updates 301-310 equal it by content
      hash; a SequentialSampler; no set_epoch on the dataset
                                     | an order that restarts on resume (a counter of micro-batches served)
  T9  Branches (eo/train/branch.py) from T12's checkpoint-1, through pretrain.py: the same data gives update 2's weights
      and optimizer state bit for bit and the same LR; a data change (KuroSiwo as replay) is allowed with branch.json,
      continues the LR, and trains the branch's mixture
                                     | a hand copy with the branch's data record and no branch.json; branch.json over
                                       another checkpoint's weights
  T10b Item 2 on the CPU. BEN's LoRA at 85,680 trains BEN's 21 rows by id (frozen_rows, trainable_rows), the date and
      map rows a frozen tail, unmoved by AdamW's decay, the split's logits the table's; finetune.reset false is allowed
      from T12's run packaged by write_continued (it reset and trained BEN's rows) and M1-K's data, refused for M0's
      data, BEN as replay, BEN's N6 base and N6's map extension; preflight's init check passes the packaged run
                                     | the trainable rows as the table's last rows: the date and map rows move
  T11 Preflight. Every check passes on m0, m1 and m1k, and on the three S overlays at 85,680 from N6's map base
                                     | one refused case for each new rule: the thread1 block's, the run's, the replay
                                       record's, the eval sets', the layout's size, --gpus 2, the train root,
                                       pretrain_init.reset, finetune.reset from an extension, and three resumes (no
                                       record, another arm's, another run's checkpoint without branch.json); beside them
                                       --gpus 2 on N6's arm, M1's own resume and BEN at 85,680 pass
  T12 Smoke. pretrain.py, 2 updates of eo_thread1/m1_cpu_smoke on the CPU (M1 at small micro-batches): every micro-batch
      five int64 keys and the stream its content names the schedule's; each log line the scheduled streams, finite, its
      loss the mean of the micro-batches' mean losses; the init (continue, BEN's rows reset) and the data record

  C1.4's kit (2026-12-10), on the CPU. T15 and T18 use the packages T14 describes, built once a call.
  T14 The starts. The row reset's rule (extend.compact_map_rows) on N6 final's rows gives N6's map base's stored map rows
      bit for bit. write_continued packages M1' as it is, M1'-K with BO_MAP_KUROSIWO reset and M0 with its 4,384 map rows
      reset: every other row and tensor equals the checkpoint's, the reset rows are the rule's on the arm's own table, and
      each package's SHA-256 is the one thread1_read.py pins
                                     | the draw at another seed, or one row on; a reset of rows a task trained (M1''s token,
                                       M1'-K's codes or PASTIS-7's token), of an unknown task
  T15 The label curve. The two subset files are the rule's draw, nested, and the SHA-256 that config and reader name. With
      all 4,000 samples as the subset, SegSubsetDataset is S's SegDataset index for index. At 1% and 10% every pass is the
      subset once in its own order, an epoch 125 steps, an item S's sequence of the same view, val untouched. Preflight
      passes on every configuration C1.4 launches, from the packages
                                     | a draw with seed 1; one order repeated through an epoch; an edited file, a key
                                       alone, another task's, val's, 39 or repeated samples; a path that does not know a
                                       subset (the spec alone, the mixture); preflight on three broken subsets, on BEN's
                                       reset skipped from M0, and on two table sizes the task does not have
  T16 Merge (thread1_merge.py). TIES on an example worked by hand, and against a reference written entry by entry from its
      description. One adapter merged untrimmed is S's model (logits on two val maps). The planned merge: three matrices
      and the thresholds computed again in float64, each row from the adapter the rule names, the norms the base's
                                     | a trim per part, a plain mean; alpha / r read as 1; another hash, an adapter of
                                       another base, one frozen matrix off by 1e-4, BEN's adapter as a map task's
  T17 The reader: thread1_read.py selftest (R1-R9, each with controls). R9 reads S's own runs under C1.4's names and must
      find S's saves and values by itself, and name a run that never went below its start's CE
                                     | 15 broken records, each refused
  T18 The paths. 2 LoRA steps through pretrain.py of the curve at 1% from M0's package, and of BEN at 85,680 from M1''s with
      its rows kept: what is frozen is the package's bit for bit, what trains moved, and the recorded config differs from
      S's only where C1.4 changes it. Each save then decodes through its decode's path
                                     | BEN's rows kept from M0, which never trained them
  T19 C1.5's seeds 43-46 (fixed by Enric, 11 Dec): eo_thread1/m1 with R's overrides at 3,068 updates, decay 584 and
      +thread1.replay.seed=42. At every seed: six task slots an update, the spare ones served as replay, every stream
      exactly its total; N6's record holds (the replay at seed 42, the run at its own); the LR warms to 3e-4 at 153,
      stays flat through 2,484 (a save and an eval) and falls linearly to 0 at 3,068; preflight passes. Seed 42
      without the key reads M1''s own data record (site paths aside) and schedule 400750481da7
                                     | each seed at 3,067 updates; seed 43 without the key (the record check, and
                                       preflight); seed 42 with the key (its record changes); R's decay of 583
  T19t T3's rule on seed 43's mixture: its tasks' examples are their specialists' at seed 43
                                     | the specialist at seed 44
  T19r T4's comparison on seed 43's mixture: its replay is N6's micro-batches at seed 42, from draw epoch 28
                                     | seed 43's mixture with the key unset (and no record named): its replay differs
  T20 pretrain.py on the CPU, 2 updates of eo_thread1/m1_cpu_smoke, from cc0936e's tree (the code M1' ran) and from
      this one: weights, optimizer state, losses, grad norms, LRs and data record equal bit for bit. At seed 43 with
      the key, the run records the replay at seed 42 and its own seed 43
                                     | seed 43's smoke against seed 42's: the weights differ

  T1  The table (eo/data/map_vocab.py, THE COMPACT LAYOUT). map_c's ranges (the base, b4375_224's codes, EO_MAP, the
      eight BO_MAP_<task>) follow one another from 0 with no gap or overlap and end at 85,680; for_total(85,680) returns
      it and for_total(161,665) the full layout; it holds arm b4375_224 alone (every other arm and alias refused by
      slot() and by SegDataset); each of its ids is the full layout's id of the same meaning (full_ids), its record
      names map_c and the rows it selects and survives JSON; the registry is map_vocab_c at 85,680 and map_vocab at
      161,665, and a seg config is accepted at both sizes and refused at 85,679
                                     | a 161,665 record read as map_c: A2's map base under an 85,680 model, and its
                                       extension.json with only the size changed (verify_init refuses both); the
                                       full layout's slots under the name map_c (flagged); arm b4375l12_224 in map_c
                                       (flagged, and SegDataset refuses it)
  T2  The extension (extend_checkpoint.py --layout map_c). The compact extension of the temporal pilot's
      checkpoint-2960 equals the row selection (MapLayout.full_ids) of A2's b10cltrxnct_ext_map_nc_ckpt2960, tensor by
      tensor: exactly when built on the device A2 used (its extension.json's `gpu`), within 1e-6 otherwise (an
      extension's mean depends on the device); its identity check passed with both controls fired; verify_extension
      and verify_init accept it at 85,680 and refuse it at 161,665. And the full layout unchanged: --layout map,
      rebuilt with this code as A2 built its base, hashes to A2's weights, its extension.json equal in every field
      but fork_commit
                                     | the selection shifted by one row; the unextended base; map_c's build against
                                       A2's hash
  T2n6 N6's packaged map base (extend_checkpoint.py --layout map_c on N6 final, CPU), what the map S reruns start
      from: preflight's config and init-from checks pass on the three S overlays at 85,680; every tensor but the
      table bit-equal to N6 final's, the table's base rows too, its map rows the full layout's draw selected
      (recomputed from N6's rows); extension.json: identity passed, controls fired, map_c, N6's weights hash
                                     | the raw checkpoint; the package at 161,665; a record naming other weights;
                                       BEN's N6 base (continued, 81,296) under a map overlay
  T2s S's training path at 85,680 (Z10's at 161,665): 2 LoRA steps of eo_seg/s70j_b4375 through pretrain.py from
      N6's map base (CPU, fp32, weight decay 0.1): every frozen tensor bit-identical to the base, the 4,384 map rows
      and every adapter moved, trainable = adapters + 4,384 x d, saved at 85,680
                                     | the same run at 161,665 from this base: refused
  T10 The eval path, the table's part. On one device at one precision, p7j196_s42 (A2's PASTIS-7 LoRA on b4375_224,
      checkpoint-925, on A2's base) and its row selection to 85,680 give equal logits on the kept ids (within
      CACHE_ULPS rounding steps of the compute dtype at the largest logit) at the last 4 prompt positions of 16 val
      views, and the same K = 8 samples (T = 1, seed 0) on those 16 views through eo/eval/seg.generate_views, each
      size's dataset built from the run's overlay by spec_from_cfg. CloudSen12's and KuroSiwo's overlays
      (s70j3_c12_b4375, umt_kurosiwo) decode at 85,680 too: 2 views, greedy, the codes equal the 161,665 decode's
      and lie in the slot. Scoring reads raw codes and the views only (eval_seg.py score), so equal codes and equal
      task, arm, frames, split and views score equally
                                     | the selection shifted by one row: logits and samples move
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from eo.data import map_vocab as MV                         # noqa: E402

RESULTS = []
A2_BASE = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_ext_map_nc_ckpt2960")
PILOT = Path("/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_20261117_111531/checkpoint-2960")
BASE_ARM = "eo_terramesh/arm_b10ctrxnc_vanilla"
P7J = Path("/data/enric/runs/pretrain/a2_seg/p7j196_s42_20261128_141935/checkpoint-925")
P7J_CONFIG = "eo_seg/s70j_b4375"
OTHER = {"cloudsen12": "eo_seg/s70j3_c12_b4375", "kurosiwo": "eo_seg/umt_kurosiwo"}
N6_FINAL = Path("/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_n6_20261204_100011/checkpoint-23680")
N6_MAP = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680")
EMB = "model.embed_tokens.weight"


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def skip(name: str, why: str) -> None:
    RESULTS.append((name, "SKIP", why))
    print(f"[SKIP] {name}: {why}", flush=True)


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def _refused(fn) -> str:
    """'' if fn() ran, else the start of its refusal."""
    try:
        fn()
        return ""
    except (RuntimeError, ValueError, KeyError, AssertionError) as e:
        return f"{type(e).__name__}: {str(e)[:110]}"


def _ranges(lay: MV.MapLayout):
    """The layout's id ranges [start, stop) by meaning, in id order."""
    out = [("base", 0, lay.base_vocab)]
    out += [(f"slot {a}", o, o + n) for a, (o, n) in lay.slots.items()]
    out += [("EO_MAP", lay.eo_map, lay.eo_map + 1)]
    out += [(f"BO_MAP_{t}", i, i + 1) for t, i in lay.bo_map.items()]
    return sorted(out, key=lambda r: r[1])


def _tiles(lay: MV.MapLayout) -> list:
    """Problems with the layout's ranges tiling [0, total) in order: gaps, overlaps, the end."""
    p, at = [], 0
    for name, s, e in _ranges(lay):
        if s != at:
            p.append(f"{name} starts at {s}, expected {at} ({'gap' if s > at else 'overlap'})")
        at = max(at, e)
    if at != lay.total:
        p.append(f"the ranges end at {at}, total {lay.total}")
    return p


def _plan(path: Path) -> dict:
    from eo.train import clevr_init as CI
    return {"variant": CI.CONTINUE, "conversion": Path(path)}


# ---------------------------------------------------------------- T1
def t1() -> None:
    from eo.data import seg_dataset as SD
    from eo.train.clevr_init import verify_init
    from lm_dataset.modality_registry import get_registry

    lc, lf = MV.LAYOUT_C, MV.LAYOUT
    tiles, probs = _tiles(lc), MV.layout_problems(lc)
    record("T1 ranges", not tiles and not probs and lc.total == 85_680 and lc.name == MV.COMPACT,
           f"{' | '.join(f'{n} [{s}, {e})' for n, s, e in _ranges(lc)[:3])} | BO_MAP x {len(lc.bo_map)} "
           f"[{min(lc.bo_map.values())}, {max(lc.bo_map.values()) + 1}); total {lc.total}; tiling problems {tiles}, "
           f"layout_problems {probs}")
    ft, ff = MV.for_total(85_680), MV.for_total(161_665)
    other = {t: _refused(lambda t=t: MV.for_total(t)) for t in (85_679, 85_681, 81_296)}
    record("T1 for_total", ft == lc and ft.name == MV.COMPACT and ff == lf and ff.name == MV.FULL
           and all(other.values()), f"85,680 -> {ft.name}, 161,665 -> {ff.name}; refused: "
           + ", ".join(f"{t}" for t, r in other.items() if r))

    arms = sorted(set(MV.ARMS) | set(MV.ALIASES))
    taken = {a: not _refused(lambda a=a: lc.slot(a)) for a in arms}
    allowed = [a for a, ok in taken.items() if ok]
    spec_ok = not _refused(lambda: SD.SegDataset(SD.SegSpec("pastis", MV.COMPACT_ARM, "p7", "val",
                                                            map_layout=MV.COMPACT, base_vocab=lc.base_vocab)))
    record("T1 arm b4375_224 only", allowed == [MV.COMPACT_ARM] and lc.slot(MV.COMPACT_ARM) == lf.slot(MV.COMPACT_ARM)
           and spec_ok, f"slot() takes {allowed} of {len(arms)} arms and aliases, at the full layout's ids "
           f"{lc.slot(MV.COMPACT_ARM)}; SegDataset builds PASTIS-7 on map_c")

    fid = lc.full_ids()
    off, n = lc.slot(MV.COMPACT_ARM)
    meaning = (fid[: lc.base_vocab] == list(range(lc.base_vocab)) and fid[off: off + n] == list(range(off, off + n))
               and fid[lc.eo_map] == lf.eo_map and all(fid[lc.bo_map[t]] == lf.bo_map[t] for t in MV.TASKS)
               and len(fid) == lc.total and len(set(fid)) == lc.total)
    rec = lc.record()
    rec_ok = (rec == json.loads(json.dumps(rec)) and rec["name"] == MV.COMPACT
              and rec["selects"] == {"from_total": lf.total, "ranges": [[0, lc.eo_map], [lf.eo_map, lf.total]]}
              and list(rec["arms"]) == [MV.COMPACT_ARM])
    record("T1 ids keep their meaning", meaning and rec_ok,
           f"full_ids: base and codes in place, EO_MAP {lc.eo_map} -> {fid[lc.eo_map]}, BO_MAP_{MV.TASKS[0]} "
           f"{lc.bo_map[MV.TASKS[0]]} -> {fid[lc.bo_map[MV.TASKS[0]]]}, ...; record selects {rec['selects']}")

    import importlib
    regs = {}
    for size in (85_680, 161_665, 85_679):
        cfg = _compose(P7J_CONFIG, [f"model_config.vocab_size={size}"])
        reg = get_registry(cfg)
        regs[size] = (reg.__name__, int(reg.TOTAL_VOCAB_SIZE) == size)
    c_mod = importlib.import_module("eo.data.map_vocab_c")
    c_ok = (c_mod.TOTAL_VOCAB_SIZE == lc.total and c_mod.EO_MAP == lc.eo_map and c_mod.BO_MAP == lc.bo_map
            and c_mod.PAD_ID == lc.pad_id)
    record("T1 registry", regs[85_680] == ("eo.data.map_vocab_c", True) and regs[161_665] == ("eo.data.map_vocab", True)
           and regs[85_679] == ("eo.data.map_vocab", False) and c_ok,
           f"{ {k: v[0] for k, v in regs.items()} }; size accepted {[k for k, v in regs.items() if v[1]]}; "
           f"map_vocab_c's ids = map_c's: {c_ok}")

    # controls: a 161,665 record read as map_c
    r1 = _refused(lambda: verify_init(_plan(A2_BASE), lc.total, check_hash=False))
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        d = Path(td)
        doc = json.loads((A2_BASE / "extension.json").read_text())
        doc["extension"]["vocab_after"] = lc.total                     # only the size changed
        (d / "extension.json").write_text(json.dumps(doc))
        os.symlink(A2_BASE / doc["weights_file"], d / doc["weights_file"])
        r2 = _refused(lambda: verify_init(_plan(d), lc.total, check_hash=False))
    record("T1 control: A2's 161,665 base read as map_c", bool(r1) and "does not record" in r2,
           f"as is: {r1[:90]} | size patched to 85,680: {r2[:110]}")
    bad = MV.MapLayout(base_vocab=lf.base_vocab, base=lf.base, slots=lf.slots, eo_map=lf.eo_map, bo_map=lf.bo_map,
                       total=lf.total, name=MV.COMPACT)
    pb = MV.layout_problems(bad)
    record("T1 control: the full slots under the name map_c", bool(pb), f"flagged: {pb[:2]}")
    l12 = MV.MapLayout(base_vocab=lc.base_vocab, base=lc.base, slots={"b4375l12_224": lc.slot(MV.COMPACT_ARM)},
                       eo_map=lc.eo_map, bo_map=lc.bo_map, total=lc.total, name=MV.COMPACT)
    pl = MV.layout_problems(l12)
    rs = _refused(lambda: SD.SegDataset(SD.SegSpec("cloudsen12", "b4375l12_224", "single", "val",
                                                   map_layout=MV.COMPACT, base_vocab=lc.base_vocab)))
    record("T1 control: arm b4375l12_224 in map_c", bool(pl) and "b4375l12_224" in rs,
           f"flagged: {pl[:1]}; SegDataset: {rs[:90]}")


# ---------------------------------------------------------------- T2
def _load(d: Path) -> dict:
    from safetensors.torch import load_file
    f = d / "model.safetensors"
    return load_file(str(f)) if f.exists() else torch.load(d / "pytorch_model.bin", map_location="cpu")


def _equal_selection(got: dict, ref: dict, ids, exact: bool) -> tuple:
    """(ok, detail): every tensor of `got` equals `ref`'s, the table equal to ref's rows `ids`."""
    if set(got) != set(ref):
        return False, f"tensor names differ: {sorted(set(got) ^ set(ref))[:4]}"
    worst = 0.0
    for k in sorted(got):
        b = ref[k][torch.as_tensor(list(ids))] if k == EMB else ref[k]
        a = got[k]
        if a.shape != b.shape:
            return False, f"{k}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
        if exact and not torch.equal(a, b):
            return False, f"{k}: not bit-equal (max |d| {float((a.float() - b.float()).abs().max()):.3e})"
        worst = max(worst, float((a.float() - b.float()).abs().max()))
        if not exact and worst > 1e-6:
            return False, f"{k}: max |d| {worst:.3e} > 1e-6"
    return True, f"{len(got)} tensors {'bit-equal' if exact else f'within 1e-6 (max {worst:.2e})'}"


def _build(layout: str, out: Path) -> str:
    """extend_checkpoint.py --layout <layout> on the pilot's checkpoint-2960, on CPU as A2 built its base, into a new
    directory: '' or why it failed. Its log goes to /data/enric/tmp/verify_thread1_<layout>.log."""
    cmd = [sys.executable, str(REPO / "eo/scripts/extend_checkpoint.py"), "--layout", layout,
           "--arm-config", BASE_ARM, "--override", "model_config.vocab_size=81296", "--checkpoint", str(PILOT),
           "--out", str(out), "--device", "cpu", "--seed", "0"]
    t0 = time.time()
    sh = "set -a; source .env; set +a; exec " + " ".join(f"'{c}'" for c in cmd)     # .env: the token roots
    r = subprocess.run(["bash", "-c", sh], cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                       capture_output=True, text=True)
    Path(f"/data/enric/tmp/verify_thread1_{layout}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        return f"extend_checkpoint.py --layout {layout} exit {r.returncode}: {(r.stdout + r.stderr)[-300:]}"
    print(f"  built {out} in {time.time() - t0:.0f} s", flush=True)
    return ""


def t2() -> None:
    """Both extensions are built again on every run (about 2 min each on CPU), in a temporary directory."""
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp", prefix="verify_thread1_t2_") as td:
        _t2(Path(td) / "map_c", Path(td) / "map_full")


def _t2(cdir: Path, fdir: Path) -> None:
    from eo.finetune.init import verify_extension
    from eo.train.clevr_init import verify_init

    lc = MV.LAYOUT_C
    err = _build(MV.COMPACT, cdir)
    if err:
        record("T2 build", False, err)
        return
    doc = json.loads((cdir / "extension.json").read_text())
    a2 = json.loads((A2_BASE / "extension.json").read_text())
    exact = doc.get("gpu") == a2.get("gpu")
    got, ref = _load(cdir), _load(A2_BASE)
    ok, det = _equal_selection(got, ref, lc.full_ids(), exact)
    same_src = doc["source_weights_sha256"] == a2["source_weights_sha256"]
    same_draw = all(doc["extension"].get("drawn", {}).get(k, doc["extension"].get(k)) == a2["extension"][k]
                    for k in ("n_new", "vocab_after")) and all(doc["extension"][k] == a2["extension"][k]
                                                               for k in ("vocab_before", "init", "noise", "seed"))
    record("T2 extension = A2's base, rows selected", ok and same_src and same_draw,
           f"{det}; built on {doc.get('gpu')} as A2's on {a2.get('gpu')} (exact: {exact}); same source "
           f"{doc['source_weights_sha256'][:12]}: {same_src}; same draw (80,369 rows, seed, noise): {same_draw}")
    idn = doc["identity"]
    record("T2 identity", bool(idn["passed"]) and doc["control_insert_before_pad"]["fired"]
           and doc["control_untied_resize"]["fired"] and doc["layout"] == MV.COMPACT
           and doc["map_vocab"] == lc.record() and doc["extension"]["vocab_after"] == lc.total,
           f"max |dlogit| {idn['max_abs_diff']:.2e} over {idn['ids']} ids ({idn['precision']}, tol {idn['tol']}); "
           f"control 1 {doc['control_insert_before_pad']['max_abs_diff']:.3f} at id "
           f"{doc['control_insert_before_pad']['inserted_at']}, untied control fired; layout {doc['layout']}")
    acc = [_refused(lambda: verify_extension(cdir, lc.total)), _refused(lambda: verify_init(_plan(cdir), lc.total))]
    ref_ = [_refused(lambda: verify_extension(cdir, MV.TOTAL_VOCAB_SIZE, check_hash=False)),
            _refused(lambda: verify_init(_plan(cdir), MV.TOTAL_VOCAB_SIZE, check_hash=False))]
    record("T2 accepted at 85,680, refused at 161,665", not any(acc) and all(ref_),
           f"accepted: {not any(acc)} {acc}; refused at 161,665: {ref_[1][:100]}")

    sh = [i - 1 if i >= lc.base_vocab else i for i in lc.full_ids()]
    ok1, det1 = _equal_selection(got, ref, sh, exact)
    record("T2 control: the selection shifted by one row", not ok1, f"{det1}")
    src = _load(PILOT)
    ok2, det2 = _equal_selection(src, ref, lc.full_ids(), exact)
    record("T2 control: the unextended base", not ok2, f"{det2}")

    # the full layout unchanged: --layout map, rebuilt with today's code as A2 built it, is A2's base to the bit
    err = _build(MV.FULL, fdir)
    if err:
        record("T2 the full layout unchanged", False, err)
        return
    fdoc = json.loads((fdir / "extension.json").read_text())
    diff = sorted(k for k in set(fdoc) | set(a2) if k != "fork_commit" and fdoc.get(k) != a2.get(k))
    fsha = _sha256(fdir / fdoc["weights_file"])
    record("T2 the full layout unchanged", not diff and fsha == a2["weights_sha256"],
           f"--layout map rebuilt: weights {fsha[:12]} (A2's {a2['weights_sha256'][:12]}); extension.json equal to "
           f"A2's in every field but fork_commit: {not diff} {diff[:4]}")
    csha = _sha256(cdir / doc["weights_file"])
    record("T2 control: the compact build against A2's hash", csha != a2["weights_sha256"],
           f"map_c's weights {csha[:12]}")


# ---------------------------------------------------------------- T2n6
def _sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _drawn_rows(table: torch.Tensor, lay: MV.MapLayout, seed: int = 0, noise: float = 0.01) -> torch.Tensor:
    """The compact layout's new rows as extend_vocab draws them (eo/finetune/extend.py, on CPU): the FULL layout's
    80,369 rows, mean + noise * std * N(0,1) over the base rows, then the rows full_ids keeps."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mean, std = table.float().mean(0, keepdim=True), table.float().std(0, keepdim=True)
    full = (mean + noise * std * torch.randn(lay.full().n_new, table.shape[1], generator=g)).to(table.dtype)
    return full[torch.as_tensor(lay.full_ids()[lay.base_vocab:]) - lay.base_vocab]


def t2n6(package: Path, source: Path) -> None:
    """N6's packaged map base (extend_checkpoint.py --layout map_c on N6 final, on CPU): what the map S reruns start
    from. P1 preflight's config and init-from checks pass on the three S overlays at 85,680; P2 every tensor but the
    table equals the source's, the table's base rows too, and the map rows are the full layout's draw selected (from
    the source's own rows, recomputed here); P3 its extension.json: identity passed, both controls fired, layout
    map_c as map_vocab builds it now, the source's weights hash.
                                     | C1 the raw checkpoint; C2 the package at 161,665; C3 a record naming other
                                       weights; C4 BEN's N6 base (continued, 81,296) under a map overlay"""
    from eo.train import preflight as PF
    lc = MV.LAYOUT_C
    if not (package / "extension.json").exists():
        skip("T2n6", f"{package} not built")
        return
    overlays = (P7J_CONFIG, *OTHER.values())

    def run(config: str, init: Path, vocab: int):
        ctx = PF.PreflightContext(gpu_alias="titanx", run_dir=Path("/data/enric/tmp/none"),
                                  config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml", check_torch=False,
                                  overrides={"model_config.vocab_size": vocab, "finetune.init_from": str(init)})
        return PF.check_config(ctx), PF.check_init_from(ctx)

    p1 = {c: run(c, package, lc.total) for c in overlays}
    record("T2n6 P1 preflight on the S overlays at 85,680", all(a.ok and b.ok for a, b in p1.values()),
           "; ".join(f"{c}: config {a.ok}, init from {b.ok} ({b.detail[:70]})" for c, (a, b) in p1.items()))
    got, src = _load(package), _load(source)
    rest = sorted(k for k in src if k != EMB)
    same_rest = set(got) == set(src) and all(torch.equal(got[k], src[k]) for k in rest)
    t, s = got[EMB], src[EMB]
    base_rows = t.shape == (lc.total, s.shape[1]) and torch.equal(t[: lc.base_vocab], s)
    drawn = _drawn_rows(s, lc)
    map_rows = t.shape[0] == lc.total and torch.equal(t[lc.base_vocab:], drawn)
    record("T2n6 P2 tensors", same_rest and base_rows and map_rows,
           f"{len(rest)} tensors but the table bit-equal to {source.name}'s: {same_rest}; the table's "
           f"{lc.base_vocab} base rows: {base_rows}; its {lc.total - lc.base_vocab} map rows = the full draw "
           f"selected, recomputed: {map_rows}")
    doc = json.loads((package / "extension.json").read_text())
    src_sha = _sha256(source / "model.safetensors")
    ok3 = (doc["identity"]["passed"] and doc["control_insert_before_pad"]["fired"]
           and doc["control_untied_resize"]["fired"] and doc["layout"] == MV.COMPACT
           and doc["map_vocab"] == lc.record() and doc["source_weights_sha256"] == src_sha
           and doc["extension"]["vocab_after"] == lc.total and doc["weights_sha256"] == _sha256(package /
                                                                                              doc["weights_file"]))
    record("T2n6 P3 extension.json", ok3, f"identity {doc['identity']['max_abs_diff']:.2e} ({doc['identity']['precision']}"
           f", {doc['gpu']}), controls fired, layout {doc['layout']}, source {doc['source_weights_sha256'][:12]} = "
           f"{source.name}'s {src_sha[:12]}, weights {doc['weights_sha256'][:12]}")

    c1 = run(P7J_CONFIG, source, lc.total)[1]
    record("T2n6 C1 the raw checkpoint refused", not c1.ok, c1.detail[:110])
    c2 = run(P7J_CONFIG, package, MV.TOTAL_VOCAB_SIZE)
    record("T2n6 C2 the package at 161,665 refused", not c2[1].ok, c2[1].detail[:110])
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        d = Path(td)
        bad = dict(doc, weights_sha256="0" * 64)
        (d / "extension.json").write_text(json.dumps(bad))
        os.symlink(package / doc["weights_file"], d / doc["weights_file"])
        c3 = run(P7J_CONFIG, d, lc.total)[1]
    record("T2n6 C3 a record naming other weights refused", not c3.ok, c3.detail[:110])
    ben = Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_n6_ckpt23680")
    c4 = run(P7J_CONFIG, ben, lc.total)[1]
    record("T2n6 C4 BEN's N6 base under a map overlay refused", not c4.ok, c4.detail[:110])


# ---------------------------------------------------------------- T2s
def t2s(package: Path) -> None:
    """S's training path at 85,680 (gate Z10's at 161,665): 2 LoRA steps of eo_seg/s70j_b4375 through pretrain.py, from
    N6's map base, on CPU in fp32 with weight decay 0.1. Every frozen tensor stays bit-identical to the base (the
    table's 81,296 base rows among them), the 4,384 map rows and every adapter move, the trainable count is the
    adapters + 4,384 x d, the save is at 85,680, and the epoch callback set draw epoch 0.
                                     | the same run at 161,665 from this base: pretrain.py refuses it"""
    from eo.finetune.init import _load_state, _weights
    from util.env import load_dotenv
    lc = MV.LAYOUT_C
    if not (package / "extension.json").exists():
        skip("T2s", f"{package} not built")
        return
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        record("T2s", False, f"MOR_SAVE_DIR {save!r} is not under /data")
        return
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")

    def run(tag: str, vocab: int):
        rel = f"gate_thread1/{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
        out = Path(save) / "pretrain" / rel
        cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", P7J_CONFIG,
               f"name={out.name}", f"output_dir={rel}", f"wandb_run_name={out.name}", "wandb=false",
               f"model_config.vocab_size={vocab}", f"finetune.init_from={package}", "num_train_steps=2",
               "stop_steps=2", "num_warmup_steps=0", "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2",
               "eval_on_start=false", "eval_steps=1000", "total_batch_size=2", "per_device_train_batch_size=2",
               "logging_steps=1", "dataloader_num_workers=0", "precision=fp32", "weight_decay=0.1",
               "plateau_stop.enable=false", f"hydra.run.dir={out}/hydra"]     # the plateau stop needs evals
        r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=3600)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pretrain.log").write_text(r.stdout + r.stderr)
        return r, out

    t0 = time.time()
    r, out = run("t2s", lc.total)
    ck = out / "checkpoint-2"
    if r.returncode != 0 or not ck.is_dir():
        record("T2s pretrain.py at 85,680", False, f"exit {r.returncode}; log {out / 'pretrain.log'}: "
               + " | ".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
        return
    after, before = _load_state(_weights(ck)), _load_state(_weights(package))
    nb = lc.base_vocab
    emb_b = before[EMB]
    moved_frozen, checked = [], 0
    for k, v in after.items():
        if "lora_" in k or k.endswith("embed_tokens.new"):
            continue
        ref = emb_b[:nb] if k.endswith("embed_tokens.old") else before.get(k.replace(".base.weight", ".weight"))
        if ref is None:
            moved_frozen.append(f"{k}: no base tensor")
            continue
        checked += 1
        if not torch.equal(v, ref):
            moved_frozen.append(k)
    new = after.get("model.embed_tokens.new")
    new_moved = new is not None and new.shape[0] == lc.total - nb and not torch.equal(new, emb_b[nb:])
    lora_b = [k for k in after if k.endswith("lora_B")]
    adapters_moved = sum(bool(after[k].abs().sum() > 0) for k in lora_b)
    rep = json.loads((out / "finetune_init.json").read_text())
    d = emb_b.shape[1]
    want_tr = rep["lora"]["adapter_params"] + (lc.total - nb) * d
    saved_vocab = json.loads((ck / "config.json").read_text())["vocab_size"]
    cb = "SegEpochCallback: global_step 0 -> draw epoch 0" in (r.stdout + r.stderr)
    record("T2s LoRA through pretrain.py at 85,680",
           not moved_frozen and checked > 100 and new_moved and adapters_moved == len(lora_b) and len(lora_b) > 0
           and rep["trainable_params"] == want_tr and saved_vocab == lc.total and cb
           and rep.get("weights_sha256") == json.loads((package / "extension.json").read_text())["weights_sha256"],
           f"{checked} frozen tensors bit-identical to N6's map base (moved: {moved_frozen[:3]}); the "
           f"{lc.total - nb:,} map rows moved {new_moved}; {adapters_moved}/{len(lora_b)} adapters moved; trainable "
           f"{rep['trainable_params']:,} = adapters {rep['lora']['adapter_params']:,} + {lc.total - nb:,} x {d}; saved "
           f"at {saved_vocab}; epoch callback {cb}; {time.time() - t0:.0f} s, CPU fp32; {out}")
    rc, outc = run("t2s_ctl", MV.TOTAL_VOCAB_SIZE)
    msg = " | ".join(l for l in (rc.stdout + rc.stderr).strip().splitlines() if "85680" in l)[-160:]
    record("T2s control: the same run at 161,665 from N6's map base", rc.returncode != 0
           and not (outc / "checkpoint-2").exists(), f"exit {rc.returncode}: {msg}")


# ---------------------------------------------------------------- T10
def select_split_rows(model, ids):
    """In place: a LoRA model's split table (eo/finetune/lora.SplitEmbedding, no tail) becomes its rows `ids`, the
    frozen rows kept in place and the rest trainable, the head tied to it as SplitLMHead ties it."""
    from eo.finetune import lora as LR
    emb = model.model.embed_tokens
    if not isinstance(emb, LR.SplitEmbedding) or emb.tail is not None:
        raise TypeError(f"expects a SplitEmbedding without a tail, got {type(emb).__name__}")
    keep = torch.as_tensor(list(ids), dtype=torch.long)
    if not torch.equal(keep[: emb.n_old], torch.arange(emb.n_old)):
        raise ValueError("a selection keeps the frozen rows in place")
    with torch.no_grad():
        new = LR.SplitEmbedding(emb.weight.detach()[keep.to(emb.old.device)], emb.n_old, padding_idx=emb.padding_idx)
    model.model.embed_tokens = new
    model.lm_head = LR.SplitLMHead(new)
    model.config.vocab_size = len(keep)
    if hasattr(model, "vocab_size"):
        model.vocab_size = len(keep)
    return model


def t10(device: str, precision: str, expect_gpu, n_views: int, k: int, batch: int) -> None:
    from eo.data import seg_dataset as SD
    from eo.eval import seg as SEG
    from eo.eval.ben import rounding_step
    from eo.finetune.init import build_finetuned

    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        if expect_gpu and expect_gpu not in name:
            raise SystemExit(f"expected {expect_gpu}, CUDA returned {name}")
    else:
        name = "cpu"
    if not (P7J / "trainer_state.json").exists():
        skip("T10", f"{P7J} not here")
        return
    lc = MV.LAYOUT_C
    ov = [f"finetune.init_from={A2_BASE}"]
    model, cfg = build_finetuned(P7J_CONFIG, str(P7J), device=device, overrides=ov)
    if precision == "fp32":
        model.float()
    autocast = {"fp32": None, "bf16": torch.bfloat16}[precision]
    cdt = torch.float32 if autocast is None else autocast
    ctx = (lambda: torch.autocast("cuda", dtype=autocast)) if autocast is not None else SEG._null
    ids = lc.full_ids()
    comp = select_split_rows(copy.deepcopy(model), ids).eval()
    ctrl = select_split_rows(copy.deepcopy(model), [i - 1 if i >= lc.base_vocab else i for i in ids]).eval()
    idx = torch.as_tensor(ids, device=device)

    def ds_pair(config: str):
        sf = SD.spec_from_cfg(cfg if config == P7J_CONFIG else _compose(config, ov), "eval")
        sc = SD.spec_from_cfg(_compose(config, ov + [f"model_config.vocab_size={lc.total}"]), "eval")
        sf.variant = sc.variant = "full"
        seed = int(cfg.get("seed", 42))
        return (SD.SegDataset(sf, max_length=None, seed=seed), SD.SegDataset(sc, max_length=None, seed=seed))

    ds_f, ds_c = ds_pair(P7J_CONFIG)
    same_read = all(getattr(ds_f.spec, a) == getattr(ds_c.spec, a) for a in ("task", "arm", "frames", "split")) \
        and ds_c.spec.map_layout == MV.COMPACT and ds_c.lay.total == lc.total and ds_f.lay.total == MV.TOTAL_VOCAB_SIZE
    views = ds_f.views.view.values[:n_views]
    same_views = np.array_equal(views, ds_c.views.view.values[:n_views])

    # logits on the kept ids, last 4 prompt positions
    d, dx, mag, prompts_map = [], [], [], True
    with torch.no_grad():
        for v in views:
            a_ids, a_pos = ds_f.prompt(int(v), "full")
            c_ids, c_pos = ds_c.prompt(int(v), "full")
            prompts_map &= bool(torch.equal(torch.as_tensor(ids)[c_ids], a_ids) and torch.equal(a_pos, c_pos))
            with ctx():
                lf = model(input_ids=a_ids[None].to(device), position_ids=a_pos[None].to(device),
                           logits_to_keep=4).logits[0].float()[:, idx]
                lcx = comp(input_ids=c_ids[None].to(device), position_ids=c_pos[None].to(device),
                           logits_to_keep=4).logits[0].float()
                lx = ctrl(input_ids=c_ids[None].to(device), position_ids=c_pos[None].to(device),
                          logits_to_keep=4).logits[0].float()
            d.append(float((lf - lcx).abs().max()))
            dx.append(float((lf - lx).abs().max()))
            mag.append(float(torch.maximum(lf.abs(), lcx.abs()).max()))
    tol = float(SEG.CACHE_ULPS * rounding_step(torch.tensor(max(mag)), cdt))
    record("T10 logits on the kept ids", max(d) <= tol and prompts_map and same_read and same_views,
           f"{len(views)} PASTIS-7 val views, last 4 prompt positions, {precision} on {name}: max |dlogit| "
           f"{max(d):.3e} (tol {tol:.3e} = {SEG.CACHE_ULPS} steps at |logit| {max(mag):.1f}); the prompts map "
           f"through full_ids: {prompts_map}; same task/arm/frames/split and views: {same_read and same_views}")
    record("T10 control: logits under the shifted selection", min(dx) > tol, f"min over views of max |dlogit| "
           f"{min(dx):.3f} (tol {tol:.3e})")

    t0 = time.time()
    gen = {}
    for key, m, ds in (("full", model, ds_f), ("compact", comp, ds_c), ("shifted", ctrl, ds_c)):
        gen[key] = SEG.generate_views(m, ds, views, "full", k, False, 1.0, 0, batch, device, autocast=autocast)
    same = np.array_equal(gen["full"]["codes"], gen["compact"]["codes"])
    in_slot = bool((gen["compact"]["codes"] < lc.slot(MV.COMPACT_ARM)[1]).all())
    record("T10 the same K samples", same and in_slot,
           f"K = {k} at T = 1, seed 0, on {len(views)} views: codes equal {same} "
           f"({int((gen['full']['codes'] != gen['compact']['codes']).sum())} of {gen['full']['codes'].size} differ), "
           f"in the slot {in_slot}; slot mass {gen['full']['slot_mass'].mean():.4f} at 161,665, "
           f"{gen['compact']['slot_mass'].mean():.4f} at 85,680 ({time.time() - t0:.0f} s)")
    nd = int((gen["full"]["codes"] != gen["shifted"]["codes"]).sum())
    record("T10 control: samples under the shifted selection", nd > 0,
           f"{nd} of {gen['full']['codes'].size} codes differ")

    rows = []
    for task, config in OTHER.items():
        tf, tc = ds_pair(config)
        v2 = tf.views.view.values[:2]
        a = SEG.generate_views(model, tf, v2, "full", 1, True, 1.0, 0, 2, device, autocast=autocast)["codes"]
        c = SEG.generate_views(comp, tc, v2, "full", 1, True, 1.0, 0, 2, device, autocast=autocast)["codes"]
        bo = int(tc.prompt(int(v2[0]), "full")[0][-1])
        rows.append((task, bool(np.array_equal(a, c)), bool((c < tc.lay.slot(tc.spec.arm)[1]).all()),
                     bo == lc.bo_map[tc.spec.task.upper()] if tc.spec.task.upper() in lc.bo_map else False,
                     tc.spec.map_layout))
    record("T10 CloudSen12 and KuroSiwo decode at 85,680", all(r[1] and r[2] and r[3] and r[4] == MV.COMPACT
                                                               for r in rows),
           "; ".join(f"{t}: codes equal {e}, in slot {s}, prompt ends at its BO_MAP {b}, layout {lay}"
                     for t, e, s, b, lay in rows))


# ---------------------------------------------------------------- T10t: the temporal and forgetting tools at 85,680
NC_ROOT = Path("/data/enric/reports/temporal/nc")
N6_READ = NC_ROOT / "b10cltrxnct_n6" / "checkpoint-23680"                 # N6 final's A1 reading (units, report)
N6_FORGET = Path("/data/enric/reports/temporal/forgetting/b10cltrxnct_n6/checkpoint-23680")
NC_ARM = "eo_terramesh/arm_b10cltrxnct_vanilla"
READ_M = Path("/data/enric/reports/paper_c/thread1/read/read_ckpt_m.sh")
T10T_UNITS = ("t.lattice__S2L2A", "t.forecast__S2L2A", "k.forecast.S2L2A_S1GRD__S2L2A__nodate",
              "b.pair_cross__S2L2A__d594")
T10T_N, T10T_TOL = 32, 1e-4


def _shifted(src: Path, out: Path) -> Path:
    """T10t's control: N6's map base with the nc base's rows shifted by one (row i takes row i - 1's for
    1 <= i < 81,296), the map rows in place."""
    import shutil
    from safetensors.torch import load_file, save_file
    out.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(src / "model.safetensors"))
    e = sd[EMB].clone()
    e[1:81_296] = sd[EMB][:81_295]
    sd[EMB] = e
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(src / "config.json", out / "config.json")
    return out


def _cli(args, timeout: int = 4 * 3600, env=None):
    return subprocess.run([sys.executable, "-X", "faulthandler", "-u", *args], cwd=str(REPO), capture_output=True,
                          text=True, timeout=timeout, env=env)


def _means(doc: dict) -> dict:
    return {"all": doc["ce_all_body_tokens"], **{k: v["ce"] for k, v in doc["per_modality"].items()}}


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def t10t(expect_gpu) -> None:
    import shutil
    if not torch.cuda.is_available():
        skip("T10t", "eval_forgetting.py and eval_temporal.py read on a card (the GTX Titan X, by name)")
        return
    gpu = torch.cuda.get_device_name(0)
    if expect_gpu and expect_gpu not in gpu:
        raise SystemExit(f"expected {expect_gpu}, CUDA returned {gpu}")
    tmp = Path(tempfile.mkdtemp(prefix="verify_thread1_t10t_", dir=os.environ.get("TMPDIR") or None))
    ctl = _shifted(N6_MAP, tmp / "shifted")

    # forgetting: eval_forgetting.py under eo_thread1/m1 (85,680 ids) on N6's map base, and on the control
    fout, got = tmp / "forgetting", {}
    for tag, ck in (("map", N6_MAP), ("ctl", ctl)):
        r = _cli(["eo/scripts/eval_forgetting.py", "--model", "temporal", "--temporal-config", "eo_thread1/m1",
                  "--arm-config", BASE_ARM, "--precision", "fp32", "--checkpoint", str(ck), "--tag", tag,
                  "--out-root", str(fout)])
        if r.returncode:
            record(f"T10t forgetting ({tag})", False, f"exit {r.returncode}: {_tail(r)}")
            return
        got[tag] = fout / tag / ck.name
    n6_doc = json.loads((N6_FORGET / "forgetting.json").read_text())
    m_doc, c_doc = (json.loads((got[t] / "forgetting.json").read_text()) for t in ("map", "ctl"))
    ref, mm, cm = _means(n6_doc), _means(m_doc), _means(c_doc)
    d = {k: abs(mm.get(k, np.inf) - ref[k]) for k in ref}
    zn, zm = np.load(N6_FORGET / "tokens_ce.npz"), np.load(got["map"] / "tokens_ce.npz")
    same_tokens = np.array_equal(zn["rows"], zm["rows"]) and np.array_equal(zn["label_mod"], zm["label_mod"])
    tok_d = float(np.abs(zn["ce"].astype(np.float32) - zm["ce"].astype(np.float32)).max())
    record("T10t forgetting: eval_forgetting.py reads an 85,680 model",
           set(mm) == set(ref) and max(d.values()) <= T10T_TOL and same_tokens and m_doc["vocab"] == MV.TOTAL_VOCAB_SIZE_C
           and m_doc["temporal_config"] == "eo_thread1/m1" and m_doc["n_rows"] == n6_doc["n_rows"],
           f"N6's map base under eo_thread1/m1 ({m_doc['vocab']} ids, {m_doc['n_rows']} rows, {m_doc['seconds']:.0f} s "
           f"on {m_doc['gpu']}, {m_doc['precision']}): CE all {mm['all']:.6f}, N6 final's A1 reading {ref['all']:.6f}; "
           f"max |d| over all and {len(ref) - 1} modalities {max(d.values()):.2e} (tol {T10T_TOL}); the same rows "
           f"and scored tokens {same_tokens}; per-token (stored fp16) max |d| {tok_d:.4f}")
    dc = min(abs(cm.get(k, np.inf) - ref[k]) for k in ref)
    record("T10t control: forgetting with the base's rows shifted by one", dc > T10T_TOL,
           f"CE all {cm['all']:.4f} against {ref['all']:.4f}; the smallest |d| over all and the modalities {dc:.3f}")

    # forgetting_compare: beside N6 final's A1 reading only when named, across tables; refused otherwise
    fcj = tmp / "forgetting_compare.json"
    fc_args = ["eo/experiments/temporal/forgetting_compare.py", "--reading", str(got["map"])]
    r1 = _cli(fc_args + ["--base", str(N6_FORGET), "--across-tables", "--out", str(fcj)], timeout=1800)
    rep = json.loads(fcj.read_text()) if r1.returncode == 0 and fcj.exists() else {}
    r2 = _cli(fc_args, timeout=600)
    r3 = _cli(fc_args + ["--base", str(N6_FORGET)], timeout=600)
    diff = (rep.get("groups") or {}).get("all", {}).get("diff")
    record("T10t forgetting_compare beside N6 final: named, across tables",
           rep.get("tables") == [MV.TOTAL_VOCAB_SIZE_C, 81_296] and rep.get("passed") is True and diff is not None
           and abs(diff) <= T10T_TOL and r2.returncode != 0 and "pass --base" in r2.stdout + r2.stderr
           and r3.returncode != 0 and "refused: vocab" in r3.stdout + r3.stderr,
           f"--base N6 final --across-tables: tables {rep.get('tables')}, diff all {diff}, passed {rep.get('passed')}; "
           f"no --base: exit {r2.returncode} ({_tail(r2, 1)}); no --across-tables: exit {r3.returncode} "
           f"({_tail(r3, 1)})")

    # units: eval_temporal.py run under eo_thread1/m1 on Step 0's first 32 locations, against N6 final's stored units
    nout, du, dcu, missing = tmp / "nc", {}, {}, []
    for tag, ck in (("map", N6_MAP), ("ctl", ctl)):
        r = _cli(["eo/scripts/eval_temporal.py", "run", "--tag", tag, "--readings",
                  "pilot,probe_null,readings_nodate,kits_nodate", "--only", ",".join(T10T_UNITS), "--layout-tag", "nc1",
                  "--checkpoint", str(ck), "--out-root", str(nout), "--n", str(T10T_N), "--budget", "5600",
                  "--temporal-config", "eo_thread1/m1", "--expect-gpu", "TITAN X"])
        if r.returncode:
            record(f"T10t units ({tag})", False, f"exit {r.returncode}: {_tail(r)}")
            return
    for k in T10T_UNITS:
        p = {t: nout / t / n / "units" / f"{k}.npz" for t, n in (("map", N6_MAP.name), ("ctl", "shifted"))}
        pn = N6_READ / "units" / f"{k}.npz"
        if not (p["map"].exists() and p["ctl"].exists() and pn.exists()):
            missing.append(k)
            continue
        um, uc, un = np.load(p["map"]), np.load(p["ctl"]), np.load(pn)
        where = all(np.array_equal(u[f], un[f][:T10T_N]) for u in (um, uc) for f in ("locations", "t"))
        du[k] = float(np.abs(um["ce"] - un["ce"][:T10T_N]).max()) if where else float("inf")
        dcu[k] = float(np.abs(uc["ce"] - un["ce"][:T10T_N]).max()) if where else 0.0
    run_m = json.loads((nout / "map" / N6_MAP.name / "run.json").read_text())
    written = sorted(q.stem for q in (nout / "map" / N6_MAP.name / "units").glob("*.npz"))
    record("T10t units: eval_temporal.py run reads an 85,680 model",
           not missing and written == sorted(T10T_UNITS) and max(du.values()) <= T10T_TOL
           and run_m.get("temporal_config") == "eo_thread1/m1" and run_m.get("layouts") == "nc1",
           f"{len(du)} units ({', '.join(T10T_UNITS)}) on the first {T10T_N} locations, the same locations and target "
           f"dates as N6 final's: max |d mean CE| " + ", ".join(f"{v:.1e}" for v in du.values())
           + f" (tol {T10T_TOL}); run.json {run_m.get('temporal_config')}, {run_m.get('model')}; missing {missing}")
    record("T10t control: units with the base's rows shifted by one", bool(dcu) and min(dcu.values()) > T10T_TOL,
           "max |d| " + ", ".join(f"{v:.2f}" for v in dcu.values()))
    shutil.rmtree(ctl, ignore_errors=True)


def t10tc() -> None:
    """T10t's CPU part: the report's pairing, the margins, read_ckpt_m.sh's commands (module docstring, T10tc)."""
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="verify_thread1_t10tc_", dir=os.environ.get("TMPDIR") or None))

    # report and margins: an M arm's reading pairs with the nc base's only when --base-temporal-config names that
    # reading's config. N6 final's 90 units relabelled as read from N6's map base under eo_thread1/m1 (the report
    # reads units, never the model) must then give N6 final's report and margins.
    rel_out = tmp / "nc_rel"
    d_rel = rel_out / "t10t_rel" / N6_MAP.name
    shutil.copytree(N6_READ / "units", d_rel / "units")
    rj = json.loads((N6_READ / "run.json").read_text())
    rj.update(temporal_config="eo_thread1/m1", checkpoint=str(N6_MAP))
    (d_rel / "run.json").write_text(json.dumps(rj, indent=1) + "\n")
    rep_args = ["eo/scripts/eval_temporal.py", "report", "--layout-tag", "nc1", "--tag", "t10t_rel", "--checkpoint",
                str(N6_MAP), "--out-root", str(rel_out), "--base-root", str(NC_ROOT)]
    q0 = _cli(rep_args, timeout=3600)
    q1 = _cli(rep_args + ["--base-temporal-config", NC_ARM], timeout=3600)
    rel = json.loads((d_rel / "report.json").read_text()) if q1.returncode == 0 else {}
    n6r = json.loads((N6_READ / "report.json").read_text())
    drop = {"run", "tag", "checkpoint", "base_temporal_config"}
    a_, b_ = (dict(_leaves({k: v for k, v in x.items() if k not in drop})) for x in (rel, n6r))
    off = sorted(k for k in set(a_) | set(b_) if a_.get(k) != b_.get(k))
    frel = tmp / "forgetting_rel"
    (frel / "t10t_rel" / N6_MAP.name).mkdir(parents=True)
    shutil.copy(N6_FORGET / "forgetting_compare.json", frel / "t10t_rel" / N6_MAP.name / "forgetting_compare.json")
    q2 = _cli(["eo/experiments/temporal/pilot_margins.py", "--tag", "t10t_rel", "--checkpoint", N6_MAP.name, "--pass",
               "full", "--out-root", str(rel_out), "--forgetting-root", str(frel)], timeout=1800)
    mrel = json.loads((d_rel / "margins.json").read_text()) if q2.returncode == 0 else {}
    mn6 = json.loads((N6_READ / "margins.json").read_text())
    record("T10tc report and margins: paired with the nc base's reading by name",
           q1.returncode == 0 and bool(rel) and not off and rel.get("base_temporal_config") == NC_ARM
           and q2.returncode == 0 and mrel.get("verdicts") == mn6.get("verdicts"),
           f"--base-temporal-config {NC_ARM}: exit {q1.returncode}, {len(a_)} report leaves equal to N6 final's but "
           f"{len(off)} {off[:4]}; margins: exit {q2.returncode}, {len(mrel.get('verdicts', {}))} verdict groups "
           f"equal to N6 final's: {mrel.get('verdicts') == mn6.get('verdicts')}")
    record("T10tc control: the same report without naming the base's config", q0.returncode != 0
           and "not paired" in q0.stdout + q0.stderr, f"exit {q0.returncode}: {_tail(q0, 1)}")

    # the read script (read_ckpt_m.sh, DRY_RUN=1): every model command at 85,680, M0 beside N6 final, M1 with M0
    m0 = tmp / "m0_reading"                   # a stand-in: the script checks only that M0's forgetting.json exists
    m0.mkdir()
    shutil.copy(N6_FORGET / "forgetting.json", m0 / "forgetting.json")
    env = dict(os.environ, DRY_RUN="1", READ_ROOT=str(tmp / "read"))
    env.pop("M0_READING", None)
    sh = {}
    for arm, ck, extra in (("m0", N6_MAP, {}), ("m1", N6_MAP, {"M0_READING": str(m0)}),
                           ("m1_no_m0", N6_MAP, {}), ("n6", N6_FINAL, {})):
        a_arm = {"m1_no_m0": "m1", "n6": "m0"}.get(arm, arm)
        sh[arm] = subprocess.run(["bash", str(READ_M), a_arm, "t10t_dry", str(ck)], capture_output=True, text=True,
                                 env=dict(env, **extra))
    cmds = {k: [x[5:] for x in sh[k].stdout.splitlines() if x.startswith("DRY: ")] for k in ("m0", "m1")}

    def has(k, *parts):
        return any(all(p in c for p in parts) for c in cmds[k])
    model_cmds = {k: [c for c in cmds[k] if "eval_forgetting.py" in c or "run_units.sh" in c] for k in cmds}
    ok = (all(sh[k].returncode == 0 for k in ("m0", "m1")) and len(model_cmds["m0"]) == 5 == len(model_cmds["m1"])
          and all(f"--temporal-config eo_thread1/{k}" in c for k in model_cmds for c in model_cmds[k])
          and has("m0", "forgetting_compare.py", f"--base {N6_FORGET}", "--across-tables")
          and has("m1", "forgetting_compare.py", f"--base {m0}") and not has("m1", "--across-tables")
          and all(has(k, "eval_temporal.py report", f"--base-root {NC_ROOT}", f"--base-temporal-config {NC_ARM}")
                  for k in cmds)
          and all(has(k, "pilot_margins.py", "--pass full") for k in cmds))
    record("T10tc read_ckpt_m.sh: its commands (DRY_RUN)", ok,
           f"m0: {len(cmds['m0'])} commands, beside N6 final across tables; m1: {len(cmds['m1'])}, against M0's "
           f"reading; each of {len(model_cmds['m0'])} model commands per arm names eo_thread1/<arm>; the report names "
           f"{NC_ARM}")
    record("T10tc control: read_ckpt_m.sh refuses M1 before M0's reading, and an 81,296 checkpoint",
           sh["m1_no_m0"].returncode == 2 and sh["n6"].returncode == 2,
           f"{_tail(sh['m1_no_m0'], 1)} | {_tail(sh['n6'], 1)}")


# ---------------------------------------------------------------- T12 and T9: pretrain.py on the CPU
SMOKE = "eo_thread1/m1_cpu_smoke"
M_START_SHA = "ab89c9702607182931b4c50ed15898d4e8955b905bc4cf3c1d13194a8d15d97d"   # checkpoint-20720 at 85,680
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
THREADS = 3                                  # every CPU run alike, so that a branch replays its source bit for bit
RUNS = {}                                    # T12's run directory, which T9 branches from


def _save_dir() -> Path:
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    return Path(save)


def _pretrain(rel: str, config: str, overrides=(), resume: bool = False, timeout: int = 10800, repo: Path = REPO):
    """pretrain.py on the CPU at THREADS threads into SAVE_DIR/pretrain/<rel>: (CompletedProcess, run directory).
    `repo`: the tree whose pretrain.py runs (T20 runs the code M1' ran beside this one)."""
    out = _save_dir() / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", config,
           f"name={out.name}", f"output_dir={rel}", f"wandb_run_name={out.name}", "wandb=false",
           f"hydra.run.dir={out}/hydra{'_resume' if resume else ''}"] + list(overrides)
    if resume:
        cmd.append("resume_from_checkpoint=true")
    r = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, timeout=timeout)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("pretrain_resume.log" if resume else "pretrain.log")).write_text(r.stdout + r.stderr)
    return r, out


def _tail(r, n: int = 3) -> str:
    return " | ".join((r.stdout + r.stderr).strip().splitlines()[-n:])[-400:]


def _log_lines(ck: Path) -> dict:
    """{step: training log line} from a checkpoint's trainer_state.json."""
    hist = json.loads((ck / "trainer_state.json").read_text())["log_history"]
    return {int(h["step"]): h for h in hist if "loss" in h and not any(k.startswith("eval_") for k in h)}


def _scheduled(p, update: int) -> dict:
    """{stream, as eo/train/stream_losses names it: micro-batches} of update `update` (1-based) in a plan's schedule."""
    from eo.data import thread1_mix as TM
    M, out = p.microbatches, {}
    for c in p.schedule.codes[(update - 1) * M: update * M]:
        s = TM.STREAMS[int(c)]
        s = "ben" if s.startswith("ben") else s
        out[s] = out.get(s, 0) + 1
    return out


def _streams_logged(line: dict) -> dict:
    return {k[len("loss_stream_"):]: float(v) for k, v in line.items() if k.startswith("loss_stream_")}


def _line_problems(line: Optional[dict], want: dict, M: int, step: int) -> list:
    """A training log line against its update's schedule: the streams logged are the scheduled ones, every value is
    finite, and the logged loss is the mean of the micro-batches' mean losses (training.loss_per_microbatch), i.e.
    the scheduled counts times the per-stream losses over M, to their 4-decimal rounding."""
    if line is None:
        return [f"no training log line at step {step}"]
    got = _streams_logged(line)
    if set(got) != set(want):
        return [f"step {step}: streams logged {sorted(got)}, scheduled {sorted(want)}"]
    out = []
    vals = list(got.values()) + [float(line["loss"]), float(line.get("grad_norm", 0.0))]
    if not np.isfinite(vals).all():
        out.append(f"step {step}: a non-finite value")
    mix = sum(want[s] * got[s] for s in want) / M
    if abs(mix - float(line["loss"])) > 2e-4:
        out.append(f"step {step}: loss {line['loss']} is not the micro-batches' mean {mix:.5f}")
    return out


def t12() -> None:
    """M1's wiring through pretrain.py on the CPU: 2 updates of eo_thread1/m1_cpu_smoke (module docstring)."""
    from eo.data import thread1_mix as TM
    from eo.train.stream_losses import StreamClassifier
    t0 = time.time()
    _save_dir()
    cfg = TM.compose(SMOKE)
    p = TM.plan(cfg)
    # In process: the two updates' micro-batches have the five keys, and the stream read from each one's content is
    # the one the schedule names.
    ds = TM.build_train(cfg)
    sc = StreamClassifier(int(cfg.model_config.vocab_size))
    bad_keys, bad_stream = [], []
    for i in range(2 * ds.microbatches_per_update):
        b = ds[i]
        s, _ = ds.stream_at(i)
        if sorted(b) != sorted(TM.KEYS) or any(v.dtype != torch.long or v.shape != b["input_ids"].shape
                                               for v in b.values()):
            bad_keys.append(i)
        if sc.classify(b["input_ids"]) != ("ben" if s.startswith("ben") else s):
            bad_stream.append((i, s, sc.classify(b["input_ids"])))
    rel = f"gate_thread1/{time.strftime('%Y%m%d_%H%M%S')}_t12"
    r, out = _pretrain(rel, SMOKE)
    RUNS["t12"] = out
    ck1, ck2 = out / "checkpoint-1", out / "checkpoint-2"
    name = "T12 smoke: pretrain.py, 2 updates of M1 on the CPU"
    if r.returncode != 0 or not ck1.is_dir() or not ck2.is_dir():
        record(name, False, f"exit {r.returncode}; {out / 'pretrain.log'}: {_tail(r)}")
        return
    lines = _log_lines(ck2)
    problems = [q for u in (1, 2) for q in _line_problems(lines.get(u), _scheduled(p, u), p.microbatches, u)]
    pi = json.loads((out / "pretrain_init.json").read_text())
    rep = pi.get("reset_report") or {}
    td = json.loads((out / "temporal_data.json").read_text())
    vocab = json.loads((ck2 / "config.json").read_text()).get("vocab_size")
    init_ok = (pi.get("variant") == "continue" and pi.get("reset") == "ben" and pi.get("lora") is None
               and pi.get("conversion_weights_sha256") == M_START_SHA and list(rep.get("rows", [])) == [81188, 81209])
    seen = sorted(set().union(*(set(_streams_logged(h)) for h in lines.values())))
    ok = (not bad_keys and not bad_stream and not problems and init_ok and td == p.settings and vocab == 85680
          and seen == sorted(("single", "temporal", "ben", "pastis", "cloudsen12", "kurosiwo")))
    lines_ok = problems or "each line: the scheduled streams, finite, loss = the micro-batch mean"
    losses = [lines[u]["loss"] for u in sorted(lines)]
    src = str(pi.get("conversion_weights_sha256"))[:12]
    record(name, ok, f"{len(bad_keys)} of 32 micro-batches off the five int64 keys, {len(bad_stream)} whose content "
           f"names another stream than the schedule {bad_stream[:2]}; exit 0, checkpoint-1 and -2 at {vocab} ids; losses "
           f"{losses}, streams logged {seen}; {lines_ok}; init: continue from {src}, reset {pi.get('reset')} rows "
           f"{rep.get('rows')}; data record = the plan's settings {td == p.settings}; {time.time() - t0:.0f} s, "
           f"{THREADS} threads; {out}")


def _max_diff(a: Path, b: Path) -> float:
    from eo.finetune.init import _load_state, _weights
    sa, sb = _load_state(_weights(a)), _load_state(_weights(b))
    if set(sa) != set(sb):
        return float("inf")
    return max(float((sa[k].double() - sb[k].double()).abs().max()) for k in sa)


def _opt_diff(a: Path, b: Path) -> float:
    oa = torch.load(a / "optimizer.pt", weights_only=False, map_location="cpu")["state"]
    ob = torch.load(b / "optimizer.pt", weights_only=False, map_location="cpu")["state"]
    if set(oa) != set(ob):
        return float("inf")
    return max(float((oa[i][k].double() - ob[i][k].double()).abs().max()) for i in oa for k in oa[i])


def t9(t12_run: Optional[str]) -> None:
    """Branches (eo/train/branch.py) from T12's checkpoint-1, through pretrain.py on the CPU (module docstring)."""
    import shutil

    from eo.data import thread1_mix as TM
    from eo.train import branch as BR
    src = Path(t12_run) if t12_run else RUNS.get("t12")
    if src is None or not (src / "checkpoint-2").is_dir():
        skip("T9", "no T12 run to branch from (run T12 first, or pass --t12-run)")
        return
    t0 = time.time()
    ck1, ck2 = src / "checkpoint-1", src / "checkpoint-2"
    base = _log_lines(ck2)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    change = ["thread1.as_replay=[kurosiwo]"]

    def make(tag: str, overrides=()):
        rel = f"gate_thread1/{stamp}_t9_{tag}"
        run_dir = _save_dir() / "pretrain" / rel
        rc = BR.main(["--source", str(ck1), "--config", SMOKE, "--run-dir", str(run_dir)] + list(overrides))
        if rc != 0:
            raise RuntimeError(f"branch.py exit {rc}")
        return rel, run_dir

    # (a) the same data: update 2 must be the uninterrupted run's, weights and optimizer state bit for bit
    rel, bd = make("same")
    r, _ = _pretrain(rel, SMOKE, resume=True)
    out = bd / "checkpoint-2"
    if r.returncode != 0 or not out.is_dir():
        record("T9 branch, same data", False, f"exit {r.returncode}: {_tail(r)}")
    else:
        dw, do = _max_diff(out, ck2), _opt_diff(out, ck2)
        mw, mo = _max_diff(ck1, ck2), _opt_diff(ck1, ck2)
        lr_a, lr_b = _log_lines(out).get(2, {}).get("learning_rate"), base.get(2, {}).get("learning_rate")
        record("T9 branch, same data: update 2 equals the uninterrupted run's",
               dw == 0.0 and do == 0.0 and lr_a == lr_b and lr_a is not None and mw > 0 and mo > 0,
               f"weights max |d| {dw:.3g} and optimizer state max |d| {do:.3g} against T12's checkpoint-2 (update 2 moved "
               f"them by {mw:.3g} and {mo:.3g}); LR at step 2 {lr_a!r} vs {lr_b!r}")
    # (b) a data change (KuroSiwo's slots served as replay): allowed with branch.json, LR continues, update 2 is the
    # branch's schedule
    rel, bd = make("as_replay", change)
    doc = json.loads((bd / BR.BRANCH).read_text())
    pb = TM.plan(TM.compose(SMOKE, change))
    r, _ = _pretrain(rel, SMOKE, change, resume=True)
    out = bd / "checkpoint-2"
    if r.returncode != 0 or not out.is_dir():
        record("T9 branch, a data change", False, f"exit {r.returncode}: {_tail(r)}")
    else:
        line = _log_lines(out).get(2)
        probs = _line_problems(line, _scheduled(pb, 2), pb.microbatches, 2)
        lr_a, lr_b = (line or {}).get("learning_rate"), base.get(2, {}).get("learning_rate")
        changed = [c for c in doc["data_changes"] if c.startswith("thread1.as_replay")]
        rec = json.loads((bd / BR.DATA_RECORD).read_text())
        record("T9 branch, a data change: LR continues, update 2 is the branch's mixture",
               not probs and lr_a == lr_b and lr_a is not None and bool(changed) and rec == pb.settings
               and "kurosiwo" not in _streams_logged(line) and "kurosiwo" in _streams_logged(base.get(2, {})),
               f"branch.json: {changed} among {len(doc['data_changes'])} changes, LR check {doc['lr']['lr']!r}; step 2 "
               f"LR {lr_a!r} vs the source run's {lr_b!r}; streams {sorted(_streams_logged(line or {}))} "
               f"(the source's update 2 {sorted(_streams_logged(base.get(2, {})))}); {probs or 'loss = the micro-batch mean'}")
    # controls: a hand-made copy with the branch's data record and no branch.json; a branch whose start holds another
    # checkpoint's weights
    rel = f"gate_thread1/{stamp}_t9_ctl_nobranch"
    d = _save_dir() / "pretrain" / rel
    shutil.copytree(ck1, d / ck1.name)
    shutil.copy2(src / "pretrain_init.json", d / "pretrain_init.json")
    (d / "temporal_data.json").write_text(json.dumps(pb.settings, indent=2))
    r, _ = _pretrain(rel, SMOKE, change, resume=True)
    record("T9 control: a copied checkpoint with the branch's data record and no branch.json",
           r.returncode != 0 and not (d / "checkpoint-2").exists(), f"exit {r.returncode}: {_tail(r, 2)}")
    rel, bd = make("ctl_other", change)
    w = [f for f in ("model.safetensors", "pytorch_model.bin") if (ck2 / f).is_file()][0]
    shutil.copy2(ck2 / w, bd / ck1.name / w)
    r, _ = _pretrain(rel, SMOKE, change, resume=True)
    record("T9 control: branch.json over another checkpoint's weights",
           r.returncode != 0 and not (bd / "checkpoint-2").exists(), f"exit {r.returncode}: {_tail(r, 2)}")
    print(f"T9: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- the M arms' data (T3-T8, T11, T10b)
M_ARMS = {"m1": "eo_thread1/m1", "m0": "eo_thread1/m0", "m1k": "eo_thread1/m1k"}
#: The plan's exposures ("The mixture": each task sees its specialist's examples once, test B's UniMax rule), their whole
#: micro-batches at seed 42 (corrected 6 Dec, 13:33), and the replay micro-batches each arm serves
EXPOSURE = {"ben": 240_000, "pastis": 28_416, "cloudsen12": 200_000, "kurosiwo": 108_000}
TASK_MB = {"ben": 4_048, "pastis": 2_842, "cloudsen12": 4_762, "kurosiwo": 6_750}
REPLAY_MB = {"m1": 17_150, "m1k": 23_900, "m0": 35_552}
N6_RUN = Path("/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_n6_20261204_100011")
N6_ARM = "eo_terramesh/arm_b10cltrxnct_vanilla"
M_START = Path("/data/enric/runs/pretrain/paper_c/base/b10cltrxnct_n6_ext_map_c_ckpt20720")
BEN_N6 = Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_n6_ckpt23680")
BEN_S = "eo_ben/benv2_opt_d8"
TMP = Path("/data/enric/tmp/c10_gates")
_CACHE: dict = {}


def _m_plan(arm: str, overrides=()):
    """A Thread 1 arm's plan (thread1_mix.plan: the tasks' streams and the schedule, no replay), cached."""
    from eo.data import thread1_mix as TM
    key = ("plan", arm, tuple(overrides))
    if key not in _CACHE:
        _save_dir()
        _CACHE[key] = TM.plan(TM.compose(M_ARMS.get(arm, arm), list(overrides)))
    return _CACHE[key]


def _mixture(config: str, overrides=()):
    """A Thread 1 training set as pretrain.py builds it (thread1_mix.build_train), cached."""
    from eo.data import thread1_mix as TM
    key = ("mixture", config, tuple(overrides))
    if key not in _CACHE:
        _save_dir()
        _CACHE[key] = TM.build_train(TM.compose(config, list(overrides)))
    return _CACHE[key]


def _index_of(ds, stream: str, ordinal: int) -> int:
    """The mixture's index that serves `stream`'s micro-batch `ordinal`."""
    from eo.data import thread1_mix as TM
    s = ds.schedule
    at = np.flatnonzero((s.codes == TM.STREAMS.index(stream)) & (s.ordinals == int(ordinal)))
    if len(at) != 1:
        raise RuntimeError(f"{stream} micro-batch {ordinal}: {len(at)} indices")
    return int(at[0])


def _row_problems(b: dict, r: int, ref: dict, pad: int) -> list:
    """Row r of micro-batch b against one example: the five keys equal over the micro-batch's width, and the example's
    positions past it padding only."""
    from eo.data import thread1_mix as TM
    L = int(b["input_ids"].shape[1])
    out = [k for k in TM.KEYS if int(ref[k].shape[0]) < L or not torch.equal(b[k][r], ref[k][:L])]
    if ((ref["input_ids"][L:] != pad).any() or (ref["attention_mask"][L:] != 0).any()
            or (ref["labels"][L:] != -100).any()):
        out.append("its tail is not padding")
    return out


def _picks(st) -> list:
    """The micro-batches of a task stream that T3 compares: the first three, the three around its first epoch boundary
    and the last."""
    total = int(st.total)
    if hasattr(st, "E"):                               # a map task: example g is epoch g // E's (g % E)-th
        b = int(st.E) // int(st.per)
    else:                                              # BEN: its items in epoch order
        b = int(np.searchsorted(st.parent.items[st.c][:, 0], 1)) // int(st.per)
    return sorted({0, 1, 2, b - 1, b, b + 1, total - 1} & set(range(total)))


# ---------------------------------------------------------------- T3
def t3() -> None:
    """Each task's examples are its specialist's (module docstring)."""
    _save_dir()                                  # .env before lm_dataset's roots are read
    t0 = time.time()
    _t3_on(_mixture(M_ARMS["m1"]), _m_plan("m1"), "T3")
    print(f"T3: {time.time() - t0:.0f} s", flush=True)


def _t3_on(ds, p, label: str) -> None:
    """T3's rule on one mixture and its plan, at the plan's seed; the control, the specialist at the next seed."""
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config
    pad = MV.for_total(p.vocab).pad_id
    for entry in p.tc.tasks:
        spec = load_dataset_from_config(TM.task_config(entry, p.seed, p.vocab))       # the specialist's training set
        ctl = load_dataset_from_config(TM.task_config(entry, p.seed + 1, p.vocab))    # ... under another seed
        n_ex, epochs, conds, bad, differ, high = 0, set(), set(), [], 0, 0
        for x in TM.stream_of_task(entry.name):
            st = ds.streams[x]
            for m in _picks(st):
                i = _index_of(ds, x, m)
                b, mem = ds[i], ds.describe(i)["members"]
                high = max(high, int(b["input_ids"].max()))
                for r, (e, pos) in enumerate(mem):
                    if entry.name == "ben":
                        spec.set_epoch(e)
                        ref = spec[pos]
                        conds.add("+".join(spec.inputs_for(pos)))
                        ctl.set_epoch(e)
                        alt = ctl[pos]
                    else:
                        g = m * st.per + r
                        j = g % st.E
                        if e != g // st.E or int(spec.order(e)[j]) != pos:
                            bad.append((x, m, r, f"member ({e}, {pos}) is not the specialist's ({g // st.E}, "
                                                 f"{int(spec.order(g // st.E)[j])})"))
                        spec.set_draw_epoch(e)
                        ref = spec[j]
                        ctl.set_draw_epoch(e)
                        alt = ctl.sequence(ctl.draw_view(pos, e))
                    probs = _row_problems(b, r, ref, pad)
                    if probs:
                        bad.append((x, m, r, probs))
                    differ += bool(_row_problems(b, r, alt, pad))
                    n_ex += 1
                    epochs.add(e)
        need_conds = 3 if entry.name == "ben" else 0
        ok = not bad and n_ex >= 64 and len(epochs) >= 2 and len(conds) >= need_conds and high < p.vocab
        record(f"{label} {entry.name}: the mixture's examples are its specialist's", ok,
               f"{n_ex} examples in {len(_picks(ds.streams[TM.stream_of_task(entry.name)[0]]))}+ micro-batches over "
               f"epochs {sorted(epochs)[:3]}..{max(epochs)}, five keys equal to {entry.config}'s training set at seed "
               f"{p.seed} and {p.vocab} ids ({len(bad)} off: {bad[:2]})"
               + (f"; conditions {sorted(conds)}" if entry.name == "ben" else "") + f"; ids < {high + 1}")
        record(f"{label} control {entry.name}: the view seed changed", differ > 0,
               f"{differ} of {n_ex} examples differ from {entry.config}'s at seed {p.seed + 1}")


# ---------------------------------------------------------------- T4
def t4() -> None:
    """The replay is N6's own micro-batches, from its draw epoch 28 (module docstring)."""
    _save_dir()
    from eo.data import temporal_dataset as TD
    from eo.data import thread1_mix as TM
    from eo.train.stream_losses import StreamClassifier
    from lm_dataset.load_dataset import MULTIMODAL_DATASETS
    t0 = time.time()
    ds = _mixture(M_ARMS["m1"])
    rec = json.loads((N6_RUN / TD.DATA_RECORD).read_text())
    n6 = TM.compose(N6_ARM)                    # N6's arm as shipped: its launch changed stop_steps only, never the data
    changes = TD.data_record_changes(rec, TD.data_settings(n6))
    ref = TD.build_train(n6, MULTIMODAL_DATASETS["terramesh_temporal"]["root_dir"])
    sc = StreamClassifier(int(ds.data_settings["vocab_size"]))
    first = int(ds.tc.first_epoch)
    bad, n, same_other, seen = [], 0, 0, set()
    for kind in TM.REPLAY:
        per = int(ref.n_single if kind == "single" else ref.n_temporal)
        total = int(ds.schedule.totals[kind])
        for q in sorted({0, 1, per - 2, per - 1, per, per + 1, total - 1}):
            e_want = first + q // per
            a = ref.assignment(e_want)
            i_want = int((np.flatnonzero(a < 0) if kind == "single" else np.flatnonzero(a >= 0))[q % per])
            i = _index_of(ds, kind, q)
            (e, k), = ds.describe(i)["members"]
            got = ds[i]
            ref.set_draw_epoch(e_want)
            want = ref[i_want]
            if ((e, k) != (e_want, i_want) or sc.classify(want["input_ids"]) != kind
                    or not all(torch.equal(got[x], want[x]) for x in TM.KEYS)):
                bad.append((kind, q, (e, k), (e_want, i_want)))
            ref.set_draw_epoch(e_want + 1)                       # the control: the same index at another epoch
            other = ref[i_want]
            same_other += all(torch.equal(got[x], other[x]) for x in TM.KEYS)
            n += 1
            seen.add((kind, e_want))
    ok = not changes and not bad and {(k, first) for k in TM.REPLAY} | {(k, first + 1) for k in TM.REPLAY} <= seen
    record("T4 replay: N6's micro-batches at the same (seed, epoch, index)", ok,
           f"{n} micro-batches (single and four-date, the first of draw epoch {first}, both sides of its boundary with "
           f"{first + 1}, and the last) equal, five keys, to the temporal dataset built from {N6_ARM}, whose settings "
           f"equal N6's record ({len(changes)} changes: {changes[:2]}); off: {bad[:2]}; {time.time() - t0:.0f} s")
    record("T4 control: another epoch", same_other == 0,
           f"{n - same_other} of {n} micro-batches differ from N6's same index at the next draw epoch")


# ---------------------------------------------------------------- T5
def _mask_problems(stream: str, b: dict, lay, task_token: Optional[int], n_map: int, slot: tuple) -> list:
    """The labelled positions of one micro-batch against its stream's rule (module docstring, T5)."""
    from eo.data import ben_vocab_nc as BV
    ids, am, lb = b["input_ids"], b["attention_mask"], b["labels"]
    lab = lb != -100
    if (lb[lab] != ids[lab]).any():
        return ["a label that is not its position's input id"]
    if (lab & (am == 0)).any():
        return ["a labelled padding position"]
    if stream in ("single", "temporal"):
        return [] if bool((lab == (am == 1)).all()) else ["a real token unlabelled"]
    out = []
    for r in range(ids.shape[0]):
        row, lr = ids[r], lab[r]
        if stream.startswith("ben"):
            bo, eo = torch.nonzero(row == BV.BO_BEN).flatten(), torch.nonzero(row == BV.EO_BEN).flatten()
            if len(bo) != 1 or len(eo) != 1 or int(eo[0]) <= int(bo[0]) + 1:
                out.append(f"row {r}: not one BO_BEN ... EO_BEN")
                continue
            want = torch.zeros_like(lr)
            want[int(bo[0]) + 1: int(eo[0]) + 1] = True
            cls = row[int(bo[0]) + 1: int(eo[0])]
            if not torch.equal(lr, want) or not ((cls >= BV.BASE) & (cls < BV.BASE + BV.N_CLASSES)).all():
                out.append(f"row {r}: labels not exactly BEN's classes and EO_BEN")
        else:
            bo = torch.nonzero(row == task_token).flatten()
            if len(bo) != 1:
                out.append(f"row {r}: {len(bo)} task tokens")
                continue
            s = int(bo[0])
            want = torch.zeros_like(lr)
            want[s + 1: s + 2 + n_map] = True
            codes = row[s + 1: s + 1 + n_map]
            if (not torch.equal(lr, want) or int(row[s + 1 + n_map]) != lay.eo_map
                    or not ((codes >= slot[0]) & (codes < slot[0] + slot[1])).all()):
                out.append(f"row {r}: labels not exactly the {n_map} map codes and EO_MAP after the task token")
    return out


def t5() -> None:
    """Labelled positions per stream (module docstring)."""
    _save_dir()
    from eo.data import thread1_mix as TM
    from eo.train.stream_losses import TASK_TOKENS
    t0 = time.time()
    ds = _mixture(M_ARMS["m1"])
    lay = MV.for_total(int(ds.data_settings["vocab_size"]))
    fails, fired, counts = {}, {}, {}
    for x in TM.STREAMS:
        total = int(ds.schedule.totals.get(x, 0))
        if not total:
            continue
        task = TM.task_of_stream(x)
        tok = lay.bo(TASK_TOKENS[task]) if task in TASK_TOKENS else None
        n_map = MV.spec(ds.streams[x].seg.spec.arm)[1] if tok is not None else 0
        slot = lay.slot(ds.streams[x].seg.spec.arm) if tok is not None else (0, 0)
        for q in sorted({0, total // 2, total - 1}):
            b = ds[_index_of(ds, x, q)]
            probs = _mask_problems(x, b, lay, tok, n_map, slot)
            if probs:
                fails[(x, q)] = probs[:2]
            moved = dict(b, labels=torch.roll(b["labels"], 1, dims=1))     # the control: the mask one position on
            moved["labels"][:, 0] = -100
            fired[(x, q)] = bool(_mask_problems(x, moved, lay, tok, n_map, slot))
            counts[x] = counts.get(x, 0) + int((b["labels"] != -100).sum())
    record("T5 loss masks: each stream's labelled positions", not fails,
           f"3 micro-batches of each of {len(counts)} streams: replay labels every token but padding; BEN its classes "
           f"and EO_BEN after BO_BEN; each map task its 196 codes and EO_MAP after its task token; every label its "
           f"position's id (labelled tokens {counts}); off: {list(fails.items())[:2]}; {time.time() - t0:.0f} s")
    record("T5 control: the mask moved by one position", all(fired.values()),
           f"{sum(fired.values())} of {len(fired)} micro-batches flagged")


# ---------------------------------------------------------------- T6
def _gap(updates: np.ndarray, U: int) -> int:
    """The longest stretch between a task's updates, counting from the run's start and to its end."""
    u = np.unique(updates)
    return U if not len(u) else int(np.diff(np.concatenate([[-1], u, [U]])).max())


def _schedule_problems(p, arm: str, m1=None) -> tuple:
    """(problems, facts) of a plan's schedule against T6's rules for `arm`; m1: M1's plan, which M1-K's must follow."""
    from eo.data import thread1_mix as TM
    s = p.schedule
    U, M = s.updates, s.microbatches
    codes = s.codes.reshape(U, M)
    per = {x: (codes == TM.STREAMS.index(x)).sum(1) for x in TM.STREAMS}
    task = {t: sum(per[x] for x in TM.stream_of_task(t)) for t in TM.TASKS}
    n_task = sum(task.values())
    single, temporal = per["single"], per["temporal"]
    trained = {"m1": TM.TASKS, "m1k": ("ben", "pastis", "cloudsen12"), "m0": ()}[arm]
    probs, facts = [], {}
    if (U, M) != (2222, 16) or (single + temporal + n_task != M).any():
        probs.append(f"{U} updates of {M}, or an update that is not 16 micro-batches")
    if int(np.abs(single - temporal).max()) > 1:
        probs.append(f"an update whose single- and four-date replay differ by {int(np.abs(single - temporal).max())}")
    replay = int(single.sum() + temporal.sum())
    if replay != REPLAY_MB[arm] or abs(int(single.sum()) - int(temporal.sum())) > 0:
        probs.append(f"replay {int(single.sum())} + {int(temporal.sum())}, not {REPLAY_MB[arm]} split in halves")
    facts["replay"] = [int(single.sum()), int(temporal.sum())]
    for t in TM.TASKS:
        if t not in trained and int(task[t].sum()):
            probs.append(f"{t} served in {arm}")
    if arm == "m0" and not ((single == 8) & (temporal == 8)).all():
        probs.append("M0: an update that is not 8 single-date and 8 four-date")
    if arm == "m1":
        lo, hi = int(n_task.min()), int(n_task.max())
        facts["task slots"] = [lo, hi]
        if not np.isin(n_task, (8, 9)).all():
            probs.append(f"task slots {lo}-{hi} an update, not 8 or 9")
    if arm == "m1k" and m1 is not None:
        c1 = m1.schedule.codes
        k = np.isin(c1, [TM.STREAMS.index(x) for x in TM.stream_of_task("kurosiwo")])
        rep = np.isin(s.codes, [TM.STREAMS.index(x) for x in TM.REPLAY])
        kept = ~k & ~np.isin(c1, [TM.STREAMS.index(x) for x in TM.REPLAY])
        if not rep[k].all() or not np.array_equal(s.codes[kept], c1[kept]) \
                or not np.array_equal(s.ordinals[kept], m1.schedule.ordinals[kept]):
            probs.append("M1-K's task slots are not M1's, or KuroSiwo's are not replay")
    for t in trained:
        served, pairs = 0, set()
        for x in TM.stream_of_task(t):
            st = p.task_streams[x]
            for q in range(int(s.totals.get(x, 0))):
                mem = st.members(q)
                served += len(mem)
                pairs.update((x[:3], e, j) for e, j in mem)
        mb = int(task[t].sum())
        rate = mb / U
        gap, limit = _gap(np.flatnonzero(task[t] > 0), U), int(np.ceil(1 / rate)) + 1
        facts[t] = {"examples": served, "micro-batches": mb, "longest gap": gap, "limit": limit}
        if served != EXPOSURE[t] or len(pairs) != served:
            probs.append(f"{t}: {served} examples served ({len(pairs)} distinct), exposure {EXPOSURE[t]}")
        if mb != TASK_MB[t]:
            probs.append(f"{t}: {mb} micro-batches, not {TASK_MB[t]}")
        if gap > limit:
            probs.append(f"{t}: a gap of {gap} updates > {limit}")
    return probs, facts


def t6() -> None:
    """The schedule of M1, M0 and M1-K (module docstring)."""
    t0 = time.time()
    m1 = _m_plan("m1")
    for arm in ("m1", "m0", "m1k"):
        p = _m_plan(arm)
        probs, facts = _schedule_problems(p, arm, m1)
        record(f"T6 schedule {arm}", not probs, f"{facts}; {probs[:3] or 'every rule holds'}; schedule "
                                               f"{p.schedule.sha256()[:12]}")
    probs, _ = _schedule_problems(_m_plan("m1", ["thread1.tasks.kurosiwo.exposure=107999"]), "m1")
    record("T6 control: KuroSiwo's exposure off by one example", bool(probs), f"{probs[:2]}")
    print(f"T6: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- T7
def t7() -> None:
    """One update's gradient under training.loss_per_microbatch, through EOTrainer on the CPU (module docstring)."""
    _save_dir()
    import copy

    from omegaconf import OmegaConf
    from transformers import TrainerCallback, TrainingArguments
    from transformers.utils import logging as hf_logging

    from eo.data import thread1_mix as TM
    from model.util import load_model_from_config
    from util.trainer_pt import EOTrainer
    hf_logging.set_verbosity_error()
    t0 = time.time()
    ds = _mixture(SMOKE)
    mbs = [ds[i] for i in range(ds.microbatches_per_update)]          # update 1: every stream, unequal label counts
    cfg = TM.compose(SMOKE)
    OmegaConf.set_struct(cfg, False)
    for k, v in {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 8}.items():
        cfg.model_config[k] = v
    torch.manual_seed(0)
    base = load_model_from_config(cfg).float()
    for q in base.parameters():                       # off the init's symmetries, so that every gradient is non-trivial
        q.data.add_(0.02 * torch.randn_like(q))

    class Update(torch.utils.data.Dataset):
        orders_itself = True
        collate_fn = staticmethod(TM.unwrap_microbatch)

        def __len__(self):
            return len(mbs)

        def __getitem__(self, i):
            return {k: v.clone() for k, v in mbs[i].items()}

    def hf_grad(per_microbatch: bool) -> dict:
        model, c, grads = copy.deepcopy(base), copy.deepcopy(cfg), {}
        c.training.loss_per_microbatch = per_microbatch

        class Grab(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, **kw):
                grads.update({n: q.grad.detach().clone() for n, q in model.named_parameters() if q.grad is not None})

        with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
            args = TrainingArguments(output_dir=td, per_device_train_batch_size=1, gradient_accumulation_steps=len(mbs),
                                     max_steps=1, learning_rate=0.0, max_grad_norm=0.0, use_cpu=True, report_to=[],
                                     save_strategy="no", logging_steps=1, dataloader_num_workers=0,
                                     remove_unused_columns=False, seed=42, disable_tqdm=True, log_level="error")
            EOTrainer(model=model, args=args, train_dataset=Update(), data_collator=Update.collate_fn, cfg=c,
                      callbacks=[Grab()]).train()
        return grads

    def ref_grad(per_token: bool) -> dict:
        model = copy.deepcopy(base)
        model.train()
        N = torch.tensor(sum(int((mb["labels"] != -100).sum()) for mb in mbs))   # HF's num_items_in_batch
        for mb in mbs:
            inp = {k: v for k, v in mb.items() if k != "modality_ids"}
            loss = model(**inp, num_items_in_batch=N).loss if per_token else model(**inp).loss / len(mbs)
            loss.backward()
        return {n: q.grad.detach().clone() for n, q in model.named_parameters() if q.grad is not None}

    def rel(a: dict, b: dict) -> float:
        if set(a) != set(b):
            return float("inf")
        num = sum(float((a[n].double() - b[n].double()).pow(2).sum()) for n in b)
        return (num / sum(float(b[n].double().pow(2).sum()) for n in b)) ** 0.5

    want, want_tok = ref_grad(False), ref_grad(True)
    got, got_tok = hf_grad(True), hf_grad(False)
    labelled = [int((mb["labels"] != -100).sum()) for mb in mbs]
    r, r_ctl, r_tok = rel(got, want), rel(got_tok, want), rel(got_tok, want_tok)
    record("T7 loss weighting: one update's gradient is the mean of the micro-batches' mean-loss gradients",
           r <= 1e-6 and len(got) > 0,
           f"EOTrainer under training.loss_per_microbatch, 16 micro-batches of update 1 (labelled tokens {labelled}), "
           f"a 2-layer model at {cfg.model_config.vocab_size} ids, fp32: |g - sum grad(mean_m)/16| / |.| = {r:.2e} "
           f"over {len(got)} tensors; {time.time() - t0:.0f} s")
    record("T7 control: HF's per-token default", r_ctl > 1e-6 and r_tok <= 1e-6,
           f"the same update under HF's default: {r_ctl:.2e} from the per-micro-batch gradient, {r_tok:.2e} from "
           f"sum grad(sum CE_m) / {sum(labelled)} (every labelled token alike)")


# ---------------------------------------------------------------- T8
def _content(b: dict) -> str:
    import hashlib
    h = hashlib.sha1()
    for k in sorted(b):
        h.update(k.encode())
        h.update(str(tuple(b[k].shape)).encode())
        h.update(b[k].contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class _Probe(torch.nn.Module):
    """A model that records what HF's loop feeds it: one content hash per micro-batch."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, input_ids=None, attention_mask=None, labels=None, position_ids=None, modality_ids=None):
        self.seen.append(_content({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
                                   "position_ids": position_ids, "modality_ids": modality_ids}))
        return {"loss": (self.w - 1.0).pow(2).sum()}


def _hf_loop(ds, out: Path, max_steps: int, resume: Optional[Path] = None, workers: int = 0, save_steps: int = 300):
    """HF's own training loop through the production trainer mixin (its sampler hook) and the mixture's callback:
    ({global_step: [content hashes]}, the sampler's class name)."""
    from omegaconf import OmegaConf
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from transformers.utils import logging as hf_logging

    from util.trainer_pt import PerModalityLossMixin
    hf_logging.set_verbosity_error()
    probe = _Probe()

    class ProbeTrainer(PerModalityLossMixin, Trainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.init_per_modality(OmegaConf.create({"dataset": "thread1_mix",
                                                     "model_config": {"vocab_size": int(ds.data_settings["vocab_size"])}}))

    class Steps(TrainerCallback):
        def __init__(self):
            self.at, self.steps = 0, {}

        def on_step_end(self, args, state, control, **kwargs):
            self.steps[state.global_step] = probe.seen[self.at:]
            self.at = len(probe.seen)

    log = Steps()
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=1,
                             gradient_accumulation_steps=ds.microbatches_per_update, max_steps=max_steps,
                             save_strategy="steps", save_steps=save_steps, logging_steps=50, report_to=[], use_cpu=True,
                             dataloader_num_workers=workers, seed=42, data_seed=42, remove_unused_columns=False,
                             learning_rate=1e-3, lr_scheduler_type="constant", disable_tqdm=True, log_level="error")
    tr = ProbeTrainer(model=probe, args=args, train_dataset=ds, data_collator=ds.collate_fn,
                      callbacks=[ds.epoch_callback(verbose=False), log])
    sampler = type(tr._get_train_sampler()).__name__
    tr.train(resume_from_checkpoint=None if resume is None else str(resume))
    return log.steps, sampler


def t8() -> None:
    """A resume at update 300 serves the uninterrupted run's micro-batches (module docstring)."""
    _save_dir()
    import shutil

    from eo.data import thread1_mix as TM
    t0 = time.time()
    ds = _mixture(SMOKE)
    M, stop, end = ds.microbatches_per_update, 300, 310
    tmp = Path(tempfile.mkdtemp(prefix="t8_", dir=str(TMP)))
    ref, sampler = _hf_loop(ds, tmp / "a", end, workers=2)
    direct_bad = [s for s in (1, 2, 150, stop, stop + 1, end)
                  if ref.get(s) != [_content(ds[i]) for i in range((s - 1) * M, s * M)]]
    res, _ = _hf_loop(ds, tmp / "b", end, resume=tmp / "a" / f"checkpoint-{stop}", workers=2)
    after = [s for s in range(stop + 1, end + 1) if res.get(s) != ref.get(s)]
    no_set_epoch = not hasattr(ds, "set_epoch") and not hasattr(TM.Thread1Mixture, "set_epoch")
    ok = (len(ref) == end and not direct_bad and not after and sorted(res) == list(range(stop + 1, end + 1))
          and no_set_epoch and sampler == "SequentialSampler")
    record("T8 resume: stopped at update 300 and resumed, the micro-batches are the uninterrupted run's", ok,
           f"HF's loop through the production trainer mixin on {SMOKE}, 2 loader workers, {end} updates of {M}: "
           f"the uninterrupted run is the mixture's own index order (steps off {direct_bad}); resumed from "
           f"checkpoint-{stop}, updates {stop + 1}-{end} equal by content hash (off {after}); sampler {sampler}; "
           f"set_epoch on the dataset: {not no_set_epoch}; {time.time() - t0:.0f} s")

    class Restarting(TM.Thread1Mixture):
        """The control: the order kept by a counter of micro-batches served, so a resumed run starts it over."""
        served = 0

        def __getitem__(self, i):
            out = super().__getitem__(self.served)
            self.served += 1
            return out

    rs = Restarting(ds.tc, ds.schedule, ds.streams)
    rs.data_settings = ds.data_settings
    ctl, _ = _hf_loop(rs, tmp / "c", end, resume=tmp / "a" / f"checkpoint-{stop}", workers=0)
    moved = [s for s in range(stop + 1, end + 1) if ctl.get(s) != ref.get(s)]
    record("T8 control: an order that restarts on resume (a reset to the mixture's start)", len(moved) == end - stop,
           f"{len(moved)} of {end - stop} updates after the resume differ from the uninterrupted run's")
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- T11
def t11() -> None:
    """Preflight on the M arms and the S overlays at 85,680, each new rule with a control (module docstring)."""
    import shutil
    import types

    from eo.data import temporal_dataset as TD
    from eo.train import preflight as PF
    t0 = time.time()
    _save_dir()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    tmp = Path(tempfile.mkdtemp(prefix="t11_", dir=str(TMP)))

    def ctx(config: str, overrides=None, run_dir=None, resuming=False, gpu="titanx", n=1, env_over=None):
        return PF.PreflightContext(gpu_alias=gpu, run_dir=run_dir or Path(tempfile.mkdtemp(dir=str(tmp))) / "fresh",
                                   config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml",
                                   overrides=dict(overrides or {}), env=dict(env, **(env_over or {})), check_torch=False,
                                   allow_existing=resuming, resuming=resuming, n_gpus=n)

    def every(c) -> tuple:
        res = PF.run_checks(c)
        return all(r.ok for r in res), [f"{r.name}: {r.detail[:80]}" for r in res if not r.ok], len(res)

    # positives: every check on the three arms, and on the S overlays at 85,680 from N6's map base
    for arm, config in M_ARMS.items():
        ok, bad, n = every(ctx(config))
        record(f"T11 preflight {arm}: every check passes", ok, f"{n} checks; failing: {bad or 'none'}")
    s_ok = {}
    for config in (P7J_CONFIG, *OTHER.values()):
        ok, bad, n = every(ctx(config, {"model_config.vocab_size": 85680, "finetune.init_from": str(N6_MAP)}))
        s_ok[config] = (ok, bad)
    record("T11 preflight on the S overlays at 85,680 (from N6's map base)", all(o for o, _ in s_ok.values()),
           "; ".join(f"{c}: {'every check' if o else b}" for c, (o, b) in s_ok.items()))

    # the controls: each must fail its check
    record_path = tmp / "n6_other.json"
    rec = json.loads((N6_RUN / TD.DATA_RECORD).read_text())
    rec["temporal"] = dict(rec["temporal"], single_share=0.6)
    record_path.write_text(json.dumps(rec))
    m1 = M_ARMS["m1"]
    cases = [("per-device batch 2", "thread1 data", PF.check_thread1_data, ctx(m1, {"per_device_train_batch_size": 2})),
             ("num_train_steps past thread1.updates", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"num_train_steps": 2223})),
             ("training.loss_per_microbatch false", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"training.loss_per_microbatch": False})),
             ("tokens_cap below PASTIS-7's example", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.tokens_cap": 1000})),
             ("task_slots 7 for 18,402 task micro-batches", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.task_slots": 7})),
             ("an exposure of 0", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.tasks.kurosiwo.exposure": 0})),
             ("a replay record with another setting", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.replay.record": str(record_path)})),
             ("a replay record that does not exist", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.replay.record": str(tmp / "absent.json")})),
             ("no held-out split", "thread1 data", PF.check_thread1_data, ctx(m1, {"multimodal.eval_split": None})),
             ("a task without its eval split", "thread1 data", PF.check_thread1_data,
              ctx(m1, {"thread1.tasks.pastis.overrides": ["seg.eval_split=null"]})),
             ("the compact layout's size off by one", "config", PF.check_config,
              ctx(m1, {"model_config.vocab_size": 85679})),
             ("--gpus 2 on an A100 pod", "multi-gpu", PF.check_multi_gpu, ctx(m1, gpu="a100", n=2)),
             ("a train root that is not there", "temporal index", PF.check_temporal_index,
              ctx(m1, env_over={"TERRAMESH_TRAIN_TOK_ROOT": str(tmp / "no_root")})),
             ("pretrain_init.reset maps", "pretrain init", PF.check_pretrain_init,
              ctx(m1, {"pretrain_init.reset": "maps"})),
             ("finetune.reset false from an extension (BEN at 85,680)", "init from", PF.check_init_from,
              ctx(BEN_S, {"model_config.vocab_size": 85680, "finetune.init_from": str(N6_MAP), "+finetune.reset": False}))]
    # resume: no record; another arm's record; a checkpoint another run wrote, no branch.json
    plan_m1 = _m_plan("m1")
    plan_m0 = _m_plan("m0")

    def run_dir(name: str, settings=None, owner=None) -> Path:
        d = tmp / name
        (d / "checkpoint-200").mkdir(parents=True)
        if settings is not None:
            (d / TD.DATA_RECORD).write_text(json.dumps(settings))
        torch.save(types.SimpleNamespace(output_dir=f"gate_thread1/{owner or name}"), d / "checkpoint-200" / "training_args.bin")
        return d

    cases += [("resume: no data record", "thread1 data", PF.check_thread1_data,
               ctx(m1, run_dir=run_dir("res_norec"), resuming=True)),
              ("resume: M0's record under M1", "thread1 data", PF.check_thread1_data,
               ctx(m1, run_dir=run_dir("res_m0", plan_m0.settings), resuming=True)),
              ("resume: another run's checkpoint, no branch.json", "thread1 data", PF.check_thread1_data,
               ctx(m1, run_dir=run_dir("res_copy", plan_m1.settings, owner="another_run"), resuming=True))]
    fired = {}
    for label, name, fn, c in cases:
        r = fn(c)
        fired[label] = (not r.ok, r.detail[:100])
        print(f"  {'FIRED ' if not r.ok else 'MISSED'}  {label} -> {name}: {r.detail[:110]}", flush=True)
    record("T11 controls: each new rule refuses its broken case", all(f for f, _ in fired.values()),
           f"{sum(f for f, _ in fired.values())} of {len(fired)} fired; missed: "
           f"{[k for k, (f, _) in fired.items() if not f] or 'none'}")
    # the positives beside them: the refusals are Thread 1's, not every config's
    pos = {"--gpus 2 on N6's arm": PF.check_multi_gpu(ctx(N6_ARM, gpu="a100", n=2)),
           "resume of M1's own run directory": PF.check_thread1_data(
               ctx(m1, run_dir=run_dir("res_own", plan_m1.settings), resuming=True)),
           "BEN at 85,680 from N6's map base, its reset kept": PF.check_init_from(
               ctx(BEN_S, {"model_config.vocab_size": 85680, "finetune.init_from": str(N6_MAP)}))}
    record("T11 positives beside the controls", all(r.ok for r in pos.values()),
           "; ".join(f"{k}: {r.ok} ({r.detail[:70]})" for k, r in pos.items()))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"T11: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- T10b
def t10b(t12_run: Optional[str]) -> None:
    """Item 2's lifted refusals on the CPU: BEN's LoRA rows by id at 85,680, and the reset skip (module docstring)."""
    import shutil

    from omegaconf import OmegaConf

    from eo.data import ben_vocab_nc as BV
    from eo.data import thread1_mix as TM
    from eo.finetune import init as FI
    from eo.finetune import lora as LR
    from eo.train.preflight import PreflightContext, check_init_from
    t0 = time.time()
    _save_dir()
    cfg = TM.compose(BEN_S, ["model_config.vocab_size=85680"])
    n_old, n_new = FI.frozen_rows(cfg), FI.trainable_rows(cfg)
    # (a) the LoRA split at 85,680: the trainable rows are BEN's 21 by id, the date and map rows a frozen tail
    from transformers import LlamaConfig

    from model.base_model.modeling_llama import LlamaForCausalLM        # the vanilla arm's class (model/util.py)
    torch.manual_seed(0)
    mk = lambda: LlamaForCausalLM(LlamaConfig(vocab_size=85680, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                              num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True))
    base = mk()
    ids = torch.tensor([[5, 81_187, 81_188, 81_200, 81_208, 81_209, 81_295, 81_296, 85_679]])

    def lora_step(model, n_new_rows):
        LR.apply_lora(model, 2, 4.0, n_old, n_new_rows)
        before = {n: q.detach().clone() for n, q in model.named_parameters()}
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=1e-2, weight_decay=0.1)
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        return before, model

    import copy
    with torch.no_grad():
        want = base(input_ids=ids).logits
    before, m = lora_step(copy.deepcopy(base), n_new)
    emb = m.model.embed_tokens
    old_kept = torch.equal(emb.old, before["model.embed_tokens.old"])
    tail_kept = emb.tail is not None and torch.equal(emb.tail, before["model.embed_tokens.tail"])
    new_moved = not torch.equal(emb.new, before["model.embed_tokens.new"])
    m2 = copy.deepcopy(base)
    LR.apply_lora(m2, 2, 4.0, n_old, n_new)
    with torch.no_grad():
        same = torch.equal(m2(input_ids=ids).logits, want)
    ok = ((n_old, n_new) == (BV.BASE, 21) and old_kept and tail_kept and new_moved and same
          and int(emb.tail.shape[0]) == 85_680 - 81_209)
    record("T10b BEN's LoRA at 85,680: BEN's 21 rows train, by id", ok,
           f"frozen_rows {n_old}, trainable_rows {n_new}: rows [{n_old}, {n_old + n_new}) train, the tail of "
           f"{int(emb.tail.shape[0])} (87 date rows and 4,384 map rows) and the {n_old} rows before frozen; after one "
           f"AdamW step (weight decay 0.1): old kept {old_kept}, tail kept {tail_kept}, BEN's rows moved {new_moved}; the "
           f"split's logits equal the table's {same}")
    b2, m3 = lora_step(copy.deepcopy(base), None)            # the control: every row after BEN's trains
    e3 = m3.model.embed_tokens
    moved_after = not torch.equal(e3.new[n_new:], b2["model.embed_tokens.new"][n_new:])
    record("T10b control: the trainable rows as the table's last rows", moved_after and e3.tail is None,
           f"with no tail, rows [{n_old}, 85,680) train and the date and map rows move: {moved_after}")
    # (b) finetune.reset false: only from a packaged base of a run that reset and trained BEN's rows
    src = Path(t12_run) if t12_run else RUNS.get("t12")
    off = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    off.finetune.reset = False
    docs = {}
    tmp = Path(tempfile.mkdtemp(prefix="t10b_", dir=str(TMP)))
    try:
        if src is not None and (src / "checkpoint-2").is_dir():
            pkg = tmp / "m1_smoke_ckpt2"
            docs["T12's run packaged (trains BEN)"] = FI.write_continued(src / "checkpoint-2", M_START, pkg)
        m1doc = docs.get("T12's run packaged (trains BEN)")
        if m1doc is None:
            skip("T10b reset skip", "no T12 run to package (run T12 first, or pass --t12-run)")
            return
        p0, pk = _m_plan("m0"), _m_plan("m1k")
        docs["M0's data (replay only)"] = dict(m1doc, data=p0.settings)
        docs["M1-K's data"] = dict(m1doc, data=pk.settings)
        docs["BEN served as replay"] = dict(m1doc, data=dict(pk.settings, thread1=dict(pk.settings["thread1"],
                                                                                         as_replay=["ben"])))
        docs["BEN's N6 base (continued, no reset)"] = json.loads((BEN_N6 / "continued.json").read_text())
        docs["N6's map base (an extension)"] = json.loads((N6_MAP / "extension.json").read_text())
        want_ok = {"T12's run packaged (trains BEN)": True, "M1-K's data": True}
        got = {k: _refused(lambda d=d: FI.check_reset_skip(off, d)) for k, d in docs.items()}
        right = {k: (got[k] == "") == want_ok.get(k, False) for k in docs}
        kept = FI.check_reset_skip(cfg, docs["M0's data (replay only)"]) is None
        record("T10b finetune.reset false: allowed only from a run that reset and trained BEN's rows",
               all(right.values()) and kept,
               "; ".join(f"{k}: {'allowed' if not got[k] else 'refused'}" for k in docs)
               + f"; with the key absent nothing is skipped: {kept}")
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
        pc = PreflightContext(gpu_alias="titanx", run_dir=tmp / "fresh", check_torch=False, env=env,
                              config_path=REPO / "conf/pretrain_vision" / f"{BEN_S}.yaml",
                              overrides={"model_config.vocab_size": 85680, "finetune.init_from": str(pkg),
                                         "+finetune.reset": False})
        r = check_init_from(pc)
        record("T10b preflight: BEN at 85,680 from T12's packaged run with finetune.reset false", r.ok, r.detail[:160])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"T10b: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- C1.4's kit: T14-T18
PC = Path("/data/enric/runs/pretrain/paper_c")
C14_FROM = {"M1+L": (PC / "t1m1r_s42_20261208_1943/checkpoint-3067", None),      # arm: (checkpoint, reset_map)
            "M1-K": (PC / "t1m1rk_s42_20261209_0937/checkpoint-3067", "kurosiwo"),
            "M0": (PC / "t1m0_s42_20261208_0612/checkpoint-2222", "all")}
CURVE = {"0.01": "eo_seg/t1_ks_curve_1pct", "0.10": "eo_seg/t1_ks_curve_10pct", "1.00": "eo_seg/t1_ks_curve"}
KS_S = OTHER["kurosiwo"]


def _module(rel: str):
    """A script of the repository as a module (eo/experiments is not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(Path(rel).stem, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _packages() -> dict:
    """{arm: package directory} of C1.4's three starts, built once a call by write_continued under TMP."""
    from eo.finetune import init as FI
    if "c14" not in RUNS:
        root = Path(tempfile.mkdtemp(prefix="c14_", dir=str(TMP)))
        for arm, (ck, reset) in C14_FROM.items():
            FI.write_continued(ck, M_START, root / arm, reset_map=reset)
        RUNS["c14"] = root
    return {arm: RUNS["c14"] / arm for arm in C14_FROM}


def t14() -> None:
    """C1.4's starts (module docstring)."""
    from eo.finetune import extend as X
    from eo.finetune import init as FI
    t0 = time.time()
    lay, nb = MV.LAYOUT_C, MV.LAYOUT_C.base_vocab
    n6, stored = _load(N6_FINAL)[EMB], _load(N6_MAP)[EMB]
    rule = X.compact_map_rows(n6, lay)
    record("T14 the reset's rule is the extension's", torch.equal(rule, stored[nb:]),
           f"compact_map_rows on N6 final's {nb:,} rows = the {len(rule):,} map rows stored in N6's map base, bit for bit")
    other = X.compact_map_rows(n6, lay, seed=1)
    moved = torch.cat([rule[1:], rule[:1]])
    record("T14 control: another seed, or the draw one row on", not torch.equal(other, stored[nb:])
           and not torch.equal(moved, stored[nb:]),
           f"rows equal: {int((other == stored[nb:]).all(1).sum())} and {int((moved == stored[nb:]).all(1).sum())} of {len(rule)}")
    pins = _module("eo/experiments/paper_c/thread1_read.py").C14_STARTS
    want = {"M1+L": [], "M1-K": [lay.bo("kurosiwo")], "M0": list(range(nb, lay.total))}
    lines, ok = [], True
    pk = _packages()
    for arm, d in pk.items():
        src, got = _load(C14_FROM[arm][0]), _load(d)
        doc = FI.verify_continued(d, lay.total)
        rest = set(src) == set(got) and all(torch.equal(src[k], got[k]) for k in src if k != EMB)
        diff = (src[EMB] != got[EMB]).any(1).nonzero().flatten().tolist()
        ids = torch.as_tensor(want[arm], dtype=torch.long)
        rows = not want[arm] or torch.equal(got[EMB][ids], X.compact_map_rows(src[EMB][:nb], lay)[ids - nb])
        sha = _sha256(d / "model.safetensors")
        rr = doc.get("row_reset") or {}
        rec_ok = (not want[arm] and not rr) or (rr.get("n") == len(want[arm])
                                                and rr.get("source_weights_sha256") == _sha256(C14_FROM[arm][0] / "model.safetensors"))
        good = rest and diff == want[arm] and rows and sha == pins[arm] == doc["weights_sha256"] and rec_ok
        ok &= good
        lines.append(f"{arm}: {len(src) - 1} other tensors equal {rest}, rows changed {len(diff)} (wanted {len(want[arm])}), by "
                     f"the rule {rows}, weights {sha[:12]} = the reader's pin {sha == pins[arm]}")
    record("T14 the three packages", ok, "; ".join(lines))
    tmp = Path(tempfile.mkdtemp(prefix="t14_", dir=str(TMP)))
    bad = {f"{a} {r}": _refused(lambda a=a, r=r: FI.write_continued(C14_FROM[a][0], M_START, tmp / "x", reset_map=r))
           for a, r in (("M1+L", "kurosiwo"), ("M1+L", "all"), ("M1-K", "pastis"), ("M1-K", "all"), ("M0", "sen1floods11"))}
    left = sorted(x.name for x in tmp.iterdir())
    record("T14 controls: rows a task trained are not reset", all(bad.values()) and not left,
           "; ".join(f"{k}: {v or 'ACCEPTED'}" for k, v in bad.items()) + f"; left on disk: {left or 'nothing'}")
    tmp.rmdir()
    print(f"T14: {time.time() - t0:.0f} s", flush=True)


def _curve_cfg(config: str, seed: int = 42, extra=()):
    from eo.data import thread1_mix as TM
    return TM.compose(config, ["model_config.vocab_size=85680", "learning_rate=3e-3", f"seed={seed}", *extra])


def _pass_problems(ds, subset: set, epochs) -> list:
    """What is wrong with a cycled stream: each pass of n items must be the subset's samples once, each pass in its own
    order, and the item at (epoch, i) a view of the sample that order names."""
    p, seen, n = [], set(), len(subset)
    owner = {int(v): s for s, vs in ds._sample_views.items() for v in vs}
    for e in epochs:
        o = ds.order(e)
        if len(o) != len(ds):
            p.append(f"epoch {e}: {len(o)} samples for {len(ds)} items")
        for j in range(len(ds) // n):
            block = o[j * n:(j + 1) * n]
            if len(set(block.tolist())) != n or set(block.tolist()) != subset:
                p.append(f"epoch {e} pass {j}: not the subset once")
            seen.add(block.tobytes())
        at = range(0, len(ds), max(1, len(ds) // 200))
        off = [i for i in at if owner[ds.view_at(i, e)] != int(o[i])]
        if off:
            p.append(f"epoch {e}: {len(off)} items are another sample's view")
    if len(seen) != len(epochs) * (len(ds) // n):
        p.append(f"{len(seen)} distinct passes of {len(epochs) * (len(ds) // n)}")
    return p


def t15() -> None:
    """KuroSiwo's label curve: the subsets, the stream and the configs (module docstring)."""
    import shutil

    from eo.data import seg_dataset as SD
    from eo.data import seg_subset as SS
    from eo.data import thread1_mix as TM
    from eo.train import preflight as PF
    t0 = time.time()
    S, R = _module("eo/experiments/paper_c/thread1_subsets.py"), _module("eo/experiments/paper_c/thread1_read.py")
    tmp = Path(tempfile.mkdtemp(prefix="t15_", dir=str(TMP)))
    drawn = S.draw(S.train_samples())
    same = {p: S.file_of(p).read_text() == S.content(p, ids) for p, ids in drawn.items()}
    nested = set(drawn[1].tolist()) < set(drawn[10].tolist())
    named = {fr: (_curve_cfg(c).seg.get("subset_sha256", None), R.C14_SUBSETS[fr]) for fr, c in CURVE.items()}
    disk = {"0.01": _sha256(S.file_of(1)), "0.10": _sha256(S.file_of(10)), "1.00": None}
    ok = all(same.values()) and nested and all(a == b == disk[fr] for fr, (a, b) in named.items())
    record("T15 the subsets", ok, f"the files are the rule's draw {same}, the 1% inside the 10% {nested}; config, reader and "
           f"file agree: { {fr: str(disk[fr])[:12] for fr in named} }")
    redrawn = S.SEED
    S.SEED = 1
    other = S.draw(S.train_samples())
    S.SEED = redrawn
    record("T15 control: a draw with seed 1", S.content(10, other[10]) != S.file_of(10).read_text(),
           f"{len(set(other[10].tolist()) & set(drawn[10].tolist()))} of 400 samples in common, another file")

    # the whole training set as the subset: S's stream, index for index
    def subset_file(name: str, ids, **kw) -> list:
        d = {"task": "kurosiwo", "split": "train", "n_total": 4000, "n": len(ids), "sample_idx": [int(i) for i in ids], **kw}
        f = tmp / f"{name}.json"
        f.write_text(json.dumps(d))
        return [f"+seg.subset={f}", f"+seg.subset_sha256={_sha256(f)}"]
    everything = subset_file("all", np.random.default_rng(5).permutation(4000))
    n_cmp, off, keys_ok = 0, 0, True
    for seed in (42, 43):
        s, w = SD.build(_curve_cfg(KS_S, seed), "train"), SD.build(_curve_cfg(KS_S, seed, everything), "train")
        for e in (0, 1, 26):
            for i in range(0, len(s), 3):
                n_cmp += 1
                off += s.view_at(i, e) != w.view_at(i, e)
            s.set_draw_epoch(e)
            w.set_draw_epoch(e)
            for i in (0, 1777, 3999):
                a, b = s[i], w[i]
                keys_ok &= set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    cls = type(w).__name__
    record("T15 every sample as the subset is S's stream", off == 0 and keys_ok and cls == "SegSubsetDataset"
           and len(s) == len(w) and s.steps_per_epoch() == w.steps_per_epoch() == 125,
           f"{cls} on all 4,000 samples against SegDataset: {off} of {n_cmp:,} drawn views differ (seeds 42 and 43, epochs 0, "
           f"1 and 26), the items' five keys equal {keys_ok}, {w.steps_per_epoch()} steps an epoch")

    # the two subsets: passes, views, the eval split, and the 100% config on S's own class
    lines, good = [], True
    full = SD.build(_curve_cfg(CURVE["1.00"]), "train")
    base_s = SD.build(_curve_cfg(KS_S), "train")
    good &= type(full) is SD.SegDataset and all(full.view_at(i, 4) == base_s.view_at(i, 4) for i in range(0, 4000, 41))
    for fr, pct in (("0.01", 1), ("0.10", 10)):
        ds = SD.build(_curve_cfg(CURVE[fr]), "train")
        sub = set(drawn[pct].tolist())
        pr = _pass_problems(ds, sub, (0, 1, 26))
        views = {ds.view_at(i, 0) for i in range(len(ds))}
        all_views = {int(v) for s_ in sub for v in base_s._sample_views[s_]}
        ds.set_draw_epoch(26)
        item = all(torch.equal(ds[i]["input_ids"][: len(x)], x) for i in (0, 2500)
                   for x in [base_s.sequence(ds.view_at(i, 26))["input_ids"]])
        ev = SD.build(_curve_cfg(CURVE[fr]), "eval")
        good &= not pr and views <= all_views and item and len(ds) == 4000 and ds.steps_per_epoch() == 125 \
            and type(ev) is SD.SegDataset and len(ev) == 1000
        lines.append(f"{pct}%: {len(ds.samples)} samples, {ds.passes} passes an epoch of {ds.steps_per_epoch()} steps, problems "
                     f"{pr or 'none'}, {len(views)} of {len(all_views)} views drawn in epoch 0, items = S's sequence of the "
                     f"same view {item}, val {len(ev)} samples")
    record("T15 the cycled streams", good, "; ".join(lines) + "; the 100% config is S's class and stream")

    class OneOrder(SS.SegSubsetDataset):                      # the control: one order an epoch, repeated
        def pass_order(self, p):
            return super().pass_order(p - p % self.passes)
    c = _curve_cfg(CURVE["0.10"])
    ctl = OneOrder(SD.spec_from_cfg(c, "train", subset_ok=True), **SS.from_cfg(c), max_length=int(c.max_length), seed=42, batch=32)
    pr = _pass_problems(ctl, set(drawn[10].tolist()), (0, 1))
    record("T15 control: one order repeated ten times an epoch", bool(pr), f"{pr}")

    # refusals: the file, the keys, and every path that does not know a subset
    ten = S.file_of(10)
    edited = tmp / "edited.json"
    edited.write_text(ten.read_text().replace('"n": 400', '"n":  400'))
    hash10 = _sha256(ten)
    mix = _compose(M_ARMS["m1"])
    mix.thread1.tasks.kurosiwo.overrides = [f"+seg.subset={ten}", f"+seg.subset_sha256={hash10}"]
    b = lambda *ov: SD.build(_curve_cfg(KS_S, 42, ov), "train")
    cases = {"a file that does not hash to its pin": lambda: b(f"+seg.subset={edited}", f"+seg.subset_sha256={hash10}"),
             "no pin": lambda: b(f"+seg.subset={ten}"),
             "a pin with no file": lambda: b(f"+seg.subset_sha256={hash10}"),
             "another task's samples": lambda: b(*subset_file("task", range(40), task="pastis")),
             "val samples": lambda: b(*subset_file("val", range(3990, 4030))),
             "39 samples": lambda: b(*subset_file("39", range(39))),
             "a sample twice": lambda: b(*subset_file("twice", [1] * 2 + list(range(2, 40)))),
             "the spec alone": lambda: SD.spec_from_cfg(_curve_cfg(CURVE["0.10"]), "train"),
             "the mixture": lambda: TM.build_tasks(mix, TM.Thread1Config.from_cfg(mix), 42, 85680)}
    got = {k: _refused(f) for k, f in cases.items()}
    record("T15 controls: refused", all(got.values()), "; ".join(f"{k}: {v or 'ACCEPTED'}" for k, v in got.items()))

    # preflight on the runs C1.4 launches, from the packages; and its own refusals
    _save_dir()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")

    def ctx(config: str, init: Path, **ov):
        return PF.PreflightContext(gpu_alias="titanx", run_dir=Path(tempfile.mkdtemp(dir=str(tmp))) / "fresh", env=env,
                                   config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml", check_torch=False,
                                   overrides={"model_config.vocab_size": 85680, "finetune.init_from": str(init), **ov})
    pk = _packages()
    runs = [(c, pk[a], {"learning_rate": 3e-3}) for c in CURVE.values() for a in ("M1-K", "M0")]
    runs += [(c, pk["M1+L"], {}) for c in (P7J_CONFIG, *OTHER.values())]
    runs += [(BEN_S, pk["M1+L"], {"+finetune.reset": False})]
    fails = {}
    for c_, init, ov in runs:
        res = PF.run_checks(ctx(c_, init, **ov))
        fails[f"{c_} from {init.name}"] = [f"{r.name}: {r.detail[:90]}" for r in res if not r.ok]
    record("T15 preflight: every run C1.4 launches", not any(fails.values()), f"{len(runs)} configurations, {len(res)} checks each; "
           f"failing: { {k: v for k, v in fails.items() if v} or 'none'}")
    bad = {"the subset's pin off by one digit": PF.check_seg_subset(ctx(CURVE["0.10"], pk["M0"], **{
               "seg.subset_sha256": hash10[:-1] + ("0" if hash10[-1] != "0" else "1")})),
           "the subset's file missing": PF.check_seg_subset(ctx(CURVE["0.10"], pk["M0"], **{"seg.subset": "eo/data/subsets/x.json"})),
           "the pin dropped": PF.check_seg_subset(ctx(CURVE["0.10"], pk["M0"], **{"seg.subset_sha256": None})),
           "BEN's reset skipped from M0": PF.check_init_from(ctx(BEN_S, pk["M0"], **{"+finetune.reset": False})),
           "BEN at 85,679 ids": PF.check_config(ctx(BEN_S, pk["M1+L"], **{"model_config.vocab_size": 85679})),
           "a map task at BEN's 81,296 ids": PF.check_config(ctx(KS_S, pk["M0"], **{"model_config.vocab_size": 81296}))}
    own = PF.check_config(ctx(BEN_S, BEN_N6, **{"model_config.vocab_size": 81296}))
    record("T15 preflight controls", all(not r.ok for r in bad.values()) and own.ok,
           "; ".join(f"{k}: {'refused' if not r.ok else 'PASSED'} ({r.detail[:80]})" for k, r in bad.items())
           + f"; BEN at its own 81,296 ids still passes {own.ok}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"T15: {time.time() - t0:.0f} s", flush=True)


def _ties_by_entry(xs: np.ndarray, keep: float) -> np.ndarray:
    """TIES entry by entry from its description, in plain Python: the gate's reference for thread1_merge.ties."""
    T, d = xs.shape
    kept = np.zeros_like(xs)
    for t in range(T):
        size = sorted(abs(float(v)) for v in xs[t])
        smallest_kept = size[d - int(d * keep) - 1]            # the k-th smallest, k = d - int(keep d)
        for i in range(d):
            if abs(float(xs[t, i])) >= smallest_kept:
                kept[t, i] = xs[t, i]
    signs = [int(np.sign(float(sum(float(kept[t, i]) for t in range(T))))) for i in range(d)]
    majority = int(np.sign(sum(signs)))
    out = np.zeros(d)
    for i in range(d):
        s = signs[i] or majority
        vals = [float(kept[t, i]) for t in range(T) if (kept[t, i] > 0 if s > 0 else kept[t, i] < 0)]
        out[i] = sum(vals) / len(vals) if vals else 0.0
    return out


def t16() -> None:
    """Merge (module docstring)."""
    from eo.data import seg_dataset as SD
    from eo.finetune.init import build_finetuned
    t0 = time.time()
    M = _module("eo/experiments/paper_c/thread1_merge.py")
    lay, nb = MV.LAYOUT_C, MV.LAYOUT_C.base_vocab
    # (a) by hand. keep 0.6 of 5: k = 5 - 3 = 2, and the 2nd smallest is kept too (the authors' >=), so each task drops its
    # smallest entry alone. Entry 2 is +2 against -2 (sum 0) and takes the majority sign, +
    xs = [[5.0, -1.0, 2.0, -4.0, 0.5], [-3.0, 2.0, 0.1, -6.0, 1.0], [1.0, 3.0, -2.0, 0.2, 0.3]]
    got, _ = M.ties([torch.tensor(x) for x in xs], 0.6)
    hand = torch.tensor([3.0, 2.5, 2.0, -5.0, 0.65])           # (5+1)/2, (2+3)/2, +2, (-4-6)/2, (1+0.3)/2
    neg, _ = M.ties([-torch.tensor(x) for x in xs], 0.6)
    record("T16 TIES by hand", torch.equal(got, hand) and torch.equal(neg, -hand), f"{got.tolist()} = {hand.tolist()}, and "
           f"the negated input its negative")
    # (b) against the entry-by-entry reference, on normal draws and on small integers (ties in size and zero sums)
    worst, n, zeros = 0.0, 0, 0
    for seed in range(6):
        r = np.random.default_rng(seed)
        for x in (r.standard_normal((4, 1500)).astype(np.float32), r.integers(-4, 5, (4, 1500)).astype(np.float32)):
            a = M.ties([torch.from_numpy(v) for v in x], M.KEEP)[0].numpy()
            b = _ties_by_entry(x, M.KEEP)
            worst, n = max(worst, float(np.abs(a - b).max())), n + a.size
            zeros += int((np.abs(x).sum(0) > 0).sum() - (np.abs(x.sum(0)) > 0).sum())
    record("T16 TIES against a reference written entry by entry", worst < 1e-6, f"{n:,} entries of 4 tasks at keep {M.KEEP}: "
           f"largest difference {worst:.1e}; {zeros} entries summed to 0 before the trim")
    x = np.random.default_rng(0).standard_normal((4, 1500)).astype(np.float32)
    per_part = np.concatenate([M.ties([torch.from_numpy(v[i:i + 500].copy()) for v in x], M.KEEP)[0].numpy() for i in (0, 500, 1000)])
    mean = x.mean(0)
    ref = _ties_by_entry(x, M.KEEP)
    record("T16 control: a trim per part, and a plain mean", np.abs(per_part - ref).max() > 0.1 and np.abs(mean - ref).max() > 0.1,
           f"largest differences {np.abs(per_part - ref).max():.2f} and {np.abs(mean - ref).max():.2f}")

    # (c) one adapter, untrimmed: the merged model is S's model
    base = _load(N6_MAP)

    def logits(model, ds, views, n_ids):
        out = []
        with torch.no_grad():
            for v in views:
                s = ds.sequence(int(v))
                k = int((s["labels"] != -100).nonzero()[-1]) + 1
                out.append(model(input_ids=s["input_ids"][None, :k], position_ids=s["position_ids"][None, :k],
                                 logits_to_keep=197).logits[0, :, :n_ids].float())
        return torch.stack(out)

    def whole(state):
        """The merged state as the decode job builds it: the full regime at 85,680."""
        d = Path(tempfile.mkdtemp(prefix="t16_", dir=str(TMP)))
        M.write(d / "m", state, N6_MAP, {})
        m, _ = build_finetuned(KS_S, str(d / "m" / "checkpoint-0"), device="cpu", overrides=[
            f"finetune.init_from={N6_MAP}", "model_config.vocab_size=85680", "finetune.regime=full"])
        import shutil
        shutil.rmtree(d)
        return m.float()
    ks_ck, ks_sha = M.ADAPTERS["kurosiwo"]
    ov = [f"finetune.init_from={N6_MAP}", "model_config.vocab_size=85680"]
    s_model, cfg = build_finetuned(KS_S, str(ks_ck), device="cpu", overrides=ov)
    ds = SD.SegDataset(SD.spec_from_cfg(cfg, "eval"), max_length=None, seed=42)
    views = ds.views.view.values[[0, 500]]
    want = logits(s_model.float(), ds, views, lay.total)
    del s_model
    ks = M.load_adapter("kurosiwo", ks_ck, base, ks_sha)
    one = logits(whole(M.merge(base, [ks], keep=1.0)[0]), ds, views, lay.total)
    d1 = float((one - want).abs().max())
    half = M.load_adapter("kurosiwo", ks_ck, base, ks_sha, scale=1.0)
    d2 = float((logits(whole(M.merge(base, [half], keep=1.0)[0]), ds, views, lay.total) - want).abs().max())
    tol = 2e-3
    record("T16 one adapter, untrimmed, is S", d1 < tol, f"KuroSiwo's S seed 42 merged alone into N6's map base: largest logit "
           f"difference {d1:.1e} (limit {tol:g}, largest logit {float(want.abs().max()):.1f}) on 2 val maps, 197 positions each, "
           f"fp32 on the CPU; argmax equal at {float((one.argmax(-1) == want.argmax(-1)).float().mean()):.4f}")
    record("T16 control: the scale read as 1, not alpha / r = 2", d2 > 100 * tol, f"largest logit difference {d2:.2f}")

    # (d) the planned merge: a second computation of three matrices and of the rows, from the files
    ad = [ks if t == "kurosiwo" else M.load_adapter(t, ck, base, sha) for t, (ck, sha) in M.ADAPTERS.items()]
    state, rec = M.merge(base, ad)
    names = sorted(ad[0].changes)
    thr = []
    for a in ad:
        v = np.concatenate([a.changes[n].numpy().ravel() for n in names])
        np.abs(v, out=v)
        k = v.size - int(v.size * M.KEEP)
        thr.append(float(np.partition(v, k - 1)[k - 1]))
        del v
    off, checked = 0.0, 0
    for nme in (names[0], names[100], names[-1]):
        c = np.stack([a.changes[nme].numpy() for a in ad]).astype(np.float64)
        c[np.abs(c) < np.asarray(thr)[:, None, None]] = 0.0
        sg = np.sign(c.sum(0))
        sg[sg == 0] = rec["majority_sign"]
        kp = np.where(sg > 0, c > 0, c < 0)
        w = base[nme].numpy().astype(np.float64) + (c * kp).sum(0) / np.maximum(kp.sum(0), 1)
        off, checked = max(off, float(np.abs(w - state[nme].numpy()).max())), checked + w.size
    table, (blo, bhi) = state[EMB], M.BEN_ROWS
    by = {a.task: a for a in ad}
    maps = ("pastis", "cloudsen12", "kurosiwo")
    bo = {t: lay.bo(t) for t in maps}
    mean_rows = torch.stack([by[t].new for t in maps]).double().mean(0)
    shared = [i for i in range(nb, lay.total) if i not in bo.values()]
    rows = {"BEN's 21 from BEN's adapter": torch.equal(table[blo:bhi], by["ben"].new),
            "each task token from its own": all(torch.equal(table[i], by[t].new[i - nb]) for t, i in bo.items()),
            "the 4,381 shared map rows the mean of three":
                float((table[shared].double() - mean_rows[[i - nb for i in shared]]).abs().max()) < 1e-6 and len(shared) == 4381,
            "every other row the base's": torch.equal(table[:blo], base[EMB][:blo]) and torch.equal(table[bhi:nb], base[EMB][bhi:nb])}
    frozen = [k for k in base if k != EMB and k not in names]
    same = all(torch.equal(state[k], base[k]) for k in frozen)
    share = [abs(s - M.KEEP) < 1e-6 for s in rec["kept_share"]]
    record("T16 the planned merge", off < 1e-6 and all(rows.values()) and same and all(share) and len(names) == 203
           and rec["entries"] == 102_629_376,
           f"{rec['entries']:,} entries in {len(names)} matrices, {[round(s, 6) for s in rec['kept_share']]} kept; three matrices "
           f"({checked:,} entries) recomputed in float64: largest difference {off:.1e}; rows {rows}; {len(frozen)} norms the base's {same}")
    del state, ad
    ben_ck, ben_sha = M.ADAPTERS["ben"]
    wrong = dict(base)
    k0 = names[0]
    wrong[k0] = base[k0] + 1e-4
    refused = {"another file's hash": _refused(lambda: M.load_adapter("ben", ben_ck, base, ks_sha)),
               "an adapter of another base": _refused(lambda: M.load_adapter("pastis", P7J, base)),
               "one frozen matrix off by 1e-4": _refused(lambda: M.load_adapter("kurosiwo", ks_ck, wrong, ks_sha)),
               "BEN's adapter as a map task's": _refused(lambda: M.load_adapter("pastis", ben_ck, base, ben_sha))}
    record("T16 controls: refused", all(refused.values()), "; ".join(f"{k}: {v or 'ACCEPTED'}" for k, v in refused.items()))
    print(f"T16: {time.time() - t0:.0f} s", flush=True)


def t17() -> None:
    """The reader's own test: thread1_read.py selftest (module docstring)."""
    r = _cli(["eo/experiments/paper_c/thread1_read.py", "selftest"], timeout=1800)
    lines = [x for x in r.stdout.splitlines() if x.startswith("[")]
    n = {s: sum(x.startswith(f"[{s}]") for x in lines) for s in ("PASS", "FAIL", "SKIP")}
    c14 = [x for x in lines if x.startswith("[PASS] R9")]
    record("T17 the reader's self-test", r.returncode == 0 and n["FAIL"] == n["SKIP"] == 0 and len(c14) == 2,
           f"exit {r.returncode}: {n}; C1.4's: {c14[0][:300] if c14 else 'missing'}")


def t18() -> None:
    """C1.4's training and decoding paths, end to end on the CPU (module docstring)."""
    import yaml

    from eo.data import ben_dataset as B
    from eo.data import seg_dataset as SD
    from eo.eval import ben as E
    from eo.eval import seg as SEG
    from eo.finetune.init import _load_state, _weights, build_finetuned
    t0 = time.time()
    R = _module("eo/experiments/paper_c/thread1_read.py")
    pk = _packages()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    small = ["num_train_steps=2", "stop_steps=2", "num_warmup_steps=0", "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2",
             "eval_on_start=false", "eval_steps=1000", "total_batch_size=2", "per_device_train_batch_size=2", "logging_steps=1",
             "dataloader_num_workers=0", "precision=fp32", "weight_decay=0.1"]
    smoke_keys = {x.split("=")[0] for x in small} | {"gradient_accumulation_steps", "wandb", "seg.root", "ben.root", "ben.dihedral",
                                                     "plateau_stop.enable", "hydra.run.dir"}

    def run(tag, config, init, extra):
        return _pretrain(f"gate_thread1/{stamp}_{tag}", config, [f"finetune.init_from={init}", "model_config.vocab_size=85680",
                                                                 *small, *extra], timeout=3600)

    def trained(out: Path, package: Path, lo: int, hi: int) -> tuple:
        """(problems, finetune_init.json, recorded config) of a 2-step run: what was frozen is the package's, what trains moved."""
        ck = out / "checkpoint-2"
        after, before = _load_state(_weights(ck)), _load_state(_weights(package))
        p, emb = [], before[EMB]
        parts = {"old": emb[:lo], "new": emb[lo:hi], "tail": emb[hi:]}
        for k, v in after.items():
            part = k.split(".")[-1] if "embed_tokens." in k else None
            if "lora_" in k or part == "new":
                continue
            ref = parts[part] if part in parts else before.get(k.replace(".base.weight", ".weight"))
            if ref is None or not torch.equal(v, ref):
                p.append(f"{k} is not the package's")
        new = after.get("model.embed_tokens.new")
        if new is None or new.shape[0] != hi - lo or torch.equal(new, parts["new"]):
            p.append(f"rows [{lo}, {hi}) did not train")
        b = [k for k in after if k.endswith("lora_B")]
        if len(b) != 203 or not all(after[k].abs().sum() > 0 for k in b):
            p.append(f"{sum(bool(after[k].abs().sum() > 0) for k in b)} of {len(b)} adapters moved, not 203")
        return p, json.loads((out / "finetune_init.json").read_text()), yaml.safe_load((out / "finetune_config.yaml").read_text())

    def beyond(cfg: dict, task: str) -> dict:
        """The recorded config against S seed 42's, the smoke's own settings aside: C1.4's changes alone must be left."""
        s = yaml.safe_load((R.RUNS / R.S_RUN[task].format(42) / "finetune_config.yaml").read_text())
        return {k: v[1] for k, v in R.recipe_changes(cfg, s).items() if k not in smoke_keys}

    # the curve at 1% from M0's package
    nb, total = MV.LAYOUT_C.base_vocab, MV.LAYOUT_C.total
    r, out = run("t18_curve", CURVE["0.01"], pk["M0"], ["learning_rate=3e-3", "plateau_stop.enable=false"])
    if r.returncode != 0:
        record("T18 the curve at 1% from M0's package", False, f"exit {r.returncode}: {_tail(r, 4)}; {out}")
        return
    p, fi, cfg = trained(out, pk["M0"], nb, total)
    log = r.stdout + r.stderr
    said = "subset eo/data/subsets/kurosiwo_1pct.json" in log and "40 samples, 4000 examples an epoch" in log
    left = beyond(cfg, "kurosiwo")
    ok = (not p and said and fi["weights_sha256"] == R.C14_STARTS["M0"] and fi["init_kind"] == "continued"
          and left == {"seg.subset_sha256": R.C14_SUBSETS["0.01"]})
    record("T18 the curve at 1% from M0's package", ok, f"2 LoRA steps through pretrain.py: problems {p or 'none'}; the log names the "
           f"subset {said}; start {fi['weights_sha256'][:12]} ({fi['init_kind']}); beyond S's config: {left}; {out}")
    ov = [f"finetune.init_from={pk['M0']}", "model_config.vocab_size=85680"]
    m, c = build_finetuned(CURVE["0.01"], str(out / "checkpoint-2"), device="cpu", overrides=ov)
    ds = SD.SegDataset(SD.spec_from_cfg(c, "eval"), max_length=None, seed=42)
    g = SEG.generate_views(m.float(), ds, ds.views.view.values[:1], "full", 1, False, 1.0, 0, 1, "cpu", autocast=None)
    record("T18 the curve's save decodes", g["codes"].shape == (1, 1, 196) and int(g["codes"].max()) < 4375 and len(ds) == 1000,
           f"eval_seg.py's path on the curve's config: {len(ds)} val views, one map of {g['codes'].shape[-1]} codes in the slot")
    del m

    # BEN at 85,680 from M1's package, its rows kept
    blo, bhi = R._merge_module().BEN_ROWS
    r, out = run("t18_ben", BEN_S, pk["M1+L"], ["+finetune.reset=false"])
    if r.returncode != 0:
        record("T18 BEN from M1's package", False, f"exit {r.returncode}: {_tail(r, 4)}; {out}")
        return
    p, fi, cfg = trained(out, pk["M1+L"], blo, bhi)
    left = beyond(cfg, "ben")
    ok = (not p and fi["weights_sha256"] == R.C14_STARTS["M1+L"] and (fi.get("reset") or {}).get("skipped") is True
          and left == {"model_config.vocab_size": 85680, "finetune.reset": False})
    record("T18 BEN from M1's package", ok, f"2 LoRA steps through pretrain.py at 85,680: problems {p or 'none'} (rows [{blo}, {bhi}) "
           f"train, the {total - bhi:,} after them frozen); start {fi['weights_sha256'][:12]}, reset {fi.get('reset')}; beyond S's "
           f"config: {left}; {out}")
    ov = [f"finetune.init_from={pk['M1+L']}", "model_config.vocab_size=85680", "+finetune.reset=false"]
    m, c = build_finetuned(BEN_S, str(out / "checkpoint-2"), device="cpu", overrides=ov)
    d = B.from_config(c, "val", condition="S2", gen_s2=None)
    prompts = torch.stack([d.prompt(i, "S2") for i in range(4)])
    cc = E.cache_check(m.float(), prompts, autocast=None)
    res = E.decode_labels(m, prompts, k_samples=2, greedy=True, seed=0, autocast=None)
    truth = np.stack([np.isin(np.arange(19), d.classes(int(d.rows[i]))) for i in range(4)])
    f_ok = np.isfinite(res["marginal"]).all() and cc["max_ulp_diff"] <= E.CACHE_ULPS and d.V is E.layout_of(m)
    record("T18 BEN's save decodes", bool(f_ok), f"eval_ben.py's path at 85,680: cache check {cc['max_ulp_diff']:.1f} rounding steps, "
           f"marginals finite, {int(((res['marginal'] > 0.5) == truth).sum())} of {truth.size} labels right on 4 val patches (M1' "
           f"had trained BEN), slot mass {float(res['slot_mass'].mean()):.4f}")
    del m
    r, outc = run("t18_ctl", BEN_S, pk["M0"], ["+finetune.reset=false"])
    record("T18 control: BEN's rows kept from M0, which never trained them", r.returncode != 0
           and not (outc / "checkpoint-2").exists(), f"exit {r.returncode}: "
           + " | ".join(x for x in (r.stdout + r.stderr).splitlines() if "finetune.reset false" in x)[-200:])
    print(f"T18: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- T19, T20: C1.5's seeds (2026-12-11)
C15_SEEDS = (43, 44, 45, 46)
C15_UPDATES, C15_WARM, C15_STABLE, C15_DECAY, C15_PEAK = 3068, 153, 2484, 584, 3e-4
R_OVR = ["thread1.task_slots=6", "thread1.updates=3067", "num_train_steps=3067", "stop_steps=3067",
         "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=583", "save_steps=207", "eval_steps=207"]
C15_OVR = ["thread1.task_slots=6", f"thread1.updates={C15_UPDATES}", f"num_train_steps={C15_UPDATES}",
           f"stop_steps={C15_UPDATES}", f"num_warmup_steps={C15_WARM}",
           f"lr_scheduler_kwargs.num_decay_steps={C15_DECAY}", "save_steps=207", "eval_steps=207",
           "+thread1.replay.seed=42"]
M1R_RUN = PC / "t1m1r_s42_20261208_1943"                 # M1' (seed 42): its data record and its schedule's hash
M1R_SCHEDULE = "400750481da7"
TWIN_T1M = Path("/data/enric/code_snapshots/code_t1m/Mixture-of-Recursions-for-Vision")   # cc0936e, the code M1' ran
SITE_KEYS = ("ben.root=", "ben.dihedral=", "seg.root=")


def _c15(seed: int, pin: bool = True) -> list:
    """C1.5's overrides at one seed; pin False leaves thread1.replay.seed unset (the controls)."""
    return [o for o in C15_OVR if pin or not o.startswith("+thread1.replay.seed")] + [f"seed={seed}"]


def _desite(d):
    """A data record less its site paths: the roots a job passes as task overrides, and the directory of the replay's
    record (its run and file kept). M1' ran on lts4; the gate reads the workstation's copies."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items()}
        if isinstance(x, list):
            return [strip(v) for v in x if not (isinstance(v, str) and v.startswith(SITE_KEYS))]
        return x
    out = strip(copy.deepcopy(d))
    rep = (out.get("thread1") or {}).get("replay") or {}
    if rep.get("record"):
        rep["record"] = "/".join(Path(rep["record"]).parts[-2:])
    return out


def _c15_schedule_problems(p, slots: int = 6) -> list:
    """No update holds more than `slots` task micro-batches, and the spare task slots (slots x updates less the tasks'
    micro-batches) are replay; every stream is served exactly its total (each task's exposure exact, each example
    once); the two replay kinds within one of each other in every update."""
    from eo.data import thread1_mix as TM
    M, U = p.microbatches, p.schedule.updates
    codes = np.asarray(p.schedule.codes).reshape(U, M)
    tasks = [x for x in p.schedule.totals if x not in TM.REPLAY]
    per_update = np.isin(codes, [TM.STREAMS.index(x) for x in tasks]).sum(1)
    spare = slots * U - sum(int(p.schedule.totals[x]) for x in tasks)
    probs = []
    if spare < 0 or (per_update > slots).any():
        probs.append(f"more task micro-batches than {slots} slots an update")
    if int((slots - per_update).sum()) != spare:
        probs.append(f"{int((slots - per_update).sum())} task slots served as replay, not {spare}")
    for x, n in p.schedule.totals.items():
        got = int((codes == TM.STREAMS.index(x)).sum())
        if got != int(n):
            probs.append(f"{x}: {got} slots for {n} micro-batches")
    apart = np.abs((codes == TM.STREAMS.index("single")).sum(1) - (codes == TM.STREAMS.index("temporal")).sum(1))
    if (apart > 1).any():
        probs.append(f"the replay kinds {int(apart.max())} apart in an update")
    return probs


def _lr_curve(c: dict, n: int) -> np.ndarray:
    """The LR at every update 0..n as HF steps it (pretrain.py's TrainingArguments: type, kwargs, warm-up)."""
    from transformers import get_scheduler
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=float(c["learning_rate"]))
    sch = get_scheduler(c.get("lr_scheduler_type", "cosine_with_min_lr"), optimizer=opt,
                        num_warmup_steps=int(c["num_warmup_steps"]), num_training_steps=int(c["num_train_steps"]),
                        scheduler_specific_kwargs=dict(c.get("lr_scheduler_kwargs", {"min_lr_rate": 0.1})))
    out = []
    for _ in range(n + 1):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    return np.array(out)


def _c15_lr_problems(cfg) -> tuple:
    """C1.5's LR: warm-up to the peak at 153, flat through 2,484, linear to 0 at 3,068; 2,484 a save and an eval; no
    save deleted. (problems, facts)"""
    from omegaconf import OmegaConf
    c = OmegaConf.to_container(cfg, resolve=True)
    T, W, S = C15_UPDATES, C15_WARM, C15_STABLE
    if int(c["num_train_steps"]) != T or int(c["stop_steps"]) != T:
        return [f"num_train_steps {c['num_train_steps']}, stop_steps {c['stop_steps']}, not {T}"], {}
    lr = _lr_curve(c, T)
    probs = []
    if not np.isclose(lr[W], C15_PEAK, rtol=1e-9, atol=0) or not (lr[:W] < C15_PEAK).all():
        probs.append(f"the peak not first reached at {W} (lr[{W}] {lr[W]:.3e})")
    if not np.allclose(lr[W:S + 1], C15_PEAK, rtol=1e-12, atol=0):
        probs.append(f"not flat at the peak over {W}-{S}")
    if not lr[S + 1] < C15_PEAK:
        probs.append(f"still at the peak at {S + 1}: the decay does not start at {S}")
    d = np.diff(lr[S:T + 1])
    if not (np.allclose(d, d[0], rtol=1e-6) and d[0] < 0 and abs(lr[T]) < 1e-12):
        probs.append(f"not linear to 0 over {S}-{T} (lr[{T}] {lr[T]:.3e})")
    ss, es = int(c["save_steps"]), int(c["eval_steps"])
    if S % ss or S % es:
        probs.append(f"{S} is not a save and an eval (save_steps {ss}, eval_steps {es})")
    if c.get("save_total_limit") is not None:
        probs.append(f"save_total_limit {c.get('save_total_limit')}: saves may be deleted")
    facts = {"type": c.get("lr_scheduler_type"), "kwargs": c.get("lr_scheduler_kwargs"),
             "lr at": {k: float(lr[k]) for k in (0, W - 1, W, S, S + 1, T)}, "saves": len(range(ss, T, ss)) + 1,
             "eval rounds": len(range(es, T, es)) + 1 + bool(c.get("eval_on_start"))}
    return probs, facts


def t19() -> None:
    """C1.5's seeds 43-46 on the CPU: schedule, replay record, seed 42 unchanged, LR, preflight (module docstring)."""
    _save_dir()
    import shutil
    import yaml
    from eo.data import thread1_mix as TM
    from eo.train import preflight as PF
    t0 = time.time()
    plans = {sd: _m_plan("m1", tuple(_c15(sd))) for sd in C15_SEEDS}
    facts, off = {}, []
    for sd, p in plans.items():
        probs = _c15_schedule_problems(p)
        n_task = sum(int(v) for k, v in p.schedule.totals.items() if k not in TM.REPLAY)
        facts[sd] = f"{n_task} task micro-batches, {6 * p.schedule.updates - n_task} spare, {p.schedule.sha256()[:12]}"
        if p.schedule.updates != C15_UPDATES or probs:
            off.append((sd, p.schedule.updates, probs[:2]))
    record("T19 seeds 43-46: 3,068 updates of six task slots, the spare ones replay, every exposure exact", not off,
           f"{facts}; off: {off or 'none'}")
    short = {}
    for sd in C15_SEEDS:
        try:
            TM.plan(TM.compose(M_ARMS["m1"], [o.replace(f"={C15_UPDATES}", "=3067") for o in _c15(sd)]))
            short[sd] = "built"
        except ValueError:
            short[sd] = "refused"
    record("T19 control: each seed at 3,067 updates", set(short.values()) == {"refused"}, f"{short}")

    seeds = {sd: (p.replay_settings.get("seed"), p.settings["seed"], p.settings["thread1"]["replay"].get("seed"))
             for sd, p in plans.items()}
    record("T19 replay: N6's record holds at every seed, the replay at seed 42 and the run at its own",
           all(v == (42, sd, 42) for sd, v in seeds.items()),
           f"(replay, run, recorded thread1.replay.seed) by seed {seeds}; each plan checked its replay's settings "
           f"against N6's record")
    try:
        TM.plan(TM.compose(M_ARMS["m1"], _c15(43, pin=False)))
        record("T19 control: seed 43 without thread1.replay.seed", False, "it built")
    except RuntimeError as e:
        record("T19 control: seed 43 without thread1.replay.seed", "is not N6's data" in str(e), str(e)[:200])

    rec = json.loads((M1R_RUN / "temporal_data.json").read_text())
    p42 = _m_plan("m1", tuple(R_OVR))
    h, same = p42.schedule.sha256()[:12], _desite(p42.settings) == _desite(rec)
    record("T19 seed 42 unchanged: M1''s recipe reads M1''s own data record (site paths aside) and schedule",
           same and h == M1R_SCHEDULE, f"{M1R_RUN / 'temporal_data.json'} less its lts4 roots equals this code's plan's "
           f"settings: {same}; schedule {h} (M1''s {M1R_SCHEDULE})")
    p42p = _m_plan("m1", tuple(R_OVR + ["+thread1.replay.seed=42"]))
    record("T19 control: seed 42 with thread1.replay.seed set", _desite(p42p.settings) != _desite(rec),
           f"its record's thread1.replay is {p42p.settings['thread1']['replay']}")

    probs, f = _c15_lr_problems(TM.compose(M_ARMS["m1"], _c15(43)))
    record("T19 LR: warm-up to 3e-4 at 153, flat through 2,484 (a save and an eval), linear to 0 at 3,068", not probs,
           f"{probs or 'every rule holds'}; {f}")
    probs_c, _ = _c15_lr_problems(TM.compose(M_ARMS["m1"], [o.replace(f"num_decay_steps={C15_DECAY}", "num_decay_steps=583")
                                                             for o in _c15(43)]))
    record("T19 control: R's decay of 583 at 3,068", bool(probs_c), f"{probs_c[:2]}")

    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    tmp = Path(tempfile.mkdtemp(prefix="t19_pf_"))

    def ctx(ovr):
        d = {}
        for o in ovr:                                       # as preflight's --override reads them
            k, _, v = o.partition("=")
            try:
                d[k] = yaml.safe_load(v)
            except Exception:
                d[k] = v
        return PF.PreflightContext(gpu_alias="a100", run_dir=Path(tempfile.mkdtemp(dir=tmp)) / "fresh",
                                   config_path=REPO / "conf/pretrain_vision" / f"{M_ARMS['m1']}.yaml", overrides=d,
                                   env=env, check_torch=False)
    res = {sd: PF.check_thread1_data(ctx(_c15(sd))) for sd in C15_SEEDS}
    oks = {sd: r.ok for sd, r in res.items()}
    record("T19 preflight: check_thread1_data passes seeds 43-46", all(oks.values()), f"{oks}; {res[43].detail[:260]}")
    rc = PF.check_thread1_data(ctx(_c15(43, pin=False)))
    record("T19 control: preflight refuses seed 43 without thread1.replay.seed", not rc.ok, rc.detail[:220])
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"T19: {time.time() - t0:.0f} s", flush=True)


def t19t() -> None:
    """C1.5: seed 43's task examples are its specialists' at seed 43 (T3's rule on seed 43's mixture)."""
    _save_dir()
    t0 = time.time()
    _t3_on(_mixture(M_ARMS["m1"], tuple(_c15(43))), _m_plan("m1", tuple(_c15(43))), "T19t")
    print(f"T19t: {time.time() - t0:.0f} s", flush=True)


def t19r() -> None:
    """C1.5: seed 43's replay is N6's micro-batches at seed 42 (T4's comparison on seed 43's mixture)."""
    _save_dir()
    from eo.data import temporal_dataset as TD
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import MULTIMODAL_DATASETS
    t0 = time.time()
    key = tuple(_c15(43))
    ds = _mixture(M_ARMS["m1"], key)
    rec = json.loads((N6_RUN / TD.DATA_RECORD).read_text())
    n6 = TM.compose(N6_ARM)                    # N6's arm as shipped
    changes = TD.data_record_changes(rec, TD.data_settings(n6))
    ref = TD.build_train(n6, MULTIMODAL_DATASETS["terramesh_temporal"]["root_dir"])
    first = int(ds.tc.first_epoch)
    bad, wants, totals = [], {}, dict(ds.schedule.totals)
    for kind in TM.REPLAY:
        per = int(ref.n_single if kind == "single" else ref.n_temporal)
        for q in sorted({0, 1, per - 2, per - 1, per, per + 1, int(totals[kind]) - 1}):
            e_want = first + q // per
            a = ref.assignment(e_want)
            i_want = int((np.flatnonzero(a < 0) if kind == "single" else np.flatnonzero(a >= 0))[q % per])
            i = _index_of(ds, kind, q)
            (e, k), = ds.describe(i)["members"]
            got = ds[i]
            ref.set_draw_epoch(e_want)
            want = ref[i_want]
            wants[(kind, q)] = want
            if (e, k) != (e_want, i_want) or not all(torch.equal(got[x], want[x]) for x in TM.KEYS):
                bad.append((kind, q, (e, k), (e_want, i_want)))
    record("T19r seed 43's replay: N6's micro-batches at seed 42, from draw epoch 28", not changes and not bad,
           f"{len(wants)} micro-batches (single and four-date: the first of draw epoch {first}, both sides of its "
           f"boundary with {first + 1}, the last of seed 43's {totals['single']} + {totals['temporal']}) equal, five "
           f"keys, to the temporal dataset built from {N6_ARM}, whose settings equal N6's record ({len(changes)} "
           f"changes); off: {bad[:2]}; {time.time() - t0:.0f} s")
    del ref, ds                                # at most two replays in memory at once
    _CACHE.pop(("mixture", M_ARMS["m1"], key), None)
    free = TM.build_train(TM.compose(M_ARMS["m1"], _c15(43, pin=False) + ["thread1.replay.record=null"]))
    same = sum(all(torch.equal(free[_index_of(free, kind, q)][x], w[x]) for x in TM.KEYS)
               for (kind, q), w in wants.items())
    record("T19r control: seed 43's replay with the key unset", same < len(wants),
           f"{len(wants) - same} of {len(wants)} micro-batches differ from N6's at the same place; "
           f"{time.time() - t0:.0f} s")


def t20() -> None:
    """C1.5 through pretrain.py on the CPU: this code trains M1's smoke as cc0936e did, and thread1.replay.seed reaches
    the run (module docstring)."""
    t0 = time.time()
    _save_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    runs = {"cc0936e": _pretrain(f"gate_thread1/{stamp}_t20_cc0936e", SMOKE, repo=TWIN_T1M),
            "this code": _pretrain(f"gate_thread1/{stamp}_t20_now", SMOKE),
            "seed 43": _pretrain(f"gate_thread1/{stamp}_t20_s43", SMOKE, ["seed=43", "+thread1.replay.seed=42"])}
    failed = {k: f"exit {r.returncode}: {_tail(r)}" for k, (r, d) in runs.items()
              if r.returncode != 0 or not (d / "checkpoint-2").is_dir()}
    if failed:
        record("T20 smokes: cc0936e's, this code's and seed 43's", False, f"{failed}")
        return
    a, b, c = (runs[k][1] / "checkpoint-2" for k in ("cc0936e", "this code", "seed 43"))
    dw, do = _max_diff(a, b), _opt_diff(a, b)
    la, lb = _log_lines(a), _log_lines(b)

    def key(line):
        return (line.get("loss"), line.get("grad_norm"), line.get("learning_rate"), _streams_logged(line))
    logs_same = sorted(la) == sorted(lb) and all(key(la[u]) == key(lb[u]) for u in la)
    rec_same = (json.loads((runs["cc0936e"][1] / "temporal_data.json").read_text())
                == json.loads((runs["this code"][1] / "temporal_data.json").read_text()))
    record("T20 this code trains M1's smoke as cc0936e (the code M1' ran) does: 2 updates on the CPU, bit for bit",
           dw == 0 and do == 0 and logs_same and rec_same,
           f"weights max |d| {dw}, optimizer state max |d| {do}; loss, grad norm, LR and stream losses per update "
           f"equal: {logs_same} (losses {[la[u]['loss'] for u in sorted(la)]}); data records equal: {rec_same}; "
           f"{TWIN_T1M}")
    td = json.loads((runs["seed 43"][1] / "temporal_data.json").read_text())
    got = (td["thread1"]["replay"].get("seed"), td["seed"], td["replay"]["seed"])
    record("T20 the key through pretrain.py: seed 43's smoke records the replay at seed 42 and the run at 43",
           got == (42, 43, 42), f"(thread1.replay.seed, run seed, replay settings' seed) {got}; {runs['seed 43'][1]}")
    dc = _max_diff(b, c)
    record("T20 control: seed 43's smoke against seed 42's", dc > 0,
           f"weights max |d| {dc:.3g}; {time.time() - t0:.0f} s, {THREADS} threads")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--expect-gpu", default=None)
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n6-package", default=str(N6_MAP), help="T2n6: N6's packaged map base")
    ap.add_argument("--n6-source", default=str(N6_FINAL), help="T2n6: the checkpoint it extends")
    ap.add_argument("--t12-run", default=None, help="T9: branch from this T12 run directory instead of a new one")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checks = {"T1": t1, "T2": t2, "T2n6": lambda: t2n6(Path(a.n6_package), Path(a.n6_source)),
              "T2s": lambda: t2s(Path(a.n6_package)), "T12": t12, "T9": lambda: t9(a.t12_run),
              "T3": t3, "T4": t4, "T5": t5, "T6": t6, "T7": t7, "T8": t8, "T11": t11,
              "T10b": lambda: t10b(a.t12_run),
              "T10": lambda: t10(device, a.precision, a.expect_gpu, a.views, a.k, a.batch),
              "T10t": lambda: t10t(a.expect_gpu), "T10tc": t10tc,
              "T14": t14, "T15": t15, "T16": t16, "T17": t17, "T18": t18,
              "T19": t19, "T19t": t19t, "T19r": t19r, "T20": t20}
    only = a.only.split(",") if a.only else list(checks)
    t0 = time.time()
    try:
        for c in only:
            checks[c]()
    finally:
        if "c14" in RUNS:                                      # the packages T14, T15 and T18 share (1.8 GB)
            import shutil
            shutil.rmtree(RUNS["c14"], ignore_errors=True)
    n = {s: sum(1 for r in RESULTS if r[1] == s) for s in ("PASS", "FAIL", "SKIP")}
    print(f"\n{len(RESULTS)} checks: {n['PASS']} pass, {n['FAIL']} fail, {n['SKIP']} skip ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"results": RESULTS, "device": device, "precision": a.precision,
                                           "only": only, "seconds": time.time() - t0}, indent=1) + "\n")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
