#!/usr/bin/env python
"""P0's gate for the MoR task mixture (docs/plans/mor_task_mixture.md): arm A's MoR recipe trained from scratch on Paper C
Thread 1's mixture (eo/data/thread1_mix.py), as arms A-mx, R-mx, U2-mx and V5-mx (conf/pretrain_vision/eo_mor_mx/).
Every check ships with a deliberately broken control that must fail it. `.venv`; CPU except MX4g/MX8g (the GTX Titan X
at fp16, under the shared lock). Definitions fixed in the plan on 2026-12-07 at 12:27, before any check ran.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_mx.py --only MX1,MX3,MX4a,MX4b,MX5u,MX8u --out <dir>/cpu.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_mx.py --only MX4c,MX2,MX5,MX8 --out <dir>/cpu_runs.json
    flock /data/enric/reports/temporal/step9/.titanx.lock python eo/scripts/verify_mor_mx.py --only MX4g,MX8g \\
        --expect-gpu "GTX TITAN X" --out <dir>/gpu.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_mx.py --only MX6,MX7,MX9 --out <dir>/rest.json

  MX1 The class key (M1, eo/routing/mx_classes.py). On 3 micro-batches of each of the mixture's 7 streams (A-mx at full
      size), every position's class equals one derived from the INPUT IDS alone (image codebooks, BEN's classes, the
      date ids, the map slot with the row's task token, the task token, delimiters, padding), in the label frame; the
      stream read from content equals the schedule's (BEN split by input count); refusals: a Coords modality id, a map
      row without its task token, a micro-batch of two streams
                                     | the input frame (each position keyed by its own token); map codes keyed as
                                       their task's input modality
  MX2 Depth shares per (stream, class) (M2). A-mx's CPU smoke (MX4c): depth_shares.jsonl's line for update 2 equals a
      recount from checkpoint-1 (router-only top-1 on update 2's 16 micro-batches, counted by stream and class), exactly
                                     | the same top-1s counted under shuffled stream labels
  MX3 The balancing loss under per-micro-batch weighting (M3). (a) The default path (HF's num_items_in_batch) gives
      the pre-P0 router file's numbers bit for bit on a cell batch (arm A, 87,556), loss, balancing, z-loss and logits;
      without num_items_in_batch it still raises. (b) Under training.loss_per_microbatch each micro-batch's LM loss,
      balancing term and z-loss equal (mean CE, sum_d P_d f_d, mean lse^2) by hand, and one update's gradient through
      MoRTrainer equals sum_m grad(CE_m + 0.1 B_m + 0.001 Z_m) / 16 to 1e-6, for balancing_scope micro_batch and
      update (f from the update's count). The cell's ratio factor n_positions / n_labelled is reported
                                     | num_items_in_batch passed under loss_per_microbatch (raises); HF's per-token
                                       default lies far from the per-micro-batch gradient
  MX4 The arms on the mixture (M4). (a) A-mx's composed config differs from arm A's only in the data keys, and each
      sibling from A-mx only in its documented keys (V5-mx exactly as arm A from the 5-layer vanilla); seed 43's replay
      settings equal N6's record but for the seed. (b) Lattice position ids: on full-size replay micro-batches whose
      rows have different position ids, the MoR model's hidden states for the batch equal each row's alone.
      (c) pretrain.py, 2 updates on the CPU at fp32 of A-mx, A-mx-upd, R-mx, U2-mx and V5-mx (smoke micro-batches):
      exit 0, finite losses and grad norms, every scheduled stream logged, 85,680 ids saved, a depth_shares line per
      update (MoR). (g) The same at fp16 on the GTX Titan X
                                     | (a) arm A's own config read as A-mx; (b) the pre-P0 router file
                                       (2a58c53^'s; row 0's rotary for every row)
  MX5 The depth table from step 0, nine slots (M5). U2-mx's runs put every slot position, in every stream, at depth 2
      and dates, task tokens, delimiters and padding at 3, from update 1; its checkpoints carry the mixture's table
      record; the key (u) puts image inputs of task streams in their modality's slot, map codes in their task's
                                     | preflight refuses U2-mx's checkpoint resumed without its table (R-mx's config)
                                       and R-mx's under U2-mx's table; a cell table on the mixture and the mixture's
                                       rows on the cell are refused
  MX6 The evaluation path at 85,680 on a MoR model (M6): eo/scripts/verify_mor_mx_eval.py, every check and control
  MX7 paper_b_criteria.py and b0_landscape.py over nine slots, arm A's reading byte for byte (M7): their self-test
  MX8 The update-level balancing load (M8). (u) One micro-batch an update: the term equals arm A's per-micro-batch term
      bit for bit, on both scalings. (runs) In A-mx-upd's runs every update's pre-pass top-1 equals its forwards' at
      every position (prepass_mismatch 0) and counts all of the update's positions
                                     | a pre-pass on the previous update's micro-batches (the trainer stops); a
                                       shuffled count changes the term
  MX9 Preflight. Every check passes on the seven overlays
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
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

RESULTS = []
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
TMP = Path("/data/enric/tmp/mor_mx/gate")
N6_RUN = Path("/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_n6_20261204_100011")
ARM_A = "eo_terramesh/arm_a10cb3trnc_mor"
ARMS = {"a_mx": "eo_mor_mx/a_mx", "a_mx_s43": "eo_mor_mx/a_mx_s43", "a_mx_upd": "eo_mor_mx/a_mx_upd",
        "r_mx": "eo_mor_mx/r_mx", "r_mx_s43": "eo_mor_mx/r_mx_s43", "u2_mx": "eo_mor_mx/u2_mx",
        "v5_mx": "eo_mor_mx/v5_mx"}
RUN_ARMS = ("a_mx", "a_mx_upd", "r_mx", "u2_mx", "v5_mx")
#: the smoke's micro-batches (mx_cpu_smoke.yaml lists them with their reasons)
SMOKE = ["thread1.tokens_cap=2788", "thread1.replay.record=null", "thread1.tasks.ben.exposure=24000",
         "thread1.tasks.pastis.exposure=2842", "thread1.tasks.cloudsen12.exposure=20000",
         "thread1.tasks.kurosiwo.exposure=10800", "temporal.stages=[{dates:4,locations:1,epochs:null}]",
         "temporal.scenes_per_microbatch=1"]
RUN_SMOKE = SMOKE + ["dataloader_num_workers=0", "stop_steps=2", "save_steps=1", "eval_on_start=false",
                     "eval_steps=3300", "logging_steps=1", "wandb=false"]
#: the keys in which A-mx may differ from arm A (the data), and each sibling from A-mx
DATA_KEYS = ("dataset", "dataloader_prefetch_factor", "fixed_eval_steps", "max_length", "model_config.vocab_size",
             "multimodal.vocab", "per_device_train_batch_size", "per_device_eval_batch_size", "total_batch_size",
             "pretrain_init", "temporal", "thread1", "training", "wandb_project")
SIBLING_KEYS = {"a_mx_s43": ("seed", "thread1.replay.record"), "a_mx_upd": ("mor.token.balancing_scope",),
                "r_mx": ("mor.rand_router",), "r_mx_s43": ("mor.rand_router", "seed", "thread1.replay.record"),
                "u2_mx": ("mor.rand_router", "mor.token.depth_table"),
                "v5_mx": ("model_config.num_hidden_layers", "mor.enable", "recursive.enable")}
TITANX_LOCK = "/data/enric/reports/temporal/step9/.titanx.lock"
_CACHE: dict = {}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _env() -> None:
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
    TMP.mkdir(parents=True, exist_ok=True)


def _save_dir() -> Path:
    _env()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    return Path(save)


def _compose(arm: str, overrides=()):
    from eo.data import thread1_mix as TM
    return TM.compose(ARMS.get(arm, arm), list(overrides))


def _mixture(arm: str, overrides=()):
    from eo.data import thread1_mix as TM
    key = ("mixture", arm, tuple(overrides))
    if key not in _CACHE:
        _env()
        _CACHE[key] = TM.build_train(_compose(arm, overrides))
    return _CACHE[key]


def _indices(ds, stream: str, n: int = 3):
    from eo.data import thread1_mix as TM
    at = np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(stream))
    if not len(at):
        return []
    return sorted({int(at[0]), int(at[len(at) // 2]), int(at[-1])})[:n]


def _model(cfg, tiny: bool = False, seed: int = 0):
    """The arm's model as pretrain.py builds it (random init), optionally at a tiny width; fp32, CPU."""
    from omegaconf import OmegaConf, open_dict
    from model.sharing_strategy import SHARING_STRATEGY
    from model.util import load_model_from_config
    from util.config import preprocess_config
    cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(cfg, False)
    with open_dict(cfg):
        cfg.wandb = False
        cfg.precision = "fp32"
        if tiny:
            for k, v in {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
                         "num_key_value_heads": 2, "head_dim": 8}.items():
                cfg.model_config[k] = v
    cfg = preprocess_config(cfg)
    torch.manual_seed(seed)
    model = load_model_from_config(cfg)
    if cfg.recursive.get("enable"):
        model, _ = SHARING_STRATEGY[cfg.model](cfg, model)
    if cfg.mor.get("enable"):
        model.transform_layer_to_mor_token(cfg)
    if tiny:
        for q in model.parameters():                 # off the init's symmetries: every gradient non-trivial
            q.data.add_(0.02 * torch.randn_like(q))
    return model.float(), cfg


def _mor_layer(model):
    layers = [m for m in model.modules() if getattr(m, "mor_type", None) == "token"]
    assert len(layers) == 1, len(layers)
    return layers[0]


# The router file as it stood before P0's edits: model/mor_model/token_choice_router.py at 2a58c53^. P0's edits and this
# gate were committed together in 2a58c53, so HEAD's file is the edited one on every later tree; the blob is pinned by
# its hash so the reference cannot move with HEAD. Read through git (GIT_DIR, if set, names the repository, for a tree
# exported without .git).
PRE_P0_ROUTER_BLOB = "187caa9d558733116bd5d728d11ec73d52c347e0"


def _head_layer_class():
    """MoRLlamaDecoderLayer as it was before P0's edits (blob PRE_P0_ROUTER_BLOB), loaded into a module of its own."""
    if "head_cls" not in _CACHE:
        try:
            src = subprocess.check_output(["git", "cat-file", "blob", PRE_P0_ROUTER_BLOB], cwd=str(REPO), text=True,
                                          stderr=subprocess.PIPE)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise SystemExit(f"the pre-P0 router file (blob {PRE_P0_ROUTER_BLOB}) cannot be read from git at {REPO}: "
                             f"set GIT_DIR to the fork's .git ({getattr(e, 'stderr', '') or e})")
        live = (REPO / "model/mor_model/token_choice_router.py").read_text()
        if src == live:
            raise SystemExit("the pre-P0 router file equals this tree's: MX3a and MX4b's control would compare the "
                             "file with itself")
        p = TMP / "pre_p0_token_choice_router.py"
        p.write_text(src)
        spec = importlib.util.spec_from_file_location("pre_p0_token_choice_router", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE["head_cls"] = mod.MoRLlamaDecoderLayer
    return _CACHE["head_cls"]


def _router_capture(layer):
    """A forward hook on the router keeping its logits and the layer's top-1 (softmax * alpha, topk), as the layer."""
    import torch.nn.functional as F
    alpha = float(layer.cfg.mor.token.get("alpha", 1.0))
    cap = []

    def hook(_m, _i, w):
        cap.append((w.detach().clone(), torch.topk(F.softmax(w, dim=-1) * alpha, 1, dim=-1, sorted=False).indices.squeeze(-1)))
    return cap, layer.mor_router.register_forward_hook(hook)


# =============================================================================================================== MX1
def _expected_classes(key, ids: torch.Tensor, am: torch.Tensor, stream: str) -> torch.Tensor:
    """Each position's class from the INPUT IDS alone (MX1's reference): the next token's id range."""
    from eo.data import ben_vocab_nc as B
    from eo.data import map_vocab as MV
    from eo.data import temporal_vocab_nc as TV
    from eo.routing import mx_classes as MX
    lay = MV.for_total(85680)
    C = MX.CLASS_INDEX
    nxt = ids[:, 1:]
    out = torch.full_like(nxt, -9)
    for m in MX.IMAGE:
        info = TV.get_modality(m)
        sel = (nxt >= info.codebook_offset) & (nxt < info.codebook_offset + info.codebook_size)
        out[sel] = C[m]
    out[(nxt >= B.BASE) & (nxt < B.BASE + B.N_CLASSES)] = C["BEN"]
    date_ids = torch.tensor(sorted(set(int(i) for i in list(TV.DAY_IDS) + list(TV.YEAR_IDS))))
    out[torch.isin(nxt, date_ids)] = C["Date"]
    lo, n = lay.slot(MV.COMPACT_ARM)
    is_map = (nxt >= lo) & (nxt < lo + n)
    task_of_stream = {"pastis": "MAP_PASTIS", "cloudsen12": "MAP_CLOUDSEN12", "kurosiwo": "MAP_KUROSIWO"}
    if bool(is_map.any()):
        out[is_map] = C[task_of_stream[stream]]
    tasks = torch.tensor([lay.bo(t) for t in MX.MAP_TASKS])
    out[torch.isin(nxt, tasks)] = C["Task"]
    rest = out == -9
    real = am[:, :-1].bool()
    out[rest & real] = C["delim"]
    out[rest & ~real] = C["pad"]
    full = torch.full_like(ids, -1)
    full[:, :-1] = out
    return full


def mx1() -> None:
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    t0 = time.time()
    ds = _mixture("a_mx")
    key = MX.MixKey(85680)
    bad, n_pos, by_class, ctl_in, ctl_map, streams_ok = [], 0, {}, {}, {}, []
    for s in TM.STREAMS:
        for i in _indices(ds, s):
            b = ds[i]
            ids, mids, am = b["input_ids"], b["modality_ids"], b["attention_mask"]
            got_s = key.stream(ids)
            streams_ok.append(got_s == s)
            want = _expected_classes(key, ids, am, s)
            got = key.position_class(ids, mids, am)
            n_bad = int((got != want).sum())
            if n_bad:
                bad.append(f"{s}#{i}: {n_bad}")
            n_pos += int((got >= 0).sum())
            for c, k in zip(*torch.unique(got[got >= 0], return_counts=True)):
                by_class[MX.CLASSES[int(c)]] = by_class.get(MX.CLASSES[int(c)], 0) + int(k)
            ctl_in[(s, i)] = int((MX.input_frame_class(key, ids, mids, am) != want).sum())
            if s in ("pastis", "cloudsen12", "kurosiwo"):
                ctl_map[(s, i)] = int((MX.map_as_input_class(key, ids, mids, am) != want).sum())
    record("MX1 class key: every position's class is the one its next token's id names", not bad and all(streams_ok),
           f"{sum(len(_indices(ds, s)) for s in TM.STREAMS)} micro-batches of 7 streams, {n_pos:,} positions, "
           f"classes {by_class}; streams read from content = scheduled: {sum(streams_ok)} of {len(streams_ok)}; "
           f"off: {bad[:3] or 'none'}; {time.time() - t0:.0f} s")
    record("MX1 control: the input frame", all(v > 0 for v in ctl_in.values()),
           f"{sum(v > 0 for v in ctl_in.values())} of {len(ctl_in)} micro-batches flagged "
           f"(min {min(ctl_in.values())} positions off)")
    record("MX1 control: map codes keyed as their task's input modality", all(v > 0 for v in ctl_map.values()),
           f"{sum(v > 0 for v in ctl_map.values())} of {len(ctl_map)} map micro-batches flagged "
           f"(min {min(ctl_map.values())} positions off: every map code)")
    # refusals
    refused = {}
    b = ds[_indices(ds, "single")[0]]
    m7 = b["modality_ids"].clone()
    m7[0, 5] = 7
    refused["a Coords modality id"] = _raises(lambda: key.position_class(b["input_ids"], m7, b["attention_mask"]))
    p = ds[_indices(ds, "pastis")[0]]
    ids = p["input_ids"].clone()
    from eo.data import map_vocab as MV
    lay = MV.for_total(85680)
    ids[ids == lay.bo("PASTIS")] = lay.eo_map
    refused["a map row without its task token"] = _raises(lambda: key.position_class(ids, p["modality_ids"], p["attention_mask"]))
    c = ds[_indices(ds, "cloudsen12")[0]]
    k = ds[_indices(ds, "kurosiwo")[0]]
    from eo.data import temporal_vocab_nc as TV
    L = max(c["input_ids"].shape[1], k["input_ids"].shape[1])
    pad = lambda x: torch.nn.functional.pad(x[:1], (0, L - x.shape[1]), value=int(TV.PAD_ID))   # noqa: E731
    mixed = torch.cat([pad(c["input_ids"]), pad(k["input_ids"])])
    refused["a micro-batch of two streams"] = _raises(lambda: key.stream(mixed))
    record("MX1 refusals", all(refused.values()), "; ".join(f"{k}: {'raised' if v else 'NOT raised'}"
                                                              for k, v in refused.items()))


def _raises(fn) -> bool:
    try:
        fn()
    except (ValueError, RuntimeError, KeyError):
        return True
    return False


# =============================================================================================================== MX3
def _cell_batch(n: int = 4):
    from lm_dataset.load_dataset import load_dataset_from_config
    cfg = _compose(ARM_A)
    d = load_dataset_from_config(cfg)
    d = d["train"] if isinstance(d, dict) else d
    items = [d[i] for i in range(n)]
    return {k: torch.stack([torch.as_tensor(it[k]) for it in items]) for k in items[0]}


def _forward(model, b, **kw):
    inp = {k: v for k, v in b.items() if k != "modality_ids"}
    return model(**inp, **kw)


def mx3() -> None:
    _env()
    import torch.nn.functional as F
    t0 = time.time()
    # (a) the default path against the pre-P0 router file, on the cell (arm A at 87,556)
    cfg = _compose(ARM_A)
    model, _ = _model(cfg)
    model.train()
    b = _cell_batch()
    N = torch.tensor(int((b["labels"][:, 1:] != -100).sum()))
    new = _forward(model, b, num_items_in_batch=N)
    layer = _mor_layer(model)
    cls = layer.__class__
    layer.__class__ = _head_layer_class()
    try:
        old = _forward(model, b, num_items_in_batch=N)
    finally:
        layer.__class__ = cls
    same = {k: bool(torch.equal(getattr(new, k), getattr(old, k)))
            for k in ("loss", "balancing_loss", "router_z_loss", "logits")}
    raised = _raises(lambda: _forward(model, b))
    n_pos, n_lab = int(b["input_ids"].numel()), int((b["labels"][:, 1:] != -100).sum())
    record("MX3a the default path is the pre-P0 router's, bit for bit", all(same.values()) and raised,
           f"arm A at 87,556, 4 cell rows, train mode, num_items_in_batch {int(N)}: equal {same}; without "
           f"num_items_in_batch: {'raises' if raised else 'DOES NOT RAISE'}; the cell's balancing weight against the LM "
           f"loss is 0.1 x n_positions/n_labelled = 0.1 x {n_pos}/{n_lab} = 0.1 x {n_pos / n_lab:.4f} (reported, not "
           f"carried over: P0's definitions)")
    del model, new, old

    # (b) per micro-batch: the three terms by hand, and one update's gradient through MoRTrainer
    from eo.data import thread1_mix as TM
    cfg = _compose("a_mx", SMOKE)
    ds = _mixture("a_mx", SMOKE)
    M = ds.microbatches_per_update
    mbs = [ds[i] for i in range(M)]
    base, pcfg = _model(cfg, tiny=True)
    layer = _mor_layer(base)
    base.train()
    terms_bad = []
    for j, mb in enumerate(mbs[:6]):
        cap, h = _router_capture(layer)
        try:
            out = _forward(base, mb)
        finally:
            h.remove()
        w, d = cap[0]
        lab = mb["labels"][:, 1:]
        ce = F.cross_entropy(out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1]), lab.reshape(-1),
                             ignore_index=-100)
        p = F.softmax(w, dim=-1) * 1.0
        P = p.sum(dim=(0, 1)) / d.numel()
        f = 3 * torch.bincount(d.reshape(-1), minlength=3) / d.numel()
        B_ = (P * f).sum()
        Z = torch.square(torch.logsumexp(w, dim=-1)).mean()
        for name, got, ref in (("ce", out.loss, ce), ("B", out.balancing_loss, B_), ("Z", out.router_z_loss, Z)):
            if abs(float(got) - float(ref)) > 1e-5 * max(1.0, abs(float(ref))):
                terms_bad.append(f"mb{j} {name} {float(got):.6f} vs {float(ref):.6f}")
    ok_terms = not terms_bad
    raised_items = _raises(lambda: _forward(base, mbs[0], num_items_in_batch=torch.tensor(100)))

    grads = {}
    for scope in ("micro_batch", "update"):
        want = _ref_grad(base, mbs, scope)
        got = _trainer_grad(base, pcfg, mbs, scope, per_microbatch=True)
        grads[scope] = _rel(got, want)
    hf_tok = _trainer_grad(base, pcfg, mbs, "micro_batch", per_microbatch=False)
    r_ctl = _rel(hf_tok, _ref_grad(base, mbs, "micro_batch"))
    labelled = [int((mb["labels"][:, 1:] != -100).sum()) for mb in mbs]
    record("MX3b per micro-batch: (mean CE + 0.1 B + 0.001 Z) / 16, by hand and through MoRTrainer",
           ok_terms and all(v <= 1e-6 for v in grads.values()),
           f"terms on 6 micro-batches: {'equal' if ok_terms else terms_bad[:3]}; one update ({M} micro-batches, labelled "
           f"{labelled}) on a tiny 1+3+1 MoR at 85,680, fp32: |g - g_ref| / |g_ref| = {grads}; {time.time() - t0:.0f} s")
    record("MX3 control: num_items_in_batch under loss_per_microbatch; HF's per-token default",
           raised_items and r_ctl > 1e-3,
           f"num_items_in_batch passed: {'raises' if raised_items else 'NOT raised'}; HF's default lies {r_ctl:.3f} "
           f"from the per-micro-batch gradient")


def _set_scope(model, scope: str, counts=None):
    layer = _mor_layer(model)
    layer.eo_balancing_scope = scope
    layer.eo_update_counts = counts
    return layer


def _update_counts(model, mbs, **kw):
    layer = _mor_layer(model)
    cap, h = _router_capture(layer)
    step0 = layer.training_step
    try:
        with torch.no_grad():
            for mb in mbs:
                _forward(model, mb, **kw)
    finally:
        h.remove()
        layer.training_step = step0
    return sum(torch.bincount(d.reshape(-1), minlength=3) for _, d in cap), [d for _, d in cap]


def _ref_grad(base, mbs, scope: str) -> dict:
    model = copy.deepcopy(base)
    model.train()
    layer = _mor_layer(model)
    layer.eo_loss_per_microbatch = True
    if scope == "update":
        counts, _ = _update_counts(model, mbs)
        _set_scope(model, "update", counts)
    for mb in mbs:
        out = _forward(model, mb)
        ((out.loss + 0.1 * out.balancing_loss + 0.001 * out.router_z_loss) / len(mbs)).backward()
    _set_scope(model, "micro_batch", None)
    return {n: q.grad.detach().clone() for n, q in model.named_parameters() if q.grad is not None}


def _trainer_grad(base, pcfg, mbs, scope: str, per_microbatch: bool) -> dict:
    from omegaconf import OmegaConf, open_dict
    from transformers import TrainerCallback, TrainingArguments
    from transformers.utils import logging as hf_logging
    from eo.data import thread1_mix as TM
    from util.trainer_pt import MoRTrainer
    hf_logging.set_verbosity_error()
    model, c, grads = copy.deepcopy(base), copy.deepcopy(pcfg), {}
    OmegaConf.set_struct(c, False)
    with open_dict(c):
        c.training.loss_per_microbatch = per_microbatch
        c.mor.token.balancing_scope = scope
    layer = _mor_layer(model)
    layer.eo_loss_per_microbatch = per_microbatch
    layer.eo_balancing_scope = scope

    class Update(torch.utils.data.Dataset):
        orders_itself = True
        collate_fn = staticmethod(TM.unwrap_microbatch)

        def __len__(self):
            return len(mbs)

        def __getitem__(self, i):
            return {k: v.clone() for k, v in mbs[i].items()}

    class Grab(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kw):
            grads.update({n: q.grad.detach().clone() for n, q in model.named_parameters() if q.grad is not None})

    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        args = TrainingArguments(output_dir=td, per_device_train_batch_size=1, gradient_accumulation_steps=len(mbs),
                                 max_steps=1, learning_rate=0.0, max_grad_norm=0.0, use_cpu=True, report_to=[],
                                 save_strategy="no", logging_steps=1, dataloader_num_workers=0,
                                 remove_unused_columns=False, seed=42, disable_tqdm=True, log_level="error")
        MoRTrainer(model=model, args=args, train_dataset=Update(), data_collator=Update.collate_fn, cfg=c,
                   callbacks=[Grab()]).train()
    return grads


def _rel(a: dict, b: dict) -> float:
    if not b or set(a) != set(b):
        return float("inf")
    num = sum(float((a[n].double() - b[n].double()).pow(2).sum()) for n in b)
    return (num / sum(float(b[n].double().pow(2).sum()) for n in b)) ** 0.5


# =============================================================================================================== MX4
def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}."))
        if not d and prefix:
            out[prefix[:-1]] = {}
    else:
        out[prefix[:-1]] = d
    return out


def _diff_keys(a: dict, b: dict) -> set:
    fa, fb = _flat(a), _flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def _covered(keys: set, allowed) -> list:
    return sorted(k for k in keys if not any(k == a or k.startswith(a + ".") for a in allowed))


def _loaded(config: str) -> dict:
    from eo.train.preflight import _load_config
    return _load_config(REPO / "conf/pretrain_vision" / f"{config}.yaml")


def mx4a() -> None:
    t0 = time.time()
    a, arm_a = _loaded(ARMS["a_mx"]), _loaded(ARM_A)
    extra = _covered(_diff_keys(a, arm_a), DATA_KEYS)
    record("MX4a A-mx is arm A's recipe on the mixture: it differs from arm A only in the data keys", not extra,
           f"{len(_diff_keys(a, arm_a))} keys differ, all under {list(DATA_KEYS)}; outside them: {extra or 'none'}")
    sib_bad = {}
    for arm, allowed in SIBLING_KEYS.items():
        d = _diff_keys(_loaded(ARMS[arm]), a)
        sib_bad[arm] = (_covered(d, allowed), sorted(d))
    v5_vs = _diff_keys(_loaded(ARMS["v5_mx"]), a)
    b5 = _diff_keys(_loaded("eo_terramesh/arm_b10c5trnc_vanilla"), arm_a)
    record("MX4a the siblings differ from A-mx only in their documented keys",
           all(not x for x, _ in sib_bad.values()) and v5_vs == b5,
           "; ".join(f"{k}: {d}" + (f" (UNDOCUMENTED {x})" if x else "") for k, (x, d) in sib_bad.items())
           + f"; V5-mx vs A-mx = arm_b10c5trnc_vanilla vs arm A: {v5_vs == b5}")
    # seed 43's replay against N6's record, but the seed
    from eo.data import temporal_dataset as T
    from eo.data import thread1_mix as TM
    rec = json.loads((N6_RUN / T.DATA_RECORD).read_text())
    ch = {}
    for arm in ("a_mx_s43", "r_mx_s43"):
        cfg = _compose(arm)
        ch[arm] = T.data_record_changes(rec, T.data_settings(TM.replay_config(cfg)))
    ok = all(c == ["seed: 42 -> 43"] for c in ch.values())
    record("MX4a seed 43's replay is N6's settings but the seed", ok, f"changes against N6's record: {ch}")
    ctl = _covered(_diff_keys(arm_a, arm_a), DATA_KEYS)
    ctl_d = _diff_keys(_loaded(ARMS["a_mx"]), _loaded(ARMS["a_mx_s43"]))
    record("MX4a control: arm A against arm B10c-5L and A-mx against its seed 43 are flagged",
           bool(_covered(b5, DATA_KEYS)) and bool(_covered(ctl_d, ())) and not ctl,
           f"arm B10c-5L vs arm A outside the data keys: {_covered(b5, DATA_KEYS)}; A-mx vs seed 43: {sorted(ctl_d)}; "
           f"{time.time() - t0:.0f} s")


def mx4b() -> None:
    """Lattice position ids: each row's hidden states alone equal the batch's (module docstring)."""
    from eo.data import thread1_mix as TM
    t0 = time.time()
    ds = _mixture("a_mx")
    model, _ = _model(_compose("a_mx"))
    model.eval()
    layer = _mor_layer(model)
    res, ctl = {}, {}
    for s in ("single", "temporal"):
        at = np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(s))
        b = None
        for i in at[:20]:
            c = ds[int(i)]
            if int((c["position_ids"] != c["position_ids"][0]).any(dim=1).sum()) >= 2:
                b = c
                break
        if b is None:
            res[s] = None
            continue
        rows = [int(r) for r in torch.nonzero((b["position_ids"] != b["position_ids"][0]).any(dim=1)).flatten()[:3]]

        def hidden(batch):
            with torch.no_grad():
                return model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                   position_ids=batch["position_ids"]).last_hidden_state

        def row_gap():
            hb = hidden(b)
            gap = 0.0
            for r in rows:
                one = {k: v[r:r + 1] for k, v in b.items()}
                n = int(one["attention_mask"].sum())
                h1 = hidden({k: v[:, :n] for k, v in one.items()})
                gap = max(gap, float((hb[r, :n] - h1[0]).abs().max()))
            return gap
        res[s] = (row_gap(), tuple(b["input_ids"].shape), rows)
        cls = layer.__class__
        layer.__class__ = _head_layer_class()
        try:
            ctl[s] = row_gap()
        finally:
            layer.__class__ = cls
    ok = all(v is not None and v[0] <= 1e-4 for v in res.values())
    record("MX4b lattice position ids: a row's hidden states alone equal the batch's", ok,
           f"A-mx's model (random init, fp32, CPU), full-size micro-batches, rows whose position ids differ from row 0: "
           f"max |dh| {res}; {time.time() - t0:.0f} s")
    record("MX4b control: the pre-P0 router file (row 0's rotary for every row)", all(v > 1e-2 for v in ctl.values()),
           f"max |dh| {ctl}")


def _pretrain(rel: str, config: str, overrides=(), device: str = "cpu", timeout: int = 7200):
    out = _save_dir() / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    if device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")
    else:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=device)
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", config,
           f"name={out.name}", f"output_dir={rel}", f"wandb_run_name={out.name}", f"hydra.run.dir={out}/hydra"]
    cmd += list(overrides)
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pretrain.log").write_text(r.stdout + r.stderr)
    return r, out


def _run_dir(tag: str, arm: str) -> str:
    return f"mor_mx/gate/{tag}_{arm}"


def _runs(tag: str, device: str, precision: str) -> dict:
    """pretrain.py, 2 updates of every arm in RUN_ARMS at the smoke's micro-batches, cached per tag."""
    key = ("runs", tag)
    if key in _CACHE:
        return _CACHE[key]
    import shutil
    out = {}
    for arm in RUN_ARMS:
        rel = _run_dir(tag, arm)
        d = _save_dir() / "pretrain" / rel
        if d.exists():
            shutil.rmtree(d)
        t0 = time.time()
        r, d = _pretrain(rel, ARMS[arm], RUN_SMOKE + [f"precision={precision}"], device=device)
        out[arm] = {"rc": r.returncode, "dir": d, "s": time.time() - t0,
                    "tail": "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])}
        print(f"  {tag} {arm}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
    _CACHE[key] = out
    return out


def _log_lines(d: Path) -> list:
    ck = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not ck:
        return []
    st = json.loads((ck[-1] / "trainer_state.json").read_text())
    return [x for x in st.get("log_history", []) if "loss" in x and not any(k.startswith("eval_") for k in x)]


def _depth_lines(d: Path) -> tuple:
    p = d / "depth_shares.jsonl"
    if not p.is_file():
        return None, []
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    hdr = rows[0]["header"] if rows and "header" in rows[0] else None
    return hdr, [x for x in rows if "step" in x]


def _scheduled_streams(arm: str, update: int) -> set:
    from eo.routing import mx_classes as MX
    ds = _mixture(arm, SMOKE)
    M = ds.microbatches_per_update
    names = set()
    for i in range(update * M, (update + 1) * M):
        s, _ = ds.stream_at(i)
        names.add("ben" if s.startswith("ben") else s)
    return names


def _check_runs(tag: str, runs: dict, precision: str) -> None:
    import math
    probs = {}
    for arm, r in runs.items():
        p = []
        if r["rc"] != 0:
            p.append(f"exit {r['rc']}: {r['tail'][-300:]}")
            probs[arm] = p
            continue
        lines = _log_lines(r["dir"])
        if len(lines) != 2:
            p.append(f"{len(lines)} training log lines")
        elif abs(float(lines[0]["loss"]) - math.log(85680)) > 1.0:
            # an untrained model's logged loss is ln V; the per-micro-batch weighting once logged 16x it
            p.append(f"update 1's logged loss {float(lines[0]['loss']):.3f}, not near ln 85,680 = {math.log(85680):.3f}")
        if arm in ("a_mx", "a_mx_upd") and lines and not 0.5 < float(lines[0].get("balancing_loss", -1)) < 2.0:
            # an untrained router's B = sum_d P_d f_d is near 1; the per-micro-batch sum once logged 16x it
            p.append(f"update 1's logged balancing_loss {lines[0].get('balancing_loss')}, not near 1")
        for j, x in enumerate(lines):
            for k in ("loss", "grad_norm"):
                if k not in x or not math.isfinite(float(x[k])):
                    p.append(f"step {x.get('step')}: {k} {x.get(k)}")
            want = _scheduled_streams(arm, j)
            got = {k[len("loss_stream_"):] for k in x if k.startswith("loss_stream_")}
            if got != want:
                p.append(f"step {x.get('step')}: streams logged {sorted(got)} vs scheduled {sorted(want)}")
        cfgj = json.loads((r["dir"] / "checkpoint-2" / "config.json").read_text()) if (r["dir"] / "checkpoint-2").is_dir() else {}
        if cfgj.get("vocab_size") != 85680:
            p.append(f"saved vocab_size {cfgj.get('vocab_size')}")
        if arm != "v5_mx":
            hdr, rows = _depth_lines(r["dir"])
            if hdr is None or hdr.get("streams") is None or [x["step"] for x in rows] != [1, 2]:
                p.append(f"depth_shares: header {bool(hdr)}, steps {[x.get('step') for x in rows]}")
            elif any(len(x["counts"]) != len(hdr["classes"]) for x in rows):
                p.append("depth_shares: a line with the wrong class count")
        probs[arm] = p
    info = {arm: (f"{r['s']:.0f} s, loss {[round(float(x['loss']), 3) for x in _log_lines(r['dir'])]}, grad_norm "
                  f"{[round(float(x.get('grad_norm', float('nan'))), 3) for x in _log_lines(r['dir'])]}")
            for arm, r in runs.items() if r["rc"] == 0}
    record(f"MX4{tag[0]} pretrain.py, 2 updates of each arm on the mixture ({tag}, {precision})",
           not any(probs.values()),
           f"problems: {({k: v for k, v in probs.items() if v}) or 'none'}; {info}")


def mx4c() -> None:
    _check_runs("cpu", _runs("cpu", "cpu", "fp32"), "fp32")


def _gpu_index(expect: str) -> str:
    """The PCI-order index of the card named `expect` (nvidia-smi), asserted through torch in a child process."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True)
    idx = [ln.split(",")[0].strip() for ln in q.stdout.splitlines() if expect in ln]
    if len(idx) != 1:
        raise RuntimeError(f"no single card named {expect!r}: {q.stdout!r}")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=idx[0])
    name = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0))"], env=env,
                          capture_output=True, text=True).stdout.strip()
    if expect not in name:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={idx[0]} under PCI order is {name!r}, not {expect!r}")
    return idx[0]


def mx4g(expect_gpu: str) -> None:
    _check_runs("gpu", _runs("gpu", _gpu_index(expect_gpu), "fp16"), "fp16")


# =============================================================================================================== MX2
def mx2() -> None:
    """depth_shares.jsonl's update 2 against a recount from checkpoint-1 (A-mx's CPU smoke)."""
    from eo.routing import mx_classes as MX
    t0 = time.time()
    runs = _runs("cpu", "cpu", "fp32")
    d = runs["a_mx"]["dir"]
    hdr, rows = _depth_lines(d)
    line = [x for x in rows if x["step"] == 2]
    if runs["a_mx"]["rc"] != 0 or not line:
        record("MX2 depth shares per (stream, class) against a recount", False, f"no update-2 line in {d}")
        return
    got = np.asarray(line[-1]["counts"]).reshape(len(hdr["streams"]), len(hdr["stream_classes"]), -1)
    cfg = _compose("a_mx", SMOKE)
    model, _ = _model(cfg)
    from safetensors.torch import load_file
    ck = d / "checkpoint-1"
    sd = load_file(str(ck / "model.safetensors")) if (ck / "model.safetensors").is_file() else torch.load(
        str(ck / "pytorch_model.bin"), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("lm_head.weight")]
    model.train()
    layer = _mor_layer(model)
    key = MX.MixKey(85680)
    ds = _mixture("a_mx", SMOKE)
    M = ds.microbatches_per_update
    recount = np.zeros_like(got)
    shuffled = np.zeros_like(got)
    rng = np.random.default_rng(0)
    batches = [ds[i] for i in range(M, 2 * M)]
    streams = [key.stream(b["input_ids"]) for b in batches]
    perm = rng.permutation(len(streams))
    while all(streams[p] == streams[q] for p, q in zip(perm, range(len(streams)))):
        perm = rng.permutation(len(streams))
    cap, h = _router_capture(layer)
    try:
        with torch.no_grad():
            for b in batches:
                try:
                    _forward(model, b)
                except KeyError:          # the balancing term wants num_items_in_batch only under HF's default
                    pass
    finally:
        h.remove()
    for j, (b, (_, top)) in enumerate(zip(batches, cap)):
        cls = key.position_class(b["input_ids"], b["modality_ids"], b["attention_mask"])
        for s_name, out in ((streams[j], recount), (streams[perm[j]], shuffled)):
            si = MX.STREAM_INDEX[s_name]
            m = cls >= 0
            np.add.at(out[si], (cls[m].numpy(), top[m].numpy()), 1)
    ok = bool(np.array_equal(got, recount)) and not missing and not unexpected
    nz = {f"{s}/{c}": got[i, j].tolist() for i, s in enumerate(hdr["streams"]) for j, c in enumerate(hdr["stream_classes"])
          if got[i, j].sum() and c not in ("delim", "pad")}
    record("MX2 depth shares per (stream, class): update 2's line equals a recount from checkpoint-1", ok,
           f"A-mx CPU smoke, {M} micro-batches of streams {sorted(set(streams))}, {int(got.sum()):,} positions; "
           f"cells off {int((got != recount).any(-1).sum())}; load missing {missing[:3]} unexpected {unexpected[:3]}; "
           f"body cells {dict(list(nz.items())[:6])}; {time.time() - t0:.0f} s")
    record("MX2 control: the same top-1s under shuffled stream labels", not np.array_equal(got, shuffled),
           f"cells off {int((got != shuffled).any(-1).sum())}")


# =============================================================================================================== MX5
def mx5u() -> None:
    """The table key on task streams, and the frame refusals."""
    from eo.routing import mx_classes as MX
    from eo.train import depth_table as DT
    ds = _mixture("a_mx", SMOKE)
    key = MX.MixKey(85680)
    want = {"ben1": {"S2L2A": 0, "S1GRD": 1, "BEN": 5}, "pastis": {"S2L2A": 0, "MAP_PASTIS": 6},
            "cloudsen12": {"S2L2A": 0, "MAP_CLOUDSEN12": 7}, "kurosiwo": {"S1GRD": 1, "DEM": 2, "MAP_KUROSIWO": 8},
            "temporal": {"S2L2A": 0, "NDVI": 3, "LULC": 4, "Date": -1}}
    bad, seen = [], {}
    for s, m in want.items():
        b = ds[_indices(ds, s)[0]]
        cls = key.position_class(b["input_ids"], b["modality_ids"], b["attention_mask"])
        slot = key.table_slot_key(b["input_ids"], b["modality_ids"], b["attention_mask"])
        for c, sl in m.items():
            sel = cls == MX.CLASS_INDEX[c]
            vals = sorted(set(slot[sel].tolist()))
            seen[f"{s}/{c}"] = vals
            if vals and vals != [sl]:
                bad.append(f"{s}/{c} -> {vals}")
        for c in ("Task", "delim", "pad", "Date"):
            if bool((slot[cls == MX.CLASS_INDEX[c]] != -1).any()):
                bad.append(f"{s}/{c} has a slot")
    record("MX5u the table key: image inputs of every stream in their modality's slot, map codes in their task's, "
           "BEN in BEN's; dates, task tokens, delimiters and padding none", not bad,
           f"{seen}; off: {bad or 'none'}")
    u2 = _compose("u2_mx")
    r1 = _raises(lambda: DT.read_block(_compose(ARMS["r_mx"], ["+mor.token.depth_table.rows={S2L2A:[0,1,0],S1:[0,1,0],"
                                                                "DEM:[0,1,0],NDVI:[0,1,0],LULC:[0,1,0]}",
                                                                "+mor.token.depth_table.gate=one",
                                                                "+mor.token.depth_table.seed=0"])))
    cell = _compose("eo_terramesh/arm_a10crb3trnct2g1_random")
    from omegaconf import OmegaConf
    OmegaConf.set_struct(cell, False)
    cell.mor.token.depth_table.rows = u2.mor.token.depth_table.rows
    r2 = _raises(lambda: DT.read_block(cell))
    t_u2 = DT.read_block(u2)
    t_cell = DT.read_block(_compose("eo_terramesh/arm_a10crb3trnct2g1_random"))
    record("MX5u control: a cell table on the mixture and the mixture's rows on the cell are refused; the records differ",
           r1 and r2 and DT.identity(t_u2) != DT.identity(t_cell) and "frame" not in DT.identity(t_cell),
           f"cell rows on thread1_mix: {'refused' if r1 else 'ACCEPTED'}; nine rows on the cell: "
           f"{'refused' if r2 else 'ACCEPTED'}; U2-mx's record names frame {DT.identity(t_u2).get('frame')!r}, the "
           f"cell's none (unchanged)")


def mx5() -> None:
    """U2-mx's runs: every slot at depth 2 from update 1; its records; preflight's resume refusals."""
    from eo.routing import mx_classes as MX
    from eo.train import depth_table as DT
    from eo.train import preflight as PF
    for tag, runs in [(t, _CACHE[("runs", t)]) for t in ("cpu", "gpu") if ("runs", t) in _CACHE]:
        r = runs["u2_mx"]
        hdr, rows = _depth_lines(r["dir"])
        if r["rc"] != 0 or hdr is None:
            record(f"MX5 U2-mx's run ({tag}): every slot at depth 2", False, f"exit {r['rc']}")
            continue
        bad, tot = [], {}
        for x in rows:
            c = np.asarray(x["counts"]).reshape(len(hdr["streams"]), len(hdr["stream_classes"]), -1)
            for si, s in enumerate(hdr["streams"]):
                for ci, k in enumerate(hdr["stream_classes"]):
                    n = c[si, ci]
                    if not n.sum():
                        continue
                    depth = 1 if MX.TABLE_SLOT_OF_CLASS.get(k) is not None else 2
                    tot[k] = tot.get(k, 0) + int(n.sum())
                    if int(n[depth]) != int(n.sum()):
                        bad.append(f"step {x['step']} {s}/{k}: {n.tolist()}")
        recs = sorted(r["dir"].glob("checkpoint-*/" + DT.FILE))
        rec_ok = bool(recs) and all(json.loads(p.read_text())["table"] == DT.identity(DT.read_block(_compose("u2_mx")))
                                    for p in recs)
        record(f"MX5 U2-mx's run ({tag}): every slot position at depth 2, every other at 3, from update 1; table records",
               not bad and rec_ok and [x["step"] for x in rows] == [1, 2],
               f"positions by class {tot}; off: {bad[:3] or 'none'}; {len(recs)} checkpoints carry the mixture's record: "
               f"{rec_ok}")
    runs = _CACHE.get(("runs", "cpu")) or _CACHE.get(("runs", "gpu"))
    if runs is None:
        record("MX5 control: preflight's resume refusals", False, "no runs to resume (run MX4c or MX4g first)")
        return
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")

    def check(config: str, run_dir: Path):
        c = PF.PreflightContext(gpu_alias="titanx", run_dir=run_dir, config_path=REPO / "conf/pretrain_vision" /
                                f"{config}.yaml", overrides={}, env=env, check_torch=False, allow_existing=True,
                                resuming=True, n_gpus=1)
        return PF.check_depth_table(c)
    own = check(ARMS["u2_mx"], runs["u2_mx"]["dir"])
    no_table = check(ARMS["r_mx"], runs["u2_mx"]["dir"])
    no_record = check(ARMS["u2_mx"], runs["r_mx"]["dir"])
    record("MX5 control: a table run resumed without its table, and a random-router checkpoint under the table, refused",
           own.ok and not no_table.ok and not no_record.ok,
           f"U2-mx's own resume: {own.ok} ({own.detail[:80]}); under R-mx's config: {no_table.ok} ({no_table.detail[:90]}); "
           f"R-mx's checkpoint under U2-mx: {no_record.ok} ({no_record.detail[:90]})")


# =============================================================================================================== MX8
def mx8u() -> None:
    """One micro-batch an update: the update-level term equals arm A's, bit for bit; the controls."""
    t0 = time.time()
    cfg = _compose("a_mx", SMOKE)
    ds = _mixture("a_mx", SMOKE)
    model, _ = _model(cfg)
    model.train()
    layer = _mor_layer(model)
    res, shuf = {}, {}
    for s in ("single", "pastis", "ben1"):
        mb = ds[_indices(ds, s)[0]]
        N = torch.tensor(int((mb["labels"][:, 1:] != -100).sum()))
        for scaling in ("per_token", "per_microbatch"):
            layer.eo_loss_per_microbatch = scaling == "per_microbatch"
            kw = {} if layer.eo_loss_per_microbatch else {"num_items_in_batch": N}
            _set_scope(model, "micro_batch", None)
            torch.manual_seed(0)
            a = _forward(model, mb, **kw).balancing_loss
            counts, _ = _update_counts(model, [mb], **kw)
            _set_scope(model, "update", counts)
            b = _forward(model, mb, **kw).balancing_loss
            _set_scope(model, "update", counts[torch.tensor([2, 0, 1])])
            c = _forward(model, mb, **kw).balancing_loss
            res[(s, scaling)] = bool(torch.equal(a, b))
            shuf[(s, scaling)] = float((c - a).abs())
    _set_scope(model, "micro_batch", None)
    layer.eo_loss_per_microbatch = True
    record("MX8u one micro-batch an update: the update-level term equals arm A's, bit for bit", all(res.values()),
           f"A-mx's model (random init, fp32): {res}; {time.time() - t0:.0f} s")
    record("MX8u control: a shuffled count changes the term", all(v > 0 for v in shuf.values()),
           f"|term(shuffled) - term| {({k: f'{v:.2e}' for k, v in shuf.items()})}")
    # the control on the trainer: a pre-pass on the previous update's micro-batches
    from omegaconf import OmegaConf, open_dict
    from transformers import TrainingArguments
    from transformers.utils import logging as hf_logging
    from util.trainer_pt import MoRTrainer
    hf_logging.set_verbosity_error()
    M = ds.microbatches_per_update
    prev, cur = [ds[i] for i in range(M)], [ds[i] for i in range(M, 2 * M)]
    c = copy.deepcopy(_model(cfg)[1])
    OmegaConf.set_struct(c, False)
    with open_dict(c):
        c.mor.token.balancing_scope = "update"
    m2, _ = _model(cfg)
    l2 = _mor_layer(m2)
    l2.eo_balancing_scope = "update"
    m2.train()
    with tempfile.TemporaryDirectory(dir=str(TMP)) as td:
        args = TrainingArguments(output_dir=td, per_device_train_batch_size=1, gradient_accumulation_steps=M,
                                 max_steps=1, use_cpu=True, report_to=[], save_strategy="no",
                                 remove_unused_columns=False, disable_tqdm=True, log_level="error")
        tr = MoRTrainer(model=m2, args=args, cfg=c)

        def one_update(pre, batches):
            tr._mx_prepass(m2, pre, 0)
            for mb in batches:
                inputs = {k: v.clone() for k, v in mb.items()}
                tr.compute_loss(m2, inputs)
            tr._mx_end_update()
            return tr._mx["last"]
        good = one_update(cur, cur)
        stale = {}
        flipped = [dict(mb, input_ids=mb["input_ids"].flip(1)) for mb in cur]     # same shapes, other content
        for name, pre in (("the previous update's micro-batches", prev), ("same shapes, other tokens", flipped)):
            try:
                one_update(pre, cur)
                stale[name] = "not stopped"
            except RuntimeError as e:
                stale[name] = f"stopped: {str(e)[:120]}"
                tr._mx["queue"].clear()
                tr._mx["mismatch_t"] = None
                l2.eo_update_counts = None
                l2.eo_expect_top1 = None
    record("MX8u the trainer's pre-pass on the update's own micro-batches: 0 mismatches",
           good["prepass_mismatch"] == 0 and good["prepass_positions"] == sum(int(mb["input_ids"].numel()) for mb in cur),
           f"{good}")
    record("MX8u control: a pre-pass on other micro-batches stops the run",
           all(v.startswith("stopped") for v in stale.values()), f"{stale}")


def mx8(tag: str) -> None:
    runs = _CACHE.get(("runs", tag))
    if runs is None:
        record(f"MX8 A-mx-upd's run ({tag})", False, "no runs")
        return
    r = runs["a_mx_upd"]
    hdr, rows = _depth_lines(r["dir"])
    ds = _mixture("a_mx_upd", SMOKE)
    M = ds.microbatches_per_update
    want = [sum(int(ds[i]["input_ids"].numel()) for i in range(u * M, (u + 1) * M)) for u in (0, 1)]
    got = [(x.get("prepass_mismatch"), x.get("prepass_positions"), sum(x.get("update_counts") or [0])) for x in rows]
    ok = r["rc"] == 0 and len(got) == 2 and all(g[0] == 0 and g[1] == w and g[2] == w for g, w in zip(got, want))
    record(f"MX8 A-mx-upd's run ({tag}): every update's pre-pass top-1 equals its forwards' and counts the whole update",
           ok, f"(mismatch, positions, counted) per update {got}; the updates' positions {want}; header "
               f"{(hdr or {}).get('balancing_scope', '')[:60]!r}")


# =============================================================================================================== MX6, MX7, MX9
def _sub(name: str, cmd: list, timeout: int = 4 * 3600) -> None:
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "")))
    out = (r.stdout + r.stderr).strip().splitlines()
    summary = [ln for ln in out if (ln.startswith("{") or ln.startswith("[")) and len(ln.strip()) > 2][-1:] or out[-3:]
    record(name, r.returncode == 0, f"exit {r.returncode} in {time.time() - t0:.0f} s; {' '.join(summary)[:600]}")
    (TMP / f"{name.split()[0]}.log").write_text("\n".join(out))


def mx6() -> None:
    p = REPO / "eo/scripts/verify_mor_mx_eval.py"
    if not p.is_file():
        record("MX6 the evaluation path at 85,680 on a MoR model", False, f"{p} does not exist")
        return
    _sub("MX6 the evaluation path at 85,680 on a MoR model (verify_mor_mx_eval.py)", [sys.executable, str(p)])


def mx7(cmd: Optional[str]) -> None:
    """M7's own gate (eo/experiments/routing/mx_m7_gate.py: 25 checks, arm A's stored readings byte for byte)."""
    argv = cmd.split() if cmd else [sys.executable, str(REPO / "eo/experiments/routing/mx_m7_gate.py"),
                                    "--tmp", str(TMP / "m7")]
    _sub("MX7 paper_b_criteria.py and b0_landscape.py over nine slots (mx_m7_gate.py)", argv)


def mx9() -> None:
    from eo.train import preflight as PF
    _save_dir()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    res = {}
    for arm, config in ARMS.items():
        d = Path(tempfile.mkdtemp(prefix="mx9_", dir=str(TMP))) / "fresh"
        c = PF.PreflightContext(gpu_alias="titanx", run_dir=d, config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml",
                                overrides={}, env=env, check_torch=False, allow_existing=False, resuming=False, n_gpus=1)
        out = PF.run_checks(c)
        res[arm] = (all(r.ok for r in out), len(out), [f"{r.name}: {r.detail[:90]}" for r in out if not r.ok])
    record("MX9 preflight: every check passes on the seven overlays", all(v[0] for v in res.values()),
           "; ".join(f"{k}: {n} checks" + (f", failing {b}" if b else "") for k, (ok, n, b) in res.items()))
    bad = PF.check_thread1_data(PF.PreflightContext(
        gpu_alias="titanx", run_dir=Path(tempfile.mkdtemp(dir=str(TMP))) / "fresh",
        config_path=REPO / "conf/pretrain_vision" / f"{ARMS['a_mx']}.yaml", overrides={"mor.type": "expert"}, env=env,
        check_torch=False, allow_existing=False, resuming=False, n_gpus=1))
    record("MX9 control: an expert-choice MoR on the mixture is refused", not bad.ok, bad.detail[:140])


# =============================================================================================================== main
ORDER = ("MX1", "MX3", "MX4a", "MX4b", "MX5u", "MX8u", "MX4c", "MX2", "MX4g", "MX5", "MX8", "MX8g", "MX6", "MX7", "MX9")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(ORDER))
    ap.add_argument("--out", default=None)
    ap.add_argument("--expect-gpu", default="GTX TITAN X")
    ap.add_argument("--mx7-cmd", default=None, help="override M7's gate command (default: eo/experiments/routing/mx_m7_gate.py)")
    a = ap.parse_args()
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    unknown = [x for x in only if x not in ORDER]
    if unknown:
        raise SystemExit(f"unknown checks {unknown}; known {list(ORDER)}")
    _env()
    t0 = time.time()
    fns = {"MX1": mx1, "MX3": mx3, "MX4a": mx4a, "MX4b": mx4b, "MX5u": mx5u, "MX8u": mx8u, "MX4c": mx4c, "MX2": mx2,
           "MX4g": lambda: mx4g(a.expect_gpu), "MX5": mx5, "MX8": lambda: mx8("cpu"), "MX8g": lambda: mx8("gpu"),
           "MX6": mx6, "MX7": lambda: mx7(a.mx7_cmd), "MX9": mx9}
    for k in ORDER:
        if k in only:
            try:
                fns[k]()
            except Exception as e:                       # noqa: BLE001 - a crash is a failed check, with its reason
                import traceback
                traceback.print_exc()
                record(f"{k} crashed", False, f"{type(e).__name__}: {str(e)[:300]}")
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"\n{n_ok} of {len(RESULTS)} checks pass ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"results": RESULTS, "only": only, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                           "seconds": round(time.time() - t0)}, indent=1))
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
