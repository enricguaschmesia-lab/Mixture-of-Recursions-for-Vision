#!/usr/bin/env python
"""Phase 3 -- the verification gate (D3.10).

Same discipline as verify_phase2.py: every check ships with a deliberately
broken control that proves the check can fail (CLAUDE.md rule 2). A check that
only ever passes is not evidence.

W0-W9 are specified in PHASE3_PLAN.md Step 9. They land with the step that
produces them rather than all at the end, so a step is never "done" with an
unverified deliverable:

  W0  verify_phase2 V0-V10 still pass     [Step 1]  the regression net
  W1  train n eval empty at GROUP level   [Step 1]
  W2  eval covers every active modality   [Step 1]
  W3  eval loop runs; untrained ~ ln(V)   [Step 1]
  W4  per-modality loss in BOTH arms      [Step 5]
  W5  fp16 matches fp32 within tolerance  [Step 2]
  W6  generated ids land in target slot   [Step 6]
  W7  decode metrics collapse on shuffle  [Step 7]  every artifact under STEP7_ROOT
  W8  arm configs differ only as intended [Step 4]
  W8' ...and the same for A10 / B10       [Step 11]
  W9  resume gives a continuous curve     [Step 0]  covered by
                                                    eo.train.preflight_controls
  W10 depth is content-driven             [Step 8]  reads the Step 8 artifact
  W11 10-epoch arms change only budget    [Step 11] plus the LR schedule,
                                                    anchored on arm A's run
  W12 sources=None target-last unchanged  [Step 12] P3, token for token; and
                                                    trim_collate drops only padding
  W13 build_prompt(sources=None) unchanged [Step 12.5] D3.11's prompt, token for
                                                    token, and a prompt is the prefix
                                                    of TargetLast's sequence
  W14 B10c/A10c change only token_set     [next steps 2026-10-11, Step 2] and
                                                    the key reaches the data
  W15 Step 4 controls one key each        [next steps, Step 4] A10cR has no
                                                    router; B10c-11L matches A10c's
                                                    non-embedding parameters
  W16 T360 changes only size/data/budget [train split, 2026-10-25] 2 epochs,
                                                    398.69 M parameters, and the key
                                                    reaches the data (TERRAMESH_TRAIN_TOK_ROOT)
  W17 A10cR5 changes only the recursions [depth sweep, 2026-10-27] Nr 5 at
                                                    47 layers: base_depth 9, A10cR's
                                                    parameters, five tied blocks
  W18 forced depth is what it claims     [depth sweep, 2026-10-27] every token
                                                    at D (above Nr too), pass-through
                                                    exact, extension exact (forward)
  W19 CLEVR-init arms differ as intended [CLEVR init, 2026-10-27] B10cV/B10cS and
                                                    their stage 1s; K = 330 at a constant LR;
                                                    through the hook, V and S share the table
                                                    bit for bit and only the table trains
  W20 stage 1 freezes; handoff; stage 2  [CLEVR init, 2026-10-27] through pretrain.py,
                                                    2 steps each: body bit for bit, optimizer
                                                    holds the table alone; the unfrozen control
                                                    is refused by record and by body. On one
                                                    visible card, else CPU at fp32 (~10 min)
  W21 learned-router forced depth        [depth sweep, 2026-10-28] every token at D
                                                    (above Nr too), the gate the router's own,
                                                    pass-through and extension exact, D <= Nr
                                                    = the earlier force<D>; target scope moves
                                                    the target alone (forward)
  W22 LLM-init arms differ as intended   [LLM init, 2026-10-28] W19 for B10cL/B10cLS (the
                                                    SmolLM-135M body and its shuffled control),
                                                    which also differ from B10cV/B10cS in the
                                                    body alone and share their table bit for bit
  W23 the same stages for the LLM init   [LLM init, 2026-10-28] W20 for B10cL
  W24 a nan per-modality CE marks one    [LLM init, 2026-10-28] the train and eval
      logging interval, not the run                 accumulators reset with zero_(); control:
                                                    the old `x -= x` reset stays nan
  W25 LoRA on the frozen LLM body        [LLM LoRA, 2026-10-29] B10cL-LoRA differs from
                                                    B10cL in lora and precision alone; built
                                                    on B10cL's stage 1 it is that model exactly
                                                    (B = 0) and trains the table and 406 adapter
                                                    tensors; through pretrain.py (2 steps, then
                                                    a resume to 4) the body stays stage 1's bit
                                                    for bit and the checkpoint reloads strictly.
                                                    Controls: a stray key, B != 0, the full
                                                    fine-tune moving the body, an unwrapped
                                                    strict load refused. One card or CPU, fp32

  W26 the router-only pass is the router [B0, 2026-11-07] capture_router on an untrained A10c:
                                                    logits equal a full pass bit for bit, and depth,
                                                    gate and both modality frames equal run_pass's.
                                                    Controls: other rows differ; a random router and
                                                    a wrapped router are refused. W26s (no GPU):
                                                    eo/routing/stats.py gives known answers
  W27 a random router's target scope     [B0 Step 6, 2026-11-08] on an untrained A10cR, target-last DEM
                                                    rows at fp32: the target's predicting positions at d,
                                                    every other position keeps its depth and gate across d,
                                                    context logits within 1e-4; the own-draw baseline shares
                                                    those draws; a one-hot table is force<d> bit for bit.
                                                    Controls: forcing every position moves the context; a
                                                    table missing a modality and a learned router refused
  W28 a depth table is what it claims    [B0 Step 5, 2026-11-08] DepthOverride's `table` mode on an
                                                    untrained A10c: a one-hot table is force<d> bit for
                                                    bit; key 0 kept as routed; sampled rows reproduce
                                                    their histogram; the gate stays the router's.
                                                    Controls: a permuted table differs; a table missing
                                                    a modality is refused. W28s (no GPU): the same on
                                                    synthetic logits, plus the gate table and seeds.
                                                    `assign` (depths given in advance per row): all at
                                                    d is force<d> bit for bit, rows in loader order,
                                                    overruns refused
  W29 wave 1 arms differ as intended     [meeting, 2026-11-11] the nine overlays (no Coords, train
                                                    split, the 1 + 3 + 1 block, A10cR seed 43) against
                                                    their parents and cross-pairs; 3 x 3 tied, 17.70 M;
                                                    990-token Coords-free sequences; train arms read
                                                    TERRAMESH_TRAIN_TOK_ROOT (skipped without one).
                                                    Also A0.2's two 10x extensions (2026-11-11): the
                                                    schedule keys only; LR flat 2970-29700; resumed
                                                    from the 3,300-step state, step 2971 at the peak.
                                                    And B3's three follow-ups in the 1 + 3 + 1 train
                                                    cell: the learned router on seeds 42 and 43, the
                                                    random router on seed 43; the same 3 x 3 block.
                                                    And the four Coords-free follow-ups (§4 item 59,
                                                    2026-11-12): learned and random, seeds 42 and 43,
                                                    each its Coords parent with the six image
                                                    modalities; 990 tokens held out, and in training
                                                    with a train root.
                                                    And B3's optional runs (2026-11-15): the width
                                                    check (1 + 9 + 1 at width 384, 17.31 M, within 2.5%
                                                    of the 1 + 3 + 1 block) and the 5-layer vanilla
                                                    (17.70 M exactly), Coords-free, each scored through
                                                    a Coords twin whose held-out sequences are
                                                    A10cR-b3's token for token.
                                                    Controls: A10c's sequences, split val, a stray key in
                                                    each overlay, Nr 5 at 11 layers, the 3,300-step
                                                    schedule resumed at 2970 (decays), the width check
                                                    at width 576, the seed-43 twin's sequences
  W30 --drop-modalities removes chunks   [wave 1, 2026-11-11] eo/scripts/gate_drop_modalities.py: no drop
                                                    serves the held-out set bit for bit; Coords dropped, every
                                                    sequence is the original minus exactly its chunk, in order;
                                                    TargetLast likewise. Controls: body only removed, undropped,
                                                    DEM dropped instead, malformed chunks refused
  W31 per-update depth shares            [wave 1, 2026-11-11] the MoR layer counts its own top-1
                                                    decision per class of B0's label frame: logits, balancing
                                                    and z-loss bit-identical with and without it; counts =
                                                    a recount from token_expert_indices; none in eval mode;
                                                    through pretrain.py, one row per update of exactly the
                                                    training positions. Controls: a moved router weight, the
                                                    input frame, an eval batch added, a missing update
  W34 the compute target                 [B1, 2026-11-15] Paper B intervention 1 (eo/train/compute_target.py):
                                                    the four smoke overlays change only the balancing mode and
                                                    its block; the controller moves in proportion to the gap
                                                    (a sign update is the control that fails); the priced soft
                                                    depth = a recount on body positions of the label frame
                                                    (padding and delimiters in is the control); forward unchanged;
                                                    the price saved with each checkpoint and restored on a resume,
                                                    which is refused without it. Part 2 through pretrain.py.
                                                    [2026-11-16, B1 Step 6] the measure (soft or hard top-1 body
                                                    mean) and the deadband: inside it nothing moves (an ignored band
                                                    is the control); the hard mean = a recount of the update's
                                                    counts; Part 3 runs the hard overlay through pretrain.py (the
                                                    soft mean fed in its place is the control)
  W35 the warm start                    [B1, 2026-11-15] Paper B intervention 4 (eo/train/warm_start.py): a
                                                    random-router checkpoint continued exactly under a learned
                                                    router: source tensors and Adam state carried by name (groups
                                                    = MoRTrainer's), a fresh router with no state, logits = the
                                                    source's at forced depth with the gate unweighted; resumes
                                                    through pretrain.py. Controls: weighted gate, strict load,
                                                    raw optimizer, four refusals, the raw copy

Runs in the repo .venv, NOT the `mor` env.

    HF_HOME=/data/enric/hf ./.venv/bin/python eo/scripts/verify_phase3.py
    ./.venv/bin/python eo/scripts/verify_phase3.py --skip-forward   # no GPU
    ./.venv/bin/python eo/scripts/verify_phase3.py --skip-phase2    # skip W0

⚠ W3 and W5 build six models in one process. Releasing a model needs
accelerate's Accelerator.free_memory(), not just `del` -- see _release().
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# ⚠ This gate builds six models across W3 and W5 in one process. pretrain.py
# sets this at module scope but the gate never imports it, so without it the
# later checks OOM on fragmentation left by the earlier ones -- a gate that
# fails on its own memory bookkeeping is worse than no gate.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

EO_CONFIG = REPO / "conf/pretrain_vision/eo_terramesh/terramesh_mor_token.yaml"
ROOT = os.environ.get("TERRAMESH_TOK_ROOT", "/data/enric/data/TerraMesh/val")

# The contract is pure constants and imports in EITHER env, which is what lets
# W7 check that decode_eo.py (which runs in `mor`) decoded at this crop.
from eo.terramesh_tok.contract import CROP as TOK_CROP  # noqa: E402
LN_V = float(np.log(87556))


def _release(model=None, trainer=None):
    """Give a model's GPU memory back before the next check builds another.

    ⚠ `del` + `empty_cache()` is NOT enough, and neither is adding a
    `gc.collect()`. Measured: with both, W5 still died with 11.13 GiB still
    *allocated* (not merely reserved) on models W3 had finished with. accelerate's
    `Accelerator` keeps its own references to every model and optimizer it has
    prepared, so nothing the caller drops actually frees them. `free_memory()`
    is the documented way to clear those lists; without it this gate fails on
    its own bookkeeping rather than on anything it is testing.
    """
    import gc
    import torch
    if trainer is not None:
        acc = getattr(trainer, "accelerator", None)
        if acc is not None and hasattr(acc, "free_memory"):
            acc.free_memory()
        for attr in ("model_wrapped", "model", "optimizer", "lr_scheduler"):
            if hasattr(trainer, attr):
                setattr(trainer, attr, None)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _split_table():
    """The row table plus the group labels and the committed eval rows."""
    from eo.data.eval_split import (SPLIT_RADIUS_KM, load_eval_rows,
                                    load_row_table, spatial_groups)
    table = load_row_table(ROOT)
    groups = spatial_groups(table.center_lat.values, table.center_lon.values, SPLIT_RADIUS_KM)
    eval_rows = load_eval_rows(root_dir=ROOT)
    return table, groups, eval_rows


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _min_cross_km(lat_a, lon_a, lat_b, lon_b, bucket_deg=0.05):
    """Smallest distance between any point in A and any point in B.

    Bucketed on a lat/lon grid and probed over the 3x3 neighbourhood: this only
    has to be exact in the near field, which is where leakage lives, and an
    89,088 x 4,416 brute force is not worth the minutes.
    """
    from collections import defaultdict
    buckets = defaultdict(list)
    for la, lo in zip(lat_b, lon_b):
        buckets[(int(np.floor(la / bucket_deg)), int(np.floor(lo / bucket_deg)))].append((la, lo))
    best = np.inf
    for la, lo in zip(lat_a, lon_a):
        bi, bj = int(np.floor(la / bucket_deg)), int(np.floor(lo / bucket_deg))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for (la2, lo2) in buckets.get((bi + di, bj + dj), ()):
                    d = _km(la, lo, la2, lo2)
                    if d < best:
                        best = d
    return best


def w1_group_disjoint() -> bool:
    """Train and eval share no GROUP, and the group is the right one.

    The plan's acceptance criterion is disjointness at the group level. That is
    necessary but not sufficient on its own: it is satisfied by ANY grouping,
    including one that leaks. So this also measures the physical separation the
    group is supposed to buy, and shows the two rejected keys failing it.
    """
    from eo.data.eval_split import TILE_WIDTH_M
    table, groups, eval_rows = _split_table()

    is_eval = np.zeros(len(table), dtype=bool)
    is_eval[eval_rows] = True
    eval_groups = set(np.unique(groups[is_eval]).tolist())
    train_groups = set(np.unique(groups[~is_eval]).tolist())
    disjoint = len(eval_groups & train_groups) == 0
    print(f"    groups in both train and eval                 = {len(eval_groups & train_groups)}")
    print(f"    train n eval empty at the group level         = {disjoint}")

    # The physical claim: no held-out tile's footprint overlaps a training
    # tile's. Tiles are TILE_WIDTH_M square, so centroids at least that far
    # apart cannot share a pixel.
    tile_km = TILE_WIDTH_M / 1000.0
    d = _min_cross_km(table.center_lat.values[is_eval], table.center_lon.values[is_eval],
                      table.center_lat.values[~is_eval], table.center_lon.values[~is_eval])
    no_overlap = d >= tile_km
    print(f"    closest eval-to-train tile                    = {d:.2f} km (>= {tile_km:.2f} required)")
    print(f"    no held-out tile overlaps a training tile     = {no_overlap}")

    rng = np.random.default_rng(0)

    # CONTROL 1: a ROW-level split of the same size must violate the group
    # criterion. This is the split the plan rejected in Step 1.1.
    row_eval = rng.choice(len(table), size=len(eval_rows), replace=False)
    m = np.zeros(len(table), dtype=bool); m[row_eval] = True
    c1_shared = len(set(np.unique(groups[m]).tolist()) & set(np.unique(groups[~m]).tolist()))
    c1 = c1_shared > 0
    print(f"    control: a row-level split shares {c1_shared:>5} groups = {c1}")

    # CONTROL 2: the PLAN'S OWN per-corpus textual key must be shown to leak.
    # This is why eval_split.py deviates from PHASE3_PLAN Step 1.2. Holding out
    # ssl4eos12 locations leaves the same ground in training inside majortom
    # tiles, so the closest cross-boundary tile pair is far under one tile width.
    sid = table.sample_id.astype(str)
    textual = np.where(table.corpus.values == "majortom",
                       sid.str.split("_").str[:2].str.join("_"),
                       sid.str.split("_").str[0]).astype(str)
    ssl_groups = np.unique(textual[table.corpus.values == "ssl4eos12"])
    held = set(rng.choice(ssl_groups, size=max(1, len(ssl_groups) // 20), replace=False).tolist())
    tm = np.array([g in held for g in textual])
    d_textual = _min_cross_km(table.center_lat.values[tm], table.center_lon.values[tm],
                              table.center_lat.values[~tm], table.center_lon.values[~tm])
    c2 = d_textual < tile_km
    print(f"    control: the plan's textual key leaves {d_textual:.2f} km  = {c2}")
    print(f"             (< {tile_km:.2f} km means overlapping imagery in train)")

    return disjoint and no_overlap and c1 and c2


def w2_eval_covers_modalities() -> bool:
    """Every active modality appears in the eval set, S1GRD included.

    S1GRD exists ONLY on ssl4eos12 rows and S1RTC ONLY on majortom rows -- they
    are exact complements. A holdout drawn without regard to that can contain
    zero S1GRD scenes and produce no S1GRD eval loss at all, which looks like a
    modality that is simply never logged rather than like an error.
    """
    from eo.data.eval_split import load_eval_rows
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset

    eval_rows = load_eval_rows(root_dir=ROOT)
    ds = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048, modality_order="random",
                               rows=eval_rows)
    counts = {m: int(ds._present[m][eval_rows].sum()) for m in ds.active_modalities}
    all_present = all(v > 0 for v in counts.values())
    for m, v in counts.items():
        print(f"    eval rows carrying {m:<7} = {v:>5}")
    print(f"    every active modality present in eval         = {all_present}")

    # CONTROL: drop the ssl4eos12 rows and S1GRD must vanish, proving the check
    # is actually reading the eval set and not a constant.
    from eo.data.eval_split import load_row_table
    table = load_row_table(ROOT)
    mt_only = np.array([r for r in eval_rows if table.corpus.values[r] == "majortom"])
    c1 = int(ds._present["S1GRD"][mt_only].sum()) == 0
    print(f"    control: dropping ssl4eos12 zeroes S1GRD      = {c1}")

    return all_present and c1


def w3_eval_loop(n_eval_rows: int = 24) -> bool:
    """MoRTrainer.evaluate() runs, and an untrained model scores ln(V).

    ⚠ This is the check that would have failed at the first eval step of a
    multi-day run. compute_loss returns a 10-tuple and used to ignore its own
    return_outputs, while HF's prediction_step does
    `loss, outputs = self.compute_loss(..., return_outputs=True)`.

    Both arms are exercised: MoRTrainer (mor.enable=true) and the stock Trainer
    the non-MoR arm falls back to.
    """
    import torch
    from omegaconf import OmegaConf, open_dict
    from transformers import Trainer, TrainingArguments

    from eo.data.eval_split import load_eval_rows
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    from model.util import load_model_from_config
    from model.sharing_strategy import SHARING_STRATEGY
    from util.config import preprocess_config
    from util.trainer_pt import MoRTrainer

    # ⚠ Stratify the subsample by corpus. The eval rows are sorted, and every
    # majortom row precedes every ssl4eos12 one, so a plain head() is 100%
    # majortom -- which carries S1RTC and never S1GRD, and the per-modality
    # assertion below would fail on the sampling rather than on the code. W2 is
    # what checks the real eval set's coverage; this only needs a few batches
    # that between them touch all seven modalities.
    from eo.data.eval_split import load_row_table
    table = load_row_table(ROOT)
    all_eval = load_eval_rows(root_dir=ROOT)
    corpus = table.corpus.values
    half = max(2, n_eval_rows // 2)
    mt = [r for r in all_eval if corpus[r] == "majortom"][:half]
    ss = [r for r in all_eval if corpus[r] == "ssl4eos12"][:half]
    rows = np.array(sorted(mt + ss), dtype=np.int64)
    ds = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048, modality_order="random", rows=rows)

    def run(mor_enabled: bool):
        cfg = OmegaConf.load(EO_CONFIG)
        with open_dict(cfg):
            cfg.wandb = False
            cfg.tensorboard = False
            cfg.recursive.enable = mor_enabled
            cfg.mor.enable = mor_enabled
            cfg.num_train_steps = 1
            cfg.stop_steps = 1
        cfg = preprocess_config(cfg)
        model = load_model_from_config(cfg)
        if cfg.recursive.get("enable"):
            model, _ = SHARING_STRATEGY[cfg.model](cfg, model)
        if cfg.mor.get("enable"):
            model.transform_layer_to_mor_token(cfg)
        args = TrainingArguments(
            output_dir=os.path.join("/tmp", "verify_phase3_w3"),
            per_device_eval_batch_size=2, prediction_loss_only=True,
            remove_unused_columns=False, report_to=[], bf16=False, fp16=False,
        )
        if mor_enabled:
            tr = MoRTrainer(model=model, args=args, eval_dataset=ds, cfg=cfg)
        else:
            tr = Trainer(model=model, args=args, eval_dataset=ds)
        m = tr.evaluate()
        _release(model, tr)
        return m

    ok = True
    for name, flag in (("MoR arm     ", True), ("vanilla arm ", False)):
        try:
            metrics = run(flag)
        except Exception as e:                        # noqa: BLE001 -- report, don't mask
            print(f"    {name} evaluate() RAISED {type(e).__name__}: {e}")
            ok = False
            continue
        loss = float(metrics["eval_loss"])
        near = abs(loss - LN_V) < 0.15
        print(f"    {name} eval_loss = {loss:.4f}  (ln V = {LN_V:.4f})  = {near}")
        ok &= near
        if flag:
            per_mod = {k: v for k, v in metrics.items() if k.startswith("eval_loss_")}
            has_all = len(per_mod) == 7 and "eval_loss_S1GRD" in per_mod
            print(f"    {name} per-modality eval keys: {len(per_mod)}/7, S1GRD present = {has_all}")
            ok &= has_all

    # CONTROL: an untrained model at the WRONG vocabulary size must not land on
    # ln(87,556). This is what makes the number above evidence rather than a
    # coincidence of scale.
    from lm_dataset.modality_registry import assert_vocab_size
    bad = OmegaConf.merge(OmegaConf.load(EO_CONFIG), {"model_config": {"vocab_size": 242271}})
    try:
        assert_vocab_size(bad); c1 = False
    except ValueError:
        c1 = True
    print(f"    control: a CLEVR vocab_size is rejected       = {c1}")

    return ok and c1


def _short_train(precision: str, mixed: bool, steps: int, tbs: int,
                 break_scaler: bool = False, n_rows: int = 512):
    """Train a few steps in-process and return the per-step loss curve.

    Small and self-contained so the gate can run three variants in ~2 min. The
    *measurement* that justified adopting fp16 was done at the shipped settings
    through train_eo.sh and lives in the worklog; this proves the mechanism and,
    more importantly, that the comparison can fail.
    """
    import torch
    from omegaconf import OmegaConf, open_dict
    from transformers import TrainingArguments

    from eo.data.eval_split import load_eval_rows, train_rows_from_eval
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    from model.util import load_model_from_config
    from model.sharing_strategy import SHARING_STRATEGY
    from util.config import preprocess_config
    from util.seeding import set_global_seed
    from util.trainer_pt import MoRTrainer

    cfg = OmegaConf.load(EO_CONFIG)
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
        cfg.precision = precision
        cfg.mixed_precision = mixed
        cfg.total_batch_size = tbs
        # ⚠ Pin the micro-batch rather than inheriting the shipped value. This
        # check runs several models in one process, and inheriting meant that
        # raising per_device_train_batch_size to 4 for throughput made W5 OOM
        # on its own -- a gate whose result depends on an unrelated tuning knob
        # is not measuring what it claims to.
        cfg.per_device_train_batch_size = 2
        cfg.num_train_steps = steps
        cfg.stop_steps = steps
        cfg.num_warmup_steps = 2
        cfg.seed = 42
    cfg = preprocess_config(cfg)

    set_global_seed(42, deterministic_cuda=False)

    eval_rows = load_eval_rows(root_dir=ROOT)
    rows = train_rows_from_eval(eval_rows, 89088)[:n_rows]
    ds = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048,
                               modality_order="random", rows=rows)

    model = load_model_from_config(cfg)
    model, _ = SHARING_STRATEGY[cfg.model](cfg, model)
    model.transform_layer_to_mor_token(cfg)

    args = TrainingArguments(
        output_dir="/tmp/verify_phase3_w5",
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_steps=steps, warmup_steps=2, logging_steps=1,
        save_strategy="no", report_to=[], remove_unused_columns=False,
        fp16=(precision == "fp16"), bf16=(precision == "bf16"),
        learning_rate=cfg.learning_rate, max_grad_norm=cfg.max_grad_norm,
        dataloader_num_workers=0, seed=42, data_seed=42,
    )
    trainer = MoRTrainer(model=model, args=args, train_dataset=ds, cfg=cfg)

    if break_scaler:
        # ⚠ THE CONTROL. Disable loss scaling while keeping fp16 autocast. This
        # is precisely what the GradScaler exists to prevent: unscaled fp16
        # gradients underflow to zero, so the updates differ and the curve must
        # visibly leave the fp32 one. If it does not, the equivalence check
        # above has no power and "fp16 matches fp32" means nothing.
        trainer.accelerator.scaler._enabled = False

    trainer.train()
    curve = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    _release(model, trainer)
    return np.array(curve)


def w5_fp16_equivalence(steps: int = 15, tbs: int = 8) -> bool:
    """fp16-via-autocast computes the same thing as fp32, and the check can fail.

    ⚠ Two latent bugs had to be fixed before fp16 ran at all, and both were
    invisible to fp32 and bf16 (Phase 3 Step 2):
      1. `precision` set the PARAMETER dtype as well as TrainingArguments'
         autocast flag, so fp16 weights met a GradScaler that requires fp32
         masters -> "Attempting to unscale FP16 gradients" at the first
         optimizer step.
      2. `MoRTrainer._inner_training_loop` clips gradients in two groups and
         called `accelerator.clip_grad_norm_` twice, which unscales twice ->
         "unscale_() has already been called". No scaler, no symptom.
    """
    # ⚠ Compare MEAN |Δ|, not max, and the reason is architectural rather than
    # statistical. Token-choice routing makes a DISCRETE top-k decision per
    # token, so a numeric difference far below any tolerance can flip a token's
    # depth at a near-tie and move that one step's loss by ~0.08. Measured, the
    # same spikes occur between two identical fp32 runs (max |Δ| 0.0826 at
    # tbs=8), so they are not an fp16 artifact -- per-step max simply is not a
    # stable quantity for this model.
    #
    # ⚠ And the floor itself is order-dependent: two back-to-back fp32 runs came
    # out identical (0.0000) while the same pair with an fp16 run between them
    # differed by 0.0826, presumably via allocator state changing cuBLAS kernel
    # selection. So a floor measured in-run cannot be the tolerance either. An
    # earlier version of this check tried both and reported a problem with fp16
    # that did not exist.
    #
    # What IS stable across invocations is the mean, and the ratio between the
    # candidate and the deliberately-broken control:
    #     fp32 vs fp16    mean 0.0078, 0.0079   (two invocations)
    #     fp32 vs broken  mean 0.2205, 0.2205
    # The control is ~28x worse. That is the discriminator.
    ABS_TOL = 0.05        # 0.5% of a loss of ~10; fp16 measures 0.008
    MIN_RATIO = 5.0       # the control must be decisively worse, measured ~28x

    fp32 = _short_train("fp32", False, steps, tbs)
    fp16 = _short_train("fp16", True, steps, tbs)
    n = min(len(fp32), len(fp16))
    d = float(np.abs(fp32[:n] - fp16[:n]).mean())
    ok = d < ABS_TOL
    print(f"    fp32 vs fp16              mean |Δ| {d:.4f}  (tol {ABS_TOL}) = {ok}")

    broken = _short_train("fp16", True, steps, tbs, break_scaler=True)
    nb = min(len(fp32), len(broken))
    db = float(np.abs(fp32[:nb] - broken[:nb]).mean())
    ratio = db / d if d > 0 else float("inf")
    fired = db > ABS_TOL and ratio > MIN_RATIO
    print(f"    control: scaler disabled  mean |Δ| {db:.4f}  ({ratio:.1f}x worse) = {fired}")
    if not fired:
        print("      ⚠ the control did NOT diverge -- the equivalence check has no power")

    return bool(ok and fired)


#: Routing metrics are legitimately absent from the non-MoR arm. NOTHING else
#: may differ between the two arms' logged keys.
ROUTING_ONLY_KEYS = {"balancing_loss", "balancing_entropy", "router_z_loss",
                     "bal_tr_ratio", "sam_tr_loss", "sam_tr_acc", "sam_tr_topk_acc"}

EO_MODALITIES = ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "Coords"]

#: Bookkeeping HF emits that says nothing about either arm.
_IGNORED_LOG_KEYS = {
    "epoch", "step", "total_flos", "train_runtime", "train_samples_per_second",
    "train_steps_per_second", "train_loss", "grad_norm", "learning_rate",
    "eval_runtime", "eval_samples_per_second", "eval_steps_per_second",
}


def _logged_keys(arm_mor: bool, steps: int = 2, tbs: int = 8,
                 n_train: int = 64, n_eval: int = 16,
                 remove_unused_columns: bool = False):
    """Train a couple of steps, evaluate once, and return the logged key sets."""
    import torch
    from omegaconf import OmegaConf, open_dict
    from transformers import TrainingArguments

    from eo.data.eval_split import load_eval_rows, load_row_table, train_rows_from_eval
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    from model.util import load_model_from_config
    from model.sharing_strategy import SHARING_STRATEGY
    from util.config import preprocess_config
    from util.seeding import set_global_seed
    from util.trainer_pt import EOTrainer, MoRTrainer

    cfg = OmegaConf.load(EO_CONFIG)
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
        cfg.recursive.enable = arm_mor
        cfg.mor.enable = arm_mor
        cfg.total_batch_size = tbs
        cfg.per_device_train_batch_size = 2
        cfg.num_train_steps = steps
        cfg.stop_steps = steps
        cfg.num_warmup_steps = 1
        cfg.seed = 42
    cfg = preprocess_config(cfg)
    set_global_seed(42, deterministic_cuda=False)

    all_eval = load_eval_rows(root_dir=ROOT)
    corpus = load_row_table(ROOT).corpus.values
    # ⚠ stratified: eval rows are sorted majortom-first, and majortom carries
    # S1RTC but never S1GRD, so an unstratified head would make S1GRD look
    # absent from BOTH arms and the check would pass vacuously.
    half = max(2, n_eval // 2)
    ev = np.array(sorted([r for r in all_eval if corpus[r] == "majortom"][:half]
                         + [r for r in all_eval if corpus[r] == "ssl4eos12"][:half]))
    # ⚠ ...and the TRAIN subsample needs stratifying for the same reason. The
    # first version of this check took `train_rows[:64]`, which is 100%
    # majortom, so no batch contained an S1GRD scene and `loss_S1GRD` was
    # absent from BOTH arms -- 6/7, reported as a failure of the code rather
    # than of the sampling. The trap is the same one 6.7/7.7/8.7 warn about;
    # it bites the training side too.
    all_train = train_rows_from_eval(all_eval, 89088)
    h = max(2, n_train // 2)
    tr = np.array(sorted([r for r in all_train if corpus[r] == "majortom"][:h]
                         + [r for r in all_train if corpus[r] == "ssl4eos12"][:h]))

    ds_tr = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048, modality_order="random", rows=tr)
    ds_ev = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048, modality_order="random", rows=ev)

    model = load_model_from_config(cfg)
    if cfg.recursive.enable:
        model, _ = SHARING_STRATEGY[cfg.model](cfg, model)
        model.transform_layer_to_mor_token(cfg)

    args = TrainingArguments(
        output_dir="/tmp/verify_phase3_w4",
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        per_device_eval_batch_size=2, prediction_loss_only=True,
        max_steps=steps, warmup_steps=1, logging_steps=1,
        save_strategy="no", eval_strategy="no", report_to=[],
        remove_unused_columns=remove_unused_columns,
        fp16=(cfg.precision == "fp16"), learning_rate=cfg.learning_rate,
        max_grad_norm=cfg.max_grad_norm, dataloader_num_workers=0,
        seed=42, data_seed=42,
    )
    cls = MoRTrainer if arm_mor else EOTrainer
    trainer = cls(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_ev, cfg=cfg)
    trainer.train()
    trainer.evaluate()

    train_keys, eval_keys = set(), set()
    for entry in trainer.state.log_history:
        for k in entry:
            if k in _IGNORED_LOG_KEYS:
                continue
            (eval_keys if k.startswith("eval_") else train_keys).add(k)
    _release(model, trainer)
    return train_keys, eval_keys


def w4_symmetric_logging() -> bool:
    """Both arms log per-modality loss, on the TRAIN and EVAL axes (D3.6).

    ⚠ The asymmetry this guards was structural and silent. `pretrain.py` builds
    MoRTrainer only when `mor.enable` is true, and per-modality loss lived
    inside it -- so the recursion-OFF arm logged none of the quantity the
    comparison is about. Step 1 then added evaluation to MoRTrainer alone,
    reproducing the identical hole on the eval axis, which is the axis the
    Plan 1 / Plan 2 call is read off. Neither failed loudly; both look like a
    normal W&B page with fewer lines.
    """
    tr_a, ev_a = _logged_keys(arm_mor=True)
    tr_b, ev_b = _logged_keys(arm_mor=False)

    want_tr = {f"loss_{m}" for m in EO_MODALITIES}
    want_ev = {f"eval_loss_{m}" for m in EO_MODALITIES}

    ok = True
    for name, tr, ev in (("arm A (MoR)   ", tr_a, ev_a), ("arm B (vanilla)", tr_b, ev_b)):
        t_ok, e_ok = want_tr <= tr, want_ev <= ev
        ok &= t_ok and e_ok
        print(f"    {name} train per-modality {len(want_tr & tr)}/7 = {t_ok}   "
              f"eval per-modality {len(want_ev & ev)}/7 = {e_ok}")

    diff = (tr_a ^ tr_b) | (ev_a ^ ev_b)
    diff_ok = bool(diff) and diff <= ROUTING_ONLY_KEYS
    print(f"    key-set difference between arms: {sorted(diff)}")
    print(f"    ...and it is exactly routing keys = {diff_ok}")

    # CONTROL: remove_unused_columns=True makes HF's RemoveColumnsCollator strip
    # `modality_ids`, and every per-modality key must then VANISH -- silently,
    # which is precisely why this is load-bearing rather than cosmetic.
    tr_c, ev_c = _logged_keys(arm_mor=False, remove_unused_columns=True)
    c1 = not (want_tr & tr_c) and not (want_ev & ev_c)
    print(f"    control: remove_unused_columns=True drops all per-modality keys = {c1}")

    return bool(ok and diff_ok and c1)


#: The ONLY keys the two arms may differ in. Everything else must be identical
#: or the comparison is confounded before it starts.
ARM_DIFF_KEYS = {"recursive.enable", "mor.enable"}

#: Keys whose equality across arms is load-bearing, checked by name as well as
#: by the blanket diff so a failure says WHICH invariant broke.
ARM_MUST_MATCH = [
    "multimodal.eval_split", "seed", "num_train_steps", "stop_steps",
    "total_batch_size", "per_device_train_batch_size", "num_warmup_steps",
    "lr_scheduler_kwargs.num_decay_steps", "eval_steps", "save_steps",
    "precision", "mixed_precision", "max_length", "model_config.vocab_size",
    "learning_rate", "max_grad_norm", "dataloader_num_workers",
    "multimodal.modality_order", "multimodal.active_modalities",
    "multimodal.token_set",
]

ARM_A = "eo_terramesh/arm_a_mor"
ARM_B = "eo_terramesh/arm_b_vanilla"

#: The 10-epoch arms (Step 11, Meeting 4): thin overlays on the two above.
ARM_A10 = "eo_terramesh/arm_a10_mor"
ARM_B10 = "eo_terramesh/arm_b10_vanilla"

#: The ONLY keys a 10-epoch arm may differ from its 50-epoch parent in. A10
#: against arm A at the same step is read as "what the schedule alone does"
#: (plan Step 11.4), which holds only if nothing but budget and cadence moved.
BUDGET_DIFF_KEYS = {
    "num_train_steps", "stop_steps", "num_warmup_steps",
    "lr_scheduler_kwargs.num_decay_steps", "save_steps", "eval_steps",
}

#: The 10-epoch arms on the cleaned tokens (next steps 2026-10-11, Step 2).
ARM_A10C = "eo_terramesh/arm_a10c_mor"
ARM_B10C = "eo_terramesh/arm_b10c_vanilla"

#: The ONLY key a cleaned arm may differ from its 10-epoch parent in.
TOKEN_SET_DIFF_KEYS = {"multimodal.token_set"}

#: The controls on the cleaned tokens (next steps Step 4): each is one key off its parent.
ARM_A10CR = "eo_terramesh/arm_a10cr_random"
ARM_B10C11 = "eo_terramesh/arm_b10c11_vanilla"
ARM_A10CS2 = "eo_terramesh/arm_a10cs2_mor"
CONTROL_DIFFS = {ARM_A10CR: (ARM_A10C, {"mor.rand_router"}),
                 ARM_B10C11: (ARM_B10C, {"model_config.num_hidden_layers"}),
                 ARM_A10CS2: (ARM_A10C, {"seed"})}
#: B10c-11L must match A10c's non-embedding parameters this closely (measured -1.7%).
PARAM_MATCH_TOL = 0.03

#: The depth sweep (2026-10-27): A10cR with five recursions, base_depth kept at 9.
ARM_A10CR5 = "eo_terramesh/arm_a10cr5_random"
A10CR5_DIFF_KEYS = {"recursive.num_recursion", "model_config.num_hidden_layers"}

#: The CLEVR init (2026-10-27): B10c from the CLEVR vanilla body (V) and its shuffled control
#: (S), each in two stages. Stage 2 is the arm; stage 1 is its embedding warm-up.
ARM_B10CV, ARM_B10CS = "eo_terramesh/arm_b10cv_vanilla", "eo_terramesh/arm_b10cs_vanilla"
ARM_B10CV1, ARM_B10CS1 = "eo_terramesh/arm_b10cv_stage1", "eo_terramesh/arm_b10cs_stage1"
PRETRAIN_INIT_KEYS = {"pretrain_init.conversion", "pretrain_init.variant",
                      "pretrain_init.freeze_body", "pretrain_init.from_stage1"}
BODY_INIT_KEYS = {"pretrain_init.conversion", "pretrain_init.variant"}
STAGE1_DIFF_KEYS = {"pretrain_init.freeze_body", "pretrain_init.from_stage1"} | BUDGET_DIFF_KEYS
STAGE1_K = 330                     # Enric, 2026-10-27
#: The LLM init (2026-10-28): the same two stages from SmolLM-135M's body (L) and its shuffled
#: control (LS). Each L config is its CLEVR counterpart with another conversion and variant.
ARM_B10CL, ARM_B10CLS = "eo_terramesh/arm_b10cl_vanilla", "eo_terramesh/arm_b10cls_vanilla"
ARM_B10CL1, ARM_B10CLS1 = "eo_terramesh/arm_b10cl_stage1", "eo_terramesh/arm_b10cls_stage1"
#: The LLM-init LoRA arm (2026-10-29): B10cL's stage 2 with rank-16 adapters on the FROZEN body,
#: from B10cL's own stage 1. It differs from B10cL in the lora block and bf16 alone.
ARM_B10CLORA = "eo_terramesh/arm_b10cl_lora"
LORA_DIFF_KEYS = {"pretrain_init.lora.r", "pretrain_init.lora.alpha", "precision"}
LORA_R, LORA_ALPHA, LORA_TARGETS = 16, 32.0, 7
#: B10cL's stage 1 (RCP run vanilla10cl_s1_20261028_123122, its final checkpoint copied here).
B10CL_STAGE1 = Path("/data/enric/runs/pretrain/phase3/vanilla10cl_s1_20261028_123122/checkpoint-330")
INIT_FAMILIES = {
    "clevr": dict(v=ARM_B10CV, s=ARM_B10CS, v1=ARM_B10CV1, s1=ARM_B10CS1, variant="clevr",
                  swapped="shuffled", foreign=None, same_table_as=None,
                  pairs=((ARM_B10C, ARM_B10CV, PRETRAIN_INIT_KEYS), (ARM_B10CV, ARM_B10CS, BODY_INIT_KEYS),
                         (ARM_B10CV, ARM_B10CV1, STAGE1_DIFF_KEYS), (ARM_B10CS, ARM_B10CS1, STAGE1_DIFF_KEYS),
                         (ARM_B10CV1, ARM_B10CS1, BODY_INIT_KEYS))),
    "smollm": dict(v=ARM_B10CL, s=ARM_B10CLS, v1=ARM_B10CL1, s1=ARM_B10CLS1, variant="smollm",
                   swapped="smollm_shuffled", foreign="clevr", same_table_as=ARM_B10CV1,
                   pairs=((ARM_B10C, ARM_B10CL, PRETRAIN_INIT_KEYS), (ARM_B10CL, ARM_B10CLS, BODY_INIT_KEYS),
                          (ARM_B10CL, ARM_B10CL1, STAGE1_DIFF_KEYS), (ARM_B10CLS, ARM_B10CLS1, STAGE1_DIFF_KEYS),
                          (ARM_B10CL1, ARM_B10CLS1, BODY_INIT_KEYS), (ARM_B10CV, ARM_B10CL, BODY_INIT_KEYS),
                          (ARM_B10CV1, ARM_B10CL1, BODY_INIT_KEYS), (ARM_B10CS, ARM_B10CLS, BODY_INIT_KEYS))),
}
EMBED_ROWS, HIDDEN = 87556, 576

#: The init comparison (Enric, 2026-11-14): B10c-tr-x10 without Coords anywhere (data, table, codebook: the nc
#: vocabulary, eo/data/eo_vocab_nc.py), from scratch, and from SmolLM-135M's body in B10cL's two stages.
ARM_B10CTRXNC = "eo_terramesh/arm_b10ctrxnc_vanilla"
ARM_B10CLTRXNC1, ARM_B10CLTRXNC = "eo_terramesh/arm_b10cltrxnc_stage1", "eo_terramesh/arm_b10cltrxnc_vanilla"
NC_ROWS = 81188
FIXED_KEYS = {"fixed_eval_steps", "fixed_save_steps"}
B10CTRXNC_KEYS = {"multimodal.active_modalities", "multimodal.vocab", "model_config.vocab_size", "max_length",
                  "precision", "per_device_train_batch_size", "num_train_steps", "stop_steps",
                  "lr_scheduler_kwargs.num_decay_steps"} | FIXED_KEYS
NC_INIT_DIFFS = (
    ("eo_terramesh/arm_b10ctr_vanilla", ARM_B10CTRXNC, B10CTRXNC_KEYS),     # B10c-tr (ARM_B10CTR, defined below)
    (ARM_B10CTRXNC, ARM_B10CLTRXNC, PRETRAIN_INIT_KEYS),
    (ARM_B10CTRXNC, ARM_B10CLTRXNC1, PRETRAIN_INIT_KEYS | BUDGET_DIFF_KEYS | FIXED_KEYS),
    (ARM_B10CLTRXNC, ARM_B10CLTRXNC1, STAGE1_DIFF_KEYS | FIXED_KEYS),
)
INIT_FAMILIES["smollm_nc"] = dict(v=ARM_B10CLTRXNC, v1=ARM_B10CLTRXNC1, variant="smollm", rows=NC_ROWS,
                                  extra=["multimodal.split=val"])     # train tokens live on g49 only
#: B10cL0-tr-NC (Enric, 2026-11-18; A0.3): SmolLM-135M's body from step 0 WITHOUT stage 1, stopped at 3,300 on the
#: 33,000-step schedule. B10cL-tr-x10-NC's stage 2 with from_stage1 null and stop_steps 3,300 (W38).
ARM_B10CL0TRXNC = "eo_terramesh/arm_b10cl0trxnc_vanilla"
B10CL0_STOP = 3300

#: T360 (2026-10-25): B10c's recipe at the SmolLM-360M shape on the TRAIN split, batch 1024.
ARM_T360 = "eo_terramesh/arm_t360_vanilla"
T360_DIFF_KEYS = {
    "model_config.hidden_size", "model_config.intermediate_size", "model_config.num_hidden_layers",
    "model_config.num_attention_heads", "model_config.num_key_value_heads", "multimodal.split",
    "total_batch_size", "per_device_train_batch_size", "per_device_eval_batch_size",
    "num_train_steps", "stop_steps", "num_warmup_steps", "lr_scheduler_kwargs.num_decay_steps",
    "save_steps", "eval_steps",
}
#: Measured 2026-10-20 (bench360): 398,688,960 parameters, 314.64 M of them non-embedding.
T360_NONEMB = 314.64e6
N_TRAIN_ROWS = 8_929_841          # train_metadata.parquet, TerraMesh rev 01f5f9d8

#: W29, wave 1 of the meeting of 2026-11-11: each new arm against every reference it is read
#: against, and the exact keys in which they differ.
ARM_A10CNC, ARM_B10CNC = "eo_terramesh/arm_a10cnc_mor", "eo_terramesh/arm_b10cnc_vanilla"
ARM_B10CTR, ARM_B10C11TR = "eo_terramesh/arm_b10ctr_vanilla", "eo_terramesh/arm_b10c11tr_vanilla"
ARM_A10CRTR, ARM_A10CTR = "eo_terramesh/arm_a10crtr_random", "eo_terramesh/arm_a10ctr_mor"
ARM_A10CRB3, ARM_A10CRB3TR = "eo_terramesh/arm_a10crb3_random", "eo_terramesh/arm_a10crb3tr_random"
ARM_A10CRS2 = "eo_terramesh/arm_a10crs2_random"
#: A0.2's 10x extensions (2026-11-11, after both train-split vanillas failed the screen): resumed
#: from their checkpoint-2970 to 33,000 steps, the decay over the last tenth, eval and save every 330
#: (save_steps is the recipe's 330, so only eval_steps of the cadence differs; 825/1,650 at launch).
ARM_B10CTRX, ARM_B10C11TRX = "eo_terramesh/arm_b10ctr_x10_vanilla", "eo_terramesh/arm_b10c11tr_x10_vanilla"
X10_KEYS = {"num_train_steps", "stop_steps", "lr_scheduler_kwargs.num_decay_steps", "eval_steps"}
#: B3's follow-ups in the first measurable cell, the 1 + 3 + 1 block on train (2026-11-11): the learned
#: router on two seeds and the random router's second seed.
ARM_A10CB3TR, ARM_A10CB3TRS2 = "eo_terramesh/arm_a10cb3tr_mor", "eo_terramesh/arm_a10cb3trs2_mor"
ARM_A10CRB3TRS2 = "eo_terramesh/arm_a10crb3trs2_random"
#: The same follow-ups without Coords (worklog §4 item 59, 2026-11-12: "Drop Coords"): the learned router
#: on two seeds and the random router on two, each its Coords parent with the six image modalities only.
ARM_A10CB3TRNC, ARM_A10CB3TRS2NC = "eo_terramesh/arm_a10cb3trnc_mor", "eo_terramesh/arm_a10cb3trs2nc_mor"
ARM_A10CRB3TRNC, ARM_A10CRB3TRS2NC = "eo_terramesh/arm_a10crb3trnc_random", "eo_terramesh/arm_a10crb3trs2nc_random"
WAVE1_NC_TRAIN = (ARM_A10CB3TRNC, ARM_A10CB3TRS2NC, ARM_A10CRB3TRNC, ARM_A10CRB3TRS2NC)
#: B3's optional runs (2026-11-15; Enric: vocabulary v1 with Coords dropped from the data, like the cell's
#: four runs). The width check is A10cR's 1 + 9 + 1 block at width 384 (17.31 M non-embedding, the 1 + 3 + 1
#: block's 17.70 M within 2.5%), and the 5-layer vanilla has exactly the 1 + 3 + 1 block's unique layers.
#: Each trains without Coords and is scored through a Coords twin (the *tr arms here) that is never trained.
ARM_A10CRW384TR, ARM_A10CRW384TRNC = "eo_terramesh/arm_a10crw384tr_random", "eo_terramesh/arm_a10crw384trnc_random"
ARM_B10C5TR, ARM_B10C5TRNC = "eo_terramesh/arm_b10c5tr_vanilla", "eo_terramesh/arm_b10c5trnc_vanilla"
B3_OPT_NC_TRAIN = (ARM_A10CRW384TRNC, ARM_B10C5TRNC)
WIDTH_KEYS = {"model_config.hidden_size", "model_config.intermediate_size",
              "model_config.num_attention_heads", "model_config.num_key_value_heads"}
#: The width check must hold the 1 + 3 + 1 block's non-embedding parameters this closely (built: -2.2%).
WIDTH_MATCH_TOL = 0.025
WAVE1_DIFFS = {
    ARM_A10CNC: [(ARM_A10C, {"multimodal.active_modalities"})],
    ARM_B10CNC: [(ARM_B10C, {"multimodal.active_modalities"}), (ARM_A10CNC, ARM_DIFF_KEYS)],
    ARM_B10CTR: [(ARM_B10C, {"multimodal.split"})],
    ARM_B10C11TR: [(ARM_B10C11, {"multimodal.split"}), (ARM_B10CTR, {"model_config.num_hidden_layers"})],
    ARM_A10CRTR: [(ARM_A10CR, {"multimodal.split"})],
    ARM_A10CTR: [(ARM_A10C, {"multimodal.split"}), (ARM_A10CRTR, {"mor.rand_router"}),
                 (ARM_B10CTR, ARM_DIFF_KEYS)],
    ARM_A10CRB3: [(ARM_A10CR, {"model_config.num_hidden_layers"})],
    ARM_A10CRB3TR: [(ARM_A10CRB3, {"multimodal.split"}), (ARM_A10CRTR, {"model_config.num_hidden_layers"})],
    ARM_A10CRS2: [(ARM_A10CR, {"seed"})],
    ARM_B10CTRX: [(ARM_B10CTR, X10_KEYS)],
    ARM_B10C11TRX: [(ARM_B10C11TR, X10_KEYS), (ARM_B10CTRX, {"model_config.num_hidden_layers"})],
    ARM_A10CB3TR: [(ARM_A10CTR, {"model_config.num_hidden_layers"}), (ARM_A10CRB3TR, {"mor.rand_router"})],
    ARM_A10CB3TRS2: [(ARM_A10CB3TR, {"seed"})],
    ARM_A10CRB3TRS2: [(ARM_A10CRB3TR, {"seed"}), (ARM_A10CB3TRS2, {"mor.rand_router"})],
    ARM_A10CB3TRNC: [(ARM_A10CB3TR, {"multimodal.active_modalities"}),
                     (ARM_A10CNC, {"multimodal.split", "model_config.num_hidden_layers"})],
    ARM_A10CRB3TRNC: [(ARM_A10CRB3TR, {"multimodal.active_modalities"}), (ARM_A10CB3TRNC, {"mor.rand_router"})],
    ARM_A10CB3TRS2NC: [(ARM_A10CB3TRNC, {"seed"}), (ARM_A10CB3TRS2, {"multimodal.active_modalities"})],
    ARM_A10CRB3TRS2NC: [(ARM_A10CRB3TRNC, {"seed"}), (ARM_A10CRB3TRS2, {"multimodal.active_modalities"}),
                        (ARM_A10CB3TRS2NC, {"mor.rand_router"})],
    ARM_A10CRW384TR: [(ARM_A10CRTR, WIDTH_KEYS)],
    ARM_A10CRW384TRNC: [(ARM_A10CRW384TR, {"multimodal.active_modalities"}),
                        (ARM_A10CRB3TRNC, WIDTH_KEYS | {"model_config.num_hidden_layers"})],
    ARM_B10C5TR: [(ARM_B10C11TR, {"model_config.num_hidden_layers"})],
    ARM_B10C5TRNC: [(ARM_B10C5TR, {"multimodal.active_modalities"}),
                    (ARM_B10C11TR, {"multimodal.active_modalities", "model_config.num_hidden_layers"}),
                    (ARM_A10CRB3TRNC, ARM_DIFF_KEYS | {"mor.rand_router", "model_config.num_hidden_layers"})],
}
WAVE1_NO_COORDS = ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC"]

#: The plan's A10/B10 schedule (Step 11.1), in optimizer steps.
A10_TOTAL, A10_WARMUP_END, A10_DECAY_START = 3300, 165, 2970

#: Arm A's finished 50-epoch run. Its logged learning rates anchor W11's
#: schedule computation to what the trainer actually applied.
ARM_A_RUN = Path("/data/enric/runs/pretrain/phase3/mor_20260923_140238")


def w6_generation_slots(target: str = "LULC", n_scenes: int = 2,
                        max_new_tokens: int = 24) -> bool:
    """Generated ids land in the target slot, and BO/EO are well formed (D3.7).

    ⚠ Runs on an UNTRAINED model on purpose. Off-slot rate has a known
    chance level -- `1 - slot/87,556`, i.e. 95.0% for LULC -- so an untrained
    model gives both a control and the baseline any trained arm must beat. It
    also means this check needs no checkpoint and can run before either arm
    finishes.
    """
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    from eo.data.eval_split import load_eval_rows
    from eo.generate import conditional as C

    ds = TerraMeshTokenDataset(root_dir=ROOT, max_length=1048, modality_order="fixed")
    rows = [int(r) for r in load_eval_rows(root_dir=ROOT)
            if target in ds.present_modalities(int(r))][:n_scenes]
    model, _ = C.build_model("eo_terramesh/arm_a_mor", None, device="cuda")
    built = [C.build_prompt(ds, r, target) for r in rows]
    prompts = [b["prompt"] for b in built]
    truths = [b["truth"] for b in built]

    masked = C.generate(model, prompts, target, max_new_tokens=max_new_tokens,
                        slot_masked=True, seed=42)
    free = C.generate(model, prompts, target, max_new_tokens=max_new_tokens,
                      slot_masked=False, seed=42)
    s_masked = C.score(masked, truths, target)
    s_free = C.score(free, truths, target)

    in_slot = s_masked["off_slot_rate"] == 0.0
    print(f"    slot-masked generation is 100% in-slot        = {in_slot}")
    no_junk = s_masked["emitted_pad"] == 0 and s_masked["emitted_foreign_bo_eo"] == 0
    print(f"    ...and emits no PAD and no foreign BO/EO      = {no_junk}")

    # CONTROL 1: unconstrained, an UNTRAINED model must sit at chance. If it
    # did not, the off-slot metric would be measuring the mask rather than the
    # model.
    chance = s_free["off_slot_chance"]
    c1 = abs(s_free["off_slot_rate"] - chance) < 0.05
    print(f"    control: untrained off-slot {s_free['off_slot_rate']:.4f} vs chance "
          f"{chance:.4f} = {c1}")

    # CONTROL 2: score the SAME ids against a different modality's slot. It must
    # collapse to ~100% off-slot, proving the check is modality-specific rather
    # than a constant -- the generation counterpart of pointing the run at the
    # wrong registry.
    other = "S2L2A" if target != "S2L2A" else "DEM"
    s_wrong = C.score(masked, truths, other)
    c2 = s_wrong["off_slot_rate"] > 0.95
    print(f"    control: same ids scored as {other} -> off-slot "
          f"{s_wrong['off_slot_rate']:.4f} = {c2}")

    _release(model, None)
    return bool(in_slot and no_junk and c1 and c2)


# ---------------------------------------------------------------------------
# W7 -- decode metrics collapse on shuffled tokens (Step 7)
# ---------------------------------------------------------------------------
#: How far apart the ceiling and the shuffled control must be before the metric
#: counts as measuring spatial structure. 1.25 is deliberately loose: the point
#: is to catch a metric that is BLIND to arrangement, not to grade the decoder.
W7_MARGIN = 1.25

#: Where decode_eo.py writes its metrics artifacts.
STEP7_ROOT = Path(os.environ.get("STEP7_REPORT_ROOT", "/data/enric/reports/phase3_step7"))


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _w7_judge(doc: dict) -> tuple:
    """Pure verdict on one metrics document. Returns (ok, [reasons]).

    Factored out so the controls below can run it against a DOCTORED document
    and prove the check can fail -- CLAUDE.md rule 2. A gate whose controls
    call a different code path than the check is not a gate.
    """
    reasons = []
    # ⚠ Gate on the COLLAPSE metric, which is not the headline metric. For LULC
    # the headline is pixel accuracy and the collapse metric is mIoU: shuffling
    # a class-dominated land-cover scene leaves pixel accuracy at ~0.82 against
    # a 0.99 ceiling, so a margin test on it is unfalsifiable. Measured
    # 2026-09-23; the reasoning is written out in decode_eo.py.
    key = doc.get("collapse_metric") or doc.get("metric")
    summary = doc.get("summary", {})
    for name in ("ceiling", "generated", "shuffled"):
        if name not in summary:
            reasons.append(f"no '{name}' row in the summary")
    if reasons:
        return False, reasons

    # Freshness. The artifact is produced in the other conda env, so this check
    # can only ever read it second-hand; without the hash a months-old file
    # would pass silently after the grids it describes were regenerated.
    prov = doc.get("provenance", {})
    grids = Path(prov.get("decode_dir", "")) / f"decode_grids_{doc.get('target')}.npy"
    if not grids.exists():
        reasons.append(f"the grids it was computed from are gone: {grids}")
    elif _sha256(grids) != prov.get("grids_sha256"):
        reasons.append(f"stale: {grids.name} has changed since these metrics were written")

    if prov.get("crop") != TOK_CROP:
        reasons.append(f"decoded at crop {prov.get('crop')}, contract is {TOK_CROP}")

    c, sh = summary["ceiling"].get(key), summary["shuffled"].get(key)
    if c is None or sh is None:
        reasons.append(f"no '{key}' on the ceiling or shuffled row")
        return False, reasons

    higher_is_better = doc.get("collapse_higher_is_better")
    if higher_is_better is None:
        higher_is_better = key in ("pixel_acc", "miou")
    ok = (c >= sh * W7_MARGIN) if higher_is_better else (sh >= c * W7_MARGIN)
    if not ok:
        reasons.append(
            f"shuffled {key} does not collapse: {sh} against a ceiling of {c} "
            f"(needs a {W7_MARGIN}x margin)")
    return (not reasons), reasons


def w7_decode_collapse(metrics_path=None) -> bool:
    """Decoded metrics collapse on a shuffled token grid (D3.8, plan 7.5).

    ⚠ THIS CHECK CANNOT DECODE. The DiVAE decoders need terratorch, which
    cannot be imported into this env -- that is the whole reason Step 7 is two
    scripts. So W7 verifies the ARTIFACT `decode_eo.py` wrote, and guards
    against the one failure that makes a second-hand check worthless: a stale
    file. The grids' sha256 is recorded at decode time and re-checked here.

    What it asserts: decoding the ground-truth tokens (the 7.4 ceiling) beats
    decoding the SAME tokens spatially permuted, by a margin. If it does not,
    the metric is not measuring spatial arrangement and no other number in
    Step 7 means anything.
    """
    # ⚠ EVERY artifact, not the newest. This used to judge only the most
    # recently written file, so which modality the gate covered depended on
    # the order the decodes happened to finish in -- and five of six were
    # never checked. A collapse on LULC says nothing about S1GRD's decoder.
    if metrics_path is None:
        hits = sorted(STEP7_ROOT.glob("*/metrics_*.json"))
        if not hits:
            print(f"    no metrics artifact under {STEP7_ROOT}")
            print(f"    run: python eo/scripts/prepare_decode.py --gen-dir <gen>/slot_masked")
            print(f"    then (in the `mor` env): python eo/scripts/decode_eo.py --decode-dir <gen>/slot_masked")
            return False
        results = [_w7_one(h) for h in hits]
        print(f"    {sum(results)}/{len(results)} artifacts pass")
        return all(results)
    return _w7_one(metrics_path)


def _w7_one(metrics_path) -> bool:
    """W7 and both of its controls on one metrics artifact."""
    doc = json.loads(Path(metrics_path).read_text())
    print(f"    artifact: {metrics_path}")

    ok, reasons = _w7_judge(doc)
    summ = doc["summary"]
    key = doc.get("collapse_metric") or doc["metric"]
    head = doc["metric"]
    print(f"    {doc['target']}: ceiling {key} {summ['ceiling'].get(key)} | "
          f"generated {summ['generated'].get(key)} | shuffled {summ['shuffled'].get(key)}")
    if head != key:
        print(f"    (headline {head}: ceiling {summ['ceiling'].get(head)} | "
              f"generated {summ['generated'].get(head)} | shuffled {summ['shuffled'].get(head)}"
              f" -- reported, not gated on)")
    pr = doc.get("w7_paired")
    if pr:
        print(f"    (paired over {pr['n']} in-range scenes: shuffle worse on "
              f"{pr['win']} of them, d {pr['d']} -- reported, not gated on)")
    rep = doc.get("provenance", {}).get("manifest", {}).get("repair", {})
    if rep:
        print(f"    (generated grid was {100 * rep.get('repaired_fraction', 0):.2f}% repaired)")
    for r in reasons:
        print(f"    REASON: {r}")
    print(f"    shuffled collapses against the ceiling       = {ok}")

    # CONTROL 1: a document in which the control did NOT collapse must be
    # rejected. This is the failure the check exists to catch.
    doctored = copy.deepcopy(doc)
    doctored["summary"]["shuffled"][key] = doctored["summary"]["ceiling"][key]
    c1 = not _w7_judge(doctored)[0]
    print(f"    control: shuffled == ceiling is rejected     = {c1}")

    # CONTROL 2: a stale artifact must be rejected. Without this the check
    # would keep passing on a file describing grids that no longer exist.
    stale = copy.deepcopy(doc)
    stale["provenance"]["grids_sha256"] = "0" * 64
    c2 = not _w7_judge(stale)[0]
    print(f"    control: a stale grids hash is rejected      = {c2}")

    return bool(ok and c1 and c2)


# ---------------------------------------------------------------------------
# W10 -- recursion depth is driven by content, not by position (Step 8)
# ---------------------------------------------------------------------------
#: Minimum share of depth variance the trained router must explain by modality.
#: Deliberately far below the measured 0.95: this gate asks "is the router
#: reading the input at all", not "is the effect as large as it was in
#: September".
W10_MIN_BY_MODALITY = 0.10
#: What a router that ignores its input looks like. The random-router control
#: measured 0.0000 and the untrained model 0.0011.
W10_MAX_CONTROL = 0.02

STEP8_ROOT = Path(os.environ.get("STEP8_REPORT_ROOT", "/data/enric/reports/phase3_step8"))


def _w10_judge(trained: dict, control: Optional[dict]) -> tuple:
    """Pure verdict, so the controls below can run it on doctored documents."""
    reasons = []
    v = trained.get("variance_explained", {})
    by_mod, by_pos = v.get("by_modality"), v.get("by_position")
    if by_mod is None or by_pos is None:
        return False, ["no variance decomposition in the trained artifact"]

    if by_mod < W10_MIN_BY_MODALITY:
        reasons.append(f"modality explains only {by_mod} of depth variance "
                       f"(needs >= {W10_MIN_BY_MODALITY}); the router may be "
                       f"ignoring content")
    if by_mod <= by_pos:
        reasons.append(f"position ({by_pos}) explains at least as much as modality "
                       f"({by_mod}) -- this is the CLEVR expert-choice failure mode")

    # ⚠ Plan 8.7's trap, promoted to a gate condition. An unstratified sample is
    # all majortom, which carries no S1GRD -- and a modality missing from a
    # routing figure reads as "the router ignores it", not as "we did not
    # sample it". That misreading is the most likely false finding in this step.
    dbm = trained.get("depth_by_modality", {})
    if dbm.get("S1GRD", {}).get("n_tokens", 0) <= 0:
        reasons.append("no S1GRD tokens: the sample was not corpus-stratified, so "
                       "every depth figure silently omits S1GRD")
    if not trained.get("rows"):
        reasons.append("the artifact does not record which rows it used")

    if control is None:
        reasons.append("no random-router control artifact found")
    else:
        c = control.get("variance_explained", {}).get("by_modality")
        if control.get("geometry", {}).get("learned_router") is not False:
            reasons.append("the 'control' was not run with --rand-router")
        elif c is None or c > W10_MAX_CONTROL:
            reasons.append(f"the random-router control explains {c} by modality "
                           f"(needs <= {W10_MAX_CONTROL}); the decomposition is "
                           f"reporting structure that is not there")
    return (not reasons), reasons


def _w10_load():
    docs = {}
    for p in STEP8_ROOT.glob("*/routing_metrics.json"):
        try:
            docs[p.parent.name] = json.loads(p.read_text())
        except Exception:                             # noqa: BLE001
            continue
    control = next((d for d in docs.values() if d.get("rand_router")), None)
    trained = [d for d in docs.values()
               if not d.get("rand_router") and d.get("checkpoint")]
    trained.sort(key=lambda d: str(d.get("checkpoint")))
    return (trained[-1] if trained else None), control


def w10_routing_is_content_driven() -> bool:
    """Depth tracks what the token IS, not where it sits (D3.9, plan 8.2/8.7).

    ⚠ WHY THIS CHECK EXISTS AT ALL. `balancing_entropy`, the only routing
    number the training run logs, CANNOT distinguish these two cases: a router
    keyed purely on sequence position produces exactly the same entropy curve
    as one keyed on content. Expert-choice routing collapsed that way on CLEVR.
    So the phase needs a check that looks at the conditional distribution, not
    the marginal.

    ⚠ It reads artifacts written by `eo/scripts/routing_telemetry.py` rather
    than capturing depth itself: capture needs a checkpoint and a GPU pass, and
    the gate must stay runnable without either.
    """
    trained, control = _w10_load()
    if trained is None:
        print(f"    no trained routing artifact under {STEP8_ROOT}")
        print(f"    run: python eo/scripts/routing_telemetry.py --checkpoint <dir>")
        print(f"    and: python eo/scripts/routing_telemetry.py --checkpoint <dir> --rand-router")
        return False

    ok, reasons = _w10_judge(trained, control)
    v = trained["variance_explained"]
    print(f"    checkpoint: {trained.get('checkpoint')}")
    print(f"    depth variance explained -- modality {v['by_modality']} | "
          f"position {v['by_position']}")
    if control:
        print(f"    random-router control     -- modality "
              f"{control['variance_explained']['by_modality']}")
    comp = trained.get("compute", {})
    if comp:
        print(f"    compute: {comp.get('layers_per_token_mor')} layers/token vs "
              f"vanilla {comp.get('layers_per_token_vanilla')} "
              f"({100 * comp.get('compute_saving', 0):.1f}% fewer)")
    for r in reasons:
        print(f"    REASON: {r}")
    print(f"    depth is content-driven, not positional        = {ok}")

    # CONTROL 1: a router that ignores content must be rejected. This is the
    # finding the check exists to be able to NOT make.
    flat = copy.deepcopy(trained)
    flat["variance_explained"]["by_modality"] = 0.001
    c1 = not _w10_judge(flat, control)[0]
    print(f"    control: a content-blind router is rejected    = {c1}")

    # CONTROL 2: plan 8.7's trap. A sample with no S1GRD must be rejected
    # rather than quietly reported as "the router ignores S1GRD".
    nogrd = copy.deepcopy(trained)
    nogrd["depth_by_modality"].pop("S1GRD", None)
    c2 = not _w10_judge(nogrd, control)[0]
    print(f"    control: an unstratified sample is rejected    = {c2}")

    # CONTROL 3: the random-router control must itself be unable to pass.
    c3 = not _w10_judge(control, control)[0] if control else False
    print(f"    control: the random router cannot pass as real = {c3}")

    return bool(ok and c1 and c2 and c3)


def _compose(name, overrides=None):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides or []))


def _flat(cfg, prefix=""):
    """Flatten a config to dotted keys, WITHOUT resolving interpolations.

    ⚠ `resolve=False` is load-bearing. The EO config interpolates
    `${oc.env:WANDB_ENTITY}`, and merely reading the values resolves it, so
    this check used to raise `InterpolationResolutionError` in any shell
    without W&B variables set — it passed only because they happened to be
    exported. Comparing two configs must not require credentials, and the
    comparison is over the interpolation EXPRESSIONS anyway: two arms that both
    say `${oc.env:WANDB_ENTITY}` agree whether or not it is set.
    """
    from omegaconf import OmegaConf
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=False)
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def _arm_diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def w8_arm_configs(arm_a: str = ARM_A, arm_b: str = ARM_B) -> bool:
    """The two arm configs differ in exactly the intended keys.

    ⚠ This is the check that stops the comparison being confounded before it
    starts. Arms A and B already differ in parameter count and FLOPs per token
    by construction (that is the experiment); any THIRD difference — a stray
    learning rate, a different split, a different seed — makes the Plan 1 /
    Plan 2 call meaningless, and none of those would fail loudly at runtime.
    Two W&B pages side by side will not reveal it either.
    """
    a, b = _compose(arm_a), _compose(arm_b)
    print(f"    {arm_a}  vs  {arm_b}")

    diff = _arm_diff(a, b)
    ok = diff == ARM_DIFF_KEYS
    print(f"    arms differ in exactly {sorted(ARM_DIFF_KEYS)}")
    print(f"    measured difference: {sorted(diff)} = {ok}")

    fa, fb = _flat(a), _flat(b)
    match_ok = True
    for k in ARM_MUST_MATCH:
        if k not in fa or k not in fb:
            print(f"    MISSING key in an arm config: {k}")
            match_ok = False
        elif fa[k] != fb[k]:
            print(f"    MISMATCH {k}: A={fa[k]!r} B={fb[k]!r}")
            match_ok = False
    print(f"    all {len(ARM_MUST_MATCH)} load-bearing keys identical  = {match_ok}")

    # CONTROL 1: a stray difference anywhere must be caught.
    c1 = _arm_diff(a, _compose(arm_b, ["learning_rate=0.001"])) != ARM_DIFF_KEYS
    print(f"    control: a stray learning_rate difference is caught = {c1}")

    # CONTROL 2: pointing the arms at DIFFERENT eval splits must be caught.
    # This is the one that would silently score the arms on different held-out
    # rows, and nothing downstream could detect it.
    b_split = _compose(arm_b, ["multimodal.eval_split=v2"])
    c2 = _flat(b_split)["multimodal.eval_split"] != fa["multimodal.eval_split"] and \
        _arm_diff(a, b_split) != ARM_DIFF_KEYS
    print(f"    control: different eval_split per arm is caught     = {c2}")

    # CONTROL 3: a different seed must be caught -- it is the quietest of the
    # three, since both runs still look entirely normal.
    c3 = _arm_diff(a, _compose(arm_b, ["seed=7"])) != ARM_DIFF_KEYS
    print(f"    control: a different seed per arm is caught         = {c3}")

    return bool(ok and match_ok and c1 and c2 and c3)


def w8p_arm10_configs() -> bool:
    """W8 for the 10-epoch pair: A10 and B10 differ in exactly the arm keys."""
    return w8_arm_configs(ARM_A10, ARM_B10)


def _lr_schedule(cfg, steps):
    """The learning rate after `s` scheduler steps, for each `s` in `steps`.

    Built the way HF's `Trainer.create_scheduler` builds it -- `get_scheduler`
    with the config's type, warmup, `max_steps` and `lr_scheduler_kwargs` --
    so this is the schedule the run will use, not one re-derived by hand.
    """
    import torch
    from transformers import get_scheduler

    f = _flat(cfg)
    base = float(f["learning_rate"])
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=base)
    kwargs = {k.split(".", 1)[1]: v for k, v in f.items()
              if k.startswith("lr_scheduler_kwargs.")}
    sched = get_scheduler(f["lr_scheduler_type"], opt,
                          num_warmup_steps=int(f["num_warmup_steps"]),
                          num_training_steps=int(f["num_train_steps"]),
                          scheduler_specific_kwargs=kwargs)
    lam = sched.lr_lambdas[0]
    return {int(s): base * lam(int(s)) for s in steps}


def _resumed_lr(cfg_from, cfg_to, at: int, n: int = 1) -> float:
    """The learning rate `n` steps after resuming `cfg_to`'s run from a scheduler state that
    `cfg_from`'s schedule reached at step `at`. As HF resumes: build the new run's scheduler
    (`get_scheduler` at its own `num_train_steps`), then load the checkpoint's `scheduler.pt`.
    LambdaLR saves only a lambda's `__dict__`, which a `partial` keeps empty, so the NEW length's
    lambda is the one that runs on (A0.2's extensions rely on this)."""
    import torch
    from transformers import get_scheduler

    def build(cfg):
        f = _flat(cfg)
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=float(f["learning_rate"]))
        kw = {k.split(".", 1)[1]: v for k, v in f.items() if k.startswith("lr_scheduler_kwargs.")}
        return opt, get_scheduler(f["lr_scheduler_type"], opt, num_warmup_steps=int(f["num_warmup_steps"]),
                                  num_training_steps=int(f["num_train_steps"]), scheduler_specific_kwargs=kw)

    opt0, s0 = build(cfg_from)
    for _ in range(at):
        opt0.step()
        s0.step()
    state = s0.state_dict()
    opt1, s1 = build(cfg_to)
    s1.load_state_dict(state)
    for _ in range(n):
        opt1.step()
        s1.step()
    return float(s1.get_last_lr()[0])


def _reproduces_logged_lr(cfg, log, max_lag: int = 20):
    """Does `cfg`'s schedule reproduce a run's logged learning rates?

    `MoRTrainer` logs `get_last_lr()` after stepping, so at global step g it
    logs lr(g - k), where k counts the optimizer steps fp16's GradScaler has
    SKIPPED so far: HF steps the scheduler only when the optimizer ran. k is
    small and never decreases. Returns (ok, largest lag seen).
    """
    sched = _lr_schedule(cfg, range(0, max(g for g, _ in log) + 1))
    worst, prev = 0, 0
    for g, logged in log:
        lags = [k for k in range(prev, max_lag + 1)
                if g - k >= 0 and abs(sched[g - k] - logged) <= 1e-12 + 1e-9 * logged]
        if not lags:
            return False, None
        # In the stable phase every lag matches; keep the smallest consistent one.
        prev = lags[0]
        worst = max(worst, prev)
    return True, worst


def _a10_schedule_ok(cfg) -> bool:
    """The resolved schedule is the plan's: warmup to 165, flat to 2,970,
    linear anneal to zero at 3,300 (plan Step 11.1)."""
    f = _flat(cfg)
    peak = float(f["learning_rate"])
    lr = _lr_schedule(cfg, range(0, A10_TOTAL + 1))
    tol = 1e-12
    checks = {
        "lr(0) = 0": abs(lr[0]) <= tol,
        f"lr({A10_WARMUP_END}) = peak": abs(lr[A10_WARMUP_END] - peak) <= tol,
        f"lr({A10_WARMUP_END - 1}) < peak": lr[A10_WARMUP_END - 1] < peak - tol,
        f"lr({A10_DECAY_START}) = peak": abs(lr[A10_DECAY_START] - peak) <= tol,
        f"lr({A10_DECAY_START + 1}) < peak": lr[A10_DECAY_START + 1] < peak - tol,
        "anneal midpoint = peak/2": abs(lr[(A10_DECAY_START + A10_TOTAL) // 2] - peak / 2) <= tol,
        f"lr({A10_TOTAL}) = 0": abs(lr[A10_TOTAL]) <= tol,
        "flat between warmup and anneal": all(abs(lr[s] - peak) <= tol for s in
                                              range(A10_WARMUP_END, A10_DECAY_START + 1)),
    }
    for name, ok in checks.items():
        if not ok:
            print(f"      schedule: {name} FAILS")
    return all(checks.values())


def w11_budget_only() -> bool:
    """Each 10-epoch arm differs from its 50-epoch parent in exactly the budget
    and cadence keys, and the schedule they resolve to is the plan's (Step 11).

    ⚠ Why both halves. The key diff proves the overlays changed nothing BUT
    the budget -- a stray LR or seed would be invisible in W&B and would turn
    "the same recipe, shorter" into a comparison of two recipes. It cannot
    prove the budget itself is right: that is the schedule check, and the
    schedule check is anchored on arm A's real logged learning rates so that
    it computes what the trainer applies rather than what we think it applies.
    """
    import json
    from eo.data.eval_split import load_eval_rows

    ok = True
    for parent, child in ((ARM_A, ARM_A10), (ARM_B, ARM_B10)):
        diff = _arm_diff(_compose(parent), _compose(child))
        pair_ok = diff == BUDGET_DIFF_KEYS
        print(f"    {child} vs {parent}: differs in exactly the budget keys = {pair_ok}")
        if not pair_ok:
            print(f"      measured: {sorted(diff)}")
        ok &= pair_ok

    a10, b10 = _compose(ARM_A10), _compose(ARM_B10)
    f = _flat(a10)
    train_rows = 89088 - len(load_eval_rows(root_dir=ROOT, verify_inputs=False))
    epochs = f["num_train_steps"] * f["total_batch_size"] / train_rows
    cadence = {
        "stop_steps == num_train_steps": f["stop_steps"] == f["num_train_steps"],
        "save_steps is a multiple of eval_steps": f["save_steps"] % f["eval_steps"] == 0,
        "num_train_steps is a multiple of save_steps": f["num_train_steps"] % f["save_steps"] == 0,
        "the anneal starts on a checkpoint":
            (f["num_train_steps"] - f["lr_scheduler_kwargs.num_decay_steps"]) % f["save_steps"] == 0,
        f"budget is ~10 epochs ({epochs:.3f})": 9.9 <= epochs <= 10.1,
    }
    for name, c in cadence.items():
        print(f"    {name} = {c}")
    ok &= all(cadence.values())

    # The schedule computation must first reproduce a REAL run, or it is only
    # checking HF against itself.
    state = json.loads((ARM_A_RUN / "trainer_state.json").read_text())
    log = [(h["step"], h["learning_rate"]) for h in state["log_history"]
           if "learning_rate" in h]
    anchor, lag = _reproduces_logged_lr(_compose(ARM_A), log)
    print(f"    schedule computation reproduces arm A's {len(log)} logged LRs = {anchor}"
          f"  (scheduler lag from skipped fp16 steps: {lag})")
    ok &= anchor

    s_a = _a10_schedule_ok(a10)
    print(f"    A10 schedule: 0 -> peak at {A10_WARMUP_END}, flat to {A10_DECAY_START}, "
          f"0 at {A10_TOTAL} = {s_a}")
    steps = range(0, A10_TOTAL + 1)
    same = _lr_schedule(a10, steps) == _lr_schedule(b10, steps)
    print(f"    B10 schedule identical to A10 at every step = {same}")
    ok &= s_a and same

    # CONTROL 1: an LR change in an overlay must be caught.
    c1 = _arm_diff(_compose(ARM_A), _compose(ARM_A10, ["learning_rate=0.001"])) != BUDGET_DIFF_KEYS
    print(f"    control: a stray learning_rate in the overlay is caught = {c1}")
    # CONTROL 2: an overlay that silently kept a 50-epoch value must be caught.
    c2 = _arm_diff(_compose(ARM_A), _compose(ARM_A10, ["eval_steps=500"])) != BUDGET_DIFF_KEYS
    print(f"    control: an overlay that kept a 50-epoch key is caught  = {c2}")
    # CONTROL 3: the anchor must reject a schedule the run did not use.
    wrong, _ = _reproduces_logged_lr(
        _compose(ARM_A, ["lr_scheduler_kwargs.num_decay_steps=1600"]), log)
    c3 = not wrong
    print(f"    control: a wrong decay length does not reproduce arm A  = {c3}")
    # CONTROL 4: the schedule check must reject an anneal of the wrong length.
    c4 = not _a10_schedule_ok(_compose(ARM_A10, ["lr_scheduler_kwargs.num_decay_steps=165"]))
    print(f"    control: a 165-step anneal fails the schedule check     = {c4}")

    return bool(ok and c1 and c2 and c3 and c4)


def w12_targetlast_sources() -> bool:
    """`TargetLast(sources=None)` is today's target-last layout, token for token (Step 12, P3).

    ⚠ eval_checkpoint.py's target-last pass and D3.11's prompt layout both rest
    on this path; Step 12.0 added the `sources=` filter beside it. Checked on
    every row the target-last pass uses (7 targets x <= 512), against the
    ORIGINAL ordering rule written out here, plus `trim_collate` removing
    padding and nothing else. CPU only.
    """
    import torch
    from eo.data.eo_vocab import IMAGE_MODALITIES, MODALITIES as MODS, MODALITY_TO_ID, PAD_ID
    from eo.data.eval_split import load_eval_rows, load_row_table
    from eo.eval import teacher_forced as TF
    from lm_dataset.sequence_assembly import assemble_sequence

    ds, _ = TF.eval_loader(_compose(ARM_A10), num_workers=0)
    eval_rows = load_eval_rows(root_dir=ROOT)
    corpus = load_row_table(ROOT).corpus.values

    def reference(row, target, drop=()):
        present = ds.present_modalities(row)
        order = [m for m in MODS if m in present and m != target and m not in drop] + [target]
        return assemble_sequence(
            chunks=[ds._load_chunk(m, row) for m in order],
            chunk_modality_ids=[MODALITY_TO_ID[m] for m in order],
            chunk_shufflable=[m in IMAGE_MODALITIES for m in order],
            max_length=ds.max_length, pad_id=PAD_ID,
            rng=np.random.default_rng(0), shuffle_image_patches=False)

    def same(a, b):
        return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)

    n_rows = n_none = n_all = 0
    c1_caught = c2_caught = 0
    for T in ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "Coords"]:
        R = TF.stratified_target_rows(ds, eval_rows, corpus, T, 512)
        tl_none = TF.TargetLast(ds, R, T)
        tl_all = TF.TargetLast(ds, R, T, sources=[m for m in MODS if m != T])
        tl_empty = TF.TargetLast(ds, R, T, sources=[])
        for i, r in enumerate(R):
            ref = reference(r, T)
            n_rows += 1
            n_none += same(tl_none[i], ref)
            n_all += same(tl_all[i], ref)
            if T != "Coords" and "Coords" in ds.present_modalities(r):
                c1_caught += not same(tl_none[i], reference(r, T, drop=("Coords",)))
            c2_caught += not same(tl_empty[i], ref)
    ok_none, ok_all = n_none == n_rows, n_all == n_rows
    print(f"    sources=None == original layout on {n_none}/{n_rows} rows       = {ok_none}")
    print(f"    explicit all-sources list == original on {n_all}/{n_rows} rows  = {ok_all}")

    # trim_collate: cuts trailing padding and nothing else.
    T = "DEM"
    R = TF.stratified_target_rows(ds, eval_rows, corpus, T, 512)[:16]
    trim_ok = True
    for src in ([], ["S2L2A"]):
        dsub = TF.TargetLast(ds, R, T, sources=src)
        for b in range(0, len(R), 4):
            items = [dsub[j] for j in range(b, min(b + 4, len(R)))]
            full = torch.utils.data.default_collate(items)
            cut = TF.trim_collate(items)
            k = cut["input_ids"].shape[1]
            trim_ok &= k < full["input_ids"].shape[1] and all(torch.equal(cut[x], full[x][:, :k]) for x in full)
            trim_ok &= bool((full["attention_mask"][:, k:] == 0).all() and (full["labels"][:, k:] == -100).all())
    print(f"    trim_collate drops only padding (none and S2L2A->DEM)  = {trim_ok}")

    # CONTROL 1: a layout that silently drops Coords must be caught on every
    # row that carries it. CONTROL 2: sources=[] must differ from None.
    n_c1 = sum(1 for T in ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC"]
               for r in TF.stratified_target_rows(ds, eval_rows, corpus, T, 512)
               if "Coords" in ds.present_modalities(r))
    c1 = c1_caught == n_c1 and n_c1 > 0
    c2 = c2_caught == n_rows
    print(f"    control: dropping Coords is caught on {c1_caught}/{n_c1} rows = {c1}")
    print(f"    control: sources=[] differs from None on {c2_caught}/{n_rows} rows  = {c2}")
    return bool(ok_none and ok_all and trim_ok and c1 and c2)


def w13_build_prompt_sources() -> bool:
    """`build_prompt(sources=None)` is D3.11's prompt, token for token (Step 12.5).

    ⚠ D3.11's generations rest on this path; chains (12.5) and illustrations
    (12.6) add the `sources=` filter beside it. Checked on the target-last rows
    of every target against the ORIGINAL prompt rule written out here. Also: a
    prompt is exactly the prefix of TargetLast's sequence for the same sources,
    up to and including <BO_target>, so a generation and the teacher-forced
    score of the same cell see the same context. CPU only.
    """
    import torch
    from eo.data.eo_vocab import MODALITIES as MODS, get_modality
    from eo.data.eval_split import load_eval_rows, load_row_table
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as C

    ds, _ = TF.eval_loader(_compose(ARM_A10), num_workers=0)
    eval_rows = load_eval_rows(root_dir=ROOT)
    corpus = load_row_table(ROOT).corpus.values

    def reference(row, target, drop=()):
        present = ds.present_modalities(row)
        chunks = [ds._load_chunk(m, row) for m in MODS
                  if m in present and m != target and m not in drop]
        return torch.cat(chunks + [torch.tensor([get_modality(target).bo_id])])

    n = n_none = n_all = n_prefix = n_one = n_one_prefix = 0
    c1_caught = n_c1 = c2_caught = 0
    for T in ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "Coords"]:
        R = TF.stratified_target_rows(ds, eval_rows, corpus, T, 512)
        tl = TF.TargetLast(ds, R, T)
        S = "S2L2A" if T != "S2L2A" else "DEM"
        tl_one = TF.TargetLast(ds, R, T, sources=[S])
        for i, r in enumerate(R):
            ref = reference(r, T)
            p = C.build_prompt(ds, r, T)["prompt"]
            n += 1
            n_none += torch.equal(p, ref)
            n_all += torch.equal(C.build_prompt(ds, r, T, sources=[m for m in MODS if m != T])["prompt"], ref)
            n_prefix += torch.equal(tl[i]["input_ids"][:len(p)], p)
            if S in ds.present_modalities(r):
                q = C.build_prompt(ds, r, T, sources=[S])["prompt"]
                n_one += 1
                n_one_prefix += torch.equal(tl_one[i]["input_ids"][:len(q)], q)
            if T != "Coords" and "Coords" in ds.present_modalities(r):
                n_c1 += 1
                c1_caught += not torch.equal(p, reference(r, T, drop=("Coords",)))
            c2_caught += not torch.equal(C.build_prompt(ds, r, T, sources=[])["prompt"], ref)
    ok = n_none == n and n_all == n and n_prefix == n and n_one_prefix == n_one and n_one > 0
    print(f"    sources=None == original prompt on {n_none}/{n} rows          = {n_none == n}")
    print(f"    explicit all-sources list == original on {n_all}/{n} rows    = {n_all == n}")
    print(f"    prompt == TargetLast prefix (None) on {n_prefix}/{n} rows      = {n_prefix == n}")
    print(f"    prompt == TargetLast prefix (one source) on {n_one_prefix}/{n_one} rows = {n_one_prefix == n_one}")
    c1, c2 = c1_caught == n_c1 and n_c1 > 0, c2_caught == n
    print(f"    control: dropping Coords is caught on {c1_caught}/{n_c1} rows  = {c1}")
    print(f"    control: sources=[] differs from None on {c2_caught}/{n} rows   = {c2}")
    return bool(ok and c1 and c2)


def _same_sample(ds_a, ds_b, pos: int):
    """(input_ids equal, modality_ids equal, modality ids at the differing positions)."""
    a, b = ds_a[pos], ds_b[pos]
    neq = a["input_ids"] != b["input_ids"]
    return (not bool(neq.any()), bool((a["modality_ids"] == b["modality_ids"]).all()),
            set(a["modality_ids"][neq].tolist()))


def w14_clean_arms() -> bool:
    """B10c / A10c differ from B10 / A10 in exactly multimodal.token_set, from
    each other in exactly the arm keys, and the key reaches the data.

    ⚠ Why the data half. A config diff proves the overlays changed one key; it
    cannot prove the key does anything. The dataloader is built from each
    config exactly as training builds it (load_eval_dataset_from_config), and
    held-out scenes are compared: an offset scene must change in its S2L2A and
    NDVI tokens and nowhere else, with the same modality layout; a clean scene
    must be identical.
    """
    from eo.data.eo_vocab import MODALITY_TO_ID
    from eo.terramesh_tok.clean import CLEANED_MODALITIES, clean_root, load_labels
    from lm_dataset.load_dataset import load_eval_dataset_from_config

    ok = True
    for parent, child in ((ARM_B10, ARM_B10C), (ARM_A10, ARM_A10C)):
        diff = _arm_diff(_compose(parent), _compose(child))
        pair_ok = diff == TOKEN_SET_DIFF_KEYS
        print(f"    {child} vs {parent}: differs in exactly {sorted(TOKEN_SET_DIFF_KEYS)} = {pair_ok}")
        if not pair_ok:
            print(f"      measured: {sorted(diff)}")
        ok &= pair_ok
    print(f"    {ARM_A10C} vs {ARM_B10C} (W8 with its controls):")
    ok &= w8_arm_configs(ARM_A10C, ARM_B10C)

    # The key reaches the data.
    b10, b10c = _compose(ARM_B10), _compose(ARM_B10C)
    ds_o, ds_c = load_eval_dataset_from_config(b10), load_eval_dataset_from_config(b10c)
    roots = (Path(ds_o.root_dir).name, Path(ds_c.root_dir).name)
    root_ok = roots == (Path(ROOT).name, clean_root(ROOT).name)
    print(f"    B10 reads {roots[0]}/, B10c reads {roots[1]}/ = {root_ok}")
    lab = load_labels(clean_root(ROOT)).set_index("row").offset
    pos_of = {int(r): i for i, r in enumerate(ds_o.rows)}
    off = [pos_of[r] for r in ds_o.rows if lab[int(r)]][:8]
    cln = [pos_of[r] for r in ds_o.rows if not lab[int(r)]][:8]
    allowed = {MODALITY_TO_ID[m] for m in CLEANED_MODALITIES}
    off_res = [_same_sample(ds_o, ds_c, p) for p in off]
    cln_res = [_same_sample(ds_o, ds_c, p) for p in cln]
    off_ok = all((not same) and layout and mods and mods <= allowed for same, layout, mods in off_res)
    cln_ok = all(same and layout for same, layout, _ in cln_res)
    print(f"    {len(off)} offset scenes change, only in S2L2A/NDVI, same layout = {off_ok}")
    print(f"    {len(cln)} clean scenes identical                             = {cln_ok}")
    ok &= root_ok and off_ok and cln_ok

    # CONTROL 1: a stray difference in a cleaned overlay must be caught.
    c1 = _arm_diff(_compose(ARM_B10), _compose(ARM_B10C, ["seed=7"])) != TOKEN_SET_DIFF_KEYS
    print(f"    control: a stray seed in the cleaned overlay is caught = {c1}")
    # CONTROL 2: the data check must fail when both configs read the same tokens.
    c2 = not all(not _same_sample(ds_o, load_eval_dataset_from_config(b10), p)[0] for p in off[:2])
    print(f"    control: original vs original does not pass as cleaned = {c2}")
    # CONTROL 3: the restriction to S2L2A/NDVI must be able to fail.
    c3 = not all(mods <= {MODALITY_TO_ID["S2L2A"]} for _, _, mods in off_res)
    print(f"    control: the changed slots are not S2L2A alone          = {c3}")

    return bool(ok and c1 and c2 and c3)


def _model_stats(config: str, overrides=()):
    """(non-embedding parameters, state-dict keys) of a freshly built model, on CPU."""
    import torch
    from eo.generate import conditional as G
    torch.manual_seed(0)
    m, _ = G.build_model(config, None, device="cpu", overrides=list(overrides))
    ne = sum(p.numel() for n, p in m.named_parameters()
             if "embed_tokens" not in n and "lm_head" not in n)
    keys = list(m.state_dict().keys())
    del m
    return ne, keys


def w15_step4_controls() -> bool:
    """Each Step 4 control is one key off its parent, and does what it claims:
    A10cR has no learned router, B10c-11L matches A10c's non-embedding
    parameters (next steps 2026-10-11, Step 4)."""
    ok = True
    for child, (parent, keys) in CONTROL_DIFFS.items():
        diff = _arm_diff(_compose(parent), _compose(child))
        pair_ok = diff == keys
        print(f"    {child} vs {parent}: differs in exactly {sorted(keys)} = {pair_ok}")
        if not pair_ok:
            print(f"      measured: {sorted(diff)}")
        ok &= pair_ok

    ne_a, keys_a = _model_stats(ARM_A10C)
    ne_r, keys_r = _model_stats(ARM_A10CR)
    ne_s, _ = _model_stats(ARM_B10C11)
    rel = ne_s / ne_a - 1
    router_a = [k for k in keys_a if "mor_router" in k]
    router_r = [k for k in keys_r if "mor_router" in k]
    no_router = bool(router_a) and not router_r and set(keys_a) - set(keys_r) == set(router_a)
    match = abs(rel) <= PARAM_MATCH_TOL
    print(f"    A10cR: no mor_router ({len(keys_r)} vs {len(keys_a)} tensors), nothing else missing = {no_router}")
    print(f"    B10c-11L non-embedding {ne_s / 1e6:.2f}M vs A10c {ne_a / 1e6:.2f}M ({rel:+.1%}, "
          f"band {PARAM_MATCH_TOL:.0%}) = {match}")
    ok &= no_router and match

    # CONTROL 1: a stray difference in a control overlay must be caught.
    c1 = _arm_diff(_compose(ARM_A10C), _compose(ARM_A10CR, ["learning_rate=0.001"])) != {"mor.rand_router"}
    print(f"    control: a stray learning_rate in A10cR is caught       = {c1}")
    # CONTROL 2: the parameter band must reject a 12-layer vanilla (measured +7%).
    ne_12, _ = _model_stats(ARM_B10C11, ["model_config.num_hidden_layers=12"])
    c2 = abs(ne_12 / ne_a - 1) > PARAM_MATCH_TOL
    print(f"    control: 12 layers ({ne_12 / ne_a - 1:+.1%}) falls outside the band      = {c2}")
    # CONTROL 3: the learned-router model must not pass as router-less.
    c3 = bool([k for k in keys_a if "mor_router" in k])
    print(f"    control: A10c itself has a mor_router                   = {c3}")
    return bool(ok and c1 and c2 and c3)


def _mor_geometry(config: str, overrides=()):
    """(non-embedding parameters, Nr, layers per block, every block tied to block 0) on CPU."""
    import torch
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    torch.manual_seed(0)
    m, _ = G.build_model(config, None, device="cpu", overrides=list(overrides))
    ne = sum(p.numel() for n, p in m.named_parameters()
             if "embed_tokens" not in n and "lm_head" not in n)
    blocks = find_mor_layers(m)[0].block_list
    ref = [p.data_ptr() for p in blocks[0].parameters()]
    tied = all([p.data_ptr() for p in b.parameters()] == ref for b in blocks)
    out = (ne, len(blocks), len(blocks[0]), tied)
    del m
    return out


def w17_a10cr5() -> bool:
    """A10cR5 is A10cR with five recursions and nothing else: the layer count
    moves with Nr so that base_depth stays 9, so it has A10cR's unique layers
    and parameters, and its five blocks are one tied block."""
    diff = _arm_diff(_compose(ARM_A10CR), _compose(ARM_A10CR5))
    d_ok = diff == A10CR5_DIFF_KEYS
    print(f"    {ARM_A10CR5} vs {ARM_A10CR}: differs in exactly {sorted(A10CR5_DIFF_KEYS)} = {d_ok}")
    if not d_ok:
        print(f"      measured: {sorted(diff)}")
    ne3, nr3, bd3, t3 = _mor_geometry(ARM_A10CR)
    ne5, nr5, bd5, t5 = _mor_geometry(ARM_A10CR5)
    g_ok = (nr3, bd3, nr5, bd5) == (3, 9, 5, 9) and t3 and t5 and ne5 == ne3
    print(f"    A10cR {nr3} x {bd3} layers, A10cR5 {nr5} x {bd5}; all blocks tied {t3}/{t5}; "
          f"non-embedding {ne3 / 1e6:.2f}M / {ne5 / 1e6:.2f}M (equal) = {g_ok}")
    # CONTROL 1: Nr 5 at A10cR's 29 layers would shrink the shared block to 5 layers.
    ne_c, nr_c, bd_c, _ = _mor_geometry(ARM_A10CR, ["recursive.num_recursion=5"])
    c1 = bd_c != 9 and ne_c != ne3
    print(f"    control: Nr 5 at 29 layers gives {nr_c} x {bd_c} layers ({ne_c / 1e6:.2f}M), caught = {c1}")
    # CONTROL 2: a stray key in the overlay is caught.
    c2 = _arm_diff(_compose(ARM_A10CR), _compose(ARM_A10CR5, ["seed=43"])) != A10CR5_DIFF_KEYS
    print(f"    control: a stray seed in A10cR5 is caught                = {c2}")
    return bool(d_ok and g_ok and c1 and c2)


def _coords_free(ds, positions) -> tuple:
    """(every sampled sequence holds 990 real tokens, none of them a Coords id) for a dataset."""
    from eo.data.eo_vocab import MODALITY_TO_ID, get_modality
    co = get_modality("Coords")
    lo, hi = co.codebook_offset, co.codebook_offset + co.codebook_size
    lengths, coords = set(), 0
    for p in positions:
        x = ds[int(p)]
        ids = x["input_ids"][x["attention_mask"].bool()]
        lengths.add(int(ids.numel()))
        coords += int(((ids >= lo) & (ids < hi)).sum() + (ids == co.bo_id).sum() + (ids == co.eo_id).sum()
                      + (x["modality_ids"] == MODALITY_TO_ID["Coords"]).sum())
    return lengths, coords


def _w31_frame_counts(depth, labels, mids, attn, n_mod, n_rec, frame="label"):
    """Independent recount of the per-update depth shares: B0's label frame as capture_router defines it
    (a body label at t+1 -> its modality; a real position with any other label -> delim; padding -> pad), or
    the INPUT frame (the position's own modality) as the control."""
    depth, labels, mids, attn = (np.asarray(x) for x in (depth, labels, mids, attn))
    out = np.zeros((n_mod + 3, n_rec), dtype=np.int64)
    for b in range(depth.shape[0]):
        for t in range(depth.shape[1] - 1):
            if frame == "label":
                m = mids[b, t + 1] if (labels[b, t + 1] != -100 and mids[b, t + 1] > 0) else 0
            else:
                m = mids[b, t]
            c = m if m > 0 else (n_mod + 1 if attn[b, t] else n_mod + 2)
            out[c, depth[b, t]] += 1
    return out


def w31_depth_shares() -> bool:
    """Per-update depth shares (wave 1, B1): the MoR layer counts its own routing decision per class of B0's
    label frame, under no_grad, and changes nothing in the forward; pretrain.py writes one line per update.

    Part 1, in process (CPU, fp32, an untrained A10c, two held-out rows of both corpora, training mode): the
    logits, balancing loss and z-loss are bit-identical with and without counting; the counts equal a recount
    from the layer's own token_expert_indices (a forward hook) in capture_router's label frame; nothing is
    counted in eval mode. Controls: a router weight moved by 1e-3 changes the logits (so the identity can
    fail); the input frame (each position's own modality) gives other counts.
    Part 2, through pretrain.py (3 updates of 2 x 4 sequences on A10c's arm): depth_shares.jsonl holds a header
    and steps 1, 2, 3, each counting exactly 2 x 4 x 1,047 positions (983 body, 12 delim, 52 pad per row).
    On one visible card it runs at fp16 with eval_on_start, so the eval before step 1 must not be counted;
    on CPU, fp32 without it. Controls: a copy with one eval batch added to a row, and a copy missing a step,
    both fail the file check."""
    import json
    import shutil
    import time
    import torch
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    from lm_dataset.load_dataset import load_eval_dataset_from_config

    # ---- Part 1 ----
    torch.manual_seed(0)
    model, _ = G.build_model(ARM_A10C, None, device="cpu")
    model.train()
    layer = find_mor_layers(model)[0]
    n_rec, n_mod = int(layer.num_recursion), 7
    ev = load_eval_dataset_from_config(_compose(ARM_A10C))
    pos = [0, len(ev) - 1]                       # a Major TOM row and an ssl4eos12 row (rows are majortom-first)
    batch = {k: torch.stack([ev[p][k] for p in pos]) for k in ev[0]}
    mids = batch.pop("modality_ids")
    n_items = int((batch["labels"][:, 1:] != -100).sum())
    cls = torch.full_like(mids, -1)
    lab, real = mids[:, 1:], batch["attention_mask"][:, :-1].bool()
    cls[:, :-1] = torch.where(lab > 0, lab, torch.where(real, torch.full_like(lab, n_mod + 1), torch.full_like(lab, n_mod + 2)))

    cap = {}
    h = layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("d", o.token_expert_indices.clone()))

    def fwd(count: bool):
        layer.eo_position_class, layer.eo_n_classes, layer.eo_depth_counts = (cls if count else None), n_mod + 3, None
        with torch.no_grad():
            o = model(**batch, num_items_in_batch=n_items)
        layer.eo_position_class = None
        return o, layer.eo_depth_counts

    o0, c0 = fwd(False)
    o1, c1 = fwd(True)
    h.remove()
    same = (torch.equal(o0.logits, o1.logits) and torch.equal(o0.balancing_loss, o1.balancing_loss)
            and torch.equal(o0.router_z_loss, o1.router_z_loss) and c0 is None)
    print(f"    logits, balancing and z-loss bit-identical with and without counting = {same}")
    depth = cap["d"].numpy()
    ref = _w31_frame_counts(depth, batch["labels"], mids, batch["attention_mask"], n_mod, n_rec)
    c_ok = c1 is not None and np.array_equal(c1.numpy(), ref) and int(ref.sum()) == 2 * 1047
    body = int(ref[1:n_mod + 1].sum())
    print(f"    counts = a recount from the layer's own depths, label frame ({int(ref.sum())} positions: "
          f"{body} body, {int(ref[n_mod + 1].sum())} delim, {int(ref[n_mod + 2].sum())} pad) = {c_ok}")
    model.eval()
    _, c_eval = fwd(True)
    e_ok = c_eval is None
    print(f"    nothing counted in eval mode = {e_ok}")
    model.train()
    # CONTROL 1: the identity can fail -- a router weight moved by 1e-3 changes the logits.
    with torch.no_grad():
        w = next(p for n, p in layer.named_parameters() if "mor_router" in n)
        w.view(-1)[0] += 1e-3
    o2, _ = fwd(False)
    c1_ok = not torch.equal(o0.logits, o2.logits)
    print(f"    control: a router weight moved by 1e-3 changes the logits = {c1_ok}")
    # CONTROL 2: the input frame counts differently.
    inp = _w31_frame_counts(depth, batch["labels"], mids, batch["attention_mask"], n_mod, n_rec, frame="input")
    c2_ok = not np.array_equal(inp, ref)
    print(f"    control: the input frame gives other counts                = {c2_ok}")
    del model
    ok1 = same and c_ok and e_ok and c1_ok and c2_ok

    # ---- Part 2 ----
    # ⚠ Free this process's CUDA cache first: run after W3-W28 in one gate process, the cached blocks of their
    # models (4.65 GiB) left the 12 GiB TITAN V too little for pretrain.py's child, which died of OOM (2026-11-11).
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from util.env import load_dotenv
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    over = ["wandb=false", "num_train_steps=3", "stop_steps=3", "num_warmup_steps=0",
            "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=1000", "eval_steps=1000",
            "total_batch_size=8", "per_device_train_batch_size=4", "logging_steps=1", "dataloader_num_workers=0",
            f"eval_on_start={'true' if on_gpu else 'false'}"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        over.append("precision=fp32")
    print(f"    pretrain.py on {'GPU ' + vis + ' (fp16, eval_on_start)' if on_gpu else 'CPU (fp32, no eval)'}")
    rel = f"gate_w31/w31_{time.strftime('%Y%m%d_%H%M%S')}"   # not all digits: Hydra would read name= as an int
    root = Path(SAVE_DIR) / "pretrain" / rel
    rc, log = _pretrain(ARM_A10C, rel, over + [f"hydra.run.dir={root}/hydra"], env)
    root.mkdir(parents=True, exist_ok=True)
    (root / "pretrain.log").write_text(log)
    f = root / "depth_shares.jsonl"
    if rc != 0 or not f.is_file():
        print(f"    pretrain.py rc {rc}, depth_shares.jsonl present {f.is_file()}: see {root}/pretrain.log")
        return False
    lines = [json.loads(x) for x in f.read_text().splitlines()]

    def file_ok(lines):
        if not lines or "header" not in lines[0]:
            return False
        hd, rows = lines[0]["header"], lines[1:]
        k = len(hd["classes"])
        want = 2 * 4 * 1047
        return ([r["step"] for r in rows] == [1, 2, 3]
                and all(np.asarray(r["counts"]).shape == (k, n_rec) for r in rows)
                and all(int(np.asarray(r["counts"]).sum()) == want for r in rows)
                and all(int(np.asarray(r["counts"])[k - 1].sum()) == 2 * 4 * 52 for r in rows)
                and all(int(np.asarray(r["counts"])[k - 2].sum()) == 2 * 4 * 12 for r in rows))

    f_ok = file_ok(lines)
    print(f"    {len(lines) - 1} rows (steps {[r.get('step') for r in lines[1:]]}), each 8 x 1,047 positions "
          f"(8 x 52 pad, 8 x 12 delim), classes {lines[0]['header']['classes']} = {f_ok}")
    # CONTROLS 3-4: an eval batch counted into a row, or a missing step, fails the file check.
    bad = json.loads(json.dumps(lines))
    bad[1]["counts"][1][0] += 4 * 196
    c3_ok = not file_ok(bad)
    c4_ok = not file_ok(lines[:-1])
    print(f"    control: one eval batch counted into a row fails  = {c3_ok}")
    print(f"    control: a missing update fails                   = {c4_ok}")
    shutil.rmtree(root, ignore_errors=True)
    return bool(ok1 and f_ok and c3_ok and c4_ok)


# ---- W34: the compute target (Paper B intervention 1; B1, 2026-11-15; eo/train/compute_target.py) ----------------
#: overlay -> (parent, target, measure, deadband). Since 2026-11-16 (B1 Step 6) the smokes read the soft mean with no
#: band, as they ran; the hard replay reads the top-1 body mean with a deadband of 0.05 (Enric's first choice, which
#: failed its smokes); arm B reads the soft mean as built (Enric's second choice, "Soft as built (c)").
CT_SMOKES = {"eo_terramesh/arm_a10cs2ct18_mor": ("eo_terramesh/arm_a10cs2_mor", 1.8, "soft", 0.0, 0.0),
             "eo_terramesh/arm_a10cs2ct20_mor": ("eo_terramesh/arm_a10cs2_mor", 2.0, "soft", 0.0, 0.0),
             "eo_terramesh/arm_a10cct18_mor": (ARM_A10C, 1.8, "soft", 0.0, 0.0),
             "eo_terramesh/arm_a10cct20_mor": (ARM_A10C, 2.0, "soft", 0.0, 0.0),
             # B1 Step 6's replay of the hard measure, from A10c-s2's checkpoint-1650
             "eo_terramesh/arm_a10cs2ct18h_mor": ("eo_terramesh/arm_a10cs2_mor", 1.8, "hard", 0.05, 0.0),
             # the factorial's arm B as first built, v1 like arm A (Enric, 2026-11-15); the soft target as built (Enric,
             # 2026-11-16: "Soft as built (c)", after the hard measure cycled and rang in B1 Step 6)
             "eo_terramesh/arm_a10cb3trncct18_mor": ("eo_terramesh/arm_a10cb3trnc_mor", 1.8, "soft", 0.0, 0.0),
             "eo_terramesh/arm_a10cb3trs2ncct18_mor": ("eo_terramesh/arm_a10cb3trs2nc_mor", 1.8, "soft", 0.0, 0.0),
             # arms B and D as launched (B1 Step 7b, 2026-11-17): the same with the confidence term at 0.1
             "eo_terramesh/arm_a10cb3trncct18c_mor": ("eo_terramesh/arm_a10cb3trnc_mor", 1.8, "soft", 0.0, 0.1),
             "eo_terramesh/arm_a10cb3trs2ncct18c_mor": ("eo_terramesh/arm_a10cb3trs2nc_mor", 1.8, "soft", 0.0, 0.1)}
CT_DIFF_KEYS = {"mor.token.balancing", "mor.token.compute.target", "mor.token.compute.gain",
                "mor.token.compute.proportional", "mor.token.compute.price_init",
                "mor.token.compute.measure", "mor.token.compute.deadband"}
CT_CONF_KEY = "mor.token.compute.confidence"     # optional, absent = 0 (B1 Step 7b, 2026-11-17)


def _ct_proportional(block, means, states) -> bool:
    """Every controller step moved the integral by exactly gain x the gap, and set the price to proportional x
    gap + integral (states[t] is the controller after means[t]; states[-1] the start). The gap is measured - target,
    or 0 when |measured - target| <= the block's deadband (written here independently of compute_target.gap)."""
    import math
    from eo.train import compute_target as CT
    prev = states[-1]
    band = float(block.get("deadband", 0.0))
    for m, st in zip(means, states[:-1]):
        e = m - block["target"]
        if abs(e) <= band:
            e = 0.0
        if not (math.isclose(st["lam"] - prev["lam"], block["gain"] * e, rel_tol=1e-12, abs_tol=1e-15)
                and math.isclose(CT.price(block, st), block["proportional"] * e + st["lam"], rel_tol=1e-12, abs_tol=1e-15)):
            return False
        prev = st
    return True


def w34s_compute_target() -> bool:
    """W34's CPU part, no model: the overlays, the controller rule, and the saved state.

    The smoke overlays and arm B's differ from their parents in exactly the balancing mode and the compute block, and
    their read_block is what their headers say; the twins at 1.8 and 2.0 differ in the target alone, and the soft and
    hard 1.8 replays in the measure and the deadband alone. The rule moves the controller in proportion to the gap,
    and (B1 Step 6, 2026-11-16) not at all inside the deadband. The hard body mean is a recount of the per-class depth
    counts over the modality rows. The state round-trips through compute_target.json, and a missing file, another
    target, another step, a non-finite controller, another measure, another deadband and a version-1 file under the
    hard measure are refused; a version-1 file under the soft measure with no band, what it was written under, is
    read. Controls: a stray seed in an overlay is caught; a sign-update controller, a price stuck at its start and a
    controller that ignores the band each fail the rule check; padding and delimiters in the hard recount move it."""
    import math
    import tempfile
    import torch
    from eo.train import compute_target as CT
    ok = True
    for arm, (parent, target, measure, band, conf) in CT_SMOKES.items():
        a, p = _compose(arm), _compose(parent)
        diff = _arm_diff(p, a)
        blk = CT.read_block(a)
        want = {"target": target, "gain": 0.01, "proportional": 0.5, "price_init": 0.0, "measure": measure,
                "deadband": band, "confidence": conf}
        want_diff = CT_DIFF_KEYS | ({CT_CONF_KEY} if conf else set())
        good = diff == want_diff and blk == want
        print(f"    {arm.split('/')[1]} vs {parent.split('/')[1]}: differs in exactly the compute keys, target "
              f"{blk['target'] if blk else None}, {blk['measure'] if blk else None} mean, deadband "
              f"{blk['deadband'] if blk else None}, confidence {blk['confidence'] if blk else None} = {good}")
        if diff != want_diff:
            print(f"      measured: {sorted(diff)}")
        ok &= good
    # B1 Step 7b (2026-11-17): arms B and D as launched differ from the soft target as built in the confidence alone
    cf_ok = True
    for s in ("", "s2"):
        dc = _arm_diff(_compose(f"eo_terramesh/arm_a10cb3tr{s}ncct18_mor"),
                       _compose(f"eo_terramesh/arm_a10cb3tr{s}ncct18c_mor"))
        cf_ok &= dc == {CT_CONF_KEY}
    print(f"    arm B's ct18c overlays differ from ct18 in the confidence alone, both seeds = {cf_ok}")
    ok &= cf_ok
    twins = _arm_diff(_compose("eo_terramesh/arm_a10cs2ct18_mor"), _compose("eo_terramesh/arm_a10cs2ct20_mor"))
    t_ok = twins == {"mor.token.compute.target"}
    print(f"    the 1.8 and 2.0 twins differ in the target alone = {t_ok}")
    hs = _arm_diff(_compose("eo_terramesh/arm_a10cs2ct18_mor"), _compose("eo_terramesh/arm_a10cs2ct18h_mor"))
    h_ok = hs == {"mor.token.compute.measure", "mor.token.compute.deadband"}
    print(f"    the soft and hard 1.8 replays differ in the measure and the deadband alone = {h_ok}")
    c1 = _arm_diff(_compose("eo_terramesh/arm_a10cs2_mor"),
                   _compose("eo_terramesh/arm_a10cs2ct18_mor", ["seed=44"])) != CT_DIFF_KEYS
    print(f"    control: a stray seed in an overlay is caught = {c1}")

    blk = {"target": 1.8, "gain": 0.01, "proportional": 0.5, "price_init": 0.0, "measure": "soft", "deadband": 0.0}
    means = [2.05, 1.97, 1.91, 1.84, 1.79, 1.80, 1.83, 1.62]
    states, st = [], CT.initial_state(blk)
    for m in means:
        st = CT.step(blk, st, m)
        states.append(st)
    r_ok = _ct_proportional(blk, means, states + [CT.initial_state(blk)])
    print(f"    the controller moves in proportion to the gap (8 steps, gaps -0.18 .. +0.25) = {r_ok}")
    sign, s = [], dict(CT.initial_state(blk))
    for m in means:
        e = m - blk["target"]
        s = {"lam": s["lam"] + blk["gain"] * (1.0 if e > 0 else -1.0), "e_last": e}
        sign.append(s)
    c2 = not _ct_proportional(blk, means, sign + [CT.initial_state(blk)])
    stuck = [dict(CT.initial_state(blk), e_last=m - blk["target"]) for m in means]
    c3 = not _ct_proportional(blk, means, stuck + [CT.initial_state(blk)])
    print(f"    control: a sign update fails it = {c2}; a price stuck at its start fails it = {c3}")

    # B1 Step 6 (2026-11-16): the deadband, on arm B's block and hard means of which five fall inside +-0.05
    hblk = dict(blk, measure="hard", deadband=0.05)
    hmeans = [2.00, 1.92, 1.84, 1.80, 1.78, 1.76, 1.60, 1.70, 1.83, 1.87]
    inside = [i for i, m in enumerate(hmeans) if abs(m - 1.8) <= 0.05]
    hstates, st = [], CT.initial_state(hblk)
    for m in hmeans:
        st = CT.step(hblk, st, m)
        hstates.append(st)
    b_ok = _ct_proportional(hblk, hmeans, hstates + [CT.initial_state(hblk)]) and len(inside) == 5
    held = all(hstates[i]["e_last"] == 0.0 and hstates[i]["lam"] == hstates[i - 1]["lam"] for i in inside)
    moved = all(hstates[i]["e_last"] != 0.0 for i in range(len(hmeans)) if i not in inside)
    print(f"    deadband 0.05: on the {len(inside)} updates inside it the integral holds and the proportional part is "
          f"zero, and outside it the controller moves by the rule = {bool(b_ok and held and moved)}")
    ignored, s = [], CT.initial_state(hblk)
    for m in hmeans:
        e = m - hblk["target"]
        s = {"lam": s["lam"] + hblk["gain"] * e, "e_last": e}
        ignored.append(s)
    c8 = not _ct_proportional(hblk, hmeans, ignored + [CT.initial_state(hblk)])
    print(f"    control: a controller that ignores the band fails it = {c8}")

    # the hard body mean: the modality rows of the per-class counts (none, three modalities, delim, pad x depths 1-3)
    cnt = np.array([[0, 0, 0], [6, 4, 0], [0, 10, 0], [2, 0, 6], [0, 0, 7], [0, 0, 3]])
    want_h = (6 * 1 + 4 * 2 + 10 * 2 + 2 * 1 + 6 * 3) / (6 + 4 + 10 + 2 + 6)
    hm, hm_t = CT.hard_body_mean(cnt), CT.hard_body_mean(torch.tensor(cnt, dtype=torch.long))
    m_ok = math.isclose(hm, want_h, rel_tol=1e-15) and hm_t == hm
    wide = float((cnt[1:] * np.arange(1, 4)).sum() / cnt[1:].sum())
    c9 = not math.isclose(wide, hm, rel_tol=1e-6)
    print(f"    the hard body mean = a recount of the modality rows ({hm:.6f}), from numpy and from a tensor = {m_ok}; "
          f"control: padding and delimiters in give {wide:.6f} = {c9}")

    d = Path(tempfile.mkdtemp())
    (d / "trainer_state.json").write_text(json.dumps({"global_step": 1650}))
    CT.write_state(d, hblk, hstates[-1], 1650, origin="W34")
    back = CT.read_state(d, hblk)
    s_ok = back == hstates[-1] and json.loads((d / CT.FILE).read_text())["measure"] == "hard"
    print(f"    the controller round-trips through {CT.FILE}, with its measure and deadband = {s_ok}")

    def v1_file(e):
        (e / CT.FILE).write_text(json.dumps({"version": 1, "target": 1.8, "gain": 0.01, "proportional": 0.5,
                                             "price_init": 0.0, "lam": 0.002, "e_last": -0.01, "global_step": 1650}))

    def refused(mutate, label, block=hblk):
        e = Path(tempfile.mkdtemp())
        (e / "trainer_state.json").write_text(json.dumps({"global_step": 1650}))
        CT.write_state(e, hblk, hstates[-1], 1650, origin="W34 control")
        mutate(e)
        try:
            CT.read_state(e, block)
            r = False
        except RuntimeError:
            r = True
        print(f"    control: {label} is refused = {r}")
        return r

    def set_field(k, v):
        def f(e):
            doc = json.loads((e / CT.FILE).read_text())
            doc[k] = v
            (e / CT.FILE).write_text(json.dumps(doc))
        return f
    c4 = refused(lambda e: (e / CT.FILE).unlink(), "a missing file")
    c5 = refused(set_field("target", 2.0), "a file written under target 2.0")
    c6 = refused(set_field("global_step", 1320), "a file for step 1320 in checkpoint 1650")
    c7 = refused(set_field("lam", float("nan")), "a non-finite controller")
    c10 = refused(set_field("measure", "soft"), "a file written under the soft measure, in a hard run")
    c11 = refused(set_field("deadband", 0.0), "a file written with no deadband, in a run with 0.05")
    c12 = refused(v1_file, "a version-1 file (soft, no band) in a hard run")
    e = Path(tempfile.mkdtemp())
    (e / "trainer_state.json").write_text(json.dumps({"global_step": 1650}))
    v1_file(e)
    try:
        v1_ok = CT.read_state(e, blk) == {"lam": 0.002, "e_last": -0.01}
    except RuntimeError as err:
        print(f"      {err}")
        v1_ok = False
    print(f"    a version-1 file is read as what it was written under, soft with no band = {v1_ok}")

    # B1 Step 7b (2026-11-17): the confidence term's settings and its place in the state file's identity
    def blk_of(**kw):
        b = {"target": 1.8, "gain": 0.01, "proportional": 0.5, "price_init": 0.0, "measure": "soft", "deadband": 0.0}
        b.update(kw)
        return {"mor": {"token": {"balancing": "compute", "compute": b}}, "recursive": {"num_recursion": 3}}
    absent_ok = CT.read_block(blk_of())["confidence"] == 0.0 and CT.read_block(blk_of(confidence=0.1))["confidence"] == 0.1

    def bad_block(**kw):
        try:
            CT.read_block(blk_of(**kw))
            return False
        except ValueError:
            return True
    c13, c14, c15 = bad_block(confidence=-0.01), bad_block(confidence=10.5), bad_block(confidence="0.1")
    c16 = bad_block(confidance=0.1)
    print(f"    confidence absent reads 0, and 0.1 reads 0.1 = {absent_ok}; controls refused: -0.01 = {c13}, 10.5 = {c14}, "
          f"a string = {c15}, a misspelt key = {c16}")
    cblk = dict(blk, confidence=0.1)
    zblk = dict(blk, confidence=0.0)
    e = Path(tempfile.mkdtemp())
    (e / "trainer_state.json").write_text(json.dumps({"global_step": 1650}))
    CT.write_state(e, cblk, hstates[-1], 1650, origin="W34 confidence")
    doc = json.loads((e / CT.FILE).read_text())
    cs_ok = doc["version"] == 3 and doc["confidence"] == 0.1 and CT.read_state(e, cblk) == hstates[-1]
    print(f"    a version-3 file records the confidence and round-trips = {cs_ok}")
    try:
        CT.read_state(e, zblk)
        c17 = False
    except RuntimeError:
        c17 = True
    print(f"    control: a file written under confidence 0.1, in a run without it, is refused = {c17}")
    doc2 = {k: v for k, v in doc.items() if k != "confidence"}
    doc2["version"] = 2
    (e / CT.FILE).write_text(json.dumps(doc2))
    try:
        v2_ok = CT.read_state(e, zblk) == hstates[-1]
    except RuntimeError as err:
        print(f"      {err}")
        v2_ok = False
    try:
        CT.read_state(e, cblk)
        c18 = False
    except RuntimeError:
        c18 = True
    print(f"    a version-2 file reads as confidence 0 = {v2_ok}; control: it is refused in a run at 0.1 = {c18}")
    return bool(ok and t_ok and h_ok and c1 and r_ok and c2 and c3 and b_ok and held and moved and c8 and m_ok and c9
                and s_ok and c4 and c5 and c6 and c7 and c10 and c11 and c12 and v1_ok
                and absent_ok and c13 and c14 and c15 and c16 and cs_ok and c17 and v2_ok and c18)


def _w34_rows(f):
    lines = [json.loads(x) for x in Path(f).read_text().splitlines()]
    hd = next(x["header"] for x in lines if "header" in x)
    rows = {}
    for x in lines:
        if "step" in x:
            rows[int(x["step"])] = x
    return hd, rows


def _w34_body_soft(hd, row, include_delim=False):
    """The update's soft body mean from the per-class sums (an accumulation independent of the priced one)."""
    cls = hd["classes"]
    keep = [i for i, c in enumerate(cls) if c not in ("none", "delim", "pad") or (include_delim and c != "none")]
    counts = np.asarray(row["counts"], dtype=np.float64).sum(1)
    soft = np.asarray(row["soft"], dtype=np.float64)
    return float(soft[keep].sum() / counts[keep].sum())


def _w34_body_hard(hd, row):
    """The update's top-1 body mean, recounted from the row's per-class depth counts (B1 Step 6)."""
    cls = hd["classes"]
    keep = [i for i, c in enumerate(cls) if c not in ("none", "delim", "pad")]
    c = np.asarray(row["counts"], dtype=np.float64)[keep]
    return float((c * np.arange(1, c.shape[1] + 1)).sum() / c.sum())


def w34_compute_target() -> bool:
    """W34, with the model. Part 1 in process (CPU, fp32, an untrained A10c-s2-ct18, two held-out rows, training
    mode): the priced soft depth equals a recount from the router's own probabilities (a forward hook) over the
    body positions of B0's label frame, its count is theirs, and it carries a gradient to the router; the per-class
    soft sums equal the recount per class; the logits are bit-identical under balancing "loss" and "compute", the
    balancing loss is 0 under "compute" and positive under "loss", nothing is priced under "loss" and nothing read in
    eval mode. Controls: padding and delimiters in the recount give another sum; a random router leaves no soft depth.

    Part 2 through pretrain.py (A10c-s2-ct18, 3 updates of 2 x 4 sequences, a save at step 2; one visible card at
    fp16, else CPU at fp32): every depth_shares row carries the controller (price, soft mean, next price); the first
    price is price_init; each row's next is the rule applied to its soft mean, and the following row trains under it;
    the priced soft mean equals the per-class sums' body mean; checkpoint-2 holds compute_target.json for step 2 with
    that controller; a resume from a copy of checkpoint-2 trains its update 3 under the saved price. Controls: the
    per-class mean with padding and delimiters in differs; the copy without compute_target.json is refused, and so is
    a copy whose file names target 2.0.

    Part 3 (B1 Step 6, 2026-11-16) through pretrain.py under the hard measure (A10c-s2-ct18h, 3 updates, the same
    settings): every row records both means and the measure; its hard mean equals a recount of its own counts; the
    controller reads the hard mean with the band (each row's in_band flag is |hard - target| <= 0.05), and each next
    price is the rule's, which the following row trains under. Control: the soft mean fed in place of the hard one
    gives other prices. The band itself is W34s's (an untrained router need not land inside it)."""
    import math
    import shutil
    import time
    import torch
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    from eo.train import compute_target as CT
    from lm_dataset.load_dataset import load_eval_dataset_from_config

    ARM = "eo_terramesh/arm_a10cs2ct18_mor"
    # ---- Part 1 ----
    torch.manual_seed(0)
    model, cfg = G.build_model(ARM, None, device="cpu")
    model.train()
    layer = find_mor_layers(model)[0]
    n_rec, n_mod = int(layer.num_recursion), 7
    ev = load_eval_dataset_from_config(_compose(ARM))
    pos = [0, len(ev) - 1]
    batch = {k: torch.stack([ev[p][k] for p in pos]) for k in ev[0]}
    mids = batch.pop("modality_ids")
    n_items = int((batch["labels"][:, 1:] != -100).sum())
    cls = torch.full_like(mids, -1)
    lab, real = mids[:, 1:], batch["attention_mask"][:, :-1].bool()
    cls[:, :-1] = torch.where(lab > 0, lab, torch.where(real, torch.full_like(lab, n_mod + 1), torch.full_like(lab, n_mod + 2)))
    cap = {}
    h = layer.mor_router.register_forward_hook(lambda _m, _i, o: cap.__setitem__("logits", o.detach().clone()))

    def fwd(mode, grad=True):
        layer.cfg.mor.token.balancing = mode
        layer.eo_position_class, layer.eo_n_classes = cls, n_mod + 3
        layer.eo_depth_counts = layer.eo_soft_by_class = layer.eo_soft_depth = None
        with torch.set_grad_enabled(grad):
            o = model(**batch, num_items_in_batch=n_items)
        layer.eo_position_class = None
        return o, layer.eo_soft_depth, layer.eo_soft_by_class

    o_c, sd, sbc = fwd("compute")
    p = torch.softmax(cap["logits"].float(), -1)
    soft = (p * torch.arange(1, n_rec + 1, dtype=p.dtype)).sum(-1) / p.sum(-1)
    body = (cls >= 1) & (cls <= n_mod)
    ref_sum, ref_n = float(soft[body].sum()), int(body.sum())
    got_sum, got_n = float(sd[0]), int(sd[1])
    m_ok = math.isclose(got_sum, ref_sum, rel_tol=1e-6) and got_n == ref_n == 2 * 983
    print(f"    priced soft depth = a recount on {ref_n} body positions (label frame): {got_sum:.4f} vs {ref_sum:.4f} = {m_ok}")
    wide = (cls >= 0)
    wide_mean = float(soft[wide].sum()) / int(wide.sum())
    c1 = not math.isclose(wide_mean, got_sum / got_n, rel_tol=1e-6)
    print(f"    control: padding and delimiters in, the mean is {wide_mean:.6f} against {got_sum / got_n:.6f}: "
          f"outside the check's tolerance = {c1}")
    per = np.array([float(soft[cls == c].sum()) for c in range(n_mod + 3)])
    k_ok = np.allclose(sbc.numpy(), per, rtol=1e-6, atol=1e-6)
    print(f"    per-class soft sums = the recount per class = {k_ok}")
    model.zero_grad(set_to_none=True)
    sd[0].backward()
    g = [q.grad for n, q in layer.named_parameters() if "mor_router" in n]
    g_ok = all(x is not None for x in g) and sum(float(x.abs().sum()) for x in g) > 0
    print(f"    the priced sum carries a gradient to the router = {g_ok}")
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        o_c2, _, _ = fwd("compute", grad=False)
        o_l, sd_l, sbc_l = fwd("loss", grad=False)
    f_ok = (torch.equal(o_c2.logits, o_l.logits) and float(o_c2.balancing_loss) == 0.0
            and float(o_l.balancing_loss) > 0 and sd_l is None and sbc_l is not None)
    print(f"    logits bit-identical under loss and compute; balancing loss 0 under compute ({float(o_c2.balancing_loss)}) "
          f"and {float(o_l.balancing_loss):.4f} under loss; nothing priced under loss = {f_ok}")
    model.eval()
    _, sd_e, sbc_e = fwd("compute", grad=False)
    e_ok = sd_e is None and sbc_e is None
    print(f"    nothing read in eval mode = {e_ok}")
    h.remove()
    layer.cfg.mor.token.balancing = "compute"
    del model
    torch.manual_seed(0)
    rmodel, _ = G.build_model(ARM_A10CR, None, device="cpu")
    rmodel.train()
    rl = find_mor_layers(rmodel)[0]
    rl.eo_position_class, rl.eo_n_classes = cls, n_mod + 3
    rl.eo_soft_by_class = rl.eo_soft_depth = None
    with torch.no_grad():
        rmodel(**batch, num_items_in_batch=n_items)
    c2 = rl.eo_soft_by_class is None and rl.eo_soft_depth is None and bool(CT.config_problems(_compose(ARM_A10CR)))
    print(f"    control: a random router leaves no soft depth, and config_problems refuses it = {c2}")
    del rmodel
    ok1 = m_ok and c1 and k_ok and g_ok and f_ok and e_ok and c2

    # ---- Part 1b (B1 Step 7b, 2026-11-17): the confidence term, in the layer and in the trainer's term ----
    torch.manual_seed(0)
    model, _ = G.build_model(ARM, None, device="cpu")
    model.train()
    layer = find_mor_layers(model)[0]
    cap = {}
    h = layer.mor_router.register_forward_hook(lambda _m, _i, o: cap.__setitem__("logits", o.detach().clone()))

    def fwd_c(conf, grad=True):
        layer.eo_confidence = conf
        layer.cfg.mor.token.balancing = "compute"
        layer.eo_position_class, layer.eo_n_classes = cls, n_mod + 3
        layer.eo_depth_counts = layer.eo_soft_by_class = layer.eo_soft_depth = layer.eo_router_entropy = None
        with torch.set_grad_enabled(grad):
            o = model(**batch, num_items_in_batch=n_items)
        layer.eo_position_class = None
        return o, layer.eo_router_entropy

    _, en = fwd_c(0.1)
    lp = torch.log_softmax(cap["logits"].float(), -1)
    H = -(lp.exp() * lp).sum(-1)
    ref_es, ref_en = float(H[body].sum()), int(body.sum())
    ce_ok = math.isclose(float(en[0]), ref_es, rel_tol=1e-6) and int(en[1]) == ref_en and bool(en[0].requires_grad)
    print(f"    Part 1b: the body entropy = a recount from the router's logits on {ref_en} positions, with its graph at "
          f"confidence 0.1: {float(en[0]):.4f} vs {ref_es:.4f} = {ce_ok}  (mean {ref_es / ref_en:.4f} nats; log 3 = "
          f"{math.log(3):.4f})")
    # the control is judged on the sum the check compares: an untrained router is uniform to ~1e-4 nats, so a MEAN with
    # padding and delimiters in moves by less than any tolerance, while the sum gains their positions
    wide_es = float(H[cls >= 0].sum())
    cw = not math.isclose(wide_es, float(en[0]), rel_tol=1e-6)
    print(f"    control: with padding and delimiters in, the sum is {wide_es:.4f} against {float(en[0]):.4f} = {cw}")
    _, en0 = fwd_c(0.0)
    cz_ok = en0 is not None and not en0[0].requires_grad and math.isclose(float(en0[0]), ref_es, rel_tol=1e-6)
    print(f"    at confidence 0 the same entropy is read without a graph (for the logs only) = {cz_ok}")
    rp = [q for n, q in layer.named_parameters() if "mor_router" in n]
    # an untrained router sits at the entropy's maximum (1.0985 of 1.0986 nats), where a step either way can only
    # lower it; so the router's output layer is scaled x50 first (its logits then spread, the entropy well below the
    # maximum), the steps are read there, and the weights are put back
    last = layer.mor_router.router[-1].weight
    w_saved = last.detach().clone()
    with torch.no_grad():
        last.mul_(50.0)

    DH = 1e-3     # the first-order change each step is sized for, in nats

    def step_and_read(sign):
        """A gradient step of the router's parameters down (sign +1) or up (-1) the mean body entropy, sized so that
        to first order it moves the entropy by DH (eta = DH / |g|^2), read on the same batch (the layer's input does
        not depend on its router, so the entropy is a smooth function of these parameters), then put back.
        Returns (entropy before, entropy after)."""
        saved = [q.detach().clone() for q in rp]
        model.zero_grad(set_to_none=True)
        _, e0 = fwd_c(0.1)
        m0 = e0[0] / e0[1]
        m0.backward()
        g2 = sum(float((q.grad.double() ** 2).sum()) for q in rp)
        with torch.no_grad():
            for q in rp:
                q -= sign * (DH / g2) * q.grad
            _, e1 = fwd_c(0.1, grad=False)
            m1 = float(e1[0] / e1[1])
            for q, s in zip(rp, saved):
                q.copy_(s)
        return float(m0), m1
    a0, a1 = step_and_read(+1.0)
    b0, b1 = step_and_read(-1.0)
    with torch.no_grad():
        last.copy_(w_saved)
    # each step moves the entropy the way its gradient says, by DH to within a factor of 2 (first order)
    sh_ok = a0 < 1.05 and -2 * DH < a1 - a0 < -0.5 * DH
    cs = 0.5 * DH < b1 - b0 < 2 * DH
    print(f"    from a router spread x50 (entropy {a0:.4f} nats), a gradient step down the entropy lowers it by "
          f"{a0 - a1:.2e} (first order {DH:.0e}) = {sh_ok}; control: a step up raises it by {b1 - b0:.2e} = {cs}")
    h.remove()
    model.zero_grad(set_to_none=True)
    layer.eo_confidence = 0.0
    del model
    from types import SimpleNamespace
    from util.trainer_pt import MoRTrainer
    blk0 = CT.read_block(_compose(ARM))
    blk1 = dict(blk0, confidence=0.1)
    st0 = {"lam": 0.03, "e_last": 0.02}
    term = torch.tensor(1.9, requires_grad=True)
    ent = torch.tensor(0.7, requires_grad=True)

    def stub(b, conf_term):
        return SimpleNamespace(_ct={"block": b, "state": st0, "term": term, "conf_term": conf_term},
                               args=SimpleNamespace(gradient_accumulation_steps=4), model_accepts_loss_kwargs=True)
    pr = CT.price(blk0, st0)
    t0, t1 = MoRTrainer._ct_term(stub(blk0, ent)), MoRTrainer._ct_term(stub(blk1, ent))
    tt_ok = (float(t0) == float(pr * term / 4)
             and math.isclose(float(t1), float(pr * term / 4 + 0.1 * ent / 4), rel_tol=1e-7) and t1.requires_grad)
    try:
        MoRTrainer._ct_term(stub(blk1, ent.detach()))
        ct_ = False
    except RuntimeError:
        ct_ = True
    print(f"    the trainer's term: price x soft / steps at confidence 0 (the entropy ignored), plus 0.1 x entropy / "
          f"steps at 0.1 = {tt_ok}; control: an entropy without its graph at 0.1 is refused = {ct_}")
    ok1b = bool(ce_ok and cw and cz_ok and sh_ok and cs and tt_ok and ct_)

    # ---- Part 2 ----
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from util.env import load_dotenv
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    over = ["wandb=false", "num_train_steps=3", "stop_steps=3", "num_warmup_steps=0",
            "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2", "eval_steps=1000",
            "total_batch_size=8", "per_device_train_batch_size=4", "logging_steps=1", "dataloader_num_workers=0",
            "eval_on_start=false"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        over.append("precision=fp32")
    print(f"    pretrain.py on {'GPU ' + vis + ' (fp16)' if on_gpu else 'CPU (fp32)'}")
    stamp = time.strftime('%Y%m%d_%H%M%S')
    base = Path(SAVE_DIR) / "pretrain" / "gate_w34"

    def run(rel, extra=()):
        root = base / rel
        rc, log = _pretrain(ARM, f"gate_w34/{rel}", over + [f"hydra.run.dir={root}/hydra", *extra], env)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"pretrain_{int(time.time())}.log").write_text(log)
        return rc, root, log

    rc, root, _ = run(f"w34_{stamp}")
    f = root / "depth_shares.jsonl"
    if rc != 0 or not f.is_file():
        print(f"    pretrain.py rc {rc}, depth_shares.jsonl present {f.is_file()}: see {root}")
        return False
    hd, rows = _w34_rows(f)
    blk = CT.read_block(_compose(ARM))
    st, chain = CT.initial_state(blk), True
    first = rows.get(1, {}).get("ct", {}).get("price") == blk["price_init"]
    states = {}
    for s in (1, 2, 3):
        r = rows.get(s)
        if r is None or "ct" not in r:
            chain = False
            break
        chain &= r["ct"]["price"] == CT.price(blk, st)
        st = CT.step(blk, st, r["ct"]["soft_mean"])
        states[s] = st
        chain &= r["ct"]["next"] == CT.price(blk, st)
    print(f"    rows 1-3 carry the controller; the first price is price_init; each next is the rule's, and the next row "
          f"trains under it = {bool(first and chain)}  (soft means {[round(rows[s]['ct']['soft_mean'], 4) for s in rows]}, "
          f"prices {[round(rows[s]['ct']['price'], 5) for s in rows]})")
    cons = all(math.isclose(_w34_body_soft(hd, rows[s]), rows[s]["ct"]["soft_mean"], rel_tol=2e-6) for s in rows)
    # the control is judged by the check's own tolerance: an untrained router puts every position near 2.0 passes,
    # so padding and delimiters move the mean by ~1e-4, far outside 2e-6 but under any fixed 1e-3
    c3 = all(not math.isclose(_w34_body_soft(hd, rows[s], include_delim=True), rows[s]["ct"]["soft_mean"], rel_tol=2e-6)
             for s in rows)
    print(f"    the priced soft mean = the per-class sums' body mean, every row = {cons}; control: with padding and "
          f"delimiters in it differs = {c3}")
    ck2 = root / "checkpoint-2"
    try:
        saved = CT.read_state(ck2, blk)
        s_ok = saved == states[2]
    except RuntimeError as e:
        print(f"    {e}")
        s_ok = False
    print(f"    checkpoint-2 holds {CT.FILE} for step 2 with the controller after row 2 = {s_ok}")

    def replay(tag, mutate=None):
        rel = f"w34_{stamp}_{tag}"
        d = base / rel
        d.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ck2, d / "checkpoint-2")
        if mutate:
            mutate(d / "checkpoint-2")
        return run(rel, ["resume_from_checkpoint=true"])

    rc_r, root_r, _ = replay("resume")
    r_ok = False
    if rc_r == 0 and (root_r / "depth_shares.jsonl").is_file():
        _, rr = _w34_rows(root_r / "depth_shares.jsonl")
        r_ok = 3 in rr and rr[3]["ct"]["price"] == CT.price(blk, states[2]) == rows[3]["ct"]["price"]
    print(f"    a resume from a copy of checkpoint-2 trains update 3 under the saved price = {r_ok}")
    rc_n, _, log_n = replay("nofile", lambda c: (c / CT.FILE).unlink())
    c4 = rc_n != 0 and CT.FILE in log_n
    print(f"    control: the copy without {CT.FILE} is refused (rc {rc_n}) = {c4}")

    def retarget(c):
        doc = json.loads((c / CT.FILE).read_text())
        doc["target"] = 2.0
        (c / CT.FILE).write_text(json.dumps(doc))
    rc_t, _, log_t = replay("target20", retarget)
    c5 = rc_t != 0 and "other settings" in log_t
    print(f"    control: a copy whose file names target 2.0 is refused (rc {rc_t}) = {c5}")
    for p in base.glob(f"w34_{stamp}*"):
        shutil.rmtree(p, ignore_errors=True)

    # ---- Part 3 (B1 Step 6, 2026-11-16): the hard measure through pretrain.py ----
    HARD = "eo_terramesh/arm_a10cs2ct18h_mor"
    hblk = CT.read_block(_compose(HARD))
    root_h = base / f"w34h_{stamp}"
    rc_h, log_h = _pretrain(HARD, f"gate_w34/w34h_{stamp}", over + [f"hydra.run.dir={root_h}/hydra"], env)
    root_h.mkdir(parents=True, exist_ok=True)
    (root_h / f"pretrain_{int(time.time())}.log").write_text(log_h)
    fh = root_h / "depth_shares.jsonl"
    h_ok = c6 = False
    if rc_h == 0 and fh.is_file():
        hdh, rh = _w34_rows(fh)
        st_h = CT.initial_state(hblk)
        st_s = CT.initial_state(hblk)          # the control: the soft mean fed in place of the hard one
        chain_h = rh.get(1, {}).get("ct", {}).get("price") == hblk["price_init"]
        recount = flags = True
        diverge, n_in = False, 0
        for s in (1, 2, 3):
            r = rh.get(s)
            if r is None or "hard_mean" not in r.get("ct", {}):
                chain_h = False
                break
            c = r["ct"]
            recount &= math.isclose(_w34_body_hard(hdh, r), c["hard_mean"], rel_tol=1e-12) and c["measure"] == "hard"
            inb = abs(c["hard_mean"] - hblk["target"]) <= hblk["deadband"]
            flags &= c["in_band"] == inb
            n_in += int(inb)
            chain_h &= c["price"] == CT.price(hblk, st_h)
            st_h = CT.step(hblk, st_h, c["hard_mean"])
            chain_h &= c["next"] == CT.price(hblk, st_h)
            st_s = CT.step(hblk, st_s, c["soft_mean"])
            diverge |= CT.price(hblk, st_s) != c["next"]
        h_ok, c6 = bool(chain_h and recount and flags), bool(diverge)
        print(f"    Part 3 ({HARD.split('/')[1]}, 3 updates): each row's hard mean = a recount of its counts, the "
              f"controller reads it with the band ({n_in} of 3 rows inside), each next price is the rule's and the next "
              f"row trains under it = {h_ok}  (hard {[round(rh[s]['ct']['hard_mean'], 4) for s in sorted(rh)]}, soft "
              f"{[round(rh[s]['ct']['soft_mean'], 4) for s in sorted(rh)]}, prices "
              f"{[round(rh[s]['ct']['price'], 5) for s in sorted(rh)]})")
        print(f"    control: the soft mean fed in place of the hard one gives other prices = {c6}")
    else:
        print(f"    Part 3: pretrain.py rc {rc_h}, depth_shares.jsonl present {fh.is_file()}: see {root_h}")
        return False
    shutil.rmtree(root_h, ignore_errors=True)

    # ---- Part 4 (B1 Step 7b, 2026-11-17): the confidence term through pretrain.py ----
    CONF = ["+mor.token.compute.confidence=0.1"]
    cblk = CT.read_block(_compose(ARM, CONF))
    root_c = base / f"w34c_{stamp}"
    rc_c, log_c = _pretrain(ARM, f"gate_w34/w34c_{stamp}", over + CONF + [f"hydra.run.dir={root_c}/hydra"], env)
    root_c.mkdir(parents=True, exist_ok=True)
    (root_c / f"pretrain_{int(time.time())}.log").write_text(log_c)
    fc = root_c / "depth_shares.jsonl"
    if rc_c != 0 or not fc.is_file():
        print(f"    Part 4: pretrain.py rc {rc_c}, depth_shares.jsonl present {fc.is_file()}: see {root_c}")
        return False
    hdc, rc_rows = _w34_rows(fc)
    st_c, chain_c, rec_c = CT.initial_state(cblk), cblk["confidence"] == 0.1, True
    for s in (1, 2, 3):
        r = rc_rows.get(s, {}).get("ct")
        if r is None:
            chain_c = False
            break
        rec_c &= (r.get("confidence") == 0.1 and isinstance(r.get("entropy"), float)
                  and 0.0 <= r["entropy"] <= math.log(3) + 1e-6)
        chain_c &= r["price"] == CT.price(cblk, st_c)
        st_c = CT.step(cblk, st_c, r["soft_mean"])
        chain_c &= r["next"] == CT.price(cblk, st_c)
    hdr_ok = hdc.get("compute_target", {}).get("confidence") == 0.1
    print(f"    Part 4 (confidence 0.1, 3 updates): every row records its entropy (nats, within [0, log 3]) and the "
          f"confidence, the header names it, and the controller chains by the rule = {bool(rec_c and chain_c and hdr_ok)}  "
          f"(entropy {[rc_rows[s]['ct']['entropy'] for s in sorted(rc_rows)]})")
    ck2c = root_c / "checkpoint-2"
    try:
        f3 = json.loads((ck2c / CT.FILE).read_text())
        s3_ok = f3["version"] == 3 and f3["confidence"] == 0.1 and CT.read_state(ck2c, cblk) is not None
    except (OSError, RuntimeError, KeyError) as e:
        print(f"    {e}")
        s3_ok = False
    print(f"    checkpoint-2's {CT.FILE} is version 3 and records confidence 0.1 = {s3_ok}")
    d = base / f"w34c_{stamp}_noconf"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ck2c, d / "checkpoint-2")
    rc_x, log_x = _pretrain(ARM, f"gate_w34/w34c_{stamp}_noconf",
                            over + ["resume_from_checkpoint=true", f"hydra.run.dir={d}/hydra"], env)
    c7 = rc_x != 0 and "other settings" in log_x
    print(f"    control: resuming it without the confidence term is refused (rc {rc_x}) = {c7}")
    for q in base.glob(f"w34c_{stamp}*"):
        shutil.rmtree(q, ignore_errors=True)
    ok4 = bool(rec_c and chain_c and hdr_ok and s3_ok and c7)
    return bool(ok1 and ok1b and first and chain and cons and c3 and s_ok and r_ok and c4 and c5 and h_ok and c6 and ok4)


# ---- W35: the warm start (Paper B intervention 4; B1, 2026-11-15; eo/train/warm_start.py) ------------------------
W35_SOURCE = Path("/data/enric/runs/pretrain/phase3/mor10cr_20261012_095834/checkpoint-1980")   # A10cR, full state


def _trainer_groups(model):
    """MoRTrainer.create_optimizer's own groups for `model`, as names: run on a stub with the attributes it reads."""
    from types import SimpleNamespace
    from transformers import Trainer, TrainingArguments
    from util.trainer_pt import MoRTrainer
    args = TrainingArguments(output_dir="/tmp/w35_unused", weight_decay=0.01, learning_rate=1e-3, report_to=[])
    stub = SimpleNamespace(model=model, model_wrapped=model, optimizer=None, args=args, optimizer_cls_and_kwargs=None)
    stub.get_decay_parameter_names = lambda m: Trainer.get_decay_parameter_names(None, m)
    stub.get_optimizer_cls_and_kwargs = Trainer.get_optimizer_cls_and_kwargs
    opt = MoRTrainer.create_optimizer(stub)
    name_of = {id(p): n for n, p in model.named_parameters()}
    return [[name_of[id(p)] for p in g["params"]] for g in opt.param_groups]


def _w35_force(model, depth, random_router, value=1.0):
    """Every position at `depth` (1-based): the random router's draw rewritten (`value` at the depth, so its gate is
    `value`), or the learned router's logits (softmax 1.0 at the depth in fp32, so its gate is 1.0)."""
    import torch
    from eo.routing.telemetry import find_mor_layers
    layer = find_mor_layers(model)[0]
    k = depth - 1
    if random_router:
        layer.rand_override = lambda w: torch.zeros_like(w).index_fill_(-1, torch.tensor([k], device=w.device), value)
        return layer, None
    inner = layer.mor_router

    class Forced(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(*x.shape[:-1], layer.num_recursion, dtype=x.dtype, device=x.device)
            out[..., k] = 30.0
            return out
    layer.mor_router = Forced()
    return layer, inner


def w35_warm_start() -> bool:
    """Intervention 4's warm start (eo/train/warm_start.py): a random-router checkpoint continued under a learned router,
    exactly (Enric, 2026-11-15: Adam, the schedule and the data carry on; the plain gate; v1).

    Part 1 (CPU, fp32; source A10cR's checkpoint-1980, target A10c's config): the copy holds every source tensor bit for
    bit plus a router equal to the target's seeded init; its optimizer state for every shared parameter is the source's,
    looked up through MoRTrainer.create_optimizer's own groups (a stub), and the router has none; at forced depths 1-3
    with the gate unweighted, the copy's logits are the source's bit for bit. Controls: with the weighted gate they
    differ; a strict load of the raw source into the learned model raises; the raw source optimizer will not load into
    the learned model's; the launcher refuses a learned-router source, a target that also changes the seed, an existing
    destination and a source without optimizer.pt; with the compute target as target it writes the controller's start.
    Part 2 through pretrain.py (one visible card at fp16, else CPU at fp32): the copy resumes at step 1980 with no
    missing or unexpected key, trains two updates at the schedule's learning rate (3e-3 on A10c's plateau), and its
    depth shares are a learned router's (soft sums). Control: the raw source copied as it is does not resume (rc != 0)."""
    import math
    import shutil
    import time
    import torch
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    from eo.train import compute_target as CT
    from eo.train import warm_start as WS
    from lm_dataset.load_dataset import load_eval_dataset_from_config
    from util.env import load_dotenv
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    if not (W35_SOURCE / "optimizer.pt").is_file():
        print(f"    {W35_SOURCE} has no optimizer.pt: the gate needs a full random-router checkpoint")
        return False
    SRC_CFG, TGT_CFG = ARM_A10CR, ARM_A10C
    stamp = time.strftime('%Y%m%d_%H%M%S')
    base = Path(SAVE_DIR) / "pretrain" / "gate_w35"
    dest = base / f"w35_{stamp}"

    # ---- Part 1 ----
    rec = WS.make_copy(W35_SOURCE, SRC_CFG, TGT_CFG, dest)
    ck = dest / W35_SOURCE.name
    src_sd = torch.load(W35_SOURCE / "pytorch_model.bin", map_location="cpu", weights_only=True)
    new_sd = torch.load(ck / "pytorch_model.bin", map_location="cpu", weights_only=True)
    router = [k for k in new_sd if "mor_router" in k]
    same = set(new_sd) - set(router) == set(src_sd) and all(torch.equal(new_sd[k], src_sd[k]) for k in src_sd)
    tgt_fresh, _ = WS.build(TGT_CFG, rec["router_seed"])
    fresh_sd = tgt_fresh.state_dict()
    r_ok = bool(router) and all(torch.equal(new_sd[k], fresh_sd[k]) for k in router)
    print(f"    copy: {len(src_sd)} source tensors bit for bit, {len(router)} router tensors = the target's seeded init "
          f"= {same and r_ok}")
    src_model, _ = WS.build(SRC_CFG, 0)
    g_src, g_tgt = _trainer_groups(src_model), _trainer_groups(tgt_fresh)
    g_ok = g_src == WS.param_groups(src_model) and g_tgt == WS.param_groups(tgt_fresh)
    print(f"    the launcher's param groups = MoRTrainer.create_optimizer's, both models = {g_ok}")
    so = torch.load(W35_SOURCE / "optimizer.pt", map_location="cpu", weights_only=True)
    no = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=True)
    s_idx = {n: i for g, names in zip(so["param_groups"], g_src) for i, n in zip(g["params"], names)}
    n_idx = {n: i for g, names in zip(no["param_groups"], g_tgt) for i, n in zip(g["params"], names)}
    o_ok = all(set(so["state"][s_idx[n]]) == set(no["state"][n_idx[n]])
               and all(torch.equal(torch.as_tensor(so["state"][s_idx[n]][k]), torch.as_tensor(no["state"][n_idx[n]][k]))
                       for k in so["state"][s_idx[n]])
               for n in s_idx if s_idx[n] in so["state"])
    o_ok &= all(n_idx[n] not in no["state"] for n in n_idx if "mor_router" in n)
    o_ok &= all(a == b for a, b in zip([{k: v for k, v in g.items() if k != "params"} for g in so["param_groups"]],
                                       [{k: v for k, v in g.items() if k != "params"} for g in no["param_groups"]]))
    print(f"    optimizer: every shared parameter's Adam state is the source's (by name), the router has none, the "
          f"group settings are the source's = {o_ok}")

    ev = load_eval_dataset_from_config(_compose(TGT_CFG))
    pos = [0, len(ev) - 1]
    batch = {k: torch.stack([ev[p][k] for p in pos]) for k in ev[0]}
    batch.pop("modality_ids")
    batch.pop("labels")
    warm, _ = WS.build(TGT_CFG, 0)
    warm.load_state_dict(new_sd, strict=True)
    src_model.load_state_dict(src_sd, strict=True)
    warm.eval()
    src_model.eval()

    def logits(model, depth, random_router, gating, value=1.0):
        layer, inner = _w35_force(model, depth, random_router, value)
        old = layer.cfg.mor.token.gating
        layer.cfg.mor.token.gating = gating
        try:
            with torch.no_grad():
                return model(**batch).logits
        finally:
            layer.cfg.mor.token.gating = old
            if random_router:
                layer.rand_override = None
            else:
                layer.mor_router = inner

    f_ok, c1 = True, True
    for d in (1, 2, 3):
        a, b = logits(warm, d, False, "none"), logits(src_model, d, True, "none")
        f_ok &= torch.equal(a, b)
        # the random router's gate drawn at 0.75 (its mean) against the learned one's 1.0: the gate enters the forward
        aw, bw = logits(warm, d, False, "weighted"), logits(src_model, d, True, "weighted", value=0.75)
        c1 &= not torch.equal(aw, bw)
    print(f"    forced depths 1-3, gate unweighted: the copy's logits = the source's, bit for bit = {f_ok}")
    print(f"    control: weighted, with the random gate at 0.75 and the learned at 1.0, they differ = {c1}")
    try:
        WS.build(TGT_CFG, 0)[0].load_state_dict(src_sd, strict=True)
        c2 = False
    except RuntimeError:
        c2 = True
    print(f"    control: a strict load of the raw source into the learned model raises = {c2}")
    from torch.optim import AdamW
    groups = [{"params": [dict(warm.named_parameters())[n] for n in names]} for names in g_tgt]
    try:
        AdamW(groups, lr=1e-3).load_state_dict(so)
        c3 = False
    except ValueError:
        c3 = True
    print(f"    control: the raw source optimizer will not load into the learned model's = {c3}")

    def refused(label, fn):
        try:
            fn()
            r = False
        except (RuntimeError, ValueError):
            r = True
        print(f"    control: the launcher refuses {label} = {r}")
        return r
    learned_src = Path("/data/enric/runs/pretrain/phase3/mor10c_20261012_013533/checkpoint-1980")
    c4 = refused("a learned-router source", lambda: WS.make_copy(learned_src, SRC_CFG, TGT_CFG, base / f"w35_{stamp}_c4"))
    c5 = refused("a target that also changes the seed (A10c-s2)",
                 lambda: WS.make_copy(W35_SOURCE, SRC_CFG, "eo_terramesh/arm_a10cs2_mor", base / f"w35_{stamp}_c5"))
    c6 = refused("an existing destination", lambda: WS.make_copy(W35_SOURCE, SRC_CFG, TGT_CFG, dest))
    nopt = base / f"w35_{stamp}_nopt_src" / W35_SOURCE.name
    nopt.mkdir(parents=True)
    for f in W35_SOURCE.iterdir():
        if f.name != "optimizer.pt":
            os.symlink(f, nopt / f.name)
    c7 = refused("a source without optimizer.pt", lambda: WS.make_copy(nopt, SRC_CFG, TGT_CFG, base / f"w35_{stamp}_c7"))
    rec_ct = WS.make_copy(W35_SOURCE, SRC_CFG, "eo_terramesh/arm_a10cct18_mor", base / f"w35_{stamp}_ct")
    ct_state = CT.read_state(base / f"w35_{stamp}_ct" / W35_SOURCE.name, rec_ct["compute_target"])
    ct_ok = ct_state == CT.initial_state(rec_ct["compute_target"]) and rec_ct["global_step"] == 1980
    print(f"    with the compute target as target: compute_target.json holds the controller's start at step 1980 = {ct_ok}")
    del warm, src_model, tgt_fresh
    ok1 = same and r_ok and g_ok and o_ok and f_ok and c1 and c2 and c3 and c4 and c5 and c6 and c7 and ct_ok

    # ---- Part 2 ----
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    over = ["wandb=false", "stop_steps=1982", "eval_steps=100000", "save_steps=100000", "total_batch_size=8",
            "per_device_train_batch_size=4", "logging_steps=1", "dataloader_num_workers=0", "eval_on_start=false",
            "resume_from_checkpoint=true"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        over.append("precision=fp32")
    print(f"    pretrain.py on {'GPU ' + vis + ' (fp16)' if on_gpu else 'CPU (fp32)'}")

    def run(rel, cfg_name):
        root = base / rel
        rc, log = _pretrain(cfg_name, f"gate_w35/{rel}", over + [f"hydra.run.dir={root}/hydra"], env)
        (root / f"pretrain_{int(time.time())}.log").write_text(log)
        return rc, root, log

    # trainer_state.json restores eval/save cadence on resume: patch the copy's, as the replays do
    tsf = ck / "trainer_state.json"
    ts = json.loads(tsf.read_text())
    ts["save_steps"], ts["eval_steps"], ts["logging_steps"] = 100000, 100000, 1    # HF restores all three from here
    tsf.write_text(json.dumps(ts))
    if not on_gpu:
        # fp32 has no grad scaler, and HF's _load_scaler loads scaler.pt unconditionally (CLAUDE.md, the bf16 resume)
        (ck / "scaler.pt").rename(ck / "scaler.pt.fp16_set_aside")
    rc, root, log = run(dest.name, TGT_CFG)
    keys_ok = "missing_keys" not in log.lower().replace(" ", "_") and "unexpected" not in log.lower()
    f = root / "depth_shares.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if '"step"' in x] if f.is_file() else []
    steps = [r["step"] for r in rows]
    soft = all("soft" in r for r in rows) and bool(rows)
    st_end = root / "trainer_state.json"
    hist = json.loads(st_end.read_text())["log_history"] if st_end.is_file() else []
    lrs = [h["learning_rate"] for h in hist if h.get("step") in (1981, 1982) and "learning_rate" in h]
    lr_ok = len(lrs) == 2 and all(math.isclose(x, 0.003, rel_tol=1e-9) for x in lrs)
    r_ok2 = rc == 0 and steps == [1981, 1982] and soft and keys_ok and lr_ok
    print(f"    the copy resumes at 1980 (rc {rc}), no missing or unexpected key = {keys_ok}, updates {steps} with soft "
          f"sums = {soft}, learning rate {lrs} = {r_ok2}")
    raw = base / f"w35_{stamp}_raw"
    raw.mkdir(parents=True)
    shutil.copytree(W35_SOURCE, raw / W35_SOURCE.name)
    tsr = raw / W35_SOURCE.name / "trainer_state.json"
    t2 = json.loads(tsr.read_text())
    t2["save_steps"], t2["eval_steps"] = 100000, 100000
    tsr.write_text(json.dumps(t2))
    if not on_gpu:
        (raw / W35_SOURCE.name / "scaler.pt").rename(raw / W35_SOURCE.name / "scaler.pt.fp16_set_aside")
    rc_raw, _, log_raw = run(raw.name, TGT_CFG)
    # it must fail for the router's reason: the optimizer's groups do not fit the learned model
    c8 = rc_raw != 0 and "doesn't match the size of optimizer's group" in log_raw
    print(f"    control: the raw random-router copy does not resume as the learned arm (rc {rc_raw}; the optimizer's "
          f"groups do not fit) = {c8}")
    for p in base.glob(f"w35_{stamp}*"):
        shutil.rmtree(p, ignore_errors=True)
    return bool(ok1 and r_ok2 and c8)


def _nc_seq_ok(x) -> tuple:
    """(real length, every real id in the nc space, no Coords modality id, PAD 81,187 with label -100 behind it)."""
    from eo.data import eo_vocab_nc as N
    real = x["attention_mask"].bool()
    ids = x["input_ids"][real]
    specials = {i.bo_id for i in N.MODALITIES.values()} | {i.eo_id for i in N.MODALITIES.values()}
    in_space = bool((ids < N.TOTAL_VOCAB_SIZE - 1).all()) and all(
        int(v) in specials for v in ids[ids >= 81175])
    no_coords = not bool((x["modality_ids"] == 7).any())
    pad = x["input_ids"][~real]
    pad_ok = bool((pad == N.PAD_ID).all()) and bool((x["labels"][~real] == -100).all())
    return int(ids.numel()), in_space, no_coords, pad_ok


def w32_init_comparison_arms() -> bool:
    """The init comparison (Enric, 2026-11-14): B10c-tr-x10-NC (from scratch) and B10cL-tr-x10-NC (SmolLM-135M's
    body, two stages) differ from their references in exactly the intended keys; the nc vocabulary reaches the
    registry, the model and the data (81,188 ids, no Coords anywhere, image ids eo_vocab's); the 33,000-step
    schedule from scratch; the dense early evals and saves; the nc conversion. Each with a control that fails."""
    import torch
    from omegaconf import OmegaConf
    from transformers import TrainerControl, TrainerState
    from lm_dataset.load_dataset import load_eval_dataset_from_config
    from lm_dataset.modality_registry import assert_vocab_size, get_registry, vocab_layout
    from eo.data import eo_vocab as E, eo_vocab_nc as N
    from eo.train import clevr_init as CI
    from eo.train.fixed_eval import FixedEvalCallback, parse_steps

    ok = True
    # 1. Config diffs, and stage 1's budget is B10cL's stage 1's.
    for ref, child, keys in NC_INIT_DIFFS:
        diff = _arm_diff(_compose(ref), _compose(child))
        p_ok = diff == keys
        print(f"    {child.split('/')[1]} vs {ref.split('/')[1]}: differs in exactly {sorted(keys)} = {p_ok}")
        if not p_ok:
            print(f"      measured: {sorted(diff)}")
        ok &= p_ok
    f1, fl1 = _flat(_compose(ARM_B10CLTRXNC1)), _flat(_compose(ARM_B10CL1))
    b_ok = all(f1[k] == fl1[k] for k in BUDGET_DIFF_KEYS) and f1["pretrain_init.freeze_body"] is True
    print(f"    stage 1's budget is B10cL stage 1's ({', '.join(f'{k.split(chr(46))[-1]} {f1[k]}' for k in sorted(BUDGET_DIFF_KEYS))}) = {b_ok}")
    ok &= b_ok
    c_stray = all(_arm_diff(_compose(ref), _compose(child, ["learning_rate=0.001"])) != keys
                  for ref, child, keys in NC_INIT_DIFFS)
    print(f"    control: a stray learning_rate in each of the {len(NC_INIT_DIFFS)} overlays is caught = {c_stray}")

    # 2. The registry and the model.
    cfg = _compose(ARM_B10CTRXNC)
    r_ok = (vocab_layout(cfg) == "nc" and get_registry(cfg) is N and assert_vocab_size(cfg) == NC_ROWS
            and "Coords" not in get_registry(cfg).ID_TO_MODALITY.values())
    print(f"    registry: layout {vocab_layout(cfg)}, {get_registry(cfg).__name__}, vocab_size checked "
          f"{assert_vocab_size(cfg)}, modality ids {sorted(get_registry(cfg).ID_TO_MODALITY.values())} = {r_ok}")
    ok &= r_ok
    from eo.generate import conditional as G
    shapes = {}
    for arm in (ARM_B10CTRXNC, ARM_B10CLTRXNC1):
        m, _ = G.build_model(arm, None, device="cpu")
        shapes[arm] = (int(m.config.vocab_size), int(m.config.num_hidden_layers), int(m.config.hidden_size),
                       sum(p.numel() for p in m.parameters()),
                       m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr())
        del m
    m_ok = len(set(shapes.values())) == 1 and shapes[ARM_B10CTRXNC] == (NC_ROWS, 29, HIDDEN, 149_427_648, True)
    print(f"    model: vocab, layers, hidden, parameters, tied = {shapes[ARM_B10CTRXNC]} for both arms = {m_ok}")
    ok &= m_ok
    try:
        assert_vocab_size(_compose(ARM_B10CTRXNC, ["model_config.vocab_size=87556"])); c_vocab = False
    except ValueError:
        c_vocab = True
    bad = []
    for spec in (dict(dataset="clevr_multimodal", multimodal=dict(vocab="nc")),
                 dict(dataset="terramesh_multimodal", multimodal=dict(vocab="v2"))):
        try:
            vocab_layout(OmegaConf.create(spec)); bad.append(False)
        except ValueError:
            bad.append(True)
    # Since 2026-11-17 the temporal stage has an nc layout (eo/data/temporal_vocab_nc.py; verify_temporal Y25):
    # accepted there, through its own registry, and never through eo_vocab_nc's. So has BEN since 2026-11-30
    # (eo/data/ben_vocab_nc.py, A4 Step 4; verify_benv2_ft ZB6), which before was this control's first case.
    t_nc = OmegaConf.create(dict(dataset="terramesh_temporal", multimodal=dict(vocab="nc")))
    bad.append(vocab_layout(t_nc) == "nc" and get_registry(t_nc).__name__ == "eo.data.temporal_vocab_nc")
    b_nc = OmegaConf.create(dict(dataset="ben_multimodal", multimodal=dict(vocab="nc")))
    bad.append(vocab_layout(b_nc) == "nc" and get_registry(b_nc).__name__ == "eo.data.ben_vocab_nc")
    print(f"    control: vocab_size 87,556 with vocab nc is refused = {c_vocab}; nc for CLEVR and an unknown layout "
          f"are refused, and nc for the temporal stage and BEN resolves to temporal_vocab_nc and ben_vocab_nc = "
          f"{all(bad)}")

    # 3. The data, held out: nc ids, no Coords, and exactly B10c-NC's v1 sequences with BO/EO and PAD remapped.
    ev = load_eval_dataset_from_config(cfg)
    ev1 = load_eval_dataset_from_config(_compose(ARM_B10CNC))
    remap = {**{E.MODALITIES[k].bo_id: N.MODALITIES[k].bo_id for k in N.MODALITIES},
             **{E.MODALITIES[k].eo_id: N.MODALITIES[k].eo_id for k in N.MODALITIES}}
    pos = sorted(set(np.linspace(0, len(ev) - 1, 31).astype(int).tolist()))
    lens, all_ok, same = set(), True, 0
    for p in pos:
        x, y = ev[int(p)], ev1[int(p)]
        n, sp, nc_, pd_ = _nc_seq_ok(x)
        lens.add(n)
        all_ok &= sp and nc_ and pd_ and tuple(x["input_ids"].shape) == (990,)
        rx, ry = x["input_ids"][x["attention_mask"].bool()], y["input_ids"][y["attention_mask"].bool()]
        mapped = torch.tensor([remap.get(int(v), int(v)) for v in ry])
        same += int(torch.equal(mapped, rx) and torch.equal(x["modality_ids"][:n], y["modality_ids"][:n]))
    d_ok = all_ok and same == len(pos) and len(ev) == 4416 and max(lens) == 990
    print(f"    held out: {len(ev)} rows; {len(pos)} sampled sequences of {sorted(lens)} real tokens, every id in the "
          f"nc space, no Coords, PAD {N.PAD_ID} masked; {same} of {len(pos)} equal B10c-NC's v1 sequences with "
          f"BO/EO and PAD remapped = {d_ok}")
    ok &= d_ok
    y = ev1[int(pos[0])]
    _, sp1, _, pd1 = _nc_seq_ok(y)
    c_v1 = not (sp1 and pd1)
    try:
        load_eval_dataset_from_config(_compose(ARM_B10CTRXNC, [
            "multimodal.active_modalities=[S2L2A,S1GRD,S1RTC,DEM,NDVI,LULC,Coords]", "max_length=995"]))
        c_coords = False
    except KeyError:
        c_coords = True
    print(f"    control: B10c-NC's v1 sequences fail the nc test = {c_v1}; Coords in an nc arm's data is refused "
          f"= {c_coords}")

    # 4. The schedule from scratch: warmup 165, flat 3e-3 to 29,700, linear to 0 at 33,000.
    cx = _compose(ARM_B10CTRXNC)
    peak = float(_flat(cx)["learning_rate"])
    lr = _lr_schedule(cx, [82, 165, 3000, 29700, 29701, 31350, 33000])
    s_ok = (lr[82] < peak and all(abs(lr[k] - peak) < 1e-12 for k in (165, 3000, 29700)) and lr[29701] < peak
            and abs(lr[31350] - peak / 2) < 1e-9 * peak and lr[33000] < 1e-9 * peak + 1e-15)
    lr_b = _lr_schedule(_compose(ARM_B10CTR), [3000])
    c_sched = lr_b[3000] < peak - 1e-9
    print(f"    schedule: warmup to {peak:g} at 165, flat to 29,700, {lr[31350]:.3g} at 31,350, {lr[33000]:.3g} at "
          f"33,000 = {s_ok}; control: B10c-tr's schedule decays by 3,000 ({lr_b[3000]:.3g}) = {c_sched}")
    ok &= s_ok

    # 5. Dense early evals and saves; the callback fires at exactly the listed steps.
    fx = _flat(cx)
    evs, svs = parse_steps(fx["fixed_eval_steps"]), parse_steps(fx["fixed_save_steps"])
    every_eval = sorted(set(evs) | {s for s in range(165, 991, 165)})
    covered = set(svs) | {s for s in range(330, 33001, 330)}
    e_ok = (int(fx["eval_steps"]) == 165 and int(fx["save_steps"]) == 330 and 33000 % 330 == 0
            and all(s < 990 and s % 165 for s in evs) and all(s in covered for s in every_eval)
            and len(evs) == 16 and len(svs) == 19)
    cb = FixedEvalCallback(fx["fixed_eval_steps"])
    fired = []
    for s in range(1, 1200):
        st, ctl = TrainerState(), TrainerControl()
        st.global_step = s
        if cb.on_step_end(None, st, ctl).should_evaluate:
            fired.append(s)
    cb_ok = fired == evs
    print(f"    {len(evs)} extra evals before 990, none on the 165 cadence; every eval to 990 is also a save; "
          f"save divides 33,000 = {e_ok}; the callback fires at exactly those {len(fired)} steps = {cb_ok}")
    ok &= e_ok and cb_ok
    try:
        parse_steps("33,0,66"); c_parse = False
    except ValueError:
        c_parse = True
    print(f"    control: a step 0 in fixed_eval_steps is refused = {c_parse}; step 165 does not fire it = "
          f"{165 not in fired}")

    # 6. The nc conversion: verified at 81,188, recorded as nc; refused at eo_vocab's size.
    conv = Path(str(_compose(ARM_B10CLTRXNC1).pretrain_init.conversion))
    if (conv / "conversion.json").is_file():
        doc = CI.verify_conversion(conv, "smollm", NC_ROWS)
        import json as _json
        rec = _json.loads((conv / "conversion.json").read_text())
        v_ok = rec.get("vocab_layout") == "nc" and int(rec["vocab_size"]) == NC_ROWS
        try:
            CI.verify_conversion(conv, "smollm", EMBED_ROWS); c_conv = False
        except RuntimeError:
            c_conv = True
        print(f"    conversion {conv.parent.name}/{conv.name}: verified at {NC_ROWS} (sha {doc['weights_sha256'][:10]}), "
              f"layout {rec.get('vocab_layout')} = {v_ok}; control: refused at {EMBED_ROWS} = {c_conv}")
        ok &= v_ok and c_conv
    else:
        print(f"    conversion {conv} not found: the nc conversion (convert_smollm_init.py) is not on this machine")
        ok = False
    try:
        CI.read_block(OmegaConf.to_container(_compose(ARM_B10CLTRXNC).pretrain_init)); c_s2 = False
    except ValueError:
        c_s2 = True
    print(f"    control: stage 2 without from_stage1 is refused = {c_s2}")
    return bool(ok and c_stray and c_vocab and all(bad) and c_v1 and c_coords and c_sched and c_parse
                and 165 not in fired and c_s2)


def w33_nc_stages() -> bool:
    return _stages(INIT_FAMILIES["smollm_nc"])


def w38_no_stage1() -> bool:
    """B10cL0-tr-NC (Enric, 2026-11-18; A0.3): SmolLM-135M's body from step 0, no stage 1, 3,300 steps.

      1. The overlay differs from B10cL-tr-x10-NC's stage 2 in exactly from_stage1 and stop_steps, and from
         B10c-tr-x10-NC (random init) in the pretrain_init block and stop_steps; its block reads (freeze_body false,
         from_stage1 null) on stage 1's own conversion. CONTROL: a stray learning rate is caught.
      2. Its LR at every step to 3,300 is random init's (warmup 165, flat 3e-3, no decay), and 3,300 is a multiple
         of save_steps and eval_steps (HF saves only there). CONTROL: a naive 3,300-step run (num_train_steps 3,300)
         decays inside the window.
      3. Through pretrain.py (2 steps, batch 1, val tokens; CPU at fp32 unless one card is visible): the record has
         no from_stage1 and no handoff, loaded the conversion itself, trains all 149,427,648 parameters (the hook
         already refuses a load whose tensors differ from the file); after 2 steps every body tensor and the table
         moved, and the optimizer holds every tensor. CONTROL: the same command with the body frozen moves none of
         the body, so the 'body trains' check can fail.
    """
    import json
    import shutil
    import time
    import torch
    from omegaconf import OmegaConf
    from util.env import load_dotenv
    from eo.train import clevr_init as CI

    ok = True
    # 1. Config.
    pairs = ((ARM_B10CLTRXNC, {"pretrain_init.from_stage1", "stop_steps"}),
             (ARM_B10CTRXNC, PRETRAIN_INIT_KEYS | {"stop_steps"}))
    for ref, keys in pairs:
        diff = _arm_diff(_compose(ref), _compose(ARM_B10CL0TRXNC))
        p_ok = diff == keys
        print(f"    {ARM_B10CL0TRXNC.split('/')[1]} vs {ref.split('/')[1]}: differs in exactly {sorted(keys)} = {p_ok}")
        if not p_ok:
            print(f"      measured: {sorted(diff)}")
        ok &= p_ok
    c_stray = all(_arm_diff(_compose(ref), _compose(ARM_B10CL0TRXNC, ["learning_rate=0.001"])) != keys
                  for ref, keys in pairs)
    cfg = _compose(ARM_B10CL0TRXNC)
    plan = CI.read_block(OmegaConf.to_container(cfg.pretrain_init, resolve=True))
    conv1 = Path(str(_compose(ARM_B10CLTRXNC1).pretrain_init.conversion))
    f = _flat(cfg)
    b_ok = (plan["freeze_body"] is False and plan["from_stage1"] is None and plan["lora"] is None
            and plan["variant"] == "smollm" and plan["conversion"] == conv1
            and int(f["stop_steps"]) == B10CL0_STOP and int(f["num_train_steps"]) == 33000)
    print(f"    block: variant {plan['variant']}, freeze_body {plan['freeze_body']}, from_stage1 {plan['from_stage1']}, "
          f"stage 1's conversion ({conv1.parent.name}/{conv1.name}); stop {f['stop_steps']} of {f['num_train_steps']} "
          f"= {b_ok}")
    print(f"    control: a stray learning_rate is caught against both references = {c_stray}")
    ok &= b_ok

    # 2. Schedule over the window, and the stop meets a save and an eval.
    steps = list(range(0, B10CL0_STOP + 1, 15)) + [B10CL0_STOP]
    lr0, lrr = _lr_schedule(cfg, steps), _lr_schedule(_compose(ARM_B10CTRXNC), steps)
    peak = float(f["learning_rate"])
    s_ok = (all(abs(lr0[s] - lrr[s]) < 1e-15 for s in steps) and abs(lr0[B10CL0_STOP] - peak) < 1e-12
            and B10CL0_STOP % int(f["save_steps"]) == 0 and B10CL0_STOP % int(f["eval_steps"]) == 0)
    lrn = _lr_schedule(_compose(ARM_B10CL0TRXNC, ["num_train_steps=3300"]), [1650])
    c_naive = lrn[1650] < peak - 1e-9
    print(f"    LR at {len(steps)} steps in 0-{B10CL0_STOP} equals random init's, {lr0[B10CL0_STOP]:g} at the stop; "
          f"{B10CL0_STOP} divides by save {f['save_steps']} and eval {f['eval_steps']} = {s_ok}")
    print(f"    control: num_train_steps 3,300 decays inside the window ({lrn[1650]:.3g} at 1,650) = {c_naive}")
    ok &= s_ok

    # 3. Through pretrain.py.
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    common = ["wandb=false", "num_train_steps=2", "stop_steps=2", "num_warmup_steps=0",
              "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2", "eval_on_start=false",
              "eval_steps=1000", "fixed_eval_steps=null", "fixed_save_steps=null", "total_batch_size=1",
              "per_device_train_batch_size=1", "logging_steps=1", "dataloader_num_workers=0",
              "multimodal.split=val"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        common.append("precision=fp32")
    print(f"    device: {'GPU ' + vis if on_gpu else 'CPU (fp32; no single card visible)'}")
    rel = f"gate_w38/{time.strftime('%Y%m%d_%H%M%S')}"
    root = Path(SAVE_DIR) / "pretrain" / rel

    def run(name, extra):
        out = f"{rel}/{name}"
        rc, log = _pretrain(ARM_B10CL0TRXNC, out, common + [f"hydra.run.dir={root}/hydra/{name}"] + extra, env)
        (root / f"{name}.log").parent.mkdir(parents=True, exist_ok=True)
        (root / f"{name}.log").write_text(log)
        return rc, log, Path(SAVE_DIR) / "pretrain" / out

    CI.verify_conversion(plan["conversion"], "smollm", NC_ROWS)
    s0 = CI._state(plan["conversion"])
    body = [k for k in s0 if k not in CI.EMBED_KEYS]
    table = [k for k in s0 if k in CI.EMBED_KEYS]

    rc, log, d = run("no_stage1", [])
    ck = d / "checkpoint-2"
    if rc != 0 or not ck.is_dir():
        print(f"    run FAILED (exit {rc}); log {root / 'no_stage1.log'}")
        print("      " + "\n      ".join(log.strip().splitlines()[-8:]))
        return False
    rec = json.loads((d / CI.RECORD).read_text())
    sc = CI._state(ck)
    moved = sum(not torch.equal(sc[k], s0[k]) for k in body)
    t_moved = all(not torch.equal(sc[k], s0[k]) for k in table)
    n_opt = len(torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=True)["state"])
    losses = [h["loss"] for h in json.loads((ck / "trainer_state.json").read_text())["log_history"] if "loss" in h]
    r_ok = (rec["from_stage1"] is None and rec["handoff"] is None and rec["freeze_body"] is False
            and rec["loaded_from"] == str(plan["conversion"])
            and rec["trainable_params"] == rec["total_params"] == 149_427_648)
    m_ok = moved == len(body) and t_moved and n_opt == len(sc) and len(losses) == 2 and all(np.isfinite(losses))
    print(f"    record: from_stage1 {rec['from_stage1']}, handoff {rec['handoff']}, loaded from the conversion, "
          f"{rec['trainable_params']:,} of {rec['total_params']:,} trainable = {r_ok}")
    print(f"    after 2 steps: {moved} of {len(body)} body tensors and the table moved, {n_opt} optimizer tensors, "
          f"losses {[round(x, 3) for x in losses]} = {m_ok}")
    ok &= r_ok and m_ok

    # CONTROL: the same command with the body frozen.
    rc_b, log_b, d_b = run("frozen_control", ["pretrain_init.freeze_body=true"])
    ck_b = d_b / "checkpoint-2"
    if rc_b != 0 or not ck_b.is_dir():
        print(f"    control run FAILED (exit {rc_b}); log {root / 'frozen_control.log'}")
        return False
    sb = CI._state(ck_b)
    moved_b = sum(not torch.equal(sb[k], s0[k]) for k in body)
    c_frozen = moved_b == 0
    print(f"    control: with the body frozen {moved_b} of {len(body)} body tensors moved, so the check fails "
          f"= {c_frozen}")

    passed = bool(ok and c_stray and c_naive and c_frozen)
    if passed:
        shutil.rmtree(root)
    else:
        print(f"    (kept for inspection: {root})")
    return passed


def w30_drop_modalities() -> bool:
    """eval_checkpoint.py --drop-modalities (wave 1, A0.1): the check lives in eo/scripts/gate_drop_modalities.py,
    runnable alone; its docstring lists every part and control."""
    sys.path.insert(0, str(REPO / "eo/scripts"))
    import gate_drop_modalities
    return gate_drop_modalities.check()


def w36_nc_eval() -> bool:
    """The evaluation path on the nc layout (2026-11-15): the check lives in eo/scripts/gate_nc_eval.py,
    runnable alone; its docstring lists every part and control."""
    sys.path.insert(0, str(REPO / "eo/scripts"))
    import gate_nc_eval
    return gate_nc_eval.check()


def w29_wave1_arms() -> bool:
    """Wave 1 of the meeting of 2026-11-11: every new arm differs from each reference it is read
    against in exactly the intended keys; the 1 + 3 + 1 arms build a tied 3-layer block applied up
    to 3 times; the Coords-free arms' sequences are 990 tokens with no Coords id, in training and
    held out; and the train arms read TERRAMESH_TRAIN_TOK_ROOT (skipped, and said, without one)."""
    import os
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config

    ok = True
    for child, refs in WAVE1_DIFFS.items():
        for ref, keys in refs:
            diff = _arm_diff(_compose(ref), _compose(child))
            pair_ok = diff == keys
            print(f"    {child.split('/')[1]} vs {ref.split('/')[1]}: differs in exactly {sorted(keys)} = {pair_ok}")
            if not pair_ok:
                print(f"      measured: {sorted(diff)}")
            ok &= pair_ok
    for nc, parent in ((ARM_A10CNC, ARM_A10C), (ARM_B10CNC, ARM_B10C), (ARM_A10CB3TRNC, ARM_A10CB3TR),
                       (ARM_A10CB3TRS2NC, ARM_A10CB3TRS2), (ARM_A10CRB3TRNC, ARM_A10CRB3TR),
                       (ARM_A10CRB3TRS2NC, ARM_A10CRB3TRS2), (ARM_A10CRW384TRNC, ARM_A10CRW384TR),
                       (ARM_B10C5TRNC, ARM_B10C5TR)):
        act, pact = list(_compose(nc).multimodal.active_modalities), list(_compose(parent).multimodal.active_modalities)
        a_ok = act == WAVE1_NO_COORDS == [m for m in pact if m != "Coords"]
        print(f"    {nc.split('/')[1]}: active modalities are {parent.split('/')[1]}'s without Coords, in order = {a_ok}")
        ok &= a_ok

    ne_r, nr_r, bd_r, _ = _mor_geometry(ARM_A10CR)
    geo = {}
    for arm in (ARM_A10CRB3, ARM_A10CRB3TR):
        geo[arm] = _mor_geometry(arm)
        ne, nr, bd, tied = geo[arm]
        g_ok = (nr, bd, tied) == (3, 3, True) and (nr_r, bd_r) == (3, 9) and ne < ne_r
        print(f"    {arm.split('/')[1]}: {nr} x {bd} layers, all blocks tied {tied}, non-embedding "
              f"{ne / 1e6:.2f}M (A10cR {ne_r / 1e6:.2f}M, {nr_r} x {bd_r}) = {g_ok}")
        ok &= g_ok
    same_geo = geo[ARM_A10CRB3] == geo[ARM_A10CRB3TR]
    print(f"    the val and train 1 + 3 + 1 arms build the same model = {same_geo}")
    ok &= same_geo
    # B3's follow-ups: the learned 1 + 3 + 1 arms build the random one's tied 3 x 3 block (the router
    # aside), every random one the very same model as A10cR-b3-tr, every learned one A10c-b3-tr's
    # (Coords is data, not parameters: its vocabulary rows stay in the table).
    geo_l = _mor_geometry(ARM_A10CB3TR)
    for arm in (ARM_A10CB3TR, ARM_A10CB3TRS2, ARM_A10CRB3TRS2) + WAVE1_NC_TRAIN:
        ne, nr, bd, tied = _mor_geometry(arm)
        f_ok = (nr, bd, tied) == (3, 3, True) and ne < ne_r
        if arm in (ARM_A10CRB3TRS2, ARM_A10CRB3TRNC, ARM_A10CRB3TRS2NC):
            f_ok = f_ok and (ne, nr, bd, tied) == geo[ARM_A10CRB3TR]
        elif arm != ARM_A10CB3TR:
            f_ok = f_ok and (ne, nr, bd, tied) == geo_l
        print(f"    {arm.split('/')[1]}: {nr} x {bd} layers, all blocks tied {tied}, non-embedding "
              f"{ne / 1e6:.2f}M (A10cR-b3-tr {geo[ARM_A10CRB3TR][0] / 1e6:.2f}M) = {f_ok}")
        ok &= f_ok
    # B3's optional runs (2026-11-15): the width check builds A10cR's tied 3 x 9 block, at the 1 + 3 + 1
    # block's non-embedding parameters within WIDTH_MATCH_TOL, and its Coords twin the very same model; the
    # 5-layer vanilla and its twin hold exactly the 1 + 3 + 1 block's unique-layer parameters.
    ne_b3 = geo[ARM_A10CRB3TR][0]
    geo_w = _mor_geometry(ARM_A10CRW384TRNC)
    ne_w, nr_w, bd_w, tied_w = geo_w
    rel_w = ne_w / ne_b3 - 1
    w_ok = ((nr_w, bd_w, tied_w) == (3, 9, True) and abs(rel_w) <= WIDTH_MATCH_TOL
            and _mor_geometry(ARM_A10CRW384TR) == geo_w)
    print(f"    {ARM_A10CRW384TRNC.split('/')[1]} and its twin: {nr_w} x {bd_w} layers, all blocks tied {tied_w}, "
          f"non-embedding {ne_w / 1e6:.2f}M against the 1 + 3 + 1 block's {ne_b3 / 1e6:.2f}M ({rel_w:+.1%}, "
          f"band {WIDTH_MATCH_TOL:.1%}) = {w_ok}")
    ok &= w_ok
    ne_v, ne_vt = _model_stats(ARM_B10C5TRNC)[0], _model_stats(ARM_B10C5TR)[0]
    v_ok = ne_v == ne_vt == ne_b3
    print(f"    {ARM_B10C5TRNC.split('/')[1]} and its twin: non-embedding {ne_v / 1e6:.2f}M, the 1 + 3 + 1 block's "
          f"unique layers exactly = {v_ok}")
    ok &= v_ok
    # CONTROL: at A10cR-tr's width the same block holds 38.94 M, outside the band.
    ne_wc = _mor_geometry(ARM_A10CRW384TRNC, ["model_config.hidden_size=576", "model_config.intermediate_size=1536",
                                              "model_config.num_attention_heads=9",
                                              "model_config.num_key_value_heads=3"])[0]
    c_w = abs(ne_wc / ne_b3 - 1) > WIDTH_MATCH_TOL
    print(f"    control: the width check at width 576 holds {ne_wc / 1e6:.2f}M ({ne_wc / ne_b3 - 1:+.0%}), "
          f"caught = {c_w}")
    ok &= c_w

    # The Coords-free arms: the key reaches the data, held out and in training.
    for nc, parent in ((ARM_A10CNC, ARM_A10C), (ARM_B10CNC, ARM_B10C)):
        ev = load_eval_dataset_from_config(_compose(nc))
        pos = sorted(set(np.linspace(0, len(ev) - 1, 29).astype(int).tolist() + [len(ev) - 2, len(ev) - 1]))
        lens, n_coords = _coords_free(ev, pos)
        tr = load_dataset_from_config(_compose(nc))
        lens_t, n_coords_t = _coords_free(tr, np.linspace(0, len(tr) - 1, 16).astype(int))
        d_ok = lens == {990} and n_coords == 0 and lens_t == {990} and n_coords_t == 0 and len(ev) == 4416
        print(f"    {nc.split('/')[1]}: {len(pos)} held-out and 16 training sequences of {sorted(lens | lens_t)} "
              f"real tokens, {n_coords + n_coords_t} Coords ids = {d_ok}")
        ok &= d_ok
    # The Coords-free train arms, held out (their training sequences need a train root: below).
    for nc in WAVE1_NC_TRAIN + B3_OPT_NC_TRAIN:
        ev = load_eval_dataset_from_config(_compose(nc))
        lens, n_coords = _coords_free(ev, pos)
        d_ok = lens == {990} and n_coords == 0 and len(ev) == 4416
        print(f"    {nc.split('/')[1]}: {len(pos)} held-out sequences of {sorted(lens)} real tokens, "
              f"{n_coords} Coords ids = {d_ok}")
        ok &= d_ok
    # B3's optional runs are scored through their Coords twins with Coords dropped, as the cell's runs were
    # through arm_a10crb3_random: each twin's held-out sequences must be that arm's, token for token, so the
    # readings pair per token. CONTROL: the cell's seed-43 twin (arm_a10crb3trs2_random) differs.
    ev_cell = load_eval_dataset_from_config(_compose(ARM_A10CRB3))
    for twin in (ARM_A10CRW384TR, ARM_B10C5TR):
        ev_t = load_eval_dataset_from_config(_compose(twin))
        same = sum(bool(np.array_equal(np.asarray(ev_t[i]["input_ids"]), np.asarray(ev_cell[i]["input_ids"])))
                   for i in pos)
        p_ok = same == len(pos) and len(ev_t) == len(ev_cell)
        print(f"    {twin.split('/')[1]}: held-out sequences equal {ARM_A10CRB3.split('/')[1]}'s at "
              f"{same} of {len(pos)} rows = {p_ok}")
        ok &= p_ok
    ev_s2 = load_eval_dataset_from_config(_compose(ARM_A10CRB3TRS2))
    same_s2 = sum(bool(np.array_equal(np.asarray(ev_s2[i]["input_ids"]), np.asarray(ev_cell[i]["input_ids"])))
                  for i in pos)
    c_pair = same_s2 < len(pos)
    print(f"    control: the seed-43 twin's sequences equal it at {same_s2} of {len(pos)} rows, caught = {c_pair}")
    ok &= c_pair
    # CONTROL 1: the parent's sequences fail the same test (995 tokens, Coords present), and so do the
    # Coords follow-up's (A10c-b3-tr), held out.
    pl, pc = _coords_free(load_eval_dataset_from_config(_compose(ARM_A10C)), pos)
    pl3, pc3 = _coords_free(load_eval_dataset_from_config(_compose(ARM_A10CB3TR)), pos)
    c1 = pl == {995} and pc > 0 and pl3 == {995} and pc3 > 0
    print(f"    control: A10c's own sequences are {sorted(pl)} tokens with {pc} Coords ids, A10c-b3-tr's "
          f"{sorted(pl3)} with {pc3}, caught = {c1}")

    # The train arms: the split key reaches the data (as W16, with a train root when there is one).
    root = os.environ.get("TERRAMESH_TRAIN_TOK_ROOT")
    if root:
        import pandas as pd
        n_root = len(pd.read_parquet(Path(root) / "tok_index.parquet", columns=["row"]))
        for arm in (ARM_B10CTR, ARM_B10C11TR, ARM_A10CRTR, ARM_A10CTR, ARM_A10CRB3TR,
                    ARM_A10CB3TR, ARM_A10CB3TRS2, ARM_A10CRB3TRS2) + WAVE1_NC_TRAIN + B3_OPT_NC_TRAIN:
            cp = _compose(arm, ["++multimodal.allow_partial_train_root=true"])
            tr, ev = load_dataset_from_config(cp), load_eval_dataset_from_config(cp)
            t_ok = (Path(tr.root_dir) == Path(root) and len(tr) == n_root
                    and Path(ev.root_dir).name == "val_clean" and len(ev) == 4416
                    and tuple(tr[0]["input_ids"].shape) == (int(cp.max_length),))
            nc_note = ""
            if arm in WAVE1_NC_TRAIN + B3_OPT_NC_TRAIN:
                lens_t, n_coords_t = _coords_free(tr, np.linspace(0, len(tr) - 1, 16).astype(int))
                t_ok = t_ok and lens_t == {990} and n_coords_t == 0
                nc_note = f"; 16 training sequences of {sorted(lens_t)} real tokens, {n_coords_t} Coords ids"
            print(f"    {arm.split('/')[1]}: trains on {tr.root_dir} ({len(tr)} rows), evaluates on "
                  f"{Path(ev.root_dir).name}/ ({len(ev)} rows){nc_note} = {t_ok}")
            ok &= t_ok
        # CONTROL: the Coords follow-up's training sequences fail the Coords-free test.
        lc, cc = _coords_free(load_dataset_from_config(_compose(ARM_A10CB3TR, ["++multimodal.allow_partial_train_root=true"])),
                              np.linspace(0, n_root - 1, 16).astype(int))
        c_tr = lc == {995} and cc > 0
        print(f"    control: A10c-b3-tr's training sequences are {sorted(lc)} tokens with {cc} Coords ids, caught = {c_tr}")
        ok &= c_tr
        trv = load_dataset_from_config(_compose(ARM_B10CTR, ["multimodal.split=val"]))
        c0 = Path(trv.root_dir).name == "val_clean" and len(trv) == 84672
        print(f"    control: split val trains on val_clean's 84,672 rows instead   = {c0}")
        ok &= c0
    else:
        print("    train data half SKIPPED: TERRAMESH_TRAIN_TOK_ROOT is unset (no train root on this machine)")

    # A0.2's 10x extensions: the schedule holds the peak LR from the resume at 2970 to 29,700 and
    # decays over the last 3,300 steps; resumed from the 3,300-step run's scheduler state, the next
    # step is at the peak, not in the old decay. CONTROL: resumed into the 3,300-step schedule, it
    # decays (as the run would without the overlay).
    for x10, base_arm in ((ARM_B10CTRX, ARM_B10CTR), (ARM_B10C11TRX, ARM_B10C11TR)):
        cx, cb = _compose(x10), _compose(base_arm)
        peak = float(_flat(cx)["learning_rate"])
        lr = _lr_schedule(cx, [2970, 2971, 29699, 29700, 29701, 31350, 33000])
        f_ok = (all(abs(lr[k] - peak) < 1e-12 for k in (2970, 2971, 29699, 29700)) and lr[29701] < peak
                and abs(lr[31350] - peak / 2) < 1e-9 * peak and lr[33000] < 1e-9 * peak + 1e-15)
        r_on = _resumed_lr(cb, cx, at=2970, n=1)
        r_ctl = _resumed_lr(cb, cb, at=2970, n=1)
        x_ok = f_ok and abs(r_on - peak) < 1e-12 and r_ctl < peak - 1e-9
        print(f"    {x10.split('/')[1]}: LR {peak:g} flat over 2970-29700 = {f_ok} (31350: {lr[31350]:.3g}, "
              f"33000: {lr[33000]:.3g}); resumed from {base_arm.split('/')[1]}'s state at 2970, step 2971 "
              f"reads {r_on:.6g}; control, resumed into the 3,300-step schedule: {r_ctl:.6g} < peak = {x_ok}")
        ok &= x_ok
        cad = (int(_flat(cx)["eval_steps"]), int(_flat(cx)["save_steps"]))
        c_ok = cad == (330, 330) and 33000 % 330 == 0 and 29700 % 330 == 0
        print(f"    {x10.split('/')[1]}: eval / save every {cad[0]} / {cad[1]} (save divides 33,000 and 29,700) = {c_ok}")
        ok &= c_ok

    # CONTROL 2: a stray key in any new overlay is caught.
    c2 = all(_arm_diff(_compose(refs[0][0]), _compose(child, ["learning_rate=0.001"])) != refs[0][1]
             for child, refs in WAVE1_DIFFS.items())
    print(f"    control: a stray learning_rate in each of the {len(WAVE1_DIFFS)} overlays is caught = {c2}")
    # CONTROL 3: Nr 5 at 11 layers would make a 1-layer block, and the geometry test catches it.
    _, nr_c, bd_c, _ = _mor_geometry(ARM_A10CRB3, ["recursive.num_recursion=5"])
    c3 = (nr_c, bd_c) != (3, 3)
    print(f"    control: Nr 5 at 11 layers builds {nr_c} x {bd_c} layers, caught = {c3}")
    return bool(ok and c1 and c2 and c3)


def w18_forced_depth() -> bool:
    """TF.install_random_depth (the depth sweep) on an untrained A10cR, 2 held-out rows:
    every token is captured at the forced depth, 1..5 (4 and 5 above the trained 3);
    the pass-through hook is bit-identical to no hook (so is the cache it turns off);
    extending the block list leaves a trained depth bit-identical. Controls: adjacent
    depths must differ, and an untied block and a learned router are refused."""
    import copy
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    model, cfg = G.build_model(ARM_A10CR, None, device=dev)
    layer = find_mor_layers(model)[0]
    ds, _ = TF.eval_loader(cfg, num_workers=0)
    batch = torch.utils.data.default_collate([ds[i] for i in range(2)])
    batch.pop("modality_ids"); batch.pop("labels")
    inp = {k: v.to(dev) for k, v in batch.items()}
    cap = []
    h = layer.register_forward_hook(lambda m, i, o: cap.append(o.token_expert_indices.detach().cpu()))

    def fwd():
        torch.manual_seed(7)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            lg = model(**inp).logits.float()
        return lg[..., ::64].cpu(), cap[-1]

    try:
        base, d0 = fwd()
        TF.install_random_depth(model, None)
        pt, dpt = fwd()
        c_pass = torch.equal(pt, base) and torch.equal(dpt, d0)
        res, cap_ok = {}, True
        for d in range(1, 6):
            TF.install_random_depth(model, d)
            res[d], dd = fwd()
            cap_ok &= bool((dd == d - 1).all())
        TF.install_random_depth(model, 3, n_blocks=5)
        ext, dd = fwd()
        c_ext = torch.equal(ext, res[3]) and bool((dd == 2).all())
        c_diff = all(not torch.equal(res[a], res[a + 1]) for a in range(1, 5))
    finally:
        h.remove()
    print(f"    every token at the forced depth, 1..5 = {cap_ok}")
    print(f"    pass-through (cache off) == no hook, bitwise = {c_pass}")
    print(f"    depth 3 with the list extended to 5 == depth 3, bitwise = {c_ext}")
    print(f"    control: each depth differs from the next = {c_diff}")
    m2, _ = G.build_model(ARM_A10CR, None, device="cpu")
    find_mor_layers(m2)[0].block_list[2] = copy.deepcopy(find_mor_layers(m2)[0].block_list[2])
    try:
        TF.install_random_depth(m2, 4); c_tie = False
    except ValueError:
        c_tie = True
    m3, _ = G.build_model(ARM_A10C, None, device="cpu")
    try:
        TF.install_random_depth(m3, 2); c_router = False
    except ValueError:
        c_router = True
    print(f"    control: an untied block is refused = {c_tie}; a learned router is refused = {c_router}")
    return bool(cap_ok and c_pass and c_ext and c_diff and c_tie and c_router)


def w21_learned_depth() -> bool:
    """TF.install_learned_depth on an untrained A10c, 2 held-out rows: as routed with the blocks
    extended to 5 is bit-identical to no override; every token is captured at d = 1..5 (4, 5 above
    the trained 3); the gate on the forced depth is the router's own top probability; extending
    the block list leaves depth 3 bit-identical; d <= 3 equals the earlier install_override
    force<d>, bit for bit. Target scope (DepthOverride.only_mod), 2 target-last DEM rows at fp32:
    the positions predicting DEM are at d, every other position keeps the router's depth, and the
    context's logits stay those of the routed pass. Controls: adjacent depths differ; forcing every
    position moves the context; force4 without extended blocks and a random router are refused."""
    import torch
    from eo.data.eval_split import load_eval_rows, load_row_table
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def build():
        torch.manual_seed(42)
        m, c = G.build_model(ARM_A10C, None, device=dev)
        cap = []
        find_mor_layers(m)[0].register_forward_hook(
            lambda mod, i, o: cap.append(o.token_expert_indices.detach().cpu()))
        return m, c, cap

    def fwd(m, cap, batch, ov=None, fp16=True):
        b = dict(batch)
        mids = b.pop("modality_ids"); b.pop("labels")
        inp = {k: v.to(dev) for k, v in b.items()}
        if ov is not None:
            ov.mod_ids, ov.att = mids.to(dev), inp["attention_mask"]
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=fp16 and dev == "cuda"):
            lg = m(**inp).logits.float()
        return lg.cpu(), cap[-1].clone()

    model, cfg, cap = build()
    ds, _ = TF.eval_loader(cfg, num_workers=0)
    batch = torch.utils.data.default_collate([ds[i] for i in range(2)])
    base, d0 = fwd(model, cap, batch)
    ov = TF.install_learned_depth(model, None, n_blocks=5)
    pt, dpt = fwd(model, cap, batch, ov)
    c_pass = torch.equal(pt, base) and torch.equal(dpt, d0)
    gates = []
    gh = ov.register_forward_hook(lambda mod, i, o: gates.append((o.detach().float(), mod.last_top_prob)))
    res, cap_ok, gate_err = {}, True, 0.0
    for d in range(1, 6):
        TF.install_learned_depth(model, d)
        res[d], dd = fwd(model, cap, batch, ov)
        cap_ok &= bool((dd == d - 1).all())
        w2, top = gates[-1]
        gate_err = max(gate_err, float(((torch.softmax(w2, -1)[..., d - 1] - top).abs() / top).max()))
    gh.remove()
    TF.install_learned_depth(model, 3, n_blocks=5)
    ext, dd = fwd(model, cap, batch, ov)
    c_ext = torch.equal(ext, res[3]) and bool((dd == 2).all())
    c_diff = all(not torch.equal(res[a], res[a + 1]) for a in range(1, 5))
    m2, _, cap2 = build()
    c_old = True
    for d in (1, 2, 3):
        ov2 = TF.install_override(m2, f"force{d}")
        c_old &= torch.equal(fwd(m2, cap2, batch, ov2)[0], res[d])
    TF.install_override(m2, "force4")
    try:
        fwd(m2, cap2, batch, ov2); c_unext = False
    except ValueError:
        c_unext = True
    del m2
    print(f"    as routed, blocks extended to 5 == no override, bitwise = {c_pass}")
    print(f"    every token at the forced depth, 1..5 = {cap_ok}")
    print(f"    gate at the forced depth = the router's top probability (max rel. err {gate_err:.1e}) = {gate_err < 1e-3}")
    print(f"    depth 3 with the list extended to 5 == depth 3, bitwise = {c_ext}")
    print(f"    d = 1..3 == the earlier install_override force<d>, bitwise = {c_old}")
    print(f"    control: each depth differs from the next = {c_diff}")

    root = os.environ.get("TERRAMESH_TOK_ROOT", "/data/enric/data/TerraMesh/val")
    T = "DEM"; tid = TF.MODALITY_TO_ID[T]
    rows = TF.stratified_target_rows(ds, load_eval_rows(root_dir=root), load_row_table(root).corpus.values,
                                     T, 512)[:2]
    tl = TF.TargetLast(ds, rows, T)
    tb = torch.utils.data.default_collate([tl[i] for i in range(len(rows))])
    mids = tb["modality_ids"]
    pred = torch.zeros_like(mids, dtype=torch.bool)
    pred[:, :-1] = mids[:, 1:] == tid
    real = tb["attention_mask"].bool()
    ctx = real & (torch.arange(mids.shape[1]).unsqueeze(0) < pred.float().argmax(1, keepdim=True))
    TF.install_learned_depth(model, None)
    r_lg, r_d = fwd(model, cap, tb, ov, fp16=False)
    tol = 1e-4 * float(r_lg.abs().max())
    c_scope, worst = True, 0.0
    for d in (1, 5):
        TF.install_learned_depth(model, d)
        ov.only_mod = tid
        t_lg, t_d = fwd(model, cap, tb, ov, fp16=False)
        c_scope &= bool((t_d[pred] == d - 1).all()) and torch.equal(t_d[real & ~pred], r_d[real & ~pred])
        worst = max(worst, float((t_lg - r_lg).abs().amax(-1)[ctx].max()))
    ov.only_mod = None
    a_lg, _ = fwd(model, cap, tb, ov, fp16=False)
    moved = float((a_lg - r_lg).abs().amax(-1)[ctx].max())
    print(f"    target scope (DEM, d = 1, 5): its predicting positions at d, the rest as routed = {c_scope}")
    print(f"    target scope: context logits as routed, fp32 (max |diff| {worst:.1e} <= {tol:.1e}) = {worst <= tol}")
    print(f"    control: forcing every position moves the context (max |diff| {moved:.2f}) = {moved > 100 * tol}")
    m3, _ = G.build_model(ARM_A10CR, None, device="cpu")
    try:
        TF.install_learned_depth(m3, 2); c_rand = False
    except ValueError:
        c_rand = True
    print(f"    control: force4 without extended blocks is refused = {c_unext}; a random router is refused = {c_rand}")
    return bool(c_pass and cap_ok and gate_err < 1e-3 and c_ext and c_old and c_diff and c_scope
                and worst <= tol and moved > 100 * tol and c_unext and c_rand)


def w26_router_capture() -> bool:
    """capture_router (B0) on an untrained A10c, 6 held-out rows, batch 2, one card at fp16: the
    logits equal the router's output in a full pass bit for bit, and depth, gate, input_mod and
    label_mod equal run_pass's stored frame. Controls: another row order gives other logits; a
    random router and a DepthOverride-wrapped router are refused."""
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.routing.telemetry import capture_router, find_mor_layers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else None
    torch.manual_seed(42)
    model, cfg = G.build_model(ARM_A10C, None, device=dev)
    layer = find_mor_layers(model)[0]
    ds, _ = TF.eval_loader(cfg, num_workers=0)

    def dl(idx):
        return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, list(idx)), batch_size=2)

    cap = capture_router(model, dl(range(6)), device=dev, dtype=dt)
    ov = TF.install_override(model, "router")
    seen = []
    h = ov.inner.register_forward_hook(lambda m, i, o: seen.append(o.detach().float().cpu()))
    try:
        res = TF.run_pass(model, dl(range(6)), device=dev, override=ov, dtype=dt)
        c_wrapped = False
        try:
            capture_router(model, dl(range(2)), device=dev, dtype=dt)
        except ValueError:
            c_wrapped = True
    finally:
        h.remove()
        layer.mor_router = ov.inner
    tok = res["tokens"]
    full = torch.cat(seen)[:, :-1].numpy()
    gate = torch.softmax(torch.tensor(cap["logits"]), -1).amax(-1).half().numpy()
    c_log = bool(np.array_equal(cap["logits"], full))
    c_dep = bool(np.array_equal(cap["depth"], tok["depth"]))
    c_gate = bool(np.array_equal(gate, tok["gate"]))
    c_mod = bool(np.array_equal(cap["input_mod"], tok["input_mod"])
                 and np.array_equal(cap["label_mod"], tok["label_mod"]))
    other = capture_router(model, dl([1, 0, 3, 2, 5, 4]), device=dev, dtype=dt)
    c_diff = not np.array_equal(other["logits"], cap["logits"])
    m2, _ = G.build_model(ARM_A10CR, None, device="cpu")
    try:
        capture_router(m2, dl(range(2)), device="cpu", dtype=None); c_rand = False
    except ValueError:
        c_rand = True
    print(f"    logits == a full pass's, bitwise = {c_log}")
    print(f"    depth == run_pass's = {c_dep}; gate = {c_gate}; both modality frames = {c_mod}")
    print(f"    control: other rows differ = {c_diff}; random router refused = {c_rand}; "
          f"wrapped router refused = {c_wrapped}")
    return bool(c_log and c_dep and c_gate and c_mod and c_diff and c_rand and c_wrapped)


def w26s_routing_stats() -> bool:
    """eo/routing/stats.py on known answers (CPU): the exact permutation gives Spearman's two-sided
    5% critical values at n = 6 and 7 (0.886, 0.786); ties take average ranks; a bootstrap with one
    row per unit is the row bootstrap; clustered data widen an interval over groups, and shuffled
    groups do not; series_p gives one p; the lattice holds 51 and 381 tables. Controls: ranks that
    break ties by position miss the tied answer; a lattice with no constraint holds 243; an
    independent series is not significant."""
    from eo.routing import stats as S
    c_crit = abs(S.critical_rho(6) - 0.886) < 5e-4 and abs(S.critical_rho(7) - 0.786) < 5e-4
    p_id = S.exact_p([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    p_mid = S.exact_p([1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 6, 5])
    c_p = abs(p_id - 2 / 720) < 1e-12 and abs(p_mid - 0.0583) < 0.002
    tied = S.spearman([1, 1, 2], [1, 2, 3])
    naive = lambda x: np.argsort(np.argsort(x)).astype(float)      # noqa: E731
    c_tie_ctl = abs(np.corrcoef(naive([1, 1, 2]), naive([1, 2, 3]))[0, 1] - tied) > 0.1
    c_tie = abs(tied - np.sqrt(3) / 2) < 1e-9
    rng = np.random.default_rng(0)
    n, g = 4000, 200
    units = rng.integers(0, g, n)
    num = rng.normal(size=g)[units] + 0.2 * rng.normal(size=n)
    den = np.ones(n)
    e, lo, hi = S.ratio_boot(num, den, units, n_draws=1000)
    _, lo_r, hi_r = S.ratio_boot(num, den, None, n_draws=1000)
    _, lo_s, hi_s = S.ratio_boot(num, den, rng.permutation(units), n_draws=1000)
    W = S.boot_weights(n, 200, 3)
    c_row = bool(np.allclose(S.ratio_boot(num, den, np.arange(n), n_draws=200, seed=3)[1],
                             np.percentile((W @ num) / (W @ den), 2.5)))
    wide = (hi - lo) / (hi_r - lo_r)
    flat = (hi_s - lo_s) / (hi_r - lo_r)
    c_grp = wide > 3 and 0.8 < flat < 1.25
    A = rng.normal(size=(10, 6))
    rho_same, p_same = S.series_p(A, A)
    rho_ind, p_ind = S.series_p(A, rng.normal(size=(10, 6)))
    c_ser = abs(rho_same - 1) < 1e-9 and abs(p_same - 1 / 720) < 1e-12 and p_ind > 0.05   # no mirror permutation over a series
    c_lat = len(S.lattice([1, 2, 3], 5, 2)) == 51 and len(S.lattice([1, 2, 3, 4, 5], 5, 3)) == 381
    c_lat &= bool((S.lattice([1, 2, 3], 5, 2).sum(1) == 10).all())
    c_all = 3 ** 5 == 243 and len(S.lattice([1, 2, 3], 5, 2)) != 243
    print(f"    critical rho n=6 {S.critical_rho(6):.3f}, n=7 {S.critical_rho(7):.3f} = {c_crit}; "
          f"exact p {p_id:.4f}, {p_mid:.4f} = {c_p}")
    print(f"    ties {tied:.3f} = {c_tie}; control: position-broken ranks miss it = {c_tie_ctl}")
    print(f"    one unit per row is the row bootstrap = {c_row}; interval over groups {wide:.2f}x the "
          f"rows', shuffled groups {flat:.2f}x = {c_grp}")
    print(f"    series: same rho {rho_same:.2f} p {p_same:.4f}, independent rho {rho_ind:+.2f} "
          f"p {p_ind:.3f} = {c_ser}")
    print(f"    lattice 51 and 381 tables, exact = {c_lat}; control: unconstrained differs = {c_all}")
    return bool(c_crit and c_p and c_tie and c_tie_ctl and c_row and c_grp and c_ser and c_lat and c_all)


def _w28_rows():
    """The test table: a different row per modality, key 0 kept as routed."""
    from eo.data.eo_vocab import MODALITY_TO_ID
    rows = {"S2L2A": [0.6, 0.3, 0.1], "S1GRD": [0.1, 0.1, 0.8], "S1RTC": [0.2, 0.5, 0.3],
            "DEM": [0.0, 0.5, 0.5], "NDVI": [0.5, 0.0, 0.5], "LULC": [1 / 3, 1 / 3, 1 / 3],
            "Coords": [1.0, 0.0, 0.0]}
    mix = {MODALITY_TO_ID[k]: v for k, v in rows.items()}
    mix[0] = None
    return mix


def _w28_hist_ok(depth, keys, mix):
    """Each sampled key's depth shares within 4 standard errors of its row; zero rows never drawn."""
    ok, worst = True, 0.0
    for k, row in mix.items():
        if row is None:
            continue
        sel = keys == k
        n = int(sel.sum())
        if n == 0:
            continue
        for d, p in enumerate(row):
            share = float((depth[sel] == d).float().mean())
            if p == 0:
                ok &= share == 0
                continue
            z = abs(share - p) / max((p * (1 - p) / n) ** 0.5, 1e-12)
            worst = max(worst, z)
            ok &= z < 4
    return ok, worst


def w28s_depth_table() -> bool:
    """DepthOverride's `table` mode (B0 Step 5) on synthetic router logits, no model, CPU. A table
    one-hot at d on every key gives force<d>'s logits bit for bit; sampled rows reproduce their
    histogram within 4 standard errors and never draw a zero-probability depth; key 0, kept as
    routed, keeps the router's choice; the gate on the drawn depth is the router's top probability,
    or a gate table's value, and key 0 keeps the router's gate; one seed reproduces its draw.
    Controls: another seed draws differently; a permuted table moves the histograms; a table
    missing a modality, a row that is not a probability vector and a gate below 1/n are refused."""
    import torch
    from eo.eval import teacher_forced as TF
    g = torch.Generator().manual_seed(0)
    B, L, n = 16, 1048, 3
    W = torch.randn(B, L, n, generator=g) * 2

    class Inner(torch.nn.Module):
        def forward(self, x):
            return W.clone()

    mids = torch.randint(0, 8, (B, L), generator=g)
    keys = torch.zeros_like(mids)
    keys[:, :-1] = mids[:, 1:]
    a = torch.topk(torch.softmax(W, -1), 1, -1).indices.squeeze(-1)
    top = torch.softmax(W, -1).amax(-1)
    ov = TF.DepthOverride(Inner(), "router")
    ov.mod_ids = mids

    def run(mode, seed=0):
        ov.mode = mode
        ov.gen.manual_seed(seed)
        w2 = ov(torch.zeros(1))
        return w2, w2.argmax(-1)

    c_force = True
    for d in (1, 2, 3):
        ov.set_table({k: [float(j == d - 1) for j in range(n)] for k in range(8)})
        c_force &= torch.equal(run("table")[0], run(f"force{d}")[0])
    mix = _w28_rows()
    ov.set_table(mix)
    w2, dep = run("table")
    c_hist, worst = _w28_hist_ok(dep, keys, mix)
    c_key0 = torch.equal(dep[keys == 0], a[keys == 0])
    pg = torch.softmax(w2, -1).gather(-1, dep.unsqueeze(-1)).squeeze(-1)
    c_gate = float(((pg - top).abs() / top).max()) < 1e-3
    c_seed = torch.equal(run("table", 0)[1], dep)
    c_seed_ctl = not torch.equal(run("table", 1)[1], dep)
    gate = {k: [0.40 + 0.05 * k, 0.45 + 0.05 * k, 0.50 + 0.05 * k] for k in range(1, 8)}
    ov.set_table(mix, gate)
    w2g, depg = run("table")
    G = torch.tensor([[float("nan")] * 3] + [gate[k] for k in range(1, 8)])
    pgg = torch.softmax(w2g, -1).gather(-1, depg.unsqueeze(-1)).squeeze(-1)
    body = keys > 0
    want = G[keys, depg]
    c_gtab = float(((pgg[body] - want[body]).abs() / want[body]).max()) < 1e-3
    c_gkey0 = float(((pgg[~body] - top[~body]).abs() / top[~body]).max()) < 1e-3 and torch.equal(depg, dep)
    perm = {k: mix[1 + (k % 6)] if 1 <= k <= 6 else mix[k] for k in mix}
    ov.set_table(perm)
    _, depp = run("table")
    c_perm = not _w28_hist_ok(depp, keys, mix)[0]
    refused = 0
    for bad, bg in (({k: v for k, v in mix.items() if k != 3}, None),
                    ({**mix, 2: [0.5, 0.6, 0.1]}, None),
                    (mix, {1: [0.2, 0.5, 0.5]})):
        try:
            ov.set_table(bad, bg)
        except ValueError:
            refused += 1
    # `assign`: depths given in advance per row, in loader order, 0 = the router's choice
    c_asg = True
    for d in (1, 2, 3):
        ov.set_assignment(np.full((B, L), d))
        c_asg &= torch.equal(run("assign")[0], run(f"force{d}")[0])
    A = np.zeros((2 * B, L), np.int64)
    A[:B:2], A[1:B:2] = 1, 3                       # first call: even rows at depth 1, odd rows at depth 3
    A[B:] = 2                                       # second call: every row at depth 2
    ov.set_assignment(A)
    _, d1 = run("assign")
    _, d2 = run("assign")
    c_rows = bool((d1[0::2] == 0).all() and (d1[1::2] == 2).all() and (d2 == 1).all()) and ov.row_ptr == 2 * B
    ov.set_assignment(np.zeros((B, L), np.int64))
    c_zero = torch.equal(run("assign")[1], a)
    c_over = False
    try:
        run("assign")                               # the array's rows are used up
    except ValueError:
        c_over = True
    ov.set_assignment(np.full((B, L), 4))
    try:
        run("assign"); c_deep = False
    except ValueError:
        c_deep = True
    print(f"    one-hot table == force<d>, bitwise, d = 1..3 = {c_force}")
    print(f"    assign: all at d == force<d>, bitwise = {c_asg}; rows in loader order across calls = {c_rows}; "
          f"0 keeps the router's choice = {c_zero}")
    print(f"    assign controls: rows used up refused = {c_over}; a depth above the router's refused = {c_deep}")
    print(f"    sampled rows within 4 SE of their histogram (worst {worst:.1f} SE), zero rows never drawn = {c_hist}")
    print(f"    key 0 keeps the router's choice = {c_key0}; gate = the router's top probability = {c_gate}")
    print(f"    gate table: the drawn depth's gate = G (rel. err < 1e-3) = {c_gtab}; key 0 and depths unchanged = {c_gkey0}")
    print(f"    one seed reproduces its draw = {c_seed}; control: another seed differs = {c_seed_ctl}")
    print(f"    control: a permuted table misses the histograms = {c_perm}; refused (missing modality, "
          f"not a probability vector, gate < 1/n): {refused} of 3")
    return bool(c_force and c_hist and c_key0 and c_gate and c_gtab and c_gkey0 and c_seed and c_seed_ctl
                and c_perm and refused == 3 and c_asg and c_rows and c_zero and c_over and c_deep)


def w28_depth_table() -> bool:
    """DepthOverride's `table` mode through an untrained A10c, 4 held-out rows, one card at fp16 (CPU
    at fp32 without one). A table one-hot at d on every key gives force<d>'s logits and the captured
    depth bit for bit, d = 1, 2, 3; with key 0 kept as routed, the positions that predict no body
    token keep the router's depth and every other is at d; sampled rows reproduce their histogram in
    the depth the MoR layer captures; the gate on the drawn depth is the router's top probability.
    Controls: a permuted table moves the histogram and the logits; a table missing a modality is
    refused."""
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    model, cfg = G.build_model(ARM_A10C, None, device=dev)
    cap = []
    find_mor_layers(model)[0].register_forward_hook(
        lambda mod, i, o: cap.append(o.token_expert_indices.detach().cpu()))
    ds, _ = TF.eval_loader(cfg, num_workers=0)
    batch = torch.utils.data.default_collate([ds[i] for i in range(4)])
    mids = batch.pop("modality_ids"); batch.pop("labels")
    inp = {k: v.to(dev) for k, v in batch.items()}
    keys = torch.zeros_like(mids)
    keys[:, :-1] = mids[:, 1:]
    ov = TF.install_override(model, "router")

    def fwd(mode, seed=0):
        TF.install_override(model, mode, seed=seed)
        ov.mod_ids, ov.att = mids.to(dev), inp["attention_mask"]
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            lg = model(**inp).logits.float()
        return lg.cpu(), cap[-1].clone()

    r_lg, r_d = fwd("router")
    c_force = True
    for d in (1, 2, 3):
        ov.set_table({k: [float(j == d - 1) for j in range(3)] for k in range(8)})
        t_lg, t_d = fwd("table")
        f_lg, f_d = fwd(f"force{d}")
        c_force &= torch.equal(t_lg, f_lg) and torch.equal(t_d, f_d) and bool((t_d == d - 1).all())
    ov.set_table({k: (None if k == 0 else [0.0, 1.0, 0.0]) for k in range(8)})
    _, k_d = fwd("table")
    c_key0 = torch.equal(k_d[keys == 0], r_d[keys == 0]) and bool((k_d[keys > 0] == 1).all())
    mix = _w28_rows()
    ov.set_table(mix)
    gates = []
    gh = ov.register_forward_hook(lambda mod, i, o: gates.append((o.detach().float(), mod.last_top_prob)))
    s_lg, s_d = fwd("table")
    gh.remove()
    c_hist, worst = _w28_hist_ok(s_d, keys, mix)
    w2, topp = gates[-1]
    pg = torch.softmax(w2, -1).gather(-1, s_d.to(w2.device).long().unsqueeze(-1)).squeeze(-1)
    gate_err = float(((pg - topp).abs() / topp).max())
    perm = {k: mix[1 + (k % 6)] if 1 <= k <= 6 else mix[k] for k in mix}
    ov.set_table(perm)
    p_lg, p_d = fwd("table")
    c_perm = not _w28_hist_ok(p_d, keys, mix)[0] and not torch.equal(p_lg, s_lg)
    try:
        ov.set_table({k: v for k, v in mix.items() if k != 4}); c_missing = False
    except ValueError:
        c_missing = True
    # `assign` through the model: all at d == force<d>; per-row depths honoured (0 = as routed)
    c_asg = True
    for d in (1, 3):
        ov.set_assignment(np.full(tuple(mids.shape), d))
        a_lg, a_d = fwd("assign")
        f_lg, f_d = fwd(f"force{d}")
        c_asg &= torch.equal(a_lg, f_lg) and torch.equal(a_d, f_d)
    A = np.zeros(tuple(mids.shape), np.int64)
    A[0], A[1] = 1, 3
    ov.set_assignment(A)
    _, m_d = fwd("assign")
    c_rows = bool((m_d[0] == 0).all() and (m_d[1] == 2).all()) and torch.equal(m_d[2:], r_d[2:])
    print(f"    one-hot table == force<d>: logits and captured depth bitwise, d = 1..3 = {c_force}")
    print(f"    key 0 kept as routed: those positions at the router's depth, the rest at d = {c_key0}")
    print(f"    sampled rows within 4 SE in the captured depth (worst {worst:.1f} SE) = {c_hist}")
    print(f"    gate on the drawn depth = the router's top probability (max rel. err {gate_err:.1e}) = {gate_err < 1e-3}")
    print(f"    control: a permuted table moves the histogram and the logits = {c_perm}; "
          f"a table missing a modality is refused = {c_missing}")
    print(f"    assign: all at d == force<d>, logits and depth bitwise = {c_asg}; per-row depths honoured, "
          f"0 as routed = {c_rows}")
    return bool(c_force and c_key0 and c_hist and gate_err < 1e-3 and c_perm and c_missing and c_asg and c_rows)


def w27_random_target_scope() -> bool:
    """RandomDepthForce's target scope, own draw and table (B0 Step 6) on an untrained A10cR, 2 target-last
    DEM rows at fp32 (the card's precision is off: the context's logits are compared to 1e-4). With
    only_mod = DEM at d = 1, 2, 3: the positions predicting DEM are at d; every other position keeps its depth
    and its gate across d; the context's logits stay within 1e-4 of each other. The own-draw baseline has
    those same depths and gates. A table one-hot at d on every key gives force<d>'s logits and depth bit for
    bit; a table that keeps key 0 as drawn draws those positions as the own-draw pass does. Controls: forcing
    every position moves the context; a table missing a modality is refused; a learned router is refused
    (its target scope is DepthOverride's, which W21 checks)."""
    import torch
    from eo.data.eval_split import load_eval_rows, load_row_table
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.routing.telemetry import find_mor_layers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    model, cfg = G.build_model(ARM_A10CR, None, device=dev)
    cap = []
    find_mor_layers(model)[0].register_forward_hook(
        lambda mod, i, o: cap.append(o.token_expert_indices.detach().cpu()))
    ds, _ = TF.eval_loader(cfg, num_workers=0)
    root = os.environ.get("TERRAMESH_TOK_ROOT", "/data/enric/data/TerraMesh/val")
    T = "DEM"; tid = TF.MODALITY_TO_ID[T]
    rows = TF.stratified_target_rows(ds, load_eval_rows(root_dir=root), load_row_table(root).corpus.values,
                                     T, 512)[:2]
    tl = TF.TargetLast(ds, rows, T)
    tb = torch.utils.data.default_collate([tl[i] for i in range(len(rows))])
    mids = tb.pop("modality_ids"); tb.pop("labels")
    inp = {k: v.to(dev) for k, v in tb.items()}
    pred = torch.zeros_like(mids, dtype=torch.bool)
    pred[:, :-1] = mids[:, 1:] == tid
    real = tb["attention_mask"].bool()
    ctx = real & (torch.arange(mids.shape[1]).unsqueeze(0) < pred.float().argmax(1, keepdim=True))
    rest = real & ~pred

    def fwd(rf):
        rf.reseed(0)
        rf.mod_ids = mids.to(dev)
        with torch.no_grad():
            lg = model(**inp).logits.float()
        return lg.cpu(), cap[-1].clone(), rf.last_out.detach().float().amax(-1).cpu()

    res = {}
    for d in (1, 2, 3):
        rf = TF.install_random_depth(model, d)
        rf.only_mod = tid
        res[d] = fwd(rf)
    c_tgt = all(bool((res[d][1][pred] == d - 1).all()) for d in (1, 2, 3))
    c_rest = all(torch.equal(res[d][1][rest], res[1][1][rest]) and torch.equal(res[d][2][rest], res[1][2][rest])
                 for d in (2, 3))
    tol = 1e-4 * float(res[1][0].abs().max())
    worst = max(float((res[d][0] - res[1][0]).abs().amax(-1)[ctx].max()) for d in (2, 3))
    rf = TF.install_random_depth(model, None)
    rf.own_draw = True
    own = fwd(rf)
    c_own = torch.equal(own[1][rest], res[1][1][rest]) and torch.equal(own[2], res[1][2])
    rf = TF.install_random_depth(model, 3)
    a3 = fwd(rf)
    moved = float((a3[0] - res[3][0]).abs().amax(-1)[ctx].max())
    c_tab = True
    for d in (1, 2, 3):
        rf = TF.install_random_depth(model, None)
        rf.set_table({k: [float(j == d - 1) for j in range(3)] for k in range(8)})
        t_ = fwd(rf)
        f_ = fwd(TF.install_random_depth(model, d))
        c_tab &= torch.equal(t_[0], f_[0]) and torch.equal(t_[1], f_[1]) and torch.equal(t_[2], f_[2])
    rf = TF.install_random_depth(model, None)
    rf.set_table({k: (None if k == 0 else [0.0, 1.0, 0.0]) for k in range(8)})
    k0 = fwd(rf)
    keys = torch.zeros_like(mids)
    keys[:, :-1] = mids[:, 1:]
    z = real & (keys == 0)
    c_key0 = torch.equal(k0[1][z], own[1][z]) and bool((k0[1][real & (keys > 0)] == 1).all())
    try:
        TF.install_random_depth(model, None).set_table({k: [0.0, 1.0, 0.0] for k in range(7)}); c_missing = False
    except ValueError:
        c_missing = True
    m2, _ = G.build_model(ARM_A10C, None, device="cpu")
    try:
        TF.install_random_depth(m2, 2); c_learned = False
    except ValueError:
        c_learned = True
    print(f"    target scope (DEM, d = 1, 2, 3): its predicting positions at d = {c_tgt}; every other position "
          f"keeps its depth and gate across d = {c_rest}")
    print(f"    target scope: context logits across d, fp32 (max |diff| {worst:.1e} <= {tol:.1e}) = {worst <= tol}")
    print(f"    own draw: the same depths and gates as the target scope's other positions = {c_own}")
    print(f"    table one-hot at d == force<d>: logits, depth and gate bitwise, d = 1..3 = {c_tab}; "
          f"key 0 kept as drawn = {c_key0}")
    print(f"    control: forcing every position moves the context (max |diff| {moved:.2f}) = {moved > 100 * tol}")
    print(f"    control: a table missing a modality is refused = {c_missing}; a learned router is refused = {c_learned}")
    return bool(c_tgt and c_rest and worst <= tol and c_own and c_tab and c_key0 and moved > 100 * tol
                and c_missing and c_learned)


def w16_t360() -> bool:
    """T360 differs from B10c in exactly its size, data split and budget; it is 2 epochs of the
    train split at a 5% warmup and 10% decay; it builds at 314.64 M non-embedding parameters; and
    the split key reaches the data: train batches come from TERRAMESH_TRAIN_TOK_ROOT, held-out
    batches from val_clean's 4,416 rows. The data half needs a train root and is skipped (and
    says so) without one."""
    import os
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config

    diff = _arm_diff(_compose(ARM_B10C), _compose(ARM_T360))
    d_ok = diff == T360_DIFF_KEYS
    print(f"    {ARM_T360} vs {ARM_B10C}: differs in exactly the {len(T360_DIFF_KEYS)} intended keys = {d_ok}")
    if not d_ok:
        print(f"      measured extra {sorted(diff - T360_DIFF_KEYS)}, missing {sorted(T360_DIFF_KEYS - diff)}")
    c = _compose(ARM_T360)
    s_ok = _t360_schedule_ok(c)
    print(f"    {c.num_train_steps} steps x {c.total_batch_size} = "
          f"{c.num_train_steps * c.total_batch_size / N_TRAIN_ROWS:.5f} epochs, warmup {c.num_warmup_steps} "
          f"(5%), decay {c.lr_scheduler_kwargs.num_decay_steps} (10%), divides 2 GPUs = {s_ok}")
    ne, _ = _model_stats(ARM_T360)
    p_ok = abs(ne / T360_NONEMB - 1) < 1e-3
    print(f"    non-embedding {ne / 1e6:.2f} M (want {T360_NONEMB / 1e6:.2f} M) = {p_ok}")
    ok = d_ok and s_ok and p_ok

    root = os.environ.get("TERRAMESH_TRAIN_TOK_ROOT")
    if root:
        cp = _compose(ARM_T360, ["++multimodal.allow_partial_train_root=true"])
        tr, ev = load_dataset_from_config(cp), load_eval_dataset_from_config(cp)
        import pandas as pd
        n_root = len(pd.read_parquet(Path(root) / "tok_index.parquet", columns=["row"]))
        data_ok = (Path(tr.root_dir) == Path(root) and len(tr) == n_root
                   and Path(ev.root_dir).name == "val_clean" and len(ev) == 4416)
        x = tr[0]
        shape_ok = tuple(x["input_ids"].shape) == (int(cp.max_length),)
        print(f"    train reads {tr.root_dir} ({len(tr)} rows), eval reads {Path(ev.root_dir).name}/ "
              f"({len(ev)} rows), a train sequence is {tuple(x['input_ids'].shape)} = {data_ok and shape_ok}")
        # CONTROL: with split val the same config trains on val_clean's complement instead.
        cv = _compose(ARM_T360, ["multimodal.split=val"])
        trv = load_dataset_from_config(cv)
        c0 = Path(trv.root_dir).name == "val_clean" and len(trv) == 84672
        print(f"    control: split val trains on val_clean's 84,672 rows instead   = {c0}")
        ok &= data_ok and shape_ok and c0
    else:
        print("    data half SKIPPED: TERRAMESH_TRAIN_TOK_ROOT is unset (no train root on this machine)")

    # CONTROL 1: a stray key in the overlay must be caught.
    c1 = _arm_diff(_compose(ARM_B10C), _compose(ARM_T360, ["learning_rate=0.001"])) != T360_DIFF_KEYS
    print(f"    control: a stray learning_rate in T360 is caught          = {c1}")
    # CONTROL 2: the parameter check must reject a 31-layer model.
    ne31, _ = _model_stats(ARM_T360, ["model_config.num_hidden_layers=31"])
    c2 = abs(ne31 / T360_NONEMB - 1) >= 1e-3
    print(f"    control: 31 layers ({ne31 / 1e6:.2f} M) fails the parameter check = {c2}")
    # CONTROL 3: the schedule check must reject a warmup that is not 5%.
    c3 = not _t360_schedule_ok(_compose(ARM_T360, ["num_warmup_steps=1000"]))
    print(f"    control: a 1,000-step warmup fails the schedule check      = {c3}")
    return bool(ok and c1 and c2 and c3)


def _t360_schedule_ok(c) -> bool:
    """2 epochs of the train split, warmup 5%, decay 10%, batches that split over 2 GPUs."""
    steps, bs = int(c.num_train_steps), int(c.total_batch_size)
    return bool(int(c.stop_steps) == steps and abs(steps * bs / N_TRAIN_ROWS - 2) < 1e-3
                and int(c.num_warmup_steps) == round(0.05 * steps)
                and int(c.lr_scheduler_kwargs.num_decay_steps) == round(0.10 * steps)
                and bs % (int(c.per_device_train_batch_size) * 2) == 0
                and 4416 % (int(c.per_device_eval_batch_size) * 2) == 0)


def w19_clevr_init_arms() -> bool:
    return _init_arms(INIT_FAMILIES["clevr"])


def w22_smollm_init_arms() -> bool:
    return _init_arms(INIT_FAMILIES["smollm"])


def _init_arms(fam) -> bool:
    """A pretrained-init family's arms differ in exactly the intended keys, stage 1 is K = 330
    steps at a constant LR after a 5% warmup, and the block reaches the model. Built through the
    hook (eo/train/clevr_init.pretrain_init), the V and S stage-1 models have the same embedding
    table bit for bit, differ in every non-constant body tensor, and train the table alone.
    W19 runs it for CLEVR (B10cV/B10cS), W22 for SmolLM (B10cL/B10cLS), whose table must also
    be B10cV's bit for bit, and whose stage 1 must refuse the CLEVR variant."""
    import gc
    import torch
    from eo.generate import conditional as G
    from eo.train import clevr_init as CI
    from omegaconf import OmegaConf

    ok = True
    V, S, V1, S1 = fam["v"], fam["s"], fam["v1"], fam["s1"]
    for a, b, keys in fam["pairs"]:
        diff = _arm_diff(_compose(a), _compose(b))
        pair_ok = diff == keys
        print(f"    {b.split('/')[-1]} vs {a.split('/')[-1]}: differs in exactly the {len(keys)} intended keys = {pair_ok}")
        if not pair_ok:
            print(f"      measured extra {sorted(diff - keys)}, missing {sorted(keys - diff)}")
        ok &= pair_ok

    c1 = _compose(V1)
    lr = _lr_schedule(c1, range(STAGE1_K))
    warm = int(c1.num_warmup_steps)
    s_ok = (int(c1.num_train_steps) == int(c1.stop_steps) == STAGE1_K and warm == round(0.05 * STAGE1_K)
            and all(lr[s] == float(c1.learning_rate) for s in range(warm, STAGE1_K))
            and STAGE1_K % int(c1.save_steps) == 0 and int(c1.save_steps) % int(c1.eval_steps) == 0)
    print(f"    stage 1: {STAGE1_K} steps, warmup {warm}, then lr {c1.learning_rate} to the last step; "
          f"save {c1.save_steps}, eval {c1.eval_steps} = {s_ok}")
    stage2 = _compose(V)
    trap = OmegaConf.is_missing(stage2.pretrain_init, "from_stage1") and stage2.pretrain_init.get("from_stage1") is None
    print(f"    stage 2's from_stage1 is mandatory (???), and .get() would read it as None = {trap}")
    ok &= s_ok and trap

    built = {}
    for arm in (V1, S1):
        m, cfg = G.build_model(arm, None, device="cpu")
        rep = CI.pretrain_init(m, cfg)
        built[arm] = (m.state_dict(), rep, [n for n, p in m.named_parameters() if p.requires_grad])
        del m
    (sv, rv, tv), (ss, rs, ts) = built[V1], built[S1]
    print(f"    built through the hook: {rv['variant']} and {rs['variant']}")
    want = EMBED_ROWS * HIDDEN
    table = torch.equal(sv[CI.EMBED_KEY], ss[CI.EMBED_KEY])
    body = [k for k in sv if k not in CI.EMBED_KEYS]
    differ = [k for k in body if not torch.equal(sv[k], ss[k])]
    const = [k for k in body if k not in differ and sv[k].unique().numel() == 1]
    b_ok = len(differ) + len(const) == len(body) and len(differ) > 0
    t_ok = tv == ts == [CI.EMBED_KEY] and rv["trainable_params"] == rs["trainable_params"] == want
    print(f"    V and S stage-1 models: same table bit for bit = {table}; {len(differ)} body tensors differ, "
          f"{len(const)} constant ones equal (of {len(body)}) = {b_ok}")
    print(f"    only {CI.EMBED_KEY} trains, {want:,} parameters, in both = {t_ok}")
    ok &= table and b_ok and t_ok
    if fam["same_table_as"] is not None:
        m, cfg = G.build_model(fam["same_table_as"], None, device="cpu")
        CI.pretrain_init(m, cfg)
        same = torch.equal(m.state_dict()[CI.EMBED_KEY], sv[CI.EMBED_KEY])
        print(f"    the table is {fam['same_table_as'].split('/')[-1]}'s bit for bit = {same}")
        ok &= same
        del m
    del built, sv, ss
    gc.collect()

    # CONTROL 1: a stray key in the S overlay must be caught.
    c1_ = _arm_diff(_compose(V), _compose(S, ["seed=43"])) != BODY_INIT_KEYS
    print(f"    control: a stray seed in {S.split('_')[-2]} is caught = {c1_}")
    # CONTROL 2: the trainable check must reject a model whose body was not frozen.
    m, cfg = G.build_model(V1, None, device="cpu", overrides=["pretrain_init.freeze_body=false"])
    n_unfrozen = CI.pretrain_init(m, cfg)["trainable_params"]
    c2 = n_unfrozen != want
    print(f"    control: freeze_body=false trains {n_unfrozen:,} parameters, caught = {c2}")
    del m
    gc.collect()

    def refused(arm, overrides, model=True):
        mm, cc = (G.build_model(arm, None, device="cpu", overrides=overrides) if model
                  else (None, _compose(arm, overrides)))
        try:
            CI.pretrain_init(mm, cc)
            return False, "accepted"
        except (ValueError, RuntimeError) as e:
            return True, str(e).splitlines()[0][:80]
    # CONTROL 3: the V stage 1 pointed at the shuffled body (a swapped variant) is refused.
    c3, why3 = refused(V1, [f"pretrain_init.variant={fam['swapped']}"])
    # CONTROL 4: stage 2 with from_stage1 forgotten is refused, not run as "no stage 1".
    c4, why4 = refused(V, [], model=False)
    # CONTROL 5: the block on a recursive arm is refused.
    c5, why5 = refused(V1, ["recursive.enable=true", "mor.enable=true"], model=False)
    print(f"    control: variant swapped is refused = {c3} ({why3})")
    print(f"    control: stage 2 without from_stage1 is refused = {c4} ({why4})")
    print(f"    control: a recursive arm is refused = {c5} ({why5})")
    c6 = True
    if fam["foreign"] is not None:
        # CONTROL 6: this conversion under another source's variant is refused.
        c6, why6 = refused(V1, [f"pretrain_init.variant={fam['foreign']}"])
        print(f"    control: the {fam['foreign']} variant on this conversion is refused = {c6} ({why6})")
    return bool(ok and c1_ and c2 and c3 and c4 and c5 and c6)


def _pretrain(arm: str, out: str, overrides, env, timeout: int = 1800):
    """pretrain.py as train_eo.sh launches it (same config path and run-identity keys); (rc, log)."""
    import subprocess
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", arm,
           f"name={Path(out).name}", f"output_dir={out}", f"wandb_run_name={Path(out).name}", *overrides]
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def w20_clevr_stages() -> bool:
    return _stages(INIT_FAMILIES["clevr"])


def w23_smollm_stages() -> bool:
    return _stages(INIT_FAMILIES["smollm"])


def _stages(fam) -> bool:
    """Stage 1, the handoff and stage 2, end to end through pretrain.py (2 steps each, batch 1,
    no warmup). Stage 1 keeps the body bit for bit, trains the table, and its optimizer holds the
    table alone; the handoff accepts it; stage 2 starts from it and trains everything. Controls:
    the same stage 1 without the freeze moves the body, and the handoff refuses it by the record
    and, with the record doctored to claim a freeze, by the bitwise body comparison, in
    pretrain.py itself.

    On the one visible card when the gate is given exactly one (fp16, as the runs); otherwise on
    CPU at fp32, which tests the same freeze, optimizer and handoff code without the autocast."""
    import json
    import shutil
    import time
    import torch
    from util.env import load_dotenv
    from eo.train import clevr_init as CI
    # ⚠ Not paths.SAVE_DIR: it is fixed when `paths` is first imported, and an earlier check
    # may import it before .env is loaded, which makes it <repo>/results while pretrain.py
    # (which loads .env itself) writes under MOR_SAVE_DIR. Measured 2026-10-27.
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write 1-3 GB of checkpoints")
        return False

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    common = ["wandb=false", "num_train_steps=2", "stop_steps=2", "num_warmup_steps=0",
              "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2", "eval_on_start=false",
              "eval_steps=1000", "total_batch_size=1", "per_device_train_batch_size=1",
              "logging_steps=1", "dataloader_num_workers=0"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        common.append("precision=fp32")
    print(f"    device: {'GPU ' + vis + ' (fp16, as the runs)' if on_gpu else 'CPU (fp32; no single card visible)'}")
    rel = f"gate_w20/{time.strftime('%Y%m%d_%H%M%S')}"
    root = Path(SAVE_DIR) / "pretrain" / rel

    def run(name, arm, extra):
        out = f"{rel}/{name}"
        rc, log = _pretrain(arm, out, common + [f"hydra.run.dir={root}/hydra/{name}"] + fam_extra + extra, env)
        (root / f"{name}.log").parent.mkdir(parents=True, exist_ok=True)
        (root / f"{name}.log").write_text(log)
        return rc, log, Path(SAVE_DIR) / "pretrain" / out

    V, V1, variant = fam["v"], fam["v1"], fam["variant"]
    rows = int(fam.get("rows", EMBED_ROWS))            # the nc family's table is 81,188 rows
    fam_extra = list(fam.get("extra", []))
    rel += f"_{variant}"
    root = Path(SAVE_DIR) / "pretrain" / rel
    conv = Path(str(_compose(V1).pretrain_init.conversion))     # resolves ${oc.env:...}
    conv_doc = CI.verify_conversion(conv, variant, rows)
    s0 = CI._state(conv)
    body = [k for k in s0 if k not in CI.EMBED_KEYS]

    def opt_state(ck):
        st = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
        return [tuple(v["exp_avg"].shape) for v in st.values()]

    ok = True
    # Stage 1, frozen.
    rc_a, log_a, dir_a = run("stage1", V1, [])
    ck_a = dir_a / "checkpoint-2"
    if rc_a != 0 or not ck_a.is_dir():
        print(f"    stage 1 run FAILED (exit {rc_a}); log {root / 'stage1.log'}")
        print("      " + "\n      ".join(log_a.strip().splitlines()[-8:]))
        return False
    rec_a = json.loads((dir_a / CI.RECORD).read_text())
    ho = CI.check_handoff(ck_a, conv, variant, conv_doc)
    shapes = opt_state(ck_a)
    losses = [h["loss"] for h in json.loads((ck_a / "trainer_state.json").read_text())["log_history"] if "loss" in h]
    a_ok = (rec_a["trainable_params"] == rows * HIDDEN and shapes == [(rows, HIDDEN)]
            and ho["body_tensors_identical"] == len(body) and ho["table_max_abs_change"] > 0
            and len(losses) == 2 and all(np.isfinite(losses)))
    print(f"    stage 1: {rec_a['trainable_params']:,} trainable; optimizer state {shapes}; losses {losses}")
    print(f"    handoff accepts it: {ho['body_tensors_identical']} body tensors identical, table moved "
          f"(max {ho['table_max_abs_change']:.2g}, {ho['table_rows_changed']:,} rows) = {a_ok}")
    ok &= a_ok

    # CONTROL: the same stage 1 without the freeze moves the body; the handoff refuses it.
    rc_b, log_b, dir_b = run("stage1_unfrozen", V1, ["pretrain_init.freeze_body=false"])
    ck_b = dir_b / "checkpoint-2"
    if rc_b != 0 or not ck_b.is_dir():
        print(f"    control run FAILED (exit {rc_b}); log {root / 'stage1_unfrozen.log'}")
        return False
    sb = CI._state(ck_b)
    moved = sum(not torch.equal(sb[k], s0[k]) for k in body)
    try:
        CI.check_handoff(ck_b, conv, variant, conv_doc)
        c_rec = False
    except RuntimeError:
        c_rec = True
    rec_b = json.loads((dir_b / CI.RECORD).read_text())
    rec_b["freeze_body"] = True                        # doctored: claims the freeze
    (dir_b / CI.RECORD).write_text(json.dumps(rec_b))
    rc_d, log_d, _ = run("stage2_from_unfrozen", V, [f"pretrain_init.from_stage1={ck_b}"])
    c_body = rc_d != 0 and "the freeze did not hold" in log_d
    print(f"    control: without the freeze {moved} of {len(body)} body tensors moved = {moved > 0}")
    print(f"    control: the handoff refuses it by its record = {c_rec}; with the record doctored, "
          f"pretrain.py refuses it by the body (exit {rc_d}) = {c_body}")

    # Stage 2 from stage 1.
    rc_c, log_c, dir_c = run("stage2", V, [f"pretrain_init.from_stage1={ck_a}"])
    ck_c = dir_c / "checkpoint-2"
    if rc_c != 0 or not ck_c.is_dir():
        print(f"    stage 2 run FAILED (exit {rc_c}); log {root / 'stage2.log'}")
        print("      " + "\n      ".join(log_c.strip().splitlines()[-8:]))
        return False
    rec_c = json.loads((dir_c / CI.RECORD).read_text())
    sc = CI._state(ck_c)
    c_moved = sum(not torch.equal(sc[k], s0[k]) for k in body)
    n_opt = len(opt_state(ck_c))
    c_ok = (rec_c["from_stage1"] == str(ck_a) and rec_c["handoff"] is not None
            and rec_c["trainable_params"] == rec_c["total_params"] and n_opt == len(sc) and c_moved > 0)
    print(f"    stage 2: from {ck_a.parent.name}/{ck_a.name}, {rec_c['trainable_params']:,} of "
          f"{rec_c['total_params']:,} trainable, {n_opt} optimizer tensors, {c_moved} body tensors moved = {c_ok}")
    ok &= c_ok

    passed = bool(ok and moved > 0 and c_rec and c_body)
    if passed:
        shutil.rmtree(root)
    else:
        print(f"    (kept for inspection: {root})")
    return passed


def w25_smollm_lora() -> bool:
    """B10cL-LoRA (2026-10-29): rank-16 adapters on SmolLM's FROZEN body plus the table, from
    B10cL's own stage 1.

      1. The config differs from B10cL's in the lora block and the precision alone.
         CONTROL: a stray learning rate is caught.
      2. Built through the hook from B10cL's stage 1 it computes stage 1's function exactly
         (B = 0), and trains the table and 2 x 7 x 29 adapter tensors, nothing else.
         CONTROL: with B != 0 the logits move.
      3. Through pretrain.py (2 steps from the real stage 1, batch 1): the body (base weights and
         norms) is stage 1's bit for bit, the table and every B moved, the optimizer holds the
         trainable tensors alone. A resume to step 4 continues it with no missing or unexpected
         key, and the body still has not moved. The checkpoint reloads STRICTLY through
         G.build_model, tensor for tensor. CONTROLS: B10cL's full fine-tune from the same stage 1
         moves the body (so the bitwise comparison can fail); an unwrapped model's strict load
         of the LoRA checkpoint is refused (the silent partial load G.build_model must avoid).
    At fp32: on the one visible card when given exactly one, else on CPU. bf16 needs an A100
    (HF refuses it below Ampere), which the RCP smoke covers.
    """
    import gc
    import json
    import shutil
    import time
    import torch
    from util.env import load_dotenv
    from eo.finetune.init import strict_load
    from eo.generate import conditional as G
    from eo.train import clevr_init as CI

    if not (B10CL_STAGE1 / "trainer_state.json").is_file():
        print(f"    {B10CL_STAGE1} missing: copy B10cL's stage 1 from RCP")
        return False
    s1_over = [f"pretrain_init.from_stage1={B10CL_STAGE1}"]

    # 1. The config.
    diff = _arm_diff(_compose(ARM_B10CL), _compose(ARM_B10CLORA))
    d_ok = diff == LORA_DIFF_KEYS
    print(f"    {ARM_B10CLORA.split('/')[-1]} vs {ARM_B10CL.split('/')[-1]}: differs in exactly "
          f"{sorted(LORA_DIFF_KEYS)} = {d_ok}" + ("" if d_ok else f" (measured {sorted(diff)})"))
    c_stray = _arm_diff(_compose(ARM_B10CL), _compose(ARM_B10CLORA, ["learning_rate=0.001"])) != LORA_DIFF_KEYS
    print(f"    control: a stray learning_rate is caught = {c_stray}")
    lc = _compose(ARM_B10CLORA).pretrain_init.lora
    l_ok = int(lc.r) == LORA_R and float(lc.alpha) == LORA_ALPHA
    print(f"    lora r {lc.r}, alpha {lc.alpha} = {l_ok}")

    # 2. Through the hook, on CPU.
    torch.manual_seed(0)
    ids = torch.randint(0, EMBED_ROWS - 1, (2, 96))
    m, cfg = G.build_model(ARM_B10CLORA, None, device="cpu", overrides=s1_over)
    rep = CI.pretrain_init(m, cfg)
    n_layers = int(m.config.num_hidden_layers)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    lr_ = rep["lora_report"]
    want_tr = EMBED_ROWS * HIDDEN + lr_["per_layer_adapter_params"] * n_layers
    t_ok = (rep["lora"] == {"r": LORA_R, "alpha": LORA_ALPHA} and rep["trainable_params"] == want_tr
            and len(names) == 1 + 2 * LORA_TARGETS * n_layers and lr_["wrap_sites"] == LORA_TARGETS * n_layers)
    print(f"    through the hook: {rep['trainable_params']:,} trainable (table {EMBED_ROWS * HIDDEN:,} + "
          f"{n_layers} x {lr_['per_layer_adapter_params']:,} adapter) in {len(names)} tensors, "
          f"{lr_['wrap_sites']} projections wrapped = {t_ok}")
    ref, rcfg = G.build_model(ARM_B10CL, None, device="cpu", overrides=s1_over)
    CI.pretrain_init(ref, rcfg)
    with torch.no_grad():
        a, b = m(input_ids=ids).logits, ref(input_ids=ids).logits
        f_ok = torch.equal(a, b)
        for mod in m.modules():
            if hasattr(mod, "lora_B"):
                mod.lora_B.normal_(0, 1e-3)
        c_b = not torch.equal(m(input_ids=ids).logits, b)
    print(f"    at init it is stage 1's model: logits equal bit for bit = {f_ok}")
    print(f"    control: with B ~ N(0, 1e-3) the logits move = {c_b}")
    del m, ref
    gc.collect()

    # 3. Through pretrain.py.
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    on_gpu = vis.strip() != "" and "," not in vis
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    common = ["wandb=false", "num_warmup_steps=0", "lr_scheduler_kwargs.num_decay_steps=0",
              "save_steps=2", "eval_on_start=false", "eval_steps=1000", "total_batch_size=1",
              "per_device_train_batch_size=1", "logging_steps=1", "dataloader_num_workers=0",
              "precision=fp32"]
    if not on_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"    device: {('GPU ' + vis) if on_gpu else 'CPU'} at fp32")
    rel = f"gate_w25/{time.strftime('%Y%m%d_%H%M%S')}"
    root = Path(SAVE_DIR) / "pretrain" / rel

    def run(name, arm, extra, steps=2, out_name=None):
        out = f"{rel}/{out_name or name}"
        rc, log = _pretrain(arm, out, common + [f"num_train_steps={steps}", f"stop_steps={steps}",
                                                f"hydra.run.dir={root}/hydra/{name}"] + s1_over + extra, env)
        (root / f"{name}.log").parent.mkdir(parents=True, exist_ok=True)
        (root / f"{name}.log").write_text(log)
        return rc, log, Path(SAVE_DIR) / "pretrain" / out

    s1 = CI._state(B10CL_STAGE1)
    body = [k for k in s1 if k not in CI.EMBED_KEYS]

    def as_stage1(k):           # a LoRA checkpoint's frozen key -> stage 1's
        return k.replace(".base.weight", ".weight")

    def unmoved(state):
        frozen = [k for k in state if k not in CI.EMBED_KEYS and not k.endswith((".lora_A", ".lora_B"))]
        same = [k for k in frozen if torch.equal(state[k], s1[as_stage1(k)])]
        return len(same), len(frozen)

    def tail(log):
        return "      " + "\n      ".join(log.strip().splitlines()[-8:])

    rc, log, d_l = run("lora", ARM_B10CLORA, [])
    ck = d_l / "checkpoint-2"
    if rc != 0 or not ck.is_dir():
        print(f"    LoRA run FAILED (exit {rc}); log {root / 'lora.log'}")
        print(tail(log))
        return False
    st = CI._state(ck)
    rec = json.loads((d_l / CI.RECORD).read_text())
    n_same, n_frozen = unmoved(st)
    bs = [k for k in st if k.endswith(".lora_B")]
    b_moved = sum(bool(st[k].abs().max() > 0) for k in bs)
    table_moved = not torch.equal(st[CI.EMBED_KEY], s1[CI.EMBED_KEY])
    opt = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
    losses = [h["loss"] for h in json.loads((ck / "trainer_state.json").read_text())["log_history"] if "loss" in h]
    r_ok = (rec["lora"] == {"r": LORA_R, "alpha": LORA_ALPHA} and rec["trainable_params"] == want_tr
            and n_same == n_frozen == len(body) and b_moved == len(bs) == LORA_TARGETS * n_layers
            and table_moved and len(opt) == len(names) and len(losses) == 2 and all(np.isfinite(losses)))
    print(f"    2 steps: body {n_same} of {n_frozen} tensors stage 1's bit for bit (of {len(body)}); "
          f"table moved {table_moved}; {b_moved} of {len(bs)} B moved; optimizer {len(opt)} tensors; "
          f"losses {[round(x, 4) for x in losses]} = {r_ok}")

    m2, _ = G.build_model(ARM_B10CLORA, str(ck), device="cpu", overrides=s1_over)
    sd = m2.state_dict()
    re_ok = all(torch.equal(sd[k], v) for k, v in st.items())
    print(f"    G.build_model reloads it strictly, {len(st)} tensors equal = {re_ok}")
    del m2, sd
    plain, _ = G.build_model(ARM_B10CL, None, device="cpu", overrides=s1_over)
    try:
        strict_load(plain, ck)
        c_strict = False
    except RuntimeError:
        c_strict = True
    print(f"    control: a strict load into an unwrapped model is refused = {c_strict}")
    del plain
    gc.collect()

    mtime2 = (ck / "model.safetensors").stat().st_mtime_ns     # a fresh 4-step run would rewrite it
    rc_r, log_r, _ = run("lora_resume", ARM_B10CLORA, ["resume_from_checkpoint=true"], steps=4, out_name="lora")
    ck4 = d_l / "checkpoint-4"
    if rc_r != 0 or not ck4.is_dir():
        print(f"    resume FAILED (exit {rc_r}); log {root / 'lora_resume.log'}")
        print(tail(log_r))
        return False
    # HF's load warning names lm_head.weight on every tied resume (vanilla included); anything else
    # missing or unexpected is a partial load. "Continuing from global step" is logged below the
    # default verbosity, so continuation is read off the trainer state: checkpoint-4 carries
    # checkpoint-2's two losses unchanged, then two more, and checkpoint-2 itself was not rewritten.
    keys_warn = [ln for ln in log_r.splitlines() if ("missing key" in ln.lower() or "unexpected key" in ln.lower())
                 and ln.strip() != "There were missing keys in the checkpoint model loaded: ['lm_head.weight']."]
    hist4 = [h["loss"] for h in json.loads((ck4 / "trainer_state.json").read_text())["log_history"] if "loss" in h]
    cont = (len(hist4) == 4 and hist4[:2] == losses and all(np.isfinite(hist4))
            and (ck / "model.safetensors").stat().st_mtime_ns == mtime2)
    n4, f4 = unmoved(CI._state(ck4))
    rs_ok = cont and not keys_warn and n4 == f4 == len(body)
    print(f"    resume to 4: continued from step 2 (losses {[round(x, 4) for x in hist4]}) = {cont}; other key "
          f"warnings {keys_warn[:2]}; body {n4} of {f4} still stage 1's = {rs_ok}")

    rc_f, log_f, d_f = run("full", ARM_B10CL, [])
    if rc_f != 0 or not (d_f / "checkpoint-2").is_dir():
        print(f"    control run FAILED (exit {rc_f}); log {root / 'full.log'}")
        print(tail(log_f))
        return False
    nf, ff = unmoved(CI._state(d_f / "checkpoint-2"))
    c_full = nf < ff
    print(f"    control: B10cL's full fine-tune moves {ff - nf} of {ff} body tensors = {c_full}")

    passed = bool(d_ok and c_stray and l_ok and t_ok and f_ok and c_b and r_ok and re_ok and c_strict
                  and rs_ok and c_full)
    if passed:
        shutil.rmtree(root)
    else:
        print(f"    (kept for inspection: {root})")
    return passed


#: The last commit whose per-modality accumulators were reset with `x -= x`: W24's control.
_STICKY_RESET_COMMIT = "dadcf81"


def w24_per_modality_reset() -> bool:
    """A non-finite per-modality CE marks the interval it falls in, not the rest of the run.

    ⚠ B10cL, 2026-10-28: one stage-1 batch overflowed under fp16 (the grad scaler skipped that
    step), and every per-modality curve read nan from then on, through stage 2, while `loss` and
    `eval_loss` stayed finite. The accumulators were reset with `x -= x`, and nan - nan is nan.
    The mixin runs here on a stub trainer: interval 1 carries a nan batch, interval 2 none, on the
    train and the eval axis. CONTROLS: the same mixin at _STICKY_RESET_COMMIT stays nan in interval
    2; a nan batch in interval 2 shows as nan (the check can see one).
    """
    import subprocess
    import types

    import torch

    from util.trainer_pt import PerModalityLossMixin

    src = subprocess.run(["git", "show", f"{_STICKY_RESET_COMMIT}:util/trainer_pt.py"], cwd=str(REPO),
                         capture_output=True, text=True, check=True).stdout
    old = types.ModuleType("trainer_pt_sticky_reset")
    old.__file__ = str(REPO / "util" / "trainer_pt.py")
    exec(compile(src, f"{_STICKY_RESET_COMMIT}:util/trainer_pt.py", "exec"), old.__dict__)

    nan = float("nan")

    def run(mixin, tr2, ev2):
        class Base:
            def log(self, logs, start_time=None):
                self.logged.append(dict(logs))

            def evaluate(self, *a, **k):
                for ce in self.eval_batches:
                    self._accumulate_per_modality(ce, evaluating=True)
                return {}

        class Stub(mixin, Base):
            def __init__(self):
                self.logged, self.id_to_modality = [], {1: "S2L2A", 2: "DEM"}
                z = lambda: {n: torch.tensor(0.0) for n in self.id_to_modality.values()}  # noqa: E731
                self.modality_tr_loss, self.modality_tr_count = z(), z()
                self.modality_ev_loss, self.modality_ev_count = z(), z()

            def _nested_gather(self, t):
                return t

        t, out = Stub(), {}
        for i, s2 in ((1, nan), (2, tr2)):
            t._accumulate_per_modality({"S2L2A": torch.tensor(s2), "DEM": torch.tensor(2.0)}, evaluating=False)
            t.log({"loss": 1.0})
            out[f"train{i}"] = t.logged[-1]["loss_S2L2A"]
        for i, s2 in ((1, nan), (2, ev2)):
            t.eval_batches = [{"S2L2A": torch.tensor(s2), "DEM": torch.tensor(2.0)},
                              {"S2L2A": torch.tensor(1.0), "DEM": torch.tensor(4.0)}]
            m = t.evaluate()
            out[f"eval{i}"], out[f"eval{i}_DEM"] = m["eval_loss_S2L2A"], m["eval_loss_DEM"]
        return out

    fin = lambda x: bool(np.isfinite(x))  # noqa: E731
    now = run(PerModalityLossMixin, 3.0, 3.0)
    ok = (not fin(now["train1"]) and now["train2"] == 3.0 and not fin(now["eval1"])
          and now["eval2"] == 2.0 and now["eval1_DEM"] == now["eval2_DEM"] == 3.0)
    print(f"    nan batch in interval 1, none in 2: train {now['train1']} -> {now['train2']}, "
          f"eval {now['eval1']} -> {now['eval2']} (DEM {now['eval2_DEM']}) = {ok}")
    was = run(old.PerModalityLossMixin, 3.0, 3.0)
    c_old = not fin(was["train2"]) and not fin(was["eval2"])
    print(f"    control: the reset at {_STICKY_RESET_COMMIT} stays nan in interval 2 "
          f"(train {was['train2']}, eval {was['eval2']}) = {c_old}")
    both = run(PerModalityLossMixin, nan, nan)
    c_nan = not fin(both["train2"]) and not fin(both["eval2"])
    print(f"    control: a nan batch in interval 2 shows as nan = {c_nan}")
    return bool(ok and c_old and c_nan)



W37_OVERLAYS = {   # B1 Step 8's table overlays: name -> (parent, gate, seed, rows kind)
    "arm_a10crb3trnct2_random": ("arm_a10crb3trnc_random", "draw", 0, "d2"),
    "arm_a10crb3trnct2g1_random": ("arm_a10crb3trnc_random", "one", 0, "d2"),
    "arm_a10crb3trs2nct2_random": ("arm_a10crb3trs2nc_random", "draw", 0, "d2"),
    "arm_a10crb3trs2nct2g1_random": ("arm_a10crb3trs2nc_random", "one", 0, "d2"),
    "arm_a10crb3trnctu_random": ("arm_a10crb3trnc_random", "draw", 0, "uniform"),
    "arm_a10crb3trnctu1_random": ("arm_a10crb3trnc_random", "draw", 1, "uniform"),
}


def w37s_depth_table() -> bool:
    """W37's CPU part, no model (B1 Step 8, 2026-11-18; eo/train/depth_table.py): the overlays, the parser's refusals,
    the slot key, the draw and the resume records.

    (a) The six table overlays (uniform depth 2 at both gates on both backbones, the no-op pair) read as written and
    differ from their parents in mor.token.depth_table alone. Controls: the parser refuses a missing slot, an extra
    slot, a row not summing to 1, a negative entry, a row of the wrong length, an unknown gate and a non-integer seed;
    config_problems names a learned router, Coords among the active modalities and the max-depth warm-up.
    (b) The slot key is the label frame: position t carries the slot of token t + 1, S1GRD and S1RTC one slot, -1 at
    BO, EO, padding and the last position. Controls: a Coords position raises; the key read in the input frame differs.
    (c) The draw: one-hot rows give their depth everywhere; over 2^20 positions a uniform row's and a (0.2, 0.8, 0)
    row's frequencies lie within 5 sigma (depth 3 never drawn from the second); slot -1 takes depth Nr; the depths
    equal an independent inverse CDF (searchsorted) of the same seeded uniforms, bit for bit; one seed repeats.
    Controls: another seed draws otherwise; a permuted table moves the depths.
    (d) draw_seed is deterministic, and distinct over training steps, micro-batches, ranks and evaluation batches.
    (e) The resume records: a checkpoint's depth_table.json of this table resumes; one of another table, a table
    run's checkpoint under no table, and a random-router checkpoint under a table without transplant.json are
    refused; transplant.json of this table starts it, of another table is refused."""
    import tempfile
    import torch
    from eo.data import eo_vocab
    from eo.train import depth_table as DT
    from eo.train import warm_start as WS
    ok = True
    # ---- (a) ----
    d2 = [0.0, 1.0, 0.0]
    third = [0.3333333333333333, 0.3333333333333333, 0.3333333333333334]
    a_ok = True
    for name, (parent, gate, seed, kind) in W37_OVERLAYS.items():
        cfg, par = _compose(f"eo_terramesh/{name}"), _compose(f"eo_terramesh/{parent}")
        t = DT.read_block(cfg)
        want = d2 if kind == "d2" else third
        diff = WS.config_diff(par, cfg)
        good = (t["gate"] == gate and t["seed"] == seed and all(t["rows"][s] == want for s in DT.SLOTS)
                and bool(diff) and all(k.startswith("mor.token.depth_table.") for k in diff)
                and DT.read_block(par) is None and DT.config_problems(cfg) == [])
        a_ok &= good
    print(f"    the six overlays read as written and differ from their parents in the table alone = {a_ok}")
    base = {"dataset": "terramesh_multimodal", "recursive": {"num_recursion": 3},
            "multimodal": {"active_modalities": ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC"]},
            "mor": {"enable": True, "type": "token", "rand_router": True,
                    "token": {"depth_table": {"rows": {s: list(third) for s in DT.SLOTS}, "gate": "draw", "seed": 0}}}}

    def mutated(fn):
        c = copy.deepcopy(base)
        fn(c)
        return c

    tbl = lambda c: c["mor"]["token"]["depth_table"]  # noqa: E731
    bad = {"a missing slot": lambda c: tbl(c)["rows"].pop("LULC"),
           "an extra slot": lambda c: tbl(c)["rows"].__setitem__("Coords", list(d2)),
           "a row summing to 0.9": lambda c: tbl(c)["rows"].__setitem__("DEM", [0.3, 0.3, 0.3]),
           "a negative entry": lambda c: tbl(c)["rows"].__setitem__("DEM", [-0.1, 1.1, 0.0]),
           "a row of length 2": lambda c: tbl(c)["rows"].__setitem__("DEM", [0.5, 0.5]),
           "an unknown gate": lambda c: tbl(c).__setitem__("gate", "soft"),
           "a float seed": lambda c: tbl(c).__setitem__("seed", 1.5),
           "a bool seed": lambda c: tbl(c).__setitem__("seed", True),
           "a missing key": lambda c: tbl(c).pop("seed")}
    refused = []
    for why, fn in bad.items():
        try:
            DT.read_block(mutated(fn))
        except ValueError:
            refused.append(why)
    pos_ok = DT.read_block(base) is not None and DT.config_problems(base) == []
    probs = {"a learned router": lambda c: c["mor"].__setitem__("rand_router", False),
             "Coords active": lambda c: c["multimodal"]["active_modalities"].append("Coords"),
             "the max-depth warm-up": lambda c: c["mor"]["token"].__setitem__("bal_warmup_step", 5)}
    named = [why for why, fn in probs.items() if DT.config_problems(mutated(fn))]
    c_ok = len(refused) == len(bad) and len(named) == len(probs) and pos_ok
    print(f"    controls: the parser refuses {len(refused)}/{len(bad)} broken blocks, config_problems names "
          f"{len(named)}/{len(probs)} unfit runs, and the plain block passes = {c_ok}")
    ok &= a_ok and c_ok
    # ---- (b) ----
    m = eo_vocab.MODALITY_TO_ID
    mids = torch.tensor([[0, m["S2L2A"], m["S2L2A"], m["S1GRD"], m["S1RTC"], m["DEM"], m["NDVI"], m["LULC"], 0, 0]])
    key = DT.slot_key(mids)
    k_ok = key.tolist() == [[0, 0, 1, 1, 2, 3, 4, -1, -1, -1]]
    try:
        DT.slot_key(torch.tensor([[0, m["S2L2A"], m["Coords"], 0]]))
        kc1 = False
    except ValueError:
        kc1 = True
    inframe = DT.slot_key(torch.cat([mids[:, :1], mids], 1))[:, :-1]      # position t keyed by its own token t
    kc2 = not torch.equal(inframe, key)
    print(f"    slot key in the label frame, S1 one slot, -1 at BO/EO/padding/last = {k_ok}; controls: Coords raises = "
          f"{kc1}, the input-frame key differs = {kc2}")
    ok &= k_ok and kc1 and kc2
    # ---- (c) ----
    rows = {"S2L2A": [0.0, 1.0, 0.0], "S1": [1.0, 0.0, 0.0], "DEM": [0.0, 0.0, 1.0], "NDVI": [0.2, 0.8, 0.0],
            "LULC": list(third)}
    t = {"rows": rows, "gate": "draw", "seed": 0, "n": 3}
    cdf = DT.cdf(t)
    shape = (1024, 1024)
    res = {}
    for s_idx, sname in enumerate(DT.SLOTS):
        res[sname] = DT.draw_depths(torch.full(shape, s_idx, dtype=torch.long), 12345, cdf)
    neg = DT.draw_depths(torch.full(shape, -1, dtype=torch.long), 12345, cdf)
    n = shape[0] * shape[1]
    sig = lambda p: 5 * (p * (1 - p) / n) ** 0.5  # noqa: E731
    f_l = torch.bincount(res["LULC"].flatten(), minlength=3).double() / n
    f_n = torch.bincount(res["NDVI"].flatten(), minlength=3).double() / n
    one_hot = bool((res["S2L2A"] == 1).all() and (res["S1"] == 0).all() and (res["DEM"] == 2).all())
    freq = (all(abs(float(f_l[i]) - 1 / 3) < sig(1 / 3) for i in range(3)) and abs(float(f_n[0]) - 0.2) < sig(0.2)
            and float(f_n[2]) == 0.0)
    u = torch.rand(shape, generator=torch.Generator(device="cpu").manual_seed(12345), dtype=torch.float64)
    indep = all(torch.equal(res[s], torch.searchsorted(cdf[i].contiguous(), u, right=True).clamp_max(2))
                for i, s in enumerate(DT.SLOTS))
    again = torch.equal(DT.draw_depths(torch.full(shape, 4, dtype=torch.long), 12345, cdf), res["LULC"])
    other = float((DT.draw_depths(torch.full(shape, 4, dtype=torch.long), 54321, cdf) != res["LULC"]).double().mean())
    perm = dict(rows, NDVI=rows["LULC"], LULC=rows["NDVI"])
    moved = not torch.equal(DT.draw_depths(torch.full(shape, 3, dtype=torch.long), 12345,
                                           DT.cdf({"rows": perm, "gate": "draw", "seed": 0, "n": 3})), res["NDVI"])
    d_ok = one_hot and freq and bool((neg == 2).all()) and indep and again
    print(f"    the draw: one-hot rows exact = {one_hot}; frequencies within 5 sigma over 2^20 (uniform "
          f"{[round(float(x), 4) for x in f_l]}, (0.2, 0.8, 0) {[round(float(x), 4) for x in f_n]}) = {freq}; slot -1 at "
          f"depth 3 = {bool((neg == 2).all())}; equal to an independent inverse CDF = {indep}; one seed repeats = {again}")
    dc = other > 0.5 and moved
    print(f"    controls: another seed changes {other:.3f} of a uniform row's depths, a permuted table moves NDVI's = {dc}")
    ok &= d_ok and dc
    # ---- (d) ----
    seeds = [DT.draw_seed(0, "train", st, mi, rk) for st in range(100) for mi in range(16) for rk in range(2)]
    seeds += [DT.draw_seed(0, "eval", bi, rk) for bi in range(100) for rk in range(2)]
    s_ok = len(set(seeds)) == len(seeds) and DT.draw_seed(0, "train", 5, 1, 0) == DT.draw_seed(0, "train", 5, 1, 0) \
        and DT.draw_seed(0, "eval", 3, 0) != DT.draw_seed(1, "eval", 3, 0)
    print(f"    draw_seed: deterministic, {len(seeds)} forwards all distinct, another table seed differs = {s_ok}")
    ok &= s_ok
    # ---- (e) ----
    t2 = DT.read_block(_compose("eo_terramesh/arm_a10crb3trnct2_random"))
    tu = DT.read_block(_compose("eo_terramesh/arm_a10crb3trnctu_random"))
    root = Path(tempfile.mkdtemp(prefix="w37_"))
    ck1, ck2, ck3 = root / "checkpoint-2", root / "checkpoint-4", root / "checkpoint-6"
    DT.write_record(ck1, t2, 2, "W37")
    ck2.mkdir()
    ck3.mkdir()
    (ck3 / DT.TRANSPLANT).write_text(json.dumps({"version": 1, "table": DT.identity(t2)}))
    r_ok = DT.resume_problem(ck1, t2) is None and DT.resume_problem(ck2, None) is None and DT.resume_problem(ck3, t2) is None
    rc = [DT.resume_problem(ck1, tu), DT.resume_problem(ck1, None), DT.resume_problem(ck2, t2), DT.resume_problem(ck3, tu)]
    rc_ok = all(rc)
    print(f"    resume records: this table's record, a plain checkpoint under no table and this table's transplant "
          f"record resume = {r_ok}; controls: another table's, a table run under no table, a plain checkpoint under a "
          f"table and another table's transplant are refused = {rc_ok} ({sum(bool(x) for x in rc)}/4)")
    ok &= r_ok and rc_ok
    return bool(ok)



def w37_depth_table() -> bool:
    """W37, with the model (B1 Step 8, 2026-11-18; eo/train/depth_table.py, eo/train/transplant.py).

    Part 1 in process (CPU, fp32; the cell's random-router model, untrained, seed 0; two held-out rows): a table
    model's forward without its key raises, and so does one with an evaluation rand_override installed. Under uniform
    depth 2 with the random router's gate, every body position takes depth 2 and every other position depth 3, each
    exit's gate is the top of the layer's three uniforms, and the logits equal, bit for bit, B0 Step 5's table path
    (RandomDepthForce.set_table: one-hot rows, key 0 at depth 3) on the same weights and uniforms. Under gate one every
    exit's gate is exactly 1. Controls: gate one's logits differ from that path, and so do the uniform table's.
    Part 2 through pretrain.py (CPU, fp32): the cell's random-router config trains 2 updates and saves; the launcher
    copies its checkpoint-2 bit for bit with transplant.json; the copy resumes under uniform depth 2 for 2 updates, with
    every body class at depth 2 and delimiters and padding at 3 in each update's depth shares, and checkpoint-4 carries
    depth_table.json naming the table. Preflight's depth-table check passes the copy and the resumed run under their
    table. Controls: the launcher refuses an existing destination, a learned target, a source without optimizer.pt and
    a table run's checkpoint; preflight refuses the resumed run under the no-op table and under no table, the copy
    under the no-op table, and the plain checkpoint-2 under a table."""
    import shutil
    import time
    import torch
    from eo.data import eo_vocab
    from eo.eval import teacher_forced as TF
    from eo.routing.telemetry import find_mor_layers
    from eo.train import depth_table as DT
    from eo.train import transplant as TP
    from eo.train import warm_start as WS
    from eo.train.preflight import PreflightContext, check_depth_table
    from lm_dataset.load_dataset import load_eval_dataset_from_config
    from util.env import load_dotenv
    PLAIN, T2, T2G1, TU = ("eo_terramesh/arm_a10crb3trnc_random", "eo_terramesh/arm_a10crb3trnct2_random",
                           "eo_terramesh/arm_a10crb3trnct2g1_random", "eo_terramesh/arm_a10crb3trnctu_random")
    ok = True
    # ---- Part 1 ----
    ev = load_eval_dataset_from_config(_compose(T2))
    pos = [0, len(ev) - 1]
    batch = {k: torch.stack([ev[p][k] for p in pos]) for k in ev[0]}
    mids = batch.pop("modality_ids")
    labels = batch.pop("labels")
    plain, _ = WS.build(PLAIN, 0)
    sd = plain.state_dict()
    models = {}
    for name in (T2, T2G1, TU):
        mdl, _ = WS.build(name, 0)
        mdl.load_state_dict(sd, strict=True)
        models[name] = mdl
    for mdl in [plain, *models.values()]:
        mdl.eval()
        mdl.config.use_cache = False
    lay = lambda mdl: find_mor_layers(mdl)[0]  # noqa: E731
    SEED = 1234
    key = DT.slot_key(mids)
    exp = torch.where(key >= 0, torch.ones_like(key), torch.full_like(key, 2))

    def fwd(mdl, keyed=True):
        L = lay(mdl)
        if keyed:
            L.eo_table_slot, L.eo_table_seed = key, DT.draw_seed(0, "eval", 0, 0)
        torch.manual_seed(SEED)
        try:
            with torch.no_grad():
                return mdl(**batch).logits
        finally:
            L.eo_table_slot = L.eo_table_seed = None

    try:
        fwd(models[T2], keyed=False)
        r1 = False
    except RuntimeError:
        r1 = True
    TF.install_random_depth(models[T2], 2, seed=SEED)
    try:
        fwd(models[T2])
        r2 = False
    except RuntimeError:
        r2 = True
    lay(models[T2]).rand_override = None
    print(f"    a table model's forward without its key raises = {r1}; with an evaluation rand_override = {r2}")
    ok &= r1 and r2

    def captured(mdl):
        L, rec = lay(mdl), {}
        orig = L._eo_table_draw

        def cap(r):
            o = orig(r)
            rec["r"], rec["o"] = r.detach().clone(), o.detach().clone()
            return o
        L._eo_table_draw = cap
        h = L.register_forward_hook(lambda m, i, out: rec.__setitem__("d", out.token_expert_indices.detach().clone()))
        try:
            rec["logits"] = fwd(mdl)
        finally:
            h.remove()
            del L._eo_table_draw
        return rec

    c2, c1 = captured(models[T2]), captured(models[T2G1])
    w_draw = c2["r"].amax(-1).clamp_min(1e-4)
    at = lambda rec: rec["o"].gather(-1, exp.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    only = lambda rec: bool((rec["o"].ne(0).sum(-1) == 1).all())  # noqa: E731
    d_ok = torch.equal(c2["d"].long(), exp) and torch.equal(c1["d"].long(), exp)
    g_ok = only(c2) and torch.equal(at(c2), w_draw) and only(c1) and bool((at(c1) == 1.0).all())
    rf = TF.install_random_depth(plain, None, seed=SEED)
    rf.set_table({0: [0.0, 0.0, 1.0], **{i: [0.0, 1.0, 0.0] for i in eo_vocab.MODALITY_TO_ID.values()}})
    rf.mod_ids = mids
    torch.manual_seed(SEED)
    with torch.no_grad():
        lg_rf = plain(**batch).logits
    lay(plain).rand_override = None
    same = torch.equal(c2["logits"], lg_rf)
    lg_tu = fwd(models[TU])
    ctl = not torch.equal(c1["logits"], lg_rf) and not torch.equal(lg_tu, lg_rf)
    print(f"    uniform 2: body positions at depth 2, the rest at 3, both gates = {d_ok}; each exit's gate the top of the "
          f"layer's uniforms (draw) or exactly 1 (one) = {g_ok}; logits = B0's table path, bit for bit = {same}")
    print(f"    controls: gate one's logits and the uniform table's differ from that path = {ctl}")
    ok &= d_ok and g_ok and same and ctl
    rp = TF.run_pass(models[T2], [dict(batch, modality_ids=mids, labels=labels)], device="cpu", dtype=None)
    dd, lm = rp["tokens"]["depth"], rp["tokens"]["label_mod"]
    rp_ok = (bool(((dd == 2) | (lm == 0)).all() and ((dd == 3) | (lm > 0)).all() and (lm > 0).any())
             and lay(models[T2]).eo_table_slot is None and lay(models[T2]).eo_table_seed is None)
    print(f"    run_pass (E1's path) hands the table its key: scored body tokens at depth 2, the rest at 3, the key "
          f"cleared after = {rp_ok}")
    ok &= rp_ok
    del plain, models
    # ---- Part 2 ----
    import gc
    gc.collect()
    load_dotenv()
    SAVE_DIR = os.environ.get("MOR_SAVE_DIR", "")
    if not SAVE_DIR.startswith("/data/"):
        print(f"    MOR_SAVE_DIR {SAVE_DIR!r} is not under /data: refusing to write checkpoints")
        return False
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    over = ["wandb=false", "num_train_steps=6", "num_warmup_steps=0", "lr_scheduler_kwargs.num_decay_steps=0",
            "save_steps=2", "eval_steps=1000", "total_batch_size=8", "per_device_train_batch_size=4", "logging_steps=1",
            "dataloader_num_workers=0", "eval_on_start=false", "precision=fp32",
            "multimodal.split=val"]       # the cell trains on the train split; here on val's complement, as B1's smokes
    stamp = time.strftime('%Y%m%d_%H%M%S')
    base = Path(SAVE_DIR) / "pretrain" / "gate_w37"
    print("    pretrain.py on CPU (fp32)")

    def run(rel, cfg_name, extra=()):
        root = base / rel
        rc, log = _pretrain(cfg_name, f"gate_w37/{rel}", over + [f"hydra.run.dir={root}/hydra", *extra], env)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"pretrain_{int(time.time())}.log").write_text(log)
        return rc, root, log

    rc_a, root_a, _ = run(f"w37_{stamp}_plain", PLAIN, ["stop_steps=2"])
    ck2 = root_a / "checkpoint-2"
    if rc_a != 0 or not (ck2 / "optimizer.pt").is_file():
        print(f"    the plain run: rc {rc_a}, checkpoint-2 with optimizer.pt {ck2.is_dir()}: see {root_a}")
        return False
    dest = base / f"w37_{stamp}_t2"
    rec = TP.make_copy(ck2, PLAIN, T2, dest)
    cp = dest / "checkpoint-2"
    bit = all(WS.sha256(ck2 / f) == WS.sha256(cp / f) for f in rec["files"]) and (cp / DT.TRANSPLANT).is_file()
    print(f"    transplant: {len(rec['files'])} files bit for bit with {DT.TRANSPLANT}, the table's diff only "
          f"({len(rec['config_diff'])} keys) = {bit}")

    def refused(fn):
        try:
            fn()
            return False
        except (RuntimeError, ValueError):
            return True
    noopt = base / f"w37_{stamp}_noopt" / "checkpoint-2"
    shutil.copytree(ck2, noopt)
    (noopt / "optimizer.pt").unlink()
    lc = [refused(lambda: TP.make_copy(ck2, PLAIN, T2, dest)),
          refused(lambda: TP.make_copy(ck2, PLAIN, "eo_terramesh/arm_a10cb3trnc_mor", base / f"w37_{stamp}_learned")),
          refused(lambda: TP.make_copy(noopt, PLAIN, T2, base / f"w37_{stamp}_noopt_dest"))]

    def pf(run_dir, cfg_name):
        cfgp = REPO / "conf/pretrain_vision" / f"{cfg_name}.yaml"
        r = check_depth_table(PreflightContext(gpu_alias="titanv", run_dir=run_dir, config_path=cfgp, allow_existing=True,
                                               resuming=True, check_torch=False,
                                               overrides={k: v for k, v in (o.split("=", 1) for o in over)}))
        return r.ok
    p_copy = pf(dest, T2)
    rc_b, root_b, log_b = run(dest.name, T2, ["stop_steps=4", "resume_from_checkpoint=true"])
    f = root_b / "depth_shares.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if '"step"' in x] if f.is_file() else []
    body = [1, 2, 3, 4, 5, 6]
    # a class absent from a batch counts nothing (a row holds S1GRD or S1RTC): no body position off depth 2, some at it
    shares = bool(rows) and [r["step"] for r in rows] == [3, 4] and all(
        all(r["counts"][i][0] == 0 and r["counts"][i][2] == 0 for i in body) and sum(r["counts"][i][1] for i in body) > 0
        and all(r["counts"][i][0] == 0 and r["counts"][i][1] == 0 for i in (8, 9))
        and sum(r["counts"][i][2] for i in (8, 9)) > 0 and sum(r["counts"][7]) == 0 for r in rows)
    ck4 = root_b / "checkpoint-4"
    recd = json.loads((ck4 / DT.FILE).read_text()) if (ck4 / DT.FILE).is_file() else {}
    t2 = DT.read_block(_compose(T2))
    rec_ok = recd.get("table") == DT.identity(t2) and recd.get("global_step") == 4
    p_run = pf(root_b, T2)
    print(f"    the copy resumes under uniform 2 (rc {rc_b}): updates {[r['step'] for r in rows]}, every body class at "
          f"depth 2 and delimiters and padding at 3 = {shares}; checkpoint-4's {DT.FILE} names the table = {rec_ok}; "
          f"preflight passes the copy = {p_copy} and the resumed run = {p_run}")
    lc.append(refused(lambda: TP.make_copy(ck4, PLAIN, T2, base / f"w37_{stamp}_from_table_run")))
    pc = [not pf(root_b, TU), not pf(root_b, PLAIN), not pf(root_a, T2)]
    dest2 = base / f"w37_{stamp}_t2b"
    TP.make_copy(ck2, PLAIN, T2, dest2)
    pc.append(not pf(dest2, TU))
    print(f"    controls: the launcher refuses an existing destination, a learned target, a source without optimizer.pt "
          f"and a table run's checkpoint = {lc}; preflight refuses the resumed run under the no-op table and under no "
          f"table, the plain checkpoint-2 under a table, and a copy under the no-op table = {pc}")
    ok &= bit and rc_b == 0 and shares and rec_ok and p_copy and p_run and all(lc) and all(pc)
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-forward", action="store_true", help="skip W3 (needs a GPU)")
    ap.add_argument("--skip-phase2", action="store_true", help="skip W0, the inherited gate")
    args = ap.parse_args()

    checks = []
    if not args.skip_phase2:
        checks.append(("W0   verify_phase2 V0-V10 (regression net)", _w0))
    checks += [
        ("W1   train n eval disjoint at group level [Step 1]", w1_group_disjoint),
        ("W2   eval covers every modality, S1GRD    [Step 1]", w2_eval_covers_modalities),
        ("W8   arm configs differ only as intended [Step 4]", w8_arm_configs),
        ("W8'  A10/B10 configs differ only as intended [Step 11]", w8p_arm10_configs),
        ("W11  10-epoch arms change only the budget [Step 11]", w11_budget_only),
        ("W12  TargetLast(sources=None) is unchanged [Step 12, P3]", w12_targetlast_sources),
        ("W13  build_prompt(sources=None) is unchanged [Step 12.5]", w13_build_prompt_sources),
        ("W14  B10c/A10c change only the token set   [next steps, Step 2]", w14_clean_arms),
        ("W15  Step 4 controls: one key each, as claimed [next steps, Step 4]", w15_step4_controls),
        ("W16  T360 changes only size, data and budget [train split]", w16_t360),
        ("W17  A10cR5 changes only the recursions     [depth sweep]", w17_a10cr5),
        ("W29  wave 1 arms differ only as intended    [meeting 2026-11-11]", w29_wave1_arms),
        ("W30  --drop-modalities removes whole chunks  [wave 1, A0.1]", w30_drop_modalities),
        ("W34s the compute target: overlays, rule, saved price [B1]", w34s_compute_target),
        ("W32  the init comparison: nc arms as intended [2026-11-14]", w32_init_comparison_arms),
        ("W33  stage 1 freezes, handoff, stage 2      [init comparison, nc]", w33_nc_stages),
        ("W38  SmolLM's body from step 0, no stage 1  [A0.3, 2026-11-18]", w38_no_stage1),
        ("W36  the eval path scores nc, refuses a mismatch [init comparison]", w36_nc_eval),
        ("W19  CLEVR-init arms differ only as intended [CLEVR init]", w19_clevr_init_arms),
        ("W20  stage 1 freezes, handoff, stage 2      [CLEVR init]", w20_clevr_stages),
        ("W22  LLM-init arms differ only as intended  [LLM init]", w22_smollm_init_arms),
        ("W23  stage 1 freezes, handoff, stage 2      [LLM init]", w23_smollm_stages),
        ("W24  a nan per-modality CE marks one interval [LLM init]", w24_per_modality_reset),
        ("W25  LoRA on the frozen LLM body            [LLM LoRA]", w25_smollm_lora),
        ("W26s routing statistics: known answers      [B0]", w26s_routing_stats),
        ("W28s a depth table is what it claims        [B0 Step 5]", w28s_depth_table),
        ("W37s a training depth table: configs, key, draw, records [B1 Step 8]", w37s_depth_table),
        ("W7  decode metrics collapse on shuffled   [Step 7]", w7_decode_collapse),
        ("W10  depth is content-driven, not positional [Step 8]", w10_routing_is_content_driven),
    ]
    if not args.skip_forward:
        checks.append(("W3   eval loop runs; untrained ~ ln(V)    [Step 1]", w3_eval_loop))
        checks.append(("W4   per-modality loss in BOTH arms       [Step 5]", w4_symmetric_logging))
        checks.append(("W6   generated ids land in target slot    [Step 6]", w6_generation_slots))
        checks.append(("W5   fp16 matches fp32; scaler control    [Step 2]", w5_fp16_equivalence))
        checks.append(("W18  forced depth is what it claims       [depth sweep]", w18_forced_depth))
        checks.append(("W21  learned-router forced depth           [depth sweep]", w21_learned_depth))
        checks.append(("W26  the router-only pass is the router    [B0]", w26_router_capture))
        checks.append(("W27  a random router's target scope        [B0 Step 6]", w27_random_target_scope))
        checks.append(("W28  a depth table is what it claims       [B0 Step 5]", w28_depth_table))
        checks.append(("W31  per-update depth shares, training unchanged [wave 1]", w31_depth_shares))
        checks.append(("W34  the compute target: layer, pretrain.py, resume [B1]", w34_compute_target))
        checks.append(("W35  the warm start: exact continuation, fresh router [B1]", w35_warm_start))
        checks.append(("W37  a training depth table: layer, pretrain.py, transplant [B1 Step 8]", w37_depth_table))

    results = []
    for title, fn in checks:
        print(f"\n{title}")
        try:
            results.append((title, bool(fn())))
        except Exception as e:                        # noqa: BLE001
            print(f"    RAISED {type(e).__name__}: {e}")
            results.append((title, False))

    print("\n" + "=" * 70)
    for title, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}")
    print("=" * 70)
    if all(ok for _, ok in results):
        print("PHASE 3 GATE PASSED -- all implemented checks pass and all controls fire")
        print("  (W9 is eo.train.preflight_controls; W7 reads the artifact decode_eo.py writes)")
        return 0
    print("PHASE 3 GATE FAILED")
    return 1


def _w0() -> bool:
    """The inherited gate. Steps 1, 2 and 5 all modify shared code, and V0
    holds the CLEVR dataset's output bit-identical across those changes."""
    import subprocess
    r = subprocess.run(
        [sys.executable, str(REPO / "eo/scripts/verify_phase2.py"), "--skip-forward"],
        cwd=str(REPO), capture_output=True, text=True,
    )
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith("  PASS") or ln.startswith("  FAIL")]
    for ln in tail:
        print(f"    {ln.strip()}")
    return r.returncode == 0


if __name__ == "__main__":
    raise SystemExit(main())
