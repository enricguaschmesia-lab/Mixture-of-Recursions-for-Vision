#!/usr/bin/env python
"""Gate for Paper C flagship 2's RL loop (docs/plans/paper_c_rl.md §4 R1: RL1-RL12). `.venv`.

    # the CPU part, no model: RL1, RL2 (a, b), RL3, RL4, RL8, RL10 (d, e), RL11; a few minutes
    CUDA_VISIBLE_DEVICES= .venv/bin/python eo/scripts/verify_rl.py --part cpu
    # the model part, O4b seed 42's save at fp32: RL2 (c), RL5, RL6, RL7, RL9, RL10 (a-c); about an hour on the CPU
    CUDA_VISIBLE_DEVICES= .venv/bin/python eo/scripts/verify_rl.py --part model
    # RL12's read: the smoke's and its control's run directories and their decodes (eo/scripts/rl_read.py decode)
    .venv/bin/python eo/scripts/verify_rl.py --part rl12 --rl12 <dir>

Every check is paired with a deliberately broken control that must fail it (CLAUDE.md rule 2):
  RL1  eo/rl/reward.py equals rl_signal.py (sets, vote, weights, rewards) on S1's stored K = 64 val decodes of O4b seed 42,
       to 1e-12, and S1's stored rewards to float32. Control: classes shifted by one.
  RL2  the counts: (a) the counts file's windows equal a direct count, its decisions are the vote of its samples, its truth
       the index's labels and its rows the RL training rows; (b) a push changes the counts by exactly the new decisions
       less the evicted ones, and after the ring wraps the window holds the last N; (c) in the trainer, every reward of a
       micro-batch is taken at the counts before its own votes enter. Controls: a push that skips the eviction; the
       rewards recomputed at the counts after the push.
  RL3  the prompt, positions and truth the trainer cuts from five-key batches: 64 S2 and 64 S1+S2 in registry order
       against the decode path's prompt and prompt_positions, 64 S1-first against the example's own chunks, each in the
       view its epoch draws. Controls: the cut one token early; the next row's truth.
  RL4  the condition read from modality_ids equals inputs_for's draw, over 256 examples. Control: S1's modality ids masked.
  RL5  on-policy: sample_ben draws exactly decode_steps' label blocks for the same seed, and the trainer's shared-pass
       log-prob of each equals the sampler's, mean |difference| <= 1e-4 nats at fp32 (the bf16 bound, 0.005, is read from
       RL12's run). Control: sampled at temperature 1.3.
  RL6  the shared-prompt loss in the trainer's code path (block_logprobs, rl_terms; beta 1 against a perturbed reference)
       equals every sequence scored alone (X2), the loss to 1e-5 and the gradients to 1e-4, both conditions; 8
       micro-batches of 2 inputs equal one batch of 16 (the trainer's length groups); HF's training_step divides the RL
       loss by the accumulation steps. Controls: the cache expanded in the wrong order; the micro-batches summed without
       HF's division; the model declared to take loss kwargs.
  RL7  the KL: 0 to 1e-7 at every step between the trainer's policy and its reference; on a perturbed policy, the exact
       per-step KL summed over the sampled steps equals a Monte Carlo estimate from 1e5 draws per step within 3 SE.
       Control: the reference swapped for O4b seed 43's save gives a KL above 0.01 at step 0.
  RL8  the advantages: leave-one-out, summing to zero, zero for all-equal groups; sigma over the last 50 updates.
       Controls: a group-mean baseline that includes the sample; sigma over every update.
  RL9  the direction (a tiny random model, the trainer's loss): an isolated SGD step on one sample's loss raises its
       log-prob for >= 95% of the samples with A > 0 and lowers it for >= 95% with A < 0, over 64 samples; the joint
       step's shares beside. Control: the sign flipped.
  RL10 the batch and the record: batches are the closed five-key set and a sixth key is refused; rl_state round-trips;
       pretrain.py, 2 updates on CPU, writes rl_record.json, rl_updates.jsonl and a checkpoint's rl_state.pt; preflight
       refuses --resume of an RL run (a fine-tune: rerun, never resumed) and checks its counts and train-dev files; the LR
       is constant after the warm-up. Controls: a tampered window; the same config without --resume passes; a wrong
       counts SHA-256, counts decoded from another start, an evaluation role; 281 decay steps.
  RL11 the data: S2 and S1+S2 each drawn about half the time over the 18,000 (binomial, 3 SD), S1 never; the views follow
       view_for; no train-dev row in the train role, and the role train_dev serves exactly the 2,000; with ben.train_dev
       unset, every earlier BEN overlay's examples are bit-identical, train and eval, to ben_dataset.py at b644ebf.
       Controls: view 0; an empty train-dev file; the RL overlay (train_dev set) against b644ebf.
  RL12 the learning check (one lts4 A100, docs/plans/paper_c_rl.md R1): the mean reward of 8 fresh samples per input on
       the smoke's 64 inputs, both conditions, at the initial counts, rises above the start's by more than 4 SE (the SE
       from two decodes of the start); the permuted-advantage control does not. Beside: seconds per update, peak memory,
       the on-policy gap at bf16 (<= 0.005), the first update's KL.
  RL22 R2's read (docs/plans/paper_c_rl.md R2, 2026-12-04): O7's reader reproduces O7's stored K = 8 and K = 64 reads of
       O4b seed 42 exactly; the decode config is O7's plus ben.train_dev; the role train_dev serves the 2,000 rows in view
       0; (d, model part) the decode path's code, as the RCP checkout ships it, is O7's but for ben_dataset.py.
       Controls: a deranged truth; a changed LoRA alpha; view 1; ben_dataset.py's change.
  RL23 R2's KL guard (eo/rl/rloo.KLGuard, its statistic in the plan before any grid number): (a) G_t equals a direct
       count of the last 10 updates' samples on a synthetic run (a short update, a spike), trips at the first G_t > 1.0
       and on a non-finite one, never at exactly 1.0 or when off, and recounts RL12's log; (b) the overlays' guard
       settings and preflight's checks of them; (c, model part) pretrain.py on CPU with a guard that trips at update 2
       stops there, writes no checkpoint at it and records the trip, and G_t in its log equals the recount. Controls: the
       count without the sample weights, a window of 1 and of 11; a negative limit, window 0, control B with a guard, a
       save limit; the same run with the guard off (it writes checkpoint-2 and runs on).
  RL24 R2's selection (eo/scripts/rl_read.py r2read): (a) the rule on a synthetic table: the highest S_dev, ties within m
       to the lower LR then the earlier save, the go bar, the edge run and the beta = 0.2 rerun named when due; the
       beta = 0.2 pool (settled 13:00 on 4 Dec): the selected cell and the beta = 0.2 run's saves, ties to the earlier
       save, then to beta = 0.2; the edge run first when both are due, then the beta = 0.2 run at the LR the selection
       then sits at, nothing after it; (b) a run read from a fake stamp dir (the noise floor's decodes as its saves'):
       the record checked, the guard recounted, the candidates the saves before the trip. Controls: argmax without ties;
       a later save first; a higher start; a tied beta = 0.2 save at an earlier update replaces the selected cell, one
       higher by less than m at a later update does not; a beta = 0.2 run before the edge run, two of them, one at
       another LR, one when the selected run did not trip (each refused); a tampered G_t, a trip the run did not record,
       a decode of a save after the trip, a decode at seed 1, a record without the guard.
  RL26 R2's val read (eo/scripts/rl_read.py r2val, written before any val number): (a) val_read on kit/jobs/r2_val.sh's
       layout, with O7's stored decodes of O4b seed 42 as the decodes, equals O7's reads at K = 1 (K = 8's relabelled), 8
       and 64, and O4b's recomputed reads equal the plan's quotes; (b) the rule on synthetic reads: (P) at K = 8 at the
       bars exactly, at K = 64 only; (F) when the less favourable row misses, when the two conditions hold only at
       different K, with control B within 0.5, with RL below its start. Controls: the record at seed 1, K = 8's decode
       filed as K = 64, a deranged truth, a limit, another config, eval_ben without ben.dihedral, no job record (each
       refused); the missing row raised to the bar, control A's gap raised to 0.5 (each then passes).
  RL25 (model part) R2's controls through pretrain.py on CPU as jobs/r2_ctl.sh launches them (stop_steps at a save):
       control A trains with the fine-tune's trainer (no RL record or log, finite losses, checkpoint-2); control B's
       weight at each update is RL12's mean |A / sigma| there, with the guard off and G_t logged. Control: the RL run at
       the same settings fails both.
M1, the map reward (docs/plans/paper_c_rl.md §5, "M1's implementation", written 2026-12-05 16:15, before any M1 number):
    # the CPU part: RL13, RL15, RL16, RL17 (a), RL17 (b) at fp32, RL18 (pre) and (cpu), RL14's CPU twin; under an hour
    CUDA_VISIBLE_DEVICES= .venv/bin/python eo/scripts/verify_rl.py --part maps_cpu
    # on one lts4 A100 inside kit/jobs/m1_rl18.sh (lts4's copies via --map-*): RL14, RL17 (b) at bf16 and fp32, the decision
    .venv/bin/python eo/scripts/verify_rl.py --part maps_a100 --device cuda --map-start <save> ...
    # RL18's read of that job's directory
    .venv/bin/python eo/scripts/verify_rl.py --part rl18 --rl18 <dir>
  RL13 the map reward: (a) eo/rl/reward.py's weights and per-sample rewards equal rl_signal.py's on S1's stored read of
       p7j196 seed 42 to 1e-9 (S1's stored float32 rewards beside); (b) the window (MapCounts) at the start, after one push
       and after the ring wraps, and rl_state's round trip; (c) in the trainer, a micro-batch's rewards are taken at the
       window before its votes enter. Controls: each map's classes shifted by one; a push that skips the eviction; the
       rewards at the window after the micro-batch.
  RL14 the decode on the A100 (the CPU beside) equals p7j196 seed 42's stored val class maps on >= 0.9999 of pixels.
       Control: each map against the next sample's stored map.
  RL15 identity and frame: (a) the 9,600 training views' prompt hashes are unique and the trainer's cut and lookup return
       the view served; (b) the served label is the stored label under s2.dihedral's transform, written out; (c) 64 views'
       decoded targets agree with their served labels, >= 0.92 pooled with a margin >= 0.20 over the other 7 transforms
       (amended 15:53; 98% beside). Controls: a prompt one token off and two views sharing a prompt; view 0's label served
       for view 3.
  RL16 the shared prompt pass for maps equals every sequence alone (the loss to 1e-5 relative, X2's rule as RL6 applies
       it; the gradients to 1e-4 of the largest). Control: the cache expanded in the wrong order (fires above 1e-2).
  RL17 on-policy: (a) sample_map draws exactly eo.eval.seg.generate's codes at the same seed; (b) the trainer's log-prob of
       each sampled map equals the sampler's within 0.05 nats a map (on the A100 at bf16 and fp32; bf16 iff it passes
       there). Controls: the next seed; sampling at T = 1.3.
  RL18 (pre) preflight's map branch on the real files and its refusals; (cpu) pretrain.py's map path, 2 updates on CPU;
       the learning check on one A100 (32 patches, 30 updates): the mean reward rises by more than 4 SE. Control: the
       advantages permuted. Beside: seconds an update -> A100-hours an epoch of 37 updates (0.45 estimated, the go <= 0.9).
Writes /data/enric/reports/paper_c/rl/gate/gate_<part>.json (the map parts: /data/enric/reports/paper_c/rl/m1/gate/).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
for _sub in ("eo/scripts", "eo/experiments/paper_c", "eo/experiments/bigearthnet"):
    sys.path.insert(0, str(REPO / _sub))
from eo.rl import reward as RW  # noqa: E402
from eo.rl import rloo as RO  # noqa: E402

START = Path("/data/enric/runs/pretrain/paper_c/a4bo4_s42_20261201_1430/checkpoint-3756")
START_S43 = Path("/data/enric/runs/pretrain/paper_c/a4bo4_s43_20261201_1430/checkpoint-3756")   # RL7's control
BASE = Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960")
CONFIG = "eo_ben/benv2_rl"
SMOKE = "eo_ben/benv2_rl_smoke"
COUNTS = Path("/data/enric/reports/paper_c/rl/counts/o4b_s42.npz")
TRAIN_DEV = Path("/data/enric/reports/paper_c/rl/train_dev_rows.npy")
S1_STEPS = Path("/data/enric/reports/paper_c/step1/s1/ben_decodes/a4bo4_s42_20261201_1430/checkpoint-3756/steps")
S1_RUNS = Path("/data/enric/reports/paper_c/step1/s1/runs")
X1_DECODE = Path("/data/enric/reports/paper_c/rl/x1/train_decode")
OUT = Path("/data/enric/reports/paper_c/rl/gate")
PRE_RL_REV = "b644ebf"            # eo/data/ben_dataset.py's last commit before ben.train_dev
GIT_REPO = Path(os.environ.get("MOR_GIT_REPO", str(REPO)))
N_CLS = 19
RESULTS = []
DEVICE = "cpu"


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def fills(counts: Path = COUNTS, start: Path = START, extra=()):
    """The RL overlay's ??? keys, as a run fills them."""
    return [f"finetune.init_from={BASE}", f"finetune.continue_from={start}", f"rl.counts={counts}",
            f"rl.counts_sha256={RW.sha256_file(counts)}", "learning_rate=1e-4"] + list(extra)


_DS = {}


def rl_dataset(role: str = "train", name: str = CONFIG, extra=()):
    """The RL overlay's dataset for a role, built as lm_dataset's _build_ben builds it."""
    from eo.data.ben_dataset import from_config
    key = (role, name, tuple(extra))
    if key not in _DS:
        cfg = _compose(name, fills(extra=extra))
        _DS[key] = (from_config(cfg, role, max_length=cfg.max_length), cfg)
    return _DS[key]


def mask_of(classes) -> int:
    return int(sum(1 << int(c) for c in classes))


def collate(ds, poss):
    from transformers import default_data_collator      # HF's collator, as pretrain.py's RL run uses (collate_fn None)
    return default_data_collator([ds[int(p)] for p in poss])


def by_inputs(ds, n_each: dict, seed: int = 3):
    """Positions of the current epoch, n_each[srcs] of each input tuple (("S2",), ("S2", "S1"), ("S1", "S2"))."""
    got = {k: [] for k in n_each}
    for p in np.random.default_rng(seed).permutation(len(ds)):
        k = tuple(ds.inputs_for(int(p)))
        if k in got and len(got[k]) < n_each[k]:
            got[k].append(int(p))
        if all(len(got[k]) >= n_each[k] for k in n_each):
            break
    return got


def _same(a, b) -> bool:
    """Deep equality of nested dicts / lists of numpy arrays and scalars."""
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


# ================================================================================================== RL1 (CPU)

def rl1():
    import rl_signal as S
    for cond in ("S2", "S1S2"):
        z = np.load(S1_STEPS / f"{cond}.npz")
        e, truth = z["emitted"], z["truth"].astype(bool)
        sets_s, sets_r = S.ben_sets(e), RW.sets_from_emitted(e)
        ref_s, ref_r = sets_s.mean(1) > 0.5, RW.vote(sets_r)
        hs, fs = S.ben_weights(truth, ref_s)
        hr, fr = RW.ben_weights(truth, ref_r)
        bc = RW.BenCounts({cond: (RW.bool_to_masks(truth), RW.bool_to_masks(ref_r))})
        hc, fc = bc.weights(cond)
        Rs = S.ben_reward(sets_s, truth, hs, fs)
        Rr = RW.ben_reward(sets_r, truth, hc, fc)
        Rp = RW.ben_reward(sets_r, truth, np.broadcast_to(hc, truth.shape), np.broadcast_to(fc, truth.shape))
        st = np.load(S1_RUNS / f"o4b_s42_{cond}.rewards.npz")
        dw = max(float(np.abs(x - y).max()) for x, y in ((hs, hr), (fs, fr), (hs, hc), (fs, fc)))
        dR, dP = float(np.abs(Rs - Rr).max()), float(np.abs(Rs - Rp).max())
        dst = float(np.abs(st["R"].astype(np.float64) - Rr).max())
        rows_ok = np.array_equal(st["rows"], z["rows"])
        ok = (np.array_equal(sets_s, sets_r) and np.array_equal(ref_s, ref_r) and dw <= 1e-12 and dR <= 1e-12
              and dP <= 1e-12 and rows_ok and dst <= 1e-6)
        record(f"RL1 the reward, {cond} (K = {e.shape[1]}, {e.shape[0]} inputs)", ok,
               f"sets and vote identical {np.array_equal(sets_s, sets_r) and np.array_equal(ref_s, ref_r)}; max |weight "
               f"difference| {dw:.2e} (BenCounts included); max |R difference| {dR:.2e}, per-input weights {dP:.2e}; S1's "
               f"stored float32 rewards {dst:.2e} (rows equal {rows_ok}); R range {Rr.min():.4f}..{Rr.max():.4f}")
        sh = np.where((e >= 0) & (e < N_CLS), (e + 1) % N_CLS, e)
        Rc = RW.ben_reward(RW.sets_from_emitted(sh), truth, hc, fc)
        dc = float(np.abs(Rc - Rs).max())
        record(f"RL1 control {cond}: classes shifted by one", dc > 1e-3, f"max |R difference| {dc:.4f}")


# ================================================================================================== RL2 (a, b: CPU)

def _count(t_masks, d_masks):
    t, d = RW.masks_to_bool(t_masks), RW.masks_to_bool(d_masks)
    return (t & d).sum(0), (~t & d).sum(0), (t & ~d).sum(0)


def rl2_ab():
    from eo.data.ben_dataset import BENV2_ROOT, load_index_v2, load_train_dev
    # (a) the counts file
    z = np.load(COUNTS)
    rec = RW.load_counts_record(COUNTS)
    bc = RW.BenCounts.from_npz(COUNTS)
    cond = z["cond"].astype(str)
    idx = load_index_v2(BENV2_ROOT)
    lab = idx["labels19"].to_numpy(np.int64)
    train = np.flatnonzero(idx["train"].to_numpy(bool))
    dev = load_train_dev(TRAIN_DEV)
    parts, ok = [], True
    for c in bc.conds:
        sel = cond == c
        direct = _count(z["truth"][sel], z["dec"][sel])
        same = all(np.array_equal(a, b) for a, b in zip(bc.counts(c), direct))
        voted = np.array_equal(RW.masks_to_bool(z["dec"][sel]), z["freq"][sel] > 0.5)
        truth = np.array_equal(z["truth"][sel], lab[z["rows"][sel]])
        ok &= same and voted and truth
        parts.append(f"{c}: {int(sel.sum())} decisions, counts = direct count {same}, decisions = vote of the samples "
                     f"{voted}, truth = index labels {truth}")
    rows_ok = (np.array_equal(np.sort(z["rows"]), np.setdiff1d(train, dev)) and len(np.unique(z["rows"])) == len(z["rows"])
               and np.array_equal(z["train_dev_rows"], dev))
    ok &= rows_ok and rec.get("npz_sha256") == RW.sha256_file(COUNTS) and int(rec["k"]) == 8
    record("RL2 (a) the counts file's windows", ok,
           "; ".join(parts) + f"; rows = the 18,000 RL training rows and the held-out rows = train-dev {rows_ok}; "
           f"record K {rec['k']}, decoded on {rec.get('device')} at autocast {rec.get('autocast')}")
    # (b) the push identity, and the ring after wrapping, on X1's train decode of O4b seed 42 (S2, K = 8)
    x = np.load(X1_DECODE / "S2.npz")
    tm = RW.bool_to_masks(x["truth"])
    dm = RW.bool_to_masks(RW.vote(RW.sets_from_emitted(x["emitted"])))
    W, n = 2000, 32
    b = RW.BenCounts({"S2": (tm[:W], dm[:W])})
    before = b.counts("S2")
    b.push("S2", tm[W:W + n], dm[W:W + n])
    after = b.counts("S2")
    new, old = _count(tm[W:W + n], dm[W:W + n]), _count(tm[:n], dm[:n])
    delta = all(np.array_equal(a1 - a0, nw - od) for a1, a0, nw, od in zip(after, before, new, old))
    window = all(np.array_equal(a, d) for a, d in zip(after, _count(tm[n:W + n], dm[n:W + n])))
    recount = all(np.array_equal(a, d) for a, d in zip(after, b.recount("S2")))
    for s in range(W + n, len(tm), 64):                       # the ring wraps: 1,968 more, in pushes of up to 64
        b.push("S2", tm[s: s + 64], dm[s: s + 64])
    last = all(np.array_equal(a, d) for a, d in zip(b.counts("S2"), _count(tm[-W:], dm[-W:])))
    changed = any(not np.array_equal(a1, a0) for a1, a0 in zip(after, before))
    record("RL2 (b) a push: new decisions less the evicted ones", delta and window and recount and last and changed,
           f"after one push of {n}: change = new - evicted {delta}, = a direct count of the window {window}, = recount "
           f"{recount} (the counts moved {changed}); after {b.pushed['S2']} pushed into a window of {W}, the counts are "
           f"those of the last {W} decisions {last}")
    c2 = RW.BenCounts({"S2": (tm[:W], dm[:W])})
    c2.push("S2", tm[W:W + n], dm[W:W + n], evict=False)
    off = any(not np.array_equal(a, d) for a, d in zip(c2.counts("S2"), c2.recount("S2")))
    record("RL2 (b) control: a push that skips the eviction", off,
           f"the counts differ from the window's own count {off}")


# ================================================================================================== RL3, RL4 (CPU)

def rl3_rl4():
    from eo.rl.trainer import cut_ben_batch
    ds, _ = rl_dataset("train")
    ds.set_epoch(0)
    V = ds.V
    got = by_inputs(ds, {("S2",): 64, ("S2", "S1"): 64, ("S1", "S2"): 64})
    for key, poss in got.items():
        cond = "S2" if key == ("S2",) else "S1S2"
        n_ok = n_pos = n_truth = n_early = n_next = n_view = 0
        for b0 in range(0, len(poss), 8):
            pb = poss[b0: b0 + 8]
            batch = collate(ds, pb)
            cut = cut_ben_batch(batch, V)
            for i, (p, c) in enumerate(zip(pb, cut)):
                row, view = int(ds.rows[p]), ds.view_for(p)
                n_view += view != 0
                if key == ("S1", "S2"):         # no decode-path twin: the example's own chunks, in its order
                    exp = torch.cat([ds.date_chunk(row), ds._chunk("S1", row, view), ds._chunk("S2", row, view),
                                     torch.tensor([V.BO_BEN])])
                else:
                    exp = ds.prompt(p, cond, view=view)
                n_ok += torch.equal(c.prompt, exp)
                n_pos += torch.equal(c.positions, ds.prompt_positions(p, cond))
                n_truth += c.truth == mask_of(ds.classes(row))
                j = int(c.prompt.shape[0]) - 1
                n_early += torch.equal(batch["input_ids"][i, :j], exp)
                n_next += mask_of(ds.classes(int(ds.rows[(p + 1) % len(ds)]))) == c.truth
        n = len(poss)
        tag = {("S2",): "S2", ("S2", "S1"): "S1+S2 in registry order", ("S1", "S2"): "S1+S2, S1 first"}[key]
        record(f"RL3 the cut, {tag}", n == 64 and n_ok == n and n_pos == n and n_truth == n,
               f"{n} examples ({n_view} in a view other than 0): prompt {n_ok}/{n}, positions {n_pos}/{n}, truth "
               f"{n_truth}/{n}")
        record(f"RL3 controls, {tag}: cut one token early; the next row's truth", n_early == 0 and n_next < n / 2,
               f"the early cut equals the prompt {n_early}/{n}; the next row's truth equals it {n_next}/{n}")
    # RL4: the condition from modality_ids against inputs_for's draw, 256 examples
    poss = [int(p) for p in np.random.default_rng(4).permutation(len(ds))[:256]]
    n_ok = n_ctl = n_s1s2 = 0
    s1, s2 = V.MODALITY_TO_ID["S1GRD"], V.MODALITY_TO_ID["S2L2A"]
    for b0 in range(0, 256, 16):
        pb = poss[b0: b0 + 16]
        batch = collate(ds, pb)
        cut = cut_ben_batch(batch, V)
        masked = dict(batch)
        masked["modality_ids"] = torch.where(batch["modality_ids"] == s1, torch.full_like(batch["modality_ids"], s2),
                                             batch["modality_ids"])
        cut_m = cut_ben_batch(masked, V)
        for p, c, cm in zip(pb, cut, cut_m):
            srcs = tuple(ds.inputs_for(p))
            exp = "S1S2" if len(srcs) == 2 else srcs[0]
            n_ok += c.cond == exp and c.order == srcs
            n_ctl += cm.cond == exp and cm.order == srcs
            n_s1s2 += exp == "S1S2"
    record("RL4 the condition from modality_ids", n_ok == 256, f"{n_ok}/256 equal inputs_for's draw ({n_s1s2} S1+S2)")
    record("RL4 control: S1's modality ids masked", n_ctl < 256, f"{n_ctl}/256 still equal")


# ================================================================================================== RL8 (CPU)

def rl8():
    R = np.load(S1_RUNS / "o4b_s42_S2.rewards.npz")["R"].astype(np.float64)[:, :8].copy()
    R[:50] = R[:50, :1]                                       # 50 all-equal groups
    K = R.shape[1]
    A = RO.loo_advantages(R)
    A_loop = np.stack([R[:, k] - np.delete(R, k, 1).mean(1) for k in range(K)], 1)
    d = float(np.abs(A - A_loop).max())
    s = float(np.abs(A.sum(1)).max())
    z = float(np.abs(A[:50]).max())
    ok = d <= 1e-12 and s <= 1e-12 * max(1.0, float(np.abs(R).max())) and z <= 1e-15
    record("RL8 the leave-one-out advantages", ok,
           f"{R.shape[0]} groups of K = {K} (S1's rewards): max |A - loop| {d:.2e}; max |sum_k A| {s:.2e}; all-equal "
           f"groups max |A| {z:.1e}")
    A_in = R - R.mean(1, keepdims=True)
    dc = float(np.abs(A_in - A_loop).max())
    record("RL8 control: a group-mean baseline that includes the sample", dc > 1e-6, f"max |difference| {dc:.4f}")
    rng = np.random.default_rng(0)
    rs, hist = RO.RunningSigma(50), []
    for u in range(80):
        for _ in range(2):                                    # two micro-batches an update
            a = rng.normal(0, 1 + u / 40, 32)
            rs.add(u, a)
            hist.append((u, a))
    direct = math.sqrt(np.mean(np.concatenate([a for u, a in hist if u > 79 - 50]) ** 2))
    every = math.sqrt(np.mean(np.concatenate([a for _, a in hist]) ** 2))
    rs2 = RO.RunningSigma(1)
    rs2.load_state_dict(rs.state_dict())
    record("RL8 sigma over the last 50 updates", abs(rs.value() - direct) <= 1e-12 and rs2.value() == rs.value(),
           f"running {rs.value():.6f}, direct {direct:.6f}; round trip {rs2.value() == rs.value()}")
    record("RL8 control: sigma over every update", abs(every - rs.value()) > 1e-3, f"{every:.6f}")


# ================================================================================================== RL10 (d, e: CPU)

def rl10_preflight():
    from eo.train.preflight import PreflightContext, check_init_from, check_rl
    tmp = Path(tempfile.mkdtemp(prefix="rl10_"))
    sha = RW.sha256_file(COUNTS)
    base = {"finetune.init_from": str(BASE), "finetune.continue_from": str(START), "rl.counts": str(COUNTS),
            "rl.counts_sha256": sha, "learning_rate": 1e-4}

    def ctx(cfg="benv2_rl", ov=None, **kw):
        return PreflightContext(gpu_alias="a100", run_dir=tmp / "run", check_torch=False,
                                config_path=REPO / f"conf/pretrain_vision/eo_ben/{cfg}.yaml",
                                overrides={**base, **(ov or {})}, **kw)

    r_res = check_init_from(ctx(resuming=True, allow_existing=True))
    r_new = check_init_from(ctx())
    record("RL10 (d) preflight refuses --resume of an RL run", not r_res.ok, r_res.detail)
    record("RL10 (d) control: the same run without --resume", r_new.ok, r_new.detail)
    r = check_rl(ctx())
    rs = check_rl(ctx("benv2_rl_smoke"))
    record("RL10 (d) preflight's RL check on the real files (the grid's overlay and RL12's smoke)", r.ok and rs.ok,
           f"{r.detail} | smoke: {rs.detail}")
    for label, kw in (("a wrong counts SHA-256", dict(ov={"rl.counts_sha256": "0" * 64})),
                      ("no counts SHA-256 given", dict(ov={"rl.counts_sha256": None})),
                      ("counts decoded from another start (O4b seed 43)", dict(ov={"finetune.continue_from": str(START_S43)})),
                      ("an evaluation role", dict(ov={"ben.eval_role": "val"})),
                      ("bf16, off-policy by about 0.03 nats a sample", dict(ov={"precision": "bf16"})),
                      ("a train-dev file of another SHA-256", dict(ov={"rl.train_dev_sha256": "1" * 64}))):
        rc = check_rl(ctx(**kw))
        record(f"RL10 (d) control: {label}", not rc.ok, rc.detail)


def rl10_schedule():
    from transformers import get_scheduler

    def lrs(decay):
        cfg = _compose(CONFIG, fills(extra=[f"lr_scheduler_kwargs.num_decay_steps={decay}"]))
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=float(cfg.learning_rate))
        from omegaconf import OmegaConf
        sch = get_scheduler(cfg.lr_scheduler_type, opt, num_warmup_steps=int(cfg.num_warmup_steps),
                            num_training_steps=int(cfg.num_train_steps),
                            scheduler_specific_kwargs=OmegaConf.to_container(cfg.lr_scheduler_kwargs))
        out = []
        for _ in range(int(cfg.num_train_steps)):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            sch.step()
        return np.array(out), cfg
    lr, cfg = lrs(0)
    w = int(cfg.num_warmup_steps)
    peak = float(cfg.learning_rate)
    ok = np.all(lr[w:] == peak) and np.all(np.diff(lr[: w + 1]) > 0) and lr[0] == 0
    record("RL10 (e) the LR is constant after the warm-up", bool(ok),
           f"{cfg.lr_scheduler_type}: {w} warm-up steps from {lr[0]} to {lr[w]:.2e}, then {np.unique(lr[w:]).size} value(s) "
           f"through update {len(lr)}")
    lc, _ = lrs(281)
    record("RL10 (e) control: 281 decay steps (the second epoch)", not np.all(lc[w:] == peak), f"LR at the last update {lc[-1]:.3e}")


# ================================================================================================== RL11 (CPU)

def _old_ben_dataset():
    import importlib.util
    src = subprocess.run(["git", "-C", str(GIT_REPO), "show", f"{PRE_RL_REV}:eo/data/ben_dataset.py"],
                         capture_output=True, text=True, check=True).stdout
    p = OUT / "rl11" / f"ben_dataset_{PRE_RL_REV}.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"ben_dataset_{PRE_RL_REV}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ex_equal(a, b, positions, epochs=(0, 1)) -> bool:
    for ep in epochs:
        a.set_epoch(ep)
        b.set_epoch(ep)
        for p in positions:
            x, y = a[int(p)], b[int(p)]
            if set(x) != set(y) or not all(torch.equal(x[k], y[k]) for k in x):
                return False
    return True


def rl11():
    from omegaconf import OmegaConf
    from eo.data.ben_dataset import from_config, load_train_dev
    ds, cfg = rl_dataset("train")
    dev = load_train_dev(TRAIN_DEV)
    # (a) the condition split, and the order within S1+S2, at epochs 0 and 1
    for ep in (0, 1):
        ds.set_epoch(ep)
        srcs = [tuple(ds.inputs_for(p)) for p in range(len(ds))]
        n = len(srcs)
        n2 = sum(s == ("S2",) for s in srcs)
        n12 = sum(len(s) == 2 for s in srcs)
        n1f = sum(s == ("S1", "S2") for s in srcs)
        n1 = sum(s == ("S1",) for s in srcs)
        z2 = abs(n2 - n / 2) / math.sqrt(n / 4)
        zo = abs(n1f - n12 / 2) / math.sqrt(n12 / 4)
        record(f"RL11 (a) the conditions drawn, epoch {ep}", n == 18000 and n1 == 0 and n2 + n12 == n and z2 <= 3 and zo <= 3,
               f"{n} examples: S2 {n2}, S1+S2 {n12} ({z2:.2f} SD from half), S1 {n1}; S1 first in {n1f} of the S1+S2 "
               f"({zo:.2f} SD)")
    # (b) the views follow view_for
    ds.set_epoch(0)
    poss = [int(p) for p in np.random.default_rng(5).permutation(len(ds))[:64]]
    n_ok = n_v0 = n_nz = 0
    for p in poss:
        ex = ds[p]
        row, view, srcs = int(ds.rows[p]), ds.view_for(p), ds.inputs_for(p)
        exp = torch.cat([ds.date_chunk(row)] + [ds._chunk(s, row, view) for s in srcs])
        e0 = torch.cat([ds.date_chunk(row)] + [ds._chunk(s, row, 0) for s in srcs])
        n_ok += torch.equal(ex["input_ids"][: exp.shape[0]], exp)
        n_v0 += torch.equal(ex["input_ids"][: e0.shape[0]], e0)
        n_nz += view != 0
    record("RL11 (b) the inputs are in the view view_for draws", n_ok == 64, f"{n_ok}/64 ({n_nz} in a view other than 0)")
    record("RL11 (b) control: view 0", n_v0 < 64 and n_v0 == 64 - n_nz, f"view 0's tokens equal {n_v0}/64")
    # (c) the held-out rows
    dsd, _ = rl_dataset("train_dev")
    inter = np.intersect1d(ds.rows, dev).size
    ok = inter == 0 and len(ds) == 18000 and np.array_equal(np.sort(dsd.rows), dev) and len(dsd) == 2000
    record("RL11 (c) no train-dev row in the train role; the role train_dev serves the 2,000", ok,
           f"train role {len(ds)} rows, {inter} of them train-dev; role train_dev {len(dsd)} rows = the file "
           f"{np.array_equal(np.sort(dsd.rows), dev)}")
    empty = OUT / "rl11" / "empty_train_dev.npy"
    empty.parent.mkdir(parents=True, exist_ok=True)
    np.save(empty, np.zeros(0, np.int64))
    cfg_e = _compose(CONFIG, fills(extra=[f"ben.train_dev={empty}"]))
    dse = from_config(cfg_e, "train", max_length=cfg_e.max_length)
    ie = np.intersect1d(dse.rows, dev).size
    record("RL11 (c) control: an empty train-dev file", ie > 0, f"the train role serves {ie} train-dev rows")
    # (d) every earlier overlay with train_dev unset, train and eval, against ben_dataset.py at b644ebf
    from lm_dataset.load_dataset import MULTIMODAL_DATASETS
    old = _old_ben_dataset()
    v1_root = MULTIMODAL_DATASETS["ben_multimodal"]["root_dir"]
    names = sorted(p.stem for p in (REPO / "conf/pretrain_vision/eo_ben").glob("*.yaml") if not p.stem.startswith("benv2_rl"))
    seen, n_cmp, n_err_same, bad, skipped = {}, 0, 0, [], []
    for nm in names:
        try:
            c = _compose(f"eo_ben/{nm}", ["finetune.init_from=/nonexistent"])
        except Exception as e:                                       # noqa: BLE001
            skipped.append(f"{nm} ({type(e).__name__})")
            continue
        b = c.get("ben") or {}
        if b.get("train_dev"):
            bad.append(f"{nm} sets train_dev")
            continue
        sig = json.dumps([OmegaConf.to_container(c.ben, resolve=False) if "ben" in c else None, c.get("seed"),
                          c.get("max_length"), c.get("dataset"),
                          OmegaConf.to_container(c.multimodal, resolve=False) if "multimodal" in c else None],
                         sort_keys=True, default=str)
        if sig in seen:
            continue
        seen[sig] = nm
        v1 = (b.get("source", None) or "v1") == "v1"
        kw = {"root": v1_root} if v1 else {}
        for role in {b.get("train_role", "ft_train"), b.get("eval_role", None)} - {None}:
            try:
                new = from_config(c, role, max_length=c.max_length, **kw)
                e_new = None
            except Exception as e:                                   # noqa: BLE001
                new, e_new = None, f"{type(e).__name__}: {e}"
            try:
                ref = old.from_config(c, role, max_length=c.max_length, **kw)
                e_old = None
            except Exception as e:                                   # noqa: BLE001
                ref, e_old = None, f"{type(e).__name__}: {e}"
            if new is None or ref is None:
                if e_new is not None and e_new == e_old:
                    n_err_same += 1
                else:
                    bad.append(f"{nm}/{role}: new {e_new}, b644ebf {e_old}")
                continue
            pos = np.random.default_rng(6).permutation(len(new))[:12]
            same = np.array_equal(new.rows, ref.rows) and _ex_equal(new, ref, pos)
            n_cmp += 1
            if not same:
                bad.append(f"{nm}/{role}")
    # A config that does not compose alone is a fragment (no finetune key); each must be a default of an overlay compared.
    compared = [seen[k] for k in seen]
    orphans = [s_ for s_ in skipped if not any(
        f"- {s_.split(' ')[0]}\n" in (REPO / f"conf/pretrain_vision/eo_ben/{c_}.yaml").read_text() for c_ in compared + names)]
    record("RL11 (d) with ben.train_dev unset, every earlier overlay's examples = b644ebf's",
           not bad and n_cmp > 0 and not orphans,
           f"{len(names)} overlays, {len(seen)} distinct BEN settings, {n_cmp} (overlay, role) datasets compared (12 "
           f"positions at epochs 0 and 1; rows), {n_err_same} raising the same error in both; fragments that do not "
           f"compose alone, each a default of composed overlays: {skipped or 'none'} (not included anywhere: "
           f"{orphans or 'none'}); differing: {bad or 'none'}")
    rl_new = from_config(cfg, "train", max_length=cfg.max_length)
    rl_old = old.from_config(cfg, "train", max_length=cfg.max_length)
    record("RL11 (d) control: the RL overlay (train_dev set) against b644ebf", not np.array_equal(rl_new.rows, rl_old.rows),
           f"{len(rl_new)} rows here, {len(rl_old)} at b644ebf")


# ================================================================================================== the model part

_M = {}


def fixture():
    """A real RLTrainer on O4b seed 42's save, built as pretrain.py builds an RL run (init_from, then continue_lora), at fp32,
    micro-batch 4, K = 8, the real counts file. Cached."""
    if "tr" in _M:
        return _M["tr"]
    from omegaconf import open_dict
    from transformers import TrainingArguments
    from eo.data.ben_dataset import from_config
    from eo.finetune.init import init_from
    from eo.rl.trainer import RLTrainer
    from model.util import load_model_from_config
    from util.config import preprocess_config
    cfg = _compose(CONFIG, fills(extra=["precision=fp32", "per_device_train_batch_size=4", "total_batch_size=4"]))
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
    cfg = preprocess_config(cfg)
    model = load_model_from_config(cfg)
    rep = init_from(model, cfg)
    ds = from_config(cfg, "train", max_length=cfg.max_length)
    out = OUT / "fixture" / time.strftime("%Y%m%d_%H%M%S")
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=4, gradient_accumulation_steps=1,
                             max_steps=2, learning_rate=1e-4, warmup_steps=0, report_to=[], remove_unused_columns=False,
                             use_cpu=DEVICE == "cpu", seed=42, data_seed=42, dataloader_num_workers=0, logging_steps=1,
                             save_steps=1)
    tr = RLTrainer(model=model, args=args, train_dataset=ds, cfg=cfg)
    _M["tr"] = (tr, ds, cfg, rep)
    return _M["tr"]


def cut_groups(tr, ds, poss):
    """The examples at `poss` (current epoch), cut as the trainer cuts them, grouped by prompt length:
    (prompts, positions, CutExamples, dataset positions) per group."""
    from eo.rl.trainer import cut_ben_batch, group_by_length
    poss = [int(p) for p in poss]
    ex = cut_ben_batch(collate(ds, poss), tr.bv)
    out = []
    for idx in group_by_length(ex):
        out.append((torch.stack([ex[i].prompt for i in idx]).to(tr.model.device),
                    torch.stack([ex[i].positions for i in idx]).to(tr.model.device), [ex[i] for i in idx],
                    [poss[i] for i in idx]))
    return out


def perturbed(model, scale: float = 0.3, seed: int = 0):
    """A copy with every trainable tensor (LoRA and the BEN rows) moved by noise of `scale` times its own SD."""
    m = copy.deepcopy(model).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.requires_grad:
                sd = float(p.float().std()) if p.numel() > 1 else 0.0
                p.add_((scale * (sd if sd > 0 else 1e-3)) * torch.randn(p.shape, generator=g).to(p.device, p.dtype))
            p.requires_grad_(False)
    return m


def grads_of(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def max_diff(ga, gb):
    return max(float((ga[n] - gb[n]).abs().max()) for n in ga)


def rl2_c():
    """In the trainer: every reward of a micro-batch is taken at the counts before its votes enter."""
    tr, ds, _, _ = fixture()
    ds.set_epoch(0)
    got = by_inputs(ds, {("S2",): 2, ("S2", "S1"): 1, ("S1", "S2"): 1}, seed=7)
    poss = got[("S2",)] + got[("S2", "S1")] + got[("S1", "S2")]
    batch = collate(ds, poss)
    before = {c: tr.counts.weights(c) for c in tr.counts.conds}
    pushed = dict(tr.counts.pushed)
    with torch.no_grad():
        tr.compute_loss(tr.model, dict(batch))
    lm = tr._last_micro
    after = {c: tr.counts.weights(c) for c in tr.counts.conds}
    used = all(np.array_equal(lm["weights"][c][i], before[c][i]) for c in before for i in (0, 1))
    d_before = d_after = 0.0
    for R, truth, sets, conds in zip(lm["R"], lm["truth"], lm["sets"], lm["conds"]):
        hb, fb = np.stack([before[c][0] for c in conds]), np.stack([before[c][1] for c in conds])
        ha, fa = np.stack([after[c][0] for c in conds]), np.stack([after[c][1] for c in conds])
        d_before = max(d_before, float(np.abs(RW.ben_reward(sets, truth, hb, fb) - R).max()))
        d_after = max(d_after, float(np.abs(RW.ben_reward(sets, truth, ha, fa) - R).max()))
    n_in = {c: sum(cs.count(c) for cs in lm["conds"]) for c in tr.counts.conds}
    acct = all(tr.counts.pushed[c] - pushed[c] == n_in[c] for c in n_in) and all(
        np.array_equal(a, b) for c in tr.counts.conds for a, b in zip(tr.counts.counts(c), tr.counts.recount(c)))
    record("RL2 (c) a micro-batch's rewards are taken before its votes enter", used and d_before <= 1e-12 and acct,
           f"the weights used = the counts before the call {used}; the rewards recomputed at them differ by {d_before:.1e}; "
           f"pushed {n_in} and the windows = their recount {acct}")
    record("RL2 (c) control: the rewards at the counts after the push", d_after > 1e-9,
           f"max |difference| {d_after:.3e}")


def rl5():
    from benv2_opt_decode import decode_steps
    from eo.eval import ben as E
    from eo.rl.sample import sample_ben
    tr, ds, _, _ = fixture()
    ds.set_epoch(0)
    got = by_inputs(ds, {("S2",): 4, ("S2", "S1"): 2, ("S1", "S2"): 2}, seed=8)
    poss = got[("S2",)] + got[("S2", "S1")] + got[("S1", "S2")]
    model, allowed = tr.model.eval(), E.allowed_ids(tr.bv)
    twin, d1, d13, n = True, [], [], 0
    for gi, (prompts, ppos, _, _) in enumerate(cut_groups(tr, ds, poss)):
        s = sample_ben(model, prompts, k=8, seed=100 + gi, position_ids=ppos)
        r = decode_steps(model, prompts, k_samples=8, seed=100 + gi, position_ids=ppos)
        twin &= np.array_equal(s["emitted"].cpu().numpy().astype(np.int8), r["emitted"])
        with torch.no_grad():
            lp, live = RO.block_logprobs(model, prompts, ppos, s["emitted"], allowed)
            d1.append((RO.sequence_logp(lp, s["emitted"], live) - s["logp"].reshape(-1)).abs())
            s13 = sample_ben(model, prompts, k=8, seed=200 + gi, position_ids=ppos, temperature=1.3)
            lp13, live13 = RO.block_logprobs(model, prompts, ppos, s13["emitted"], allowed)
            d13.append((RO.sequence_logp(lp13, s13["emitted"], live13) - s13["logp"].reshape(-1)).abs())
        n += prompts.shape[0]
    m1, m13 = float(torch.cat(d1).mean()), float(torch.cat(d13).mean())
    record("RL5 on-policy at fp32", twin and m1 <= 1e-4,
           f"{n} prompts x K = 8 ({DEVICE}): sample_ben's blocks = decode_steps' for the same seeds {twin}; mean |trainer "
           f"log-prob - sampler log-prob| {m1:.2e} nats (max {float(torch.cat(d1).max()):.2e})")
    record("RL5 control: sampled at temperature 1.3", m13 > 0.1, f"mean |difference| {m13:.4f} nats")


def _replicated(model, ref, E, prompts, ppos, emitted, w, beta, allowed):
    """Each (input, sample) sequence alone: the prompt and its tokens in one forward, the restricted log-probs step by
    step (eo/eval/ben._restricted), and the exact KL over the 20 at each step against `ref` (no grad)."""
    B, K, _ = emitted.shape
    allowed_t = torch.tensor(allowed, device=prompts.device)
    L = prompts.shape[1]
    total = 0.0
    for b in range(B):
        for k in range(K):
            e = emitted[b, k]
            m = int((e >= 0).sum())
            toks = allowed_t[e[: m - 1].clamp(min=0)] if m > 1 else torch.zeros(0, dtype=torch.long, device=prompts.device)
            ids = torch.cat([prompts[b], toks]).unsqueeze(0)
            pos = torch.cat([ppos[b], ppos[b, -1] + 1 + torch.arange(len(toks), device=prompts.device)]).unsqueeze(0)
            lg = model(input_ids=ids, position_ids=pos).logits[0, L - 1: L - 1 + m]
            with torch.no_grad():
                lq = ref(input_ids=ids, position_ids=pos).logits[0, L - 1: L - 1 + m]
            last, lsum, kl = -1, 0.0, 0.0
            for t in range(m):
                lt = E._restricted(lg[t: t + 1], torch.tensor([last], device=prompts.device), allowed)[0]
                qt = E._restricted(lq[t: t + 1], torch.tensor([last], device=prompts.device), allowed)[0]
                y = int(e[t])
                lsum = lsum + lt[y]
                fin = torch.isfinite(lt)
                kl = kl + (lt[fin].exp() * (lt[fin] - qt[fin])).sum()
                if y < N_CLS:
                    last = y
            total = total - float(w[b, k]) * lsum + beta * kl
    return total / (B * K)


def _shared(model, ref, prompts, ppos, emitted, w, beta, allowed, wrong_order=False):
    lp, live = RO.block_logprobs(model, prompts, ppos, emitted, allowed, wrong_order=wrong_order)
    with torch.no_grad():
        lq, _ = RO.block_logprobs(ref, prompts, ppos, emitted, allowed, wrong_order=wrong_order)
    loss, _, kl = RO.rl_terms(lp, lq, live, emitted, torch.as_tensor(w, dtype=torch.float32), beta)
    return loss, float(kl.mean())


def _trainer_loss(model, ref, groups, em, w, beta, allowed, K):
    """The trainer's composition: per length group the micro-batch's rl_terms, weighted by its share of the samples."""
    n_all = sum(g[0].shape[0] for g in groups) * K
    loss = 0.0
    for (prompts, ppos, _, _), e, ww in zip(groups, em, w):
        lp, live = RO.block_logprobs(model, prompts, ppos, e, allowed)
        with torch.no_grad():
            lq, _ = RO.block_logprobs(ref, prompts, ppos, e, allowed)
        lg, _, _ = RO.rl_terms(lp, lq, live, e, torch.as_tensor(ww, dtype=torch.float32), beta)
        loss = loss + lg * (prompts.shape[0] * K / n_all)
    return loss


def rl6():
    from eo.eval import ben as E
    from eo.rl.sample import sample_ben
    tr, ds, _, _ = fixture()
    model, allowed = tr.model, E.allowed_ids(tr.bv)
    model.eval()
    ref = _M.setdefault("pert", perturbed(model))
    beta, K = 1.0, 4
    ds.set_epoch(0)
    # (i) shared against replicated, each condition: 2 inputs x K = 4 (X2's sizes), beta 1 against the perturbed reference
    got = by_inputs(ds, {("S2",): 2, ("S2", "S1"): 1, ("S1", "S2"): 1}, seed=9)
    for gi, (prompts, ppos, ex, _) in enumerate(cut_groups(tr, ds, got[("S2",)] + got[("S2", "S1")] + got[("S1", "S2")])):
        cond = ex[0].cond
        s = sample_ben(model, prompts, k=K, seed=300 + gi, position_ids=ppos)
        w = torch.randn(prompts.shape[0], K, generator=torch.Generator().manual_seed(1)).numpy()
        res = {}
        for name, fn in (("replicated", lambda: (_replicated(model, ref, E, prompts, ppos, s["emitted"], w, beta, allowed), None)),
                         ("shared", lambda: _shared(model, ref, prompts, ppos, s["emitted"], w, beta, allowed)),
                         ("wrong", lambda: _shared(model, ref, prompts, ppos, s["emitted"], w, beta, allowed, True))):
            model.zero_grad(set_to_none=True)
            t0 = time.time()
            loss, kl = fn()
            loss.backward()
            res[name] = (float(loss), grads_of(model), kl, time.time() - t0)
        g_r, g_s, g_w = res["replicated"][1], res["shared"][1], res["wrong"][1]
        scale = max(float(v.abs().max()) for v in g_r.values())
        ds_, dw_ = max_diff(g_s, g_r), max_diff(g_w, g_r)
        dl = abs(res["shared"][0] - res["replicated"][0])
        record(f"RL6 (i) shared = replicated, {cond}", set(g_r) == set(g_s) and dl <= 1e-5 * max(1.0, abs(res["replicated"][0]))
               and ds_ <= 1e-4 * scale,
               f"{prompts.shape[0]} x K = {K}, prompt {prompts.shape[1]} tokens, beta {beta}, mean KL to the reference "
               f"{res['shared'][2]:.4f}: loss {res['shared'][0]:.6f} vs {res['replicated'][0]:.6f}; gradients max |diff| "
               f"{ds_:.2e} = {ds_ / scale:.1e} of the largest ({len(g_r)} tensors); seconds {res['replicated'][3]:.0f} / "
               f"{res['shared'][3]:.0f}")
        record(f"RL6 (i) control {cond}: the cache expanded in the wrong order", dw_ > 1e-2 * scale,
               f"gradients max |diff| {dw_ / scale:.2f} of the largest")
    # (ii) 8 micro-batches of 2 inputs against one batch of 16, the trainer's length groups
    poss = [int(p) for p in np.random.default_rng(10).permutation(len(ds))[:16]]
    full = cut_groups(tr, ds, poss)
    em_full, w_full = [], []
    for gi, (prompts, ppos, _, _) in enumerate(full):
        em_full.append(sample_ben(model, prompts, k=K, seed=400 + gi, position_ids=ppos)["emitted"])
        w_full.append(torch.randn(prompts.shape[0], K, generator=torch.Generator().manual_seed(2 + gi)).numpy())
    # each input's samples and weight, so the micro-batches reuse them exactly
    per = {}
    for (_, _, _, ps), e, ww in zip(full, em_full, w_full):
        for i, p in enumerate(ps):
            per[p] = (e[i], ww[i])
    model.zero_grad(set_to_none=True)
    t0 = time.time()
    lf = _trainer_loss(model, ref, full, em_full, w_full, beta, allowed, K)
    lf.backward()
    g_full, t_full = grads_of(model), time.time() - t0
    model.zero_grad(set_to_none=True)
    t0 = time.time()
    lsum, mixed = 0.0, 0
    for m in range(8):
        mg = cut_groups(tr, ds, poss[2 * m: 2 * m + 2])
        mixed += len(mg) > 1
        em = [torch.stack([per[p][0] for p in g[3]]) for g in mg]
        ww = [np.stack([per[p][1] for p in g[3]]) for g in mg]
        lm = _trainer_loss(model, ref, mg, em, ww, beta, allowed, K) / 8          # HF: / gradient_accumulation_steps
        lm.backward()
        lsum += float(lm)
    g_micro, t_micro = grads_of(model), time.time() - t0
    scale = max(float(v.abs().max()) for v in g_full.values())
    d = max_diff(g_micro, g_full)
    dc = max(float((8 * g_micro[n] - g_full[n]).abs().max()) for n in g_full)
    record("RL6 (ii) 8 micro-batches of 2 = one batch of 16", abs(lsum - float(lf)) <= 1e-5 * max(1.0, abs(float(lf)))
           and d <= 1e-4 * scale,
           f"{len(full)} length groups in the batch, {mixed} of the 8 micro-batches mixed: loss {lsum:.6f} vs {float(lf):.6f}; "
           f"gradients max |diff| {d / scale:.1e} of the largest; seconds {t_full:.0f} / {t_micro:.0f}")
    record("RL6 (ii) control: the micro-batches summed without HF's division", dc > 1e-2 * scale,
           f"gradients max |diff| {dc / scale:.2f} of the largest")
    # (iii) HF's training_step divides the RL loss by the accumulation steps (model_accepts_loss_kwargs False)
    got = by_inputs(ds, {("S2",): 1, ("S2", "S1"): 1}, seed=11)
    batch = collate(ds, got[("S2",)] + got[("S2", "S1")])
    snap = copy.deepcopy(tr.rl_state())
    ga0, acc0 = tr.args.gradient_accumulation_steps, tr.model_accepts_loss_kwargs

    def step(ga, accepts):
        tr.load_rl_state(copy.deepcopy(snap))
        tr.args.gradient_accumulation_steps = ga
        tr.model_accepts_loss_kwargs = accepts
        model.zero_grad(set_to_none=True)
        loss = tr.training_step(model, dict(batch))
        return float(loss), grads_of(model)
    try:
        l1, g1 = step(1, False)
        l4, g4 = step(4, False)
        lc, gc = step(4, True)
    finally:
        tr.args.gradient_accumulation_steps, tr.model_accepts_loss_kwargs = ga0, acc0
        tr.load_rl_state(copy.deepcopy(snap))
        model.zero_grad(set_to_none=True)
    sc = max(float(v.abs().max()) for v in g1.values())
    d4 = max(float((g4[n] - g1[n] / 4).abs().max()) for n in g1)
    d_c = max(float((gc[n] - g1[n] / 4).abs().max()) for n in g1)
    record("RL6 (iii) HF divides the RL loss by the accumulation steps", d4 <= 1e-6 * sc and abs(l4 - l1 / 4) <= 1e-6 * max(1, abs(l1)),
           f"training_step at 4 steps: loss {l4:.6f} = {l1:.6f} / 4, gradients max |g4 - g1 / 4| {d4 / sc:.1e} of the largest")
    record("RL6 (iii) control: the model declared to take loss kwargs", d_c > 0.5 * sc / 4,
           f"gradients max |g - g1 / 4| {d_c / sc:.2f} of the largest (undivided)")


def _cell_kl(lp, lq, live):
    """(n, Tm) exact KL at each step over the 20 (0 where not live)."""
    fin = torch.isfinite(lp)
    z = torch.zeros_like(lp)
    kl = (lp.exp() * (torch.where(fin, lp, z) - torch.where(fin, lq, z))).sum(-1)
    return torch.where(live, kl, torch.zeros_like(kl))


def rl7():
    from eo.eval import ben as E
    from eo.finetune.init import build_finetuned
    from eo.rl.sample import sample_ben
    tr, ds, _, _ = fixture()
    allowed = E.allowed_ids(tr.bv)
    ds.set_epoch(0)
    got = by_inputs(ds, {("S2",): 2, ("S2", "S1"): 1, ("S1", "S2"): 1}, seed=12)
    groups = cut_groups(tr, ds, got[("S2",)] + got[("S2", "S1")] + got[("S1", "S2")])
    # (a) the trainer's policy and its reference
    mx, n_cells = 0.0, 0
    with torch.no_grad():
        for gi, (prompts, ppos, _, _) in enumerate(groups):
            s = sample_ben(tr.model, prompts, k=8, seed=500 + gi, position_ids=ppos)
            lp, live = RO.block_logprobs(tr.model, prompts, ppos, s["emitted"], allowed)
            lq, _ = RO.block_logprobs(tr.ref, prompts, ppos, s["emitted"], allowed, autocast=tr.ref_autocast)
            mx = max(mx, float(_cell_kl(lp, lq, live).abs().max()))
            n_cells += int(live.sum())
    record("RL7 (a) KL = 0 between the trainer's policy and its reference", mx <= 1e-7,
           f"max per-step KL {mx:.1e} over {n_cells} sampled steps")
    # (b) a perturbed policy against the start: the exact KL summed over the sampled steps against Monte Carlo
    pol = _M.setdefault("pert", perturbed(tr.model))
    exact, mc, var, seq_d, n_cells = 0.0, 0.0, 0.0, 0.0, 0
    g = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for gi, (prompts, ppos, _, _) in enumerate(groups):
            s = sample_ben(pol, prompts, k=8, seed=600 + gi, position_ids=ppos)
            lp, live = RO.block_logprobs(pol, prompts, ppos, s["emitted"], allowed)
            lq, _ = RO.block_logprobs(tr.model, prompts, ppos, s["emitted"], allowed)
            ck = _cell_kl(lp, lq, live)
            seq_d = max(seq_d, float((RO.sequence_kl(lp, lq, live) - ck.sum(1)).abs().max()))
            cells = live.nonzero()
            P = lp[cells[:, 0], cells[:, 1]].exp().cpu()                       # (c, 20)
            F = (torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))
                 - torch.where(torch.isfinite(lq), lq, torch.zeros_like(lq)))[cells[:, 0], cells[:, 1]].cpu()
            x = torch.multinomial(P, 100_000, replacement=True, generator=g)    # (c, 1e5)
            f = F.gather(1, x).double()
            exact += float(ck[cells[:, 0], cells[:, 1]].double().sum())
            mc += float(f.mean(1).sum())
            var += float((f.var(1) / f.shape[1]).sum())
            n_cells += cells.shape[0]
    se = math.sqrt(var)
    record("RL7 (b) the exact KL against Monte Carlo (1e5 draws a step)", abs(mc - exact) <= 3 * se and seq_d <= 1e-5,
           f"perturbed policy, {n_cells} sampled steps: exact {exact:.5f}, Monte Carlo {mc:.5f} (SE {se:.5f}, "
           f"{abs(mc - exact) / se:.2f} SE); sequence_kl = the sum of its steps to {seq_d:.1e}")
    # (c) control: the reference swapped for O4b seed 43's save
    m43, _ = build_finetuned(CONFIG, str(START_S43), device=str(tr.model.device), overrides=fills())
    kls = []
    with torch.no_grad():
        for gi, (prompts, ppos, _, _) in enumerate(groups):
            s = sample_ben(tr.model, prompts, k=8, seed=500 + gi, position_ids=ppos)
            lp, live = RO.block_logprobs(tr.model, prompts, ppos, s["emitted"], allowed)
            lq, _ = RO.block_logprobs(m43, prompts, ppos, s["emitted"], allowed)
            kls.append(RO.sequence_kl(lp, lq, live))
    k43 = float(torch.cat(kls).mean())
    del m43
    record("RL7 (c) control: the reference swapped for O4b seed 43's save", k43 > 0.01,
           f"mean KL per sample at step 0 {k43:.4f}")


def rl9():
    from transformers import LlamaConfig, LlamaForCausalLM
    from eo.eval import ben as E
    from eo.rl.sample import sample_ben
    tr, ds, _, _ = fixture()
    bv = tr.bv
    torch.manual_seed(0)
    tiny = LlamaForCausalLM(LlamaConfig(vocab_size=int(tr.model.config.vocab_size), hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                        max_position_embeddings=512, tie_word_embeddings=True)).float().eval()
    ref = copy.deepcopy(tiny)
    for p in ref.parameters():
        p.requires_grad_(False)
    allowed = E.allowed_ids(bv)
    ds.set_epoch(0)
    got = by_inputs(ds, {("S2",): 8}, seed=14)
    (prompts, ppos, ex, _), = cut_groups(tr, ds, got[("S2",)])
    prompts, ppos = prompts.cpu(), ppos.cpu()
    s = sample_ben(tiny, prompts, k=8, seed=700, position_ids=ppos)
    hit, fa = RW.BenCounts.from_npz(COUNTS).weights("S2")
    R = RW.ben_reward(s["sets"].numpy(), RW.masks_to_bool([e.truth for e in ex]), hit, fa)
    A = RO.loo_advantages(R)
    w = A / math.sqrt(float((A ** 2).mean()))
    snap = copy.deepcopy(tiny.state_dict())
    em = s["emitted"]

    def logp_all():
        with torch.no_grad():
            lp, live = RO.block_logprobs(tiny, prompts, ppos, em, allowed)
            return RO.sequence_logp(lp, em, live).reshape(8, 8)

    lp0 = logp_all()

    def isolated(sign, lr=1e-3):
        dl = np.zeros((8, 8))
        for b in range(8):
            for k in range(8):
                if A[b, k] == 0:
                    continue
                tiny.zero_grad(set_to_none=True)
                e1 = em[b: b + 1, k: k + 1]
                lp, live = RO.block_logprobs(tiny, prompts[b: b + 1], ppos[b: b + 1], e1, allowed)
                with torch.no_grad():
                    lq, _ = RO.block_logprobs(ref, prompts[b: b + 1], ppos[b: b + 1], e1, allowed)
                loss, _, _ = RO.rl_terms(lp, lq, live, e1, torch.tensor([sign * w[b, k]], dtype=torch.float32), 0.05)
                loss.backward()
                with torch.no_grad():
                    for p in tiny.parameters():
                        if p.grad is not None:
                            p.sub_(lr * p.grad)
                with torch.no_grad():
                    lp2, live2 = RO.block_logprobs(tiny, prompts[b: b + 1], ppos[b: b + 1], e1, allowed)
                    dl[b, k] = float(RO.sequence_logp(lp2, e1, live2)) - float(lp0[b, k])
                tiny.load_state_dict(snap)
        return dl

    def shares(dl):
        pos, neg = A > 0, A < 0
        return float((dl[pos] > 0).mean()), float((dl[neg] < 0).mean()), int(pos.sum()), int(neg.sum())

    dl = isolated(+1)
    up, down, npos, nneg = shares(dl)
    # the joint step on the mean loss over the 64 (the trainer's form), at 64 times the isolated LR
    tiny.zero_grad(set_to_none=True)
    lp, live = RO.block_logprobs(tiny, prompts, ppos, em, allowed)
    with torch.no_grad():
        lq, _ = RO.block_logprobs(ref, prompts, ppos, em, allowed)
    loss, _, _ = RO.rl_terms(lp, lq, live, em, torch.as_tensor(w, dtype=torch.float32), 0.05)
    loss.backward()
    with torch.no_grad():
        for p in tiny.parameters():
            if p.grad is not None:
                p.sub_(64e-3 * p.grad)
    jup, jdown, _, _ = shares((logp_all() - lp0).numpy())
    tiny.load_state_dict(snap)
    med = float(np.median(np.abs(dl[A != 0])))
    record("RL9 the direction of an isolated step", up >= 0.95 and down >= 0.95 and med > 1e-5,
           f"tiny model, 8 S2 inputs x K = 8 ({npos} with A > 0, {nneg} with A < 0; R at the counts' S2 weights): log-prob "
           f"up for {up:.1%} of A > 0, down for {down:.1%} of A < 0 (median |change| {med:.1e}); beside, one joint step: "
           f"{jup:.1%} and {jdown:.1%}")
    cup, cdown, _, _ = shares(isolated(-1))
    record("RL9 control: the sign flipped", not (cup >= 0.95 and cdown >= 0.95), f"{cup:.1%} and {cdown:.1%}")


def rl10_trainer():
    from eo.rl.trainer import FIVE_KEYS
    tr, ds, _, _ = fixture()
    # (a) the batch: collated batches are exactly the five keys, and a sixth is refused
    keys_ok = True
    for ep in (0, 1):
        ds.set_epoch(ep)
        for b0 in range(0, 32, 8):
            keys_ok &= set(collate(ds, range(b0, b0 + 8))) == set(FIVE_KEYS)
    ds.set_epoch(0)
    batch = dict(collate(ds, range(4)))
    try:
        with torch.no_grad():
            tr.compute_loss(tr.model, {**batch, "rows": torch.zeros(4, dtype=torch.long)})
        refused = False
    except RuntimeError:
        refused = True
    record("RL10 (a) the closed five-key batch", keys_ok and refused,
           f"8 collated batches (epochs 0 and 1) are the five keys {keys_ok}; a sixth key refused {refused} (the five-key "
           f"batch is accepted: RL2 (c))")
    # (b) rl_state round-trips through a file
    sd = tr.rl_state()
    f = OUT / "rl10" / "rl_state.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, f)
    sd2 = torch.load(f, weights_only=False)
    tr.counts.push("S2", [0], [0])
    tr.sigma.add(10 ** 6, np.ones(8))
    tr.micro += 7
    tr.load_rl_state(sd2)
    back = _same(tr.rl_state(), sd)
    bad = copy.deepcopy(sd2)
    bad["counts"]["dec/S2"][5] ^= 1
    try:
        tr.load_rl_state(bad)
        tampered = False
    except ValueError:
        tampered = True
    tr.load_rl_state(sd2)
    record("RL10 (b) rl_state round-trips", back, f"the counts windows, sigma's history and the micro-batch counter "
                                                  f"restored exactly after a change {back}")
    record("RL10 (b) control: a tampered window entry", tampered, f"refused {tampered}")


def rl10_pretrain():
    """pretrain.py, 2 updates on CPU (micro-batch 2, accumulation 2, K 4): the run writes its record, one line per update
    and rl_state.pt in its checkpoint."""
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_rl/{time.strftime('%Y%m%d_%H%M%S')}_rl10"
    od = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": od.name, "output_dir": rel, "wandb_run_name": od.name, "wandb": "false",
          "finetune.init_from": str(BASE), "finetune.continue_from": str(START), "rl.counts": str(COUNTS),
          "rl.counts_sha256": RW.sha256_file(COUNTS), "rl.k": "4", "learning_rate": "1e-4", "num_train_steps": "2",
          "stop_steps": "2", "num_warmup_steps": "0", "save_steps": "2", "total_batch_size": "4",
          "per_device_train_batch_size": "2", "logging_steps": "1", "dataloader_num_workers": "0", "precision": "fp32",
          "seed": "42", "hydra.run.dir": f"{od}/hydra"}
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", CONFIG] \
        + [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=5400)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pretrain.log").write_text(r.stdout + r.stderr)
    st = od / "trainer_state.json"
    hist = json.loads(st.read_text())["log_history"] if st.exists() else []
    losses = [h["loss"] for h in hist if "loss" in h]
    rec = json.loads((od / "rl_record.json").read_text()) if (od / "rl_record.json").exists() else {}
    ups = [json.loads(x) for x in (od / "rl_updates.jsonl").read_text().splitlines()] if (od / "rl_updates.jsonl").exists() else []
    sp = od / "checkpoint-2" / "rl_state.pt"
    state_ok, detail_state = False, "no rl_state.pt"
    if sp.exists():
        sd = torch.load(sp, weights_only=False)
        bc = RW.BenCounts.from_npz(COUNTS)
        try:
            bc.load_state_dict(sd["counts"])
            counts_ok = True
        except ValueError:
            counts_ok = False
        state_ok = (counts_ok and int(sd["micro"]) == 4 and sum(sd["counts"][f"pushed/{c}"] for c in bc.conds) == 8
                    and sorted(int(h[0]) for h in sd["sigma"]["hist"]) == [0, 1] and int(sd["update"]) == 2)
        detail_state = (f"rl_state: micro {sd['micro']}, pushed {[sd['counts'][f'pushed/{c}'] for c in bc.conds]}, sigma's "
                        f"updates {[h[0] for h in sd['sigma']['hist']]}, windows = their recount {counts_ok}")
    ok = (r.returncode == 0 and len(losses) == 2 and all(math.isfinite(x) for x in losses) and bool(rec)
          and rec.get("reference_trainable_digest") == rec.get("policy_trainable_digest_at_start")
          and rec.get("counts_sha256") == RW.sha256_file(COUNTS) and rec.get("gradient_accumulation_steps") == 2
          and len(ups) == 2 and [u["update"] for u in ups] == [1, 2] and all(u["inputs"] == 4 and u["samples"] == 16 for u in ups)
          and state_ok)
    record("RL10 (c) pretrain.py, 2 updates on CPU", ok,
           f"exit {r.returncode}; losses {[round(x, 5) for x in losses]}; record written {bool(rec)} (accumulation "
           f"{rec.get('gradient_accumulation_steps')}); updates logged {[(u['update'], u['inputs'], u['samples']) for u in ups]}; "
           f"{detail_state}; {time.time() - t0:.0f} s; log {od / 'pretrain.log'}")


# ================================================================================================== RL12 (read)

def _decode(path: Path):
    z = np.load(path)
    return {k: z[k] for k in z.files}, json.loads(path.with_suffix(".json").read_text())


def rl12(d: Path):
    """The smoke's read (docs/plans/paper_c_rl.md R1, RL12, written before its numbers). `d` holds start_s0, start_s1,
    final_s0 and perm_final_s0 (rl_read.py decode of the 64 inputs, both conditions, view 0, K = 8) and the runs'
    rl_updates.jsonl as rl_updates.jsonl and perm_rl_updates.jsonl."""
    dec = {n: _decode(d / f"{n}.npz") for n in ("start_s0", "start_s1", "final_s0", "perm_final_s0")}
    ref = dec["start_s0"][0]
    same = all(np.array_equal(v[0]["rows"], ref["rows"]) and np.array_equal(v[0]["cond"], ref["cond"])
               and np.array_equal(v[0]["truth"], ref["truth"]) for v in dec.values())
    bc = RW.BenCounts.from_npz(COUNTS)
    w = {c: bc.weights(c) for c in bc.conds}

    def unit_means(z):
        cond = z["cond"].astype(str)
        hit = np.stack([w[c][0] for c in cond])
        fa = np.stack([w[c][1] for c in cond])
        return RW.ben_reward(z["sets"].astype(bool), z["truth"].astype(bool), hit, fa).mean(1)     # (units,)

    m = {n: unit_means(v[0]) for n, v in dec.items()}
    n_u = len(m["start_s0"])
    se = float(np.std(m["start_s0"] - m["start_s1"], ddof=1) / math.sqrt(n_u))
    gain = float(m["final_s0"].mean() - m["start_s0"].mean())
    gperm = float(m["perm_final_s0"].mean() - m["start_s0"].mean())
    saves = {n: v[1].get("save_weights_sha256") for n, v in dec.items()}
    start_same = saves["start_s0"] == saves["start_s1"] and saves["final_s0"] != saves["start_s0"]
    record("RL12 the learning check", same and n_u == 128 and start_same and gain > 4 * se,
           f"{n_u} (input, condition) units at the initial counts: start {m['start_s0'].mean():.5f} (seed 1: "
           f"{m['start_s1'].mean():.5f}), after 50 updates {m['final_s0'].mean():.5f}: gain {gain:.5f} points = "
           f"{gain / se:.1f} SE (SE {se:.5f}, the 4-SE bar {4 * se:.5f})")
    record("RL12 control: the advantages permuted", gperm <= 4 * se, f"gain {gperm:.5f} points = {gperm / se:.1f} SE")
    for tag, f, rf in (("RL", d / "rl_updates.jsonl", d / "rl_record.json"),
                       ("perm", d / "perm_rl_updates.jsonl", d / "perm_rl_record.json")):
        ups = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        rec = json.loads(rf.read_text()) if rf.exists() else {}
        prec = rec.get("precision")
        bar = {"fp32": 1e-4, "bf16": 0.005}.get(prec, float("nan"))      # RL5's bounds at the run's precision
        t = np.array([u["time"] for u in ups])
        per = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
        onp = np.array([u["onpolicy_abs_dlogp"] for u in ups])
        peak = max((u.get("peak_mem_gib") or 0) for u in ups)
        epoch_h = per * 282 / 3600
        ok = tag != "RL" or (onp.mean() <= bar and epoch_h <= 2 * 0.4)
        record(f"RL12 beside, the {tag} run's cost and on-policy gap", ok,
               f"{len(ups)} updates at {prec} on {rec.get('device')}: {per:.2f} s an update (median) -> {epoch_h:.3f} "
               f"A100-hours an epoch of 282 updates (the estimate 0.4, the bar 0.8); peak memory {peak:.1f} GiB; on-policy "
               f"|dlogp| mean {onp.mean():.2e}, max {onp.max():.2e} nats (RL5's bar at {prec}: {bar:.0e}); the first "
               f"update's KL {ups[0]['kl']:.2e}; reward {ups[0]['reward']:.5f} -> {ups[-1]['reward']:.5f}")


# ================================================================================================== RL22 (R2's read)

#: O7's reads of O4b seed 42 as docs/plans/paper_c_rl.md R2 quotes them (val, view 0; macro F1 at 0.5 of the marginal)
O7_QUOTED = {("S2", 8): 64.21, ("S2", 64): 65.48, ("S1S2", 8): 66.44, ("S1S2", 64): 66.94}
O7_KIT = Path("/data/enric/rcp_a4ben/opt")
KIT = Path("/data/enric/reports/paper_c/rl/kit")      # RL's RCP kit: WT_rl<k>.txt lists what a checkout takes from here
O7_SOURCE = O7_KIT / "A4BO3_SOURCE.txt"        # O7's RCP checkout code_a4bo3, file by file (sync_code_a4bo.sh)
O7_GIT_HEAD = "627ca50f37e2010fadf263fb5a5f49dbf541c3a1"   # code_a4bo3's git HEAD: a file not in its SOURCE is this blob
#: keys the RL overlay may change against O7's decode config; none of them is read when a save is built or prompted
RL_ONLY = ("ben.eval_role", "ben.conditions", "ben.train_dev", "finetune.continue_from", "rl.", "precision",
           "learning_rate", "num_train_steps", "stop_steps", "num_warmup_steps", "lr_scheduler_kwargs.", "save_steps",
           "per_device_train_batch_size", "eval_on_start", "wandb_project")


def _flat(cfg) -> dict:
    from omegaconf import OmegaConf
    out = {}

    def walk(x, pre):
        if isinstance(x, dict) and x:
            for k, v in x.items():
                walk(v, f"{pre}{k}.")
        else:
            out[pre[:-1]] = x
    walk(OmegaConf.to_container(cfg, resolve=False), "")
    return out


def _cfg_diff(a: dict, b: dict) -> list:
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def _o7_expected(rel: str):
    """The SHA-256 of `rel` in O7's checkout code_a4bo3: its SOURCE's entry, else the git HEAD's blob (None if absent)."""
    for line in O7_SOURCE.read_text().splitlines():
        if line and not line.startswith("#") and line.split()[1] == rel:
            return line.split()[0]
    r = subprocess.run(["git", "-C", str(GIT_REPO), "show", f"{O7_GIT_HEAD}:{rel}"], capture_output=True)
    return __import__("hashlib").sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def _defaults_chain(name: str) -> list:
    """The YAML files a config name composes from, following its `defaults:` lists (relative to its group, or absolute
    from conf/pretrain_vision); `_self_` and the hydra group entries are skipped."""
    import yaml
    root = REPO / "conf/pretrain_vision"
    seen, todo = [], [name]
    while todo:
        n = todo.pop()
        f = root / f"{n}.yaml"
        if f in seen:
            continue
        seen.append(f)
        doc = yaml.safe_load(f.read_text()) or {}
        group = str(Path(n).parent)
        for e in doc.get("defaults", []) or []:
            if isinstance(e, str) and e != "_self_":
                todo.append(e.lstrip("/") if e.startswith("/") else (e if group == "." else f"{group}/{e}"))
    return [str(p.relative_to(REPO)) for p in seen]


def rl22():
    """R2's read (docs/plans/paper_c_rl.md R2): O7's reader, and the train-dev decode under O7's config."""
    import benv2_opt_infer as I          # O7's own reader (eo/experiments/bigearthnet)
    import rl_read as RR
    from eo.data.ben_dataset import from_config, load_train_dev
    from eo.eval import ben as E
    # (a) O7's reader reproduces O7's stored reads of O4b seed 42 from their decodes
    o7 = json.loads((RR.OPT / "reads" / "o7" / "read.json").read_text())["per_run"][RR.O4B42]
    for (cond, k), quoted in O7_QUOTED.items():
        p = RR.o7_stored(k, cond)
        z = I.load(p)
        js = json.loads(p.with_suffix(".json").read_text())
        ours = RR.o7_read(z["truth"], z["marginal"])
        theirs = I.macro(z["truth"].astype(bool), z["marginal"].astype(np.float64) > 0.5)
        stored = 100 * js["marginal_macro_f1_at_0.5"]
        rounded = o7[cond]["k8" if k == 8 else "k64"]
        ok = (abs(ours - stored) <= 1e-9 and abs(ours - theirs) <= 1e-9 and abs(ours - rounded) <= 0.005 + 1e-9
              and abs(ours - quoted) <= 0.005 + 1e-9 and js["k"] == k and js["n"] == 4000
              and z["marginal"].shape == (4000, N_CLS) and js["autocast"] == "bf16" and "A100" in js["gpu"])
        record(f"RL22 (a) O7's read of O4b seed 42, {cond} K = {k}", ok,
               f"{ours:.12f} against the decode's own {stored:.12f} (|d| {abs(ours - stored):.1e}), O7's code "
               f"{theirs:.12f} (|d| {abs(ours - theirs):.1e}), O7's read.json {rounded} and the plan's {quoted}; "
               f"{p.relative_to(RR.OPT)}")
        dz = E.derangement(len(z["truth"]), 0)
        ctl = RR.o7_read(z["truth"][dz], z["marginal"])
        record(f"RL22 (a) control {cond} K = {k}: the truth deranged over patches", abs(ctl - stored) > 1.0,
               f"{ctl:.4f} ({ctl - stored:+.2f} points)")
    # (b) the decode config is O7's plus exactly ben.train_dev; the RL overlay builds a save as O7's config does
    base = [f"finetune.init_from={BASE}"]
    c_o7 = _flat(_compose(RR.DECODE_CONFIG, base))
    c_dec = _flat(_compose(RR.DECODE_CONFIG, base + [f"+ben.train_dev={TRAIN_DEV}"]))
    d1 = _cfg_diff(c_o7, c_dec)
    record("RL22 (b) the decode config is O7's plus exactly ben.train_dev", d1 == ["ben.train_dev"], f"differs in {d1}")
    for tag, extra in (("", []), (" control: the RL overlay with finetune.lora.alpha 16", ["finetune.lora.alpha=16"])):
        d2 = _cfg_diff(c_dec, _flat(_compose(CONFIG, fills(extra=extra))))
        stray = [k for k in d2 if not any(k == p or (p.endswith(".") and k.startswith(p)) for p in RL_ONLY)]
        if not tag:
            record("RL22 (b) an RL save builds under O7's config as under its own (they differ only in RL's keys)",
                   not stray and c_dec["mixed_precision"] is True, f"{len(d2)} keys differ, none outside {RL_ONLY}: "
                                                                   f"{stray or 'none'}; mixed_precision {c_dec['mixed_precision']}")
        else:
            record(f"RL22 (b){tag}", bool(stray), f"keys outside RL's: {stray}")
    # (c) the role train_dev under the decode config: the 2,000 rows, view 0, the index's truth, val's lattice
    cfg_dec = _compose(RR.DECODE_CONFIG, base + [f"+ben.train_dev={TRAIN_DEV}"])
    dev = load_train_dev(TRAIN_DEV)
    probe = from_config(cfg_dec, "train_dev", condition="S2", gen_s2=None)      # as eval_ben builds its probe
    idx = probe.index_frame
    tr_rows, val_rows = (np.flatnonzero(idx[r].to_numpy(bool)) for r in ("train", "val"))
    truth = RR.index_masks(dev)
    for cond in RR.CONDS:
        ds = from_config(cfg_dec, "train_dev", condition=cond, index=idx, gen_s2=None)
        trv = from_config(cfg_dec, "train", condition=cond, index=idx, gen_s2=None, rows=dev)  # the training role's views
        val = from_config(cfg_dec, "val", condition=cond, index=idx, gen_s2=None)
        pick = np.random.default_rng(22).choice(len(dev), 64, replace=False)
        v0 = sum(torch.equal(ds.prompt(int(p), cond), trv.prompt(int(p), cond, view=0)) for p in pick)
        v1 = sum(torch.equal(ds.prompt(int(p), cond), trv.prompt(int(p), cond, view=1)) for p in pick)
        t_ok = np.array_equal(np.stack([np.isin(np.arange(N_CLS), ds.classes(int(r))) for r in ds.rows]), truth)
        pos_ok = (torch.equal(ds.prompt_positions(0, cond), val.prompt_positions(0, cond))
                  and ds.prompt(0, cond).shape == val.prompt(0, cond).shape and ds.dihedral is None)
        ok = (len(dev) == 2000 and np.array_equal(ds.rows, dev) and np.isin(dev, tr_rows).all()
              and not np.isin(dev, val_rows).any() and v0 == 64 and t_ok and pos_ok)
        record(f"RL22 (c) the role train_dev, {cond}", ok,
               f"{len(ds.rows)} rows = the file's {np.array_equal(ds.rows, dev)}, all training rows, none in val; 64 prompts "
               f"= the training role's view 0: {v0}/64; truth = the index's labels {t_ok}; positions and length = val's "
               f"{pos_ok} (prompt {ds.prompt(0, cond).shape[0]} tokens)")
        record(f"RL22 (c) control {cond}: the training role's view 1; val's rows", v1 < 64 and not np.array_equal(val.rows[:2000], dev),
               f"view 1's prompts equal {v1}/64; val's first 2,000 rows equal the file's {np.array_equal(val.rows[:2000], dev)}")


def rl22_code():
    """RL22 (d): every repo file eval_ben.py's path imports, building the start under the decode config and decoding one
    train-dev prompt on the CPU, and every YAML the config composes from, equals O7's checkout code_a4bo3, except
    eo/data/ben_dataset.py (R1's train_dev option, off by default: RL11 (d) holds every earlier overlay bit-identical)."""
    import rl_read as RR
    probe = f"""
import json, sys
sys.path.insert(0, {str(REPO)!r}); sys.path.insert(0, {str(REPO / 'eo/scripts')!r})
import eval_ben  # noqa: F401  (its imports)
from eo.data.ben_dataset import from_config
from eo.eval import ben as E
from eo.finetune.init import build_finetuned
model, cfg = build_finetuned({RR.DECODE_CONFIG!r}, {str(START)!r}, device="cpu",
                             overrides=["finetune.init_from={BASE}", "+ben.train_dev={TRAIN_DEV}"])
ds = from_config(cfg, "train_dev", condition="S2", gen_s2=None)
p, pp = ds.prompt(0, "S2").unsqueeze(0), ds.prompt_positions(0, "S2").unsqueeze(0)
cc = E.cache_check(model, p, position_ids=pp)
r = E.decode_labels(model, p, k_samples=2, greedy=True, seed=0, position_ids=pp)
print("FILES " + json.dumps(sorted({{m.__file__ for m in list(sys.modules.values())
                                    if getattr(m, "__file__", None) and m.__file__.startswith({str(REPO)!r} + "/")}})))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO), env=env, capture_output=True, text=True, timeout=1800)
    line = [x for x in r.stdout.splitlines() if x.startswith("FILES ")]
    if r.returncode or not line:
        raise RuntimeError(f"the probe exited {r.returncode}: {r.stderr[-2000:]}")
    files = [str(Path(f).relative_to(REPO)) for f in json.loads(line[0][6:])]
    files = [f for f in files if not f.startswith(".venv/")]                  # the environment, not the checkout
    files += _defaults_chain(RR.DECODE_CONFIG)
    # What an RCP checkout ships (kit/sync_code_rl.sh): RL's own files from the working tree (kit/WT_rl<k>.txt), every
    # other file at the fork's HEAD. Another session's uncommitted edit to a file outside that list is never shipped.
    wt_list = sorted(KIT.glob("WT_rl*.txt"), key=lambda p: int(p.stem[5:]))[-1]
    wt = {ln.split("=")[0].strip() for ln in wt_list.read_text().splitlines() if ln.strip() and not ln.startswith("#")}

    def shipped(f):
        if f in wt:
            return RW.sha256_file(str(REPO / f))
        r = subprocess.run(["git", "-C", str(GIT_REPO), "show", f"HEAD:{f}"], capture_output=True)
        return __import__("hashlib").sha256(r.stdout).hexdigest() if r.returncode == 0 else None
    differ = [f for f in files if _o7_expected(f) != shipped(f)]
    unshipped = [f for f in files if f not in wt and shipped(f) != RW.sha256_file(str(REPO / f))]
    record("RL22 (d) the decode path's code is O7's", differ == ["eo/data/ben_dataset.py"],
           f"{len(files)} files ({len(_defaults_chain(RR.DECODE_CONFIG))} YAML), as {wt_list.name}'s checkout ships them, "
           f"against code_a4bo3: differ {differ}; beside, edited in the working tree but not shipped: {unshipped or 'none'}")
    record("RL22 (d) control: a file that changed since O7 (ben_dataset.py) is told apart",
           _o7_expected("eo/data/ben_dataset.py") != RW.sha256_file(str(REPO / "eo/data/ben_dataset.py")),
           f"O7 {_o7_expected('eo/data/ben_dataset.py')[:12]}…, now {RW.sha256_file(str(REPO / 'eo/data/ben_dataset.py'))[:12]}…")


# ================================================================================================== RL23 (R2's KL guard)

RL12_UPDATES = Path("/data/enric/reports/paper_c/rl/rl12/20261204_1059/runs/rl12_s42_20261204_1059/rl_updates.jsonl")


def _g_direct(kl_means, ns, window: int, weighted: bool = True):
    """G at every update, counted directly from the per-update means: the samples of the last `window` updates
    (`weighted` False is the control: the plain mean of the per-update means)."""
    out = []
    for t in range(len(kl_means)):
        lo = max(0, t - window + 1)
        k, n = np.asarray(kl_means[lo: t + 1], np.float64), np.asarray(ns[lo: t + 1], np.float64)
        out.append(float((k * n).sum() / n.sum()) if weighted else float(k.mean()))
    return out


def _first_over(g, limit):
    return next((i + 1 for i, x in enumerate(g) if not (x <= limit)), None)


def rl23():
    """R2's KL guard: (a) the statistic and its trip; (b) the overlays and preflight."""
    # (a) a synthetic run of 40 updates: KL rising 0.04 an update, update 18 an epoch's last (128 samples) at a high
    # value, and a one-update spike to 1.6 at update 14 (one batch, not the run)
    T = 40
    ns = [512] * T
    ns[17] = 128
    kl = [0.04 * (u + 1) for u in range(T)]
    kl[13], kl[17] = 1.6, 1.4
    g = RO.KLGuard(1.0, 10)
    got = [g.add(u + 1, kl[u] * ns[u], ns[u]) for u in range(T)]
    want = _g_direct(kl, ns, 10)
    dmax = max(abs(a - b) for a, b in zip(got, want))
    trip_want = _first_over(want, 1.0)
    record("RL23 (a) G_t is the mean KL per sample over the last 10 updates' samples, and trips at the first G_t > 1.0",
           dmax <= 1e-12 and g.tripped_at == trip_want and trip_want is not None,
           f"max |G - direct count| {dmax:.1e} over {T} updates (update 18 has 128 samples); trips at {g.tripped_at}, the "
           f"direct count's first G > 1.0 at {trip_want}; the single update passes 1.0 first at {_first_over(kl, 1.0)} "
           f"(the spike)")
    unw = _g_direct(kl, ns, 10, weighted=False)
    d_unw = max(abs(a - b) for a, b in zip(got, unw))
    record("RL23 (a) control: the per-update means averaged without their sample counts", d_unw > 1e-6,
           f"max |G - unweighted| {d_unw:.4f}")
    t1, t11 = _first_over(_g_direct(kl, ns, 1), 1.0), _first_over(_g_direct(kl, ns, 11), 1.0)
    record("RL23 (a) control: a window of 1 update and of 11", t1 != g.tripped_at and t11 != g.tripped_at,
           f"window 1 trips at {t1} (the spike), window 11 at {t11}, window 10 at {g.tripped_at}")
    # edges: exactly the limit, a non-finite KL, the guard off, the order of updates
    e = RO.KLGuard(1.0, 10)
    e.add(1, 512.0, 512)
    at_limit = e.tripped_at is None
    e.add(2, 512.0 * 1.0000001, 512)
    over = e.tripped_at == 2
    nan_g = RO.KLGuard(1.0, 10)
    nan_g.add(1, 0.0, 512)
    nan_g.add(2, float("nan"), 512)
    off = RO.KLGuard(None, 10)
    off_vals = [off.add(u + 1, kl[u] * ns[u], ns[u]) for u in range(T)]
    refused = 0
    o = RO.KLGuard(1.0, 10)
    o.add(5, 1.0, 512)
    for call in (lambda: o.add(5, 1.0, 512), lambda: o.add(3, 1.0, 512), lambda: o.add(6, 1.0, 0),
                 lambda: RO.KLGuard(0.0, 10), lambda: RO.KLGuard(-1.0, 10), lambda: RO.KLGuard(float("inf"), 10),
                 lambda: RO.KLGuard(1.0, 0)):
        try:
            call()
        except ValueError:
            refused += 1
    record("RL23 (a) the edges: G_t = 1.0 does not trip, the next above it does, a nan trips, the guard off never trips",
           at_limit and over and nan_g.tripped_at == 2 and off.tripped_at is None
           and max(abs(a - b) for a, b in zip(off_vals, want)) <= 1e-12 and refused == 7,
           f"at 1.0: {'no trip' if at_limit else 'trip'}; 1.0000001 trips at {e.tripped_at}; nan trips at "
           f"{nan_g.tripped_at}; off: no trip ({off.tripped_at}), G as with the guard on; {refused}/7 bad entries and "
           f"settings refused (a repeated or earlier update, no samples, a limit of 0, -1 or inf, window 0)")
    # RL12's own log, recounted (its run ran before the guard, with the same window of updates)
    lines = [json.loads(x) for x in RL12_UPDATES.read_text().splitlines() if x.strip()]
    rc = RO.recount_kl_guard(lines, 1.0, 10)
    want12 = _g_direct([d["kl"] for d in lines], [d["samples"] for d in lines], 10)
    d12 = max(abs(a - b) for a, b in zip(rc["G"], want12))
    record("RL23 (a) the recount on RL12's log (50 updates, KL to 1.29, no guard then)",
           d12 <= 1e-12 and rc["tripped_at"] == _first_over(want12, 1.0) == 41
           and RO.recount_kl_guard(lines, None, 10)["tripped_at"] is None,
           f"G_50 {rc['G'][-1]:.4f}; it would have tripped at update {rc['tripped_at']} (the single update at "
           f"{_first_over([d['kl'] for d in lines], 1.0)}); max |recount - direct| {d12:.1e}")

    # (b) the overlays' settings, and preflight's checks of them
    from eo.train.preflight import PreflightContext, check_rl
    grid = {}
    for lr in ("3e-5", "1e-4", "3e-4", "1e-5", "1e-3"):
        c = _compose(f"eo_ben/benv2_rl_lr{lr}", fills()[:-1])
        grid[lr] = (c.rl.get("kl_guard"), c.rl.get("kl_guard_window"), c.rl.beta, c.get("save_total_limit"),
                    int(c.save_steps), int(c.num_train_steps), float(c.learning_rate))
    ok_grid = all(v[:6] == (1.0, 10, 0.05, None, 140, 562) and abs(v[6] - float(k)) < 1e-15 for k, v in grid.items())
    cb = _compose("eo_ben/benv2_rl_ctlB", fills()[:-1] + ["learning_rate=1e-4", f"rl.control_b_from={RL12_UPDATES}"])
    sm = _compose(SMOKE, fills()[:-1])
    ca = _compose("eo_ben/benv2_rl_ctlA", fills()[:-1] + ["learning_rate=1e-4"])
    record("RL23 (b) the overlays: the grid and edge runs guard at 1.0 over 10 updates; control B and RL12's smoke run "
           "without it", ok_grid and cb.rl.get("kl_guard") is None and sm.rl.get("kl_guard") is None
           and cb.rl.control == "B" and not ca.rl.enable,
           f"grid/edge (guard, window, beta, save limit, saves, updates, LR): {grid}; control B {cb.rl.get('kl_guard')}, "
           f"smoke {sm.rl.get('kl_guard')}, control A rl.enable {ca.rl.enable}")
    tmp = Path(tempfile.mkdtemp(prefix="rl23_"))
    base = {"finetune.init_from": str(BASE), "finetune.continue_from": str(START), "rl.counts": str(COUNTS),
            "rl.counts_sha256": RW.sha256_file(COUNTS), "learning_rate": 1e-4}

    def ctx(cfg="benv2_rl", ov=None):
        return PreflightContext(gpu_alias="a100", run_dir=tmp / "run", check_torch=False,
                                config_path=REPO / f"conf/pretrain_vision/eo_ben/{cfg}.yaml", overrides={**base, **(ov or {})})
    r = check_rl(ctx())
    rb = check_rl(ctx("benv2_rl_ctlB", {"rl.control_b_from": str(RL12_UPDATES)}))
    record("RL23 (b) preflight passes the grid's overlay (guard 1.0) and control B (guard off)",
           r.ok and rb.ok and "KL guard 1.0 over 10" in r.detail and "KL guard None" in rb.detail,
           f"{r.detail} | control B: {rb.detail}")
    for label, cfg, ov in (("a negative limit", "benv2_rl", {"rl.kl_guard": -1.0}),
                           ("a limit that is not a number", "benv2_rl", {"rl.kl_guard": "high"}),
                           ("a window of 0 updates", "benv2_rl", {"rl.kl_guard_window": 0}),
                           ("control B with the guard on", "benv2_rl_ctlB",
                            {"rl.control_b_from": str(RL12_UPDATES), "rl.kl_guard": 1.0}),
                           ("a save limit of 2 (saves rotated away)", "benv2_rl", {"save_total_limit": 2})):
        rc_ = check_rl(ctx(cfg, ov))
        record(f"RL23 (b) control: {label}", not rc_.ok, rc_.detail)


def _pretrain_cpu(tag: str, extra: dict, config: str = CONFIG):
    """pretrain.py on CPU as RL10 (c) runs it (micro-batch 2, accumulation 2, K 4), with `extra` overrides, launched as
    train_eo.sh launches on RCP: plain python, no ACCELERATE_* variable (they set the save format)."""
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_rl/{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    od = Path(save) / "pretrain" / rel
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_")}
    env.update(WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": od.name, "output_dir": rel, "wandb_run_name": od.name, "wandb": "false",
          "finetune.init_from": str(BASE), "finetune.continue_from": str(START), "rl.counts": str(COUNTS),
          "rl.counts_sha256": RW.sha256_file(COUNTS), "rl.k": "4", "learning_rate": "1e-3", "num_train_steps": "3",
          "stop_steps": "3", "num_warmup_steps": "0", "save_steps": "1", "total_batch_size": "4",
          "per_device_train_batch_size": "2", "logging_steps": "1", "dataloader_num_workers": "0", "precision": "fp32",
          "seed": "42", "hydra.run.dir": f"{od}/hydra", **extra}
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", config] \
        + [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=5400)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pretrain.log").write_text(r.stdout + r.stderr)
    st = od / "trainer_state.json"
    out = {"rc": r.returncode, "dir": od, "seconds": time.time() - t0,
           "step": json.loads(st.read_text())["global_step"] if st.exists() else None,
           "losses": [h["loss"] for h in json.loads(st.read_text())["log_history"] if "loss" in h] if st.exists() else [],
           "lines": [json.loads(x) for x in (od / "rl_updates.jsonl").read_text().splitlines()]
           if (od / "rl_updates.jsonl").exists() else [],
           "record": json.loads((od / "rl_record.json").read_text()) if (od / "rl_record.json").exists() else {},
           "guard": json.loads((od / "kl_guard.json").read_text()) if (od / "kl_guard.json").exists() else None,
           "ckpts": sorted(int(p.name.split("-")[1]) for p in od.glob("checkpoint-*")),
           "formats": sorted({f.name for p in od.glob("checkpoint-*") for f in p.iterdir()
                              if f.name in ("model.safetensors", "pytorch_model.bin")}),
           "rl_state": sorted(int(p.name.split("-")[1]) for p in od.glob("checkpoint-*") if (p / "rl_state.pt").exists())}
    return out


def rl23_pretrain():
    """R2's KL guard in pretrain.py (CPU): a limit of 1e-6 trips at update 2 (update 1's KL is 0: the policy is its
    reference); with save_steps 1, update 2 is a save step, so the guard's own save is what is suppressed."""
    lim = 1e-6
    on = _pretrain_cpu("rl23_guard", {"rl.kl_guard": str(lim), "rl.kl_guard_window": "10"})
    off = _pretrain_cpu("rl23_off", {"rl.kl_guard": "null"})
    def recount(run):
        rc = RO.recount_kl_guard(run["lines"], lim, 10)
        d = max((abs(a - b["kl_guard_stat"]) / max(abs(a), 1e-30) for a, b in zip(rc["G"], run["lines"])), default=None)
        return rc, d
    rc_on, d_on = recount(on)
    g = on["guard"] or {}
    G = [d["kl_guard_stat"] for d in on["lines"]]
    ok = (on["rc"] == 0 and on["step"] == 2 and [d["update"] for d in on["lines"]] == [1, 2] and d_on is not None
          and d_on <= 1e-9 and rc_on["tripped_at"] == 2 and g.get("tripped_at_update") == 2
          and g.get("statistic") == G[-1] and g.get("limit") == lim and g.get("window") == 10
          and g.get("saves_before") == [1] and on["ckpts"] == [1] and on["rl_state"] == [1]
          and on["formats"] == ["model.safetensors"] and on["record"].get("kl_guard") == lim
          and on["record"].get("kl_guard_window") == 10 and G[0] <= lim < G[1])
    record("RL23 (c) pretrain.py with the guard: it trips at update 2, stops there and writes no checkpoint at it", ok,
           f"exit {on['rc']}; HF's last step {on['step']}; updates logged {[d['update'] for d in on['lines']]}; G "
           f"{[f'{x:.3g}' for x in G]} (limit {lim}); kl_guard.json: trip at {g.get('tripped_at_update')}, statistic = the "
           f"log's {g.get('statistic') == (G[-1] if G else None)}, saves before {g.get('saves_before')}; checkpoints "
           f"{on['ckpts']} ({on['formats']}, rl_state in {on['rl_state']}); the log's G = its recount to {d_on:.1e}; "
           f"{on['seconds']:.0f} s; {on['dir']}")
    rc_off, d_off = recount(off)
    g_off = [f"{d['kl_guard_stat']:.3g}" for d in off["lines"]]
    ok_off = (off["rc"] == 0 and off["step"] == 3 and off["ckpts"] == [1, 2, 3] and off["guard"] is None
              and off["record"].get("kl_guard") is None and rc_off["tripped_at"] == 2 and d_off is not None and d_off <= 1e-9)
    record("RL23 (c) control: the same run with the guard off writes checkpoint-2 and runs on", ok_off,
           f"exit {off['rc']}; HF's last step {off['step']}; checkpoints {off['ckpts']}; no kl_guard.json "
           f"{off['guard'] is None}; its G {g_off} would trip at "
           f"{rc_off['tripped_at']}; {off['seconds']:.0f} s; {off['dir']}")


def rl25_controls():
    """R2's controls through pretrain.py on CPU, as jobs/r2_ctl.sh launches them: the overlay, the selected LR, a schedule
    of 4 updates stopped at update 2 (stop_steps, a save step), micro-batch 2, accumulation 2. Control A
    (benv2_rl_ctlA) trains with the fine-tune's own trainer: no RL record or log, finite losses, checkpoint-2 only.
    Control B (benv2_rl_ctlB, RL12's log as its weights) logs at each update RL12's mean |A / sigma| at that update as its
    mean weight, and its G_t, with the guard off. Control: the RL run at the same settings writes RL's record and log
    (A's check fails on it) and logs its own weights (B's check fails on it)."""
    ext = {"num_train_steps": "4", "stop_steps": "2", "save_steps": "2", "learning_rate": "1e-4"}
    a = _pretrain_cpu("rl25_ctlA", ext, config="eo_ben/benv2_rl_ctlA")
    b = _pretrain_cpu("rl25_ctlB", dict(ext, **{"rl.control_b_from": str(RL12_UPDATES)}), config="eo_ben/benv2_rl_ctlB")
    rl = _pretrain_cpu("rl25_rl", ext)
    w12 = {int(d["update"]): float(d["mean_abs_adv_over_sigma"])
           for d in (json.loads(x) for x in RL12_UPDATES.read_text().splitlines() if x.strip())}

    def as_a(run):          # control A's check
        return (run["rc"] == 0 and run["step"] == 2 and len(run["losses"]) == 2
                and all(math.isfinite(x) for x in run["losses"]) and not run["record"] and not run["lines"]
                and run["ckpts"] == [2] and run["formats"] == ["model.safetensors"])

    def as_b(run):          # control B's check: its weights are RL12's, update by update
        d = [abs(x["mean_abs_adv_over_sigma"] - w12[x["update"]]) / w12[x["update"]] for x in run["lines"]]
        ok = (run["rc"] == 0 and run["step"] == 2 and [x["update"] for x in run["lines"]] == [1, 2] and max(d) <= 1e-9
              and all(x["kl_guard_stat"] is not None and math.isfinite(x["kl_guard_stat"]) for x in run["lines"])
              and run["guard"] is None and run["ckpts"] == [2] and run["formats"] == ["model.safetensors"])
        return ok, (max(d) if d else None)

    record("RL25 control A through pretrain.py (CPU): the fine-tune's trainer, stopped at its save at update 2", as_a(a),
           f"exit {a['rc']}; HF's last step {a['step']}; losses {[round(x, 5) for x in a['losses']]}; RL record "
           f"{bool(a['record'])}, RL log {len(a['lines'])} lines; checkpoints {a['ckpts']} ({a['formats']}); "
           f"{a['seconds']:.0f} s; {a['dir']}")
    ok_b, d_b = as_b(b)
    record("RL25 control B through pretrain.py (CPU): its weight at each update is RL12's mean |A / sigma| there, the "
           "guard off", ok_b and b["record"].get("control") == "B" and b["record"].get("kl_guard") is None,
           f"exit {b['rc']}; HF's last step {b['step']}; weights {[round(x['mean_abs_adv_over_sigma'], 6) for x in b['lines']]}"
           f" against RL12's {[round(w12[u], 6) for u in (1, 2)]} (max relative difference {d_b}); G "
           f"{[x['kl_guard_stat'] for x in b['lines']]}; record control {b['record'].get('control')}, guard "
           f"{b['record'].get('kl_guard')}; checkpoints {b['ckpts']} ({b['formats']}); {b['seconds']:.0f} s; {b['dir']}")
    ok_rb, d_rb = as_b(rl)
    record("RL25 control: the RL run at the same settings fails both checks (RL's record and log; its own weights)",
           rl["rc"] == 0 and not as_a(rl) and not ok_rb and bool(rl["record"]),
           f"exit {rl['rc']}; RL record {bool(rl['record'])}, log {len(rl['lines'])} lines; weights "
           f"{[round(x['mean_abs_adv_over_sigma'], 6) for x in rl['lines']]} (relative difference to RL12's up to "
           f"{d_rb}); {rl['seconds']:.0f} s; {rl['dir']}")


# ================================================================================================== RL24 (R2's selection)

NOISE_TDEV = Path("/data/enric/reports/paper_c/rl/r2/20261204_1226/tdev")


def _cell(lr, u, sdev, label=None):
    return {"label": label or f"lr{lr:g}", "lr": lr, "beta": 0.05, "update": u, "S_dev": sdev, "S2": sdev, "S1S2": sdev}


def _fake_run(root: Path, label: str, kl, trip_recorded=None, saves=None, seed=0, guard=1.0, tamper_at=None,
              stamp="20991231_0000"):
    """A fake R2 stamp dir holding one run: RL12's record with the unit's settings, a log with the given KL per update
    (G_t as the trainer writes it), kl_guard.json if `trip_recorded`, and the noise floor's seed-0 decode as each save's."""
    import rl_read as RR
    lr, beta = RR.parse_label(label)
    sd = root / stamp
    rd = sd / "runs" / label
    rd.mkdir(parents=True, exist_ok=True)
    rec = json.loads((RL12_UPDATES.parent / "rl_record.json").read_text())
    rec.update(learning_rate=lr, beta=beta, kl_guard=guard, kl_guard_window=10, max_steps=562,
               train_dev_sha256=RR.R2_TD_SHA)
    (rd / "rl_record.json").write_text(json.dumps(rec))
    g = RO.KLGuard(None, 10)
    lines = []
    for u, k in enumerate(kl, 1):
        st = g.add(u, k * 512, 512)
        lines.append({"update": u, "kl": k, "samples": 512, "kl_guard_stat": st + (1e-3 if u == tamper_at else 0.0),
                      "time": 1000.0 + 3.2 * u})
    (rd / "rl_updates.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    if trip_recorded is not None:
        (rd / "kl_guard.json").write_text(json.dumps({"tripped_at_update": trip_recorded,
                                                      "statistic": lines[trip_recorded - 1]["kl_guard_stat"]}))
    src = NOISE_TDEV / "start_s0/checkpoint-3756"
    for u in saves:
        d = sd / "tdev" / label / f"checkpoint-{u}"
        (d / "train_dev").mkdir(parents=True, exist_ok=True)
        for f in ("S2.npz", "S2.json", "S1S2.npz", "S1S2.json"):
            if not (d / "train_dev" / f).exists():
                (d / "train_dev" / f).symlink_to(src / "train_dev" / f)
        dr = json.loads((src / "r2_decode.json").read_text())
        dr.update(label=label, seed=seed, save=f"/x/r2_{label}_s42_{stamp}/checkpoint-{u}")
        (d / "r2_decode.json").write_text(json.dumps(dr))
    return sd


def rl24():
    import rl_read as RR
    m = 0.5
    # (a) the rule on a synthetic table (the start at 76.9494, m 0.5: the go bar 77.4494)
    cells = ([_cell(3e-5, u, v) for u, v in zip((140, 280, 420, 560, 562), (77.00, 77.10, 77.20, 77.30, 77.30))]
             + [_cell(1e-4, u, v) for u, v in zip((140, 280, 420, 560, 562), (77.20, 77.60, 77.90, 77.80, 77.85))]
             + [_cell(3e-4, u, v) for u, v in zip((140, 280, 420, 560, 562), (77.70, 78.00, 77.40, 77.10, 77.00))])
    sel = RR.select(cells, m)
    pick = (sel["selected"]["lr"], sel["selected"]["update"])
    record("RL24 (a) the selection: the highest S_dev, ties within m to the lower LR, then the earlier save",
           pick == (1e-4, 280) and (sel["best"]["lr"], sel["best"]["update"]) == (3e-4, 280) and len(sel["tied"]) == 6,
           f"best {sel['best']['lr']:g}@{sel['best']['update']} {sel['best']['S_dev']}; {len(sel['tied'])} tied within "
           f"{m}; selected {pick[0]:g}@{pick[1]} {sel['selected']['S_dev']}")
    argmax = max(cells, key=lambda c: c["S_dev"])
    later = min(sel["tied"], key=lambda c: (c["lr"], -c["update"]))
    record("RL24 (a) control: argmax without the ties, and the later save first",
           (argmax["lr"], argmax["update"]) != pick and (later["lr"], later["update"]) != pick,
           f"argmax {argmax['lr']:g}@{argmax['update']}; later save first {later['lr']:g}@{later['update']}")

    def run_of(lr, cs, trip=None, beta=0.05):
        return {"lr": lr, "beta": beta, "trip": trip, "label": f"lr{lr:g}", "cells": [c for c in cs if c["lr"] == lr]}
    nf = {"m": m, "d0": 0.1434, "start_S_dev": 76.9494}
    runs = [run_of(lr, cells) for lr in (3e-5, 1e-4, 3e-4)]
    dec = RR.r2_decision(runs, nf)
    dec_hi = RR.r2_decision(runs, dict(nf, start_S_dev=77.2))
    flat = [_cell(lr, u, 77.0) for lr in (3e-5, 1e-4, 3e-4) for u in (140, 280, 420, 560, 562)]
    dec_edge = RR.r2_decision([run_of(lr, flat) for lr in (3e-5, 1e-4, 3e-4)], nf)
    tripped = [run_of(3e-5, cells), dict(run_of(1e-4, [c for c in cells if c["update"] < 300]), trip=300),
               run_of(3e-4, cells)]
    dec_trip = RR.r2_decision(tripped, nf)
    hi4 = [_cell(lr, u, 77.0) for lr in (3e-5, 1e-4) for u in (140, 280, 420, 560, 562)] + \
          [_cell(3e-4, u, 78.2) for u in (140, 280, 420, 560, 562)]
    dec_e4 = RR.r2_decision([run_of(lr, hi4) for lr in (3e-5, 1e-4, 3e-4)], nf)
    ok = (dec["verdict"] == "GO" and dec_hi["verdict"] == "NO-GO"
          and dec_edge["verdict"].startswith("pending") and "1e-05" in dec_edge["follow_up"][0]
          and dec_trip["verdict"].startswith("pending") and "beta = 0.2" in dec_trip["follow_up"][0]
          and "0.0001" in dec_trip["follow_up"][0]
          and dec_e4["verdict"].startswith("pending") and "0.001" in dec_e4["follow_up"][0])
    record("RL24 (a) go/no-go and the follow-ups: the go bar, the edge runs (1e-5, 1e-3), the beta = 0.2 rerun", ok,
           f"table: {dec['verdict']} ({dec['selected']['S_dev']} vs bar {dec['go_bar']:.4f}); a start of 77.2: "
           f"{dec_hi['verdict']}; all equal: {dec_edge['verdict']}; 3e-4 ahead: {dec_e4['verdict']}; the selected run "
           f"tripped: {dec_trip['verdict']}")
    try:
        RR.r2_decision(runs[:2], nf)
        incomplete = False
    except ValueError:
        incomplete = True
    record("RL24 (a) control: an incomplete grid is refused", incomplete, "two of three LRs")

    # the beta = 0.2 pool: in `tripped` the 1e-4 run stopped at 300, so 1e-4@280 (77.60) is selected and the beta = 0.2
    # run at 1e-4 is due; each table below is that run, read beside the grid
    def b02(lr, vals, trip=None):
        cs = [dict(_cell(lr, u, v, label=f"lr{lr:g}b02"), beta=0.2) for u, v in vals]
        return {"lr": lr, "beta": 0.2, "trip": trip, "label": f"lr{lr:g}b02", "cells": cs}
    pools = (("a tied save at an earlier update replaces it", b02(1e-4, [(140, 77.50), (280, 76.80)]), (0.2, 140)),
             ("a save higher by less than m at a later update does not",
              b02(1e-4, [(140, 76.50), (280, 76.90), (420, 77.90)]), (0.05, 280)),
             ("a save higher by more than m replaces it", b02(1e-4, [(140, 76.50), (280, 76.90), (420, 78.20)]), (0.2, 420)),
             ("a tie at the same save goes to beta = 0.2", b02(1e-4, [(140, 76.50), (280, 77.50)]), (0.2, 280)),
             ("a run that tripped before its first save leaves it", b02(1e-4, [], trip=100), (0.05, 280)),
             ("no follow-up after it, though it tripped too", b02(1e-4, [(140, 77.00)], trip=200), (0.05, 280)))
    for name, brun, want in pools:
        d = RR.r2_decision(tripped + [brun], nf)
        got = (d["selected"]["beta"], d["selected"]["update"])
        record(f"RL24 (a) the beta = 0.2 pool: {name}",
               got == want and not d["follow_up"] and d["verdict"] in ("GO", "NO-GO")
               and (d["selected_beta005"]["lr"], d["selected_beta005"]["update"]) == (1e-4, 280),
               f"beta = 0.2 saves {[(c['update'], c['S_dev']) for c in brun['cells']]} beside 1e-4@280 77.60: selected "
               f"beta {got[0]} @ {got[1]} {d['selected']['S_dev']}, {len(d['beta02_pool']['tied'])} tied; {d['verdict']}")
    # the order: the selection at 3e-4 (1e-3 unread) and its run tripped at 300: the edge run first, alone
    hi4t = [run_of(3e-5, hi4), run_of(1e-4, hi4), dict(run_of(3e-4, [c for c in hi4 if c["update"] < 300]), trip=300)]
    dec_both = RR.r2_decision(hi4t, nf)
    e3 = lambda v: run_of(1e-3, [_cell(1e-3, u, v) for u in (140, 280, 420, 560, 562)])
    dec_stay = RR.r2_decision(hi4t + [e3(77.0)], nf)            # the selection stays at 3e-4: beta = 0.2 there
    dec_move = RR.r2_decision(hi4t + [e3(79.0)], nf)            # it moves to 1e-3, whose run did not trip: none
    ok = (len(dec_both["follow_up"]) == 1 and dec_both["follow_up"][0].startswith("edge run at LR 0.001")
          and "beta = 0.2 run comes after" in dec_both["follow_up"][0]
          and len(dec_stay["follow_up"]) == 1 and dec_stay["follow_up"][0].startswith("beta = 0.2 rerun at LR 0.0003")
          and not dec_move["follow_up"] and dec_move["verdict"] == "GO" and dec_move["selected"]["lr"] == 1e-3
          and dec_move["edge_selection"])
    record("RL24 (a) the order: the edge run first, then the beta = 0.2 run at the LR the selection then sits at", ok,
           f"both due: {dec_both['verdict']}; 1e-3 read at 77.0: {dec_stay['verdict']}; 1e-3 read at 79.0: "
           f"{dec_move['verdict']} at {dec_move['selected']['lr']:g}@{dec_move['selected']['update']}")
    refused = {}
    for name, rs in (("a beta = 0.2 run before the edge run", hi4t + [b02(3e-4, [(140, 78.0)])]),
                     ("two beta = 0.2 runs", tripped + [b02(1e-4, [(140, 77.0)]), b02(3e-5, [(140, 77.0)])]),
                     ("a beta = 0.2 run at another LR", tripped + [b02(3e-5, [(140, 77.0)])]),
                     ("a beta = 0.2 run when the selected run did not trip", runs + [b02(1e-4, [(140, 77.9)])])):
        try:
            RR.r2_decision(rs, nf)
            refused[name] = "read"
        except ValueError as e:
            refused[name] = "refused: " + str(e)[:90]
    for name, v in refused.items():
        record(f"RL24 (a) control: {name}", v.startswith("refused"), v)

    # (b) a run read from a fake stamp dir
    tmp = Path(tempfile.mkdtemp(prefix="rl24_"))
    low = [0.001 * u for u in range(1, 563)]                         # no trip: G stays below 0.6
    rise = [0.006 * u for u in range(1, 563)]                       # G passes 1.0 near update 172
    t_rise = RO.recount_kl_guard([{"update": u, "kl": k, "samples": 512} for u, k in enumerate(rise, 1)], 1.0)["tripped_at"]
    sd = _fake_run(tmp / "ok", "lr3e-5", low, saves=(140, 280, 420, 560, 562))
    r_ok = RR.read_run(sd, "lr3e-5")
    sd_t = _fake_run(tmp / "trip", "lr1e-4", rise[:t_rise], trip_recorded=t_rise, saves=tuple(range(140, t_rise, 140)))
    r_t = RR.read_run(sd_t, "lr1e-4")
    nfr = RR.noise_floor(NOISE_TDEV)
    record("RL24 (b) read_run: the record, the recount, the candidates (all five; the saves before a trip)",
           [c["update"] for c in r_ok["cells"]] == [140, 280, 420, 560, 562] and r_ok["trip"] is None
           and [c["update"] for c in r_t["cells"]] == [140] and r_t["trip"] == t_rise
           and all(abs(c["S_dev"] - nfr["start_S_dev"]) < 1e-12 for c in r_ok["cells"] + r_t["cells"])
           and abs(nfr["m"] - 0.5) < 1e-12,
           f"no trip: saves {[c['update'] for c in r_ok['cells']]}, G at 562 {r_ok['G_last']:.3f}; a trip at {r_t['trip']}: "
           f"saves {[c['update'] for c in r_t['cells']]}; each S_dev the noise floor's {nfr['start_S_dev']:.4f}; m {nfr['m']}")
    bad = {}
    for name, kw, label in (
            ("a G_t tampered at update 50", dict(kl=low, saves=(140, 280, 420, 560, 562), tamper_at=50), "lr3e-5"),
            ("a trip the run did not record", dict(kl=rise[:t_rise], saves=tuple(range(140, t_rise, 140))), "lr1e-4"),
            ("kl_guard.json at another update", dict(kl=rise[:t_rise], trip_recorded=t_rise - 1,
                                                    saves=tuple(range(140, t_rise, 140))), "lr1e-4"),
            ("a decode of a save after the trip", dict(kl=rise[:t_rise], trip_recorded=t_rise,
                                                      saves=tuple(range(140, t_rise, 140)) + (280,)), "lr1e-4"),
            ("a decode at seed 1", dict(kl=low, saves=(140, 280, 420, 560, 562), seed=1), "lr3e-5"),
            ("a record without the guard", dict(kl=low, saves=(140, 280, 420, 560, 562), guard=None), "lr3e-5")):
        d = _fake_run(tmp / name.replace(" ", "_"), label, **kw)
        try:
            RR.read_run(d, label)
            bad[name] = "read"
        except (ValueError, KeyError) as e:
            bad[name] = "refused: " + str(e)[:90]
    for name, v in bad.items():
        record(f"RL24 (b) control: {name}", v.startswith("refused"), v)
    # (c) the runs of a pulled stamp dir: runs/<label>/ and, from kit/pull_r2.sh, runs/r2_<label>_s42_<stamp>/
    sd_p = _fake_run(tmp / "pulled", "lr3e-5", low, saves=(140, 280, 420, 560, 562))
    _fake_run(tmp / "pulled", "lr1e-4", low, saves=(140, 280, 420, 560, 562))
    for lab in ("lr3e-5", "lr1e-4"):
        (sd_p / "runs" / f"r2_{lab}_s42_{sd_p.name}").mkdir()
    labels = RR.run_labels(sd_p)
    record("RL24 (c) a pulled stamp dir: the labels only, each pulled run dir matched to one",
           labels == ["lr1e-4", "lr3e-5"], f"runs/: {sorted(x.name for x in (sd_p / 'runs').iterdir())} -> {labels}")
    odd = {}
    for name, extra in (("a run dir of another stamp", "r2_lr3e-5_s42_20991231_0001"),
                        ("a run dir without its label", "r2_lr3e-4_s42_" + sd_p.name),
                        ("an unknown name", "notes")):
        q = _fake_run(tmp / ("odd_" + name.replace(" ", "_")), "lr3e-5", low, saves=(140, 280, 420, 560, 562))
        (q / "runs" / extra).mkdir()
        try:
            RR.run_labels(q)
            odd[name] = "read"
        except ValueError as e:
            odd[name] = "refused: " + str(e)[-100:]
    for name, v in odd.items():
        record(f"RL24 (c) control: {name}", v.startswith("refused"), v)


# ================================================================================================== RL26 (R2's val read)

def _fake_val(root: Path, label: str, k: int, src_k=None, seed=0, js_edit=None, derange=False, record=True,
              save="/x/r2_lr1e-4_s42_20991231_0000/checkpoint-280", sha="0" * 64) -> Path:
    """kit/jobs/r2_val.sh's layout for unit `label` at K = k, from O7's stored decode of O4b seed 42 at K = src_k (default:
    8 for K = 1 and 8, 64 for 64): the npz symlinked (a copy with the truth rolled by one patch if `derange`), the decoder's
    json with k set to K and `js_edit` applied, and the job's r2_val.json at `seed`."""
    import rl_read as RR
    src_k = src_k or (64 if k == 64 else 8)
    d = root / f"k{k}" / label / Path(save).name / ("k64" if k == 64 else "val")
    d.mkdir(parents=True, exist_ok=True)
    for cond in RR.CONDS:
        sp = RR.o7_stored(src_k, cond)
        if derange:
            z = dict(np.load(sp))
            z["truth"] = np.roll(z["truth"], 1, axis=0)
            np.savez(d / f"{cond}.npz", **z)
        else:
            (d / f"{cond}.npz").symlink_to(sp)
        js = json.loads(sp.with_suffix(".json").read_text())
        js["k"] = k
        js.update(js_edit or {})
        (d / f"{cond}.json").write_text(json.dumps(js))
    if record:
        (d / RR.VAL_RECORD).write_text(json.dumps({
            "label": label, "save": save, "save_weights_sha256": sha, "seed": seed, "batch": 64, "k": k,
            "autocast": "bf16", "view": 0, "config": RR.DECODE_CONFIG, "role": "val"}))
    return d


def rl26():
    import rl_read as RR
    tmp = Path(tempfile.mkdtemp(prefix="rl26_"))
    o4b = RR.o4b_val()
    quoted = max(abs(o4b[k][c] - O7_QUOTED[(c, k)]) for k in (8, 64) for c in RR.CONDS)
    got = {k: RR.val_read(_fake_val(tmp / "ok", "rl", k), k) for k in (1, 8, 64)}
    d = max(abs(got[k][c] - o4b[8 if k == 1 else k][c]) for k in (1, 8, 64) for c in RR.CONDS)
    record("RL26 (a) val_read on r2_val.sh's layout (O7's stored decodes as RL's at K = 8 and 64, K = 8's relabelled as "
           "K = 1) equals O7's reads; O4b's recomputed reads equal the plan's quotes", d <= 1e-12 and quoted < 0.005,
           f"max |difference| {d:.1e}; O4b {o4b} (quotes to {quoted:.4f})")
    bad = {}
    for name, kw, k in (("the record at seed 1", dict(seed=1), 8),
                        ("K = 8's decode filed as K = 64", dict(src_k=8), 64),
                        ("a deranged truth", dict(derange=True), 8),
                        ("a decode with a limit", dict(js_edit={"limit": 400}), 8),
                        ("another config", dict(js_edit={"config": "eo_ben/benv2_rl"}), 8),
                        ("eval_ben without ben.dihedral", dict(js_edit={"overrides": ["ben.root=/x"]}), 1),
                        ("no job record", dict(record=False), 64)):
        dd = _fake_val(tmp / name.replace(" ", "_").replace("'", ""), "rl", k, **kw)
        try:
            RR.val_read(dd, k)
            bad[name] = "read"
        except (ValueError, KeyError) as e:
            bad[name] = "refused: " + str(e)[-110:]
    for name, v in bad.items():
        record(f"RL26 (a) control: {name}", v.startswith("refused"), v)

    # (b) the rule on synthetic reads (binary-exact values, so the bars are tested at equality)
    ref = {8: {"S2": 64.25, "S1S2": 66.5}, 64: {"S2": 65.5, "S1S2": 67.0}}
    def add(t, dk):     # {K: {cond: ref + delta}}
        return {k: {c: ref[k][c] + dk[k][c] for c in ("S2", "S1S2")} for k in (8, 64)}
    def same(x):
        return {k: {"S2": x, "S1S2": x} for k in (8, 64)}
    def table(rl_d, a_gap, b_gap):     # controls below RL by the given gaps
        rl = add(ref, rl_d)
        return rl, {k: {c: rl[k][c] - a_gap[k][c] for c in rl[k]} for k in rl}, \
            {k: {c: rl[k][c] - b_gap[k][c] for c in rl[k]} for k in rl}
    cases = (
        ("(P) at both K, the bars met exactly", table(same(1.0), same(0.5), same(0.5)), "P", [8, 64]),
        ("(P) at K = 64 only", table({8: {"S2": 0.5, "S1S2": 0.5}, 64: {"S2": 1.25, "S1S2": 1.25}}, same(0.75), same(0.75)),
         "P", [64]),
        ("(F): the less favourable row misses the +1.0", table({8: {"S2": 1.5, "S1S2": 0.75}, 64: {"S2": 0.75, "S1S2": 1.5}},
                                                               same(1.0), same(1.0)), "F", []),
        ("control: that row raised to +1.0 passes", table({8: {"S2": 1.5, "S1S2": 1.0}, 64: {"S2": 0.75, "S1S2": 1.5}},
                                                          same(1.0), same(1.0)), "P", [8]),
        ("(F): condition 1 at K = 8, condition 2 at K = 64 only",
         table({8: {"S2": 1.25, "S1S2": 1.25}, 64: {"S2": 0.75, "S1S2": 0.75}},
               {8: {"S2": 0.25, "S1S2": 0.75}, 64: {"S2": 0.75, "S1S2": 0.75}}, same(0.75)), "F", []),
        ("control: control A's gap at K = 8 raised to 0.5 passes",
         table({8: {"S2": 1.25, "S1S2": 1.25}, 64: {"S2": 0.75, "S1S2": 0.75}},
               {8: {"S2": 0.5, "S1S2": 0.75}, 64: {"S2": 0.75, "S1S2": 0.75}}, same(0.75)), "P", [8]),
        ("(F): control B within 0.5 at both K (sharpening)", table(same(1.5), same(1.0), same(0.25)), "F", []),
        ("(F): RL below its start", table(same(-0.25), same(0.75), same(0.75)), "F", []))
    for name, (rl, ca, cb), want, ks in cases:
        r = RR.r2_val_rule(rl, ca, cb, ref)
        extra = True
        if "sharpening" in name:
            extra = all(r["by_k"][k]["B_within_0.5"] and not r["by_k"][k]["A_within_0.5"] for k in (8, 64))
        if "below its start" in name:
            extra = all(r["by_k"][k]["below_start"] for k in (8, 64))
        record(f"RL26 (b) the rule: {name}", r["verdict"] == want and r["passing_k"] == ks and extra,
               f"({r['verdict']}) at K = {r['passing_k']}; " + "; ".join(
                   f"K = {k}: RL - O4b {b['rl_minus_o4b']:+.2f}, - A {b['rl_minus_A']:+.2f}, - B {b['rl_minus_B']:+.2f}"
                   for k, b in r["by_k"].items()))


# ==================================================================================================

CPU_CHECKS = {"RL1": rl1, "RL2ab": rl2_ab, "RL3_4": rl3_rl4, "RL8": rl8, "RL10d": rl10_preflight, "RL10e": rl10_schedule,
              "RL11": rl11, "RL22": rl22, "RL23": rl23, "RL24": rl24, "RL26": rl26}
MODEL_CHECKS = {"RL2c": rl2_c, "RL10ab": rl10_trainer, "RL5": rl5, "RL7": rl7, "RL9": rl9, "RL6": rl6,
                "RL10c": rl10_pretrain, "RL22d": rl22_code, "RL23c": rl23_pretrain, "RL25": rl25_controls}


# ================================================================================================== M1: maps (RL13-RL18)
# docs/plans/paper_c_rl.md §5 M1 and its "M1's implementation" (written 2026-12-05, 16:15, before any M1 number). BEN's
# parts are untouched; the map parts are --part maps_cpu (the workstation's CPU), maps_a100 (RL14 and RL17 (b) on the
# A100 inside RL18's job, and the precision decision) and rl18 (the read of RL18's job).

MAP_RUN = "p7j196_s42_20261128_141935"
MAPS = {      # the map gates' inputs on the workstation; RL18's job passes lts4's copies (main(): --map-*)
    "config": "eo_seg/s70j_b4375_rl", "smoke": "eo_seg/s70j_b4375_rl_smoke",
    "start": Path(f"/data/enric/runs/pretrain/a2_seg/{MAP_RUN}/checkpoint-925"),
    "base": Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_ext_map_nc_ckpt2960"),
    "seg_root": Path("/data/enric/data/geobench2"),
    "counts": Path("/data/enric/reports/paper_c/rl/m1/counts_m0.npz"),
    "patches": Path("/data/enric/reports/paper_c/rl/m1/rl18_patches.npz"),
    "tokenizer_root": None,                                    # None: eo.maps.frozen.FROZEN
    "val_codes": Path(f"/data/enric/reports/a2_seg/step70e/gen/{MAP_RUN}/full_k8/codes.npy"),
    "val_maps": Path(f"/data/enric/reports/a2_seg/step70e/votes/{MAP_RUN}_k8/classmaps.npy"),
}
MAP_START_S43 = Path("/data/enric/runs/pretrain/a2_seg/p7j196_s43_20261128_165455/checkpoint-851")   # a preflight control
MAP_S1 = Path("/data/enric/reports/paper_c/step1/s1/runs/j196_s42.json")       # RL13 (a): S1's stored read
MAP_START_SHA = "c8cb06b8dc5d51caad907ac13d261c54934cc6517c88caf264f8e438a8d926bf"
MAP_OUT = Path("/data/enric/reports/paper_c/rl/m1/gate")
RL15_SEED, RL15_A, RL15_B, RL15_PLAN = 20261211, 0.92, 0.20, 0.98
RL17_BOUND, RL17_CTL = 0.05, 1.0              # nats a map; the control's floor (20x the bound, as RL5's 0.1 is to 0.005)
RL18_EPOCH, RL18_EST, RL18_GO, RL18_SE = 37, 0.45, 0.9, 4.0
EXTRA = {}                                     # fields a part adds to its gate file
_MAP_RUN = {"out": MAP_OUT}                    # where the map fixture writes its trainer record (main(): --out)


def map_fills(extra=()):
    """The map overlay's ??? keys, RL18's patches and the data roots, as the gate's runs fill them."""
    c, p = Path(MAPS["counts"]), Path(MAPS["patches"])
    out = [f"finetune.init_from={MAPS['base']}", f"finetune.continue_from={MAPS['start']}", f"rl.counts={c}",
           f"rl.counts_sha256={RW.sha256_file(c)}", "rl.kl_guard=null", f"rl.samples={p}",
           f"rl.samples_sha256={RW.sha256_file(p)}", f"seg.root={MAPS['seg_root']}"]
    if MAPS["tokenizer_root"]:
        out.append(f"rl.tokenizer_root={MAPS['tokenizer_root']}")
    return out + list(extra)


def map_fixture():
    """A real MapRLTrainer on p7j196 seed 42's save, built as pretrain.py builds a map RL run (init_from, then
    continue_lora; the seg dataset restricted to RL18's 32 patches before the trainer), at fp32 with full fp32 matmuls,
    micro-batch 2, K = 4, the real counts file, on DEVICE. Cached. bf16 is read by passing the autocast to the sampler and
    the scorer, as the trainer does under bf16 (fp32 weights, bf16 autocast)."""
    if "map_tr" in _M:
        return _M["map_tr"]
    from omegaconf import open_dict
    from transformers import TrainingArguments
    from eo.data import seg_dataset as SD
    from eo.finetune.init import init_from
    from eo.rl.map_trainer import MapRLTrainer
    from eo.rl.maps import restrict_samples
    from model.util import load_model_from_config
    from util.config import preprocess_config
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = _compose(MAPS["config"], map_fills(["precision=fp32", "per_device_train_batch_size=2", "total_batch_size=2",
                                              "rl.k=4", "learning_rate=9e-5"]))
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
    cfg = preprocess_config(cfg)
    model = load_model_from_config(cfg)
    rep = init_from(model, cfg)
    ds = SD.build(cfg, "train")
    restrict_samples(ds, str(MAPS["patches"]), sha256=RW.sha256_file(MAPS["patches"]))
    out = Path(_MAP_RUN["out"]) / "fixture" / time.strftime("%Y%m%d_%H%M%S")
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=2, gradient_accumulation_steps=1,
                             max_steps=2, learning_rate=9e-5, warmup_steps=0, report_to=[], remove_unused_columns=False,
                             use_cpu=DEVICE == "cpu", seed=42, data_seed=42, dataloader_num_workers=0, logging_steps=1,
                             save_steps=1)
    tr = MapRLTrainer(model=model, args=args, train_dataset=ds, cfg=cfg)
    _M["map_tr"] = (tr, ds, cfg, rep)
    return _M["map_tr"]


def _map_full():
    """All 1,200 pinned training patches (9,600 views) at the fixture's config, and their view table. Cached."""
    if "map_full" not in _M:
        from eo.data import seg_dataset as SD
        from eo.rl import maps as MP
        _, _, cfg, _ = map_fixture()
        full = SD.build(cfg, "train")
        t0 = time.time()
        _M["map_full"] = (full, MP.ViewTable(full), time.time() - t0)
    return _M["map_full"]


def _map_prompts(ds, views, device):
    pr = [ds.prompt(int(v)) for v in views]
    return torch.stack([p[0] for p in pr]).to(device), torch.stack([p[1] for p in pr]).to(device)


def rl13_a():
    """RL13 (a): eo/rl/reward.py's map weights and per-sample rewards against rl_signal.py's on S1's stored read of p7j196
    seed 42 (482 val views x K = 8; the reference the vote of the 8), to 1e-9; S1's stored float32 rewards beside.
    Control: each map's classes shifted by one."""
    import rl_signal as S
    s1 = json.loads(MAP_S1.read_text())
    votes = Path(s1["classmaps"])
    maps = np.load(votes / "classmaps.npy")
    labels, s_idx = S.seg_truth(votes)
    truth = np.asarray(labels[s_idx])
    C, ignore = S.seg_task()
    V, K = maps.shape[:2]

    def theirs(m):
        cnt = S.counts_of(np.stack([S.seg_cm(m[v], truth[v], C, ignore) for v in range(V)]))
        vc = np.stack([S.counts_of(S.seg_cm(S.vote(m[v], C)[None], truth[v], C, ignore))[0] for v in range(V)])
        hit, fa = S.seg_weights(vc, ignore)
        return cnt, hit, fa, 100 * ((cnt[..., 0] * hit).sum(-1) - (cnt[..., 1] * fa).sum(-1))

    def ours(m):
        cnt = RW.seg_counts(m, truth, C, ignore)
        vc = RW.seg_counts(RW.map_vote(m, C)[:, None], truth, C, ignore)[:, 0]
        hit, fa = RW.seg_weights(vc, ignore)
        return cnt, hit, fa, RW.map_reward(cnt, hit, fa)

    t_cnt, t_hit, t_fa, t_R = theirs(maps)
    o_cnt, o_hit, o_fa, o_R = ours(maps)
    stored = np.load(MAP_S1.with_suffix(".rewards.npz"))["R"]
    d_w = max(float(np.abs(o_hit - t_hit).max()), float(np.abs(o_fa - t_fa).max()))
    d_R = float(np.abs(o_R - t_R).max())
    d_st = float(np.abs(o_R.astype(np.float32) - stored).max())
    step = float(np.spacing(np.float32(np.abs(stored).max())))
    same = bool(np.array_equal(o_cnt, t_cnt))
    record("RL13 (a) the map reward equals rl_signal.py's seg_weights and per-sample reward on S1's stored read",
           same and d_w <= 1e-9 and d_R <= 1e-9 and d_st <= step and stored.shape == o_R.shape == (V, K),
           f"{V} val views x K = {K} ({votes.name}); TP/FP/FN equal {same}; max |d weights| {d_w:.2e}, max |d R| "
           f"{d_R:.2e} (bar 1e-9; R from {float(t_R.min()):.4g} to {float(t_R.max()):.4g}); beside, S1's stored float32 "
           f"rewards: max |d| {d_st:.2e} (one float32 step at the largest: {step:.2e})")
    _, _, _, c_R = ours(((maps.astype(np.int64) + 1) % C).astype(np.uint8))
    d_c = float(np.abs(c_R - t_R).max())
    record("RL13 (a) control: each map's classes shifted by one", d_c > 1e-9, f"max |d R| {d_c:.4g}")


def rl13_b():
    """RL13 (b), the window, as RL2 (b): at initialisation it is a direct count of the counts file's votes (and its weights
    rl_signal.py's at them); a push moves it by exactly the new votes less the evicted ones; after the ring wraps it holds
    the last N; rl_state round-trips and a tampered one is refused. Control: a push that skips the eviction."""
    import rl_signal as S
    from eo.rl import maps as MP
    C, ignore = MP.task_classes()
    ent = np.load(MAPS["counts"])["entries"].astype(np.int64)
    N = len(ent)
    mc = RW.MapCounts.from_npz(str(MAPS["counts"]), ignore)
    init = bool(np.array_equal(np.stack(mc.counts(), 1), ent.sum(0)))
    hit, fa = mc.weights()
    s_hit, s_fa = S.seg_weights(ent, ignore)
    w_eq = bool(np.array_equal(hit, s_hit) and np.array_equal(fa, s_fa))
    rng = np.random.default_rng(13)
    new = ent[rng.permutation(N)[:5]] + rng.integers(0, 40, (5, C, 3))
    want = ent.sum(0) - ent[:5].sum(0) + new.sum(0)
    mc.push(new, keys=[-2] * 5)
    one = bool(np.array_equal(mc.total, want) and np.array_equal(np.stack(mc.recount(), 1), want) and mc.head == 5
               and mc.pushed["maps"] == 5)
    ctl = RW.MapCounts.from_npz(str(MAPS["counts"]), ignore)
    ctl.push(new, evict=False)
    stream = rng.integers(0, 500, (N + 37, C, 3))
    mc2 = RW.MapCounts.from_npz(str(MAPS["counts"]), ignore)
    for s in range(0, len(stream), 11):
        mc2.push(stream[s:s + 11])
    wrap = bool(np.array_equal(mc2.total, stream[-N:].sum(0)) and np.array_equal(np.stack(mc2.recount(), 1), mc2.total))
    sd = mc2.state_dict()
    mc3 = RW.MapCounts.from_npz(str(MAPS["counts"]), ignore)
    mc3.load_state_dict(sd)
    rt = bool(np.array_equal(mc3.total, mc2.total) and mc3.head == mc2.head and mc3.pushed == mc2.pushed)
    try:
        mc3.load_state_dict(dict(sd, total=sd["total"] + 1))
        refused = False
    except ValueError:
        refused = True
    record("RL13 (b) the window: a direct count at the start, one push, a wrapped ring, rl_state's round trip",
           init and w_eq and one and wrap and rt and refused,
           f"{N} entries from {Path(MAPS['counts']).name}: the start's counts = the entries' sum {init}, its weights = "
           f"rl_signal.seg_weights {w_eq}; after a push of 5: counts = start - 5 oldest + 5 new {one}; after {N + 37} "
           f"more in pushes of 11: the last {N} {wrap}; state round trip {rt}, a tampered total refused {refused}")
    record("RL13 (b) control: a push that skips the eviction", not np.array_equal(ctl.total, want),
           f"over-counts by the 5 evicted entries' {int(ent[:5].sum())} pixel counts")


def rl13_c():
    """RL13 (c): in the trainer (its compute_loss, one micro-batch of 2 x K = 4), every reward is taken at the window before
    the micro-batch's votes enter; the window then moves by exactly its votes less the evicted entries; the identity is the
    view the dataset served. Control: the rewards recomputed at the window after the micro-batch."""
    tr, ds, _, _ = map_fixture()
    ds.set_draw_epoch(0)
    poss = [0, 1]
    batch = collate(ds, poss)
    before = tr.counts.weights()
    tot0, ent0, head0, N = tr.counts.total.copy(), tr.counts.entries.copy(), tr.counts.head, tr.counts.size()
    tr.model.train()
    t0 = time.time()
    loss = tr.compute_loss(tr.model, batch)
    lm = tr._last_micro
    r_before = RW.map_reward(lm["counts"], *before)
    r_after = RW.map_reward(lm["counts"], *tr.counts.weights())
    d0, d1 = float(np.abs(r_before - lm["R"]).max()), float(np.abs(r_after - lm["R"]).max())
    votes = RW.seg_counts(RW.map_vote(lm["maps"], tr.C)[:, None], lm["truth"], tr.C, tr.ignore)[:, 0]
    ev = ent0[(head0 + np.arange(len(poss))) % N]
    moved = bool(np.array_equal(tr.counts.total, tot0 - ev.sum(0) + votes.sum(0)))
    served = [(int(ds.order(0)[p]), int(ds.view_at(p, 0))) for p in poss]
    ident = [(int(s), int(v)) for s, v, _ in lm["identity"]] == served
    onp = float((lm["logp_t"] - lm["logp_s"].reshape(-1)).abs().max())
    record("RL13 (c) in the trainer, a micro-batch's rewards are taken at the window before its votes enter",
           d0 == 0.0 and moved and ident and math.isfinite(float(loss)),
           f"{len(poss)} inputs x K = {tr.rl_k} ({DEVICE}, {time.time() - t0:.0f} s): max |R - R at the window before| "
           f"{d0:.1e}; the window moved by its votes less the {len(poss)} evicted {moved}; identities = the views served "
           f"{ident} ({lm['identity']}); loss {float(loss):.5f}; on-policy max |d log pi| {onp:.2e} nats a map")
    record("RL13 (c) control: the rewards at the window after the micro-batch", d1 > 0.0, f"max |d R| {d1:.3e}")


def rl14(device: str = "cpu", limit=None):
    """RL14: p7j196 seed 42's stored val codes (A100, bf16 generation) decoded by eo/rl/maps.py on `device` against the
    stored class maps, >= 0.9999 of pixels. Control: each map against the next sample's stored map (< 0.90, as M0-G1)."""
    from eo.rl import maps as MP
    tok = MP.load_tokenizer(MP.ARM, device, root=MAPS["tokenizer_root"])
    codes = np.load(MAPS["val_codes"])
    stored = np.load(MAPS["val_maps"], mmap_mode="r")
    V, K = codes.shape[:2]
    n = V if limit is None else min(V, int(limit))
    t0 = time.time()
    dec = np.stack([MP.decode(tok, codes[:n, j].astype(np.int64)) for j in range(K)], 1)
    st = np.asarray(stored[:n])
    eq = float((dec == st).mean())
    ctl = float(np.mean([(dec[:, j] == st[:, (j + 1) % K]).mean() for j in range(K)]))
    where = device if device == "cpu" else f"{device} ({torch.cuda.get_device_name(0)})"
    record(f"RL14 the decode on {where} equals p7j196 seed 42's stored val class maps on >= 0.9999 of pixels",
           eq >= 0.9999 and st.shape == dec.shape,
           f"equal share {eq:.7f} over {dec.size} pixels ({n} views x K = {K}); {time.time() - t0:.0f} s; frozen "
           f"tokenizer {tok.frozen.get('weights')}")
    record(f"RL14 control ({device}): each map against the next sample's stored map", ctl < 0.90,
           f"equal share {ctl:.4f}, fires below 0.90")
    EXTRA.setdefault("rl14", {})[device] = {"equal_share": eq, "control": ctl, "views": n, "k": K}


class _DupViews:
    """Two patches' views of `ds`, one view served another's prompt: the view table must refuse it (RL15 (a)'s control)."""

    def __init__(self, ds):
        self.ds, self.samples, self.views = ds, ds.samples[:2], ds.views
        vs = ds.views[ds.views.sample_idx.isin(self.samples)].view.values
        self.a, self.b = int(vs[0]), int(vs[1])

    def prompt(self, view, variant=None):
        return self.ds.prompt(self.a if int(view) == self.b else int(view), variant)


def rl15_a():
    """RL15 (a): the 9,600 training views' prompt hashes are unique; on 64 training examples (32 of the dataset's epoch-0
    draw, 32 of epoch 1), the trainer's cut and lookup return the view the dataset served. Controls: a prompt one token off
    is no view's; a table where two views share a prompt is refused."""
    from eo.rl import maps as MP
    tr, _, _, _ = map_fixture()
    full, table, secs = _map_full()
    v = full.views
    n_views = int(np.isin(v.sample_idx.values, full.samples).sum())
    uniq = table.n == n_views == 9600 and len(full.samples) == 1200
    saved = (tr.table, tr.ds)
    got, want = [], []
    tr.table, tr.ds = table, full
    try:
        for e in (0, 1):
            full.set_draw_epoch(e)
            poss = np.random.default_rng([RL15_SEED, e]).choice(len(full), 32, replace=False)
            for s in range(0, 32, 8):
                got += [(x.sample_idx, x.view, x.k) for x in tr.cut_map_batch(collate(full, poss[s:s + 8]))]
                for p in poss[s:s + 8]:
                    vw = full.view_at(int(p), e)
                    row = v[v.view == vw].iloc[0]
                    want.append((int(full.order(e)[int(p)]), int(vw), int(row.k)))
    finally:
        tr.table, tr.ds = saved
        full.set_draw_epoch(0)
    look = got == want and all(w[0] == v[v.view == w[1]].iloc[0].sample_idx for w in want)
    p0, _ = full.prompt(int(want[0][1]))
    bad = p0.clone()
    bad[5] += 1
    try:
        table.lookup(bad)
        miss = False
    except KeyError:
        miss = True
    try:
        MP.ViewTable(_DupViews(full))
        dup = False
    except RuntimeError:
        dup = True
    record("RL15 (a) every training view's prompt hash is unique, and the trainer's lookup returns the view served",
           uniq and look, f"{table.n} keys for {n_views} views of {len(full.samples)} patches ({secs:.0f} s); 64 examples "
           f"(epochs 0 and 1, k in {sorted({w[2] for w in want})}): (patch, view, k) as served {look}; table digest "
           f"{table.digest()[:16]}")
    record("RL15 (a) controls: a prompt one token off; two views sharing a prompt", miss and dup,
           f"the altered prompt is no view's {miss}; the shared prompt refused {dup}")


def rl15_b():
    """RL15 (b): for all 9,600 views, the served label equals sets.load's label rotated by k mod 4 (numpy.rot90) and then
    flipped left-right for k >= 4 (numpy.fliplr): s2.dihedral's definition, written out. Control: view 0's label served
    for view 3."""
    from eo.rl import maps as MP
    full, _, _ = _map_full()
    truth = MP.Truth()
    v = full.views[np.isin(full.views.sample_idx.values, full.samples)]
    bad = 0
    for sid, k in zip(v.sample_id.values, v.k.values):
        want = np.rot90(truth.label(int(sid)), int(k) % 4)
        if int(k) >= 4:
            want = np.fliplr(want)
        bad += int(not np.array_equal(truth.served(int(sid), int(k)), want))
    k3 = v[v.k == 3].sample_id.values
    same = sum(int(np.array_equal(truth.served(int(s), 0), np.rot90(truth.label(int(s)), 3))) for s in k3)
    record("RL15 (b) the served label is the view's transform of the stored label, for all 9,600 views", bad == 0
           and len(v) == 9600, f"{len(v) - bad} of {len(v)} equal; labels {truth.root} (sha256 {truth.labels_sha256[:12]})")
    record("RL15 (b) control: view 0's label served for view 3", same <= 0.05 * len(k3),
           f"equal to view 3's transform for {same} of {len(k3)} patches (fires at <= 5%)")


def rl15_c():
    """RL15 (c), as amended at 15:53: 64 views (8 for each k) of 64 distinct pinned patches drawn by default_rng(20261211):
    each view's target tokens, cut from its training sequence's labels and decoded, against its served label, pooled over
    the 64 on the ceiling's mask (the scored classes, void excluded). (a) the identity's agreement >= 0.92; (b) its margin
    over the best of the other 7 dihedral transforms of the served label >= 0.20; 98% beside. Control: the 8 views with
    k = 3 served k = 0's label (pooled over the 64, must fail; those 8 alone fail both (a) and (b))."""
    import rl_maps as RM
    from eo.geobench.s2 import dihedral
    from eo.rl import maps as MP
    tr, _, _, _ = map_fixture()
    full, _, _ = _map_full()
    truth = MP.Truth()
    _, order = RM.pinned(MAPS["seg_root"])
    pats = order[np.random.default_rng(RL15_SEED).permutation(len(order))[:64]]
    ks = np.repeat(np.arange(8), 8)
    v = full.views
    rows = [v[(v.sample_idx == s) & (v.k == k)].iloc[0] for s, k in zip(pats, ks)]
    tgt, same_art = [], True
    for r in rows:
        s = full.sequence(int(r["view"]))
        lab = (s["labels"] != -100).nonzero().flatten()
        codes = full.to_raster((s["labels"][lab[:-1]] - full.map_off).numpy())
        same_art &= bool(np.array_equal(codes, np.asarray(full.maps[int(r["view"])]).astype(np.int64)))
        tgt.append(codes)
    dec = MP.decode(tr.tok, np.stack(tgt))
    served = np.stack([truth.served(int(r["sample_id"]), int(r["k"])) for r in rows]).astype(np.int64)
    ignore = tr.ignore

    def table8(lbls, sel):
        out = {}
        for t in range(8):
            lt = np.stack([dihedral(x, t) for x in lbls[sel]])
            valid = lt != ignore
            out[t] = float((dec[sel] == lt)[valid].mean())
        return out

    def verdict(t8):
        ident, other = t8[0], max(t8[t] for t in range(1, 8))
        return ident, other, ident >= RL15_A, ident - other >= RL15_B

    allv, k3 = np.arange(64), np.where(ks == 3)[0]
    t8 = table8(served, allv)
    ident, other, a_ok, b_ok = verdict(t8)
    ctl = served.copy()
    for i in k3:
        ctl[i] = truth.served(int(rows[i]["sample_id"]), 0)
    c_ident, c_other, c_a, c_b = verdict(table8(ctl, allv))
    s_ident, s_other, s_a, s_b = verdict(table8(ctl, k3))
    per_k = {int(k): round(float((dec[ks == k] == served[ks == k])[served[ks == k] != ignore].mean()), 4) for k in range(8)}
    record("RL15 (c) the decoded targets agree with the served labels: (a) >= 0.92 pooled and (b) a margin >= 0.20 over the "
           "other 7 transforms", a_ok and b_ok and same_art,
           f"(a) identity {ident:.4f}; (b) best other {other:.4f}, margin {ident - other:.4f}; 64 views of 64 patches, 8 "
           f"each k; per k {per_k}; targets = the map artifact's rows {same_art}; beside, the 98% bar as first written: "
           f"{'passes' if ident >= RL15_PLAN else 'misses'} ({ident:.4f}); all 8: {[round(t8[t], 4) for t in range(8)]}")
    record("RL15 (c) control: the 8 views with k = 3 served k = 0's label", not (c_a and c_b) and not s_a and not s_b,
           f"pooled over the 64: identity {c_ident:.4f} ((a) {c_a}), margin {c_ident - c_other:.4f} ((b) {c_b}); those 8 "
           f"alone: identity {s_ident:.4f}, margin {s_ident - s_other:.4f}, fail both {not s_a and not s_b}")
    EXTRA["rl15c"] = {"by_transform": t8, "per_k": per_k, "patches": [int(x) for x in pats]}


def _map_replicated(model, ref, prompts, ppos, codes, w, beta, slot, step_pos):
    """Each (input, sample) sequence alone: the prompt and its first G - 1 codes in one forward without a cache, the full
    LM head's logits at the G scored positions cut to the slot, the exact KL against `ref` (no grad). Backward per
    sequence (the gradients sum); returns the loss."""
    off, size = slot
    B, K, G = codes.shape
    n, total = B * K, 0.0
    for b in range(B):
        for k in range(K):
            c = codes[b, k].to(prompts.device)
            ids = torch.cat([prompts[b], c[: G - 1] + off]).unsqueeze(0)
            pos = torch.cat([ppos[b], step_pos[: G - 1].to(ppos.device)]).unsqueeze(0)
            lt = torch.log_softmax(model(input_ids=ids, position_ids=pos, logits_to_keep=G).logits[0, :, off:off + size]
                                   .float(), -1)
            with torch.no_grad():
                qt = torch.log_softmax(ref(input_ids=ids, position_ids=pos, logits_to_keep=G).logits[0, :, off:off + size]
                                       .float(), -1)
            term = (-float(w[b, k]) * lt.gather(1, c.view(-1, 1)).sum() + beta * (lt.exp() * (lt - qt)).sum()) / n
            term.backward()
            total += float(term)
    return total


def rl16():
    """RL16, X2 for maps (CPU, fp32): two pinned patches at view 0, K = 4 codes each drawn by sample_map at seed 0, beta = 1
    against a perturbed reference: the shared pass (map_logprobs, rl_terms) against every sequence alone (the full LM head
    cut to the slot), the loss to 1e-5 relative (X2's rule, §2: 1e-5 x max(1, |loss|), as RL6 applies it) and the gradients
    to 1e-4 of the largest. Control: the cache expanded in the wrong order, which must move the loss by more than 1e-2
    relative."""
    from eo.rl.sample import sample_map
    tr, ds, _, _ = map_fixture()
    model = tr.model.eval()
    ref = _M.setdefault("map_pert", perturbed(model))
    dev = model.device
    views = np.load(MAPS["patches"])["view0"][:2]
    prompts, ppos = _map_prompts(ds, views, dev)
    G, K, beta = tr.n_map, 4, 1.0
    s = sample_map(model, prompts, ppos, k=K, seed=0, slot=tr.slot, n_tokens=G, step_positions=tr.step_pos)
    codes = s["codes"]
    w = torch.randn(2, K, generator=torch.Generator().manual_seed(16))
    live = torch.ones(2 * K, G, dtype=torch.bool, device=dev)
    t0 = time.time()
    model.zero_grad(set_to_none=True)
    lp = RO.map_logprobs(model, prompts, ppos, codes, tr.slot, tr.step_pos)
    with torch.no_grad():
        lq = RO.map_logprobs(ref, prompts, ppos, codes, tr.slot, tr.step_pos)
    loss, _, kl = RO.rl_terms(lp, lq, live, codes.reshape(2 * K, G), w.reshape(-1), beta)
    loss.backward()
    g_s = grads_of(model)
    model.zero_grad(set_to_none=True)
    rep = _map_replicated(model, ref, prompts, ppos, codes, w, beta, tr.slot, tr.step_pos)
    g_r = grads_of(model)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        lpw = RO.map_logprobs(model, prompts, ppos, codes, tr.slot, tr.step_pos, wrong_order=True)
        lqw = RO.map_logprobs(ref, prompts, ppos, codes, tr.slot, tr.step_pos, wrong_order=True)
        loss_w, _, _ = RO.rl_terms(lpw, lqw, live, codes.reshape(2 * K, G), w.reshape(-1), beta)
    gmax = max(float(g.abs().max()) for g in g_r.values())
    dg = max_diff(g_s, g_r)
    same_keys = sorted(g_s) == sorted(g_r) and len(g_s) > 0
    scale = max(1.0, abs(rep))           # X2's rule (§2, 3 Dec 18:02): the loss to 1e-5 RELATIVE, as RL6 applies it
    record("RL16 the shared prompt pass for maps equals every sequence alone (the loss to 1e-5 relative, X2's rule; "
           "gradients to 1e-4 of the largest)", abs(float(loss) - rep) <= 1e-5 * scale and same_keys and dg <= 1e-4 * gmax,
           f"2 patches x K = {K} x {G} codes, beta 1 against a perturbed reference (KL {float(kl.mean()):.4f} a map; "
           f"{DEVICE}, fp32): loss {float(loss):.7f} vs {rep:.7f} (|d| {abs(float(loss) - rep):.1e} = "
           f"{abs(float(loss) - rep) / scale:.1e} relative); gradients of {len(g_s)} tensors, max |d| {dg:.2e} against "
           f"the largest {gmax:.2e} ({dg / gmax:.1e}); {time.time() - t0:.0f} s")
    record("RL16 control: the cache expanded in the wrong order", abs(float(loss_w) - rep) > 1e-2 * scale,
           f"loss {float(loss_w):.6f} (|d| {abs(float(loss_w) - rep):.3g} = {abs(float(loss_w) - rep) / scale:.2e} "
           f"relative; fires above 1e-2)")


def rl17_a():
    """RL17 (a), the twin: at one prompt and K = 1, sample_map draws exactly the codes eo.eval.seg.generate draws at the same
    seed (fp32). Control: generate at the next seed."""
    from eo.eval import seg as SEG
    from eo.rl.sample import sample_map
    tr, ds, _, _ = map_fixture()
    model = tr.model.eval()
    prompts, ppos = _map_prompts(ds, np.load(MAPS["patches"])["view0"][:1], model.device)
    G = tr.n_map
    with torch.no_grad():
        s = sample_map(model, prompts, ppos, k=1, seed=11, slot=tr.slot, n_tokens=G, step_positions=tr.step_pos)
        g, _ = SEG.generate(model, prompts, ppos, tr.slot, G, greedy=False, temperature=1.0, seed=11,
                            step_positions=tr.step_pos)
        g2, _ = SEG.generate(model, prompts, ppos, tr.slot, G, greedy=False, temperature=1.0, seed=12,
                             step_positions=tr.step_pos)
    a = s["codes"][:, 0].cpu()
    record("RL17 (a) sample_map draws exactly eo.eval.seg.generate's codes at the same seed", torch.equal(a, g.cpu()),
           f"{G} codes at seed 11 ({DEVICE}, fp32): equal {torch.equal(a, g.cpu())}")
    n_eq = int((a == g2.cpu()).sum())
    record("RL17 (a) control: generate at the next seed", not torch.equal(a, g2.cpu()),
           f"{n_eq} of {G} codes equal at seed 12")


def _onpolicy(precision: str, temperature: float, seed: int, n_inputs: int = 8, k: int = 8):
    """The sampler's log-prob of each of n_inputs x k maps (the first n_inputs of the fixture's epoch 0, at T) against the
    trainer's (map_logprobs at T = 1), the model in training mode as HF leaves it: |d| per map, mean and max."""
    from eo.rl.sample import sample_map
    tr, ds, _, _ = map_fixture()
    model = tr.model.train()
    ac = torch.bfloat16 if precision == "bf16" else None
    ds.set_draw_epoch(0)
    views = [ds.view_at(i, 0) for i in range(n_inputs)]
    prompts, ppos = _map_prompts(ds, views, model.device)
    G = tr.n_map
    t0 = time.time()
    s = sample_map(model, prompts, ppos, k=k, seed=seed, slot=tr.slot, n_tokens=G, step_positions=tr.step_pos,
                   autocast=ac, temperature=temperature)
    with torch.no_grad():
        lp = RO.map_logprobs(model, prompts, ppos, s["codes"], tr.slot, tr.step_pos, autocast=ac)
    live = torch.ones(n_inputs * k, G, dtype=torch.bool, device=lp.device)
    logp = RO.sequence_logp(lp, s["codes"].reshape(n_inputs * k, G), live)
    d = (logp - s["logp"].reshape(-1).to(logp.device)).abs()
    return {"mean": float(d.mean()), "max": float(d.max()), "seconds": time.time() - t0,
            "mean_logp": float(logp.mean()), "n": int(d.numel())}


def rl17_b(precision: str = "fp32", decides: bool = False):
    """RL17 (b), on-policy: 8 training inputs x K = 8, the trainer's log-prob of each sampled map against the sampler's,
    mean |d| <= 0.05 nats a map. Control: sampled at T = 1.3 (mean |d| > 1.0). With `decides` (bf16 on the A100) a miss
    is a measurement that sends the run to fp32, not a failure."""
    r1 = _onpolicy(precision, 1.0, 17)
    r13 = _onpolicy(precision, 1.3, 18)
    ok, fires = r1["mean"] <= RL17_BOUND, r13["mean"] > RL17_CTL
    dev = DEVICE if DEVICE == "cpu" else torch.cuda.get_device_name(0)
    what = (f"{r1['n']} maps (8 inputs x K = 8, {dev}, {precision}): mean |d log pi| {r1['mean']:.2e}, max "
            f"{r1['max']:.2e} nats a map (bound {RL17_BOUND}; mean log pi {r1['mean_logp']:.1f}); {r1['seconds']:.0f} s")
    if decides:
        record(f"RL17 (b) on-policy at {precision} (measured; it decides the precision)", True,
               f"{'within' if ok else 'OVER'} the bound: {what}")
    else:
        record(f"RL17 (b) on-policy at {precision}", ok, what)
    record(f"RL17 (b) control at {precision}: sampled at T = 1.3", fires,
           f"mean |d| {r13['mean']:.3f} nats a map (fires above {RL17_CTL})")
    EXTRA.setdefault("rl17b", {})[precision] = {"T1": r1, "T1.3": r13, "within_bound": ok, "control_fires": fires}
    return ok and fires


def rl17_precision():
    """The precision rule (M1's implementation item 3): maps train at bf16 if RL17 (b) passes at bf16 on the A100, else at
    fp32 with full fp32 matmuls. Recorded in the gate file as precision_decision."""
    bf = rl17_b("bf16", decides=True)
    fp = rl17_b("fp32")
    dec = "bf16" if bf else "fp32"
    EXTRA["precision_decision"] = {"precision": dec, "bf16_passes": bf, "fp32_passes": fp,
                                   "rule": "bf16 iff RL17 (b) passes at bf16 on the A100, else fp32 (M1's implementation "
                                           "item 3, 2026-12-05 16:15)"}
    record("RL17 (b) the precision decision", bf or fp, f"maps train at {dec} (bf16 passes {bf}, fp32 passes {fp})")


def rl18_pre():
    """RL18 (pre): preflight's map branch on the real files (M2's overlay with RL18's patches, the smoke, bf16), and its
    refusals; --resume of a map RL run is refused."""
    import pandas as pd
    from eo.train.preflight import PreflightContext, check_init_from, check_rl
    tmp = Path(tempfile.mkdtemp(prefix="rl18pre_"))
    base = {"finetune.init_from": str(MAPS["base"]), "finetune.continue_from": str(MAPS["start"]),
            "rl.counts": str(MAPS["counts"]), "rl.counts_sha256": RW.sha256_file(MAPS["counts"]), "rl.kl_guard": None,
            "rl.samples": str(MAPS["patches"]), "rl.samples_sha256": RW.sha256_file(MAPS["patches"]),
            "seg.root": str(MAPS["seg_root"])}

    def ctx(cfg="s70j_b4375_rl", ov=None, **kw):
        return PreflightContext(gpu_alias="a100", run_dir=tmp / "run", check_torch=False,
                                config_path=REPO / f"conf/pretrain_vision/eo_seg/{cfg}.yaml",
                                overrides={**base, **(ov or {})}, **kw)

    r, rs, rb = check_rl(ctx()), check_rl(ctx("s70j_b4375_rl_smoke")), check_rl(ctx(ov={"precision": "bf16"}))
    record("RL18 (pre) preflight's map check on the real files (M2's overlay with RL18's patches, the smoke, bf16)",
           r.ok and rs.ok and rb.ok, f"{r.detail} | smoke: {rs.detail} | bf16: {rb.ok}")
    r_res = check_init_from(ctx(resuming=True, allow_existing=True))
    r_new = check_init_from(ctx())
    record("RL18 (pre) preflight refuses --resume of a map RL run", not r_res.ok and r_new.ok,
           f"resume: {r_res.detail} | the same without --resume: {r_new.ok}")
    v = pd.read_parquet(Path(MAPS["seg_root"]) / "pastis" / "tok" / "views.parquet")
    out_pin = v[(v.split == "train") & (v.in_pinned == False)].sample_idx.unique()[:1]       # noqa: E712
    p = np.load(MAPS["patches"])
    bad = tmp / "patches_out_of_pin.npz"
    np.savez(bad, sample_idx=np.concatenate([p["sample_idx"][:31], out_pin]).astype(np.int64))
    for label, ov in (("a wrong counts SHA-256", {"rl.counts_sha256": "0" * 64}),
                      ("counts decoded from another start (p7j196 seed 43)", {"finetune.continue_from": str(MAP_START_S43)}),
                      ("fp16", {"precision": "fp16"}),
                      ("281 decay steps", {"lr_scheduler_kwargs.num_decay_steps": 281}),
                      ("an evaluation split", {"seg.eval_split": "val"}),
                      ("a wrong patches SHA-256", {"rl.samples_sha256": "1" * 64}),
                      ("a patch outside the pinned 1,200", {"rl.samples": str(bad), "rl.samples_sha256": RW.sha256_file(bad)}),
                      ("a tokenizer root without the frozen tokenizer", {"rl.tokenizer_root": str(tmp)}),
                      ("no rl.samples: RL18's 482 counted patches do not cover the 1,200", {"rl.samples": None,
                                                                                           "rl.samples_sha256": None}),
                      ("control B with the KL guard on", {"rl.control": "B", "rl.control_b_from": str(MAPS["counts"]),
                                                          "rl.kl_guard": 1.0}),
                      ("an unknown control", {"rl.control": "A"})):
        rc = check_rl(ctx(ov=ov))
        record(f"RL18 (pre) control: {label}", not rc.ok, rc.detail)


def rl18_cpu():
    """RL18 (cpu): pretrain.py on the map path, 2 updates on CPU (the smoke's overlay, micro-batch 2, accumulation 2, K 4,
    RL18's 32 patches): the record, one line an update, rl_state.pt at the save. Control: a tampered window is refused."""
    from util.env import load_dotenv
    from eo.rl import maps as MP
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_rl/{time.strftime('%Y%m%d_%H%M%S')}_rl18cpu"
    od = Path(save) / "pretrain" / rel
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_")}
    env.update(WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    csha, psha = RW.sha256_file(MAPS["counts"]), RW.sha256_file(MAPS["patches"])
    ov = {"name": od.name, "output_dir": rel, "wandb_run_name": od.name, "wandb": "false",
          "finetune.init_from": str(MAPS["base"]), "finetune.continue_from": str(MAPS["start"]),
          "rl.counts": str(MAPS["counts"]), "rl.counts_sha256": csha, "rl.samples": str(MAPS["patches"]),
          "rl.samples_sha256": psha, "seg.root": str(MAPS["seg_root"]), "rl.k": "4", "num_train_steps": "2",
          "stop_steps": "2", "num_warmup_steps": "0", "save_steps": "2", "total_batch_size": "4",
          "per_device_train_batch_size": "2", "logging_steps": "1", "dataloader_num_workers": "0", "precision": "fp32",
          "seed": "42", "hydra.run.dir": f"{od}/hydra"}
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", MAPS["smoke"]] \
        + [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=5400)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pretrain.log").write_text(r.stdout + r.stderr)
    st = od / "trainer_state.json"
    losses = [h["loss"] for h in json.loads(st.read_text())["log_history"] if "loss" in h] if st.exists() else []
    rec = json.loads((od / "rl_record.json").read_text()) if (od / "rl_record.json").exists() else {}
    ups = [json.loads(x) for x in (od / "rl_updates.jsonl").read_text().splitlines()] \
        if (od / "rl_updates.jsonl").exists() else []
    sp = od / "checkpoint-2" / "rl_state.pt"
    state_ok, refused, detail = False, False, "no rl_state.pt"
    if sp.exists():
        sd = torch.load(sp, weights_only=False)
        mc = RW.MapCounts.from_npz(str(MAPS["counts"]), MP.task_classes()[1])
        try:
            mc.load_state_dict(sd["counts"])
            loads = True
        except ValueError:
            loads = False
        try:
            RW.MapCounts.from_npz(str(MAPS["counts"]), MP.task_classes()[1]).load_state_dict(
                dict(sd["counts"], total=np.asarray(sd["counts"]["total"]) + 1))
        except ValueError:
            refused = True
        state_ok = (loads and sd.get("task") == "maps" and int(sd["micro"]) == 4 and int(sd["counts"]["pushed"]) == 8
                    and sorted(int(h[0]) for h in sd["sigma"]["hist"]) == [0, 1] and int(sd["update"]) == 2)
        detail = (f"rl_state: task {sd.get('task')}, micro {sd['micro']}, pushed {sd['counts']['pushed']}, sigma's updates "
                  f"{[h[0] for h in sd['sigma']['hist']]}, the window loads {loads}")
    rec_ok = (bool(rec) and rec.get("task") == "maps" and rec.get("counts_sha256") == csha
              and rec.get("samples_sha256") == psha and rec.get("training_patches") == 32 and rec.get("epoch_size") == 32
              and rec.get("steps_per_epoch") == 8 and (rec.get("view_table") or {}).get("views") == 256
              and rec.get("reference_trainable_digest") == rec.get("policy_trainable_digest_at_start")
              and rec.get("gradient_accumulation_steps") == 2 and rec.get("precision") == "fp32"
              and rec.get("float32_matmul_precision") == "highest")
    ups_ok = (len(ups) == 2 and [u["update"] for u in ups] == [1, 2]
              and all(u["inputs"] == 4 and u["samples"] == 16 and math.isfinite(u["reward"])
                      and u["onpolicy_abs_dlogp"] <= RL17_BOUND for u in ups))
    record("RL18 (cpu) pretrain.py's map path, 2 updates on CPU",
           r.returncode == 0 and len(losses) == 2 and all(math.isfinite(x) for x in losses) and rec_ok and ups_ok
           and state_ok, f"exit {r.returncode}; losses {[round(x, 5) for x in losses]}; record {rec_ok} (patches "
           f"{rec.get('training_patches')}, epoch {rec.get('epoch_size')} = {rec.get('steps_per_epoch')} steps, views "
           f"{(rec.get('view_table') or {}).get('views')}, accumulation {rec.get('gradient_accumulation_steps')}, "
           f"{rec.get('precision')}/{rec.get('float32_matmul_precision')}); updates "
           f"{[(u['update'], u['inputs'], u['samples'], round(u['reward'], 5), u['onpolicy_abs_dlogp']) for u in ups]}; "
           f"{detail}; {time.time() - t0:.0f} s; log {od / 'pretrain.log'}")
    record("RL18 (cpu) control: the saved window with its total tampered", refused, f"refused on load {refused}")


def rl18(d: Path):
    """RL18's read (M1's implementation item 3, written before its numbers). `d` is kit/jobs/m1_rl18.sh's output:
    gate/gate_maps_a100.json, decodes/{start_s0,start_s1,rl_s0,rl_s1,perm_s0}.{npz,json} (eo/scripts/rl_maps.py decode:
    the 32 at view 0, K = 8, T = 1.0, batch 32, at the training precision) and runs/{rl,perm}/ (each run's rl_record.json,
    rl_updates.jsonl and trainer_state.json). Each patch's mean reward over its 8 samples at the counts file's weights; SE =
    SD over the 32 of (start s0 - start s1) / sqrt(32). Pass: final - start s0 > 4 SE; the control: perm's gain <= 4 SE."""
    d = Path(d)
    tags = ("start_s0", "start_s1", "rl_s0", "rl_s1", "perm_s0")
    dec = {t: _decode(d / "decodes" / f"{t}.npz") for t in tags}
    gate = json.loads((d / "gate" / "gate_maps_a100.json").read_text())
    prec = gate["precision_decision"]["precision"]
    psha, csha = RW.sha256_file(MAPS["patches"]), RW.sha256_file(MAPS["counts"])
    z0 = dec["start_s0"][0]
    same = all(np.array_equal(z["sample_idx"], z0["sample_idx"]) and np.array_equal(z["view"], z0["view"])
               and z["R"].shape == (32, 8) for z, _ in dec.values())
    meta = {t: (js["patches_sha256"] == psha, js["counts_sha256"] == csha, js["view"] == 0, js["k"] == 8,
                js["batch"] == 32, js["precision"] == prec, js["seed"] == int(t[-1])) for t, (_, js) in dec.items()}
    meta_ok = all(all(x) for x in meta.values())
    sha = {t: js["save_weights_sha256"] for t, (_, js) in dec.items()}
    saves_ok = (sha["start_s0"] == sha["start_s1"] == MAP_START_SHA and sha["rl_s0"] == sha["rl_s1"] != MAP_START_SHA
                and sha["perm_s0"] not in (MAP_START_SHA, sha["rl_s0"])
                and all(Path(dec[t][1]["save"]).name == "checkpoint-30" for t in ("rl_s0", "rl_s1", "perm_s0")))
    runs = {}
    for tag in ("rl", "perm"):
        rd = d / "runs" / tag
        runs[tag] = (json.loads((rd / "rl_record.json").read_text()),
                     [json.loads(x) for x in (rd / "rl_updates.jsonl").read_text().splitlines() if x.strip()])
    rec_ok = (runs["rl"][0]["control"] is None and runs["perm"][0]["control"] == "perm"
              and all(rc["samples_sha256"] == psha and rc["counts_sha256"] == csha and rc["precision"] == prec
                      and abs(rc["learning_rate"] - 9e-5) < 1e-12 and rc["max_steps"] == 30 and rc["k"] == 8
                      and abs(rc["beta"] - 0.05) < 1e-12 and rc["seed"] == 42 and rc["kl_guard"] is None
                      and rc["per_device_train_batch_size"] * rc["gradient_accumulation_steps"] == 32
                      and rc["training_patches"] == 32 and len(u) == 30 and [x["update"] for x in u] == list(range(1, 31))
                      for rc, u in runs.values()))
    m = {t: z["R"].astype(np.float64).mean(1) for t, (z, _) in dec.items()}
    n = len(m["start_s0"])
    se = float(np.std(m["start_s0"] - m["start_s1"], ddof=1) / math.sqrt(n))
    se_final = float(np.std(m["rl_s0"] - m["rl_s1"], ddof=1) / math.sqrt(n))
    gain = float(m["rl_s0"].mean() - m["start_s0"].mean())
    gperm = float(m["perm_s0"].mean() - m["start_s0"].mean())
    record("RL18 the learning check: the mean reward rises by more than 4 SE",
           same and meta_ok and saves_ok and rec_ok and n == 32 and gain > RL18_SE * se,
           f"{n} patches at view 0, K = 8, {prec}, at the counts file's weights: start {m['start_s0'].mean():.5f} (seed 1: "
           f"{m['start_s1'].mean():.5f}), after 30 updates {m['rl_s0'].mean():.5f} (seed 1: {m['rl_s1'].mean():.5f}): "
           f"gain {gain:.5f} = {gain / se:.1f} SE (SE {se:.5f}; the bar {RL18_SE * se:.5f}; the final's own SE "
           f"{se_final:.5f}); decodes and runs as recorded: {same and meta_ok and saves_ok and rec_ok}")
    record("RL18 control: the advantages permuted", gperm <= RL18_SE * se, f"gain {gperm:.5f} = {gperm / se:.1f} SE")
    beside = {}
    for tag, (rc, ups) in runs.items():
        t = np.array([u["time"] for u in ups])
        per = float(np.median(np.diff(t)))
        epoch_h = per * RL18_EPOCH / 3600
        onp = np.array([u["onpolicy_abs_dlogp"] for u in ups])
        peak = max((u.get("peak_mem_gib") or 0) for u in ups)
        rare = [ups[0]["rare7_share_of_written_px"], ups[-1]["rare7_share_of_written_px"]]
        beside[tag] = {"seconds_per_update": per, "a100_hours_per_epoch": epoch_h, "peak_mem_gib": peak,
                       "onpolicy_mean": float(onp.mean()), "onpolicy_max": float(onp.max()), "kl_first": ups[0]["kl"],
                       "kl_last": ups[-1]["kl"], "kl_max": max(u["kl"] for u in ups), "reward_first": ups[0]["reward"],
                       "reward_last": ups[-1]["reward"], "rare7_share_first_last": rare, "device": rc.get("device")}
        ok = tag != "rl" or (onp.mean() <= RL17_BOUND and epoch_h <= RL18_GO)
        record(f"RL18 beside, the {tag} run's cost and on-policy gap", ok,
               f"{len(ups)} updates at {rc['precision']} on {rc.get('device')}: {per:.1f} s an update (median) -> "
               f"{epoch_h:.3f} A100-hours an epoch of {RL18_EPOCH} updates (§8's estimate {RL18_EST}, the go's bar "
               f"{RL18_GO}); peak memory {peak:.1f} GiB; on-policy |d log pi| mean {onp.mean():.2e}, max {onp.max():.2e} "
               f"nats a map (RL17's bound {RL17_BOUND}); KL a map: update 1 {ups[0]['kl']:.2e}, update 30 "
               f"{ups[-1]['kl']:.4f}, max {beside[tag]['kl_max']:.4f}; logged reward {ups[0]['reward']:.5f} -> "
               f"{ups[-1]['reward']:.5f}; rare-7 share of written pixels {rare[0]:.4f} -> {rare[1]:.4f}")
    votes = {t: js.get("vote_miou_points") for t, (_, js) in dec.items()}
    EXTRA["rl18"] = {"precision": prec, "se": se, "se_final": se_final, "gain": gain, "gain_se": gain / se,
                     "perm_gain": gperm, "perm_gain_se": gperm / se, "means": {t: float(v.mean()) for t, v in m.items()},
                     "vote_miou_points": votes, "beside": beside, "maps_a100_gate": {
                         "passed": gate["passed"], "failed": gate["failed"], "rl14": gate.get("rl14"),
                         "rl17b": gate.get("rl17b")}}
    print(f"vote mIoU on the 32 at view 0 (points): {votes}")


def rl18_retry(d: Path):
    """RL18's retry at LR 3e-4 (M1's implementation item 3's retry rule, written 2026-12-05 16:15 before any M1 number;
    the job and this read, item 8, written 2026-12-06 before any retry number). `d` is RL18's job directory, now also
    holding kit/jobs/m1_rl18r.sh's output: decodes/retry_s{0,1}.{npz,json} (the retry's checkpoint-30, the 32 at view 0,
    K = 8, T = 1.0, batch 32, at the training precision) and runs/retry/ (rl_record.json, rl_updates.jsonl,
    trainer_state.json). Read exactly as RL18: each patch's mean reward over its 8 samples at the counts file's weights; SE
    = SD over the 32 of (start s0 - start s1) / sqrt(32), from the first job's start decodes. Pass: retry s0 - start s0 >
    4 SE. No new control: RL18's permuted control (LR 9e-5) held. M2's LR stays 9e-5 either way; a pass only at 3e-4 goes
    to Enric with the go/no-go."""
    d = Path(d)
    # retry_s1 is beside only (the final's own SE); the retry's job lost it to its 0.7 stop (item 8's addendum, 13:08)
    tags = ("start_s0", "start_s1", "retry_s0") + (("retry_s1",) if (d / "decodes" / "retry_s1.npz").exists() else ())
    has_s1 = "retry_s1" in tags
    dec = {t: _decode(d / "decodes" / f"{t}.npz") for t in tags}
    gate = json.loads((d / "gate" / "gate_maps_a100.json").read_text())
    prec = gate["precision_decision"]["precision"]
    psha, csha = RW.sha256_file(MAPS["patches"]), RW.sha256_file(MAPS["counts"])
    z0 = dec["start_s0"][0]
    same = all(np.array_equal(z["sample_idx"], z0["sample_idx"]) and np.array_equal(z["view"], z0["view"])
               and z["R"].shape == (32, 8) for z, _ in dec.values())
    meta_ok = all(js["patches_sha256"] == psha and js["counts_sha256"] == csha and js["view"] == 0 and js["k"] == 8
                  and js["batch"] == 32 and js["precision"] == prec and js["seed"] == int(t[-1])
                  for t, (_, js) in dec.items())
    sha = {t: js["save_weights_sha256"] for t, (_, js) in dec.items()}
    sha_9e5 = json.loads((d / "decodes" / "rl_s0.json").read_text())["save_weights_sha256"]
    saves_ok = (sha["start_s0"] == sha["start_s1"] == MAP_START_SHA and (not has_s1 or sha["retry_s0"] == sha["retry_s1"])
                and sha["retry_s0"] not in (MAP_START_SHA, sha_9e5)
                and all(Path(dec[t][1]["save"]).name == "checkpoint-30" for t in tags if t.startswith("retry")))
    rd = d / "runs" / "retry"
    rc = json.loads((rd / "rl_record.json").read_text())
    ups = [json.loads(x) for x in (rd / "rl_updates.jsonl").read_text().splitlines() if x.strip()]
    rec_ok = (rc["control"] is None and rc["samples_sha256"] == psha and rc["counts_sha256"] == csha
              and rc["precision"] == prec and abs(rc["learning_rate"] - 3e-4) < 1e-12 and rc["max_steps"] == 30
              and rc["k"] == 8 and abs(rc["beta"] - 0.05) < 1e-12 and rc["seed"] == 42 and rc["kl_guard"] is None
              and rc["per_device_train_batch_size"] * rc["gradient_accumulation_steps"] == 32
              and rc["training_patches"] == 32 and len(ups) == 30 and [x["update"] for x in ups] == list(range(1, 31)))
    m = {t: z["R"].astype(np.float64).mean(1) for t, (z, _) in dec.items()}
    n = len(m["start_s0"])
    se = float(np.std(m["start_s0"] - m["start_s1"], ddof=1) / math.sqrt(n))
    se_final = float(np.std(m["retry_s0"] - m["retry_s1"], ddof=1) / math.sqrt(n)) if has_s1 else None
    gain = float(m["retry_s0"].mean() - m["start_s0"].mean())
    s1_txt = (f"seed 1: {m['retry_s1'].mean():.5f}" if has_s1 else "seed 1 not decoded: the job's 0.7 stop")
    sef_txt = f"{se_final:.5f}" if has_s1 else "n/a (no seed 1)"
    record("RL18 retry at LR 3e-4: the mean reward rises by more than 4 SE",
           same and meta_ok and saves_ok and rec_ok and n == 32 and gain > RL18_SE * se,
           f"{n} patches at view 0, K = 8, {prec}, at the counts file's weights: start {m['start_s0'].mean():.5f} (seed 1: "
           f"{m['start_s1'].mean():.5f}), after 30 updates at LR 3e-4 {m['retry_s0'].mean():.5f} ({s1_txt}): gain "
           f"{gain:.5f} = {gain / se:.2f} SE (SE {se:.5f}; the bar {RL18_SE * se:.5f}; the final's own SE {sef_txt}); "
           f"decodes and run as recorded: {same and meta_ok and saves_ok and rec_ok}")
    t = np.array([u["time"] for u in ups])
    per = float(np.median(np.diff(t)))
    onp = np.array([u["onpolicy_abs_dlogp"] for u in ups])
    peak = max((u.get("peak_mem_gib") or 0) for u in ups)
    rare = [ups[0]["rare7_share_of_written_px"], ups[-1]["rare7_share_of_written_px"]]
    beside = {"seconds_per_update": per, "a100_hours_per_epoch": per * RL18_EPOCH / 3600, "peak_mem_gib": peak,
              "onpolicy_mean": float(onp.mean()), "onpolicy_max": float(onp.max()), "kl_first": ups[0]["kl"],
              "kl_last": ups[-1]["kl"], "kl_max": max(u["kl"] for u in ups), "reward_first": ups[0]["reward"],
              "reward_last": ups[-1]["reward"], "rare7_share_first_last": rare, "device": rc.get("device")}
    record("RL18 retry beside, the run's cost and on-policy gap",
           onp.mean() <= RL17_BOUND and beside["a100_hours_per_epoch"] <= RL18_GO,
           f"{len(ups)} updates at {rc['precision']} on {rc.get('device')}: {per:.1f} s an update (median) -> "
           f"{beside['a100_hours_per_epoch']:.3f} A100-hours an epoch of {RL18_EPOCH} updates; peak memory {peak:.1f} GiB; "
           f"on-policy |d log pi| mean {onp.mean():.2e}, max {onp.max():.2e} nats a map (RL17's bound {RL17_BOUND}); KL a "
           f"map: update 1 {ups[0]['kl']:.2e}, update 30 {ups[-1]['kl']:.4f}, max {beside['kl_max']:.4f}; logged reward "
           f"{ups[0]['reward']:.5f} -> {ups[-1]['reward']:.5f}; rare-7 share of written pixels {rare[0]:.4f} -> "
           f"{rare[1]:.4f}")
    votes = {t: js.get("vote_miou_points") for t, (_, js) in dec.items()}
    # Beside, asked by the flagship-2 orchestrator (6 Dec, before any retry number): does 3e-4 buy its gain by
    # sharpening (the rarest classes written less, KL up) rather than by learning? For the 9e-5 run, the 3e-4 run and
    # RL18's control: KL a map (first, last), the on-policy gap against RL17's bound, the 7 rarest classes' share of
    # written pixels (in training, first and last update; and in the read's decodes at view 0, seed 0, the trainer's
    # measure: their pixels over all pixels the samples wrote), the vote's mIoU on the 32 and the mean reward (seed 0).
    rare7 = np.asarray(rc["rare7"], np.int64)
    def dec_share(t):
        z = _decode(d / "decodes" / f"{t}.npz")[0]
        w = np.bincount(z["maps"].ravel().astype(np.int64), minlength=int(rc["classes"]))
        return float(w[rare7].sum() / w.sum())
    rows = {"start": (None, "start_s0", "start_s1")}
    for name, run, t0_, t1_ in (("9e-5 (RL18)", "rl", "rl_s0", "rl_s1"),
                                ("3e-4 (retry)", "retry", "retry_s0", "retry_s1" if has_s1 else None),
                                ("perm (RL18's control)", "perm", "perm_s0", None)):
        rows[name] = (run, t0_, t1_)
    table = {}
    for name, (run, t0_, t1_) in rows.items():
        js0 = json.loads((d / "decodes" / f"{t0_}.json").read_text())
        r0 = float(_decode(d / "decodes" / f"{t0_}.npz")[0]["R"].astype(np.float64).mean())
        row = {"decodes": [t0_, t1_], "mean_reward_s0": r0, "vote_miou_s0": js0.get("vote_miou_points"),
               "vote_miou_s1": (json.loads((d / "decodes" / f"{t1_}.json").read_text()).get("vote_miou_points")
                                if t1_ else None),
               "rare7_share_decoded_s0": dec_share(t0_)}
        if run:
            u = [json.loads(x) for x in (d / "runs" / run / "rl_updates.jsonl").read_text().splitlines() if x.strip()]
            lr = json.loads((d / "runs" / run / "rl_record.json").read_text())["learning_rate"]
            row.update({"learning_rate": lr, "kl_first": u[0]["kl"], "kl_last": u[-1]["kl"],
                        "onpolicy_mean": float(np.mean([x["onpolicy_abs_dlogp"] for x in u])),
                        "onpolicy_max": float(max(x["onpolicy_max_abs_dlogp"] for x in u)),
                        "rare7_share_trained_first_last": [u[0]["rare7_share_of_written_px"],
                                                           u[-1]["rare7_share_of_written_px"]],
                        "logged_reward_first_last": [u[0]["reward"], u[-1]["reward"]]})
        table[name] = row
    print(f"beside (rare 7 = classes {rare7.tolist()}; RL17's on-policy bound {RL17_BOUND} nats a map):")
    for name, r in table.items():
        tr = (f"KL a map {r['kl_first']:.2e} -> {r['kl_last']:.3f}; on-policy mean {r['onpolicy_mean']:.2e}, max "
              f"{r['onpolicy_max']:.2e}; rare-7 share trained {r['rare7_share_trained_first_last'][0]:.4f} -> "
              f"{r['rare7_share_trained_first_last'][1]:.4f}; " if "kl_first" in r else "")
        print(f"  {name:22s} reward s0 {r['mean_reward_s0']:.5f}; {tr}rare-7 share decoded (s0) "
              f"{r['rare7_share_decoded_s0']:.4f}; vote mIoU s0 {r['vote_miou_s0']:.2f}"
              + (f", s1 {r['vote_miou_s1']:.2f}" if r["vote_miou_s1"] is not None else ""))
    EXTRA["rl18_retry"] = {"precision": prec, "learning_rate": 3e-4, "se": se, "se_final": se_final, "gain": gain,
                           "retry_s1_decoded": has_s1,
                           "gain_se": gain / se, "means": {t: float(v.mean()) for t, v in m.items()},
                           "vote_miou_points": votes, "beside": beside, "beside_runs": table, "rare7": rare7.tolist()}
    print(f"vote mIoU on the 32 at view 0 (points): {votes}")


# ================================================================================================== A1: RL19-RL21 (CPU)
# docs/plans/paper_c_rl.md §5, "A1. The encoders' analogue on maps": Route C on PASTIS-7 with and without the Lovász-softmax
# loss. RL19 the loss, RL20 the layout, RL21 the arms; each with a control that must fail.
A1_CE, A1_LOV = "eo_seg/s70j_c_p7", "eo_seg/s70j_c_p7_lovasz"
A1_BASE = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_ext_map_nc_ckpt2960")    # p7j196's base
A1_OUT = Path("/data/enric/reports/paper_c/rl/a1/gate")
_A1 = {}


def _a1_cfg(name: str, extra=()):
    return _compose(name, [f"finetune.init_from={A1_BASE}", "seed=42"] + list(extra))


def rl19():
    """RL19, the loss (eo/finetune/lovasz.py): (a) on hard one-hot predictions the Lovász-softmax loss equals 1 - the mean
    Jaccard index over the classes present in the labels (void dropped), to 1e-12 in fp64 over 50 random cases; control:
    the errors left unsorted give another value. (b) its gradient w.r.t. the logits equals central finite differences
    (fp64) to 1e-6 relative of the largest; control: the unsorted value's gradient does not."""
    from eo.finetune import lovasz as LV
    g = torch.Generator().manual_seed(19)
    worst, n_cases, ctl = 0.0, 50, []
    for t in range(n_cases):
        B, C, H, W, ig = 2, 6, 12, 12, 5
        y = torch.randint(0, C, (B, H, W), generator=g)                   # class 5 is void (about a sixth of the pixels)
        pred = torch.randint(0, C - 1, (B, H, W), generator=g)
        if t % 2:                                                         # half the cases: predictions near the truth
            keep = torch.rand((B, H, W), generator=g) < 0.7
            pred = torch.where(keep & (y != ig), y, pred)
        onehot = torch.nn.functional.one_hot(pred, C).permute(0, 3, 1, 2).double()
        p, yy = LV.flatten(onehot, y, ig)
        loss = float(LV.lovasz_softmax_flat(p, yy))
        pp, gt = pred[y != ig], y[y != ig]
        js = [float(((pp == c) & (gt == c)).sum()) / float(((pp == c) | (gt == c)).sum()) for c in range(C) if (gt == c).any()]
        want = 1.0 - float(np.mean(js))
        worst = max(worst, abs(loss - want))
        # the unsorted control can coincide on a case; it must differ on most
        ctl.append(abs(float(LV.lovasz_softmax_flat(p, yy, sort=False)) - want))
    diffs = np.asarray(ctl)
    record("RL19 (a) hard one-hot: the loss = 1 - mean Jaccard over the present classes", worst <= 1e-12,
           f"max |loss - (1 - mIoU)| {worst:.2e} over {n_cases} cases (bound 1e-12)")
    record("RL19 (a) control: the errors left unsorted", (diffs > 1e-3).mean() >= 0.9,
           f"{int((diffs > 1e-3).sum())}/{n_cases} cases differ by > 1e-3 (median {np.median(diffs):.3f}); must be >= 90%")

    def fd_check(sort: bool):
        torch.manual_seed(7)
        logits = torch.randn(2, 5, 5, 5, dtype=torch.float64, requires_grad=True)
        y = torch.randint(0, 5, (2, 5, 5))
        y[0, 0, :3] = 4                                                   # void pixels (label 4)
        loss = LV.lovasz_softmax(logits, y, ignore=4)
        ga, = torch.autograd.grad(loss, logits)
        fd = torch.zeros_like(logits)
        flat = logits.detach().clone().view(-1)
        eps = 1e-6
        for i in range(flat.numel()):
            hi, lo = flat.clone(), flat.clone()
            hi[i] += eps
            lo[i] -= eps
            fhi = LV.lovasz_softmax(hi.view_as(logits), y, ignore=4, sort=sort)
            flo = LV.lovasz_softmax(lo.view_as(logits), y, ignore=4, sort=sort)
            fd.view(-1)[i] = (fhi - flo) / (2 * eps)
        return float((ga - fd).abs().max() / fd.abs().max()), float(loss)
    rel, val = fd_check(True)
    rel_c, _ = fd_check(False)
    record("RL19 (b) the gradient equals central finite differences", rel <= 1e-6,
           f"max |autograd - FD| / max |FD| = {rel:.2e} (bound 1e-6; loss {val:.4f}, 250 logits, fp64)")
    record("RL19 (b) control: FD of the unsorted value against the loss's gradient", rel_c > 1e-2,
           f"{rel_c:.2e} (must exceed 1e-2)")


def _a1_datasets():
    if "ds" not in _A1:
        from eo.data import seg_dataset as SD
        cfg = _a1_cfg(A1_CE)
        _A1["cfg"] = cfg
        _A1["ds"] = {w: SD.build(cfg, w) for w in ("train", "eval")}
        # Route A's PASTIS-7 sequence for the same views: p7j196's own config
        _A1["route_a"] = {w: SD.build(_compose("eo_seg/s70j_b4375", [f"finetune.init_from={A1_BASE}", "seed=42"]), w)
                          for w in ("train", "eval")}
    return _A1["cfg"], _A1["ds"], _A1["route_a"]


def _a1_layout_ok(item, ra, cs: int):
    """RL20 (a)'s checks for one item at a head slice starting at cs: the slice is the copy of the last date's S2 image
    tokens, at positions 1,387 + i, after every date block; the first 1,407 tokens are Route A's PASTIS-7 inputs."""
    from eo.data import seg_head_dataset as HD
    ids, pos, mod = item["input_ids"], item["position_ids"], item["modality_ids"]
    last = 6 * 201 + 3                                                    # the last date's BO_S2L2A (sequence index)
    s2 = ra["input_ids"]
    ok = {
        "slice = the last date's image tokens": bool(torch.equal(ids[cs:cs + 196], ids[last + 1:last + 197])),
        "slice positions 1,387..1,582": bool(torch.equal(pos[cs:cs + 196], torch.arange(1387, 1583))),
        "198 after the last date's own": bool(torch.equal(pos[cs:cs + 196] - pos[last + 1:last + 197],
                                                         torch.full((196,), 198))),
        "every date block before it": bool(cs > max(int(i) for i in (mod == 9).nonzero().flatten())),
        "S2 modality on the slice": bool((mod[cs:cs + 196] == mod[last + 1]).all()) and int(mod[last + 1]) != 0,
        "the 1,407 inputs are Route A's": bool(torch.equal(ids[:1407], s2[:1407])
                                              and torch.equal(pos[:1407], ra["position_ids"][:1407])),
        "the length": ids.shape[0] == HD.P7_LENGTH == 1605,
    }
    return ok


def rl20():
    """RL20, the layout (eo/data/seg_head_dataset.py, PASTIS-7): (a) on 16 train and 16 val views, full and wrong, the head's
    slice (seg_head.copy_start = 1,408) holds the second copy of the last date's 196 S2 tokens at positions 1,387..1,582,
    after all seven date blocks, and the 1,407 tokens before the copy are Route A's PASTIS-7 inputs (p7j196's sequence).
    Control: the first date's positions (its image tokens, sequence 4..199) fail the same check. (b) on the base under an
    untrained head (fp32, CPU): the copy's first image token's state at every head layer moves when the FIRST date's image
    tokens are replaced (it sees all seven dates). Control: the first date's own states do not move when only the copy
    changes (the causal mask)."""
    cfg, ds, ra = _a1_datasets()
    cs = int(cfg.seg_head.copy_start)
    bad, bad_ctl, n = [], 0, 0
    for w in ("train", "eval"):
        d, r = ds[w], ra[w]
        views = [d.view_at(i) for i in range(16)]
        for v in views:
            for var in ("full", "wrong"):
                it = d.head_item(v, var)
                seq = r.sequence(v, var)
                ok = _a1_layout_ok(it, seq, cs)
                n += 1
                if not all(ok.values()):
                    bad.append((w, v, var, [k for k, x in ok.items() if not x]))
                okc = _a1_layout_ok(it, seq, 4)
                bad_ctl += int(not all(okc.values()))
    record("RL20 (a) the head reads the copy after all seven dates", not bad and cs == d.copy_start == 1408,
           f"{n - len(bad)}/{n} items pass every check (copy_start {cs}, the dataset's {d.copy_start}); first failures {bad[:2]}")
    record("RL20 (a) control: the first date's positions", bad_ctl == n, f"{bad_ctl}/{n} items fail at slice 4..199")

    from eo.finetune.seg_head import build_head_model
    model, _ = build_head_model(A1_CE, None, device="cpu", overrides=[f"finetune.init_from={A1_BASE}", "seed=42"])
    model.float().eval()
    _A1["model_ce"] = model
    d = ds["eval"]
    v0, v1 = 0, 1
    a = d.head_item(d.view_at(v0), "full")
    b = d.head_item(d.view_at(v1), "full")
    first = slice(4, 200)                                                 # the first date's image tokens
    x_first = {k: a[k].clone() for k in ("input_ids", "position_ids", "attention_mask")}
    x_first["input_ids"][first] = b["input_ids"][first]                   # another patch's first date
    x_copy = {k: a[k].clone() for k in ("input_ids", "position_ids", "attention_mask")}
    x_copy["input_ids"][cs:cs + 196] = b["input_ids"][cs:cs + 196]        # only the copy changed
    with torch.no_grad():
        def feats(x, sl):
            out = model.lm.model(input_ids=x["input_ids"][None], attention_mask=x["attention_mask"][None],
                                 position_ids=x["position_ids"][None], output_hidden_states=True, use_cache=False)
            return [out.hidden_states[i][0, sl] for i in model.layers]
        f0 = feats(a, slice(cs, cs + 196))
        f1 = feats(x_first, slice(cs, cs + 196))
        moved = [float((p[0] - q[0]).abs().max()) for p, q in zip(f0, f1)]
        g0 = feats(a, first)
        g1 = feats(x_copy, first)
        still = [float((p - q).abs().max()) for p, q in zip(g0, g1)]
    record("RL20 (b) the copy's first token sees the first date", min(moved) > 1e-3,
           f"max |delta| of its state at layers {model.layers}: {[f'{m:.3g}' for m in moved]} (each must exceed 1e-3)")
    record("RL20 (b) control: the first date's states when only the copy changes", max(still) == 0.0,
           f"max |delta| {max(still):.3g} (must be 0)")


def rl21():
    """RL21, the arms: (a) the two overlays, composed as a run composes them, differ in exactly seg_head.loss (ce against
    ce_lovasz). Control: the Lovász arm at learning_rate 1e-3 is caught (a second key differs). (b) the key reaches the
    model: wrap_model builds each arm's loss, and on two val views with equal weights the Lovász arm's loss minus the CE
    arm's equals eo/finetune/lovasz's term on the same logits (1e-6). Control: the Lovász model read as ce gives 0."""
    ce, lov = _flat(_a1_cfg(A1_CE)), _flat(_a1_cfg(A1_LOV))
    d = _cfg_diff(ce, lov)
    record("RL21 (a) the arms differ in exactly seg_head.loss", d == ["seg_head.loss"]
           and ce["seg_head.loss"] == "ce" and lov["seg_head.loss"] == "ce_lovasz", f"differences {d}")
    dc = _cfg_diff(ce, _flat(_a1_cfg(A1_LOV, ["learning_rate=1e-3"])))
    record("RL21 (a) control: a changed LR caught", "learning_rate" in dc and dc != ["seg_head.loss"],
           f"differences {dc}")

    from eo.finetune import lovasz as LV
    from eo.finetune.seg_head import build_head_model
    m_ce = _A1.get("model_ce")
    if m_ce is None:
        m_ce, _ = build_head_model(A1_CE, None, device="cpu", overrides=[f"finetune.init_from={A1_BASE}", "seed=42"])
    m_lov, _ = build_head_model(A1_LOV, None, device="cpu", overrides=[f"finetune.init_from={A1_BASE}", "seed=42"])
    m_ce.float().eval()
    m_lov.float().eval()
    m_lov.load_state_dict(m_ce.state_dict())
    _, ds, _ = _a1_datasets()
    e = ds["eval"]
    items = [e.head_item(e.view_at(i), "full") for i in range(2)]
    x = {k: torch.stack([it[k] for it in items]) for k in ("input_ids", "attention_mask", "position_ids", "seg_labels")}
    with torch.no_grad():
        oc = m_ce(**x)
        ol = m_lov(**x)
        term = float(LV.lovasz_softmax(oc.logits.float(), x["seg_labels"], m_ce.ignore))
        m_lov.loss_kind = "ce"
        oc2 = m_lov(**x)
        m_lov.loss_kind = "ce_lovasz"
    diff = float(ol.loss - oc.loss)
    record("RL21 (b) the key reaches the model's loss", m_ce.loss_kind == "ce" and m_lov.loss_kind == "ce_lovasz"
           and abs(diff - term) <= 1e-6 and 0.0 < term < 1.0,
           f"loss kinds {m_ce.loss_kind} / {m_lov.loss_kind}; Lovász arm - CE arm {diff:.6f}, the term {term:.6f} "
           f"(CE {float(oc.loss):.4f}; logits equal: {bool(torch.equal(oc.logits, ol.logits))})")
    record("RL21 (b) control: the Lovász model read as ce", abs(float(oc2.loss - oc.loss)) <= 1e-7
           and abs(float(oc2.loss - oc.loss) - term) > 1e-3, f"difference {float(oc2.loss - oc.loss):.2e} against the term {term:.4f}")


A1_CHECKS = {"RL19": rl19, "RL20": rl20, "RL21": rl21}


MAP_CPU_CHECKS = {"RL13a": rl13_a, "RL13b": rl13_b, "RL15a": rl15_a, "RL15b": rl15_b, "RL15c": rl15_c, "RL16": rl16,
                  "RL17a": rl17_a, "RL17b": lambda: rl17_b("fp32"), "RL13c": rl13_c, "RL18pre": rl18_pre,
                  "RL18cpu": rl18_cpu, "RL14": lambda: rl14("cpu")}
MAP_A100_CHECKS = {"RL14": lambda: rl14("cuda"), "RL17b": rl17_precision}


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("cpu", "model", "rl12", "maps_cpu", "maps_a100", "rl18", "rl18retry", "a1"),
                    required=True)
    ap.add_argument("--only", default=None, help="comma-separated keys of the part's checks")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--rl12", type=Path, default=None, help="RL12's directory (decodes and update logs)")
    ap.add_argument("--rl18", type=Path, default=None, help="RL18's job directory (gate, decodes, runs)")
    ap.add_argument("--out", type=Path, default=None, help=f"default {OUT}; the map parts {MAP_OUT}")
    for key in MAPS:                 # M1: the map gates' inputs; RL18's job passes lts4's copies
        if key not in ("config", "smoke"):
            ap.add_argument(f"--map-{key.replace('_', '-')}", default=None)
    a = ap.parse_args()
    DEVICE = a.device
    for key in MAPS:
        if key not in ("config", "smoke") and getattr(a, f"map_{key}", None) is not None:
            MAPS[key] = Path(getattr(a, f"map_{key}"))
    maps_part = a.part in ("maps_cpu", "maps_a100", "rl18", "rl18retry")
    if a.out is None:
        a.out = MAP_OUT if maps_part else (A1_OUT if a.part == "a1" else OUT)
    _MAP_RUN["out"] = a.out
    if a.device == "cuda":
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or not torch.cuda.is_available():
            sys.exit("--device cuda needs CUDA_DEVICE_ORDER=PCI_BUS_ID and one visible card")
        name = torch.cuda.get_device_name(0)
        if "TITAN V" in name:
            sys.exit("not on the TITAN V (it stalls under load): the GTX Titan X or the CPU")
        print(f"device: {name}")
    t0 = time.time()
    if a.part == "rl12":
        if a.rl12 is None:
            sys.exit("--part rl12 needs --rl12")
        checks = {"RL12": lambda: rl12(a.rl12)}
    elif a.part == "rl18":
        if a.rl18 is None:
            sys.exit("--part rl18 needs --rl18")
        checks = {"RL18": lambda: rl18(a.rl18)}
    elif a.part == "rl18retry":
        if a.rl18 is None:
            sys.exit("--part rl18retry needs --rl18 (RL18's job directory, with the retry's decodes and run)")
        checks = {"RL18retry": lambda: rl18_retry(a.rl18)}
    elif a.part == "a1":
        checks = A1_CHECKS
    elif a.part == "maps_cpu":
        checks = MAP_CPU_CHECKS
    elif a.part == "maps_a100":
        if a.device != "cuda":
            sys.exit("--part maps_a100 runs on the A100 (--device cuda)")
        checks = MAP_A100_CHECKS
    else:
        checks = CPU_CHECKS if a.part == "cpu" else MODEL_CHECKS
    names = a.only.split(",") if a.only else list(checks)
    for n in names:
        try:
            checks[n]()
        except Exception as e:                                   # a crash is a failure, recorded with its trace
            record(f"{n} crashed", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    n_fail = sum(1 for r in RESULTS if r[1] == "FAIL")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "eo/rl", "eo/scripts/verify_rl.py",
                            "eo/scripts/rl_counts.py", "eo/scripts/rl_read.py", "eo/data/ben_dataset.py",
                            "eo/train/preflight.py", "pretrain.py", ":(glob)conf/pretrain_vision/eo_ben/benv2_rl*.yaml",
                            "eo/scripts/rl_maps.py", ":(glob)conf/pretrain_vision/eo_seg/s70j_b4375_rl*.yaml"],
                           capture_output=True, text=True).stdout.split("\n")
    # the code the gate ran, file by file: an RCP checkout (kit/RL<k>_SOURCE.txt) is matched against these
    code = sorted([*(REPO / "eo/rl").glob("*.py"), *(REPO / "conf/pretrain_vision/eo_ben").glob("benv2_rl*.yaml"),
                   *(REPO / "conf/pretrain_vision/eo_seg").glob("s70j_b4375_rl*.yaml"),
                   *(REPO / f for f in ("eo/scripts/rl_counts.py", "eo/scripts/rl_read.py", "eo/scripts/verify_rl.py",
                                        "eo/scripts/rl_maps.py", "eo/data/ben_dataset.py", "eo/train/preflight.py",
                                        "pretrain.py", "eo/finetune/lovasz.py", "eo/finetune/seg_head.py",
                                        "eo/data/seg_head_dataset.py", "conf/pretrain_vision/eo_seg/s70j_c_p7.yaml",
                                        "conf/pretrain_vision/eo_seg/s70j_c_p7_lovasz.yaml"))])
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"part": a.part, "device": a.device, "checks": [{"name": r[0], "result": r[1], "detail": r[2]} for r in RESULTS],
           "passed": len(RESULTS) - n_fail, "failed": n_fail, "seconds": round(time.time() - t0), "head": head,
           "uncommitted": [x for x in dirty if x.strip()],
           "code_sha256": {str(p.relative_to(REPO)): RW.sha256_file(str(p)) if p.exists() else "absent" for p in code},
           "written": time.strftime("%F %T")}
    if maps_part:                    # M1: the inputs the map gates read, and what a part adds (the precision decision)
        rep["maps_inputs"] = {k: str(v) for k, v in MAPS.items()}
        rep.update(EXTRA)
    tag = f"gate_{a.part}" + ("" if not a.only else "_" + a.only.replace(",", "_"))
    (a.out / f"{tag}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed ({time.time() - t0:.0f} s) -> {a.out / (tag + '.json')}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
