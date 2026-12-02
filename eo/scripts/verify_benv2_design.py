#!/usr/bin/env python
"""Gate for A4's other BEN v2 output designs (docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-01 14:45). `.venv`.

    CUDA_VISIBLE_DEVICES= .venv/bin/python eo/scripts/verify_benv2_design.py [--only ZD1,ZD3] [--skip-train]

Every check is paired with a deliberately broken control that must fail it (CLAUDE.md rule 2):
  ZD1  ben.output absent or "set": lm_dataset's BEN path returns ben_dataset's own examples, bit for bit, with and without
       the date. Control: a `queries` dataset's examples differ.
  ZD2  every design's inputs (chunks, condition, order, positions) equal the set design's for the same (seed, epoch, row).
       Control: the design at epoch + 1.
  ZD3  P-Q's block, answers and the scoring prompt. Controls: labels read one position off; another patch's truth.
  ZD4  P-R's map: cells19's classes, on the lattice 198 x k after each input token. Controls: another row's cells; a map
       moved by one position.
  ZD5  cells19: exactly the train and val rows, no test row, each patch's union inside its labels, the pinned SHA-256.
       Control: the next row's cells.
  ZD6  P-M's encoded answers and loss: a direct computation, and HF's normalization across micro-batches. Controls:
       another patch's answers; r = 1 pooling.
  ZD7  P-R's first-occurrence estimator against exact enumeration on a toy chain; P-Q's and P-M's one-pass scores equal
       the training example's own logits on the base. Controls: the estimator without its mask; logits one position off.
  ZD8  pretrain.py, 2 steps on CPU at fp32 from the pilot's base, per design (as Step 4's ZB15). Control: BEN's rows moved.
  ZD9  scoring on the base, 4 val patches per design (P-R with its cache check). Controls: prompts of another design refused.
  ZD10 each overlay differs from its parent (benv2_lora, benv2_t6_t3) in exactly its design's keys. Control: against
       another parent.
  ZD11 the confirmation overlays (T6's recipe, the date first; added 16:39): pretrain.py 2 steps on CPU, then the scorer on
       4 val patches from that checkpoint. Control: the same checkpoint scored with ben.date=none reads other probabilities.
  ZD12 design (D), M with O4b's dihedral views (added 2026-12-02): benv2d_m_d8 differs from benv2d_m_t6 in exactly
       ben.dihedral and from benv2_opt_d8 in exactly the design's keys; its train examples take O4b's view, condition,
       order and input tokens example by example; without views every design's examples and val prompts are bit-identical
       to the code that trained and scored them (ben_design.py at 48ac360), and val stays in view 0; a design refuses
       ben.oversample and ben.order. Controls: benv2d_m_t6 against benv2_opt_d8; the pre-views code on the same base
       matches O4b's inputs only where view 0 was drawn; the set design accepts both options.
  ZD13 benv2d_m_d8 through pretrain.py, 2 steps on CPU, then the scorer on 4 val patches: val reads exactly what
       benv2d_m_t6's config reads. Controls: BEN's rows moved; scored without the date, it reads other probabilities.
Writes /data/enric/reports/benv2/design/gate/gate.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eo.data import ben_dataset as D  # noqa: E402
from eo.data import ben_design as BDZ  # noqa: E402
from eo.data import ben_vocab_nc as N  # noqa: E402

PL_BASE = Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960")
OUT = Path("/data/enric/reports/benv2/design/gate")
RESULTS = []
DESIGNS = {"queries": "eo_ben/benv2d_q", "map": "eo_ben/benv2d_r", "mil": "eo_ben/benv2d_m"}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=["finetune.init_from=/nonexistent"] + list(overrides))


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _flat_cfg(name):
    from omegaconf import OmegaConf
    return _flat(OmegaConf.to_container(_compose(name), resolve=False))


def _same(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _n_in(ds_design, pos: int) -> int:
    srcs = ds_design.base.inputs_for(pos)
    return len(srcs) * D.INPUT_WIDTH + (D.DATE_WIDTH if ds_design.date != "none" else 0)


# ----------------------------------------------------------------------------------------------------------- ZD1
def zd1():
    from lm_dataset.load_dataset import _build_ben
    for cname in ("eo_ben/benv2_lora", "eo_ben/benv2_t6_t3"):
        cfg = _compose(cname)
        for want, role in (("train", "train"), ("eval", "val")):
            a = _build_ben(cfg, want)
            b = D.from_config(cfg, role, max_length=cfg.max_length)
            ok = type(a) is D.BenTokenDataset and len(a) == len(b)
            for ep in (0, 3):
                a.set_epoch(ep)
                b.set_epoch(ep)
                ok = ok and all(_same(a[i], b[i]) for i in (0, 1, 17, 999, len(a) - 1))
            record(f"ZD1 {cname} {want}: the set design unchanged", ok,
                   f"{type(a).__name__}, {len(a)} patches; 5 positions x 2 epochs bit-identical to ben_dataset.from_config")
    cfg_q = _compose("eo_ben/benv2d_q")
    q = _build_ben(cfg_q, "train")
    b = D.from_config(_compose("eo_ben/benv2_lora"), "train", max_length=417)
    differ = not _same(q[0], b[0])
    record("ZD1 control: a queries dataset is not the set's", differ and type(q).__name__ == "BenDesignDataset",
           f"{type(q).__name__}; example 0 differs from the set design's: {differ}")


# ----------------------------------------------------------------------------------------------------------- ZD2
def zd2():
    from lm_dataset.load_dataset import _build_ben
    for out, cname in DESIGNS.items():
        for parent, date in (("eo_ben/benv2_lora", False),):
            cfg = _compose(cname)
            ds = _build_ben(cfg, "train")
            st = D.from_config(_compose(parent), "train", max_length=417)
            ok, ctrl = True, False
            rng = np.random.default_rng(0)
            for ep in (0, 1):
                ds.set_epoch(ep)
                st.set_epoch(ep)
                for i in rng.choice(len(ds), 64, replace=False):
                    a, b = ds[int(i)], st[int(i)]
                    n = _n_in(ds, int(i))
                    ok = ok and ds.base.inputs_for(int(i)) == st.inputs_for(int(i)) \
                        and torch.equal(a["input_ids"][:n], b["input_ids"][:n]) \
                        and torch.equal(a["position_ids"][:n], b["position_ids"][:n]) \
                        and torch.equal(a["modality_ids"][:n], b["modality_ids"][:n])
            ds.set_epoch(2)
            st.set_epoch(1)
            ctrl = any(ds.base.inputs_for(i) != st.inputs_for(i) for i in range(64))
            record(f"ZD2 {out}: the set design's inputs", ok, "128 train examples (2 epochs): inputs, positions, modality ids equal")
            record(f"ZD2 control {out}: epoch + 1", ctrl, "the design at epoch 2 against the set at epoch 1: conditions differ")
    # with the date: the confirmation overlays against T6's
    cfg = _compose("eo_ben/benv2d_r_t6")
    ds = _build_ben(cfg, "train")
    st = D.from_config(_compose("eo_ben/benv2_t6_t3"), "train", max_length=421)
    ok = True
    for i in range(32):
        a, b = ds[i], st[i]
        n = _n_in(ds, i)
        ok = ok and torch.equal(a["input_ids"][:n], b["input_ids"][:n]) and torch.equal(a["position_ids"][:n], b["position_ids"][:n])
        ok = ok and int(a["position_ids"][n]) == int(b["position_ids"][n])        # the block starts where the label block does
    record("ZD2 map with the date: T6's inputs and lattice", ok, "32 examples: inputs, lattice positions and the block's start equal")


# ----------------------------------------------------------------------------------------------------------- ZD3
def zd3():
    from lm_dataset.load_dataset import _build_ben
    for cname in ("eo_ben/benv2d_q", "eo_ben/benv2d_q_t6"):
        cfg = _compose(cname)
        ds = _build_ben(cfg, "eval")
        ok, c_shift, c_other = True, False, False
        for i in range(40):
            ex = ds[i]
            row = int(ds.rows[i])
            n = _n_in(ds, i)
            blk = ex["input_ids"][n:n + 21]
            lab = ex["labels"]
            truth = ds.truth(row)
            ans = torch.tensor([N.CLASS_IDS[k] if truth[k] else N.EO_BEN for k in range(19)])
            ok = ok and torch.equal(blk, torch.tensor([N.BO_BEN] + N.CLASS_IDS + [N.EO_BEN]))
            ok = ok and torch.equal(lab[n + 2:n + 21], ans) and bool((lab[:n + 2] == -100).all()) and bool((lab[n + 21:] == -100).all())
            c_shift = c_shift or not torch.equal(lab[n + 1:n + 20], ans)
            other = ds.truth(int(ds.rows[i + 1]))
            if (other != truth).any():
                c_other = c_other or not torch.equal(lab[n + 2:n + 21], torch.tensor([N.CLASS_IDS[k] if other[k] else N.EO_BEN for k in range(19)]))
        for cond in ("S2", "S1S2"):
            dsc = __import__("eo.data.ben_design", fromlist=["x"]).from_config(cfg, "val", condition=cond)
            for i in range(8):
                ex = dsc[i]
                p = dsc.prompt(i, cond)
                pp = dsc.prompt_positions(i, cond)
                L = p.shape[0]
                ok = ok and torch.equal(p, ex["input_ids"][:L]) and (pp is None or torch.equal(pp, ex["position_ids"][:L]))
                ok = ok and (pp is not None or torch.equal(ex["position_ids"][:L], torch.arange(L)))
        record(f"ZD3 {cname}: queries block, answers and prompts", ok,
               "40 val examples: BO_BEN c_0..c_18 EO_BEN, answer k at block position 2 + k, -100 elsewhere; 16 prompts = "
               "the examples up to c_18 at their positions")
        record(f"ZD3 control {cname}: labels one off / another patch's truth", c_shift and c_other,
               f"one off differs {c_shift}; another patch's answers differ {c_other}")


# ----------------------------------------------------------------------------------------------------------- ZD4
def zd4():
    from lm_dataset.load_dataset import _build_ben
    for cname in ("eo_ben/benv2d_r", "eo_ben/benv2d_r_t6"):
        cfg = _compose(cname)
        ds = _build_ben(cfg, "eval")
        ok, c_other, c_moved = True, False, False
        for i in range(40):
            ex = ds[i]
            row = int(ds.rows[i])
            srcs = ds.base.inputs_for(i)
            n = _n_in(ds, i)
            ids, pos, lab = ex["input_ids"], ex["position_ids"], ex["labels"]
            want = torch.tensor([N.CLASS_IDS[int(c)] for c in ds.cells[row]])
            ok = ok and int(ids[n]) == N.BO_BEN and torch.equal(ids[n + 1:n + 197], want) and int(ids[n + 197]) == N.EO_BEN
            ok = ok and torch.equal(lab[n + 1:n + 198], ids[n + 1:n + 198]) and bool((lab[:n + 1] == -100).all())
            # alignment: map cell i (1..196) at 198 x (blocks after it) from each input block's token i
            d0 = D.DATE_WIDTH if ds.date != "none" else 0
            for j, _ in enumerate(srcs):
                tok = d0 + 198 * j + 1 + torch.arange(196)                    # input block j's 196 image tokens (indices)
                off = pos[n + 1:n + 197] - pos[tok]
                ok = ok and bool((off == 198 * (len(srcs) - j)).all())
                moved = (pos[n + 2:n + 197] - pos[tok[:-1]])
                c_moved = c_moved or bool((moved != 198 * (len(srcs) - j)).any())
            other = torch.tensor([N.CLASS_IDS[int(c)] for c in ds.cells[int(ds.rows[i + 1])]])
            c_other = c_other or not torch.equal(ids[n + 1:n + 197], other)
        record(f"ZD4 {cname}: the map block on the lattice", ok,
               "40 val examples: m_i = cells19's class, each 198 x (blocks after) from its input tokens, next-token labels")
        record(f"ZD4 control {cname}: another row's cells / the map moved by one", c_other and c_moved,
               f"another row's cells differ {c_other}; offsets of a map moved by one are off {c_moved}")


# ----------------------------------------------------------------------------------------------------------- ZD5
def zd5():
    import hashlib
    idx = D.load_index_v2(D.BENV2_ROOT)
    cells = np.load(Path(BDZ.REFMAP_ROOT) / BDZ.CELLS_FILE)
    sha = hashlib.sha256(np.ascontiguousarray(cells).tobytes()).hexdigest()
    split = idx["split"].to_numpy()
    has = (cells >= 0).all(1)
    none = (cells < 0).all(1)
    y = np.stack([(idx["labels19"].to_numpy() >> k) & 1 for k in range(19)], 1).astype(bool)
    union = np.stack([(cells == k).any(1) for k in range(19)], 1)
    tv = split != "test"
    ok = (sha == BDZ.CELLS_SHA256 and (has == tv).all() and (none == ~tv).all()
          and not (union[tv] & ~y[tv]).any())
    record("ZD5 cells19", ok, f"sha256 {sha[:12]}… (pinned {BDZ.CELLS_SHA256[:12]}…); {int(has.sum())} rows with cells = "
                              f"train + val ({int(tv.sum())}); {int((none & ~tv).sum())} test rows, all -1; every union inside its labels")
    nxt = np.roll(cells[tv], 1, 0)
    un2 = np.stack([(nxt == k).any(1) for k in range(19)], 1)
    bad = int((un2 & ~y[tv]).any(1).sum())
    record("ZD5 control: the next row's cells", bad > 1000, f"{bad} patches get a class outside their labels")


# ----------------------------------------------------------------------------------------------------------- ZD6
def zd6():
    from lm_dataset.load_dataset import _build_ben
    cfg = _compose("eo_ben/benv2d_m")
    ds = _build_ben(cfg, "eval")
    ok, c_other = True, False
    exs = [ds[i] for i in range(6)]
    for i, ex in enumerate(exs):
        lab = ex["labels"]
        q = int((lab != -100).nonzero().max())
        ans = lab[q - 18:q + 1]
        truth = torch.tensor(ds.truth(int(ds.rows[i])))
        ok = ok and torch.equal(ans == torch.tensor(N.CLASS_IDS), truth) and int((lab != -100).sum()) == 19
        n = _n_in(ds, i)
        ok = ok and q == n + 196 and bool((ex["input_ids"][n:n + 196] == N.BO_BEN).all()) and int(ex["input_ids"][n + 196]) == N.EO_BEN
        other = torch.tensor(ds.truth(int(ds.rows[i + 1])))
        if not torch.equal(other, truth):
            c_other = c_other or not torch.equal(ans == torch.tensor(N.CLASS_IDS), other)
    record("ZD6 mil: the 19 answers in the labels", ok, "6 val examples: the last 19 labelled positions decode to the truth; "
                                                         "196 BO_BEN cells then EO_BEN; 19 labels a row")
    record("ZD6 control: another patch's answers", c_other, "the next patch's truth does not decode from these labels")
    # the loss against a direct computation, on random logits over a small fake vocabulary holding the real ids' slots
    torch.manual_seed(0)
    labels = torch.stack([e["labels"] for e in exs])
    B, Lq = labels.shape
    logits = torch.randn(B, Lq, N.TOTAL_VOCAB_SIZE) * 3
    loss = BDZ.mil_loss(logits, labels, N)
    tot, cnt = 0.0, 0
    for b in range(B):
        q = int((labels[b] != -100).nonzero().max())
        cl = logits[b, q - 196:q]                                     # the cells' readouts
        s = cl[:, N.CLASS_IDS] - cl[:, [N.EO_BEN]]
        z = (torch.logsumexp(5.0 * s, 0) - math.log(196)) / 5.0
        y = (labels[b, q - 18:q + 1] == torch.tensor(N.CLASS_IDS)).float()
        tot += float(torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum"))
        cnt += 19
    direct = tot / cnt
    # HF: two micro-batches, each its sum / the accumulated count, summed
    l1 = BDZ.mil_loss(logits[:3], labels[:3], N, num_items_in_batch=torch.tensor(19 * B))
    l2 = BDZ.mil_loss(logits[3:], labels[3:], N, num_items_in_batch=torch.tensor(19 * B))
    ok2 = abs(float(loss) - direct) < 1e-5 and abs(float(l1 + l2) - direct) < 1e-5
    record("ZD6 mil loss", ok2, f"loss {float(loss):.6f}, direct {direct:.6f}, two micro-batches over HF's count {float(l1 + l2):.6f}")
    l_r1 = BDZ.mil_loss(logits, labels, N, r=1.0)
    record("ZD6 control: r = 1 pooling", abs(float(l_r1) - direct) > 1e-3, f"r = 1 reads {float(l_r1):.6f}")


# ----------------------------------------------------------------------------------------------------------- ZD7
def zd7():
    from eo.eval import ben_design as ED
    # (a) the first-occurrence estimator on a toy chain: 3 classes, 4 steps, transition by the last class
    rng = np.random.default_rng(0)
    p0 = torch.tensor(rng.dirichlet(np.ones(3)), dtype=torch.float64)
    T = torch.tensor(rng.dirichlet(np.ones(3) * 0.5, size=3), dtype=torch.float64)
    steps = 4
    exact = np.zeros(3)
    import itertools
    for path in itertools.product(range(3), repeat=steps):
        pr = float(p0[path[0]]) * float(np.prod([float(T[path[t - 1], path[t]]) for t in range(1, steps)]))
        for c in set(path):
            exact[c] += pr
    n = 20000
    g = torch.Generator().manual_seed(1)
    seen = torch.zeros(n, 3, dtype=torch.bool)
    rb = torch.zeros(n, 3, dtype=torch.float64)
    rb_nomask = torch.zeros(n, 3, dtype=torch.float64)
    x = None
    for t in range(steps):
        p = p0.expand(n, 3) if t == 0 else T[x]
        ED.first_occurrence_step(p, seen, rb)
        rb_nomask += p
        x = torch.multinomial(p, 1, generator=g).squeeze(1)
        seen[torch.arange(n), x] = True
    est, se = rb.mean(0).numpy(), rb.std(0).numpy() / math.sqrt(n)
    ok = bool((np.abs(est - exact) <= 3 * se + 1e-12).all())
    record("ZD7 first-occurrence estimator", ok, f"exact {exact.round(4).tolist()}, estimate {est.round(4).tolist()} "
                                                 f"(3 SE {(3 * se).round(4).tolist()}); sample frequency {seen.double().mean(0).numpy().round(4).tolist()}")
    nm = rb_nomask.mean(0).numpy()
    record("ZD7 control: without the not-yet-seen mask", bool((np.abs(nm - exact) > 3 * se).any()),
           f"the unmasked sum reads {nm.round(4).tolist()}: the expected count, not the chance of appearing")
    # (b) the one-pass scores equal the training example's own logits on the base
    model = _base("eo_ben/benv2d_q")
    for out, cname in (("queries", "eo_ben/benv2d_q"), ("mil", "eo_ben/benv2d_m")):
        cfg = _compose(cname, [f"finetune.init_from={PL_BASE}"])
        ds = BDZ.from_config(cfg, "val", condition="S1S2")
        ex = ds[0]
        n = _n_in(ds, 0)
        with torch.no_grad():
            lg = model(input_ids=ex["input_ids"][None], attention_mask=ex["attention_mask"][None],
                       position_ids=ex["position_ids"][None]).logits[0].float()
            p = ds.prompt(0, "S1S2")[None]
            if out == "queries":
                r = ED.score_queries(model, p)["marginal"][0]
                rd = lg[n + 1:n + 20]
                direct = torch.sigmoid(rd[torch.arange(19), N.CLASS_IDS] - rd[:, N.EO_BEN]).numpy()
                off = lg[n + 2:n + 21]
                offv = torch.sigmoid(off[torch.arange(19), N.CLASS_IDS] - off[:, N.EO_BEN]).numpy()
            else:
                r = ED.score_mil(model, p)["marginal"][0]
                cells = lg[n:n + 196][:, N.CLASS_IDS + [N.EO_BEN]]
                direct = torch.sigmoid(BDZ.mil_scores(cells[None], list(range(19)), 19))[0].numpy()
                offc = lg[n + 1:n + 197][:, N.CLASS_IDS + [N.EO_BEN]]
                offv = torch.sigmoid(BDZ.mil_scores(offc[None], list(range(19)), 19))[0].numpy()
        d = float(np.abs(r - direct).max())
        record(f"ZD7 {out}: one-pass score = the training example's logits", d < 1e-4, f"max |d| {d:.2e} (CPU fp32, the base)")
        if out == "queries":
            record(f"ZD7 control {out}: read one position off", float(np.abs(r - offv).max()) > 1e-3,
                   f"max |d| {float(np.abs(r - offv).max()):.3e}")
    # P-M's control on a stand-in model whose logits depend on the position (on the untrained base every cell holds the
    # same token, so a pooled read one position off moves by ~1e-4 only): score_mil must read exactly the last 196
    # positions; one position off must differ by O(1).
    fake = _PositionLM()
    p = torch.full((1, 400), N.BO_BEN, dtype=torch.long)
    r = ED.score_mil(fake, p)["marginal"][0]
    lg = fake(input_ids=p).logits[0]
    good = torch.sigmoid(BDZ.mil_scores(lg[None, -196:][..., N.CLASS_IDS + [N.EO_BEN]], list(range(19)), 19))[0].numpy()
    off = torch.sigmoid(BDZ.mil_scores(lg[None, -197:-1][..., N.CLASS_IDS + [N.EO_BEN]], list(range(19)), 19))[0].numpy()
    record("ZD7 mil indexing on a position-dependent stand-in", float(np.abs(r - good).max()) < 1e-6,
           f"max |d| {float(np.abs(r - good).max()):.1e}")
    record("ZD7 control mil: read one position off", float(np.abs(r - off).max()) > 1e-2,
           f"max |d| {float(np.abs(r - off).max()):.3e}")


class _PositionLM:
    """A stand-in for the model: logit(c) at sequence index j = 3 sin(0.37 j + c) for BEN's class ids, 0 elsewhere, and
    class 0's logit 10 at the LAST index only (the last cell), -10 before it: a read one position off loses it."""
    def __init__(self):
        from types import SimpleNamespace
        self.config = SimpleNamespace(vocab_size=N.TOTAL_VOCAB_SIZE)

    def __call__(self, input_ids, logits_to_keep=0, **kw):
        from types import SimpleNamespace
        B, Lq = input_ids.shape
        j = torch.arange(Lq, dtype=torch.float32)[:, None]
        lg = torch.zeros(B, Lq, N.TOTAL_VOCAB_SIZE)
        lg[:, :, N.CLASS_IDS] = 3 * torch.sin(0.37 * j + torch.arange(19, dtype=torch.float32)[None, :])
        lg[:, :, N.CLASS_IDS[0]] = -10.0
        lg[:, -1, N.CLASS_IDS[0]] = 10.0
        if logits_to_keep:
            lg = lg[:, -logits_to_keep:]
        return SimpleNamespace(logits=lg)


_MODEL = {}


def _base(cname):
    from eo.finetune.init import build_finetuned
    if "m" not in _MODEL:
        _MODEL["m"], _ = build_finetuned(cname, None, device="cpu", overrides=[f"finetune.init_from={PL_BASE}"])
    return _MODEL["m"]


# ----------------------------------------------------------------------------------------------------------- ZD8
def zd8():
    for out, cname in DESIGNS.items():
        ok, detail, _, moved, _ = _pretrain2(out, cname, "zd8")
        record(f"ZD8 pretrain.py, {out}", ok, detail)
        record(f"ZD8 control {out}: BEN's rows moved", moved > 1e-4, f"checkpoint-2's 21 BEN rows moved by {moved:.3e}")


def _pretrain2(out: str, cname: str, tag: str):
    """pretrain.py, 2 steps on CPU at fp32 from the pilot's base (ZD8, ZD11) -> (ok, detail, run dir, BEN rows' move, stdout)."""
    from safetensors.torch import load_file
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_benv2d/{time.strftime('%Y%m%d_%H%M%S')}_{tag}_{out}"
    od = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": od.name, "output_dir": rel, "wandb_run_name": od.name, "wandb": "false",
          "finetune.init_from": str(PL_BASE), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
          "lr_scheduler_kwargs.num_decay_steps": "0", "save_steps": "2", "eval_on_start": "false",
          "eval_steps": "1000", "total_batch_size": "4", "per_device_train_batch_size": "2", "logging_steps": "1",
          "dataloader_num_workers": "0", "precision": "fp32", "seed": "42", "hydra.run.dir": f"{od}/hydra"}
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", cname] \
        + [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=3600)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pretrain.log").write_text(r.stdout + r.stderr)
    st = od / "trainer_state.json"
    hist = json.loads(st.read_text())["log_history"] if st.exists() else []
    losses = [h["loss"] for h in hist if "loss" in h]
    fi = json.loads((od / "finetune_init.json").read_text()) if (od / "finetune_init.json").exists() else {}
    ck = od / "checkpoint-2" / "model.safetensors"
    frozen_ok, moved = False, 0.0
    if ck.exists():
        s, b = load_file(str(ck)), load_file(str(PL_BASE / "model.safetensors"))
        w = b["model.embed_tokens.weight"]
        lo, hi = N.TRAIN_ROWS
        pairs = [(k, k.replace(".weight", ".base.weight")) for k in b if "embed_tokens" not in k]
        frozen_ok = (torch.equal(s["model.embed_tokens.old"], w[:lo]) and torch.equal(s["model.embed_tokens.tail"], w[hi:])
                     and all(torch.equal(b[k], s[k2] if k2 in s else s[k]) for k, k2 in pairs))
        moved = float((s["model.embed_tokens.new"] - w[lo:hi]).abs().max())
    design_line = f"design {out}" in r.stdout
    # P-M trains on the pooled BCE (about ln 2 from reset rows), the others on next-token CE over 81,296 ids
    scale = all(x < 2.0 for x in losses) if out == "mil" else all(x > 2.0 for x in losses)
    ok = (r.returncode == 0 and len(losses) == 2 and all(math.isfinite(x) for x in losses)
          and fi.get("trainable_params") == 4_733_760 and frozen_ok and design_line and scale)
    detail = (f"exit {r.returncode}; losses {[round(x, 4) for x in losses]}; trainable {fi.get('trainable_params')}; "
              f"frozen rows and base tensors = the base's {frozen_ok}; the design's dataset {design_line}; loss scale {scale}; "
              f"{time.time() - t0:.0f} s; log {od / 'pretrain.log'}")
    return ok, detail, od, moved, r.stdout


# ---------------------------------------------------------------------------------------------------------- ZD11
T6_DESIGNS = {"queries": "eo_ben/benv2d_q_t6", "map": "eo_ben/benv2d_r_t6", "mil": "eo_ben/benv2d_m_t6"}


def zd11():
    """The confirmation overlays (T6's recipe: the date first on the lattice; added 2026-12-01 16:39): pretrain.py 2 steps
    on CPU, then eval_ben_design.py on 4 val patches from that checkpoint, as the RCP cell scores. Control: the same
    checkpoint scored with ben.date=none must read other probabilities (the date reaches the scoring prompt)."""
    for out, cname in T6_DESIGNS.items():
        ok, detail, od, _, stdout = _pretrain2(out, cname, "zd11")
        dated = "date first" in stdout
        record(f"ZD11 pretrain.py, {out} with the date", ok and dated, f"{detail}; the dataset's date first {dated}")
        ck = od / "checkpoint-2"
        if not ck.is_dir():
            record(f"ZD11 scoring {out} with the date", False, f"no {ck}")
            continue
        res = {}
        for date in ("first", "none"):
            tag = f"zd11_{out}_{date}_{time.strftime('%Y%m%d_%H%M%S')}"
            cmd = [sys.executable, "eo/scripts/eval_ben_design.py", "--config", cname, "--checkpoint", str(ck), "--tag", tag,
                   "--role", "val", "--conditions", "S2,S1S2", "--k", "2", "--batch", "4", "--limit", "4",
                   "--init-from", str(PL_BASE), "--out-root", str(OUT / "zd11"), "--device", "cpu"]
            cmd += ["--override", "ben.date=none"] if date == "none" else []
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
            r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=3600)
            d = OUT / "zd11" / tag / "checkpoint-2" / "val"
            js = {c: json.loads((d / f"{c}.json").read_text()) for c in ("S2", "S1S2") if (d / f"{c}.json").is_file()}
            mg = {c: np.load(d / f"{c}.npz")["marginal"] for c in js}
            res[date] = (r.returncode, js, mg, (r.stdout + r.stderr)[-3000:])
        rc, js, mg, log = res["first"]
        ok = (rc == 0 and len(js) == 2 and all(m["date"] == "first" and m["n"] == 4 and math.isfinite(m["marginal_macro_f1_at_0.5"])
                                                for m in js.values()) and all(np.isfinite(v).all() for v in mg.values()))
        if out == "map":
            ok = ok and all(m.get("cache_check") for m in js.values())
        record(f"ZD11 scoring {out} with the date", ok,
               f"exit {rc}; rows {sorted(js)}; date {[m['date'] for m in js.values()]}; "
               f"P in [{min(float(v.min()) for v in mg.values()) if mg else float('nan'):.4f}, "
               f"{max(float(v.max()) for v in mg.values()) if mg else float('nan'):.4f}]" + ("" if ok else f"\n{log}"))
        rc0, js0, mg0, log0 = res["none"]
        diffs = {c: float(np.abs(mg0[c] - mg[c]).max()) for c in mg0 if c in mg}
        differ = (rc0 == 0 and len(diffs) == 2 and all(js0[c]["date"] == "none" for c in js0) and all(v > 1e-6 for v in diffs.values()))
        record(f"ZD11 control {out}: scored without the date", differ,
               f"exit {rc0}; max |P(date) - P(no date)| per row {diffs}" + ("" if rc0 == 0 else f"\n{log0}"))


# ----------------------------------------------------------------------------------------------------------- ZD9
def zd9():
    from eo.eval import ben as E
    from eo.eval import ben_design as ED
    model = _base("eo_ben/benv2d_q")
    res = {}
    for out, cname in DESIGNS.items():
        cfg = _compose(cname, [f"finetune.init_from={PL_BASE}"])
        ds = BDZ.from_config(cfg, "val", condition="S1S2")
        prompts = torch.stack([ds.prompt(i, "S1S2") for i in range(4)])
        t0 = time.time()
        if out == "queries":
            r = ED.score_queries(model, prompts)
            ok = np.isfinite(r["marginal"]).all() and r["marginal"].shape == (4, 19)
            info = f"P in [{r['marginal'].min():.3f}, {r['marginal'].max():.3f}], slot {r['slot_mass'].round(4).tolist()}"
        elif out == "mil":
            r = ED.score_mil(model, prompts)
            ok = np.isfinite(r["marginal"]).all() and r["cell_class"].shape == (4, 196)
            info = f"P in [{r['marginal'].min():.3f}, {r['marginal'].max():.3f}], slot {r['slot_mass'].round(4).tolist()}"
        else:
            cc = E.cache_check(model, prompts)
            r = ED.decode_map(model, prompts, k_samples=2, greedy=True, seed=0)
            # the first-occurrence marginal is unbiased but a path's sum can exceed 1 (as the set design's can): >= 0 only
            ok = (cc["max_abs_logit_diff"] <= E.CACHE_TOL["none"] and np.isfinite(r["marginal"]).all()
                  and r["greedy_cells"].shape == (4, 196) and (r["marginal"] >= 0).all()
                  and ((r["sample_freq"] >= 0) & (r["sample_freq"] <= 1)).all()
                  and ((r["sample_freq"] > 0) <= (r["marginal"] > 0)).all())
            info = (f"cache check max |d| {cc['max_abs_logit_diff']:.1e}; marginal in [{r['marginal'].min():.3f}, "
                    f"{r['marginal'].max():.3f}], greedy map {r['greedy_cells'].shape}, slot {r['slot_mass'].round(4).tolist()}")
        res[out] = prompts
        record(f"ZD9 scoring {out} on the base", bool(ok), f"{info}; {time.time() - t0:.0f} s on CPU")
    refused = []
    for fn, wrong in ((ED.score_queries, res["mil"]), (ED.score_mil, res["queries"]), (ED.decode_map, res["queries"])):
        try:
            fn(model, wrong[:1]) if fn is not ED.decode_map else fn(model, wrong[:1], k_samples=0, greedy=True)
            refused.append(False)
        except ValueError:
            refused.append(True)
    record("ZD9 control: another design's prompts", all(refused), f"refused {refused} (queries<-mil, mil<-queries, map<-queries)")


# ----------------------------------------------------------------------------------------------------------- ZD10
def zd10():
    want = {"eo_ben/benv2d_q": ("eo_ben/benv2_lora", {"ben.output"}),
            "eo_ben/benv2d_r": ("eo_ben/benv2_lora", {"ben.output", "ben.refmap", "max_length"}),
            "eo_ben/benv2d_m": ("eo_ben/benv2_lora", {"ben.output", "max_length"}),
            "eo_ben/benv2d_q_t6": ("eo_ben/benv2_t6_t3", {"ben.output"}),
            "eo_ben/benv2d_r_t6": ("eo_ben/benv2_t6_t3", {"ben.output", "ben.refmap", "max_length"}),
            "eo_ben/benv2d_m_t6": ("eo_ben/benv2_t6_t3", {"ben.output", "max_length"})}
    for name, (parent, keys) in want.items():
        a, b = _flat_cfg(name), _flat_cfg(parent)
        diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        record(f"ZD10 {name} vs {parent}", diff == keys, f"differs in {sorted(diff)}")
    a, b = _flat_cfg("eo_ben/benv2d_q"), _flat_cfg("eo_ben/benv2_lora_e12")
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    record("ZD10 control: benv2d_q against another parent (benv2_lora_e12)", diff != {"ben.output"}, f"differs in {sorted(diff)}")


# ---------------------------------------------------------------------------------------------------- ZD12, ZD13
D8_DESIGN = "eo_ben/benv2d_m_d8"
D8_SET = "eo_ben/benv2_opt_d8"
D8_ROOT = "/data/enric/data/geobench2_tta/benv2/tok"
#: the last commit of eo/data/ben_design.py before the views: the code that trained and scored P-Q, P-R, P-M and (C)
PRE_VIEWS_REV = "48ac360"
GIT_REPO = Path(os.environ.get("MOR_GIT_REPO", "/home/enric/code/Mixture-of-Recursions-for-Vision"))
NO_VIEWS = ("eo_ben/benv2d_q", "eo_ben/benv2d_r", "eo_ben/benv2d_m", "eo_ben/benv2d_q_t6", "eo_ben/benv2d_r_t6",
            "eo_ben/benv2d_m_t6")


def _pre_views_module(name: str = "ben_design"):
    """eo/data/<name>.py at PRE_VIEWS_REV, imported under a name of its own: the reference the views leave unchanged."""
    import importlib.util
    src = subprocess.run(["git", "-C", str(GIT_REPO), "show", f"{PRE_VIEWS_REV}:eo/data/{name}.py"],
                         capture_output=True, text=True, check=True).stdout
    p = OUT / "zd12" / f"{name}_{PRE_VIEWS_REV}.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"{name}_{PRE_VIEWS_REV}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pre_views_design(old, old_bd, cfg, role):
    """The design dataset as the code at PRE_VIEWS_REV built it: its ben_design.py on its own ben_dataset.py (the A4
    optimisation's options came after it, fork b644ebf), from a run's config."""
    out = BDZ.output_of(cfg)
    base = old_bd.from_config(cfg, role, condition="random", max_length=old_bd.MAX_LENGTH_BOUND + 4)
    cells = old.load_cells((cfg.get("ben") or {}).get("refmap", None) or old.REFMAP_ROOT, n_rows=base.n_rows) \
        if out == "map" else None
    return old.BenDesignDataset(base, out, max_length=cfg.max_length, cells=cells)


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def zd12():
    """Design (D), M with O4b's dihedral views (added 2026-12-02): the overlay, the inputs example by example against O4b's,
    every earlier design unchanged against the code that ran it, and a design's refusal of the set design's own options."""
    from lm_dataset.load_dataset import _build_ben
    old = _pre_views_module()
    # (a) the overlay
    a, m6, o4 = _flat_cfg(D8_DESIGN), _flat_cfg("eo_ben/benv2d_m_t6"), _flat_cfg(D8_SET)
    d1, d2, d3 = _diff(a, m6), _diff(a, o4), _diff(m6, o4)
    record("ZD12 overlay benv2d_m_d8", d1 == {"ben.dihedral"} and d2 == {"ben.output", "max_length"},
           f"against benv2d_m_t6 it differs in {sorted(d1)}; against benv2_opt_d8 in {sorted(d2)}")
    record("ZD12 control: benv2d_m_t6 (no views) against benv2_opt_d8", d3 != {"ben.output", "max_length"},
           f"differs in {sorted(d3)}")
    # (b) the inputs, example by example, against O4b's set examples; (c) the pre-views code on the same base, the control
    cfg = _compose(D8_DESIGN)
    ds = _build_ben(cfg, "train")
    cfg_o = _compose(D8_SET)
    st = D.from_config(cfg_o, "train", max_length=cfg_o.max_length)
    m6d = _build_ben(_compose("eo_ben/benv2d_m_t6"), "train")
    ref = old.BenDesignDataset(ds.base, "mil", max_length=ds.max_length)
    ok = type(ds).__name__ == "BenDesignDataset" and ds.base.dihedral == D8_ROOT and m6d.base.dihedral is None
    lab_ok, n, nv, nchg, n_old, n_v0 = True, 0, 0, 0, 0, 0
    rng = np.random.default_rng(0)
    for ep in (0, 1, 5):
        for x in (ds, st, m6d):
            x.set_epoch(ep)
        for i in rng.choice(len(ds), 64, replace=False):
            i = int(i)
            e, s, c, r = ds[i], st[i], m6d[i], ref[i]
            k = _n_in(ds, i)
            v = ds.base.view_for(i)
            ok = (ok and v == st.view_for(i) and ds.base.inputs_for(i) == st.inputs_for(i)
                  and torch.equal(e["input_ids"][:k], s["input_ids"][:k])
                  and torch.equal(e["position_ids"][:k + 1], s["position_ids"][:k + 1])
                  and torch.equal(e["modality_ids"][:k], s["modality_ids"][:k]))
            lab_ok = lab_ok and torch.equal(e["labels"], c["labels"]) and torch.equal(e["labels"], r["labels"])
            n += 1
            nv += int(v != 0)
            nchg += int(v != 0 and not torch.equal(e["input_ids"][:k], c["input_ids"][:k]))
            n_old += int(torch.equal(r["input_ids"][:k], s["input_ids"][:k]))
            n_v0 += int(v == 0)
    record("ZD12 M with the views: O4b's inputs", ok and lab_ok and nv > 0 and nchg >= 0.9 * nv,
           f"{n} train examples over epochs 0, 1, 5: view, condition, order, input ids, positions (the block's start "
           f"included) and modality ids equal benv2_opt_d8's at every one {ok}; {nv} drew a view other than 0, which changed "
           f"the input tokens of {nchg}; labels equal benv2d_m_t6's {lab_ok}")
    record("ZD12 control: the pre-views code on the same base", n_old < n,
           f"ben_design.py at {PRE_VIEWS_REV} matches O4b's inputs at {n_old} of {n} examples "
           f"(view 0 drawn at {n_v0}, a view that leaves the tokens unchanged at {nv - nchg})")
    # (d) without the views, every design's examples and prompts as the code that trained and scored them: this code
    # (its ben_dataset.py with the optimisation's options) against ben_design.py on ben_dataset.py, both at PRE_VIEWS_REV
    old_bd = _pre_views_module("ben_dataset")
    same, checked = True, 0
    for cname in NO_VIEWS:
        cfg_n = _compose(cname)
        for role in ("train", "val"):
            new = BDZ.from_config(cfg_n, role, max_length=cfg_n.max_length)
            ref_n = _pre_views_design(old, old_bd, cfg_n, role)
            for ep in (0, 3):
                new.set_epoch(ep)
                ref_n.set_epoch(ep)
                for i in (0, 1, 17, 999, len(new) - 1):
                    same = same and _same(new[i], ref_n[i])
                    checked += 1
            if role == "val":
                for i in (0, 5):
                    for cond in ("S2", "S1S2"):
                        pa, pb = new.prompt_positions(i, cond), ref_n.prompt_positions(i, cond)
                        same = (same and torch.equal(new.prompt(i, cond), ref_n.prompt(i, cond))
                                and ((pa is None and pb is None) or torch.equal(pa, pb)))
    vd, vm = BDZ.from_config(cfg, "val", max_length=cfg.max_length), BDZ.from_config(_compose("eo_ben/benv2d_m_t6"), "val")
    val_same = vd.base.dihedral is None and all(torch.equal(vd.prompt(i, c), vm.prompt(i, c)) for i in range(8)
                                                for c in ("S2", "S1S2"))
    record("ZD12 without views, every design as before; val in view 0", same and val_same,
           f"6 overlays x train and val: {checked} examples and the val prompts bit-identical to ben_design.py on "
           f"ben_dataset.py, both at {PRE_VIEWS_REV} {same}; benv2d_m_d8's val prompts equal benv2d_m_t6's (no views on "
           f"val) {val_same}")
    # (e) the set design's own options: a design refuses them, the set accepts them
    ovs = (["++ben.oversample={method:rfs,tau:0.01}"], ["++ben.order=random"])
    refused, accepted = [], []
    for ov in ovs:
        try:
            _build_ben(_compose(D8_DESIGN, ov), "train")
            refused.append(False)
        except ValueError:
            refused.append(True)
        try:
            c_o = _compose(D8_SET, ov)
            D.from_config(c_o, "train", max_length=c_o.max_length)
            accepted.append(True)
        except Exception as ex:                                   # noqa: BLE001 (reported)
            accepted.append(f"{type(ex).__name__}: {ex}")
    record("ZD12 a design refuses ben.oversample and ben.order", all(r is True for r in refused), f"refused {refused}")
    record("ZD12 control: the set design accepts both", all(x is True for x in accepted), f"accepted {accepted}")


def zd13():
    """benv2d_m_d8 through pretrain.py, 2 steps on CPU (ZD8's helper), then the scorer on 4 val patches from that checkpoint
    as the RCP cell scores: val reads exactly what benv2d_m_t6's config reads (view 0). Control: the same checkpoint scored
    with ben.date=none reads other probabilities, so the comparison can fail."""
    ok, detail, od, moved, stdout = _pretrain2("mil", D8_DESIGN, "zd13")
    views, dated = f"views {D8_ROOT}" in stdout, "date first" in stdout
    record("ZD13 pretrain.py, M with the views", ok and views and dated,
           f"{detail}; the dataset reads the views {views}; the date first {dated}")
    record("ZD13 control: BEN's rows moved", moved > 1e-4, f"checkpoint-2's 21 BEN rows moved by {moved:.3e}")
    ck = od / "checkpoint-2"
    if not ck.is_dir():
        record("ZD13 scoring M with the views", False, f"no {ck}")
        return
    res = {}
    for name, cname, extra in (("d8", D8_DESIGN, []), ("t6", "eo_ben/benv2d_m_t6", []),
                               ("nodate", D8_DESIGN, ["--override", "ben.date=none"])):
        tag = f"zd13_{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        cmd = [sys.executable, "eo/scripts/eval_ben_design.py", "--config", cname, "--checkpoint", str(ck), "--tag", tag,
               "--role", "val", "--conditions", "S2,S1S2", "--batch", "4", "--limit", "4", "--init-from", str(PL_BASE),
               "--out-root", str(OUT / "zd13"), "--device", "cpu"] + extra
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
        r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=3600)
        d = OUT / "zd13" / tag / "checkpoint-2" / "val"
        js = {c: json.loads((d / f"{c}.json").read_text()) for c in ("S2", "S1S2") if (d / f"{c}.json").is_file()}
        mg = {c: np.load(d / f"{c}.npz")["marginal"] for c in js}
        res[name] = (r.returncode, js, mg, (r.stdout + r.stderr)[-3000:])
    (rc, js, mg, log), (rc6, js6, mg6, log6) = res["d8"], res["t6"]
    ok = (rc == 0 and rc6 == 0 and len(js) == 2 and len(js6) == 2
          and all(m["date"] == "first" and m["n"] == 4 and math.isfinite(m["marginal_macro_f1_at_0.5"]) for m in js.values())
          and all(np.isfinite(v).all() for v in mg.values()))
    diffs = {c: float(np.abs(mg[c] - mg6[c]).max()) for c in mg if c in mg6}
    record("ZD13 scoring M with the views: val as benv2d_m_t6's", ok and len(diffs) == 2 and all(x == 0.0 for x in diffs.values()),
           f"exit {rc} / {rc6}; max |P(d8) - P(t6)| per row {diffs}" + ("" if ok else f"\n{log}\n{log6}"))
    rc0, js0, mg0, log0 = res["nodate"]
    d0 = {c: float(np.abs(mg0[c] - mg[c]).max()) for c in mg0 if c in mg}
    record("ZD13 control: scored without the date", rc0 == 0 and len(d0) == 2 and all(x > 1e-6 for x in d0.values()),
           f"exit {rc0}; max |P(d8) - P(no date)| per row {d0}" + ("" if rc0 == 0 else f"\n{log0}"))


CHECKS = {"ZD1": zd1, "ZD2": zd2, "ZD3": zd3, "ZD4": zd4, "ZD5": zd5, "ZD6": zd6, "ZD7": zd7, "ZD8": zd8, "ZD9": zd9,
          "ZD10": zd10, "ZD11": zd11, "ZD12": zd12, "ZD13": zd13}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-train", action="store_true", help="skip ZD8, ZD11 and ZD13 (pretrain.py on CPU)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(CHECKS)
    if a.skip_train:
        names = [n for n in names if n not in ("ZD8", "ZD11", "ZD13")]
    t0 = time.time()
    for n in names:
        try:
            CHECKS[n]()
        except Exception as e:                         # a crash is a failure, recorded with its trace
            record(f"{n} crashed", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    n_fail = sum(1 for r in RESULTS if r[1] == "FAIL")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"checks": [{"name": r[0], "result": r[1], "detail": r[2]} for r in RESULTS], "passed": len(RESULTS) - n_fail,
           "failed": n_fail, "seconds": round(time.time() - t0), "repo": str(REPO), "head": head,
           "written": time.strftime("%F %T")}
    tag = "gate" if not a.only else "gate_" + a.only.replace(",", "_")
    (a.out / f"{tag}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed ({time.time() - t0:.0f} s) -> {a.out / (tag + '.json')}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
