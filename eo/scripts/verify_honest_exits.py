#!/usr/bin/env python
"""Gate for the honest-exits arm (Paper C MoR analyses plan 6.1.4, 2026-12-20): eo_mor_mx/hx_mx, router-dense's
dense_mx plus `mor.token.honest` (eo/routing/honest_exits.py, the override in model/mor_model/token_choice_router.py,
the trainer's _honest_*). `.venv`, CPU, fp32. Every check ships with a deliberately broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_honest_exits.py --out <dir>/gate.json [--only HX1,HX3]
    (HX1's smoke part and HX6's smoke part need the CPU smokes: hx_smoke_{hx,hx0,dense} under SMOKES, made by
     /data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hx/make_smoke.sh)

  HX1 Off, bit for bit. (a) hx_mx at honest rate 0 and dense_mx build equal state dicts; (b) this tree's layer with no
      honest draw (what rate 0 hands it) against router-dense's own router file (e2842e6, the code D42 and D43 ran) under
      dense_mx with the same exploration handed: equal logits, train loss, z term, priced soft depth and exits;
      (c) the trainer at rate 0 hands the layer no draw and leaves the exploration mask as drawn; (d) the smokes
      hx_mx@rate 0 and dense_mx (this tree, same threads) give equal checkpoint-2 tensors and equal depth-shares lines
      (but for the honest key, whose counts are all 0).
                                     | (b) a draw at rate 0.10 handed: other logits; (d) hx_mx's smoke at rate 0.10
  HX2 The draw is taken. Every drawn position runs at its drawn depth, every other one at the router's (realised
      depths, the layer's token_expert_indices); over 10 micro-batches (5 draws on each of two streams' real classes) at
      rate 0.10 the drawn share of the body is 0.10 +- 0.02 and each depth's share of the drawn 1/3 +- 0.02; no non-body
      position is drawn.
                                     | the draw ignored (not handed): the drawn positions keep the router's depths
  HX3 Honest positions train other depths. A body position the router sends to depth 1, drawn to depth 3: its own CE
      gives a nonzero gradient at its own slot of pass 2's and pass 3's block output.
                                     | the same position with no draw (rate 0): it has no slot in passes 2-3
  HX4 The router's loss leaves the drawn positions out. (a) The trainer's exploration mask (_honest_before then
      _dense_before) holds no drawn position and equals the raw draw minus them; the layer's exits (eo_dense_out) hold
      none; (b) the priced soft depth (the layer's eo_soft_depth) equals the hand sum over router-routed body positions.
                                     | (a) the raw exploration draw (no exclusion) overlaps the drawn positions, and the
                                     | layer refuses it; (b) the hand sum over every body position
  HX5 The anneal. The trainer draws at update 2970 and not at 2971 (nor 3300); the update's honest line says so.
                                     | until 3300: still drawing at 2971
  RD5 router-dense's RD5 on hx_mx's smoke (2 updates): its lines, the router moved, train = eval on checkpoint-2.
  HX6 The price's input. _ct_update's hard mean equals the hand mean over router-routed body positions (counts minus
      the drawn ones); on the hx smoke, every line's ct.hard_mean equals that hand mean from its counts and honest.counts.
                                     | the hand mean over every body position (counts as they are)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

import verify_router_dense as RD          # noqa: E402  (its helpers: build, batches, train_forward, record, guarded)

ARM, DENSE = "eo_mor_mx/hx_mx", "eo_mor_mx/dense_mx"
RD_ROUTER_REV = "e2842e6"                 # router-dense's code, the one D42 and D43 ran
SMOKES = Path("/data/enric/runs/pretrain/mor_router_inputs/mor-warmup")
record, guarded, RESULTS = RD.record, RD.guarded, RD.RESULTS


# ====================================================================================================== helpers
def classes_of(m, mb):
    """The mixture's position classes and body classes as the trainer hands them to the layer."""
    from eo.routing import mx_classes as MX
    from eo.train import compute_target as CT
    key = MX.MixKey(int(m.config.vocab_size))
    _, cls = key.stream_class(mb["input_ids"], mb["modality_ids"], mb["attention_mask"])
    names = [f"{s}/{c}" for s in MX.STREAMS for c in MX.CLASSES]
    return cls, torch.tensor(CT.body_classes(names), dtype=torch.bool), len(names)


def arm_layer(m, mb):
    lay = RD.mor_layer(m)
    cls, body, nc = classes_of(m, mb)
    lay.eo_n_classes, lay.eo_body_classes = nc, body
    return lay, cls, body, nc


def run(m, mb, cls, honest=None, explore=None, grad=False, hooks=None):
    """A training-mode forward with the position classes set (so the priced soft depth is computed), the draw and
    the exploration handed when given. Returns (output, realised depths, the layer's soft depth, exits ctx)."""
    lay = RD.mor_layer(m)
    m.train()
    lay.eo_position_class, lay.eo_honest, lay.eo_dense_explore = cls, honest, explore
    lay.eo_depth_counts = lay.eo_soft_by_class = lay.eo_soft_depth = lay.eo_router_entropy = None
    cap = {}
    h = lay.register_forward_hook(lambda mod, a, o: cap.__setitem__("top", o.token_expert_indices))
    try:
        with torch.set_grad_enabled(grad):
            torch.manual_seed(1234)
            out = m(**RD.inputs(mb), labels=mb["labels"])
    finally:
        h.remove()
        lay.eo_position_class = lay.eo_honest = lay.eo_dense_explore = None
        m.eval()
    ctx, lay.eo_dense_out = lay.eo_dense_out, None
    sd, lay.eo_soft_depth = lay.eo_soft_depth, None
    lay.eo_depth_counts = lay.eo_soft_by_class = lay.eo_router_entropy = None
    lay.eo_row_trigger = None
    return out, cap["top"], sd, ctx


def fake_trainer(cfg, m, nc, body, step=0):
    """A stand-in for MoRTrainer carrying what _dense_setup, _honest_setup, _honest_before, _dense_before, _honest_after,
    _honest_flush and _ct_update read; their code is MoRTrainer's, bound to it."""
    from util.trainer_pt import MoRTrainer
    from eo.train import compute_target as CT
    lay = RD.mor_layer(m)
    t = types.SimpleNamespace()
    t.cfg = cfg
    t.args = types.SimpleNamespace(world_size=1, process_index=0)
    t.state = types.SimpleNamespace(global_step=step)
    t._eo_depth = {"layer": lay, "classes": [str(i) for i in range(nc)], "acc": None}
    blk = CT.read_block(cfg)
    t._ct = {"block": blk, "state": CT.initial_state(blk), "sum": None, "cnt": None, "term": None, "conf_term": None,
             "ent_sum": None, "ent_cnt": None, "last": None, "log": [0.0, 0.0, 0, 0.0], "body": body.tolist()}
    t._mx = None
    for name in ("_dense_setup", "_honest_setup", "_honest_before", "_dense_before", "_honest_after", "_honest_flush",
                 "_ct_update"):
        setattr(t, name, types.MethodType(getattr(MoRTrainer, name), t))
    t._dense_setup()
    t._honest_setup()
    return t


def cfg_of(arm, overrides=()):
    import verify_mor_mx as V
    return V._compose(arm, list(overrides))


def build_cfg(arm, overrides=(), seed=3):
    import verify_mor_mx as V
    return V._model(cfg_of(arm, overrides), seed=seed)


def rd_router_cls():
    if "rd" not in RD._CACHE:
        blob = subprocess.check_output(["git", "rev-parse", f"{RD_ROUTER_REV}:model/mor_model/token_choice_router.py"],
                                       cwd=str(REPO), text=True).strip()
        mod, src = RD.head_module(blob, "rd_token_choice_router")
        if src == (REPO / "model/mor_model/token_choice_router.py").read_text():
            raise SystemExit("router-dense's router file equals this tree's: HX1 (b) would compare the file with itself")
        RD._CACHE["rd"] = mod.MoRLlamaDecoderLayer
    return RD._CACHE["rd"]


def build_rd(arm, seed=3):
    """The arm built with router-dense's own router file (e2842e6)."""
    import verify_mor_mx as V
    import model.mor_model.token_choice_router as T
    keep = T.MoRLlamaDecoderLayer
    T.MoRLlamaDecoderLayer = rd_router_cls()
    try:
        return V._model(V._compose(arm), seed=seed)
    finally:
        T.MoRLlamaDecoderLayer = keep


def lines(smoke):
    ls = [json.loads(l) for l in (SMOKES / smoke / "depth_shares.jsonl").read_text().splitlines()]
    return ls[0]["header"], [l for l in ls[1:] if "step" in l]


# ====================================================================================================== HX1
@guarded
def hx1():
    from eo.routing import honest_exits as HE
    # (a) the configs and their models
    c0 = cfg_of(ARM, ["mor.token.honest.rate=0"])
    blk = HE.read_block(c0)
    m0, _ = build_cfg(ARM, ["mor.token.honest.rate=0"])
    md, _ = build_cfg(DENSE)
    sd_eq = RD.same_sd(m0, md)
    record("HX1a_rate0_state_dict_equals_dense", sd_eq and blk["rate"] == 0.0, {"equal": sd_eq, "block": blk})
    # (b) this tree's layer, no draw, against router-dense's file, the same exploration
    mr, _ = build_rd(DENSE)
    same = RD.same_sd(m0, mr)
    ok, det, ctl = same, {"state_dict_equal": same}, 0.0
    for s, mb in RD.batches():
        cls, body, nc = classes_of(m0, mb)
        for m in (m0, mr):
            lay = RD.mor_layer(m)
            lay.eo_n_classes, lay.eo_body_classes = nc, body
        ex = RD.explore_for(mb, rate=0.2, seed=5)
        o0, t0, s0, x0 = run(m0, mb, cls, explore=ex)
        o1, t1, s1, x1 = run(mr, mb, cls, explore=ex)
        e = (torch.equal(o0.logits, o1.logits) and torch.equal(o0.loss, o1.loss)
             and torch.equal(o0.router_z_loss, o1.router_z_loss) and torch.equal(t0, t1)
             and torch.equal(s0[0], s1[0]) and torch.equal(s0[1], s1[1]) and torch.equal(x0["exits"], x1["exits"]))
        det[s] = {"equal": e, "explored": int(ex.sum())}
        ok &= e
        hm, hd = HE.draw(cls, body, 0.10, HE.draw_seed(1, "gate", 0), 3)
        o2, _, _, _ = run(m0, mb, cls, honest=(hm, hd), explore=ex & ~hm)
        ctl = max(ctl, float((o2.logits - o1.logits).abs().max()))
    record("HX1b_no_draw_equals_router_dense_file", ok, det)
    record("HX1b_no_draw_equals_router_dense_file", ctl == 0.0, {"rate_0.10_max_abs_logit_diff": ctl}, control=True)
    # (c) the trainer at rate 0
    _, mb = RD.batches()[1]
    cls, body, nc = classes_of(m0, mb)
    t = fake_trainer(c0, m0, nc, body, step=100)
    lay = RD.mor_layer(m0)
    lay.eo_n_classes, lay.eo_position_class = nc, cls
    t._honest_before()
    t._dense_before(mb["labels"])
    from eo.routing import dense_exits as DE
    raw = DE.explore_mask(mb["labels"], 0.2, DE.draw_seed(0, "train", 100, 0, 0))
    handed, as_drawn = lay.eo_honest is not None, bool(torch.equal(lay.eo_dense_explore, raw))
    lay.eo_position_class = lay.eo_dense_explore = None
    record("HX1c_trainer_rate0_no_draw", not handed and as_drawn, {"honest_handed": handed, "explore_as_drawn": as_drawn,
                                                                   "explored": int(raw.sum())})
    # (d) the smokes
    try:
        a = RD.ckpt_sd(SMOKES / "hx_smoke_hx0" / "checkpoint-2")
        b = RD.ckpt_sd(SMOKES / "hx_smoke_dense" / "checkpoint-2")
        h = RD.ckpt_sd(SMOKES / "hx_smoke_hx" / "checkpoint-2")
    except FileNotFoundError as e:
        record("HX1d_smoke_rate0_equals_dense", False, {"missing": str(e)})
        return
    t_eq = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    _, la = lines("hx_smoke_hx0")
    _, lb = lines("hx_smoke_dense")
    zero = all(sum(map(sum, r["honest"]["counts"])) == 0 and r["honest"]["n"] == 0 and r["honest"]["active"] is False
               for r in la)
    strip = lambda r: {k: v for k, v in r.items() if k != "honest"}
    l_eq = len(la) == len(lb) == 2 and all(strip(x) == strip(y) for x, y in zip(la, lb))
    record("HX1d_smoke_rate0_equals_dense", t_eq and l_eq and zero,
           {"tensors_equal": t_eq, "lines_equal_but_honest": l_eq, "honest_all_zero": zero, "n_tensors": len(a)})
    c_eq = h.keys() == b.keys() and all(torch.equal(h[k], b[k]) for k in h)
    record("HX1d_smoke_rate0_equals_dense", c_eq, {"rate_0.10_smoke_tensors_equal_dense": c_eq}, control=True)


# ====================================================================================================== HX2
@guarded
def hx2():
    from eo.routing import honest_exits as HE
    m, _ = build_cfg(ARM)
    ok, det, miss_ctl = True, {}, 0
    drawn = np.zeros(3, dtype=np.int64)
    n_body = n_drawn = n_nonbody = 0
    for s, mb in RD.batches():
        lay, cls, body, nc = arm_layer(m, mb)
        _, top0, _, _ = run(m, mb, cls)
        hm, hd = HE.draw(cls, body, 0.3, HE.draw_seed(1, "gate2", s), 3)
        _, top, _, _ = run(m, mb, cls, honest=(hm, hd))
        took = bool(torch.equal(top[hm], hd[hm])) and bool(torch.equal(top[~hm], top0[~hm]))
        moved = int((top0[hm] != hd[hm]).sum())
        ok &= took and moved > 0
        det[s] = {"drawn": int(hm.sum()), "realised_equals_draw": took, "drawn_off_router_depth": moved}
        miss_ctl += int((top0[hm] != hd[hm]).sum())            # control: no draw handed, realised = router's
        isbody = body[cls.clamp(min=0)] & (cls >= 0)
        for k in range(5):                                      # 5 micro-batches' draws per stream at rate 0.10
            mk, dk = HE.draw(cls, body, 0.10, HE.draw_seed(1, "gate2-share", s, k), 3)
            n_body += int(isbody.sum())
            n_drawn += int(mk.sum())
            n_nonbody += int((mk & ~isbody).sum())
            drawn += np.bincount(dk[mk].numpy(), minlength=3)
    share = n_drawn / max(n_body, 1)
    dshare = (drawn / max(drawn.sum(), 1)).tolist()
    s_ok = abs(share - 0.10) <= 0.02 and all(abs(x - 1 / 3) <= 0.02 for x in dshare) and n_nonbody == 0
    record("HX2_draw_taken", ok and s_ok, {**det, "share_of_body": round(share, 4), "body_positions": n_body,
                                           "depth_shares_of_drawn": [round(x, 4) for x in dshare],
                                           "drawn": int(drawn.sum()), "non_body_drawn": n_nonbody})
    record("HX2_draw_taken", miss_ctl == 0, {"draw_ignored_positions_off_draw": miss_ctl}, control=True)


# ====================================================================================================== HX3
def pass_grads(m, mb, cls, b, t, honest):
    """The gradient of position (b, t)'s CE at its own slot of each pass's block output: {pass: norm or None}."""
    lay = RD.mor_layer(m)
    cur, sel, outs = {"k": None}, {}, {}
    keep = lay.select_tokens_and_batch_with_padding

    def select(*a, **k):
        r = keep(*a, **k)
        cur["k"] = k.get("index")
        if r[0] is not None:
            sel[cur["k"]] = (r[5], r[6])
        return r
    blocks = []
    for blk in lay.block_list:
        for sub in blk:
            if all(sub is not x for x in blocks):
                blocks.append(sub)
    last = {id(lay.block_list[i][-1]) for i in range(len(lay.block_list))}

    def hook(mod, a, o):
        if id(mod) in last and cur["k"] is not None:
            y = o[0]
            y.retain_grad()
            outs[cur["k"]] = y
    hs = [x.register_forward_hook(hook) for x in blocks]
    lay.select_tokens_and_batch_with_padding = select
    try:
        out, top, _, _ = run(m, mb, cls, honest=honest, grad=True)
    finally:
        for h in hs:
            h.remove()
        lay.select_tokens_and_batch_with_padding = keep
    m.zero_grad(set_to_none=True)
    ce = -torch.log_softmax(out.logits[b, t].float(), -1)[mb["labels"][b, t + 1]]
    ce.backward()
    res = {}
    for k in (1, 2):
        if k not in sel or k not in outs or outs[k].grad is None:
            res[k + 1] = None
            continue
        bi, si = sel[k]
        slot = None
        for i, row in enumerate(bi.tolist() if torch.is_tensor(bi) else bi):
            if row == b:
                hit = torch.nonzero(si[i] == t).flatten()
                if hit.numel():
                    slot = (i, int(hit[0]))
        res[k + 1] = None if slot is None else float(outs[k].grad[slot[0], slot[1]].norm())
    m.zero_grad(set_to_none=True)
    return res, int(top[b, t])


@guarded
def hx3():
    m, _ = build_cfg(ARM)
    s, mb = RD.batches()[1]
    lay, cls, body, nc = arm_layer(m, mb)
    _, top0, _, _ = run(m, mb, cls)
    isbody = body[cls.clamp(min=0)] & (cls >= 0)
    has_t = torch.zeros_like(isbody)
    has_t[:, :-1] = mb["labels"][:, 1:] != -100
    cand = torch.nonzero(isbody & has_t & (top0 == 0))
    if not cand.numel():
        record("HX3_honest_trains_other_depths", False, {"error": "no body position routed to depth 1"})
        return
    b, t = (int(x) for x in cand[len(cand) // 2])
    hm = torch.zeros_like(top0, dtype=torch.bool)
    hm[b, t] = True
    hd = torch.zeros_like(top0)
    hd[b, t] = 2
    g, depth = pass_grads(m, mb, cls, b, t, (hm, hd))
    ok = depth == 2 and all(g.get(k) is not None and g[k] > 0 for k in (2, 3))
    record("HX3_honest_trains_other_depths", ok, {"stream": s, "position": [b, t], "router_depth": 1,
                                                  "realised_depth": depth + 1, "grad_norm_at_own_slot": g})
    g0, depth0 = pass_grads(m, mb, cls, b, t, None)
    record("HX3_honest_trains_other_depths", all(g0.get(k) is not None and g0[k] > 0 for k in (2, 3)),
           {"no_draw_realised_depth": depth0 + 1, "grad_norm_at_own_slot": g0}, control=True)


# ====================================================================================================== HX4
@guarded
def hx4():
    from eo.routing import dense_exits as DE
    m, cfg = build_cfg(ARM)
    ok, det, ctl_overlap, ctl_refused, ctl_soft = True, {}, 0, True, True
    for s, mb in RD.batches():
        lay, cls, body, nc = arm_layer(m, mb)
        cfg30 = cfg_of(ARM, ["mor.token.honest.rate=0.3", "mor.token.dense.rate=0.5"])
        t = fake_trainer(cfg30, m, nc, body, step=1500)
        lay.eo_position_class = cls
        t._honest_before()
        t._dense_before(mb["labels"])
        hm, hd = lay.eo_honest
        ex = lay.eo_dense_explore
        lay.eo_position_class = lay.eo_honest = lay.eo_dense_explore = None
        raw = DE.explore_mask(mb["labels"], 0.5, DE.draw_seed(0, "train", 1500, 0, 0))
        a_ok = (not bool((ex & hm).any())) and torch.equal(ex, raw & ~hm) and bool((raw & hm).any())
        out, top, sd, ctx = run(m, mb, cls, honest=(hm, hd), explore=ex)
        in_ctx = int(hm[ctx["rows"], ctx["cols"]].sum())
        a_ok &= in_ctx == 0 and ctx["rows"].numel() == int(ex.sum())
        # (b) the priced soft depth by hand: the router's probabilities at the router-routed body positions
        with torch.no_grad():
            m.train()
            cap = {}
            h = lay.mor_router.register_forward_hook(lambda mod, a, o: cap.__setitem__("w", o))
            lay.eo_position_class = cls
            lay.eo_n_classes = nc
            try:
                torch.manual_seed(1234)
                m(**RD.inputs(mb), labels=mb["labels"])
            finally:
                h.remove()
                lay.eo_position_class = None
                lay.eo_soft_depth = lay.eo_depth_counts = lay.eo_soft_by_class = lay.eo_router_entropy = None
                lay.eo_row_trigger = None
                m.eval()
            p = torch.softmax(cap["w"].float(), -1)
            soft = (p * torch.arange(1, 4, dtype=p.dtype)).sum(-1) / p.sum(-1)
            isbody = body[cls.clamp(min=0)] & (cls >= 0)
            routed = isbody & ~hm
            hand_s, hand_n = float(soft[routed].sum()), int(routed.sum())
            all_s, all_n = float(soft[isbody].sum()), int(isbody.sum())
        b_ok = abs(float(sd[0]) - hand_s) <= 1e-3 and int(sd[1]) == hand_n
        ok &= a_ok and b_ok
        det[s] = {"drawn": int(hm.sum()), "explored": int(ex.sum()), "raw_overlap": int((raw & hm).sum()),
                  "explored_drawn_in_exits": in_ctx, "soft_sum": float(sd[0]), "hand_soft_sum": hand_s,
                  "soft_n": int(sd[1]), "hand_n": hand_n, "every_body_n": all_n}
        ctl_overlap += int((raw & hm).sum())
        try:
            run(m, mb, cls, honest=(hm, hd), explore=raw)
            ctl_refused = False
        except RuntimeError:
            pass
        ctl_soft &= abs(float(sd[0]) - all_s) <= 1e-3 and int(sd[1]) == all_n
    record("HX4_router_loss_excludes_drawn", ok, det)
    record("HX4_router_loss_excludes_drawn", ctl_overlap == 0 or not ctl_refused,
           {"raw_draw_overlap": ctl_overlap, "layer_refused_overlap": ctl_refused}, control=True)
    record("HX4_router_loss_excludes_drawn", ctl_soft, {"every_body_soft_equal": ctl_soft}, control=True)


# ====================================================================================================== HX5
@guarded
def hx5():
    m, cfg = build_cfg(ARM)
    _, mb = RD.batches()[1]
    lay, cls, body, nc = arm_layer(m, mb)

    def drew(cfg_, step):
        t = fake_trainer(cfg_, m, nc, body, step=step)
        lay.eo_position_class = cls
        t._honest_before()
        handed = lay.eo_honest is not None and bool(lay.eo_honest[0].any())
        t._honest_after()
        row = t._honest_flush()
        lay.eo_position_class = lay.eo_honest = None
        return handed, row
    d2970, r2970 = drew(cfg, 2969)          # global_step 2969 during update 2970
    d2971, r2971 = drew(cfg, 2970)
    d3300, r3300 = drew(cfg, 3299)
    ok = d2970 and r2970["active"] and r2970["n"] > 0 and not d2971 and not r2971["active"] and r2971["n"] == 0 \
        and not d3300 and r3300["n"] == 0
    record("HX5_anneal_no_draw", ok, {"update_2970": [d2970, r2970["n"]], "update_2971": [d2971, r2971["n"]],
                                      "update_3300": [d3300, r3300["n"]]})
    dc, rc = drew(cfg_of(ARM, ["mor.token.honest.until=3300"]), 2970)
    record("HX5_anneal_no_draw", not dc and rc["n"] == 0, {"until_3300_update_2971": [dc, rc["n"]]}, control=True)


# ====================================================================================================== HX6
@guarded
def hx6():
    from eo.train import compute_target as CT
    m, cfg = build_cfg(ARM)
    _, mb = RD.batches()[1]
    lay, cls, body, nc = arm_layer(m, mb)
    rng = np.random.default_rng(6)
    counts = torch.tensor(rng.integers(50, 400, size=(nc, 3)), dtype=torch.long)
    honest = torch.tensor(rng.integers(0, 50, size=(nc, 3)), dtype=torch.long)
    honest[:, 2] += 30                      # the drawn positions skewed deep, so the two means differ
    t = fake_trainer(cfg, m, nc, body, step=1500)
    t._eo_depth["acc"] = counts
    t._honest["acc"] = honest
    t._ct["sum"], t._ct["cnt"] = torch.tensor(200.0, dtype=torch.float64), torch.tensor(100.0, dtype=torch.float64)
    t._ct_update(False)
    got = t._ct["last"]["hard_mean"]
    bm = body.numpy()
    r = (counts - honest).numpy()[bm]
    hand = float((r * np.arange(1, 4)).sum() / r.sum())
    c = counts.numpy()[bm]
    every = float((c * np.arange(1, 4)).sum() / c.sum())
    unit_ok = abs(got - hand) <= 1e-12
    # the smoke's lines
    sm_ok, sm, sm_ctl = True, [], True
    try:
        hdr, rows = lines("hx_smoke_hx")
        b = CT.body_classes(hdr.get("classes") or [f"{s}/{c}" for s in hdr["streams"] for c in hdr["stream_classes"]])
        bm2 = np.asarray(b, dtype=bool)
        for row in rows:
            cc, hh = np.asarray(row["counts"]), np.asarray(row["honest"]["counts"])
            rr = (cc - hh)[bm2]
            hm_ = float((rr * np.arange(1, 4)).sum() / rr.sum())
            ev = float((cc[bm2] * np.arange(1, 4)).sum() / cc[bm2].sum())
            share = float(hh[bm2].sum() / cc[bm2].sum())
            sm.append({"step": row["step"], "ct_hard_mean": row["ct"]["hard_mean"], "hand_router_routed": hm_,
                       "hand_every_body": ev, "honest_share_of_body": round(share, 4), "honest_n": row["honest"]["n"]})
            sm_ok &= abs(row["ct"]["hard_mean"] - hm_) <= 1e-9 and row["honest"]["n"] > 0 and row["honest"]["active"]
            sm_ctl &= abs(row["ct"]["hard_mean"] - ev) <= 1e-9
        sm_ok &= len(rows) == 2
    except FileNotFoundError as e:
        sm_ok, sm = False, [{"missing": str(e)}]
    record("HX6_price_reads_router_routed", unit_ok and sm_ok,
           {"ct_hard_mean": got, "hand_router_routed": hand, "hand_every_body": every, "smoke": sm})
    record("HX6_price_reads_router_routed", abs(got - every) <= 1e-12 or (bool(sm) and sm_ctl and "missing" not in sm[0]),
           {"every_body_unit": every, "every_body_smoke_equal": sm_ctl}, control=True)


# ====================================================================================================== RD5 on hx_mx
def rd5_hx():
    """router-dense's RD5 (the smoke's lines, the router moved, train = eval on checkpoint-2) on hx_mx's smoke: the
    smoke hx_smoke_hx read through a link rd_smoke_hx_mx beside it."""
    link = SMOKES / "rd_smoke_hx_mx"
    if not link.exists():
        link.symlink_to(SMOKES / "hx_smoke_hx")
    keep = RD.SMOKES, RD.ARM
    RD.SMOKES, RD.ARM = SMOKES, ARM
    try:
        RD.rd5()
    finally:
        RD.SMOKES, RD.ARM = keep


CHECKS = {"HX1": hx1, "HX2": hx2, "HX3": hx3, "HX4": hx4, "HX5": hx5, "HX6": hx6, "RD5": rd5_hx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "3")))
    import verify_mor_mx as V
    V._env()
    for c in [c for c in a.only.split(",") if c] or list(CHECKS):
        CHECKS[c]()
    main_ok = all(r["ok"] for r in RESULTS if not r["control"])
    ctl_fail = all(not r["ok"] for r in RESULTS if r["control"])
    doc = {"arm": ARM, "checks": RESULTS, "pass": bool(main_ok and ctl_fail), "every_control_fails": bool(ctl_fail),
           "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO), text=True).strip())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(f"GATE {'PASS' if doc['pass'] else 'FAIL'}: {sum(r['ok'] for r in RESULTS if not r['control'])}/"
          f"{sum(1 for r in RESULTS if not r['control'])} checks, controls all fail: {ctl_fail}")


if __name__ == "__main__":
    main()
