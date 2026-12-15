#!/usr/bin/env python
"""Gate for router-ctxbias (MoR router inputs, 2026-12-15): eo_mor_mx/ctx_mx (eo/routing/ctx_bias.py, the router's
probability as a key bias at passes 2-3) and its control eo_mor_mx/ctxd_mx (the bias detached). `.venv`, CPU, fp32.
Every check ships with a deliberately broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_ctx_bias.py --out <dir>/gate.json
    (CB1's trainer twin, CB5 and CB6 need the smoke checkpoints: runs/router-ctxbias/smoke_all.sh)

  CB1 Feature off, bit for bit. (a) A-mx, R-mx (seeded draw), U2-mx (its table) and K-mx (KV sharing) built by this
      tree and by HEAD's router file (blob HEAD_ROUTER_BLOB, 8d09b4e's): equal state dicts, equal eval logits and train
      loss, balancing and z terms on a PASTIS and a single micro-batch (U2: eval only), bit for bit. (b) The trainer:
      A-mx's 2-update CPU smoke run from HEAD's tree (git archive) and from this tree: checkpoint-2's weights, the
      logged losses and grad norms, and depth_shares.jsonl equal bit for bit
                                     | (a) ctx_mx with A-mx's weights: its training loss differs from HEAD's A-mx's
                                     | (b) ctx_mx's smoke weights differ from A-mx's
  CB2 The bias reaches the attention. Every attention call's mask in one forward of ctx_mx: at pass 1 the model's own;
      at pass k = 2, 3, minus the causal base, exactly the key bias b_j(k) broadcast over queries: in training
      log P_tau(depth >= k) at the trainer's tau for the update (checked at updates 0 and 1500), at evaluation 0 / NEG by
      the top-1 depth. And the attention uses it: adding -3 to one key j's bias at pass 2 moves the logits at positions
      t > j (|d| > 0 at >= 99% of them) and at no t < j
                                     | the mask read against the bias at 2 tau (a wrong tau) does not match
  CB3 The router gets a gradient from later positions through the bias, and the control gets none. With the loss at one
      position t, the gradient reaching the router's logits THROUGH THE BIAS (a probe leaf in place of the router's
      logits inside the bias): ctx_mx, nonzero at >= 99% of keys j < t of t's row, exactly 0 at j > t and in the other
      row; ctxd_mx (same weights): no gradient at all. ctx_mx and ctxd_mx (same weights) give bit-equal logits in
      training, and their router-logit gradients differ by exactly the probe's gradient (to 1e-6 of the total
      gradient's largest entry; SDPA's math kernel throughout, so both forwards use one kernel)
                                     | the probe on ctxd_mx (detached): zero, where ctx_mx's is not
  CB4 Hard evaluation is A's packed routing. ctx_mx in eval mode against HEAD's A-mx with the same weights (A packs
      the positions routed at >= k): equal depths, logits within 1e-4 (fp32; the packing changes summation order
      only). And the diagnostic soft forward at evaluation (eo_ctx_eval_tau) equals the training forward at that tau
                                     | the hard bias zeroed (every key visible): logits differ from A's by > 1e-3
  CB5 Train and eval paths agree on the smoke checkpoints (2 updates, fp32) of both arms: verify_mor_mx_eval's A (E1
      through eval_checkpoint's build_temporal, strict load, teacher_forced.run_pass against a hand CE) and B
      (MoRTrainer.evaluate on the 9 eval sets against a hand CE of the plain eval-mode forward), each with its own
      control; and DepthOverride `assign` with an all-zero assignment takes the plain forward's depths, logits within
      1e-3 (M-A4d's units run a learned router so)
                                     | DepthOverride force2 moves the logits
  CB6 The smoke runs: exit 0, finite losses and grad norms, a depth_shares line per update, the router's parameters
      moved between checkpoint-1 and -2, optimizer groups equal A-mx's smoke (no new parameter)
                                     | A-mx's smoke read as ctx_mx's: its weights are not ctx_mx's
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

HEAD_ROUTER_BLOB = "9652396cf44f454188bdc9fe1912f54337121aa4"     # model/mor_model/token_choice_router.py at 8d09b4e
SMOKE_ROOT = Path("/data/enric/runs/pretrain/mor_router_inputs/router-ctxbias")
TMP = Path("/data/enric/tmp/mor_router_inputs/router-ctxbias")
RESULTS = []
TAGS = ("CTX", "CTXD")          # CB5/CB6: the smoke arms read (--tags)


def record(name, ok, detail, control=False):
    RESULTS.append({"check": name, "control": bool(control), "ok": bool(ok), "detail": detail})
    print(f"[{'ok ' if ok else 'FAIL'}] {name}{' (control)' if control else ''}: {json.dumps(detail, default=str)[:600]}",
          flush=True)


def guarded(fn):
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - a crashed check is a failed check
            record(fn.__name__, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
    return run


_CACHE = {}


def head_cls():
    if "head" not in _CACHE:
        src = subprocess.check_output(["git", "cat-file", "blob", HEAD_ROUTER_BLOB], cwd=str(REPO), text=True)
        if src == (REPO / "model/mor_model/token_choice_router.py").read_text():
            raise SystemExit("HEAD's router file equals this tree's: CB1 would compare the file with itself")
        TMP.mkdir(parents=True, exist_ok=True)
        p = TMP / "head_token_choice_router.py"
        p.write_text(src)
        spec = importlib.util.spec_from_file_location("head_token_choice_router", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE["head"] = mod.MoRLlamaDecoderLayer
    return _CACHE["head"]


def build(arm, head=False, seed=0):
    """The arm's model (random init, fp32, CPU), by this tree's router file or HEAD's."""
    import verify_mor_mx as V
    import model.mor_model.token_choice_router as T
    keep = T.MoRLlamaDecoderLayer
    if head:
        T.MoRLlamaDecoderLayer = head_cls()
    try:
        m, cfg = V._model(V._compose(arm), seed=seed)
    finally:
        T.MoRLlamaDecoderLayer = keep
    return m, cfg


def mor_layer(m):
    import verify_mor_mx as V
    return V._mor_layer(m)


def batches():
    """Two mixture micro-batches (pastis and the single stream), each cut to 2 rows (verify_mor_mx_eval.head)."""
    if "mbs" not in _CACHE:
        import verify_mor_mx as V
        from verify_mor_mx_eval import head
        from eo.data import thread1_mix as TM
        ds = V._mixture("a_mx")
        out = []
        for s in ("pastis", "single"):
            i = int(np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(s))[0])
            out.append((s, head(ds[i], 2)))
        _CACHE["mbs"] = out
    return _CACHE["mbs"]


def inputs(mb):
    return {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}


def fwd(m, mb, arm, train=False, step=None):
    """Logits (eval) or (loss, balancing, z) (train); the random router's draw seeded, a table model keyed."""
    torch.manual_seed(1234)
    if train:
        m.train()
        L = mor_layer(m)
        if getattr(L, "eo_ctx", None) is not None:
            L.eo_ctx_step = step
        out = m(**inputs(mb), labels=mb["labels"])
        m.eval()
        return [out.loss.detach(), out.balancing_loss.detach() if out.balancing_loss is not None else torch.zeros(()),
                out.router_z_loss.detach() if out.router_z_loss is not None else torch.zeros(())]
    m.eval()
    with torch.no_grad():
        if "u2" in arm:
            from verify_mor_mx_eval import TableForward
            return TableForward(m)(m, mb, 0)
        return m(**inputs(mb)).logits


def same_weights(dst, src):
    dst.load_state_dict(src.state_dict(), strict=True)
    return dst


def load_sd(ck: Path):
    if (ck / "model.safetensors").exists():
        from safetensors.torch import load_file
        return load_file(str(ck / "model.safetensors"))
    return torch.load(ck / "pytorch_model.bin", map_location="cpu", weights_only=True)


# ====================================================================================================== CB1
@guarded
def cb1():
    for arm in ("a_mx", "r_mx", "u2_mx", "eo_mor_mx/k_mx"):
        mine, _ = build(arm)
        ref, _ = build(arm, head=True)
        sa, sb = mine.state_dict(), ref.state_dict()
        same_sd = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
        eq, detail = same_sd, {"state_dict_equal": same_sd}
        for s, mb in batches():
            la, lb = fwd(mine, mb, arm), fwd(ref, mb, arm)
            e = torch.equal(la, lb)
            detail[f"{s}_logits_equal"] = e
            eq &= e
            if arm != "u2_mx":
                ta, tb = fwd(mine, mb, arm, train=True), fwd(ref, mb, arm, train=True)
                e = all(torch.equal(x, y) for x, y in zip(ta, tb))
                detail[f"{s}_train_terms_equal"] = e
                detail[f"{s}_train_terms"] = [float(x) for x in ta]
                eq &= e
        record(f"CB1a_default_bitwise_{arm.split('/')[-1]}", eq, detail)
    ctx, _ = build("eo_mor_mx/ctx_mx")
    ref, _ = build("a_mx", head=True)
    same_weights(ctx, ref)
    d = max(abs(float(fwd(ctx, mb, "ctx", train=True, step=0)[0] - fwd(ref, mb, "a", train=True)[0])) for _, mb in batches())
    record("CB1a_default_bitwise", d > 1e-3, {"ctx_vs_head_A_train_loss_same_weights": d}, control=True)


@guarded
def cb1b():
    h, t, c = (SMOKE_ROOT / f"cb_smoke_a_mx_head", SMOKE_ROOT / "cb_smoke_a_mx_tree", SMOKE_ROOT / "cb_smoke_ctx_mx")
    detail, ok = {}, True
    for ck in ("checkpoint-1", "checkpoint-2"):
        wa, wb = load_sd(h / ck), load_sd(t / ck)
        e = wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
        detail[f"{ck}_weights_equal"] = e
        ok &= e
    la = [{k: v for k, v in e.items() if k in ("loss", "grad_norm", "balancing_loss", "router_z_loss", "step")}
          for e in json.loads((h / "checkpoint-2/trainer_state.json").read_text())["log_history"]]
    lb = [{k: v for k, v in e.items() if k in ("loss", "grad_norm", "balancing_loss", "router_z_loss", "step")}
          for e in json.loads((t / "checkpoint-2/trainer_state.json").read_text())["log_history"]]
    detail["log_equal"], detail["log"] = la == lb, la
    da = [x for x in (h / "depth_shares.jsonl").read_text().splitlines() if '"header"' not in x]
    db = [x for x in (t / "depth_shares.jsonl").read_text().splitlines() if '"header"' not in x]
    strip = lambda rows: [{k: v for k, v in json.loads(r).items() if k not in ("time", "seconds")} for r in rows]
    detail["depth_shares_equal"] = strip(da) == strip(db) and len(da) == 2
    ok &= detail["log_equal"] and detail["depth_shares_equal"]
    record("CB1b_trainer_twin_bitwise", ok, detail)
    wc, wa = load_sd(c / "checkpoint-2"), load_sd(t / "checkpoint-2")
    diff = wc.keys() == wa.keys() and not all(torch.equal(wa[k], wc[k]) for k in wa)
    record("CB1b_trainer_twin_bitwise", diff, {"ctx_smoke_weights_differ_from_A": diff}, control=True)


# ====================================================================================================== CB2
class MaskSpy:
    """Every attention call's mask (in call order) and the router's logits of one forward."""

    def __init__(self, m):
        self.layer = mor_layer(m)
        self.masks, self.hooks, self.rw = [], [], None
        attn = []
        for block in self.layer.block_list:
            for blk in block:
                attn.append(blk.self_attn)
        for a in dict.fromkeys(attn):
            self.hooks.append(a.register_forward_pre_hook(self.pre, with_kwargs=True))
        self.hooks.append(self.layer.mor_router.register_forward_hook(lambda _m, _i, o: setattr(self, "rw", o.detach())))

    def pre(self, _m, args, kwargs):
        am = kwargs.get("attention_mask")
        self.masks.append(None if am is None else am.detach().clone())

    def remove(self):
        for h in self.hooks:
            h.remove()


@guarded
def cb2():
    from eo.routing import ctx_bias as CB
    m, _ = build("eo_mor_mx/ctx_mx")
    L = mor_layer(m)
    n_per = len(L.block_list[0])
    for s, mb in batches():
        bs, T = mb["input_ids"].shape
        for mode, step in (("train", 0), ("train", 1500), ("eval", None)):
            spy = MaskSpy(m)
            torch.manual_seed(0)
            if mode == "train":
                m.train()
                L.eo_ctx_step = step
                with torch.no_grad():
                    m(**inputs(mb), labels=mb["labels"])
                t = CB.tau(L.eo_ctx, step)
            else:
                m.eval()
                with torch.no_grad():
                    m(**inputs(mb))
            spy.remove()
            masks, rw = spy.masks, spy.rw
            top = rw.argmax(-1)
            ok, det = len(masks) == 3 * n_per, {"calls": len(masks)}
            base = CB.base_mask(None, bs, T, rw.device, torch.float32)
            # the model's own mask at pass 1 (the trainer's micro-batches carry a 2D padding mask -> a 4D mask or None)
            own = masks[0]
            ok &= all((mk is None and own is None) or (mk is not None and own is not None and torch.equal(mk, own))
                      for mk in masks[:n_per])
            if own is not None:
                base = own[:, :, :, :T].float()
            errs, errs_bad = [], []
            for k in (1, 2):
                want = (CB.soft_bias(rw, k, t) if mode == "train" else CB.hard_bias(top, k))
                bad = CB.soft_bias(rw, k, 2 * t) if mode == "train" else CB.hard_bias(top, k + 1 if k == 1 else 0)
                for mk in masks[k * n_per:(k + 1) * n_per]:
                    full = base + want[:, None, None, :]
                    fin = torch.isfinite(full) & (full > -1e30)
                    errs.append(float((mk.float() - full).abs()[fin].max()))
                    errs_bad.append(float((mk.float() - (base + bad[:, None, None, :])).abs()[fin].max()))
            det.update({"max_abs_mask_minus_bias": max(errs), "tau": t if mode == "train" else None})
            ok &= max(errs) == 0.0
            record(f"CB2_bias_in_mask_{s}_{mode}{step if step is not None else ''}", ok, det)
            record(f"CB2_bias_in_mask_{s}_{mode}{step if step is not None else ''}", min(errs_bad) > 1e-3,
                   {"min_abs_vs_wrong_bias": min(errs_bad)}, control=True)
    # the attention uses it: -3 on key j's bias at pass 2 (training forward, update 0)
    s, mb = batches()[0]
    j = 300
    keep = CB.soft_bias

    def bumped(rw, k, t):
        b = keep(rw, k, t)
        if k == 1:
            b = b.clone()
            b[0, j] -= 3.0
        return b
    m.train()
    L.eo_ctx_step = 0
    with torch.no_grad():
        torch.manual_seed(0)
        l0 = m(**inputs(mb), labels=mb["labels"]).logits
        CB.soft_bias = bumped
        try:
            torch.manual_seed(0)
            l1 = m(**inputs(mb), labels=mb["labels"]).logits
        finally:
            CB.soft_bias = keep
    d = (l1 - l0).abs().amax(-1)
    after = float((d[0, j + 1:] > 0).float().mean())
    before = float(d[0, :j].max())
    record("CB2_attention_uses_bias", after >= 0.99 and before == 0.0 and float(d[1].max()) == 0.0,
           {"share_moved_after_j": after, "max_before_j": before, "max_row1": float(d[1].max())})


# ====================================================================================================== CB3
def probe_grad(m, mb, t_pos, step, probe=True):
    """With probe: (the gradient reaching the router's logits through the bias only [bs, L], or None if none does,
    logits). Without: (None, logits, the router-logit gradient through every path). The loss is CE at row 0, position
    t_pos (predicting t_pos + 1)."""
    from eo.routing import ctx_bias as CB
    L = mor_layer(m)
    keep = CB.soft_bias
    probes = []

    def probed(rw, k, t):
        p = rw.detach().clone().requires_grad_(True)
        probes.append(p)
        return keep(p, k, t)
    cap = {}
    h = L.mor_router.register_forward_hook(lambda _m, _i, o: cap.__setitem__("rw", o))
    m.train()
    L.eo_ctx_step = step
    torch.manual_seed(0)
    if probe:
        CB.soft_bias = probed
    try:
        lg = m(**inputs(mb)).logits
    finally:
        CB.soft_bias = keep
        h.remove()
    loss = F.cross_entropy(lg[0, t_pos].float()[None], mb["labels"][0, t_pos + 1][None])
    if probe:
        assert len(probes) == 2, len(probes)
        gs = [g for g in torch.autograd.grad(loss, probes, allow_unused=True) if g is not None]
        out = (sum(gs) if gs else None), lg.detach(), None
    else:
        out = None, lg.detach(), torch.autograd.grad(loss, cap["rw"])[0]
    m.zero_grad(set_to_none=True)
    return out


@guarded
def cb3():
    # one SDPA kernel for every forward here: on the CPU, torch picks another kernel when the mask needs a gradient
    # (C) than when it does not (CD), so C and CD would differ by kernel roundoff (try 1: logits unequal, residual 3e-5
    # of the probe's gradient). The math kernel makes the two forwards comparable bit for bit.
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel([SDPBackend.MATH]):
        _cb3()


def _cb3():
    c, _ = build("eo_mor_mx/ctx_mx")
    d, _ = build("eo_mor_mx/ctxd_mx")
    same_weights(d, c)
    for s, mb in batches():
        T = mb["input_ids"].shape[1]
        lab = mb["labels"][0, 1:]
        valid = torch.nonzero(lab != -100).flatten()
        t_pos = int(valid[len(valid) * 3 // 4])
        for step in (0, 1500):
            gc, lc, _ = probe_grad(c, mb, t_pos, step)
            gd, ld, _ = probe_grad(d, mb, t_pos, step)
            _, lc2, rc = probe_grad(c, mb, t_pos, step, probe=False)
            _, ld2, rd = probe_grad(d, mb, t_pos, step, probe=False)
            nz_before = float((gc[0, :t_pos].abs().amax(-1) > 0).float().mean())
            after = float(gc[0, t_pos + 1:].abs().max()) if t_pos + 1 < T else 0.0
            other = float(gc[1].abs().max())
            fwd_equal = torch.equal(lc, ld) and torch.equal(lc, lc2) and torch.equal(ld, ld2)
            # only the bias differs between the arms, so their router-logit gradients differ by its gradient exactly
            res = float(((rc - rd) - gc).abs().max() / gc.abs().max())
            res_tot = float(((rc - rd) - gc).abs().max() / rc.abs().max())
            gate_j_lt_t = float((rd[0, :t_pos].abs().amax(-1) > 0).float().mean())
            ok = nz_before >= 0.99 and after == 0.0 and other == 0.0 and gd is None and fwd_equal and res_tot <= 1e-6
            record(f"CB3_router_grad_through_bias_{s}_u{step}", ok,
                   {"t": t_pos, "share_nonzero_j_lt_t": nz_before, "max_abs_j_gt_t": after, "max_abs_other_row": other,
                    "detached_probe_grad": None if gd is None else float(gd.abs().max()),
                    "train_logits_equal_ctx_vs_ctxd": fwd_equal, "rel_resid_total_minus_probe": res, "resid_rel_to_total_grad": res_tot,
                    "max_abs_probe_grad": float(gc.abs().max()), "max_abs_total_ctxd": float(rd.abs().max()),
                    "ctxd_gate_grad_share_j_lt_t": gate_j_lt_t})
            record(f"CB3_router_grad_through_bias_{s}_u{step}", gd is None and float(gc.abs().max()) > 0,
                   {"ctxd_probe_grad_none": gd is None, "ctx_probe_grad_max": float(gc.abs().max())}, control=True)


# ====================================================================================================== CB4
@guarded
def cb4():
    from eo.routing import ctx_bias as CB
    c, _ = build("eo_mor_mx/ctx_mx")
    a, _ = build("a_mx", head=True)
    same_weights(a, c)
    for s, mb in batches():
        st = {}
        hc = mor_layer(c).register_forward_hook(lambda _m, _i, o: st.__setitem__("c", o.token_expert_indices.clone()))
        ha = mor_layer(a).register_forward_hook(lambda _m, _i, o: st.__setitem__("a", o.token_expert_indices.clone()))
        lc, la = fwd(c, mb, "ctx"), fwd(a, mb, "a")
        hc.remove(), ha.remove()
        dep_eq = torch.equal(st["c"], st["a"])
        mx = float((lc - la).abs().max())
        shares = [float((st["c"] == k).float().mean()) for k in range(3)]
        record(f"CB4_hard_eval_equals_A_packing_{s}", dep_eq and mx <= 1e-4 and min(shares) > 0,
               {"depths_equal": dep_eq, "max_abs_logits": mx, "depth_shares": shares})
        keep = CB.hard_bias
        CB.hard_bias = lambda top, k: torch.zeros(top.shape, dtype=torch.float32)
        try:
            lz = fwd(c, mb, "ctx")
        finally:
            CB.hard_bias = keep
        dz = float((lz - la).abs().max())
        record(f"CB4_hard_eval_equals_A_packing_{s}", dz > 1e-3, {"all_visible_max_abs_vs_A": dz}, control=True)
        # the diagnostic soft forward at evaluation equals the training forward at that tau
        L = mor_layer(c)
        for step in (0, 2970):
            t = CB.tau(L.eo_ctx, step)
            c.train()
            L.eo_ctx_step = step
            with torch.no_grad():
                torch.manual_seed(0)
                lt = c(**inputs(mb)).logits
            c.eval()
            L.eo_ctx_eval_tau = t
            try:
                with torch.no_grad():
                    le = c(**inputs(mb)).logits
            finally:
                L.eo_ctx_eval_tau = None
            record(f"CB4_eval_tau_equals_train_{s}_u{step}", torch.equal(lt, le),
                   {"tau": t, "max_abs": float((lt - le).abs().max()), "soft_vs_hard_max_abs": float((le - lc).abs().max())})


# ====================================================================================================== CB5
@guarded
def cb5():
    import verify_mor_mx_eval as E
    from eo.scripts.eval_forgetting import build_temporal
    from eo.data import thread1_mix as TM
    from eo.eval import teacher_forced as TF
    models, mcfgs = {}, {}
    for tag, arm in (("CTX", "eo_mor_mx/ctx_mx"), ("CTXD", "eo_mor_mx/ctxd_mx")):
        if tag not in TAGS:
            continue
        ck = SMOKE_ROOT / f"cb_smoke_{arm.split('/')[1]}" / "checkpoint-2"
        models[tag], _, loaded = build_temporal(arm, ck, device="cpu")
        mcfgs[tag] = E.compose_cfg(arm, E.SMOKE)
        L = TF.find_mor_layers(models[tag])[0]
        record(f"CB5_loaded_{tag}", L.eo_ctx is not None and L.eo_ctx["detach"] == (tag == "CTXD"),
               {"ckpt": str(ck), "load": str(loaded["load"]), "ctx": L.eo_ctx})
    sets = TM.build_eval(next(iter(mcfgs.values())))
    E.check_A(models, mcfgs)
    E.check_B(models, mcfgs, sets)
    for r in E.RESULTS:
        RESULTS.append(dict(r, check="CB5_" + r["check"]))
    _, mb = batches()[0]
    for tag, m in models.items():
        m.eval()
        layer = TF.find_mor_layers(m)[0]
        st = {}
        hk = layer.register_forward_hook(lambda _m, _i, o: st.__setitem__("d", o.token_expert_indices.clone()))
        with torch.no_grad():
            le = m(**inputs(mb)).logits
        dp = st["d"]
        ov = TF.install_override(m, "assign")
        ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
        with torch.no_grad():
            la = m(**inputs(mb)).logits
        da = st["d"]
        mx = float((le - la).abs().max())
        record(f"CB5_assign_zero_equals_plain_{tag}", torch.equal(dp, da) and mx <= 1e-3,
               {"depths_equal": torch.equal(dp, da), "max_abs_logits": mx})
        ov.mode = "force2"
        with torch.no_grad():
            lf = m(**inputs(mb)).logits
        ov.mode = "router"
        hk.remove()
        df = float((le - lf).abs().max())
        record(f"CB5_assign_zero_equals_plain_{tag}", df > 1e-3, {"force2_max_abs": df}, control=True)


# ====================================================================================================== CB6
def opt_groups(ck: Path):
    st = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=False)
    return [len(g["params"]) for g in st["param_groups"]]


@guarded
def cb6():
    A = SMOKE_ROOT / "cb_smoke_a_mx_tree"
    if not (A / "checkpoint-2").exists():           # before the twin exists: A-mx's M6 smoke (router-attn's RA6 reference)
        A = Path("/data/enric/runs/pretrain/mor_mx/m6/m6_a_mx")
    ga = opt_groups(A / "checkpoint-2")
    for arm in ("ctx_mx", "ctxd_mx"):
        if {"ctx_mx": "CTX", "ctxd_mx": "CTXD"}[arm] not in TAGS:
            continue
        d = SMOKE_ROOT / f"cb_smoke_{arm}"
        log = (d / "pretrain.log").read_text()
        st = json.loads((d / "checkpoint-2/trainer_state.json").read_text())["log_history"]
        losses = [e for e in st if "loss" in e]
        finite = len(losses) == 2 and all(np.isfinite(e["loss"]) and np.isfinite(e.get("grad_norm", np.nan)) for e in losses)
        shares = [json.loads(x) for x in (d / "depth_shares.jsonl").read_text().splitlines() if x.strip()]
        n_upd = sum(1 for x in shares if "header" not in x)
        w1, w2 = load_sd(d / "checkpoint-1"), load_sd(d / "checkpoint-2")
        rk = [k for k in w2 if "mor_router" in k]
        moved = {k: float((w2[k] - w1[k]).abs().max()) for k in rk}
        g = opt_groups(d / "checkpoint-2")
        wa = load_sd(A / "checkpoint-2")
        ok = (finite and n_upd == 2 and len(rk) == 2 and all(v > 0 for v in moved.values()) and g == ga
              and set(w2) == set(wa) and "Traceback" not in log)
        record(f"CB6_smoke_{arm}", ok, {"losses": [(e["loss"], e.get("grad_norm")) for e in losses],
                                        "depth_share_lines": n_upd, "router_params_moved": moved,
                                        "opt_groups": g, "A_opt_groups": ga})
    wa, wc = load_sd(A / "checkpoint-2"), load_sd(SMOKE_ROOT / "cb_smoke_ctx_mx/checkpoint-2")
    record("CB6_smoke_ctx_mx", not all(torch.equal(wa[k], wc[k]) for k in wa), {"A_read_as_ctx_differs": True},
           control=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="CB1,CB1b,CB2,CB3,CB4,CB5,CB6")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tags", default="CTX,CTXD", help="CB5/CB6's smoke arms (CTX, CTXD)")
    a = ap.parse_args()
    global TAGS
    TAGS = tuple(a.tags.split(","))
    if torch.cuda.is_available():
        sys.exit("CPU only: run with CUDA_VISIBLE_DEVICES=")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
    t0 = time.time()
    only = a.only.split(",")
    for name, fn in (("CB1", cb1), ("CB1b", cb1b), ("CB2", cb2), ("CB3", cb3), ("CB4", cb4), ("CB5", cb5), ("CB6", cb6)):
        if name in only:
            fn()
    ok = bool(RESULTS) and all(r["ok"] for r in RESULTS)
    summary = {"ok": ok, "complete": len(only) == 7, "n_checks": sum(not r["control"] for r in RESULTS),
               "n_controls": sum(r["control"] for r in RESULTS), "seconds": round(time.time() - t0),
               "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip(),
               "dirty": subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO), capture_output=True, text=True).stdout,
               "results": [{k: r[k] for k in ("check", "control", "ok")} for r in RESULTS]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "results": RESULTS}, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
