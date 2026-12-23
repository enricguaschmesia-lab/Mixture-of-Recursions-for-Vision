#!/usr/bin/env python
"""Gate for router-dense (MoR router inputs, 2026-12-15): eo_mor_mx/dense_mx, the router trained by the exact marginal
over the nested exits (eo/routing/dense_exits.py, the exploration in model/mor_model/token_choice_router.py, the
trainer's _dense_*). `.venv`, CPU, fp32. Every check ships with a deliberately broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_router_dense.py --out <dir>/gate.json [--only RD1,RD3] [--arm ...]
    --arm eo_mor_mx/dense_late_mx (arm (b), late routing): RD2-RD4 on that arm, and RD1's dense check against late_mx
    under gating one built by this tree (HEAD's file has no late routing)
    (RD5 needs the smoke: /data/enric/reports/paper_c/mor_router_inputs/runs/router-dense/make_smoke.sh)

  RD1 Off: bit for bit. A-mx, R-mx (seeded draw), U2-mx (its table) and K-mx (KV sharing) built by this tree and by
      HEAD's router file (blob HEAD_ROUTER_BLOB, 8d09b4e's): equal state dicts, equal eval logits, and equal train loss,
      balancing and z terms on mixture micro-batches of two streams. dense_mx's own forward with no exploration handed
      (every eval, and any forward but the trainer's training ones) against HEAD's file under the same config: equal
      logits. compute_target's body rule on the single-date classes equals the layer's old one, and hard_body_mean
      without a body equals HEAD's.
                                     | HEAD's A-mx against dense_mx (gating one): other logits
  RD2 On: the realised path is the plain forward. A training-mode forward with 30% of the positions explored gives the
      logits of the same forward without exploration (max |d| <= 1e-5) and the same routed depths.
                                     | the same with the explored positions left visible as keys in the deeper passes
  RD3 On: each exit is its single-token counterfactual. For 6 explored positions per micro-batch (two at each routed
      depth where there are), and each exit d: the plain forward with that position alone forced to depth d (every
      other position at its routed depth; under gating one the gate's value does not enter) gives the CE that
      exit_logprobs gives, |d| <= 2e-5. At the routed depth the exit equals the realised forward's CE.
                                     | (a) exit_logprobs with the position's own key left realised (self_key False);
                                     | (b) the explored positions visible as keys (RD2's control): both miss at some exit
  RD4 On: the router's gradient is the marginal's. (a) the LM loss gives the router no gradient under gating one;
      (b) the marginal's gradient on the router's logits is pi - posterior (posterior_d = pi_d p_d / sum pi p), checked
      through the router's parameters against a hand backward of sum(logits * (pi - posterior)) / n; (c) p_d is held fixed:
      with the router's input cut (detached), the marginal gives no gradient outside the router; without the cut it
      reaches what the router's input depends on (layer 0 and the embeddings; under late routing also pass 1's shared
      block), as each arm's router terms do: listed, with its gradient norm against the LM loss's there; (d) the full micro-batch loss (LM +
      price * soft depth + marginal + z) gives the router exactly the gradient of price * soft + marginal + z.
                                     | (a) A-mx (gating weighted): the LM loss reaches the router; (b) the hand backward
                                     | with the exits permuted (p_{d+1}) differs; (c) the input not cut: the marginal reaches upstream
  RD5 The smoke (2 updates, fp32, mx_cpu_smoke's overrides): exit 0; finite loss; a depth-shares line per update with
      ct (hard mean, price) and dense (n > 0, check <= 1e-4, marginal finite); the router's parameters moved between
      checkpoint-1 and -2; compute_target.json at both. Train and eval agree: on checkpoint-2, the eval-mode forward
      and the training-mode forward with exploration give the same logits (<= 1e-5), on two streams.
                                     | A-mx's smoke router (/data/enric/runs/pretrain/mor_mx/m6/m6_a_mx) read as moved?
                                     | (its checkpoint-1 against itself: not moved)
  RD6 Arm (b) only (--arm eo_mor_mx/dense_late_mx): router-attn's RA4 (late routing: the router sees pass 1 and only
      through it, its input equals pass 1 by hand, pass 1 runs once, replay = recompute and cache on = off) on this
      arm's model in place of late_mx, with RA4's own controls (A-mx; the loop without the replay).
  RD7 Under an empty row (row 0 pushed to depth 1 by +50 on its depth-1 logit, so passes 2-3 skip it): (a) the layer
      reports the trigger and mor.token.row_index batch gives other logits than upstream's packed indexing (> 1e-3);
      (b) RD2 and (c) RD3 again, with the empty row: exploration (also of row 0's positions) leaves the realised forward
      unchanged, and each exit is the forced-depth forward.
                                     | (a) no empty row: batch and packed agree (logits equal); (b), (c) RD2's and RD3's
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

HEAD_ROUTER_BLOB = "9652396cf44f454188bdc9fe1912f54337121aa4"     # model/mor_model/token_choice_router.py at 8d09b4e
HEAD_CT_REV = "8d09b4e"
SMOKES = Path("/data/enric/runs/pretrain/mor_router_inputs/router-dense")   # rd_smoke_<arm>, make_smoke.sh ARMS=<arm>
A_SMOKE = Path("/data/enric/runs/pretrain/mor_mx/m6/m6_a_mx")
TMP = Path("/data/enric/tmp/mor_router_inputs/router-dense")
RESULTS = []
ARM = "eo_mor_mx/dense_mx"


def record(name, ok, detail, control=False):
    RESULTS.append({"check": name, "control": bool(control), "ok": bool(ok), "detail": detail})
    print(f"[{'ok ' if ok else 'FAIL'}] {name}{' (control)' if control else ''}: {json.dumps(detail, default=str)[:600]}",
          flush=True)


def guarded(fn):
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - a crashed check is a failed check
            record(fn.__name__, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2500:]})
    return run


_CACHE = {}


def head_module(blob, name):
    src = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=str(REPO), text=True)
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / f"{name}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, src


def head_cls():
    if "head" not in _CACHE:
        mod, src = head_module(HEAD_ROUTER_BLOB, "head_token_choice_router")
        if src == (REPO / "model/mor_model/token_choice_router.py").read_text():
            raise SystemExit("HEAD's router file equals this tree's: RD1 would compare the file with itself")
        _CACHE["head"] = mod.MoRLlamaDecoderLayer
    return _CACHE["head"]


def build(arm, head=False, seed=0):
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


def batches(rows=2):
    """Two mixture micro-batches (pastis and the single stream), each cut to `rows` rows (verify_mor_mx_eval.head)."""
    if rows not in _CACHE:
        import verify_mor_mx as V
        from verify_mor_mx_eval import head
        from eo.data import thread1_mix as TM
        ds = V._mixture("a_mx")
        out = []
        for s in ("pastis", "single"):
            i = int(np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(s))[0])
            out.append((s, head(ds[i], rows)))
        _CACHE[rows] = out
    return _CACHE[rows]


def inputs(mb):
    return {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}


def fwd(m, mb, arm, train=False):
    torch.manual_seed(1234)
    if train:
        m.train()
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


def same_sd(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


# ====================================================================================================== RD1
@guarded
def rd1():
    for arm in ("a_mx", "r_mx", "u2_mx", "eo_mor_mx/k_mx"):
        mine, _ = build(arm)
        ref, _ = build(arm, head=True)
        eq = same_sd(mine, ref)
        detail = {"state_dict_equal": eq}
        for s, mb in batches():
            e = torch.equal(fwd(mine, mb, arm), fwd(ref, mb, arm))
            detail[f"{s}_logits_equal"] = e
            eq &= e
            if arm != "u2_mx":
                ta, tb = fwd(mine, mb, arm, train=True), fwd(ref, mb, arm, train=True)
                e = all(torch.equal(x, y) for x, y in zip(ta, tb))
                detail[f"{s}_train_terms_equal"] = e
                eq &= e
        record(f"RD1_off_bitwise_{arm}", eq, detail)
    mine, _ = build(ARM)
    if ARM == "eo_mor_mx/dense_mx":
        ref, _ = build(ARM, head=True)
    else:                                 # late routing: no HEAD file has it; late_mx at gating one, this tree
        import verify_mor_mx as V
        ref, _ = V._model(V._compose("eo_mor_mx/late_mx", ["mor.token.gating=one"]), seed=0)
    eq = same_sd(mine, ref) and all(torch.equal(fwd(mine, mb, "d"), fwd(ref, mb, "d")) for _, mb in batches())
    record("RD1_dense_unexplored_bitwise", eq, {"equal": eq})
    a_ref, _ = build("a_mx", head=True)
    d = max(float((fwd(mine, mb, "d") - fwd(a_ref, mb, "a")).abs().max()) for _, mb in batches())
    sw = same_sd(mine, a_ref)             # the check's criterion (equal logits) on HEAD's A-mx: must fail; with other
    record("RD1_dense_unexplored_bitwise", d == 0.0 or not sw,   # weights the control would be vacuous: count it as passing
           {"dense_vs_head_A_same_weights_max_abs_logit_diff": d, "same_weights": sw}, control=True)
    # compute_target: the single-date rule and hard_body_mean without a body, against HEAD's file
    from eo.train import compute_target as CT
    old, _ = head_module(subprocess.check_output(["git", "rev-parse", f"{HEAD_CT_REV}:eo/train/compute_target.py"],
                                                 cwd=str(REPO), text=True).strip(), "head_compute_target")
    cls = ["none", "S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "delim", "pad"]
    rule = CT.body_classes(cls) == [(1 <= i <= len(cls) - 3) for i in range(len(cls))]
    rng = np.random.default_rng(0)
    cnt = rng.integers(0, 50, size=(len(cls), 3))
    hm = CT.hard_body_mean(cnt) == old.hard_body_mean(cnt)
    mixc = [f"{s}/{c}" for s in ("single", "pastis") for c in ("none", "S2L2A", "BEN", "Date", "MAP_PASTIS", "Task", "delim", "pad")]
    mix = CT.body_classes(mixc) == [c.split("/")[1] in ("S2L2A", "BEN", "MAP_PASTIS") for c in mixc]
    record("RD1_compute_target_single_date_rule", rule and hm and mix, {"rule": rule, "hard_mean": hm, "mixture": mix})


# ====================================================================================================== helpers
def explore_for(mb, rate=0.3, seed=7):
    from eo.routing import dense_exits as DE
    return DE.explore_mask(mb["labels"], rate, seed)


def train_forward(m, mb, explore=None, hide=True):
    """A training-mode forward (logits, routed depth), exploration handed when given; `hide` False is the control that
    leaves the explored positions visible as keys in the deeper passes."""
    lay = mor_layer(m)
    m.train()
    lay.eo_dense_explore = explore
    keep = lay.select_tokens_and_batch_with_padding
    if not hide:
        def visible(*a, **k):
            k["eo_hidden"] = None
            return keep(*a, **k)
        lay.select_tokens_and_batch_with_padding = visible
    cap = {}
    h = lay.register_forward_hook(lambda mod, a, o: cap.__setitem__("top", o.token_expert_indices))
    try:
        with torch.no_grad():
            out = m(**inputs(mb), labels=mb["labels"])
    finally:
        h.remove()
        lay.select_tokens_and_batch_with_padding = keep
        lay.eo_dense_explore = None
        m.eval()
    ctx, lay.eo_dense_out = lay.eo_dense_out, None
    return out.logits, cap["top"], ctx


class Force(torch.nn.Module):
    """Wraps the router: position (b, t) forced to depth d by a large margin on its logit (gating one: no gate)."""

    def __init__(self, inner, b, t, d):
        super().__init__()
        self.inner, self.b, self.t, self.d = inner, b, t, d

    def forward(self, x):
        r = self.inner(x).clone()
        r[self.b, self.t, self.d] += 1e4
        return r


def ce_at(logits, labels, b, t):
    return float(-torch.log_softmax(logits[b, t].double(), -1)[labels[b, t + 1]])


def scored(m, ctx, mb, self_key=True):
    from eo.routing import dense_exits as DE
    t = mb["labels"][ctx["rows"], ctx["cols"] + 1]
    with torch.no_grad():
        return DE.exit_logprobs(m.model.layers[-1], m.model.norm, m.lm_head, ctx["final"], ctx["exits"], ctx["rows"],
                                ctx["cols"], ctx["attention_mask"], ctx["position_embeddings"], t, self_key=self_key)


# ====================================================================================================== RD2
@guarded
def rd2():
    m, _ = build(ARM, seed=3)
    ok, det, ctl = True, {}, 0.0
    for s, mb in batches():
        plain, top0, _ = train_forward(m, mb)
        ex = explore_for(mb)
        lg, top, ctx = train_forward(m, mb, ex)
        d = float((lg - plain).abs().max())
        ok &= d <= 1e-5 and torch.equal(top, top0) and ctx["rows"].numel() == int(ex.sum())
        det[s] = {"max_abs_logit_diff": d, "same_depths": bool(torch.equal(top, top0)), "explored": int(ex.sum()),
                  "routed_shares": torch.bincount(top.flatten(), minlength=mor_layer(m).num_recursion).tolist()}
        lg2, _, _ = train_forward(m, mb, ex, hide=False)
        ctl = max(ctl, float((lg2 - plain).abs().max()))
    record("RD2_realised_is_plain", ok, det)
    record("RD2_realised_is_plain", ctl <= 1e-5, {"visible_max_abs_logit_diff": ctl}, control=True)


# ====================================================================================================== RD3
@guarded
def rd3():
    m, _ = build(ARM, seed=3)
    lay = mor_layer(m)
    worst, det, ctl_self, ctl_vis, n_chk = 0.0, {}, 0.0, 0.0, 0
    for s, mb in batches():
        ex = explore_for(mb)
        lg, top, ctx = train_forward(m, mb, ex)
        lp = scored(m, ctx, mb)
        lp_self = scored(m, ctx, mb, self_key=False)
        _, _, ctx_v = train_forward(m, mb, ex, hide=False)
        lp_vis = scored(m, ctx_v, mb)
        rt = ctx["top"]
        Nr = int(lay.num_recursion)      # 3 for every arm to 2026-12-22; the four-depth arms have 4
        pick = []
        for d in range(Nr):
            at = torch.nonzero(rt == d).flatten().tolist()
            pick += at[:2]
        rows = []
        for i in pick:
            b, t = int(ctx["rows"][i]), int(ctx["cols"][i])
            real = ce_at(lg, mb["labels"], b, t)
            for d in range(Nr):
                inner = lay.mor_router
                lay.mor_router = Force(inner, b, t, d)
                try:
                    fl, ftop, _ = train_forward(m, mb)
                finally:
                    lay.mor_router = inner
                assert int(ftop[b, t]) == d
                ref = ce_at(fl, mb["labels"], b, t)
                e = abs(ref + float(lp[i, d]))
                worst = max(worst, e)
                ctl_self = max(ctl_self, abs(ref + float(lp_self[i, d])))
                ctl_vis = max(ctl_vis, abs(ref + float(lp_vis[i, d])))
                n_chk += 1
                rows.append({"b": b, "t": t, "routed": int(rt[i]) + 1, "exit": d + 1, "forced_ce": round(ref, 6),
                             "exit_ce": round(-float(lp[i, d]), 6), "realised_ce": round(real, 6) if d == int(rt[i]) else None})
        det[s] = rows
    ok = worst <= 2e-5 and n_chk >= 6 * int(lay.num_recursion)
    record("RD3_exits_are_forced_depths", ok, {"max_abs": worst, "n": n_chk, **det})
    record("RD3_exits_are_forced_depths", ctl_self <= 2e-5, {"own_key_realised_max_abs": ctl_self}, control=True)
    record("RD3_exits_are_forced_depths", ctl_vis <= 2e-5, {"explored_visible_max_abs": ctl_vis}, control=True)


# ====================================================================================================== RD4
def router_params(m):
    return [(n, p) for n, p in m.named_parameters() if "mor_router" in n]


def grads(m, loss, names=None):
    m.zero_grad(set_to_none=True)
    loss.backward(retain_graph=True)
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in m.named_parameters()}


@guarded
def rd4():
    from eo.routing import dense_exits as DE
    s, mb = batches()[0]
    m, cfg = build(ARM, seed=3)
    lay = mor_layer(m)
    m.train()
    lay.eo_dense_explore = explore_for(mb)
    out = m(**inputs(mb), labels=mb["labels"])
    lay.eo_dense_explore = None
    ctx, lay.eo_dense_out = lay.eo_dense_out, None
    res = DE.score(m, ctx, mb["labels"])
    rp = [n for n, _ in router_params(m)]
    g_lm = grads(m, out.loss)
    lm_none = all(g_lm[n] is None or float(g_lm[n].abs().max()) == 0.0 for n in rp)
    # (b) pi - posterior through the router's parameters
    g_mg = grads(m, res["loss"])
    lg = ctx["logits"]
    with torch.no_grad():
        pi = torch.softmax(lg.float(), -1)
        post = torch.softmax(torch.log_softmax(lg.float(), -1) + res["logp"], -1)
        perm = torch.softmax(torch.log_softmax(lg.float(), -1) + res["logp"].roll(1, dims=1), -1)
    n = lg.shape[0]
    g_hand = grads(m, (lg.float() * (pi - post)).sum() / n)
    g_perm = grads(m, (lg.float() * (pi - perm)).sum() / n)
    def rel(a, b):
        return max(float((a[k] - b[k]).abs().max()) / max(float(b[k].abs().max()), 1e-30) for k in rp)
    rb, rperm = rel(g_mg, g_hand), rel(g_perm, g_hand)
    nonzero = max(float(g_mg[k].abs().max()) for k in rp)
    # (c) p_d held fixed: with the router's input cut (detached by a pre-hook), the marginal gives no gradient outside the
    # router. Without the cut it reaches what the router's input depends on: layer 0 and the embeddings for A's input,
    # also pass 1's shared block under late routing (arm (b)), as each arm's router terms do. That path is described
    # (which tensors, and its gradient norm against the LM loss's there), not gated; the cut-free run is the control.
    def nz(g, k):
        return g[k] is not None and float(g[k].abs().max()) > 0
    upstream = sorted({".".join(k.split(".")[:3] if k.startswith("model.layers") else k.split(".")[:2])
                       for k in g_mg if k not in rp and nz(g_mg, k)})
    reached = [k for k in g_mg if k not in rp and nz(g_mg, k)]
    def gnorm(g, ks):
        return float(sum(float(g[k].float().pow(2).sum()) for k in ks if g[k] is not None) ** 0.5)
    by_group = {}
    for grp in upstream:
        ks = [k for k in reached if k.startswith(grp + ".") or k == grp]
        by_group[grp] = {"marginal": gnorm(g_mg, ks), "lm": gnorm(g_lm, ks)}
    hk = lay.mor_router.register_forward_pre_hook(lambda _m, a_: (a_[0].detach(),) + tuple(a_[1:]))
    try:
        lay.eo_dense_explore = explore_for(mb)
        m(**inputs(mb), labels=mb["labels"])
        lay.eo_dense_explore = None
        ctx_c, lay.eo_dense_out = lay.eo_dense_out, None
        g_cut = grads(m, DE.score(m, ctx_c, mb["labels"])["loss"])
    finally:
        hk.remove()
    outside = [k for k in g_cut if k not in rp and nz(g_cut, k)]
    body_none = not outside and any(nz(g_cut, k) for k in rp)
    # (d) the full loss's router gradient = price * soft + marginal + z
    price = 0.37
    m.train()
    from eo.routing import mx_classes as MX
    from eo.train import compute_target as CT
    key = MX.MixKey(int(cfg.model_config.vocab_size))
    _, cls = key.stream_class(mb["input_ids"], mb["modality_ids"], mb["attention_mask"])
    classes = [f"{a}/{c}" for a in MX.STREAMS for c in MX.CLASSES]
    lay.eo_n_classes, lay.eo_position_class = len(classes), cls
    lay.eo_body_classes = torch.tensor(CT.body_classes(classes))
    lay.eo_dense_explore = explore_for(mb)
    out = m(**inputs(mb), labels=mb["labels"])
    lay.eo_position_class = lay.eo_dense_explore = None
    ctx, lay.eo_dense_out = lay.eo_dense_out, None
    res = DE.score(m, ctx, mb["labels"])
    sd, cnt = lay.eo_soft_depth
    soft = sd / cnt
    z = out.router_z_loss
    full = out.loss + price * soft + res["loss"] + 0.001 * z
    router_only = price * soft + res["loss"] + 0.001 * z
    gf, gr = grads(m, full), grads(m, router_only)
    rd = rel(gf, gr)
    m.eval()
    record("RD4_router_gradient_is_marginal", lm_none and rb <= 1e-5 and nonzero > 0 and body_none and rd <= 1e-6,
           {"lm_grad_to_router_zero": lm_none, "marginal_vs_pi_minus_posterior_rel": rb, "router_grad_max": nonzero,
            "input_cut_marginal_grad_outside_router": outside[:8], "input_cut_zero_outside_router": body_none,
            "marginal_grad_reaches": upstream, "input_path_grad_norms_marginal_vs_lm": by_group,
            "full_vs_price_marginal_z_rel": rd,
            "soft_body_mean": float(soft), "body_positions": float(cnt), "explored": n})
    # controls: A-mx's gate gives the router an LM gradient; the permuted exits give another gradient
    a, _ = build("a_mx", seed=3)
    a.train()
    out = a(**inputs(mb), labels=mb["labels"])
    ga = grads(a, out.loss)
    a_lm = max(float(ga[k].abs().max()) if ga[k] is not None else 0.0 for k, _ in router_params(a))
    a.eval()
    record("RD4_router_gradient_is_marginal", a_lm == 0.0, {"A_mx_lm_grad_to_router_max": a_lm}, control=True)
    record("RD4_router_gradient_is_marginal", rperm <= 1e-5, {"permuted_exits_rel": rperm}, control=True)
    record("RD4_router_gradient_is_marginal", not reached, {"input_not_cut_reaches": upstream}, control=True)


# ====================================================================================================== RD5
def ckpt_sd(ck):
    """A checkpoint's state dict: model.safetensors, else pytorch_model.bin (the CPU smoke's trainer writes the latter)."""
    f = ck / "model.safetensors"
    if f.is_file():
        from safetensors.torch import load_file
        return load_file(str(f))
    return torch.load(ck / "pytorch_model.bin", map_location="cpu")


@guarded
def rd5():
    SMOKE = SMOKES / f"rd_smoke_{ARM.split('/')[-1]}"
    log = SMOKE / "pretrain.log"
    lines = [json.loads(l) for l in (SMOKE / "depth_shares.jsonl").read_text().splitlines()]
    hdr, rows = lines[0]["header"], [l for l in lines[1:] if "step" in l]
    ok_rows = len(rows) == 2 and all("ct" in r and "dense" in r and r["dense"]["n"] > 0 and r["dense"]["check"] <= 1e-4
                                     and np.isfinite(r["dense"]["marginal"]) for r in rows)
    txt = log.read_text()
    done = (SMOKE / "checkpoint-2").is_dir() and (SMOKE / "checkpoint-1").is_dir()
    cts = all((SMOKE / f"checkpoint-{k}" / "compute_target.json").is_file() for k in (1, 2))

    def router_sd(ck):
        return {k: v for k, v in ckpt_sd(ck).items() if "mor_router" in k}
    r1, r2 = router_sd(SMOKE / "checkpoint-1"), router_sd(SMOKE / "checkpoint-2")
    moved = bool(r1) and r1.keys() == r2.keys() and any(not torch.equal(r1[k], r2[k]) for k in r1)
    losses = [float(x) for x in __import__("re").findall(r"'loss': ([0-9.eE+-]+|nan|inf)", txt)]
    finite = bool(losses) and all(np.isfinite(losses))
    record("RD5_smoke", ok_rows and done and cts and moved and finite and "dense" in hdr,
           {"rows": [{"step": r["step"], "ct": r.get("ct"), "dense": r.get("dense")} for r in rows], "checkpoints": done,
            "compute_target_json": cts, "router_moved": moved, "losses": losses})
    a1 = router_sd(A_SMOKE / "checkpoint-1")
    record("RD5_smoke", any(not torch.equal(a1[k], a1[k]) for k in a1), {"A_ckpt1_vs_itself_moved": False}, control=True)
    # train and eval agree on checkpoint-2
    m, _ = build(ARM)
    sd = ckpt_sd(SMOKE / "checkpoint-2")
    missing, unexpected = m.load_state_dict(sd, strict=False)
    tied = [k for k in missing if k != "lm_head.weight"]
    worst, det = 0.0, {}
    for s, mb in batches():
        ev = fwd(m, mb, "d")
        lg, top, ctx = train_forward(m, mb, explore_for(mb, rate=0.2, seed=11))
        d = float((ev - lg).abs().max())
        worst = max(worst, d)
        det[s] = {"max_abs": d, "explored": int(ctx["rows"].numel())}
    record("RD5_train_eval_agree", worst <= 1e-5 and not tied and not unexpected,
           {**det, "missing": missing, "unexpected": unexpected})


# ====================================================================================================== RD6
def rd6():
    import verify_router_attn as RA
    keep, n0 = RA.build, len(RA.RESULTS)
    RA.build = lambda arm, head=False, seed=0: keep(ARM if arm == "eo_mor_mx/late_mx" else arm, head, seed)
    try:
        RA.ra4()                          # guarded in its own module: a crash is recorded there as a failed check
    finally:
        RA.build = keep
    if len(RA.RESULTS) == n0:
        record("RD6_ra4", False, {"error": "RA4 recorded nothing"})
    for r in RA.RESULTS[n0:]:             # router-attn records a control as ok when it detects what it must; here a
        ok = (not r["ok"]) if r["control"] else r["ok"]   # control records the check's criterion, which must fail
        record(f"RD6_{r['check']}", ok, dict(r["detail"], arm=ARM, ra_control_detected=r["ok"] if r["control"] else None),
               control=r["control"])



# ====================================================================================================== RD7
def _empty_row0(_m, _a, o):
    o = o.clone()
    o[0, :, 0] += 50.0
    return o


@guarded
def rd7():
    keep = globals()["build"]

    def hooked(arm, head=False, seed=0):
        m, cfg = keep(arm, head, seed)
        mor_layer(m).mor_router.register_forward_hook(_empty_row0)
        return m, cfg

    def batch_vs_packed(m):
        lay, worst, trig = mor_layer(m), 0.0, []
        m.eval()
        for _, mb in batches():
            with torch.no_grad():
                lb = m(**inputs(mb)).logits
                trig.append(bool(lay.eo_row_trigger))
                lay.eo_row_index = "packed"
                try:
                    lp_ = m(**inputs(mb)).logits
                finally:
                    lay.eo_row_index = "batch"
            worst = max(worst, float((lb - lp_).abs().max()))
        return worst, trig
    m, _ = hooked(ARM, seed=3)
    if mor_layer(m).eo_row_index != "batch":
        raise ValueError(f"{ARM} does not set mor.token.row_index batch")
    d, trig = batch_vs_packed(m)
    record("RD7_empty_row_trigger_and_fix", all(trig) and d > 1e-3, {"batch_vs_packed_max_abs": d, "trigger": trig})
    d0, trig0 = batch_vs_packed(keep(ARM, seed=3)[0])
    record("RD7_empty_row_trigger_and_fix", d0 > 1e-3, {"no_empty_row_batch_vs_packed_max_abs": d0, "trigger": trig0},
           control=True)
    globals()["build"] = hooked
    n0 = len(RESULTS)
    try:
        rd2()
        rd3()
    finally:
        globals()["build"] = keep
    for r in RESULTS[n0:]:
        r["check"] = "RD7_" + r["check"]

CHECKS = {"RD1": rd1, "RD2": rd2, "RD3": rd3, "RD4": rd4, "RD5": rd5, "RD6": rd6, "RD7": rd7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--arm", default=ARM)
    a = ap.parse_args()
    globals()["ARM"] = a.arm
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "3")))
    import verify_mor_mx as V
    V._env()
    want = [c for c in a.only.split(",") if c] or [c for c in CHECKS if c != "RD6" or "late" in ARM]
    for c in want:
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
