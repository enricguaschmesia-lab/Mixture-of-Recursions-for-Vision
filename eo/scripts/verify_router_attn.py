#!/usr/bin/env python
"""Gate for the router-attn arms (MoR router inputs, 2026-12-15): eo_mor_mx/attn_mx (eo/routing/attn_router.py, a router
with its own causal attention) and eo_mor_mx/late_mx (eo/routing/late_route.py, the router reads the state after pass 1).
`.venv`, CPU, fp32. Every check ships with a deliberately broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_router_attn.py --out <dir>/gate.json
    (RA5/RA6 need the smoke checkpoints: /data/enric/reports/paper_c/mor_router_inputs/runs/router-attn/make_smoke.sh)

  RA1 Default path bit for bit. A-mx, R-mx (seeded draw) and U2-mx (its table, the trainer's eval draw) built by this
      tree and by HEAD's router file (blob HEAD_ROUTER_BLOB, a83923e's) under one seed: equal state dicts, and equal
      logits (eval) and loss, balancing and z terms (train) on mixture micro-batches of two streams, bit for bit
                                     | late_mx by this tree against A-mx by HEAD's: the same weights, other logits
  RA2 The attention reaches the router (attn_mx). Noise added to the MoR layer's input at one position j of row 0:
      the router's logits move at every position t > j of row 0 (|d| > 0 at >= 99% of them: at a random init the
      attention's share of a logit is small, and A's per-token MLP gives exactly 0), and at no t < j, and not in
      row 1 (|d| = 0)
                                     | A-mx's MLP router (no move after j); attn_mx with its attention zeroed
  RA3 Relative position reaches it. The router's attention on the layer's input with rotary rows from positions p,
      p + 64 and 2p, as max |d| / max |out(p)|: p + 64 within 1e-4 of p (relative only), 2p moves it by > 1e-2
                                     | the same with the rotation removed (cos 1, sin 0): 2p does not move it
  RA4 Late routing (late_mx). (a) the same noise test: the router's logits move at t > j (through pass 1), not t < j;
      (b) the router's input equals pass 1 (block 0 over every position, the layer's mask and rotary rows) computed
      by hand, to 1e-5; (c) block 0's first layer runs once per forward (once per non-empty pass if the passes shared
      one module), as A's: no second pass 1; (d) the logits equal those of the loop recomputing pass 1 (no replay,
      use_cache off: a recompute would write pass 1 into the KV cache twice), and cache on equals cache off, to 1e-5
                                     | (a) A-mx (no move after j); (c) the loop without the replay (one call more)
  RA5 Train and eval paths agree on the smoke checkpoints (2 updates, fp32): verify_mor_mx_eval's A (E1 through
      eval_checkpoint's build_temporal, strict load, and teacher_forced.run_pass against a hand CE) and B
      (MoRTrainer.evaluate on the 9 eval sets against a hand CE), each with its own control; plus train-mode logits
      equal eval-mode logits, and DepthOverride's `assign` mode with an all-zero assignment (the router's own choice,
      as M-A4c/M-A4d's units run a learned router) takes exactly the plain forward's depths, with logits within 1e-3
      (its documented 1e-4 margin on the chosen logit moves the gate; A-mx's units carry the same, 8.9e-5 on its smoke)
                                     | DepthOverride force2 moves the logits
  RA6 The smoke runs: exit 0, finite losses and grad norms, a depth_shares line per update; the router's new
      parameters moved between checkpoint-1 and -2, and sit in A's optimizer groups (decay: A's + 4 matrices for
      attn_mx, A's for late_mx; no decay: A's + 1 norm weight for attn_mx)
                                     | A-mx's smoke router read as attn_mx's (its parameter count differs)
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

HEAD_ROUTER_BLOB = "9652396cf44f454188bdc9fe1912f54337121aa4"     # model/mor_model/token_choice_router.py at a83923e
SMOKE_ROOT = Path("/data/enric/runs/pretrain/mor_router_inputs/router-attn")
A_SMOKE = Path("/data/enric/runs/pretrain/mor_mx/m6/m6_a_mx")       # A-mx's smoke (verify_mor_mx_eval's M6)
TMP = Path("/data/enric/tmp/mor_router_inputs/router-attn")
RESULTS = []


def record(name, ok, detail, control=False):
    RESULTS.append({"check": name, "control": bool(control), "ok": bool(ok), "detail": detail})
    print(f"[{'ok ' if ok else 'FAIL'}] {name}{' (control)' if control else ''}: {json.dumps(detail, default=str)[:500]}",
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
            raise SystemExit("HEAD's router file equals this tree's: RA1 would compare the file with itself")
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


def table_forward(m, mb, idx=0):
    from verify_mor_mx_eval import TableForward
    return TableForward(m)(m, mb, idx)


def fwd(m, mb, arm, train=False):
    """Logits (eval) or (loss, balancing, z) (train); the random router's draw seeded, a table model keyed."""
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
            return table_forward(m, mb)
        return m(**inputs(mb)).logits


# ====================================================================================================== RA1
@guarded
def ra1():
    for arm in ("a_mx", "r_mx", "u2_mx"):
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
            if arm != "u2_mx":       # the table model's training forward needs the trainer's slot keys
                ta, tb = fwd(mine, mb, arm, train=True), fwd(ref, mb, arm, train=True)
                e = all(torch.equal(x, y) for x, y in zip(ta, tb))
                detail[f"{s}_train_terms_equal"] = e
                detail[f"{s}_train_terms"] = [float(x) for x in ta]
                eq &= e
        record(f"RA1_default_bitwise_{arm}", eq, detail)
    late, _ = build("eo_mor_mx/late_mx")
    ref, _ = build("a_mx", head=True)
    sa, sb = late.state_dict(), ref.state_dict()
    same_sd = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    d = max(float((fwd(late, mb, "late") - fwd(ref, mb, "a")).abs().max()) for _, mb in batches())
    record("RA1_default_bitwise", same_sd and d > 1e-3, {"late_vs_head_A_same_weights": same_sd, "max_abs_logit_diff": d},
           control=True)


# ====================================================================================================== RA2 / RA4a
def noise_test(m, mb, j=300, scale=None):
    """Router logits with and without noise at the MoR layer's input, row 0 position j. Returns per-position max |d|
    for row 0 and the max over row 1."""
    layer = mor_layer(m)
    cap = []
    h = layer.mor_router.register_forward_hook(lambda _m, _i, o: cap.append(o.detach().clone()))
    g = torch.Generator().manual_seed(7)

    def pre(_m, args, kwargs):
        x = args[0].clone()
        x[0, j] += 0.5 * torch.randn(x.shape[-1], generator=g) * x[0, j].std()
        return (x,) + tuple(args[1:]), kwargs
    try:
        m.eval()
        with torch.no_grad():
            m(**inputs(mb))
            hp = layer.register_forward_pre_hook(pre, with_kwargs=True)
            try:
                m(**inputs(mb))
            finally:
                hp.remove()
    finally:
        h.remove()
    d = (cap[1] - cap[0]).abs().amax(-1)          # (rows, L)
    n0 = int(mb["attention_mask"][0].sum())
    return d[0, :n0], float(d[1:].max()) if d.shape[0] > 1 else 0.0, j


def reaches(d0, other, j):
    after, before = d0[j + 1:], d0[:j]
    frac = float((after > 0).float().mean())
    return {"frac_after_moved": frac, "median_after": float(after.median()), "max_before": float(before.max()),
            "at_j": float(d0[j]), "max_other_row": other,
            "ok": frac >= 0.99 and float(before.max()) == 0.0 and other == 0.0}


@guarded
def ra2():
    s, mb = batches()[0]
    m, _ = build("eo_mor_mx/attn_mx")
    r = reaches(*noise_test(m, mb))
    record("RA2_attention_reaches_router", r["ok"], dict(r, stream=s))
    a, _ = build("a_mx")
    ra = reaches(*noise_test(a, mb))
    record("RA2_attention_reaches_router", not ra["ok"], dict(ra, model="A-mx MLP router"), control=True)
    mor_layer(m).mor_router.eo_attn_scale = 0.0
    rz = reaches(*noise_test(m, mb))
    mor_layer(m).mor_router.eo_attn_scale = 1.0
    record("RA2_attention_reaches_router", not rz["ok"], dict(rz, model="attn_mx, attention zeroed"), control=True)


# ====================================================================================================== RA3
@guarded
def ra3():
    s, mb = batches()[0]
    m, _ = build("eo_mor_mx/attn_mx")
    layer = mor_layer(m)
    att = layer.mor_router.attn
    cap = {}
    hp = layer.register_forward_pre_hook(lambda _m, a, k: cap.update(x=a[0].detach(), mask=k.get("attention_mask")),
                                         with_kwargs=True)
    with torch.no_grad():
        m(**inputs(mb))
    hp.remove()
    x, mask = cap["x"], cap["mask"]
    p = mb["position_ids"]

    def out(pos, norope=False):
        cos, sin = m.model.rotary_emb(x, pos)
        if norope:
            cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        with torch.no_grad():
            return att(x, mask, (cos, sin))
    base = out(p)
    sc = float(base.abs().max())
    shift = float((out(p + 64) - base).abs().max()) / sc
    twice = float((out(2 * p) - base).abs().max()) / sc
    record("RA3_relative_position_reaches_router", shift <= 1e-4 and twice > 1e-2,
           {"shift_64_rel": shift, "scale_2_rel": twice, "max_abs_out": sc, "stream": s})
    b0 = out(p, True)
    twice0 = float((out(2 * p, True) - b0).abs().max()) / float(b0.abs().max())
    record("RA3_relative_position_reaches_router", not (twice0 > 1e-2), {"no_rotation_scale_2_rel": twice0},
           control=True)


# ====================================================================================================== RA4
@guarded
def ra4():
    from eo.routing import late_route as LR
    s, mb = batches()[0]
    m, _ = build("eo_mor_mx/late_mx")
    layer = mor_layer(m)
    r = reaches(*noise_test(m, mb))
    record("RA4a_late_router_sees_pass1", r["ok"], dict(r, stream=s))
    a, _ = build("a_mx")
    ra = reaches(*noise_test(a, mb))
    record("RA4a_late_router_sees_pass1", not ra["ok"], dict(ra, model="A-mx"), control=True)

    # (b) the router's input against pass 1 by hand
    cap = {}
    h1 = layer.mor_router.register_forward_hook(lambda _m, i, o: cap.update(rin=i[0].detach().clone()))
    hp = layer.register_forward_pre_hook(lambda _m, a_, k: cap.update(x=a_[0].detach(), kw=k), with_kwargs=True)
    calls = {"n": 0}
    hooks = [blk.register_forward_hook(lambda *_: calls.__setitem__("n", calls["n"] + 1)) for blk in layer.block_list[0][:1]]
    ho = layer.register_forward_hook(lambda _m, _i, o: cap.update(dep=o.token_expert_indices.clone()))
    with torch.no_grad():
        logits = m(**inputs(mb)).logits
    n_calls = calls["n"]                 # before (b)'s hand recompute calls the layer again
    for hh in (h1, hp, ho):
        hh.remove()
    kw = cap["kw"]
    with torch.no_grad():
        hx = cap["x"]
        for blk in layer.block_list[0]:
            hx = blk(hx, attention_mask=kw.get("attention_mask"), position_embeddings=kw.get("position_embeddings"),
                     position_ids=None, past_key_value=None, output_attentions=False, use_cache=False,
                     cache_position=None)[0]
    db = float((hx - cap["rin"]).abs().max())
    record("RA4b_router_input_is_pass1", db <= 1e-5, {"max_abs": db})
    # (c) block 0's first layer is shared by every pass (recursion): one call per non-empty pass
    dep = cap["dep"]
    passes = 1 + int(bool((dep >= 1).any())) + int(bool((dep >= 2).any()))
    shared = layer.block_list[0][0] is layer.block_list[-1][0]
    expect = passes if shared else 1
    record("RA4c_pass1_runs_once", n_calls == expect,
           {"calls": n_calls, "non_empty_passes": passes, "layer_shared_across_passes": shared})
    # (d) and the control for (c): the loop recomputing pass 1 (no replay). With the cache on (the model's default,
    # training's too) a recompute would write pass 1's keys into the cache twice, so (d) compares with use_cache off,
    # and checks beside that the cache does not change the replayed logits.
    with torch.no_grad():
        logits_nc = m(**inputs(mb), use_cache=False).logits
    keep = LR.pass_one

    def no_replay(*a_, **k_):
        rin, _ = keep(*a_, **k_)
        return rin, a_[0].block_list
    LR.pass_one = no_replay
    calls["n"] = 0
    try:
        with torch.no_grad():
            logits2 = m(**inputs(mb), use_cache=False).logits
    finally:
        LR.pass_one = keep
    for hh in hooks:
        hh.remove()
    dd = float((logits_nc - logits2).abs().max())
    dc = float((logits - logits_nc).abs().max())
    record("RA4d_replay_equals_recompute", dd <= 1e-5 and dc <= 1e-5,
           {"max_abs_logit_diff_vs_recompute": dd, "max_abs_cache_on_vs_off": dc})
    record("RA4c_pass1_runs_once", calls["n"] != expect, {"calls_without_replay": calls["n"], "expect": expect},
           control=True)


# ====================================================================================================== RA5
@guarded
def ra5():
    import verify_mor_mx_eval as E
    from eo.scripts.eval_forgetting import build_temporal
    from eo.data import thread1_mix as TM
    from eo.eval import teacher_forced as TF
    models, mcfgs = {}, {}
    for tag, arm in (("ATTN", "eo_mor_mx/attn_mx"), ("LATE", "eo_mor_mx/late_mx")):
        ck = SMOKE_ROOT / f"ra_smoke_{arm.split('/')[1]}" / "checkpoint-2"
        models[tag], _, loaded = build_temporal(arm, ck, device="cpu")
        mcfgs[tag] = E.compose_cfg(arm, E.SMOKE)
        print(tag, ck, loaded["load"], flush=True)
    sets = TM.build_eval(mcfgs["ATTN"])
    E.check_A(models, mcfgs)
    E.check_B(models, mcfgs, sets)
    for r in E.RESULTS:
        RESULTS.append(dict(r, check="RA5_" + r["check"]))
    _, mb = batches()[0]
    for tag, m in models.items():
        with torch.no_grad():
            m.eval()
            le = m(**inputs(mb)).logits
            m.train()
            lt = m(**inputs(mb), labels=mb["labels"]).logits
            m.eval()
        record(f"RA5_train_mode_equals_eval_{tag}", torch.equal(le, lt), {"max_abs": float((le - lt).abs().max())})
        layer = TF.find_mor_layers(m)[0]
        st = {}
        hk = layer.register_forward_hook(lambda _m, _i, o: st.__setitem__("d", o.token_expert_indices.clone()))
        with torch.no_grad():
            m(**inputs(mb))
        dp = st["d"]
        ov = TF.install_override(m, "assign")
        ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
        with torch.no_grad():
            la = m(**inputs(mb)).logits
        da = st["d"]
        hk.remove()
        mx = float((le - la).abs().max())
        record(f"RA5_assign_zero_equals_plain_{tag}", torch.equal(dp, da) and mx <= 1e-3,
               {"depths_equal": torch.equal(dp, da), "max_abs_logits": mx})
        ov.mode = "force2"
        with torch.no_grad():
            lf = m(**inputs(mb)).logits
        ov.mode = "router"
        df = float((le - lf).abs().max())
        record(f"RA5_assign_zero_equals_plain_{tag}", df > 1e-3, {"force2_max_abs": df}, control=True)


# ====================================================================================================== RA6
def load_sd(ck: Path):
    if (ck / "model.safetensors").exists():
        from safetensors.torch import load_file
        return load_file(str(ck / "model.safetensors"))
    return torch.load(ck / "pytorch_model.bin", map_location="cpu", weights_only=True)


def opt_groups(ck: Path):
    st = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=False)
    return [len(g["params"]) for g in st["param_groups"]]


@guarded
def ra6():
    ga = opt_groups(A_SMOKE / "checkpoint-2")
    for arm, extra in (("attn_mx", (4, 1)), ("late_mx", (0, 0))):
        d = SMOKE_ROOT / f"ra_smoke_{arm}"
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
        ok = (finite and n_upd == 2 and all(v > 0 for v in moved.values()) and len(rk) == (2 + extra[0] + extra[1])
              and g == [ga[0] + extra[0], ga[1] + extra[1]] and "Traceback" not in log)
        record(f"RA6_smoke_{arm}", ok, {"losses": [(e["loss"], e.get("grad_norm")) for e in losses],
                                        "depth_share_lines": n_upd, "router_params_moved": moved,
                                        "opt_groups": g, "A_opt_groups": ga})
    wa = load_sd(A_SMOKE / "checkpoint-2")
    na = len([k for k in wa if "mor_router" in k])
    record("RA6_smoke_attn_mx", na != 2 + 4 + 1, {"A_router_tensors": na, "attn_router_tensors": 7}, control=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="RA1,RA2,RA3,RA4,RA5,RA6")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("CPU only: run with CUDA_VISIBLE_DEVICES=")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
    t0 = time.time()
    only = a.only.split(",")
    for name, fn in (("RA1", ra1), ("RA2", ra2), ("RA3", ra3), ("RA4", ra4), ("RA5", ra5), ("RA6", ra6)):
        if name in only:
            fn()
    ok = bool(RESULTS) and all(r["ok"] for r in RESULTS) and len(only) == 6
    summary = {"ok": ok, "n_checks": sum(not r["control"] for r in RESULTS), "n_controls": sum(r["control"] for r in RESULTS),
               "seconds": round(time.time() - t0), "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO),
                                                                         capture_output=True, text=True).stdout.strip(),
               "results": [{k: r[k] for k in ("check", "control", "ok")} for r in RESULTS]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "results": RESULTS}, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
