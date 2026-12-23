#!/usr/bin/env python
"""Gate for the four-depth arms, and with --depths 5 for the five-depth ones (r5_mx, hxnp5_mx) (2026-12-23): eo_mor_mx/r4_mx(_s43), the random router over 1..4 passes, and
eo_mor_mx/hxnp4_mx(_s43), the dense router without a price warm-started from it. `.venv`, CPU, fp32. Every check ships with
a control that must fail it. The four exits and the router's gradient are verify_router_dense.py's RD2-RD4 and RD7 with
--arm eo_mor_mx/hxnp4_mx.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_four_depths.py --out <json> [--only FD1,FD2,...] [--depths 4|5]
        [--base-tree DIR]     FD5: an export of the three-depth runs' code (git archive 2cf93a7)
        [--smoke-r4 DIR --smoke-np4 DIR]     FD4: two CPU smokes through pretrain.py, r4_mx and then hxnp4_mx from its warm copy

  FD1 The configs. r4_mx differs from r_mx, and hxnp4_mx from hxnp_mx, in recursive.num_recursion (3 -> 4) and
      model_config.num_hidden_layers (11 -> 14) alone; each _s43 from its seed-42 arm in seed and the replay record alone;
      the warm start accepts both pairs. The built models hold five unique layers, the shared block tied over four passes,
      and r4_mx has r_mx's parameter count
                                     | hxnp4_mx read against r_mx (more keys differ); 11 layers with four recursions (not
                                     | four whole passes of three layers); a three-depth target from r4_mx is refused
  FD2 Pass four is trained. In a training forward of r4_mx every depth 1..4 holds about a quarter of the positions, and the
      loss on the depth-4 positions alone gives the shared block a gradient that needs pass 4: cutting the state entering
      pass 4 changes it
                                     | the same forward with depth 4 never drawn: no position there
  FD3 The router's fourth output. hxnp4_mx's fresh router has four outputs and the dense loss moves each of them; the exits
      at 3 and 4 passes equal the forward with that one position forced there
                                     | the exits of 3 and 4 passes swapped; a three-output router has no fourth
  FD4 The chain (the smokes). r4_mx's depth lines count four depths; the warm copy adds only the router (four outputs);
      hxnp4_mx's lines hold a price of exactly 0 (now and next), four depths, and exits equal to the realised forward
                                     | the same reader on a planted line with a price of 1e-12
  FD5 Three depths unchanged. No training file differs from the three-depth runs' code, and r_mx and hxnp_mx give the same
      logits, loss terms and gradients bit for bit in both trees
                                     | one gradient value moved by one unit in the last place
  FD6 The price. Read from the configs, it is exactly 0 at the start and after each of 2,000 updates of gaps between one and
      four passes
                                     | the same with a starting price of 1e-12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("FD_TREE", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

import verify_router_dense as RD          # noqa: E402

P = "eo_mor_mx/"
BASE = "2cf93a7"                          # the code the three-depth runs without a price were trained with
TRAIN_PATHS = ("model", "util", "pretrain.py", "eo/train", "eo/data", "eo/routing", "eo/scripts/train_eo.sh")
NR = int(sys.argv[sys.argv.index("--depths") + 1]) if "--depths" in sys.argv else 4
R_, NP_ = f"r{NR}_mx", f"hxnp{NR}_mx"
KEYS = {"recursive.num_recursion": [3, NR], "model_config.num_hidden_layers": [11, 2 + 3 * NR]}
record, RESULTS = RD.record, RD.RESULTS
ARGS = None


def compose(n, ov=()):
    from eo.train import warm_start as WS
    return WS.compose(P + n, list(ov))


def diff(a, b):
    from eo.train import warm_start as WS
    fa, fb = WS._flat(a), WS._flat(b)
    return {k: [fa.get(k), fb.get(k)] for k in sorted(WS.config_diff(a, b))}


def accepts(s, t):
    from eo.train import warm_start as WS
    try:
        WS.check_configs(s, t)
        return True
    except ValueError:
        return False


def shape(m):
    """Unique layers, passes of the shared block, whether they are one set of tensors, and the parameter count."""
    lay = RD.mor_layer(m)
    ids = [[id(b.self_attn.q_proj.weight) for b in blk] for blk in lay.block_list]
    return {"passes": len(ids), "layers_per_pass": len(ids[0]), "tied": all(x == ids[0] for x in ids),
            "distinct_in_a_pass": len(set(ids[0])) == len(ids[0]), "num_recursion": int(lay.num_recursion),
            "params": int(sum(p.numel() for p in m.parameters()))}


@RD.guarded
def fd1():
    det = {}
    ok = True
    for a, b in (("r_mx", R_), ("hxnp_mx", NP_), ("r_mx_s43", R_ + "_s43"), ("hxnp_mx_s43", NP_ + "_s43")):
        det[f"{a} -> {b}"] = d = diff(compose(a), compose(b))
        ok &= d == KEYS
    for a, r in ((R_, "r_mx"), (NP_, "hxnp_mx")):
        det[f"{a} -> s43"] = d = diff(compose(a), compose(a + "_s43"))
        ok &= set(d) == {"seed", "thread1.replay.record"} and d == diff(compose(r), compose(r + "_s43"))
    ok &= accepts(compose(R_), compose(NP_)) and accepts(compose(R_ + "_s43"), compose(NP_ + "_s43"))
    r3, r4 = shape(RD.build(P + "r_mx")[0]), shape(RD.build(P + R_)[0])
    ok &= r4 == dict(r3, passes=NR, num_recursion=NR) and r4["tied"] and r4["distinct_in_a_pass"] and r4["layers_per_pass"] == 3
    record("FD1_configs", ok, {**det, "r_mx": r3, R_: r4})
    record("FD1_configs", diff(compose("r_mx"), compose(NP_)) == KEYS, {"r_mx read against hxnp4_mx": "more keys"}, control=True)
    try:
        bad = shape(RD.build_cfg(compose(R_, ["model_config.num_hidden_layers=11"])))
    except Exception as e:  # noqa: BLE001 - refusing to build it is a failure to be a four-depth arm, as wanted
        bad = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    record("FD1_configs", bad == r4, {f"11 layers, {NR} recursions": bad}, control=True)
    record("FD1_configs", accepts(compose(R_), compose("hxnp_mx")), {"r4_mx -> hxnp_mx": "a three-depth target"}, control=True)


def r4_forward(cap=None, cut4=False):
    """r4_mx's training forward on the pastis micro-batch: per-position CE, the depths, the model. cap: no depth above it."""
    m, _ = RD.build(P + R_, seed=3)
    lay = RD.mor_layer(m)
    _, mb = RD.batches()[0]
    got = {}
    hk = lay.register_forward_hook(lambda _m, _a, o: got.__setitem__("d", o.token_expert_indices.detach() + 1))
    if cap is not None:
        lay.rand_override = lambda r: torch.cat([r[..., :cap], torch.zeros_like(r[..., cap:])], -1)
    calls = {"n": 0}

    def pre(k):                           # each pass runs its own layer objects over the shared tensors; cut the state entering pass 4
        def f(_m, a, kw):
            calls["n"] += 1
            return ((a[0].detach(),) + tuple(a[1:]), kw) if cut4 and k == NR - 1 else None
        return f
    hp = [b[0].register_forward_pre_hook(pre(k), with_kwargs=True) for k, b in enumerate(lay.block_list)]
    torch.manual_seed(77)
    m.train()
    logits = m(**RD.inputs(mb)).logits
    for h in [hk] + hp:
        h.remove()
    lab = mb["labels"][:, 1:]
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1).float(), lab.flatten(), ignore_index=-100,
                                           reduction="none").view(lab.shape)
    return m, lay, got["d"][:, :-1], ce, lab != -100, calls["n"]


def block_grad(m, lay, loss):
    m.zero_grad(set_to_none=True)
    loss.backward()
    return torch.cat([p.grad.flatten() for p in lay.block_list[0].parameters() if p.grad is not None]).clone()


@RD.guarded
def fd2():
    m, lay, d, ce, has, n = r4_forward()
    sh = [float((d == k).float().mean()) for k in range(1, NR + 1)]
    at4 = has & (d == NR)
    g = block_grad(m, lay, ce[at4].mean())
    m2, l2, d2, ce2, _, _ = r4_forward(cut4=True)
    same = bool(torch.equal(d, d2)) and float((ce - ce2).detach().abs().max()) == 0.0
    g2 = block_grad(m2, l2, ce2[at4].mean())
    rel = float((g - g2).norm() / g.norm())
    ok = max(abs(x - 1 / NR) for x in sh) < .03 and n == NR and int(at4.sum()) > 50 and same and float(g.norm()) > 0 and rel > 1e-3
    record("FD2_pass_four_is_trained", ok, {"shares": sh, "passes_run": n, "scored_at_4": int(at4.sum()),
           "grad_norm": float(g.norm()), "same_forward": same, "grad_change_when_pass4_input_is_cut_rel": rel})
    _, _, d3, _, h3, n3 = r4_forward(cap=NR - 1)
    record("FD2_pass_four_is_trained", int((h3 & (d3 == NR)).sum()) > 50, {"never drawn: at 4": int((d3 == NR).sum()), "passes_run": n3},
           control=True)


@RD.guarded
def fd3():
    arm = P + NP_
    m, _ = RD.build(arm, seed=3)
    lay = RD.mor_layer(m)
    s, mb = RD.batches()[0]
    ex = RD.explore_for(mb)
    _, _, ctx = RD.train_forward(m, mb, ex)
    lp = RD.scored(m, ctx, mb)
    from eo.routing import dense_exits as DE
    lg = ctx["logits"].detach().clone().requires_grad_(True)
    DE.marginal(lg, lp).mean().backward()
    moved = lg.grad.abs().sum(0).tolist()
    err, swp = 0.0, 0.0
    for i in range(0, min(6 * 7, lp.shape[0]), 7):
        b, t = int(ctx["rows"][i]), int(ctx["cols"][i])
        for d in (NR - 2, NR - 1):
            inner = lay.mor_router
            lay.mor_router = RD.Force(inner, b, t, d)
            try:
                fl, _, _ = RD.train_forward(m, mb)
            finally:
                lay.mor_router = inner
            ref = RD.ce_at(fl, mb["labels"], b, t)
            err = max(err, abs(ref + float(lp[i, d])))
            swp = max(swp, abs(ref + float(lp[i, 2 * NR - 3 - d])))
    outs = {n: list(p.shape) for n, p in lay.mor_router.named_parameters()}
    ok = lp.shape[1] == NR and lg.shape[1] == NR and min(moved) > 0 and err <= 2e-5
    record("FD3_fourth_output", ok, {"router": outs, "exits": list(lp.shape), "sum_abs_grad_per_output": moved, "exit_vs_forced": err})
    record("FD3_fourth_output", swp <= 2e-5, {"the last two exits swapped": swp}, control=True)
    m3, _ = RD.build(P + "hxnp_mx", seed=3)
    n3 = int(RD.mor_layer(m3).num_recursion)
    record("FD3_fourth_output", n3 == NR, {"hxnp_mx's outputs": n3}, control=True)


def lines(d):
    r = [json.loads(x) for x in (Path(d) / "depth_shares.jsonl").read_text().splitlines() if x.strip()]
    return r[0]["header"], [x for x in r[1:] if "step" in x]


def price_zero(ln):
    return bool(ln) and all(x.get("ct") is not None and x["ct"]["price"] == 0.0 and x["ct"]["next"] == 0.0 for x in ln)


def depth_totals(hdr, x):
    k = next(k for k in ("counts", "n") if k in x)
    return np.asarray(x[k], dtype=np.int64).reshape(-1, int(hdr["num_recursion"])).sum(0)


@RD.guarded
def fd4():
    if not (ARGS.smoke_r4 and ARGS.smoke_np4):
        return record("FD4_chain", False, {"missing": "--smoke-r4 and --smoke-np4"})
    hr, lr = lines(ARGS.smoke_r4)
    hn, ln = lines(ARGS.smoke_np4)
    tr, tn = sum(depth_totals(hr, x) for x in lr), sum(depth_totals(hn, x) for x in ln)
    ws = json.loads((Path(ARGS.smoke_np4) / "warm_start.json").read_text())
    new = [x for x in ln if x["step"] > int(ws["global_step"])]
    chk = [x["dense"]["check"] for x in new]
    sh = (tr / tr.sum()).tolist()
    ck = sorted(Path(ARGS.smoke_np4).glob("checkpoint-*"), key=lambda p: int(p.name[11:]))[-1]
    out = [list(v.shape) for k, v in torch.load(ck / "pytorch_model.bin", map_location="cpu").items() if "mor_router" in k]
    ok = (hr["num_recursion"] == hn["num_recursion"] == NR and max(abs(s - 1 / NR) for s in sh) < .02 and len(new) >= 2
          and price_zero(new) and max(chk) <= 1e-4 and any(NR in s for s in out) and ws["source_config"].endswith(R_))
    record("FD4_chain", ok, {"r4_shares": sh, "np4_totals": tn.tolist(), "updates_after_switch": [x["step"] for x in new],
           "dense_check_max": max(chk), "router": out, "ct": [x["ct"] for x in new], "source": ws["source"]})
    bad = json.loads(json.dumps(new))
    bad[-1]["ct"]["price"] = 1e-12
    record("FD4_chain", price_zero(bad), {"planted price": 1e-12}, control=True)


@RD.guarded
def fd6():
    from eo.train import compute_target as CT
    meas = np.random.default_rng(20261223).uniform(1.0, float(NR), 2000)

    def biggest(cfg):
        blk = CT.read_block(cfg)
        st, mx = CT.initial_state(blk), abs(CT.price(blk, CT.initial_state(blk)))
        for m in meas:
            st = CT.step(blk, st, float(m))
            mx = max(mx, abs(CT.price(blk, st)))
        return mx
    v = {n: biggest(compose(n)) for n in (NP_, NP_ + "_s43")}
    record("FD6_price_zero", all(x == 0.0 for x in v.values()), {"updates": len(meas), "largest_price": v})
    c = compose(NP_)
    c.mor.token.compute.price_init = 1e-12
    record("FD6_price_zero", biggest(c) == 0.0, {"price_init 1e-12": biggest(c)}, control=True)


def digest(flip=False):
    """SHA-256 over r_mx's and hxnp_mx's logits, loss terms and every gradient on the two micro-batches (this process's tree)."""
    h = {}
    for arm in ("r_mx", "hxnp_mx"):
        m, _ = RD.build(P + arm, seed=5)
        H = hashlib.sha256()
        for s, mb in RD.batches():
            torch.manual_seed(1234)
            m.train()
            m.zero_grad(set_to_none=True)
            out = m(**RD.inputs(mb), labels=mb["labels"])
            loss = out.loss + (0.001 * out.router_z_loss if out.router_z_loss is not None else 0.0)
            loss.backward()
            H.update(out.logits.detach().numpy().tobytes())
            H.update(loss.detach().numpy().tobytes())
            for n, p in m.named_parameters():
                if p.grad is not None:
                    g = p.grad.numpy().copy()
                    if flip and n.endswith("norm.weight"):
                        g.flat[0] = np.nextafter(g.flat[0], np.float32(np.inf))
                    H.update(n.encode() + g.tobytes())
        h[arm] = H.hexdigest()
    return h


@RD.guarded
def fd5():
    ch = subprocess.check_output(["git", "diff", "--name-only", BASE, "--", *TRAIN_PATHS], cwd=str(REPO), text=True).split()
    new = subprocess.check_output(["git", "ls-files", "-o", "--exclude-standard", "--", *TRAIN_PATHS], cwd=str(REPO), text=True).split()
    if not ARGS.base_tree:
        return record("FD5_three_depths_unchanged", False, {"missing": "--base-tree"})
    env = dict(os.environ, FD_TREE=str(ARGS.base_tree))
    o = subprocess.run([sys.executable, __file__, "--digest"], cwd=str(ARGS.base_tree), env=env, capture_output=True, text=True)
    if o.returncode:
        raise RuntimeError(o.stderr[-1500:])
    old, now = json.loads(o.stdout.strip().splitlines()[-1]), digest()
    record("FD5_three_depths_unchanged", not ch and not new and old["digest"] == now and Path(old["tree"]) == Path(ARGS.base_tree),
           {"training files changed": ch + new, "base": old, "now": now})
    record("FD5_three_depths_unchanged", old["digest"] == digest(flip=True), {"one value moved": True}, control=True)


CHECKS = {"FD1": fd1, "FD2": fd2, "FD3": fd3, "FD4": fd4, "FD5": fd5, "FD6": fd6}


def build_cfg(cfg):
    import verify_mor_mx as V
    return V._model(cfg, seed=0)[0]


RD.build_cfg = build_cfg


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--only", default="")
    ap.add_argument("--depths", type=int, default=4, choices=(4, 5), help="read at import: NR")
    ap.add_argument("--base-tree", type=Path, default=None)
    ap.add_argument("--smoke-r4", type=Path, default=None)
    ap.add_argument("--smoke-np4", type=Path, default=None)
    ap.add_argument("--digest", action="store_true", help="internal (FD5): print the digest of the tree named by FD_TREE")
    ARGS = ap.parse_args()
    import verify_mor_mx as V
    V._env()
    if ARGS.digest:
        import model.mor_model.token_choice_router as T
        print(json.dumps({"tree": str(Path(T.__file__).resolve().parents[2]), "digest": digest()}))
        return 0
    for c in [c for c in ARGS.only.split(",") if c] or list(CHECKS):
        CHECKS[c]()
    main_ok = all(r["ok"] for r in RESULTS if not r["control"])
    ctl = all(not r["ok"] for r in RESULTS if r["control"])
    doc = {"depths": NR, "checks": RESULTS, "pass": bool(main_ok and ctl), "every_control_fails": bool(ctl),
           "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO), text=True).strip())}
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ARGS.out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(f"GATE {'PASS' if doc['pass'] else 'FAIL'}: {sum(r['ok'] for r in RESULTS if not r['control'])}/"
          f"{sum(1 for r in RESULTS if not r['control'])} checks, every control fails: {ctl}")
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
