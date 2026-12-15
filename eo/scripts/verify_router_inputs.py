#!/usr/bin/env python
"""Gate for the router's explicit inputs (eo/train/router_inputs.py; arms eo_mor_mx/p0_mx, p1_mx; MoR router-inputs
exploration, router-pos, 15 Dec 2026). `.venv`, CPU. Every check ships with a control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_router_inputs.py --out <dir>/gate.json [--only RI0,RI1,...]

  RI0 Default path bit for bit. A-mx, R-mx and K-mx built under torch.manual_seed(0) in the branch point's tree (git archive of merge-base HEAD main) and in
      this tree, fp32: on one smoke micro-batch of each of the mixture's 7 streams the eval-mode logits, the router's
      logits and depths, and the train-mode loss, balancing and z terms are equal (torch.equal); the state dicts have
      the same keys and values                       | P0-mx built under the same seed differs from A-mx's HEAD logits
  RI1 The features reach the router and can be used. A tiny model (hidden 32); the router input x captured on every
      smoke stream; P1's router-input module and router trained (Adam, 600 steps) on frozen x to a PLANTED depth
      d = the tercile of tgt_row + own_col + 2 block + tgt_mod at every real position; held-out accuracy >= 0.90
                                                     | the same training with the features zeroed (P0's input) and
                                                       evaluation of the trained P1 with shuffled features: each
                                                       <= 0.60; and each feature zeroed alone lowers accuracy
  RI2 The features are causal and layout-true. On every stream's micro-batch, features(ids[:, :t]) equal
      features(ids)[:, :t] at 64 cut points t (prefix property: a decode computes what training did); the target class
      equals the next token's class wherever the target is a grid token, and the target row and column the next
      token's                                        | a look-ahead target (the next token's own features read from
                                                       the full sequence) breaks the prefix property
  RI3 Train, eval and decode agree. (a) pretrain.py, 2 updates of P0-mx and P1-mx at the smoke's micro-batches on the
      CPU (fp32): exit 0, finite losses and grad norms, depth_shares lines for updates 1 and 2, mor_router_in in the
      saved state. (b) P1's update-2 depth_shares line equals a recount from checkpoint-1 through model(**inputs) and
      through teacher_forced.run_pass (the evaluation path), loaded by eval_forgetting.build_temporal's strict load.
      (c) Uncached decoding: the depth at position t of a forward on ids[:, :t + 1] equals the full forward's, at 24
      positions of the PASTIS and KuroSiwo map blocks   | ids shifted by one position change depths; a forward without
                                                       ids raises
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))

import verify_mor_mx as V          # noqa: E402  (the mixture's smoke micro-batches, model builder, pretrain runner)

RESULTS = []
REUSE = False          # --reuse-runs: RI3 reads finished smoke runs of this tree instead of retraining them
STREAMS = ("single", "temporal", "ben1", "ben2", "pastis", "cloudsen12", "kurosiwo")
ARMS = {"a_mx": "eo_mor_mx/a_mx", "r_mx": "eo_mor_mx/r_mx", "k_mx": "eo_mor_mx/k_mx", "p0_mx": "eo_mor_mx/p0_mx",
        "p1_mx": "eo_mor_mx/p1_mx"}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def smoke_batches():
    """One smoke micro-batch per stream (verify_mor_mx's SMOKE overrides), in STREAMS order."""
    from eo.data import thread1_mix as TM
    ds = V._mixture("a_mx", V.SMOKE)
    out = {}
    for s in STREAMS:
        i = V._indices(ds, s, 1)[0]
        out[s] = ds[i]
    assert [s for s in out] == list(STREAMS)
    return out


# ================================================================================================================ RI0
_RI0_CHILD = r'''
import sys, json, torch, hashlib
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/eo/scripts")
import os; os.chdir(sys.argv[1])
import verify_mor_mx as V
V._env()
arm, out = sys.argv[2], sys.argv[3]
batches = torch.load(sys.argv[4])
cfg = V._compose(arm, V.SMOKE)
model, _ = V._model(cfg, seed=0)
layer = V._mor_layer(model)
H = lambda t: hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest() + str(tuple(t.shape))
res = {"state": {k: H(v) for k, v in model.state_dict().items()}}
cap = []
if hasattr(layer, "mor_router"):
    layer.mor_router.register_forward_hook(lambda m, i, o: cap.append(o.detach().clone()))
dep = []
layer.register_forward_hook(lambda m, i, o: dep.append(o.token_expert_indices.clone()))
for s, b in batches.items():
    model.eval(); cap.clear(); dep.clear()
    with torch.no_grad():
        torch.manual_seed(1)
        lo = V._forward(model, b).logits
    res[s + "/logits"] = H(lo)
    res[s + "/router"] = H(cap[0]) if cap else "none"
    res[s + "/depth"] = H(dep[0])
    del lo
    model.train()
    torch.manual_seed(1)
    with torch.no_grad():
        o = V._forward(model, b)         # loss_per_microbatch: the layer's terms are unscaled, no num_items_in_batch
    res[s + "/loss"] = H(o.loss)
    for k in ("balancing_loss", "router_z_loss"):
        v = getattr(o, k, None)
        res[s + "/" + k] = H(v) if torch.is_tensor(v) else "none"
    del o
json.dump(res, open(out, "w"))
'''


def _ri0_run(tree: Path, arm: str, batches_pt: Path, out: Path) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", PYTHONPATH="")
    r = subprocess.run([sys.executable, "-c", _RI0_CHILD, str(tree), ARMS[arm], str(out), str(batches_pt)],
                       env=env, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"RI0 child {arm} in {tree}: {r.stderr[-2000:]}")


def ri0() -> None:
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="ri0_", dir=str(V.TMP)))
    head = tmp / "head"
    head.mkdir()
    base = subprocess.run(["git", "-C", str(REPO), "merge-base", "HEAD", "main"], capture_output=True, text=True,
                          check=True).stdout.strip()            # the branch point: the code before router inputs
    subprocess.run(f"git -C {REPO} archive {base} | tar -x -C {head}", shell=True, check=True)
    env_file = REPO / ".env"
    if env_file.is_file():
        (head / ".env").write_text(env_file.read_text())
    batches = smoke_batches()
    bpt = tmp / "batches.pt"
    torch.save(batches, bpt)
    sha = base
    res = {}
    for arm in ("a_mx", "r_mx", "k_mx"):
        _ri0_run(head, arm, bpt, tmp / f"head_{arm}.json")
        _ri0_run(REPO, arm, bpt, tmp / f"work_{arm}.json")
        a, b = json.loads((tmp / f"head_{arm}.json").read_text()), json.loads((tmp / f"work_{arm}.json").read_text())
        sa, sb = a.pop("state"), b.pop("state")
        same_state = sa == sb
        diff = [k for k in a if a[k] != b.get(k)]
        res[arm] = {"state": same_state, "n_state": len(sa), "tensors": len(a), "differ": diff}
    ok = all(v["state"] and not v["differ"] for v in res.values())
    record("RI0 the default path is the branch point's bit for bit (A-mx, R-mx, K-mx; 7 streams; logits, router logits, depths, "
           "loss, balancing, z; state dict)", ok, f"HEAD {sha[:12]}; {res}; {time.time() - t0:.0f} s")
    _ri0_run(REPO, "p0_mx", bpt, tmp / "work_p0_mx.json")
    a, p = json.loads((tmp / "head_a_mx.json").read_text()), json.loads((tmp / "work_p0_mx.json").read_text())
    n_off = sum(a[f"{s}/logits"] == p[f"{s}/logits"] for s in STREAMS)
    extra = sorted(set(p["state"]) - set(a["state"]))
    record("RI0 control: P0-mx under the same seed against A-mx's HEAD logits", n_off == 0,
           f"logits equal on {n_off} of 7 streams; P0's extra state keys {extra}")


# ================================================================================================================ RI1
def _tiny(arm: str, seed: int = 0):
    cfg = V._compose(ARMS[arm], V.SMOKE)
    model, cfg = V._model(cfg, tiny=True, seed=seed)
    return model.eval(), cfg


def ri1() -> None:
    from eo.train import router_inputs as RI
    t0 = time.time()
    batches = smoke_batches()
    model, cfg = _tiny("p1_mx")
    layer = V._mor_layer(model)
    xs, fs, masks = [], [], []
    h = layer.register_forward_pre_hook(lambda m, a, kw: xs.append(a[0].detach().clone()), with_kwargs=True)
    with torch.no_grad():
        for s, b in batches.items():
            V._forward(model, b)
            fs.append(RI.features(b["input_ids"], 85680))
            masks.append(b["attention_mask"].bool())
    h.remove()
    X = torch.cat([x.reshape(-1, x.shape[-1]) for x in xs])
    F_ = {k: torch.cat([f[k].reshape(-1) for f in fs]) for k in RI.FEATURES}
    M = torch.cat([m.reshape(-1) for m in masks])
    X, F_ = X[M], {k: v[M] for k, v in F_.items()}
    score = (F_["tgt_row"] + F_["own_col"] + 2 * F_["block"] + F_["tgt_mod"]).double()
    cuts = torch.quantile(score[torch.randperm(len(score), generator=torch.Generator().manual_seed(2))[:100000]],
                          torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
    y = torch.bucketize(score, cuts, right=True)
    n = len(y)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    tr, te = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    blk = RI.read_block(cfg)

    def fit(feats_on: bool, seed: int = 0):
        torch.manual_seed(seed)
        rin = RI.RouterInputs(model.config, blk if feats_on else dict(blk, features=[], init_std=0.0))
        from model.mor_model.util import ROUTER_TYPES
        rt = ROUTER_TYPES[cfg.mor.router_type](model.config, out_dim=3)
        opt = torch.optim.Adam(list(rin.parameters()) + list(rt.parameters()), lr=3e-2)
        for it in range(600):
            idx = tr[torch.randint(len(tr), (4096,), generator=g)]
            z = _rin_apply(rin, X[idx], {k: v[idx] for k, v in F_.items()})
            loss = torch.nn.functional.cross_entropy(rt(z), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        return rin, rt

    def acc(rin, rt, feats=None):
        with torch.no_grad():
            z = _rin_apply(rin, X[te], {k: v[te] for k, v in (feats or F_).items()})
            return float((rt(z).argmax(-1) == y[te]).float().mean())

    rin1, rt1 = fit(True)
    a1 = acc(rin1, rt1)
    rin0, rt0 = fit(False)
    a0 = acc(rin0, rt0)
    gs = torch.Generator().manual_seed(1)
    shuf = {k: v[torch.randperm(n, generator=gs)] for k, v in F_.items()}
    a_sh = acc(rin1, rt1, shuf)
    drops = {}
    for f in RI.FEATURES:
        if f in ("own_row",):           # not in the planted rule: zeroing it should cost nothing
            continue
        saved = rin1.emb[f].weight.data.clone()
        rin1.emb[f].weight.data.zero_()
        drops[f] = round(a1 - acc(rin1, rt1), 3)
        rin1.emb[f].weight.data.copy_(saved)
    used = ("tgt_row", "own_col", "block", "tgt_mod")
    record("RI1 a planted depth rule on the features is learned through P1's router input (held-out accuracy >= 0.90)",
           a1 >= 0.90, f"accuracy {a1:.3f} on {len(te):,} held-out positions of 7 streams (chance ~0.33); "
           f"{time.time() - t0:.0f} s")
    record("RI1 control: features zeroed (P0's input) and shuffled at evaluation (each <= 0.60)",
           a0 <= 0.60 and a_sh <= 0.60, f"zeroed {a0:.3f}, shuffled {a_sh:.3f}")
    record("RI1 each feature of the rule reaches the router (zeroing it alone costs >= 0.05; the others beside)",
           all(drops[f] >= 0.05 for f in used), f"accuracy lost per zeroed feature {drops}")


def _rin_apply(rin, x, feats):
    """RouterInputs' forward on flat positions with given features (the module's own sum, without the id path)."""
    z = rin.norm(x) if rin.norm is not None else x
    for f in rin.names:
        z = z + rin.table(f).float()[feats[f]]
    return z


# ================================================================================================================ RI2
def ri2() -> None:
    from eo.train import router_inputs as RI
    t0 = time.time()
    batches = smoke_batches()
    bad, n_cut, agree = [], 0, {"cls": [0, 0], "rc": [0, 0]}
    ctl_bad = 0
    rng = np.random.default_rng(0)
    for s, b in batches.items():
        ids = b["input_ids"]
        full = RI.features(ids, 85680)
        L = ids.shape[1]
        look = {k: torch.cat([v[:, 1:], torch.full_like(v[:, :1], 0)], 1) for k, v in full.items()}
        for t in sorted(set(rng.integers(2, L + 1, size=64).tolist())):
            part = RI.features(ids[:, :t], 85680)
            n_cut += 1
            for k in RI.FEATURES:
                if not torch.equal(part[k], full[k][:, :t]):
                    bad.append((s, t, k))
            # control: the look-ahead target computed on the prefix (its last position reads nothing) vs on the full
            lp = {k: torch.cat([v[:, 1:], torch.full_like(v[:, :1], 0)], 1) for k, v in part.items()}
            if any(not torch.equal(lp[k], look[k][:, :t]) for k in ("own_mod", "own_row")):
                ctl_bad += 1
        am = b["attention_mask"].bool()
        nxt = {k: v[:, 1:] for k, v in full.items()}
        cur = {k: v[:, :-1] for k, v in full.items()}
        g = (cur["tgt_row"] != RI.NONE_RC) & am[:, 1:]
        agree["cls"][0] += int((cur["tgt_mod"][g] == nxt["own_mod"][g]).sum()); agree["cls"][1] += int(g.sum())
        ok_rc = (cur["tgt_row"][g] == nxt["own_row"][g]) & (cur["tgt_col"][g] == nxt["own_col"][g])
        agree["rc"][0] += int(ok_rc.sum()); agree["rc"][1] += int(g.sum())
    ok = not bad and agree["cls"][0] == agree["cls"][1] and agree["rc"][0] == agree["rc"][1]
    record("RI2 features are a function of the prefix, and a grid target is the next token's class, row and column",
           ok, f"{n_cut} cuts over 7 streams, mismatches {bad[:5]}; grid targets agreeing: class {agree['cls']}, "
           f"row and column {agree['rc']}; {time.time() - t0:.0f} s")
    record("RI2 control: a look-ahead target breaks the prefix property", ctl_bad > 0,
           f"cuts where the look-ahead differs on the prefix: {ctl_bad} of {n_cut}")


# ================================================================================================================ RI3
def _load(model, ck: Path):
    from safetensors.torch import load_file
    sd = load_file(str(ck / "model.safetensors")) if (ck / "model.safetensors").is_file() else torch.load(
        str(ck / "pytorch_model.bin"), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return [k for k in missing if not k.endswith("lm_head.weight")], unexpected, sd


def ri3() -> None:
    import math
    import shutil
    from eo.routing import mx_classes as MX
    t0 = time.time()
    runs = {}
    for arm in ("p0_mx", "p1_mx"):
        rel = f"mor_mx/gate_router_inputs/cpu_{arm}"
        d = V._save_dir() / "pretrain" / rel
        if REUSE and (d / "train_done_gate.json").is_file():
            rc, tail = 0, ""                       # a finished smoke of this tree (--reuse-runs): not retrained
        else:
            if d.exists():
                shutil.rmtree(d)
            r, d = V._pretrain(rel, ARMS[arm], V.RUN_SMOKE + ["precision=fp32"], device="cpu")
            rc, tail = r.returncode, (r.stdout + r.stderr)[-600:]
            if rc == 0:
                (d / "train_done_gate.json").write_text(json.dumps({"time": time.strftime("%F %T")}))
        lines = V._log_lines(d) if rc == 0 else []
        hdr, rows = V._depth_lines(d)
        ck = d / "checkpoint-2"
        keys = []
        if (ck / "model.safetensors").is_file():
            from safetensors import safe_open
            with safe_open(str(ck / "model.safetensors"), framework="pt") as f:
                keys = [k for k in f.keys() if "mor_router_in" in k]
        elif (ck / "pytorch_model.bin").is_file():
            keys = [k for k in torch.load(ck / "pytorch_model.bin", map_location="cpu", weights_only=True)
                    if "mor_router_in" in k]
        p = []
        if rc != 0:
            p.append(f"exit {rc}: {tail}")
        if len(lines) != 2 or any(not math.isfinite(float(x.get(k, float('nan')))) for x in lines
                                  for k in ("loss", "grad_norm")):
            p.append(f"log lines {lines}")
        if [x.get("step") for x in rows] != [1, 2]:
            p.append(f"depth_shares steps {[x.get('step') for x in rows]}")
        if not keys:
            p.append("no mor_router_in tensor saved")
        runs[arm] = {"dir": d, "problems": p, "keys": keys,
                     "loss": [round(float(x["loss"]), 3) for x in lines],
                     "grad_norm": [round(float(x["grad_norm"]), 3) for x in lines]}
    record("RI3a pretrain.py, 2 updates of P0-mx and P1-mx on the CPU (fp32)",
           not any(v["problems"] for v in runs.values()),
           f"{ {k: {kk: vv for kk, vv in v.items() if kk != 'dir'} for k, v in runs.items()} }; {time.time() - t0:.0f} s")
    if runs["p1_mx"]["problems"]:
        return
    # (b) recount of update 2 through the plain forward and through run_pass, from checkpoint-1
    t1 = time.time()
    d = runs["p1_mx"]["dir"]
    hdr, rows = V._depth_lines(d)
    got = np.asarray([x for x in rows if x["step"] == 2][-1]["counts"]).reshape(
        len(hdr["streams"]), len(hdr["stream_classes"]), -1)
    from eo.finetune.init import strict_load
    cfg = V._compose(ARMS["p1_mx"], V.SMOKE)
    model, _ = V._model(cfg)
    load_rep = strict_load(model, d / "checkpoint-1")
    layer = V._mor_layer(model)
    key = MX.MixKey(85680)
    ds = V._mixture("a_mx", V.SMOKE)
    Mb = ds.microbatches_per_update
    batches = [ds[i] for i in range(Mb, 2 * Mb)]
    dep = []
    hk = layer.register_forward_hook(lambda m, i, o: dep.append(o.token_expert_indices.detach().clone()))
    plain, viapass = np.zeros_like(got), np.zeros_like(got)
    shifted_ctl = np.zeros_like(got)
    from eo.eval import teacher_forced as TF
    try:
        for b in batches:
            s = key.stream(b["input_ids"])
            si = MX.STREAM_INDEX[s]
            cls = key.position_class(b["input_ids"], b["modality_ids"], b["attention_mask"])
            m = cls >= 0
            model.train()
            dep.clear()
            with torch.no_grad():
                try:
                    V._forward(model, b)
                except KeyError:
                    pass
            np.add.at(plain[si], (cls[m].numpy(), dep[-1][m].numpy()), 1)
            dep.clear()
            loader = [dict(b)]
            TF.run_pass(model, loader, device="cpu", keep_tokens=False, dtype=None)
            np.add.at(viapass[si], (cls[m].numpy(), dep[-1][m].numpy()), 1)
            # control: the same forward with every id moved one position later (the features of the wrong token)
            dep.clear()
            bb = dict(b)
            ids = b["input_ids"]
            bb["input_ids"] = torch.cat([ids[:, :1], ids[:, :-1]], 1)
            model.eval()                          # the model sees the real ids; only the router's copy is shifted
            with torch.no_grad():
                emb = model.model.embed_tokens(ids)
                layer_ids_hook = layer.register_forward_pre_hook(
                    lambda mm, a, _s=bb["input_ids"]: setattr(mm, "eo_router_ids", _s))
                try:
                    model(inputs_embeds=emb, attention_mask=b["attention_mask"], position_ids=b["position_ids"])
                finally:
                    layer_ids_hook.remove()
            np.add.at(shifted_ctl[si], (cls[m].numpy(), dep[-1][m].numpy()), 1)
    finally:
        hk.remove()
    ok = bool(np.array_equal(got, plain) and np.array_equal(got, viapass))
    record("RI3b P1's update-2 depth shares equal a recount from checkpoint-1 through model(**inputs) and run_pass",
           ok, f"{Mb} micro-batches, {int(got.sum()):,} positions; cells off: plain "
           f"{int((got != plain).any(-1).sum())}, run_pass {int((got != viapass).any(-1).sum())}; strict load "
           f"{str(load_rep)[:160]}; {time.time() - t1:.0f} s")
    record("RI3b control: the router handed ids one position late", not np.array_equal(got, shifted_ctl),
           f"cells off {int((got != shifted_ctl).any(-1).sum())}")
    # (c) uncached decoding: a prefix forward's last depth equals the full forward's
    t2 = time.time()
    sb = smoke_batches()
    model.eval()
    hk = layer.register_forward_hook(lambda m, i, o: dep.append(o.token_expert_indices.detach().clone()))
    off, n, off_ctl = 0, 0, 0
    for s in ("pastis", "kurosiwo"):
        b = sb[s]
        ids, pos = b["input_ids"][:1], b["position_ids"][:1]
        mids = b["modality_ids"][0]
        at = torch.nonzero(mids == 10).squeeze(-1)
        cuts = [int(at[0]) - 1] + [int(x) for x in at[np.linspace(0, len(at) - 2, 11).astype(int)]]
        dep.clear()
        with torch.no_grad():
            model(input_ids=ids, position_ids=pos)
        full = dep[-1][0].clone()
        for t in cuts:
            dep.clear()
            with torch.no_grad():
                model(input_ids=ids[:, :t + 1], position_ids=pos[:, :t + 1], use_cache=False)
            n += 1
            off += int(dep[-1][0, t] != full[t])
            # control: the prefix's router ids one position late
            dep.clear()
            hh = layer.register_forward_pre_hook(
                lambda mm, a, _s=torch.cat([ids[:, :1], ids[:, :t]], 1): setattr(mm, "eo_router_ids", _s))
            try:
                with torch.no_grad():
                    model(input_ids=ids[:, :t + 1], position_ids=pos[:, :t + 1], use_cache=False)
            finally:
                hh.remove()
            off_ctl += int((dep[-1][0] != full[:t + 1]).any())
    hk.remove()
    raised = False
    try:
        with torch.no_grad():
            model(inputs_embeds=model.model.embed_tokens(sb["pastis"]["input_ids"][:1]))
    except RuntimeError as e:
        raised = "no input ids" in str(e)
    record("RI3c uncached decoding: a prefix forward's depth at its last position equals the full forward's", off == 0,
           f"{n} prefixes in PASTIS and KuroSiwo map blocks, {off} differ; {time.time() - t2:.0f} s")
    record("RI3c control: ids one position late change depths; a forward without ids raises", off_ctl > 0 and raised,
           f"prefixes whose depths changed {off_ctl} of {n}; raised {raised}")


CHECKS = {"RI0": ri0, "RI1": ri1, "RI2": ri2, "RI3": ri3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(CHECKS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse-runs", action="store_true")
    a = ap.parse_args()
    global REUSE
    REUSE = a.reuse_runs
    V._env()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    for c in a.only.split(","):
        try:
            CHECKS[c]()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            record(f"{c} raised", False, repr(e)[:500])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "results": RESULTS}, indent=1))
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok} of {len(RESULTS)} pass -> {out}")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
