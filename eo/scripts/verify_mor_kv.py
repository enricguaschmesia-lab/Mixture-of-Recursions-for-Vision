#!/usr/bin/env python
"""M-A4d's gate (docs/plans/paper_c_mor_analyses.md, M-A4d: M-A4's reading 3, recursive KV sharing on the mixture):
arms K-mx (A-mx with kv_sharing), K-mx s43 and KR-mx (R-mx with kv_sharing), conf/pretrain_vision/eo_mor_mx/. Every
check ships with a deliberately broken control that must fail it. `.venv`; CPU except K6g (the GTX Titan X at fp16,
under the shared lock). Definitions fixed in the plan on 2026-12-12 (15:10, revised 15:16 before any check ran).

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_kv.py --only K1,K2,K3,K4,K5,K6c,K7 --out <dir>/cpu.json
    flock /data/enric/reports/temporal/step9/.titanx.lock python eo/scripts/verify_mor_kv.py --only K6g \\
        --expect-gpu "GTX TITAN X" --out <dir>/gpu.json
    K8 runs as eo/experiments/routing/mor_ma4d_kv.py run --check (the read's own tree, on the Titan X).

What sharing is here (model/mor_model/token_choice_router.py, model/kv_caches/cache_utils.py): with kv_sharing.enable
every pass runs the shared block over every position and only the positions routed there keep its output; and since
pretrain.py calls set_kv_sharing_config while the config's use_cache is True, every forward builds a
RecursiveDynamicCache, which hands the block's layers at passes 2-3 the keys and values their slot stored at pass 1.

  K1 Config. K-mx differs from A-mx, K-mx s43 from A-mx s43 and KR-mx from R-mx in exactly kv_sharing.enable,
     .num_recursion and .sharing, at (true, 3, middle_cycle)
                                   | K-mx against A-mx s43 (the seed and the replay record differ too)
  K2 Sharing runs. A-mx-sized K-mx (random init, fp32, CPU, eval) on a full-size micro-batch of each of two streams: the
     shared block's first layer receives every position, B x L, at passes 1, 2 and 3
                                   | the same weights with sharing off: fewer positions at passes 2 and 3
  K3 Semantics. (a) A tiny K-mx in a training forward (train mode, labels, as the trainer calls it) on a mixture
     micro-batch: at the block's layers at passes 2 and 3 the keys and values attention receives equal exactly the
     ones the same slot's layer computed at pass 1, and differ from the ones computed there. (b) A-mx-sized K-mx, eval:
     the MoR layer's output at depth-1 positions equals the sharing-off layer's to 1e-5 and differs at depth >= 2
                                   | (a) the same forward with use_cache off changes the deep positions' outputs (the
                                     cache is what substitutes); (b) is its own contrast (depth >= 2 differs)
  K4 Lattice position ids under sharing: on full-size micro-batches whose rows have different position ids, a row's
     hidden states alone equal the batch's (MX4b's check)
                                   | the batch with row 0's position ids in every row
  K5 Forcing under sharing: DepthOverride's assign mode (K-mx) and the random router's rand_override (KR-mx) set the
     depth every real position takes
                                   | the assignment rolled by one position
  K6 pretrain.py, 2 updates of K-mx and KR-mx at the smoke's micro-batches, (c) on the CPU at fp32 and (g) on the GTX
     Titan X at fp16: exit 0, finite losses and grad norms, every scheduled stream logged, a depth_shares line per
     update, 85,680 ids saved, the saved config carrying kv_sharing enable true
                                   | (c) A-mx's run beside them saves no sharing config
  K7 The evaluation path: on K6c's K-mx checkpoint, build_temporal's model carries the sharing config, and its hidden
     states on one micro-batch of each map task equal those of the model as pretrain.py builds it with the same
     weights, to 1e-5
                                   | build_temporal's model without the sharing config (the path before the fix in
                                     eo/generate/conditional.build_model)
  K9 The data are the references' (added 12 Dec, 15:34, before any K run): the arms train and are scored on this
     tree, the references on code_mx (/data/enric/rcp_mormx/p2/tree_mx, cc0936e plus P0's files), and the data path
     has changed since (MM-5B, the replay's seed, C1.4). Each tree in its own process: the training micro-batches
     0-47 and 52 spread over the run (every 1,013th), and the first two micro-batches of each eval set, hashed over
     input ids, labels, attention mask, position ids and modality ids: K-mx on this tree equals A-mx on code_mx,
     K-mx s43 A-mx s43's and KR-mx R-mx's
                                   | K-mx's micro-batch i against A-mx's i + 1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("verify_mor_mx", HERE / "verify_mor_mx.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)
REPO = V.REPO
V.ARMS.update({"k_mx": "eo_mor_mx/k_mx", "k_mx_s43": "eo_mor_mx/k_mx_s43", "kr_mx": "eo_mor_mx/kr_mx"})
record, RESULTS = V.record, V.RESULTS
SHARING = {"kv_sharing.enable": True, "kv_sharing.num_recursion": 3, "kv_sharing.sharing": "middle_cycle"}
_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------------------ helpers
def kmodel(arm: str, tiny: bool = False):
    """The arm's model as pretrain.py builds it (random init, fp32, CPU), the sharing config set as pretrain.py does."""
    cfg = V._compose(arm)
    model, pcfg = V._model(cfg, tiny=tiny)
    if pcfg.get("kv_sharing") and pcfg.kv_sharing.get("enable"):
        model.set_kv_sharing_config(pcfg)
    return model, pcfg


def set_sharing(model, on: bool) -> None:
    """Sharing on or off on the same weights: the layer's branch (cfg) and the model's cache (config.kv_sharing)."""
    from omegaconf import open_dict
    layer = V._mor_layer(model)
    if "kv_saved" not in _CACHE:
        _CACHE["kv_saved"] = model.model.config.kv_sharing
    with open_dict(layer.cfg):
        layer.cfg.kv_sharing.enable = bool(on)
    model.model.config.kv_sharing = _CACHE["kv_saved"] if on else None


def stream_batch(arm: str, stream: str, need_rows: int = 0):
    """A full-size training micro-batch of one stream (with >= need_rows rows whose position ids differ from row 0's)."""
    from eo.data import thread1_mix as TM
    ds = V._mixture(arm)
    at = np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(stream))
    for i in at[:40]:
        b = ds[int(i)]
        if not need_rows or int((b["position_ids"] != b["position_ids"][0]).any(dim=1).sum()) >= need_rows:
            return b
    raise RuntimeError(f"no {stream} micro-batch with {need_rows} differing rows in the first 40")


def hidden(model, b, **kw):
    with torch.no_grad():
        return model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           position_ids=b["position_ids"], **kw).last_hidden_state


def layer_out(model, b, **kw):
    """The MoR layer's output hidden state and depths (0-based) on b."""
    layer, got = V._mor_layer(model), {}

    def hook(_m, _i, o):
        got["h"], got["d"] = o.hidden_state.detach().clone(), o.token_expert_indices.detach().clone()
    hd = layer.register_forward_hook(hook)
    try:
        hidden(model, b, **kw)
    finally:
        hd.remove()
    return got["h"], got["d"]


# ------------------------------------------------------------------------------------------------------------- checks
def k1() -> None:
    want = set(SHARING)
    pairs = {"k_mx vs a_mx": ("k_mx", "a_mx"), "k_mx_s43 vs a_mx_s43": ("k_mx_s43", "a_mx_s43"),
             "kr_mx vs r_mx": ("kr_mx", "r_mx")}
    diffs, vals = {}, {}
    for name, (x, y) in pairs.items():
        cx = V._loaded(V.ARMS[x])
        diffs[name] = sorted(V._diff_keys(cx, V._loaded(V.ARMS[y])))
        fx = V._flat(cx)
        vals[name] = {k: fx.get(k) for k in SHARING}
    ok = all(set(d) == want for d in diffs.values()) and all(v == SHARING for v in vals.values())
    record("K1 the sharing arms differ from their parents in exactly the three kv_sharing keys", ok,
           f"diffs {diffs}; values {vals}")
    ctl = sorted(V._diff_keys(V._loaded(V.ARMS["k_mx"]), V._loaded(V.ARMS["a_mx_s43"])))
    record("K1 control: K-mx against A-mx s43 is flagged", set(ctl) != want, f"keys {ctl}")


def k2() -> None:
    t0 = time.time()
    model, _ = kmodel("k_mx")
    model.eval()
    layer = V._mor_layer(model)
    res, ctl = {}, {}
    for s in ("single", "temporal"):
        b = stream_batch("a_mx", s)
        B, L = b["input_ids"].shape
        for on, out in ((True, res), (False, ctl)):
            set_sharing(model, on)
            shapes = []
            hds = [blk[0].register_forward_pre_hook(lambda _m, a, sh=shapes: sh.append(tuple(a[0].shape[:2])))
                   for blk in layer.block_list]
            try:
                hidden(model, b)
            finally:
                for h in hds:
                    h.remove()
            out[s] = {"BxL": (B, L), "per_pass": shapes}
    set_sharing(model, True)
    ok = all(len(v["per_pass"]) == 3 and all(sh == v["BxL"] for sh in v["per_pass"]) for v in res.values())
    record("K2 under sharing the shared block receives every position at passes 1-3", ok,
           f"{res}; {time.time() - t0:.0f} s")
    cok = all(len(v["per_pass"]) == 3 and all(sh[1] < v["BxL"][1] for sh in v["per_pass"][1:]) for v in ctl.values())
    record("K2 control: sharing off on the same weights passes fewer positions at passes 2-3", cok, f"{ctl}")


def k3() -> None:
    t0 = time.time()
    from model.kv_caches import cache_utils as RC
    # (a) the cache in a training forward, tiny width, real ids
    model, pcfg = kmodel("k_mx", tiny=True)
    model.train()
    b = stream_batch("a_mx", "single")
    b = {k: v[:2, :256] for k, v in b.items()}
    seen = {}
    orig = RC.RecursiveDynamicCache.update

    def upd(self, k, v, layer_idx, cache_kwargs=None):
        out = orig(self, k, v, layer_idx, cache_kwargs)
        seen[layer_idx] = (k.detach().clone(), v.detach().clone(), out[0].detach().clone(), out[1].detach().clone())
        return out
    RC.RecursiveDynamicCache.update = upd
    try:
        with torch.no_grad():
            model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], position_ids=b["position_ids"],
                  labels=b["labels"])
    finally:
        RC.RecursiveDynamicCache.update = orig
    base = 3                                                     # (11 - 2) // 3, the block's layers
    deep = [i for i in range(base + 1, 3 * base + 1)]
    eq_pass1 = {i: bool(torch.equal(seen[i][2], seen[1 + (i - 1) % base][0]) and
                        torch.equal(seen[i][3], seen[1 + (i - 1) % base][1])) for i in deep if i in seen}
    differs_fresh = {i: float((seen[i][2] - seen[i][0]).abs().max()) for i in deep if i in seen}
    ok_a = len(eq_pass1) == len(deep) and all(eq_pass1.values()) and all(v > 1e-6 for v in differs_fresh.values())
    record("K3a in a training forward the block's layers at passes 2-3 receive their slot's pass-1 keys and values",
           ok_a, f"layers {deep}: equal to pass 1 {eq_pass1}; max |fresh - received| {differs_fresh}; "
                 f"cache updates at {sorted(seen)}")
    # (b) depth-1 positions unchanged by sharing, deep ones changed; and the control: use_cache off
    model, _ = kmodel("k_mx")
    model.eval()
    bb = stream_batch("a_mx", "single")
    real = bb["attention_mask"].bool()
    h_on, d_on = layer_out(model, bb)
    h_nc, d_nc = layer_out(model, bb, use_cache=False)
    set_sharing(model, False)
    h_off, d_off = layer_out(model, bb)
    set_sharing(model, True)
    same_d = bool(torch.equal(d_on, d_off) and torch.equal(d_on, d_nc))
    m1, m23 = real & (d_on == 0), real & (d_on >= 1)
    gap1 = float((h_on - h_off).abs().amax(-1)[m1].max())
    gap23 = float((h_on - h_off).abs().amax(-1)[m23].max())
    nc23 = float((h_on - h_nc).abs().amax(-1)[m23].max())
    nc1 = float((h_on - h_nc).abs().amax(-1)[m1].max())
    record("K3b sharing changes only the positions that go deep", same_d and gap1 <= 1e-5 and gap23 > 1e-3,
           f"A-mx-sized K-mx, eval, a single micro-batch {tuple(bb['input_ids'].shape)}: same depths {same_d}; "
           f"depth-1 positions {int(m1.sum())} max |on - off| {gap1:.2e}; depth >= 2 positions {int(m23.sum())} max "
           f"{gap23:.3e}")
    record("K3 control: with use_cache off (no cache to substitute) the deep positions' outputs change", nc23 > 1e-3,
           f"max |cache - no cache| at depth >= 2 {nc23:.3e}, at depth 1 {nc1:.2e}; {time.time() - t0:.0f} s")


def k4() -> None:
    t0 = time.time()
    model, _ = kmodel("k_mx")
    model.eval()
    res, ctl = {}, {}
    for s in ("single", "temporal"):
        b = stream_batch("a_mx", s, need_rows=2)
        rows = [int(r) for r in torch.nonzero((b["position_ids"] != b["position_ids"][0]).any(dim=1)).flatten()[:3]]

        def gap(batch):
            hb = hidden(model, batch)
            g = 0.0
            for r in rows:
                one = {k: v[r:r + 1] for k, v in b.items()}
                n = int(one["attention_mask"].sum())
                h1 = hidden(model, {k: v[:, :n] for k, v in one.items()})
                g = max(g, float((hb[r, :n] - h1[0]).abs().max()))
            return g
        res[s] = (gap(b), tuple(b["input_ids"].shape), rows)
        bad = dict(b)
        bad["position_ids"] = b["position_ids"][:1].expand_as(b["position_ids"]).clone()
        ctl[s] = gap(bad)
    record("K4 lattice position ids under sharing: a row alone equals the batch", all(v[0] <= 1e-4 for v in res.values()),
           f"max |dh| {res}; {time.time() - t0:.0f} s")
    record("K4 control: row 0's position ids for every row", all(v > 1e-2 for v in ctl.values()), f"max |dh| {ctl}")


def k5() -> None:
    t0 = time.time()
    from eo.eval import teacher_forced as TF
    out = {}
    for arm in ("k_mx", "kr_mx"):
        model, _ = kmodel(arm)
        model.eval()
        layer = V._mor_layer(model)
        b = stream_batch("a_mx", "single")   # the arms share A-mx's data (K1)
        B, L = b["input_ids"].shape
        real = b["attention_mask"].bool()
        g = torch.Generator().manual_seed(7)
        asg = torch.randint(1, 4, (B, L), generator=g)
        if hasattr(layer, "mor_router"):
            ov = TF.install_override(model, "assign")
            ov.set_assignment(asg)
        else:
            def over(r, a=asg):
                o = r.clone() * 0.5
                return o.scatter_(-1, (a - 1).unsqueeze(-1).to(o.device), 0.9)
            layer.rand_override = over
        _, d = layer_out(model, b)
        d = d + 1
        out[arm] = (bool(torch.equal(d[real], asg[real])), bool(torch.equal(d[real], torch.roll(asg, 1, 1)[real])),
                    int(real.sum()))
    record("K5 forcing sets the depth taken under sharing (assign mode; rand_override)",
           all(v[0] for v in out.values()), f"(equal, equal to rolled, real positions): {out}; {time.time() - t0:.0f} s")
    record("K5 control: the assignment rolled by one is not what is taken", not any(v[1] for v in out.values()),
           f"{out}")


K6_ARMS = ("k_mx", "kr_mx")


def _k6(tag: str, device: str, precision: str, arms) -> dict:
    runs = {}
    for arm in arms:
        rel = f"mor_mx/gate_kv/{tag}_{arm}"
        d = V._save_dir() / "pretrain" / rel
        if d.exists():
            shutil.rmtree(d)
        t0 = time.time()
        r, d = V._pretrain(rel, V.ARMS[arm], V.RUN_SMOKE + [f"precision={precision}"], device=device)
        runs[arm] = {"rc": r.returncode, "dir": d, "s": time.time() - t0,
                     "tail": "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])}
        print(f"  {tag} {arm}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
    return runs


def _sharing_saved(d: Path):
    p = d / "checkpoint-2" / "config.json"
    return json.loads(p.read_text()).get("kv_sharing") if p.is_file() else "<no checkpoint-2>"


def _check_k6(tag: str, runs: dict, precision: str) -> None:
    V._check_runs(tag, {a: r for a, r in runs.items() if a in K6_ARMS}, precision)
    RESULTS[-1]["check"] = RESULTS[-1]["check"].replace("MX4", "K6")
    bal = {a: [x.get("balancing_loss") for x in V._log_lines(runs[a]["dir"])] for a in K6_ARMS if runs[a]["rc"] == 0}
    sv = {a: _sharing_saved(runs[a]["dir"]) for a in runs}
    ok = all(isinstance(sv[a], dict) and sv[a].get("enable") is True and sv[a].get("num_recursion") == 3
             and sv[a].get("sharing") == "middle_cycle" for a in K6_ARMS) and \
        bal.get("k_mx") and 0.5 < float(bal["k_mx"][0]) < 2.0
    record(f"K6{tag[0]} the runs saved the sharing config; K-mx's balancing term is near 1 at update 1", bool(ok),
           f"saved kv_sharing {sv}; balancing_loss {bal}")
    if "a_mx" in runs:
        record(f"K6{tag[0]} control: A-mx's run beside them saves no sharing config", not sv["a_mx"],
               f"A-mx's saved kv_sharing: {sv['a_mx']!r}")


def k6c() -> None:
    runs = _k6("cpu", "cpu", "fp32", K6_ARMS + ("a_mx",))
    _CACHE["k6c"] = runs
    _check_k6("cpu", runs, "fp32")


def k6g(expect: str) -> None:
    _check_k6("gpu", _k6("gpu", V._gpu_index(expect), "fp16", K6_ARMS), "fp16")


def k7() -> None:
    t0 = time.time()
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from eo.scripts.eval_forgetting import build_temporal
    from eo.finetune.init import strict_load
    from eo.data import thread1_mix as TM
    from verify_mor_mx_eval import compose_cfg
    ck = V._save_dir() / "pretrain" / "mor_mx/gate_kv/cpu_k_mx" / "checkpoint-2"
    if not ck.is_dir():
        raise SystemExit(f"K7 needs K6c's K-mx checkpoint {ck}")
    ev, cfg_e, loaded = build_temporal("eo_mor_mx/k_mx", str(ck), device="cpu")
    tr, _ = kmodel("k_mx")
    strict_load(tr, ck)
    ev.eval(), tr.eval()
    carries = ev.model.config.kv_sharing
    sets = TM.build_eval(compose_cfg("eo_mor_mx/k_mx", ["thread1.replay.record=null"]))
    gaps, ctl = {}, {}
    for s in ("pastis", "cloudsen12", "kurosiwo"):
        b = {k: sets[s][0][k] for k in ("input_ids", "attention_mask", "position_ids")}
        b = {k: v[:4] for k, v in b.items()}
        he = hidden(ev, b)
        gaps[s] = float((he - hidden(tr, b)).abs().max())
        saved, ev.model.config.kv_sharing = ev.model.config.kv_sharing, None
        ctl[s] = float((hidden(ev, b) - he).abs().max())
        ev.model.config.kv_sharing = saved
    ok = isinstance(carries, dict) and carries.get("enable") is True and all(v <= 1e-5 for v in gaps.values())
    record("K7 the evaluation path scores K-mx with the sharing cache, as trained", ok,
           f"build_temporal's config.kv_sharing {carries}; max |eval - training build| {gaps} (4 rows of each set's "
           f"first micro-batch); loaded {loaded.get('load')}; {time.time() - t0:.0f} s")
    record("K7 control: build_temporal's model without the sharing config differs", all(v > 1e-4 for v in ctl.values()),
           f"max |no config - config| {ctl}")


TREE_MX = "/data/enric/rcp_mormx/p2/tree_mx"
_DUMP = r"""
import hashlib, json, os, sys
tree, conf, out = sys.argv[1:4]
sys.path[:0] = [tree, tree + "/eo/scripts"]
os.chdir(tree)
from util.env import load_dotenv
load_dotenv()
os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
import numpy as np, torch
from eo.data import thread1_mix as TM
from verify_mor_mx_eval import compose_cfg
KEYS = ("input_ids", "labels", "attention_mask", "position_ids", "modality_ids")
def h(b):
    m = hashlib.sha256()
    for k in KEYS:
        t = torch.as_tensor(b[k]).long().contiguous()
        m.update(k.encode()); m.update(str(tuple(t.shape)).encode()); m.update(t.numpy().tobytes())
    return m.hexdigest()
ds = TM.build_train(TM.compose(conf, []))
n = len(ds)
idx = list(range(48)) + list(range(1013, n, 1013))[:52]
train = {int(i): h(ds[int(i)]) for i in idx}
ev = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
evh = {k: [h(v[0]), h(v[1])] for k, v in ev.items()}
json.dump({"tree": tree, "conf": conf, "n": n, "train": train, "eval": evh}, open(out, "w"))
print("dumped", conf, "from", tree, n, "micro-batches", flush=True)
"""


def _dump(tree: str, conf: str, tag: str) -> dict:
    import subprocess
    out = V.TMP / f"k9_{tag}.json"
    f = V.TMP / "k9_dump.py"
    f.write_text(_DUMP)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="")
    r = subprocess.run([sys.executable, str(f), tree, conf, str(out)], env=env, capture_output=True, text=True,
                       timeout=7200)
    if r.returncode != 0:
        raise SystemExit(f"K9 dump {tag} failed: {(r.stdout + r.stderr)[-2000:]}")
    return json.loads(out.read_text())


def k9() -> None:
    t0 = time.time()
    pairs = {"k_mx": "a_mx", "k_mx_s43": "a_mx_s43", "kr_mx": "r_mx"}
    res, ctl = {}, None
    for k, ref in pairs.items():
        new = _dump(str(REPO), V.ARMS[k], f"new_{k}")
        old = _dump(TREE_MX, V.ARMS[ref], f"old_{ref}")
        res[k] = {"n": (new["n"], old["n"]), "train_equal": new["train"] == old["train"],
                  "train_compared": len(new["train"]), "eval_equal": new["eval"] == old["eval"],
                  "eval_sets": sorted(new["eval"])}
        if k == "k_mx":
            ctl = sum(new["train"][str(i)] == old["train"].get(str(i + 1)) for i in range(47))
    ok = all(v["train_equal"] and v["eval_equal"] and v["n"][0] == v["n"][1] for v in res.values())
    record("K9 the sharing arms' micro-batches on this tree equal their references' on code_mx", ok,
           f"{res}; {time.time() - t0:.0f} s")
    record("K9 control: K-mx's micro-batch i against A-mx's i + 1", ctl == 0, f"{ctl} of 47 equal")


CHECKS = {"K1": k1, "K2": k2, "K3": k3, "K4": k4, "K5": k5, "K6c": k6c, "K7": k7, "K9": k9}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(CHECKS))
    ap.add_argument("--expect-gpu", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    V._env()
    t0 = time.time()
    for name in a.only.split(","):
        if name == "K6g":
            if not a.expect_gpu:
                raise SystemExit("K6g needs --expect-gpu")
            k6g(a.expect_gpu)
        else:
            CHECKS[name]()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"results": RESULTS, "seconds": round(time.time() - t0),
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    n = sum(r["ok"] for r in RESULTS)
    print(f"\n{n} of {len(RESULTS)} checks pass ({time.time() - t0:.0f} s)")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
