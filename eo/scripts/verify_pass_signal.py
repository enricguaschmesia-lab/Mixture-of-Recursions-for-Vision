#!/usr/bin/env python
"""Gate for router-passemb (MoR router inputs, 2026-12-15; router-ideas idea 5): mor.token.pass_signal adaln, a learned
per-(pass, layer) modulation of the shared recursion block (model/mor_model/token_choice_router.py, the table
eo_pass_adalayernorm; model/base_model/modeling_llama.py, the 4 multiplies), arms eo_mor_mx/u2pe_mx, ape_mx, rpe_mx.
`.venv`, CPU, fp32 unless said. Every check ships with a deliberately broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_pass_signal.py --out <dir>/gate.json [--only PS1,PS2,...]

Models are the arms' own (verify_mor_mx._model) at a tiny width (hidden 32, the full 85,680 ids) for PS1-PS3 and PS5,
at full width for PS4. Batches: the first PASTIS and the first single-stream micro-batch of A-mx's mixture under the CPU
smoke's overrides, 2 rows, cut to 640 positions (PASTIS its last 640, where its labelled map cells are; the single
stream its first), cached in TMP/batches.pt, so HEAD's tree reads the same tensors. Every training term must be finite.

  PS1 Feature off, bit for bit against HEAD (BASE_COMMIT, exported by git archive; this script runs there with
      --dump). A-mx, R-mx (seeded draw), U2-mx (its table, keyed) and K-mx (KV sharing), each built at seed 0 in both
      trees: equal state dicts; equal eval logits; equal training loss, balancing and z terms; equal gradients of every
      parameter after one backward of loss + 0.1 B + 0.001 Z; on both batches
                                     | ape_mx with A-mx's weights and delta = 0.01 N(0,1): eval logits differ from HEAD's
  PS2 On at init, the same model. U2-PE, A-PE, R-PE with their base arm's weights (load: missing = the table only) and
      delta = 0: eval logits, training terms and every shared parameter's gradient equal the base arm's bit for bit; the
      table's gradient is nonzero in each pass that ran; eval logits also bit-equal under CPU bf16 autocast (the dtype
      promotion of the fp32 table against bf16 activations)
                                     | delta = 0.01 N(0,1): eval logits differ
  PS3 The pass index reaches the block. (a) With every (pass, layer) row distinct, each shared layer's call receives
      exactly 1 + delta[pass, layer] of the pass it runs in, every pass runs, 3 calls a pass. (b) Perturbing row k only
      changes the MoR layer's output at exactly the positions routed to depth >= k + 1 (R-PE, seeded draw; A-PE, its
      router): bit-equal at depth <= k, changed at >= 99% of depth > k, for k = 0, 1, 2
                                     | (a) read against the rows of the next pass: no match
                                     | (b) an index-blind lookup (every pass reads row 0): perturbing row 2 changes nothing
  PS4 Train and eval paths agree (full width). U2-PE and R-PE with delta random, saved as checkpoint-1
      (pytorch_model.bin); eval_forgetting.build_temporal's strict load restores the table bit for bit;
      verify_mor_mx_eval's A (E1 through teacher_forced.run_pass against a hand CE) and B (MoRTrainer.evaluate on the 9
      eval sets against a hand CE), each with its own control
                                     | the same checkpoint built as U2-mx (no pass signal): strict load refuses it
  PS5 The optimizer. MoRTrainer's decay names leave the table out (no weight decay, as the norm gains), and a q_proj
      weight in; create_optimizer puts the table in the weight-decay-0 group
                                     | the same tensor under a name without "layernorm" is decayed
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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

BASE_COMMIT = "04651f3fca704dc41487170537187c5706517e0b"     # the branch's base (HEAD when the code was written)
TMP = Path("/data/enric/tmp/mor_router_inputs/router-passemb")
L_CUT = 640
OFF_ARMS = ("a_mx", "r_mx", "u2_mx", "k_mx")
PE = {"u2pe_mx": "u2_mx", "ape_mx": "a_mx", "rpe_mx": "r_mx"}
KEY = "model.layers.1.eo_pass_adalayernorm"
RESULTS = []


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


# ------------------------------------------------------------------------------------------------------------ helpers
def batches():
    p = TMP / "batches.pt"
    if not p.exists():
        import verify_mor_mx as V
        from verify_mor_mx_eval import head
        from eo.data import thread1_mix as TM
        ds = V._mixture("a_mx", V.SMOKE)
        out = []
        for s in ("pastis", "single"):
            i = int(np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(s))[0])
            mb = head(ds[i], 2)
            cut = slice(-L_CUT, None) if s == "pastis" else slice(0, L_CUT)     # PASTIS's labels are its map cells, last
            mb = {k: v[:, cut].contiguous() for k, v in mb.items()}
            assert int((mb["labels"] != -100).sum()) > 100, (s, int((mb["labels"] != -100).sum()))
            out.append((s, mb))
        TMP.mkdir(parents=True, exist_ok=True)
        torch.save(out, p)
    return torch.load(p, weights_only=False)


def build(arm, tiny=True, seed=0):
    import verify_mor_mx as V
    return V._model(V._compose(f"eo_mor_mx/{arm}"), tiny=tiny, seed=seed)[0]


def mor_layer(m):
    import verify_mor_mx as V
    return V._mor_layer(m)


def inputs(mb):
    return {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}


def _key(m, mb, train):
    L = mor_layer(m)
    if getattr(L, "eo_table", None) is not None:
        from eo.train import depth_table as DT
        L.eo_table_slot = DT.slot_key_for(L.eo_table, mb, mb["modality_ids"])
        L.eo_table_seed = DT.draw_seed(L.eo_table["seed"], "train" if train else "eval", 0, 0)


def logits(m, mb, autocast=None):
    m.eval()
    torch.manual_seed(1234)
    _key(m, mb, False)
    with torch.no_grad(), torch.autocast("cpu", dtype=autocast, enabled=autocast is not None):
        return m(**inputs(mb)).logits.float()


def train_probe(m, mb):
    """(loss, balancing, z) and every parameter's gradient after one backward of loss + 0.1 B + 0.001 Z."""
    m.train()
    m.zero_grad(set_to_none=True)
    torch.manual_seed(1234)
    _key(m, mb, True)
    out = m(**inputs(mb), labels=mb["labels"])
    terms = [out.loss, out.balancing_loss, out.router_z_loss]
    terms = [t if t is not None else torch.zeros(()) for t in terms]
    (terms[0] + 0.1 * terms[1] + 0.001 * terms[2]).backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    m.eval()
    return [t.detach() for t in terms], grads


def probe(arms, tiny=True):
    out = {}
    for arm in arms:
        m = build(arm, tiny=tiny)
        rec = {"state": {k: v.clone() for k, v in m.state_dict().items()}}
        for s, mb in batches():
            rec[s] = {"logits": logits(m, mb)}
            rec[s]["terms"], rec[s]["grads"] = train_probe(m, mb)
        out[arm] = rec
    return out


def eq_dicts(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ================================================================================================================ PS1
def head_tree() -> Path:
    t = TMP / f"head_tree_{BASE_COMMIT[:7]}"
    if not (t / "pretrain.py").exists():
        shutil.rmtree(t, ignore_errors=True)
        t.mkdir(parents=True)
        subprocess.run(f"git archive {BASE_COMMIT} | tar -x -C {t}", shell=True, check=True, cwd=str(REPO))
    shutil.copy(__file__, t / "eo/scripts/verify_pass_signal.py")
    return t


@guarded
def ps1():
    t = head_tree()
    dump = TMP / "head_dump.pt"
    batches()                                                     # cached before the HEAD process reads them
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(t / "eo/scripts/verify_pass_signal.py"), "--dump", str(dump)], cwd=str(t),
                       env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"HEAD dump failed: {r.stderr[-2000:]}")
    ref = torch.load(dump, weights_only=False)
    files = ref.pop("_files")
    here = (REPO / "model/mor_model/token_choice_router.py").read_text()
    head_src = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:model/mor_model/token_choice_router.py"],
                                       cwd=str(REPO), text=True)
    mine = probe(OFF_ARMS)
    for arm in OFF_ARMS:
        a, b = mine[arm], ref[arm]
        d = {"state_dict_equal": eq_dicts(a["state"], b["state"])}
        for s, _ in batches():
            d[f"{s}_logits_equal"] = torch.equal(a[s]["logits"], b[s]["logits"])
            d[f"{s}_terms_equal"] = all(torch.equal(x, y) for x, y in zip(a[s]["terms"], b[s]["terms"]))
            d[f"{s}_grads_equal"] = eq_dicts(a[s]["grads"], b[s]["grads"])
            d[f"{s}_n_grads"] = len(a[s]["grads"])
            d[f"{s}_terms"] = [float(x) for x in a[s]["terms"]]
        ok = (all(v for k, v in d.items() if k.endswith("_equal")) and all(d[f"{s}_n_grads"] > 0 for s, _ in batches())
              and all(np.isfinite(d[f"{s}_terms"]).all() for s, _ in batches()))
        record(f"PS1_off_bitwise_{arm}", ok, d)
    record("PS1_head_tree", here != head_src and all(str(t) in f for f in files),
           {"head_router_differs_from_this_tree": here != head_src, "head_modules": files})
    pe = build("ape_mx")
    base = build("a_mx")
    pe.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        mor_layer(pe).eo_pass_adalayernorm.copy_(0.01 * torch.randn(mor_layer(pe).eo_pass_adalayernorm.shape, generator=g))
    s, mb = batches()[0]
    dd = float((logits(pe, mb) - ref["a_mx"][s]["logits"]).abs().max())
    record("PS1_off_bitwise_a_mx", dd > 1e-5, {"ape_delta_0.01_vs_head_A_max_abs_logits": dd}, control=True)


def dump(path):
    import model.mor_model.token_choice_router as T
    import model.base_model.modeling_llama as B
    out = probe(OFF_ARMS)
    out["_files"] = [T.__file__, B.__file__]
    torch.save(out, path)


# ================================================================================================================ PS2
def pe_from_base(pe_arm, tiny=True, seed=0):
    base = build(PE[pe_arm], tiny=tiny, seed=seed)
    pe = build(pe_arm, tiny=tiny, seed=seed)
    missing, unexpected = pe.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        mor_layer(pe).eo_pass_adalayernorm.zero_()
    return pe, base, list(missing), list(unexpected)


@guarded
def ps2():
    for pe_arm, base_arm in PE.items():
        pe, base, missing, unexpected = pe_from_base(pe_arm)
        d = {"load_missing": missing, "load_unexpected": unexpected,
             "table_shape": list(mor_layer(pe).eo_pass_adalayernorm.shape)}
        ok = missing == [KEY] and not unexpected
        for s, mb in batches():
            la, lb = logits(pe, mb), logits(base, mb)
            ta, ga = train_probe(pe, mb)
            tb, gb = train_probe(base, mb)
            tg = ga.pop(KEY, None)
            d[f"{s}_logits_equal"] = torch.equal(la, lb)
            d[f"{s}_terms_equal"] = all(torch.equal(x, y) for x, y in zip(ta, tb))
            d[f"{s}_terms"] = [float(x) for x in ta]
            d[f"{s}_shared_grads_equal"] = eq_dicts(ga, gb)
            ran = sorted({int(k) for k in range(3) if tg is not None and tg[k].abs().sum() > 0})
            d[f"{s}_table_grad_nonzero_passes"] = ran
            d[f"{s}_bf16_logits_equal"] = torch.equal(logits(pe, mb, torch.bfloat16), logits(base, mb, torch.bfloat16))
            ok &= (d[f"{s}_logits_equal"] and d[f"{s}_terms_equal"] and d[f"{s}_shared_grads_equal"]
                   and d[f"{s}_bf16_logits_equal"] and len(ran) >= 2 and np.isfinite(d[f"{s}_terms"]).all())
        record(f"PS2_init_identity_{pe_arm}", ok, d)
        with torch.no_grad():
            g = torch.Generator().manual_seed(7)
            mor_layer(pe).eo_pass_adalayernorm.copy_(0.01 * torch.randn(mor_layer(pe).eo_pass_adalayernorm.shape, generator=g))
        s, mb = batches()[0]
        dd = float((logits(pe, mb) - logits(base, mb)).abs().max())
        record(f"PS2_init_identity_{pe_arm}", dd > 1e-5, {"delta_0.01_max_abs_logits": dd}, control=True)


# ================================================================================================================ PS3
def randomise(m, scale=0.1, seed=7):
    L = mor_layer(m)
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        L.eo_pass_adalayernorm.copy_(scale * torch.randn(L.eo_pass_adalayernorm.shape, generator=g))
    return L


@guarded
def ps3a():
    m = build("rpe_mx")
    L = randomise(m)
    where = {id(blk): (k, j) for k, block in enumerate(L.block_list) for j, blk in enumerate(block)}
    calls, hooks = [], []
    for block in L.block_list:
        for blk in block:
            hooks.append(blk.register_forward_pre_hook(
                lambda mod, a, kw: calls.append((where[id(mod)], kw.get("eo_pass_mod"))), with_kwargs=True))
    _, mb = batches()[1]
    logits(m, mb)
    for h in hooks:
        h.remove()
    T = L.eo_pass_adalayernorm.detach()
    match = [c[1] is not None and torch.equal(c[1], 1.0 + T[c[0][0], c[0][1]]) for c in calls]
    shifted = [c[1] is not None and torch.equal(c[1], 1.0 + T[(c[0][0] + 1) % 3, c[0][1]]) for c in calls]
    per_pass = [sum(1 for c in calls if c[0][0] == k) for k in range(3)]
    record("PS3a_pass_row_reaches_layer", all(match) and per_pass == [3, 3, 3],
           {"calls": len(calls), "per_pass": per_pass, "all_match": all(match)})
    record("PS3a_pass_row_reaches_layer", not all(shifted), {"read_against_next_pass_rows_all_match": all(shifted)},
           control=True)


def mor_out(m, mb):
    L = mor_layer(m)
    st = {}
    h = L.register_forward_hook(lambda _m, _i, o: st.update(h=o.hidden_state.detach().clone(),
                                                             d=o.token_expert_indices.detach().clone()))
    logits(m, mb)
    h.remove()
    return st["h"], st["d"]


@guarded
def ps3b():
    for arm in ("rpe_mx", "ape_mx"):
        m = build(arm)
        L = randomise(m)
        _, mb = batches()[1]
        h0, d0 = mor_out(m, mb)
        real = mb["attention_mask"].bool()
        det = {"depth_counts": [int(((d0 == k) & real).sum()) for k in range(3)]}
        ok = all(c > 0 for c in det["depth_counts"])
        for k in range(3):
            keep = L.eo_pass_adalayernorm.detach().clone()
            with torch.no_grad():
                L.eo_pass_adalayernorm[k] += 0.05 * torch.randn(L.eo_pass_adalayernorm[k].shape,
                                                                generator=torch.Generator().manual_seed(11 + k))
            h1, d1 = mor_out(m, mb)
            with torch.no_grad():
                L.eo_pass_adalayernorm.copy_(keep)
            moved = (h1 - h0).abs().amax(-1) > 0
            shallow, deep = (d0 < k) & real, (d0 >= k) & real
            e = {"same_depths": torch.equal(d0, d1), "moved_at_depth_le_k": int((moved & shallow).sum()),
                 "share_moved_at_depth_gt_k": float((moved & deep).sum()) / max(int(deep.sum()), 1)}
            det[f"row{k}"] = e
            ok &= e["same_depths"] and e["moved_at_depth_le_k"] == 0 and e["share_moved_at_depth_gt_k"] >= 0.99
        record(f"PS3b_row_k_moves_only_depth_gt_k_{arm}", ok, det)
    # control: an index-blind lookup (every pass reads row 0)
    m = build("rpe_mx")
    L = randomise(m)
    orig = L._eo_pass_kwargs
    L._eo_pass_kwargs = lambda index, j: orig(0, j)
    _, mb = batches()[1]
    h0, d0 = mor_out(m, mb)
    with torch.no_grad():
        L.eo_pass_adalayernorm[2] += 0.05
    h1, _ = mor_out(m, mb)
    deep = (d0 >= 2) & mb["attention_mask"].bool()
    share = float(((h1 - h0).abs().amax(-1) > 0)[deep].float().mean())
    record("PS3b_row_k_moves_only_depth_gt_k_rpe_mx", share < 0.99, {"index_blind_share_moved_row2": share},
           control=True)


# ================================================================================================================ PS4
@guarded
def ps4():
    import verify_mor_mx_eval as E
    from eo.data import thread1_mix as TM
    from eo.scripts.eval_forgetting import build_temporal
    models, mcfgs = {}, {}
    for tag, arm in (("U2", "u2pe_mx"), ("R", "rpe_mx")):
        m = build(arm, tiny=False)
        L = randomise(m, scale=0.05, seed=3)
        ck = TMP / f"ps4_{arm}" / "checkpoint-1"
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), ck / "pytorch_model.bin")
        m.config.save_pretrained(ck)
        saved = L.eo_pass_adalayernorm.detach().clone()
        del m
        mm, _, loaded = build_temporal(f"eo_mor_mx/{arm}", ck, device="cpu")
        got = mor_layer(mm).eo_pass_adalayernorm.detach()
        record(f"PS4_strict_load_{arm}", torch.equal(got, saved), {"load": str(loaded["load"]),
                                                                   "table_abs_mean": float(got.abs().mean())})
        try:
            build_temporal(f"eo_mor_mx/{PE[arm]}", ck, device="cpu")
            refused = False
        except RuntimeError as e:
            refused = "unexpected" in str(e)
        record(f"PS4_strict_load_{arm}", refused, {"built_without_pass_signal_refused": refused}, control=True)
        models[tag], mcfgs[tag] = mm, E.compose_cfg(f"eo_mor_mx/{arm}", E.SMOKE)
    E.check_A(models, mcfgs)
    sets = TM.build_eval(next(iter(mcfgs.values())))
    E.check_B(models, mcfgs, sets)
    for r in E.RESULTS:
        RESULTS.append(dict(r, check="PS4_" + r["check"]))
    print(json.dumps([{k: r[k] for k in ("check", "ok")} for r in E.RESULTS]), flush=True)


# ================================================================================================================ PS5
@guarded
def ps5():
    from transformers import TrainingArguments
    from util.trainer_pt import MoRTrainer
    import verify_mor_mx as V
    m = build("u2pe_mx")
    cfg = V._compose("eo_mor_mx/u2pe_mx")
    args = TrainingArguments(output_dir=str(TMP / "ps5_trainer"), per_device_train_batch_size=1, report_to=[],
                             use_cpu=True, weight_decay=0.1, remove_unused_columns=False)
    tr = MoRTrainer(model=m, args=args, train_dataset=None, eval_dataset=None, cfg=cfg)
    names = set(tr.get_decay_parameter_names(m))
    opt = tr.create_optimizer()
    T = mor_layer(m).eo_pass_adalayernorm
    grp = [g["weight_decay"] for g in opt.param_groups if any(p is T for p in g["params"])]
    q = next(n for n, _ in m.named_parameters() if n.endswith("self_attn.q_proj.weight"))
    record("PS5_no_weight_decay_on_table", KEY not in names and q in names and grp == [0.0],
           {"table_in_decay_names": KEY in names, "q_proj": q, "q_proj_in_decay_names": q in names, "table_group_wd": grp})

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eo_pass_gain = torch.nn.Parameter(torch.zeros(3))
    record("PS5_no_weight_decay_on_table", "eo_pass_gain" in set(tr.get_decay_parameter_names(Probe())),
           {"renamed_tensor_decayed": "eo_pass_gain" in set(tr.get_decay_parameter_names(Probe()))}, control=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="PS1,PS2,PS3a,PS3b,PS5,PS4")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dump", type=Path, help="internal: run in HEAD's export, write the PS1 reference")
    a = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("CPU only: run with CUDA_VISIBLE_DEVICES=")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    if a.dump:
        return dump(a.dump)
    t0 = time.time()
    only = a.only.split(",")
    for name, fn in (("PS1", ps1), ("PS2", ps2), ("PS3a", ps3a), ("PS3b", ps3b), ("PS5", ps5), ("PS4", ps4)):
        if name in only:
            fn()
    ok = bool(RESULTS) and all(r["ok"] for r in RESULTS)
    summary = {"ok": ok, "checks": only, "n_checks": sum(not r["control"] for r in RESULTS),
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
