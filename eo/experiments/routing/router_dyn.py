#!/usr/bin/env python
"""router-dyn (15 Dec 2026): does how the prediction moves between passes say which tokens a third pass helps?

router-ideas' idea 3: a second depth decision after pass 2, from KL(p2 || p1), and the stop-at-1 decision after pass 1,
from KL(p1 || p0), with the head restricted to the target modality's codebook slot (fixed by the layout, so legal).
Rules, bars and controls were written before any number in
/data/enric/reports/paper_c/mor_router_inputs/notes/router-dyn.md (sections 1-3, 15 Dec 18:38, amendment 18:40).

    capture (.venv, one GPU, from the frozen tree tree_mxg): --model R42|R43 --set e1|pastis [--smoke N]
            router-info's rows and batches; every position forced to depth 0 (the MoR layer returns its input), and to
            depths 1 and 2 under gate seeds 0 and 1. Per scored token: the slot-restricted exit statistics (entropy,
            top-1 probability, top-2 gap, label CE), KL(p1||p0) and KL(p2||p1) per gate seed, top-1 changes, the full-
            vocabulary CE (check D3 against router-info's), and ||h1-x0||/||x0||, ||h2-h1||/||h1||, cos(h2-h1, h1-x0).
    fit     (a2seg env, CPU): the training-free rule, its controls (C4r shuffled, C5r planted with a misaligned
            control, C6 random features), descriptions (same-draw, within-modality, halves), and the fitted set FD
            (router-info's F2p plus the dynamics, by its gradient boosting), all with router-info's value measure.
    report  the table.

Imports router_info.py (rows, folds, value, bootstrap, feature blocks). Outputs: .../runs/router-dyn/<model>_<set>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import router_info as RI  # noqa: E402

TREE = RI.TREE
OUT = Path(os.environ.get("ROUTER_DYN_OUT", "/data/enric/reports/paper_c/mor_router_inputs/runs/router-dyn"))
RI_OUT = Path(os.environ.get("ROUTER_INFO_OUT", "/data/enric/reports/paper_c/mor_router_inputs/runs/router-info"))
PASSES = [(0, None), (1, 0), (2, 0), (1, 1), (2, 1)]          # (depth, gate seed); depth 0 is gate-free
SEED_HALVES, SEED_CTRL = 20261217, 20261218
EXIT_STATS = ("ent", "top1p", "gap", "labce", "arg")


def pname(d, s):
    return "d0" if d == 0 else f"d{d}_s{s}"


# ============================================================================================ capture (GPU, .venv)

def cmd_capture(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.data import eo_vocab_nc as V
    from eo.data import map_vocab_c as MV

    run_dir, conf, kind = RI.MODELS[a.model]
    assert kind == "rand", "router-dyn reads the random-router bodies only"
    d_out = OUT / (f"{a.model}_{a.set}" + (f"_smoke{a.smoke}" if a.smoke else ""))
    if (d_out / "capture.json").exists():
        return print("skip, done:", d_out)
    d_out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu else "cuda"
    if not a.cpu:
        assert torch.cuda.device_count() == 1, "pin exactly one GPU"
    card = "cpu" if a.cpu else torch.cuda.get_device_name(0)
    t0 = time.time()
    torch.manual_seed(42)
    model, mcfg, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{RI.CKPT}"), device=dev)
    layer = TF.find_mor_layers(model)[0]
    assert not hasattr(layer, "mor_router") and getattr(layer, "eo_table", None) is None
    assert getattr(model.lm_head, "bias", None) is None
    li_mor = [i for i, l in enumerate(model.model.layers) if l is layer]
    assert len(li_mor) == 1 and li_mor[0] + 1 < len(model.model.layers), li_mor
    nxt = model.model.layers[li_mor[0] + 1]
    b0, b1 = layer.block_list[0], layer.block_list[1]

    slots = {mid: (V.MODALITIES[n].codebook_offset, V.MODALITIES[n].codebook_offset + V.MODALITIES[n].codebook_size)
             for mid, n in V.ID_TO_MODALITY.items()}
    (lo_m, n_m), = MV.SLOTS.values()
    slots[int(MV.MAP_MODALITY_ID)] = (int(lo_m), int(lo_m) + int(n_m))

    # ---- batches: router-info's, by the same code
    if a.set == "e1":
        _, cfg = G.build_model(RI.E1_CFG, None, device="cpu")
        assert int(cfg.dataloader_num_workers) == 4
        ds, loader = TF.eval_loader(cfg, num_workers=4)
        rows = np.asarray(ds.rows)
        from eo.routing import stats as S
        groups = S.eval_groups(rows)
        sel = RI.pick_rows(groups)
        want = np.zeros(len(ds), bool)
        want[sel] = True
        batches, keep = [], []
        for bi, batch in enumerate(loader):
            r0 = bi * loader.batch_size
            k = np.flatnonzero(want[r0:r0 + batch["input_ids"].shape[0]])
            if k.size:
                batches.append(dict(batch))
                keep.append(k)
                if a.smoke and len(batches) >= a.smoke:
                    break
    else:
        from eo.data import thread1_mix as TM
        from verify_mor_mx_eval import compose_cfg
        sets = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
        ds = sets["pastis"]
        n = len(ds) if not a.smoke else a.smoke
        batches = [{k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                   for i in range(n)]
        keep = [np.arange(b["input_ids"].shape[0]) for b in batches]
    lay = []
    for b, k in zip(batches, keep):
        for r in k:
            mods = b["modality_ids"][r].numpy()
            blk, cell, bl = RI.layout(mods)
            lab = b["labels"][r].numpy()
            L = len(mods)
            scored = np.zeros(L - 1, bool)
            if a.set == "e1":
                scored = (lab[1:] != -100) & (mods[1:] > 0) & (blk[1:] >= 0)
            else:
                mp = bl[-1][1]
                scored[mp - 1:mp - 1 + RI.NC] = True
            lay.append({"scored": scored, "L": L, "valid": b["attention_mask"][r].numpy().astype(bool),
                        "ids": b["input_ids"][r].numpy(), "lab": lab, "mods": mods})
    n_rows = len(lay)
    print(f"{a.model} {a.set}: {len(batches)} batches, {n_rows} rows, build {time.time() - t0:.0f}s", flush=True)

    # ---- hooks
    st, ctl = {}, {"exit0": False}

    def mor_pre(_m, args, kwargs):
        st["x0"] = (args[0] if args else kwargs["x"]).detach()

    def mor_post(_m, _a, out):
        st["depth"] = out.token_expert_indices.detach() + 1
        if ctl["exit0"]:
            out.hidden_state = st["x0"]                 # depth 0: the layer hands on its input unchanged
            return out

    def nxt_pre(_m, args, kwargs):
        st["nxt_in"] = (args[0] if args else kwargs["hidden_states"]).detach()

    def blk_post(which):
        def f(_m, _a, out):
            st[which] = out[0].detach()
        return f

    def b1_pre(_m, args, kwargs):
        st["b1_in"] = (args[0] if args else kwargs["hidden_states"]).detach()

    handles = [layer.register_forward_pre_hook(mor_pre, with_kwargs=True), layer.register_forward_hook(mor_post),
               nxt.register_forward_pre_hook(nxt_pre, with_kwargs=True),
               b0[-1].register_forward_hook(blk_post("h1")), b1[-1].register_forward_hook(blk_post("h2")),
               b1[0].register_forward_pre_hook(b1_pre, with_kwargs=True)]

    checks = {"depth_forced": True, "exit0_is_x0": True, "x0h1_identical": True, "h2_layout": True,
              "h2_gate_free": True, "exit0_differs_exit1": None}
    hfin = {pname(d, s): [] for d, s in PASSES}
    ce_full = {pname(d, s): [] for d, s in PASSES}
    norms = {"r1": [], "r2": [], "cos": [], "x0n": []}
    h2_ref, ref_hash = [], None
    mark = d_out / ".passes"                          # arms the queue's power watchdog only while the card works
    mark.touch()
    try:
        with torch.no_grad():
            for pi, (depth, seed) in enumerate(PASSES):
                rf = TF.install_random_depth(model, max(depth, 1))
                rf.reseed(0 if seed is None else seed)
                ctl["exit0"] = depth == 0
                tp, hashes, li = time.time(), hashlib.sha256(), 0
                for bi, (b, k) in enumerate(zip(batches, keep)):
                    inputs = {kk: b[kk].to(dev) for kk in ("input_ids", "attention_mask", "position_ids")}
                    st.pop("h2", None)
                    st.pop("b1_in", None)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=not a.cpu):
                        hid = model.model(**inputs).last_hidden_state
                    if depth == 0 and not torch.equal(st["nxt_in"], st["x0"]):
                        checks["exit0_is_x0"] = False
                    for j, r in enumerate(k):
                        ly = lay[li]
                        sc = np.flatnonzero(ly["scored"])
                        tt = torch.as_tensor(sc, device=hid.device)
                        real = torch.as_tensor(ly["valid"], device=hid.device)
                        if depth > 0 and not bool((st["depth"][r][real] == depth).all()):
                            checks["depth_forced"] = False
                        with torch.autocast("cuda", dtype=torch.float16, enabled=not a.cpu):
                            lg = model.lm_head(hid[r, :-1]).float()
                        lab = torch.as_tensor(ly["lab"][1:], device=lg.device)
                        ce = F.cross_entropy(lg, lab.clamp_min(0), reduction="none")
                        del lg
                        ce_full[pname(depth, seed)].append(ce[tt].cpu().numpy().astype(np.float32))
                        hfin[pname(depth, seed)].append(hid[r, tt].to(torch.float16).cpu())
                        x0r, h1r = st["x0"][r].float(), st["h1"][r].float()
                        hashes.update(st["x0"][r][tt].cpu().numpy().tobytes())
                        hashes.update(st["h1"][r][tt].cpu().numpy().tobytes())
                        if depth == 2:
                            if not torch.equal(st["b1_in"][r][real], st["h1"][r][real]):
                                checks["h2_layout"] = False
                            h2r = st["h2"][r].float()
                            if seed == 0:
                                h2_ref.append(st["h2"][r][tt].cpu())
                                x, h1, h2 = x0r[tt], h1r[tt], h2r[tt]
                                d1, d2 = h1 - x, h2 - h1
                                norms["x0n"].append(x.norm(dim=-1).cpu().numpy())
                                norms["r1"].append((d1.norm(dim=-1) / x.norm(dim=-1)).cpu().numpy())
                                norms["r2"].append((d2.norm(dim=-1) / h1.norm(dim=-1)).cpu().numpy())
                                norms["cos"].append(F.cosine_similarity(d2, d1, dim=-1).cpu().numpy())
                            elif not torch.equal(h2_ref[li], st["h2"][r][tt].cpu()):
                                checks["h2_gate_free"] = False
                        li += 1
                    del hid
                h = hashes.hexdigest()[:16]
                if ref_hash is None:
                    ref_hash = h
                elif h != ref_hash:
                    checks["x0h1_identical"] = False
                print(f"  pass {pname(depth, seed)}: {time.time() - tp:.0f}s hash {h}", flush=True)
    finally:
        for hd in handles:
            hd.remove()
        ctl["exit0"] = False

    # ---- per-token arrays in router-info's order (rows in order, scored positions ascending)
    rr = np.concatenate([np.full(int(ly["scored"].sum()), i) for i, ly in enumerate(lay)])
    tt = np.concatenate([np.flatnonzero(ly["scored"]) for ly in lay])
    lab = np.concatenate([ly["lab"][1:][ly["scored"]] for ly in lay]).astype(np.int64)
    lmod = np.concatenate([ly["mods"][1:][ly["scored"]] for ly in lay]).astype(np.int64)
    N = len(rr)
    H = {p: torch.cat(v) for p, v in hfin.items()}
    out = {"row": rr, "t": tt, "label": lab, "lmod": lmod}
    for p, v in ce_full.items():
        out[f"cefull_{p}"] = np.concatenate(v)
    for k, v in norms.items():
        out[k] = np.concatenate(v).astype(np.float32)

    # ---- slot-restricted exits: statistics and KLs, by target modality, in chunks on the card
    W = model.lm_head.weight.detach()
    stats = {f"{s}_{p}": np.full(N, np.nan, np.float32) for s in EXIT_STATS for p in H}
    pairs = [("k10_s0", "d1_s0", "d0"), ("k21_s0", "d2_s0", "d1_s0"), ("k10_s1", "d1_s1", "d0"),
             ("k21_s1", "d2_s1", "d1_s1")]
    for kname, _, _ in pairs:
        stats[kname] = np.full(N, np.nan, np.float32)
        stats["chg" + kname[1:]] = np.full(N, np.nan, np.float32)
    in_slot, wrong_slot_hits = True, 0
    for m in np.unique(lmod):
        lo, hi = slots[int(m)]
        idx_m = np.flatnonzero(lmod == m)
        if not ((lab[idx_m] >= lo) & (lab[idx_m] < hi)).all():
            in_slot = False
        other = [s for mm, s in slots.items() if mm != int(m) and s != (lo, hi)][0]
        wrong_slot_hits += int(((lab[idx_m] >= other[0]) & (lab[idx_m] < other[1])).sum())
        Wm = W[lo:hi].float()
        for c0 in range(0, len(idx_m), 2048):
            ix = idx_m[c0:c0 + 2048]
            it = torch.as_tensor(ix)
            labr = torch.as_tensor(lab[ix] - lo, device=Wm.device)
            logp = {}
            for p in H:
                lp = torch.log_softmax(H[p][it].to(Wm.device).float() @ Wm.T, dim=-1)
                pr = lp.exp()
                m1, a1 = pr.max(-1)
                m2 = pr.scatter(1, a1[:, None], -1.0).max(-1).values      # top-2 without a topk
                stats[f"ent_{p}"][ix] = (-(pr * lp).sum(-1)).cpu().numpy()
                stats[f"top1p_{p}"][ix] = m1.cpu().numpy()
                stats[f"gap_{p}"][ix] = (m1 - m2).cpu().numpy()
                stats[f"arg_{p}"][ix] = a1.cpu().numpy()
                stats[f"labce_{p}"][ix] = (-lp.gather(1, labr[:, None].clamp(0, hi - lo - 1))[:, 0]).cpu().numpy()
                logp[p] = lp
            for kname, pa, pb in pairs:
                kl = (logp[pa].exp() * (logp[pa] - logp[pb])).sum(-1).clamp_min(0)
                stats[kname][ix] = kl.cpu().numpy()
                stats["chg" + kname[1:]][ix] = (stats[f"arg_{pa}"][ix] != stats[f"arg_{pb}"][ix]).astype(np.float32)
            del logp
    out.update(stats)
    mark.unlink()
    checks["slot_labels_inside"] = bool(in_slot)
    checks["slot_control_hits_other_slot"] = wrong_slot_hits
    restr_ok = []
    for p in ("d1_s0", "d2_s0", "d1_s1", "d2_s1"):
        restr_ok.append(float(np.mean(out[f"labce_{p}"] <= out[f"cefull_{p}"] + 1e-2)))
    checks["slot_ce_le_full_share_min"] = min(restr_ok)
    checks["exit0_differs_exit1"] = bool(not torch.equal(H["d0"], H["d1_s0"]))
    checks["D2_pass"] = bool(in_slot and wrong_slot_hits == 0 and min(restr_ok) >= 0.999)
    checks["D4_pass"] = bool(checks["depth_forced"] and checks["exit0_is_x0"] and checks["x0h1_identical"]
                             and checks["h2_layout"] and checks["h2_gate_free"] and checks["exit0_differs_exit1"])
    assert all(np.isfinite(out[k]).all() for k in out if k.startswith(("k1", "k2", "ent_", "labce_")))
    np.savez_compressed(d_out / "dyn.npz", **out)
    doc = {"model": a.model, "set": a.set, "run_dir": str(run_dir), "config": conf, "checkpoint": RI.CKPT,
           "loaded": str(loaded), "card": card, "torch": torch.__version__, "tree": TREE, "n_rows": n_rows, "N": N,
           "slots": {int(k): v for k, v in slots.items()}, "passes": [pname(d, s) for d, s in PASSES],
           "checks": checks, "seconds": round(time.time() - t0, 1), "smoke": a.smoke,
           "precision": "fp32" if a.cpu else "fp16 autocast", "script_sha": hashlib.sha256(
               Path(__file__).read_bytes()).hexdigest()[:16]}
    (d_out / "capture.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(checks, indent=1))
    return 0 if (checks["D2_pass"] and checks["D4_pass"]) else 1


# ============================================================================================ fit (CPU, a2seg)

def P(*x):
    print(*x, flush=True)


def load(model, sset):
    U = RI.load_unit(model, sset, out=RI_OUT)
    d = OUT / f"{model}_{sset}"
    D = dict(np.load(d / "dyn.npz"))
    cap = json.loads((d / "capture.json").read_text())
    return U, D, cap, d


def check_d1_d3(U, D):
    c = {}
    c["D1_rows"] = bool(np.array_equal(U["row"], D["row"]) and np.array_equal(U["t"], D["t"])
                        and np.array_equal(U["id_lab"], D["label"]))
    d3 = {}
    for dd in (1, 2):
        for s in (0, 1):
            mine, ref = D[f"cefull_d{dd}_s{s}"].astype(np.float64), U[f"ce{dd}_s{s}"]
            other = U[f"ce{dd}_s{1 - s}"]
            d3[f"d{dd}_s{s}"] = {"mean_abs": float(np.abs(mine - ref).mean()), "r": float(np.corrcoef(mine, ref)[0, 1]),
                                 "control_other_seed_mean_abs": float(np.abs(mine - other).mean()),
                                 "control_other_seed_r": float(np.corrcoef(mine, other)[0, 1])}
    c["D3"] = d3
    c["D3_pass"] = bool(all(v["mean_abs"] < 1e-3 and v["r"] > 0.9999 for v in d3.values())
                        and all(not (v["control_other_seed_mean_abs"] < 1e-3 and v["control_other_seed_r"] > 0.9999)
                                for v in d3.values()))
    return c


def value(U, p12, p23, s, ce=None):
    per_f, head, chosen = RI.value_tokens(U, p12, p23, s, ce)
    v = RI.boot_ci(U, head)
    return {"value": v, "per_f": {f"{f:.3f}": float(x.mean()) for f, x in per_f.items()}, "chosen_f": chosen,
            "_head": head}


def value_within_mod(U, p12, p23, s):
    """The rule with ranks and f within each target modality: no token moves between modalities."""
    c1, c2, c3 = U[f"ce1_s{s}"], U[f"ce2_s{s}"], U[f"ce3_s{s}"]
    fold, lm = U["fold"], U["lmod"]
    per_f = {}
    for f in RI.FRACS:
        dl = np.zeros(U["N"])
        for k in range(RI.N_FOLDS):
            for m in np.unique(lm):
                idx = np.flatnonzero((fold == k) & (lm == m))
                o1, o3 = RI.allocate(p12[idx], p23[idx], f, len(idx))
                dl[idx[o1]] = c2[idx[o1]] - c1[idx[o1]]
                dl[idx[o3]] = c2[idx[o3]] - c3[idx[o3]]
        per_f[f] = dl
    head = np.zeros(U["N"])
    for k in range(RI.N_FOLDS):
        for m in np.unique(lm):
            other, here = (fold != k) & (lm == m), (fold == k) & (lm == m)
            fk = max(RI.FRACS, key=lambda f: per_f[f][other].sum())
            head[here] = per_f[fk][here]
    return {"value": RI.boot_ci(U, head), "per_f": {f"{f:.3f}": float(x.mean()) for f, x in per_f.items()}}


def misalign(U):
    """Token index map: each token takes the features of the token at the same within-row rank (mod its count) in the
    next row of the same fold."""
    rows_tok = [np.flatnonzero(U["row"] == r) for r in range(U["R"])]
    fold_r = np.array([U["fold"][t[0]] if len(t) else -1 for t in rows_tok])
    mp = np.arange(U["N"])
    for k in range(RI.N_FOLDS):
        rs = [r for r in np.flatnonzero(fold_r == k)]
        for i, r in enumerate(rs):
            src = rows_tok[rs[(i + 1) % len(rs)]]
            mp[rows_tok[r]] = src[np.arange(len(rows_tok[r])) % len(src)]
    return mp


def dyn_cols(D, s, after):
    c1 = [np.log(D[f"k10_s{s}"] + 1e-9), D[f"chg10_s{s}"], D["ent_d0"], D[f"ent_d1_s{s}"], D["top1p_d0"],
          D[f"top1p_d1_s{s}"], D["gap_d0"], D[f"gap_d1_s{s}"], D["r1"]]
    if after == 2:
        c1 += [np.log(D[f"k21_s{s}"] + 1e-9), D[f"chg21_s{s}"], D[f"ent_d2_s{s}"], D[f"top1p_d2_s{s}"],
               D[f"gap_d2_s{s}"], D["r2"], D["cos"]]
    return np.stack(c1, 1).astype(np.float32)


def strip(d):
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if k != "_head"}


def fit_unit(model, sset, fd=True):
    t0 = time.time()
    U, D, cap, d = load(model, sset)
    res = {"model": model, "set": sset, "N": U["N"], "R": U["R"], "capture_checks": cap["checks"]}
    res.update(check_d1_d3(U, D))
    G0, G1 = RI.gains(U, 0), RI.gains(U, 1)
    rv = {g: float(np.cov(G0[g], G1[g])[0, 1]) for g in RI.TARGETS}
    res["rv"] = rv
    ok = res["D1_rows"] and res["D3_pass"] and cap["checks"]["D2_pass"] and cap["checks"]["D4_pass"]
    res["capture_ok"] = bool(ok)
    P(f"== {model} {sset}: N {U['N']}, D1 {res['D1_rows']} D2 {cap['checks']['D2_pass']} D3 {res['D3_pass']} "
      f"D4 {cap['checks']['D4_pass']}")
    k10 = {s: D[f"k10_s{s}"].astype(np.float64) for s in (0, 1)}
    k21 = {s: D[f"k21_s{s}"].astype(np.float64) for s in (0, 1)}

    # ---- descriptive: how the dynamics relate to the gains
    def sp(x, y):
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])
    res["describe"] = {
        "spearman_k10s0_g12s1": sp(k10[0], G1["g12"]), "spearman_k21s0_g23s1": sp(k21[0], G1["g23"]),
        "spearman_k10s0_g12s0": sp(k10[0], G0["g12"]), "spearman_k21s0_g23s0": sp(k21[0], G0["g23"]),
        "spearman_k10s0_k10s1": sp(k10[0], k10[1]), "spearman_k21s0_k21s1": sp(k21[0], k21[1]),
        "median": {k: float(np.median(D[k])) for k in ("k10_s0", "k21_s0", "chg10_s0", "chg21_s0", "ent_d0",
                                                       "ent_d1_s0", "ent_d2_s0", "r1", "r2", "cos")},
        "mean_chg": {k: float(np.mean(D[k])) for k in ("chg10_s0", "chg21_s0")},
        "per_mod_median_k21_s0": {int(m): float(np.median(k21[0][U["lmod"] == m])) for m in np.unique(U["lmod"])},
        "slot_ce_mean": {p: float(np.mean(D[f"labce_{p}"])) for p in ("d0", "d1_s0", "d2_s0")},
    }

    # ---- the rule
    R = {}
    R["primary_feat0_ce1"] = value(U, k10[0], k21[0], 1)
    R["replicate_feat1_ce0"] = value(U, k10[1], k21[1], 0)
    R["samedraw_feat0_ce0"] = value(U, k10[0], k21[0], 0)
    R["samedraw_feat1_ce1"] = value(U, k10[1], k21[1], 1)
    R["within_mod_feat0_ce1"] = value_within_mod(U, k10[0], k21[0], 1)
    rnd = np.random.default_rng(SEED_HALVES).standard_normal((2, U["N"]))
    R["stop_only_feat0_ce1"] = value(U, k10[0], rnd[1], 1)
    R["pass3_only_feat0_ce1"] = value(U, rnd[0], k21[0], 1)
    R["reverse_sign_feat0_ce1"] = value(U, -k10[0], -k21[0], 1)          # description: the opposite direction
    res["rule"] = R
    P("  rule: " + " | ".join(f"{k} {v['value'][0]:+.5f} [{v['value'][1]:+.5f}, {v['value'][2]:+.5f}]"
                              for k, v in R.items()))

    # ---- references: realised-gain oracle and random allocation (router-info's), on the same tokens
    res["realised_oracle"] = value(U, G0["g12"], G0["g23"], 1)["value"]
    rr_ = np.random.default_rng(RI.SEED_CTRL).standard_normal((2, U["N"]))
    res["random_allocation"] = value(U, rr_[0], rr_[1], 1)["value"]

    # ---- controls
    C = {}
    perm = np.random.default_rng(SEED_CTRL).permutation(U["N"])
    ce_sh = {f"ce{dd}_s{s}": U[f"ce{dd}_s{s}"][perm] for dd in (1, 2, 3) for s in (0, 1)}
    C["C4r_shuffled"] = value(U, k10[0], k21[0], 1, ce_sh)
    z1 = np.log(k10[0] + 1e-9)
    z1 = (z1 - z1.mean()) / z1.std() * np.sqrt(0.2 * rv["g12"])
    z2 = np.log(k21[0] + 1e-9)
    z2 = (z2 - z2.mean()) / z2.std() * np.sqrt(0.2 * rv["g23"])
    ce_pl = {f"ce{dd}_s{s}": U[f"ce{dd}_s{s}"] + (z1 if dd == 1 else 0) - (z2 if dd == 3 else 0)
             for dd in (1, 2, 3) for s in (0, 1)}
    C["C5r_planted"] = value(U, k10[0], k21[0], 1, ce_pl)
    mp = misalign(U)
    C["C5r_planted_misaligned"] = value(U, k10[0][mp], k21[0][mp], 1, ce_pl)
    C["C6_random_features"] = value(U, k10[0][perm], k21[0][perm], 1)
    pv = lambda v: v["value"][0] > 0 and v["value"][1] > 0      # noqa: E731
    C["C4r_pass"] = not pv(C["C4r_shuffled"])
    C["C5r_pass"] = pv(C["C5r_planted"]) and not pv(C["C5r_planted_misaligned"])
    C["C6_negative"] = C["C6_random_features"]["value"][0] < 0
    res["controls"] = C
    P("  controls: " + " | ".join(f"{k} {v['value'][0]:+.5f} [{v['value'][1]:+.5f}, {v['value'][2]:+.5f}]"
                                  for k, v in C.items() if isinstance(v, dict)))

    # ---- fitted: FD (router-info's F2p + dynamics) and D (dynamics alone), by its boosting
    if fd:
        B = RI.build_blocks(U)
        pcs = {b: RI.pca_reduce(B[b]) for b in ("x0", "h1")}
        Xf2p = RI.hgb_matrix(B, "F2p", pcs)
        del B
        Fd = {}
        for s_feat, s_val, tag in ((0, 1, "feat0_ce1"), (1, 0, "feat1_ce0")):
            Gs = G0 if s_feat == 0 else G1
            for name, base in (("FD", Xf2p), ("D", None)):
                preds, evs = {}, {}
                for g, after in (("g12", 1), ("g23", 2)):
                    cols = dyn_cols(D, s_feat, after)
                    X = cols if base is None else np.hstack([base, cols])
                    T = None
                    if base is not None:
                        T = (lambda k, y=Gs[g]: RI.te_columns(U["id_in"], y, U["fold"], k))
                    pr, its = RI.hgb_oof(X, Gs[g], U["fold"], T)
                    preds[g] = pr
                    evs[g] = {"ev_share_rv": RI.ev_share(Gs[g], pr, rv[g]), "iters": its}
                v = value(U, preds["g12"], preds["g23"], s_val)
                Fd[f"{name}_{tag}"] = {"ev": evs, **v}
                P(f"  {name} {tag}: EV12 {evs['g12']['ev_share_rv']:+.4f} EV23 {evs['g23']['ev_share_rv']:+.4f} "
                  f"value {v['value'][0]:+.5f} [{v['value'][1]:+.5f}, {v['value'][2]:+.5f}]")
        res["fitted"] = Fd
        # router-info's F2p (hgb) beside, from its own fit
        ri = json.loads((U["dir"] / "fit.json").read_text())
        res["router_info_F2p_hgb"] = ri["fsets"]["F2p"]["hgb"]["value"]
        res["router_info_seconds"] = ri.get("seconds")
    res["seconds"] = round(time.time() - t0, 1)
    (d / "fit.json").write_text(json.dumps(strip(res), indent=1))
    heads = {}
    for grp in ("rule", "fitted", "controls"):
        for k, v in res.get(grp, {}).items():
            if isinstance(v, dict) and "_head" in v:
                heads[f"{grp}|{k}"] = v["_head"]
    np.savez_compressed(d / "fit_heads.npz", row=U["row"], **heads)
    return res


def cmd_fit(a):
    for u in a.units:
        m, s = u.split(":")
        fit_unit(m, s, fd=not a.no_fd)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--model", choices=("R42", "R43"), required=True)
    c.add_argument("--set", choices=("e1", "pastis"), required=True)
    c.add_argument("--smoke", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("units", nargs="+", help="MODEL:SET")
    f.add_argument("--no-fd", action="store_true")
    a = ap.parse_args()
    return {"capture": cmd_capture, "fit": cmd_fit}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
