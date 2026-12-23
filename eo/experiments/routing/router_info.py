#!/usr/bin/env python
"""router-info (15 Dec 2026): does anything a causal router could know predict a token's gain from depth?

Separates H-in (the router's inputs are missing) from H-worth (nothing a router can know predicts the gain), offline, on
the M2 mixture cell's checkpoints. Rules, bars and controls were written before any number, in
/data/enric/reports/paper_c/mor_router_inputs/notes/router-info.md (section 1, 15 Dec 15:53, with the amendments of 1.7); this script implements them.

    capture  (.venv, one GPU, run from the frozen tree tree_mxg):  --model R42|R43|A42|U2 --set e1|pastis [--smoke N]
             every position forced to depth 1, 2, 3 (gate seeds 0 and 1 for the random routers), per-token CE at the
             scored positions; in the first pass the features: x0 (the MoR layer's input, what the router reads), h1
             (after pass 1), and per-head attention features at layer 0 and at the last layer of pass 1, recomputed
             from the modules' own q, k and checked against their outputs (C2). C1: every later pass must reproduce
             the features bit for bit, take the forced depth everywhere, and h2 must differ from h1.
    check3   (.venv, CPU): C3, A42's router pass on E1's 256 rows against Read-1's stored per-token CE.
    fit      (a2seg env: numpy + sklearn, CPU): feature sets F0, F1, F2, F2p, F3, the oracle O and the neighbour
             reference N; ridge and gradient boosting, cross-fitted over rows; EV against the reliable variance, the
             value in nats at equal compute against uniform depth 2, and controls C4 (shuffled) and C5 (planted).
    selftest (any env, CPU): the fitting machinery on synthetic data.

Outputs: /data/enric/reports/paper_c/mor_router_inputs/runs/router-info/<model>_<set>/.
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

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
OUT = Path(os.environ.get("ROUTER_INFO_OUT", "/data/enric/reports/paper_c/mor_router_inputs/runs/router-info"))
PH3 = Path("/data/enric/runs/pretrain/phase3")
READ1 = Path("/data/enric/reports/mor_mix/read1/e1_fp32")
MODELS = {"R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx", "rand"),
          "R43": (PH3 / "mxr_m2_s43_20261208_2049", "eo_mor_mx/r_mx_s43", "rand"),
          "A42": (PH3 / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx", "learned"),
          "U2": (PH3 / "mxu2_m2_s42_20261208_1613", "eo_mor_mx/u2_mx", "table")}
E1_CFG = "eo_terramesh/arm_b10ctrxnc_vanilla"
CKPT = 3300
NC = 196
SEED_ROWS = 20261109                  # B0's pick_rows seed: one E1 row per spatial group
SEED_FOLDS, SEED_CTRL = 20261215, 20261216
N_FOLDS = 8
ATT_NAMES = ("entropy", "own_block", "same_patch_other", "delim", "self", "prev", "dist")


def pick_rows(groups: np.ndarray, seed: int = SEED_ROWS) -> np.ndarray:
    """B0's: one row index from each spatial group, sorted."""
    rng = np.random.default_rng(seed)
    return np.sort(np.array([rng.choice(np.flatnonzero(groups == g)) for g in range(int(groups.max()) + 1)]))


def blocks_of(mods):
    """mods [L] -> list of (modality, start) for runs of one nonzero id of length >= 2, each 196 long (M-A4c's)."""
    out, p, L = [], 0, len(mods)
    while p < L:
        q = p
        while q < L and mods[q] == mods[p]:
            q += 1
        if mods[p] != 0 and q - p >= 2:
            assert q - p == NC, (int(mods[p]), q - p)
            out.append((int(mods[p]), p))
        p = q
    return out


def layout(mods):
    """Per position: block index (-1 off blocks), cell index (-1), the block list."""
    L = len(mods)
    blk, cell = np.full(L, -1, np.int16), np.full(L, -1, np.int16)
    bl = blocks_of(mods)
    for i, (_, s) in enumerate(bl):
        blk[s:s + NC], cell[s:s + NC] = i, np.arange(NC)
    return blk, cell, bl


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ============================================================================================ capture (GPU)

def att_features(p, blk, cell, valid_q):
    """p [H, L, L] fp32 attention (query, key); blk/cell [L] long tensors. -> [L, H * 7] fp32.

    Per head: entropy; mass on the query's own block; mass on the TARGET's cell (cell of t+1) in other blocks; mass on
    off-block positions (delimiters, dates, BO/EO); mass on itself; on the previous token; mean distance / 1000."""
    import torch
    H, L, _ = p.shape
    dev = p.device
    t = torch.arange(L, device=dev)
    tb = torch.full((L,), -1, dtype=torch.long, device=dev)
    tc = torch.full((L,), -1, dtype=torch.long, device=dev)
    tb[:-1], tc[:-1] = blk[1:], cell[1:]
    own = (blk[None, :] == blk[:, None]) & (blk[:, None] >= 0)
    same = (cell[None, :] == tc[:, None]) & (tc[:, None] >= 0) & (blk[None, :] >= 0) & (blk[None, :] != tb[:, None])
    delim = (blk < 0).float()
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    f = [ent, (p * own).sum(-1), (p * same).sum(-1), (p * delim).sum(-1), p.diagonal(dim1=1, dim2=2),
         torch.cat([torch.zeros(H, 1, device=dev), p.diagonal(offset=-1, dim1=1, dim2=2)], 1),
         (p * (t[:, None] - t[None, :]).clamp_min(0).float()).sum(-1) / 1000.0]
    out = torch.stack(f, -1)                                   # [H, L, 7]
    out = out.permute(1, 0, 2).reshape(L, H * len(ATT_NAMES))
    return torch.where(valid_q[:, None], out, torch.zeros_like(out))


def recompute_attention(mod, hs, pos_emb, key_valid):
    """The module's attention probabilities, recomputed in fp32: hs [L, D] (the attention's input), key_valid [L].
    Returns (p [H, L, L], o [L, D] = o_proj(p @ v), the same without the causal mask (C2's control))."""
    import torch
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    hd = mod.head_dim
    x = hs.float()[None]
    L = x.shape[1]
    q = (x @ mod.q_proj.weight.float().T).view(1, L, -1, hd).transpose(1, 2)
    k = (x @ mod.k_proj.weight.float().T).view(1, L, -1, hd).transpose(1, 2)
    v = (x @ mod.v_proj.weight.float().T).view(1, L, -1, hd).transpose(1, 2)
    cos, sin = (e.float() for e in pos_emb)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k, v = repeat_kv(k, mod.num_key_value_groups), repeat_kv(v, mod.num_key_value_groups)
    s = (q @ k.transpose(-1, -2))[0] * mod.scaling           # [H, L, L]
    causal = torch.ones(L, L, dtype=torch.bool, device=s.device).tril()
    outs = []
    for m in (causal & key_valid[None, :], key_valid[None, :].expand(L, L)):
        sm = s.masked_fill(~m[None], float("-inf"))
        pp = torch.softmax(sm, -1).nan_to_num(0.0)
        o = (pp[None] @ v).transpose(1, 2).reshape(1, L, -1) @ mod.o_proj.weight.float().T
        outs.append((pp, o[0]))
    return outs[0][0], outs[0][1], outs[1][1]


def cmd_capture(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G

    if a.run_dir:                 # a random router of another number of depths (mor-warmup, four depths, 2026-12-23)
        run_dir, conf, kind = a.run_dir, a.config, "rand"
    else:
        run_dir, conf, kind = MODELS[a.model]
    ck = int(a.ckpt)              # mor-warmup (plan 6.1.4.10, DC): another save of the same run; rows stay Read-1's
    d_out = OUT / (f"{a.model}_{a.set}" + (f"_ck{ck}" if ck != CKPT else "") + (f"_smoke{a.smoke}" if a.smoke else ""))
    if (d_out / "capture.json").exists():
        return print("skip, done:", d_out)
    d_out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu else "cuda"
    if not a.cpu:
        assert torch.cuda.device_count() == 1, "pin exactly one GPU"
    card = "cpu" if a.cpu else torch.cuda.get_device_name(0)
    t0 = time.time()
    torch.manual_seed(42)
    model, mcfg, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{ck}"), device=dev)
    layer = TF.find_mor_layers(model)[0]
    assert (kind == "learned") == hasattr(layer, "mor_router")
    assert (kind == "table") == (getattr(layer, "eo_table", None) is not None)
    depths = range(1, a.depths + 1)
    if len(layer.block_list) != a.depths:
        raise SystemExit(f"{conf}: the shared block has {len(layer.block_list)} passes, --depths says {a.depths}")
    b0, b1 = layer.block_list[0], layer.block_list[1]
    assert b0[-1] is not b1[-1]
    att0_mod, att1_mod = model.model.layers[0].self_attn, b0[-1].self_attn

    # ---- batches (kept in memory; every pass forwards the same ones in the same order)
    if a.set == "e1":
        _, cfg = G.build_model(E1_CFG, None, device="cpu")
        assert int(cfg.dataloader_num_workers) == 4
        ds, loader = TF.eval_loader(cfg, num_workers=4)
        rows = np.asarray(ds.rows)
        stored_rows = np.load(READ1 / "e1_A42" / f"checkpoint-{CKPT}" / "eval_rows.npy")
        assert np.array_equal(rows, stored_rows), "E1's rows differ from Read-1's"
        sys.path.insert(0, TREE)
        from eo.routing import stats as S
        groups = S.eval_groups(rows)
        sel = pick_rows(groups)
        want = np.zeros(len(ds), bool)
        want[sel] = True
        batches, keep, row_ids = [], [], []
        for bi, batch in enumerate(loader):
            r0 = bi * loader.batch_size
            k = np.flatnonzero(want[r0:r0 + batch["input_ids"].shape[0]])
            if k.size:
                batches.append(dict(batch))
                keep.append(k)
                row_ids.extend((r0 + k).tolist())
                if a.smoke and len(batches) >= a.smoke:
                    break
        row_ids = np.asarray(row_ids)
        meta_rows = {"n_rows_dataset": int(len(ds)), "rows_sel_dataset_index": row_ids.tolist(),
                     "groups_sel": groups[row_ids].tolist(), "n_groups": int(groups.max()) + 1}
    else:
        from eo.data import thread1_mix as TM
        from verify_mor_mx_eval import compose_cfg
        sets = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
        ds = sets["pastis"]
        n = len(ds) if not a.smoke else a.smoke
        batches = [{k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                   for i in range(n)]
        keep = [np.arange(b["input_ids"].shape[0]) for b in batches]
        meta_rows = {"n_microbatches": int(len(ds))}
    n_rows = sum(len(k) for k in keep)
    print(f"{a.model} {a.set}: {len(batches)} batches, {n_rows} rows, build {time.time() - t0:.0f}s", flush=True)

    # ---- per-row layout (the label_mod frame: position t predicts t+1)
    lay = []
    for b, k in zip(batches, keep):
        for r in k:
            mods = b["modality_ids"][r].numpy()
            blk, cell, bl = layout(mods)
            lab = b["labels"][r].numpy()
            L = len(mods)
            scored = np.zeros(L - 1, bool)
            if a.set == "e1":
                scored = (lab[1:] != -100) & (mods[1:] > 0) & (blk[1:] >= 0)
            else:
                assert [m for m, _ in bl] == [1] * 7 + [10], [m for m, _ in bl]
                mp = bl[-1][1]
                scored[mp - 1:mp - 1 + NC] = True
                assert np.array_equal(lab[mp:mp + NC], b["input_ids"][r, mp:mp + NC].numpy())
            lay.append({"blk": blk, "cell": cell, "scored": scored, "L": L,
                        "valid": b["attention_mask"][r].numpy().astype(bool)})

    # ---- forcing
    def force(depth, seed):
        if kind == "rand":
            rf = TF.install_random_depth(model, depth)
            rf.reseed(seed)
        elif kind == "learned":
            TF.install_learned_depth(model, depth)            # None: the router's own choice
        else:                                                 # every position, slotted or not (slot -1 is depth 3)
            layer._eo_draw_depths = (lambda slot, seed, cdf, d=depth: torch.full_like(slot, d - 1))

    st = {}

    # ---- hooks
    cap = {"on": False}

    def mor_pre(_m, args, kwargs):
        st["x0"] = (args[0] if args else kwargs["x"]).detach()

    def mor_post(_m, _a, out):
        st["depth"] = (out.token_expert_indices.detach() + 1)

    def blk_post(which):
        def f(_m, _a, out):
            st[which] = out[0].detach()
        return f

    def attn_hook(which):
        def f(mod, args, kwargs, out):
            if not cap["on"]:
                return
            hs = kwargs.get("hidden_states", args[0] if args else None)
            st[which] = (hs.detach(), tuple(e.detach() for e in kwargs["position_embeddings"]), out[0].detach())
        return f

    handles = [layer.register_forward_pre_hook(mor_pre, with_kwargs=True), layer.register_forward_hook(mor_post),
               b0[-1].register_forward_hook(blk_post("h1")), b1[-1].register_forward_hook(blk_post("h2")),
               att0_mod.register_forward_hook(attn_hook("a0"), with_kwargs=True),
               att1_mod.register_forward_hook(attn_hook("a1"), with_kwargs=True)]

    passes = [(d, 0) for d in depths] + ([(d, 1) for d in depths] if kind == "rand" else [])
    if kind == "learned" and a.set == "e1":
        passes.append((None, 0))                              # C3: the router's own routing
    D = model.config.hidden_size
    feats = {"x0": [], "h1": [], "att0": [], "att1": [], "ids": [], "labels": [], "mods": [], "scored": []}
    ces, checks, info = {}, {"depth_forced": True, "features_identical": True, "h2_differs_h1": True,
                             "h1_differs_x0": True, "C2_att0": [], "C2_att1": []}, []
    ref_hash = None
    try:
        with torch.no_grad():
            for pi, (depth, seed) in enumerate(passes):
                force(depth, seed)
                cap["on"] = pi == 0
                tp = time.time()
                ce_rows, hashes = [], hashlib.sha256()
                li = 0
                for b, k in zip(batches, keep):
                    inputs = {kk: b[kk].to(dev) for kk in ("input_ids", "attention_mask", "position_ids")}
                    if kind == "table":
                        from eo.train import depth_table as DT
                        layer.eo_table_slot = DT.slot_key_for(layer.eo_table, b, b["modality_ids"]).to(dev)
                        layer.eo_table_seed = DT.draw_seed(layer.eo_table["seed"], "eval", 0, 0)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=not a.cpu):
                        hid = model.model(**inputs).last_hidden_state
                        ce = []
                        for r in k:                            # one row's logits at a time (PASTIS: 10 x 1,605 rows)
                            lg = model.lm_head(hid[r, :-1]).float()
                            lab = b["labels"][r, 1:].to(lg.device)
                            ce.append(F.cross_entropy(lg, lab.clamp_min(0), reduction="none"))
                            del lg
                    logits = hid
                    kk = torch.as_tensor(k, device=hid.device)
                    dep = st["depth"][kk]
                    for j, r in enumerate(k):
                        ly = lay[li]
                        Lr = ly["L"]
                        ce_rows.append(ce[j].cpu().numpy().astype(np.float32))
                        real = torch.as_tensor(ly["valid"], device=dep.device)
                        if depth is not None and not bool((dep[j][real] == depth).all()):
                            checks["depth_forced"] = False
                        x0 = st["x0"][r].float().cpu().numpy().astype(np.float16)
                        h1 = st["h1"][r].float().cpu().numpy().astype(np.float16)
                        hashes.update(x0.tobytes())
                        hashes.update(h1.tobytes())
                        if pi == 0:
                            if depth is not None and depth >= 2 and torch.equal(st["h2"][r], st["h1"][r]):
                                checks["h2_differs_h1"] = False
                            if torch.equal(st["h1"][r], st["x0"][r]):
                                checks["h1_differs_x0"] = False
                            blk = torch.as_tensor(ly["blk"], dtype=torch.long, device=logits.device)
                            cell = torch.as_tensor(ly["cell"], dtype=torch.long, device=logits.device)
                            vq = torch.zeros(Lr, dtype=torch.bool, device=logits.device)
                            vq[:-1] = torch.as_tensor(ly["scored"], device=logits.device)
                            af = {}
                            for which in ("a0", "a1"):
                                hs, pe, o_mod = st[which]
                                p, o, o_nc = recompute_attention(
                                    att0_mod if which == "a0" else att1_mod, hs[r],
                                    tuple(e[r:r + 1] if e.shape[0] > 1 else e[:1] for e in pe), real)
                                ref = o_mod[r].float()
                                rel_max = float(((o - ref).abs().max() / ref.abs().max()).item())
                                rel_mean = float(((o - ref).abs().mean() / ref.abs().mean()).item())
                                ctl = float(((o_nc - ref).abs().mean() / ref.abs().mean()).item())
                                checks["C2_" + ("att0" if which == "a0" else "att1")].append((rel_max, rel_mean, ctl))
                                af[which] = att_features(p, blk, cell, vq).cpu().numpy().astype(np.float32)
                                del p
                            feats["x0"].append(x0)
                            feats["h1"].append(h1)
                            feats["att0"].append(af["a0"])
                            feats["att1"].append(af["a1"])
                            feats["ids"].append(b["input_ids"][r].numpy().astype(np.int32))
                            feats["labels"].append(b["labels"][r].numpy().astype(np.int32))
                            feats["mods"].append(b["modality_ids"][r].numpy().astype(np.int8))
                            feats["scored"].append(ly["scored"])
                        li += 1
                    del logits, hid
                h = hashes.hexdigest()[:16]
                if ref_hash is None:
                    ref_hash = h
                elif h != ref_hash:
                    checks["features_identical"] = False
                ces[f"d{depth}_s{seed}"] = ce_rows
                info.append({"depth": depth, "gate_seed": seed, "seconds": round(time.time() - tp, 1), "x0h1_hash": h})
                print(f"  pass d{depth} s{seed}: {time.time() - tp:.0f}s hash {h}", flush=True)
    finally:
        for hd in handles:
            hd.remove()

    c2 = {}
    for nm in ("C2_att0", "C2_att1"):
        arr = np.array(checks[nm])
        c2[nm] = {"rel_max_worst": float(arr[:, 0].max()), "rel_mean_worst": float(arr[:, 1].max()),
                  "control_nocausal_rel_mean_min": float(arr[:, 2].min())}
        c2[nm]["pass"] = bool(c2[nm]["rel_max_worst"] < 2e-2 and c2[nm]["rel_mean_worst"] < 2e-3
                              and c2[nm]["control_nocausal_rel_mean_min"] > 2e-3)
        checks[nm] = c2[nm]
    checks["C1_pass"] = bool(checks["depth_forced"] and checks["features_identical"] and checks["h2_differs_h1"]
                             and checks["h1_differs_x0"])
    checks["C2_pass"] = bool(c2["C2_att0"]["pass"] and c2["C2_att1"]["pass"])

    # ---- save (ragged rows padded to the longest)
    Lmax = max(ly["L"] for ly in lay)

    def pad(lst, fill, dt, width=None):
        shp = (len(lst), Lmax) + ((width,) if width else ())
        o = np.full(shp, fill, dt)
        for i, v in enumerate(lst):
            o[i, :len(v)] = v
        return o
    if not a.smoke:
        np.save(d_out / "lm_head.npy", model.lm_head.weight.detach().float().cpu().numpy().astype(np.float16))
    np.save(d_out / "x0.npy", pad(feats["x0"], 0, np.float16, D))
    np.save(d_out / "h1.npy", pad(feats["h1"], 0, np.float16, D))
    np.savez_compressed(d_out / "meta_arrays.npz",
                        att0=pad(feats["att0"], 0, np.float32, feats["att0"][0].shape[1]),
                        att1=pad(feats["att1"], 0, np.float32, feats["att1"][0].shape[1]),
                        ids=pad(feats["ids"], -1, np.int32), labels=pad(feats["labels"], -100, np.int32),
                        mods=pad(feats["mods"], -1, np.int8), scored=pad(feats["scored"], False, bool),
                        lengths=np.array([ly["L"] for ly in lay]))
    np.savez_compressed(d_out / "ce.npz", **{k: pad(v, np.nan, np.float32) for k, v in ces.items()})
    doc = {"model": a.model, "set": a.set, "run_dir": str(run_dir), "config": conf, "kind": kind, "checkpoint": ck,
           "loaded": str(loaded), "card": card, "torch": torch.__version__, "tree": TREE, "n_rows": n_rows,
           "n_batches": len(batches), "passes": info, "checks": checks, "seconds": round(time.time() - t0, 1),
           "precision": "fp32" if a.cpu else "fp16 autocast", "smoke": a.smoke, **meta_rows,
           "att_feature_names": [f"h{h}_{n}" for h in range(9) for n in ATT_NAMES]}
    (d_out / "capture.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: checks[k] for k in ("C1_pass", "C2_pass", "C2_att0", "C2_att1", "depth_forced",
                                              "features_identical")}, indent=1))
    return 0 if (checks["C1_pass"] and checks["C2_pass"]) else 1


# ============================================================================================ fit (CPU, a2seg)

LAMS = 10.0 ** np.arange(-4, 3)                   # ridge penalty per training token, on standardised features
FRACS = (0.02, 0.05, 0.10, 0.20, 1 / 3)
TE_PRIOR = 20.0
N_BOOT = 10_000
HGB_SUB = 80_000
FSETS = ("F0", "F1", "F2", "F2p", "F3", "O", "N")
LEGAL = ("F1", "F2", "F2p", "F3")
TARGETS = ("g12", "g23", "g13")


def P(*x):
    print(*x, flush=True)


def load_unit(model, sset, out=None):
    """Token table of one (model, set): the scored positions, their CEs, layout and features (lazily)."""
    d = (out or OUT) / f"{model}_{sset}"
    cap = json.loads((d / "capture.json").read_text())
    m = np.load(d / "meta_arrays.npz")
    cez = np.load(d / "ce.npz")
    scored, mods, ids, lens = m["scored"], m["mods"], m["ids"], m["lengths"]
    R = scored.shape[0]
    rr, tt = np.nonzero(scored)
    U = {"model": model, "set": sset, "dir": d, "cap": cap, "R": R, "row": rr, "t": tt, "N": len(rr),
         "kind": cap["kind"]}
    blk = np.full(mods.shape, -1, np.int16)
    cell = np.full(mods.shape, -1, np.int16)
    starts, bmods = [], []
    for r in range(R):
        b, c, bl = layout(mods[r, :lens[r]])
        blk[r, :lens[r]], cell[r, :lens[r]] = b, c
        starts.append([s for _, s in bl])
        bmods.append([mm for mm, _ in bl])
    U.update(blk=blk, cell=cell, starts=starts, bmods=bmods, mods=mods, ids=ids, lens=lens)
    U["lmod"], U["imod"] = mods[rr, tt + 1].astype(int), mods[rr, tt].astype(int)
    U["tb"], U["tc"] = blk[rr, tt + 1].astype(int), cell[rr, tt + 1].astype(int)
    U["ob"], U["oc"] = blk[rr, tt].astype(int), cell[rr, tt].astype(int)
    U["id_in"], U["id_lab"] = ids[rr, tt].astype(int), ids[rr, tt + 1].astype(int)
    assert (U["tb"] >= 0).all() and (U["lmod"] > 0).all()
    seeds = sorted({int(k.split("_s")[1]) for k in cez.files if k.startswith("d") and "None" not in k})
    U["seeds"] = seeds
    U["ce_full"] = {k: cez[k] for k in cez.files}
    for s in seeds:
        for dd in (1, 2, 3):
            U[f"ce{dd}_s{s}"] = cez[f"d{dd}_s{s}"][rr, tt].astype(np.float64)
    assert all(np.isfinite(U[f"ce{dd}_s{s}"]).all() for dd in (1, 2, 3) for s in seeds)
    U["fold"] = np.random.default_rng(SEED_FOLDS).permutation(R)[rr] % N_FOLDS if False else \
        (np.random.default_rng(SEED_FOLDS).permutation(R) % N_FOLDS)[rr]
    return U


def gains(U, s, ce=None):
    c = ce or U
    c1, c2, c3 = c[f"ce1_s{s}"], c[f"ce2_s{s}"], c[f"ce3_s{s}"]
    return {"g12": c1 - c2, "g23": c2 - c3, "g13": c1 - c3}


def onehot(v, n):
    o = np.zeros((len(v), n), np.float32)
    ok = (v >= 0) & (v < n)
    o[np.flatnonzero(ok), v[ok]] = 1.0
    return o


def explicit_features(U):
    """F1's additions (everything but the target-encoded token id)."""
    t = U["t"].astype(np.float32) / 1000.0
    tc, oc, tb = U["tc"], U["oc"], U["tb"]
    mvals = sorted(set(np.unique(U["mods"][U["mods"] > 0]).tolist()))
    mix = {m: i for i, m in enumerate(mvals)}
    nb = int(tb.max()) + 1
    earlier = np.zeros((U["N"], len(mvals)), np.float32)
    for i in range(U["N"]):
        for mm in U["bmods"][U["row"][i]][:tb[i]]:
            earlier[i, mix[mm]] = 1.0
    cols = [t[:, None], (t ** 2)[:, None], onehot(tc // 14, 14), onehot(tc % 14, 14),
            onehot(np.where(oc >= 0, oc // 14, -1), 14), onehot(np.where(oc >= 0, oc % 14, -1), 14),
            onehot(tb, nb), onehot(np.array([mix.get(m, -1) for m in U["imod"]]), len(mvals)),
            onehot(np.array([mix[m] for m in U["lmod"]]), len(mvals)), earlier,
            (tc == 0).astype(np.float32)[:, None], tb.astype(np.float32)[:, None]]
    scal = np.stack([U["t"], tc // 14, tc % 14, np.where(oc >= 0, oc // 14, -1), np.where(oc >= 0, oc % 14, -1), tb,
                     U["imod"], U["lmod"], (tc == 0)], 1).astype(np.float32)
    return np.hstack(cols), np.hstack([scal, earlier])


def same_patch(U, x0):
    """F3's additions: x0 at the earlier blocks' positions holding the target's cell (mean, last), the cosine of own x0
    to them (mean, max), their count."""
    N, D = U["N"], x0.shape[-1]
    mean = np.zeros((N, D), np.float32)
    last = np.zeros((N, D), np.float32)
    cosm = np.zeros(N, np.float32)
    cosx = np.zeros(N, np.float32)
    cnt = U["tb"].astype(np.float32)
    own = U["X0"]
    on = own / (np.linalg.norm(own, axis=1, keepdims=True) + 1e-6)
    for i in np.flatnonzero(U["tb"] > 0):
        r, b, c = U["row"][i], U["tb"][i], U["tc"][i]
        pos = [U["starts"][r][j] + c for j in range(b)]
        v = np.asarray(x0[r, pos], np.float32)
        mean[i], last[i] = v.mean(0), v[-1]
        cs = (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)) @ on[i]
        cosm[i], cosx[i] = cs.mean(), cs.max()
    return mean, last, np.stack([cosm, cosx, cnt], 1)


def neighbour(U, g_full):
    """N: the realised gain (a full [R, L] array, seed 0) at the earlier blocks' positions predicting the target's cell:
    mean, last, count. Not legal in one forward; description."""
    N = U["N"]
    o = np.zeros((N, 3), np.float32)
    o[:, 2] = U["tb"]
    for i in np.flatnonzero(U["tb"] > 0):
        r, b, c = U["row"][i], U["tb"][i], U["tc"][i]
        pos = [U["starts"][r][j] + c - 1 for j in range(b)]
        v = g_full[r, pos]
        o[i, 0], o[i, 1] = v.mean(), v[-1]
    return o


def build_blocks(U):
    """Every feature block, float32 [N, *], standardised later per set."""
    d = U["dir"]
    x0 = np.load(d / "x0.npy", mmap_mode="r")
    h1 = np.load(d / "h1.npy", mmap_mode="r")
    m = np.load(d / "meta_arrays.npz")
    rr, tt = U["row"], U["t"]
    B = {}
    B["x0"] = np.asarray(x0[rr, tt], np.float32)
    U["X0"] = B["x0"]
    B["h1"] = np.asarray(h1[rr, tt], np.float32)
    B["att0"] = m["att0"][rr, tt].astype(np.float32)
    B["att1"] = m["att1"][rr, tt].astype(np.float32)
    B["expl"], B["expl_scal"] = explicit_features(U)
    sp_mean, sp_last, sp_sc = same_patch(U, x0)
    B["sp_mean"], B["sp_last"], B["sp_sc"] = sp_mean, sp_last, sp_sc
    lm = np.load(d / "lm_head.npy", mmap_mode="r")
    B["lab_emb"] = np.asarray(lm[U["id_lab"]], np.float32)
    mvals = sorted(set(np.unique(U["mods"][U["mods"] > 0]).tolist()))
    B["lab_mod"] = onehot(np.array([mvals.index(mm) for mm in U["lmod"]]), len(mvals))
    return B


FSET_BLOCKS = {"F0": ["x0"], "F1": ["x0", "expl"], "F2": ["x0", "expl", "att0"],
               "F2p": ["x0", "expl", "att0", "h1", "att1"], "F3": ["x0", "expl", "att0", "sp_mean", "sp_last", "sp_sc"],
               "O": ["lab_emb", "lab_mod"], "N": ["nb"]}
FSET_TE = {"F0": [], "F1": ["id_in"], "F2": ["id_in"], "F2p": ["id_in"], "F3": ["id_in"], "O": ["id_lab"], "N": []}


def standardise(X):
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 1e-8
    return ((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float32)


def te_columns(ids, y, fold, k):
    """Target encoding for outer fold k: fold-k tokens from all other folds; a token of fold j != k from the folds
    outside {j, k}. Mean shrunk to the training mean with TE_PRIOR pseudo-counts."""
    out = np.zeros(len(y))
    V = int(ids.max()) + 1
    for j in range(N_FOLDS):
        tr = (fold != j) & (fold != k) if j != k else (fold != k)
        sel = fold == j
        cnt = np.bincount(ids[tr], minlength=V)
        sm = np.bincount(ids[tr], weights=y[tr], minlength=V)
        mu = y[tr].mean()
        out[sel] = (sm[ids[sel]] + TE_PRIOR * mu) / (cnt[ids[sel]] + TE_PRIOR)
    return out


class FoldRidge:
    """Ridge with an unpenalised intercept from per-fold sufficient statistics. Static features X (standardised) share
    one eigendecomposition per training set across targets; target-dependent columns T (q of them, e.g. a target
    encoding) enter through the Schur complement."""

    def __init__(self, X, fold):
        self.X, self.fold = X, fold
        self.p = X.shape[1]
        self.G, self.s, self.n = [], [], []
        for j in range(N_FOLDS):
            Xj = X[fold == j]
            Gj = np.zeros((self.p, self.p))
            for c in range(0, len(Xj), 20000):
                xc = Xj[c:c + 20000].astype(np.float64)
                Gj += xc.T @ xc
            self.G.append(Gj)
            self.s.append(Xj.sum(0, dtype=np.float64))
            self.n.append(len(Xj))
        self.eig = {}

    def _train_eig(self, k):
        if k not in self.eig:
            G = sum(self.G[j] for j in range(N_FOLDS) if j != k)
            s = sum(self.s[j] for j in range(N_FOLDS) if j != k)
            n = sum(self.n[j] for j in range(N_FOLDS) if j != k)
            mu = s / n
            Gc = G - n * np.outer(mu, mu)
            e, V = np.linalg.eigh(Gc)
            self.eig[k] = (np.clip(e, 0, None), V, mu, n)
        return self.eig[k]

    def oof(self, y, T=None):
        """Out-of-fold predictions for every λ: [len(LAMS), N]. T: None or callable k -> [N, q] columns for outer k."""
        N = len(y)
        pred = np.zeros((len(LAMS), N))
        for k in range(N_FOLDS):
            e, V, mu, n = self._train_eig(k)
            tr, te = self.fold != k, self.fold == k
            ytr = y[tr]
            ym = ytr.mean()
            Xtr = self.X[tr]
            bx = Xtr.T.astype(np.float64) @ (ytr - ym) if False else _xty(Xtr, ytr - ym)
            Xte = self.X[te].astype(np.float64) - mu
            if T is None:
                Vb = V.T @ bx
                for li, lam in enumerate(LAMS):
                    beta = V @ (Vb / (e + lam * n))
                    pred[li, te] = ym + Xte @ beta
            else:
                Tk = T(k)
                Ttr, Tte = Tk[tr], Tk[te]
                tmu, tsd = Ttr.mean(0), Ttr.std(0) + 1e-12
                Ttr_c, Tte_c = (Ttr - tmu) / tsd, (Tte - tmu) / tsd
                C = _xty(Xtr, Ttr_c) - np.outer(mu * 0, 0) if False else _xtT(Xtr, Ttr_c, mu)
                Dm = Ttr_c.T @ Ttr_c
                bt = Ttr_c.T @ (ytr - ym)
                VC, Vb = V.T @ C, V.T @ bx
                for li, lam in enumerate(LAMS):
                    inv = 1.0 / (e + lam * n)
                    AiC = V @ (VC * inv[:, None])
                    Aib = V @ (Vb * inv)
                    S = Dm + lam * n * np.eye(Dm.shape[0]) - C.T @ AiC
                    bt_ = np.linalg.solve(S, bt - C.T @ Aib)
                    bx_ = Aib - AiC @ bt_
                    pred[li, te] = ym + Xte @ bx_ + Tte_c @ bt_
        return pred


def _xty(X, y):
    out = np.zeros(X.shape[1])
    for c in range(0, len(X), 20000):
        out += X[c:c + 20000].astype(np.float64).T @ y[c:c + 20000]
    return out


def _xtT(X, T, mu):
    """sum over rows of (x - mu) t^T for centred t (sum t = 0, so the mu term vanishes)."""
    out = np.zeros((X.shape[1], T.shape[1]))
    for c in range(0, len(X), 20000):
        out += X[c:c + 20000].astype(np.float64).T @ T[c:c + 20000]
    return out


def best_lambda(pred, y):
    mse = ((pred - y[None]) ** 2).mean(1)
    li = int(np.argmin(mse))
    return li, pred[li]


def hgb_oof(Xh, y, fold, T=None, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pred = np.zeros(len(y))
    iters = []
    for k in range(N_FOLDS):
        tr = np.flatnonzero(fold != k)
        te = fold == k
        sub = np.random.default_rng([seed, k]).choice(tr, min(HGB_SUB, len(tr)), replace=False)
        Xk = Xh if T is None else np.hstack([Xh, T(k)[:, None] if T(k).ndim == 1 else T(k)])
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                          random_state=seed)
        m.fit(Xk[sub], y[sub])
        pred[te] = m.predict(Xk[te])
        iters.append(int(m.n_iter_))
    return pred, iters


def ev_share(y, pred, rv):
    return float((np.var(y) - np.mean((y - pred) ** 2)) / rv)


def allocate(p12, p23, f, n):
    """Indices to depth 1 (lowest predicted g12) and depth 3 (highest predicted g23 among the rest), f*n each."""
    m = int(round(f * n))
    o1 = np.argsort(p12, kind="stable")[:m]
    rest = np.ones(n, bool)
    rest[o1] = False
    cand = np.flatnonzero(rest)
    o3 = cand[np.argsort(-p23[cand], kind="stable")[:m]]
    return o1, o3


def value_tokens(U, p12, p23, s, ce=None):
    """Per-token CE2 - CE(assigned) for each f, allocation within each fold; and the headline (f chosen per fold on the
    other folds). Returns {f: delta [N]}, headline delta [N], chosen f per fold."""
    c = ce or U
    c1, c2, c3 = c[f"ce1_s{s}"], c[f"ce2_s{s}"], c[f"ce3_s{s}"]
    fold = U["fold"]
    per_f = {}
    for f in FRACS:
        dl = np.zeros(U["N"])
        for k in range(N_FOLDS):
            idx = np.flatnonzero(fold == k)
            o1, o3 = allocate(p12[idx], p23[idx], f, len(idx))
            dl[idx[o1]] = c2[idx[o1]] - c1[idx[o1]]
            dl[idx[o3]] = c2[idx[o3]] - c3[idx[o3]]
        per_f[f] = dl
    head = np.zeros(U["N"])
    chosen = []
    for k in range(N_FOLDS):
        other = fold != k
        fk = max(FRACS, key=lambda f: per_f[f][other].sum())
        chosen.append(fk)
        head[fold == k] = per_f[fk][fold == k]
    return per_f, head, chosen


def boot_ci(U, delta, seed=0):
    """Mean of delta over tokens, with a 95% bootstrap interval over rows."""
    R = U["R"]
    srow = np.bincount(U["row"], weights=delta, minlength=R)
    nrow = np.bincount(U["row"], minlength=R).astype(float)
    W = np.random.default_rng(seed).multinomial(R, [1.0 / R] * R, size=N_BOOT).astype(np.float64)
    b = (W @ srow) / (W @ nrow)
    return float(delta.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pca_reduce(X, k=32, seed=0):
    sub = np.random.default_rng(seed).choice(len(X), min(50000, len(X)), replace=False)
    mu = X[sub].mean(0)
    _, _, Vt = np.linalg.svd((X[sub] - mu).astype(np.float64), full_matrices=False)
    return ((X - mu) @ Vt[:k].T.astype(np.float32)).astype(np.float32)


def hgb_matrix(B, fs, pcs):
    cols = []
    for b in FSET_BLOCKS[fs]:
        if b in ("x0", "h1", "sp_mean", "sp_last", "lab_emb"):
            cols.append(pcs[b])
        elif b == "expl":
            cols.append(B["expl_scal"])
        else:
            cols.append(B[b])
    return np.hstack(cols)


def planted_z(U, B, rv12):
    """C5: a nonlinear signal of F1/F2-only features, regressed off x0 within each label modality, variance 0.2 RV."""
    ent0 = B["att0"][:, 0]
    z = ((ent0 - ent0.mean()) / (ent0.std() + 1e-12)) * np.where(U["tc"] // 14 >= 7, 1.0, -1.0) \
        + np.cos(2 * np.pi * U["t"] / 198.0)
    X0 = B["x0"]
    for m in np.unique(U["lmod"]):
        s = U["lmod"] == m
        Xm = np.hstack([np.ones((s.sum(), 1)), X0[s].astype(np.float64)])
        beta, *_ = np.linalg.lstsq(Xm, z[s], rcond=None)
        z[s] = z[s] - Xm @ beta
    return z * np.sqrt(0.2 * rv12 / np.var(z))


def fit_unit(model, sset, fsets=FSETS, hgb=True, controls=True, controls_only=False):
    t0 = time.time()
    U = load_unit(model, sset)
    B = build_blocks(U)
    if controls_only:
        res = json.loads((U["dir"] / "fit_main.json").read_text())
        rv, s_val = res["rv"], res["value_seed"]
        pcs = {b: pca_reduce(B[b]) for b in ("x0", "h1", "sp_mean", "sp_last", "lab_emb")}

        def X_of(fs):
            return standardise(np.hstack([B[b] for b in FSET_BLOCKS[fs]]))
        P(f"== {model} {sset}: controls only, on fit_main.json")
        res["controls"] = run_controls(U, B, pcs, None, X_of, s_val, rv, hgb)
        res["seconds_controls"] = round(time.time() - t0, 1)
        (U["dir"] / "fit.json").write_text(json.dumps(res, indent=1))
        return res
    seeds = U["seeds"]
    G0 = gains(U, 0)
    G1 = gains(U, 1) if 1 in seeds else None
    s_val = 1 if 1 in seeds else 0
    rv = {g: (float(np.cov(G0[g], G1[g])[0, 1]) if G1 else float(np.var(G0[g]))) for g in TARGETS}
    var = {g: float(np.var(G0[g])) for g in TARGETS}
    P(f"== {model} {sset}: {U['N']} tokens, {U['R']} rows; RV/Var: " +
      ", ".join(f"{g} {rv[g]:.5f}/{var[g]:.5f}" for g in TARGETS))
    # the neighbour block needs full-row seed-0 gains
    cf = U["ce_full"]
    gfull = {"g12": cf["d1_s0"] - cf["d2_s0"], "g23": cf["d2_s0"] - cf["d3_s0"], "g13": cf["d1_s0"] - cf["d3_s0"]}
    res = {"model": model, "set": sset, "N": U["N"], "R": U["R"], "rv": rv, "var": var, "value_seed": s_val,
           "reliability_r": {g: (float(np.corrcoef(G0[g], G1[g])[0, 1]) if G1 else 1.0) for g in TARGETS},
           "fsets": {}, "lambda": {}}
    uni = np.zeros(U["N"])
    pcs = {b: pca_reduce(B[b]) for b in ("x0", "h1", "sp_mean", "sp_last", "lab_emb")}
    std = {}

    def X_of(fs):
        """The standardised design of a feature set, built on each call and never cached (memory: E1's F3 is 1.9 GB;
        a cache of every set OOM-killed a lane on 15 Dec, 18:01)."""
        if fs == "N":
            return None
        return standardise(np.hstack([B[b] for b in FSET_BLOCKS[fs]]))

    preds = {}
    for fs in fsets:
        tf = time.time()
        out = {}
        if fs == "N":
            for g in TARGETS:
                Xn = standardise(neighbour(U, gfull[g]))
                fr = FoldRidge(Xn, U["fold"])
                li, pr = best_lambda(fr.oof(G0[g]), G0[g])
                preds[("N", "ridge", g)] = pr
                out.setdefault("ridge", {})[g] = {"ev_share_rv": ev_share(G0[g], pr, rv[g]), "lambda": float(LAMS[li])}
        else:
            fr = FoldRidge(X_of(fs), U["fold"])
            for g in TARGETS:
                T = None
                if FSET_TE[fs]:
                    ids = U["id_in"] if FSET_TE[fs] == ["id_in"] else U["id_lab"]
                    T = (lambda k, ids=ids, y=G0[g]: te_columns(ids, y, U["fold"], k)[:, None])
                li, pr = best_lambda(fr.oof(G0[g], T), G0[g])
                preds[(fs, "ridge", g)] = pr
                out.setdefault("ridge", {})[g] = {"ev_share_rv": ev_share(G0[g], pr, rv[g]), "lambda": float(LAMS[li])}
            del fr
            if hgb:
                Xh = hgb_matrix(B, fs, pcs)
                for g in ("g12", "g23"):
                    T = None
                    if FSET_TE[fs]:
                        ids = U["id_in"] if FSET_TE[fs] == ["id_in"] else U["id_lab"]
                        T = (lambda k, ids=ids, y=G0[g]: te_columns(ids, y, U["fold"], k))
                    pr, its = hgb_oof(Xh, G0[g], U["fold"], T)
                    preds[(fs, "hgb", g)] = pr
                    out.setdefault("hgb", {})[g] = {"ev_share_rv": ev_share(G0[g], pr, rv[g]), "iters": its}
        for pm in ("ridge", "hgb"):
            if (fs, pm, "g12") not in preds:
                continue
            per_f, head, chosen = value_tokens(U, preds[(fs, pm, "g12")], preds[(fs, pm, "g23")], s_val)
            out[pm]["value_per_f"] = {f"{f:.3f}": float(v.mean()) for f, v in per_f.items()}
            out[pm]["value"] = boot_ci(U, head)
            out[pm]["chosen_f"] = chosen
            out[pm]["_head"] = head
            if s_val == 1:
                _, h0, _ = value_tokens(U, preds[(fs, pm, "g12")], preds[(fs, pm, "g23")], 0)
                out[pm]["value_seed0"] = float(h0.mean())
        res["fsets"][fs] = out
        P(f"  {fs:4} ({time.time() - tf:.0f}s): " + " | ".join(
            f"{pm} EV12 {out[pm]['g12']['ev_share_rv']:+.4f} EV23 {out[pm]['g23']['ev_share_rv']:+.4f} "
            f"value {out[pm]['value'][0]:+.5f} [{out[pm]['value'][1]:+.5f}, {out[pm]['value'][2]:+.5f}]"
            for pm in out if "value" in out[pm]))
    # the realised-gain oracle (seed-0 gains, read on the value seed) and a random allocation
    per_f, head, chosen = value_tokens(U, G0["g12"], G0["g23"], s_val)
    res["realised_oracle"] = {"value": boot_ci(U, head), "per_f": {f"{f:.3f}": float(v.mean()) for f, v in per_f.items()}}
    rnd = np.random.default_rng(SEED_CTRL).standard_normal((2, U["N"]))
    _, head_r, _ = value_tokens(U, rnd[0], rnd[1], s_val)
    res["random_allocation"] = {"value": boot_ci(U, head_r)}
    # paired differences against F0, per predictor; best predictor per set
    for fs, out in res["fsets"].items():
        for pm in out:
            if "_head" in out[pm] and fs != "F0" and pm in res["fsets"].get("F0", {}):
                out[pm]["minus_F0"] = boot_ci(U, out[pm]["_head"] - res["fsets"]["F0"][pm]["_head"])
        best = max((pm for pm in out if "value" in out[pm]), key=lambda pm: out[pm]["value"][0], default=None)
        if best:
            out["best"] = best
            f0b = res["fsets"].get("F0", {}).get("best")
            if f0b and fs != "F0":
                out["best_minus_F0best"] = boot_ci(U, out[best]["_head"] - res["fsets"]["F0"][f0b]["_head"])
    # C6: B0's within-modality ridge on x0, g13
    ev6, rv6 = 0.0, 0.0
    X0s = standardise(B["x0"])
    for m in np.unique(U["lmod"]):
        s = U["lmod"] == m
        fr = FoldRidge(X0s[s], U["fold"][s])
        y = G0["g13"][s]
        _, pr = best_lambda(fr.oof(y), y)
        ev6 += s.sum() * (np.var(y) - np.mean((y - pr) ** 2))
        rv6 += s.sum() * (float(np.cov(y, G1["g13"][s])[0, 1]) if G1 else float(np.var(y)))
    res["C6_within_modality_x0_g13_share_rv"] = float(ev6 / rv6)
    P(f"  C6 (B0's within-modality x0 ridge, g13): {ev6 / rv6:+.5f} of RV")
    heads = {f"{fs}|{pm}": out[pm].pop("_head") for fs, out in res["fsets"].items() for pm in list(out)
             if isinstance(out[pm], dict) and "_head" in out[pm]}
    np.savez_compressed(U["dir"] / "fit_heads.npz", row=U["row"], **heads)
    np.savez_compressed(U["dir"] / "fit_preds.npz", **{"|".join(k): v.astype(np.float32) for k, v in preds.items()})
    res["seconds"] = round(time.time() - t0, 1)
    (U["dir"] / "fit_main.json").write_text(json.dumps(res, indent=1))       # saved before the controls run
    if controls and model in ("R42", "R43"):
        res["controls"] = run_controls(U, B, pcs, std, X_of, s_val, rv, hgb)
    res["seconds"] = round(time.time() - t0, 1)
    (U["dir"] / "fit.json").write_text(json.dumps(res, indent=1))
    return res


def run_controls(U, B, pcs, std, X_of, s_val, rv, hgb):
    out = {}
    # C4: CEs permuted jointly over all scored tokens (every seed), F0, F2, F3 refit
    perm = np.random.default_rng(SEED_CTRL + 1).permutation(U["N"])
    Up = {f"ce{dd}_s{s}": U[f"ce{dd}_s{s}"][perm] for dd in (1, 2, 3) for s in U["seeds"]}
    Gp = gains(U, 0, Up)
    c4 = {}
    for fs in ("F0", "F2", "F3"):
        Xs = X_of(fs)
        fr = FoldRidge(Xs, U["fold"])
        pr = {}
        for g in ("g12", "g23", "g13"):
            T = None
            if FSET_TE[fs]:
                T = (lambda k, y=Gp[g]: te_columns(U["id_in"], y, U["fold"], k)[:, None])
            _, pr[g] = best_lambda(fr.oof(Gp[g], T), Gp[g])
        del fr, Xs
        e = {g: ev_share(Gp[g], pr[g], rv[g]) for g in pr}
        _, head, _ = value_tokens(U, pr["g12"], pr["g23"], s_val, Up)
        c4[f"{fs}|ridge"] = {"ev_share_rv": e, "value": boot_ci(U, head)}
        if hgb:
            Xh = hgb_matrix(B, fs, pcs)
            ph = {}
            for g in ("g12", "g23"):
                T = (lambda k, y=Gp[g]: te_columns(U["id_in"], y, U["fold"], k)) if FSET_TE[fs] else None
                ph[g], _ = hgb_oof(Xh, Gp[g], U["fold"], T)
            _, head, _ = value_tokens(U, ph["g12"], ph["g23"], s_val, Up)
            c4[f"{fs}|hgb"] = {"ev_share_rv": {g: ev_share(Gp[g], ph[g], rv[g]) for g in ph}, "value": boot_ci(U, head)}
        P(f"  C4 shuffled {fs}: " + "; ".join(f"{k} EV12 {v['ev_share_rv']['g12']:+.4f} value {v['value'][0]:+.5f} "
                                              f"[{v['value'][1]:+.5f}, {v['value'][2]:+.5f}]"
                                              for k, v in c4.items() if k.startswith(fs + "|")))
    max_ev = max(v["ev_share_rv"][g] for v in c4.values() for g in v["ev_share_rv"])
    any_beat = any(v["value"][1] > 0 and v["value"][0] > 0 for v in c4.values())
    out["C4"] = {"fits": c4, "max_ev_share": max_ev, "any_beats_uniform": any_beat,
                 "pass": bool(max_ev <= 0.01 and not any_beat)}
    # C5: planted z (variance 0.2 RV(g12)) into CE1 + z, CE3 - z, every seed
    z = planted_z(U, B, rv["g12"])
    Uz = {}
    for s in U["seeds"]:
        Uz[f"ce1_s{s}"], Uz[f"ce2_s{s}"], Uz[f"ce3_s{s}"] = U[f"ce1_s{s}"] + z, U[f"ce2_s{s}"], U[f"ce3_s{s}"] - z
    Gz = gains(U, 0, Uz)
    Go = gains(U, 0)
    vz = float(np.var(z))
    c5 = {}
    for fs, pms in (("F0", ("ridge",)), ("F2", ("ridge", "hgb") if hgb else ("ridge",))):
        for pm in pms:
            pr = {}
            if pm == "ridge":
                fr = FoldRidge(X_of(fs), U["fold"])
                for g in ("g12", "g23"):
                    T = (lambda k, y=Gz[g]: te_columns(U["id_in"], y, U["fold"], k)[:, None]) if FSET_TE[fs] else None
                    _, pr[g] = best_lambda(fr.oof(Gz[g], T), Gz[g])
                    To = (lambda k, y=Go[g]: te_columns(U["id_in"], y, U["fold"], k)[:, None]) if FSET_TE[fs] else None
                    if g == "g12":
                        _, po = best_lambda(fr.oof(Go[g], To), Go[g])
                del fr
            else:
                Xh = hgb_matrix(B, fs, pcs)
                for g in ("g12", "g23"):
                    T = (lambda k, y=Gz[g]: te_columns(U["id_in"], y, U["fold"], k)) if FSET_TE[fs] else None
                    pr[g], _ = hgb_oof(Xh, Gz[g], U["fold"], T)
                To = (lambda k, y=Go["g12"]: te_columns(U["id_in"], y, U["fold"], k)) if FSET_TE[fs] else None
                po, _ = hgb_oof(Xh, Go["g12"], U["fold"], To)
            ev_rise = float((np.var(Gz["g12"]) - np.mean((Gz["g12"] - pr["g12"]) ** 2))
                            - (np.var(Go["g12"]) - np.mean((Go["g12"] - po) ** 2)))
            _, head, _ = value_tokens(U, pr["g12"], pr["g23"], s_val, Uz)
            c5[f"{fs}|{pm}"] = {"ev_rise_over_var_z": ev_rise / vz, "value": boot_ci(U, head)}
            P(f"  C5 planted {fs}|{pm}: EV rise {ev_rise / vz:+.3f} of Var(z); value {c5[f'{fs}|{pm}']['value'][0]:+.5f} "
              f"[{c5[f'{fs}|{pm}']['value'][1]:+.5f}, {c5[f'{fs}|{pm}']['value'][2]:+.5f}]")
    f2best = max((k for k in c5 if k.startswith("F2|")), key=lambda k: c5[k]["ev_rise_over_var_z"])
    out["C5"] = {"fits": c5, "var_z": vz, "F2_best": f2best,
                 "pass": bool(c5[f2best]["ev_rise_over_var_z"] >= 0.5 and c5["F0|ridge"]["ev_rise_over_var_z"] < 0.25
                              and c5[f2best]["value"][0] > 0 and c5[f2best]["value"][1] > 0)}
    P(f"  C4 pass {out['C4']['pass']}; C5 pass {out['C5']['pass']}")
    return out


def selftest():
    """Synthetic: a planted R^2 comes back from ridge and HGB; pure noise does not; the value of a perfect predictor is
    positive and of a random one negative under a convex bowl."""
    rng = np.random.default_rng(0)
    N, p = 40000, 30
    X = rng.standard_normal((N, p)).astype(np.float32)
    fold = rng.integers(0, N_FOLDS, N)
    y_sig = X[:, 0] * 0.5 + np.sin(X[:, 1] * 2) * 0.3
    y = y_sig + rng.standard_normal(N)
    fr = FoldRidge(standardise(X), fold)
    _, pr = best_lambda(fr.oof(y), y)
    ev_lin = 1 - np.mean((y - pr) ** 2) / np.var(y)
    _, pn = best_lambda(fr.oof(rng.standard_normal(N)), rng.standard_normal(N))
    ph, _ = hgb_oof(X, y, fold)
    ev_h = 1 - np.mean((y - ph) ** 2) / np.var(y)
    true_lin = np.var(X[:, 0] * 0.5) / np.var(y)
    true_all = np.var(y_sig) / np.var(y)
    ids = rng.integers(0, 50, N)
    yt = ids / 50.0 + rng.standard_normal(N)
    fr2 = FoldRidge(standardise(X[:, 5:8]), fold)
    T = (lambda k: te_columns(ids, yt, fold, k)[:, None])
    _, pt = best_lambda(fr2.oof(yt, T), yt)
    ev_te = 1 - np.mean((yt - pt) ** 2) / np.var(yt)
    true_te = np.var(ids / 50.0) / np.var(yt)
    P(f"ridge EV {ev_lin:.4f} (linear part {true_lin:.4f}); HGB EV {ev_h:.4f} (all {true_all:.4f}); "
      f"TE EV {ev_te:.4f} (true {true_te:.4f})")
    ok = abs(ev_lin - true_lin) < 0.01 and ev_h > true_lin + 0.5 * (true_all - true_lin) and abs(ev_te - true_te) < 0.01
    U = {"N": N, "fold": fold, "R": 200, "row": rng.integers(0, 200, N)}
    g12 = np.abs(rng.standard_normal(N)) * 0.05 + 0.01
    g23 = -np.abs(rng.standard_normal(N)) * 0.05 + 0.02
    U.update(ce2_s0=np.full(N, 5.0), ce1_s0=5.0 + g12, ce3_s0=5.0 - g23)
    _, hp, _ = value_tokens(U, g12, g23, 0)
    _, hr, _ = value_tokens(U, rng.standard_normal(N), rng.standard_normal(N), 0)
    P(f"value: perfect {hp.mean():+.5f}, random {hr.mean():+.5f}")
    ok &= hp.mean() > 0 and hr.mean() < 0
    P("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_fit(a):
    for u in a.units:
        m, s = u.split(":")
        if (OUT / f"{m}_{s}" / "fit.json").exists() and not a.force:
            P("skip, fitted:", u)
            continue
        if a.controls_only:
            if not (OUT / f"{m}_{s}" / "fit_main.json").exists():
                P("skip, no fit_main.json:", u)
                continue
            try:
                os.close(os.open(OUT / f"{m}_{s}" / "controls.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                P("skip, controls claimed by another lane:", u)
                continue
            fit_unit(m, s, hgb=not a.no_hgb, controls=True, controls_only=True)
            continue
        try:                                          # one lane per unit when several lanes run
            os.close(os.open(OUT / f"{m}_{s}" / "fit.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            if not a.force:
                P("skip, claimed by another lane:", u)
                continue
        fit_unit(m, s, hgb=not a.no_hgb, controls=not a.no_controls, controls_only=a.controls_only)
    return 0



def cmd_check3(a):
    """C3: A42's router pass on E1's chosen rows against Read-1's stored per-token CE (Titan X, fp32)."""
    d = OUT / "A42_e1"
    cap = json.loads((d / "capture.json").read_text())
    mine = np.load(d / "ce.npz")["dNone_s0"]
    # Reference: Read-1's TITAN V fp16 pass (same card and precision). Its Titan X fp32 pass, the reference first
    # named, is reported beside: A42's ties flip with precision (Read-1's own fp16 and fp32 passes agree on 68% of
    # depths, 0.033 nats apart), so it cannot pass a 0.005 bar on any card.
    rows = np.array(cap["rows_sel_dataset_index"])
    res = {}
    st32 = np.load(READ1 / "e1_A42" / f"checkpoint-{CKPT}" / "tokens_router.npz")
    st = np.load(READ1.parent / "e1_fp16" / "e1_A42" / f"checkpoint-{CKPT}" / "tokens_router.npz")
    for name, rr, src in (("same_rows", rows, st), ("control_rows_plus_one_batch", (rows + 4) % 4416, st),
                          ("described_fp32_titanx", rows, st32)):
        st_ = src
        ref = st_["ce"][rr].astype(np.float64)
        ok = st_["label_mod"][rr] > 0
        x = mine[:, :ref.shape[1]].astype(np.float64)
        dlt = np.abs(x[ok] - ref[ok])
        r = float(np.corrcoef(x[ok], ref[ok])[0, 1])
        res[name] = {"mean_abs": float(dlt.mean()), "max_abs": float(dlt.max()), "pearson": r,
                     "pass": bool(dlt.mean() < 0.005 and r > 0.999)}
    res["C3_pass"] = bool(res["same_rows"]["pass"] and not res["control_rows_plus_one_batch"]["pass"])
    (d / "check3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if res["C3_pass"] else 1


def cmd_report(a):
    """The table and the rule (notes section 1.4) from the fits; writes report.{json,md} in OUT."""
    fits = {}
    for m in MODELS:
        for st in ("e1", "pastis"):
            f = OUT / f"{m}_{st}" / "fit.json"
            if f.exists():
                fits[(m, st)] = json.loads(f.read_text())
    lines, doc = [], {"verdicts": {}, "seed_gap": {}, "u2_reference": {}, "controls": {}}

    def ce_tok(m, st, d, s):
        z = np.load(OUT / f"{m}_{st}" / "ce.npz")
        sc = np.load(OUT / f"{m}_{st}" / "meta_arrays.npz")["scored"]
        return z[f"d{d}_s{s}"][sc].astype(np.float64), sc

    for st in ("e1", "pastis"):
        if ("R42", st) not in fits or ("R43", st) not in fits:
            continue
        c42, sc42 = ce_tok("R42", st, 2, 1)
        c43, sc43 = ce_tok("R43", st, 2, 1)
        assert np.array_equal(sc42, sc43)
        gap = float(abs(c43.mean() - c42.mean()))
        doc["seed_gap"][st] = {"forced2_R43_minus_R42": float(c43.mean() - c42.mean()), "abs": gap}
        bar = max(0.002, 0.25 * gap)
        ctrl_ok = all(fits[(m, st)].get("controls", {}).get(c, {}).get("pass", False)
                      for m in ("R42", "R43") for c in ("C4", "C5"))
        doc["controls"][st] = {f"{m}|{c}": fits[(m, st)].get("controls", {}).get(c, {}).get("pass")
                               for m in ("R42", "R43") for c in ("C4", "C5")}
        orc = all(fits[(m, st)]["fsets"]["O"][fits[(m, st)]["fsets"]["O"]["best"]]["value"][1] > 0
                  for m in ("R42", "R43"))
        if ("U2", st) in fits:
            u2, _ = ce_tok("U2", st, 2, 0)
            doc["u2_reference"][st] = {m: float(u2.mean() - ce_tok(m, st, 2, 1)[0].mean()) for m in ("R42", "R43")}
        for fs in LEGAL:
            per = {}
            for m in ("R42", "R43"):
                o = fits[(m, st)]["fsets"][fs]
                b = o["best"]
                per[m] = {"best": b, "value": o[b]["value"], "minus_F0": o.get("best_minus_F0best"),
                          "beats": o[b]["value"][0] > 0 and o[b]["value"][1] > 0,
                          "adds": bool(o.get("best_minus_F0best") and o["best_minus_F0best"][0] > 0
                                       and o["best_minus_F0best"][1] > 0),
                          "big": o[b]["value"][0] >= bar}
            if all(per[m]["beats"] and per[m]["adds"] for m in per):
                v = "H-in supported" + (", worth feeding" if all(per[m]["big"] for m in per) else ", below the size bar")
            elif not any(per[m]["beats"] for m in per) and orc and ctrl_ok:
                v = "H-worth"
            else:
                v = "suggestive" if any(per[m]["beats"] for m in per) else \
                    ("H-worth (controls or oracle not met: not read)" if not (orc and ctrl_ok) else "H-worth")
            doc["verdicts"][f"{st}|{fs}"] = {"verdict": v, "bar": bar, **per}
    # the table
    lines.append("| set | model | feature set | EV g13 (ridge) | EV g12 best | EV g23 best | value vs uniform 2 [95%] | minus F0 [95%] |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for (m, st), r in sorted(fits.items(), key=lambda kv: (kv[0][1], list(MODELS).index(kv[0][0]))):
        for fs in FSETS:
            o = r["fsets"].get(fs)
            if not o:
                continue
            b = o.get("best")
            ev13 = o["ridge"]["g13"]["ev_share_rv"]
            ev12 = max(o[pm]["g12"]["ev_share_rv"] for pm in ("ridge", "hgb") if pm in o)
            ev23 = max(o[pm]["g23"]["ev_share_rv"] for pm in ("ridge", "hgb") if pm in o)
            val = o[b]["value"] if b else None
            d0 = o.get("best_minus_F0best")
            lines.append(f"| {st} | {m} | {fs}{' (' + b + ')' if b else ''} | {100 * ev13:.2f}% | {100 * ev12:.2f}% | "
                         f"{100 * ev23:.2f}% | " + (f"{val[0]:+.5f} [{val[1]:+.5f}, {val[2]:+.5f}]" if val else "-")
                         + " | " + (f"{d0[0]:+.5f} [{d0[1]:+.5f}, {d0[2]:+.5f}]" if d0 else "-") + " |")
        ro, ra = r["realised_oracle"]["value"], r["random_allocation"]["value"]
        lines.append(f"| {st} | {m} | realised gain (seed 0, read on seed {r['value_seed']}) | | | | "
                     f"{ro[0]:+.5f} [{ro[1]:+.5f}, {ro[2]:+.5f}] | |")
        lines.append(f"| {st} | {m} | random allocation | | | | {ra[0]:+.5f} [{ra[1]:+.5f}, {ra[2]:+.5f}] | |")
    md = "\n".join(lines)
    md += "\n\nVerdicts:\n" + "\n".join(f"- {k}: {v['verdict']} (bar {v['bar']:.4f})" for k, v in doc["verdicts"].items())
    md += "\n\nSeed gap (forced depth 2, seed-1 gates): " + json.dumps(doc["seed_gap"])
    md += "\nU2-trained minus R at depth 2: " + json.dumps(doc["u2_reference"])
    md += "\nControls: " + json.dumps(doc["controls"])
    md += "\nRV, reliability r and C6 per unit: " + json.dumps(
        {f"{m}|{st}": {"rv": r["rv"], "r": r["reliability_r"], "C6": r["C6_within_modality_x0_g13_share_rv"]}
         for (m, st), r in fits.items()})
    (OUT / "report.md").write_text(md + "\n")
    (OUT / "report.json").write_text(json.dumps(doc, indent=1, default=str))
    print(md)
    return 0


def cmd_blockshare(a):
    """Notes section 4 (router-ideas' idea 6): the between-(row, block) share of the reliable gain variance, and the
    value of a block-level oracle at equal compute against uniform 2 (whole blocks moved by their seed-0 block-mean
    gains, read on seed 1)."""
    out = {}
    for m in ("R42", "R43"):
        for st in ("e1", "pastis"):
            U = load_unit(m, st)
            key = U["row"].astype(np.int64) * 64 + U["tb"]
            _, b = np.unique(key, return_inverse=True)
            nb = np.bincount(b).astype(float)
            r = {}
            for g in TARGETS:
                y0, y1 = gains(U, 0)[g], gains(U, 1)[g]
                m0, m1 = (np.bincount(b, y0) / nb)[b], (np.bincount(b, y1) / nb)[b]
                rv = np.mean((y0 - y0.mean()) * (y1 - y1.mean()))
                rvb = np.mean((m0 - m0.mean()) * (m1 - m1.mean()))
                r[g] = {"rv": float(rv), "rv_between": float(rvb), "share": float(rvb / rv)}
            G0 = gains(U, 0)
            p12 = (np.bincount(b, G0["g12"]) / nb)[b]
            p23 = (np.bincount(b, G0["g23"]) / nb)[b]
            c1, c2, c3 = U["ce1_s1"], U["ce2_s1"], U["ce3_s1"]
            vals = {}
            for f in FRACS:
                o1, o3 = allocate(p12, p23, f, U["N"])        # block means tie within a block: whole blocks move
                dl = np.zeros(U["N"])
                dl[o1], dl[o3] = c2[o1] - c1[o1], c2[o3] - c3[o3]
                vals[f"{f:.3f}"] = boot_ci(U, dl)
            best = max(vals, key=lambda k: vals[k][0])
            r["block_oracle_value"] = vals
            r["block_oracle_best"] = {"f": best, "value": vals[best]}
            out[f"{m}|{st}"] = r
            P(f"{m} {st}: between share g12 {r['g12']['share']:.4f} g23 {r['g23']['share']:.4f} "
              f"g13 {r['g13']['share']:.4f}; block oracle best f {best}: {vals[best][0]:+.5f} "
              f"[{vals[best][1]:+.5f}, {vals[best][2]:+.5f}]")
    (OUT / "blockshare.json").write_text(json.dumps(out, indent=1))
    return 0

# ============================================================================================ main

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("capture")
    c.add_argument("--model", required=True, help=f"one of {sorted(MODELS)}, or any tag with --run-dir and --config")
    c.add_argument("--run-dir", type=Path, default=None, help="a random router's run (with --config, --depths)")
    c.add_argument("--config", default=None)
    c.add_argument("--depths", type=int, default=3, help="force depth 1..this; must be the model's number of passes")
    c.add_argument("--set", choices=("e1", "pastis"), required=True)
    c.add_argument("--smoke", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    c.add_argument("--ckpt", type=int, default=CKPT, help="the save to read (default 3300); another one writes "
                   "<model>_<set>_ck<N> (mor-warmup, plan 6.1.4.10)")
    f = sp.add_parser("fit")
    f.add_argument("units", nargs="+", help="MODEL:SET")
    f.add_argument("--no-hgb", action="store_true")
    f.add_argument("--no-controls", action="store_true")
    f.add_argument("--force", action="store_true")
    f.add_argument("--controls-only", action="store_true", help="C4 and C5 on a unit whose fit_main.json exists")
    sp.add_parser("selftest")
    sp.add_parser("check3")
    sp.add_parser("report")
    sp.add_parser("blockshare")
    a = ap.parse_args()
    if a.cmd == "capture":
        if (a.run_dir is None) != (a.config is None) or (a.run_dir is None) != (a.model in MODELS):
            ap.error(f"--model: one of {sorted(MODELS)}, or another tag with both --run-dir and --config")
        return cmd_capture(a)
    if a.cmd == "fit":
        return cmd_fit(a)
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "check3":
        return cmd_check3(a)
    if a.cmd == "report":
        return cmd_report(a)
    if a.cmd == "blockshare":
        return cmd_blockshare(a)


if __name__ == "__main__":
    sys.exit(main())
