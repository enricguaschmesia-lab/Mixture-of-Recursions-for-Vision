"""M-A4a: who attends to whom at each pass of the shared block, after MoR's Fig. 2(c) (11 Dec 2026).

Written 2026-12-11 12:03 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A4a, defined 11 Dec
11:51). Descriptive: it decides nothing. `.venv`; `run` on the GTX Titan X at fp32, one process per (model, set), against
the frozen tree the runs trained with (tree_mxg); `selftest` and `draw` on CPU.

THE MODEL. Layer 0, then the shared block of 3 layers run as passes 1-3 (MoRLlamaDecoderLayer, token choice,
recursion-wise caching, kv_sharing off), then the last layer. At pass p only tokens of depth >= p are packed into the
sequence, so they attend only to each other. MoR's Fig. 2(c) draws that as a token x key matrix per recursion step; here
it is measured.

ROWS. 64 per set, drawn with default_rng(0) without replacement and sorted: E1 (TF.eval_loader on the vanilla arm's rows,
as M-A1), and Read-1's PASTIS-7, CloudSen12 and KuroSiwo evaluation sets (thread1_mix.build_eval), in chunks of 8.
Checkpoint-3300, fp32. Models: A42, A43 (learned routers), R42 (random router: chunk 0 is drawn under G1's seed 1234,
then the unit reseeds 42 and the later chunks continue from it), U2
(the depth table that puts every token at depth 2: the control, passes 1-2 hold every token and pass 3 none; each
chunk's slot key and draw seed are set as TF.run_pass sets them, draw_seed(seed, "eval", chunk, 0)).

CAPTURE. A forward pre-hook (with kwargs) and a forward hook on each of the 9 attention modules of the shared block
(pass i, layer j), and a wrapper on the MoR layer's select_tokens_and_batch_with_padding that records which positions are
packed at each pass. In the hook the weights are recomputed from the module's own q, k, the rotary embedding and the
packed mask, as eager attention does (SDPA returns none), averaged over the 9 heads, and mapped back to the row's
positions. Kept:
  mass  [pass, layer, query depth, query modality, category]: the attention mass from each present, non-padding query
        token to (i) its own block (the same modality on E1), (ii) the same 14 x 14 cell in another image block (the map's
        source cell, or another date), (iii) keys outside every image block (BO, EO, date tokens), (iv) everything else;
        with query counts. Categories are exclusive, in the order (iii), (ii), (i), (iv).
  mm    [pass, layer, query modality, key modality]: block-to-block mass.
  kv    [pass, layer, modality, (|k|, |v|)]: the norm of each token's key and value over heads (R0's App. H.1 item).
  dense the head- and layer-averaged matrix at each pass for the first 2 drawn rows, with each pass's presence.

GATES (each with a control that must fail; a failed gate stops the unit, exit 1):
  G1 hooks change nothing: the first chunk's final hidden state (model.model; no logits are formed anywhere) with every
     hook equals an unhooked forward bitwise (same seed). Control: a hook adding 1e-3 to one attention module's output
     must change it.
  G2 the recomputed weights are the layer's: weights . V through o_proj equal the module's output on present, non-padding
     query rows (padding queries attend to everything under SDPA's unmasking) to a relative 1e-5, over every call.
     Control: head 0's weight rows rolled by one must miss by more than 1e-3.
  G3 presence follows depth: at pass p the packed positions are exactly the row's positions of depth >= p; every present
     non-padding query row sums to 1 within 1e-5 and puts exactly 0 on the packed batch's padding keys. (Revised 11 Dec,
     12:13, after U2's first unit and before any attention number was read: U2's table puts 980 of an E1 row's 990
     positions at depth 2 and the other 10, each block's last cell and its EO, whose next token is a delimiter, at
     depth 3, so "U2 packs every position at passes 1-2 and none at pass 3" was wrong about the table; that clause is
     dropped and U2's depth counts are recorded instead.) Control (revised 11 Dec, 12:07, after the first unit's control could not fire,
     before any of its numbers were read: at pass 1 every row packs every position, and on U2 every depth is 2): the
     comparison, run against the expected set with one position removed, must report a mismatch, for every model. Beside
     it, not gating: whether the next row's depths disagree at passes 2-3.
  G4 (selftest, CPU) the categories: a planted matrix sending each query's mass to the same cell of an earlier block must
     read (ii) = 1; the same plant with the cell transposed must read (ii) < 0.5.

OUTPUTS: /data/enric/reports/paper_c/mor_meeting/ma4a/{units/<model>_<set>.npz/.json, selftest.json, figs/, summary.md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma4a")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
MODELS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx"),
          "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43"),
          "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx"),
          "U2": (PH3 / "mxu2_m2_s42_20261208_1613", "eo_mor_mx/u2_mx")}
ROWS_CONFIG = "eo_terramesh/arm_b10ctrxnc_vanilla"
SETS = ("e1", "pastis", "cloudsen12", "kurosiwo")
CKPT, N_ROWS, CHUNK, N_DENSE, NMOD, NP, NL = 3300, 64, 8, 2, 11, 3, 3
CATS = ("own block", "same cell elsewhere", "BO/EO/dates", "rest")
MODNAME = {0: "delim", 1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC", 10: "map"}


# ---------------------------------------------------------------- layout and categories (CPU, shared with selftest)
def layout(mods):
    """mods [L] -> block id per position (-1 outside image blocks) and cell (0..195, -1 outside). A block is a run of
    one nonzero modality id of length >= 2, and every such run must be 196 long."""
    L = len(mods)
    block, cell = np.full(L, -1), np.full(L, -1)
    p, b = 0, 0
    while p < L:
        q = p
        while q < L and mods[q] == mods[p]:
            q += 1
        if mods[p] != 0 and q - p >= 2:
            assert q - p == 196, (int(mods[p]), q - p)
            block[p:q], cell[p:q] = b, np.arange(196)
            b += 1
        p = q
    return block, cell


def categories(mq, bq, cq, mk, bk, ck):
    """Query arrays [n] and key arrays [m] -> category per (query, key) [n, m], 0..3 as CATS."""
    C = np.full((len(mq), len(mk)), 3, dtype=np.int8)
    own = (bq[:, None] == bk[None, :]) & (bq[:, None] >= 0)
    same = (cq[:, None] == ck[None, :]) & (cq[:, None] >= 0) & (bq[:, None] != bk[None, :]) & (bk[None, :] >= 0)
    C[own] = 0
    C[same] = 1
    C[np.broadcast_to(bk[None, :] < 0, C.shape)] = 2
    return C


def masses(Wm, C):
    """Wm [n, m] attention, C [n, m] categories -> mass per query and category [n, 4]."""
    return np.stack([(Wm * (C == c)).sum(1) for c in range(4)], 1)


# ---------------------------------------------------------------- selftest (G4)
def cmd_selftest(_a):
    mods = np.array([0] + [1] * 196 + [0, 0] + [4] * 196 + [0, 0] + [5] * 196 + [0])
    block, cell = layout(mods)
    L = len(mods)
    res = {}
    for name, f in (("plant", lambda c: c), ("transposed", lambda c: (c % 14) * 14 + c // 14)):
        Wm = np.zeros((L, L))
        q = np.flatnonzero(block >= 1)
        first = np.flatnonzero(block == 0)
        Wm[q, first[f(cell[q])]] = 1.0      # each query's mass on a cell of block 0, which is earlier
        M = masses(Wm, categories(mods, block, cell, mods, block, cell))
        res[name] = float(M[q, 1].mean())
    ok = res["plant"] == 1.0 and res["transposed"] < 0.5
    res |= {"pass": bool(ok), "time": time.strftime("%F %T")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selftest.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res)
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- the GPU unit
def chunks(model_name, set_name, model):
    import torch
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    rng = np.random.default_rng(0)
    if set_name == "e1":
        from eo.eval import teacher_forced as TF
        from eo.generate import conditional as G
        _, cfg = G.build_model(ROWS_CONFIG, None, device="cpu")
        ds, _ = TF.eval_loader(cfg, num_workers=0)
        TF.check_layout(model, ds)
        idx = np.sort(rng.choice(len(ds), N_ROWS, replace=False))
        for c in range(0, N_ROWS, CHUNK):
            yield idx[c:c + CHUNK], torch.utils.data.default_collate([ds[int(i)] for i in idx[c:c + CHUNK]])
    else:
        from eo.data import thread1_mix as TM
        from verify_mor_mx_eval import compose_cfg
        sets = TM.build_eval(compose_cfg(MODELS[model_name][1], ["thread1.replay.record=null"]))
        ds = sets[set_name].ds
        idx = np.sort(rng.choice(len(ds), N_ROWS, replace=False))
        for c in range(0, N_ROWS, CHUNK):
            yield idx[c:c + CHUNK], TM.stack_trim([ds[int(i)] for i in idx[c:c + CHUNK]])


def cmd_run(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    path = OUT / "units" / f"{a.model}_{a.set}.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    assert json.loads((OUT / "selftest.json").read_text())["pass"], "G4 (selftest) has not passed"
    assert torch.cuda.device_count() == 1 and "GTX TITAN X" in torch.cuda.get_device_name(0)
    t0 = time.time()
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    run_dir, conf = MODELS[a.model]
    torch.manual_seed(42)
    model, _, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{CKPT}"))
    model.eval()
    layer = TF.find_mor_layers(model)[0]
    mm_mod = sys.modules[type(layer.block_list[0][0].self_attn).__module__]
    st = {"sel": {}, "in": {}, "rel": 0.0, "rel_ctrl": None, "rowsum": 0.0, "padmass": 0.0, "g3": True, "g3_ctrl": None,
          "g3_next_row_differs": False}
    acc = {"mass": np.zeros((NP, NL, 3, NMOD, 4)), "n": np.zeros((NP, NL, 3, NMOD)),
           "mm": np.zeros((NP, NL, NMOD, NMOD)), "mmn": np.zeros((NP, NL, NMOD)),
           "kv": np.zeros((NP, NL, NMOD, 2)), "kvn": np.zeros((NP, NL, NMOD))}
    dense, pres, dmods, ddepth = [], [], [], []
    cur = {}

    orig_sel = layer.select_tokens_and_batch_with_padding

    def sel(x, attention_mask=None, position_ids=None, cache_position=None, position_embeddings=None,
            top_expert_indices=None, index=None, **kw):
        out = orig_sel(x, attention_mask=attention_mask, position_ids=position_ids, cache_position=cache_position,
                       position_embeddings=position_embeddings, top_expert_indices=top_expert_indices, index=index, **kw)
        st["depth"] = top_expert_indices.detach().clone()
        st["sel"][index] = None if out[0] is None else (list(out[5]), [t.clone() for t in out[6]])
        return out

    def pre(i, j):
        def f(_m, _args, kwargs):
            st["in"][(i, j)] = (kwargs["hidden_states"], kwargs["attention_mask"], kwargs["position_embeddings"])
        return f

    def post(i, j):
        def f(mod, _args, _kwargs, out):
            h, mask, pe = st["in"].pop((i, j))
            process(mod, i, j, h, mask, pe, out[0])
        return f

    def process(mod, i, j, h, mask, pe, out):
        b, s, _ = h.shape
        hs = (b, s, -1, mod.head_dim)
        q = mod.q_proj(h).view(hs).transpose(1, 2)
        k = mod.k_proj(h).view(hs).transpose(1, 2)
        v = mod.v_proj(h).view(hs).transpose(1, 2)
        q, k = mm_mod.apply_rotary_pos_emb(q, k, *pe)
        kr, vr = mm_mod.repeat_kv(k, mod.num_key_value_groups), mm_mod.repeat_kv(v, mod.num_key_value_groups)
        w = torch.matmul(q, kr.transpose(2, 3)) * mod.scaling
        if mask is not None:
            w = w + mask[:, :, :, :s]
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)

        def through(ww):
            return mod.o_proj(torch.matmul(ww, vr).transpose(1, 2).reshape(b, s, -1))
        selb, sels = st["sel"][i]
        lens = [t.numel() for t in sels]
        rows = torch.zeros(b, s, dtype=torch.bool, device=h.device)
        for bb, n in enumerate(lens):
            rows[bb, :n] = torch.as_tensor(cur["rows"][selb[bb]]["real"][sels[bb].cpu().numpy()], device=h.device)
        o = through(w)
        rel = float((o - out)[rows].norm() / out[rows].norm())
        st["rel"] = max(st["rel"], rel)
        if st["rel_ctrl"] is None:
            w2 = w.clone()
            w2[:, 0] = w2[:, 0].roll(1, dims=1)
            st["rel_ctrl"] = float((through(w2) - out)[rows].norm() / out[rows].norm())
        wa = w.float().mean(1)                                   # head average [b, s, s]
        knorm = k.float().permute(0, 2, 1, 3).reshape(b, s, -1).norm(dim=-1)
        vnorm = v.float().permute(0, 2, 1, 3).reshape(b, s, -1).norm(dim=-1)
        for bb, n in enumerate(lens):
            r, pos = selb[bb], sels[bb].cpu().numpy()
            c = cur["rows"][r]
            real = c["real"][pos]
            Wm = wa[bb, :n, :n].double().cpu().numpy() * real[:, None]
            st["rowsum"] = max(st["rowsum"], float(np.abs(Wm[real].sum(1) - 1).max()))
            if n < s:
                st["padmass"] = max(st["padmass"], float(wa[bb, :n, n:][torch.as_tensor(real, device=h.device)].abs().max()))
            mq, bq, cq = c["mods"][pos], c["block"][pos], c["cell"][pos]
            dq = c["depth"][pos]
            M = masses(Wm, categories(mq, bq, cq, mq, bq, cq))
            np.add.at(acc["mass"][i, j], (dq[real] - 1, mq[real]), M[real])
            np.add.at(acc["n"][i, j], (dq[real] - 1, mq[real]), 1)
            Q = np.eye(NMOD)[mq] * real[:, None]
            acc["mm"][i, j] += Q.T @ Wm @ np.eye(NMOD)[mq]
            acc["mmn"][i, j] += Q.sum(0)
            kn, vn = knorm[bb, :n].double().cpu().numpy(), vnorm[bb, :n].double().cpu().numpy()
            acc["kv"][i, j, :, 0] += Q.T @ kn
            acc["kv"][i, j, :, 1] += Q.T @ vn
            acc["kvn"][i, j] += Q.sum(0)
            if c["dense"] is not None:
                c["dense"][i][np.ix_(pos, pos)] += Wm / NL
                c["pres"][i][pos[real]] = True

    handles = []
    layer.select_tokens_and_batch_with_padding = sel
    for i, blk in enumerate(layer.block_list):
        for j, dl in enumerate(blk):
            handles.append(dl.self_attn.register_forward_pre_hook(pre(i, j), with_kwargs=True))
            handles.append(dl.self_attn.register_forward_hook(post(i, j), with_kwargs=True))

    gates, ndone, nreal_total, depth_counts = {}, 0, 0, [0, 0, 0]
    with torch.no_grad():
        for ci, (rows_idx, batch) in enumerate(chunks(a.model, a.set, model)):
            inputs = {k: batch[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}
            if layer.eo_table is not None:               # U2: the table's slot key and eval draw seed, as TF.run_pass sets them
                from eo.train import depth_table as DT
                layer.eo_table_slot = DT.slot_key_for(layer.eo_table, batch, batch["modality_ids"]).cuda()
                layer.eo_table_seed = DT.draw_seed(layer.eo_table["seed"], "eval", ci, 0)
            mods = batch["modality_ids"].numpy()
            am = batch["attention_mask"].numpy().astype(bool)
            if ci == 0:                                          # G1 and its control
                for h_ in handles:
                    h_.remove()
                layer.select_tokens_and_batch_with_padding = orig_sel
                torch.manual_seed(1234)
                ref = model.model(**inputs).last_hidden_state
                bad = layer.block_list[1][0].self_attn.register_forward_hook(lambda _m, _i, o: (o[0] + 1e-3,) + tuple(o[1:]))
                torch.manual_seed(1234)
                ctrl = model.model(**inputs).last_hidden_state
                bad.remove()
                layer.select_tokens_and_batch_with_padding = sel
                handles = []
                for i, blk in enumerate(layer.block_list):
                    for j, dl in enumerate(blk):
                        handles.append(dl.self_attn.register_forward_pre_hook(pre(i, j), with_kwargs=True))
                        handles.append(dl.self_attn.register_forward_hook(post(i, j), with_kwargs=True))
            cur["rows"] = []
            st["sel"] = {}
            # the depths are known only inside the forward; process() reads them through cur, filled by a pre-hook
            # on the first attention module, which runs after the router and the first select
            for r in range(len(rows_idx)):
                block, cell = layout(mods[r])
                keep = ndone + r < N_DENSE
                L = mods.shape[1]
                cur["rows"].append({"mods": mods[r], "block": block, "cell": cell, "real": am[r], "depth": None,
                                    "dense": [np.zeros((L, L)) for _ in range(NP)] if keep else None,
                                    "pres": [np.zeros(L, bool) for _ in range(NP)] if keep else None})

            def fill_depth(_m, _args, _kwargs):
                d = st["depth"].cpu().numpy() + 1
                for r, c in enumerate(cur["rows"]):
                    c["depth"] = d[r]
            hd = layer.block_list[0][0].self_attn.register_forward_pre_hook(fill_depth, with_kwargs=True)
            if ci == 0:
                torch.manual_seed(1234)
            logits = model.model(**inputs).last_hidden_state
            hd.remove()
            if ci == 0:
                gates["G1"] = {"equal": bool(torch.equal(logits, ref)), "control_differs": not bool(torch.equal(ctrl, ref))}
                gates["G1"]["pass"] = gates["G1"]["equal"] and gates["G1"]["control_differs"]
                del ref, ctrl
                torch.manual_seed(42)                            # the unit's draws continue from its seed, as stated
            # G3: presence follows depth, and its control
            d = st["depth"].cpu().numpy()
            for p in range(NP):
                if st["sel"].get(p) is None:
                    want = [np.flatnonzero(d[r] >= p) for r in range(len(d))]
                    st["g3"] &= all(w.size == 0 for w in want)
                    continue
                selb, sels = st["sel"][p]
                for bb, r in enumerate(selb):
                    got = sels[bb].cpu().numpy()
                    st["g3"] &= np.array_equal(got, np.flatnonzero(d[r] >= p))
                    if p >= 1 and len(d) > 1:
                        st["g3_next_row_differs"] |= not np.array_equal(got, np.flatnonzero(d[(r + 1) % len(d)] >= p))
                    if st["g3_ctrl"] is None and got.size > 0:
                        st["g3_ctrl"] = not np.array_equal(got, np.flatnonzero(d[r] >= p)[1:])
            for r, c in enumerate(cur["rows"]):
                if c["dense"] is not None:
                    dense.append(np.stack(c["dense"]).astype(np.float16))
                    pres.append(np.stack(c["pres"]))
                    dmods.append(c["mods"].astype(np.int8))
                    ddepth.append(c["depth"].astype(np.int8))
            for dd in (1, 2, 3):
                depth_counts[dd - 1] += int(((d + 1) == dd)[am].sum())
            ndone += len(rows_idx)
            nreal_total += int(am.sum())
            print(a.model, a.set, "chunk", ci, ndone, "rows", round(time.time() - t0), "s", flush=True)

    for h_ in handles:
        h_.remove()
    layer.select_tokens_and_batch_with_padding = orig_sel
    gates["G2"] = {"max_rel": st["rel"], "control_rel": st["rel_ctrl"],
                   "pass": st["rel"] <= 1e-5 and (st["rel_ctrl"] or 0) > 1e-3}
    gates["G3"] = {"presence_equals_depth": bool(st["g3"]), "max_rowsum_err": st["rowsum"],
                   "max_pad_mass": st["padmass"], "control_differs": bool(st["g3_ctrl"]),
                   "next_row_differs_at_passes_2_3": bool(st["g3_next_row_differs"]),
                   "pass": bool(st["g3"]) and st["rowsum"] <= 1e-5 and st["padmass"] == 0.0 and bool(st["g3_ctrl"])}
    ok = all(g["pass"] for g in gates.values())
    L = max(x.shape[-1] for x in dense)
    meta = {"model": a.model, "set": a.set, "ckpt": CKPT, "loaded": str(loaded), "card": torch.cuda.get_device_name(0),
            "rows": ndone, "real_tokens": nreal_total, "depth_counts_real_positions": depth_counts, "seconds": round(time.time() - t0), "gates": gates, "pass": ok,
            "tree": TREE, "torch": torch.__version__}
    path.parent.mkdir(parents=True, exist_ok=True)
    pad = lambda x, fill: np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, L - x.shape[-1])], constant_values=fill)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **acc, dense=np.stack([np.pad(x, ((0, 0), (0, L - x.shape[1]), (0, L - x.shape[2])))
                                                    for x in dense]),
                        pres=np.stack([pad(x, False) for x in pres]), dmods=np.stack([pad(x, 0) for x in dmods]),
                        ddepth=np.stack([pad(x, 0) for x in ddepth]))
    tmp.rename(path)
    print(json.dumps(meta, indent=1))
    if not ok:
        path.with_suffix(".FAILED.json").write_text(json.dumps(meta, indent=1) + "\n")
        sys.exit(1)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


# ---------------------------------------------------------------- figures and the summary (CPU)
def cmd_draw(_a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    figs = OUT / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    lines = [f"# M-A4a, attention per pass ({time.strftime('%F %T')})", "",
             "Mass from each present query to (i) own block, (ii) the same cell in another image block, (iii) BO/EO/"
             "dates, (iv) the rest; mean over the shared block's 3 layers and over queries; per pass and query depth.", ""]
    U = {}
    for m in MODELS:
        for s in SETS:
            f = OUT / "units" / f"{m}_{s}.npz"
            if f.exists() and f.with_suffix(".json").exists():
                U[m, s] = np.load(f)
    for s in SETS:
        lines += [f"## {s}", "", "| model | pass | query depth | queries | " + " | ".join(CATS) + " |",
                  "|---|---|---|---|" + "---|" * 4]
        for m in MODELS:
            if (m, s) not in U:
                continue
            z = U[m, s]
            for p in range(NP):
                for d in range(p, 3):
                    n = z["n"][p, :, d].sum(-1)            # per layer
                    if n.sum() == 0:
                        continue
                    msum = z["mass"][p, :, d].sum(1)       # [layer, 4]
                    mean = (msum / np.maximum(n, 1)[:, None]).mean(0)
                    lines.append(f"| {m} | {p + 1} | {d + 1} | {int(n[0])} | " + " | ".join(f"{x:.3f}" for x in mean) + " |")
        lines.append("")
        # Fig. 2(c)'s panels: the drawn rows, models x passes
        for r in range(N_DENSE):
            ms = [m for m in MODELS if (m, s) in U]
            fig, ax = plt.subplots(len(ms), NP, figsize=(4 * NP, 4 * len(ms)), squeeze=False)
            for a_, m in enumerate(ms):
                z = U[m, s]
                for p in range(NP):
                    D = z["dense"][r, p].astype(np.float32)
                    pr = z["pres"][r, p]
                    img = np.where(pr[:, None] & pr[None, :], D, np.nan)
                    axx = ax[a_, p]
                    axx.set_facecolor("0.85")
                    if np.isfinite(img).any() and np.nanmax(img) > 0:
                        axx.imshow(np.where(img > 0, img, np.nan), norm=LogNorm(1e-5, 1), cmap="magma_r",
                                   interpolation="nearest")
                    for e in np.flatnonzero(np.diff(z["dmods"][r].astype(int)) != 0):
                        axx.axhline(e + 0.5, lw=0.3, c="c")
                        axx.axvline(e + 0.5, lw=0.3, c="c")
                    axx.set_title(f"{m} pass {p + 1}: {int(pr.sum())} tokens", fontsize=8)
                    axx.set_xticks([])
                    axx.set_yticks([])
            fig.suptitle(f"M-A4a {s}, drawn row {r}: query (row) x key (column), head- and layer-averaged; grey = absent")
            fig.tight_layout()
            fig.savefig(figs / f"ma4a_{s}_row{r}.png", dpi=110)
            plt.close(fig)
        # block-to-block mass
        ms = [m for m in MODELS if (m, s) in U]
        fig, ax = plt.subplots(len(ms), NP, figsize=(3.2 * NP, 3 * len(ms)), squeeze=False)
        for a_, m in enumerate(ms):
            z = U[m, s]
            present = np.flatnonzero(z["mmn"].sum((0, 1)) > 0)
            for p in range(NP):
                n = z["mmn"][p].sum(0)
                M = z["mm"][p].sum(0) / np.maximum(n, 1)[:, None]
                ax[a_, p].imshow(M[np.ix_(present, present)], vmin=0, vmax=1, cmap="viridis")
                lab = [MODNAME.get(int(x), str(x)) for x in present]
                ax[a_, p].set_xticks(range(len(present)), lab, rotation=90, fontsize=6)
                ax[a_, p].set_yticks(range(len(present)), lab, fontsize=6)
                ax[a_, p].set_title(f"{m} pass {p + 1}", fontsize=8)
        fig.suptitle(f"M-A4a {s}: mean mass from query modality (row) to key modality (column)")
        fig.tight_layout()
        fig.savefig(figs / f"ma4a_{s}_blocks.png", dpi=110)
        plt.close(fig)
    lines += ["## Key and value norms (mean over tokens, layer 1 of the block)", "", "| model | set | pass | modality | |k| | |v| |",
              "|---|---|---|---|---|---|"]
    for (m, s), z in U.items():
        for p in range(NP):
            for md in np.flatnonzero(z["kvn"][p, 0] > 0):
                k_, v_ = z["kv"][p, 0, md] / z["kvn"][p, 0, md]
                lines.append(f"| {m} | {s} | {p + 1} | {MODNAME.get(int(md), md)} | {k_:.2f} | {v_:.2f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / "summary.md", len(U), "units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "draw"])
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--set", choices=SETS)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "run": cmd_run, "draw": cmd_draw}[a.cmd](a)


if __name__ == "__main__":
    main()
