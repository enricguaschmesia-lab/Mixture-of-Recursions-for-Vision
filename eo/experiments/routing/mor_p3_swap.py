#!/usr/bin/env python
"""Paper C, MoR, image features: the swap test, the code or its company. Design, rules and gates:
/data/enric/reports/paper_c/mor_router_inputs/notes/mor-features.md §R10 (amendment F-A7, 2026-12-21 13:46 CET),
fixed before any number of it. Runs in .venv, on the CPU only: every subcommand refuses a visible card.

F-A6 (§R8-§R9) found the learned routers' frequency coupling carried by what layer 0 writes. Layer 0 writes from two
sources: the code at the position (its attention to itself, its MLP) and its company (the earlier positions its causal
attention reads, and the position's place in the sequence). The swap puts another code c' at an E1 position p and
recomputes layer 0 there alone. The earlier positions' keys and values do not depend on the token at p, so they are the
row's own; the swapped token's query, key, value, residual and MLP are its own. The router then reads the swapped input.

    selftest  planted depth functions on the real frames, contexts and probes: the read's own verdict function must find
              code, company, both and neither (F-A7's selftest; no model)
    run       --model A42|A43: the own design (every E1 code in 128 contexts of its modality) and the company design (30
              probe codes in 5 cells of every E1 code) over E1's 4,416 rows at checkpoint-3300, with gates GS0-GS3.
              --max-batches N: a smoke run (gates and timing only, under swap/smoke, never read)
    read      F-A7's rules, the descriptive reads, tables T22-T23 (appended to features/tables.md after T21), fig_swap.png
    tables    T22-T23 and the figure again, from the stored read.json

--save 990 (run, read, tables): F-A9's rerun at checkpoint-990 (mor-features.md §R13, §R15). The weights are that
checkpoint's, the reference depth is M-A1's fp32 capture at 990 (behind F-A9's gates), F-A7's rules read the modalities
coupled at 990 on both seeds, §R15's descriptive reads D1-D3 are added, and the outputs go to swap/s990/ (table T27,
appended after T26). The default, 3300, is F-A7's run, unchanged.

Outputs: /data/enric/reports/paper_c/mor_point2/features/swap/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mor_p3_freq as FQ      # noqa: E402  F-A6's helpers: frames, frequencies, Spearman, the checkpoints, the router

OUT = FQ.FEAT / "swap"
A_, MODS, SEED = FQ.A_, FQ.MODS, FQ.SEED
N_OWN, K_CELLS, P_PROBES = 128, 5, 30
SEED_OWN, SEED_CELLS, SEED_PROBES = 20261222, 20261223, 20261224
SHARE = 0.5
TOL_X, CTRL_X, TOL_D, CTRL_D = 1e-4, 1e-3, 1e-4, 1e-3
CHUNK = 2048
GS1_ROWS = (0, 4032)          # the first row of the two batches GS1 checks: rows 0-3 and S1GRD's rows 4032-4035
SAVE = 3300                   # F-A7's checkpoint; F-A9 reruns the swap at 990 (mor-features.md §R13, §R15)
D_T = 0.1                     # §R15's D1/D2 split: |kappa at the save| >= 0.1 on that seed (F-A6's coupling threshold)
C1, C2, TX, TX2, GR = FQ.C1, FQ.C2, FQ.TX, FQ.TX2, FQ.GR
say, spearman, kappa_ci = FQ.say, FQ.spearman, FQ.kappa_ci


def out_dir_for(save):
    """F-A7's outputs at 3300 stay in swap/; a rerun at another save (F-A9) writes swap/s<save>/."""
    return OUT if save == SAVE else OUT / f"s{save}"


def reference(body, save):
    """The router's real expected depth at every E1 position (4,416 x 989): Tier X's CPU pass at 3300 (F-A7); at another
    save, M-A1's fp32 capture with D computed as F-A9 computes it, behind F-A9's gates GK0-GK2."""
    if save == SAVE:
        return np.load(FQ.OUT / f"x_{body}.npz")["D_real"]
    import mor_p3_kappa as KP
    if not json.loads((KP.OUT / "gates.json").read_text())["all_pass"]:
        raise SystemExit("F-A9's capture gates do not pass")
    _, D, _, _ = KP.capture(body, save)
    return D


def coupling_at(save):
    """{modality: (sign, {seed: kappa_real})}. At 3300: F-A6's coupling and Tier X's kappa. At another save: F-A9's
    kappa at that save, coupled iff >= 0.1 on both seeds (+1) or <= -0.1 on both (-1), F-A6's rule (§R15)."""
    if save == SAVE:
        fr = json.loads((FQ.OUT / "read.json").read_text())["per_modality"]
        return {n: (int(fr[n]["coupled"]), {b: fr[n][b]["k_real"] for b in A_}) for n in MODS.values()}
    import mor_p3_kappa as KP
    kr = json.loads((KP.OUT / "read.json").read_text())["per_modality"]
    out = {}
    for n in MODS.values():
        k = {b: kr[n]["by_seed"][b]["saves"][str(save)]["kappa"] for b in A_}
        sg = 1 if all(v >= KP.STATUS_T for v in k.values()) else (-1 if all(v <= -KP.STATUS_T for v in k.values()) else 0)
        out[n] = (sg, k)
    return out


# ================================================================================================= the designs

def design():
    """F-A7's two designs per modality, from E1's frame; the same for both seeds.
    own:  N_OWN contexts drawn uniformly from the modality's E1 cells (seed SEED_OWN, one stream per modality);
    comp: K_CELLS of every E1 code's own cells (seed SEED_CELLS), each filled with P_PROBES probe codes, 3 from each
          decile of log f among the modality's E1 codes (seed SEED_PROBES); deciles by rank, so each holds a tenth."""
    off, K = FQ.vocab()
    _, lf = FQ.freqs()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    des = {}
    for m, (r, p, c) in frame.items():
        codes = e1c[m][0]
        y = lf[m][codes]
        g = np.random.default_rng([SEED_OWN, m])
        k = np.sort(g.choice(len(r), N_OWN, replace=False))
        own = {"rows": r[k], "pos": p[k], "orig": c[k]}
        g = np.random.default_rng([SEED_CELLS, m])
        order = np.argsort(c, kind="stable")
        cs = c[order]
        lo, hi = np.searchsorted(cs, codes, "left"), np.searchsorted(cs, codes, "right")
        cells = np.empty((len(codes), K_CELLS), np.int64)
        for i, (a, b) in enumerate(zip(lo, hi)):
            cells[i] = order[a + np.sort(g.choice(b - a, K_CELLS, replace=False))]
        assert (c[cells] == codes[:, None]).all()
        g = np.random.default_rng([SEED_PROBES, m])
        rk = np.argsort(np.argsort(y, kind="stable"), kind="stable")
        dec = rk * 10 // len(codes)
        probes = np.concatenate([np.sort(g.choice(codes[dec == q], P_PROBES // 10, replace=False)) for q in range(10)])
        des[m] = {"codes": codes, "y": y, "own": own, "cells": cells, "comp_rows": r[cells], "comp_pos": p[cells],
                  "probes": probes}
    return des, off, K, lf, frame


def worklists(des):
    """Row-sorted work: company contexts (row, pos, m, code index, slot) and own contexts (row, pos, m, k)."""
    comp = []
    for m, d in des.items():
        n = len(d["codes"])
        comp.append(np.stack([d["comp_rows"].ravel(), d["comp_pos"].ravel(), np.full(n * K_CELLS, m),
                              np.repeat(np.arange(n), K_CELLS), np.tile(np.arange(K_CELLS), n)], 1))
    comp = np.concatenate(comp)
    comp = comp[np.lexsort((comp[:, 1], comp[:, 0]))]
    own = np.concatenate([np.stack([d["own"]["rows"], d["own"]["pos"], np.full(N_OWN, m), np.arange(N_OWN)], 1)
                          for m, d in des.items()])
    own = own[np.lexsort((own[:, 1], own[:, 0]))]
    return comp, own


# ================================================================================================= layer 0 by hand

class Layer0:
    """Layer 0 for a token swapped in at one position of a row, the row's own keys and values before it. The same
    operations as LlamaDecoderLayer (RMSNorm, q/k/v, RoPE, causal softmax attention with the KV heads interleaved,
    o_proj, residual, RMSNorm, SwiGLU MLP, residual), in fp32."""

    def __init__(self, model):
        import torch
        from transformers.models.llama.modeling_llama import rotate_half
        self.torch, self.rotate_half = torch, rotate_half
        c = model.config
        L = model.model.layers[0]
        a = L.self_attn
        assert c.hidden_act == "silu" and not getattr(c, "attention_bias", False) and not getattr(c, "mlp_bias", False)
        assert a.q_proj.bias is None and a.k_proj.bias is None and a.v_proj.bias is None and a.o_proj.bias is None
        self.eps = float(c.rms_norm_eps)
        self.nh, self.nkv, self.hd = int(c.num_attention_heads), int(c.num_key_value_heads), int(c.head_dim)
        self.rep = self.nh // self.nkv
        self.scale = float(a.scaling)
        g = lambda t: t.detach().float()                                             # noqa: E731
        self.Wq, self.Wk, self.Wv, self.Wo = g(a.q_proj.weight), g(a.k_proj.weight), g(a.v_proj.weight), g(a.o_proj.weight)
        self.w_in, self.w_post = g(L.input_layernorm.weight), g(L.post_attention_layernorm.weight)
        self.Wg, self.Wu, self.Wd = g(L.mlp.gate_proj.weight), g(L.mlp.up_proj.weight), g(L.mlp.down_proj.weight)
        self.W = g(model.model.embed_tokens.weight)
        self.rot = model.model.rotary_emb

    def rms(self, v, w):
        return w * (v * self.torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps))

    def proj(self, ids):
        """Per token: embedding, and its query, key and value before RoPE (they do not depend on the position)."""
        e = self.W[ids]
        h = self.rms(e, self.w_in)
        n = len(ids)
        return (e, (h @ self.Wq.T).view(n, self.nh, self.hd), (h @ self.Wk.T).view(n, self.nkv, self.hd),
                (h @ self.Wv.T).view(n, self.nkv, self.hd))

    def rows(self, ids, pos_ids):
        """Every position's key (after RoPE) and value, and cos/sin, for rows ids (B, L) at positions pos_ids."""
        e = self.W[ids]
        h = self.rms(e, self.w_in)
        B, L = ids.shape
        k = (h @ self.Wk.T).view(B, L, self.nkv, self.hd)
        v = (h @ self.Wv.T).view(B, L, self.nkv, self.hd)
        cos, sin = self.rot(e, pos_ids)
        cos, sin = cos.float(), sin.float()
        return k * cos[:, :, None] + self.rotate_half(k) * sin[:, :, None], v, cos, sin

    def swap(self, Kb, Vb, cosb, sinb, pos, ids=None, pre=None, shift=0):
        """The router's input (n, d) at positions pos (n,) of one row when tokens ids (n,) sit there (or their
        projections pre = (e, q, k, v)). Kb (L, nkv, hd) the row's keys after RoPE, Vb its values, cosb/sinb (L, hd).
        shift: the swapped token's RoPE position is moved by `shift` (GS1's control)."""
        torch = self.torch
        e, q, k, v = pre if pre is not None else self.proj(ids)
        n = len(e)
        ps = pos + shift
        cc, ss_ = cosb[ps][:, None], sinb[ps][:, None]
        qr = q * cc + self.rotate_half(q) * ss_
        kr = k * cc + self.rotate_half(k) * ss_
        qg = qr.view(n, self.nkv, self.rep, self.hd)
        top = int(pos.max())
        assert int(pos.min()) >= 1, "an E1 cell at position 0"
        sc = torch.einsum("ngrd,lgd->ngrl", qg, Kb[:top]) * self.scale
        if not bool((pos == top).all()):                      # several positions: each reads its own earlier keys
            sc = sc.masked_fill(~(torch.arange(top)[None, :] < pos[:, None])[:, None, None, :], float("-inf"))
        sself = torch.einsum("ngrd,ngd->ngr", qg, kr) * self.scale
        mx = torch.maximum(sc.amax(-1), sself)
        ec, es = torch.exp(sc - mx[..., None]), torch.exp(sself - mx)
        o = (torch.einsum("ngrl,lgd->ngrd", ec, Vb[:top]) + es[..., None] * v[:, :, None]) / (ec.sum(-1) + es)[..., None]
        x1 = e + o.reshape(n, self.nh * self.hd) @ self.Wo.T
        h2 = self.rms(x1, self.w_post)
        return x1 + (torch.nn.functional.silu(h2 @ self.Wg.T) * (h2 @ self.Wu.T)) @ self.Wd.T


def depth_of(ri, x):
    return FQ.exp_depth(ri.logits(x))[0]


# ================================================================================================= the read's core

def aggregate(y, codes, own_D, own_orig, comp_D, probes, Dreal_code, Dreal5):
    """F-A7's couplings. own_D (n, N_OWN): D(c | context k); own_orig (N_OWN,) the contexts' original codes;
    comp_D (n, K_CELLS, P): D(probe j | cell s of code c); Dreal_code (n,) the code's real mean D over all its E1 cells;
    Dreal5 (n, K_CELLS) the real D at the 5 drawn cells. A code is never read in a context it occupies: own excludes
    the contexts whose original code is c, company excludes the probe equal to c."""
    assert np.isfinite(own_D).all() and np.isfinite(comp_D).all() and np.isfinite(Dreal5).all()
    keep = codes[:, None] != own_orig[None, :]
    Down = np.where(keep, own_D, 0.0).sum(1) / keep.sum(1)
    keepc = (codes[:, None] != probes[None, :]).astype(np.float64)
    Dcomp = (comp_D * keepc[:, None, :]).sum((1, 2)) / (keepc.sum(1) * comp_D.shape[1])
    r = {"k_real": spearman(y, Dreal_code), "k_real5": spearman(y, Dreal5.mean(1)),
         "k_own": spearman(y, Down), "k_comp": spearman(y, Dcomp)}
    r["s_own"] = r["k_own"] / r["k_real"] if r["k_real"] else float("nan")
    r["s_comp"] = r["k_comp"] / r["k_real5"] if r["k_real5"] else float("nan")
    return r, Down, Dcomp


def verdict(own_pass, comp_pass):
    """F-A7: own_pass, comp_pass = (A42, A43) booleans of share >= SHARE."""
    if len(set(own_pass)) > 1 or len(set(comp_pass)) > 1:
        return "seeds differ"
    return {(True, False): "code", (False, True): "company", (True, True): "both",
            (False, False): "neither"}[(own_pass[0], comp_pass[0])]


def var_shares(G):
    """Two-way main effects on a grid G (rows, cols): shares of the variance from the row means, the column means, and
    the rest (interaction)."""
    G = np.asarray(G, np.float64)
    mu = G.mean()
    a, b = G.mean(1) - mu, G.mean(0) - mu
    tot = ((G - mu) ** 2).sum()
    sa, sb = (a ** 2).sum() * G.shape[1] / tot, (b ** 2).sum() * G.shape[0] / tot
    return float(sa), float(sb), float(1 - sa - sb)


# ================================================================================================= selftest

def cmd_selftest(a):
    """Planted depth functions f(c', c_p) on the real frames, contexts and probes, two independent noise draws as the
    two 'seeds' (noise SD half the planted signal's SD over the real cells). The verdict must be the planted one."""
    FQ.cpu_only()
    des, off, K, lf, frame = design()
    coupled = [m for m in MODS if json.loads((FQ.OUT / "read.json").read_text())["per_modality"][MODS[m]]["coupled"]]
    kinds = {"code": lambda cp, co, z: z(cp), "company": lambda cp, co, z: z(co),
             "both": lambda cp, co, z: z(cp) + z(co), "neither": lambda cp, co, z: z(cp) * (cp == co)}
    res, ok = {}, True
    for m in coupled:
        d = des[m]
        r, p, c = frame[m]
        mu, sd = d["y"].mean(), d["y"].std()
        z = lambda cc: (lf[m][cc] - mu) / sd                                       # noqa: E731
        for kind, f in kinds.items():
            sig_sd = float(np.std(f(c, c, z)))
            sh = {}
            for si, b in enumerate(A_):
                g = np.random.default_rng([SEED, m, si, list(kinds).index(kind)])
                nz = lambda shape: g.normal(0.0, 0.5 * sig_sd, shape)              # noqa: E731
                Dr = f(c, c, z) + nz(c.shape)
                s, n = np.bincount(c, Dr, K[m]), np.bincount(c, minlength=K[m])
                Dcode = s[d["codes"]] / n[d["codes"]]
                Dr5 = Dr[d["cells"]]
                own = f(d["codes"][:, None], d["own"]["orig"][None, :], z) + nz((len(d["codes"]), N_OWN))
                comp = f(d["probes"][None, None, :], d["codes"][:, None, None], z) + \
                    nz((len(d["codes"]), K_CELLS, P_PROBES))
                rr, _, _ = aggregate(d["y"], d["codes"], own, d["own"]["orig"], comp, d["probes"], Dcode, Dr5)
                sh[b] = rr
            v = verdict(tuple(sh[b]["s_own"] >= SHARE for b in A_), tuple(sh[b]["s_comp"] >= SHARE for b in A_))
            passed = v == kind
            ok &= passed
            res[f"{MODS[m]}|{kind}"] = {"verdict": v, "pass": passed,
                                        **{f"{b}_{k}": round(sh[b][k], 4) for b in A_ for k in ("k_real", "s_own", "s_comp")}}
            say("selftest", MODS[m], kind, v, "pass" if passed else "FAIL",
                {k: v_ for k, v_ in res[f"{MODS[m]}|{kind}"].items() if k.endswith(("s_own", "s_comp"))})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selftest.json").write_text(json.dumps({"all_pass": bool(ok), "checks": res}, indent=1) + "\n")
    say("selftest", "PASS" if ok else "FAIL", f"{sum(v['pass'] for v in res.values())}/{len(res)}")
    return 0 if ok else 1


# ================================================================================================= run

def cmd_run(a):
    FQ.cpu_only()
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    body, save = a.model, a.save
    st = json.loads((OUT / "selftest.json").read_text())
    if not st["all_pass"]:
        raise SystemExit("the selftest does not pass: run `selftest` first")
    if save == SAVE:
        gx = json.loads((FQ.OUT / f"gates_x_{body}.json").read_text())
        if not gx["all_pass"] or gx["smoke"]:
            raise SystemExit(f"F-A6's capture of {body} does not pass its gates")
    des, off, K, lf, frame = design()
    comp_w, own_w = worklists(des)
    z1 = np.load(FQ.READ1 / f"e1_{body}" / "checkpoint-3300" / "tokens_router.npz")
    Dreal = reference(body, save)               # the router on the model's own x: Tier X at 3300, M-A1's capture else
    n_rows, L1 = z1["depth"].shape
    assert Dreal.shape == (n_rows, L1), (Dreal.shape, n_rows, L1)
    gs0 = FQ.sha_check(body, saves=(save,))
    model, _ = FQ.load_model(body, save)
    ri = FQ.RouterInput(model)
    l0 = Layer0(model)
    _, cfg = G.build_model(FQ.ARM_ROWS, None, device="cpu")
    if int(cfg.dataloader_num_workers) != 4:
        raise SystemExit("Read-1's rows were served by 4 workers")
    ds, loader = TF.eval_loader(cfg, num_workers=4)
    TF.check_layout(model, ds)
    bs = loader.batch_size
    max_b = a.max_batches or None
    out_dir = out_dir_for(save) / "smoke" if max_b else out_dir_for(save)
    out_dir.mkdir(parents=True, exist_ok=True)

    own_D = {m: np.full((len(d["codes"]), N_OWN), np.nan, np.float32) for m, d in des.items()}
    own_id = {m: np.full(N_OWN, np.nan) for m in des}
    comp_D = {m: np.full((len(d["codes"]), K_CELLS, P_PROBES), np.nan, np.float32) for m, d in des.items()}
    comp_id = {m: np.full((len(d["codes"]), K_CELLS), np.nan) for m, d in des.items()}
    pre = {}                                         # the own design's E1 codes' projections, per modality
    gs1 = {"rows": [], "max_rel": 0.0, "ctrl_shift_median": [], "ctrl_row_median": []}
    gs3_equal, gs3_rolled_differ = True, False
    smoke_own = {}
    row0, t0 = 0, time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_b and bi >= max_b:
                break
            assert bool(batch["attention_mask"].all()), "E1's rows are full length"
            ids, pos_ids = batch["input_ids"], batch["position_ids"]
            B = ids.shape[0]
            R = np.arange(row0, row0 + B)
            lab, lmod = batch["labels"][:, 1:], batch["modality_ids"][:, 1:]
            lab = torch.where(lab.ne(-100) & lmod.gt(0), lab, torch.full_like(lab, -1)).numpy()
            gs3_equal &= bool(np.array_equal(lab, z1["label"][R]))
            gs3_rolled_differ |= not np.array_equal(lab, z1["label"][(R + 1) % n_rows])
            Kr, V, cos, sin = l0.rows(ids, pos_ids)
            # ---- GS1: the hand path at every E1 cell of rows 0-3 and 4032-4035 against the model's own forward
            if row0 in GS1_ROWS:
                xm = ri.capture(model, input_ids=ids, attention_mask=batch["attention_mask"],
                                position_ids=pos_ids)[:, :L1].float()
                for b in range(B):
                    P = np.sort(np.concatenate([fp[fr == R[b]] for fr, fp, _ in frame.values()]))
                    Pt = torch.as_tensor(P)
                    ref = xm[b, Pt]
                    nr = ref.norm(dim=1)
                    rel = lambda x: ((x - ref).norm(dim=1) / nr).numpy()            # noqa: E731
                    xh = l0.swap(Kr[b], V[b], cos[b], sin[b], Pt, ids=ids[b, Pt])
                    xs = l0.swap(Kr[b], V[b], cos[b], sin[b], Pt, ids=ids[b, Pt], shift=1)
                    bo = (b + 1) % B
                    xo = l0.swap(Kr[bo], V[bo], cos[b], sin[b], Pt, ids=ids[b, Pt])
                    gs1["rows"].append(int(R[b]))
                    gs1["max_rel"] = max(gs1["max_rel"], float(rel(xh).max()))
                    gs1["ctrl_shift_median"].append(float(np.median(rel(xs))))
                    gs1["ctrl_row_median"].append(float(np.median(rel(xo))))
                say("GS1 rows", R.tolist(), f"max rel {gs1['max_rel']:.2e}", "controls (median)",
                    f"{min(gs1['ctrl_shift_median']):.2e} {min(gs1['ctrl_row_median']):.2e}")
            # ---- the company design: P probes and the identity in each context of these rows
            lo, hi = np.searchsorted(comp_w[:, 0], [row0, row0 + B])
            for b in range(B):
                w = comp_w[lo:hi][comp_w[lo:hi, 0] == R[b]]
                if not len(w):
                    continue
                pos, ms, ci, sl = w[:, 1], w[:, 2], w[:, 3], w[:, 4]
                ident = ids[b, torch.as_tensor(pos)].numpy()
                for m in np.unique(ms):
                    k = ms == m
                    assert np.array_equal(ident[k] - off[m], des[m]["codes"][ci[k]]), "a cell's code moved"
                toks = np.concatenate([np.stack([off[m] + des[m]["probes"] for m in ms]), ident[:, None]], 1)
                tt = torch.as_tensor(toks.ravel())
                pp = torch.as_tensor(np.repeat(pos, P_PROBES + 1))
                D = np.concatenate([depth_of(ri, l0.swap(Kr[b], V[b], cos[b], sin[b], pp[i:i + CHUNK],
                                                         ids=tt[i:i + CHUNK]))
                                    for i in range(0, len(tt), CHUNK)]).reshape(len(w), P_PROBES + 1)
                for m in np.unique(ms):
                    k = ms == m
                    comp_D[m][ci[k], sl[k]] = D[k, :P_PROBES]
                    comp_id[m][ci[k], sl[k]] = D[k, P_PROBES]
            # ---- the own design: every E1 code of the modality in each own context of these rows
            lo, hi = np.searchsorted(own_w[:, 0], [row0, row0 + B])
            todo = [(int(r_), int(p_), int(m_), int(k_)) for r_, p_, m_, k_ in own_w[lo:hi]]
            if max_b and bi == 0:                       # a smoke run times the own path once per modality in row 0
                todo += [(row0, int(fp[fr == row0][0]), m, -1) for m, (fr, fp, _) in frame.items() if (fr == row0).any()]
            for r_, p_, m, k in todo:
                b = r_ - row0
                d = des[m]
                if m not in pre:
                    pre[m] = l0.proj(torch.as_tensor(off[m] + d["codes"]))
                t1 = time.time()
                idt = int(ids[b, p_])
                assert k < 0 or idt - off[m] == d["own"]["orig"][k], "an own context's code moved"
                n = len(d["codes"])
                Dc = np.concatenate([depth_of(ri, l0.swap(Kr[b], V[b], cos[b], sin[b],
                                                          torch.full((min(CHUNK, n - i),), p_, dtype=torch.long),
                                                          pre=tuple(t[i:i + CHUNK] for t in pre[m])))
                                     for i in range(0, n, CHUNK)])
                Di = float(depth_of(ri, l0.swap(Kr[b], V[b], cos[b], sin[b], torch.tensor([p_]),
                                                ids=torch.tensor([idt])))[0])
                if k >= 0:
                    own_D[m][:, k], own_id[m][k] = Dc, Di
                else:
                    smoke_own[MODS[m]] = {"seconds": round(time.time() - t1, 2), "codes": n,
                                          "identity_vs_stored": abs(Di - float(Dreal[r_, p_]))}
            row0 += B
            if bi % 25 == 0:
                say(f"batch {bi} rows {row0} {time.time() - t0:.0f}s")
    say(f"pass done: {row0} rows in {time.time() - t0:.0f}s")

    # ---- GS2: every identity swap equals Tier X's stored D_real; control: another context's stored value
    g = np.random.default_rng(SEED)
    gs2 = {}
    for m, d in des.items():
        cid, crow, cpos = comp_id[m].ravel(), d["comp_rows"].ravel(), d["comp_pos"].ravel()
        done = np.isfinite(cid)
        oid, orow, opos = own_id[m], d["own"]["rows"], d["own"]["pos"]
        odone = np.isfinite(oid)
        ref = np.concatenate([Dreal[crow[done], cpos[done]], Dreal[orow[odone], opos[odone]]]).astype(np.float64)
        got = np.concatenate([cid[done], oid[odone]])
        if not len(got):
            continue
        diff = np.abs(got - ref)
        ctrl = np.abs(got - ref[g.permutation(len(ref))])
        gs2[MODS[m]] = {"n": int(len(got)), "max_abs_diff": float(diff.max()),
                        "control_share_over_1e-3": float((ctrl > CTRL_D).mean())}
    coupled = [MODS[m] for m in MODS if json.loads((FQ.OUT / "read.json").read_text())["per_modality"][MODS[m]]["coupled"]]
    gates = {
        "GS0": {"files": gs0, "pass": all(gs0.values())},
        "GS1": {**gs1, "pass": bool(gs1["rows"]) and gs1["max_rel"] <= TOL_X,
                "control_fails": bool(gs1["rows"]) and min(gs1["ctrl_shift_median"]) > CTRL_X
                and min(gs1["ctrl_row_median"]) > CTRL_X},
        "GS2": {"per_modality": gs2, "pass": bool(gs2) and all(v["max_abs_diff"] <= TOL_D for v in gs2.values()),
                "control_fails": all(gs2[n]["control_share_over_1e-3"] >= 0.5 for n in coupled if n in gs2)},
        "GS3": {"labels_equal": bool(gs3_equal), "control_rolled_differ": bool(gs3_rolled_differ),
                "pass": bool(gs3_equal), "control_fails": bool(gs3_rolled_differ)},
        "rows": int(row0), "smoke": bool(max_b), "seconds": round(time.time() - t0, 1), "save": int(save),
        "reference": "Tier X, the CPU pass" if save == SAVE else "M-A1's fp32 capture (GTX TITAN X), F-A9",
        "complete": bool(all(np.isfinite(own_D[m]).all() and np.isfinite(comp_D[m]).all() for m in des)),
    }
    if max_b:
        gates["smoke_own_path"] = smoke_own
    gates["all_pass"] = bool(gates["GS0"]["pass"] and gates["GS1"]["pass"] and gates["GS1"]["control_fails"]
                             and gates["GS2"]["pass"] and gates["GS2"]["control_fails"] and gates["GS3"]["pass"]
                             and gates["GS3"]["control_fails"] and (gates["complete"] or bool(max_b)))
    (out_dir / f"gates_{body}.json").write_text(json.dumps(gates, indent=1) + "\n")
    say("GS0", gates["GS0"]["pass"], "GS1", {k: gates["GS1"][k] for k in ("max_rel", "pass", "control_fails")})
    say("GS2", gates["GS2"])
    say("GS3", gates["GS3"], "complete", gates["complete"])
    save = {}
    for m, d in des.items():
        save.update({f"{m}_own_D": own_D[m], f"{m}_own_id": own_id[m], f"{m}_comp_D": comp_D[m],
                     f"{m}_comp_id": comp_id[m], f"{m}_codes": d["codes"], f"{m}_own_orig": d["own"]["orig"],
                     f"{m}_own_rows": d["own"]["rows"], f"{m}_own_pos": d["own"]["pos"], f"{m}_comp_rows": d["comp_rows"],
                     f"{m}_comp_pos": d["comp_pos"], f"{m}_probes": d["probes"]})
    np.savez_compressed(out_dir / f"swap_{body}.npz", **save)
    say(f"run {body}", "gates PASS" if gates["all_pass"] else "gates FAIL", "(smoke)" if max_b else "")
    return 0 if gates["all_pass"] else 1


# ================================================================================================= read

def cmd_read(a):
    FQ.cpu_only()
    save = a.save
    od = out_dir_for(save)
    des, off, K, lf, frame = design()
    st = json.loads((OUT / "selftest.json").read_text())
    gs = {b: json.loads((od / f"gates_{b}.json").read_text()) for b in A_}
    stop = [k for k, v in (("selftest", st["all_pass"]), *[(f"gates {b}", gs[b]["all_pass"]) for b in A_]) if not v]
    if stop or any(gs[b]["smoke"] or not gs[b]["complete"] for b in A_):
        raise SystemExit(f"a gate fails, or a run is a smoke or incomplete: {stop}")
    cp = coupling_at(save)
    Z = {b: np.load(od / f"swap_{b}.npz") for b in A_}
    Dreal = {b: reference(b, save) for b in A_}
    res, deciles = {}, {}
    for m, d in des.items():
        name = MODS[m]
        for k in ("codes", "probes", "own_orig", "own_rows", "own_pos", "comp_rows", "comp_pos"):
            for b in A_:
                assert np.array_equal(Z[b][f"{m}_{k}"], d[k] if k in ("codes", "probes", "comp_rows", "comp_pos")
                                      else d["own"][k.split("_", 1)[1]]), (name, k, b)
        y, codes = d["y"], d["codes"]
        r, p, c = frame[m]
        row = {"n_e1_codes": int(len(codes)), "coupled": int(cp[name][0])}
        dec = np.argsort(np.argsort(y, kind="stable"), kind="stable") * 10 // len(y)
        deciles[name] = {"log_f": [float(np.median(y[dec == q])) for q in range(10)]}
        for b in A_:
            z = Z[b]
            s_, n_ = np.bincount(c, Dreal[b][r, p].astype(np.float64), K[m]), np.bincount(c, minlength=K[m])
            Dcode = s_[codes] / n_[codes]
            Dr5 = Dreal[b][d["comp_rows"], d["comp_pos"]].astype(np.float64)
            rr, Down, Dcomp = aggregate(y, codes, z[f"{m}_own_D"].astype(np.float64), d["own"]["orig"],
                                        z[f"{m}_comp_D"].astype(np.float64), d["probes"], Dcode, Dr5)
            assert abs(rr["k_real"] - cp[name][1][b]) < 1e-9, (name, b, rr["k_real"], cp[name][1][b])
            rr["k_own_ci"] = kappa_ci(y, Down)
            rr["k_comp_ci"] = kappa_ci(y, Dcomp)
            sa, sb, si = var_shares(z[f"{m}_own_D"])
            rr["own_grid"] = {"code": sa, "context": sb, "rest": si}
            sa, sb, si = var_shares(z[f"{m}_comp_D"].reshape(-1, P_PROBES))
            rr["comp_grid"] = {"context": sa, "code": sb, "rest": si}
            rr["additive_fit"] = spearman(Dcode, (Down - Down.mean()) + (Dcomp - Dcomp.mean()), floor=False)
            rr["k_additive"] = spearman(y, (Down - Down.mean()) + (Dcomp - Dcomp.mean()))
            rr["mean_D"] = {"real": float(Dcode.mean()), "own": float(Down.mean()), "comp": float(Dcomp.mean())}
            deciles[name][b] = {k: [float(v[dec == q].mean()) for q in range(10)]
                                for k, v in (("real", Dcode), ("own", Down), ("comp", Dcomp))}
            row[b] = rr
            say(name, b, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rr.items()
                          if k in ("k_real", "k_own", "s_own", "k_real5", "k_comp", "s_comp", "additive_fit")})
        if row["coupled"]:
            row["own_pass"] = [bool(row[b]["s_own"] >= SHARE) for b in A_]
            row["comp_pass"] = [bool(row[b]["s_comp"] >= SHARE) for b in A_]
            row["verdict"] = verdict(tuple(row["own_pass"]), tuple(row["comp_pass"]))
        else:
            row["verdict"] = "not coupled (reported only)"
        if save != SAVE:                                   # §R15's descriptive reads, per seed
            for b in A_:
                rr = row[b]
                if abs(rr["k_real"]) >= D_T:
                    rr["D1"] = {"s_own": rr["s_own"], "s_comp": rr["s_comp"],
                                "code_carries": bool(rr["s_own"] >= SHARE and rr["s_comp"] < SHARE)}
                else:
                    ko, kc = rr["k_own_ci"], rr["k_comp_ci"]
                    rr["D2"] = {"hidden_push": bool(rr["k_own"] >= D_T and ko[0] > 0 and rr["k_comp"] <= -D_T
                                                    and kc[1] < 0),
                                "no_push_yet": bool(ko[0] <= 0 <= ko[1] or abs(rr["k_own"]) < D_T)}
                say(name, b, "D1" if "D1" in rr else "D2", rr.get("D1", rr.get("D2")))
        res[name] = row
        say(name, "verdict:", row["verdict"])
    doc = {"per_modality": res, "deciles": deciles,
           "gates": {"selftest": st["all_pass"], **{f"gates_{b}": gs[b]["all_pass"] for b in A_}},
           "gate_numbers": {b: {"GS1_max_rel": gs[b]["GS1"]["max_rel"],
                                "GS2_max_abs": max(v["max_abs_diff"] for v in gs[b]["GS2"]["per_modality"].values()),
                                "seconds": gs[b]["seconds"]} for b in A_},
           "design": {"N_OWN": N_OWN, "K_CELLS": K_CELLS, "P_PROBES": P_PROBES, "share": SHARE}}
    if save != SAVE:
        doc["save"] = int(save)
    (od / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    tables(doc)
    figure(doc)
    say("read done")
    return 0


def cmd_tables(a):
    doc = json.loads((out_dir_for(a.save) / "read.json").read_text())
    tables(doc)
    figure(doc)
    say("tables and figure done")
    return 0


def f2(x):
    return "–" if x is None or not np.isfinite(x) else f"{x:+.2f}"


def tables(doc):
    if doc.get("save", SAVE) != SAVE:
        return tables_at(doc)
    P = doc["per_modality"]
    L = ["### T22. The swap test (F-A7): does the frequency coupling come from the code itself or from its company? "
         "κ = Spearman(log f, the code's mean expected depth) over E1 codes, A42 / A43. Own: every code placed in the "
         f"same {N_OWN} contexts of its modality (its own excluded). Company: {P_PROBES} probe codes placed in "
         f"{K_CELLS} of each code's own cells (the code itself excluded).", "",
         "| modality | E1 codes | κ real | κ own [95% CI] | s own (≥ 0.5) | κ real, the 5 cells | κ company [95% CI] | "
         "s company (≥ 0.5) | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in P.items():
        a, b = r["A42"], r["A43"]
        ci = lambda x, k: f"{f2(x[k])} [{x[k + '_ci'][0]:+.2f}, {x[k + '_ci'][1]:+.2f}]"   # noqa: E731
        L.append(f"| {name} | {r['n_e1_codes']} | {f2(a['k_real'])} / {f2(b['k_real'])} | {ci(a, 'k_own')} / "
                 f"{ci(b, 'k_own')} | {f2(a['s_own'])} / {f2(b['s_own'])} | {f2(a['k_real5'])} / {f2(b['k_real5'])} | "
                 f"{ci(a, 'k_comp')} / {ci(b, 'k_comp')} | {f2(a['s_comp'])} / {f2(b['s_comp'])} | {r['verdict']} |")
    L += ["", "### T23. How much of the router's decision is the token and how much its company (F-A7, descriptive): "
          "shares of the expected depth's variance from the code's main effect, the context's main effect and the "
          "rest (interaction), on each design's grid; and the additive fit (Spearman of D_own + D_comp, each centred, "
          "with the code's real mean depth). A42 / A43.", "",
          "| modality | own grid: code | own grid: context | own grid: rest | company grid: code | company grid: "
          "context | company grid: rest | additive fit | κ of the additive prediction |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, r in P.items():
        a, b = r["A42"], r["A43"]
        g = lambda k1, k2: f"{a[k1][k2]:.2f} / {b[k1][k2]:.2f}"                     # noqa: E731
        L.append(f"| {name} | {g('own_grid', 'code')} | {g('own_grid', 'context')} | {g('own_grid', 'rest')} | "
                 f"{g('comp_grid', 'code')} | {g('comp_grid', 'context')} | {g('comp_grid', 'rest')} | "
                 f"{f2(a['additive_fit'])} / {f2(b['additive_fit'])} | {f2(a['k_additive'])} / {f2(b['k_additive'])} |")
    gn = doc["gate_numbers"]
    L += ["", "Gates: " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + ". "
          + "; ".join(f"{b}: the hand path equals the model's own router input to {gn[b]['GS1_max_rel']:.1e} "
                      f"(relative), the identity swap's depth equals Tier X's to {gn[b]['GS2_max_abs']:.1e}" for b in A_)
          + "."]
    text = "\n".join(L) + "\n"
    (OUT / "tables_swap.md").write_text(text)
    FQ.put_section("\n### T22.", text)         # mor_p3_features.py `tables` and mor_p3_freq.py append these too


def tables_at(doc):
    """T27: the swap at another save (F-A9's rerun at 990), beside F-A7's 3300 read (T22)."""
    save, P = doc["save"], doc["per_modality"]
    ref = json.loads((OUT / "read.json").read_text())["per_modality"]      # F-A7's read at 3300
    L = [f"### T27. The swap test again at checkpoint {save} (F-A9's call, §R15): κ = Spearman(log f, the code's mean "
         f"expected depth) over E1 codes, the real one from M-A1's capture at {save}; own and company as in T22. No "
         "modality is coupled on both seeds at this save, so F-A7's rules read nothing here. §R15's descriptive "
         f"reads: D1 where the seed's |κ| ≥ {D_T} (the code carries it iff s own ≥ {SHARE} and s company < {SHARE}); "
         f"D2 where it is below (a hidden push iff κ own ≥ {D_T} and κ company ≤ -{D_T}, both intervals off 0; no "
         f"push yet iff κ own's interval holds 0 or |κ own| < {D_T}). A42 / A43; the last two columns are T22's "
         "values at 3300.", "",
         f"| modality | κ real {save} | κ own {save} [95% CI] | κ company {save} [95% CI] | s own / s company | "
         "reading (D1 or D2) | κ own 3300 | κ company 3300 |", "|---|---|---|---|---|---|---|---|"]
    ci = lambda x, k: f"{f2(x[k])} [{x[k + '_ci'][0]:+.2f}, {x[k + '_ci'][1]:+.2f}]"    # noqa: E731

    def reading(x):
        if "D1" in x:
            return f"D1: {'the code carries it' if x['D1']['code_carries'] else 'not the code alone'}"
        d = x["D2"]
        return "D2: " + ("a hidden push" if d["hidden_push"] else "no push yet" if d["no_push_yet"] else "neither")
    for name, r in P.items():
        a, b = r["A42"], r["A43"]
        sh = lambda x: f"{f2(x['s_own'])} / {f2(x['s_comp'])}" if "D1" in x else "–"   # noqa: E731
        L.append(f"| {name} | {f2(a['k_real'])} / {f2(b['k_real'])} | {ci(a, 'k_own')} / {ci(b, 'k_own')} | "
                 f"{ci(a, 'k_comp')} / {ci(b, 'k_comp')} | A42 {sh(a)}; A43 {sh(b)} | A42 {reading(a)}; "
                 f"A43 {reading(b)} | {f2(ref[name]['A42']['k_own'])} / {f2(ref[name]['A43']['k_own'])} | "
                 f"{f2(ref[name]['A42']['k_comp'])} / {f2(ref[name]['A43']['k_comp'])} |")
    L += ["", f"Variance shares of the expected depth at {save} (descriptive, as T23): own grid code / context / rest, "
          "and the additive fit; A42 / A43, with T23's 3300 code share beside.", "",
          "| modality | own grid: code | own grid: context | own grid: rest | additive fit | own grid: code at 3300 |",
          "|---|---|---|---|---|---|"]
    for name, r in P.items():
        a, b = r["A42"], r["A43"]
        g = lambda k2: f"{a['own_grid'][k2]:.2f} / {b['own_grid'][k2]:.2f}"            # noqa: E731
        L.append(f"| {name} | {g('code')} | {g('context')} | {g('rest')} | {f2(a['additive_fit'])} / "
                 f"{f2(b['additive_fit'])} | {ref[name]['A42']['own_grid']['code']:.2f} / "
                 f"{ref[name]['A43']['own_grid']['code']:.2f} |")
    gn = doc["gate_numbers"]
    L += ["", "Gates: " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + ". "
          + "; ".join(f"{b}: the hand path equals the model's own router input to {gn[b]['GS1_max_rel']:.1e} "
                      f"(relative), the identity swap's depth equals M-A1's capture to {gn[b]['GS2_max_abs']:.1e}"
                      for b in A_) + "."]
    text = "\n".join(L) + "\n"
    (out_dir_for(save) / f"tables_swap_s{save}.md").write_text(text)
    FQ.put_section("\n### T27.", text)


def figure(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    P, Dd = doc["per_modality"], doc["deciles"]
    early = doc.get("save", SAVE) != SAVE
    ref = json.loads((OUT / "read.json").read_text())["per_modality"] if early else None    # F-A7's read at 3300
    fig, axes = plt.subplots(2, 6, figsize=(17, 7.4), gridspec_kw={"height_ratios": [1.3, 0.8]})
    for j, name in enumerate(MODS.values()):
        r = P[name]
        coup = r["coupled"]
        ax = axes[0, j]
        x = Dd[name]["log_f"]
        for b, col in zip(A_, (C1, C2)):
            for key, ls, mk in (("real", "-", "o"), ("own", "--", None), ("comp", ":", None)):
                ax.plot(x, Dd[name][b][key], ls, color=col, lw=2 if key == "real" else 1.7, marker=mk, ms=3.5,
                        mec="white", mew=0.8)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(name, fontsize=11, color=TX, loc="left", fontweight="bold")
        ax.set_xlabel("log10 train frequency (decile medians)", fontsize=8, color=TX2)
        if j == 0:
            ax.set_ylabel("mean expected depth", fontsize=9, color=TX2)
        ax.grid(color="#ececec", lw=0.8)
        ax.tick_params(labelsize=8, colors=TX2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax2 = axes[1, j]
        if early:                                   # §R15's D3: κ real, own and company at this save and at 3300
            keys3 = (("k_real", "real"), ("k_own", "the code itself"), ("k_comp", "its company"))
            ax2.set_yticks(range(3))
            ax2.set_yticklabels([lab for _, lab in keys3] if j == 0 else [], fontsize=8.5, color=TX)
            ax2.set_ylim(2.6, -0.6)
            ax2.set_xlim(-0.75, 0.75)
            for i, (k, _) in enumerate(keys3):
                for dy, b, col in ((-0.17, "A42", C1), (0.17, "A43", C2)):
                    ci = r[b].get(k + "_ci")
                    if ci is not None:
                        ax2.plot(ci, [i + dy] * 2, color=col, lw=1.6, solid_capstyle="round")
                    ax2.plot([r[b][k]], [i + dy], "o", color=col, ms=5.5, mec="white", mew=0.8, zorder=3)
                    ax2.plot([ref[name][b][k]], [i + dy], "o", mfc="white", mec=col, mew=1.3, ms=5.5, zorder=3)
            for v in (-0.1, 0.1):
                ax2.axvline(v, color=GR, lw=0.8, ls=":")
            ax2.axvline(0, color=TX2, lw=0.8)
            short = {True: "code", False: "not code"}
            lab = []
            for b in A_:
                x = r[b]
                if "D1" in x:
                    lab.append(f"{b[1:]}: D1 {short[x['D1']['code_carries']]}")
                else:
                    lab.append(f"{b[1:]}: D2 " + ("hidden push" if x["D2"]["hidden_push"] else
                                                  "no push yet" if x["D2"]["no_push_yet"] else "neither"))
            ax2.set_title("; ".join(lab), fontsize=8.5, color=TX, loc="left")
            ax2.set_xlabel(f"κ: {doc['save']} filled (95% CI), 3300 open", fontsize=8, color=TX2)
            ax2.tick_params(labelsize=8, colors=TX2)
            ax2.grid(axis="x", color="#ececec", lw=0.8)
            for sp in ("top", "right"):
                ax2.spines[sp].set_visible(False)
            continue
        keys = (("s_own", "the code itself"), ("s_comp", "its company"))
        ax2.set_yticks(range(2))
        ax2.set_yticklabels([lab for _, lab in keys] if j == 0 else [], fontsize=8.5, color=TX)
        ax2.set_ylim(1.6, -0.6)
        ax2.set_xlim(-0.4, 1.4)
        if coup:
            for i, (k, _) in enumerate(keys):
                for dx, b, col in ((-0.17, "A42", C1), (0.17, "A43", C2)):
                    v = r[b][k]
                    vp = min(max(v, -0.4), 1.4)
                    ax2.barh(i + dx, vp, height=0.32, color=col, edgecolor="white", linewidth=1)
                    if vp != v:
                        ax2.text(vp + (-0.04 if v > 0 else 0.04), i + dx, f"{v:+.1f}", va="center",
                                 ha="right" if v > 0 else "left", fontsize=7, color="white", fontweight="bold")
            ax2.axvline(SHARE, color=TX2, lw=0.8, ls="--")
            ax2.axvline(1.0, color=GR, lw=0.8)
            ax2.axvline(0, color=TX2, lw=0.8)
            ax2.set_title(f"verdict: {r['verdict']}", fontsize=9, color=TX, loc="left")
        else:
            ax2.text(0.5, 0.5, "not coupled:\nshares not read", ha="center", va="center", fontsize=8.5, color=TX2)
            ax2.set_title("not coupled", fontsize=9, color=TX2, loc="left")
        ax2.set_xlabel("share of the coupling kept", fontsize=8, color=TX2)
        ax2.tick_params(labelsize=8, colors=TX2)
        ax2.grid(axis="x", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
    h = [Line2D([], [], color=C1, lw=2, marker="o", mec="white", label="A42"),
         Line2D([], [], color=C2, lw=2, marker="o", mec="white", label="A43"),
         Line2D([], [], color=TX2, lw=2, label="real: each code in its own company"),
         Line2D([], [], color=TX2, lw=1.7, ls="--", label="the code itself, in other company"),
         Line2D([], [], color=TX2, lw=1.7, ls=":", label="its company, with other codes in it")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.905), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("The swap test: is \"frequent codes go deep\" carried by the code itself or by its company? "
                 f"(E1, checkpoint {doc.get('save', SAVE)})", x=0.01, ha="left", fontsize=12.5, color=TX,
                 fontweight="bold")
    fig.text(0.01, 0.935, "Row 1: mean expected depth by frequency decile. Row 2: the share of the coupling κ = "
             "Spearman(log f, depth) that each swap keeps (dashed: F-A7's 0.5 bar)." if not early else
             "Row 1: mean expected depth by frequency decile. Row 2 (§R15's D3): each seed's κ = Spearman(log f, depth) "
             "for the real data, the code itself and its company, at this save and at 3300 (dotted: ±0.1); "
             "title: the D1/D2 reading.", fontsize=9, color=TX2)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_dir_for(doc.get("save", SAVE)) / "fig_swap.png", dpi=150)
    plt.close(fig)


# ================================================================================================= main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--model", choices=A_, required=True)
    r.add_argument("--max-batches", type=int, default=0)
    r.add_argument("--save", type=int, choices=(990, SAVE), default=SAVE)
    for c in ("read", "tables"):
        sp.add_parser(c).add_argument("--save", type=int, choices=(990, SAVE), default=SAVE)
    a = ap.parse_args()
    return {"selftest": cmd_selftest, "run": cmd_run, "read": cmd_read, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
