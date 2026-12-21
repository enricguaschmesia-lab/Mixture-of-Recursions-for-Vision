#!/usr/bin/env python
"""Paper C, MoR, image features: why frequent codes go deep. Design, hypotheses, rules and gates:
/data/enric/reports/paper_c/mor_router_inputs/notes/mor-features.md §R8 (amendment F-A6, 2026-12-21 11:27 CET), fixed
before any number of it. Runs in .venv, on the CPU only: every subcommand refuses a visible card (CUDA_VISIBLE_DEVICES=).

The learned router reads x, the residual after layer 0: logits = W2 GELU(W1 x / temp), softmax, top-1, once. So
x_p = E[c_p] + Delta_p, the position's own code embedding plus layer 0's update, and E is tied to the output layer.
S2 found frequent codes deeper. The test asks how the code's train frequency reaches the router: one direction of the
embedding (H-prior), its norm (H-norm), layer 0's context (H-ctx), or the code's identity (H-id).

    gates     GW0 (the SHA256SUMS of every checkpoint read) and GW1 (P1, the router's input for a one-token
              sequence, equals the hand formula; control: the KV heads tiled instead of interleaved)
    weights   Tier W: W1 (log frequency from the embedding: cross-fitted ridge R^2, Spearman with the norm, the
              direction u_m) for A42 A43 R42 R43 at 990 1980 3300, and its permutation gate at 3300; W2-W4 (P0, P1,
              their couplings, P1's counterfactual inputs) for A42 and A43 at each save
    selftest  planted routers on A42's P1 inputs: the counterfactual inputs find what they must (F-A6's selftest)
    capture   Tier X (--model A42|A43): the model's own forward on E1's 4,416 rows at checkpoint-3300, stopped at the
              router; the router on the real x and on its counterfactual inputs; gates GX0 and GX1
    regate    F-A6' (§R8'): GX1's agreement clause at positions with top-two margin >= 1e-5 (near-ties reported)
    read      the rules, W5's random routers, tables T19-T21 (appended to features/tables.md), fig_freq.png

Outputs: /data/enric/reports/paper_c/mor_point2/features/freq/.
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

FEAT = Path("/data/enric/reports/paper_c/mor_point2/features")
OUT = FEAT / "freq"
READ1 = Path("/data/enric/reports/mor_mix/read1/e1_fp32")
PHASE3 = Path("/data/enric/runs/pretrain/phase3")
RUNS = {"A42": "mxa_m1_s42_20261208_0325", "A43": "mxa_m2_s43_20261208_1608",
        "R42": "mxr_m1_s42_20261208_1133", "R43": "mxr_m2_s43_20261208_2049"}
CONF = {"A42": "eo_mor_mx/a_mx", "A43": "eo_mor_mx/a_mx_s43", "R42": "eo_mor_mx/r_mx", "R43": "eo_mor_mx/r_mx_s43"}
ARM_ROWS = "eo_terramesh/arm_b10ctrxnc_vanilla"      # Read-1's rows, layout, token set and workers
A_ = ("A42", "A43")
SAVES = (990, 1980, 3300)
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
NC, J = 196, 195                 # a block's cells; S1-S3's frame reads cells 0..194
SEED = 20261221
N_RAND, N_NULL, N_BOOT, N_COS = 5, 200, 2000, 1000
MIN_CELLS = 5                    # E1 codes: >= 5 input cells among E1's cells 0..194
COUPLED, SHARE, RAND_KEEP, R2_BAR, VALID = 0.1, 0.5, 0.9, 0.25, 0.5
SD_FLOOR = 1e-5                  # kappa = 0 when the depth measure's SD over the codes is below this (numerical floor)
KS = tuple(range(-4, 3))         # ridge: lambda = 10^k x the mean eigenvalue of the centred covariance
VARIANTS = ("dir", "norm", "dironly") + tuple(f"rand{k}" for k in range(N_RAND))
C1, C2, TX, TX2, GR = "#257de0", "#f47230", "#191919", "#666666", "#bdbdbd"     # the features figures' palette


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# features/tables.md's appended sections, in order. Each script writes its own section and keeps the later ones.
APPENDED = (("\n### T19.", "freq/tables_freq.md"),           # F-A6, this script
            ("\n### T22.", "swap/tables_swap.md"),           # F-A7, mor_p3_swap.py
            ("\n### T24.", "value/tables_value.md"),         # F-A8, mor_p3_value.py
            ("\n### T26.", "kappa/tables_kappa.md"),         # F-A9, mor_p3_kappa.py
            ("\n### T27.", "swap/s990/tables_swap_s990.md"),  # F-A9's swap at 990, mor_p3_swap.py --save 990
            ("\n### T28.", "s8/s8.md"))                       # S8 (F-A10), mor_p3_s8.py


def put_section(mark, text):
    """Write one appended section of features/tables.md: everything before the first of this and the later sections is
    kept, then this text, then each later section's stored file, one blank line between sections."""
    tpath = FEAT / "tables.md"
    old = tpath.read_text()
    marks = [m for m, _ in APPENDED]
    i = marks.index(mark)
    cut = [old.index(m) for m in marks[i:] if m in old]
    if cut:
        old = old[:min(cut)]
    later = [(FEAT / f).read_text() for _, f in APPENDED[i + 1:] if (FEAT / f).exists()]
    tpath.write_text(old.rstrip("\n") + "\n\n" + "\n\n".join(t.rstrip("\n") for t in [text] + later) + "\n")


# ================================================================================================= basics

def cpu_only():
    import torch
    if torch.cuda.is_available():
        raise SystemExit("F-A6 runs on the CPU only: set CUDA_VISIBLE_DEVICES= (no card is touched)")
    torch.set_num_threads(int(os.environ.get("FREQ_THREADS", "4")))


def vocab():
    """Each modality's codebook offset and size, from the vocabulary module (never restated here)."""
    from eo.data import eo_vocab as V
    off, K = {}, {}
    for m, n in MODS.items():
        assert V.MODALITY_TO_ID[n] == m, (n, V.MODALITY_TO_ID[n], m)
        info = V.get_modality(n)
        off[m], K[m] = int(info.codebook_offset), int(info.codebook_size)
    return off, K


def freqs():
    """Train-split code counts (S0's codefreq.npz, S2's measure) and log f = log10(count + 1)."""
    cf = np.load(FEAT / "labels" / "codefreq.npz")
    off, K = vocab()
    cnt = {m: cf[n].astype(np.int64) for m, n in MODS.items()}
    for m in MODS:
        assert len(cnt[m]) == K[m], (MODS[m], len(cnt[m]), K[m])
    return cnt, {m: np.log10(cnt[m] + 1.0) for m in MODS}


def e1_frame():
    """E1's cells 0..194 per modality, as S1-S3 read them, from Read-1's arrays: {m: (rows, positions, codes)}.
    The input id at position p is label[p - 1]; a modality's 196 input positions are one run per row."""
    z = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "tokens_router.npz")
    mods, lab = z["input_mod"], z["label"].astype(np.int64)
    off, K = vocab()
    out = {}
    for m in MODS:
        r, p = np.nonzero(mods == m)                 # row-major: each row's positions ascending
        if not r.size:
            continue
        _, i0, inv = np.unique(r, return_index=True, return_inverse=True)
        cell = p - p[i0][inv]
        cnt = np.bincount(r, minlength=len(mods))
        assert set(np.unique(cnt[np.unique(r)])) == {NC} and cell.max() == NC - 1, MODS[m]
        keep = cell < J
        r, p = r[keep], p[keep]
        codes = lab[r, p - 1] - off[m]
        assert codes.min() >= 0 and codes.max() < K[m], MODS[m]
        out[m] = (r, p, codes)
    return out


def e1_codes(frame, K):
    """Codes with >= MIN_CELLS input cells in E1's frame, and every code's cell count."""
    cnt, _ = freqs()
    out = {}
    for m, (_, _, c) in frame.items():
        n = np.bincount(c, minlength=K[m])
        out[m] = (np.flatnonzero(n >= MIN_CELLS), n)
        assert (cnt[m][out[m][0]] > 0).all(), f"{MODS[m]}: an E1 code never seen in train"
    return out


def ranks(a):
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    c = np.cumsum(cnt)
    return (c - (cnt - 1) / 2.0)[inv]


def spearman(a, b, floor=True):
    """Spearman with average ranks; kappa = 0 when b (the depth measure) has SD below SD_FLOOR (F-A6's floor)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.std() < 1e-12 or (floor and b.std() < SD_FLOOR):
        return 0.0
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def kappa_ci(a, b, B=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(a)
    v = np.empty(B)
    for i in range(B):
        ix = rng.integers(0, n, n)
        v[i] = spearman(a[ix], b[ix])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def sha_check(body, saves=SAVES):
    """GW0: the checkpoint files read (weights, config) against the run's SHA256SUMS."""
    want = {}
    for ln in (PHASE3 / RUNS[body] / "SHA256SUMS").read_text().splitlines():
        if ln.strip():
            h, f = ln.split()
            want[f] = h
    res = {}
    for s in saves:
        for f in ("pytorch_model.bin", "config.json"):
            key = f"./checkpoint-{s}/{f}"
            h = hashlib.sha256()
            with open(PHASE3 / RUNS[body] / f"checkpoint-{s}" / f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            res[key] = bool(want.get(key) == h.hexdigest())
    return res


# ================================================================================================= the model

def load_model(body, save):
    from eo.scripts.eval_forgetting import build_temporal
    model, cfg, _ = build_temporal(CONF[body], str(PHASE3 / RUNS[body] / f"checkpoint-{save}"), device="cpu")
    model.eval()
    return model, cfg


def load_embed(body, save):
    import torch
    sd = torch.load(PHASE3 / RUNS[body] / f"checkpoint-{save}" / "pytorch_model.bin", map_location="cpu",
                    weights_only=True)
    return sd["model.embed_tokens.weight"].double().numpy()


class _Stop(Exception):
    pass


class RouterInput:
    """The router's input x at the MoR layer: a pre-hook takes it and stops the forward there, so nothing after layer 0
    runs. The router itself is the layer's own module, read with the layer's temperature."""

    def __init__(self, model):
        from eo.eval import teacher_forced as TF
        layers = list(TF.find_mor_layers(model))
        assert len(layers) == 1, len(layers)
        self.layer = layers[0]
        self.router = self.layer.mor_router
        self.temp = float(self.layer.cfg.mor.temp)
        self.x = None
        self.layer.register_forward_pre_hook(self._pre, with_kwargs=True)

    def _pre(self, mod, args, kwargs):
        self.x = (args[0] if args else kwargs["x"]).detach()
        raise _Stop

    def capture(self, model, **inputs):
        import torch
        self.x = None
        with torch.no_grad():
            try:
                model(**inputs)
            except _Stop:
                pass
        assert self.x is not None, "the forward never reached the MoR layer"
        return self.x

    def logits(self, x):
        import torch
        with torch.no_grad():
            return self.router(x / self.temp)


def p1_inputs(model, ri, ids, chunk=2048):
    """P1: the router's input when the sequence is the code alone (one token; it attends only to itself)."""
    import torch
    xs = []
    for i in range(0, len(ids), chunk):
        t = torch.as_tensor(ids[i:i + chunk], dtype=torch.long).view(-1, 1)
        xs.append(ri.capture(model, input_ids=t, attention_mask=torch.ones_like(t),
                             position_ids=torch.zeros_like(t))[:, 0].float())
    return torch.cat(xs)


def p1_hand(model, e, tiled=False):
    """GW1's hand formula for P1: x = e + W_o repeat(W_v RMSNorm(e)); then x + SwiGLU(RMSNorm(x)). With tiled=True the
    KV heads are tiled instead of interleaved (the control)."""
    import torch
    import torch.nn.functional as F
    c = model.config
    L = model.model.layers[0]
    eps = float(c.rms_norm_eps)
    nkv, hd = int(c.num_key_value_heads), int(c.head_dim)
    rep = int(c.num_attention_heads) // nkv

    def rms(v, w):
        return w * (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps))
    with torch.no_grad():
        h = rms(e, L.input_layernorm.weight)
        v = (h @ L.self_attn.v_proj.weight.T).view(-1, nkv, hd)
        v = v.repeat(1, rep, 1) if tiled else v.repeat_interleave(rep, dim=1)
        x1 = e + v.reshape(len(e), -1) @ L.self_attn.o_proj.weight.T
        h2 = rms(x1, L.post_attention_layernorm.weight)
        return x1 + (F.silu(h2 @ L.mlp.gate_proj.weight.T) * (h2 @ L.mlp.up_proj.weight.T)) @ L.mlp.down_proj.weight.T


def exp_depth(logits):
    """Expected depth D = sum_d d softmax(logits)_d (float64 numpy), top-1 depth, top-two margin, top probability."""
    import torch
    lg = logits.double()
    p = torch.softmax(lg, -1)
    D = (p * torch.arange(1, lg.shape[-1] + 1, dtype=torch.float64)).sum(-1)
    top2 = torch.topk(lg, 2, dim=-1).values                    # 3-way: a CPU topk over the depths, never the vocabulary
    return (D.numpy(), (lg.argmax(-1) + 1).to(torch.int8).numpy(), (top2[..., 0] - top2[..., 1]).numpy(),
            p.max(-1).values.numpy())


def variants(X, mu, u, rand_dirs, t):
    """F-A6's counterfactual inputs of X (n, d) (torch float32): dir (u's variation removed, its mean kept), norm (every
    input scaled to t), dironly (the mean plus u's variation), rand<k> (a random direction's variation removed)."""
    c = (X - mu) @ u
    out = {"dir": X - c[:, None] * u[None], "dironly": mu[None] + c[:, None] * u[None],
           "norm": X * (t / X.norm(dim=1, keepdim=True))}
    for k, r in enumerate(rand_dirs):
        ck = (X - mu) @ r
        out[f"rand{k}"] = X - ck[:, None] * r[None]
    return out


def rand_dirs(d):
    """The 5 random unit directions (seed SEED + k), shared by every modality, body and tier."""
    import torch
    out = []
    for k in range(N_RAND):
        g = torch.Generator().manual_seed(SEED + k)
        r = torch.randn(d, generator=g)
        out.append(r / r.norm())
    return out


# ================================================================================================= W1: the ridge

def _gram(X, y):
    """The centred Gram's eigendecomposition and X'y: every lambda's ridge from one factorisation."""
    mu = X.mean(0)
    Xc = X - mu
    e, V = np.linalg.eigh(Xc.T @ Xc)
    return mu, np.clip(e, 0.0, None), V, V.T @ (Xc.T @ (y - y.mean())), len(y)


def ridge_coef(X, y, k, g=None):
    """argmin |y - Xc b|^2 / n + lam |b|^2, lam = 10^k x the mean eigenvalue of the centred covariance."""
    mu, e, V, b, n = g if g is not None else _gram(X, y)
    lam = 10.0 ** k * e.sum() / (n * len(e))
    return V @ (b / (e + n * lam))


def oof_mse(X, y, nfold, seed, ks):
    folds = np.random.default_rng(seed).permutation(len(y)) % nfold
    err = {k: 0.0 for k in ks}
    for f in range(nfold):
        te = folds == f
        tr = ~te
        g = _gram(X[tr], y[tr])
        for k in ks:
            pred = y[tr].mean() + (X[te] - g[0]) @ ridge_coef(X[tr], y[tr], k, g)
            err[k] += float(np.sum((y[te] - pred) ** 2))
    return {k: v / len(y) for k, v in err.items()}


def choose_k(X, y, nfold, seed):
    """lambda by CV over KS; F-A6's edge rule: an end chosen extends the grid two decades past it, once; an end chosen
    again is used and flagged."""
    ks_all = tuple(range(KS[0] - 2, KS[-1] + 3))
    mse = oof_mse(X, y, nfold, seed, ks_all)
    k = min(KS, key=lambda q: mse[q])
    edge = False
    if k in (KS[0], KS[-1]):
        ext = tuple(range(KS[0] - 2, KS[-1] + 1)) if k == KS[0] else tuple(range(KS[0], KS[-1] + 3))
        k = min(ext, key=lambda q: mse[q])
        edge = k in (ext[0], ext[-1])
    return k, edge


def w1_fit(E, y, seed=1):
    """Cross-fitted R^2 (8 outer folds, lambda by 4-fold inner CV) of log f on E; u = the ridge direction refit on all
    codes (lambda by 8-fold CV), normalised."""
    n = len(y)
    outer = np.random.default_rng(seed).permutation(n) % 8
    pred = np.empty(n)
    ks, edges = [], 0
    for f in range(8):
        te = outer == f
        tr = ~te
        k, edge = choose_k(E[tr], y[tr], 4, seed + 100 + f)
        ks.append(int(k))
        edges += int(edge)
        pred[te] = y[tr].mean() + (E[te] - E[tr].mean(0)) @ ridge_coef(E[tr], y[tr], k)
    r2 = 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    k_all, edge_all = choose_k(E, y, 8, seed)
    beta = ridge_coef(E, y, k_all)
    return {"r2": r2, "k_outer": ks, "edges_outer": edges, "k_all": int(k_all), "edge_all": bool(edge_all)}, \
        beta / np.linalg.norm(beta)


def complement_dir(E, y, u, seed=1):
    """r*: the ridge direction of log f refit on the complement of u (the selftest's other-direction router)."""
    Ep = E - np.outer(E @ u, u)
    k, _ = choose_k(Ep, y, 8, seed)
    b = ridge_coef(Ep, y, k)
    b = b - (b @ u) * u
    return b / np.linalg.norm(b)


# ================================================================================================= gates

def cmd_gates(a):
    cpu_only()
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"GW0": {}}
    for body in RUNS:
        res["GW0"][body] = sha_check(body)
        say("GW0", body, all(res["GW0"][body].values()))
    off, K = vocab()
    cnt, _ = freqs()
    model, _ = load_model("A42", 3300)
    ri = RouterInput(model)
    rng = np.random.default_rng(SEED)
    ids = np.concatenate([off[m] + rng.choice(np.flatnonzero(cnt[m] > 0), 17, replace=False) for m in MODS])[:100]
    p1 = p1_inputs(model, ri, ids)
    e = model.model.embed_tokens.weight[torch.as_tensor(ids)].detach().float()
    hand = p1_hand(model, e)
    tiled = p1_hand(model, e, tiled=True)
    rel = float(((p1 - hand).norm(dim=1) / hand.norm(dim=1)).max())
    rel_c = float(((p1 - tiled).norm(dim=1) / hand.norm(dim=1)).max())
    # position plays no part for a one-token sequence (RoPE acts only between a query and other keys)
    t = torch.as_tensor(ids, dtype=torch.long).view(-1, 1)
    p500 = ri.capture(model, input_ids=t, attention_mask=torch.ones_like(t), position_ids=torch.full_like(t, 500))[:, 0]
    res["GW1"] = {"max_rel_diff": rel, "pass": rel <= 1e-4, "control_tiled_max_rel_diff": rel_c,
                  "control_fails": rel_c > 1e-3, "position_500_max_abs_diff": float((p500 - p1).abs().max()),
                  "n_codes": len(ids)}
    say("GW1", res["GW1"])
    res["all_pass"] = all(all(v.values()) for v in res["GW0"].values()) and res["GW1"]["pass"] and \
        res["GW1"]["control_fails"]
    (OUT / "gates_w.json").write_text(json.dumps(res, indent=1) + "\n")
    say("gates", "PASS" if res["all_pass"] else "FAIL")
    return 0 if res["all_pass"] else 1


# ================================================================================================= Tier W

def router_D(ri, X, chunk=8192):
    import torch
    out = []
    for i in range(0, len(X), chunk):
        out.append(exp_depth(ri.logits(X[i:i + chunk]))[0])
    return np.concatenate(out) if out else np.zeros(0)


def grad_cos(ri, mu, u, n=N_COS, seed=SEED):
    """cos(u, the gradient of logit3 - logit1 at mu), and the share of n random directions with a larger |cos|."""
    import torch
    x = mu.clone().requires_grad_(True)
    lg = ri.router(x[None] / ri.temp)[0]
    (lg[2] - lg[0]).backward()
    g = x.grad.detach()
    c = float(g @ u / g.norm())
    gen = torch.Generator().manual_seed(seed)
    R = torch.randn(n, len(u), generator=gen)
    R = R / R.norm(dim=1, keepdim=True)
    cr = (R @ g / g.norm()).abs()
    return {"cos": c, "share_random_larger": float((cr >= abs(c)).float().mean())}


def tier_w_body(body, save, U, cnt, lf, e1c, off, K):
    """W2-W4 for one learned body and save: P0, P1, their couplings, P1's counterfactuals and the gradient's cosine."""
    import torch
    model, _ = load_model(body, save)
    ri = RouterInput(model)
    W = model.model.embed_tokens.weight.detach().float()
    rd = rand_dirs(W.shape[1])
    res, arr = {}, {}
    for m in MODS:
        seen = np.flatnonzero(cnt[m] > 0)
        ids = off[m] + seen
        P0 = W[torch.as_tensor(ids)]
        P1 = p1_inputs(model, ri, ids)
        u = torch.as_tensor(U[m], dtype=torch.float32)
        mu = P1.mean(0)
        t = float(P1.norm(dim=1).median())
        D0, D1 = router_D(ri, P0), router_D(ri, P1)
        y = lf[m][seen]
        e1 = np.isin(seen, e1c[m][0])
        r = {"n_seen": len(seen), "n_e1": int(e1.sum()),
             "k_P0": spearman(y, D0), "k_P1": spearman(y, D1),
             "k_P0_e1": spearman(y[e1], D0[e1]), "k_P1_e1": spearman(y[e1], D1[e1]),
             "D_P1_mean": float(D1.mean()), "D_P1_sd": float(D1.std())}
        for name, Xv in variants(P1, mu, u, rd, t).items():
            Dv = router_D(ri, Xv)
            r[f"k_{name}"] = spearman(y, Dv)
            r[f"k_{name}_e1"] = spearman(y[e1], Dv[e1])
        for sfx in ("", "_e1"):
            base = r[f"k_P1{sfx}"]
            for name in ("dir", "norm", "dironly"):
                r[f"s_{name}{sfx}"] = r[f"k_{name}{sfx}"] / base if base else float("nan")
            r[f"s_rand{sfx}"] = float(np.mean([r[f"k_rand{k}{sfx}"] for k in range(N_RAND)])) / base \
                if base else float("nan")
        r["grad_cos"] = grad_cos(ri, mu, u)
        r["normE_P1_ratio_median"] = float((P0.norm(dim=1) / P1.norm(dim=1)).median())
        res[MODS[m]] = r
        arr[f"{m}_seen"], arr[f"{m}_D0"], arr[f"{m}_D1"] = seen, D0, D1
        say(body, save, MODS[m], f"k_P0 {r['k_P0']:+.3f} k_P1 {r['k_P1']:+.3f} s_dir {r['s_dir']:+.2f} "
            f"s_norm {r['s_norm']:+.2f} s_rand {r['s_rand']:+.2f}")
    return res, arr


def cmd_weights(a):
    cpu_only()
    gw = json.loads((OUT / "gates_w.json").read_text())
    if not gw["all_pass"]:
        raise SystemExit("gates_w.json does not pass: run `gates` first")
    off, K = vocab()
    cnt, lf = freqs()
    e1c = e1_codes(e1_frame(), K)
    w1, dirs = {}, {}
    for body in RUNS:
        for s in SAVES:
            E = load_embed(body, s)
            for m in MODS:
                seen = np.flatnonzero(cnt[m] > 0)
                Em, y = E[off[m] + seen], lf[m][seen]
                fit, u = w1_fit(Em, y)
                fit["sp_norm"] = spearman(y, np.linalg.norm(Em, axis=1), floor=False)
                fit["n_seen"] = len(seen)
                if s == 3300:                                   # the gate: log f permuted over codes
                    yp = np.random.default_rng(1).permutation(y)
                    fit["perm_r2"] = w1_fit(Em, yp)[0]["r2"]
                w1[f"{body}|{s}|{MODS[m]}"] = fit
                dirs[f"{body}_{s}_{m}"] = u
                say("W1", body, s, MODS[m], f"R2 {fit['r2']:.3f} k {fit['k_all']} edge {fit['edge_all']} "
                    f"sp_norm {fit['sp_norm']:+.3f}" + (f" perm {fit['perm_r2']:+.3f}" if s == 3300 else ""))
    gate = {k: v["perm_r2"] < 0.05 for k, v in w1.items() if "perm_r2" in v}
    np.savez(OUT / "w_dirs.npz", **dirs)
    tw, arrs = {}, {}
    for body in A_:
        for s in SAVES:
            U = {m: dirs[f"{body}_{s}_{m}"] for m in MODS}
            tw[f"{body}|{s}"], arr = tier_w_body(body, s, U, cnt, lf, e1c, off, K)
            arrs.update({f"{body}_{s}_{k}": v for k, v in arr.items()})
    np.savez(OUT / "w_reads.npz", **arrs)
    doc = {"W1": w1, "W1_gate_perm": gate, "W1_gate_pass": all(gate.values()), "tier_w": tw,
           "e1_codes": {MODS[m]: int(len(v[0])) for m, v in e1c.items()}}
    (OUT / "w.json").write_text(json.dumps(doc, indent=1) + "\n")
    say("weights done; W1 permutation gate", "PASS" if doc["W1_gate_pass"] else "FAIL")
    return 0 if doc["W1_gate_pass"] else 1


# ================================================================================================= selftest

def cmd_selftest(a):
    """Planted routers on A42's P1 inputs at 3300 (F-A6): logits [0, 0, s (z - mean z)], so logit3 has mean 0 and SD 2
    over the codes (first run, 11:38: uncentred, the norm router saturated at depth 3 in four modalities)."""
    cpu_only()
    import torch
    off, K = vocab()
    cnt, lf = freqs()
    model, _ = load_model("A42", 3300)
    ri = RouterInput(model)
    E = model.model.embed_tokens.weight.detach().double().numpy()
    rd = rand_dirs(E.shape[1])
    checks, res = [], {}
    for m in MODS:
        seen = np.flatnonzero(cnt[m] > 0)
        y = lf[m][seen]
        Em = E[off[m] + seen]
        _, u = w1_fit(Em, y)
        rs = complement_dir(Em, y, u)
        P1 = p1_inputs(model, ri, off[m] + seen)
        mu = P1.mean(0)
        t = float(P1.norm(dim=1).median())
        ut, rst = torch.as_tensor(u, dtype=torch.float32), torch.as_tensor(rs, dtype=torch.float32)
        zs = {"u": lambda X: X @ ut, "norm": lambda X: X.norm(dim=1), "rstar": lambda X: X @ rst}
        r = {}
        for name, zf in zs.items():
            z0 = zf(P1)
            s = 2.0 / float(z0.std())
            c0 = float(z0.mean())      # centred at the real inputs' mean, so logit3 varies around 0 (never saturates)

            def D(X):
                z = (zf(X) - c0) * s
                return exp_depth(torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], 1))[0]
            k0 = spearman(y, D(P1))
            ks = {v: spearman(y, D(Xv)) for v, Xv in variants(P1, mu, ut, rd, t).items()}
            sh = {v: (ks[v] / k0 if k0 else float("nan")) for v in ("dir", "norm", "dironly")}
            sh["rand"] = float(np.mean([ks[f"rand{k}"] for k in range(N_RAND)])) / k0 if k0 else float("nan")
            r[name] = {"k_real": k0, **{f"s_{k}": v for k, v in sh.items()}}
        c = [(f"{MODS[m]} u-router: s_dir <= 0.1", r["u"]["s_dir"] <= 0.1),
             (f"{MODS[m]} u-router: s_rand >= 0.9", r["u"]["s_rand"] >= 0.9),
             (f"{MODS[m]} norm-router: s_norm <= 0.1", r["norm"]["s_norm"] <= 0.1),
             (f"{MODS[m]} r*-router: s_dir >= 0.9", r["rstar"]["s_dir"] >= 0.9)]
        checks += c
        res[MODS[m]] = r
        say("selftest", MODS[m], {k: {q: round(w, 3) for q, w in v.items()} for k, v in r.items()})
    ok = all(v for _, v in checks)
    doc = {"checks": [{"check": k, "pass": bool(v)} for k, v in checks], "all_pass": ok, "planted": res}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selftest.json").write_text(json.dumps(doc, indent=1) + "\n")
    say("selftest", "PASS" if ok else "FAIL", f"{sum(v for _, v in checks)}/{len(checks)}")
    return 0 if ok else 1


# ================================================================================================= Tier X

def cmd_capture(a):
    cpu_only()
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    body = a.model
    gw = json.loads((OUT / "gates_w.json").read_text())
    if not gw["all_pass"]:
        raise SystemExit("gates_w.json does not pass: run `gates` first")
    dirs = np.load(OUT / "w_dirs.npz")
    off, K = vocab()
    frame = e1_frame()
    z1 = np.load(READ1 / f"e1_{body}" / "checkpoint-3300" / "tokens_router.npz")
    r1_rows = np.load(READ1 / f"e1_{body}" / "checkpoint-3300" / "eval_rows.npy")
    model, mcfg = load_model(body, 3300)
    ri = RouterInput(model)
    W = model.model.embed_tokens.weight.detach().float()
    d = W.shape[1]
    _, cfg = G.build_model(ARM_ROWS, None, device="cpu")
    if int(cfg.dataloader_num_workers) != 4:
        raise SystemExit("Read-1's rows were served by 4 workers")
    ds, loader = TF.eval_loader(cfg, num_workers=4)
    TF.check_layout(model, ds)
    rd = rand_dirs(d)
    U = {m: torch.as_tensor(dirs[f"{body}_3300_{m}"], dtype=torch.float32) for m in MODS}
    # E-bar_m: the modality's mean embedding over E1's cells, from Read-1's labels, before the pass
    Ebar = {}
    for m, (_, _, c) in frame.items():
        n = np.bincount(c, minlength=K[m]).astype(np.float64)
        Ebar[m] = torch.as_tensor((n @ W[off[m]:off[m] + K[m]].double().numpy()) / n.sum(), dtype=torch.float32)
    max_b = a.max_batches if a.max_batches else None
    out_dir = OUT if not max_b else OUT / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    def cells_of(mids_row, m):
        p = np.flatnonzero(mids_row == m)
        return p[:J] if p.size else p

    # mu_m and t_m: over the cells of the first PRE rows that hold the modality, in the pass's own order (S1GRD's rows are
    # E1's last 384); a modality's counterfactual inputs wait in `pending` until its PRE rows are in
    PRE = 128
    mu, tt, pending, pre_rows = {}, {}, {m: [] for m in MODS}, {m: [] for m in MODS}

    def do_variants(m, X, Dl, gr, pp):
        vs = variants(X, mu[m], U[m], rd, tt[m])
        vs["ctx"] = Dl + Ebar[m][None]
        for name, Xv in vs.items():
            st[f"D_{name}"][gr, pp] = exp_depth(ri.logits(Xv))[0]

    def settle(m):
        X = torch.cat([q[0] for q in pending[m]])
        gr = np.concatenate([q[2] for q in pending[m]])
        first = np.isin(gr, pre_rows[m][:PRE])
        mu[m] = X[torch.as_tensor(first)].mean(0)
        tt[m] = float(X[torch.as_tensor(first)].norm(dim=1).median())
        say("mu/t set", MODS[m], f"rows {min(pre_rows[m][:PRE])}-{max(pre_rows[m][:PRE])} t {tt[m]:.3f}")
        for q in pending[m]:
            do_variants(m, *q)
        pending[m] = []

    n_rows = len(r1_rows) if not max_b else max_b * loader.batch_size
    L1 = z1["depth"].shape[1]
    f32 = lambda: np.full((n_rows, L1), np.nan, np.float32)            # noqa: E731
    st = {"D_real": f32(), "margin": f32(), "p_top": f32(), "nE": f32(), "nD": f32(), "nX": f32(),
          **{f"D_{v}": f32() for v in VARIANTS + ("ctx",)}}
    top1 = np.zeros((n_rows, L1), np.int8)
    lab_all = np.full((n_rows, L1), -1, np.int32)
    imod_all = np.zeros((n_rows, L1), np.int8)
    sum_x = {m: torch.zeros(K[m], d, dtype=torch.float64) for m in MODS}
    n_c = {m: torch.zeros(K[m], dtype=torch.float64) for m in MODS}
    sum_D = {m: torch.zeros(d, dtype=torch.float64) for m in MODS}
    n_m = {m: 0 for m in MODS}
    row0, t0 = 0, time.time()
    for bi, batch in enumerate(loader):
        if max_b and bi >= max_b:
            break
        assert bool(batch["attention_mask"].all()), "E1's rows are full length"
        ids = batch["input_ids"]
        x = ri.capture(model, input_ids=ids, attention_mask=batch["attention_mask"],
                       position_ids=batch["position_ids"])[:, :L1].float()
        B = x.shape[0]
        rows = slice(row0, row0 + B)
        lab = batch["labels"][:, 1:]
        lmod = batch["modality_ids"][:, 1:]
        valid = lab.ne(-100) & lmod.gt(0)
        lab_all[rows] = torch.where(valid, lab, torch.full_like(lab, -1)).numpy()
        mids = batch["modality_ids"][:, :-1].numpy()
        imod_all[rows] = mids
        D, t1, mg, pt = exp_depth(ri.logits(x.reshape(-1, d)))
        st["D_real"][rows], top1[rows] = D.reshape(B, L1), t1.reshape(B, L1)
        st["margin"][rows], st["p_top"][rows] = mg.reshape(B, L1), pt.reshape(B, L1)
        E = W[ids[:, :L1]]
        for m in MODS:
            bb, pp = [], []
            for b in range(B):
                p = cells_of(mids[b], m)
                bb.append(np.full(p.size, b))
                pp.append(p)
            bb, pp = np.concatenate(bb), np.concatenate(pp)
            if not bb.size:
                continue
            bt, pt_ = torch.as_tensor(bb), torch.as_tensor(pp)
            X, Em = x[bt, pt_], E[bt, pt_]
            codes = (ids[:, :L1][bt, pt_] - off[m]).long()
            assert int(codes.min()) >= 0 and int(codes.max()) < K[m]
            Dl = X - Em
            gr = row0 + bb
            st["nE"][gr, pp] = Em.norm(dim=1).numpy()
            st["nD"][gr, pp] = Dl.norm(dim=1).numpy()
            st["nX"][gr, pp] = X.norm(dim=1).numpy()
            if m in mu:
                do_variants(m, X, Dl, gr, pp)
            else:
                pending[m].append((X, Dl, gr, pp))
                pre_rows[m] += sorted(set(gr.tolist()) - set(pre_rows[m]))
                if len(pre_rows[m]) >= PRE:
                    settle(m)
            sum_x[m].index_add_(0, codes, X.double())
            n_c[m].index_add_(0, codes, torch.ones(len(codes), dtype=torch.float64))
            sum_D[m] += Dl.double().sum(0)
            n_m[m] += len(codes)
        row0 += B
        if bi % 50 == 0:
            say(f"batch {bi} rows {row0} {time.time() - t0:.0f}s")
    say(f"pass done: {row0} rows in {time.time() - t0:.0f}s")
    short = {MODS[m]: len(pre_rows[m]) for m in MODS if pending[m]}
    for m in MODS:
        if pending[m]:                       # fewer than PRE rows hold it (a smoke run): set from those there are
            settle(m)

    # ---- per code, after the pass: the code-mean input x-bar_c, and the code with the modality's mean context
    per = {}
    for m in MODS:
        if not n_m[m]:
            continue
        pres = torch.nonzero(n_c[m] > 0).flatten()
        xbar = (sum_x[m][pres] / n_c[m][pres, None]).float()
        Dbar = (sum_D[m] / n_m[m]).float()
        seen = np.flatnonzero(np.load(FEAT / "labels" / "codefreq.npz")[MODS[m]] > 0)
        Dcode = router_D(ri, W[off[m] + torch.as_tensor(seen)] + Dbar[None])
        per.update({f"{m}_present": pres.numpy(), f"{m}_n": n_c[m][pres].numpy(), f"{m}_xbar": xbar.numpy(),
                    f"{m}_Dxbar": router_D(ri, xbar), f"{m}_seen": seen, f"{m}_Dcode": Dcode,
                    f"{m}_Dbar": Dbar.numpy(), f"{m}_Ebar": Ebar[m].numpy(), f"{m}_mu": mu[m].numpy(),
                    f"{m}_t": np.array(tt[m]), f"{m}_u": U[m].numpy()})

    # ---- gates GX0 and GX1 (with their controls)
    R = slice(0, row0)
    r1_lab, r1_dep, r1_gate = z1["label"][R], z1["depth"][R], z1["gate"][R].astype(np.float32)
    gx0 = {"labels_equal": bool(np.array_equal(lab_all[R], r1_lab)),
           "input_mod_equal": bool(np.array_equal(imod_all[R], z1["input_mod"][R])),
           "control_rolled_labels_differ": bool(not np.array_equal(np.roll(r1_lab, 1, 0), lab_all[R]))}
    gx0["pass"] = gx0["labels_equal"] and gx0["input_mod_equal"] and gx0["control_rolled_labels_differ"]
    agree = top1[R] == r1_dep
    dis = ~agree
    gate_ok = np.abs(st["p_top"][R] - r1_gate) <= 1e-3
    shift = float((top1[R][:, 1:] == r1_dep[:, :-1]).mean())
    gx1 = {"agree": float(agree.mean()), "n_disagree": int(dis.sum()),
           "max_margin_at_disagreement": float(st["margin"][R][dis].max()) if dis.any() else 0.0,
           "gate_within_1e-3": float(gate_ok.mean()), "control_shifted_agree": shift}
    gx1["pass"] = (gx1["agree"] >= 0.999 and gx1["max_margin_at_disagreement"] < 1e-3
                   and gx1["gate_within_1e-3"] >= 0.999)
    gx1["control_fails"] = shift < 0.99
    gates = {"GX0": gx0, "GX1": gx1, "rows": int(row0), "smoke": bool(max_b), "mu_t_short_of_128_rows": short,
             "all_pass": gx0["pass"] and gx1["pass"] and gx1["control_fails"]}
    say("GX0", gx0)
    say("GX1", gx1)
    np.savez(out_dir / f"x_{body}.npz", top1=top1[R], **{k: v[R] for k, v in st.items()}, **per)
    (out_dir / f"gates_x_{body}.json").write_text(json.dumps(gates, indent=1) + "\n")
    say("capture", body, "gates", "PASS" if gates["all_pass"] else "FAIL")
    return 0 if gates["all_pass"] else 1


def cmd_regate(a):
    """F-A6' (§R8'): GX1's agreement clause read at positions whose CPU top-two margin is >= TIE; below it reported.
    Recomputed from the stored arrays; the original verdict is kept beside it."""
    TIE = 1e-5
    for body in A_:
        gp = OUT / f"gates_x_{body}.json"
        g = json.loads(gp.read_text())
        if g["smoke"]:
            raise SystemExit(f"{gp} is a smoke")
        z = np.load(OUT / f"x_{body}.npz")
        z1 = np.load(READ1 / f"e1_{body}" / "checkpoint-3300" / "tokens_router.npz")
        t, mg, pt = z["top1"], z["margin"], z["p_top"]
        dep, gate = z1["depth"], z1["gate"].astype(np.float32)
        dis = t != dep
        far = mg >= TIE
        g1 = g.get("GX1_F-A6", g["GX1"])
        am = {"tie_margin": TIE, "agree_at_margin_ge_tie": float((~dis[far]).mean()),
              "n_below_tie": int((~far).sum()), "share_below_tie": float((~far).mean()),
              "agree_below_tie": float((~dis[~far]).mean()) if (~far).any() else 1.0,
              "n_disagree": int(dis.sum()), "max_margin_at_disagreement": float(mg[dis].max()) if dis.any() else 0.0,
              "gate_within_1e-3": float((np.abs(pt - gate) <= 1e-3).mean()),
              "control_shifted_agree": float((t[:, 1:] == dep[:, :-1]).mean())}
        am["pass"] = (am["agree_at_margin_ge_tie"] >= 0.999 and am["max_margin_at_disagreement"] < 1e-3
                      and am["gate_within_1e-3"] >= 0.999)
        am["control_fails"] = am["control_shifted_agree"] < 0.99
        g["GX1_F-A6"] = g1
        g["GX1"] = am
        g["all_pass"] = bool(g["GX0"]["pass"] and am["pass"] and am["control_fails"])
        g["amendment"] = "F-A6' (mor-features.md §R8'): GX1's agreement at margins >= 1e-5"
        gp.write_text(json.dumps(g, indent=1) + "\n")
        say("regate", body, am, "PASS" if g["all_pass"] else "FAIL")
    return 0


# ================================================================================================= read

def code_means(z, frame, m, key):
    """Per code, the mean over its E1 cells (0..194) of a per-position array."""
    r, p, c = frame[m]
    v = z[key][r, p].astype(np.float64)
    ok = np.isfinite(v)
    s = np.bincount(c[ok], weights=v[ok], minlength=c.max() + 1)
    n = np.bincount(c[ok], minlength=c.max() + 1)
    return s, n


def null_routers(X, y, n=N_NULL, seed=SEED, d_hidden=None):
    """W5: kappa of n random routers with MLPRouter's shapes and init (N(0, 0.02)), on inputs X."""
    import torch
    import torch.nn.functional as F
    d = X.shape[1]
    h = d_hidden or 2 * d
    Xt = torch.as_tensor(X, dtype=torch.float32)
    out = []
    for k in range(n):
        g = torch.Generator().manual_seed(seed + k)
        W1 = torch.randn(h, d, generator=g) * 0.02
        W2 = torch.randn(3, h, generator=g) * 0.02
        with torch.no_grad():
            D = exp_depth(F.gelu(Xt @ W1.T) @ W2.T)[0]
        out.append(spearman(y, D))
    return np.array(out)


def cmd_read(a):
    cpu_only()
    import torch
    off, K = vocab()
    cnt, lf = freqs()
    frame = e1_frame()
    e1c = e1_codes(frame, K)
    w = json.loads((OUT / "w.json").read_text())
    st = json.loads((OUT / "selftest.json").read_text())
    gw = json.loads((OUT / "gates_w.json").read_text())
    gx = {b: json.loads((OUT / f"gates_x_{b}.json").read_text()) for b in A_}
    stop = [k for k, v in (("gates_w", gw["all_pass"]), ("W1 permutation", w["W1_gate_pass"]),
                           ("selftest", st["all_pass"]), *[(f"gates_x {b}", gx[b]["all_pass"]) for b in A_]) if not v]
    if stop or any(gx[b]["smoke"] for b in A_):
        raise SystemExit(f"a gate fails or a capture is a smoke: {stop}")
    wr = np.load(OUT / "w_reads.npz")
    X = {b: np.load(OUT / f"x_{b}.npz") for b in A_}
    rts = {b: RouterInput(load_model(b, 3300)[0]) for b in A_}       # the learned routers, for the descriptive reads
    res = {}
    for m in MODS:
        codes = e1c[m][0]
        y = lf[m][codes]
        row = {"n_e1_codes": int(len(codes))}
        for b in A_:
            z = X[b]
            r = {}

            def cm(key):
                s, n = code_means(z, frame, m, key)
                return s[codes] / n[codes]
            Dreal = cm("D_real")
            r["k_real"] = spearman(y, Dreal)
            r["k_real_ci"] = kappa_ci(y, Dreal)
            r["k_top"] = spearman(y, cm("top1"))                 # the captured (top-1) depth
            for v in VARIANTS + ("ctx",):
                r[f"k_{v}"] = spearman(y, cm(f"D_{v}"))
            seen = z[f"{m}_seen"]
            Dcode = dict(zip(seen.tolist(), z[f"{m}_Dcode"].tolist()))
            r["k_code"] = spearman(y, np.array([Dcode[int(c)] for c in codes]))
            pres = z[f"{m}_present"]
            ix = np.searchsorted(pres, codes)
            assert np.array_equal(pres[ix], codes)
            Dx = z[f"{m}_Dxbar"][ix]
            r["k_xbar"] = spearman(y, Dx)
            base = r["k_real"]
            for v in ("dir", "norm", "dironly", "ctx", "code", "xbar"):
                r[f"s_{v}"] = r[f"k_{v}"] / base if base else float("nan")
            r["s_rand"] = float(np.mean([r[f"k_rand{k}"] for k in range(N_RAND)])) / base if base else float("nan")
            for v in ("dir", "norm", "ctx"):
                r[f"k_{v}_ci"] = kappa_ci(y, cm(f"D_{v}"))
            r["k_code_ci"] = kappa_ci(y, np.array([Dcode[int(c)] for c in codes]))
            # W5: random routers on the code-mean real inputs x-bar_c
            nk = null_routers(z[f"{m}_xbar"][ix], y)
            r["null_xbar"] = {"p2.5": float(np.percentile(nk, 2.5)), "p97.5": float(np.percentile(nk, 97.5)),
                              "median": float(np.median(nk)), "abs_median": float(np.median(np.abs(nk)))}
            # validity of the weights-only reads: Spearman(D_P(c), the code's mean real D) over E1 codes
            for P in ("D0", "D1"):
                ws = wr[f"{b}_3300_{m}_seen"]
                wD = dict(zip(ws.tolist(), wr[f"{b}_3300_{m}_{P}"].tolist()))
                r[f"valid_{P}"] = spearman(np.array([wD[int(c)] for c in codes]), Dreal, floor=False)
            # descriptive: the code part's share of x, top and bottom deciles of log f (cells' medians)
            rr, pp, cc = frame[m]
            ratio = z["nE"][rr, pp] / z["nX"][rr, pp]
            lfc = lf[m][cc]
            q10, q90 = np.quantile(lfc, [0.1, 0.9])
            r["normE_over_normx"] = {"rare_decile": float(np.median(ratio[lfc <= q10])),
                                     "frequent_decile": float(np.median(ratio[lfc >= q90])),
                                     "all": float(np.median(ratio))}
            r["mean_depth"] = float(np.nanmean(z["top1"][rr, pp]))
            # descriptive (added 2026-12-21 11:41 CET by `date`, before Tier X's numbers): the frequency direction of the router's own input
            # space, u_x = the ridge direction of log f on the code-mean inputs x-bar_c (fit on these codes), removed
            # from x-bar_c beside E's u; and the first principal component of x-bar_c (its variance share, its rank
            # correlation with log f, and the router read on x-bar_c reduced to its mean plus PC1)
            xb = z[f"{m}_xbar"][ix].astype(np.float64)
            _, ux = w1_fit(xb, y)
            mu_x = xb.mean(0)
            uE = z[f"{m}_u"].astype(np.float64)

            def read_x(Xn):
                return router_D(rts[b], torch.as_tensor(Xn, dtype=torch.float32))
            rem = lambda Xn, u: Xn - np.outer((Xn - mu_x) @ u, u)        # noqa: E731
            r["k_xbar_minus_uE"] = spearman(y, read_x(rem(xb, uE)))
            r["k_xbar_minus_ux"] = spearman(y, read_x(rem(xb, ux)))
            r["cos_uE_ux"] = float(uE @ ux)
            Uc, Sc, Vc = np.linalg.svd(xb - mu_x, full_matrices=False)
            pc1 = Uc[:, 0] * Sc[0]
            r["pc1_share"] = float(Sc[0] ** 2 / np.sum(Sc ** 2))
            r["pc1_sp_logf"] = spearman(y, pc1, floor=False)
            r["k_xbar_pc1_only"] = spearman(y, read_x(mu_x + np.outer(pc1, Vc[0])))
            row[b] = r
        ka, kb = row["A42"]["k_real"], row["A43"]["k_real"]
        sign = 1 if (ka >= COUPLED and kb >= COUPLED) else (-1 if (ka <= -COUPLED and kb <= -COUPLED) else 0)
        row["coupled"] = sign
        if sign:
            both = lambda f: all(f(row[b]) for b in A_)          # noqa: E731
            row["through_dir"] = both(lambda r: r["s_dir"] <= SHARE) and both(lambda r: r["s_rand"] >= RAND_KEEP)
            row["rand_control_holds"] = both(lambda r: r["s_rand"] >= RAND_KEEP)
            row["through_norm"] = both(lambda r: r["s_norm"] <= SHARE)
            code_c = both(lambda r: r["s_code"] >= SHARE)
            ctx_c = both(lambda r: r["s_ctx"] >= SHARE)
            code_lo = both(lambda r: r["s_code"] <= SHARE)
            ctx_lo = both(lambda r: r["s_ctx"] <= SHARE)
            row["carrier"] = ("code" if code_c and ctx_lo else "context" if ctx_c and code_lo else
                              "both" if code_c and ctx_c else "interaction")
            row["learned"] = both(lambda r: (r["k_xbar"] > r["null_xbar"]["p97.5"]) if sign > 0
                                  else (r["k_xbar"] < r["null_xbar"]["p2.5"]))
            row["H_id"] = row["carrier"] in ("code", "both") and not row["through_dir"] and not row["through_norm"]
            row["weights_stand_for_router"] = ("P1" if both(lambda r: r["valid_D1"] >= VALID) else
                                               "P0" if both(lambda r: r["valid_D0"] >= VALID) else "neither")
        res[MODS[m]] = row
        say(MODS[m], "coupled", sign, {b: {k: round(row[b][k], 3) for k in ("k_real", "k_top", "s_dir", "s_rand",
                                                                           "s_norm", "s_code", "s_ctx", "k_xbar")}
                                       for b in A_})
    w1 = w["W1"]
    res["_written_every_body"] = {MODS[m]: all(w1[f"{b}|3300|{MODS[m]}"]["r2"] >= R2_BAR for b in RUNS) for m in MODS}
    doc = {"rules": "mor-features.md §R8 (F-A6, 2026-12-21 11:27 CET)", "per_modality": res,
           "gates": {"gates_w": gw["all_pass"], "W1_perm": w["W1_gate_pass"], "selftest": st["all_pass"],
                     **{f"gates_x_{b}": gx[b]["all_pass"] for b in A_}}}
    (OUT / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    tables(doc, w, gx)
    figure(doc, w, X, frame, e1c, lf)
    say("read done")
    return 0


def cmd_nullrot(a):
    """Descriptive robustness of W5 (§R8, written after the read's numbers; no rule reads it): each seed's own learned
    router on its code-mean inputs rotated at random about their mean, x' = xbar + Q (xbar_c - xbar), Q Haar-random
    (QR of a Gaussian, signs fixed), 200 rotations, seeds SEED + k. Coupled modalities only."""
    cpu_only()
    import torch
    off, K = vocab()
    _, lf = freqs()
    frame = e1_frame()
    e1c = e1_codes(frame, K)
    doc = json.loads((OUT / "read.json").read_text())
    out = {}
    for b in A_:
        z = np.load(OUT / f"x_{b}.npz")
        ri = RouterInput(load_model(b, 3300)[0])
        for m in MODS:
            row = doc["per_modality"][MODS[m]]
            if not row.get("coupled"):
                continue
            codes = e1c[m][0]
            y = lf[m][codes]
            pres = z[f"{m}_present"]
            ix = np.searchsorted(pres, codes)
            assert np.array_equal(pres[ix], codes)
            Xc = torch.as_tensor(z[f"{m}_xbar"][ix], dtype=torch.float32)
            xm = Xc.mean(0, keepdim=True)
            k0 = spearman(y, router_D(ri, Xc))
            assert abs(k0 - row[b]["k_xbar"]) < 1e-6, (k0, row[b]["k_xbar"])      # the same read as W5's
            ks = []
            for k in range(N_NULL):
                g = torch.Generator().manual_seed(SEED + k)
                Q, R = torch.linalg.qr(torch.randn(Xc.shape[1], Xc.shape[1], generator=g, dtype=torch.float64))
                Q = (Q * torch.sign(torch.diagonal(R))[None]).float()
                ks.append(spearman(y, router_D(ri, xm + (Xc - xm) @ Q.T)))
            ks = np.array(ks)
            sign = 1 if row["coupled"] > 0 else -1          # coupled: +1 frequent deeper, -1 rarer deeper
            r = {"k_xbar": float(k0), "p2.5": float(np.percentile(ks, 2.5)), "p97.5": float(np.percentile(ks, 97.5)),
                 "median": float(np.median(ks)), "abs_median": float(np.median(np.abs(ks))),
                 "share_beyond": float(np.mean(ks >= k0) if sign > 0 else np.mean(ks <= k0)),
                 "w5": {kk: row[b]["null_xbar"][kk] for kk in ("p2.5", "p97.5")}}
            r["outside"] = bool(k0 > r["p97.5"]) if sign > 0 else bool(k0 < r["p2.5"])
            out.setdefault(MODS[m], {})[b] = r
            say("nullrot", b, MODS[m], {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()})
    for mn, rr in out.items():
        rr["outside_both"] = all(rr[b]["outside"] for b in A_)
        rr["w5_learned"] = doc["per_modality"][mn]["learned"]
        rr["agrees_with_w5"] = rr["outside_both"] == rr["w5_learned"]
    (OUT / "null_rot.json").write_text(json.dumps(out, indent=1) + "\n")
    say("nullrot done", {mn: (rr["outside_both"], rr["agrees_with_w5"]) for mn, rr in out.items()})
    return 0


# ================================================================================================= tables, figure

def cmd_tables(a):
    off, K = vocab()
    _, lf = freqs()
    frame = e1_frame()
    e1c = e1_codes(frame, K)
    doc = json.loads((OUT / "read.json").read_text())
    w = json.loads((OUT / "w.json").read_text())
    gx = {b: json.loads((OUT / f"gates_x_{b}.json").read_text()) for b in A_}
    X = {b: np.load(OUT / f"x_{b}.npz") for b in A_}
    tables(doc, w, gx)
    figure(doc, w, X, frame, e1c, lf)
    say("tables and figure done")
    return 0


def f3(x):
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:+.2f}"


def tables(doc, w, gx):
    P = doc["per_modality"]
    L = ["### T19. Frequency in the embeddings (F-A6 W1): cross-fitted R² of log10 train frequency from the "
         "code's embedding row (ridge), and Spearman(log f, ‖E‖); seen codes", "",
         "| modality | codes | R² A42 | R² A43 | R² R42 | R² R43 | ρ(log f, ‖E‖) A42 / A43 / R42 / R43 | "
         "R² at 990 / 1980 (A42; A43) | permuted (gate < 0.05) | written on every body |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    W1 = w["W1"]
    for m in MODS.values():
        g = lambda b, s=3300: W1[f"{b}|{s}|{m}"]                 # noqa: E731
        edge = any(g(b, s)["edge_all"] for b in RUNS for s in SAVES)
        L.append(f"| {m} | {g('A42')['n_seen']} | " + " | ".join(f"{g(b)['r2']:.2f}" for b in RUNS) + " | " +
                 " / ".join(f"{g(b)['sp_norm']:+.2f}" for b in RUNS) + " | " +
                 f"{g('A42', 990)['r2']:.2f} / {g('A42', 1980)['r2']:.2f}; {g('A43', 990)['r2']:.2f} / "
                 f"{g('A43', 1980)['r2']:.2f} | " +
                 " / ".join(f"{g(b)['perm_r2']:+.3f}" for b in RUNS) + " | " +
                 ("yes" if P["_written_every_body"][m] else "no") + (" (λ at a grid edge)" if edge else "") + " |")
    L += ["", "### T20. How frequency reaches the router (F-A6, Tier X: the router's real input on E1 at 3300; "
          "κ = Spearman(log f, the code's mean expected depth) over E1 codes; s = κ of a counterfactual input / κ "
          "real; A42 / A43)", "",
          "| modality | E1 codes | κ real [95% CI] | κ top-1 | coupled | s dir (≤ 0.5) | s rand (≥ 0.9) | "
          "s norm (≤ 0.5) | s code | s ctx | s dir-only | κ x̄ vs 200 random routers (2.5–97.5%) | verdicts |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODS.values():
        r = P[m]
        a, b = r["A42"], r["A43"]
        pair = lambda k: f"{f3(a[k])} / {f3(b[k])}"              # noqa: E731
        ci = f"{a['k_real']:+.2f} [{a['k_real_ci'][0]:+.2f}, {a['k_real_ci'][1]:+.2f}] / " \
             f"{b['k_real']:+.2f} [{b['k_real_ci'][0]:+.2f}, {b['k_real_ci'][1]:+.2f}]"
        nul = f"{a['k_xbar']:+.2f} ({a['null_xbar']['p2.5']:+.2f}, {a['null_xbar']['p97.5']:+.2f}) / " \
              f"{b['k_xbar']:+.2f} ({b['null_xbar']['p2.5']:+.2f}, {b['null_xbar']['p97.5']:+.2f})"
        if r["coupled"]:
            v = [("frequent deeper" if r["coupled"] > 0 else "rarer deeper"),
                 "through û: " + ("yes" if r["through_dir"] else "no"),
                 "norm: " + ("yes" if r["through_norm"] else "no"),
                 "carried by: " + r["carrier"],
                 "learned: " + ("yes" if r["learned"] else "no (generic)"),
                 "weights-only read: " + r["weights_stand_for_router"]]
            ver = "; ".join(v)
        else:
            ver = "not coupled (reported only)"
        L.append(f"| {m} | {r['n_e1_codes']} | {ci} | {pair('k_top')} | "
                 f"{'yes' if r['coupled'] else 'no'} | {pair('s_dir')} | {pair('s_rand')} | {pair('s_norm')} | "
                 f"{pair('s_code')} | {pair('s_ctx')} | {pair('s_dironly')} | {nul} | {ver} |")
    L += ["", "Descriptive: the code's share of the router's input, median ‖E[c]‖ / ‖x‖ over E1 cells (rarest decile "
          "of log f / most frequent decile), and the validity of the weights-only reads (Spearman of P0's and P1's "
          "expected depth with the code's mean real one, over E1 codes; F-A6's bar 0.5).", "",
          "| modality | ‖E‖/‖x‖ A42 rare / frequent | A43 rare / frequent | validity P0 (A42 / A43) | "
          "validity P1 (A42 / A43) | mean depth A42 / A43 |", "|---|---|---|---|---|---|"]
    for m in MODS.values():
        a, b = P[m]["A42"], P[m]["A43"]
        L.append(f"| {m} | {a['normE_over_normx']['rare_decile']:.2f} / {a['normE_over_normx']['frequent_decile']:.2f}"
                 f" | {b['normE_over_normx']['rare_decile']:.2f} / {b['normE_over_normx']['frequent_decile']:.2f} | "
                 f"{a['valid_D0']:+.2f} / {b['valid_D0']:+.2f} | {a['valid_D1']:+.2f} / {b['valid_D1']:+.2f} | "
                 f"{a['mean_depth']:.2f} / {b['mean_depth']:.2f} |")
    rot = json.loads((OUT / "null_rot.json").read_text()) if (OUT / "null_rot.json").exists() else {}
    if rot:
        L += ["", "Descriptive, a robustness check of W5 written after the read's numbers (§R8; no rule reads it): the "
              "learned router's κ on the code-mean inputs x̄_c, against W5's 200 random routers at init scale and "
              "against the same learned router reading x̄_c rotated at random about its mean (200 Haar rotations; "
              "same scale and nonlinearity, random reading directions). Coupled modalities.", "",
              "| modality | κ x̄ A42 / A43 | W5 random routers, 2.5–97.5% | rotated learned router, 2.5–97.5% | "
              "share of rotations reaching κ | W5's verdict | rotation's verdict |", "|---|---|---|---|---|---|---|"]
        for m, rr in rot.items():
            ab = [rr[b] for b in A_]
            L.append(f"| {m} | {ab[0]['k_xbar']:+.2f} / {ab[1]['k_xbar']:+.2f} | "
                     + " / ".join(f"({q['w5']['p2.5']:+.2f}, {q['w5']['p97.5']:+.2f})" for q in ab) + " | "
                     + " / ".join(f"({q['p2.5']:+.2f}, {q['p97.5']:+.2f})" for q in ab) + " | "
                     + " / ".join(f"{q['share_beyond']:.3f}" for q in ab) + " | "
                     + ("learned" if rr["w5_learned"] else "generic") + " | "
                     + ("learned" if rr["outside_both"] else "generic") + " |")
    TW = w["tier_w"]
    L += ["", "### T21. The weights-only read over training (F-A6 Tier W; descriptive): κ of P0 (the embedding "
          "alone) and P1 (the code as a one-token sequence) over seen codes, and P1's shares at each save "
          "(A42 / A43)", "",
          "| modality | κ P0 990 / 1980 / 3300 | κ P1 990 / 1980 / 3300 | s dir (P1) 990 / 1980 / 3300 | "
          "s norm (P1) 3300 | cos(û, ∇(logit3 − logit1)) 3300 [share of random directions larger] |",
          "|---|---|---|---|---|---|"]
    for m in MODS.values():
        cell = lambda k: "; ".join(" / ".join(f3(TW[f"{b}|{s}"][m][k]) for s in SAVES) for b in A_)   # noqa: E731
        gc = "; ".join(f"{TW[f'{b}|3300'][m]['grad_cos']['cos']:+.3f} "
                       f"[{TW[f'{b}|3300'][m]['grad_cos']['share_random_larger']:.3f}]" for b in A_)
        L.append(f"| {m} | {cell('k_P0')} | {cell('k_P1')} | {cell('s_dir')} | "
                 f"{' / '.join(f3(TW[f'{b}|3300'][m]['s_norm']) for b in A_)} | {gc} |")
    L.append("")
    L.append("Gates: " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + ". GX1 "
             "(F-A6′, §R8′): " + "; ".join(
                 f"{b} agrees with Read-1's top-1 at {gx[b]['GX1']['agree_at_margin_ge_tie']:.7f} where the top-two "
                 f"margin is ≥ 1e-5 ({gx[b]['GX1']['share_below_tie']:.2%} of positions below it, agreeing at "
                 f"{gx[b]['GX1']['agree_below_tie']:.3f}; F-A6's overall clause {gx[b]['GX1_F-A6']['agree']:.5f}); "
                 f"shifted control {gx[b]['GX1']['control_shifted_agree']:.3f}" for b in A_) + ".")
    text = "\n".join(L) + "\n"
    (OUT / "tables_freq.md").write_text(text)
    put_section("\n### T19.", text)           # mor_p3_features.py `tables` appends freq/tables_freq.md too


def figure(doc, w, X, frame, e1c, lf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    P = doc["per_modality"]
    rot = json.loads((OUT / "null_rot.json").read_text()) if (OUT / "null_rot.json").exists() else {}
    fig, axes = plt.subplots(3, 6, figsize=(17, 9.2), gridspec_kw={"height_ratios": [1.25, 1.05, 0.55]})
    LO, HI = -0.6, 1.4
    for j, (m, name) in enumerate(MODS.items()):
        coup = P[name]["coupled"]
        ax = axes[0, j]
        codes = e1c[m][0]
        y = lf[m][codes]
        bins = np.quantile(y, np.linspace(0, 1, 11))
        for b, col in zip(A_, (C1, C2)):
            for key, ls, alpha in (("D_real", "-", 1.0), ("D_dir", ":", 0.9)):
                s_, n = code_means(X[b], frame, m, key)
                Dm = s_[codes] / n[codes]
                xs, ys = [], []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    k = (y >= lo) & (y <= hi)
                    if k.sum():
                        xs.append(float(np.median(y[k])))
                        ys.append(float(np.mean(Dm[k])))
                ax.plot(xs, ys, ls, color=col, lw=2 if ls == "-" else 1.6, alpha=alpha, marker="o" if ls == "-" else None,
                        ms=3.5, mec="white", mew=0.8)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(f"{name}", fontsize=11, color=TX, loc="left", fontweight="bold")
        ax.set_xlabel("log10 train frequency (decile medians)", fontsize=8, color=TX2)
        if j == 0:
            ax.set_ylabel("code's mean expected depth on E1", fontsize=9, color=TX2)
        ax.grid(color="#ececec", lw=0.8)
        ax.tick_params(labelsize=8, colors=TX2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # ---- row 2: the share of kappa kept under each counterfactual input (coupled modalities only)
        ax2 = axes[1, j]
        keys = (("s_dir", "û removed"), ("s_rand", "random dir. removed"), ("s_norm", "norm equalised"),
                ("s_code", "own code, mean context"), ("s_ctx", "own context, mean code"), ("s_xbar", "code-mean input x̄"))
        ax2.set_title(("coupled" if coup else "not coupled") +
                      f"  κ {P[name]['A42']['k_real']:+.2f} / {P[name]['A43']['k_real']:+.2f}",
                      fontsize=9, color=TX if coup else TX2, loc="left")
        ax2.set_yticks(range(len(keys)))
        ax2.set_yticklabels([lab for _, lab in keys] if j == 0 else [], fontsize=8, color=TX)
        ax2.set_ylim(len(keys) - 0.5, -0.5)
        ax2.set_xlim(LO, HI)
        if coup:
            for i, (k, lab) in enumerate(keys):
                for dx, b, col in ((-0.17, "A42", C1), (0.17, "A43", C2)):
                    v = P[name][b][k]
                    vp = min(max(v, LO), HI)
                    ax2.barh(i + dx, vp, height=0.32, color=col, edgecolor="white", linewidth=1)
                    if vp != v:                       # clipped: the value written inside the bar's end
                        ax2.text(vp + (-0.04 if v > 0 else 0.04), i + dx, f"{v:+.1f}", va="center",
                                 ha="right" if v > 0 else "left", fontsize=7, color="white", fontweight="bold")
            ax2.axvline(0.5, color=TX2, lw=0.8, ls="--")
            ax2.axvline(1.0, color=GR, lw=0.8)
            ax2.axvline(0, color=TX2, lw=0.8)
        else:
            ax2.text(0.5 * (LO + HI), (len(keys) - 1) / 2, "κ under 0.1 on a seed:\nshares not read",
                     ha="center", va="center", fontsize=8.5, color=TX2)
        ax2.set_xlabel("share of κ kept", fontsize=8, color=TX2)
        ax2.tick_params(labelsize=8, colors=TX2)
        ax2.grid(axis="x", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
        # ---- row 3: learned or generic: the learned router's kappa on x-bar against random routers'
        ax3 = axes[2, j]
        ax3.set_xlim(-0.6, 0.7)
        ax3.set_ylim(1.6, -0.6)
        ax3.set_yticks([0, 1])
        ax3.set_yticklabels(list(A_) if j == 0 else [], fontsize=8, color=TX)
        if coup:
            for i, (b, col) in enumerate(zip(A_, (C1, C2))):
                r = P[name][b]
                ax3.plot([r["null_xbar"]["p2.5"], r["null_xbar"]["p97.5"]], [i - 0.13] * 2, color=GR, lw=5,
                         solid_capstyle="butt")
                if name in rot:
                    q = rot[name][b]
                    ax3.plot([q["p2.5"], q["p97.5"]], [i + 0.13] * 2, color=TX2, lw=1.6, solid_capstyle="butt")
                ax3.plot([r["k_xbar"]], [i], "o", color=col, ms=7, mec="white", mew=1.2, zorder=3)
            ax3.set_title("learned: " + ("yes" if P[name]["learned"] else "no (generic)"), fontsize=9,
                          color=TX, loc="left")
            ax3.axvline(0, color=TX2, lw=0.8)
        else:
            ax3.text(0.05, 0.5, "not coupled", ha="center", va="center", fontsize=8.5, color=TX2)
        ax3.set_xlabel("κ on the code-mean inputs x̄", fontsize=8, color=TX2)
        ax3.tick_params(labelsize=8, colors=TX2)
        ax3.grid(axis="x", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax3.spines[sp].set_visible(False)
    h = [Line2D([], [], color=C1, lw=2, marker="o", mec="white", label="A42"),
         Line2D([], [], color=C2, lw=2, marker="o", mec="white", label="A43"),
         Line2D([], [], color=TX2, lw=1.6, ls=":", label="frequency direction û removed (row 1)"),
         Line2D([], [], color=GR, lw=5, label="200 random routers at init, central 95% (row 3)")]
    if rot:
        h.append(Line2D([], [], color=TX2, lw=1.6, label="the learned router, inputs rotated at random, central 95% (row 3)"))
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.905), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Why frequent codes go deep: how a code's train frequency reaches the learned router (E1, checkpoint "
                 "3300)", x=0.01, ha="left", fontsize=12.5, color=TX, fontweight="bold")
    fig.text(0.01, 0.935, "Row 1: code-mean depth by frequency decile. Row 2: the share of the coupling κ = "
             "Spearman(log f, depth) left when the router's input is changed (dashed: F-A6's 0.5 bar). Row 3: the "
             "learned router's κ against routers that read the same inputs at random.", fontsize=9, color=TX2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "fig_freq.png", dpi=150)
    plt.close(fig)


# ================================================================================================= main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("gates")
    sp.add_parser("weights")
    sp.add_parser("selftest")
    c = sp.add_parser("capture")
    c.add_argument("--model", choices=A_, required=True)
    c.add_argument("--max-batches", type=int, default=0, help="a smoke run: writes under freq/smoke, never read")
    sp.add_parser("regate")
    sp.add_parser("read")
    sp.add_parser("tables", help="tables T19-T21 and fig_freq.png again, from the stored read.json")
    sp.add_parser("nullrot", help="descriptive: W5 redone with the learned router on randomly rotated inputs")
    a = ap.parse_args()
    return {"gates": cmd_gates, "weights": cmd_weights, "selftest": cmd_selftest, "capture": cmd_capture,
            "regate": cmd_regate, "read": cmd_read, "tables": cmd_tables,
            "nullrot": cmd_nullrot}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
