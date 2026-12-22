#!/usr/bin/env python
"""Paper C, MoR, image features: where the frequency coupling forms, the router or layer 0's geometry. Rules, gates
and selftest: /data/enric/reports/paper_c/mor_router_inputs/notes/mor-formation.md §M0 (2026-12-21 23:01 CET), fixed
before any number of it. Runs in .venv, on the CPU only: every subcommand that loads a model refuses a visible card.

F-A6's W5 (mor_p3_freq.py) put the learned router's coupling kappa = Spearman(log f, the code's expected depth) on
the code-mean router inputs x-bar_c against 200 random routers reading the same inputs, at checkpoint-3300 only.
F-A9 (mor_p3_kappa.py) found that kappa forms during training. This script captures layer 0's output on E1's 4,416
rows at every save of A42, A43 (learned routers) and their twins R42, R43 (random routers), redoes W5 and the
rotation null at every save, and reads at each cell's formation save whether the geometry (random routers reading
layer 0's output) offered the coupling first, or the router went beyond it (§M0.4).

    selftest  planted carriers on F-A6's stored code-mean inputs (A42, 3300): the read's verdict function, W5 and the
              rotation null must recover every planted verdict (§M0.7)
    capture   --body A42|A43|R42|R43 --save S: the model's own forward on E1's rows at checkpoint-S, stopped at the
              router (F-A6's Tier X); per E1 code its mean router input; for A the learned router at every position;
              gates GF0-GF3; then W5 (six modalities) and the rotation null (A: the coupled four and NDVI).
              --max-batches N: a smoke run (gates and timing only, under formation/smoke/, never read)
    null      --body B --save S: W5 and the rotation null again, from a stored capture
    read      gate GF4, the rule, the descriptive reads (§M0.5), tables_formation.md and fig_formation.png
    tables    the tables and the figure again, from the stored read.json
    ppframe   §M2, post hoc (rule 2026-12-22 04:55 CET): --planted, the planted check; --body B --save S, one of the
              12 units: the capture's pass again, 5 drawn cells per E1 code of each coupled modality, gates GP0-GP4,
              and W5's routers in the per-position frame (pp5), at the 5-cell mean (m5) and against permuted log f
    ppread    §M2.4: the verdicts in the per-position frame beside M1's; tables_ppframe.md

Weights: /data/enric/runs/mor_ma1_weights/<run>/checkpoint-<s> (M-A1's copies, R's pulled by formation/
pull_weights_r.sh; 990, 1980 and 3300 link to phase3/). Outputs: /data/enric/reports/paper_c/mor_point2/features/
formation/. Nothing here writes features/tables.md.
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
import mor_p3_freq as FQ      # noqa: E402  F-A6: frames, frequencies, Spearman, W5's routers, exp_depth, router_D
import mor_p3_swap as SW      # noqa: E402  F-A7: Layer0, the hand path behind GF3

OUT = FQ.FEAT / "formation"
CAP, NUL, SMOKE = OUT / "cap", OUT / "null", OUT / "smoke"
WTS = Path("/data/enric/runs/mor_ma1_weights")
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")       # M-A1's fp32 E1 router captures
KAPPA = FQ.FEAT / "kappa" / "read.json"                                # F-A9's kappa at the 10 saves
SAVES = (330, 660, 990, 1320, 1650, 1980, 2310, 2640, 2970, 3300)
ORDER = (990, 1980, 3300, 1320, 1650, 660, 330, 2310, 2640, 2970)      # §M0.9
BODIES = ("A42", "A43", "R42", "R43")
A_, MODS, SEED, N_NULL = FQ.A_, FQ.MODS, FQ.SEED, FQ.N_NULL
TWIN = {"A42": "R42", "A43": "R43"}
COUPLED = (1, 2, 4, 6)          # S2L2A, S1GRD, DEM, LULC: F-A6's coupled modalities, all frequent deeper (checked)
ROT_MODS = (1, 2, 4, 6, 5)      # the rotation null: the coupled four and NDVI (§M0.2)
STATUS, FRAME = 0.1, 0.5        # F-A9's status threshold; F-A6's "keeps" bar (the frame clause)
TIE, AGREE, MAX_DIS, TOL_D, CTRL_AGREE, TOL_K = 1e-5, 0.999, 1e-3, 1e-3, 0.99, 0.005     # GF1
TOL_X, CTRL_X, TOL_R = 1e-4, 1e-3, 1e-6                                                  # GF3
GF4_X, GF4_K, GF4_CTRL = 1e-4, 1e-3, 1e-2                                                # GF4
GS1_ROWS = (0, 4032)            # GF3's rows: 0-3 and S1GRD's first batch, 4032-4035 (F-A7's GS1)
ST_CODES, ST_AX, ST_HID, ST_GEN0, ST_GEN_MAX = 2000, 2.0, 0.02, 10000, 4000              # the selftest (§M0.7)
C1, C2, TX, TX2, GR = FQ.C1, FQ.C2, FQ.TX, FQ.TX2, FQ.GR
say, spearman = FQ.say, FQ.spearman


# ================================================================================================= basics

def cpu_only():
    import torch
    if torch.cuda.is_available():
        raise SystemExit("this test runs on the CPU only: set CUDA_VISIBLE_DEVICES= (no card is touched)")
    torch.set_num_threads(int(os.environ.get("FORM_THREADS", "2")))


def env():
    """The repo's .env (HF_HOME, HF_HUB_OFFLINE, the token root), as pretrain.py loads it; the shell's values win."""
    from util.env import load_dotenv
    load_dotenv()


def ckpt(body, save):
    return WTS / FQ.RUNS[body] / f"checkpoint-{save}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sums(body):
    want = {}
    for ln in (FQ.PHASE3 / FQ.RUNS[body] / "SHA256SUMS").read_text().splitlines():
        if ln.strip():
            h, f = ln.split()
            want[f] = h
    return want


def gf0(body, save):
    """GF0: the two files the capture loads, hashed at the path it loads, against the run's SHA256SUMS. Control: the
    weights against another save's entry (the next save; 3300 against 2970) must not match."""
    want = sums(body)
    d = ckpt(body, save)
    got = {f: sha256(d / f) for f in ("pytorch_model.bin", "config.json")}
    files = {f: bool(want.get(f"./checkpoint-{save}/{f}") == h) for f, h in got.items()}
    other = SAVES[SAVES.index(save) + 1] if save != SAVES[-1] else SAVES[-2]
    ctrl = want.get(f"./checkpoint-{other}/pytorch_model.bin") != got["pytorch_model.bin"]
    return {"files": files, "path": str(d), "resolved": str(d.resolve()), "control_save": other,
            "pass": all(files.values()), "control_fires": bool(ctrl)}


def load_model(body, save):
    from eo.scripts.eval_forgetting import build_temporal
    model, _, loaded = build_temporal(FQ.CONF[body], str(ckpt(body, save)), device="cpu")
    model.eval()
    return model, loaded


def kappa_F():
    """F-A9's kappa (M-A1's GPU captures) per (seed, modality id, save)."""
    kr = json.loads(KAPPA.read_text())["per_modality"]
    return {(b, m, s): kr[MODS[m]]["by_seed"][b]["saves"][str(s)]["kappa"] for b in A_ for m in MODS for s in SAVES}


class Capture:
    """The router's input x at the MoR layer (F-A6's RouterInput, without its router): a pre-hook takes x and stops the
    forward there. The twins (R) have no router module (mor.rand_router), so the router is optional here."""

    def __init__(self, model):
        from eo.eval import teacher_forced as TF
        layers = list(TF.find_mor_layers(model))
        assert len(layers) == 1, len(layers)
        self.layer = layers[0]
        self.router = getattr(self.layer, "mor_router", None)
        self.temp = float(self.layer.cfg.mor.temp)
        self.x = None
        self.layer.register_forward_pre_hook(self._pre, with_kwargs=True)

    def _pre(self, mod, args, kwargs):
        self.x = (args[0] if args else kwargs["x"]).detach()
        raise FQ._Stop

    def capture(self, model, **inputs):
        import torch
        self.x = None
        with torch.no_grad():
            try:
                model(**inputs)
            except FQ._Stop:
                pass
        assert self.x is not None, "the forward never reached the MoR layer"
        return self.x


class RouterW:
    """A router as a function of its weights: logits = W2 GELU(W1 x / temp) (MLPRouter: no bias, exact GELU). The
    learned routers are rebuilt from the weights each capture stores (GF3 checks this against the module); the
    selftest's random-init routers use the same form."""

    def __init__(self, W1, W2, temp=1.0):
        import torch
        self.W1 = torch.as_tensor(np.asarray(W1), dtype=torch.float32)
        self.W2 = torch.as_tensor(np.asarray(W2), dtype=torch.float32)
        self.temp = float(temp)

    def logits(self, x):
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            return F.gelu((x / self.temp) @ self.W1.T) @ self.W2.T


def init_router(seed, d):
    """A random-init router with MLPRouter's shapes and init, N(0, 0.02), drawn as W5's are (FQ.null_routers)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(2 * d, d, generator=g) * 0.02
    W2 = torch.randn(3, 2 * d, generator=g) * 0.02
    return RouterW(W1, W2, 1.0)


def kappa_of(rf, X, y):
    import torch
    return spearman(y, FQ.router_D(rf, torch.as_tensor(X, dtype=torch.float32)))


_QS = {}


def rotations(d):
    """F-A6's 200 Haar rotations (QR of a d x d Gaussian in float64, signs fixed, seeds SEED + k), computed once."""
    import torch
    if d not in _QS:
        qs = []
        for k in range(N_NULL):
            g = torch.Generator().manual_seed(SEED + k)
            Q, R = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
            qs.append((Q * torch.sign(torch.diagonal(R))[None]).float())
        _QS[d] = qs
    return _QS[d]


def rot_kappas(rf, X, y):
    """F-A6's rotation null: router rf reading X rotated about its mean, x' = x-bar + Q (x_c - x-bar), 200 rotations."""
    import torch
    Xc = torch.as_tensor(X, dtype=torch.float32)
    xm = Xc.mean(0, keepdim=True)
    return np.array([spearman(y, FQ.router_D(rf, xm + (Xc - xm) @ Q.T)) for Q in rotations(Xc.shape[1])])


def band(ks):
    ks = np.asarray(ks, np.float64)
    return {"p2.5": float(np.percentile(ks, 2.5)), "p97.5": float(np.percentile(ks, 97.5)),
            "median": float(np.median(ks)), "abs_median": float(np.median(np.abs(ks)))}


def reach(b, sigma=1):
    """How far a band reaches in the coupled direction: its 97.5th percentile (sigma +1), minus its 2.5th (-1)."""
    return b["p97.5"] if sigma > 0 else -b["p2.5"]


# ================================================================================================= the rule

def verdict(kF, kL, rho, rhoR=None, sigma=1):
    """§M0.4 for one cell. kF: {save: F-A9's kappa} at every save (the formation); kL: {save: the learned router's kappa
    on x-bar_c}, rho: {save: W5's reach on A}, rhoR: {save: the twin's reach}, at the saves read."""
    S = sorted(kF)
    sk = [sigma * kF[s] for s in S]
    sf = next((s for i, s in enumerate(S) if all(v >= STATUS for v in sk[i:])), None)
    out = {"s_f": sf, "s_p": None, "verdict": "neither: not readable"}
    if sf is None:
        return {**out, "why": "no formation"}
    i = S.index(sf)
    out["s_p"] = S[i - 1] if i else None
    out["kF_sf"] = kF[sf]
    if not i:
        return {**out, "why": "formed by the first save"}
    if sf not in kL or sf not in rho:
        return {**out, "why": "the formation save is not read"}
    kl = sigma * kL[sf]
    out.update(kL_sf=kL[sf], frame_share=kl / (sigma * kF[sf]), rho_sf=rho[sf])
    if kl < FRAME * sigma * kF[sf]:
        return {**out, "why": "the code-mean frame does not hold the coupling at its formation"}
    target = max(kl, STATUS)
    read = sorted(s for s in rho if s <= sf)
    Ls = [s for s in read if rho[s] >= target]
    L, B = bool(Ls), bool(kl > rho[sf])
    out.update(L=L, B=B, s_L=Ls[0] if Ls else None, rho_sL=rho[Ls[0]] if Ls else None, why="",
               verdict={(True, False): "layer 0 first", (False, True): "router first", (True, True): "both",
                        (False, False): "neither"}[(L, B)])
    if rhoR is not None:
        out["twin_rho_sp"], out["twin_rho_sf"] = rhoR.get(out["s_p"]), rhoR.get(sf)
        if L:
            LR = [s for s in sorted(rhoR) if s <= sf and rhoR[s] >= target]
            out["twin"] = "generic to training" if LR else "specific to the learned body"
            out["twin_s"] = LR[0] if LR else None
    return out


def beyond_for_good(kL, rho, sigma=1):
    """s_b: the earliest read save from which the learned kappa lies beyond W5's reach at every read save to 3300."""
    S = sorted(s for s in kL if s in rho)
    return next((s for i, s in enumerate(S) if all(sigma * kL[t] > rho[t] for t in S[i:])), None)


# ================================================================================================= selftest

def lin_router(Xref, v):
    """A planted router reading direction v: logits [0, 0, 2 (z - z-bar) / SD(z)], z = x . v, its constants fixed on
    Xref (F-A6's planted routers)."""
    import torch
    v = torch.as_tensor(np.asarray(v), dtype=torch.float32)
    z0 = torch.as_tensor(Xref, dtype=torch.float32) @ v
    c0, s0 = float(z0.mean()), float(z0.std())

    class _Lin:
        def logits(self, x):
            z = (x @ v - c0) * (2.0 / s0)
            return torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], -1)
    return _Lin()


def cmd_selftest(a):
    """§M0.7: planted geometries and routers on F-A6's stored x-bar (A42, 3300); the verdict function, W5 and the rotation
    null must recover every planted verdict."""
    cpu_only()
    env()
    t0 = time.time()
    off, K = FQ.vocab()
    _, lf = FQ.freqs()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    z = np.load(FQ.OUT / "x_A42.npz")
    T = (1, 2, 3)
    checks, res = [], {}
    for m in COUPLED:
        codes = e1c[m][0]
        pres = z[f"{m}_present"]
        ix = np.searchsorted(pres, codes)
        assert np.array_equal(pres[ix], codes)
        sel = np.sort(np.random.default_rng([SEED, m]).choice(len(codes), min(ST_CODES, len(codes)), replace=False))
        X0 = z[f"{m}_xbar"][ix][sel].astype(np.float64)
        y = lf[m][codes][sel]
        n, d = X0.shape
        zy = (y - y.mean()) / y.std()
        for rep in (0, 1):
            g = np.random.default_rng([SEED, m, rep])
            P = X0[g.permutation(n)]
            mu = P.mean(0)
            _, S_, Vt = np.linalg.svd(P - mu, full_matrices=False)
            v1, vmin = Vt[0], Vt[-1]
            AX = P + ST_AX * (S_[0] / np.sqrt(n)) * zy[:, None] * v1[None]
            HID = P + ST_HID * np.sqrt(((P - mu) ** 2).sum(1).mean()) * zy[:, None] * vmin[None]
            r = g.standard_normal(d)
            r -= (r @ v1) * v1
            r -= (r @ vmin) * vmin
            r /= np.linalg.norm(r)
            G = {"P": P, "AX": AX, "HID": HID}
            w5 = {k: FQ.null_routers(X, y) for k, X in G.items()}
            rho = {k: reach(band(v)) for k, v in w5.items()}
            p75 = float(np.percentile(w5["AX"], 75))
            gen, kg = None, None
            for j in range(ST_GEN_MAX):
                rf = init_router(SEED + ST_GEN0 + 1000 * rep + j, d)
                k = kappa_of(rf, AX, y)
                if STATUS <= k <= p75:
                    gen, kg = rf, k
                    break
            if gen is None:
                raise SystemExit(f"selftest construction: no generic router found in {MODS[m]} (p75 {p75:.3f})")
            routers = {("none", "AX"): lin_router(AX, r), ("none", "HID"): lin_router(HID, r),
                       ("none", "P"): lin_router(P, r), ("generic", "AX"): gen, ("hidden", "HID"): lin_router(HID, vmin)}
            kap = {key: kappa_of(rf, G[key[1]], y) for key, rf in routers.items()}
            rot = {key: reach(band(rot_kappas(routers[key], G[key[1]], y)))
                   for key in (("none", "AX"), ("generic", "AX"), ("none", "HID"), ("hidden", "HID"))}
            cases = {1: ("AX", ("none", "generic", "generic"), "AX", "layer 0 first", "generic to training"),
                     2: ("AX", ("none", "generic", "generic"), "P", "layer 0 first", "specific to the learned body"),
                     3: ("HID", ("none", "hidden", "hidden"), "HID", "router first", None),
                     4: ("P", ("none", "none", "none"), "P", "neither: not readable", None),
                     5: ("AX", ("none", "generic", "generic"), "AX", "neither: not readable", None)}
            for c, (geo, rts, twin, want, want_twin) in cases.items():
                kL = {t: kap[(rt, geo)] for t, rt in zip(T, rts)}
                kF = dict(kL)
                if c == 5:
                    kF[2] = 3.0 * kL[2]
                v = verdict(kF, kL, {t: rho[geo] for t in T}, {t: rho[twin] for t in T})
                ok = v["verdict"] == want and (want_twin is None or v.get("twin") == want_twin)
                checks.append((f"{MODS[m]} rep {rep} case {c} W5: {want}" + (f", {want_twin}" if want_twin else ""), ok))
                rec = {"verdict": v["verdict"], "why": v.get("why"), "twin": v.get("twin"), "pass": bool(ok),
                       "kL": kL, "rho": rho[geo], "rho_twin": rho[twin]}
                if c <= 3:
                    vr = verdict(kF, kL, {t: rot[(rt, geo)] for t, rt in zip(T, rts)})
                    okr = vr["verdict"] == want
                    checks.append((f"{MODS[m]} rep {rep} case {c} rotation: {want}", okr))
                    rec.update(rot_verdict=vr["verdict"], rot_rho={t: rot[(rt, geo)] for t, rt in zip(T, rts)},
                               rot_pass=bool(okr))
                res[f"{MODS[m]}|{rep}|{c}"] = rec
            res[f"{MODS[m]}|{rep}|construction"] = {"n_codes": n, "w5_reach": rho, "w5_p75_AX": p75,
                                                   "generic_kappa": kg, "kappas": {"|".join(k): v for k, v in kap.items()}}
            say("selftest", MODS[m], rep, {k: res[f"{MODS[m]}|{rep}|{k}"]["verdict"] for k in range(1, 6)},
                f"{time.time() - t0:.0f}s")
    ok = all(v for _, v in checks)
    doc = {"rule": "mor-formation.md §M0.7", "checks": [{"check": k, "pass": bool(v)} for k, v in checks],
           "n_checks": len(checks), "all_pass": bool(ok), "planted": res, "seconds": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selftest.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    say("selftest", "PASS" if ok else "FAIL", f"{sum(v for _, v in checks)}/{len(checks)}")
    return 0 if ok else 1


# ================================================================================================= capture

def router_weights(router):
    import torch
    seq = router.router
    assert isinstance(seq[1], torch.nn.GELU) and seq[1].approximate == "none" and seq[0].bias is None \
        and seq[2].bias is None, "not MLPRouter's form"
    return seq[0].weight.detach().float().numpy().copy(), seq[2].weight.detach().float().numpy().copy()


def cmd_capture(a):
    cpu_only()
    env()
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    body, save = a.body, a.save
    learned = body in A_
    max_b = a.max_batches or None
    if not max_b:
        sp = OUT / "selftest.json"
        if not sp.exists() or not json.loads(sp.read_text())["all_pass"]:
            raise SystemExit("the selftest does not pass: run `selftest` first")
    od = SMOKE if max_b else CAP
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g0 = gf0(body, save)
    say("GF0", body, save, {k: g0[k] for k in ("pass", "control_fires")})
    off, K = FQ.vocab()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    _, lf = FQ.freqs()
    z1 = np.load(FQ.READ1 / f"e1_{body}" / "checkpoint-3300" / "tokens_router.npz")
    model, loaded = load_model(body, save)
    cap = Capture(model)
    if learned != (cap.router is not None):
        raise SystemExit(f"{body}: the router module is {'missing' if learned else 'present'}")
    rw, W12 = None, {}
    if learned:
        W1, W2 = router_weights(cap.router)
        rw = RouterW(W1, W2, cap.temp)
        W12 = {"W1": W1, "W2": W2, "temp": np.array(cap.temp)}
    l0 = SW.Layer0(model)
    _, cfg = G.build_model(FQ.ARM_ROWS, None, device="cpu")
    if int(cfg.dataloader_num_workers) != 4:
        raise SystemExit("Read-1's rows were served by 4 workers")
    ds, loader = TF.eval_loader(cfg, num_workers=4)
    TF.check_layout(model, ds)
    n_rows, L1 = z1["label"].shape
    if max_b:
        n_rows = min(n_rows, max_b * loader.batch_size)
    d = int(model.config.hidden_size)
    sum_x = {m: torch.zeros(K[m], d, dtype=torch.float64) for m in MODS}
    n_c = {m: torch.zeros(K[m], dtype=torch.float64) for m in MODS}
    lab_all = np.full((n_rows, L1), -1, np.int32)
    imod_all = np.zeros((n_rows, L1), np.int8)
    if learned:
        D_all = np.full((n_rows, L1), np.nan, np.float32)
        mg_all = np.full((n_rows, L1), np.nan, np.float32)
        top_all = np.zeros((n_rows, L1), np.int8)
    gf3 = {"rows": [], "max_rel": 0.0, "ctrl_shift_median": [], "router_max_abs": 0.0 if learned else None}
    row0, tl = 0, time.time()
    for bi, batch in enumerate(loader):
        if max_b and bi >= max_b:
            break
        assert bool(batch["attention_mask"].all()), "E1's rows are full length"
        ids, pos_ids = batch["input_ids"], batch["position_ids"]
        x = cap.capture(model, input_ids=ids, attention_mask=batch["attention_mask"], position_ids=pos_ids)[:, :L1]
        x = x.float()
        B = x.shape[0]
        rows = slice(row0, row0 + B)
        lab, lmod = batch["labels"][:, 1:], batch["modality_ids"][:, 1:]
        lab_all[rows] = torch.where(lab.ne(-100) & lmod.gt(0), lab, torch.full_like(lab, -1)).numpy()
        mids = batch["modality_ids"][:, :-1].numpy()
        imod_all[rows] = mids
        xf = x.reshape(-1, d)
        if learned:
            D, t1, mg, _ = FQ.exp_depth(rw.logits(xf))
            D_all[rows], top_all[rows], mg_all[rows] = D.reshape(B, L1), t1.reshape(B, L1), mg.reshape(B, L1)
        cells = {}
        for m in MODS:
            bb, pp = [], []
            for b in range(B):
                p = np.flatnonzero(mids[b] == m)[:FQ.J]
                bb.append(np.full(p.size, b))
                pp.append(p)
            bb, pp = np.concatenate(bb), np.concatenate(pp)
            cells[m] = (bb, pp)
            if not bb.size:
                continue
            bt, ptt = torch.as_tensor(bb), torch.as_tensor(pp)
            codes = (ids[:, :L1][bt, ptt] - off[m]).long()
            assert int(codes.min()) >= 0 and int(codes.max()) < K[m]
            sum_x[m].index_add_(0, codes, x[bt, ptt].double())
            n_c[m].index_add_(0, codes, torch.ones(len(codes), dtype=torch.float64))
        if row0 in GS1_ROWS:                       # GF3: the hand path at every E1 cell of these rows
            with torch.no_grad():
                Kr, V, cos, sin = l0.rows(ids, pos_ids)
                for b in range(B):
                    P = np.sort(np.concatenate([cells[m][1][cells[m][0] == b] for m in MODS]))
                    Pt = torch.as_tensor(P)
                    ref = x[b, Pt]
                    nr = ref.norm(dim=1)
                    xh = l0.swap(Kr[b], V[b], cos[b], sin[b], Pt, ids=ids[b, Pt])
                    xs = l0.swap(Kr[b], V[b], cos[b], sin[b], Pt, ids=ids[b, Pt], shift=1)
                    gf3["rows"].append(row0 + b)
                    gf3["max_rel"] = max(gf3["max_rel"], float(((xh - ref).norm(dim=1) / nr).max()))
                    gf3["ctrl_shift_median"].append(float(((xs - ref).norm(dim=1) / nr).median()))
                if learned:
                    lm = cap.router(xf / cap.temp)
                    gf3["router_max_abs"] = max(gf3["router_max_abs"], float((lm - rw.logits(xf)).abs().max()))
        row0 += B
        if bi % 100 == 0:
            say(f"batch {bi} rows {row0} {time.time() - tl:.0f}s")
    say(f"pass done: {row0} rows in {time.time() - tl:.0f}s")
    R = slice(0, row0)

    # ---- the code-mean inputs of E1's codes, and the frame's counts
    arrs, counts_ok = {}, True
    for m in MODS:
        codes = e1c[m][0]
        n = n_c[m][torch.as_tensor(codes)]
        ok = n > 0
        xb = torch.full((len(codes), d), float("nan"), dtype=torch.float32)
        xb[ok] = (sum_x[m][torch.as_tensor(codes[ok.numpy()])] / n[ok, None]).float()
        arrs[f"{m}_xbar"], arrs[f"{m}_n"], arrs[f"{m}_codes"] = xb.numpy(), n.numpy().astype(np.int64), codes
        if not max_b:
            counts_ok &= bool(np.array_equal(arrs[f"{m}_n"], e1c[m][1][codes]))

    # ---- GF2: the rows; GF3: the hand path
    gf2 = {"labels_equal": bool(np.array_equal(lab_all[R], z1["label"][R])),
           "input_mod_equal": bool(np.array_equal(imod_all[R], z1["input_mod"][R])),
           "frame_counts_equal": bool(counts_ok) if not max_b else None,
           "control_rolled_labels_differ": bool(not np.array_equal(np.roll(z1["label"][R], 1, 0), lab_all[R]))}
    gf2["pass"] = gf2["labels_equal"] and gf2["input_mod_equal"] and (max_b is not None or gf2["frame_counts_equal"])
    gf2["control_fires"] = gf2["control_rolled_labels_differ"]
    gf3["pass"] = bool(gf3["rows"]) and gf3["max_rel"] <= TOL_X and (not learned or gf3["router_max_abs"] <= TOL_R)
    gf3["control_fires"] = bool(gf3["rows"]) and min(gf3["ctrl_shift_median"]) > CTRL_X
    gates = {"rule": "mor-formation.md §M0.6", "body": body, "save": int(save), "GF0": g0, "GF2": gf2, "GF3": gf3,
             "rows": int(row0), "smoke": bool(max_b), "loaded": loaded, "threads": int(torch.get_num_threads())}

    # ---- GF1 (A): the router against M-A1's fp32 capture at this save
    if learned:
        cdir = CAPS / body / f"checkpoint-{save}" / "fp32"
        rj = json.loads((cdir / "router.json").read_text())
        zc = np.load(cdir / "router.npz")
        lg = zc["logits"][R].astype(np.float64)
        tm = (lg.argmax(-1) + 1).astype(np.int8)
        lg -= lg.max(-1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(-1, keepdims=True)
        Dm = p @ np.array([1.0, 2.0, 3.0])
        t, mg, Dc = top_all[R], mg_all[R], D_all[R].astype(np.float64)
        dis, far = t != tm, mg >= TIE
        gf1 = {"record": {k: rj.get(k) for k in ("run", "ckpt", "precision", "card", "rows", "config")},
               "record_ok": bool(rj["run"] == body and int(rj["ckpt"]) == save and rj["precision"] == "fp32"
                                 and int(rj["rows"]) == 4416 and rj["config"] == FQ.CONF[body]),
               "ma1_depth_is_its_argmax": bool(np.array_equal(zc["depth"][R], tm)),
               "agree_all": float((~dis).mean()), "agree_at_margin_ge_tie": float((~dis[far]).mean()),
               "n_below_tie": int((~far).sum()), "agree_below_tie": float((~dis[~far]).mean()) if (~far).any() else 1.0,
               "n_disagree": int(dis.sum()),
               "max_margin_at_disagreement": float(mg[dis].max()) if dis.any() else 0.0,
               "D_within_1e-3": float((np.abs(Dc - Dm) <= TOL_D).mean()), "D_max_abs_dev": float(np.abs(Dc - Dm).max()),
               "control_shifted_agree": float((t[:, 1:] == tm[:, :-1]).mean())}
        kd = {}
        if not max_b:
            kF = kappa_F()
            for m, (r_, p_, c_) in frame.items():
                codes = e1c[m][0]
                s_ = np.bincount(c_, weights=D_all[r_, p_].astype(np.float64), minlength=K[m])
                n_ = np.bincount(c_, minlength=K[m])
                k = spearman(lf[m][codes], s_[codes] / n_[codes])
                kd[MODS[m]] = {"cpu": k, "F-A9": kF[(body, m, save)], "abs_diff": abs(k - kF[(body, m, save)])}
        gf1["kappa"] = kd
        gf1["pass"] = bool(gf1["record_ok"] and gf1["agree_at_margin_ge_tie"] >= AGREE
                           and gf1["max_margin_at_disagreement"] < MAX_DIS and gf1["D_within_1e-3"] >= AGREE
                           and all(v["abs_diff"] <= TOL_K for v in kd.values()))
        gf1["control_fires"] = gf1["control_shifted_agree"] < CTRL_AGREE
        gates["GF1"] = gf1
    gates["all_pass"] = bool(all(gates[k]["pass"] and gates[k]["control_fires"]
                                 for k in ("GF0", "GF1", "GF2", "GF3") if k in gates))
    gates["seconds_pass"] = round(time.time() - t0, 1)
    say("GF1", {k: v for k, v in gates.get("GF1", {}).items() if k not in ("kappa", "record")} if learned else "-")
    say("GF2", gf2)
    say("GF3", {k: gf3[k] for k in ("max_rel", "router_max_abs", "pass", "control_fires")},
        f"control median min {min(gf3['ctrl_shift_median']):.2e}" if gf3["rows"] else "")
    extra = {"D": D_all[R], "top1": top_all[R], "margin": mg_all[R], **W12} if learned else {}
    np.savez(od / f"{body}_s{save}.npz", **arrs, **extra)
    (od / f"gates_{body}_s{save}.json").write_text(json.dumps(gates, indent=1) + "\n")
    say("capture", body, save, "gates", "PASS" if gates["all_pass"] else "FAIL", "(smoke)" if max_b else "")
    if max_b or not gates["all_pass"]:
        return 0 if gates["all_pass"] else 1
    del sum_x, n_c, model
    return run_nulls(body, save, arrs, rw, lf)


# ================================================================================================= W5 and the rotation null

def run_nulls(body, save, arrs, rw, lf):
    """W5 (the 200 random routers, F-A6's) on every modality's x-bar_c; for A the learned router's kappa on the same
    inputs and the rotation null (ROT_MODS)."""
    import torch
    NUL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res, kk = {}, {}
    for m in MODS:
        X, codes = arrs[f"{m}_xbar"], arrs[f"{m}_codes"]
        assert np.isfinite(X).all(), MODS[m]
        y = lf[m][codes]
        t1 = time.time()
        nk = FQ.null_routers(X, y)
        r = {"n_codes": int(len(codes)), "w5": band(nk)}
        kk[f"{m}_w5"] = nk
        if rw is not None:
            r["k_L"] = spearman(y, FQ.router_D(rw, torch.as_tensor(X, dtype=torch.float32)))
            if m in ROT_MODS:
                rk = rot_kappas(rw, X, y)
                r["rot"] = band(rk)
                kk[f"{m}_rot"] = rk
        r["seconds"] = round(time.time() - t1, 1)
        res[MODS[m]] = r
        say("nulls", body, save, MODS[m], f"{r['seconds']}s")
    doc = {"rule": "mor-formation.md §M0.2", "body": body, "save": int(save), "per_modality": res,
           "seconds": round(time.time() - t0, 1)}
    (NUL / f"{body}_s{save}.json").write_text(json.dumps(doc, indent=1) + "\n")
    np.savez(NUL / f"{body}_s{save}.npz", **kk)
    say("nulls done", body, save, f"{doc['seconds']}s")
    return 0


def cmd_null(a):
    cpu_only()
    g = json.loads((CAP / f"gates_{a.body}_s{a.save}.json").read_text())
    if not g["all_pass"] or g["smoke"]:
        raise SystemExit("the capture does not pass its gates")
    z = np.load(CAP / f"{a.body}_s{a.save}.npz")
    rw = RouterW(z["W1"], z["W2"], float(z["temp"])) if a.body in A_ else None
    _, lf = FQ.freqs()
    return run_nulls(a.body, a.save, {k: z[k] for k in z.files}, rw, lf)


# ================================================================================================= read

def gf4():
    """GF4: A42 and A43 at 3300 reproduce F-A6 (x-bar, kappa_L, W5's band, the rotation band). Control: the 1980
    capture's x-bar against F-A6's 3300 x-bar."""
    fr = json.loads((FQ.OUT / "read.json").read_text())["per_modality"]
    rot = json.loads((FQ.OUT / "null_rot.json").read_text())
    res = {}
    for b in A_:
        z, z19, zo = np.load(CAP / f"{b}_s3300.npz"), np.load(CAP / f"{b}_s1980.npz"), np.load(FQ.OUT / f"x_{b}.npz")
        nj = json.loads((NUL / f"{b}_s3300.json").read_text())["per_modality"]
        dx, dc, dk, dw, dr = [], [], [], [], []
        for m in MODS:
            n = MODS[m]
            codes = z[f"{m}_codes"]
            pres = zo[f"{m}_present"]
            ix = np.searchsorted(pres, codes)
            assert np.array_equal(pres[ix], codes) and np.array_equal(z19[f"{m}_codes"], codes)
            xo = zo[f"{m}_xbar"][ix].astype(np.float64)
            nx = np.linalg.norm(xo, axis=1)
            dx.append(float((np.linalg.norm(z[f"{m}_xbar"] - xo, axis=1) / nx).max()))
            dc.append(float(np.median(np.linalg.norm(z19[f"{m}_xbar"] - xo, axis=1) / nx)))
            dk.append(abs(nj[n]["k_L"] - fr[n][b]["k_xbar"]))
            dw.append(max(abs(nj[n]["w5"][q] - fr[n][b]["null_xbar"][q]) for q in ("p2.5", "p97.5")))
            if n in rot and "rot" in nj[n]:
                dr.append(max(abs(nj[n]["rot"][q] - rot[n][b][q]) for q in ("p2.5", "p97.5")))
        res[b] = {"xbar_max_rel": max(dx), "kL_max_abs": max(dk), "w5_max_abs": max(dw), "rot_max_abs": max(dr),
                  "rot_modalities": len(dr), "control_1980_median_rel_min": min(dc)}
        res[b]["pass"] = bool(max(dx) <= GF4_X and max(dk) <= GF4_K and max(dw) <= GF4_K and max(dr) <= GF4_K
                              and len(dr) == 4)
        res[b]["control_fires"] = bool(min(dc) > GF4_CTRL)
    return res


def load_x(body, save, m):
    with np.load(CAP / f"{body}_s{save}.npz") as z:
        return z[f"{m}_xbar"].copy(), z[f"{m}_codes"].copy()


def load_router(body, save):
    with np.load(CAP / f"{body}_s{save}.npz") as z:
        return RouterW(z["W1"], z["W2"], float(z["temp"]))


def cmd_read(a):
    cpu_only()
    t0 = time.time()
    st = json.loads((OUT / "selftest.json").read_text())
    gates, missing = {}, []
    for b in BODIES:
        for s in SAVES:
            gp = CAP / f"gates_{b}_s{s}.json"
            if gp.exists() and (NUL / f"{b}_s{s}.json").exists():
                gates[(b, s)] = json.loads(gp.read_text())
            else:
                missing.append(f"{b}@{s}")
    bad = [f"{b}@{s}" for (b, s), g in gates.items() if not g["all_pass"] or g["smoke"]]
    if not st["all_pass"] or bad:
        raise SystemExit(f"a gate fails: selftest {st['all_pass']}, captures {bad}")
    g4 = gf4()
    if not all(v["pass"] and v["control_fires"] for v in g4.values()):
        raise SystemExit(f"GF4 fails: {g4}")
    _, lf = FQ.freqs()
    kF = kappa_F()
    fr = json.loads((FQ.OUT / "read.json").read_text())["per_modality"]
    assert all(fr[MODS[m]]["coupled"] == 1 for m in COUPLED) and \
        not any(fr[MODS[m]]["coupled"] for m in MODS if m not in COUPLED), "F-A6's coupled set moved"
    nul = {(b, s): json.loads((NUL / f"{b}_s{s}.json").read_text())["per_modality"] for (b, s) in gates}
    per, verd = {}, {}
    for m in MODS:
        n = MODS[m]
        per[n] = {}
        for b in A_:
            tw = TWIN[b]
            rd = sorted(s for s in SAVES if (b, s) in nul)
            rdt = sorted(s for s in SAVES if (tw, s) in nul)
            row = {"saves": {}}
            for s in SAVES:
                e = {"kappa_F": kF[(b, m, s)]}
                if (b, s) in nul:
                    q = nul[(b, s)][n]
                    e.update(kappa_L=q["k_L"], w5=q["w5"], rot=q.get("rot"),
                             kappa_real_cpu=gates[(b, s)]["GF1"]["kappa"][n]["cpu"])
                    e["beyond_w5"] = bool(q["k_L"] > reach(q["w5"]))
                if (tw, s) in nul:
                    e["twin_w5"] = nul[(tw, s)][n]["w5"]
                row["saves"][str(s)] = e
            kL = {s: nul[(b, s)][n]["k_L"] for s in rd}
            rho = {s: reach(nul[(b, s)][n]["w5"]) for s in rd}
            rhoR = {s: reach(nul[(tw, s)][n]["w5"]) for s in rdt}
            kf = {s: kF[(b, m, s)] for s in SAVES}
            row["s_b"] = beyond_for_good(kL, rho)
            if m in COUPLED or (m == 5 and b == "A43"):
                v = verdict(kf, kL, rho, rhoR)
                if m in ROT_MODS:
                    rr = {s: reach(nul[(b, s)][n]["rot"]) for s in rd if nul[(b, s)][n].get("rot")}
                    vr = verdict(kf, kL, rr)
                    v["rotation"] = {k: vr.get(k) for k in ("verdict", "why", "L", "B", "s_L", "rho_sf", "rho_sL")}
                    v["rotation_agrees"] = vr["verdict"] == v["verdict"]
                v["descriptive_only"] = m not in COUPLED
                row["verdict"] = v
                verd[(n, b)] = v
            per[n][b] = row
        if m in COUPLED:
            vs = [per[n][b]["verdict"]["verdict"] for b in A_]
            per[n]["seeds_agree"] = vs[0] == vs[1]
        say(n, {b: (per[n][b].get("verdict") or {}).get("verdict") for b in A_})

    # ---- descriptive: the router x geometry matrix (A), the bracket's 2 x 2, the twin read
    mat, brk, twin = {}, {}, {}
    for b in A_:
        rd = sorted(s for s in SAVES if (b, s) in nul)
        routers = {t: load_router(b, t) for t in rd}
        for m in MODS:
            n = MODS[m]
            X, codes = {}, None
            for s in rd:
                X[s], c_ = load_x(b, s, m)
                assert codes is None or np.array_equal(c_, codes)
                codes = c_
            y = lf[m][codes]
            M = {t: {s: kappa_of(routers[t], X[s], y) for s in rd} for t in rd}
            mat[f"{b}|{n}"] = {str(t): {str(s): v for s, v in M[t].items()} for t in rd}
            for s in rd:
                assert abs(M[s][s] - nul[(b, s)][n]["k_L"]) < 1e-6, (b, n, s)
            v = verd.get((n, b))
            if v and v.get("s_p") in M and v.get("s_f") in M:
                sp, sf = v["s_p"], v["s_f"]
                kpp, kpf, kfp, kff = M[sp][sp], M[sp][sf], M[sf][sp], M[sf][sf]
                dlt = kff - kpp
                geo = 0.5 * ((kpf - kpp) + (kff - kfp))
                rou = 0.5 * ((kfp - kpp) + (kff - kpf))
                rel = np.linalg.norm(X[sf] - X[sp], axis=1) / np.linalg.norm(X[sp], axis=1)
                ma, mb = X[sp].mean(0), X[sf].mean(0)
                brk[f"{b}|{n}"] = {"s_p": sp, "s_f": sf, "k_pp": kpp, "k_pf": kpf, "k_fp": kfp, "k_ff": kff,
                                   "delta": dlt, "geometry_part": geo, "router_part": rou,
                                   "geometry_share": geo / dlt if dlt else float("nan"),
                                   "drift_median_rel": float(np.median(rel)),
                                   "cos_means": float(ma @ mb / np.linalg.norm(ma) / np.linalg.norm(mb))}
            tw = TWIN[b]
            tr = {}
            for s in rd:
                if (tw, s) not in nul:
                    continue
                XR, cR = load_x(tw, s, m)
                assert np.array_equal(cR, codes)
                ca = np.sum(X[s] * XR, 1) / np.linalg.norm(X[s], axis=1) / np.linalg.norm(XR, axis=1)
                Xa, Xr = X[s] - X[s].mean(0), XR - XR.mean(0)
                cc = np.sum(Xa * Xr, 1) / np.linalg.norm(Xa, axis=1) / np.linalg.norm(Xr, axis=1)
                tr[str(s)] = {"kappa_router_on_twin": kappa_of(routers[s], XR, y), "kappa_L": M[s][s],
                              "cos_median": float(np.median(ca)), "cos_centred_median": float(np.median(cc))}
            twin[f"{b}|{n}"] = tr
            say("matrix", b, n, f"{time.time() - t0:.0f}s")
    doc = {"rule": "mor-formation.md §M0.4 (2026-12-21 23:01 CET)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"),
           "saves": list(SAVES), "missing": missing, "per_modality": per, "matrix": mat, "bracket": brk,
           "twin_read": twin,
           "gates": {"selftest": st["all_pass"], "selftest_checks": st["n_checks"], "GF4": g4,
                     "captures": len(gates), "all_captures_pass": not bad},
           "gate_numbers": {f"{b}@{s}": {"GF1_agree_ge_tie": g.get("GF1", {}).get("agree_at_margin_ge_tie"),
                                         "GF1_n_below_tie": g.get("GF1", {}).get("n_below_tie"),
                                         "GF1_D_max_abs_dev": g.get("GF1", {}).get("D_max_abs_dev"),
                                         "GF1_kappa_max_diff": max((v["abs_diff"] for v in
                                                                    g.get("GF1", {}).get("kappa", {}).values()),
                                                                   default=None),
                                         "GF1_control": g.get("GF1", {}).get("control_shifted_agree"),
                                         "GF3_max_rel": g["GF3"]["max_rel"],
                                         "GF3_control_min": min(g["GF3"]["ctrl_shift_median"]),
                                         "GF3_router_max_abs": g["GF3"]["router_max_abs"],
                                         "seconds": g["seconds_pass"]} for (b, s), g in gates.items()},
           "seconds": round(time.time() - t0, 1)}
    (OUT / "read.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    tables(doc)
    figure(doc)
    say("read done", f"{doc['seconds']}s")
    return 0


def cmd_tables(a):
    doc = json.loads((OUT / "read.json").read_text())
    tables(doc)
    figure(doc)
    say("tables and figure done")
    return 0


# ================================================================================================= tables, figure

def f2(x):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2f}"


def tables(doc):
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6, 3, 5)]
    S = doc["saves"]
    L = ["### T31. Where the frequency coupling forms (mor-formation.md §M0.4): at each cell's formation save s_f "
         "(F-A9's κ reaches 0.1 there and stays), the learned router's κ on the code-mean router inputs x̄_c against "
         "200 random routers reading the same x̄_c (W5's reach ρ = their 97.5th percentile). L: some save ≤ s_f has "
         "ρ ≥ max(κ_L(s_f), 0.1); B: κ_L(s_f) > ρ(s_f). Twin: the same L with R's layer 0 output.", "",
         "| modality | seed | s_p → s_f | κ_F(s_f) | κ_L(s_f) (frame share) | ρ(s_f) | L at (ρ there) | B | verdict | "
         "rotation null | twin (ρ_R at s_p / s_f) | beyond for good from |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        for b in A_:
            v = P[n][b].get("verdict")
            if not v:
                continue
            tag = " (descriptive)" if v.get("descriptive_only") else ""
            if v["verdict"].startswith("neither: not"):
                L.append(f"| {n}{tag} | {b} | {v.get('s_p') or '–'} → {v.get('s_f') or '–'} | {f2(v.get('kF_sf'))} | "
                         f"{f2(v.get('kL_sf'))}" + (f" ({v['frame_share']:.2f})" if v.get("frame_share") is not None
                                                     else "") + f" | {f2(v.get('rho_sf'))} | – | – | "
                         f"{v['verdict']} ({v['why']}) | – | – | {P[n][b].get('s_b') or '–'} |")
                continue
            rot = v.get("rotation", {})
            twn = v.get("twin", "–")
            L.append(f"| {n}{tag} | {b} | {v['s_p']} → {v['s_f']} | {f2(v['kF_sf'])} | {f2(v['kL_sf'])} "
                     f"({v['frame_share']:.2f}) | {f2(v['rho_sf'])} | "
                     + (f"{v['s_L']} ({f2(v['rho_sL'])})" if v["L"] else "no") + f" | {'yes' if v['B'] else 'no'} | "
                     f"**{v['verdict']}** | {rot.get('verdict', '–')}"
                     + ("" if v.get("rotation_agrees", True) else " (disagrees)") + f" | {twn} "
                     f"({f2(v.get('twin_rho_sp'))} / {f2(v.get('twin_rho_sf'))}) | {P[n][b].get('s_b') or 'never'} |")
    L += ["", "### T32. Over training (descriptive): per save, the learned router's κ on x̄_c (κ_L), F-A9's κ (κ_F), "
          "W5's central 95% on A's layer 0 output, the rotation null's, and W5's on the twin's (R42 for A42, R43 for "
          "A43); median |κ| of W5 on A / on the twin.", "",
          "| modality | seed | quantity | " + " | ".join(str(s) for s in S) + " |",
          "|---|---|---|" + "---|" * len(S)]

    def cell(e, key):
        if key == "kL":
            return f2(e.get("kappa_L"))
        if key == "kF":
            return f2(e.get("kappa_F"))
        if key in ("w5", "rot", "twin_w5"):
            q = e.get(key)
            return f"{q['p2.5']:+.2f}…{q['p97.5']:+.2f}" if q else "–"
        if key == "absmed":
            a_, r_ = e.get("w5"), e.get("twin_w5")
            return (f"{a_['abs_median']:.2f}" if a_ else "–") + " / " + (f"{r_['abs_median']:.2f}" if r_ else "–")
    names = (("kL", "κ_L"), ("kF", "κ_F"), ("w5", "W5 on A"), ("rot", "rotation"), ("twin_w5", "W5 on twin"),
             ("absmed", "median |κ| A / twin"))
    for n in order:
        for b in A_:
            for key, lab in names:
                L.append(f"| {n} | {b} | {lab} | " + " | ".join(cell(P[n][b]["saves"][str(s)], key) for s in S) + " |")
    L += ["", "### T33. The formation bracket, router against geometry (descriptive, §M0.5): κ of the learned router of "
          "save t reading x̄_c of save s, for t, s ∈ {s_p, s_f}; the change κ(s_f, s_f) − κ(s_p, s_p) split into a "
          "geometry part and a router part (each averaged over the two orders); the inputs' drift between the saves "
          "(median relative change of x̄_c; cosine of the two means). Beside it, at s_f, the learned router reading its "
          "twin's x̄_c, and the two bodies' alignment (median cosine of x̄_c, centred).", "",
          "| modality | seed | s_p → s_f | κ(R_p, G_p) | κ(R_p, G_f) | κ(R_f, G_p) | κ(R_f, G_f) | geometry part | "
          "router part | drift | cos of means | router on twin's x̄ (own) | alignment |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order[:4] + ["NDVI"]:
        for b in A_:
            k = f"{b}|{n}"
            q = doc["bracket"].get(k)
            if not q:
                continue
            tw = doc["twin_read"].get(k, {}).get(str(q["s_f"]), {})
            L.append(f"| {n} | {b} | {q['s_p']} → {q['s_f']} | {f2(q['k_pp'])} | {f2(q['k_pf'])} | {f2(q['k_fp'])} | "
                     f"{f2(q['k_ff'])} | {f2(q['geometry_part'])} | {f2(q['router_part'])} | "
                     f"{q['drift_median_rel']:.2f} | {q['cos_means']:.3f} | {f2(tw.get('kappa_router_on_twin'))} "
                     f"({f2(tw.get('kappa_L'))}) | {tw.get('cos_centred_median', float('nan')):.2f} |")
    g = doc["gates"]
    L += ["", f"Gates: selftest {'pass' if g['selftest'] else 'FAIL'} ({g['selftest_checks']} planted verdicts); "
          f"{g['captures']} captures, GF0–GF3 {'pass' if g['all_captures_pass'] else 'FAIL'}; GF4 (F-A6 reproduced at "
          "3300): " + "; ".join(f"{b} x̄ to {v['xbar_max_rel']:.1e}, κ_L to {v['kL_max_abs']:.1e}, W5 to "
                                f"{v['w5_max_abs']:.1e}, rotation to {v['rot_max_abs']:.1e}" for b, v in g["GF4"].items())
          + "." + (f" Not read: {', '.join(doc['missing'])}." if doc["missing"] else "")]
    text = "\n".join(L) + "\n"
    (OUT / "tables_formation.md").write_text(text)


def figure(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6, 3, 5)]
    S = np.array(doc["saves"])
    fig, ax = plt.subplots(2, 6, figsize=(19, 7.6), sharex=True, sharey=True)
    seen = []
    for i, (b, col) in enumerate(zip(A_, (C1, C2))):
        for j, n in enumerate(order):
            a_ = ax[i, j]
            E = [P[n][b]["saves"][str(s)] for s in S]

            def series(key, q=None):
                out = []
                for e in E:
                    v = e.get(key)
                    out.append(np.nan if v is None else (v[q] if q else v))
                out = np.array(out, float)
                seen.append(out)
                return out
            a_.fill_between(S, series("w5", "p2.5"), series("w5", "p97.5"), color=GR, alpha=0.45, lw=0)
            for q in ("p2.5", "p97.5"):
                a_.plot(S, series("twin_w5", q), color=TX2, lw=1.1, ls="-.")
                if n in ("S2L2A", "S1GRD", "DEM", "LULC", "NDVI"):
                    a_.plot(S, series("rot", q), color=TX, lw=0.9, ls=":")
            a_.plot(S, series("kappa_F"), color=col, lw=1.3, ls="--", alpha=0.85)
            a_.plot(S, series("kappa_L"), "-o", color=col, lw=2, ms=3.5, mec="white", mew=0.7)
            v = P[n][b].get("verdict")
            title = n
            if v:
                if v.get("s_f") and v.get("s_p"):
                    a_.axvspan(v["s_p"], v["s_f"], color=col, alpha=0.10, lw=0)
                if v.get("s_f"):
                    a_.axvline(v["s_f"], color=col, lw=1.0, alpha=0.6)
                lab = v["verdict"].replace("neither: not readable", "not readable")
                if lab == "not readable" and v.get("why"):
                    lab += {"no formation": " (no formation)", "formed by the first save": " (formed at 330)",
                            "the formation save is not read": " (s_f not read)"}.get(
                        v["why"], " (frame)" if v["why"].startswith("the code-mean frame") else f" ({v['why']})")
                if v.get("twin"):
                    lab += "; twin: " + ("generic" if v["twin"].startswith("generic") else "specific")
                title += (" (descriptive)" if v.get("descriptive_only") else "") + f"\n{lab}"
            elif n in ("S1RTC", "NDVI"):
                title += "\nnot coupled"
            a_.set_title(title, fontsize=9, color=TX, loc="left")
            a_.axhline(0, color=GR, lw=0.8)
            a_.axhline(STATUS, color=TX2, lw=0.6, alpha=0.6)
            a_.tick_params(labelsize=8, colors=TX2)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            if j == 0:
                a_.set_ylabel(f"{b}: κ = Spearman(log f, depth)", fontsize=9, color=TX2)
            if i == 1:
                a_.set_xlabel("checkpoint (updates)", fontsize=9, color=TX2)
    allv = np.concatenate([s_[np.isfinite(s_)] for s_ in seen] + [np.array([-0.3, 0.3])])
    ax[0, 0].set_ylim(max(-1.0, float(allv.min()) - 0.05), min(1.0, float(allv.max()) + 0.05))
    h = [Line2D([], [], color=TX, lw=2, marker="o", mec="white", label="learned router on x̄_c (κ_L; A42 blue, A43 orange)"),
         Line2D([], [], color=TX, lw=1.3, ls="--", label="F-A9's κ (per position)"),
         Patch(color=GR, alpha=0.45, label="200 random routers on A's layer 0 output (central 95%)"),
         Line2D([], [], color=TX2, lw=1.1, ls="-.", label="the same on the twin R (random-router body)"),
         Line2D([], [], color=TX, lw=0.9, ls=":", label="learned router on rotated x̄_c (central 95%)"),
         Line2D([], [], color=TX2, lw=0.6, alpha=0.6, label="κ = 0.1 (formation threshold)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("Where the frequency coupling forms: the learned router's κ against routers reading layer 0's output "
                 "at random, over training (E1; shaded span: s_p → s_f)", fontsize=12, color=TX, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "fig_formation.png", dpi=150)
    plt.close(fig)


# ================================================================================================= §M2: the frame check

PP = OUT / "ppframe"
PP_UNITS = (("A42", 330), ("A43", 330), ("R42", 330), ("R43", 330), ("A42", 660), ("A42", 990), ("A42", 1650),
            ("A43", 1320), ("A43", 1650), ("A43", 1980), ("A42", 3300), ("A43", 3300))        # §M2.2, in order
PP_K, PP_SEED, PP_CHUNK = 5, 20261222, 16384
PP_TOL_X, PP_CTRL_X, PP_TOL_D, PP_CTRL_D, PP_FLOOR, PP_TOL_W5 = 1e-5, 1e-2, 1e-5, 1e-4, 0.15, 1e-6     # §M2.3


def pp_draw(frame, e1c):
    """§M2.2: 5 frame cells per E1 code of each coupled modality, drawn without replacement by default_rng(PP_SEED + m),
    codes in increasing order, a code's cells in E1's row-major order (all 5 when it has exactly 5). Returns
    {m: (rows, positions)}, each (codes, 5), rows and positions in Read-1's indexing (the capture's x[:, :L1])."""
    out = {}
    for m in COUPLED:
        r, p, c = frame[m]
        codes, n = e1c[m]
        order = np.argsort(c, kind="stable")             # grouped by code, row-major within a code
        cs = c[order]
        lo, hi = np.searchsorted(cs, codes, "left"), np.searchsorted(cs, codes, "right")
        assert np.array_equal(hi - lo, n[codes]) and (hi - lo).min() >= PP_K, MODS[m]
        rng = np.random.default_rng(PP_SEED + m)
        R = np.empty((len(codes), PP_K), np.int64)
        P = np.empty((len(codes), PP_K), np.int64)
        for i, (a_, b_) in enumerate(zip(lo, hi)):
            idx = order[a_:b_]
            if b_ - a_ > PP_K:
                idx = idx[np.sort(rng.choice(b_ - a_, PP_K, replace=False))]
            R[i], P[i] = r[idx], p[idx]
        out[m] = (R, P)
    return out


def pp_frames(X5, y, rw=None):
    """§M2.2 on one modality's drawn inputs X5 (codes, 5, d): W5's 200 routers' kappa in pp5 (the mean of D over the 5
    cells), m5 (D at the mean of the 5 inputs) and the null (pp5 against log f permuted across codes); given rw, the
    learned router's kappa in pp5 and m5."""
    import torch
    Nc, k, d = X5.shape
    Xf = torch.as_tensor(np.ascontiguousarray(X5.reshape(-1, d)), dtype=torch.float32)
    Xm = torch.as_tensor(X5.astype(np.float64).mean(1), dtype=torch.float32)
    pp, m5, nul = np.empty(N_NULL), np.empty(N_NULL), np.empty(N_NULL)
    for j in range(N_NULL):
        r = init_router(SEED + j, d)
        Dp = FQ.router_D(r, Xf, chunk=PP_CHUNK).reshape(Nc, k).mean(1)
        pp[j] = spearman(y, Dp)
        m5[j] = spearman(y, FQ.router_D(r, Xm, chunk=PP_CHUNK))
        nul[j] = spearman(y[np.random.default_rng(PP_SEED + 1000 + j).permutation(Nc)], Dp)
    out = {"pp5": pp, "m5": m5, "null": nul}
    if rw is not None:
        out["k_L_pp5"] = spearman(y, FQ.router_D(rw, Xf, chunk=PP_CHUNK).reshape(Nc, k).mean(1))
        out["k_L_m5"] = spearman(y, FQ.router_D(rw, Xm, chunk=PP_CHUNK))
    return out


def pp_planted():
    """§M2.3's planted check on S1GRD: its E1 codes, real cell counts and log f; A42's stored x-bar at 3300 as the code
    means mu_c; cells x_i = mu_c + N(0, s^2 I), s making the cells' RMS distance from their code mean equal to the
    codes' RMS distance from the modality mean. Case F keeps mu_c; case 0 permutes it across codes (no frequency in
    the geometry). Also GP5: this code's routers are W5's (kappa on the stored x-bar equals the stored null's)."""
    PP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = 2
    z = np.load(CAP / "A42_s3300.npz")
    mu, n, codes = z[f"{m}_xbar"].astype(np.float64), z[f"{m}_n"].astype(np.int64), z[f"{m}_codes"]
    _, lf = FQ.freqs()
    y = lf[m][codes]
    d = mu.shape[1]
    stored = np.load(NUL / "A42_s3300.npz")[f"{m}_w5"]
    redo = np.array([kappa_of(init_router(SEED + j, d), mu.astype(np.float32), y) for j in range(N_NULL)])
    gp5 = float(np.abs(redo - stored).max())
    say("GP5", f"max |kappa - stored W5| {gp5:.2e}")
    between = float(np.sqrt(((mu - mu.mean(0)) ** 2).sum(1).mean()))
    s = between / np.sqrt(d)
    res = {"rule": "mor-formation.md §M2.3", "modality": MODS[m], "n_codes": int(len(codes)),
           "between_rms": between, "s": s, "GP5_max_abs": gp5}
    for ci, case in enumerate(("F", "0")):
        rng = np.random.default_rng(PP_SEED + 500 + ci)
        M = mu if case == "F" else mu[rng.permutation(len(mu))]
        rd = np.random.default_rng(PP_SEED + m)
        X5 = np.empty((len(M), PP_K, d), np.float32)
        xall = np.empty((len(M), d), np.float32)
        for i in range(len(M)):
            c = M[i] + rng.normal(0.0, s, (int(n[i]), d))
            xall[i] = c.mean(0)
            X5[i] = c if n[i] == PP_K else c[np.sort(rd.choice(int(n[i]), PP_K, replace=False))]
        ka = np.array([kappa_of(init_router(SEED + j, d), xall, y) for j in range(N_NULL)])
        fr = pp_frames(X5, y)
        res[case] = {"all": band(ka), "pp5": band(fr["pp5"]), "m5": band(fr["m5"]), "null": band(fr["null"])}
        say("planted", case, {k: round(v["p97.5"], 3) for k, v in res[case].items()})
    res["case0_pp5_ok"] = bool(res["0"]["pp5"]["p97.5"] <= res["0"]["null"]["p97.5"] + 0.05)
    res["caseF_pp5_ok"] = bool(res["F"]["pp5"]["p97.5"] > res["F"]["null"]["p97.5"] + 0.1)
    res["GP5_ok"] = bool(gp5 <= PP_TOL_W5)
    res["averaging_effect_case0"] = res["0"]["all"]["p97.5"] - res["0"]["pp5"]["p97.5"]
    res["pass"] = res["case0_pp5_ok"] and res["caseF_pp5_ok"] and res["GP5_ok"]
    res["seconds"] = round(time.time() - t0, 1)
    (PP / "planted.json").write_text(json.dumps(res, indent=1) + "\n")
    say("planted", "PASS" if res["pass"] else "FAIL", f"{res['seconds']}s")
    return 0 if res["pass"] else 1


def cmd_ppframe(a):
    """§M2.2: one unit's pass on E1's rows (the capture's), the drawn cells' inputs, gates GP0-GP4, the frames."""
    cpu_only()
    if a.planted:
        return pp_planted()
    env()
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    body, save, max_b = a.body, a.save, a.max_batches or None
    if (body, save) not in PP_UNITS:
        raise SystemExit(f"{body}@{save} is not one of §M2.2's units")
    pl = PP / "planted.json"
    if not max_b and (not pl.exists() or not json.loads(pl.read_text())["pass"]):
        raise SystemExit("the planted check does not pass: run `ppframe --planted` first")
    learned = body in A_
    od = PP / "smoke" if max_b else PP
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g0 = gf0(body, save)
    say("GP0", body, save, {k: g0[k] for k in ("pass", "control_fires")})
    off, K = FQ.vocab()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    _, lf = FQ.freqs()
    draw = pp_draw(frame, e1c)
    z1 = np.load(FQ.READ1 / f"e1_{body}" / "checkpoint-3300" / "tokens_router.npz")
    zc = np.load(CAP / f"{body}_s{save}.npz")
    model, loaded = load_model(body, save)
    cap = Capture(model)
    if learned != (cap.router is not None):
        raise SystemExit(f"{body}: the router module is {'missing' if learned else 'present'}")
    rw = None
    if learned:
        W1, W2 = router_weights(cap.router)
        rw = RouterW(W1, W2, cap.temp)
        assert np.array_equal(W1, zc["W1"]) and np.array_equal(W2, zc["W2"]), "not the captured router"
    _, cfg = G.build_model(FQ.ARM_ROWS, None, device="cpu")
    if int(cfg.dataloader_num_workers) != 4:
        raise SystemExit("Read-1's rows were served by 4 workers")
    ds, loader = TF.eval_loader(cfg, num_workers=4)
    TF.check_layout(model, ds)
    n_rows, L1 = z1["label"].shape
    if max_b:
        n_rows = min(n_rows, max_b * loader.batch_size)
    d = int(model.config.hidden_size)
    sum_x = {m: torch.zeros(K[m], d, dtype=torch.float64) for m in COUPLED}
    n_c = {m: torch.zeros(K[m], dtype=torch.float64) for m in COUPLED}
    X5 = {m: np.full(draw[m][0].shape + (d,), np.nan, np.float32) for m in COUPLED}
    sel = {}
    for m in COUPLED:
        fr, fp = draw[m][0].ravel(), draw[m][1].ravel()
        o = np.argsort(fr, kind="stable")
        sel[m] = (fr[o], fp[o], o)                      # o: the flat (code, slot) index of each sorted cell
    lab_all = np.full((n_rows, L1), -1, np.int32)
    imod_all = np.zeros((n_rows, L1), np.int8)
    row0, tl, n_sel = 0, time.time(), 0
    for bi, batch in enumerate(loader):
        if max_b and bi >= max_b:
            break
        assert bool(batch["attention_mask"].all()), "E1's rows are full length"
        ids, pos_ids = batch["input_ids"], batch["position_ids"]
        x = cap.capture(model, input_ids=ids, attention_mask=batch["attention_mask"], position_ids=pos_ids)[:, :L1]
        x = x.float()
        B = x.shape[0]
        rows = slice(row0, row0 + B)
        lab, lmod = batch["labels"][:, 1:], batch["modality_ids"][:, 1:]
        lab_all[rows] = torch.where(lab.ne(-100) & lmod.gt(0), lab, torch.full_like(lab, -1)).numpy()
        mids = batch["modality_ids"][:, :-1].numpy()
        imod_all[rows] = mids
        for m in COUPLED:
            bb, pp_ = [], []
            for b in range(B):
                p = np.flatnonzero(mids[b] == m)[:FQ.J]
                bb.append(np.full(p.size, b))
                pp_.append(p)
            bb, pp_ = np.concatenate(bb), np.concatenate(pp_)
            if bb.size:
                bt, ptt = torch.as_tensor(bb), torch.as_tensor(pp_)
                codes = (ids[:, :L1][bt, ptt] - off[m]).long()
                sum_x[m].index_add_(0, codes, x[bt, ptt].double())
                n_c[m].index_add_(0, codes, torch.ones(len(codes), dtype=torch.float64))
            fr, fp, o = sel[m]
            i0, i1 = np.searchsorted(fr, row0), np.searchsorted(fr, row0 + B)
            if i1 > i0:
                rt, pt = torch.as_tensor(fr[i0:i1] - row0), torch.as_tensor(fp[i0:i1])
                got = (ids[:, :L1][rt, pt] - off[m]).numpy()
                want = e1c[m][0][o[i0:i1] // PP_K]
                assert np.array_equal(got, want), f"{MODS[m]}: a drawn cell holds another code"
                X5[m].reshape(-1, d)[o[i0:i1]] = x[rt, pt].numpy()
                n_sel += i1 - i0
        row0 += B
        if bi % 100 == 0:
            say(f"batch {bi} rows {row0} {time.time() - tl:.0f}s")
    say(f"pass done: {row0} rows, {n_sel} drawn cells, in {time.time() - tl:.0f}s")
    R = slice(0, row0)

    # ---- GP1 (= GF2): the rows
    gp1 = {"labels_equal": bool(np.array_equal(lab_all[R], z1["label"][R])),
           "input_mod_equal": bool(np.array_equal(imod_all[R], z1["input_mod"][R])),
           "control_rolled_labels_differ": bool(not np.array_equal(np.roll(z1["label"][R], 1, 0), lab_all[R]))}
    gp1["pass"], gp1["control_fires"] = gp1["labels_equal"] and gp1["input_mod_equal"], \
        gp1["control_rolled_labels_differ"]
    # ---- GP3 (A): the learned router's D at the drawn cells equals the stored capture's there; control: shifted
    gp3 = None
    if learned:
        dd, dc = [], []
        for m in COUPLED:
            Rm, Pm = draw[m]
            ok = (Rm < row0).ravel()
            xf = torch.as_tensor(X5[m].reshape(-1, d)[ok])
            D = FQ.router_D(rw, xf)
            rr, pp2 = Rm.ravel()[ok], Pm.ravel()[ok]
            dd.append(np.abs(D - zc["D"][rr, pp2].astype(np.float64)))
            dc.append(np.abs(D - zc["D"][rr, np.minimum(pp2 + 1, L1 - 1)].astype(np.float64)))
        dd, dc = np.concatenate(dd), np.concatenate(dc)
        gp3 = {"n": int(dd.size), "max_abs": float(dd.max()), "control_shift_median": float(np.median(dc)),
               "pass": bool(dd.max() <= PP_TOL_D), "control_fires": bool(np.median(dc) > PP_CTRL_D)}
        say("GP3", gp3)
    if max_b:
        doc = {"smoke": True, "rows": int(row0), "drawn_cells": int(n_sel), "GP0": g0, "GP1": gp1, "GP3": gp3,
               "seconds": round(time.time() - t0, 1)}
        ok = all(g["pass"] and g["control_fires"] for g in (g0, gp1, gp3) if g)
        doc["all_pass"] = bool(ok)
        (od / f"{body}_s{save}.json").write_text(json.dumps(doc, indent=1) + "\n")
        say("smoke", "PASS" if ok else "FAIL", {k: (v.get("pass"), v.get("control_fires")) for k, v in
                                                (("GP0", g0), ("GP1", gp1), ("GP3", gp3 or {}))})
        return 0 if ok else 1
    assert row0 == z1["label"].shape[0] and n_sel == sum(draw[m][0].size for m in COUPLED)

    # ---- GP2: the all-cell code means equal the stored capture's; control: another save's
    other = 3300 if save == 330 else 330
    zo = np.load(CAP / f"{body}_s{other}.npz")
    rel, ctrl, cnt_ok = [], [], True
    for m in COUPLED:
        codes = e1c[m][0]
        nn = n_c[m][torch.as_tensor(codes)]
        cnt_ok &= bool(np.array_equal(nn.numpy().astype(np.int64), zc[f"{m}_n"]))
        xb = (sum_x[m][torch.as_tensor(codes)] / nn[:, None]).numpy()
        ref = zc[f"{m}_xbar"].astype(np.float64)
        nr = np.linalg.norm(ref, axis=1)
        rel.append(float((np.linalg.norm(xb - ref, axis=1) / nr).max()))
        ctrl.append(float(np.median(np.linalg.norm(zo[f"{m}_xbar"] - ref, axis=1) / nr)))
    gp2 = {"max_rel": max(rel), "counts_equal": cnt_ok, "control_save": other, "control_median_rel_min": min(ctrl),
           "pass": bool(max(rel) <= PP_TOL_X and cnt_ok), "control_fires": bool(min(ctrl) > PP_CTRL_X)}
    say("GP2", gp2)

    # ---- the frames
    stored = json.loads((NUL / f"{body}_s{save}.json").read_text())["per_modality"]
    res, arr = {}, {}
    for m in COUPLED:
        n = MODS[m]
        t1 = time.time()
        assert np.isfinite(X5[m]).all(), n
        y = lf[m][e1c[m][0]]
        fr = pp_frames(X5[m], y, rw)
        r = {"n_codes": int(len(y)), "pp5": band(fr["pp5"]), "m5": band(fr["m5"]), "null": band(fr["null"]),
             "all": stored[n]["w5"]}
        if learned:
            r.update(k_L_pp5=fr["k_L_pp5"], k_L_m5=fr["k_L_m5"], k_L_all=stored[n]["k_L"])
        r["seconds"] = round(time.time() - t1, 1)
        res[n] = r
        for k in ("pp5", "m5", "null"):
            arr[f"{m}_{k}"] = fr[k]
        say("frames", body, save, n, {k: round(r[k]["p97.5"], 3) for k in ("all", "m5", "pp5", "null")},
            f"{r['seconds']}s")
    gp4 = {"null_reach_max": max(v["null"]["p97.5"] for v in res.values())}
    gp4["pass"] = bool(gp4["null_reach_max"] <= PP_FLOOR)
    gates = {"GP0": g0, "GP1": gp1, "GP2": gp2, "GP3": gp3, "GP4": gp4}
    all_pass = all(g["pass"] for g in gates.values() if g) and all(
        g["control_fires"] for k, g in gates.items() if g and k != "GP4")
    doc = {"rule": "mor-formation.md §M2 (2026-12-22 04:55 CET)", "body": body, "save": int(save),
           "loaded": loaded, "threads": int(torch.get_num_threads()), "rows": int(row0),
           "gates": {**gates, "all_pass": bool(all_pass)}, "per_modality": res,
           "seconds": round(time.time() - t0, 1)}
    (PP / f"{body}_s{save}.json").write_text(json.dumps(doc, indent=1) + "\n")
    np.savez(PP / f"{body}_s{save}.npz", **arr)
    say("ppframe", body, save, "gates PASS" if all_pass else "gates FAIL", f"{doc['seconds']}s")
    return 0 if all_pass else 1


def cmd_ppread(a):
    """§M2.4: the per-position frame's verdicts beside M1's, and the frames per unit (tables_ppframe.md)."""
    pl = json.loads((PP / "planted.json").read_text())
    U = {}
    for b, s in PP_UNITS:
        f = PP / f"{b}_s{s}.json"
        if not f.exists():
            raise SystemExit(f"{b}@{s} is not in")
        U[(b, s)] = json.loads(f.read_text())
    bad = [f"{b}@{s}" for (b, s), u in U.items() if not u["gates"]["all_pass"]]
    if not pl["pass"] or bad:
        raise SystemExit(f"a gate fails: planted {pl['pass']}, units {bad}")
    m1 = json.loads((OUT / "read.json").read_text())["per_modality"]
    kF = kappa_F()
    names = {(True, False): "layer 0 first", (False, True): "router first", (True, True): "both",
             (False, False): "neither"}
    cells = {}
    for m in COUPLED:
        n = MODS[m]
        for b in A_:
            v1 = m1[n][b]["verdict"]
            sf = v1["s_f"]
            kLpp = U[(b, sf)]["per_modality"][n]["k_L_pp5"]
            e = {"s_f": sf, "M1": v1["verdict"], "kF_sf": kF[(b, m, sf)], "kL_all_sf": v1.get("kL_sf"),
                 "rho_all_sf": v1.get("rho_sf"), "kL_pp5_sf": kLpp, "share": kLpp / kF[(b, m, sf)]}
            rho = {s: reach(U[(b, s)]["per_modality"][n]["pp5"]) for s in sorted({330, sf})}
            e["rho_pp5"] = {str(s): v for s, v in rho.items()}
            e["rho_R_pp5_330"] = reach(U[(TWIN[b], 330)]["per_modality"][n]["pp5"])
            if e["share"] < FRAME:
                e.update(verdict_pp="not readable (pp5 does not hold the coupling)", agrees=None,
                         reading="no reading")
            else:
                target = max(kLpp, STATUS)
                Ls = [s for s in sorted(rho) if rho[s] >= target]
                L, B = bool(Ls), bool(kLpp > rho[sf])
                e.update(target=target, L=L, B=B, s_L=Ls[0] if Ls else None, verdict_pp=names[(L, B)])
                if L:
                    e["twin_pp"] = "generic" if e["rho_R_pp5_330"] >= target else "specific (at 330)"
                e["agrees"] = e["verdict_pp"] == v1["verdict"]
                e["reading"] = "does not rest on W5's frame" if e["agrees"] else "is W5's frame's"
            cells[f"{n}|{b}"] = e
            say(n, b, e["verdict_pp"], e["reading"])
    units = {}
    for (b, s), u in U.items():
        for n, r in u["per_modality"].items():
            m = next(k for k, v in MODS.items() if v == n)
            units[f"{b}@{s}|{n}"] = {
                **{f"rho_{k}": r[k]["p97.5"] for k in ("all", "m5", "pp5", "null")},
                **{f"absmed_{k}": r[k]["abs_median"] for k in ("all", "m5", "pp5", "null")},
                **({"k_L_all": r["k_L_all"], "k_L_m5": r["k_L_m5"], "k_L_pp5": r["k_L_pp5"],
                    "kappa_F": kF[(b, m, s)]} if b in A_ else {})}
    doc = {"rule": "mor-formation.md §M2.4 (2026-12-22 04:55 CET)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"),
           "planted": {k: pl[k] for k in ("pass", "GP5_max_abs", "averaging_effect_case0", "s", "between_rms")}
           | {c: {k: pl[c][k]["p97.5"] for k in ("all", "m5", "pp5", "null")} for c in ("F", "0")},
           "cells": cells, "units": units,
           "gates": {f"{b}@{s}": {k: ({kk: g[kk] for kk in g if kk in ("pass", "control_fires", "max_rel",
                                                                        "max_abs", "control_median_rel_min",
                                                                        "control_shift_median",
                                                                        "null_reach_max")} if g else None)
                                   for k, g in u["gates"].items() if k != "all_pass"}
                     for (b, s), u in U.items()}}
    (PP / "read.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    pp_tables(doc)
    say("ppread done")
    return 0


def pp_tables(doc):
    C = doc["cells"]
    L = ["### T34. The per-position frame (mor-formation.md §M2.4): M1's verdicts redone with each router's D averaged "
         "over 5 cells per code (pp5, F-A9's frame subsampled) instead of D at the code-mean input (W5's frame). "
         "L_pp at 330 or s_f; B_pp at s_f; the twin at 330.", "",
         "| modality | seed | s_f | κ_F(s_f) | κ_L in pp5 (share) | ρ_pp5 at 330 / s_f | ρ_R,pp5 at 330 | L_pp | B_pp | "
         "verdict, pp5 | M1's verdict | reading |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in COUPLED:
        n = MODS[m]
        for b in A_:
            e = C[f"{n}|{b}"]
            rp = e["rho_pp5"]
            L.append(f"| {n} | {b} | {e['s_f']} | {f2(e['kF_sf'])} | {f2(e['kL_pp5_sf'])} ({e['share']:.2f}) | "
                     f"{f2(rp['330'])} / {f2(rp[str(e['s_f'])])} | {f2(e['rho_R_pp5_330'])} | "
                     + ("–" if "L" not in e else (f"{e['s_L']}" if e["L"] else "not at 330 or s_f")) + " | "
                     + ("–" if "B" not in e else ("yes" if e["B"] else "no")) + f" | **{e['verdict_pp']}**"
                     + (f", twin {e['twin_pp']}" if e.get("twin_pp") else "") + f" | {e['M1']} | {e['reading']} |")
    U = doc["units"]
    L += ["", "### T35. The frames per unit (descriptive): the 97.5th percentile of W5's 200 routers' κ in W5's own frame "
          "(all: D at the all-cell code mean), m5 (D at the 5-cell mean), pp5 (the mean of D over the 5 cells) and the "
          "null (pp5 against log f permuted); median |κ| in each; the learned router's κ in each frame beside F-A9's "
          "κ_F.", "",
          "| unit | modality | ρ all | ρ m5 | ρ pp5 | ρ null | median abs κ: all / m5 / pp5 / null | κ_L: all / m5 / pp5 | "
          "κ_F |", "|---|---|---|---|---|---|---|---|---|"]
    for b, s in PP_UNITS:
        for m in COUPLED:
            n = MODS[m]
            u = U[f"{b}@{s}|{n}"]
            L.append(f"| {b}@{s} | {n} | {f2(u['rho_all'])} | {f2(u['rho_m5'])} | {f2(u['rho_pp5'])} | "
                     f"{f2(u['rho_null'])} | {u['absmed_all']:.2f} / {u['absmed_m5']:.2f} / {u['absmed_pp5']:.2f} / "
                     f"{u['absmed_null']:.2f} | "
                     + (f"{f2(u['k_L_all'])} / {f2(u['k_L_m5'])} / {f2(u['k_L_pp5'])} | {f2(u['kappa_F'])}"
                        if "k_L_all" in u else "– | –") + " |")
    p = doc["planted"]
    L += ["", f"Planted (§M2.3, S1GRD, s = {p['s']:.2f}): case F ρ all / m5 / pp5 / null "
          + " / ".join(f"{p['F'][k]:+.2f}" for k in ("all", "m5", "pp5", "null")) + "; case 0 "
          + " / ".join(f"{p['0'][k]:+.2f}" for k in ("all", "m5", "pp5", "null"))
          + f"; the averaging effect in case 0 (ρ all − ρ pp5) {p['averaging_effect_case0']:+.2f}; GP5 (the routers are "
          f"W5's) to {p['GP5_max_abs']:.1e}; {'pass' if p['pass'] else 'FAIL'}."]
    (PP / "tables_ppframe.md").write_text("\n".join(L) + "\n")


# ================================================================================================= main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    c = sp.add_parser("capture")
    c.add_argument("--body", choices=BODIES, required=True)
    c.add_argument("--save", type=int, choices=SAVES, required=True)
    c.add_argument("--max-batches", type=int, default=0, help="a smoke run: writes under formation/smoke, never read")
    c = sp.add_parser("null")
    c.add_argument("--body", choices=BODIES, required=True)
    c.add_argument("--save", type=int, choices=SAVES, required=True)
    sp.add_parser("read")
    sp.add_parser("tables")
    c = sp.add_parser("ppframe")
    c.add_argument("--planted", action="store_true", help="§M2.3's planted check (no model)")
    c.add_argument("--body", choices=BODIES)
    c.add_argument("--save", type=int, choices=SAVES)
    c.add_argument("--max-batches", type=int, default=0, help="a smoke run: gates GP0, GP1, GP3 only, never read")
    sp.add_parser("ppread")
    a = ap.parse_args()
    if a.cmd == "ppframe" and not a.planted and (a.body is None or a.save is None):
        ap.error("ppframe needs --body and --save, or --planted")
    return {"selftest": cmd_selftest, "capture": cmd_capture, "null": cmd_null, "read": cmd_read,
            "tables": cmd_tables, "ppframe": cmd_ppframe, "ppread": cmd_ppread}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
