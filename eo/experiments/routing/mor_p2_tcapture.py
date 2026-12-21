#!/usr/bin/env python
"""Paper C, MoR, meeting point 2, step 4: forced-depth CE on the mixture's temporal_S2L2A eval set (544 val ssl4eos12
locations x 4 dates). Rule: mor-clouds notes §6 (2026-12-18 12:42 CET), written before this script ran.

    capture  (.venv, run from the frozen tree tree_mxg; one visible GPU, or --cpu):  --model R42|R43|A42|A43
             [--smoke N] [--prec fp32|fp16]. Every position forced to depth 1, 2, 3 (gate seeds 0 and 1 for the random
             routers), plus the router's own pass for the learned ones; per-position CE (position p predicts p + 1) and
             the MoR layer's depth per position. Gates G1 (sequence order equals M-A1's capture), G2 (forcing taken),
             G3 (A's own depths equal M-A1's fp32 capture at 3300; control 1980), G4 (finite, gate seeds).
    read     (a2seg, CPU): §6.3's measures (i)-(iv) and controls C1-C3 -> <OUT>/read<tag>.json. --tag _smoke1_cpu reads
             the CPU smoke units (plumbing test only; their numbers are not read).
    descriptive (a2seg, CPU): notes §7.2's post-hoc numbers (per-date cloud and clear cell CE, per cloud-fraction bin
             CE and A's depth, the fixed-effects fits, clear-after-cloudy) -> <OUT>/descriptive.json; figure
             clouds_in_context.png from the same arrays.
    selftest (a2seg, CPU): the read on synthetic full-size units with a planted answer (cloudy dates +0.3 nats at
             depth 2 and g12 +0.1 on R; A's depth +0.5 at high difficulty) and on a null; checks the verdicts.

Outputs: /data/enric/reports/paper_c/mor_point2/tcapture/<model>[_smokeN]/{ce.npz, capture.json}.

S4 of the features analysis (mor-features notes §R2, amendment F-A3, 2026-12-20 16:14 CET): capture --set temporal runs
the same passes on the full temporal set (14 blocks: DEM, LULC, and S2L2A, S1GRD, NDVI at each of 4 dates) into
/data/enric/reports/paper_c/mor_point2/features/s4/temporal/<model>[_smokeN][_cpu]/, with gate G5 added for the learned
routers: the own-routing CE per target modality, reduced as the training eval reduces it, within 0.05 nats of the run's
logged eval at 3300 (control: the logged eval at 1980 is farther on every modality). The default --set
temporal_S2L2A is step 4, unchanged.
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
OUT = Path(os.environ.get("TCAP_OUT", "/data/enric/reports/paper_c/mor_point2/tcapture"))
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
MODELS = {"R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx", "rand"),
          "R43": (PH3 / "mxr_m2_s43_20261208_2049", "eo_mor_mx/r_mx_s43", "rand"),
          "A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx", "learned"),
          "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43", "learned")}
CKPT, SET, NC = 3300, "temporal_S2L2A", 196
S4OUT = Path(os.environ.get("TCAP_S4_OUT", "/data/enric/reports/paper_c/mor_point2/features/s4"))
SETS = ("temporal_S2L2A", "temporal")
G5_MODS = {1: "S2L2A", 2: "S1GRD", 4: "DEM", 5: "NDVI", 6: "LULC"}      # eo_vocab's ids; Date (9) is reported only
G5_TOL = 0.05


def out_dir(model, sset, smoke=0, cpu=False):
    tag = model + (f"_smoke{smoke}" if smoke else "") + ("_cpu" if cpu else "")
    return OUT / tag if sset == SET else S4OUT / sset / tag


def logged_eval(run_dir, sset, step):
    """The run's logged per-modality eval CE on `sset` at `step` (trainer_state.json of checkpoint-3300)."""
    s = json.loads((run_dir / f"checkpoint-{CKPT}" / "trainer_state.json").read_text())
    pre = f"eval_{sset}_loss_"
    return {k[len(pre):]: float(v) for e in s["log_history"] if e.get("step") == step
            for k, v in e.items() if k.startswith(pre)}


def m1_rows(run, ckpt, sset=SET):
    """M-A1's capture of the set, cut into its micro-batches: list of dicts with depth, input_ids (B, L-1)."""
    z = np.load(CAPS / run / f"checkpoint-{ckpt}" / "fp32" / f"tasks_{sset}.npz")
    out, off = [], 0
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        out.append({k: z[k][off:off + n].reshape(B, L) for k in ("depth", "input_ids")})
        off += n
    return out


def padcat(lst, fill):
    """Micro-batches of different lengths -> one (rows, Lmax) array, padded on the right with `fill`."""
    W = max(x.shape[1] for x in lst)
    return np.concatenate([np.pad(x.astype(np.float64) if fill != fill else x, ((0, 0), (0, W - x.shape[1])),
                                  constant_values=fill) for x in lst])


def cmd_capture(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from verify_mor_mx_eval import compose_cfg

    run_dir, conf, kind = MODELS[a.model]
    sset = a.set
    d_out = out_dir(a.model, sset, a.smoke, a.cpu)
    if (d_out / "capture.json").exists():
        return print("skip, done:", d_out)
    d_out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu else "cuda"
    if not a.cpu:
        assert torch.cuda.device_count() == 1, "pin exactly one GPU"
        card = torch.cuda.get_device_name(0)
        assert a.card in card, f"expected {a.card}, got {card}"
    else:
        card = "cpu"
    amp = (a.prec == "fp16") and not a.cpu
    t0 = time.time()
    torch.manual_seed(42)
    model, _, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{CKPT}"), device=dev)
    layer = TF.find_mor_layers(model)[0]
    assert (kind == "learned") == hasattr(layer, "mor_router")
    ds = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))[sset]
    n_mb = len(ds) if not a.smoke else a.smoke
    batches = [{k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
               for i in range(n_mb)]
    ref = m1_rows("A42", CKPT, sset)
    # G1: the order equals M-A1's capture
    g1 = all(np.array_equal(b["input_ids"][:, :-1].numpy(), r["input_ids"]) for b, r in zip(batches, ref))
    g1c = not np.array_equal(batches[0]["input_ids"][1:, :-1].numpy(), ref[0]["input_ids"][:-1])
    print(f"{a.model}: {n_mb} micro-batches, build {time.time() - t0:.0f}s, G1 {g1} control {g1c}", flush=True)

    st = {}
    hd = layer.register_forward_hook(lambda _m, _a, out: st.__setitem__("depth", out.token_expert_indices.detach() + 1))

    def force(depth, seed):
        if kind == "rand":
            TF.install_random_depth(model, depth).reseed(seed)
        else:
            TF.install_learned_depth(model, depth)

    passes = [(1, 0), (2, 0), (3, 0)] + ([(1, 1), (2, 1), (3, 1)] if kind == "rand" else [(None, 0)])
    ces, deps, checks, info = {}, {}, {"G1": bool(g1), "G1_control_differs": bool(g1c), "G2": True}, []
    g5_mb = {n: [] for n in list(G5_MODS.values()) + ["Date"]}      # the own pass: per micro-batch mean CE per target mod
    g5_ids = {**{n: i for i, n in G5_MODS.items()}, "Date": 9}
    if not a.cpu:
        torch.cuda.reset_peak_memory_stats()
    try:
        with torch.no_grad():
            for depth, seed in passes:
                force(depth, seed)
                tp = time.time()
                ce_l, dep_l = [], []
                for b in batches:
                    inputs = {k: b[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids")}
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        hid = model.model(**inputs).last_hidden_state
                        ce = []
                        for r in range(hid.shape[0]):
                            lg = model.lm_head(hid[r, :-1]).float()
                            lab = b["labels"][r, 1:].to(lg.device)
                            ce.append(F.cross_entropy(lg, lab.clamp_min(0), reduction="none").cpu().numpy())
                            del lg
                    dep = st["depth"].cpu().numpy()[:, :-1]
                    valid = b["attention_mask"][:, :-1].numpy().astype(bool)
                    if depth is not None and not (dep[valid] == depth).all():
                        checks["G2"] = False
                    if depth is None:              # G5: trainer_pt._per_modality_ce's reduction (target frame)
                        cem = np.stack(ce).astype(np.float64)
                        lab1, mid1 = b["labels"][:, 1:].numpy(), b["modality_ids"][:, 1:].numpy()
                        for n, i in g5_ids.items():
                            mk = (lab1 != -100) & (mid1 == i)
                            if mk.any():
                                g5_mb[n].append(float(cem[mk].mean()))
                    ce_l.append(np.stack(ce).astype(np.float32))
                    dep_l.append(dep.astype(np.int8))
                    del hid
                key = f"d{depth}_s{seed}"
                ces[key], deps[key] = padcat(ce_l, np.nan).astype(np.float32), padcat(dep_l, 0).astype(np.int8)
                info.append({"pass": key, "seconds": round(time.time() - tp, 1)})
                print(f"  pass {key}: {time.time() - tp:.0f}s mean CE {np.nanmean(ces[key]):.4f}", flush=True)
    finally:
        hd.remove()

    if kind == "learned":
        own = deps["dNone_s0"]
        checks["G2_control_own_uses_several_depths"] = bool(len(np.unique(own)) > 1)
        m1 = padcat([r["depth"] for r in m1_rows(a.model, CKPT, sset)[:n_mb]], 0)
        m1c = padcat([r["depth"] for r in m1_rows(a.model, 1980, sset)[:n_mb]], 0)
        checks["G3_equal_3300"] = bool(np.array_equal(own, m1))
        checks["G3_n_diff_3300"] = int((own != m1).sum())
        checks["G3_control_1980_differs"] = bool(not np.array_equal(own, m1c))
        if sset != SET:                    # G5 (F-A3): own CE against the run's logged eval at 3300; control 1980
            lg, lgc = logged_eval(run_dir, sset, CKPT), logged_eval(run_dir, sset, 1980)
            own_ce = {n: float(np.mean(v)) for n, v in g5_mb.items() if v}
            checks["G5_own_ce"] = own_ce
            checks["G5_logged_3300"] = {n: lg.get(n) for n in own_ce}
            checks["G5_diff"] = {n: (own_ce[n] - lg[n]) if n in lg else None for n in own_ce}
            checks["G5_pass"] = bool(all(n in lg and abs(own_ce[n] - lg[n]) <= G5_TOL for n in G5_MODS.values()))
            checks["G5_control_1980_farther"] = bool(all(abs(lgc[n] - lg[n]) > G5_TOL for n in G5_MODS.values()))
    checks["G4_finite"] = bool(all(np.isfinite(v[padcat([b["attention_mask"][:, :-1].numpy() for b in batches], 0) > 0]).all()
                                   for v in ces.values()))
    if kind == "rand":
        checks["G4_gate_seeds_differ"] = bool(any(not np.array_equal(ces[f"d{d}_s0"], ces[f"d{d}_s1"], equal_nan=True)
                                                  for d in (1, 2, 3)))
        checks["G4_gate_seed_mean_gap"] = float(max(abs(np.nanmean(ces[f"d{d}_s0"]) - np.nanmean(ces[f"d{d}_s1"]))
                                                    for d in (1, 2, 3)))
    ok = checks["G1"] and checks["G1_control_differs"] and checks["G2"] and checks["G4_finite"]
    if kind == "learned":
        ok = ok and checks["G2_control_own_uses_several_depths"] and checks["G3_control_1980_differs"] and \
            (checks["G3_equal_3300"] or a.cpu)
        if sset != SET:                    # G5 gates the full-size GPU unit only (a smoke's few rows are not the set)
            ok = ok and checks["G5_control_1980_farther"] and (checks["G5_pass"] or bool(a.smoke) or a.cpu)
    else:
        ok = ok and checks["G4_gate_seeds_differ"] and checks["G4_gate_seed_mean_gap"] < 0.01
    checks["pass"] = bool(ok)
    np.savez_compressed(d_out / "ce.npz", **ces, **{f"depth_{k}": v for k, v in deps.items()})
    doc = {"model": a.model, "set": sset, "run_dir": str(run_dir), "config": conf, "kind": kind, "checkpoint": CKPT,
           "loaded": str(loaded), "card": card, "precision": "fp32" if not amp else "fp16 autocast",
           "torch": torch.__version__, "tree": TREE, "n_microbatches": n_mb, "passes": info, "checks": checks,
           "peak_mem_gib": (None if a.cpu else round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)),
           "seconds": round(time.time() - t0, 1),
           "rule": ("mor-clouds notes §6, 2026-12-18 12:42 CET" if sset == SET
                    else "mor-features notes §R2 (F-A3), 2026-12-20 16:14 CET")}
    (d_out / "capture.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(checks, indent=1))
    return 0 if ok else 1


# ============================================================================================ read (a2seg, CPU)

def cmd_read(a):
    from itertools import groupby
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mor_p2_clouds as P2
    import mor_p2_step3 as S3
    t0 = time.time()
    tag = a.tag
    units = {m: OUT / (m + tag) for m in MODELS if (OUT / (m + tag) / "capture.json").exists()}
    assert units, f"no units with tag {tag!r}"
    for m, d in units.items():
        assert json.loads((d / "capture.json").read_text())["checks"]["pass"], f"{m}: capture gates failed"
    Z = {m: np.load(d / "ce.npz") for m, d in units.items()}
    Q = next(iter(Z.values()))["d1_s0"].shape[0]
    assert all(z["d1_s0"].shape[0] == Q for z in Z.values())
    # block starts in the capture's frame, from M-A1's capture (G1 holds the order)
    m1 = np.load(CAPS / "A42" / f"checkpoint-{CKPT}" / "fp32" / f"tasks_{SET}.npz")
    starts = [st for _, _, st in S3.cut(m1)][:Q]
    T = len(starts[0])
    assert all(len(s) == T == 4 for s in starts)
    J = np.arange(1, NC)                                    # target cells 1..195
    pidx = np.stack([np.stack([st + J - 1 for st in s]) for s in starts])     # (Q, T, 195) predicting positions

    def tg(arr):                                            # (Q, L-1) -> (Q, T, 195) at the predicting positions
        return np.take_along_axis(arr, pidx.reshape(Q, -1), 1).reshape(Q, T, NC - 1).astype(np.float64)

    CE = {}                                                 # CE[model][d] (Q, T, 195); R: mean of gate seeds 0, 1
    for m, z in Z.items():
        if MODELS[m][2] == "rand":
            CE[m] = {d: 0.5 * (tg(z[f"d{d}_s0"]) + tg(z[f"d{d}_s1"])) for d in (1, 2, 3)}
        else:
            CE[m] = {d: tg(z[f"d{d}_s0"]) for d in (1, 2, 3)}
            CE[m]["own"] = tg(z["dNone_s0"])
    DEP = {m: tg(z["depth_dNone_s0"]) for m, z in Z.items() if MODELS[m][2] == "learned"}
    tp = np.load(S3.OUT / "tpix.npz")
    tcl, _ = P2.cell_labels(tp["counts"][:Q].reshape(Q * T, NC, 7))
    tcl = tcl.reshape(Q, T, NC)
    lab = tcl[..., 1:]                                      # target cells 1..195
    frac, clr = (tcl == 1).mean(-1), (tcl == 0).mean(-1)
    cd, cr = frac >= 0.5, clr >= 0.9
    loc = np.flatnonzero(cd.any(1) & cr.any(1))
    R_ = [m for m in ("R42", "R43") if m in CE]
    A_ = [m for m in ("A42", "A43") if m in CE]
    doc = {"rule": "mor-clouds notes §6, 2026-12-18 12:42 CET", "tag": tag, "units": sorted(units), "Q": int(Q),
           "n_locations_cloudy_and_clear": int(len(loc)), "n_cloudy_dates": int(cd.sum()), "n_clear_dates": int(cr.sum())}
    SEED6 = 20261218

    def loc_contrast(V, cdm, crm, locs):
        """per location: mean of V over the cloudy dates' targets minus the clear dates'; -> (point, draws)."""
        v = np.array([V[q, cdm[q]].mean() - V[q, crm[q]].mean() for q in locs])
        bw = P2.boot_w(len(v), seed=SEED6)
        return float(v.mean()), (bw @ v) / len(v), v

    def summarise(V_of, cdm, crm, locs):
        out = {}
        for m in CE:
            pt, b, _ = loc_contrast(V_of(m), cdm, crm, locs)
            out[m] = {"point": pt, "ci": P2.ci(b)}
        return out

    meas = {"CE2": lambda m: CE[m][2], "g12": lambda m: CE[m][1] - CE[m][2], "g23": lambda m: CE[m][2] - CE[m][3],
            "CE1": lambda m: CE[m][1], "CE3": lambda m: CE[m][3]}
    if any(m in CE and "own" in CE[m] for m in A_):
        meas["CE_own_A"] = lambda m: CE[m].get("own", CE[m][2])
    # ---- (i), (ii)
    I = {k: summarise(f, cd, cr, loc) for k, f in meas.items()}
    doc["i_ii_location_contrasts"] = I

    def rule_above(key):
        return bool(len(R_) == 2 and all(I[key][m]["ci"][0] > 0 for m in R_))

    def rule_below(key):
        return bool(len(R_) == 2 and all(I[key][m]["ci"][1] < 0 for m in R_))
    doc["verdict_i_cloudy_dates_harder"] = rule_above("CE2")
    doc["verdict_ii_more"] = bool(rule_above("g12") or rule_above("g23"))
    doc["verdict_ii_less"] = bool(rule_below("g12") or rule_below("g23"))
    doc["verdict_ii_by_gain"] = {g: {"more": rule_above(g), "less": rule_below(g)} for g in ("g12", "g23")}
    # cell level within dates t >= 1: cloudy against clear targets (pooled, within-block)
    cell = {}
    Wq = P2.boot_w(Q, seed=SEED6)
    plq = np.full((Q * (T - 1), NC), -1, np.int8)
    plq[:, :NC - 1] = lab[:, 1:].reshape(-1, NC - 1)
    uq = np.repeat(np.arange(Q), T - 1)
    for k in ("CE2", "g12", "g23"):
        for m in CE:
            V = np.zeros((Q * (T - 1), NC))
            V[:, :NC - 1] = meas[k](m)[:, 1:].reshape(-1, NC - 1)
            x = P2.stats_depth(V, plq, uq, Q, Wq)
            cell[f"{k}|{m}"] = {"pool": float(x["pool"]), "pool_ci": P2.ci(x["pool_b"]), "within": float(x["within"]),
                                "within_ci": P2.ci(x["within_b"]), "n_cloudy": x["n_cloudy"], "n_clear": x["n_clear"],
                                "mixed_rows": x["mixed_rows"]}
    doc["i_cell_level_t_ge_1"] = cell
    # ---- (iii) does A's own depth follow difficulty / surprise in context? (difficulty: R's CE2, mean over R seeds)
    if R_ and A_:
        Xd = np.mean([CE[m][2] for m in R_], 0)                                      # (Q, T, 195)
        shares = json.loads((S3.OUT / "step3.json").read_text())["T4_R_shares"]
        simr = np.random.default_rng(4).choice([1.0, 2.0, 3.0], size=(Q, T, NC - 1),
                                               p=np.array(shares) / np.sum(shares))
        DD = dict(DEP)
        DD["R42sim"] = simr
        iii = {}
        for name, X, sl in (("difficulty", Xd, slice(None)), ("surprise_vs_previous_date", Xd[:, 1:] - Xd[:, :-1],
                                                                 slice(1, None))):
            Xb = X.reshape(-1, NC - 1)
            ub = np.repeat(np.arange(Q), Xb.shape[0] // Q)
            st = {}
            for m, D in DD.items():
                rho, ok = S3.block_rho(D[:, sl].reshape(-1, NC - 1), Xb)
                st[m] = S3.rho_stat(rho, ok, ub, Q, Wq)
            iii[name] = pv(st, A_, "R42sim", P2)
            # C3: difficulty shuffled within block
            rs = np.random.default_rng(3)
            Xs = np.take_along_axis(Xb, np.argsort(rs.random(Xb.shape), 1), 1)
            cst = {m: S3.rho_stat(*S3.block_rho(D[:, sl].reshape(-1, NC - 1), Xs), ub, Q, Wq) for m, D in DD.items()}
            iii[name]["C3_shuffled"] = {m: P2.ci(v[1]) for m, v in cst.items()}
            iii[name]["C3_each_includes_0"] = bool(not any(P2.excl0(P2.ci(v[1])) for v in cst.values()))
            iii[name]["C3_pass"] = bool(not pv(cst, A_, "R42sim", P2)["pass"])     # amendment B1: the pair rule
        # date level: across a location's 4 dates, Spearman(date mean depth, date mean difficulty), mean over locations
        from scipy.stats import spearmanr
        dl = {}
        for m, D in DD.items():
            r = np.array([spearmanr(D[q].mean(-1), Xd[q].mean(-1))[0] for q in range(Q)])
            r = r[np.isfinite(r)]
            bw = P2.boot_w(len(r), seed=SEED6)
            dl[m] = {"point": float(r.mean()), "ci": P2.ci((bw @ r) / len(r)), "n": int(len(r))}
        iii["date_level"] = dl
        doc["iii"] = iii
    # ---- (iv) value: two groups, cloudy dates and clear dates (all locations), per target, row bootstrap
    gm = np.stack([np.repeat(cd[..., None], NC - 1, -1), np.repeat(cr[..., None], NC - 1, -1)])  # (2, Q, T, 195)
    n_all = Q * T * (NC - 1)
    iv = {}
    rs = np.random.default_rng(SEED6)
    for m in CE:
        Cm = np.array([[CE[m][d][g].mean() for d in (1, 2, 3)] for g in gm])
        w = gm.reshape(2, -1).sum(1).astype(float)
        share = float(w.sum() / n_all)
        w /= w.sum()
        if m in DEP:
            mix = np.array([[(DEP[m][g] == d).mean() for d in (1, 2, 3)] for g in gm])
        else:
            shares = json.loads((S3.OUT / "step3.json").read_text())["T4_R_shares"]
            mix = np.repeat(np.array(shares)[None] / np.sum(shares), 2, 0)
        sn = P2.split_numbers(w, mix, Cm)
        per_row = np.stack([np.stack([np.where(g, CE[m][d], 0).sum((1, 2)) for d in (1, 2, 3)], 1) for g in gm], 1)
        cnt = np.stack([g.sum((1, 2)) for g in gm], 1).astype(float)
        draws = {"regret": [], "value": [], "headroom": []}
        for _ in range(2000):
            wr = rs.multinomial(Q, [1.0 / Q] * Q).astype(float)
            sc, nn = (wr[:, None, None] * per_row).sum(0), (wr[:, None] * cnt).sum(0)
            if (nn == 0).any():
                continue
            x = P2.split_numbers(nn / nn.sum(), mix, sc / nn[:, None])
            for k in draws:
                draws[k].append(x[k] * share)
        ent = {k: float(sn[k] * share) for k in ("regret", "value", "headroom")}
        ent.update({f"{k}_ci": P2.ci(np.array(v)) for k, v in draws.items()})
        ent.update({"per": "S2L2A target of the set", "share_two_groups": share, "w_cloudy": float(w[0]),
                    "mix_cloudy": mix[0].tolist(), "mix_clear": mix[1].tolist(), "C_cloudy": Cm[0].tolist(),
                    "C_clear": Cm[1].tolist(), "bar": P2.BAR_HEAD,
                    "worth_pursuing": bool(sn["headroom"] * share >= P2.BAR_HEAD)})
        iv[m] = ent
    doc["iv_value"] = iv
    # ---- controls C1 (derangement among the locations, seed 2) and C2 (planted +0.05 on CE1 of cloudy dates)
    if len(loc) >= 2:
        rs2 = np.random.default_rng(2)
        while True:
            perm = rs2.permutation(len(loc))
            if not (perm == np.arange(len(loc))).any():
                break
        cdp, crp = cd.copy(), cr.copy()
        cdp[loc], crp[loc] = cd[loc[perm]], cr[loc[perm]]
        C1 = {k: summarise(meas[k], cdp, crp, loc) for k in ("CE2", "g12", "g23")}
        doc["C1_deranged"] = C1
        doc["C1_pass"] = bool(all(not P2.excl0(C1[k][m]["ci"]) for k in C1 for m in R_))
        planted = {}
        for m in R_:
            V = (CE[m][1] + 0.05 * cd[..., None]) - CE[m][2]
            planted[m] = P2.ci(loc_contrast(V, cd, cr, loc)[1])
        doc["C2_planted_g12"] = planted
        doc["C2_fires"] = bool(len(R_) == 2 and all(v[0] > 0 for v in planted.values()))
    doc["seconds"] = round(time.time() - t0, 1)
    dst = OUT / f"read{tag}.json"
    dst.write_text(json.dumps(S3.clean(doc), indent=1) + "\n")
    short = {k: doc.get(k) for k in ("n_locations_cloudy_and_clear", "verdict_i_cloudy_dates_harder", "verdict_ii_more",
                                     "verdict_ii_less", "C1_pass", "C2_fires")}
    print(json.dumps(S3.clean(short), indent=1), "->", dst)
    return 0


def cmd_descriptive(a):
    """Notes §7.2 (post hoc to §6's rule). CE: depth 2, each R model the mean of gate seeds 0 and 1, "R" the mean of
    R42 and R43. Target cells 1..195 of each date, labelled by §2.2's cell rule (step 3's tpix). Dates 2-4 for the bins."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mor_p2_clouds as P2
    import mor_p2_step3 as S3
    m1 = np.load(CAPS / "A42" / f"checkpoint-{CKPT}" / "fp32" / f"tasks_{SET}.npz")
    starts = [st for _, _, st in S3.cut(m1)]
    Q, J = len(starts), np.arange(1, NC)
    pidx = np.stack([np.stack([st + J - 1 for st in s]) for s in starts])

    def tg(arr):
        return np.take_along_axis(arr, pidx.reshape(Q, -1), 1).reshape(Q, 4, NC - 1).astype(np.float64)
    tp = np.load(S3.OUT / "tpix.npz")
    tcl, _ = P2.cell_labels(tp["counts"].reshape(Q * 4, NC, 7))
    tcl = tcl.reshape(Q, 4, NC)
    lab, frac = tcl[..., 1:], (tcl == 1).mean(-1)
    Z = {m: np.load(OUT / m / "ce.npz") for m in MODELS}
    C = {m: {d: np.mean([tg(Z[m][f"d{d}_s{s}"]) for s in ((0, 1) if MODELS[m][2] == "rand" else (0,))], 0)
             for d in (1, 2, 3)} for m in MODELS}
    C["R"] = {d: 0.5 * (C["R42"][d] + C["R43"][d]) for d in (1, 2, 3)}
    DEP = {m: tg(Z[m]["depth_dNone_s0"]) for m in ("A42", "A43")}
    r = lambda x: float(np.round(x, 4))
    doc = {"what": "mor-clouds notes §7.2, descriptive, post hoc to §6's rule", "ce_frame": "depth 2; R = mean of R42 and "
           "R43, each the mean of gate seeds 0 and 1", "cells": "targets 1..195 of each date; cloud = label 1, clear = 0"}
    per_date = {}
    for m in ("R", "R42", "R43", "A42", "A43"):
        rows = []
        for t in range(4):
            c, l = lab[:, t] == 1, lab[:, t] == 0
            e = {"date": t + 1, "cloud": r(C[m][2][:, t][c].mean()), "clear": r(C[m][2][:, t][l].mean()),
                 "n_cloud": int(c.sum()), "n_clear": int(l.sum())}
            e["cloud_minus_clear"] = r(e["cloud"] - e["clear"])
            if m in DEP:
                e["depth_cloud"], e["depth_clear"] = r(DEP[m][:, t][c].mean()), r(DEP[m][:, t][l].mean())
            rows.append(e)
        per_date[m] = rows
    doc["per_date"] = per_date
    bins = [(0, 0.001, "0"), (0.001, 0.1, "<10%"), (0.1, 0.5, "10-50%"), (0.5, 0.9, "50-90%"), (0.9, 1.01, ">90%")]
    pb = []
    for lo, hi, nm in bins:
        sel = (frac[:, 1:] >= lo) & (frac[:, 1:] < hi)
        CE, L = C["R"][2][:, 1:][sel], lab[:, 1:][sel]
        pb.append({"bin": nm, "lo": lo, "hi": hi, "n_dates": int(sel.sum()), "date_mean_ce": r(CE.mean()),
                   "cloud_cell_ce": r(CE[L == 1].mean()) if (L == 1).any() else None,
                   "clear_cell_ce": r(CE[L == 0].mean()), "depth_A42": r(DEP["A42"][:, 1:][sel].mean()),
                   "depth_A43": r(DEP["A43"][:, 1:][sel].mean())})
    doc["by_cloud_fraction_dates_2_4"] = pb
    cl, pc, pl = lab[:, 1:] == 0, lab[:, :-1] == 1, lab[:, :-1] == 0
    doc["clear_cell_by_previous_date"] = {m: {"prev_clear": r(C[m][2][:, 1:][cl & pl].mean()),
                                             "prev_cloudy": r(C[m][2][:, 1:][cl & pc].mean()),
                                             "n_prev_clear": int((cl & pl).sum()), "n_prev_cloudy": int((cl & pc).sum())}
                                         for m in ("R", "R42")}

    def fe(Y):
        def beta(idx):
            y, x = Y[idx], frac[idx]
            y, x = y - y.mean(1, keepdims=True), x - x.mean(1, keepdims=True)
            y, x = y - y.mean(0, keepdims=True), x - x.mean(0, keepdims=True)
            return (x * y).sum() / (x * x).sum()
        rs = np.random.default_rng(20261218)
        b = np.array([beta(rs.integers(0, Q, Q)) for _ in range(2000)])
        return {"per_fully_cloudy_date": r(beta(np.arange(Q))), "ci": [r(v) for v in np.percentile(b, [2.5, 97.5])]}
    fx = {}
    for m in ("R42", "R43", "A42", "A43"):
        fx[m] = {"CE2": fe(C[m][2].mean(-1)), "g12": fe((C[m][1] - C[m][2]).mean(-1)),
                 "g23": fe((C[m][2] - C[m][3]).mean(-1))}
        if m in DEP:
            fx[m]["depth_own"] = fe(DEP[m].mean(-1))
    doc["fixed_effects"] = {"model": "date mean ~ location FE + date-position FE + cloud fraction; bootstrap over "
                            "locations (2,000, seed 20261218)", **fx}
    (OUT / "descriptive.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"per_date_R": per_date["R"], "bins": pb}, indent=1))
    return 0


def cmd_selftest(a):
    """Synthetic units in a scratch OUT, the real block layout, labels and A's M-A1 depths; verdicts checked."""
    import subprocess
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mor_p2_clouds as P2
    import mor_p2_step3 as S3
    m1 = np.load(CAPS / "A42" / f"checkpoint-{CKPT}" / "fp32" / f"tasks_{SET}.npz")
    cut = S3.cut(m1)
    Q, L = len(cut), max(len(r[0]) for r in cut)
    tp = np.load(S3.OUT / "tpix.npz")
    tcl, _ = P2.cell_labels(tp["counts"].reshape(Q * 4, NC, 7))
    cdate = ((tcl.reshape(Q, 4, NC) == 1).mean(-1) >= 0.5)
    cdpos = np.zeros((Q, L), bool)                          # predicting positions of cloudy dates' targets
    for q, (_, _, sts) in enumerate(cut):
        for t, p0 in enumerate(sts):
            if cdate[q, t]:
                cdpos[q, p0:p0 + NC - 1] = True
    res = {}
    for name, eff in (("planted", 1.0), ("null", 0.0)):
        root = Path(tempfile.mkdtemp(prefix=f"tcap_{name}_", dir=os.environ.get("TMPDIR", "/tmp")))
        rng = np.random.default_rng(7)
        base = rng.normal(7.0, 1.0, (Q, L)).astype(np.float32)
        for m, (_, _, kind) in MODELS.items():
            d = root / m
            d.mkdir()
            arr = {}
            for sd in ((0, 1) if kind == "rand" else (0,)):
                n = rng.normal(0, 0.3, (Q, L)).astype(np.float32)
                c2 = base + n + eff * 0.3 * cdpos
                arr[f"d1_s{sd}"] = c2 + 0.05 + eff * 0.1 * cdpos
                arr[f"d2_s{sd}"] = c2
                arr[f"d3_s{sd}"] = c2 - 0.01
            if kind == "learned":
                dep = padcat([r["depth"] for r in m1_rows(m, CKPT)], 0).astype(np.float64)
                if eff:
                    hard = base > np.quantile(base, 0.8)
                    dep = np.where(hard & (rng.random(dep.shape) < 0.5), 3, dep)
                arr["dNone_s0"] = arr["d2_s0"]
                arr["depth_dNone_s0"] = dep.astype(np.int8)
            np.savez_compressed(d / "ce.npz", **arr)
            (d / "capture.json").write_text(json.dumps({"checks": {"pass": True}}))
        env = dict(os.environ, TCAP_OUT=str(root))
        subprocess.run([sys.executable, __file__, "read"], env=env, check=True)
        res[name] = json.loads((root / "read.json").read_text())
    p, n = res["planted"], res["null"]
    checks = {
        "planted_i": p["verdict_i_cloudy_dates_harder"], "planted_ii_g12_more": p["verdict_ii_by_gain"]["g12"]["more"],
        "planted_iii_difficulty": p["iii"]["difficulty"]["pass"] and p["iii"]["difficulty"]["A42-R"]["point"] > 0,
        "planted_C1": p["C1_pass"], "planted_C3": p["iii"]["difficulty"]["C3_pass"],
        "null_i_not": not n["verdict_i_cloudy_dates_harder"], "null_ii_not": not (n["verdict_ii_more"] or n["verdict_ii_less"]),
        "null_iii_not": not n["iii"]["difficulty"]["pass"], "null_C2_fires": n["C2_fires"],
        "iv_null_headroom_small": all(abs(v["headroom"]) < 0.002 for k, v in n["iv_value"].items() if k.startswith("R")),
        "iv_planted_headroom_R_positive": all(v["headroom"] > 0 for k, v in p["iv_value"].items() if k.startswith("R")),
    }
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    ok = all(checks.values())
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def pv(stats, A_, Rk, P2):
    """step 3's pair rule with a named R: pass iff A_k - R excludes 0 on both seeds with the same sign."""
    out = {}
    for m in A_:
        d = stats[m][1] - stats[Rk][1]
        out[f"{m}-R"] = dict(point=float(stats[m][0] - stats[Rk][0]), ci=P2.ci(d))
    sg = [np.sign(out[f"{m}-R"]["point"]) for m in A_]
    out["pass"] = bool(len(A_) == 2 and all(P2.excl0(out[f"{m}-R"]["ci"]) for m in A_) and sg[0] == sg[1] != 0)
    out["each"] = {k: dict(point=float(v[0]), ci=P2.ci(v[1])) for k, v in stats.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("capture")
    c.add_argument("--model", choices=sorted(MODELS), required=True)
    c.add_argument("--smoke", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    c.add_argument("--prec", choices=("fp32", "fp16"), default="fp32")
    c.add_argument("--card", default="GTX TITAN X")
    c.add_argument("--set", choices=SETS, default=SET)
    r = sp.add_parser("read")
    r.add_argument("--tag", default="")
    sp.add_parser("selftest")
    sp.add_parser("descriptive")
    a = ap.parse_args()
    return {"capture": cmd_capture, "read": cmd_read, "selftest": cmd_selftest, "descriptive": cmd_descriptive}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
