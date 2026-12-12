"""M-A4c: does co-routing a map cell with its source cells lower the map's CE, at equal compute? (12 Dec 2026)

Written 2026-12-12 12:21 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A4c, defined 12 Dec
12:17: M-A4's reading 2). `.venv`; `run` on the GTX Titan X at fp32, one process per (model, save), against the frozen
tree the runs trained with (tree_mxg); `read` on CPU.

POSITIONS. Sets: Read-1's PASTIS-7 (482 rows), CloudSen12 (4,815) and KuroSiwo (1,000) evaluation sets
(thread1_mix.build_eval), every row, in the sets' own micro-batches (as M-A1 captured them). In each row the image blocks
are runs of one nonzero modality id of length >= 2, each 196 long (M-A4a's layout); the map block (modality 10) is last,
the source blocks are the image blocks before it (PASTIS 7 S2L2A, CloudSen12 1 S2L2A, KuroSiwo DEM + 3 S1GRD). For map
cell c (0..195, raster order on the 14 x 14 grid) its QUERY is the position that predicts it, mp - 1 + c (BO_MAP for
c = 0), and its SOURCE CELLS are position sb + c of each source block. The scored positions of every row must be exactly
mp - 1 ... mp + 195 (the 196 queries and the EO_MAP prediction).

HALVES. H: 98 of the 196 cells, drawn per row with default_rng([set id, row index in the set]) (set ids pastis 0,
cloudsen12 1, kurosiwo 2), the same for every model and save. H' is the rest.

ARMS. Every position of every row gets an explicit depth; none is left to the router:
  routed      every position at the depth its own router gives it in this pass;
  matched     queries in H at 3, in H' at 1; source cells in H at 3, in H' at 1 (every source block);
  mismatched  queries as matched; source cells in H' at 3, in H at 1;
  uniform2    queries and source cells at 2;
  scrambled   matched's depths, with each source block's tokens replaced by the same block of the next row in the set
              (the last row takes the first);
  every other position (delimiters, dates, the EO_MAP query) at its routed depth. Matched, mismatched, uniform2 and
  scrambled have equal depth sums in every row; matched and mismatched also equal counts per depth in every block.
FORCING. Learned routers (A42, A43): DepthOverride in assign mode (the router's own top logit moved onto the assigned
slot with a 1e-4 margin, so the gate is the router's own top probability), set per micro-batch; the routed arm goes through
the same wrapper with an all-zero assignment. R42 (random router): its rand_override. The set's routed pass runs first,
under torch.manual_seed(42) at the set's start (M-A4b's draws), and keeps each micro-batch's uniform draw; every arm then
reuses that micro-batch's draw, with the maximum swapped onto the assigned slot (the gate stays the max of the
uniforms), so unforced positions are identical across arms.
CE. The shared block's model.model forward, lm_head on the 196 queries only, CE against the map cell's token (the
batch's label, checked equal to the input token). EO_MAP's prediction is not read.

MODELS AND SAVES. A42, A43 and R42 at checkpoint-1980 and checkpoint-3300, fp32. U2 is left out (it trained with every
cell at depth 2, so it adds no in-distribution reference). BEN is left out (a label set, no cells).

READS (read, CPU). Per (set, model, save), over rows:
  Delta = mean over rows of (mean over the 196 map-cell predictions of CE_matched - CE_mismatched): the 2 x 2 interaction
          (query deep x own source deep), free of both main effects, since each arm has 98 deep queries and 98 deep
          source cells per block;
  S     = the same statistic, scrambled - matched: whether the map reads its source cells at all (positive control);
  95% CIs by a paired bootstrap over rows, 10,000 resamples, default_rng(0).
  Descriptive: Delta's H and H' parts, uniform2 - matched, each arm - routed, and on KuroSiwo the rows whose map is not
  the set's most common token map (690 of 1,000 share one; M-A4b).
RULE (written before any number):
  A task is READ for a (model, save) only where S's CI is above 0.
  Co-routing HELPS on a task if it is read for all three models at both saves and Delta's CI is below 0 for every one;
  it HURTS on the mirror condition (read everywhere, Delta's CI above 0 everywhere); anything else is NO EFFECT SHOWN.
  A task not read for some (model, save) counts as not helping.
  Reading 2's answer is "co-routing helps cross-task understanding" only if it helps on at least 2 of the 3 tasks.
  A gain on A42 and A43 at both saves without R42 is reported as binding-dependent and does not count.
  Each read reports Delta beside S.

GATES (each with a control that must fail; a failed gate fails the unit's record and `read` refuses it):
  G1 forcing: in every arm the depths the MoR layer took (top_expert_indices, from its select wrapper) equal the
     assignment at every real position. Control: the matched arm's depths against its assignment rolled by one position
     must mismatch.
  G2 compute: every row's depth sum over real positions is equal across matched, mismatched, uniform2 and scrambled, and
     matched and mismatched hold equal counts per depth in every block. Control: matched with one position raised by one
     must fail the sum check.
  G3 the routed pass: its depths, in run_pass's frame (positions 0..L-2), equal M-A4b's stored captures for the same
     model, save and set (captures/<model>/checkpoint-<N>/fp32/tasks_<set>.npz), every position. Control: the routed
     depths against the same model's capture at the other save must differ (A42, A43: the router moved; R42: the capture
     is the same draw, so its control is instead a fresh draw under seed 43, which must differ). The routed pass's mean map
     CE is recorded beside the checkpoint's logged eval_<set>_loss (not gated: the trainer's evaluation weights
     micro-batches differently and draws R42's depths with other seeds).
  G4 halves: |H| = 98 in every row, H and H' partition the cells, the draw is a function of (set, row) only, and the
     next row's block structure equals the row's (for scrambled). Control: a draw seeded on (set, row, model seed) must
     differ from H in some row.

OUTPUTS: /data/enric/reports/paper_c/mor_meeting/ma4c/{units/<model>_<save>.npz/.json, read.json, summary.md}.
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
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma4c")
CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
MODELS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx", 42),
          "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43", 43),
          "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx", 42)}
SAVES = (1980, 3300)
SETS = ("pastis", "cloudsen12", "kurosiwo")
SET_ID = {"pastis": 0, "cloudsen12": 1, "kurosiwo": 2}
PATTERN = {"pastis": [1] * 7 + [10], "cloudsen12": [1, 10], "kurosiwo": [4, 2, 2, 2, 10]}
ARMS = ("routed", "matched", "mismatched", "uniform2", "scrambled")
NC, NH, NBOOT = 196, 98, 10000


# ---------------------------------------------------------------- layout, halves, assignments (CPU)
def blocks_of(mods):
    """mods [L] -> list of (modality, start) for runs of one nonzero id of length >= 2, each 196 long."""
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


def halves(s, row, extra=None):
    key = [SET_ID[s], int(row)] + ([] if extra is None else [int(extra)])
    H = np.zeros(NC, bool)
    H[np.random.default_rng(key).choice(NC, NH, replace=False)] = True
    return H


def assignments(routed, starts, mp, H):
    """routed [L] depths 1..3 -> dict arm -> [L] explicit depths (scrambled shares matched's)."""
    q = mp - 1 + np.arange(NC)
    out = {"routed": routed.copy()}
    for arm, (qh, qo, sh, so) in {"matched": (3, 1, 3, 1), "mismatched": (3, 1, 1, 3), "uniform2": (2, 2, 2, 2)}.items():
        a = routed.copy()
        a[q[H]], a[q[~H]] = qh, qo
        for sb in starts:
            a[sb + np.flatnonzero(H)], a[sb + np.flatnonzero(~H)] = sh, so
        out[arm] = a
    out["scrambled"] = out["matched"].copy()
    return out


def g2_row(asg, starts, real):
    """Equal sums across the four forced arms; equal per-block depth counts for matched and mismatched."""
    sums = [int(asg[k][real].sum()) for k in ("matched", "mismatched", "uniform2", "scrambled")]
    ok = len(set(sums)) == 1
    for sb in starts:
        for d in (1, 2, 3):
            ok &= int((asg["matched"][sb:sb + NC] == d).sum()) == int((asg["mismatched"][sb:sb + NC] == d).sum())
    return ok


# ---------------------------------------------------------------- the GPU unit
def cmd_run(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    path = OUT / "units" / f"{a.model}_{a.ckpt}.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    if not a.cpu_test:
        assert torch.cuda.device_count() == 1 and "GTX TITAN X" in torch.cuda.get_device_name(0)
    dev = "cpu" if a.cpu_test else "cuda"
    t0 = time.time()
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from verify_mor_mx_eval import compose_cfg
    run_dir, conf, mseed = MODELS[a.model]
    torch.manual_seed(42)
    model, _, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{a.ckpt}"), device=dev)
    layer = TF.find_mor_layers(model)[0]
    assert layer.eo_table is None
    learned = hasattr(layer, "mor_router")
    assert learned != bool(layer.cfg.mor.rand_router)
    ov = TF.install_override(model, "assign") if learned else None

    st = {}
    orig_sel = layer.select_tokens_and_batch_with_padding

    def sel(x, attention_mask=None, position_ids=None, cache_position=None, position_embeddings=None,
            top_expert_indices=None, index=None, **kw):
        if index == 0:
            st["depth"] = (top_expert_indices.detach() + 1).cpu().numpy()
        return orig_sel(x, attention_mask=attention_mask, position_ids=position_ids, cache_position=cache_position,
                        position_embeddings=position_embeddings, top_expert_indices=top_expert_indices, index=index, **kw)

    layer.select_tokens_and_batch_with_padding = sel
    rnd = {"mode": None}

    def rand_over(r):                                    # R42 only
        if rnd["mode"] == "record":
            rnd["draw"] = r.detach().clone()
            return r
        r0 = rnd["draw"].to(r.device)
        am = r0.argmax(-1)
        asg = rnd["asg"].to(r.device)
        tgt = torch.where(asg > 0, asg - 1, am)
        top, at_t = r0.gather(-1, am.unsqueeze(-1)), r0.gather(-1, tgt.unsqueeze(-1))
        r2 = r0.clone()
        r2.scatter_(-1, am.unsqueeze(-1), at_t)
        r2.scatter_(-1, tgt.unsqueeze(-1), top)
        return r2

    if not learned:
        layer.rand_override = rand_over

    def forward(mb, asg):
        """mb tensors on CPU, asg [B, L] long (0 = router) -> hidden [B, L, H], depths taken [B, L]."""
        inputs = {k: mb[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids")}
        if learned:
            ov.set_assignment(asg)
        else:
            rnd["asg"] = asg
        st.pop("depth", None)
        h = model.model(**inputs).last_hidden_state
        return h, st["depth"]

    sets = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
    other = [c for c in SAVES if c != a.ckpt][0]
    arrays, meta = {}, {"model": a.model, "ckpt": a.ckpt, "run_dir": str(run_dir), "config": conf, "loaded": str(loaded),
                        "tree": TREE, "torch": torch.__version__, "card": "cpu" if a.cpu_test else torch.cuda.get_device_name(0),
                        "sets": {}}
    gates = {"G1": True, "G1_control_mismatch": True, "G2": True, "G2_control_fails": True, "G3": True,
             "G3_control_differs": None, "G4": True, "G4_control_differs": False}
    with torch.no_grad():
        for s in SETS:
            ts = time.time()
            ds = sets[s]
            nmb = len(ds) if not a.cpu_test else a.cpu_test
            mbs = [{k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                   for i in range(nmb)]
            # routed pass first (R42: under seed 42 from the set's start, as M-A4b; keep each draw)
            torch.manual_seed(42)
            routed, draws = [], []
            for mb in mbs:
                rnd["mode"] = "record"
                B, L = mb["input_ids"].shape
                _, d = forward(mb, torch.zeros(B, L, dtype=torch.long))
                routed.append(d)
                if not learned:
                    draws.append(rnd["draw"].cpu())
            rnd["mode"] = "force"
            # G3 against M-A4b's captures
            capf = CAP / a.model / f"checkpoint-{a.ckpt}" / "fp32" / f"tasks_{s}.npz"
            mine = np.concatenate([d[:, :-1].ravel() for d in routed]).astype(np.int8)
            with np.load(capf) as z:
                cap = z["depth"]
            g3 = bool(cap.shape == mine.shape and np.array_equal(cap, mine)) if not a.cpu_test else \
                bool(np.array_equal(cap[:mine.size], mine))
            gates["G3"] &= g3
            ref3 = cap if not a.cpu_test else cap[:mine.size]
            g3_ndiff = int((ref3 != mine).sum()) if ref3.shape == mine.shape else -1
            if learned:
                with np.load(CAP / a.model / f"checkpoint-{other}" / "fp32" / f"tasks_{s}.npz") as z:
                    cap_o = z["depth"]
                ctrl = not np.array_equal(cap_o[:mine.size], mine)
            else:
                g = torch.Generator().manual_seed(43)
                B, L = mbs[0]["input_ids"].shape
                fresh = (torch.rand(B, L, 3, generator=g).argmax(-1) + 1).numpy()
                ctrl = not np.array_equal(fresh, routed[0])
            gates["G3_control_differs"] = ctrl if gates["G3_control_differs"] is None else (gates["G3_control_differs"] and ctrl)
            # rows, layout, halves
            rows = []
            for i, mb in enumerate(mbs):
                for r in range(mb["input_ids"].shape[0]):
                    mods = mb["modality_ids"][r].numpy()
                    bl = blocks_of(mods)
                    assert [k for k, _ in bl] == PATTERN[s], (s, [k for k, _ in bl])
                    mp = bl[-1][1]
                    valid = np.flatnonzero(mb["labels"][r, 1:].ne(-100).numpy())
                    assert np.array_equal(valid, np.arange(mp - 1, mp + NC)), (s, i, r)
                    lab = mb["labels"][r, mp:mp + NC].numpy()
                    assert np.array_equal(lab, mb["input_ids"][r, mp:mp + NC].numpy())
                    rows.append({"mb": i, "r": r, "starts": [p for _, p in bl[:-1]], "mp": mp})
            n = len(rows)
            Hs = np.stack([halves(s, j) for j in range(n)])
            gates["G4"] &= bool((Hs.sum(1) == NH).all())
            gates["G4_control_differs"] |= any(not np.array_equal(halves(s, j, mseed), Hs[j]) for j in range(min(n, 50)))
            # the next row's block structure (scrambled)
            for j in range(n):
                nx = rows[(j + 1) % n]
                gates["G4"] &= rows[j]["starts"] == nx["starts"] and rows[j]["mp"] == nx["mp"]
            # per-row assignments
            for j, rw in enumerate(rows):
                rw["asg"] = assignments(routed[rw["mb"]][rw["r"]].astype(np.int64), rw["starts"], rw["mp"], Hs[j])
                real = mbs[rw["mb"]]["attention_mask"][rw["r"]].numpy().astype(bool)
                gates["G2"] &= g2_row(rw["asg"], rw["starts"], real)
                if j == 0:
                    bad = dict(rw["asg"])
                    bad["matched"] = bad["matched"].copy()
                    bad["matched"][rw["mp"] - 1] += 1
                    gates["G2_control_fails"] = not g2_row(bad, rw["starts"], real)
            ce = np.zeros((len(ARMS), n, NC), np.float32)
            j0 = 0
            for i, mb in enumerate(mbs):
                B = mb["input_ids"].shape[0]
                rr = rows[j0:j0 + B]
                for ai, arm in enumerate(ARMS):
                    asg = torch.as_tensor(np.stack([rw["asg"][arm] for rw in rr]), dtype=torch.long)
                    mbx = dict(mb)
                    if arm == "scrambled":
                        ids = mb["input_ids"].clone()
                        for b, rw in enumerate(rr):
                            nx = rows[(j0 + b + 1) % n]
                            src = mbs[nx["mb"]]["input_ids"][nx["r"]]
                            for sb in rw["starts"]:
                                ids[b, sb:sb + NC] = src[sb:sb + NC]
                        mbx["input_ids"] = ids
                    if not learned:
                        rnd["draw"] = draws[i]
                    h, d = forward(mbx, asg)
                    real = mb["attention_mask"].numpy().astype(bool)
                    g1 = bool(np.array_equal(d[real], asg.numpy()[real])) if arm != "routed" else \
                        bool(np.array_equal(d, routed[i]))
                    gates["G1"] &= g1
                    if arm == "matched" and i == 0:
                        gates["G1_control_mismatch"] = not np.array_equal(d[real], np.roll(asg.numpy(), 1, 1)[real])
                    bi = torch.cat([torch.full((NC,), b) for b in range(len(rr))]).to(h.device)
                    qi = torch.cat([torch.arange(rw["mp"] - 1, rw["mp"] - 1 + NC) for rw in rr]).to(h.device)
                    tg = torch.cat([mb["labels"][rw["r"], rw["mp"]:rw["mp"] + NC] for rw in rr]).to(h.device)
                    hq = h[bi, qi]
                    out = torch.cat([F.cross_entropy(model.lm_head(hq[k:k + 2048]).float(), tg[k:k + 2048], reduction="none")
                                     for k in range(0, len(tg), 2048)])
                    ce[ai, j0:j0 + len(rr)] = out.view(len(rr), NC).cpu().numpy()
                j0 += B
            arrays[f"{s}_ce"] = ce
            arrays[f"{s}_H"] = Hs
            arrays[f"{s}_mapids"] = np.stack([mbs[rw["mb"]]["input_ids"][rw["r"], rw["mp"]:rw["mp"] + NC].numpy()
                                              for rw in rows]).astype(np.int32)
            logged = None
            try:
                hist = json.loads((run_dir / f"checkpoint-{a.ckpt}" / "trainer_state.json").read_text())["log_history"]
                logged = [e[f"eval_{s}_loss"] for e in hist if e.get("step") == a.ckpt and f"eval_{s}_loss" in e][-1]
            except (IndexError, KeyError, OSError):
                pass
            meta["sets"][s] = {"rows": n, "microbatches": nmb, "seconds": round(time.time() - ts),
                               "mean_ce": {arm: float(ce[k].mean()) for k, arm in enumerate(ARMS)},
                               "logged_eval_loss": logged, "g3": g3, "g3_ndiff": g3_ndiff,
                               "g3_positions": int(mine.size)}
            print(a.model, a.ckpt, s, n, "rows", meta["sets"][s]["seconds"], "s", json.dumps(meta["sets"][s]["mean_ce"]),
                  flush=True)
    gates["pass"] = bool(gates["G1"] and gates["G1_control_mismatch"] and gates["G2"] and gates["G2_control_fails"]
                         and gates["G3"] and gates["G3_control_differs"] and gates["G4"] and gates["G4_control_differs"])
    meta |= {"gates": gates, "seconds": round(time.time() - t0), "time": time.strftime("%F %T"), "cpu_test": bool(a.cpu_test)}
    if a.cpu_test:
        print(json.dumps(meta, indent=1, default=str))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print("GATES", "PASS" if gates["pass"] else "FAIL", json.dumps(gates), flush=True)
    sys.exit(0 if gates["pass"] else 1)


# ---------------------------------------------------------------- the read (CPU)
def boot(x, rng_seed=0):
    """Mean of per-row values x [n] with a paired bootstrap CI over rows."""
    rng = np.random.default_rng(rng_seed)
    n = len(x)
    means = np.empty(NBOOT)
    for k in range(0, NBOOT, 500):
        idx = rng.integers(0, n, size=(min(500, NBOOT - k), n))
        means[k:k + idx.shape[0]] = x[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def cmd_read(_a):
    U = {}
    for m in MODELS:
        for c in SAVES:
            j = json.loads((OUT / "units" / f"{m}_{c}.json").read_text())
            assert j["gates"]["pass"], f"{m} {c}: gates failed, not read"
            U[m, c] = (j, np.load(OUT / "units" / f"{m}_{c}.npz"))
    A = {k: i for i, k in enumerate(ARMS)}
    res, lines = {}, ["# M-A4c, depth interventions on the map tasks' CE (" + time.strftime("%F %T") + ")", "",
                      "Delta = matched - mismatched (mean CE over the 196 map cells; < 0: co-routing helps). "
                      "S = scrambled - matched (> 0: the map reads its source cells). 95% paired bootstrap CIs over rows.", ""]
    for s in SETS:
        lines += [f"## {s}", "", "| model | save | rows | S | Delta | Delta / S | Delta on H | Delta on H' | "
                  "uniform2 - matched | matched - routed | mismatched - routed |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        res[s] = {}
        for m in MODELS:
            for c in SAVES:
                z = U[m, c][1]
                ce, H = z[f"{s}_ce"].astype(np.float64), z[f"{s}_H"]
                d_all = (ce[A["matched"]] - ce[A["mismatched"]]).mean(1)
                S = (ce[A["scrambled"]] - ce[A["matched"]]).mean(1)
                dm = ce[A["matched"]] - ce[A["mismatched"]]
                dH = np.array([dm[r][H[r]].mean() for r in range(len(H))])
                dHp = np.array([dm[r][~H[r]].mean() for r in range(len(H))])
                r = {"rows": int(len(H)), "S": boot(S), "Delta": boot(d_all),
                     "Delta_H": float(dH.mean()), "Delta_Hp": float(dHp.mean()),
                     "uniform2_minus_matched": boot((ce[A["uniform2"]] - ce[A["matched"]]).mean(1)),
                     "matched_minus_routed": float((ce[A["matched"]] - ce[A["routed"]]).mean()),
                     "mismatched_minus_routed": float((ce[A["mismatched"]] - ce[A["routed"]]).mean()),
                     "routed_mean_ce": float(ce[A["routed"]].mean())}
                if s == "kurosiwo":
                    ids = z[f"{s}_mapids"]
                    u, inv, cnt = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
                    other = inv.ravel() != cnt.argmax()
                    r["other_maps"] = {"rows": int(other.sum()), "Delta": boot(d_all[other]), "S": boot(S[other])}
                r["read"] = r["S"]["lo"] > 0
                res[s][f"{m}_{c}"] = r
                f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]"
                ratio = r["Delta"]["mean"] / r["S"]["mean"] if r["S"]["mean"] else float("nan")
                lines.append(f"| {m} | {c} | {r['rows']} | {f(r['S'])} | {f(r['Delta'])} | {ratio:+.3f} | "
                             f"{r['Delta_H']:+.4f} | {r['Delta_Hp']:+.4f} | {f(r['uniform2_minus_matched'])} | "
                             f"{r['matched_minus_routed']:+.4f} | {r['mismatched_minus_routed']:+.4f} |")
        cells = list(res[s].values())
        read_all = all(r["read"] for r in cells)
        helps = read_all and all(r["Delta"]["hi"] < 0 for r in cells)
        hurts = read_all and all(r["Delta"]["lo"] > 0 for r in cells)
        learned_only = all(res[s][f"{m}_{c}"]["read"] and res[s][f"{m}_{c}"]["Delta"]["hi"] < 0
                           for m in ("A42", "A43") for c in SAVES) and not helps
        verdict = "HELPS" if helps else "HURTS" if hurts else "NO EFFECT SHOWN"
        res[s]["verdict"] = {"read_everywhere": read_all, "verdict": verdict, "learned_only_gain": learned_only}
        lines += ["", f"**{s}: {verdict}** (read for every model and save: {read_all}"
                  + ("; a gain on A42 and A43 without R42: binding-dependent, not counted" if learned_only else "") + ")", ""]
        if s == "kurosiwo":
            lines.append("KuroSiwo, rows whose map is not the common one: " + "; ".join(
                f"{k} n={v['other_maps']['rows']} Delta {v['other_maps']['Delta']['mean']:+.4f} "
                f"[{v['other_maps']['Delta']['lo']:+.4f}, {v['other_maps']['Delta']['hi']:+.4f}] S {v['other_maps']['S']['mean']:+.4f}"
                for k, v in res[s].items() if k != "verdict"))
            lines.append("")
    n_help = sum(res[s]["verdict"]["verdict"] == "HELPS" for s in SETS)
    answer = "co-routing helps cross-task understanding" if n_help >= 2 else "not shown: co-routing does not help"
    res["answer"] = {"tasks_helped": n_help, "answer": answer}
    lines += [f"## Reading 2's answer: {answer} ({n_help} of 3 tasks)", ""]
    lines += ["Routed mean map CE beside the logged eval loss (not gated):", ""]
    for (m, c), (j, _) in U.items():
        lines.append(f"- {m} {c}: " + "; ".join(f"{s} {j['sets'][s]['mean_ce']['routed']:.4f} (logged "
                                                 f"{j['sets'][s]['logged_eval_loss']})" for s in SETS))
    (OUT / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=tuple(MODELS), required=True)
    r.add_argument("--ckpt", type=int, choices=SAVES, required=True)
    r.add_argument("--cpu-test", type=int, default=0, help="N micro-batches per set on CPU; prints, writes nothing")
    sub.add_parser("read")
    a = ap.parse_args()
    {"run": cmd_run, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
