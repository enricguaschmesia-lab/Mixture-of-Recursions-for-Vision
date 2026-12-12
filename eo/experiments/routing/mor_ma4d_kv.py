#!/usr/bin/env python
"""M-A4d (docs/plans/paper_c_mor_analyses.md, M-A4's reading 3): the map tasks' routed CE for the KV-sharing arms and
their references. `.venv`; one unit = one (model, save) on the GTX Titan X at fp32, under the shared lock; run from the
read's frozen tree (PROBE_TREE), which carries eo/generate/conditional.build_model's sharing fix.

    python mor_ma4d_kv.py run --model K42 --ckpt 3300 [--run-dir DIR]
    python mor_ma4d_kv.py run --model A42 --ckpt 3300 --sets pastis --check      # gate K8

The statistic is M-A4c's routed arm, unchanged: for each row of PASTIS (482), CloudSen12 (4,815) and KuroSiwo (1,000)
in thread1_mix.build_eval's map sets, the mean CE of the 196 map-cell predictions (query = BO_MAP for cell 0, else map
cell c - 1), the model's own routing, the random router drawn under torch.manual_seed(42) from each set's start (as
M-A4b and M-A4c). Each unit also keeps the depths taken at the 196 queries and at each source block's 196 cells, for
the plan's descriptive reads. K8: A42 at checkpoint-3300 on PASTIS through this tree must equal M-A4c's stored routed
arm (ma4c/units/A42_3300.npz, arm 0) exactly; control: M-A4c's 1980 unit differs.

The rule is the plan's (M-A4d, "Rule (written before any number)"); `read` applies it, and was written on 12 Dec 2026
(17:37) before any K-mx run was submitted, so before any K-mx number existed.

    python mor_ma4d_kv.py read                 # CPU; writes ma4d/read.{json,md}

read: per row, the mean CE over its 196 map cells. Sources: K42, K43, KR42 (and KR43, R43 when present) from
ma4d/units/<M>_<save>.npz; A42, A43, R42 from M-A4c's units, arm 0 (the routed arm). Every pair is checked to hold the
same rows (map ids equal), or the read stops. At each save (1980, 3300) and map task t:
  - Delta_K(s) = K s - A s (s = 42, 43) and Delta_KR = KR42 - R42 (KR43 - R43 too if both exist), each with a 95%
    paired bootstrap CI over rows (10,000 resamples, numpy default_rng(0), M-A4c's boot);
  - the noise scales: A's seed gap |A42 - A43| and R's |R42 - R43| (R43 from ma4d/units; without it the random-router
    and routing verdicts are "not read", never assumed).
Verdicts, as the plan's rule:
  - learned, task t: "helps" if at both saves and both seeds Delta_K < 0, CI upper < 0 and |Delta_K| > A's gap at
    that save; "hurts" on the mirror (> 0, CI lower > 0, > gap); else "no effect shown";
  - random, task t: the same for Delta_KR against R's gap (both seeds if KR43 exists);
  - reading 3's answer: "KV sharing helps cross-task understanding" iff learned "helps" on >= 2 of the 3 tasks;
  - routing, on a task where learned helps: Delta_K(s) - Delta_KR < 0 for both seeds by more than A's gap + R's gap.
    The rule does not name the saves; read here, as "helps" is, at both saves (fixed before any number).
  - The cell (C3) screen, at 3300: K42 and K43 both below U2-mx on the mean of the four logged task eval losses (ben,
    pastis, cloudsen12, kurosiwo) and on logged eval_single_loss, by more than A's seed gap on the same logged number.
    This is a screen only: the plan's report to Enric needs Read-1's own measures (E1 at fp32, BEN leak-matched;
    /data/enric/reports/mor_mix/read1), run on K42/K43 only if the screen passes.
Descriptive (no verdict): the logged eval losses of every model at both saves (BEN, E1 single/temporal), and the depth
shares at map queries and source cells of every model with an ma4d unit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TREE = os.environ.get("PROBE_TREE", "/data/enric/reports/paper_c/mor_meeting/ma4d/tree")
OUT = Path(os.environ.get("MA4D_OUT", "/data/enric/reports/paper_c/mor_meeting/ma4d"))   # MA4D_OUT: the read's test
MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
MODELS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx"),
          "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43"),
          "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx"),
          "R43": (PH3 / "mxr_m2_s43_20261208_2049", "eo_mor_mx/r_mx_s43"),
          "K42": (None, "eo_mor_mx/k_mx"), "K43": (None, "eo_mor_mx/k_mx_s43"), "KR42": (None, "eo_mor_mx/kr_mx")}
SETS = ("pastis", "cloudsen12", "kurosiwo")
PATTERN = {"pastis": [1] * 7 + [10], "cloudsen12": [1, 10], "kurosiwo": [4, 2, 2, 2, 10]}
NC = 196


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


def cmd_run(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    tag = f"{a.model}_{a.ckpt}" + ("_check" if a.check else "")
    path = OUT / "units" / f"{tag}.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    assert torch.cuda.device_count() == 1 and "GTX TITAN X" in torch.cuda.get_device_name(0)
    t0 = time.time()
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from verify_mor_mx_eval import compose_cfg
    run_dir, conf = MODELS[a.model]
    run_dir = Path(a.run_dir) if a.run_dir else run_dir
    if run_dir is None:
        raise SystemExit(f"{a.model}: give --run-dir")
    torch.manual_seed(42)
    model, cfg, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{a.ckpt}"), device="cuda")
    layer = TF.find_mor_layers(model)[0]
    assert layer.eo_table is None
    sharing = bool(cfg.get("kv_sharing") and cfg.kv_sharing.get("enable"))
    assert sharing == a.model.startswith("K"), (a.model, sharing)
    kv = getattr(model.model.config, "kv_sharing", None)       # set only by set_kv_sharing_config
    assert bool(kv is not None and kv.get("enable")) == sharing, (a.model, kv)
    # learned routers through DepthOverride's assign mode with an all-zero assignment (the router's own choice), as
    # M-A4c's routed arm ran them, so the statistic is that arm's bit for bit (K8)
    ov = TF.install_override(model, "assign") if hasattr(layer, "mor_router") else None
    st = {}

    def hook(_m, _i, o):
        st["depth"] = (o.token_expert_indices.detach() + 1).cpu().numpy().astype(np.int8)
    layer.register_forward_hook(hook)
    sets = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
    meta = {"model": a.model, "ckpt": a.ckpt, "run_dir": str(run_dir), "config": conf, "loaded": str(loaded),
            "kv_sharing": sharing, "tree": TREE, "torch": torch.__version__, "card": torch.cuda.get_device_name(0),
            "sets": {}}
    arrays = {}
    with torch.no_grad():
        for s in (a.sets.split(",") if a.sets else SETS):
            ts = time.time()
            ds = sets[s]
            torch.manual_seed(42)
            ce, dq, dsrc, mapids = [], [], [], []
            for i in range(len(ds)):
                mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                if ov is not None:
                    ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
                h = model.model(**{k: mb[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}).last_hidden_state
                d = st.pop("depth")
                rows = []
                for r in range(mb["input_ids"].shape[0]):
                    bl = blocks_of(mb["modality_ids"][r].numpy())
                    assert [k for k, _ in bl] == PATTERN[s], (s, [k for k, _ in bl])
                    mp = bl[-1][1]
                    valid = np.flatnonzero(mb["labels"][r, 1:].ne(-100).numpy())
                    assert np.array_equal(valid, np.arange(mp - 1, mp + NC)), (s, i, r)
                    rows.append((r, mp, [p for _, p in bl[:-1]]))
                    dq.append(d[r, mp - 1:mp - 1 + NC])
                    dsrc.append(np.stack([d[r, p:p + NC] for _, p in bl[:-1]]))
                    mapids.append(mb["input_ids"][r, mp:mp + NC].numpy().astype(np.int32))
                bi = torch.cat([torch.full((NC,), r) for r, _, _ in rows]).cuda()
                qi = torch.cat([torch.arange(mp - 1, mp - 1 + NC) for _, mp, _ in rows]).cuda()
                tg = torch.cat([mb["labels"][r, mp:mp + NC] for r, mp, _ in rows]).cuda()
                hq = h[bi, qi]
                out = torch.cat([F.cross_entropy(model.lm_head(hq[k:k + 2048]).float(), tg[k:k + 2048], reduction="none")
                                 for k in range(0, len(tg), 2048)])
                ce.append(out.view(len(rows), NC).cpu().numpy())
            ce = np.concatenate(ce).astype(np.float32)
            arrays[f"{s}_ce"], arrays[f"{s}_dq"], arrays[f"{s}_dsrc"] = ce, np.stack(dq), np.stack(dsrc)
            arrays[f"{s}_mapids"] = np.stack(mapids)
            logged = None
            try:
                hist = json.loads((run_dir / f"checkpoint-{a.ckpt}" / "trainer_state.json").read_text())["log_history"]
                logged = [e[f"eval_{s}_loss"] for e in hist if e.get("step") == a.ckpt and f"eval_{s}_loss" in e][-1]
            except (IndexError, KeyError, OSError):
                pass
            meta["sets"][s] = {"rows": int(len(ce)), "microbatches": len(ds), "seconds": round(time.time() - ts),
                               "mean_ce": float(ce.mean()), "logged_eval_loss": logged,
                               "query_depth_share": [float((np.stack(dq) == k).mean()) for k in (1, 2, 3)],
                               "source_depth_share": [float((np.stack(dsrc) == k).mean()) for k in (1, 2, 3)]}
            print(a.model, a.ckpt, s, len(ce), "rows", meta["sets"][s]["seconds"], "s", f"{ce.mean():.6f}", flush=True)
    rc = 0
    if a.check:                                   # K8
        res = {}
        for s in meta["sets"]:
            with np.load(MA4C / f"A42_{a.ckpt}.npz") as z:
                ref = z[f"{s}_ce"][0]
            with np.load(MA4C / f"A42_{1980 if a.ckpt == 3300 else 3300}.npz") as z:
                other = z[f"{s}_ce"][0]
            res[s] = {"equal_to_ma4c": bool(ref.shape == arrays[f"{s}_ce"].shape and np.array_equal(ref, arrays[f"{s}_ce"])),
                      "max_abs": float(np.abs(ref - arrays[f"{s}_ce"]).max()) if ref.shape == arrays[f"{s}_ce"].shape else None,
                      "control_other_save_differs": bool(not np.array_equal(other, arrays[f"{s}_ce"]))}
        meta["K8"] = res
        ok = a.model == "A42" and all(v["equal_to_ma4c"] and v["control_other_save_differs"] for v in res.values())
        meta["K8_pass"] = ok
        print("K8", "PASS" if ok else "FAIL", json.dumps(res), flush=True)
        rc = 0 if ok else 1
    meta["seconds"], meta["time"] = round(time.time() - t0), time.strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", path, f"{meta['seconds']} s", flush=True)
    return rc


# ---------------------------------------------------------------- the read (CPU)
SAVES = (1980, 3300)
NBOOT = 10_000
RUNS = {"A42": MODELS["A42"][0], "A43": MODELS["A43"][0], "R42": MODELS["R42"][0], "R43": MODELS["R43"][0],
        "U2": PH3 / "mxu2_m2_s42_20261208_1613"}


def boot(x, rng_seed=0):
    """Mean of per-row values x [n] with a paired bootstrap CI over rows (M-A4c's)."""
    rng = np.random.default_rng(rng_seed)
    n = len(x)
    means = np.empty(NBOOT)
    for k in range(0, NBOOT, 500):
        idx = rng.integers(0, n, size=(min(500, NBOOT - k), n))
        means[k:k + idx.shape[0]] = x[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def load_rows(m, c, s):
    """(per-row mean CE [rows], map ids [rows, 196]) of model m at save c on set s, or None if not computed."""
    own = OUT / "units" / f"{m}_{c}.npz"
    if own.exists():
        j = json.loads(own.with_suffix(".json").read_text())
        assert j["model"] == m and j["ckpt"] == c and "K8" not in j, own
        with np.load(own) as z:
            return z[f"{s}_ce"].astype(np.float64).mean(1), z[f"{s}_mapids"]
    ref = MA4C / f"{m}_{c}.npz"
    if ref.exists():
        with np.load(ref) as z:
            return z[f"{s}_ce"][0].astype(np.float64).mean(1), z[f"{s}_mapids"]
    return None


def logged(run_dir, c):
    """The logged eval losses at save c, from the run's last save's trainer_state.json (or c's own)."""
    for st in sorted(Path(run_dir).glob("checkpoint-*/trainer_state.json"), key=lambda p: -int(p.parent.name.split("-")[1])):
        h = json.loads(st.read_text())["log_history"]
        out = {}
        for e in h:
            if e.get("step") == c:
                out.update({k[5:-5]: v for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")})
        if out:
            return out
    return None


def verdict(ds, gaps):
    """ds: list of bootstrap dicts (each seed x save); gaps: the matching seed gaps -> helps / hurts / no effect shown."""
    if all(d["mean"] < 0 and d["hi"] < 0 and abs(d["mean"]) > g for d, g in zip(ds, gaps)):
        return "helps"
    if all(d["mean"] > 0 and d["lo"] > 0 and abs(d["mean"]) > g for d, g in zip(ds, gaps)):
        return "hurts"
    return "no effect shown"


def cmd_read(a):
    rows = {}
    for m in ("A42", "A43", "R42", "R43", "K42", "K43", "KR42", "KR43"):
        for c in SAVES:
            for s in SETS:
                r = load_rows(m, c, s)
                if r is not None:
                    rows[m, c, s] = r
    for m in ("K42", "K43", "KR42", "A42", "A43", "R42"):
        for c in SAVES:
            for s in SETS:
                assert (m, c, s) in rows, f"{m} {c} {s}: missing, not read"
    ref_ids = {s: rows["A42", 3300, s][1] for s in SETS}
    for (m, c, s), (_, ids) in rows.items():          # every model scored on the same rows, in the same order
        assert np.array_equal(ids, ref_ids[s]), f"{m} {c} {s}: map ids differ from A42's"
    ce = {k: v[0] for k, v in rows.items()}
    have_r43 = all(("R43", c, s) in ce for c in SAVES for s in SETS)
    have_kr43 = have_r43 and all(("KR43", c, s) in ce for c in SAVES for s in SETS)
    res = {"sets": {}, "have_R43": have_r43, "have_KR43": have_kr43, "nboot": NBOOT}
    for s in SETS:
        T = {}
        for c in SAVES:
            e = {"mean": {m: float(ce[m, c2, s2].mean()) for (m, c2, s2) in ce if c2 == c and s2 == s}}
            e["gap_A"] = abs(e["mean"]["A42"] - e["mean"]["A43"])
            e["gap_R"] = abs(e["mean"]["R42"] - e["mean"]["R43"]) if have_r43 else None
            e["dK42"] = boot(ce["K42", c, s] - ce["A42", c, s])
            e["dK43"] = boot(ce["K43", c, s] - ce["A43", c, s])
            e["dKR42"] = boot(ce["KR42", c, s] - ce["R42", c, s])
            if have_kr43:
                e["dKR43"] = boot(ce["KR43", c, s] - ce["R43", c, s])
            e["routing42"] = boot((ce["K42", c, s] - ce["A42", c, s]) - (ce["KR42", c, s] - ce["R42", c, s]))
            kr43 = (ce["KR43", c, s] - ce["R43", c, s]) if have_kr43 else (ce["KR42", c, s] - ce["R42", c, s])
            e["routing43"] = boot((ce["K43", c, s] - ce["A43", c, s]) - kr43)
            T[c] = e
        v = {"learned": verdict([T[c][k] for c in SAVES for k in ("dK42", "dK43")],
                                [T[c]["gap_A"] for c in SAVES for _ in (0, 1)])}
        if have_r43:
            ks = ("dKR42", "dKR43") if have_kr43 else ("dKR42",)
            v["random"] = verdict([T[c][k] for c in SAVES for k in ks], [T[c]["gap_R"] for c in SAVES for _ in ks])
            v["routing"] = ("learned beats random" if v["learned"] == "helps" and all(
                T[c][k]["mean"] < -(T[c]["gap_A"] + T[c]["gap_R"]) for c in SAVES for k in ("routing42", "routing43"))
                else ("not shown" if v["learned"] == "helps" else "not asked (learned does not help)"))
        else:
            v["random"] = v["routing"] = "not read (no R43 unit)"
        res["sets"][s] = {"saves": {str(c): T[c] for c in SAVES}, "verdict": v}
    nh = sum(res["sets"][s]["verdict"]["learned"] == "helps" for s in SETS)
    res["answer"] = ("KV sharing helps cross-task understanding" if nh >= 2 else "no") + f" (learned helps on {nh} of 3)"
    # descriptive: logged eval losses; the C3 screen
    lg = {m: {c: logged(d, c) for c in SAVES} for m, d in RUNS.items()}
    for m in ("K42", "K43", "KR42", "KR43"):
        j = OUT / "units" / f"{m}_3300.json"
        if j.exists():
            rd = json.loads(j.read_text())["run_dir"]
            lg[m] = {c: logged(rd, c) for c in SAVES}
    res["logged"] = lg
    try:
        tasks = ("ben", "pastis", "cloudsen12", "kurosiwo")
        pool = {m: float(np.mean([lg[m][3300][t] for t in tasks])) for m in ("A42", "A43", "U2", "K42", "K43")}
        sgl = {m: lg[m][3300]["single"] for m in ("A42", "A43", "U2", "K42", "K43")}
        gp, gs = abs(pool["A42"] - pool["A43"]), abs(sgl["A42"] - sgl["A43"])
        res["c3_screen"] = {"pooled_task": pool, "single": sgl, "gap_pooled": gp, "gap_single": gs,
                            "pass": all(pool[k] < pool["U2"] - gp and sgl[k] < sgl["U2"] - gs for k in ("K42", "K43"))}
    except (KeyError, TypeError) as err:
        res["c3_screen"] = {"not read": repr(err)}
    dep = {}
    for f in sorted((OUT / "units").glob("*.json")):
        j = json.loads(f.read_text())
        if "K8" in j:
            continue
        dep[f.stem] = {s: {"query": v["query_depth_share"], "source": v["source_depth_share"]} for s, v in j["sets"].items()}
    res["depth_shares"] = dep
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    L = ["# M-A4d read", "", f"Answer: **{res['answer']}**. R43 {have_r43}, KR43 {have_kr43}.", "",
         "| task | save | gap A | gap R | ΔK42 [CI] | ΔK43 [CI] | ΔKR42 [CI] | learned | random | routing |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    for s in SETS:
        for c in SAVES:
            e, v = res["sets"][s]["saves"][str(c)], res["sets"][s]["verdict"]
            gr = f"{e['gap_R']:.4f}" if e["gap_R"] is not None else "—"
            L.append(f"| {s} | {c} | {e['gap_A']:.4f} | {gr} | {f3(e['dK42'])} | {f3(e['dK43'])} | {f3(e['dKR42'])} | "
                     f"{v['learned']} | {v['random']} | {v['routing']} |")
    L += ["", f"C3 screen: {json.dumps(res['c3_screen'])}", ""]
    (OUT / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=list(MODELS), required=True)
    r.add_argument("--ckpt", type=int, choices=(1980, 3300), required=True)
    r.add_argument("--run-dir", default=None)
    r.add_argument("--sets", default=None)
    r.add_argument("--check", action="store_true", help="gate K8 (A42 only)")
    sub.add_parser("read")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
