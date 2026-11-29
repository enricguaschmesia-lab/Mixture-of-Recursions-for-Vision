#!/usr/bin/env python
"""A2 Step 7.0j3's read (docs/plans/a2_segmentation.md, Step 7, "7.0j3, the 196 x 4,375 map on CloudSen12"; the rule
pre-registered 2026-11-28 before any of its numbers). `.venv`, CPU; the scored maps, step45_kcurve.py's curve and
step70i_c12_votes.py's per-tile vote counts.

    python eo/experiments/segmentation/step70j3_read.py --cell <C196 run> [--out <dir>]

  validity  C196's records (the plateau record agrees, Z8 by the precision rule, Z9, the maps from the kept save, R0's
            base by hash); K = 40's first 8 samples = K = 8's; every vote count's plain vote = the scorer's matrices;
  measures  K = 8 plain, K = 8 corrected, K = 40 plain, K = 40 corrected (the full stack): paired over the 535 val tiles
            (1,000 resamples, seed 0), called by CloudSen12's ablation bar: gains iff Delta >= 1.0 and lower end > 0,
            costs on the mirror, else level;
  (i)       C196 - R0 (seed 42) on all four; the primary call is the full stack;
  (ii)      C196 - the 784 arm (seed 42) at K = 8, plain and corrected;
  (iii)     matched generation: C196 at K = 40 - the 784 arm at K = 8, plain and corrected;
  beside    ceilings, per class, the vote curve, the plateau and kept saves, generation seconds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70i_c12_read as C                        # noqa: E402
from step41_read import z8_of                       # noqa: E402
from step52_read import scored                      # noqa: E402
from step53_verdict import iou_per_class, miou      # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/step70j3")
GEN = OUT / "gen"
VOTES = OUT / "c12_votes"
RUNS = Path("/data/enric/runs/pretrain/a2_seg")
R0_BASE_SHA = "6ed2e0cd8b7da5538f4823746c4c417e297ed530ccfee13b621c350d29fbb009"
BAR = 1.0
TASK = "cloudsen12"
R0 = {"run": "r0c12s52_s42_20261122_190655", "k8": Path("/data/enric/reports/a2_seg/step52/gen"),
      "k40": Path("/data/enric/reports/a2_seg/step45/gen"), "votes": C.VOTES}
G784 = {"run": "g784cs45_s42_20261124_114054", "k8": Path("/data/enric/reports/a2_seg/step45/gen"), "k40": None,
        "votes": VOTES}


def dirs_of(ref: dict, prec: str) -> Optional[dict]:
    """An arm's map directories at one precision (the pair's, Step 5.2's rule): K = 8, K = 40 (bf16 only) and its vote
    counts. At fp32: R0's fp32 K = 8 maps with their counts in step70j3/c12_votes/<run>_fp32 (decoded by the runner);
    the 784 arm has no fp32 maps, so it is a hole; K = 40 exists at bf16 only."""
    run = ref["run"]
    if prec == "bf16":
        return {"name": run, "k8": ref["k8"] / run / "full_k8",
                "k40": ref["k40"] / run / "full_k40" if ref["k40"] is not None else None, "votes": ref["votes"] / run}
    if (ref["k8"] / f"{run}_fp32" / "full_k8" / "per_patch_cm.npy").exists():
        # the amendment Enric approved (2026-11-28): K = 40 at fp32 for C196 and R0 seed 42, pulled under step70j3/gen,
        # its counts (K = 40 and its first 8) in c12_votes/<run>_fp32_k40; without it, K = 8 only, counts <run>_fp32
        k40 = GEN / f"{run}_fp32" / "full_k40"
        vk = VOTES / f"{run}_fp32_k40"
        if (k40 / "per_patch_cm.npy").exists() and (vk / "votes.json").exists():
            return {"name": f"{run}_fp32", "k8": ref["k8"] / f"{run}_fp32" / "full_k8", "k40": k40, "votes": vk}
        return {"name": f"{run}_fp32", "k8": ref["k8"] / f"{run}_fp32" / "full_k8", "k40": None,
                "votes": VOTES / f"{run}_fp32"}
    return None
MEASURES = ("k8_plain", "k8_corrected", "k40_plain", "k40_corrected")
CLASSES = ("clear", "thick cloud", "thin cloud", "cloud shadow")


# ---------------------------------------------------------------- the rules (pure; the gate tests them)
def call(p: Optional[dict], bar: float = BAR) -> str:
    if p is None or "delta" not in p:
        return "hole"
    if p["delta"] >= bar and p["lo95"] > 0:
        return "gains"
    if p["delta"] <= -bar and p["hi95"] < 0:
        return "costs"
    return "level"


def meaning(primary: str) -> str:
    return {"level": "level at the full stack: the small codebook neither helps nor costs on CloudSen12's row",
            "costs": "costs at the full stack: its lower ceiling binds on CloudSen12",
            "gains": "gains at the full stack: the learnability edge shows on CloudSen12 too",
            "hole": "not read"}[primary]


# ---------------------------------------------------------------- the read
def labels_for(tiles: list) -> np.ndarray:
    from eo.maps import sets
    lab, ids = sets.load(TASK, "val")
    where = {str(i): n for n, i in enumerate(ids)}
    return np.asarray(lab[[where[str(s)] for s in tiles]])


def corrected(counts: np.ndarray, labels: np.ndarray, prior: dict, half: dict, tiles: list) -> dict:
    cms = {a: C.cms_of(counts, labels, C.weights(prior, a)) for a in C.ALPHAS}
    h = np.asarray([half[str(s)] for s in tiles], dtype=np.int64)
    cf, chosen = C.cross_fit(cms, h, C.IGNORE)
    return {"plain_cms": cms[0.0], "cf": cf, "alphas": {str(k): v for k, v in chosen.items()},
            "by_alpha": {str(a): miou(c.sum(0), C.IGNORE) * 100 for a, c in cms.items()}}


def arm_read(dd: dict, prior: dict, half: dict, why: list, name: str) -> dict:
    """One arm's four measures' per-tile matrices (None where absent), with the counts-vs-scorer checks. `dd` is
    dirs_of()'s: the K = 8 and K = 40 map directories and the vote-count directory at the read's precision."""
    out = {"run": dd["name"]}
    k8 = dd["k8"]
    out["k8_plain"] = np.load(k8 / "per_patch_cm.npy")
    out["k8_seconds"] = json.loads((k8 / "record.json").read_text()).get("seconds")
    out["views"] = json.loads((k8 / "record.json").read_text())["views"]
    vd = dd["votes"]
    meta = json.loads((vd / "votes.json").read_text())
    tiles = meta["tiles"]
    labels = labels_for(tiles)
    out["tiles"] = tiles
    c8 = corrected(np.load(vd / "counts_k8.npy", mmap_mode="r"), labels, prior, half, tiles)
    if not np.array_equal(c8["plain_cms"], out["k8_plain"]):
        why.append(f"{name}: the plain vote of its K = 8 counts differs from its scored K = 8 matrices")
    out["k8_corrected"], out["alphas_k8"] = c8["cf"], c8["alphas"]
    out["k40_plain"] = out["k40_corrected"] = None
    if dd["k40"] is not None and (dd["k40"] / "per_patch_cm.npy").exists():
        k40 = dd["k40"]
        out["k40_plain"] = np.load(k40 / "per_patch_cm.npy")
        out["k40_seconds"] = json.loads((k40 / "record.json").read_text()).get("seconds")
        eq = json.loads((k40 / "k8_equals_full_k8.json").read_text())
        if not eq.get("all_equal"):
            why.append(f"{name}: K = 40's first 8 samples differ from the K = 8 run's")
        c40 = corrected(np.load(vd / f"counts_k{meta['K']}.npy", mmap_mode="r"), labels, prior, half, tiles)
        if not np.array_equal(c40["plain_cms"], out["k40_plain"]):
            why.append(f"{name}: the plain vote of its K = 40 counts differs from its scored K = 40 matrices")
        out["k40_corrected"], out["alphas_k40"] = c40["cf"], c40["alphas"]
        out["curve"] = {k: json.loads((k40 / k / "score.json").read_text())["result"]["mIoU"] * 100
                        for k in ("k8", "k16", "k24", "k32", "k40") if (k40 / k / "score.json").exists()}
    return out


def cell_validity(run: str, why: list) -> dict:
    d, g = RUNS / run, GEN / run
    sel = json.loads((d / "select41.json").read_text())
    r = {"selected": sel["selected"], "plateau": sel.get("plateau_stop"), "z8_bf16": z8_of(g, "bf16"),
         "z8_fp32": z8_of(g, "fp32")}
    if not (sel.get("plateau_stop") or {}).get("agrees", True):
        why.append("C196: the plateau record disagrees with the curve")
    prec = "bf16" if (r["z8_bf16"] and r["z8_bf16"]["pass"]) else "fp32"
    r["precision"] = prec
    if prec != "bf16" and not (r["z8_fp32"] and (r["z8_fp32"]["pass"] or
                                                r["z8_fp32"]["max_abs_logit_diff"] * 1000 <= r["z8_fp32"]["control_abs"])):
        why.append("C196: Z8 fails at bf16, and at fp32 by the gate's rule and by Step 5.2's 1,000x rule")
    gp = g if prec == "bf16" else GEN / f"{run}_fp32"
    x = {k: scored(gp / sub, TASK) for k, sub in (("k8", "full_k8"), ("k1", "full_k8/k1"), ("prior", "prior_k1"),
                                                 ("wrong", "wrong_k1"))}
    if x["k8"] is None:
        why.append(f"C196: K = 8 maps at {prec} missing")
    elif not str(x["k8"].get("checkpoint", "")).endswith(sel["selected"]["checkpoint"]):
        why.append(f"C196: K = 8 maps from {x['k8'].get('checkpoint')}, not the kept {sel['selected']['checkpoint']}")
    if all(x.get(k) for k in ("k1", "prior", "wrong")):
        own, pr, wr = x["k1"]["mIoU"], x["prior"]["mIoU"], x["wrong"]["mIoU"]
        r["z9"] = {"pass": bool(pr < own and wr < own), "own_k1": own, "prior": pr, "wrong": wr,
                   "functional": bool(abs(wr - pr) < abs(wr - own))}
        if not r["z9"]["pass"]:
            why.append("C196: Z9: prior or wrong not below the own maps")
    else:
        why.append("C196: Z9's maps missing")
    fi = d / "finetune_init.json"
    if not fi.is_file() or json.loads(fi.read_text()).get("weights_sha256") != R0_BASE_SHA:
        why.append("C196: finetune_init.json does not name R0's base")
    st = json.loads((d / "trainer_state.json").read_text()) if (d / "trainer_state.json").exists() else {}
    r["eval_curve"] = [(round(h["epoch"]), h["eval_loss"]) for h in st.get("log_history", []) if "eval_loss" in h]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="C196's run id")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    prior = json.loads(C.PRIOR.read_text())
    half = json.loads(C.HALVES.read_text())["half"]
    res = {"rule": "A2 plan, Step 7, 7.0j3 (pre-registered 2026-11-28)", "cell": a.cell, "bar": BAR,
           "references": {"r0": R0["run"], "784": G784["run"]}}
    why = []
    try:
        res["c196"] = cell_validity(a.cell, why)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        why.append(f"C196 records: {type(e).__name__}: {e}")
    prec = res.get("c196", {}).get("precision", "bf16")
    res["precision"] = prec
    A = {}
    for name, ref in (("C196", {"run": a.cell, "k8": GEN, "k40": GEN, "votes": VOTES}), ("R0", R0), ("784", G784)):
        dd = dirs_of(ref, prec)
        if dd is None:
            A[name] = None                       # the 784 arm at fp32: no maps, its measures are holes
            continue
        try:
            A[name] = arm_read(dd, prior, half, why, name)
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            why.append(f"{name}: {type(e).__name__}: {e}")
            A[name] = None
    n = {k: len(v["tiles"]) for k, v in A.items() if v}
    if A.get("C196") and A.get("R0"):
        if A["C196"]["tiles"] != A["R0"]["tiles"][:n["C196"]] or (A.get("784") and A["784"]["tiles"] != A["R0"]["tiles"]):
            why.append("the arms' tiles differ in order")
        if n["C196"] != 535:
            why.append(f"C196 covers {n['C196']} tiles, not 535 (a smoke)")
    res["valid"], res["why"] = not why, why

    def cut(x, k):
        return None if x is None else x[:k]
    m = n.get("C196", 0)
    get = lambda arm, meas: cut(A[arm][meas], m) if A.get(arm) else None              # noqa: E731
    pair = lambda x, y: C.pair_task(x, y, C.IGNORE) if x is not None and y is not None else None   # noqa: E731
    P = {"i_c196_minus_r0": {k: pair(get("C196", k), get("R0", k)) for k in MEASURES},
         "ii_c196_minus_784": {k: pair(get("C196", k), get("784", k)) for k in ("k8_plain", "k8_corrected")},
         "iii_c196_k40_minus_784_k8": {"plain": pair(get("C196", "k40_plain"), get("784", "k8_plain")),
                                       "corrected": pair(get("C196", "k40_corrected"), get("784", "k8_corrected"))}}
    res["pairs"] = P
    res["calls"] = {grp: {k: call(p) for k, p in d.items()} for grp, d in P.items()}
    prim = res["calls"]["i_c196_minus_r0"]["k40_corrected"]
    k40_read = bool(A.get("C196") and A["C196"].get("k40_corrected") is not None)
    res["primary"] = {"measure": "K = 40 corrected (the full stack), C196 - R0, at " + prec +
                      ("" if k40_read else ": not read (no K = 40 at this precision)"),
                      "call": prim if res["valid"] else "not read",
                      "meaning": meaning(prim) if res["valid"] else "not read"}
    res["mIoU"] = {arm: {k: (miou(v[k][:m].sum(0), C.IGNORE) * 100 if v and v.get(k) is not None else None)
                         for k in MEASURES} for arm, v in A.items()}
    res["alphas"] = {arm: {"k8": v.get("alphas_k8"), "k40": v.get("alphas_k40")} for arm, v in A.items() if v}
    res["curve"] = {arm: v.get("curve") for arm, v in A.items() if v}
    res["seconds"] = {arm: {"k8": v.get("k8_seconds"), "k40": v.get("k40_seconds")} for arm, v in A.items() if v}
    res["per_class"] = {arm: {k: (iou_per_class(v[k][:m].sum(0), C.IGNORE) * 100).tolist() for k in MEASURES
                              if v.get(k) is not None} for arm, v in A.items() if v}
    try:
        cj = json.loads((OUT / "ceiling" / "ceiling_cloudsen12_b4375_224" / "score.json").read_text())
        res["ceiling_c196_val_scorer"] = cj["result"]["mIoU"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        res["ceiling_c196_val_scorer"] = None
    res["ceilings_step1"] = {"C196": 0.9601, "R0": 0.9723, "784": 0.9882}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda p: f"{p['delta']:+.2f} [{p['lo95']:+.2f}, {p['hi95']:+.2f}]" if p else "-"   # noqa: E731
    v = lambda arm, k: f"{res['mIoU'][arm][k]:.2f}" if res["mIoU"].get(arm, {}).get(k) is not None else "-"   # noqa: E731
    L = ["# A2 Step 7.0j3 read: the 196 x 4,375 map on CloudSen12 (C196)", "", f"- C196 {a.cell}; R0 {R0['run']}; 784 {G784['run']}",
         f"- valid {res['valid']} {why}", "",
         "| measure | C196 | R0 (196 x 64,000) | 784 x 4,375 | (i) C196 - R0 | call | (ii) C196 - 784 | call |",
         "|---|---|---|---|---|---|---|---|"]
    for k in MEASURES:
        pi, pii = P["i_c196_minus_r0"][k], P["ii_c196_minus_784"].get(k)
        L.append(f"| {k} | {v('C196', k)} | {v('R0', k)} | {v('784', k)} | {f(pi)} | {call(pi)} | {f(pii)} | "
                 f"{call(pii) if k in P['ii_c196_minus_784'] else '-'} |")
    m3 = P["iii_c196_k40_minus_784_k8"]
    L += ["", f"- **primary (the full stack, C196 - R0):** {res['primary']['call']}: {res['primary']['meaning']}",
          f"- (iii) matched generation, C196 K40 - 784 K8: plain {f(m3['plain'])} {call(m3['plain'])}; corrected "
          f"{f(m3['corrected'])} {call(m3['corrected'])}",
          f"- alphas {res['alphas']}", f"- vote curves {res['curve']}", f"- generation seconds {res['seconds']}",
          f"- ceiling of C196's true tokens on val through the scorer: {res['ceiling_c196_val_scorer']}"]
    pc = res["per_class"]
    L += ["", "| class | " + " | ".join(f"{arm} {k}" for arm in pc for k in pc[arm]) + " |",
          "|---|" + "---|" * sum(len(x) for x in pc.values())]
    for c, cname in enumerate(CLASSES):
        L.append(f"| {cname} | " + " | ".join(f"{pc[arm][k][c]:.1f}" for arm in pc for k in pc[arm]) + " |")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
