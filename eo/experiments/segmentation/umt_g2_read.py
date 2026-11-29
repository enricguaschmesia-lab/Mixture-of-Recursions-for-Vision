#!/usr/bin/env python
"""A2 universal map tokenizer, G2's read (docs/plans/a2_universal_map_tokenizer.md, "G2", pre-registered 2026-11-29
before any of its numbers): a KuroSiwo row on b4375_224, a tokenizer that never saw a KuroSiwo map. `a2seg`, the GTX
Titan X (decoding for the vote counts); the scored maps (step52_score.py, step45_kcurve.py) and the cell's records.

    python eo/experiments/segmentation/umt_g2_read.py fix                       # the class prior and the val halves
    python eo/experiments/segmentation/umt_g2_read.py --cell <ksg2 run> [--expect-gpu "GTX TITAN X"]

  fix       KuroSiwo's class prior (the class shares of the 4,000 training masks) and two fixed halves of the 1,000 val
            samples (a seeded permutation), written once, before any generated KuroSiwo map exists
  validity  the selected save and its plateau record; Z8 by the precision rule (bf16 if it passes there, else fp32 by the
            gate's rule); the maps from the kept save; Z9 (prior and wrong below the own K = 1); finetune_init.json names
            R0's base; K = 40's first 8 samples = K = 8's; each vote count's plain vote = the scorer's matrices
  measures  K = 8 plain (the row's primary) and corrected; K = 40 plain and corrected (the full stack) when K = 40 ran;
            corrected = 7.0i's frequency-corrected vote, alpha cross-fitted over the fixed halves on (0, .25, .5, .75, 1),
            with the fixed prior; mIoU with a bootstrap interval over the 1,000 samples (1,000 resamples, seed 0), per class
  against   (i) the tokenizer's val ceiling 0.9678 and its per-class ceilings (U3); (ii) the target 66.4 (TerraMind-L's
            68.4 - 2 on GEO-Bench-2's test split; ours is val: indicative); (iii) prior and wrong
  rule      the tokenizer binds iff (100 - ceiling) >= 0.25 (100 - generated), in the mIoU or in any class's IoU, at the
            full stack (K = 40 corrected; K = 8 corrected if K = 40 did not run)
  beside    Q1 (log10 training tokens per used code) of KuroSiwo's training maps against U0's PASTIS and CloudSen12
            values for b4375_224; the vote curve; the eval-CE curve; generation seconds
Output: /data/enric/reports/a2_seg/umt/g2/{read.json, read.md, class_prior_kurosiwo.json, halves_kurosiwo.json, votes/}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70i_c12_read as C                         # noqa: E402  (4 classes, nothing ignored: KuroSiwo's case too)
from step41_read import z8_of                        # noqa: E402
from step53_verdict import iou_per_class, miou       # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/umt/g2")
GEN = OUT / "gen"
VOTES = OUT / "votes"
RUNS = Path("/data/enric/runs/pretrain/a2_seg")
PRIOR, HALVES = OUT / "class_prior_kurosiwo.json", OUT / "halves_kurosiwo.json"
U3 = Path("/data/enric/reports/a2_seg/umt/u3/read.json")
U0_STATS = Path("/data/enric/reports/a2_seg/umt/u0")
R0_BASE_SHA = "6ed2e0cd8b7da5538f4823746c4c417e297ed530ccfee13b621c350d29fbb009"
TASK, ARM, NAMES = "kurosiwo", "b4375_224", ("No Data", "No Water", "Permanent Water", "Flood")
TARGET, TERRAMIND_L = 66.4, 68.4
QUARTER = 0.25
N_BOOT, BOOT_SEED, HALF_SEED = 1000, 0, 20261129
assert C.N_CLASSES == 4 and C.IGNORE is None


def cmd_fix() -> None:
    """The class prior and the val halves, once; refused if any G2 map exists already."""
    from eo.geobench import sources as S
    if PRIOR.exists() and HALVES.exists():
        print(f"{PRIOR} and {HALVES} exist: fixed already", flush=True)
        return
    if GEN.exists() and any(GEN.iterdir()):
        raise SystemExit(f"{GEN} holds generated maps: the prior and halves must be fixed before any of them")
    OUT.mkdir(parents=True, exist_ok=True)
    t = S.kurosiwo_table()
    hist = np.zeros(4, np.int64)
    for i in t[t.split == "train"].idx.values:
        hist += np.bincount(S.kurosiwo_sample(int(i))["mask"].ravel(), minlength=4)[:4]
    share = hist / hist.sum()
    PRIOR.write_text(json.dumps({"task": TASK, "source": "the 4,000 KuroSiwo training masks (all pixels)",
                                 "class_index": {n: i for i, n in enumerate(NAMES)},
                                 "share": {n: float(share[i]) for i, n in enumerate(NAMES)},
                                 "pixels": {n: int(hist[i]) for i, n in enumerate(NAMES)}}, indent=1))
    val = t[t.split == "val"].idx.values
    perm = np.random.default_rng(HALF_SEED).permutation(len(val))
    half = {str(int(val[j])): int(k >= len(val) // 2) for k, j in enumerate(perm)}
    HALVES.write_text(json.dumps({"task": TASK, "seed": HALF_SEED, "rule": "a seeded permutation of the 1,000 val "
                                  "samples; the first 500 are half 0", "half": half}, indent=1))
    print(json.dumps({"share": {n: round(float(share[i]), 5) for i, n in enumerate(NAMES)},
                      "halves": [sum(v == 0 for v in half.values()), sum(v == 1 for v in half.values())]}), flush=True)


def scored(d: Path):
    if not ((d / "score.json").exists() and (d / "per_patch_cm.npy").exists()):
        return None
    s = json.loads((d / "score.json").read_text())
    cm = np.load(d / "per_patch_cm.npy")
    m = float(s["result"]["mIoU"])
    if abs(miou(cm.sum(0), None) - m) > 1e-12:
        raise RuntimeError(f"{d}: per-sample matrices do not sum to the scored mIoU")
    out = {"mIoU": m, "K": int(s["K"]), "samples": int(cm.shape[0]), "cm": cm}
    if (d / "record.json").exists():
        r = json.loads((d / "record.json").read_text())
        out.update({"checkpoint": r.get("checkpoint"), "precision": r.get("precision"), "seconds": r.get("seconds"),
                    "views": r.get("views")})
    return out


def counts_of(gdir: Path, out: Path, K: int, dev: str) -> np.ndarray:
    """(N, 4, 224, 224) uint8 votes of a K-sample run, each sample decoded by the scorer's own path (eo.eval.seg.score,
    return_pred). Cached in out/counts_k<K>.npy."""
    f = out / f"counts_k{K}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    from eo.data import seg_dataset as SD
    from eo.eval import seg as SEG
    from eo.maps import frozen
    rec = json.loads((gdir / "record.json").read_text())
    codes = np.load(gdir / "codes.npy", mmap_mode="r")
    assert codes.shape[1] >= K, (codes.shape, K)
    ds = SD.SegDataset(SD.SegSpec(rec["task"], rec["arm"], rec["frames"], rec["split"]))
    views = ds.views.set_index("view").loc[rec["views"]].reset_index()
    tok = frozen.load(rec["arm"], dev)
    counts = None
    for j in range(K):
        pr = SEG.score(TASK, rec["arm"], np.ascontiguousarray(codes[:, j:j + 1]), views, device=dev, tok=tok,
                       return_pred=True)["pred"]
        if counts is None:
            counts = np.zeros((pr.shape[0], 4) + pr.shape[1:], np.uint8)
        for c in range(4):
            counts[:, c] += (pr == c)
        print(f"  counts {gdir.name}: sample {j + 1}/{K}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(f, counts)
    return counts


def plain_cms(counts: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return C.cms_of(counts, labels, np.ones(4))


def boot(cm: np.ndarray) -> tuple:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, cm.shape[0], size=(N_BOOT, cm.shape[0]))
    v = np.array([miou(cm[i].sum(0), None) for i in idx]) * 100
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def measure(cm: np.ndarray) -> dict:
    lo, hi = boot(cm)
    return {"mIoU": miou(cm.sum(0), None) * 100, "lo95": lo, "hi95": hi,
            "per_class": [float(x) * 100 for x in iou_per_class(cm.sum(0), None)]}


def q1_kurosiwo() -> dict:
    """Q1 = log10(training tokens / codes used) of KuroSiwo's training maps (all 32,000 train views), beside U0's."""
    views = __import__("pandas").read_parquet("/data/enric/data/geobench2/kurosiwo/tok/views.parquet")
    tok = np.load(f"/data/enric/data/geobench2/kurosiwo/tok/MAP_{ARM}/tokens.npy", mmap_mode="r")
    t = np.asarray(tok[views.view.values[views.split == "train"]]).ravel()
    out = {"kurosiwo": {"tokens": int(t.size), "used": int(len(np.unique(t))),
                        "Q1": float(np.log10(t.size / len(np.unique(t))))}}
    for task in ("pastis", "cloudsen12"):
        f = U0_STATS / f"stats_{task}.json"
        if f.exists():
            j = json.loads(f.read_text())
            a = (j.get("arms") or j).get("S196") or (j.get("arms") or j).get(ARM)
            if isinstance(a, dict) and "Q1" in a:
                out[task] = {"Q1": a["Q1"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="read", choices=("read", "fix"))
    ap.add_argument("--cell")
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    if a.cmd == "fix":
        cmd_fix()
        return
    import torch
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    from eo.maps import sets
    run, why = a.cell, []
    prior, half = json.loads(PRIOR.read_text()), json.loads(HALVES.read_text())["half"]
    d, g = RUNS / run, GEN / run
    sel = json.loads((d / "select41.json").read_text())
    res = {"rule": "A2 universal map tokenizer plan, G2 (pre-registered 2026-11-29)", "cell": run, "gpu": gpu,
           "selected": sel["selected"], "plateau": sel.get("plateau_stop")}
    if not (sel.get("plateau_stop") or {}).get("agrees", True):
        why.append("the plateau record disagrees with the curve")
    z8b, z8f = z8_of(g, "bf16"), z8_of(g, "fp32")
    prec = "bf16" if (z8b and z8b["pass"]) else "fp32"
    res.update({"z8_bf16": z8b, "z8_fp32": z8f, "precision": prec})
    if prec != "bf16" and not (z8f and (z8f["pass"] or z8f["max_abs_logit_diff"] * 1000 <= z8f["control_abs"])):
        why.append("Z8 fails at bf16, and at fp32 by the gate's rule and by Step 5.2's 1,000x rule")
    gp = g if prec == "bf16" else GEN / f"{run}_fp32"
    x = {k: scored(gp / sub) for k, sub in (("k8", "full_k8"), ("k1", "full_k8/k1"), ("prior", "prior_k1"),
                                           ("wrong", "wrong_k1"), ("k40", "full_k40"))}
    if x["k8"] is None:
        raise SystemExit(f"K = 8 maps at {prec} missing under {gp}")
    if not str(x["k8"].get("checkpoint", "")).endswith(sel["selected"]["checkpoint"]):
        why.append(f"K = 8 maps from {x['k8'].get('checkpoint')}, not the kept {sel['selected']['checkpoint']}")
    if all(x.get(k) for k in ("k1", "prior", "wrong")):
        own, pr, wr = x["k1"]["mIoU"], x["prior"]["mIoU"], x["wrong"]["mIoU"]
        res["z9"] = {"pass": bool(pr < own and wr < own), "own_k1": own * 100, "prior": pr * 100, "wrong": wr * 100}
        if not res["z9"]["pass"]:
            why.append("Z9: prior or wrong not below the own maps")
    else:
        why.append("Z9's maps missing")
    fi = d / "finetune_init.json"
    if not fi.is_file() or json.loads(fi.read_text()).get("weights_sha256") != R0_BASE_SHA:
        why.append("finetune_init.json does not name R0's base")
    st = json.loads((d / "trainer_state.json").read_text()) if (d / "trainer_state.json").exists() else {}
    res["eval_curve"] = [(round(h["epoch"]), h["eval_loss"]) for h in st.get("log_history", []) if "eval_loss" in h]
    views = x["k8"]["views"]
    lab_all, ids = sets.load(TASK, "val")
    vtab = __import__("pandas").read_parquet("/data/enric/data/geobench2/kurosiwo/tok/views.parquet").set_index("view")
    samples = vtab.loc[views].sample_id.tolist()
    if sorted(samples) != sorted(int(i) for i in ids) or len(set(samples)) != len(samples):
        why.append("the maps' views are not the 1,000 val samples, one each")
    where = {int(i): n for n, i in enumerate(ids)}
    labels = np.asarray(lab_all[[where[int(s)] for s in samples]])
    h = np.asarray([half[str(int(s))] for s in samples], dtype=np.int64)

    M = {}
    c8 = counts_of(gp / "full_k8", VOTES / f"{run}{'' if prec == 'bf16' else '_fp32'}", 8, dev)
    p8 = plain_cms(c8, labels)
    if not np.array_equal(p8, x["k8"]["cm"]):
        why.append("the plain vote of the K = 8 counts differs from the scored K = 8 matrices")
    cms8 = {al: C.cms_of(c8, labels, C.weights(prior, al)) for al in C.ALPHAS}
    cf8, a8 = C.cross_fit(cms8, h, None)
    M["k8_plain"], M["k8_corrected"] = measure(x["k8"]["cm"]), measure(cf8)
    res["alphas"] = {"k8": {str(k): v for k, v in a8.items()}}
    if x["k40"] is not None:
        eq = json.loads((gp / "full_k40" / "k8_equals_full_k8.json").read_text())
        if not eq.get("all_equal"):
            why.append("K = 40's first 8 samples differ from the K = 8 run's")
        c40 = counts_of(gp / "full_k40", VOTES / f"{run}{'' if prec == 'bf16' else '_fp32'}", 40, dev)
        if not np.array_equal(plain_cms(c40, labels), x["k40"]["cm"]):
            why.append("the plain vote of the K = 40 counts differs from the scored K = 40 matrices")
        cms40 = {al: C.cms_of(c40, labels, C.weights(prior, al)) for al in C.ALPHAS}
        cf40, a40 = C.cross_fit(cms40, h, None)
        M["k40_plain"], M["k40_corrected"] = measure(x["k40"]["cm"]), measure(cf40)
        res["alphas"]["k40"] = {str(k): v for k, v in a40.items()}
        res["curve"] = {k: json.loads((gp / "full_k40" / k / "score.json").read_text())["result"]["mIoU"] * 100
                        for k in ("k8", "k16", "k24", "k32", "k40") if (gp / "full_k40" / k / "score.json").exists()}
    res["measures"] = M
    res["controls"] = {k: x[k]["mIoU"] * 100 for k in ("k1", "prior", "wrong") if x.get(k)}
    res["seconds"] = {k: x[k].get("seconds") for k in ("k8", "k40") if x.get(k)}

    u3 = json.loads(U3.read_text())["arms"][ARM]
    ceil = {"mIoU": u3["ceiling"] * 100, "per_class": [v * 100 for v in u3["per_class"]]}
    stack = "k40_corrected" if "k40_corrected" in M else "k8_corrected"
    gen = M[stack]
    tests = {"mIoU": (100 - ceil["mIoU"], 100 - gen["mIoU"])}
    for i, n in enumerate(NAMES):
        tests[n] = (100 - ceil["per_class"][i], 100 - gen["per_class"][i])
    binds = {k: bool(c >= QUARTER * e) for k, (c, e) in tests.items()}
    res["rule"] = {"read_at": stack, "ceiling": ceil, "generated": {"mIoU": gen["mIoU"], "per_class": gen["per_class"]},
                   "errors (ceiling, generated)": tests, "binds": binds, "tokenizer_binds": any(binds.values()),
                   "meaning": ("the tokenizer binds on KuroSiwo: its ceiling's error is at least a quarter of the "
                               "generated map's error in " + ", ".join(k for k, b in binds.items() if b))
                   if any(binds.values()) else
                   "the tokenizer does not bind: the gap to the ceiling is the decoder's (its learning, its inputs)"}
    res["target"] = {"target": TARGET, "terramind_l_test": TERRAMIND_L, "ours_val": gen["mIoU"],
                     "meets_on_val": bool(gen["mIoU"] >= TARGET), "note": "ours is val, the target test: indicative"}
    res["q1"] = q1_kurosiwo()
    res["valid"], res["why"] = not why, why
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=float))
    L = [f"# A2 universal map tokenizer, G2's read: KuroSiwo on b4375_224 (val, {prec})", "",
         f"- cell {run}; valid {res['valid']} {why}", "",
         "| measure | mIoU [95%] | " + " | ".join(NAMES) + " |", "|---|---|" + "---|" * len(NAMES)]
    for k, m in M.items():
        L.append(f"| {k} | {m['mIoU']:.2f} [{m['lo95']:.2f}, {m['hi95']:.2f}] | "
                 + " | ".join(f"{v:.1f}" for v in m["per_class"]) + " |")
    L.append(f"| ceiling (U3) | {ceil['mIoU']:.2f} | " + " | ".join(f"{v:.1f}" for v in ceil["per_class"]) + " |")
    L += ["", f"- **rule (at {stack}):** {res['rule']['meaning']}; per test (ceiling error, generated error): "
          + ", ".join(f"{k} ({c:.1f}, {e:.1f})" for k, (c, e) in tests.items()),
          f"- target {TARGET} (TerraMind-L {TERRAMIND_L} - 2, test): ours {gen['mIoU']:.2f} on val, indicative",
          f"- controls: own K = 1 {res['controls'].get('k1', float('nan')):.2f}, prior "
          f"{res['controls'].get('prior', float('nan')):.2f}, wrong {res['controls'].get('wrong', float('nan')):.2f}",
          f"- alphas {res['alphas']}; vote curve {res.get('curve')}; Q1 {res['q1']}",
          f"- selected {res['selected']}; Z8 bf16 {z8b and z8b['pass']}; generation seconds {res['seconds']}"]
    (OUT / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
