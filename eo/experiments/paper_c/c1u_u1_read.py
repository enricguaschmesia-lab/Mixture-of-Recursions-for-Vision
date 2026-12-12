#!/usr/bin/env python
"""Paper C Thread 1, C1.U, U1's read: is the base trained with LULC in the universal map tokenizer (U) no worse than
the original B10cL-tr-x10-NC on the modalities the two share? (`.venv`, CPU.)

Both final checkpoints (stage 2, step 33,000) are scored by eo/scripts/eval_checkpoint.py --precision fp32
--skip-target-last, one after the other on one Kuma mig24gb slice (Kuma job c1u_read.sbatch): the original with
arm_b10cltrxnc_vanilla (token set `clean`), U with arm_b10cltrxncu_vanilla (`clean_lulcmap`). The two token sets differ
in LULC only, so the passes are paired on the other image tokens.

Rule (written 12 Dec 2026, 11:42, before any fp32 number; docs plan paper_c_thread1.md, "U1's read: the rule"):
  Gates, before the comparison is read:
    G1  the original's Kuma pass reproduces its stored Titan X pass (arm_eval/b10cltrxnc_fp32/checkpoint-33000): the
        same label and modality arrays, and E1 within 1e-5 of the stored one;
    G2  the two Kuma passes score the same tokens outside LULC: identical modality arrays and identical labels at every
        non-LULC body position. Control: the same check with U's rows rolled by one must fail;
    G3  each pass's per-modality ce_batch_mean is within 0.02 nats of its run's logged (bf16) eval at 33,000.
  Measure: E1 over the non-LULC image tokens (S2L2A, S1GRD, S1RTC, DEM, NDVI), per row then pooled by tokens, U minus
  the original, with a 10,000-draw row bootstrap (as nc_init_compare.paired_endpoint); top-1 the same way, beside.
  PASS if the point difference is at most +0.0099 nats (the gap by which this base beat random init, 17 Nov).
  Per-modality differences and U's own LULC E1 are reported, never part of the rule.

    python eo/experiments/paper_c/c1u_u1_read.py --orig <dir> --u <dir> --stored <dir> --out <report.json>
(each dir holds metrics.json and tokens_router.npz)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LULC = 6                      # eo_vocab / eo_vocab_nc modality id (S2L2A 1 ... LULC 6)
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
MARGIN = 0.0099
G1_TOL, G3_TOL = 1e-5, 0.02


def load(d: Path):
    m = json.loads((d / "metrics.json").read_text())
    z = np.load(d / "tokens_router.npz")
    return m, {k: z[k] for k in ("ce", "correct", "label", "label_mod")}


def same_tokens(a, b) -> tuple[bool, int]:
    """G2: identical modality arrays, identical labels at every non-LULC body position."""
    if a["label_mod"].shape != b["label_mod"].shape or not np.array_equal(a["label_mod"], b["label_mod"]):
        return False, -1
    keep = (a["label_mod"] > 0) & (a["label_mod"] != LULC)
    n_diff = int((a["label"][keep] != b["label"][keep]).sum())
    return n_diff == 0, n_diff


def paired(u, o, mods, n_boot=10_000, seed=0):
    sel = np.isin(o["label_mod"], list(mods))
    n = sel.sum(1).astype(np.float64)
    out = {}
    for key, name in (("ce", "e1"), ("correct", "top1")):
        a = np.where(sel, u[key].astype(np.float64), 0).sum(1)
        b = np.where(sel, o[key].astype(np.float64), 0).sum(1)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(n), (n_boot, len(n)))
        boot = (a[idx] - b[idx]).sum(1) / n[idx].sum(1)
        out[name] = {"u": a.sum() / n.sum(), "orig": b.sum() / n.sum(), "delta": (a.sum() - b.sum()) / n.sum(),
                     "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
    out["n_rows"], out["n_tokens"] = int((n > 0).sum()), int(n.sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--u", type=Path, required=True)
    ap.add_argument("--stored", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    mo, o = load(a.orig)
    mu, u = load(a.u)
    ms, s = load(a.stored)
    for m, ts in ((mo, "clean"), (mu, "clean_lulcmap"), (ms, "clean")):
        assert m["precision"] == "fp32" and m["step"] == 33000 and m["token_set"] == ts, (m["arm_tag"], m["token_set"])
    assert mo["gpu"] == mu["gpu"], (mo["gpu"], mu["gpu"])
    rep = {"rule": __doc__.split("Rule")[1].split("    python")[0].strip(), "gpu": mo["gpu"],
           "inputs": {k: str(v) for k, v in vars(a).items()}, "gates": {}}

    e1 = lambda m: m["modes"]["router"]["ce_all_body_tokens"]
    g1_arrays = all(np.array_equal(o[k], s[k]) for k in ("label", "label_mod"))
    rep["gates"]["G1"] = {"pass": bool(g1_arrays and abs(e1(mo) - e1(ms)) <= G1_TOL), "arrays_equal": g1_arrays,
                          "e1_kuma": e1(mo), "e1_stored": e1(ms), "diff": e1(mo) - e1(ms)}
    ok, nd = same_tokens(o, u)
    rolled = {k: np.roll(v, 1, axis=0) for k, v in u.items()}
    c_ok, c_nd = same_tokens(o, rolled)
    rep["gates"]["G2"] = {"pass": bool(ok and not c_ok), "n_label_diff": nd,
                          "control_rolled": {"passes_check": c_ok, "n_label_diff": c_nd, "must_fail": True}}
    g3 = {}
    for tag, m in (("orig", mo), ("u", mu)):
        for mod, v in m["modes"]["router"]["per_modality"].items():
            d = v["ce_batch_mean"] - m["logged_eval"][f"eval_loss_{mod}"]
            g3[f"{tag}:{mod}"] = round(d, 5)
    rep["gates"]["G3"] = {"pass": all(abs(d) <= G3_TOL for d in g3.values()), "fp32_minus_logged": g3}
    gates = all(g["pass"] for g in rep["gates"].values())

    shared = [k for k in MODS if k != LULC]
    rep["measure"] = paired(u, o, shared)
    rep["per_modality"] = {MODS[k]: paired(u, o, [k], n_boot=2_000) for k in shared}
    lulc = u["label_mod"] == LULC
    rep["u_lulc_e1"] = float(u["ce"][lulc].astype(np.float64).mean())
    rep["u_e1_all"] = e1(mu)
    d = rep["measure"]["e1"]["delta"]
    rep["verdict"] = ("PASS" if d <= MARGIN else "FAIL") if gates else "GATES FAILED: not read"
    rep["margin"] = MARGIN
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))

    print(f"gates: " + ", ".join(f"{k} {'pass' if g['pass'] else 'FAIL'}" for k, g in rep["gates"].items()))
    print(f"  G1 E1 Kuma {e1(mo):.7f} vs stored {e1(ms):.7f} ({e1(mo) - e1(ms):+.2e}); arrays equal {g1_arrays}")
    print(f"  G2 non-LULC label diffs {nd}; rolled control passes the check: {c_ok} ({c_nd} diffs)")
    print(f"  G3 max |fp32 - logged| {max(abs(x) for x in g3.values()):.4f}")
    m = rep["measure"]
    print(f"E1 non-LULC ({m['n_tokens']:,} tokens, {m['n_rows']:,} rows): U {m['e1']['u']:.4f} vs orig "
          f"{m['e1']['orig']:.4f}: {m['e1']['delta']:+.4f} [{m['e1']['ci95'][0]:+.4f}, {m['e1']['ci95'][1]:+.4f}]")
    print(f"top-1 non-LULC: U {m['top1']['u']:.4%} vs orig {m['top1']['orig']:.4%}: {m['top1']['delta']:+.4%}")
    for k, v in rep["per_modality"].items():
        print(f"  {k:6s} {v['e1']['u']:.4f} vs {v['e1']['orig']:.4f}: {v['e1']['delta']:+.4f} "
              f"[{v['e1']['ci95'][0]:+.4f}, {v['e1']['ci95'][1]:+.4f}]")
    print(f"U's own LULC E1 {rep['u_lulc_e1']:.4f}; U's E1 over all its tokens {rep['u_e1_all']:.4f} (not compared)")
    print(f"verdict: {rep['verdict']} (margin +{MARGIN})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
