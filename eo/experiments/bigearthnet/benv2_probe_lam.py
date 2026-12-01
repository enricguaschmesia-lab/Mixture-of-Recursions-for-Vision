#!/usr/bin/env python
"""A4 Step 6b, beside the rule: the probe's regularization grid extended below its pre-registered edge (`.venv`).

Written 2026-12-01 after Step 6b's read, so it decides nothing. The read (benv2_probe.py fit) chose the grid's
smallest lam, 1e-4, on both rows, while dev macro F1 was still rising steeply as lam fell (S2: 28.5, 42.4, 50.0, 58.5
at 1e-1 ... 1e-4). This reruns the same selection (same features, same dev split, same L-BFGS fit) over
LAMS_EXT = {1e-4, 1e-5, 1e-6, 1e-7, 0}, and reports how far the pre-registered verdict depends on the grid's edge.

    python eo/experiments/bigearthnet/benv2_probe_lam.py      # GTX Titan X (or CPU); writes step6b/lam_ext.{json,md}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benv2_probe as B  # noqa: E402  (the read's own functions, unchanged)

LAMS_EXT = (1e-4, 1e-5, 1e-6, 1e-7, 0.0)


def band(d: float) -> str:
    return "A" if d >= B.BAND else ("C" if d <= -B.BAND else "B")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and "GTX TITAN X" not in torch.cuda.get_device_name(0):
        sys.exit(f"refusing {torch.cuda.get_device_name(0)!r}")
    torch.backends.cuda.matmul.allow_tf32 = False
    read = json.loads((B.OUT / "read.json").read_text())
    final = read["final"]
    out = {"what": "beside Step 6b's rule, written after its read: lam grid extended below 1e-4", "lams": LAMS_EXT,
           "rule_read": {c: {"P": read["rows"][c]["P"], "delta": read["rows"][c]["delta"]} for c in B.CONDS},
           "rows": {}, "fork_commit": B.commit()}
    for c in B.CONDS:
        tr, va = ({k: v for k, v in np.load(B.OUT / "feats" / f"{c}_{r}.npz").items() if k != "meta"}
                  for r in ("train", "val"))
        ytr, yva = tr["y"], va["y"]
        perm = np.random.default_rng(B.DEV_SEED).permutation(len(ytr))
        dv, ft = np.sort(perm[:B.N_DEV]), np.sort(perm[B.N_DEV:])
        cands = []
        t0 = time.time()
        for li, layer in enumerate(B.LAYERS):
            for pool in B.POOLS:
                xtr, xva = tr[pool][:, li], va[pool][:, li]
                x_ft, x_dv = B.standardize(xtr[ft], xtr[dv])
                devs = {}
                for lam in LAMS_EXT:
                    W, b = B.fit_logreg(x_ft, ytr[ft], lam, dev)
                    devs[lam] = B.f1(ytr[dv], B.scores(W, b, x_dv, dev))
                lam = max(LAMS_EXT, key=lambda l_: devs[l_])
                x_all, x_val = B.standardize(xtr, xva)
                W, b = B.fit_logreg(x_all, ytr, lam, dev)
                cands.append({"layer": layer, "pool": pool, "dev": {str(k): v for k, v in devs.items()}, "lam": lam,
                              "dev_best": devs[lam], "val": B.f1(yva, B.scores(W, b, x_val, dev))})
                B.log(f"{c} layer {layer:2d} {pool:4s}: dev {devs[lam]:.2f} (lam {lam:g})  val {cands[-1]['val']:.2f}")
        sel = max(cands, key=lambda d: d["dev_best"])
        P = sel["val"]
        out["rows"][c] = {"selected": {k: sel[k] for k in ("layer", "pool", "lam", "dev_best")}, "P": P,
                          "delta": P - final[c], "band": band(P - final[c]),
                          "candidates": cands, "seconds": time.time() - t0}
        B.log(f"{c}: P {P:.2f} (layer {sel['layer']}, {sel['pool']}, lam {sel['lam']:g}); delta {P - final[c]:+.2f}")
    out.update(B.verdict({c: out["rows"][c]["delta"] for c in B.CONDS}))
    (B.OUT / "lam_ext.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    md = ["# BEN v2, Step 6b beside the rule: the lam grid extended below 1e-4", "",
          "Written after the read; decides nothing. Same features, dev split and fit as the read.", "",
          "| Row | P, rule's grid | P, extended (layer, pooling, lam) | F | P - F | band |", "|---|---|---|---|---|---|"]
    for c in B.CONDS:
        r = out["rows"][c]
        s = r["selected"]
        md.append(f"| {c} | {read['rows'][c]['P']:.2f} | {r['P']:.2f} ({s['layer']}, {s['pool']}, {s['lam']:g}) | "
                  f"{final[c]:.2f} | {r['delta']:+.2f} | {r['band']} |")
    md += ["", f"Bands on the extended grid: {out['bands']} ({out['verdict']})."]
    (B.OUT / "lam_ext.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
