"""Meeting of 9 Dec 2026, takeaway 4 (DEM's depth across seeds): Q0b, DESCRIPTIVE, written 19:17 before its numbers.

From Read-1's E1 captures at checkpoint-3300 (as Q0). For DEM (input frame, the 196 image positions of each row):
 (1) per-code mean depth in A42 and in A43, and their agreement across codes: Spearman over codes seen >= 50 times in
     both, and the share of variance of each seed's depth explained by the OTHER seed's per-code table (cross-seed R^2);
 (2) position beyond code: out-of-sample R^2 (even rows fit, odd rows read) of block-centred depth on code alone, and on
     code + position (an additive fit: code means, then position means of the residual);
 (3) the same for LULC as a comparison. Null: R42.
Output: /data/enric/reports/paper_c/mor_meeting/q0/q0b_dem.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mor_meeting_q0_depth_patterns import blocks, load  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/mor_meeting/q0/q0b_dem.json")
SLOT = {"DEM": 2, "LULC": 4, "S2L2A": 0}


def per_code(depth, code, min_n=50):
    u, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    m = np.bincount(inv, weights=depth) / cnt
    return dict(zip(u[cnt >= min_n].tolist(), m[cnt >= min_n].tolist())), dict(zip(u.tolist(), cnt.tolist()))


def fit_means(y, k):
    u, inv = np.unique(k, return_inverse=True)
    return u, np.bincount(inv, weights=y) / np.bincount(inv)


def predict(u, m, k):
    pos = np.clip(np.searchsorted(u, k), 0, len(u) - 1)
    return np.where(u[pos] == k, m[pos], 0.0)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / (y ** 2).sum())


def main():
    res = {}
    for prec in ("fp32", "fp16"):
        res[prec] = {}
        b = {r: blocks(load(r, prec), "input") for r in ("A42", "A43", "R42")}
        for name, s in SLOT.items():
            out = {}
            tabs = {}
            for r in ("A42", "A43", "R42"):
                d = b[r]["depth"][:, s].astype(float)
                c = b[r]["label"][:, s].astype(np.int64)       # input frame: label = the NEXT token's code
                # the input token's own code: the label of the previous position; for patch 0 it is BO (skip)
                code_in = np.concatenate([np.full((c.shape[0], 1), -1), c[:, :-1]], axis=1)
                tabs[r] = per_code(d.ravel(), code_in.ravel())[0]
                yc = d - d.mean(1, keepdims=True)
                pos = np.broadcast_to(np.arange(196), yc.shape)
                tr, te = slice(0, None, 2), slice(1, None, 2)
                u, m = fit_means(yc[tr].ravel(), code_in[tr].ravel())
                p_code_tr = predict(u, m, code_in[tr].ravel())
                p_code_te = predict(u, m, code_in[te].ravel())
                up, mp = fit_means(yc[tr].ravel() - p_code_tr, pos[tr].ravel())
                p_both = p_code_te + predict(up, mp, pos[te].ravel())
                upo, mpo = fit_means(yc[tr].ravel(), pos[tr].ravel())
                out[r] = {"mean": float(d.mean()), "r2_code": r2(yc[te].ravel(), p_code_te),
                          "r2_code_plus_position": r2(yc[te].ravel(), p_both),
                          "r2_position_alone": r2(yc[te].ravel(), predict(upo, mpo, pos[te].ravel())),
                          "n_codes_ge50": len(tabs[r])}
            common = sorted(set(tabs["A42"]) & set(tabs["A43"]))
            from scipy.stats import spearmanr
            a = np.array([tabs["A42"][k] for k in common])
            bb = np.array([tabs["A43"][k] for k in common])
            out["codes_common"] = len(common)
            out["spearman_codes_A42_A43"] = float(spearmanr(a, bb).correlation) if len(common) > 2 else None
            rr = np.array([tabs["R42"].get(k, np.nan) for k in common])
            ok = np.isfinite(rr)
            out["spearman_codes_A42_R42"] = float(spearmanr(a[ok], rr[ok]).correlation) if ok.sum() > 2 else None
            res[prec][name] = out
            print(prec, name, json.dumps(out), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
