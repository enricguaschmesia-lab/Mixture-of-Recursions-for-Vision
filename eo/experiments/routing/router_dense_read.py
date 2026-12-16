#!/usr/bin/env python
"""router-dense (MoR router inputs, 2026-12-15): the in-training read of a dense_mx run from its depth_shares.jsonl,
measures M3-M6 of /data/enric/reports/paper_c/mor_router_inputs/notes/router-dense.md §3 (rule written 2026-12-15 18:50).
CPU, numpy only (plus eo.routing.mx_classes and eo.train.compute_target for the class key).

  M3 compute: the hard body mean (ct.hard_mean), time means over updates 1651-3300 and 2971-3300
  M4 fit: over a window, fit = mean(marginal_uniform - marginal) and v_route = mean(ce[exit 2] - ce_routed) on the explored
     positions, weighted by each update's n; 95% intervals by a block bootstrap over updates (blocks of 10, 10,000 draws)
  M5 table or token: pooled over the window, per body class: the exits' mean CE; the best per-class table at the run's
     own body mean depth on the explored positions (lambda by bisection on whole classes, one class split at the
     boundary); v_table and v_route on the body's explored positions; v_token = v_route - v_table (its 95% interval by
     M4's block bootstrap, the table held fixed); U1, the share of body
     positions (all, from the counts) at their class's majority depth
  M6 the router's per-slot mean depth against the table's, Spearman over the nine primary slots (description)

    python router_dense_read.py RUN_DIR_OR_DEPTH_SHARES [--window 2971 3300] [--out json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def load(path):
    p = Path(path)
    if p.is_dir():
        p = p / "depth_shares.jsonl"
    hdr, rows = None, {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "header" in r:
            hdr = hdr or r["header"]
        elif "step" in r:
            rows[int(r["step"])] = r          # a resume appends: the last line of a step wins
    return hdr, [rows[k] for k in sorted(rows)]


def window(rows, lo, hi):
    return [r for r in rows if lo <= r["step"] <= hi]


def m3(rows):
    out = {}
    for lo, hi in ((1651, 3300), (2971, 3300), (201, 400)):
        h = [r["ct"]["hard_mean"] for r in window(rows, lo, hi) if r.get("ct")]
        out[f"{lo}-{hi}"] = {"mean": float(np.mean(h)) if h else None, "n": len(h),
                            "max_abs_gap": float(np.max(np.abs(np.asarray(h) - 2.0))) if h else None,
                            "share_outside_0.10": float(np.mean(np.abs(np.asarray(h) - 2.0) > 0.10)) if h else None}
    return out


def block_boot(x, w, nb=10000, block=10, seed=0):
    """Weighted mean of x and its 95% interval by a block bootstrap over consecutive updates."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = float((x * w).sum() / w.sum())
    nblk = int(np.ceil(len(x) / block))
    idx = [np.arange(i * block, min((i + 1) * block, len(x))) for i in range(nblk)]
    rng = np.random.default_rng(seed)
    bs = np.empty(nb)
    for b in range(nb):
        pick = np.concatenate([idx[j] for j in rng.integers(0, nblk, nblk)])
        bs[b] = (x[pick] * w[pick]).sum() / w[pick].sum()
    return {"mean": m, "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))}


def m4(rows):
    d = [r["dense"] for r in rows if r.get("dense") and r["dense"].get("n", 0) > 0]
    n = [x["n"] for x in d]
    fit = block_boot([x["marginal_uniform"] - x["marginal"] for x in d], n)
    vr = block_boot([x["ce"][1] - x["ce_routed"] for x in d], n)
    best = block_boot([x["ce"][1] - x["ce_best"] for x in d], n)
    return {"fit": fit, "v_route_all": vr, "oracle_per_token_all": best, "updates": len(d),
            "ce_exits": [float(np.average([x["ce"][k] for x in d], weights=n)) for k in range(len(d[0]["ce"]))],
            "pi": [float(np.average([x["pi"][k] for x in d], weights=n)) for k in range(len(d[0]["pi"]))],
            "routed": [float(np.average([x["routed"][k] for x in d], weights=n)) for k in range(len(d[0]["routed"]))],
            "check_max": float(max(x["check"] for x in d))}


def pooled_by_class(rows, D=3):
    acc = {}
    for r in rows:
        for k, v in (r.get("dense") or {}).get("by_class", {}).items():
            a = np.asarray(v, float)
            acc[int(k)] = acc.get(int(k), 0) + a
    return acc


def best_table(n, ce, target):
    """Per class (n_k, mean exit CE ce[k, d]): the depth argmin_d ce + lam * d, with lam by bisection so that the
    n-weighted mean depth equals `target` (one class split at the boundary). Returns per-class depth shares (K, D)."""
    K, D = ce.shape
    dep = np.arange(1, D + 1)

    def assign(lam):
        a = np.zeros((K, D))
        a[np.arange(K), np.argmin(ce + lam * dep, axis=1)] = 1.0
        return a

    def mean_depth(a):
        return float((n[:, None] * a * dep).sum() / n.sum())
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean_depth(assign(mid)) > target:
            lo = mid
        else:
            hi = mid
    a_lo, a_hi = assign(lo), assign(hi)        # mean(a_lo) >= target >= mean(a_hi), differ in the boundary classes
    m_lo, m_hi = mean_depth(a_lo), mean_depth(a_hi)
    t = 0.0 if m_lo == m_hi else (m_lo - target) / (m_lo - m_hi)
    return (1 - t) * a_lo + t * a_hi, (lo + hi) / 2


def m5(hdr, rows, D=3):
    from eo.train import compute_target as CT
    classes = hdr["classes"]
    body = np.asarray(CT.body_classes(classes), bool)
    acc = pooled_by_class(rows, D)
    ks = [k for k in sorted(acc) if body[k] and acc[k][0] > 0]
    n = np.array([acc[k][0] for k in ks])
    ce = np.array([acc[k][1:1 + D] / acc[k][0] for k in ks])
    routed = np.array([acc[k][1 + D:1 + 2 * D] for k in ks])
    ce_routed = np.array([acc[k][1 + 2 * D] for k in ks]) if len(acc[ks[0]]) > 1 + 2 * D else None
    run_mean = float((routed * np.arange(1, D + 1)).sum() / routed.sum())
    tab, lam = best_table(n, ce, run_mean)
    v_table = float((n * (ce[:, 1] - (tab * ce).sum(1))).sum() / n.sum())
    v_route = float((n * ce[:, 1] - ce_routed).sum() / n.sum()) if ce_routed is not None else None
    # U1 over every body position (the counts), the window pooled
    cnt = np.sum([np.asarray(r["counts"], float) for r in rows], axis=0)
    cb = cnt[body]
    u1 = float(cb.max(1).sum() / cb.sum())
    # v_token's 95% interval (§3.6): per update, the routed exits against the pooled window's table (held fixed),
    # weighted by the update's explored body positions; block bootstrap over updates as M4's
    vt_x, vt_w = [], []
    if ce_routed is not None:
        for r in rows:
            bc = (r.get("dense") or {}).get("by_class", {})
            num = den = 0.0
            for i, k in enumerate(ks):
                a = bc.get(str(k))
                if a is None or a[0] <= 0:
                    continue
                a = np.asarray(a, float)
                num += float((tab[i] * a[1:1 + D]).sum() - a[1 + 2 * D])
                den += a[0]
            if den > 0:
                vt_x.append(num / den)
                vt_w.append(den)
    vt_boot = block_boot(vt_x, vt_w) if vt_x else None
    per = {classes[k]: {"n_explored": int(n[i]), "ce_exits": [round(float(x), 5) for x in ce[i]],
                        "table_depth": round(float((tab[i] * np.arange(1, D + 1)).sum()), 3),
                        "router_depth_explored": round(float((routed[i] * np.arange(1, D + 1)).sum() / routed[i].sum()), 3),
                        "router_depth_all": round(float((cnt[k] * np.arange(1, D + 1)).sum() / max(cnt[k].sum(), 1)), 3)}
           for i, k in enumerate(ks)}
    return {"run_body_mean_explored": run_mean, "lambda": lam, "v_table": v_table, "v_route": v_route,
            "v_token": None if v_route is None else v_route - v_table, "v_token_boot": vt_boot, "U1": u1,
            "table_signature": bool(u1 >= 0.95 or (v_route is not None and abs(v_route - v_table) < 0.002)),
            "per_class": per}


def m6(hdr, rows, per):
    from eo.routing import mx_classes as MX
    cells = MX.primary_cells()
    S, C = MX.STREAMS, MX.CLASSES
    cnt = np.sum([np.asarray(r["counts"], float) for r in rows], axis=0)
    out = {}
    for slot, cl in cells.items():
        names = [f"{S[s]}/{C[c]}" for s, c in cl]
        idx = [hdr["classes"].index(x) for x in names]
        c = cnt[idx].sum(0)
        tab = [per[x]["table_depth"] * per[x]["n_explored"] for x in names if x in per]
        nn = [per[x]["n_explored"] for x in names if x in per]
        out[slot] = {"router": float((c * np.arange(1, len(c) + 1)).sum() / c.sum()) if c.sum() else None,
                     "table": float(sum(tab) / sum(nn)) if nn else None}
    ok = [s for s in out if out[s]["router"] is not None and out[s]["table"] is not None]
    a = np.array([out[s]["router"] for s in ok]); b = np.array([out[s]["table"] for s in ok])
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    rho = float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(ok) > 2 and a.std() > 0 and b.std() > 0 else None
    return {"slots": out, "spearman": rho}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--window", nargs=2, type=int, default=[2971, 3300])
    ap.add_argument("--out")
    a = ap.parse_args()
    hdr, rows = load(a.run)
    w = window(rows, *a.window)
    res = {"rule": "notes/router-dense.md §3 (2026-12-15 18:50)", "run": str(a.run), "window": a.window,
           "updates": len(rows), "M3": m3(rows), "M4": m4(w)}
    res["M5"] = m5(hdr, w)
    res["M6"] = m6(hdr, w, res["M5"]["per_class"])
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
