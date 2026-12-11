#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 3, beside the read: are the new task samples worth as much as the stored ones?

C1.3 drew its 8 stored samples in bf16 on an A100; Step 3 drew its new ones in fp32 on a GTX Titan X. On CloudSen12 the gate
"new and stored samples are equally accurate" failed by a hair (10 Dec 2026, 18:31), so CloudSen12 is not read. This looks at
the task's own samples only. It never opens a LULC file and decides nothing (docs/plans/paper_c_consistency.md, 3.10).

  accuracy    each sample's pixel accuracy, averaged over units; new minus stored; and a permutation test: the samples'
              "new" and "stored" labels shuffled within each unit, PERM times.
  flag value  the vote of 4 stored samples is the prediction, its wrong side the error. Two scores by Step 3's regression, each
              on 8 samples: those 4 with the 4 other stored ones, and those 4 with 4 new ones. E = AUC(stored) - AUC(new), over
              DRAWS random draws of the fours, with Step 3's cross-fitting and bootstrap over units. Control: the 4 new samples
              of another unit must lose clearly.

    a2seg   python consistency_step3_own.py --task c12|p7         (CPU; imports consistency_step3.py from its own folder, or
                                                                  from CONSISTENCY_STEP3_DIR, the frozen tree)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("CONSISTENCY_STEP3_DIR", str(Path(__file__).resolve().parent)))
import consistency_step3 as C  # noqa: E402

PERM, DRAWS, BOOT, FOUR = 20_000, 10, 400, 4
_M: dict = {}


def accuracy(own, gt, valid, rng) -> dict:
    U, K = own.shape[:2]
    acc = np.array([[float((own[u][k] == gt[u])[valid[u]].mean()) for k in range(K)] for u in range(U)])
    new = np.arange(K) >= C.K_STORED

    def stat(lab):                                                     # (U, K) bool -> the mean over units of new - stored
        return float(((acc * lab).sum(1) / lab.sum(1) - (acc * ~lab).sum(1) / (~lab).sum(1)).mean())
    real = stat(np.broadcast_to(new, acc.shape))
    null = np.array([stat(rng.permuted(np.broadcast_to(new, acc.shape).copy(), axis=1)) for _ in range(PERM)])
    return {"per_sample": acc.mean(0).round(5).tolist(), "difference": real, "null_sd": float(null.std()),
            "p_two_sided": float((1 + (np.abs(null) >= abs(real)).sum()) / (1 + PERM)), "permutations": PERM}


def _boot(r):
    n = next(iter(_M.values()))[0][0].shape[0]
    w = (np.ones(n) if r < 0 else
         np.bincount(np.random.default_rng([C.SEED, 14, r]).integers(0, n, n), minlength=n).astype(float))
    H = C.halves(n)[:3]
    return [C.crossfit(m, w, H, start) for m, start in (_M[k] for k in sorted(_M))]


def flag_value(own, gt, valid, ts, n_classes, rng, procs) -> dict:
    U, K = own.shape[:2]
    der, gts = C.derange(U), ts[gt]
    for d in range(DRAWS):
        st = rng.permutation(C.K_STORED)
        a, b = st[:FOUR], st[FOUR:]
        c = C.K_STORED + rng.permutation(K - C.K_STORED)[:FOUR]
        tab = {k: C.Cells(2 * FOUR, 0) for k in ("new", "other", "stored")}
        for u in range(U):
            lab = valid[u]
            vote = C.vote_classes(own[u][a], n_classes)
            v = ts[vote]
            e = C.edge_bin(v)
            err = (v != gts[u])[lab]
            for k, x in (("stored", own[u][b]), ("new", own[u][c]), ("other", own[der[u]][c])):
                s = np.concatenate([own[u][a], x])
                tab[k].add(err, v[lab], e[lab], (ts[s] != v[None]).sum(0)[lab], (s != vote[None]).sum(0)[lab])
        for k, t in tab.items():
            m = t.build()
            one = np.ones(U)
            _M[(k, d)] = (m, C.fit(m[2], one @ m[0], one @ m[1]))
    with mp.get_context("fork").Pool(procs) as pool:
        B = np.asarray(pool.map(_boot, range(-1, BOOT), chunksize=4))
    keys = sorted(_M)
    arm = {k: B[:, [i for i, q in enumerate(keys) if q[0] == k]].mean(1) for k in ("new", "other", "stored")}
    out = {"auc": {k: float(v[0]) for k, v in arm.items()}, "draws": DRAWS, "boot": BOOT}
    for name, k in (("E_stored_minus_new", "new"), ("control_stored_minus_another_units_new", "other")):
        x = arm["stored"] - arm[k]
        lo, hi = x[0] + np.percentile(x[1:] - x[1:].mean(), [2.5, 97.5])
        out[name] = {"E": float(x[0]), "lo": float(lo), "hi": float(hi)}
    _M.clear()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("c12", "p7"), required=True)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    d = C.OUT / "dec" / a.task
    own, gt = np.asarray(np.load(d / "own.npy")), np.asarray(np.load(d / "truth.npy"))
    ign = C.unlabelled(a.task)
    valid = np.ones(gt.shape, bool) if ign is None else gt != ign
    rng = np.random.default_rng([C.SEED, 13])
    res = {"task": a.task, "units": len(own), "accuracy": accuracy(own, gt, valid, rng)}
    print(json.dumps(res["accuracy"]), flush=True)
    res["flag_value"] = flag_value(own, gt, valid, C.task_sides(a.task), C.N_CLASSES[a.task], rng, a.procs)
    print(json.dumps(res["flag_value"], indent=1), flush=True)
    res.update({"when": C.now(), "code_sha256": C.sha256(Path(__file__))})
    C.dump(C.OUT / f"own_check_{a.task}.json", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
