#!/usr/bin/env python
"""Paper C, consistency thread, Step 6, 6.13, E7's clean control, arm T4: arm T's U-Net on T's image made cleaner without
finer tokens (docs/plans/paper_c_mm5b_accuracy.md, 6.13). It runs only if T2 - T passed.

A crop's image: the mean of 4 decodings of its 196 tokens (T's stored one, and three with new seeds), then T2's blur
(bilinear 2x up, 2 x 2 averages down). The rest is consistency_step6_pix.py's and consistency_step6_pix2x.py's, imported.

`mor` env, but for `gate` and `read` (.venv):
    gate                CPU  J10: the blur is T2's (within 1e-5 of 1/8, 3/4, 1/8 per axis; control: no blur), the seeds of
                             the four decodings are disjoint, the reading's branches
    decode --expect-gpu GPU  cache/T4.npy; resumable; ends with the 64 crops' error against 6.13's and every crop's own pixels
    train | predict --expect-gpu    pix's own, arm T4
    read                CPU  T2 - T4
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_step6_pix as X  # noqa: E402
import consistency_step6_pix2x as Z  # noqa: E402

ARM, DRAWS, TOL = "T4", 4, 0.003
put, sha, now = X.put, X.sha, X.now
seed_of = lambda d, b: 10_000 * d + b                             # draw 0 is T's stored decoding (seed b)


def blur(z: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    return Z.down(F.interpolate(torch.from_numpy(np.asarray(z, np.float32)), scale_factor=2, mode="bilinear", align_corners=False).numpy())


def passed() -> bool:
    r = json.loads((X.OUT / "read_T2.json").read_text())
    d = r["differences"]["T2 - T"]["L3"]
    return bool(r["controls_ok"] and d["delta"] >= X.MARGIN and d["ci"][0] > 0)


def reading(d: dict) -> str:
    """6.13's reading of the control, fixed before any number of T2 or T4."""
    if d["delta"] >= X.MARGIN and d["ci"][0] > 0:
        return "finer tokens carry detail that the normal ones drop; a cleaner rebuild is not the whole reason"
    return "the gain cannot be credited to finer tokens"


def cmd_gate(a) -> int:
    _, c = X.crops()
    p = np.asarray(np.load(X.CACHE / "T.npy", mmap_mode="r")[:8], np.float32)
    w = p
    for ax in (-1, -2):
        w = np.moveaxis(w, ax, -1)
        e = np.concatenate([w[..., :1], w, w[..., -1:]], -1)
        w = np.moveaxis(0.125 * e[..., :-2] + 0.75 * e[..., 1:-1] + 0.125 * e[..., 2:], -1, ax)
    gap, ctl = float(np.abs(blur(p) - w).max()), float(np.abs(p - w).max())
    nb = math.ceil(len(c) / X.BATCH)
    s = [seed_of(d, b) for d in range(DRAWS) for b in range(nb)]
    f = lambda x, l: reading({"delta": x, "ci": [l, x + 1]}).startswith("finer")
    r = {"blur_gap": gap, "ctrl_no_blur": ctl, "seeds": len(s), "branches": [f(3.0, .1), f(2.99, .1), f(3.0, 0), f(-1, -2)]}
    ok = gap < 1e-5 and ctl > 0.1 and len(set(s)) == len(s) and s[:nb] == list(range(nb)) and r["branches"] == [True, False, False, False]
    put(Z.D2 / "gate4.json", {"when": now(), "ok": bool(ok), "code_sha256": sha(__file__), "J10": r})
    print(json.dumps(r), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_decode(a) -> int:
    if not passed():
        raise SystemExit("6.13: T2 - T did not pass, so the control does not run")
    gpu = X.card(a.expect_gpu)
    st, j5 = json.loads((Z.D2 / "steps.json").read_text()), json.loads((X.OUT / "steps.json").read_text())
    _, c = X.crops()
    codes = np.asarray(np.load(X.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")[c.view.values])
    T = np.load(X.CACHE / "T.npy", mmap_mode="r")
    part, done_f = X.CACHE / "T4.part.npy", X.CACHE / "T4_done.json"
    nb = math.ceil(len(c) / X.BATCH)
    fresh = {"batches": 0, "steps": j5["steps"], "gpu": gpu, "draws": DRAWS}
    done = json.loads(done_f.read_text()) if done_f.exists() and part.exists() else fresh
    if {**done, "batches": 0} != fresh:
        raise SystemExit("the partial decode used other settings")
    x = np.lib.format.open_memmap(part, mode="r+" if done["batches"] else "w+", dtype=np.float16, shape=T.shape)
    tok, sched = X.tokenizer()
    t0, b0 = time.time(), done["batches"]
    for b in range(b0, nb):
        s = slice(b * X.BATCH, min((b + 1) * X.BATCH, len(c)))
        z = np.asarray(T[s], np.float32)
        for d in range(1, DRAWS):
            y = X.decode_batch(tok, sched, codes[s], seed_of(d, b), j5["steps"]).astype(np.float32)
            if np.array_equal(y, T[s]):
                raise SystemExit(f"batch {b}: draw {d} repeats T's")
            z = z + y
        x[s] = blur(z / DRAWS).astype(np.float16)
        if b % 10 == 9 or b == nb - 1:
            x.flush()
            done["batches"] = b + 1
            put(done_f, done)
            print(f"  {b + 1}/{nb} batches, {(time.time() - t0) / (b + 1 - b0) / X.BATCH / (DRAWS - 1):.3f} s a decoding", flush=True)
    del x
    os.replace(part, X.CACHE / "T4.npy")
    X.stats(ARM, c)
    P, T4 = (np.load(X.CACHE / f"{k}.npy", mmap_mode="r") for k in ("P", ARM))
    rows = np.asarray(j5["rows"])
    e64, want = Z.rmse(T4[rows], P[rows]), st["rmse_z"]["T_mean_of_4_blurred"]
    b, n = X.TEN.index("B8A"), len(c)
    own, oth, empty, prev = np.zeros(n), np.zeros(n), 0, np.asarray(P[-1, X.TEN.index("B8A")], np.float32)
    for i in range(n):
        p, q = np.asarray(P[i, b], np.float32), np.asarray(T4[i, b], np.float32)
        own[i], oth[i] = np.sqrt(((p - q) ** 2).mean()), np.sqrt(((prev - q) ** 2).mean())
        empty += int(not np.isfinite(q).all() or q.std() < 1e-3)
        prev = p
    r = {"when": now(), "rmse_64": e64, "expected_64": want, "T_64": Z.rmse(T[rows], P[rows]), "own_rmse": float(own.mean()), "previous_crop_rmse": float(oth.mean()),
         "worst": float(own.max()), "empty": empty, "share_nearer_own": float((own < oth).mean())}
    r["ok"] = bool(abs(e64 - want) <= TOL and empty == 0 and r["own_rmse"] < 0.6 * r["previous_crop_rmse"] and r["share_nearer_own"] > 0.95)
    put(X.CACHE / "T4_check.json", r)
    print(json.dumps(r), flush=True)
    return 0 if r["ok"] else 1


def cmd_read(a) -> int:
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, _, _ = H.setup()
    W = R.boot_weights(S)
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()
    old = json.loads((X.OUT / "read_T2.json").read_text())
    M, per, wrong, runs = {}, {}, {}, {}
    for arm in ("P", "T", "T2", ARM):
        d = X.OUT / f"run_{arm}" / "maps"
        m = json.loads((d / "metadata.json").read_text())
        if m["n"] != len(v) or m["views_sha256"] != vh or any(sha(d / f"{k}_L3.npy") != h for k, h in m["maps_sha256"].items()):
            raise SystemExit(f"{d}: not this read's maps")
        cm = H.scene_cms(np.load(d / "full_L3.npy", mmap_mode="r"), truth, scene, S)
        M[arm], per[arm] = {lv: R.miou_stat(cm[lv], W) for lv in (1, 2, 3)}, cm[3]
        runs[arm] = {k: q for k, q in json.loads((X.OUT / f"run_{arm}" / "done.json").read_text()).items() if k in ("steps", "best", "fired", "hist", "train_loss", "skipped", "init_sha256", "views")}
        if arm == ARM:
            w = H.scene_cms(np.load(d / "wrong_L3.npy", mmap_mode="r"), truth, scene, S)
            wrong = {"miou": 100 * float(R.miou_stat(w[3], W)[0]), "ok": bool(R.miou_stat(w[3], W)[0] < 0.5 * M[arm][3][0])}
    miou = {k: {f"L{lv}": 100 * float(x[lv][0]) for lv in (1, 2, 3)} for k, x in M.items()}
    same_read = all(abs(miou[k][l] - old["miou"][k][l]) < 1e-9 for k in ("P", "T", "T2") for l in ("L1", "L2", "L3"))
    n = min(len(runs[k]["views"]) for k in ("T", "T2", ARM))
    alike = all(runs[k]["init_sha256"] == runs["T"]["init_sha256"] and all(runs[k]["views"][str(e)] == runs["T"]["views"][str(e)] for e in range(n)) for k in ("T2", ARM))
    if not same_read or not alike:
        raise SystemExit(f"earlier read reproduced: {same_read}; same start and views as T: {alike}")
    df = lambda p, q: {f"L{lv}": {"delta": 100 * float(M[p][lv][0] - M[q][lv][0]), "ci": [100 * float(x) for x in R.interval(M[p][lv][1] - M[q][lv][1])]} for lv in (1, 2, 3)}
    D = {f"{p} - {q}": df(p, q) for p, q in (("T2", ARM), (ARM, "T"), ("P", ARM), ("T2", "T"))}
    rd = reading(D["T2 - T4"]["L3"]) if wrong["ok"] else "invalid: the wrong-image control failed"
    iou = lambda m: 100 * np.diagonal(m.sum(0)) / np.maximum(m.sum(0).sum(0) + m.sum(0).sum(1) - np.diagonal(m.sum(0)), 1)
    cl = {k: dict(zip(H.NAMES3, iou(x).tolist())) for k, x in per.items()}
    put(X.OUT / "read_T4.json", {"when": now(), "code_sha256": sha(__file__), "wrong_input": wrong, "miou": miou, "differences": D,
                                 "check": json.loads((X.CACHE / "T4_check.json").read_text()), "runs": runs, "reading": rd, "classes": cl})
    f = lambda x: f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    md = [f"# E7's clean control T4: T's image averaged over 4 decodings and blurred ({now()})", "", "| | L1 | L2 | L3 |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(f"{x[l]:.2f}" for l in ("L1", "L2", "L3")) + " |" for k, x in miou.items()]
    md += [f"| {k} | " + " | ".join(f(x[l]) for l in ("L1", "L2", "L3")) + " |" for k, x in D.items()]
    md += ["", f"**Reading (6.13): {rd}**", "", f"Another crop's image at L3: {wrong['miou']:.2f}; control ok: {wrong['ok']}", "", "| L3 class | " + " | ".join(per) + " |", "|---" * (len(per) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(f"{cl[k][n]:.1f}" for k in per) + " |" for n in H.NAMES3]
    (X.OUT / "read_T4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if wrong["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "passed", "read"):
        sub.add_parser(n)
    for n in ("decode", "train", "predict"):
        sub.add_parser(n).add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    if a.cmd == "passed":
        print("T2 - T passed:", passed())
        return 0 if passed() else 3
    if a.cmd in ("train", "predict"):
        return {"train": X.cmd_train, "predict": X.cmd_predict}[a.cmd](Namespace(arm=ARM, smoke=None, expect_gpu=a.expect_gpu))
    return {"gate": cmd_gate, "decode": cmd_decode, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
