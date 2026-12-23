#!/usr/bin/env python
"""Paper C, consistency thread, Step 6, 6.13: arms T, T2 and T4 at training seed 43, on the images already made
(docs/plans/paper_c_mm5b_accuracy.md, 6.13, "second training seed"). Training and prediction are consistency_step6_pix.py's,
imported unchanged; only the seed and the output folder (pix/s43) differ.

    gate                CPU, `mor`   J11, J12
    train | predict --arm A --expect-gpu    `mor`
    read                CPU, .venv   T2 - T4 on both seeds, their mean, and what is reported beside it
J11 seed 43 gives other starting weights and other training views than seed 42's runs recorded, the same ones every time;
    asked for seed 42, this file gives back what those runs recorded (the control that the seed reaches both)
J12 the images are the ones seed 42 trained on (statistics as recorded, files older than those runs' ends); the reading's branches
"""
import argparse
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_step6_pix as X  # noqa: E402

SEED, ARMS, OUT42, OUT43 = 43, ("T", "T2", "T4"), X.OUT, X.OUT / "s43"
put, sha, now = X.put, X.sha, X.now
_data, _net = X.e6_dataset, X.build_net


def use(seed: int, out: Path) -> None:
    """Point pix's training at a seed and a folder. Its defaults were bound at 42, so both functions are wrapped; X.CACHE stays."""
    X.e6_dataset = lambda split, seed=seed, labels=True: _data(split, seed, labels)
    X.build_net = lambda seed=seed: _net(seed)
    X.OUT = out


def views_hash(ds, e: int) -> str:                                        # as cmd_train records it
    return hashlib.sha256(np.asarray([ds.view_at(i, e) for i in range(X.E * X.BATCH)]).astype(np.int64).tobytes()).hexdigest()


def reading(s43: dict, mean: dict) -> str:
    """6.13's two-seed reading, fixed before seed 43 trained."""
    if s43["ci"][0] <= 0:
        return "not shown: seed 43's interval reaches 0, so the gain can't be credited to finer tokens"
    if mean["delta"] >= X.MARGIN and mean["ci"][0] > 0:
        return "finer detail holds: the mean of the two seeds is at least 3 and seed 43's own interval is above 0"
    return "some finer detail, less than the bar: both seeds' intervals are above 0, but the mean is under 3"


def cmd_gate(a) -> int:
    done = {k: json.loads((OUT42 / f"run_{k}" / "done.json").read_text()) for k in ARMS}
    got = {}
    for s in (42, 43):
        use(s, OUT43)
        ds = X.e6_dataset("train")
        got[s] = {"init": [X.net_hash(X.build_net()) for _ in range(2)], "views": [views_hash(ds, e) for e in range(3)]}
    rec_i, rec_v = {d["init_sha256"] for d in done.values()}, {tuple(d["views"][str(e)] for e in range(3)) for d in done.values()}
    r = {"seed42_weights_as_recorded": rec_i == set(got[42]["init"]), "seed42_views_as_recorded": rec_v == {tuple(got[42]["views"])},
         "seed43_weights_differ": got[43]["init"][0] not in rec_i, "seed43_weights_repeat": len(set(got[43]["init"])) == 1,
         "seed43_views_differ": not set(got[43]["views"]) & set(got[42]["views"]),
         "stats_as_trained": all(json.loads((X.CACHE / f"{k}_stats.json").read_text()) == done[k]["stats"] for k in ARMS),
         "images_older_than_runs": all((X.CACHE / f"{k}.npy").stat().st_mtime < (OUT42 / f"run_{k}" / "done.json").stat().st_mtime for k in ARMS),
         "folders_apart": X.OUT == OUT43 and X.CACHE == OUT42 / "cache"}
    f = lambda d, lo, m, mlo=1.0: reading({"delta": d, "ci": [lo, d + 1]}, {"delta": m, "ci": [mlo, m + 1]}).split(":")[0]
    r["branches"] = [f(3.1, 1, 3.0), f(2.9, 1, 2.99), f(2.9, 0, 3.0), f(-1, -2, 1.0), f(9, -.1, 6)] == \
        ["finer detail holds", "some finer detail, less than the bar", "not shown", "not shown", "not shown"]
    ok = all(r.values())
    put(OUT43 / "gate.json", {"when": now(), "ok": ok, "code_sha256": sha(__file__), "J11_J12": r, "init_sha256": got[43]["init"][0], "views": got[43]["views"]})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_read(a) -> int:
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, _, _ = H.setup()
    W = R.boot_weights(S)
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()
    old, g = json.loads((OUT42 / "read_T4.json").read_text()), json.loads((OUT43 / "gate.json").read_text())
    M, air, wrong, runs, cl = {}, {}, {}, {}, {}
    keep = [i for i, n in enumerate(H.NAMES3) if n != "airport"]
    if len(keep) != len(H.NAMES3) - 1:
        raise SystemExit("no airport class")

    def no_airport(cm):
        """The mean IoU with airport's own IoU left out (its pixels still count against the other classes), and its replicates."""
        def one(c):
            d = np.diagonal(c, axis1=-2, axis2=-1).astype(np.float64)
            return (d / np.maximum(c.sum(-1) + c.sum(-2) - d, 1))[..., keep].mean(-1)
        return float(one(cm.sum(0))), one(np.einsum("bs,sij->bij", W, cm))

    for s, out in ((42, OUT42), (43, OUT43)):
        for k in ARMS:
            d = out / f"run_{k}" / "maps"
            m, dn = json.loads((d / "metadata.json").read_text()), json.loads((out / f"run_{k}" / "done.json").read_text())
            if m["n"] != len(v) or m["views_sha256"] != vh or m["weights_sha256"] != dn["best_sha256"] or any(sha(d / f"{q}_L3.npy") != h for q, h in m["maps_sha256"].items()):
                raise SystemExit(f"{d}: not this read's maps")
            cm = H.scene_cms(np.load(d / "full_L3.npy", mmap_mode="r"), truth, scene, S)
            M[k, s], air[k, s] = {lv: R.miou_stat(cm[lv], W) for lv in (1, 2, 3)}, no_airport(cm[3])
            c = cm[3].sum(0)
            cl[f"{k} s{s}"] = dict(zip(H.NAMES3, (100 * np.diagonal(c) / np.maximum(c.sum(0) + c.sum(1) - np.diagonal(c), 1)).tolist()))
            runs[f"{k} s{s}"] = {q: dn[q] for q in ("steps", "best", "fired", "hist", "train_loss", "skipped", "init_sha256", "views")}
            if s == 43:
                w = H.scene_cms(np.load(d / "wrong_L3.npy", mmap_mode="r"), truth, scene, S)
                x = float(R.miou_stat(w[3], W)[0])
                wrong[k] = {"miou": 100 * x, "ok": bool(x < 0.5 * M[k, s][3][0])}
    miou = {f"{k} s{s}": {f"L{lv}": 100 * float(x[lv][0]) for lv in (1, 2, 3)} for (k, s), x in M.items()}
    r43 = [runs[f"{k} s43"] for k in ARMS]
    n = min(len(r["views"]) for r in r43)
    v42 = {h for k in ARMS for h in runs[f"{k} s42"]["views"].values()}
    controls = {"seed42_reproduces": all(abs(miou[f"{k} s42"][l] - old["miou"][k][l]) < 1e-9 for k in ARMS for l in ("L1", "L2", "L3")),
                "one_start": {r["init_sha256"] for r in r43} == {g["init_sha256"]} and g["init_sha256"] != runs["T s42"]["init_sha256"],
                "one_set_of_views": all(r["views"][str(e)] == r43[0]["views"][str(e)] for r in r43 for e in range(n)) and not v42 & set(r43[0]["views"].values()),
                "wrong_image": all(x["ok"] for x in wrong.values())}
    pt = lambda p, reps: {"delta": 100 * float(p), "ci": [100 * float(q) for q in R.interval(reps)]}
    D = {}
    for p, q in (("T2", "T4"), ("T4", "T"), ("T2", "T")):
        d = {s: {lv: (M[p, s][lv][0] - M[q, s][lv][0], M[p, s][lv][1] - M[q, s][lv][1]) for lv in (1, 2, 3)} for s in (42, 43)}
        D[f"{p} - {q}"] = {**{f"s{s}": {f"L{lv}": pt(*d[s][lv]) for lv in (1, 2, 3)} for s in (42, 43)},
                           "mean": {f"L{lv}": pt((d[42][lv][0] + d[43][lv][0]) / 2, (d[42][lv][1] + d[43][lv][1]) / 2) for lv in (1, 2, 3)}}
    e = {s: (air["T2", s][0] - air["T4", s][0], air["T2", s][1] - air["T4", s][1]) for s in (42, 43)}
    noair = {"s42": pt(*e[42]), "s43": pt(*e[43]), "mean": pt((e[42][0] + e[43][0]) / 2, (e[42][1] + e[43][1]) / 2)}
    gap = {k: miou[f"{k} s43"]["L3"] - miou[f"{k} s42"]["L3"] for k in ARMS}
    ok, m = all(controls.values()), D["T2 - T4"]
    rd = reading(m["s43"]["L3"], m["mean"]["L3"]) if ok else "invalid: a control failed"
    put(OUT43 / "read_s43.json", {"when": now(), "code_sha256": sha(__file__), "controls": controls, "wrong_input": wrong, "miou": miou, "differences": D,
                                  "T2_minus_T4_L3_without_airport": noair, "seed43_minus_seed42_L3": gap, "runs": runs, "classes": cl, "reading": rd})
    f = lambda x: f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    md = [f"# E7's arms T, T2 and T4 at a second training seed ({now()})", "", f"**Reading (6.13, two seeds): {rd}**", "",
          "| L3 | seed 43 | seed 42 (known before) | mean of the two |", "|---|---|---|---|"]
    md += [f"| {k} | {miou[f'{k} s43']['L3']:.2f} | {miou[f'{k} s42']['L3']:.2f} | {(miou[f'{k} s43']['L3'] + miou[f'{k} s42']['L3']) / 2:.2f} |" for k in ARMS]
    md += [f"| {k} | " + " | ".join(f(x[s]["L3"]) for s in ("s43", "s42", "mean")) + " |" for k, x in D.items()]
    md += ["| T2 - T4, airport left out | " + " | ".join(f(noair[s]) for s in ("s43", "s42", "mean")) + " |", "",
           "| T2 - T4 | seed 43 | seed 42 | mean |", "|---|---|---|---|"] + [f"| L{lv} | " + " | ".join(f(m[s][f"L{lv}"]) for s in ("s43", "s42", "mean")) + " |" for lv in (1, 2)]
    md += ["", f"Seed 43 minus seed 42 at L3: { {k: round(x, 2) for k, x in gap.items()} }", "",
           f"Controls: {controls}; another crop's image at L3, seed 43: { {k: round(x['miou'], 2) for k, x in wrong.items()} }", "",
           "Epochs trained (kept): " + ", ".join(f"{k} {len(r['hist'])} ({r['best']['epoch']})" for k, r in runs.items()), "",
           "| L3 class | " + " | ".join(cl) + " |", "|---" * (len(cl) + 1) + "|"]
    md += [f"| {c} | " + " | ".join(f"{cl[k][c]:.1f}" for k in cl) + " |" for c in H.NAMES3]
    (OUT43 / "read_s43.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "read"):
        sub.add_parser(n)
    for n in ("train", "predict"):
        p = sub.add_parser(n)
        p.add_argument("--arm", required=True, choices=ARMS)
        p.add_argument("--expect-gpu", default="TITAN V")
        p.add_argument("--smoke", choices=("cpu",), default=None)
    a = ap.parse_args()
    if a.cmd in ("train", "predict"):
        use(SEED, OUT43)
        return {"train": X.cmd_train, "predict": X.cmd_predict}[a.cmd](Namespace(arm=a.arm, smoke=a.smoke, expect_gpu=a.expect_gpu))
    return {"gate": cmd_gate, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
