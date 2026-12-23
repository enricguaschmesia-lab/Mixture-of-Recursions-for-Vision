#!/usr/bin/env python
"""Paper C, consistency thread, Step 6, 6.13: the pixel arm P at training seed 43 (docs/plans/paper_c_mm5b_accuracy.md, 6.13,
"second training seed of P"). Training and prediction are consistency_step6_pix.py's, pointed at seed 43 by consistency_step6_pix43.py.

    gate                CPU, `mor`   J13: seed 43's weights and views are those its other arms recorded (control: seed 42's are not);
                                     P's statistics are as seed 42 trained on and its file is older than that run; the reading's branches
    train | predict --expect-gpu    `mor`
    read                CPU, .venv   P - T2 on both seeds and their mean, the share won back, and what is reported beside them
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
import consistency_step6_pix43 as Q  # noqa: E402

ARMS, OUT42, OUT43 = ("P", "T2", "T"), Q.OUT42, Q.OUT43
put, sha, now = X.put, X.sha, X.now


def reading(s43: dict, mean: dict) -> str:
    """6.13's reading of P - T2, fixed before P trained at seed 43."""
    if s43["ci"][0] <= 0:
        return "not shown: seed 43's interval reaches 0, so we can't say that finer tokens still cost this network accuracy"
    under = "" if s43["delta"] >= X.MARGIN else " (seed 43 alone is under 3; seed 42's known result lifts the mean)"
    if mean["delta"] >= X.MARGIN and mean["ci"][0] > 0:
        return "still lost: the mean of the two seeds is at least 3 and seed 43's own interval is above 0" + under
    return "some still lost, less than the bar: both seeds' intervals are above 0, but the mean is under 3" + under


def cmd_gate(a) -> int:
    g = json.loads((OUT43 / "gate.json").read_text())
    d43 = [json.loads((OUT43 / f"run_{k}" / "done.json").read_text()) for k in ("T", "T2", "T4")]
    d42 = json.loads((OUT42 / "run_P" / "done.json").read_text())
    got = {}
    for s in (42, 43):
        Q.use(s, OUT43)
        ds = X.e6_dataset("train")
        got[s] = (X.net_hash(X.build_net()), [Q.views_hash(ds, e) for e in range(3)])
    rec = lambda d: (d["init_sha256"], [d["views"][str(e)] for e in range(3)])
    f = lambda d, lo, m: reading({"delta": d, "ci": [lo, d + 1]}, {"delta": m, "ci": [1.0, m + 1]})
    b = [f(4, 1, 4.9), f(1, .1, 3.4), f(0.05, .01, 2.97), f(2, 0, 3.9), f(-3, -4, 1.4)]
    r = {"seed43_as_recorded": all(got[43] == rec(d) for d in d43) and g["init_sha256"] == got[43][0], "seed42_as_recorded": got[42] == rec(d42),
         "seeds_differ": got[42][0] != got[43][0] and not set(got[42][1]) & set(got[43][1]),
         "stats_as_trained": json.loads((X.CACHE / "P_stats.json").read_text()) == d42["stats"],
         "images_older_than_run": (X.CACHE / "P.npy").stat().st_mtime < (OUT42 / "run_P" / "done.json").stat().st_mtime,
         "not_run_yet": not (OUT43 / "run_P").exists(),
         "branches": [x.split(":")[0] for x in b] == ["still lost", "still lost", "some still lost, less than the bar", "not shown", "not shown"]
         and ["alone is under 3" in x for x in b] == [False, True, True, False, False]}
    ok = all(r.values())
    put(OUT43 / "gate_P.json", {"when": now(), "ok": ok, "code_sha256": sha(__file__), "J13": r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_read(a) -> int:
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, _, _ = H.setup()
    W = R.boot_weights(S)
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()
    old = {42: json.loads((OUT42 / "read_T2.json").read_text())["miou"], 43: json.loads((OUT43 / "read_s43.json").read_text())["miou"]}
    M, runs, cl = {}, {}, {}
    for s, out in ((42, OUT42), (43, OUT43)):
        for k in ARMS:
            d = out / f"run_{k}" / "maps"
            m, dn = json.loads((d / "metadata.json").read_text()), json.loads((out / f"run_{k}" / "done.json").read_text())
            if m["n"] != len(v) or m["views_sha256"] != vh or m["weights_sha256"] != dn["best_sha256"] or any(sha(d / f"{q}_L3.npy") != h for q, h in m["maps_sha256"].items()):
                raise SystemExit(f"{d}: not this read's maps")
            cm = H.scene_cms(np.load(d / "full_L3.npy", mmap_mode="r"), truth, scene, S)
            M[k, s] = {lv: R.miou_stat(cm[lv], W) for lv in (1, 2, 3)}
            c = cm[3].sum(0)
            cl[f"{k} s{s}"] = dict(zip(H.NAMES3, (100 * np.diagonal(c) / np.maximum(c.sum(0) + c.sum(1) - np.diagonal(c), 1)).tolist()))
            runs[f"{k} s{s}"] = {q: dn[q] for q in ("steps", "best", "fired", "hist", "train_loss", "skipped", "init_sha256", "views")}
    w = H.scene_cms(np.load(OUT43 / "run_P" / "maps" / "wrong_L3.npy", mmap_mode="r"), truth, scene, S)
    wrong = 100 * float(R.miou_stat(w[3], W)[0])
    miou = {f"{k} s{s}": {f"L{lv}": 100 * float(x[lv][0]) for lv in (1, 2, 3)} for (k, s), x in M.items()}
    p, t = runs["P s43"], runs["T s43"]
    n = min(len(p["views"]), len(t["views"]))
    L = ("L1", "L2", "L3")
    controls = {"known_reproduce": all(abs(miou[f"{k} s42"][l] - old[42][k][l]) < 1e-9 for k in ARMS for l in L)
                and all(abs(miou[f"{k} s43"][l] - old[43][f"{k} s43"][l]) < 1e-9 for k in ("T", "T2") for l in L),
                "seed43_start": p["init_sha256"] == t["init_sha256"] != runs["P s42"]["init_sha256"],
                "seed43_views": all(p["views"][str(e)] == t["views"][str(e)] for e in range(n)) and not set(p["views"].values()) & set(runs["P s42"]["views"].values()),
                "wrong_image": wrong < 0.5 * miou["P s43"]["L3"]}
    pt = lambda q, reps: {"delta": 100 * float(q), "ci": [100 * float(x) for x in R.interval(reps)]}
    D = {}
    for x, y in (("P", "T2"), ("P", "T"), ("T2", "T")):
        d = {s: {lv: (M[x, s][lv][0] - M[y, s][lv][0], M[x, s][lv][1] - M[y, s][lv][1]) for lv in (1, 2, 3)} for s in (42, 43)}
        D[f"{x} - {y}"] = {**{f"s{s}": {f"L{lv}": pt(*d[s][lv]) for lv in (1, 2, 3)} for s in (42, 43)},
                           "mean": {f"L{lv}": pt((d[42][lv][0] + d[43][lv][0]) / 2, (d[42][lv][1] + d[43][lv][1]) / 2) for lv in (1, 2, 3)}}
    share = {}
    quoted = all(D["P - T"][f"s{s}"]["L3"]["ci"][0] > 0 for s in (42, 43))
    if quoted:
        for s in (42, 43):
            a_, b_, c_ = (M[k, s][3] for k in ("T2", "T", "P"))
            share[f"s{s}"] = pt((a_[0] - b_[0]) / (c_[0] - b_[0]), (a_[1] - b_[1]) / (c_[1] - b_[1]))
    gap = {l: miou["P s43"][l] - miou["P s42"][l] for l in L}
    ok, m = all(controls.values()), D["P - T2"]
    rd = reading(m["s43"]["L3"], m["mean"]["L3"]) if ok else "invalid: a control failed"
    put(OUT43 / "read_P43.json", {"when": now(), "code_sha256": sha(__file__), "controls": controls, "wrong_input": wrong, "miou": miou, "differences": D,
                                  "share_won_back_L3": share, "P_seed43_minus_seed42": gap, "runs": runs, "classes": cl, "reading": rd})
    f = lambda x: f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    md = [f"# E7's pixel arm P at a second training seed ({now()})", "", f"**Reading (6.13, P): {rd}**", ""]
    for l in ("L3", "L2", "L1"):
        md += [f"| {l} | seed 43 | seed 42 (known before) | mean of the two |", "|---|---|---|---|"]
        md += [f"| {k} | {miou[f'{k} s43'][l]:.2f} | {miou[f'{k} s42'][l]:.2f} | {(miou[f'{k} s43'][l] + miou[f'{k} s42'][l]) / 2:.2f} |" for k in ARMS]
        md += [f"| {k} | " + " | ".join(f(x[s][l]) for s in ("s43", "s42", "mean")) + " |" for k, x in D.items()] + [""]
    md += ["Share won back at L3, (T2 - T) / (P - T), in %: " + (", ".join(f"{s} {x['delta']:.0f} [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}]" for s, x in share.items()) if quoted
                                                                 else "not quoted, P - T's interval is not above 0 on both seeds"), "",
           f"P, seed 43 minus seed 42: { {k: round(x, 2) for k, x in gap.items()} }", "", f"Controls: {controls}; another crop's image at L3: {wrong:.2f}", "",
           "Epochs trained (kept): " + ", ".join(f"{k} {len(r['hist'])} ({r['best']['epoch']})" for k, r in runs.items()), "",
           "| L3 class | " + " | ".join(cl) + " |", "|---" * (len(cl) + 1) + "|"]
    md += [f"| {c} | " + " | ".join(f"{cl[k][c]:.1f}" for k in cl) + " |" for c in H.NAMES3]
    (OUT43 / "read_P43.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "read"):
        sub.add_parser(n)
    for n in ("train", "predict"):
        sub.add_parser(n).add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    if a.cmd in ("train", "predict"):
        Q.use(Q.SEED, OUT43)
        return {"train": X.cmd_train, "predict": X.cmd_predict}[a.cmd](Namespace(arm="P", smoke=None, expect_gpu=a.expect_gpu))
    return {"gate": cmd_gate, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
