#!/usr/bin/env python
"""Paper C: the token U-Nets of terramind_ft_finer.py on two more starts (seeds 44 and 45), and the share won back over four.
The network, recipe, loop, maps and counts are that file's, unchanged; new here are the starts, the last epoch's weights, and the read.

    gate unet                                   CPU  G1-G3; writes unet_fixed/start_s44.json, start_s45.json and gate4.json
    train unet --image I --seed 44|45 --expect-gpu CARD
    predict unet --run R --save loss|score|last --expect-gpu CARD     the test crops; needs unet_fixed/GO_TEST4
    count unet --who R@loss|score|last          CPU
    read unet                                   CPU
G1 the starts: first weights and all 25 epochs' crops, worked out beforehand; the same function gives what the finished runs of seeds
   42 and 43 recorded (control: each other seed's are different)
G2 the share of means is that, not the mean of shares (control), and its interval comes out of planted replicates
G3 every statement comes out of planted numbers
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if sys.argv[2:3] != ["unet"]:                                                         # terramind_ft_finer picks its folder from this word
    raise SystemExit(__doc__)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft_finer as F                                                        # noqa: E402

TF, RD, R, PX = F.TF, F.RD, F.R, F.PX
CODE = hashlib.sha256(Path(__file__).read_bytes() + F.CODE.encode()).hexdigest()
NEW, ALL, IMAGES = (44, 45), (42, 43, 44, 45), ("pixels", "rebuilt", "finer")
WIDE = 17.0                                                                           # points of share: a third and a half are 17 apart
WHERE = "(this U-Net, L3, MM-5B)"
start = lambda s: TF.OUT / f"start_s{s}.json"
for _s in NEW:                                                                        # the loop, the build and the read look a seed's start up here
    TF.RECORDED[_s] = start(_s)
    F.OLD |= {(k, _s): start(_s) for k in F.FILES}
RD.SAVES["last"] = ("last_file", "last_sha256")
name = lambda image, seed: F.UNET.format(image=image, seed=seed)


# ------------------------------------------------------------------------------------------------------- the runs
def crops_of(seed: int) -> dict:
    """The loop's own record of the crops it draws: epoch -> hash."""
    tr = PX.e6_dataset("train", seed)
    return {str(e): hashlib.sha256(np.asarray([tr.view_at(i, e) for i in range(TF.E * TF.BATCH)], np.int64).tobytes()).hexdigest() for e in range(25)}


def gated() -> None:
    g = json.loads((TF.OUT / "gate4.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")
    if any(TF.sha(start(s)) != g["starts_sha256"][str(s)] for s in NEW):
        raise SystemExit("a start file is not the gate's")


def cmd_train(a) -> int:
    gated()
    use, rd = F.use_unet, TF.RUNS / (name(a.image, a.seed) + ("_smoke" if a.smoke else ""))
    F.use_unet = lambda: (use(), F.keep_last(rd.name))
    rc = F.cmd_train(argparse.Namespace(family="unet", image=a.image, seed=a.seed, smoke=a.smoke, expect_gpu=a.expect_gpu))
    if a.smoke:
        return rc
    d = json.loads((rd / "done.json").read_text())
    if not rc and not d["diverged"] and "last_file" not in d:
        TF.put(rd / "done.json", d | {"last_file": "last_epoch.pt", "last_sha256": TF.sha(rd / "last_epoch.pt"), "last_miou": d["miou"][str(d["epoch"])]})
    return rc


def cmd_predict(a) -> int:
    if not (TF.OUT / "GO_TEST4").exists():
        raise SystemExit("test maps are written once, when all six runs are finished: no GO_TEST4")
    return F.cmd_predict(argparse.Namespace(family="unet", run=a.run, split="test", save=a.save, limit=0, expect_gpu=a.expect_gpu))


# -------------------------------------------------------------------------------------------------- the statements
def pooled(fine: list, norm: list, pix: list) -> dict:
    """The share of the means, (finer - normal) / (pixels - normal), each a list over seeds of (point, replicates); and what stands beside."""
    top = [(f[0] - n[0], f[1] - n[1]) for f, n in zip(fine, norm)]
    low = [(p[0] - n[0], p[1] - n[1]) for p, n in zip(pix, norm)]
    avg = lambda x: (np.mean([q[0] for q in x]), np.mean([q[1] for q in x], 0))
    T, B, iv = avg(top), avg(low), lambda q: [float(z) for z in R.interval(q)]
    each = [100 * float(t[0] / b[0]) for t, b in zip(top, low)]
    out = [100 * float(np.mean([t[0] for j, t in enumerate(top) if j != i]) / np.mean([b[0] for j, b in enumerate(low) if j != i])) for i in range(len(top))]
    return {"point": 100 * float(T[0] / B[0]), "ci": iv(100 * T[1] / B[1]), "each_seed": each, "without_one_seed": out,
            "finer_minus_normal": [float(T[0]), iv(T[1])], "pixels_minus_normal": [float(B[0]), iv(B[1])], "each_pixels_minus_normal": [iv(b[1]) for b in low]}


def share_text(x: dict) -> str:
    lo, hi = min(x["each_seed"]), max(x["each_seed"])
    if x["pixels_minus_normal"][1][0] <= 0 or any(q[0] <= 0 for q in x["each_pixels_minus_normal"]):
        return f"the share cannot be read: pixels minus normal reaches 0 {WHERE}"
    a, b = x["finer_minus_normal"][1]
    if b < 0:
        return f"finer tokens score lower than the normal ones {WHERE}"
    if a <= 0:
        return f"we did not find that finer tokens win anything back {WHERE}"
    if x["ci"][1] - x["ci"][0] > WIDE or hi - lo > WIDE:
        return f"finer tokens win back part of what the normal tokens lose, and four starts do not settle how much: {x['point']:.0f}% on average; by start, {lo:.0f}% to {hi:.0f}%; [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}] over the scenes {WHERE}"
    return f"finer tokens win back {x['point']:.0f}% [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}] of what the normal tokens lose; by start, {lo:.0f}% to {hi:.0f}% {WHERE}"


GAIN = ("finer tokens (an image that is also cleaner) score higher than the normal ones on every start",
        "finer tokens (an image that is also cleaner) score higher on every start, but by less than the bar", "that finer tokens score higher is not shown on every start")


# ---------------------------------------------------------------------------------------------------------- the read
def starts_hold(d: dict) -> bool:
    """Within a seed the images share one start and its crops; between seeds both differ. d: (image, seed) -> done.json"""
    own = {s: {(d[i, s]["init_sha256"], json.dumps(d[i, s]["views"], sort_keys=True)) for i in IMAGES} for s in ALL}
    one = [next(iter(v)) for v in own.values()]
    return all(len(v) == 1 for v in own.values()) and all(len({q[j] for q in one}) == len(ALL) for j in (0, 1))


def cmd_read(a) -> int:
    gated()
    d = {(i, s): F.checked(name(i, s), s, i, "unet") for i in IMAGES for s in ALL}
    if not starts_hold(d):
        raise SystemExit(F.FAIL + "the images of a seed do not share its start and crops, or two seeds do")
    W, res, say = R.boot_weights(RD.SCENES), {}, {}

    def scores(run: str, save: str) -> tuple:
        x, (own, other) = RD.stats(RD.load(f"{run}@{save}", "tree"), W)["miou3"], F.wrong_l3(run, save)
        if abs(own - x[0]) > 1e-6 or not other < 0.5 * own:
            raise SystemExit(F.FAIL + f"{run}, {save}: the counts do not match the maps, or another crop's image reads too well")
        return x
    for save in ("loss", "score"):                                                      # the first gives the statement
        st = {i: [scores(name(i, s), save) for s in ALL] for i in IMAGES}
        m = {i: RD.mean([{"miou3": q} for q in v]) for i, v in st.items()}
        each = lambda x, y: [R.interval(p[1] - q[1]) for p, q in zip(st[x], st[y])]
        diff = {f"{x} minus {y}": RD.compare(m[x], m[y], "miou3") for x, y in (("finer", "rebuilt"), ("pixels", "finer"), ("pixels", "rebuilt"))}
        sh = pooled(st["finer"], st["rebuilt"], st["pixels"])
        other = [scores(name("pixels", s) + "_other_card", save) for s in F.SEEDS] + st["pixels"][2:]
        say[save] = {"share": share_text(sh), "gain": F.seeded(diff["finer minus rebuilt"], each("finer", "rebuilt"), *GAIN),
                     "still lost": F.seeded(diff["pixels minus finer"], each("pixels", "finer"), *F.STILL)}
        res[save] = {"L3_by_seed": {i: [float(q[0]) for q in v] for i, v in st.items()}, "differences": diff, "share": sh,
                     "share_with_the_other_cards_pixels_at_42_and_43": pooled(st["finer"], st["rebuilt"], other),
                     "share_on_the_two_new_starts_alone": pooled(*(st[i][2:] for i in ("finer", "rebuilt", "pixels"))), "statements": say[save]}
    new = {i: [scores(name(i, s), "last") for s in NEW] for i in IMAGES}                # beside: no epoch chosen
    sel = {i: [d[i, s]["miou"]["25"]["L3"] for s in ALL] for i in IMAGES}
    p = pooled(*([(q, np.full(W.shape[0], q)) for q in sel[i]] for i in ("finer", "rebuilt", "pixels")))
    res["last epoch"] = {"test, seeds 44 and 45": {"L3_by_seed": {i: [float(q[0]) for q in v] for i, v in new.items()}, "share": pooled(new["finer"], new["rebuilt"], new["pixels"])},
                         "selection crops, four seeds": {"L3_by_seed": sel, "share": p["point"], "each_seed": p["each_seed"]}}
    f = lambda v: " / ".join(f"{q:.1f}" for q in v)
    sh = lambda x: f"{x['point']:.0f}% [{x['ci'][0]:.0f}, {x['ci'][1]:.0f}], by start {f(x['each_seed'])}, leaving one start out {f(x['without_one_seed'])}"
    md = [f"# The token U-Nets on four starts ({TF.now()}; MM-5B test crops, L3, seeds 42 / 43 / 44 / 45)", ""]
    final = {k: x if x == say["score"][k] else f"{x}; at the best-scoring save: {say['score'][k]}" for k, x in say["loss"].items()}      # both saves, one sentence
    md += [f"- **{k}:** {x}" for k, x in final.items()]
    TF.put(TF.OUT / "read_unet4.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "statements": final, "reads": res})
    for save in say:
        md += ["", f"## {'Lowest-loss' if save == 'loss' else 'Best-scoring'} save", ""] + [f"- {i}: {f(v)}" for i, v in res[save]["L3_by_seed"].items()]
        md += [f"- {k}: {c['difference']:+.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}], largest seed gap {c['largest_seed_gap']:.2f}" for k, c in res[save]["differences"].items()]
        md += [f"- share: {sh(res[save]['share'])}", f"- with the TITAN V's pixel runs at 42 and 43: {sh(res[save]['share_with_the_other_cards_pixels_at_42_and_43'])}",
               f"- the two new starts alone: {sh(res[save]['share_on_the_two_new_starts_alone'])}"]
    q = res["last epoch"]
    md += ["", "## The last epoch, no epoch chosen (decides nothing)", ""] + [f"- test, seeds 44 / 45, {i}: {f(v)}" for i, v in q["test, seeds 44 and 45"]["L3_by_seed"].items()]
    md += [f"- test, seeds 44 / 45, share: {sh(q['test, seeds 44 and 45']['share'])}"] + [f"- selection crops, {i}: {f(v)}" for i, v in sel.items()]
    md += [f"- selection crops, share: {p['point']:.0f}%, by start {f(p['each_seed'])} (no interval)"]
    (TF.OUT / "read_unet4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ---------------------------------------------------------------------------------------------------------- the gate
def cmd_gate(a) -> int:
    from multiprocessing import Pool
    with Pool(2) as pool:                                                               # a minute a seed
        crops = dict(zip(ALL, pool.map(crops_of, ALL)))
    r, raw = {}, {s: PX.net_hash(PX.build_net(s)) for s in ALL}
    for s in NEW:
        TF.put(start(s), {"seed": s, "init_sha256": raw[s], "views": crops[s]})
    inside = {s: F.first_weights(s) for s in ALL}                                       # for 42 and 43 against the stored runs, too
    old = {(i, s): json.loads((TF.RUNS / name(i, s) / "done.json").read_text()) for i in IMAGES for s in F.SEEDS}
    r["G1"] = {"ok": all(q["init_sha256"] == inside[s] and q["views"] == crops[s] for (_, s), q in old.items()),
               "ctrl": len(set(raw.values())) == len(set(inside.values())) == 4 and len({q for c in crops.values() for q in c.values()}) == 100}
    n, z = 1000, np.random.default_rng(0)
    e = z.normal(0, 1, (4, n))
    P = lambda v, k=0.0: [(float(q), q + k * e[j]) for j, q in enumerate(v)]
    x = pooled(P([30, 30, 30, 30], 1), P([20, 20, 20, 20]), P([30, 40, 50, 60]))        # shares 100, 50, 33, 25: their mean is 52, the share of means 40
    half = 100 * 1.96 * 0.5 / 25
    r["G2"] = {"ok": abs(x["point"] - 40) < 1e-9 and abs((x["ci"][1] - x["ci"][0]) / 2 / half - 1) < 0.15 and [round(q) for q in x["each_seed"]] == [100, 50, 33, 25]
               and [round(q) for q in x["without_one_seed"]] == [33, 38, 43, 50], "ctrl": abs(float(np.mean(x["each_seed"])) - 40) > 10, "got": x}
    v = lambda fine, pix, kf=0.3, kp=0.3: share_text(pooled(P(fine, kf), P([20] * 4), P(pix, kp)))
    c = lambda d, lo, hi: {"difference": d, "ci": [lo, hi], "over_gaps": True}
    up, low, cut = [[1, 9]] * 4, [[1, 9]] * 3 + [[-1, 9]], lambda t: t.split("; [")[0]
    part = "finer tokens win back part of what the normal tokens lose, and four starts do not settle how much: "
    got = {"share": [v([30, 31, 29, 30], [45] * 4)[:28], cut(v([26, 30, 31, 32], [45] * 4)), cut(v([30] * 4, [45] * 4, 6)), v([30] * 4, [45, 45, 45, 20.1]), v([20] * 4, [45] * 4), v([15] * 4, [45] * 4)],
           "gain": [F.seeded(q, w, *GAIN) for q, w in ((c(5, 3, 7), up), (c(2, 1, 3), up), (c(5, 3, 7), low), (c(5, -1, 7), up))],
           "starts": [starts_hold({(i, s): {"init_sha256": f"{s}{i if s == b else ''}", "views": {"0": f"{42 if s == t else s}"}} for i in IMAGES for s in ALL}) for b, t in ((0, 0), (44, 0), (0, 45))]}
    want = {"share": ["finer tokens win back 40% [3", part + "39% on average; by start, 24% to 48%", part + "40% on average; by start, 40% to 40%", f"the share cannot be read: pixels minus normal reaches 0 {WHERE}",
                      f"we did not find that finer tokens win anything back {WHERE}", f"finer tokens score lower than the normal ones {WHERE}"],
            "gain": [GAIN[0], GAIN[1], GAIN[2], GAIN[2]], "starts": [True, False, False]}
    r["G3"] = {"ok": got == want, "ctrl": got != want | {"share": want["share"][::-1]}, "got": got}
    ok = all(q["ok"] and q["ctrl"] for q in r.values())
    TF.put(TF.OUT / "gate4.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, "starts_sha256": {s: TF.sha(start(s)) for s in NEW}, **r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "train", "predict", "count", "read")}
    for q in p.values():
        q.add_argument("family", choices=("unet",))
    for n in ("train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--seed", type=int, choices=NEW, required=True)
    p["train"].add_argument("--image", choices=IMAGES, required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=("loss", "score", "last"), required=True)
    p["count"].add_argument("--who", required=True)
    p["count"].add_argument("--ways")
    a = ap.parse_args()
    return {"gate": cmd_gate, "train": cmd_train, "predict": cmd_predict, "count": F.cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
