#!/usr/bin/env python
"""Paper C: a third seed (44) for TerraMind on the images rebuilt from the normal and from the finer tokens. Added after the two-seed read
and reported so: that read's statements stand, and a clause is added where the third seed would change their words. `mor` env.
The network, recipe, loop, maps, counts and statements are terramind_ft*.py's, unchanged.

    gate                                    CPU; writes finer44/gate.json
    card    --expect-gpu CARD               stored networks read here as they did there (control: fed the other image)
    train   --image rebuilt|finer --expect-gpu CARD
    predict --image rebuilt|finer --save score|loss --expect-gpu CARD       the test crops, once both runs are finished
    count                                   CPU
    read                                    CPU; the stored two-seed statements must come out again first
THE RULE
    A statement gets a clause if, at either save, (a) the three seeds give other words, or (b) seed 44 alone does. (b) is asked only of
    finer minus normal. If seed 44's runs are another card's than the stored ones, the sentence says that the gap mixes seed and card, and
    no share is given for seed 44.
    The three values stand beside every gap: over three seeds the mean gap over pairs is two thirds of the range.
G1  seed 44's crops are the stored pixel run's (control: seed 43's)
G2  the two-seed statements are read_finer.json's (control: the arms exchanged)
G3  every clause comes out of planted numbers (control: a third seed like the others gets none)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft_finer as F                                                        # noqa: E402

TF, RD, R, PX = F.TF, F.RD, F.R, F.PX
CODE = hashlib.sha256(Path(__file__).read_bytes() + F.CODE.encode() + TF.CODE.encode() + RD.CODE.encode()).hexdigest()
OUT, NEW, IMAGES, SAVES = F.BASE / "finer44", 44, ("rebuilt", "finer"), ("score", "loss")
KEYS = ("miou1", "miou2", "miou3", "agree", "right", "wrong_agree")
name = lambda image, seed: F.TMIND.format(image=image, seed=seed)
done = lambda image, seed: json.loads((TF.RUNS / name(image, seed) / "done.json").read_text())
TF.RECORDED[NEW] = TF.RUNS / name("pixels", NEW) / "done.json"                        # the loop checks its crops against this
SAVE = {"score": "best-scoring", "loss": "lowest-loss"}


def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")


# ------------------------------------------------------------------------------------------------- the card and the runs
def cmd_card(a) -> int:
    import torch
    gpu, out, ok = PX.card(a.expect_gpu), {}, True
    for image, other in (("finer", "rebuilt"), ("rebuilt", "finer")):
        d, got = done(image, 42), {}
        f = TF.RUNS / name(image, 42) / d["top_file"]
        if TF.sha(f) != d["top_sha256"]:
            raise SystemExit("the stored weights are not the run's")
        m = TF.build(image, "upernet", [1, 2, 3], 42, pretrained=False)
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        m.cuda().eval()
        P = [None, *(torch.from_numpy(np.asarray(p, np.int64)).cuda() for p in (R.P1, R.P2))]
        for fed in (image, other):
            D, cm = TF.Data(fed), {k: np.zeros((R.NCLS[k],) * 2) for k in (1, 2, 3)}
            val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
            with torch.no_grad():
                for x, y in D.batches(val):
                    x, y = x.cuda(), y.cuda().long()
                    L = y > 0
                    with torch.autocast("cuda", dtype=torch.float16):
                        q = TF.heads(m, TF.forward(m, x, image))
                    for k in cm:
                        t, z = y[L] if k == 3 else P[k][y[L]], q[f"L{k}"].float()
                        c = (z[:, 1:].argmax(1) if z.shape[1] == R.NCLS[k] + 1 else z.argmax(1))[L]
                        cm[k] += torch.bincount((t - 1) * R.NCLS[k] + c, minlength=R.NCLS[k] ** 2).reshape(R.NCLS[k], -1).cpu().numpy()
            got[fed] = {f"L{k}": TF.score(v) for k, v in cm.items()}
        same = lambda g: all(abs(g[k] - d["top_miou"][k]) < 0.1 for k in g)
        out[image] = {"stored": d["top_miou"], "here": got[image], "fed_the_other_image": got[other], "ok": same(got[image]), "ctrl": not same(got[other])}
        ok &= out[image]["ok"] and out[image]["ctrl"]
    TF.put(OUT / "card.json", {"when": TF.now(), "ok": ok, "gpu": gpu, "code_sha256": CODE, **out})
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def cmd_train(a) -> int:
    gated()
    if not (a.smoke or json.loads((OUT / "card.json").read_text())["ok"]):
        raise SystemExit("this card does not read the stored networks as the other one did")
    if a.image == "finer":
        return F.cmd_train(argparse.Namespace(family="finer", image="finer", seed=NEW, smoke=a.smoke, expect_gpu=a.expect_gpu))
    return TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=1e-4, schedule="fixed", seed=NEW, input="rebuilt", levels=[1, 2, 3], smoke=a.smoke,
                                           repeat=False, die_after=0, expect_gpu=a.expect_gpu))


def both_finished() -> dict:
    """Both arms, or neither is read: finished, checked, one card, and seed 44's own start and crops."""
    ref, d = done("pixels", NEW), {i: done(i, NEW) for i in IMAGES}
    for i, x in d.items():
        if x["diverged"] or x["epoch"] != 25 or not (x["wrong_image_ok"] and x["top_ok"] and x["reread_ok"]) or not F.same_start(x, ref["init_sha256"], ref["views"]):
            raise SystemExit(F.FAIL + f"{i}, seed {NEW}: not a finished, checked run from its seed's start and crops")
    if len({x["gpu"] for x in d.values()}) != 1:
        raise SystemExit(F.FAIL + "seed 44's two runs are not one card's")
    return d


def cmd_predict(a) -> int:
    gated(), both_finished()
    return RD.cmd_predict(argparse.Namespace(run=name(a.image, NEW), split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    for i in IMAGES:
        for s in SAVES:
            RD.cmd_count(argparse.Namespace(who=f"{name(i, NEW)}@{s}", ways=None))
    return 0


# ------------------------------------------------------------------------------------------------------- the statements
def words(fr: dict, pf: dict | None) -> dict:
    """terramind_ft_finer's statements. fr: finer minus normal; pf: pixels minus finer, or None."""
    w = {"accuracy": F.back(fr["miou3"]), "levels fit the tree": F.fits(fr["agree"]), "all three right": F.more(fr["right"]), "all three agree on a wrong answer": F.more(fr["wrong_agree"])}
    return w if pf is None else {"accuracy": w.pop("accuracy"), "still lost": F.lost(pf["miou3"]), **w}


def clauses(two: dict, three: dict, own: dict, size: dict, mixed: bool) -> dict:
    """two, three, own: {save: {statement: words}}; size: {save: {statement: seed 44's own difference in words}}."""
    out = {}
    for k in two["score"]:
        c = []
        for s in SAVES:
            at = f"at the {SAVE[s]} save, " if s == "loss" else ""
            if three[s][k] != two[s][k]:
                c.append(f"{at}three seeds would read: {three[s][k]}" + (" (their gap mixes seed and card)" if mixed else ""))
            if k in own[s] and own[s][k] != two[s][k]:
                c.append(f"{at}the third seed alone would read: {own[s][k]}, {size[s][k]}")
        out[k] = two["score"][k] + (" | A third seed, added after the read, does not read the same: " + "; ".join(c) if c else " | The same with a third seed, added after the read")
    return out


def compared(st: dict, seeds: tuple) -> tuple:
    """st: {image: [one stats dict per seed 42, 43, 44]}. finer minus normal and pixels minus finer over these seeds."""
    m = {i: RD.mean([v[j] for j in seeds]) for i, v in st.items()}
    d = lambda x, y: {q: RD.compare(m[x], m[y], q) for q in KEYS}
    return d("finer", "rebuilt"), d("pixels", "finer")


def report(stats: dict, mixed: bool) -> dict:
    two, three, own, size, D = {}, {}, {}, {}, {}
    for s, st in stats.items():
        a, b, c = compared(st, (0, 1)), compared(st, (0, 1, 2)), compared(st, (2,))[0]
        two[s], three[s], own[s] = words(*a), words(*b), words(c, None)
        f = lambda q, n, u: f"{q['difference']:+.{n}f}{u} [{q['ci'][0]:+.{n}f}, {q['ci'][1]:+.{n}f}]"
        size[s] = {"accuracy": f(c["miou3"], 1, " points"), "levels fit the tree": f(c["agree"], 3, ""), "all three right": f(c["right"], 1, " points"), "all three agree on a wrong answer": f(c["wrong_agree"], 1, " points")}
        D[s] = {"two seeds": dict(zip(("finer minus normal", "pixels minus finer"), a)), "three seeds": dict(zip(("finer minus normal", "pixels minus finer"), b)), "seed 44 alone": {"finer minus normal": c},
                "seeds": {i: {q: [float(x[q][0]) for x in v] for q in KEYS} for i, v in st.items()}}
    return {"statements": clauses(two, three, own, size, mixed), "two": two, "three": three, "seed 44 alone": own, "differences": D}


def cmd_read(a) -> int:
    gated(), both_finished()
    W, stats = R.boot_weights(RD.SCENES), {}
    for s in SAVES:
        stats[s] = {i: [RD.stats(RD.load(f"{name(i, k)}@{s}", "alone"), W) for k in (42, 43, 44)] for i in ("rebuilt", "finer", "pixels")}
        for i in IMAGES:
            own, other = F.wrong_l3(name(i, NEW), s)
            if not other < 0.5 * own or abs(own - stats[s][i][2]["miou3"][0]) > 1e-6:
                raise SystemExit(F.FAIL + f"{i}, seed 44, {s}: another crop's image, or the counts do not match the maps")
    gpu = {i: [done(i, k)["gpu"] for k in (42, 43, 44)] for i in ("rebuilt", "finer", "pixels")}
    mixed = len({g for v in gpu.values() for g in v}) > 1
    r = report(stats, mixed)
    col = lambda s, i: [x["miou3"] for x in stats[s][i]]
    low = lambda s: all(R.interval(p[1] - q[1])[0] > 0 for p, q in zip(col(s, "pixels"), col(s, "rebuilt")))
    share = {s: F.share(col(s, "finer"), col(s, "rebuilt"), col(s, "pixels"), low(s))[:2 if mixed else 3] for s in SAVES}
    old = json.loads((F.BASE / "read_finer.json").read_text())["saves"]
    if any(r["two"][s] != old[s]["statements"] for s in SAVES):
        raise SystemExit(F.FAIL + "the two-seed statements are not the stored read's")
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "cards": gpu, "share_won_back_L3_by_seed": share, **r})
    md = [f"# TerraMind on the tokens' images with a third seed, added after the read ({TF.now()}; MM-5B test crops, seeds 42 / 43 / 44)", ""] + [f"- **{k}:** {x}" for k, x in r["statements"].items()]
    md += ["", "Cards: " + "; ".join(f"{i} {' / '.join(g.replace('NVIDIA ', '') for g in v)}" for i, v in gpu.items())]
    for s in SAVES:
        x = r["differences"][s]
        md += ["", f"## {SAVE[s].capitalize()} save", "", "| image | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
        md += [f"| {i} | " + " | ".join(" / ".join(f"{z:.{3 if q == 'agree' else 1}f}" for z in v[q]) for q in KEYS) + " |" for i, v in x["seeds"].items()]
        md += ["", "Share won back at L3, by seed: " + (", ".join(f"{100 * q['point']:.0f}% [{100 * q['ci'][0]:.0f}, {100 * q['ci'][1]:.0f}]" for q in share[s]) or "not quoted")]
        for who in ("three seeds", "seed 44 alone", "two seeds"):
            for n, c in x[who].items():
                md += ["", f"**{n}, {who}**: " + "; ".join(f"{q} {v['difference']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" + ("" if who == "seed 44 alone" else f" (gap {v['largest_seed_gap']:.3f})") for q, v in c.items())]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ------------------------------------------------------------------------------------------------------------ the gate
def cmd_gate(a) -> int:
    r = {}
    tr, ref = PX.e6_dataset("train", NEW), done("pixels", NEW)["views"]
    crops = lambda e: hashlib.sha256(np.asarray([tr.view_at(i, e) for i in range(TF.E * TF.BATCH)], np.int64).tobytes()).hexdigest()
    e = sorted(ref, key=int)[:2]
    r["G1"] = {"ok": all(crops(int(k)) == ref[k] for k in e), "ctrl": all(done("pixels", 43)["views"][k] != ref[k] for k in e), "epochs": e}
    W, old = R.boot_weights(RD.SCENES), json.loads((F.BASE / "read_finer.json").read_text())["saves"]
    st = {s: {i: [RD.stats(RD.load(f"{name(i, k)}@{s}", "alone"), W) for k in (42, 43)] for i in ("rebuilt", "finer", "pixels")} for s in SAVES}
    got = {s: words(*compared(v, (0, 1))) for s, v in st.items()}
    swap = {s: words(*compared({**v, "finer": v["rebuilt"], "rebuilt": v["finer"]}, (0, 1))) for s, v in st.items()}
    r["G2"] = {"ok": all(got[s] == old[s]["statements"] for s in SAVES), "ctrl": all(swap[s] != old[s]["statements"] for s in SAVES)}
    z = np.random.default_rng(0).normal(0, 1, 1000)

    def play(l3=9.0, agree=0.007, right=7.0, wide=0.6, at=SAVES, wrong=-6.0, card=False):
        one = lambda v, k: {"miou1": v["l"], "miou2": v["l"], "miou3": v["l"], "agree": v["a"], "right": v["r"], "wrong_agree": v["w"]} | {"_": k}
        mk = lambda v, k: {q: (x, x + (0.001 if q == "agree" else 1) * k * z) for q, x in one(v, k).items() if q != "_"}
        base, pix = {"l": 32.0, "a": 0.94, "r": 70.0, "w": 24.0}, {"l": 57.0, "a": 0.97, "r": 85.0, "w": 12.0}
        up = lambda d, a_, r_, w_: {"l": 32.0 + d, "a": 0.94 + a_, "r": 70.0 + r_, "w": 24.0 + w_}
        usual = lambda j: up(9.0 + j, 0.007, 7.0, -6.0)
        full = {}
        for s in SAVES:
            third = up(l3, agree, right, wrong) if s in at else usual(0)
            full[s] = {"rebuilt": [mk(base, 0)] * 3, "finer": [mk(usual(-1), .3), mk(usual(1), .3), mk(third, wide)], "pixels": [mk(pix, .3)] * 3}
        return report(full, card)["statements"]
    said = lambda x: {k: " ".join(("loss:" if c.startswith("at the lowest-loss") else "score:") + ("alone" if "third seed alone" in c else "three") for c in v.split("does not read the same: ")[1].split("; "))
                      if "does not read the same" in v else "" for k, v in x.items()}
    none = dict.fromkeys(("accuracy", "still lost", "levels fit the tree", "all three right", "all three agree on a wrong answer"), "")
    own, both = "score:alone loss:alone", "score:three score:alone loss:three loss:alone"
    P = {"like the others": play(), "under 3 points": play(l3=2.0), "reaches 0": play(l3=1.0, wide=1.0), "far off": play(l3=-20.0), "less consistent": play(agree=-0.1),
         "right falls": play(right=-1.0), "at the other save only": play(l3=2.0, at=("loss",)), "no longer fewer": play(wrong=0.0)}
    want = {"like the others": none, "under 3 points": none | {"accuracy": own}, "reaches 0": none | {"accuracy": own}, "far off": none | {"accuracy": both},
            "less consistent": none | {"levels fit the tree": both}, "right falls": none | {"all three right": both}, "at the other save only": none | {"accuracy": "loss:alone"},
            "no longer fewer": none | {"all three agree on a wrong answer": both}}
    G = {k: said(v) for k, v in P.items()}
    r["G3"] = {"ok": all({q: t for q, t in G[k].items() if q != "still lost"} == {q: t for q, t in want[k].items() if q != "still lost"} for k in want), "ctrl": G["far off"] != none and G["like the others"] == none and "seed and card" in play(l3=-20.0, card=True)["accuracy"] and "seed and card" not in P["far off"]["accuracy"],
               "got": G, "example": [P["under 3 points"]["accuracy"], P["far off"]["accuracy"], P["like the others"]["levels fit the tree"]]}
    ok = all(q["ok"] and q["ctrl"] for q in r.values())
    TF.put(OUT / "gate.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, **r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "card", "train", "predict", "count", "read")}
    for n in ("card", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("train", "predict"):
        p[n].add_argument("--image", choices=IMAGES, required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    a = ap.parse_args()
    return {"gate": cmd_gate, "card": cmd_card, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
