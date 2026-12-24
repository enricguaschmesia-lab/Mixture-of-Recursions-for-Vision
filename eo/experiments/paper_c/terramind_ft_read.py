#!/usr/bin/env python
"""Paper C, TerraMind-B (one decoder per level) against our decoder on MM-5B: TerraMind's maps, and one read for both models.

    predict --run NAME --save score|loss --split val|test (mor env)   TerraMind's maps; test needs OUT/GO_TEST
    count   --who ours_42|ours_43|NAME@score|NAME@loss    (CPU)       per-scene counts of one model's maps on the test crops
            --who NAME1+NAME2+NAME3@score|loss                        the same for three networks, each trained on one level only
    lead                                                  (CPU)       does the condition for retuning our own recipe fire? (selection crops)
    check                                                 (CPU)       our counts give our stored numbers (control: another crop's maps)
    selftest                                              (CPU)       the counts and the verdicts on made-up input
    read                                                  (CPU)       the pairs A-E and the verdicts; test is opened here, once
A TerraMind run is read at two saves: `score`, its best selection mIoU, gives the verdict; `loss`, its lowest selection loss, is beside.

Everything is counted by `tally`, for both models: each scene's confusion matrices, agreement with the tree and its chance (the levels
of three different crops, consistency_step6_read's own pairing), all three levels right, and all three agreeing on a wrong path.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1]), str(HERE)]
import consistency_step6_read as R                                                   # noqa: E402
import terramind_ft as TF                                                            # noqa: E402

OUT = TF.OUT
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OURS = {"ours_42": "s5_42", "ours_43": "s5_43"}
MAPS5 = R.OUT / "maps"
LV = (1, 2, 3)
COMMON3 = (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 14, 18)                             # the L3 classes with at least 1% of the training labels
SIZE, SCENES, COUNTS, SELECTION, PREFIX = 224, 29, OUT / "counts", OUT / "ours_selection" / "score.json", ""
STORED, RELEASED, TITLE = R.OUT / "read_all.json", "mm5b_pixels_all_unet_lr2e-05_fixed_s42", "MM-5B's test crops"
X_FLOOR = {"score": 3.0, "loss": 3.0}                                         # the retuning condition's X is never below this, by save
SAVES = {"score": ("top_file", "top_sha256"), "loss": ("best_file", "best_sha256")}


# ------------------------------------------------------------------------------------------- TerraMind's maps
def cmd_predict(a) -> int:
    import torch
    gpu = TF.PX.card(a.expect_gpu)
    if a.split == "test" and not (OUT / f"{PREFIX}GO_TEST").exists():
        raise SystemExit(f"test is opened once, when every arm is trained: no {PREFIX}GO_TEST")
    rd = TF.RUNS / a.run
    d = json.loads((rd / "done.json").read_text())
    out = rd / f"maps_{a.split}_{a.save}"
    file, want = (d[k] for k in SAVES[a.save])
    if (out / "metadata.json").exists():
        print("done already")
        return 0
    out.mkdir(exist_ok=True)
    cfg = d["cfg"]
    if TF.sha(rd / file) != want:
        raise SystemExit("the saved weights are not the run's")
    m = TF.build(cfg["input"], cfg["decoder"], cfg["levels"], cfg["seed"], pretrained=False)
    m.load_state_dict(torch.load(rd / file, map_location="cpu", weights_only=True))
    m.cuda().eval()
    D = TF.Data(cfg["input"])
    views = np.sort(D.v.view[D.v.split == a.split].to_numpy())
    if a.limit:
        views = views[:a.limit]
    n, levels = len(views), cfg["levels"]
    P1, P2 = (torch.from_numpy(p[1:].astype(np.int64) - 1).cuda() for p in (R.P1, R.P2))
    new = lambda name, *s: np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.uint8, (n, *s, SIZE, SIZE))
    A = {f"argmax_L{k}": new(f"argmax_L{k}") for k in levels}
    W = {f"wrong_L{k}": new(f"wrong_L{k}") for k in levels}
    full = levels == [1, 2, 3]
    if full:
        A["best_path_L3"] = new("best_path_L3")
        if cfg["input"] != "tokens":                                          # a turned crop's codes are not stored
            A |= {f"turns_L{k}": new(f"turns_L{k}") for k in levels}
        if a.draws:
            A |= {f"draws_L{k}": new(f"draws_L{k}", 8) for k in levels}
    g = torch.Generator("cuda").manual_seed(cfg["seed"])

    def probs(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = TF.heads(m, TF.forward(m, x, cfg["input"]))
        if not all(bool(torch.isfinite(q).all()) for q in o.values()):
            raise SystemExit("non-finite logits")
        return {int(k[1]): q.float()[:, 1:].softmax(1) for k, q in o.items()}      # class 0, "unlabelled", is never an answer
    put8 = lambda name, i, t: A[name].__setitem__(slice(i, i + len(t)), (t + 1).to(torch.uint8).cpu().numpy())
    expected = np.zeros(n)                                                    # one draw a level: the expected agreement, all pixels
    from eo.geobench.s2 import dihedral
    sig = R.derangement(n, 0)
    for i in range(0, n, 32):
        x = torch.from_numpy(np.stack([D.image(v) for v in views[i:i + 32]])).cuda()
        p = probs(x)
        for k in levels:
            put8(f"argmax_L{k}", i, p[k].argmax(1))
        if full:
            lp = {k: q.clamp_min(1e-12).log() for k, q in p.items()}
            put8("best_path_L3", i, (lp[3] + lp[2][:, P2] + lp[1][:, P1]).argmax(1))
            expected[i:i + len(x)] = (p[3] * p[2][:, P2] * p[1][:, P1]).sum(1).mean((1, 2)).cpu().numpy()
            if a.draws:
                for k in levels:
                    q = p[k].permute(0, 2, 3, 1).reshape(-1, p[k].shape[1])
                    s = torch.multinomial(q, 8, replacement=True, generator=g).reshape(len(x), SIZE, SIZE, 8).permute(0, 3, 1, 2)
                    put8(f"draws_L{k}", i, s)
            if "turns_L1" in A:
                acc = p
                for t in range(1, 8):
                    z = probs(dihedral(x, t))
                    back = lambda q: torch.rot90(q.flip(-1) if t >= 4 else q, -(t % 4), dims=(-2, -1))
                    acc = {k: acc[k] + back(z[k]) for k in levels}
                for k in levels:
                    put8(f"turns_L{k}", i, acc[k].argmax(1))
        w = probs(torch.from_numpy(np.stack([D.image(v) for v in views[sig[i:i + 32]]])).cuda())
        for k in levels:
            W[f"wrong_L{k}"][i:i + len(x)] = (w[k].argmax(1) + 1).to(torch.uint8).cpu().numpy()
    A |= W
    for q in A.values():
        q.flush()
    np.save(out / "expected_agreement.npy", expected)
    TF.put(out / "metadata.json", {"when": TF.now(), "gpu": gpu, "run": a.run, "split": a.split, "n": n, "save": a.save, "weights_sha256": want,
                                   "views_sha256": hashlib.sha256(views.astype(np.int64).tobytes()).hexdigest(), "code_sha256": CODE,
                                   "maps_sha256": {k: TF.sha(out / f"{k}.npy") for k in A}})
    print(f"{a.run}: {n} crops, {a.split}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- the counting
def tally(maps, truth3, scene, S: int, sig) -> dict:
    """maps(i) -> (L1, L2, L3) of crop i, each (H, W), classes from 1. Per scene: labelled pixels, confusions, agreement and its
    chance (L1 of crop i, L2 of sig(i), L3 of sig(sig(i))), all right, agreeing on a wrong path; and all right per true L3 class."""
    ncls, p1, p2 = R.NCLS, R.P1, R.P2
    n3 = ncls[3]
    z = {"lab": np.zeros(S), "v": np.zeros(S), "c": np.zeros(S), "right": np.zeros(S), "wrong_agree": np.zeros(S),
         "right_by": np.zeros((S, n3)), "lab_by": np.zeros((S, n3))} | {f"cm{k}": np.zeros((S, ncls[k], ncls[k])) for k in LV}
    for i in range(len(scene)):
        s, t3 = scene[i], np.asarray(truth3[i])
        L = t3 > 0
        t3 = t3[L]
        t = {1: p1[t3], 2: p2[t3], 3: t3}
        a, b, c = (np.asarray(q)[L] for q in maps(i))
        b1, c2 = np.asarray(maps(sig[i])[1])[L], np.asarray(maps(sig[sig[i]])[2])[L]
        ok = (p2[c] == b) & (p1[c] == a)
        right = (a == t[1]) & (b == t[2]) & (c == t[3])
        z["lab"][s] += L.sum()
        z["v"][s] += ok.sum()
        z["c"][s] += ((p2[c2] == b1) & (p1[c2] == a)).sum()
        z["right"][s] += right.sum()
        z["wrong_agree"][s] += (ok & ~right).sum()
        z["right_by"][s] += np.bincount(t3[right] - 1, minlength=n3)
        z["lab_by"][s] += np.bincount(t3 - 1, minlength=n3)
        for k, q in zip(LV, (a, b, c)):
            if q.size and (q.min() < 1 or q.max() > ncls[k]):
                raise ValueError(f"crop {i}: L{k} outside 1..{ncls[k]}")
            z[f"cm{k}"][s] += np.bincount((t[k].astype(np.int64) - 1) * ncls[k] + q - 1, minlength=ncls[k] ** 2).reshape(ncls[k], -1)
    return z


def ways(who: str):
    """name of the decision -> maps(i), for one model on the test crops."""
    ld = lambda p: np.load(p, mmap_mode="r")
    if who in OURS:
        d = MAPS5 / OURS[who]
        x = {("dir", k): ld(d / f"dir{k}_L{k}.npy") for k in LV} | {("chain", k): ld(d / f"chain_L{k}.npy") for k in LV}
        alone = lambda i: tuple(R.vote(np.asarray(x["dir", k][i]), R.NCLS[k]) for k in LV)

        def path(i):
            return R.valid_path_rule(*(np.asarray(x["dir", k][i]) for k in LV))

        def tree(i):
            c = R.vote(np.asarray(x["dir", 3][i]), R.NCLS[3])
            return R.P1[c], R.P2[c], c
        return {"alone": alone, "sequence": lambda i: R.joint_vote(*(np.asarray(x["chain", k][i]) for k in LV)), "tree": tree, "path": path} \
            | {f"one_{w}_{j}": (lambda i, w=w, j=j: tuple(np.asarray(x[w, k][i][j]) for k in LV)) for w in ("dir", "chain") for j in range(8)}
    run, save = who.split("@")
    d = TF.RUNS / run / f"maps_test_{save}"
    f = lambda s: [ld(d / f"{s}_L{k}.npy") for k in LV]
    levels = json.loads((TF.RUNS / run / "done.json").read_text())["cfg"]["levels"]
    L3 = ld(d / "argmax_L3.npy")
    from_tree = lambda m: (lambda i: (R.P1[m[i]], R.P2[m[i]], m[i]))
    out = {"tree": from_tree(L3)}
    if levels == [1, 2, 3]:
        a, w = f("argmax"), f("wrong")
        out |= {"alone": lambda i: tuple(q[i] for q in a), "path": from_tree(ld(d / "best_path_L3.npy")), "wrong": lambda i: tuple(q[i] for q in w)}
        if (d / "turns_L1.npy").exists():
            t = f("turns")
            out["turns"] = lambda i: tuple(q[i] for q in t)
        if (d / "draws_L1.npy").exists():
            q8 = f("draws")
            out |= {f"one_dir_{j}": (lambda i, j=j: tuple(q[i][j] for q in q8)) for j in range(8)}
    return out


def cached(maps):
    """maps(i) remembered for the crops the chance pairing asks for twice more."""
    from functools import lru_cache
    return lru_cache(maxsize=None)(lambda i: tuple(np.array(q, np.uint8) for q in maps(int(i))))


def separate(who: str):
    """ways() for three networks that share nothing, each trained on one level: who is "L1 run+L2 run+L3 run@save"."""
    names, save = who.split("@")
    runs = names.split("+")
    if [json.loads((TF.RUNS / n / "done.json").read_text())["cfg"]["levels"] for n in runs] != [[k] for k in LV]:
        raise SystemExit(f"{who}: not one network for L1, one for L2 and one for L3")
    m = {s: [np.load(TF.RUNS / n / f"maps_test_{save}" / f"{s}_L{k}.npy", mmap_mode="r") for n, k in zip(runs, LV)] for s in ("argmax", "wrong")}
    return {"alone": lambda i: tuple(q[i] for q in m["argmax"]), "wrong": lambda i: tuple(q[i] for q in m["wrong"])}


COUNTING = hashlib.sha256("".join(inspect.getsource(f) for f in (tally, ways, cached)).encode()).hexdigest()
COUNTING_SEPARATE = hashlib.sha256((COUNTING + inspect.getsource(separate)).encode()).hexdigest()


def counting(who: str) -> str:
    return COUNTING_SEPARATE if "+" in who else COUNTING


def cmd_count(a) -> int:
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r")
    sig = R.derangement(len(v), 0)
    W, out = (separate if "+" in a.who else ways)(a.who), COUNTS
    out.mkdir(parents=True, exist_ok=True)
    for name in (a.ways.split(",") if a.ways else W):
        f = out / f"{a.who}__{name}.npz"
        if f.exists() and str(np.load(f)["code"]) == counting(a.who):
            continue
        t = time.time()
        z = tally(cached(W[name]), truth, scene, len(names), sig)             # 3,389 x 3 maps of 50 KB: 0.5 GB
        np.savez(f, code=counting(a.who), scenes=np.array(names), **z)
        print(f"{a.who} {name}: {time.time() - t:.0f} s", flush=True)
    return 0


def load(who: str, way: str) -> dict:
    z = dict(np.load(COUNTS / f"{who}__{way}.npz"))
    if str(z.pop("code")) != counting(who):
        raise SystemExit(f"{who} {way}: counted by another version")
    return z


# ------------------------------------------------------------------------------------------------ the statistics
def class_iou(cm: np.ndarray) -> np.ndarray:
    """(..., n, n) -> (..., n) each class's IoU; nan where it is neither in the labels nor written."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    d = cm.sum(-2) + cm.sum(-1) - tp
    return np.where(d > 0, tp / np.where(d > 0, d, 1), np.nan)


def common_miou(cm_s: np.ndarray, W: np.ndarray) -> tuple:
    """L3 mIoU over COMMON3 only; every other class still counts as a wrong answer there. Deciding nothing."""
    ix = np.array(COMMON3) - 1
    one = lambda cm: 100 * np.nanmean(class_iou(cm)[..., ix], -1)
    return one(cm_s.sum(0)), one(np.einsum("bs,sij->bij", W, cm_s))


def stats(z: dict, W: np.ndarray) -> dict:
    """measure -> (point, replicates)."""
    r = lambda k: (z[k].sum() / z["lab"].sum(), (W @ z[k]) / (W @ z["lab"]))
    v, c = r("v"), r("c")
    out = {f"miou{k}": tuple(np.asarray(q) * 100 for q in R.miou_stat(z[f"cm{k}"], W)) for k in LV}
    out["miou3_common"] = common_miou(z["cm3"], W)
    out |= {"agree": (R.cc(v[0], c[0]), R.cc(v[1], c[1])), "agree_share": tuple(100 * q for q in v),
            "right": tuple(100 * q for q in r("right")), "wrong_agree": tuple(100 * q for q in r("wrong_agree"))}
    share = z["lab_by"].sum(0) > 0
    rb = lambda w: 100 * np.where((w @ z["lab_by"]) > 0, (w @ z["right_by"]) / np.maximum(w @ z["lab_by"], 1), 0)[..., share].mean(-1)
    out["right_classes_equal"] = (rb(np.ones(len(z["lab"]))), rb(W))
    return out


def mean(xs: list) -> dict:
    """Seeds -> per measure the mean, its replicates, and the seeds' values."""
    return {k: {"point": float(np.mean([x[k][0] for x in xs])), "reps": np.mean([x[k][1] for x in xs], 0), "seeds": [float(x[k][0]) for x in xs]} for k in xs[0]}


def seed_gap(x: list) -> float:
    """The mean absolute difference over all pairs of seeds: the plain gap for two, and it does not grow with their number."""
    return float(np.mean([abs(a - b) for i, a in enumerate(x) for b in x[i + 1:]])) if len(x) > 1 else 0.0


def compare(t: dict, o: dict, k: str) -> dict:
    """TerraMind minus ours on one measure: the difference, its interval, and whether it exceeds both seed gaps."""
    d, ci = t[k]["point"] - o[k]["point"], R.interval(t[k]["reps"] - o[k]["reps"])
    gap = max(seed_gap(q[k]["seeds"]) for q in (t, o))
    return {"terramind": t[k]["point"], "ours": o[k]["point"], "seeds": [t[k]["seeds"], o[k]["seeds"]], "difference": d, "ci": ci,
            "largest_seed_gap": gap, "over_gaps": abs(d) > gap}


def accuracy(c: dict) -> str:
    if c["ci"][0] <= 0 <= c["ci"][1]:
        return "level"
    who = "TerraMind" if c["difference"] > 0 else "ours"
    return f"{who} more accurate" if c["over_gaps"] else f"{who} ahead by about a seed gap"


def agreement(c: dict, bar: float = 0.02) -> str:
    lo, hi = c["ci"]
    if lo > bar and c["over_gaps"]:
        return "TerraMind more consistent"
    if hi < -bar and c["over_gaps"]:
        return "TerraMind less consistent"
    return "as consistent" if lo > -bar else "not settled"


def triples(arms: dict) -> list:
    """The networks trained on one level only, put together by seed: every seed that all three levels have."""
    by = [{n[-3:]: n for n in arms.get(f"L{k}_only", [])} for k in LV]
    return ["+".join(b[s] for b in by) for s in sorted(set(by[0]) & set(by[1]) & set(by[2]))]


def explains(c: dict) -> str:
    """A part of the L3 gap is named only if it is at least 3 points with its interval above 0 (plan, Section 7)."""
    return "named" if c["difference"] >= 3 and c["ci"][0] > 0 else "not named"


def gap_share(pixels: list, tokens: list, ours: list, word: str) -> list:
    """Seed by seed, the part of TerraMind's lead over our mean that is lost with our tokens. Quoted only where that part may be named."""
    o = float(np.mean(ours))
    return [(x - y) / (x - o) if word == "named" and x > o else None for x, y in zip(pixels, tokens)]


def opposite(a: dict, d: dict) -> bool:
    """Pairs A and D point opposite ways: one says one model is ahead, the other says the other."""
    side = lambda c: 0 if c["ci"][0] <= 0 <= c["ci"][1] else (1 if c["difference"] > 0 else -1)
    return side(a) * side(d) < 0


# --------------------------------------------------------------------------------------------------- the checks
def cmd_selftest(a) -> int:
    rng = np.random.default_rng(0)
    n, S, ok, (n1, n2, n3) = 40, 5, {}, (R.NCLS[k] for k in LV)
    scene, sig = np.arange(n) % S, R.derangement(n, 0)
    t3 = rng.integers(0, n3 + 1, (n, 16, 16)).astype(np.uint8)
    f3 = np.maximum(t3, 1)
    W = R.boot_weights(S, 200)
    true = tally(lambda i: (R.P1[f3[i]], R.P2[f3[i]], f3[i]), t3, scene, S, sig)
    s = stats(true, W)
    ok["true_maps_read_100"] = all(abs(s[k][0] - 100) < 1e-9 for k in ("miou1", "miou2", "miou3", "right", "agree_share")) and abs(s["agree"][0] - 1) < 1e-9
    other = np.array([0] + [next(c for c in range(1, n2 + 1) if R.P12[c] != R.P12[k]) for k in range(1, n2 + 1)], np.uint8)
    half = np.arange(256).reshape(16, 16) % 2 == 0
    b = lambda i: np.where(half, other[R.P2[f3[i]]], R.P2[f3[i]])
    z = tally(lambda i: (R.P1[f3[i]], b(i), f3[i]), np.where(t3 > 0, t3, 1).astype(np.uint8), scene, S, sig)
    ok["half_wrong_parent_reads_half"] = z["v"].sum() / z["lab"].sum() == 0.5
    r3 = rng.integers(1, n3 + 1, t3.shape).astype(np.uint8)
    r1, r2 = rng.integers(1, n1 + 1, t3.shape).astype(np.uint8), rng.integers(1, n2 + 1, t3.shape).astype(np.uint8)
    u = stats(tally(lambda i: (r1[i], r2[i], r3[i]), t3, scene, S, sig), W)
    ok["unrelated_maps_agree_by_chance"] = abs(u["agree"][0]) < 0.02
    # against the step's own slower formulas, on random draws
    z2 = tally(lambda i: (r1[i], r2[i], r3[i]), t3, scene, S, sig)
    i1 = sig
    L = t3 > 0
    ok["equals_the_steps_formulas"] = z2["v"].sum() == R.valid3(r1, r2, r3)[L].sum() and z2["c"].sum() == R.valid3(r1, r2[i1], r3[i1[i1]])[L].sum()
    c = lambda d, lo, hi, over=True: {"difference": d, "ci": [lo, hi], "over_gaps": over}
    ok["accuracy_words"] = [accuracy(c(9, 5, 13)), accuracy(c(9, 5, 13, False)), accuracy(c(1, -1, 3)), accuracy(c(-9, -12, -5))] == \
        ["TerraMind more accurate", "TerraMind ahead by about a seed gap", "level", "ours more accurate"]
    ok["agreement_words"] = [agreement(c(.1, .05, .15)), agreement(c(.1, .05, .15, False)), agreement(c(-.1, -.15, -.05)), agreement(c(0, -.01, .01)), agreement(c(0, -.05, .05))] == \
        ["TerraMind more consistent", "as consistent", "TerraMind less consistent", "as consistent", "not settled"]
    ok["retuning_condition"] = [fires(x, g) for x, g in ((2, 0), (3.5, 0), (3.5, 5), (-1, 5), (6, 5))] == [True, False, True, False, False]
    ok["clearly_ahead"] = [clearly_ahead(*x) for x in (([30, 31], [30, 31], [25, 25.5]), ([26, 25.4], [26, 25.4], [25, 25.5]), ([24], [30, 24], [25, 25]), ([30], [40, 30], [25, 25]))] == \
        [True, False, False, False]
    ok["one_network_a_level"] = triples({"L1_only": ["a_s42", "a_s43"], "L2_only": ["b_s43", "b_s42"], "L3_only": ["c_s42", "c_s43", "c_s44"]}) == \
        ["a_s42+b_s42+c_s42", "a_s43+b_s43+c_s43"] and triples({"L3_only": ["c_s42"]}) == [] and counting("a+b+c@score") != counting("a@score") == COUNTING
    ok["seed_gap"] = np.allclose([seed_gap(x) for x in ([40, 48], [40, 44, 48], [40, 48, 40, 48, 44])], [8, 16 / 3, 4.8]) and seed_gap([1, 2, 6]) != 5
    ok["input_words"] = [explains({"difference": d, "ci": [lo, 9]}) for d, lo in ((5, 1), (2.9, 1), (5, -1), (-5, -9))] == ["named"] + ["not named"] * 3
    ok["gap_share"] = gap_share([40, 41, 42], [30, 33], [20, 20], "named") == [.5, 8 / 21] and gap_share([40], [30], [20], "not named") == [None] == gap_share([19], [18], [20], "named")
    ok["best_against_best"] = [opposite(c(*x), c(*y)) for x, y in (((3, 1, 5), (-3, -5, -1)), ((3, 1, 5), (3, 1, 5)), ((3, 1, 5), (-1, -3, 1)))] == [True, False, False]
    cm, w1 = true["cm3"].copy(), np.ones((1, S))
    rare = [k for k in range(1, n3 + 1) if k not in COMMON3]
    keep = common_miou(cm, w1)[0]
    cm[:, rare[0] - 1, rare[1] - 1] += 1000                                   # rare classes taken for one another: only the full mean falls
    down = 100 * float(R.miou(cm.sum(0)))
    cm[:, COMMON3[0] - 1, rare[0] - 1] += 1000                                # a common class missed: both fall
    ok["rare_classes_left_out"] = keep == 100 > down and common_miou(true["cm3"], w1)[1][0] == 100 and common_miou(cm, w1)[0] < 100 and len(COMMON3) + len(rare) == n3
    ok["both_saves"] = [final(*x) for x in (("level", "level"), ("level", "TerraMind more accurate"), ("TerraMind more accurate", "level"), ("level", "ours more accurate"),
                                            ("TerraMind less consistent", "as consistent"), ("ours more accurate", "level"))] == \
        ["level", "depends on which save is read", "TerraMind more accurate", "level"] + ["depends on which save is read"] * 2
    ok = {k: bool(x) for k, x in ok.items()}
    print(json.dumps(ok, indent=1))
    TF.put(OUT / f"{PREFIX}read_selftest.json", {"when": TF.now(), "ok": all(ok.values()), "code_sha256": CODE, **ok})
    return 0 if all(ok.values()) else 1


def cmd_check(a) -> int:
    """Our stored numbers from this script's counts, for both seeds; the control reads each crop against another crop's map."""
    ref = json.loads(STORED.read_text())
    W = R.boot_weights(SCENES)
    bad, rows = [], []
    for who, m in OURS.items():
        q = ref["models"][m] if "models" in ref else ref[m]
        A, B, T, P = (stats(load(who, w), W) for w in ("alone", "sequence", "tree", "path"))
        want = {f"alone miou{k}": (A[f"miou{k}"], q["miou"]["dir"][str(k)], 100) for k in LV} \
            | {f"tree miou{k}": (T[f"miou{k}"], q["miou"]["derive"][str(k)], 100) for k in LV} \
            | {f"path miou{k}": (P[f"miou{k}"], q["miou"]["vpr"][str(k)], 100) for k in LV} \
            | {"sequence agreement": (B["agree"], q["chain"]["joint_vote"]["cc"], 1), "sequence all right": (B["right"], q["chain"]["joint_vote"]["full_path_acc"], 100),
               "alone all right": (A["right"], q["full_path_acc_vote"]["dir"], 100), "tree all right": (T["right"], q["full_path_acc_vote"]["derive"], 100)}
        for k, (got, w, u) in want.items():
            ci = R.interval(got[1])
            good = abs(got[0] - u * w["point"]) < 1e-9 * u and all(abs(x - u * y) < 1e-6 * u for x, y in zip(ci, w["ci"]))
            rows.append((who, k, float(got[0]), u * w["point"], bool(good)))
            bad += [] if good else [(who, k)]
    v = R.test_views()
    scene, _ = R.scene_index(v, np.arange(len(v)))
    truth = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r")
    d3, n3 = np.load(MAPS5 / next(iter(OURS.values())) / "dir3_L3.npy", mmap_mode="r"), R.NCLS[3]
    cm, other = np.zeros((n3, n3)), R.derangement(len(v), 0)
    for i in range(400):
        t = np.asarray(truth[i])
        L = t > 0
        cm += np.bincount((t[L].astype(np.int64) - 1) * n3 + R.vote(np.asarray(d3[other[i]]), n3)[L] - 1, minlength=n3 * n3).reshape(n3, n3)
    ctl = 100 * float(R.miou(cm))
    ok = not bad and ctl < 0.8 * rows[2][2]
    for r in rows:
        print(*r)
    print("control, 400 crops against another crop's map, L3:", round(ctl, 2), "PASS" if ok else f"FAIL {bad}")
    TF.put(OUT / f"{PREFIX}read_check.json", {"when": TF.now(), "ok": bool(ok), "code_sha256": CODE, "rows": rows, "ctrl_other_crop_L3": ctl})
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------- the read
def fires(lead: float, tuned: float) -> bool:
    """Our recipe is retuned when TerraMind's L3 lead on the selection crops is one that tuning could make: above 0, at most X."""
    return 0 < lead <= max(3.0, tuned)


def clearly_ahead(x: list, t: list, o: list) -> bool:
    """TerraMind's lead is larger than both models' seed gaps. x: the seeds read here; t: all TerraMind's final seeds; o: ours."""
    return float(np.mean(x) - np.mean(o)) > max(seed_gap(t), seed_gap(o))


def cmd_lead(a) -> int:
    """Mean L3 mIoU on the selection crops, TerraMind minus ours, against X: the larger of X_FLOOR and what tuning gained TerraMind at L3
    (the chosen setting minus RELEASED, seed 42, the same length). Read at both saves, on all final seeds and, if it ran, on seed 44
    alone, which chose nothing. Fires if any reading does."""
    ours = json.loads(SELECTION.read_text())
    if not ours["ok"]:
        raise SystemExit("our selection score's control failed")
    o = [m["L3"]["full"] for m in ours["models"].values()]
    arms, out = json.loads((OUT / f"{PREFIX}arms.json").read_text()), {}
    released = arms.get("reference", RELEASED)
    run = lambda n: json.loads((TF.RUNS / n / "done.json").read_text())
    for save in SAVES:
        l3 = lambda d: d["miou"][str(TF.top_epoch(d["miou"], d["hist"]))]["L3"] if save == "score" else d["best"]["miou"]["L3"]
        t = {n[-3:]: l3(run(n)) for n in arms["pixels"]}
        gain = t["s42"] - l3(run(released))
        for who, x in [("all seeds", list(t.values()))] + ([("seed 44, unpicked", [t["s44"]])] if "s44" in t else []):
            lead = float(np.mean(x) - np.mean(o))
            out[f"{save}, {who}"] = {"terramind_L3": t, "ours_L3": o, "lead": lead, "X": max(X_FLOOR[save], gain), "fires": fires(lead, max(X_FLOOR[save], gain)),
                                    "seed_gaps": [seed_gap(list(t.values())), seed_gap(o)], "clearly_ahead": clearly_ahead(x, list(t.values()), o)}
    rows = list(out.values())
    out["fires"], out["terramind_clearly_ahead_everywhere"] = any(x["fires"] for x in rows), all(x["clearly_ahead"] for x in rows)
    TF.put(OUT / f"{PREFIX}lead.json", {"when": TF.now(), "code_sha256": CODE, **out})
    print(json.dumps(out, indent=1))
    return 0


#: what every map is shown with: accuracy, agreement, all three right, all three agreeing on a wrong answer
FRONT = {"miou1": "L1 mIoU", "miou2": "L2 mIoU", "miou3": "L3 mIoU", "agree": "agreement (0 chance, 1 always)", "right": "all three right, %", "wrong_agree": "agree on a wrong answer, %"}
show = lambda q: " | ".join(f"{q[k]:.{3 if k == 'agree' else 2}f}" for k in FRONT)
KEYS = ("miou1", "miou2", "miou3", "miou3_common", "agree", "agree_share", "right", "wrong_agree", "right_classes_equal")


def one_read(arms: dict, save: str, W: np.ndarray) -> dict:
    """Every pair and the verdict, with the TerraMind arms at one save."""
    at = lambda runs: [f"{n}@{save}" for n in runs]
    get = lambda whos, way: mean([stats(load(w, way), W) for w in whos])
    ours, tm = list(OURS), at(arms["pixels"])
    three = at(triples(arms))
    for n in [*at([n for k in ("pixels", "tokens", "rebuilt") for n in arms.get(k, [])]), *three]:
        wr, al = (stats(load(n, y), W[:2]) for y in ("wrong", "alone"))
        for k in LV if "+" in n else (3,):                                    # separate networks: each is checked at its own level
            if not wr[f"miou{k}"][0] < 0.5 * al[f"miou{k}"][0]:
                raise SystemExit(f"{n}: on another crop's image L{k} still reads {wr[f'miou{k}'][0]:.1f} of {al[f'miou{k}'][0]:.1f}: the read is invalid")
    alone, ours_alone = get(tm, "alone"), get(ours, "alone")
    pairs = {"A. each level alone": (alone, ours_alone), "B. TerraMind alone, ours in sequence": (alone, get(ours, "sequence")),
             "C. L3 with parents from the tree": (get(tm, "tree"), get(ours, "tree")), "D. best path of the tree": (get(tm, "path"), get(ours, "path"))}
    if arms.get("tokens"):
        k = get(at(arms["tokens"]), "alone")
        pairs |= {"A, TerraMind from our tokens": (k, ours_alone), "TerraMind, pixels minus tokens": (alone, k)}
    if arms.get("L3_only"):
        pairs["TerraMind trained on L3 only, minus trained on three, both by the tree"] = (get(at(arms["L3_only"]), "tree"), get(tm, "tree"))
    if arms.get("rebuilt"):
        pairs["A, TerraMind from the image rebuilt from our tokens"] = (get(at(arms["rebuilt"]), "alone"), ours_alone)
    if three:                                                                 # what sharing one encoder does; decides nothing
        sep = get(three, "alone")
        pairs |= {"TerraMind, one shared encoder minus three separate networks": (alone, sep), "A, three separate TerraMind networks": (sep, ours_alone)}
    pairs["TerraMind over 8 turns, ours a vote of 8"] = (get(tm, "turns"), ours_alone)
    ones = {}
    for name, whos, way in (("TerraMind", tm, "dir"), ("ours alone", ours, "dir"), ("ours in sequence", ours, "chain")):
        x = [stats(load(w, f"one_{way}_{j}"), W[:2]) for w in whos for j in range(8)]
        ones[name] = {k: float(np.mean([q[k][0] for q in x])) for k in KEYS}
    res = {n: {k: compare(t, o, k) for k in KEYS} for n, (t, o) in pairs.items()}
    A, B = res["A. each level alone"], res["B. TerraMind alone, ours in sequence"]
    v = {f"accuracy L{k}": accuracy(A[f"miou{k}"]) for k in LV} | {"agreement, like for like": agreement(A["agree"]), "agreement, against our sequence": agreement(B["agree"])}
    D = res["D. best path of the tree"]
    extra = {"depends_on_how_the_map_is_read_out": [f"L{k}" for k in LV if opposite(A[f"miou{k}"], D[f"miou{k}"])],
             "class_iou_L3": {w: np.round(100 * class_iou(load(w, "alone")["cm3"].sum(0)), 2).tolist() for w in [*tm, *ours]}}
    if arms.get("tokens"):                                                    # what the input explains at L3, a line of its own, seed by seed
        p, q = res["TerraMind, pixels minus tokens"]["miou3"], res["A, TerraMind from our tokens"]["miou3"]
        word = explains if arms.get("tokens_tuned", True) else lambda c: "no claim: our tokens' rate was not tuned"
        extra["what_the_input_explains_L3"] = {"pixels": p["seeds"][0], "our_tokens": p["seeds"][1], "ours": q["seeds"][1],
                                               "pixels_minus_tokens": [p["difference"], p["ci"], word(p)], "tokens_minus_ours": [q["difference"], q["ci"], word(q)],
                                               "share_of_the_gap_lost_with_our_tokens_by_seed": gap_share(*p["seeds"], q["seeds"][1], word(p))}
    maps = {"TerraMind, each level alone": alone, "ours, each level alone": ours_alone, "ours, in sequence": pairs["B. TerraMind alone, ours in sequence"][1],
            "TerraMind, L3 with parents from the tree": pairs["C. L3 with parents from the tree"][0], "ours, L3 with parents from the tree": pairs["C. L3 with parents from the tree"][1]}
    if three:
        maps["TerraMind, three separate networks"] = sep
    front = {n: {k: q[k]["point"] for k in FRONT} for n, q in maps.items()}
    return {"verdict": v, "front": front, "pairs": res, "one_sample": ones, **extra}


#: how far a verdict leans to TerraMind. One that leans to us, or says "level", must hold at both saves
LEAN = {"TerraMind more accurate": 2, "TerraMind ahead by about a seed gap": 1, "level": 0, "ours ahead by about a seed gap": -1, "ours more accurate": -2,
        "TerraMind more consistent": 2, "as consistent": 1, "not settled": 1, "TerraMind less consistent": 0}


def final(score: str, loss: str) -> str:
    """The verdict of the best-scoring save; if it favours us and the lowest-loss save is kinder to TerraMind, it depends on the save."""
    return "depends on which save is read" if LEAN[score] <= 0 and LEAN[loss] > LEAN[score] else score


def cmd_read(a) -> int:
    for f in (f"{PREFIX}read_selftest", f"{PREFIX}read_check"):
        j = json.loads((OUT / f"{f}.json").read_text())
        if not (j["ok"] and j["code_sha256"] == CODE):
            raise SystemExit(f"{f} has not passed on this version")
    arms = json.loads((OUT / f"{PREFIX}arms.json").read_text())               # {"pixels": [run, run], "tokens": [..], ...}, written before test
    W = R.boot_weights(SCENES)
    both = {save: one_read(arms, save, W) for save in SAVES}
    first, other = both["score"]["verdict"], both["loss"]["verdict"]
    v = {k: final(first[k], other[k]) for k in first}
    TF.put(OUT / f"{PREFIX}read.json", {"when": TF.now(), "code_sha256": CODE, "arms": arms, "verdict": v, "at_best_score": first, "at_lowest_loss": other, "saves": both})
    md = [f"# TerraMind-B, one decoder per level, against our decoder on {TITLE} ({TF.now()})", "",
          "| | verdict | TerraMind at its best-scoring save | at its lowest-loss save |", "|---|---|---|---|"]
    md += [f"| {k} | **{x}** | {first[k]} | {other[k]} |" for k, x in v.items()]
    for save, name in (("score", "best-scoring save"), ("loss", "lowest-loss save")):
        md += ["", f"## Accuracy and agreement of each map ({name})", "", "| map | " + " | ".join(FRONT.values()) + " |", "|---" * (len(FRONT) + 1) + "|"]
        md += [f"| {n} | {show(q)} |" for n, q in both[save]["front"].items()]
    for save, name in (("score", "best-scoring save"), ("loss", "lowest-loss save")):
        x = both[save]
        if "what_the_input_explains_L3" in x:
            q = x["what_the_input_explains_L3"]
            md += ["", f"## What the input explains at L3, test mIoU ({name})", "", "| | by seed | |", "|---|---|---|"]
            md += [f"| {k.replace('_', ' ')} | {', '.join(f'{s:.2f}' for s in q[k])} | |" for k in ("pixels", "our_tokens", "ours")]
            md += [f"| {k.replace('_', ' ')} | {q[k][0]:+.2f} ({q[k][1][0]:+.2f} to {q[k][1][1]:+.2f}) | {q[k][2]} |" for k in ("pixels_minus_tokens", "tokens_minus_ours")]
            md += ["| share of the gap lost with our tokens | " + ", ".join("-" if s is None else f"{100 * s:.0f}%" for s in q["share_of_the_gap_lost_with_our_tokens_by_seed"]) + " | |"]
        md += ["", f"Pairs A and D point opposite ways at: {', '.join(x['depends_on_how_the_map_is_read_out']) or 'no level'} ({name})."]
        for n, q in both[save]["pairs"].items():
            md += ["", f"## {n} ({name})", "", "| | first | second | difference | 95% interval | largest seed gap |", "|---|---|---|---|---|---|"]
            md += [f"| {k} | {c['terramind']:.3f} | {c['ours']:.3f} | {c['difference']:+.3f} | {c['ci'][0]:+.3f} to {c['ci'][1]:+.3f} | {c['largest_seed_gap']:.3f} |" for k, c in q.items()]
        md += ["", f"## Seed by seed, each level alone ({name}; seed 44 chose nothing, 42 and 43 also chose the setting)", "", "| run | " + " | ".join(FRONT.values()) + " |", "|---" * (len(FRONT) + 1) + "|"]
        for w in [*OURS, *(f"{n}@{save}" for n in [*(n for k in ("pixels", "tokens", "rebuilt") for n in arms.get(k, [])), *triples(arms)])]:
            q = stats(load(w, "alone"), W[:2])
            md += [f"| {w} | {show({k: q[k][0] for k in FRONT})} |"]
        md += ["", f"## One sample ({name})", "", json.dumps(both[save]["one_sample"], indent=1)]
    (OUT / f"{PREFIX}read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--save", choices=tuple(SAVES), required=True)
    p.add_argument("--draws", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--expect-gpu", default="TITAN V")
    c = sub.add_parser("count")
    c.add_argument("--who", required=True)
    c.add_argument("--ways")
    for n in ("check", "selftest", "read", "lead"):
        sub.add_parser(n)
    a = ap.parse_args()
    return {"predict": cmd_predict, "count": cmd_count, "check": cmd_check, "selftest": cmd_selftest, "read": cmd_read, "lead": cmd_lead}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
