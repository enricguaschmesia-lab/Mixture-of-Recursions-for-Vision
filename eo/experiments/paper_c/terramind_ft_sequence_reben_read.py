#!/usr/bin/env python
"""Paper C: reading terramind_ft_sequence_reben.py's three arms (plan, Section 32). The rule and every sentence were written before any run of them.

    count   [JOBS=n]        CPU  per tile and way of reading: the frozen reader's counts, contradictions, classes; and of 8 draws whether the finer levels follow their own L1 map
    read                    CPU  read.json and read.md, once
    both                    CPU  the sentence on both datasets, once MM-5B's arm (Section 28) is read as well
    gate    [--only R9]     CPU  R9, R10, R13, each with a control that must fail
One sequence minus the other side, always. Contradictions are read where L3 is wrong: of those pixels, the share whose three levels do not fit the tree.
R9  every sentence from planted numbers on both sides of every limit, and true for thousands of random ones, on one dataset and on both (control: another case's sentence)
R10 "at equal accuracy" on planted curves: two arms that differ only in accuracy show no lead, a planted lead stands, one that falls short is not settled (control: the planted lead)
R13 the counts give the stored numbers of three UPerNet decoders and of our own way, and our own way's sequences follow their L1 map (control: its levels written apart)
"""
import argparse
import functools
import hashlib
import inspect
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft_sequence_reben as A                                               # noqa: E402  (first: it sets every folder)

Q, K, S, OUT, LV, SAVES, SEEDS, DRAWS = A.Q, A.K, A.S, A.OUT, A.LV, A.SAVES, A.SEEDS, A.DRAWS
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + A.CODE).encode()).hexdigest()
LOW = Q.LOW                                                                           # 2.1 points: what accuracy alone can make for a less accurate side (MM-5B's control); "ruled out" asks for less
MORE, COVER, SHORT = 1.4, 36, 1.0                                                     # the same for a more accurate side (reBEN's control); % of the pixels with a level wrong it covers; how far an epoch may fall short
BAR, WAYS = 3.0, ("best", "draw")
RATE = {2e-5: "2e-5", 1e-4: "1e-4"}
JUMP = 1.5                                                                            # a run whose held-out loss ever stands this many times above its lowest one so far did not train normally
cap = lambda t: t[0].upper() + t[1:]


# --------------------------------------------------------------------------------------------------------- the counts
@functools.lru_cache(None)
def reader():
    """The frozen reader with reBEN's parts: tree, tiles, labels, resampling."""
    A.SR.swap(read=True)
    import terramind_ft_read as RD
    return RD


@functools.lru_cache(None)
def patches() -> tuple:
    """Every test patch's tile, the tiles' number, the patches' L3 labels, and another patch for each."""
    R = reader().R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    return scene, len(names), np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.derangement(len(v), 0)


def draws_of(arm: str, run: str, save: str) -> list:
    """The three levels' drawn maps, (8, 120, 120) a patch. S: our own way's coarse-to-fine sequences; "S apart": its levels, each written alone."""
    if arm.startswith("S"):
        d = reader().R.OUT / "maps" / run
        return [np.load(d / f"{f'dir{k}' if arm == 'S apart' else 'chain'}_L{k}.npy", mmap_mode="r") for k in LV]
    d = OUT / "runs" / run / f"maps_test_{save}"
    return [Q.Packed(d / f"drawn_L{k}.npz") for k in LV]


def maps_of(arm: str, run: str, save: str, way: str):
    """patch -> its three maps under one way of reading."""
    R, d = reader().R, OUT / "runs" / run / f"maps_test_{save}"
    if arm == "O":
        x = [np.load(A.BASE / "same_reben" / "runs" / run / f"maps_test_{save}" / f"argmax_L{k}.npy", mmap_mode="r") for k in LV]
        return lambda i: tuple(q[i] for q in x)
    if way in ("best", "wrong", "round"):
        x = [Q.Packed(d / f"{way}_L{k}.npz") for k in LV]
        return lambda i: tuple(q[i] for q in x)
    if (arm, way) == ("lin", "path"):
        p = Q.Packed(d / "path_L3.npz")
        return lambda i: (R.P1[p[i]], R.P2[p[i]], p[i])
    x = draws_of(arm, run, save)
    if way.startswith("draw"):
        return lambda i: tuple(np.asarray(q[i])[int(way[4:])] for q in x)
    of = lambda i: [np.asarray(q[i]) for q in x]
    return {"vote": lambda i: tuple(R.vote(q, R.NCLS[k]) for k, q in zip(LV, of(i))), "joint": lambda i: R.joint_vote(*of(i)), "path": lambda i: R.valid_path_rule(*of(i))}[way]


def five(m: tuple, t, R) -> tuple:
    """A patch's three maps against its L3 labels: labelled pixels, a level wrong, contradicting among those, L3 wrong, contradicting among those."""
    (a, b, c), on = m, t > 0
    w3 = on & (c != t)
    some, bad = w3 | on & ((a != R.P1[t]) | (b != R.P2[t])), (a != R.P1[c]) | (b != R.P2[c])
    return on.sum(), some.sum(), (some & bad).sum(), w3.sum(), (w3 & bad).sum()


def of_draws(q: list, truth, scene, n: int, R) -> dict:
    """Per tile, over a patch's draws (terramind_ft_sequence.of_draws, with this tree). keep: labelled pixels, how many fit their own draw's L1 map at L2 and at L3, how many another draw's
    (the mean over the others). halves: for the better and the worse half of the draws by L3, labelled pixels, wrong at L3, contradicting among those."""
    keep, halves = np.zeros((n, 2, 3)), np.zeros((n, 2, 3))
    for i, s in enumerate(scene):
        t = np.asarray(truth[i])
        on = t > 0
        t, (a, b, c) = t[on], (np.asarray(x[i])[:, on] for x in q)
        w = len(a)
        for j, p in enumerate((R.P12[b], R.P1[c])):
            keep[s, j] += p.size, (p == a).sum(), sum((p == np.roll(a, r, 0)).sum() for r in range(1, w)) / max(w - 1, 1)
        wrong, bad = c != t, (R.P1[c] != a) | (R.P2[c] != b)
        order = np.argsort(wrong.sum(1), kind="stable")
        for j, h in enumerate((order[:w // 2], order[w // 2:])):
            halves[s, j] += len(h) * len(t), wrong[h].sum(), (wrong & bad)[h].sum()
    return {"keep": keep, "halves": halves}


def tally(key: tuple) -> dict:
    """One way of reading, tile by tile."""
    RD, (scene, n, truth, sig) = reader(), patches()
    if key[3] == "draws":
        return of_draws(draws_of(*key[:3]), truth, scene, n, RD.R)
    m, bad, classes = RD.cached(maps_of(*key)), np.zeros((n, 5)), np.zeros((n, 3, 2))
    for i, s in enumerate(scene):
        t = np.asarray(truth[i])
        x, on = m(i), t > 0
        bad[s] += five(x, t, RD.R)
        for j, y in enumerate((RD.R.P1[t], RD.R.P2[t], t)):
            classes[s, j] += len(np.unique(x[j][on])), len(np.unique(y[on]))
    return RD.tally(m, truth, scene, n, sig) | {"bad": bad, "classes": classes, "patches": np.bincount(scene, minlength=n).astype(float)}


COUNTING = hashlib.sha256(("".join(inspect.getsource(f) for f in (draws_of, maps_of, five, of_draws, tally)) + A.CODE).encode()).hexdigest()      # new words need no new counts
counts_file = lambda key: OUT / "counts" / "{}__{}@{}__{}.npz".format(*key)


def count_one(key: tuple) -> str:
    f, t0 = counts_file(key), time.time()
    if f.exists() and str(np.load(f)["code"]) == COUNTING:
        return ""
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, code=COUNTING, **tally(key))
    return f"{f.stem} {time.time() - t0:.0f} s"


def runs() -> dict:
    """The runs that are read, seed 42 and 43 of each arm; the stored ones as well."""
    r = A.state()
    if "pair" not in r or not (OUT / A.GO["pair"]).exists():
        raise SystemExit(f"the arms are not finished: {r}")
    return {"code": r["pair"][:2], "seq": r["pair"][2:], **({"lin": r["lin"]} if "lin" in r and (OUT / A.GO["lin"]).exists() else {}), "O": [f"ours_pretrained_lr2e-05_s{s}" for s in SEEDS], "S": [f"s{s}" for s in SEEDS]}


def keys(r: dict) -> list:
    d = [f"draw{j}" for j in range(DRAWS)]
    out = [("S", x, "-", w) for x in r["S"] for w in (*d, "joint")]
    for sv in SAVES:
        out += [("O", x, sv, "best") for x in r["O"]] + [("lin", x, sv, w) for x in r.get("lin", ()) for w in ("best", "wrong", "path", "round")]
        out += [(a, x, sv, w) for a in A.PAIR for x in r[a] for w in ("best", "wrong", *d, "vote", "path", "draws", *(("joint",) if a == "seq" else ()))]
    return out


def cmd_count(a) -> int:
    from multiprocessing import Pool
    r = runs()
    for x, sv in ((x, sv) for n in (*A.PAIR, "lin") for x in r.get(n, ()) for sv in SAVES):      # the maps came over a network
        d = OUT / "runs" / x / f"maps_test_{sv}"
        m = json.loads((d / "metadata.json").read_text())
        if m["code_sha256"] != A.CODE or any(hashlib.sha256((d / f).read_bytes()).hexdigest() != h for f, h in m["maps_sha256"].items()):
            raise SystemExit(f"{d}: not the maps that the job wrote")
    with Pool(int(os.environ.get("JOBS", 1)), maxtasksperchild=4) as p:
        for x in p.imap_unordered(count_one, keys(r)):
            if x:
                print("counted", x, flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- at equal accuracy
wrong_of, contra_of = (lambda c: 100 * c[3] / c[0]), (lambda c: 100 * c[4] / max(c[3], 1))      # from `five`'s counts: % of the labelled pixels with L3 wrong, and of those % that contradict the tree


def at_error(curve: list, e: float) -> tuple:
    """curve: a run's epochs up to the one that is read, (% wrong at L3, % contradicting there). The contradictions at e% wrong: on the line between the last two neighbouring epochs that have
    e between them. If none have, those of the epoch nearest to it, and how far off that is. A run that never got better than e is taken as it is read."""
    if curve[-1][0] >= e:
        return curve[-1][1], curve[-1][0] - e
    for (w1, c1), (w2, c2) in reversed(list(zip(curve, curve[1:]))):
        if min(w1, w2) <= e <= max(w1, w2):
            return c1 + (c2 - c1) * (0 if w1 == w2 else (e - w1) / (w2 - w1)), 0.0
    w, c = min(curve, key=lambda q: abs(q[0] - e))
    return c, abs(w - e)


def apart(x: list, y: list) -> tuple:
    """Two runs, each its curve up to the epoch that is read: x's contradictions minus y's, the more accurate one read where it was as inaccurate as the other. How far that one fell short."""
    if x[-1][0] >= y[-1][0]:
        c, short = at_error(y, x[-1][0])
        return x[-1][1] - c, short
    c, short = at_error(x, y[-1][0])
    return c - y[-1][1], short


def level(seq: list, side: list, noise: list) -> dict:
    """seq, side: a curve per seed. The arm with more pixels wrong, by the mean over its seeds, stays at the epoch that is read; every seed of the other is read where it was as inaccurate. The mean of
    the four differences, one sequence minus the side. Where one pair alone has it the other way round, its two epochs are compared as they are, if they lie at most 1 point apart. noise: pairs of
    runs of one arm. A side of single epochs has no earlier ones: then only the sequence can be read early, and a side that is more accurate by more than 1 point in any pair cannot be read.
    "as read": in how many of the four pairs both stayed at the epochs that are read."""
    last, lone = (lambda q: float(np.mean([c[-1][0] for c in q]))), all(len(c) == 1 for c in side)
    early, fixed, sign = (seq, side, 1) if lone or last(seq) <= last(side) else (side, seq, -1)
    d = [(c - f[-1][1], short, e[-1][0] >= f[-1][0]) for f in fixed for e in early for c, short in (at_error(e, f[-1][0]),)]
    return {"early": "seq" if sign == 1 else "side", "epochs kept": not (lone and any(back and short > SHORT for _, short, back in d)), "difference": sign * float(np.mean([q[0] for q in d])), "four": [sign * q[0] for q in d],
            "short": max(q[1] for q in d), "as read": int(sum(q[2] for q in d)), "noise": max(abs(apart(x, y)[0]) for x, y in noise), "wrong at L3, %": [last(seq), last(side)]}


def stands(l: dict, lead: float) -> str:
    """Of a difference in contradictions (its sign counts): does it stand at equal accuracy?"""
    if not l["epochs kept"] or l["short"] > SHORT:
        return "not settled"
    d = l["difference"]
    return "stands" if d * lead > 0 and abs(d) > LOW and abs(d) > l["noise"] else "does not"


# ---------------------------------------------------------------------------------------------------------- the words
word = Q.word                                                                         # fewer, more, ruled out, open
TWO, SEEN = Q.TWO, Q.SEEN
SIDE = {"code": ("On {}, with the same codes and the same training, ", "when it names each code on its own", "naming each code on its own"),
        "lin": ("On {}, ", "when three linear layers name the classes, {}", "three linear layers that name classes, {}")}
HOW = {1: "with the same training", 5: "with the same training but at a fifth of the learning rate"}      # the linear layers' rate against that of the arms with codes
EARLY = {("seq", "code"): "writing one after another", ("seq", "lin"): "one sequence", ("side", "code"): "naming each code on its own", ("side", "lin"): "the linear layers"}
WHY = {"more": "it contradicts itself more that way", "ruled out": f"an advantage of more than {LOW} points is ruled out", "open": f"none was found, and one of more than {LOW} points is not ruled out",
       "split": "the two ways of reading do not both show it", "small": "the difference is no larger than accuracy alone can make", "outside": "its pixels lie outside our control, so accuracy may explain it",
       "does not": "at equal accuracy it is no longer clear", "not settled": "whether it stands at equal accuracy is not settled"}
near = lambda d: f"{abs(d):.1f}" if (round(abs(d), 1) < BAR) == (abs(d) < BAR) else f"{abs(d):.2f}"      # never "3.0 points, under our bar of 3"


def moved(c: dict) -> str:
    lo, hi = c["ci"]
    return "" if not c["over_gaps"] or lo <= 0 <= hi else "higher" if lo > 0 else "lower"


listed = lambda q: ", ".join(q[:-1]) + " and " + q[-1] if len(q) > 1 else q[0]


def accuracy(a: dict) -> tuple:
    """a: L1 to L3's mIoU and the pixels right at L3, one sequence minus the side -> (its kind, the words). More accurate only if L3 says so and nothing at L3 speaks against it."""
    m, p = {k: moved(a[f"miou{k}"]) for k in LV}, moved(a["right3"])
    up, down = ([k for k in LV[::-1] if m[k] == w] for w in ("higher", "lower"))
    pts = lambda k: f"{near(a[f'miou{k}']['difference'])}{' points' if k == (up + down)[0] else ''}"
    named = lambda ks, w: listed([f"{pts(k)} {w + ' ' if i == 0 else ''}at L{k}{' (under our bar of 3 points)' if k == 3 and abs(a['miou3']['difference']) < BAR else ''}" for i, k in enumerate(ks)])
    x, y = (a["right3"][q] for q in ("terramind", "ours"))
    pixels = f"L3 is right in {x:.1f}% of the pixels against {y:.1f}%"
    if up and down:
        return "both", f"it scores {named(up, 'higher')}, and {named(down, 'lower')} ({pixels})"
    if down:
        return ("less", f"it is less accurate: {named(down, 'lower')} ({pixels})") if p != "higher" else ("both", f"it scores {named(down, 'lower')}, with more pixels right at L3 ({pixels})")
    if up:
        if p == "lower":
            return "both", f"it scores {named(up, 'higher')}, with fewer pixels right at L3 ({pixels})"
        if 3 in up or p == "higher":
            return "more", f"it is more accurate: {named(up, 'higher')} ({pixels})"
        return "named", f"it scores {named(up, 'higher')}; at L3 we found no difference ({pixels})"
    if p:
        return ("more", f"it is more accurate: {pixels}") if p == "higher" else ("less", f"it is less accurate: {pixels}")
    lo, hi = a["miou3"]["ci"]
    return "none", f"we found no difference in accuracy (L3 {a['miou3']['difference']:+.1f} points [{lo:.1f}, {hi:.1f}]; {pixels})"


def mixed(a: dict) -> str:
    """Where `accuracy` says "both": which levels are higher and which lower, and the pixels at L3 where they do not go with its mIoU. For the sentence on both datasets."""
    m, p = {k: moved(a[f"miou{k}"]) for k in LV}, moved(a["right3"])
    out = [f"{w} at {listed(q)}" for w in ("higher", "lower") for q in ([f"L{k}" for k in LV if m[k] == w],) if q]
    return ", ".join(out + ([f"with {'more' if p == 'higher' else 'fewer'} pixels right at L3"] if p and p != m[3] else []))


def rates(side: str, r: dict) -> str:
    """What the choice of the rate has to do with it, for the sentence on accuracy. r: rule()'s, or the MM-5B arm's, which has none."""
    if not r:
        return ""
    at, tops, out = r["rate"], r["tops"], []
    others = [q for q in tops["seq"] if q != at]
    if not others:
        return f"; no other rate than {RATE[at]} was looked at"
    who = {"seq": "writing one after another", "code": "naming each code on its own"}
    for q, a in itertools.product(others, ("seq", "code") if side == "code" else ("seq",)):
        if tops[a][q] is None:
            out.append(f"the rate {RATE[q]} is out because {who[a]} came apart there")
        elif tops[a][at] is not None and tops[a][q] - tops[a][at] >= A.LEVEL:
            out.append(f"at the other rate, {RATE[q]}, {who[a]} would have scored {tops[a][q] - tops[a][at]:.1f} points higher on the selection patches")
    return "".join(f"; {x}" for x in out)


def limit(c: dict, wrong3: tuple) -> float:
    """What accuracy alone can make of a lead: more for the side with more pixels wrong at L3. wrong3: % wrong at L3, one sequence's and the side's."""
    leads, other = wrong3 if c["difference"] < 0 else wrong3[::-1]
    return LOW if leads > other else MORE


def verdict(f: dict, side: str) -> dict:
    """What the contradictions say: each way's word, whether it is a clear lead of the sequence, and if not, why. A clear lead is "fewer" in both ways, larger than accuracy alone can make, and
    stands at equal accuracy. On MM-5B (plan, 28.8) the check at equal accuracy decides wherever it can be read; where it cannot, a lead inside Section 21's control stays and one outside does not."""
    C, w3, l = f["C"][side], f["wrong3"], f["level"][side]
    w = {k: word(C[k]) for k in WAYS}
    one = w["best"] if w["best"] == w["draw"] else "split"
    if one not in ("fewer", "more"):
        return {"words": w, "one": one, "clear": False, "checked": False, "why": WHY[one]}
    small = [k for k in WAYS if abs(C[k]["difference"]) <= (LOW if f["data"] == "MM-5B" else limit(C[k], (w3["seq", k], w3[side, k])))]
    at = checked = "not settled" if l is None else stands(l, C["best"]["difference"])
    if f["data"] == "MM-5B" and checked == "not settled":
        at = "outside" if round(max(f["wrong"][x, k] for x in ("seq", side) for k in WAYS)) > Q.COVER[1] else "stands"
    why = WHY["small"] + (" in one of the two ways of reading" if len(small) == 1 else "") if small else WHY.get(at)
    return {"words": w, "one": one, "small": small, "level": at, "checked": checked == "stands", "clear": one == "fewer" and not small and at == "stands", "why": WHY["more"] if one == "more" else why}


def sentence(f: dict, side: str) -> tuple:
    """One save's main sentence for one side, and its kind (what a second save must share to say the same)."""
    v, a, how, kept = verdict(f, side), accuracy(f["acc"][side]), HOW[f["times"]], f["kept"]
    (lead, when, than), w, one = (q.format(x) for q, x in zip(SIDE[side], (f["data"], how, how))), v["words"], v["one"]
    lab, kind = {**Q.CLAUSE}, a[0]
    after = []
    if one in ("fewer", "more"):
        s = f"{lead}our decoder contradicts itself {'less' if one == 'fewer' else 'more'} where it gets L3 wrong when it writes its three levels in one sequence, coarse to fine, than {when}"
        good = one == "fewer"
        joint = {"less": ", but " if good else ", and ", "more": ", and " if good else ", but ", "named": ", and ", "none": ", and ", "both": ", but "}[kind]
        s += joint + (a[1].replace("it is less accurate:", "it is less accurate as well:") if kind == "less" and not good else a[1]) + rates(side, f["rate"]) + TWO
        c, l = f["C"][side]["best"]["difference"], f["level"][side]
        helps = l is not None and (l["early"] == "side") == (c < 0)                   # the early arm is the one with more contradictions, and less training alone may add some
        same = f"selection patches; there {EARLY[l['early'], side]} is the more accurate and was read at an earlier epoch for this, {'and less training alone may add contradictions' if helps else 'so less trained'}" if l else ""
        if l and side == "lin" and (far := l["wrong at L3, %"][0] - l["wrong at L3, %"][1]) > 0:      # single epochs cannot be read earlier: the sequence, a little less accurate, is taken as it is read
            same = (f"selection patches; there the linear layers are the more accurate by {f'{far:.1f} points' if far >= 0.05 else 'less than 0.1 points'} of the pixels, and both are compared as they are"
                    + (f", except in {4 - l['as read']} of the 4 pairs of runs, where the sequence is the more accurate and was read at an earlier epoch" if l["as read"] < 4 else ""))
        if v["small"]:
            only = "" if len(v["small"]) == 2 else f"{Q.WITH[v['small'][0]]}, "
            after.append(cap(only + "the difference is no larger than accuracy alone can make"))
        elif v["level"] == "not settled":
            after.append("Whether it stands at equal accuracy is not settled: " + (f"{EARLY['side', side]} {'are' if side == 'lin' else 'is'} the more accurate side, and {'their' if side == 'lin' else 'its'} earlier epochs were not kept" if not l["epochs kept"] else
                         f"the more accurate arm was never within 1 point of the other's share of wrong pixels ({l['short']:.1f} points short)"))
        else:
            d = abs(l["difference"])
            after.append(f"At the same share of wrong pixels it is still {d:.1f} points ({same})" if v["level"] == "stands" else f"At the same share of wrong pixels it goes the other way, by {d:.1f} points, so accuracy may explain it ({same})" if l["difference"] * c <= 0 else
                         f"At the same share of wrong pixels it is {d:.1f} points, no more than {f'{LOW} points' if d <= LOW else 'two runs of one arm differ'}, so accuracy may explain it ({same})")
        o = f["other rate"] if side == "code" else None
        if o and o["difference"] * c < 0:
            after.append(f"At the other rate ({RATE[o['rate']]}, one seed, selection patches) the difference goes the other way, by {abs(o['difference']):.1f} points")
        if good and kept == "no":
            after.append("But its finer levels hardly follow the L1 map it wrote (at most 0.1, where 1 is always), so it is not shown that its lead comes from reading that map")
    else:
        if one == "ruled out":
            s = f"{lead}writing the three levels in one sequence does not make our decoder contradict itself less by more than {LOW} points where it gets L3 wrong, against {than}"
        elif one == "open":
            s = f"{lead}we did not find that writing the three levels in one sequence makes our decoder contradict itself less where it gets L3 wrong than {than}, and an advantage of more than {LOW} points is not ruled out"
        else:
            s = f"{lead}where L3 is wrong, one sequence against {than}: {Q.WITH['best']} {lab[w['best']]}; {Q.WITH['draw']} {lab[w['draw']]}"
        if one != "split" and kept in ("yes", "in part"):
            s += ", although its finer levels follow the coarse map it wrote" + (" in part" if kept == "in part" else "")
        s += TWO if set(w.values()) & {"fewer", "more"} else SEEN if one == "ruled out" else ""
        t = a[1] + rates(side, f["rate"])
        after.append(cap(t) if kind == "none" else f"Written that way, {t}")
        if one == "split" and side == "code" and w["draw"] == "fewer":
            after.append("Levels drawn apart contradict each other by chance alone, so this does not show that writing one after another helps")
        if kept == "no":
            after.append("Its finer levels do not follow the coarse map it wrote, so this training did not bring that into use" if one != "split" or "fewer" not in w.values() else
                         "But its finer levels hardly follow the L1 map it wrote (at most 0.1, where 1 is always), so it is not shown that its lead comes from reading that map")
    return ". ".join([s, *after]) + ".", (one, *w.values(), kind, v.get("level"), tuple(v.get("small", ())))


def free_way(right: dict) -> str:
    """right: arm -> % of the pixels with all three levels right by the best path of the tree."""
    lin = f"in {right['lin']:.1f}% of the pixels for the linear layers, " if "lin" in right else ""
    return ("The best path of the tree brings every arm to no contradiction at all without further training. All three levels are then right "
            + (f"{lin}in {right['code']:.1f}% for codes named apart" if lin else f"in {right['code']:.1f}% of the pixels for codes named apart") + f" and in {right['seq']:.1f}% for the sequences (each through its 8 draws).")


def both(mm: dict, re: dict, side: str, times: tuple) -> str:
    """One sentence on the two datasets. mm, re: clear, why (if not), less (whether one sequence is the less accurate side there), mixed (what is higher and what lower, if both are), hardly (its finer
    levels hardly follow the coarse map), level (whether the lead stood a check at equal accuracy). A loss of accuracy is never left out. times: how many times the linear layers' learning rate the arms with codes had, on each."""
    name, x = ("MM-5B", "reBEN"), (mm, re)
    clear = [q["clear"] for q in x]
    when = ["when it names each code on its own" if side == "code" else SIDE["lin"][1].format(HOW[t]) for t in times]
    lead = "with the same codes and the same training, " if side == "code" else ""
    less = [n for n, q in zip(name, x) if q["clear"] and q["less"]]
    mix = {n: q["mixed"] for n, q in zip(name, x) if q["clear"] and q["mixed"]}
    where = lambda ns: "" if sum(clear) < 2 else " on both" if len(ns) == 2 else f" on {ns[0]}"
    price = ([f"it is less accurate that way{where(less)}"] if less else []) + ([f"its accuracy is mixed{where([*mix])}: " + (next(iter(mix.values())) if len({*mix.values()}) == 1 else "; ".join(f"on {n} {q}" for n, q in mix.items()))] if mix else [])
    price = ", but " + ", and ".join(price) if price else ""
    hard = [f" On {n} its finer levels hardly follow the L1 map it wrote, so it is not shown that the lead there comes from reading that map." for n, q in zip(name, x) if q["clear"] and q["hardly"]]
    if all(clear):
        at = "checked at equal accuracy on " + ("both" if mm["level"] else "reBEN only")
        what = when[0] if when[0] == when[1] else f"when three linear layers name the classes (on MM-5B {HOW[times[0]]}, on reBEN {HOW[times[1]]})"
        return (f"On MM-5B and on reBEN, {lead}our decoder's three levels contradict each other less where L3 is wrong when it writes them one after another than {what}"
                + price + f" (two seeds on each, not confirmed by a third; {at})." + "".join(hard))
    if any(clear):
        i = clear.index(True)
        return (f"On {name[i]}, {lead}our decoder's three levels contradict each other less where L3 is wrong when it writes them one after another than {when[i]}{price} (two seeds, not confirmed by a third). "
                f"On {name[1 - i]} we have no clear lead: {x[1 - i]['why']}. So this holds for one dataset and is not a general statement." + "".join(hard))
    return f"We have no clear lead on either dataset for writing the three levels one after another over {'naming each code on its own' if side == 'code' else 'three linear layers that name classes'}. On MM-5B: {mm['why']}. On reBEN: {re['why']}."


def summary(f: dict, side: str) -> dict:
    """What `both` asks of one dataset."""
    v, kind = verdict(f, side), accuracy(f["acc"][side])[0]
    return {"clear": v["clear"], "why": None if v["clear"] else v["why"], "less": kind == "less", "mixed": mixed(f["acc"][side]) if kind == "both" else "", "hardly": f["kept"] == "no", "level": v["checked"]}


# ---------------------------------------------------------------------------------------------------------- the read
TITLE = {"best": "O_seq, most probable codes", "draw": "O_seq, one drawn sequence", "joint": "O_seq, joint vote of 8", "vote": "O_seq, vote of 8, each level for itself", "path": "O_seq, best path through the 8 draws",
         "code best": "O_code, most probable codes", "code draw": "O_code, one draw of each code", "code vote": "O_code, vote of 8, each level for itself", "code path": "O_code, best path through the 8 draws",
         "lin": "O_lin, classes", "lin path": "O_lin, best path of the tree", "lin round": "O_lin, its maps coded and read back", "T": "O_lin on the TITAN V (Section 29)", "O": "O, three UPerNet decoders (TITAN V)",
         "S draw": "S, our own way, one sequence", "S joint": "S, our own way, joint vote of 8"}
MEASURES = ("miou1", "miou2", "miou3", "agree", "right3", "right", "wrong_agree", "con", "wrong3", "wrong")
COSTS = {"what writing one after another costs": (Q.COST, "code", ""), "what a user gives up against linear layers that name classes": (Q.GIVEN, "lin", ""), "what naming codes instead of classes costs": (K.CODES, "lin", "code")}
SAVE = {"score": "best-scoring save", "loss": "lowest-loss save"}


def of_run(z: dict, W: np.ndarray, RD) -> dict:
    """One way of reading of one run: measure -> (value, resampled values)."""
    b = z["bad"]
    share = lambda i, j: (100 * b[:, i].sum() / b[:, j].sum(), 100 * (W @ b[:, i]) / (W @ b[:, j]))
    w3 = share(3, 0)
    return RD.stats(z, W) | {"con": share(4, 3), "wrong": share(1, 0), "wrong3": w3, "right3": (100 - w3[0], 100 - w3[1])}


over = lambda xs: {k: (float(np.mean([x[k][0] for x in xs])), np.mean([x[k][1] for x in xs], 0)) for k in xs[0]}      # the mean over a run's draws


def curves(run: str, save: str) -> list:
    """A run of the pair, epoch by epoch up to the one of this save, on the selection patches: (% wrong at L3, % contradicting there)."""
    d = json.loads((OUT / "runs" / run / "done.json").read_text())
    at = d["top"] if save == "score" else d["best"]["epoch"]
    return [(wrong_of(c), contra_of(c)) for e, c in sorted(A.epochs(run).items()) if e <= at]


def selection_of(run: str, save: str) -> list:
    """The linear layers' answer on the selection patches at one save, as a curve of one point."""
    import pandas as pd
    import terramind_ft_reben as RB
    v = pd.read_parquet(RB.TOK / "views.parquet")
    v = v[v.split == "val"].sort_values("view")
    m = json.loads((OUT / "runs" / run / f"maps_val_{save}" / "metadata.json").read_text())
    if (v.k != 0).any() or hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest() != m["views_sha256"]:
        raise SystemExit(f"{run}: other selection patches")
    y, x = np.load("/data/enric/data/reben_hier/labels/val/L3.npy", mmap_mode="r"), [Q.Packed(OUT / "runs" / run / f"maps_val_{save}" / f"best_L{k}.npz") for k in LV]
    c = np.sum([five(tuple(q[i] for q in x), np.asarray(y[p]), reader().R) for i, p in enumerate(v.pos)], 0)
    return [(wrong_of(c), contra_of(c))]


def compared(m: dict, r: dict, sv: str, st: dict, kept: str, RD) -> dict:
    """One save's `facts`. m: name -> RD.mean's; r: the runs; st: rule()'s."""
    sides = {"code": ("code best", "code draw", "code vote")} | ({"lin": ("lin", "lin", "lin")} if "lin" in m else {})
    seq, name, rate = {"best": "best", "draw": "draw", "vote": "joint"}, A.NAME, st["rate"]
    other = [q for q in st["tops"]["seq"] if q != rate and None not in (st["tops"][a][q] for a in A.PAIR)]
    own = {a: [curves(x, sv) for x in r[a]] for a in A.PAIR}
    far = {a: [curves(name.format(a, q, 42), sv) for q in other] for a in A.PAIR}
    pairs = {a: [tuple(own[a])] + [(own[a][0], x) for x in far[a]] for a in A.PAIR}
    lv = {"code": level(own["seq"], own["code"], pairs["seq"] + pairs["code"])} | ({"lin": level(own["seq"], [selection_of(x, sv) for x in r["lin"]], pairs["seq"])} if "lin" in m else {})
    return {"data": "reBEN", "times": round(rate / A.RATES[0]), "rate": st, "kept": kept, "level": lv,
            "C": {s: {w: RD.compare(m[seq[w]], m[y], "con") for w, y in zip(seq, ys)} for s, ys in sides.items()},
            "acc": {s: {k: RD.compare(m["best"], m[ys[0]], k) for k in ("miou1", "miou2", "miou3", "right3")} for s, ys in sides.items()},
            **{q: {("seq", w): m[seq[w]][q]["point"] for w in seq} | {(s, w): m[y][q]["point"] for s, ys in sides.items() for w, y in zip(seq, ys)} for q in ("wrong", "wrong3")},
            "other rate": {"rate": other[0], "difference": far["seq"][0][-1][1] - far["code"][0][-1][1]} if other else None}


def words(f: dict, m: dict, RD) -> dict:
    """One save's sentences by name."""
    out = {"writing one after another against naming codes apart": sentence(f, "code")[0]}
    if "lin" in f["C"]:
        out["against linear layers that name classes"] = sentence(f, "lin")[0]
        out["the vote of 8"] = "On reBEN: " + Q.voted({k: word(f["C"]["lin"][k]) for k in WAYS}, word(f["C"]["lin"]["vote"])) + "."
    out["the free way"] = free_way({a: m[x]["right"]["point"] for a, x in (("lin", "lin path"), ("code", "code path"), ("seq", "path")) if x in m})
    for n, (T, x, y) in COSTS.items():
        if x == "code" or "lin" in m:
            of = lambda a, w: "lin" if a == "lin" else f"{a} {w}".strip()
            c = {w: {k: RD.compare(m[of(x, w)], m[of(y, w)], k) for k in ("miou3", "miou3_common")} for w in ("vote", "best")}
            t = K.either(*(S.say(T, c[w]["miou3"]) for w in ("vote", "best")))
            for w in ("vote", "best"):
                q = c[w]["miou3_common"]
                if S.size(q) != S.size(c[w]["miou3"]):
                    t += f". Over the classes with at least 1% of the training pixels the same bar says otherwise ({'the vote of 8' if w == 'vote' else 'each cell’s best code'}): {S.size(q)} ({q['difference']:+.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}])"
            out[n] = f"On reBEN: {t}."
    return out


def gated() -> None:
    g = json.loads((OUT / "gate_read.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the reading's checks have not passed on this version")


def jumps(d: dict) -> float:
    """How many times a run's held-out loss ever stood above the lowest one up to then, from its third epoch on. Another network's runs from random weights reached 4 to 17 while their training loss fell evenly;
    their last scores looked plausible, and nothing could be concluded from them."""
    h = [float(x) for x in d["hist"].values()]
    return max(h[i] / min(h[:i + 1]) for i in range(2, len(h)))


def cmd_read(a) -> int:
    import terramind_ft as TF_
    gated()
    if (OUT / "read.json").exists():
        raise SystemExit("read once already")
    r, st, RD = runs(), A.state(), reader()
    W = RD.R.boot_weights(RD.SCENES)
    done = {n: json.loads((OUT / "runs" / n / "done.json").read_text()) for arm in (*A.PAIR, "lin") for n in r.get(arm, ())}
    first = {s: json.loads((A.BASE / "same_reben" / "runs" / f"ours_pretrained_lr2e-05_s{s}" / "done.json").read_text())["views"] for s in SEEDS}
    bad = [n for n, d in done.items() if d["views"] != first[d["cfg"]["seed"]] or "A100" not in d["gpu"] or d["cfg"]["added_by"] != A.CODE]
    if bad or first[42] == first[43]:
        raise SystemExit(f"the read is invalid: other patches, another card or another version: {bad}")
    if wild := {n: round(jumps(d), 1) for n, d in done.items() if not jumps(d) <= JUMP}:
        raise SystemExit(f"the read is invalid: these runs did not train normally, their held-out loss stood this many times above its lowest one so far: {wild}")
    tried = [A.NAME.format(arm, q, 42) for arm in A.PAIR for q, top in st["tops"][arm].items() if q != st["rate"] and top is not None]      # not read, but they helped to choose the rate, and the noise uses them
    odd, judged = {n: round(jumps(json.loads((OUT / "runs" / n / "done.json").read_text())), 1) for n in tried}, OUT / "OTHER_RATE_JUDGED"
    if (odd := {n: x for n, x in odd.items() if not x <= JUMP}) and not judged.exists():
        raise SystemExit(f"not read yet: at the rate that was not chosen these runs did not train normally, their held-out loss stood this many times above its lowest one so far: {odd}. Whether the choice of the rate stands is for a person to say: the decision goes into {judged}, and the read prints it")

    @functools.lru_cache(None)
    def z(*key) -> dict:
        x = dict(np.load(counts_file(key)))
        if str(x.pop("code")) != COUNTING:
            raise SystemExit(f"{key}: counted by another version")
        return x
    d8 = [f"draw{j}" for j in range(DRAWS)]
    ways = {"best": ("seq", ["best"]), "draw": ("seq", d8), "joint": ("seq", ["joint"]), "vote": ("seq", ["vote"]), "path": ("seq", ["path"]), "code best": ("code", ["best"]), "code draw": ("code", d8), "code vote": ("code", ["vote"]),
            "code path": ("code", ["path"]), "lin": ("lin", ["best"]), "lin path": ("lin", ["path"]), "lin round": ("lin", ["round"]), "O": ("O", ["best"]), "S draw": ("S", d8), "S joint": ("S", ["joint"])}
    ways = {k: v for k, v in ways.items() if v[0] in r}
    keep = {}
    for arm in A.PAIR:
        q = [z(arm, x, "score", "draws")["keep"].sum(0) for x in r[arm]]
        keep[arm] = {f"L{k}": [float((x[j, 1] - x[j, 2]) / (x[j, 0] - x[j, 2])) for x in q] for j, k in enumerate((2, 3))}
    kept, res = Q.keeps(keep["seq"], keep["code"]), {}
    for sv in SAVES:
        at = lambda arm: "-" if arm == "S" else sv
        m = {n: RD.mean([over([of_run(z(arm, x, at(arm), w), W, RD) for w in ws]) for x in r[arm]]) for n, (arm, ws) in ways.items()}
        off = {x: RD.stats(z(arm, x, sv, "wrong"), W)["miou3"][0] / max(RD.stats(z(arm, x, sv, "best"), W)["miou3"][0], 1e-9) for arm in (*A.PAIR, "lin") for x in r.get(arm, ())}
        if max(off.values()) >= 0.5 or any(m[n]["con"]["point"] for n in ("path", "code path", "lin path") if n in m):
            raise SystemExit(f"the read is invalid: another patch's image reads too well, or a best path contradicts itself: {off}")
        f = compared(m, r, sv, st, kept if sv == "score" else "", RD)
        half = {arm: [RD.mean([{"x": (100 * h[:, j, 2].sum() / h[:, j, 1].sum(), 100 * (W @ h[:, j, 2]) / (W @ h[:, j, 1]))} for x in r[arm] for h in [z(arm, x, sv, "draws")["halves"]]]) for j in (0, 1)] for arm in A.PAIR}
        few = {n: [float(np.mean([z(arm, x, at(arm), w)["classes"][:, j, 0].sum() / 4000 for x in r[arm] for w in ws])) for j in range(3)] for n, (arm, ws) in ways.items() if n in ("best", "draw", "code best", "lin", "S draw")}
        few["the truth"] = [float(z("seq", r["seq"][0], sv, "best")["classes"][:, j, 1].sum() / 4000) for j in range(3)]
        res[sv] = {"m": m, "f": f, "words": words(f, m, RD), "another patch's share": off, "halves": {arm: RD.compare(q[1], q[0], "x") for arm, q in half.items()}, "classes": few}
    text = {n: {SAVE[sv]: res[sv]["words"][n] for sv in SAVES} for n in res["score"]["words"]}
    lv = lambda q: ", ".join(f"{k} {x[0]:.2f} and {x[1]:.2f}" for k, x in q.items())
    if odd:
        text["the rate that was not chosen"] = {SAVE["score"]: f"{', '.join(f'{n} (held-out loss up to {x} times above its lowest one so far)' for n, x in odd.items())} did not train normally. {judged.read_text().strip()}"}
    text["its own coarse map"] = {SAVE["score"]: "On reBEN: " + {**Q.KEEPS, "broken": "The measure does not read 0 on codes named apart, so it is not used"}[kept] + f" (1 if always, 0 if never: {lv(keep['seq'])}; codes named apart {lv(keep['code'])})."}
    P = lambda c: f"{c['terramind']:.1f} against {c['ours']:.1f}, {c['difference']:+.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}], largest seed gap {c['largest_seed_gap']:.1f}"
    who, md = {"code": "codes named apart", "lin": "linear layers"}, [f"# The same map codes one after another on reBEN, trained like the heads ({TF_.now()}; the 4,000 test patches, a further look at them)", "",
                                                                       "Our decoder, every weight trained, on one kind of card (A100). Each sentence is the best-scoring save's; the lowest-loss save's stands below it.", ""]
    for n, t in text.items():
        md += [f"- **{n}:** {t[SAVE['score']]}"] + ([f"    - *lowest-loss save:* {t[SAVE['loss']]}"] if SAVE["loss"] in t else [])
    md += ["", "Contradictions where L3 is wrong, one sequence (or its joint vote of 8) minus the other side, points:", ""]
    md += [f"- *{who[s]}, {w}, {SAVE[sv]}:* {P(c)}: {word(c)}" for s in who for sv in SAVES for w, c in res[sv]["f"]["C"].get(s, {}).items()]
    md += ["", "Accuracy of the most probable codes, one sequence minus the other side, points:", ""]
    md += [f"- *{who[s]}, {t}, {SAVE[sv]}:* {P(res[sv]['f']['acc'][s][k])}" for s in who for sv in SAVES if s in res[sv]["f"]["acc"] for k, t in (("miou1", "L1 mIoU"), ("miou2", "L2 mIoU"), ("miou3", "L3 mIoU"), ("right3", "pixels right at L3"))]
    md += ["", "At the same share of wrong pixels, selection patches:", ""]
    md += [f"- *{who[s]}, {SAVE[sv]}:* {json.dumps(l)}" for s in who for sv in SAVES for l in [res[sv]["f"]["level"].get(s)] if l]
    md += ["", "Beside it, deciding nothing:", ""]
    md += [f"- *the worse half of a patch's 8 draws minus the better half, contradictions, {arm}, {SAVE[sv]}:* {P(c)}" for sv in SAVES for arm, c in res[sv]["halves"].items()]
    md += [f"- *classes a patch (L1, L2, L3), {SAVE[sv]}:* " + "; ".join(f"{TITLE.get(k, k)} {' / '.join(f'{x:.1f}' for x in v)}" for k, v in res[sv]["classes"].items()) for sv in SAVES]
    md += [f"- *the rates:* {json.dumps({k: v for k, v in st.items() if k != 'run'})}", f"- *the plan of the card's check:* {json.dumps(A.plan())}"]
    cell = lambda q, k: " / ".join(f"{x:.{3 if k == 'agree' else 1}f}" for x in q[k]["seeds"])
    for sv in SAVES:
        md += ["", f"## {SAVE[sv].capitalize()}, seed by seed", "", "| | L1 | L2 | L3 | agreement | L3 right, % | all three right, % (cannot count a pixel whose levels contradict) | agree on a wrong answer, % | contradicting where L3 is wrong, % | L3 wrong, % | a level wrong, % |", "|---" * 11 + "|"]
        md += [f"| {TITLE[n]} | " + " | ".join(cell(q, k) for k in MEASURES) + " |" for n, q in res[sv]["m"].items()]
    flat = lambda f: {k: ({f"{x} | {y}": v for (x, y), v in q.items()} if k in ("wrong", "wrong3") else q) for k, q in f.items()}
    TF_.put(OUT / "read.json", {"when": TF_.now(), "code_sha256": CODE, "arms_code_sha256": A.CODE, "runs": r, "words": text, "follow": keep, "keeps": kept, "summary": {sv: {s: summary(res[sv]["f"], s) for s in res[sv]["f"]["C"]} for sv in SAVES},
                                "saves": {sv: {"facts": flat(q["f"]), "another patch's share": q["another patch's share"], "halves": q["halves"], "classes": q["classes"], "seeds": {n: {k: x[k]["seeds"] for k in MEASURES} for n, x in q["m"].items()}} for sv, q in res.items()}})
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def mm5b(q: dict, sv: str, side: str):
    """MM-5B's numbers (terramind_ft_sequence_facts.py) as the facts that the rule asks for. None if one of the two ways of reading was not counted at this save."""
    x = q["saves"][sv][side]
    if not set(WAYS) <= set(x["C"]):
        return None
    pairs, c = lambda d: {tuple(k.split(" | ")): v for k, v in d.items()}, x["curves"]
    return {"data": "MM-5B", "times": 1, "rate": {}, "kept": q["keeps"] if sv == "score" else "", "C": {side: x["C"]}, "acc": {side: x["acc"]}, "wrong": pairs(x["wrong"]), "wrong3": pairs(x["wrong3"]),
            "level": {side: level(c["seq"], c["side"], [tuple(c["seq"])]) if c else None}, "other rate": None}


def joined(mm: dict, re: dict, sv: str, side: str, times: tuple) -> str:
    """mm: facts32.json; re: read.json's summary. One save's sentence on both datasets."""
    f = mm5b(mm, sv, side)
    return both(summary(f, side), re[sv][side], side, times) if f else f"At this save nothing is said on both datasets: on MM-5B {'the codes named apart' if side == 'code' else 'the sequences'} were read there with the most probable codes only."


def cmd_both(a) -> int:
    """The sentence on both datasets."""
    gated()
    re, mm = json.loads((OUT / "read.json").read_text()), json.loads((A.BASE / "sequence" / "facts32.json").read_text())
    if re["code_sha256"] != CODE or mm["script_sha256"] != hashlib.sha256((A.HERE / "terramind_ft_sequence_facts.py").read_bytes()).hexdigest():
        raise SystemExit("one of the two was made by another version")
    times = (1, round(re["saves"]["score"]["facts"]["rate"]["rate"] / A.RATES[0]))
    t = {s: {SAVE[sv]: joined(mm, re["summary"], sv, s, times) for sv in SAVES} for s in re["summary"]["score"]}
    level_ = {s: {SAVE[sv]: f and f["level"][s] for sv in SAVES for f in [mm5b(mm, sv, s)]} for s in t}
    (OUT / "both.json").write_text(json.dumps({"code_sha256": CODE, "facts_sha256": hashlib.sha256((A.BASE / "sequence" / "facts32.json").read_bytes()).hexdigest(), "words": t, "MM-5B at the same share of wrong pixels": level_}, indent=1))
    print(json.dumps(t, indent=1))
    return 0


# --------------------------------------------------------------------------------------------------------- the checks
def cmp(d: float, half: float = 1.0, gap: float = 0.5, first: float = 10.0) -> dict:
    """A planted difference in the reader's form."""
    return {"terramind": first, "ours": first - d, "difference": d, "ci": [d - half, d + half], "largest_seed_gap": gap, "over_gaps": abs(d) > gap}


CASE = {"fewer": lambda: cmp(-6.0), "more": lambda: cmp(6.0), "ruled out": lambda: cmp(0.3), "open": lambda: cmp(-1.5, 3.0)}


def facts(b: str = "fewer", d: str = "fewer", acc: tuple = (0, 0, 0, 0), side: str = "code", lv: dict = None, **kw) -> dict:
    """Planted facts. acc: L1, L2, L3 and the pixels right at L3, points; 0 is no difference found."""
    a = {k: cmp(q or 0.2, 1.0, 0.5, 40.0) for k, q in zip(("miou1", "miou2", "miou3", "right3"), acc)}
    l = {"early": "seq", "epochs kept": True, "difference": -5.0, "four": [], "short": 0.2, "as read": 0, "noise": 1.0, "wrong at L3, %": [60, 62]} if lv is None else lv
    f = {"data": "reBEN", "times": 1, "rate": {"rate": 2e-5, "tops": {q: {2e-5: 40.0, 1e-4: 40.1} for q in A.PAIR}}, "kept": "", "level": {side: l}, "C": {side: {"best": CASE[b](), "draw": CASE[d](), "vote": CASE["fewer"]()}}, "acc": {side: a},
         "wrong": {(s, w): 40.0 for s in ("seq", side) for w in ("best", "draw", "vote")}, "wrong3": {(s, w): 61.0 - (s == "seq") for s in ("seq", side) for w in ("best", "draw", "vote")}, "other rate": {"rate": 1e-4, "difference": -4.0}}
    return f | kw


def mm_file(side: str, lead: float = 5.0, acc: float = 0.0, at1: float = 0.0, keeps: str = "yes", at: float = 65.0, wrong: float = 40.0, curves: bool = True, ways: tuple = WAYS) -> dict:
    """A planted facts32.json: two arms on one law of contradictions against wrong pixels, one sequence `lead` points under it; `at`: the share of wrong pixels at which the other arm is read."""
    law = lambda w: 8 + 0.35 * (w - 55)
    c = {"seq": [[(w, law(w) - lead) for w in ws] for ws in ([80, 70, 64, 61.0], [81, 71, 65, 61.4])], "side": [[(at, law(at))], [(at + 0.4, law(at + 0.4))]]} if curves else None
    x = {"C": {w: cmp(-6.0) for w in ways}, "acc": {k: cmp({"miou1": at1, "miou3": acc}.get(k) or 0.2, 1.0, 0.5, 40.0) for k in ("miou1", "miou2", "miou3", "right3")}, "wrong": {f"{s} | {w}": wrong for s in ("seq", side) for w in ways},
         "wrong3": {f"{s} | {w}": 61.0 for s in ("seq", side) for w in ways}, "curves": c}
    return json.loads(json.dumps({"keeps": keeps, "saves": {sv: {side: x} for sv in SAVES}}))


def planted() -> dict:
    """name -> (what is written, the pieces that must stand in it, pieces that must not)."""
    less, clear = "contradicts itself less where it gets L3 wrong when it writes its three levels in one sequence, coarse to fine, than when it names each code on its own", "At the same share of wrong pixels it is still 5.0 points"
    seq, none = "selection patches; there writing one after another is the more accurate and was read at an earlier epoch for this, so less trained", "and we found no difference in accuracy"
    lv = lambda **kw: facts()["level"]["code"] | kw
    S_ = lambda *x, side="code", **kw: sentence(facts(*x, side=side, **kw), side)[0]
    no3 = " (two seeds, not confirmed by a third)"
    out = {"a clear lead": (S_(), [less, none, no3, clear, seq], ["accurate:", "bar"]),
           "less accurate at L3": (S_("fewer", "fewer", (0, 0, -4.0, 0)), [less + ", but it is less accurate: 4.0 points lower at L3 (L3 is right in"], ["bar", "more accurate:"]),
           "less accurate at L3 and L1": (S_("fewer", "fewer", (-2.0, 0, -4.0, -1.5)), [", but it is less accurate: 4.0 points lower at L3 and 2.0 at L1 (L3 is right in 40.0% of the pixels against 41.5%)"], ["bar"]),
           "less accurate at every level": (S_("fewer", "fewer", (-2.0, -5.0, -4.0, -1.5)), [", but it is less accurate: 4.0 points lower at L3, 5.0 at L2 and 2.0 at L1 (L3 is right in"], []),
           "less accurate under the bar": (S_("fewer", "fewer", (0, 0, -2.4, 0)), [", but it is less accurate: 2.4 points lower at L3 (under our bar of 3 points)"], []),
           "just under the bar": (S_("fewer", "fewer", (0, 0, -2.97, 0)), ["2.97 points lower at L3 (under our bar of 3 points)"], ["3.0 points"]), "just over the bar": (S_("fewer", "fewer", (0, 0, -3.02, 0)), ["3.0 points lower at L3 ("], ["bar"]),
           "less accurate at L1 alone": (S_("fewer", "fewer", (-2.0, 0, 0, 0)), [", but it is less accurate: 2.0 points lower at L1"], ["at L3 we"]),
           "more accurate at L3": (S_("fewer", "fewer", (0, 2.0, 3.5, 2.0)), [", and it is more accurate: 3.5 points higher at L3 and 2.0 at L2"], ["but it"]),
           "higher at L1 alone": (S_("fewer", "fewer", (2.0, 0, 0, 0)), [", and it scores 2.0 points higher at L1; at L3 we found no difference"], ["more accurate:"]),
           "higher at L1, pixels at L3 too": (S_("fewer", "fewer", (2.0, 0, 0, 1.5)), [", and it is more accurate: 2.0 points higher at L1 (L3 is right in 40.0% of the pixels against 38.5%)"], []),
           "higher at L1, fewer pixels at L3": (S_("fewer", "fewer", (2.0, 0, 0, -1.5)), [", but it scores 2.0 points higher at L1, with fewer pixels right at L3"], ["more accurate:", "less accurate:"]),
           "higher at L3, fewer pixels there": (S_("fewer", "fewer", (0, 0, 3.5, -1.5)), [", but it scores 3.5 points higher at L3, with fewer pixels right at L3"], ["more accurate:"]),
           "lower at L3, more pixels there": (S_("fewer", "fewer", (0, 0, -3.5, 1.5)), [", but it scores 3.5 points lower at L3, with more pixels right at L3"], ["less accurate:"]),
           "both ways at once": (S_("fewer", "fewer", (2.0, 0, -3.5, 0)), [", but it scores 2.0 points higher at L1, and 3.5 lower at L3"], ["accurate:"]),
           "only the pixels at L3, fewer": (S_("fewer", "fewer", (0, 0, 0, -1.5)), [", but it is less accurate: L3 is right in 40.0% of the pixels against 41.5%"], ["mIoU"]), "only the pixels at L3, more": (S_("fewer", "fewer", (0, 0, 0, 1.5)), [", and it is more accurate: L3 is right in"], []),
           "contradicts itself more": (S_("more", "more", lv=lv(difference=5.0)), ["contradicts itself more where", none, "it is still 5.0 points"], ["itself less"]), "more, and less accurate": (S_("more", "more", (0, 0, -4.0, 0), lv=lv(difference=5.0)), [", and it is less accurate as well: 4.0 points lower at L3"], ["but"]),
           "more, but more accurate": (S_("more", "more", (0, 0, 4.0, 0), lv=lv(difference=5.0)), [", but it is more accurate: 4.0 points higher at L3"], []),
           "ruled out": (S_("ruled out", "ruled out"), ["does not make our decoder contradict itself less by more than 2.1 points where it gets L3 wrong, against naming each code on its own (two seeds). We found no difference in accuracy"], ["At the same share", "third"]),
           "ruled out, less accurate": (S_("ruled out", "ruled out", (0, 0, -4.0, 0)), [". Written that way, it is less accurate: 4.0 points lower at L3"], []), "open": (S_("open", "open"), ["we did not find that writing", "is not ruled out. We found no difference in accuracy"], ["two seeds"]),
           "the two ways differ": (S_("fewer", "ruled out"), ["one sequence against naming each code on its own: with its most probable codes it contradicts itself less; with drawn codes an advantage of more than 2.1 points is ruled out" + no3], ["chance alone", "At the same"]),
           "drawn codes alone": (S_("open", "fewer"), ["with drawn codes it contradicts itself less" + no3, "Levels drawn apart contradict each other by chance alone"], []),
           "drawn codes alone, linear layers": (S_("open", "fewer", side="lin"), ["one sequence against three linear layers that name classes, with the same training: "], ["chance alone"]),
           "no larger than accuracy makes": (S_(C={"code": {"best": cmp(-1.3), "draw": cmp(-1.4)}}), ["The difference is no larger than accuracy alone can make."], ["At the same share"]),
           "larger than that, more accurate": (S_(C={"code": {"best": cmp(-1.5), "draw": cmp(-1.41)}}), [clear], ["no larger"]),
           "the same, less accurate": (S_(C={"code": {"best": cmp(-2.0), "draw": cmp(-2.1)}}, wrong3={(s, w): 61.0 + (s == "seq") for s in ("seq", "code") for w in WAYS}), ["The difference is no larger than accuracy alone can make."], ["At the same share"]),
           "in one way alone": (S_(C={"code": {"best": cmp(-5.0), "draw": cmp(-1.3)}}), ["With drawn codes, the difference is no larger than accuracy alone can make."], ["At the same share"]),
           "gone at equal accuracy": (S_(lv=lv(difference=-1.9)), ["At the same share of wrong pixels it is 1.9 points, no more than 2.1 points, so accuracy may explain it (" + seq], ["still"]),
           "no more than two runs": (S_(lv=lv(difference=-3.0, noise=3.2)), ["it is 3.0 points, no more than two runs of one arm differ, so accuracy may explain it"], ["still"]), "turned round at equal accuracy": (S_(lv=lv(difference=2.5)), ["it goes the other way, by 2.5 points, so accuracy may explain it"], ["still"]),
           "the other arm is read early": (S_(lv=lv(early="side")), ["naming each code on its own is the more accurate and was read at an earlier epoch for this, and less training alone may add contradictions)"], ["writing one after another is the more", "so less trained"]),
           "more, and the sequence read early": (S_("more", "more", lv=lv(difference=5.0)), ["writing one after another is the more accurate and was read at an earlier epoch for this, and less training alone may add contradictions)"], ["so less trained"]),
           "more, and the other arm read early": (S_("more", "more", lv=lv(difference=5.0, early="side")), ["naming each code on its own is the more accurate and was read at an earlier epoch for this, so less trained)"], ["may add"]),
           "never as inaccurate": (S_(lv=lv(short=1.3)), ["Whether it stands at equal accuracy is not settled: the more accurate arm was never within 1 point of the other's share of wrong pixels (1.3 points short)"], ["still"]), "just near enough": (S_(lv=lv(short=1.0)), [clear], ["not settled"]),
           "linear layers more accurate": (S_(side="lin", lv=lv(**{"epochs kept": False, "short": 1.4})), ["not settled: the linear layers are the more accurate side, and their earlier epochs were not kept"], ["still"]),
           "against linear layers": (S_(side="lin"), ["On reBEN, our decoder contradicts itself less where it gets L3 wrong when it writes its three levels in one sequence, coarse to fine, than when three linear layers name the classes, with the same training, and we found", "there one sequence is the more accurate and"], ["same codes"]),
           "linear layers a little more accurate": (S_(side="lin", lv=lv(**{"wrong at L3, %": [58.35, 58.18], "as read": 4, "short": 0.7})), ["it is still 5.0 points (selection patches; there the linear layers are the more accurate by 0.2 points of the pixels, and both are compared as they are)."], ["earlier epoch", "one sequence is the more accurate"]),
           "the same, in three of the four pairs": (S_(side="lin", lv=lv(**{"wrong at L3, %": [58.35, 58.33], "as read": 3})), ["the linear layers are the more accurate by less than 0.1 points of the pixels, and both are compared as they are, except in 1 of the 4 pairs of runs, where the sequence is the more accurate and was read at an earlier epoch)."], ["for this"]),
           "the same, and it does not stand": (S_(side="lin", lv=lv(**{"wrong at L3, %": [58.9, 58.1], "as read": 4, "difference": -1.9})), ["so accuracy may explain it (selection patches; there the linear layers are the more accurate by 0.8 points of the pixels, and both are compared as they are)."], ["earlier epoch"]),
           "codes named apart a little more accurate": (S_(lv=lv(**{"early": "side", "wrong at L3, %": [58.35, 58.18], "as read": 1})), ["naming each code on its own is the more accurate and was read at an earlier epoch for this"], ["as they are"]),
           "at five times the rate": (S_(side="lin", times=5), ["with the same training but at a fifth of the learning rate"], []),
           "another rate suits one arm": (S_(rate={"rate": 2e-5, "tops": {"seq": {2e-5: 40.0, 1e-4: 39.0}, "code": {2e-5: 40.0, 1e-4: 40.6}}}), ["; at the other rate, 1e-4, naming each code on its own would have scored 0.6 points higher on the selection patches" + no3], ["writing one after another would"]),
           "a rate is lost": (S_(rate={"rate": 2e-5, "tops": {"seq": {2e-5: 40.0, 1e-4: None}, "code": {2e-5: 40.0, 1e-4: 45.0}}}, **{"other rate": None}), ["; the rate 1e-4 is out because writing one after another came apart there; at the other rate, 1e-4, naming each code on its own would have scored 5.0 points higher"], []),
           "one rate alone": (S_(rate={"rate": 2e-5, "tops": {q: {2e-5: 40.0} for q in A.PAIR}}, **{"other rate": None}), ["; no other rate than 2e-5 was looked at"], []),
           "the other rate turns it round": (S_(**{"other rate": {"rate": 1e-4, "difference": 3.0}}), ["At the other rate (1e-4, one seed, selection patches) the difference goes the other way, by 3.0 points"], []),
           "does not follow its map": (S_(kept="no"), ["But its finer levels hardly follow the L1 map it wrote (at most 0.1, where 1 is always), so it is not shown that its lead comes from reading that map."], []), "follows its map": (S_(kept="yes"), [clear], ["follow"]),
           "ruled out, follows": (S_("ruled out", "ruled out", kept="yes"), ["naming each code on its own, although its finer levels follow the coarse map it wrote (two seeds)"], []), "open, does not follow": (S_("open", "open", kept="no"), ["Its finer levels do not follow the coarse map it wrote, so this training did not bring that into use."], ["But"])}
    x = lambda clear=True, why="WHY", less=False, hardly=False, level=False, mixed="": {"clear": clear, "why": None if clear else why, "less": less, "mixed": mixed, "hardly": hardly, "level": level}
    B = lambda p, q, side="code", times=(1, 1): both(p, q, side, times)
    V = lambda *q, **kw: summary(facts(*q, **{k: v for k, v in kw.items() if k != "lv" or v}) | ({"level": {"code": None}} if kw.get("lv") == 0 else {}), "code")
    pixels = lambda b, d: {(s, w): v for s in ("seq", "code") for w, v in (("best", b), ("draw", d), ("vote", 25.0))}
    two, one = "On MM-5B and on reBEN, with the same codes and the same training, our decoder's three levels contradict each other less where L3 is wrong when it writes them one after another than when it names each code on its own", "So this holds for one dataset and is not a general statement."
    out |= {"both clear": (B(x(), x()), [two + " (two seeds on each, not confirmed by a third; checked at equal accuracy on reBEN only)."], ["accurate that way"]), "both clear, both checked": (B(x(level=True), x()), ["checked at equal accuracy on both"], []),
            "both clear, less accurate on one": (B(x(), x(less=True)), [two + ", but it is less accurate that way on reBEN (two seeds"], ["on MM-5B (", "on both ("]), "both clear, less accurate on both": (B(x(less=True), x(less=True)), ["less accurate that way on both ("], []),
            "both clear, mixed on one": (B(x(), x(mixed="higher at L2, lower at L3")), [two + ", but its accuracy is mixed on reBEN: higher at L2, lower at L3 (two seeds on each"], ["less accurate", "on MM-5B ", "on both:"]),
            "both clear, mixed alike on both": (B(x(mixed="higher at L2, lower at L3"), x(mixed="higher at L2, lower at L3")), [two + ", but its accuracy is mixed on both: higher at L2, lower at L3 (two seeds on each"], ["on reBEN higher"]),
            "both clear, mixed on both": (B(x(mixed="higher at L2, lower at L3"), x(mixed="lower at L1, with more pixels right at L3")), [", but its accuracy is mixed on both: on MM-5B higher at L2, lower at L3; on reBEN lower at L1, with more pixels right at L3 (two seeds on each"], []),
            "less accurate on one, mixed on the other": (B(x(less=True), x(mixed="higher at L2, lower at L3")), [", but it is less accurate that way on MM-5B, and its accuracy is mixed on reBEN: higher at L2, lower at L3 (two seeds on each"], ["on both ("]),
            "both clear, one hardly follows": (B(x(hardly=True), x()), ["On MM-5B its finer levels hardly follow the L1 map it wrote"], ["On reBEN its finer"]),
            "reBEN alone": (B(x(False), x()), ["On reBEN, with the same codes", "(two seeds, not confirmed by a third). On MM-5B we have no clear lead: WHY. " + one], ["On MM-5B and on reBEN"]), "MM-5B alone": (B(x(), x(False), "code"), ["On MM-5B, with the same codes", "On reBEN we have no clear lead: WHY. " + one], []),
            "reBEN alone, less accurate": (B(x(False, less=True), x(less=True)), ["on its own, but it is less accurate that way (two seeds"], []), "reBEN alone, mixed": (B(x(False, mixed="lower at L1"), x(mixed="higher at L2, lower at L3")), ["on its own, but its accuracy is mixed: higher at L2, lower at L3 (two seeds, not"], ["lower at L1", "mixed on"]), "neither": (B(x(False, "A"), x(False, "B")), ["We have no clear lead on either dataset for writing the three levels one after another over naming each code on its own. On MM-5B: A. On reBEN: B."], ["less where"]),
            # from the numbers to that sentence: MM-5B's rule for a clear lead, and every reason why there is none
            **{f"MM-5B, {n}": (B(V(data="MM-5B", **kw), V()), [("On MM-5B and on reBEN, with the same" if why is None else f"On MM-5B we have no clear lead: {why}. {one}"), *more], []) for n, (kw, why, more) in {
                "inside the control, no check": ({"lv": 0, "wrong": pixels(32.4, 32.4)}, None, ["checked at equal accuracy on reBEN only"]), "just outside, no check": ({"lv": 0, "wrong": pixels(32.6, 30.0)}, WHY["outside"], []),
                "outside with drawn codes alone": ({"lv": 0, "wrong": pixels(30.0, 34.0)}, WHY["outside"], []), "outside, but it stands": ({}, None, ["checked at equal accuracy on both"]),
                "inside, and it does not stand": ({"lv": lv(difference=-1.0), "wrong": pixels(30.0, 30.0)}, WHY["does not"], []), "inside, not settled": ({"lv": lv(short=1.4), "wrong": pixels(30.0, 30.0)}, None, ["checked at equal accuracy on reBEN only"]),
                "outside, not settled": ({"lv": lv(short=1.4)}, WHY["outside"], []), "inside, cannot be read": ({"lv": lv(**{"epochs kept": False, "short": 1.4}), "wrong": pixels(30.0, 30.0)}, None, ["on reBEN only"]),
                "small, the more accurate side": ({"C": {"code": {"best": cmp(-2.0), "draw": cmp(-2.0)}}}, WHY["small"], []), "just large enough": ({"C": {"code": {"best": cmp(-2.2), "draw": cmp(-2.2)}}}, None, [])}.items()},
            **{f"reBEN, {n}": (B(V(data="MM-5B"), V(*q, **kw)), [f"On reBEN we have no clear lead: {why}. {one}"], []) for n, (q, kw, why) in {
                "more": (("more", "more"), {"lv": lv(difference=5.0)}, WHY["more"]), "ruled out": (("ruled out", "ruled out"), {}, WHY["ruled out"]), "open": (("open", "open"), {}, WHY["open"]), "two words": (("fewer", "open"), {}, WHY["split"]),
                "small": ((), {"C": {"code": {"best": cmp(-1.4), "draw": cmp(-1.4)}}}, WHY["small"]), "small in one way": ((), {"C": {"code": {"best": cmp(-4.0), "draw": cmp(-1.4)}}}, WHY["small"] + " in one of the two ways of reading"),
                "does not stand": ((), {"lv": lv(difference=-2.0)}, WHY["does not"]), "not settled": ((), {"lv": lv(short=1.4)}, WHY["not settled"])}.items()},
            **{f"accuracy on both, {n}": (B(V(data="MM-5B"), V("fewer", "fewer", q)), [f"on its own, but {want} (two seeds on each"], never) for n, (q, want, never) in {
                "a loss at L3 beside a gain at L2": ((0, 1.6, -4.8, 0), "its accuracy is mixed on reBEN: higher at L2, lower at L3", ["pixels right"]), "the same, fewer pixels": ((0, 1.6, -4.8, -1.5), "its accuracy is mixed on reBEN: higher at L2, lower at L3", ["pixels right"]),
                "a loss at L1, fewer pixels": ((-2.0, 1.6, 0, -1.5), "its accuracy is mixed on reBEN: higher at L2, lower at L1, with fewer pixels right at L3", []), "lower, more pixels": ((-2.0, -1.6, -3.5, 1.5), "its accuracy is mixed on reBEN: lower at L1, L2 and L3, with more pixels right at L3", []),
                "higher, fewer pixels": ((2.0, 0, 3.5, -1.5), "its accuracy is mixed on reBEN: higher at L1 and L3, with fewer pixels right at L3", []), "fewer pixels alone": ((0, 0, 0, -1.5), "it is less accurate that way on reBEN", ["mixed"])}.items()},
            "accuracy on both, no loss": (B(V(data="MM-5B", acc=(0, 0, 0, 0)), V("fewer", "fewer", (2.0, 0, 3.5, 1.5))), [two + " (two seeds on each"], ["accurate that way", "mixed"]),
            **{f"MM-5B's file, {n}": (joined(mm_file(*q, **kw), {sv: {s: V() for s in ("code", "lin")} for sv in SAVES}, sv, side, (1, 1)), want, never) for n, (q, kw, sv, side, want, never) in {
                "a lead that stands": (("code",), {}, "score", "code", ["On MM-5B and on reBEN, with the same codes", "checked at equal accuracy on both"], ["less accurate"]),
                "less accurate, does not follow": (("code",), {"acc": -4.0, "keeps": "no"}, "score", "code", ["but it is less accurate that way on MM-5B (two seeds", "On MM-5B its finer levels hardly follow"], []),
                "higher at L1, lower at L3": (("code",), {"acc": -4.0, "at1": 2.0}, "score", "code", ["but its accuracy is mixed on MM-5B: higher at L1, lower at L3 (two seeds on each"], ["less accurate"]),
                "the other save says nothing on the map it follows": (("code",), {"keeps": "no"}, "loss", "code", ["On MM-5B and on reBEN"], ["hardly follow"]),
                "accuracy alone": (("code",), {"lead": 0.0}, "score", "code", [f"On MM-5B we have no clear lead: {WHY['does not']}. {one}"], []),
                "the other arm more accurate by 4 points": (("code",), {"at": 57.0, "wrong": 31.0}, "score", "code", ["checked at equal accuracy on reBEN only"], []), "the same, outside the control": (("code",), {"at": 57.0}, "score", "code", [f"On MM-5B we have no clear lead: {WHY['outside']}."], []),
                "no epochs": (("code",), {"curves": False, "wrong": 31.0}, "score", "code", ["checked at equal accuracy on reBEN only"], []), "one way alone": (("code",), {"ways": ("best",)}, "loss", "code", ["At this save nothing is said on both datasets: on MM-5B the codes named apart were read there with the most probable codes only."], ["reBEN"]),
                "linear layers, inside": (("lin",), {"curves": False, "wrong": 31.0}, "score", "lin", ["On MM-5B and on reBEN, our decoder's three levels", "three linear layers name the classes, with the same training (two seeds on each", "on reBEN only"], ["same codes"]),
                "linear layers, outside": (("lin",), {"curves": False}, "score", "lin", [f"On MM-5B we have no clear lead: {WHY['outside']}."], [])}.items()},
            "the free way": (free_way({"lin": 51.04, "code": 52.0, "seq": 53.0}), ["All three levels are then right in 51.0% of the pixels for the linear layers, in 52.0% for codes named apart and in 53.0% for the sequences (each through its 8 draws)."], []),
            "the free way, no linear layers": (free_way({"code": 52.0, "seq": 53.0}), ["All three levels are then right in 52.0% of the pixels for codes named apart and in 53.0% for the sequences"], ["linear"]),
            "both, linear layers": (B(x(), x(), "lin", (1, 5)), ["than when three linear layers name the classes (on MM-5B with the same training, on reBEN with the same training but at a fifth of the learning rate)"], ["same codes"])}
    return out


def true(t: str, f: dict, side: str) -> list:
    """What a sentence claims, held against the planted numbers by a second writing of the rule. The names of what is wrong."""
    C, a, l, w3 = f["C"][side], f["acc"][side], f["level"][side], f["wrong3"]
    clearly = lambda c: abs(c["difference"]) > c["largest_seed_gap"] and c["ci"][0] * c["ci"][1] > 0
    sign = lambda c: int(np.sign(c["difference"])) if clearly(c) else 0
    b, d = sign(C["best"]), sign(C["draw"])
    not_more = [c["ci"][0] > -2.1 and c["largest_seed_gap"] < 2.1 and not clearly(c) for c in (C["best"], C["draw"])]
    lv, p = {k: sign(a[f"miou{k}"]) for k in LV}, sign(a["right3"])
    whole = "our decoder contradicts itself " in t
    lead = b == d == -1
    size = [abs(C[k]["difference"]) > (2.1 if (w3["seq", k] - w3[side, k]) * -np.sign(C[k]["difference"]) > 0 else 1.4) for k in WAYS]
    near_ = l["epochs kept"] and l["short"] <= 1
    plain = side == "lin" and l["wrong at L3, %"][0] > l["wrong at L3, %"][1]         # the linear layers are the more accurate side: nothing of theirs can be read earlier
    same = near_ and l["difference"] * C["best"]["difference"] > 0 and abs(l["difference"]) > max(2.1, l["noise"])
    says = {"less, both ways": ("contradicts itself less where" in t, lead), "more, both ways": ("contradicts itself more where" in t, b == d == 1), "ruled out": ("does not make our decoder contradict itself less by more" in t, all(not_more)),
            "open": ("we did not find that writing" in t, not any(not_more) and b == d == 0), "two words": ("one sequence against" in t, (b, not_more[0]) != (d, not_more[1])),
            "less accurate": ("it is less accurate" in t, (min(lv.values()) < 0 <= min(lv.values()) + 1 and max(lv.values()) <= 0 and p <= 0) or (not any(lv.values()) and p < 0)),
            "more accurate": ("it is more accurate" in t, min(lv.values()) >= 0 and (lv[3] > 0 or p > 0) and p >= 0), "no difference in accuracy": ("ound no difference in accuracy" in t, not any(lv.values()) and p == 0),
            "each level named": (sorted({k for k in LV if f"at L{k}" in t.replace("right at L3", "").replace("; at L3 we found", "").replace("wrong at L3", "")}), sorted(k for k in LV if lv[k])),
            "under the bar": ("under our bar" in t, lv[3] != 0 and abs(a["miou3"]["difference"]) < 3), "still": ("it is still" in t, whole and all(size) and same), "no larger": ("no larger than accuracy alone can make" in t, whole and not all(size)),
            "not settled": ("not settled" in t, whole and all(size) and not near_), "accuracy may explain it": ("accuracy may explain it" in t, whole and all(size) and near_ and not same),
            "which way the early arm pushes": ("less training alone may add" in t, whole and all(size) and near_ and not plain and (l["early"] == "side") == (C["best"]["difference"] < 0)),
            "read earlier": ("was read at an earlier epoch for this" in t, whole and all(size) and near_ and not plain), "as they are": ("the linear layers are the more accurate by" in t and "both are compared as they are" in t, whole and all(size) and near_ and plain),
            "third seed": ("not confirmed by a third" in t, b != 0 or d != 0), "chance": ("by chance alone" in t, side == "code" and d == -1 and b != d)}
    v = verdict(f, side)
    says["clear"] = (v["clear"], lead and all(size) and same)
    says["why"] = (v["clear"], v["why"] is None or b == d == 1 and v["clear"])
    return [k for k, (x, y) in says.items() if x != y]


def true_of_both(t: str, x: list, side: str) -> list:
    """The same for the sentence on both datasets. x: (dataset, its facts, whether its lead is clear), MM-5B first. A loss at any level or in the pixels right at L3 must be named with its dataset."""
    sign = lambda c: int(np.sign(c["difference"])) if abs(c["difference"]) > c["largest_seed_gap"] and c["ci"][0] * c["ci"][1] > 0 else 0
    names, wrong = [n for n, _, clear in x if clear], []
    on = lambda m: [] if not m else names if m[1] == "both" or not m[1] else [m[1]]
    less, mix = re.search(r"it is less accurate that way(?: on (both|MM-5B|reBEN))?", t), re.search(r"its accuracy is mixed(?: on (both|MM-5B|reBEN))?: (.*?) \(two seeds", t)
    if (less or mix) and len(names) == 2 and not all(m[1] for m in (less, mix) if m):
        wrong.append("a loss without its dataset")
    for n, f, clear in x:
        s, p = [sign(f["acc"][side][f"miou{k}"]) for k in LV], sign(f["acc"][side]["right3"])
        down, up = min(s) < 0 or p < 0, max(s) > 0 or p > 0
        if (n in on(less)) != (clear and down and not up) or (n in on(mix)) != (clear and down and up):
            wrong.append(f"{n}: the loss")
        elif n in on(mix):
            own = mix[2] if f"on {n} " not in mix[2] else mix[2].split(f"on {n} ")[1].split("; on ")[0]
            said = {w: sorted(map(int, re.findall(r"L(\d)", q[1]))) if (q := re.search(rf"{w} at ((?:L\d(?:, | and )?)+)", own)) else [] for w in ("higher", "lower")}
            if said != {"higher": [k for k, v in zip(LV, s) if v > 0], "lower": [k for k, v in zip(LV, s) if v < 0]} or ("more pixels right" in own) != (p > 0 and s[2] <= 0) or ("fewer pixels right" in own) != (p < 0 and s[2] >= 0):
                wrong.append(f"{n}: the levels")
    if t.startswith("On MM-5B and on reBEN") != (len(names) == 2) or ("not a general statement" in t) != (len(names) == 1) or t.startswith("We have no clear lead on either") != (not names):
        wrong.append("which case")
    return wrong


def r9() -> dict:
    P = planted()
    miss = {k: [q for q in want if q not in t] + [f"NOT: {q}" for q in never if q in t] for k, (t, want, never) in P.items()}
    names = list(P)
    other = [k for k, n in zip(names, names[1:] + names[:1]) if all(q in P[n][0] for q in P[k][1])]      # every sentence held against the next case's
    g, wrong, seen, pair, joint, blind = np.random.default_rng(0), {}, {}, {}, {}, 0
    for i in range(20_000):
        side = ("code", "lin")[i % 2]
        draw = lambda s, first: cmp(float(g.normal(0, s)), float(g.uniform(0.2, 3.0)), float(g.uniform(0, 2.6)), first)
        l = {"early": ("seq", "side")[int(g.integers(2))], "epochs kept": True, "difference": float(g.normal(-2, 3)), "four": [], "short": float(max(0, g.normal(0, 1))), "noise": float(g.uniform(0, 4)), "as read": int(g.integers(5)), "wrong at L3, %": [float(g.uniform(58, 60)), float(g.uniform(58, 60))]}
        if side == "lin":
            l |= {"early": "seq", "epochs kept": l["short"] <= 1 or i % 4 == 1}
        f = facts(side=side, lv=l, C={side: {k: draw(3.0, 12.0) for k in ("best", "draw", "vote")}}, wrong3={(s, w): float(g.uniform(55, 65)) for s in ("seq", side) for w in ("best", "draw", "vote")},
                  kept=("yes", "no", "in part", "", "broken")[int(g.integers(5))]) | {"acc": {side: {k: draw(2.0, 40.0) for k in ("miou1", "miou2", "miou3", "right3")}}}
        t, kind = sentence(f, side)
        seen[kind[0]] = seen.get(kind[0], 0) + 1
        for q in true(t, f, side):
            wrong.setdefault(q, []).append(t)
        if i % 4 > 1:                                                                 # with the last facts of this side, as the two datasets; more often than not with a planted lead that is clear
            f = f | ({"C": {side: {k: cmp(-9.0) for k in ("best", "draw", "vote")}}, "level": {side: l | {"difference": -9.0, "noise": 1.0, "short": 0.2, "epochs kept": True}}} if g.random() < 0.6 else {})
            if side in pair:
                q = pair.pop(side) | {"data": "MM-5B"}
                x = [("MM-5B", q, verdict(q, side)["clear"]), ("reBEN", f, verdict(f, side)["clear"])]
                t = both(summary(q, side), summary(f, side), side, (1, 1))
                n = f"{sum(c for *_, c in x)} clear"
                joint[n] = joint.get(n, 0) + 1
                for w in true_of_both(t, x, side):
                    wrong.setdefault(f"both: {w}", []).append(t)
                blind += bool(true_of_both(both(*(summary(z, side) | {"mixed": ""} for _, z, _ in x), side, (1, 1)), x, side))      # the control: the sentence without its word on a mixed accuracy
            else:
                pair[side] = f
    whole = [k for k, (t, *_) in P.items() if "  " in t or ".." in t or not t.endswith(".") or " None" in t or "nan" in t]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "planted.md").write_text("# Planted answers (no result stands in here)\n\n" + "\n".join(f"- **{k}:** {t}" for k, (t, *_) in P.items()) + "\n")
    return {"ok": not any(miss.values()) and not wrong and not whole and len(seen) == 5 and len(joint) == 3, "ctrl": len(other) <= 0.1 * len(P) and blind > 100, "missed": {k: v for k, v in miss.items() if v}, "false": {k: (len(v), v[0]) for k, v in wrong.items()}, "badly written": whole, "cases": len(P), "random": seen, "on both datasets": joint, "a mixed accuracy left out, noticed": blind,
            "another case's sentence would do": other}


def r10() -> dict:
    """An arm gets more accurate epoch by epoch and its contradictions follow one law of the share of wrong pixels; a planted lead moves one arm off that law."""
    law = lambda w: 8 + 0.35 * (w - 55)
    run = lambda ws, lead=0.0: [(w, law(w) - lead) for w in ws]
    a, a2, b, b2 = [80, 70, 64, 61, 59.0], [81, 71, 65, 62, 59.4], [82, 74, 68, 65.0], [82, 73, 69, 65.6]
    quiet = lambda *ls: [(run(a), run(a2)), (run(b), run(b2))]
    none = level([run(a), run(a2)], [run(b), run(b2)], quiet())
    lead = level([run(a, 5), run(a2, 5)], [run(b), run(b2)], quiet())
    turned = level([run(b, 5), run(b2, 5)], [run(a), run(a2)], quiet())               # the sequence is the less accurate arm: the other one is read early
    short = level([run([62.0, 60, 59]), run([62.0, 60, 59])], [run(b), run(b2)], quiet())
    lone = level([run(b, 5), run(b2, 5)], [run([59.0]), run([59.4])], quiet()[:1])
    close = level([run(b, 5), run(b2, 5)], [run([64.7]), run([64.9])], quiet()[:1])   # more accurate by at most 1 point in every pair: the epochs that are read, as they are
    point = level([run(a, 5), run(a2, 5)], [run([65.0]), run([65.6])], quiet()[:1])   # the linear layers: single epochs, read late, against early sequences
    split = level([run([80, 65.0], 5), run([80, 63.0], 5)], [run([82, 64.6]), run([82, 65.4])], quiet())
    back = at_error([(70, 1.0), (60, 2.0), (66, 3.0), (58, 4.0)], 64)                 # an epoch that went back: the last crossing counts
    naive = float(np.mean([run(a)[-1][1], run(a2)[-1][1]]) - np.mean([run(b)[-1][1], run(b2)[-1][1]]))      # without the check, accuracy alone looks like a lead
    raw = 100 * np.array([4, 6]) / np.array([10, 24])

    def storable(x) -> bool:                                                          # the counts give numpy's numbers, and the read stores what it makes of them
        try:
            return bool(json.dumps(x))
        except TypeError:
            return False
    counted = lambda q: [(np.float64(w), np.float64(c)) for w, c in q]
    ok = {"what the read stores": storable(level([counted(run(b, 5)), counted(run(b2, 5))], [counted(run([64.7])), counted(run([64.9]))], quiet()[:1])) and not storable(np.int64(1)), "accuracy alone shows nothing": abs(none["difference"]) < 1e-9 and stands(none, -1) == "does not" and naive < -LOW, "a planted lead stands": abs(lead["difference"] + 5) < 1e-9 and stands(lead, -1) == "stands" and lead["early"] == "seq",
          "read the other way round": abs(turned["difference"] + 5) < 1e-9 and stands(turned, -1) == "stands" and turned["early"] == "side", "falls short": abs(short["short"] - 3.6) < 1e-9 and stands(short, -1) == "not settled",
          "no epochs kept": not lone["epochs kept"] and stands(lone, -1) == "not settled", "a little more accurate, no epochs kept": close["as read"] == 4 and point["as read"] == lead["as read"] == 0 and close["epochs kept"] and abs(close["short"] - 0.9) < 1e-9 and stands(close, -1) == "stands" and abs(
              close["difference"] - np.mean([law(x) - 5 - law(y) for x in (65.0, 65.6) for y in (64.7, 64.9)])) < 1e-9, "one pair the other way round": abs(split["short"] - 0.4) < 1e-9 and split["early"] == "seq" and split["as read"] == 1, "single epochs beside": abs(point["difference"] + 5) < 1e-9 and stands(point, -1) == "stands", "the last crossing": abs(back[0] - 3.25) < 1e-9 and back[1] == 0,
          "one arm's runs": abs(none["noise"]) < 1e-9, "counts": np.allclose([wrong_of([100, 0, 0, 24, 6]), contra_of([100, 0, 0, 24, 6])], [24, raw[1]]), "the lead's sign": stands(lead, 1) == "does not"}
    return {"ok": all(ok.values()), "ctrl": stands(lead, -1) != stands(none, -1), "failed": [k for k, v in ok.items() if not v], "naive difference": naive}


def r13() -> dict:
    """The counts on stored maps against Section 21's stored ones, tile by tile."""
    z, same, RD = np.load(A.BASE / "same_reben" / "among_wrong" / "among_wrong.npz"), {}, reader()
    name = "ours_pretrained_lr2e-05_s42"
    get = {("S", "s42", "-", "draw0"): "sample0|-|42", ("S", "s42", "-", "draw5"): "sample5|-|42", ("S", "s42", "-", "joint"): "vote|-|42", ("O", name, "score", "best"): "O|score|42"}
    share = {}
    for key, k in get.items():
        t = tally(key)
        same[k] = np.array_equal(t["bad"][:, 1:], z[k]) and np.array_equal(t["bad"][:, 0], t["lab"])
        share[k] = 100 * float(t["bad"][:, 4].sum() / t["bad"][:, 3].sum())
    f = lambda q: [float((q["keep"][:, j, 1].sum() - q["keep"][:, j, 2].sum()) / (q["keep"][:, j, 0].sum() - q["keep"][:, j, 2].sum())) for j in (0, 1)]
    own, alone = tally(("S", "s42", "-", "draws")), tally(("S apart", "s42", "-", "draws"))
    all8 = sum(z[f"sample{j}|-|42"] for j in range(DRAWS))
    same["the halves add up to the 8 sequences"] = np.array_equal(own["halves"].sum(1)[:, 1:], all8[:, 2:])
    a, b = f(own), f(alone)
    of = lambda x: jumps(json.loads((A.BASE / x / "done.json").read_text()))          # did they train normally? The stored arms that these runs are built like, and two that did not
    calm = {x: of(x) for x in (f"same_reben/runs/{name}", "same_reben/runs/ours_pretrained_lr2e-05_s43", "codes/runs/ours_codes_lr0.0001_s42", "codes/runs/ours_codes_lr0.0001_s43")}
    wild = {x: of(x) for x in ("random_reben/runs/terramind_random_lr0.0001_s42", "random_reben/runs/terramind_random_lr0.0001_s43")}
    return {"ok": all(same.values()) and min(a) > 0.5 and abs(share["O|score|42"] - 11.14) < 0.01 and max(calm.values()) <= JUMP, "ctrl": max(map(abs, b)) < 0.05 and not np.array_equal(z["sample0|-|42"], z["sample5|-|42"]) and min(wild.values()) > JUMP,
            "failed": [k for k, v in same.items() if not v], "contradicting where L3 is wrong, %": share, "our own way's sequences follow their L1 map": a, "its levels written apart": b, "13 classes": len(RD.COMMON3), "held-out loss above its lowest, times": calm | wild}


CHECKS = {"R9": r9, "R10": r10, "R13": r13}


def cmd_gate(a) -> int:
    import terramind_ft as TF
    f = OUT / "gate_read.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    for k in a.only.split("+") if a.only else CHECKS:
        t = time.time()
        res[k] = json.loads(json.dumps(CHECKS[k](), default=lambda v: v.item()))
        print(k, json.dumps(res[k]), f"{time.time() - t:.0f} s", flush=True)
    left = [k for k in CHECKS if not (res.get(k, {}).get("ok") is True and res[k].get("ctrl") is True)]
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("count", "read", "both", "gate"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    return {"count": cmd_count, "read": cmd_read, "both": cmd_both, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
