#!/usr/bin/env python
"""Paper C, one recipe on the same tokens: when a network gets the finest class (L3) wrong, how often do its broader classes contradict it, and
is that rarer on one network than on the other? Stored test maps only, CPU, `mor` env.

  N  TerraMind-B, three heads, from the stored tokens      O  our decoder under the same recipe, three heads
  S  our decoder trained and written our own way: level by level, in sequence (the joint vote of 8), and one sequence

    count --o RUN RUN [...] [--stand-in]     the pixels that two maps both get wrong, per scene
    read  --o RUN RUN [...] [--stand-in]     the statements fixed beforehand (plan, Section 21)
    test                                     every statement on planted numbers, and the counts on planted maps
The word comes from one share: of the pixels where L3 is wrong, those whose three levels contradict the tree. A control chose it: between four
TerraMind-B arms of one design and very different accuracy it found no difference in 12 comparisons, while the share among all wrong pixels
found 2 and the share on the pixels both get wrong found 10, always in favour of the weaker arm. Those two are printed beside it.
"Fewer" and "more" need the interval off 0 and a difference larger than both seed gaps; otherwise "no difference found". Accuracy alone moved
the share by up to 2.1 points in the control: a smaller lead of the less accurate network carries that note.
--stand-in: a rehearsal in which stored runs of N stand in for O; written to a folder of its own.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft as TF                                                             # noqa: E402
import terramind_ft_read as RD                                                        # noqa: E402

R, BASE = RD.R, TF.OUT
CODE = hashlib.sha256(Path(__file__).read_bytes() + TF.CODE.encode() + RD.CODE.encode()).hexdigest()
SAVES, SEEDS = ("score", "loss"), (42, 43)
SAVE = {"score": "best-scoring", "loss": "lowest-loss"}
STORED = "mm5b_tokens_all_upernet_lr2e-05_fixed_s{}"
FAIL = "the read is invalid: "
SHIFT, NOTE = 2.1, ". The difference is no larger than the shift between arms of one design that differ only in accuracy"
size = lambda c: f"{c['terramind']:.1f} against {c['ours']:.1f}, {c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], seed gap {c['largest_seed_gap']:.1f}"


def at(folder: Path, f, *x):
    """A call of the frozen reader on another folder's runs and counts."""
    keep = TF.RUNS, RD.COUNTS
    TF.RUNS, RD.COUNTS = folder / "runs", folder / "counts"
    try:
        return f(*x)
    finally:
        TF.RUNS, RD.COUNTS = keep


def masks(m, t3) -> tuple:
    """On the labelled pixels: some level wrong; the levels contradict the tree; L3 wrong."""
    L, (a, b, c) = t3 > 0, (np.asarray(q) for q in m)
    w3 = L & (c != t3)
    return w3 | (L & ((a != R.P1[t3]) | (b != R.P2[t3]))), L & ((R.P2[c] != b) | (R.P1[c] != a)), w3


def shared(x: tuple, y: tuple) -> tuple:
    """Pixels that both maps get wrong, and how many of them contradict the tree in x and in y."""
    q = x[0] & y[0]
    return q.sum(), (q & x[1]).sum(), (q & y[1]).sum()


side = lambda c: 1 if c["ci"][0] > 0 else -1 if c["ci"][1] < 0 else 0


# --------------------------------------------------------------------------------------------------------- the words
def word(c: dict) -> str:
    """The first network against the second, on contradictions."""
    w = {0: "no difference found", -1: "fewer", 1: "more"}[side(c)]
    return w if c["over_gaps"] or not side(c) else "no finding (the interval is off 0, but within a seed gap)"


def noted(c: dict, wrong: tuple) -> str:
    """wrong: how many pixels each of the two networks gets wrong. A lead of the less accurate one that accuracy alone could give is said to be so."""
    w, d = word(c), c["difference"]
    lean = w in ("fewer", "more") and abs(d) <= SHIFT and (wrong[0] > wrong[1] if d < 0 else wrong[1] > wrong[0])
    return NOTE if lean else ""


def network(o: str) -> str:
    """O against N, where neither writes in sequence."""
    if o == "fewer":
        return "With three parallel heads our network contradicts itself less than TerraMind-B's: part of the agreement comes with the network"
    if o == "more":
        return "With three parallel heads our network contradicts itself more than TerraMind-B's"
    if o == "no difference found":
        return "With three parallel heads we found no difference between our network and TerraMind-B's in how often they contradict themselves"
    return f"With three parallel heads: our network against TerraMind-B's, {o}"


def sequence(o: str) -> str:
    """One of our sequences against O, on our network."""
    head = "On our network, one coarse-to-fine sequence contradicts itself "
    if o in ("fewer", "more"):
        return head + ("less" if o == "fewer" else "more") + " than three parallel heads. The two were also trained differently"
    if o == "no difference found":
        return "On our network we found no difference in contradictions between one coarse-to-fine sequence and three parallel heads. The two were also trained differently"
    return f"On our network, one coarse-to-fine sequence against three parallel heads: {o}"


def statements(C: dict) -> dict:
    """C: {save: {"net_L3", "net", "net_both", the same for "seq" and "vote", "wrong": {"net": (first, second), ...}}} -> both saves, with their sizes."""
    out = {}
    for k, say, names in (("net", network, "O and N"), ("seq", sequence, "one sequence and O"), ("vote", lambda o: f"Our vote of 8 sequences against three parallel heads on our network: {o}", "the vote and O")):
        t = {s: say(word(C[s][f"{k}_L3"])) + noted(C[s][f"{k}_L3"], C[s]["wrong"][k]) for s in SAVES}
        x = t["score"] if t["score"] == t["loss"] else f"{t['score']} | at the lowest-loss save: {t['loss']}"
        out[k] = x + f" ({names}. " + " || ".join(f"{SAVE[s]} save: where L3 is wrong {size(C[s][f'{k}_L3'])}; beside it, all wrong pixels {size(C[s][k])}, pixels both get wrong {size(C[s][f'{k}_both'])}" for s in SAVES) + ")"
    return out


# --------------------------------------------------------------------------------------------------------- the counts
def sources(o: list, folder: Path) -> tuple:
    """seed -> {name: maps(i)} for the networks with two saves (N, O) and for ours (S)."""
    X = {s: {("N", sv): at(BASE, RD.ways, f"{STORED.format(s)}@{sv}")["alone"] for sv in SAVES} for s in SEEDS}
    for r in o:
        X.setdefault(seed_of(r), {}).update({("O", sv): at(folder, RD.ways, f"{r}@{sv}")["alone"] for sv in SAVES})
    S = {}
    for s in SEEDS:
        w = at(BASE, RD.ways, f"ours_{s}")
        S[s] = {"apart": w["alone"], "vote": w["sequence"], **{f"sample{j}": w[f"one_chain_{j}"] for j in range(8)}}
    return X, S


seed_of = lambda r: int(r.rsplit("_s", 1)[1])


def cmd_count(a) -> int:
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, z = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), {}
    X, S = sources(a.o, a.folder)

    def add(k, s, x):
        z.setdefault(k, np.zeros((len(names), len(x))))[s] += x
    for i in range(len(v)):
        s, t = scene[i], np.asarray(truth[i])
        for seed in SEEDS:                                                    # O's third seed, if it has one, has no partner here
            x, o = ({k: masks(f(i), t) for k, f in q[seed].items()} for q in (X, S))
            for k, m in {**x, **{(k, "-"): m for k, m in o.items()}}.items():
                add(f"{k[0]}|{k[1]}|{seed}", s, (m[0].sum(), (m[0] & m[1]).sum(), m[2].sum(), (m[2] & m[1]).sum()))
            for sv in SAVES:
                add(f"O&N|{sv}|{seed}", s, shared(x["O", sv], x["N", sv]))
                for k, m in o.items():
                    add(f"{k}&O|{sv}|{seed}", s, shared(m, x["O", sv]))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "among_wrong.npz", code=CODE, o=np.array(a.o), **z)
    print("counted", len(v), "crops")
    return 0


# ----------------------------------------------------------------------------------------------------------- the read
def averaged(f, W) -> dict:
    """Seeds -> a reader's measure; f(seed) gives a list of (contradicting, pixels) per scene, averaged over a seed's samples."""
    one = lambda s: {"x": tuple(np.mean([(100 * n.sum() / d.sum(), *(100 * (W @ n) / (W @ d))) for n, d in f(s)], 0)[q] for q in (0, slice(1, None)))}
    return RD.mean([one(s) for s in SEEDS])


def compared(z: dict, sv: str, W) -> dict:
    ways = {"seq": [f"sample{j}" for j in range(8)], "vote": ["vote"]}
    own = lambda who, save, c: averaged(lambda s: [(z[f"{k}|{save}|{s}"][:, c + 1], z[f"{k}|{save}|{s}"][:, c]) for k in who], W)
    pair = lambda who, side: averaged(lambda s: [(z[f"{k}|{sv}|{s}"][:, side], z[f"{k}|{sv}|{s}"][:, 0]) for k in who], W)
    out = {}
    for e, c in (("", 0), ("_L3", 2)):
        out[f"net{e}"] = RD.compare(own(["O"], sv, c), own(["N"], sv, c), "x")
        out |= {f"{k}{e}": RD.compare(own(w, "-", c), own(["O"], sv, c), "x") for k, w in ways.items()}
    out["net_both"] = RD.compare(pair(["O&N"], 1), pair(["O&N"], 2), "x")
    out |= {f"{k}_both": RD.compare(pair([f"{w}&O" for w in ws], 1), pair([f"{w}&O" for w in ws], 2), "x") for k, ws in ways.items()}
    bad = lambda ws, save: float(np.mean([z[f"{w}|{save}|{s}"][:, 0].sum() for w in ws for s in SEEDS]))
    return out | {"wrong": {"net": (bad(["O"], sv), bad(["N"], sv)), **{k: (bad(ws, "-"), bad(["O"], sv)) for k, ws in ways.items()}}}


def cmd_read(a) -> int:
    W, z = R.boot_weights(RD.SCENES), dict(np.load(a.out / "among_wrong.npz"))
    if str(z["code"]) != CODE or z["o"].tolist() != a.o:
        raise SystemExit(FAIL + "counted by another version or for other runs")
    share = lambda k, c=0: float(np.mean([100 * z[f"{k}|{s}"][:, c + 1].sum() / z[f"{k}|{s}"][:, c].sum() for s in SEEDS]))
    old = [f(c) for c in (0, 2) for f in (lambda c: share("apart|-", c), lambda c: float(np.mean([share(f"sample{j}|-", c) for j in range(8)])), lambda c: share("vote|-", c))]
    if [round(x, 1) for x in old] != [45.7, 12.5, 1.4, 35.8, 9.4, 1.0]:
        raise SystemExit(FAIL + f"the stored maps' shares do not come out again: {old}")
    C = {sv: compared(z, sv, W) for sv in SAVES}
    words = statements(C)
    md = [f"# Contradictions among the pixels a network gets wrong ({TF.now()}; MM-5B's 3,389 test crops, seeds 42 and 43)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += [f"- *our own weights, level by level against in sequence, where L3 is wrong:* {old[3]:.1f}% against {old[4]:.1f}% (one sequence) and {old[5]:.1f}% (the vote of 8)", "",
           "| Seeds 42 / 43 | save | a level is wrong, millions of pixels | contradicting among them, % | contradicting where L3 is wrong, % |", "|---|---|---|---|---|"]
    cells = lambda k: " | ".join(" / ".join(f"{f(z[f'{k}|{s}']):.{n}f}" for s in SEEDS) for f, n in ((lambda q: q[:, 0].sum() / 1e6, 1), (lambda q: 100 * q[:, 1].sum() / q[:, 0].sum(), 1), (lambda q: 100 * q[:, 3].sum() / q[:, 2].sum(), 1)))
    for n, k in (("N, TerraMind-B, three heads", "N"), ("O, our network, three heads", "O")):
        md += [f"| {n} | {SAVE[sv]} | {cells(f'{k}|{sv}')} |" for sv in SAVES]
    md += [f"| {n} | - | {cells(f'{k}|-')} |" for n, k in (("S, ours level by level", "apart"), ("S, ours in sequence, the first sample", "sample0"), ("S, ours in sequence, the vote of 8", "vote"))]
    TF.put(a.out / "among_wrong.json", {"when": TF.now(), "code_sha256": CODE, "o": a.o, "stand_in": a.stand_in, "words": words, "differences": C, "ours": old})
    (a.out / "among_wrong.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ----------------------------------------------------------------------------------------------------------- the test
def cmd_test(a) -> int:
    c = lambda d, lo, hi, gap=1.0: {"terramind": 10.0 + d, "ours": 10.0, "difference": d, "ci": [lo, hi], "over_gaps": abs(d) > gap, "largest_seed_gap": gap, "seeds": ((1, 2), (1, 2))}
    few, many, none, gap, slight = c(-9, -11, -7), c(9, 7, 11), c(1, -1, 3), c(2, 1, 3, 2.5), c(-2, -3, -1)
    want = {"fewer": few, "more": many, "no difference found": none, "no finding (the interval is off 0, but within a seed gap)": gap}
    r = {"words": all(word(v) == k for k, v in want.items())}
    r["eight texts, all different"] = len({f(w) for f in (network, sequence) for w in want}) == 8
    r["no text claims more than its reading"] = all(("less than" in f(w)) == (w == "fewer") and ("more than" in f(w)) == (w == "more") for f in (network, sequence) for w in want)
    r["the note on accuracy"] = [bool(noted(x, w)) for x, w in ((slight, (3, 2)), (slight, (2, 3)), (c(2, 1, 3), (2, 3)), (c(2, 1, 3), (3, 2)), (few, (3, 2)), (none, (3, 2)), (c(-2.1, -3, -1), (3, 2)), (c(-2.2, -3, -1), (3, 2)))] == [True, False, True, False, False, False, True, False]
    row = lambda n, b, other=many: {f"{n}_L3": b, n: other, f"{n}_both": other}
    C = {s: row("net", x) | row("seq", few) | row("vote", few) | {"wrong": dict.fromkeys(("net", "seq", "vote"), (3, 2))} for s, x in (("score", none), ("loss", slight))}
    st = statements(C)
    r["two saves with other words stand in one sentence"] = " | at the lowest-loss save: " in st["net"] and st["net"].count(NOTE) == 1 and " | at the lowest-loss save: " not in st["seq"]
    r["the word is the share's where L3 is wrong, not the others'"] = st["seq"].startswith(sequence("fewer")) and not st["seq"].startswith(sequence("more"))
    r["every statement carries its three sizes at both saves"] = all(x.count("seed gap 1.0") == 6 for x in st.values())
    far = int(np.flatnonzero(R.P1 == 2)[0])                                   # five pixels: right, wrong in both, wrong in one, unlabelled
    t5 = np.array([1, 1, 1, 1, 0], np.uint8)
    u = masks((R.P1[t5], R.P2[t5], np.array([1, far, far, 1, far])), t5)      # its L3 leaves the tree on pixels 2 and 3
    w = masks((np.array([1, 2, 1, 2, 1]), np.array([1, R.P2[far], 1, 1, 1]), np.array([1, far, 1, 1, 1])), t5)           # wrong on a valid path on 2, its L1 alone on 4
    r["planted maps"] = [int(x) for x in shared(u, w)] == [1, 1, 0] and [[int(q.sum()) for q in m] for m in (u, w)] == [[2, 2, 2], [2, 1, 1]]
    r["control: the two maps exchanged"] = [int(x) for x in shared(w, u)] == [1, 0, 1]
    # a planted count: six scenes, two seeds; the own share and the shared pixels' share come out by hand
    n = len(R.scene_index(R.test_views(), np.arange(len(R.test_views())))[1])
    col = lambda *x: np.tile(np.array(x, float), (n, 1))
    z = {f"O|{sv}|{s}": col(100, 20, 50, 5) for sv in SAVES for s in SEEDS} | {f"N|{sv}|{s}": col(50, 20, 40, 10) for sv in SAVES for s in SEEDS}
    z |= {f"{k}|-|{s}": col(100, 10, 80, 4) for k in ("apart", "vote", *(f"sample{j}" for j in range(8))) for s in SEEDS}
    z |= {f"O&N|{sv}|{s}": col(30, 3, 9) for sv in SAVES for s in SEEDS} | {f"{k}&O|{sv}|{s}": col(40, 2, 8) for k in ("vote", *(f"sample{j}" for j in range(8))) for sv in SAVES for s in SEEDS}
    full = compared(z, "score", R.boot_weights(n))
    got = {k: (round(v["terramind"], 6), round(v["ours"], 6)) for k, v in full.items() if k != "wrong"}
    r["planted wrong pixels"] = full["wrong"] == {"net": (100.0 * n, 50.0 * n), "seq": (100.0 * n, 100.0 * n), "vote": (100.0 * n, 100.0 * n)}
    r["planted counts"] = got == {"net": (20.0, 40.0), "seq": (10.0, 20.0), "vote": (10.0, 20.0), "net_L3": (10.0, 25.0), "seq_L3": (5.0, 10.0), "vote_L3": (5.0, 10.0), "net_both": (10.0, 30.0), "seq_both": (5.0, 20.0), "vote_both": (5.0, 20.0)}
    z["O|score|42"] = col(100, 40, 50, 5)
    r["control: another count changes the share"] = compared(z, "score", R.boot_weights(n))["net"]["terramind"] == 30.0
    print(json.dumps(r, indent=1), "\ntest", "PASS" if all(r.values()) else "FAIL")
    return 0 if all(r.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("count", "read", "test"))
    ap.add_argument("--o", nargs="+", default=[])
    ap.add_argument("--stand-in", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.folder = BASE if a.stand_in else BASE / "same"
    a.out = a.out or BASE / "same" / ("rehearsal" if a.stand_in else ".")
    if a.cmd != "test" and {seed_of(r) for r in a.o} < set(SEEDS):
        raise SystemExit("O needs both seeds")
    return {"count": cmd_count, "read": cmd_read, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
