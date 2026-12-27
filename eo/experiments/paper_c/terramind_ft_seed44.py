#!/usr/bin/env python
"""Paper C: a third seed (44) for five arms on MM-5B, all on A100s. It was added after the two-seed reads and is reported so: their statements
stay, and a clause is added where the third seed changes the verdict. All five runs finish, or none is read. `mor` env.

    O   our pretrained decoder, the normal tokens       OF  the same with four blocks of finer tokens before the normal block
    N   TerraMind-B, the normal tokens                  OR  the same with the normal block five times
    NF  TerraMind-B, the image rebuilt from the finer tokens

Loop, networks, rates, maps, counts and bars are the frozen scripts' own, imported. Those scripts run seed 44 only where their own rule asks for
it, and that stays; so this file calls what they call, and has its own checks.

    next                                              what comes next: TRAIN arm | MAPS arm save | DONE | STOP why
    train   --arm A --expect-gpu CARD                 (--smoke cpu|gpu: 2 x 2 steps; --die-after 1: stopped after that epoch)
    predict --arm A --save score|loss --expect-gpu CARD       test maps, once all five runs are finished; --try: the short run, selection crops
    count   [--arm A]                                 CPU
    read                                              CPU, once
    start   --arm A                                   CPU: the arm's settings and the hash of its first weights
    gate                                              CPU, on the workstation; writes gate.json
THE CLAUSES
  L3, a finding with two seeds: over three seeds it is none (3 points, interval off 0, beyond both seed gaps) or the other way round; or seed 44's
      own difference is under 3 points that way, or its interval reaches 0
  L3, "within 3 points": over three seeds the interval or a seed gap reaches 3; or seed 44's own difference does, whatever its interval
  L3, no finding: it becomes one only if three seeds clear the bar and seed 44 alone reads 3 points or more on that side, its interval off 0
  contradictions, a finding: over three seeds it is none, the other way round, or no larger than accuracy alone can make (2.1 points if the
      network with fewer contradictions is the less accurate one, else 1.0); or seed 44's own interval reaches 0 or lies on the other side
  contradictions, no difference found: over three seeds there is one; or seed 44's own interval lies off 0
J1  seed 44's crops are the stored seed-44 run's (control: seed 43's)
J2  O, OF and OR start from the same weights, N and NF from those of their stored seed-44 runs on another card (control: seed 43's)
J3  every arm's settings are its stored run's in everything but the seed (control: another arm's)
J4  the two-seed differences, intervals, gaps and verdicts come out again from the stored counts (control: the arms exchanged)
J5  every clause from planted numbers, on both sides of every limit, and against a second writing of the rule on random numbers
    (control: a third seed like the other two gets none)
J6  maps and read only when all five runs are finished and checked (control: one short, one that came apart, one from another start)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "seed44"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft_ours_finer as F                                                   # noqa: E402

L, S = F.L, F.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + F.CODE.encode()).hexdigest()
NEW, SEEDS, SAVES, BAR = 44, (42, 43), ("score", "loss"), S.BAR
SAVE = {"score": "best-scoring", "loss": "lowest-loss"}
ORDER = ("NF", "N", "O", "OF", "OR")                                                  # the short arms first
RUN = {"O": "ours_pretrained_lr0.0001_s{}", "N": "terramind_pretrained_lr2e-05_s{}", **F.NAMES}
STORED = {"O": S.BASE / "same" / "a100", "N": S.BASE / "same" / "a100", **dict.fromkeys(("OF", "OR", "NF"), S.BASE / "ours_finer")}
OTHER_CARD = {k: S.BASE / "runs" / f"mm5b_{v}_fixed_s44" for k, v in (("pixels", "pixels_all_upernet_lr0.0001"), ("N", "tokens_all_upernet_lr2e-05"), ("NF", "finer_all_upernet_lr0.0001"))}
FAIL = "the read is invalid: "
record = lambda folder: json.loads((Path(folder) / "done.json").read_text())


# -------------------------------------------------------------------------------------------------------- the runs
def into(arm: str):
    """The arm's network and data in the loop, by the frozen scripts' own calls. Returns (the loop's module, a call that starts it)."""
    L.here()
    import terramind_ft as TF
    TF.RECORDED = {**TF.RECORDED, NEW: Path(L.SITE) / "recorded" / f"{NEW}.json" if L.SITE else OTHER_CARD["pixels"] / "done.json"}       # the loop holds its crops against this
    TF.SAVE_EVERY = 1                                                                 # the loop's own is 3: a stopped run goes on from its last epoch
    if arm == "NF":
        FN = F.nf()
        return TF, lambda a: FN.cmd_train(argparse.Namespace(family="finer", image=None, seed=NEW, smoke=a.smoke, expect_gpu=a.expect_gpu))
    more = {"blocks": arm} if arm in ("OF", "OR") else {}
    net = "terramind" if arm == "N" else "ours"
    TF = F.swap(arm) if more else S.swap(net, "pretrained")
    return TF, lambda a: TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=2e-5 if arm == "N" else 1e-4, schedule="fixed", seed=NEW, input="tokens", levels=[1, 2, 3], smoke=a.smoke,
                                                         repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net=net, start="pretrained", **more, added_by=CODE))


def gate() -> dict:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")
    return g


def cmd_train(a) -> int:
    g = gate()
    TF, go = into(a.arm)
    inner = TF.cmd_train

    def loop(n):
        n.die_after = a.die_after                                                     # terramind_ft_finer sets none
        return inner(n)
    TF.cmd_train = loop
    rc = go(a)
    if not rc and a.smoke and record(TF.RUNS / (RUN[a.arm].format(NEW) + "_smoke"))["init_sha256"] != g["J2"]["first_weights"][a.arm]:
        raise SystemExit(f"{a.arm} starts from other weights here than on the workstation")
    return rc


def cmd_start(a) -> int:
    """What the loop would be started with, and the weights that it would build."""
    import torch
    TF, go = into(a.arm)

    def spy(n):
        h = TF.PX.net_hash(TF.build(n.input, n.decoder, n.levels, n.seed))
        print(json.dumps({"settings": {k: v for k, v in vars(n).items() if k not in ("cmd", "expect_gpu", "die_after")}, "run": TF.run_name(n), "first_weights": h, "saved_every": TF.SAVE_EVERY,
                          "crops": str(TF.RECORDED[NEW]), "products": torch.get_float32_matmul_precision(), "layers_twice": F.RECOMPUTE["on"], "loop": TF.CODE}))
        raise SystemExit(0)
    TF.cmd_train = spy
    return go(argparse.Namespace(smoke=None, die_after=0, expect_gpu="none"))


def problem(d: dict, g: dict, arm: str) -> str | None:
    """Why this run ends the third seed: the loop recorded that it came apart, one of the loop's own checks failed, or it is not the arm's run."""
    if d["diverged"]:
        return f"came apart in epoch {d['diverged']['epoch'] + 1}"
    want = g["J3"]["settings"][arm]
    bad = {"not 25 epochs": d["epoch"] != 25, "its saved weights do not read as they did": not (d["reread_ok"] and d["top_ok"]), "it reads as well from another crop's input": not d["wrong_image_ok"],
           "not an A100 run": "A100" not in d["gpu"], "another version of the loop": d["code_sha256"] != g["J3"]["loop"], "other first weights": d["init_sha256"] != g["J2"]["first_weights"][arm],
           "other settings": {k: v for k, v in d["cfg"].items() if k != "added_by"} != want, "its layers were computed twice": bool(d.get("layers_twice"))}
    return ", ".join(k for k, v in bad.items() if v) or None


def state(root: Path, g: dict) -> dict:
    """{arm: None (finished), "missing", or why it ends the third seed}."""
    out = {}
    for arm in ORDER:
        f = root / "runs" / RUN[arm].format(NEW) / "done.json"
        out[arm] = problem(json.loads(f.read_text()), g, arm) if f.exists() else "missing"
    return out


def ready(root: Path, g: dict) -> None:
    left = {k: v for k, v in state(root, g).items() if v}
    if left:
        raise SystemExit("all five runs, or none is read: " + "; ".join(f"{k} {v}" for k, v in left.items()))


def step(root: Path, g: dict) -> str:
    st = state(root, g)
    ended = [f"{k} {v}" for k, v in st.items() if v not in (None, "missing")]
    if ended:
        return "STOP " + "; ".join(ended)
    todo = [k for k, v in st.items() if v]
    if todo:
        return f"TRAIN {todo[0]}"
    maps = [(k, sv) for sv in SAVES for k in ORDER if not (root / "runs" / RUN[k].format(NEW) / f"maps_test_{sv}" / "metadata.json").exists()]
    return "MAPS {} {}".format(*maps[0]) if maps else "DONE"


def cmd_next(a) -> int:
    s = step(S.OUT, gate())
    print(s)
    return 3 if s.startswith("STOP") else 0


def cmd_predict(a) -> int:
    g = gate()
    if not a.try_:
        ready(S.OUT, g)
    TF, _ = into(a.arm)
    import terramind_ft_read as RD
    F.exact(TF)
    if RD.TF is not TF or RD.OUT != S.OUT:
        raise SystemExit("the maps would go to another folder")
    return RD.cmd_predict(argparse.Namespace(run=RUN[a.arm].format(NEW) + ("_smoke" if a.try_ else ""), split="val" if a.try_ else "test", save=a.save, draws=False, limit=64 if a.try_ else 0, expect_gpu=a.expect_gpu))


# ------------------------------------------------------------------------------------------------------- the counts
def cmd_count(a) -> int:
    """The reader's counts, and per scene (a level wrong, contradicting among them, L3 wrong, contradicting among those)."""
    import terramind_ft_among_wrong as AW
    ready(S.OUT, gate())
    R, v = AW.R, AW.R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, out = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), S.OUT / "among_wrong"
    out.mkdir(parents=True, exist_ok=True)
    for arm in ([a.arm] if a.arm else ORDER):
        for sv in SAVES:
            who, f = f"{RUN[arm].format(NEW)}@{sv}", out / f"{arm}__{RUN[arm].format(NEW)}@{sv}.npz"
            S.cmd_count(argparse.Namespace(who=who))
            if f.exists() and str(np.load(f)["code"]) == AW.CODE:
                continue
            m, z = AW.at(S.OUT, AW.RD.ways, who)["alone"], np.zeros((len(names), 4))
            for i in range(len(v)):
                x = AW.masks(m(i), np.asarray(truth[i]))
                z[scene[i]] += (x[0].sum(), (x[0] & x[1]).sum(), x[2].sum(), (x[2] & x[1]).sum())
            np.savez(f, code=AW.CODE, z=z)
            print(f"{arm} seed {NEW}, {SAVE[sv]} save: {100 * z[:, 3].sum() / z[:, 2].sum():.1f}% contradict the tree where L3 is wrong", flush=True)
    return 0


def wrong_pixels(arm: str, seed: int, sv: str) -> np.ndarray:
    import terramind_ft_among_wrong as AW
    if arm == "N" and seed != NEW:
        z = np.load(STORED["N"] / "among_wrong" / "among_wrong.npz")
        x = z[f"N|{sv}|{seed}"]
    else:
        z = np.load((S.OUT if seed == NEW else S.BASE / "ours_finer") / "among_wrong" / f"{arm}__{RUN[arm].format(seed)}@{sv}.npz")
        x = z["z"]
    if str(z["code"]) != AW.CODE:
        raise SystemExit(FAIL + f"{arm}, seed {seed}: contradictions counted by another version")
    return x


def measures(arm: str, seed: int, sv: str, W, way: str = "alone") -> dict:
    """One run's measures over the test scenes with their replicates; where each level is written alone also the contradictions, and the pixels with a level wrong."""
    import terramind_ft_read as RD
    RD.COUNTS = (S.OUT if seed == NEW else STORED[arm]) / "counts"
    out = {k: v for k, v in RD.stats(RD.load(f"{RUN[arm].format(seed)}@{sv}", way), W).items() if k in S.KEYS}
    if way == "alone":
        z = wrong_pixels(arm, seed, sv)
        out |= {"contradicting": (100 * z[:, 3].sum() / z[:, 2].sum(), 100 * (W @ z[:, 3]) / (W @ z[:, 2])), "wrong": (z[:, 0].sum(), W @ z[:, 0])}
    return out


# ----------------------------------------------------------------------------------------------------- the verdicts
L3 = {"OF - O": ("OF", "O", "our network with finer tokens", "our network with normal tokens"),
      "OR - O": ("OR", "O", "our network with the longer input alone", "our network with its normal input"),
      "OF - OR": ("OF", "OR", "our network with finer tokens", "our network with an input as long but no finer tokens"),
      "N - O": ("N", "O", "TerraMind-B", "our network on the same normal tokens"),
      "NF - OF": ("NF", "OF", "TerraMind-B on the finer tokens' image", "our network on the finer tokens")}
CON = {k: L3[k] for k in ("N - O", "NF - OF", "OF - O")}
MORE_ACCURATE, LESS_ACCURATE = 1.0, 2.1                                                # how far accuracy alone moved the contradictions, by which network has fewer
side = lambda c: 1 if c["ci"][0] > 0 else -1 if c["ci"][1] < 0 else 0


def num(x: float) -> str:
    """One decimal, or as many as it needs to stay on its side of 0 and of 3."""
    for d in (1, 2, 3, 4):
        r = round(x, d)
        if all(np.sign(r - m) == np.sign(x - m) for m in (-BAR, 0, BAR)):
            break
    return f"{r + 0.0:.{d}f}".replace("-", "−")


def size(c: dict, gap: bool = False) -> str:
    return f"{'+' if c['difference'] > 0 else ''}{num(c['difference'])} [{num(c['ci'][0])}, {num(c['ci'][1])}]" + (f", seed gap {num(c['largest_seed_gap'])}" if gap else "")


def why_not(c: dict) -> str:
    """Why a difference in points at L3 is no finding."""
    w = [t for t, bad in (("its interval reaches 0", side(c) == 0), ("under 3 points", abs(c["difference"]) < BAR), ("within a seed gap", not c["over_gaps"])) if bad]
    return " and ".join(w)


def alone(own: dict, s: int, bar: float = 0.0) -> str:
    """Seed 44's own difference, and why it does not show what lies on side s."""
    d = own["difference"] * s
    return f"seed 44 alone reads {size(own)}" + (", the other way round" if d < 0 else f", under {bar:.0f} points" if d < bar else ", which reaches 0" if side(own) != s else "")


def by_accuracy(c: dict, wrong: tuple) -> bool:
    """No larger than accuracy alone can make. wrong: pixels with a level wrong, of the first and of the second network."""
    fewer, other = wrong if c["difference"] < 0 else wrong[::-1]
    return abs(c["difference"]) <= (LESS_ACCURATE if fewer > other else MORE_ACCURATE)


def l3_clauses(two: dict, three: dict, own: dict) -> list:
    """One difference at L3 at one save: with two seeds, with three, and seed 44's own. The parts of its clause, each (name, words)."""
    a, b, d, out = S.size(two), S.size(three), own["difference"], []
    strong = side(own) if abs(d) >= BAR else 0                                        # 3 points or more with its interval off 0
    if a in ("higher", "lower"):
        s = 1 if a == "higher" else -1
        if b != a:
            out.append(("three", f"over three seeds it is the other way round ({size(three, True)})" if b in ("higher", "lower") else f"over three seeds it is no finding ({size(three, True)}: {why_not(three)})"))
        if strong != s:
            out.append(("alone", alone(own, s, BAR)))
    elif a == "within the bar":
        if max(-three["ci"][0], three["ci"][1]) >= BAR or three["largest_seed_gap"] >= BAR:
            out.append(("three", f"over three seeds a difference of 3 points or more is not ruled out ({size(three, True)})"))
        if abs(d) >= BAR:
            out.append(("alone", f"seed 44 alone reads {size(own)}"))
    elif b in ("higher", "lower"):
        if strong == (1 if b == "higher" else -1):
            out.append(("becomes", f"with it the difference becomes a finding: the mean difference goes from {num(two['difference'])} to {num(three['difference'])} points [{num(three['ci'][0])}, {num(three['ci'][1])}] "
                                   f"and the larger seed gap from {num(two['largest_seed_gap'])} to {num(three['largest_seed_gap'])}, and seed 44 alone reads {size(own)}"))
        else:
            out.append(("clears", f"over three seeds it clears the bar ({size(three, True)}), but {alone(own, 1 if b == 'higher' else -1, BAR)}, so it stays no finding"))
    elif strong:
        out.append(("alone", f"seed 44 alone reads {size(own)}; one seed has no gap to hold it against"))
    return out


def con_clauses(two: dict, three: dict, own: dict, wrong2: tuple, wrong3: tuple) -> list:
    """The same for contradictions where L3 is wrong. wrong2, wrong3: the pixels with a level wrong, of both networks, with two and with three seeds."""
    s2, s3, s = (side(c) if c["over_gaps"] else 0 for c in (two, three, {**own, "over_gaps": True}))
    out = []
    if s2:
        if s3 != s2:
            out.append(("three", f"over three seeds it is the other way round ({size(three, True)})" if s3 else f"over three seeds it is no finding ({size(three, True)}: {'its interval reaches 0' if not side(three) else 'within a seed gap'})"))
        elif by_accuracy(three, wrong3) and not by_accuracy(two, wrong2):
            out.append(("three", f"over three seeds it is no larger than accuracy alone can make ({size(three, True)})"))
        if s != s2:
            out.append(("alone", alone(own, s2)))
    elif s3:
        if s == s3:
            out.append(("becomes", f"with it there is a difference: the mean difference goes from {num(two['difference'])} to {num(three['difference'])} points [{num(three['ci'][0])}, {num(three['ci'][1])}] and the larger seed gap "
                                   f"from {num(two['largest_seed_gap'])} to {num(three['largest_seed_gap'])}, and seed 44 alone reads {size(own)}" + ("; it is no larger than accuracy alone can make" if by_accuracy(three, wrong3) else "")))
        else:
            out.append(("clears", f"over three seeds there is a difference ({size(three, True)}), but {alone(own, s3)}, so none is reported"))
    elif s:
        out.append(("alone", f"seed 44 alone reads {size(own)}; one seed has no gap to hold it against"))
    return out


def l3_words(c: dict, first: str, second: str) -> str:
    w = S.size(c)
    if w == "within the bar":
        return f"{first} and {second} score within 3 points of each other at L3 ({size(c, True)})"
    if w == "not found":
        return f"at L3 we found no difference between {first} and {second}, and one of 3 points or more is not ruled out ({size(c, True)})"
    return f"{first} scores {w.split(',')[0]} at L3 than {second}" + (f", but {why_not(c)}: not a finding" if "," in w else "") + f" ({size(c, True)})"


def con_words(c: dict, wrong: tuple, first: str, second: str) -> str:
    n = f" ({c['terramind']:.1f} against {c['ours']:.1f}%, {size(c, True)})"
    if not side(c):
        return f"where L3 is wrong we found no difference between {first} and {second} in how often the three levels contradict each other" + n
    t = f"where L3 is wrong the three levels of {first} contradict each other {'more' if side(c) > 0 else 'less'} than those of {second}"
    return t + ("" if c["over_gaps"] else ", but within a seed gap: not a finding") + (", but by no more than accuracy alone can make" if c["over_gaps"] and by_accuracy(c, wrong) else "") + n


# --------------------------------------------------------------------------------------------------------- the read
def readings(D: dict, places: tuple) -> dict:
    """D: {arm: [one run's measures per seed]}. Every difference over these seeds: {"L3": {pair: {measure: comparison}}, "contradictions": {pair: comparison}, "wrong": {pair: both networks' wrong pixels}}."""
    import terramind_ft_read as RD
    m = {k: RD.mean([v[j] for j in places]) for k, v in D.items()}
    return {"L3": {p: {q: RD.compare(m[x], m[y], q) for q in S.KEYS} for p, (x, y, *_) in L3.items()}, "contradictions": {p: RD.compare(m[x], m[y], "contradicting") for p, (x, y, *_) in CON.items()},
            "wrong": {p: (m[x]["wrong"]["point"], m[y]["wrong"]["point"]) for p, (x, y, *_) in CON.items()}}


def report(data: dict) -> dict:
    """data: {save: {arm: [seed 42's measures, 43's, 44's]}} -> the statements with their clauses."""
    N = {sv: {"two": readings(D, (0, 1)), "three": readings(D, (0, 1, 2)), "own": readings(D, (2,))} for sv, D in data.items()}
    parts, words = {}, {}
    for kind, pairs in (("L3", L3), ("contradictions", CON)):
        for p, (_, _, first, second) in pairs.items():
            say, hit = [], {}
            for sv in SAVES:
                two, three, own = (N[sv][k] for k in ("two", "three", "own"))
                if kind == "L3":
                    hit[sv] = l3_clauses(*(q["L3"][p]["miou3"] for q in (two, three, own)))
                    t = l3_words(two["L3"][p]["miou3"], first, second)
                else:
                    hit[sv] = con_clauses(*(q[kind][p] for q in (two, three, own)), two["wrong"][p], three["wrong"][p])
                    t = con_words(two[kind][p], two["wrong"][p], first, second)
                say.append(f"at the {SAVE[sv]} save, {t}. " + ("A third seed, added after the read: " + "; ".join(w for _, w in hit[sv]) if hit[sv] else "The verdict is the same with a third seed, added after the read"))
            words[f"{kind}, {p}"], parts[f"{kind}, {p}"] = ". ".join(q[0].upper() + q[1:] for q in say), {sv: [n for n, _ in h] for sv, h in hit.items()}
    return {"statements": words, "clauses": parts, "readings": N}


def cmd_read(a) -> int:
    import terramind_ft as TF
    import terramind_ft_read as RD
    g = gate()
    ready(S.OUT, g)
    if (S.OUT / "read.json").exists():
        raise SystemExit("this read has been done: its numbers stand")
    views, done = record(OTHER_CARD["pixels"])["views"], {k: record(S.OUT / "runs" / RUN[k].format(NEW)) for k in ORDER}
    old = {(k, s): record(STORED[k] / "runs" / RUN[k].format(s)) for k in ORDER for s in SEEDS}
    if any(d["views"] != views or len(views) != 25 for d in done.values()) or any(d["code_sha256"] != g["J3"]["loop"] or "A100" not in d["gpu"] for d in old.values()):
        raise SystemExit(FAIL + "other crops, another loop or another kind of card")
    W = RD.R.boot_weights(RD.SCENES)
    data = {sv: {k: [measures(k, s, sv, W) for s in (*SEEDS, NEW)] for k in ORDER} for sv in SAVES}
    other = {f"{k}, {sv}": measures(k, NEW, sv, W, "wrong")["miou3"][0] / data[sv][k][2]["miou3"][0] for k in ORDER for sv in SAVES}
    if max(other.values()) >= 0.5:
        raise SystemExit(FAIL + f"another crop's input reads too well: {other}")
    r = report(data)
    if verdicts(r["readings"]) != g["J4"]["verdicts"]:
        raise SystemExit(FAIL + "the two-seed verdicts are not the stored ones")
    free = {w: {sv: {k: [{q: float(x[q][0]) for q in S.KEYS} for x in (measures(k, s, sv, W, w) for s in (*SEEDS, NEW))] for k in ORDER} for sv in SAVES} for w in ("tree", "path")}
    values = {sv: {k: {q: [float(x[q][0]) for x in v] for q in (*S.KEYS, "contradicting", "wrong")} for k, v in D.items()} for sv, D in data.items()}
    trained = {k: {"gpu": d["gpu"], "best-scoring epoch": d["top"], "lowest-loss epoch": d["best"]["epoch"], "hours": round(d["seconds"] / 3600, 2), "selection L3": d["miou"][str(d["top"])]["L3"]} for k, d in done.items()}
    TF.put(S.OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, **r, "values": values, "free": free, "trained": trained, "another_crop_share": other})
    md = [f"# Five arms on MM-5B with a third seed, added after the two-seed reads ({TF.now()}; 3,389 test crops, A100s, seeds 42 / 43 / 44)", ""] + [f"- **{k}:** {x}." for k, x in r["statements"].items()]
    for kind, pairs in (("L3", L3), ("contradictions", CON)):
        md += ["", f"## {'Differences at L3' if kind == 'L3' else 'Contradictions where L3 is wrong, differences'}, points", "", "| | save | two seeds | three seeds | seed 44 alone |", "|---" * 5 + "|"]
        for p in pairs:
            for sv in SAVES:
                c = [r["readings"][sv][k][kind][p] for k in ("two", "three", "own")]
                c = [x["miou3"] for x in c] if kind == "L3" else c
                md += [f"| {p} | {SAVE[sv]} | {size(c[0], True)} | {size(c[1], True)} | {size(c[2])} |"]
    three = lambda x, q: " / ".join(f"{z:.{3 if q == 'agree' else 1}f}" for z in x)
    for sv in SAVES:
        md += ["", f"## {SAVE[sv].capitalize()} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % | contradicting where L3 is wrong, % |", "|---" * 8 + "|"]
        md += [f"| {k} | " + " | ".join(three(values[sv][k][q], q) for q in (*S.KEYS, "contradicting")) + " |" for k in ORDER]
        md += [f"| {k}, {'parents from the tree' if w == 'tree' else 'best path'} | " + " | ".join(three([x[q] for x in free[w][sv][k]], q) for q in S.KEYS) + " | 0 |" for w in ("tree", "path") for k in ORDER]
    (S.OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def verdicts(N: dict) -> dict:
    """The two-seed verdict of every statement at both saves."""
    con = lambda c, w: {1: "more", -1: "fewer", 0: "none"}[side(c)] + ("" if c["over_gaps"] or not side(c) else ", within a seed gap") + (", no larger than accuracy alone" if side(c) and c["over_gaps"] and by_accuracy(c, w) else "")
    return {sv: {**{f"L3, {p}": S.size(r["two"]["L3"][p]["miou3"]) for p in L3}, **{f"contradictions, {p}": con(r["two"]["contradictions"][p], r["two"]["wrong"][p]) for p in CON}} for sv, r in N.items()}


# --------------------------------------------------------------------------------------------------------- the gate
TWO = {"score": {"L3, OF - O": "higher", "L3, OR - O": "within the bar", "L3, OF - OR": "higher", "L3, N - O": "within the bar", "L3, NF - OF": "higher, but under 3 points: not a finding",
                 "contradictions, N - O": "more", "contradictions, NF - OF": "more", "contradictions, OF - O": "none"},
       "loss": {"L3, OF - O": "higher, but under 3 points and within a seed gap: not a finding", "L3, OR - O": "lower, but within a seed gap: not a finding", "L3, OF - OR": "higher, but within a seed gap: not a finding",
                "L3, N - O": "lower, but under 3 points: not a finding", "L3, NF - OF": "higher",
                "contradictions, N - O": "more", "contradictions, NF - OF": "more, no larger than accuracy alone", "contradictions, OF - O": "none"}}         # the rule's table


def j1() -> dict:
    import consistency_step6_pix as PX
    tr, ref, other = PX.e6_dataset("train", NEW), record(OTHER_CARD["pixels"])["views"], record(STORED["O"] / "runs" / RUN["O"].format(43))["views"]
    import terramind_ft as TF
    crops = {e: hashlib.sha256(np.asarray([tr.view_at(i, int(e)) for i in range(TF.E * TF.BATCH)], np.int64).tobytes()).hexdigest() for e in ("0", "1", "24")}
    return {"ok": all(ref[e] == h for e, h in crops.items()) and len(ref) == 25, "ctrl": all(other[e] != h for e, h in crops.items()), "epochs": list(crops)}


def j23() -> tuple:
    got = {}
    for arm in ORDER:
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, "start", "--arm", arm], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"start of {arm}: {p.stderr[-1500:]}")
        got[arm] = json.loads(p.stdout.strip().splitlines()[-1])
    old = {(k, s): record(STORED[k] / "runs" / RUN[k].format(s)) for k in ORDER for s in SEEDS}
    h = {k: v["first_weights"] for k, v in got.items()}
    j2 = {"ok": len({h["O"], h["OF"], h["OR"]}) == 1 and all(h[k] == record(OTHER_CARD[k])["init_sha256"] for k in ("N", "NF")) and all(len({old[k, s]["init_sha256"] for k in ("O", "OF", "OR")}) == 1 for s in SEEDS),
          "ctrl": all(h[k] != old[k, s]["init_sha256"] for k in ORDER for s in SEEDS), "first_weights": h}
    bare = lambda c: {k: v for k, v in c.items() if k != "added_by"}
    want = {k: bare({**old[k, 42]["cfg"], "seed": NEW}) for k in ORDER}
    loops = {d["code_sha256"] for d in old.values()}
    j3 = {"ok": all(bare(got[k]["settings"]) == want[k] and got[k]["run"] == RUN[k].format(NEW) and got[k]["products"] == "highest" and not got[k]["layers_twice"] and got[k]["saved_every"] == 1 and {got[k]["loop"]} == loops
                    for k in ORDER) and all(bare({**old[k, 43]["cfg"], "seed": NEW}) == want[k] for k in ORDER) and not any(d.get("layers_twice") for d in old.values()),
          "ctrl": all(bare(got[k]["settings"]) != want[q] for k in ORDER for q in ORDER if k != q), "settings": want, "loop": next(iter(loops)), "started": got}
    return j2, j3


def j4() -> dict:
    import terramind_ft_read as RD
    W = RD.R.boot_weights(RD.SCENES)
    data = {sv: {k: [measures(k, s, sv, W) for s in SEEDS] for k in ORDER} for sv in SAVES}
    finer, plain = (json.loads((f).read_text())["saves"] for f in (S.BASE / "ours_finer" / "read.json", S.BASE / "same" / "a100" / "read_second.json"))
    net = json.loads((S.BASE / "same" / "a100" / "among_wrong" / "among_wrong.json").read_text())["differences"]
    flat = lambda c, sign=1: np.array([sign * c["difference"], *(c["ci"] if sign > 0 else [-c["ci"][1], -c["ci"][0]]), c["largest_seed_gap"]])

    def off(swapped: bool) -> tuple:
        """The largest and the smallest distance between a stored number set and the one here, over every difference."""
        far, seen = [], {}
        for sv in SAVES:
            D = {**data[sv], **({"O": data[sv]["OF"], "OF": data[sv]["O"], "N": data[sv]["OR"], "OR": data[sv]["N"]} if swapped else {})}
            r = readings(D, (0, 1))
            old = {p: finer[sv]["differences"][p] for p in L3 if p != "N - O"} | {"N - O": plain[sv]["differences"]["TerraMind-B minus ours, one recipe"]}
            far += [np.abs(flat(r["L3"][p][q]) - flat(old[p][q])).max() for p in L3 for q in S.KEYS]
            far += [np.abs(flat(r["contradictions"][p]) - flat(finer[sv]["contradictions"][p])).max() for p in ("OF - O", "NF - OF")]
            far += [np.abs(flat(r["contradictions"]["N - O"]) - flat(net[sv]["net_L3"], -1)).max()]
            seen[sv] = {"two": r}
        return max(far), min(far), seen
    most, _, seen = off(False)
    v = verdicts(seen)
    return {"ok": bool(most < 1e-9 and v == TWO), "ctrl": bool(off(True)[1] > 1e-3), "largest_distance": float(most), "numbers_compared": 2 * (5 * len(S.KEYS) + 3) * 4, "verdicts": v}


def j5() -> dict:
    c = lambda d, lo, hi, gap=0.0: {"terramind": 10.0 + d, "ours": 10.0, "difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap, "seeds": []}
    up, none, within = c(5.6, 4.5, 7.0, .9), c(4.6, 2.6, 6.7, 5.4), c(-0.8, -2.0, .5, 1.1)
    A = [("a finding, a like third seed", up, c(5.5, 4.4, 6.8, .8), c(5.3, 3.6, 7.0), []), ("own at 3", up, up, c(3.0, 1.2, 4.8), []), ("own just under 3", up, up, c(2.99, 1.2, 4.8), ["alone"]),
         ("own reaches 0", up, up, c(3.4, 0.0, 6.8), ["alone"]), ("own just off 0", up, up, c(3.4, 0.01, 6.8), []), ("own the other way", up, up, c(-4.0, -5.5, -2.5), ["alone"]),
         ("three under 3", up, c(2.99, 1.9, 4.1, .8), c(-2.3, -4.0, -.6), ["three", "alone"]), ("three within a gap", up, c(3.8, 2.7, 4.9, 3.8), c(0.2, -1.5, 1.9), ["three", "alone"]),
         ("three just beyond the gap", up, c(3.81, 2.7, 4.9, 3.8), c(3.1, 1.5, 4.9), []), ("three the other way", up, c(-3.4, -4.4, -2.4, 1.0), c(-21.0, -23.0, -19.0), ["three", "alone"]),
         ("within 3, a like third seed", within, c(-0.9, -2.0, .2, 1.0), c(-1.0, -2.6, .7), []), ("within 3, off 0 and inside", within, c(-1.2, -2.3, -.1, 1.0), c(-2.0, -3.6, -.3), []),
         ("within 3 lost by the interval", within, c(-1.9, -3.0, -.8, 1.2), c(-2.9, -4.4, -1.3), ["three"]), ("within 3 lost by a gap", within, c(-1.0, -2.1, .1, 3.0), c(-1.4, -2.9, .2), ["three"]),
         ("within 3, own at 3 whatever its interval", within, c(-1.5, -2.6, -.4, 1.5), c(-3.0, -6.2, .2), ["alone"]), ("within 3, own at 3 above", within, c(0.5, -.6, 1.6, 1.5), c(3.0, 1.4, 4.6), ["alone"]),
         ("no finding, a like third seed", none, c(3.5, 1.6, 5.4, 3.6), c(1.5, -.4, 3.3), []), ("clears, own under 3", none, c(4.4, 2.6, 6.2, 3.6), c(2.9, 1.0, 4.8), ["clears"]),
         ("clears, own at 3", none, c(4.4, 2.6, 6.2, 3.6), c(3.0, 1.0, 4.8), ["becomes"]), ("clears, own reaches 0", none, c(4.4, 2.6, 6.2, 3.6), c(4.0, 0.0, 8.0), ["clears"]),
         ("clears, own the other way", none, c(4.4, 2.6, 6.2, 3.6), c(-3.5, -5.0, -2.0), ["clears"]), ("does not clear, own strong", none, c(4.9, 3.0, 6.8, 5.0), c(5.5, 3.6, 7.4), ["alone"]),
         ("does not clear, own strong below", c(-2.0, -3.3, -.8, 1.6), c(-2.4, -3.5, -1.3, 1.5), c(-3.2, -4.8, -1.6), ["alone"]), ("not found, own strong", c(1.0, -2.0, 4.0, 1.0), c(2.0, -.2, 4.1, 1.6), c(4.0, 1.0, 7.0), ["alone"])]
    more, note, no = c(3.7, 2.6, 4.8, .5), c(1.8, .6, 3.0, .6), c(-.2, -.7, .5, .4)
    less, over = (120.0, 100.0), (100.0, 120.0)                                       # the first network has more contradictions: the second, which has fewer, is the more accurate one, or the less accurate one
    B = [("more, a like third seed", more, c(3.6, 2.5, 4.7, .5), c(3.4, 1.8, 5.0), less, less, []), ("own reaches 0", more, more, c(1.5, 0.0, 3.0), less, less, ["alone"]), ("own the other way", more, more, c(-1.5, -2.9, -.1), less, less, ["alone"]),
         ("three within a gap", more, c(2.4, 1.2, 3.6, 2.4), c(.1, -1.4, 1.6), less, less, ["three", "alone"]), ("three reaches 0", more, c(1.2, -.1, 2.5, .9), c(-3.0, -4.6, -1.4), less, less, ["three", "alone"]),
         ("the note at 2.1 where the one with fewer is less accurate", more, c(2.1, 1.2, 3.0, .9), c(.9, .1, 1.7), less, over, ["three"]), ("no note at 2.11", more, c(2.11, 1.2, 3.0, .9), c(.9, .1, 1.7), less, over, []),
         ("no note at 2.1 where the one with fewer is more accurate", more, c(2.1, 1.2, 3.0, .9), c(.9, .1, 1.7), less, less, []), ("the note at 1.0 there", more, c(1.0, .2, 1.8, .9), c(.4, .1, .9), less, less, ["three"]),
         ("the note was there", note, c(1.7, .7, 2.8, .6), c(1.5, .1, 2.9), over, over, []), ("the note stays when three seeds read more", note, c(2.6, 1.6, 3.6, .9), c(4.2, 2.4, 6.0), over, over, []),
         ("none, a like third seed", no, c(-.1, -.6, .5, .4), c(.1, -.8, 1.0), less, less, []), ("none, own off 0", no, c(.2, -.4, .8, .7), c(1.0, .1, 1.9), less, less, ["alone"]),
         ("none, three and own", no, c(.9, .3, 1.5, .7), c(2.5, 1.4, 3.6), less, less, ["becomes"]), ("none, three but own reaches 0", no, c(.9, .3, 1.5, .7), c(.8, 0.0, 1.6), less, less, ["clears"]),
         ("none, three but own the other way", no, c(.9, .3, 1.5, .7), c(-.8, -1.5, -.1), less, less, ["clears"]), ("none, three within a gap", no, c(.7, .1, 1.3, .7), c(.8, -.1, 1.6), less, less, [])]
    names = lambda x: [n for n, _ in x]
    wrong = [k for k, a, b, o, want in A if names(l3_clauses(a, b, o)) != want] + [k for k, a, b, o, w2, w3, want in B if names(con_clauses(a, b, o, w2, w3)) != want]

    # the rule written a second time, in other terms, on random numbers near its limits
    def again(a, b, o) -> set:
        off0, clears = (lambda q: q["ci"][0] * q["ci"][1] > 0), None
        clears = lambda q: int(np.sign(q["difference"])) if off0(q) and not abs(q["difference"]) < 3 and abs(q["difference"]) > q["largest_seed_gap"] else 0
        alone = int(np.sign(o["difference"])) if off0(o) and abs(o["difference"]) >= 3 else 0
        if clears(a):
            return {n for n, bad in (("three", clears(b) != clears(a)), ("alone", alone != clears(a))) if bad}
        if a["ci"][0] <= 0 <= a["ci"][1] and a["ci"][0] > -3 and a["ci"][1] < 3 and a["largest_seed_gap"] < 3:
            return {n for n, bad in (("three", b["ci"][0] <= -3 or b["ci"][1] >= 3 or b["largest_seed_gap"] >= 3), ("alone", abs(o["difference"]) >= 3)) if bad}
        return {"becomes" if alone == clears(b) else "clears"} if clears(b) else {"alone"} if alone else set()

    def again_con(a, b, o, w2, w3) -> set:
        word = lambda q, g: 0 if q["ci"][0] <= 0 <= q["ci"][1] or (g and abs(q["difference"]) <= q["largest_seed_gap"]) else int(np.sign(q["difference"]))
        small = lambda q, w: abs(q["difference"]) <= (2.1 if (w[1] > w[0]) == (q["difference"] > 0) else 1.0)
        x, y, z = word(a, 1), word(b, 1), word(o, 0)
        if x:
            return {n for n, bad in (("three", y != x or (small(b, w3) and not small(a, w2))), ("alone", z != x)) if bad}
        return {"becomes" if z == y else "clears"} if y else {"alone"} if z else set()
    r, n, bad = np.random.default_rng(0), 20000, 0
    for _ in range(n):
        q = []
        for w in (1.2, 1.1, 1.8):
            d = float(r.choice([r.normal(0, 4), r.choice([-3.0, 3.0, -2.1, 2.1, 1.0, -1.0]), r.normal(0, 1)]))
            lo, hi = (float(r.choice([w * r.uniform(.3, 2), abs(d)])) for _ in "ab")
            q.append(c(d, d - lo, d + hi, float(abs(r.choice([r.normal(0, 2), d, 3.0])))))
        q[2] = c(q[2]["difference"], *q[2]["ci"])
        w2, w3 = (tuple(r.permutation([100.0, 120.0])) for _ in "ab")
        bad += set(names(l3_clauses(*q))) != again(*q) or set(names(con_clauses(*q, w2, w3))) != again_con(*q, w2, w3)

    # whole reports: a third seed in the middle of the other two gets no clause, an odd one only where its arm stands
    z = np.random.default_rng(1).normal(0, 1, (5, 1000))
    seed = lambda k, l3, con: {**{q: (l3, l3 + .4 * z[ORDER.index(k)]) for q in S.KEYS}, "contradicting": (con, con + .3 * z[ORDER.index(k)]), "wrong": (100.0 + len(k), np.full(1000, 100.0))}
    base = {"O": (35.0, 9.0), "OF": (40.6, 8.8), "OR": (35.1, 9.1), "N": (34.2, 12.6), "NF": (43.0, 12.0)}
    data = lambda odd=None, l3=0.0, con=0.0, at=SAVES: {sv: {k: [seed(k, v[0] - .4, v[1] - .2), seed(k, v[0] + .4, v[1] + .2), seed(k, v[0] + (l3 if k == odd and sv in at else 0), v[1] + (con if k == odd and sv in at else 0))] for k, v in base.items()} for sv in SAVES}
    said = lambda x: sorted(f"{k}@{sv}" for k, v in x["clauses"].items() for sv in SAVES if v[sv])
    like, odd, half = report(data()), report(data("OF", -9.0, 5.0)), report(data("N", 0.0, -3.6, ("loss",)))
    whole = said(like) == [] and said(half) == ["contradictions, N - O@loss"] and said(odd) == sorted(f"{k}@{sv}" for k in ("L3, OF - O", "L3, OF - OR", "L3, NF - OF", "contradictions, OF - O", "contradictions, NF - OF") for sv in SAVES)
    text = all(t.count("The verdict is the same with a third seed") == 2 and "A third seed, added after the read:" not in t for t in like["statements"].values()) and odd["statements"]["L3, OF - O"].count("A third seed, added after the read:") == 2
    shown = [num(x) for x in (2.96, -2.96, 3.0, 0.04, -0.04, 5.65, -0.0, 2.9999)]
    return {"ok": not wrong and not bad and whole and text and shown == ["2.96", "−2.96", "3.0", "0.04", "−0.04", "5.7" if round(5.65, 1) == 5.7 else "5.6", "0.0", "2.9999"], "ctrl": said(like) != said(odd) and names(l3_clauses(A[0][1], A[0][2], A[0][3])) == [], "planted": len(A) + len(B),
            "wrong": wrong, "random": n, "random_wrong": int(bad), "whole_reports": {"like": said(like), "odd": said(odd), "half": said(half)}, "shown": shown,
            "examples": {**{k: [w for _, w in l3_clauses(a, b, o)] for k, a, b, o, want in A if want}, **{f"contradictions, {k}": [w for _, w in con_clauses(a, b, o, w2, w3)] for k, a, b, o, w2, w3, want in B if want}}, "sentences": like["statements"]}


def j6(g: dict) -> dict:
    """Planted folders: which step comes next, and what may be mapped or read."""
    fine = lambda k: {"diverged": None, "epoch": 25, "reread_ok": True, "top_ok": True, "wrong_image_ok": True, "gpu": "NVIDIA A100-SXM4-80GB", "code_sha256": g["J3"]["loop"], "init_sha256": g["J2"]["first_weights"][k], "cfg": {**g["J3"]["settings"][k], "added_by": "x"}, "layers_twice": False}

    def play(n: int = 5, change: dict | None = None, at: str = "OF", maps: int = 0) -> tuple:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for k in ORDER[:n]:
                d = t / "runs" / RUN[k].format(NEW)
                d.mkdir(parents=True)
                (d / "done.json").write_text(json.dumps({**fine(k), **(change if change and k == at else {})}))
            for sv, k in [(sv, k) for sv in SAVES for k in ORDER][:maps]:
                d = t / "runs" / RUN[k].format(NEW) / f"maps_test_{sv}"
                d.mkdir()
                (d / "metadata.json").write_text("{}")
            try:
                ready(t, g)
                may = True
            except SystemExit:
                may = False
            return step(t, g), may
    settings = {**fine("O")["cfg"]}
    got = {"nothing yet": play(0), "two runs": play(2), "one short": play(4), "all five": play(), "seven maps": play(maps=7), "every map": play(maps=10),
           "came apart": play(change={"diverged": {"epoch": 3, "step": 7}}), "came apart while others are missing": play(4, {"diverged": {"epoch": 3, "step": 7}}), "another start": play(change={"init_sha256": g["J2"]["first_weights"]["N"]}),
           "another arm's settings": play(change={"cfg": settings}), "another card": play(change={"gpu": "NVIDIA TITAN V"}), "stopped at 24": play(change={"epoch": 24}), "saved weights": play(change={"reread_ok": False}),
           "another crop's input": play(change={"wrong_image_ok": False}), "another loop": play(change={"code_sha256": "0"}), "layers twice": play(change={"layers_twice": True})}
    want = {"nothing yet": ("TRAIN NF", False), "two runs": ("TRAIN O", False), "one short": ("TRAIN OR", False), "all five": ("MAPS NF score", True), "seven maps": ("MAPS O loss", True), "every map": ("DONE", True)}
    stops = [k for k in got if k not in want]
    return {"ok": all(got[k] == v for k, v in want.items()) and all(got[k][0].startswith("STOP OF ") and not got[k][1] for k in stops), "ctrl": got["all five"][1] and not got["one short"][1], "got": got}


def cmd_gate(a) -> int:
    import terramind_ft as TF
    if L.SITE:
        raise SystemExit("the checks run on the workstation, beside the stored runs")
    r = {"J1": j1()}
    print("J1", {k: r["J1"][k] for k in ("ok", "ctrl")}, flush=True)
    r["J4"], r["J5"] = j4(), j5()
    print("J4, J5", [(r[k]["ok"], r[k]["ctrl"]) for k in ("J4", "J5")], flush=True)
    r["J2"], r["J3"] = j23()
    r["J6"] = j6(r)
    r = {k: r[k] for k in sorted(r)}
    ok = all(q["ok"] and q["ctrl"] for q in r.values())
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(S.OUT / "gate.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, **r})
    print(json.dumps(r, indent=1, ensure_ascii=False), "\ngate", "PASS" if ok else "FAIL", {k: (q["ok"], q["ctrl"]) for k, q in r.items()})
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("next", "train", "predict", "count", "read", "start", "gate")}
    for n in ("train", "predict", "start"):
        p[n].add_argument("--arm", choices=ORDER, required=True)
    p["count"].add_argument("--arm", choices=ORDER)
    for n in ("train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    p["predict"].add_argument("--try", dest="try_", action="store_true")
    a = ap.parse_args()
    return {"next": cmd_next, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read, "start": cmd_start, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
