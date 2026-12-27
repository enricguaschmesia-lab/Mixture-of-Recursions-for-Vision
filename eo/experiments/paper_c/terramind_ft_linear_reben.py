#!/usr/bin/env python
"""Paper C: does our network's lead on reBEN need UPerNet decoders? The linear layers of terramind_ft_linear.py and terramind_ft_linear_tm.py on both
networks, in the one recipe of terramind_ft_same_reben.py. The rule was written before any run (plan, Section 29).

    N,    O        TerraMind-B's network and ours, every weight trained, three UPerNet decoders on four of its layers       (stored, both at 2e-5)
    Nlin, Olin     the same, but each level is one linear layer on the last layer's 196 tokens                              (new, both at 2e-5)
The loop, patches, loss, length, saves, maps and counts are the stored scripts', unchanged. New here: the linear layers on reBEN, the order, the read.

    gate    [--only K1,K2+K4+..]                          CPU  K1-K6, each with a control that must fail
    cost    --net terramind|ours --expect-gpu CARD        20 steps on training patches, then half against full precision; nothing saved or scored
    next                                                  CPU  the next step of the queue, ALL, or STOP and why
    train   --net terramind|ours --lr 2e-5 --seed 42|43 --expect-gpu CARD          (--smoke gpu|cpu)
    predict --net .. --lr .. --seed .. --save score|loss --expect-gpu CARD         the test patches; needs both arms and linear_reben/reben_GO_TEST
    count, read                                           CPU
If a network reads far below its own UPerNet arm or the other network's linear layers on the selection patches, reBEN's rule searches its rate: TerraMind-B's by
itself, ours only if linear_reben/SEARCH_OURS exists. After a search the test is read once, whatever the selection scores say.
K1 the network under the linear layers is the stored arm's: first weights and features, bit for bit, for both networks (control: a random start)
K2 a cell's answer depends on the last layer's state of its own token alone, for both networks (control: UPerNet)
K3 every weight that is used trains, a run stopped after an epoch and resumed ends at the same weights, and it saw the stored arm's patches (control: the other seed)
K4 the order of the runs, whose rate is searched and when, and that the test opens after a search whatever it found (control: another margin)
K5 every sentence comes out of planted numbers and is true of thousands of random intervals (control: another case's)
K6 the queue's steps, and test maps only for finished arms (control: one run short)
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ["TMFT_RANDOM_OUT"] = os.environ.get("TMFT_LINEAR_REBEN_OUT", str(BASE / "linear_reben"))
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_random_reben as Z                                                 # noqa: E402  (both networks on reBEN, its counts and comparisons; sets every folder to this script's)
import terramind_ft_linear as L                                                       # noqa: E402
import terramind_ft_linear_tm as LT                                                   # noqa: E402

SR, S, OUT = Z.SR, Z.SR.S, Z.OUT
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + Z.CODE + L.CODE + LT.CODE).encode()).hexdigest()
RATE, SEEDS, SAVES, NETS = 2e-5, (42, 43), ("score", "loss"), ("terramind", "ours")
NAME = lambda net, lr, s="{}": f"{net}_linear_lr{lr:g}_s{s}"
LIN, UPER = {"terramind": "Nlin", "ours": "Olin"}, {"terramind": "N", "ours": "O"}
WHO, WHOSE = {"terramind": "TerraMind-B", "ours": "our network"}, {"terramind": "TerraMind-B's", "ours": "our"}
OTHER = dict(zip(NETS, NETS[::-1]))
ASK = "SEARCH_OURS"                                                                   # the orchestrator's word for a search of our network's rate
Z.seeds, Z.CODE = (lambda data, arm: SEEDS), CODE                                      # its counts, for these arms


def arms(rates: dict) -> dict:
    """arm -> (network, what reads the classes, rate, the folder of its runs); also what the borrowed count goes through."""
    Z.ARMS["reben"] = {k: Z.REBEN[k] for k in ("N", "O")} | {LIN[n]: (n, "linear", rates[n], OUT / "runs" / NAME(n, rates[n])) for n in NETS}
    return Z.ARMS["reben"]


# ------------------------------------------------------------------------------------------------------- the network
def swap(net: str, read: bool = False):
    """The stored arm's encoder in reBEN's loop, with the linear layers of Sections 23 and 25 in place of its decoders. Returns the loop's module."""
    import torch
    import terramind_ft_cost as C
    TF = Z.swap(net, "stored", read)
    every, Linear = TF.build, (L if net == "ours" else LT).linear()

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):
        m = every(source, "upernet", levels, seed, pretrained)
        torch.manual_seed(seed)
        m.levels = torch.nn.ModuleDict({f"L{k}": Linear(C.CLASSES["reben"][k - 1]) for k in levels})
        return m
    TF.build = build
    TF.run_name = lambda a: NAME(net, a.lr, a.seed) + ("_smoke" if a.smoke else "")
    return TF


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def upernet(net: str) -> tuple:
    """The stored arm's scores on the selection patches, the means of its two seeds: over the levels, and L3's."""
    return tuple(np.mean([L.selection(Z.done("reben", UPER[net], s)) for s in SEEDS], 0).tolist())


def rule(done: dict, uper: dict, may=("terramind",), margin: float = S.MARGIN) -> dict:
    """done: net -> {(rate, seed): (mean over the levels, L3)} on the selection patches; uper: the same of the stored UPerNet arms, means of two seeds.
    The next run; or whose search needs a word first; or each network's rate, and how far it reads below its references with it. `may`: whose rate may be searched."""
    for s, net in itertools.product(SEEDS, NETS):
        if (RATE, s) not in done[net]:
            return {"run": (net, RATE, s)}
    rates = {n: RATE for n in NETS}

    def below() -> dict:
        two = {n: np.mean([done[n][rates[n], s] for s in SEEDS], 0).tolist() for n in NETS}
        return {n: {"its UPerNet decoders": [uper[n][k] - two[n][k] for k in (0, 1)], f"{WHOSE[OTHER[n]]} linear layers": [two[OTHER[n]][k] - two[n][k] for k in (0, 1)]} for n in NETS}
    far = lambda b: [n for n in NETS if any(x > margin or y > S.BAR for x, y in b[n].values())]
    first = below()
    searched = far(first)                                                             # once, on the first look: a better rate of one network never sends the other to a search
    for n in searched:
        if n not in may:
            return {"ask": n, "below": first}
        r = SR.decide(done[n], margin)
        if "run" in r and r["run"][1] in SEEDS:
            return {"run": (n, *r["run"]), "search": True}
        rates[n] = r["choice"] if "choice" in r else r["run"][0]                      # it asks for a third seed: none is run here
    last = below()
    return {"rates": rates, "searched": searched, "still far": far(last), "below at 2e-5": first, "below": last,
            "seeds apart at L3": {n: abs(done[n][rates[n], 42][1] - done[n][rates[n], 43][1]) for n in NETS}}


def state() -> dict:
    return rule({n: S.finished(n, "linear") for n in NETS}, {n: upernet(n) for n in NETS}, NETS if (OUT / ASK).exists() else ("terramind",))


def ready() -> dict:
    r = state()
    if "rates" not in r:
        raise SystemExit("the test patches stay shut: " + (f"not every run is finished ({r['run']})" if "run" in r else asks(r)))
    return r


def asks(r: dict) -> str:
    n = r["ask"]
    return f"{WHO[n]} reads " + " and ".join(f"{a:.1f} points below {x} over the levels, {b:.1f} at L3" for x, (a, b) in r["below"][n].items()) + f"; a search of its rate needs a word first ({ASK})"


def step() -> str:
    """What is to be done next on the card."""
    for n in NETS:
        f = OUT / f"cost_{n}_TITANV.json"
        if not (f.exists() and (q := json.loads(f.read_text()))["ok"] and q["code_sha256"] == CODE):
            return f"cost --net {n}"
    r = state()
    if "run" in r:
        return "train --net {} --lr {:g} --seed {}".format(*r["run"])
    if "ask" in r:
        return "STOP: " + asks(r)
    for v, s, n in itertools.product(SAVES, SEEDS, NETS):
        if not (OUT / "runs" / NAME(n, r["rates"][n], s) / f"maps_test_{v}" / "metadata.json").exists():
            return f"predict --net {n} --lr {r['rates'][n]:g} --seed {s} --save {v}"
    return "ALL"


def cmd_next(a) -> int:
    print(step())
    return 0


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
        if state().get("run") != (a.net, a.lr, a.seed):
            raise SystemExit(f"not the run that the rule asks for: {state()}")
    TF = swap(a.net)
    return TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="linear", lr=a.lr, schedule="fixed", full=SR.FULL, decay=SR.DECAY, seed=a.seed, input="tokens", levels=[1, 2, 3],
                                           checkpoint=False, smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net=a.net, start="linear", added_by=CODE))


def cmd_cost(a) -> int:
    TF = swap(a.net)
    SR.swap = lambda *_, **__: TF                                                     # made before the name is replaced: it is built with that very function
    rc = SR.cmd_cost(argparse.Namespace(expect_gpu=a.expect_gpu))
    f = OUT / f"cost_{a.expect_gpu.replace(' ', '')}.json"
    r = json.loads(f.read_text())
    (OUT / f"cost_{a.net}_{a.expect_gpu.replace(' ', '')}.json").write_text(json.dumps(r | {"loop_code_sha256": r["code_sha256"], "code_sha256": CODE}, indent=1))
    f.unlink()                                                                        # one network's numbers under both networks' name
    return rc


def cmd_predict(a) -> int:
    gated()
    if ready()["rates"][a.net] != a.lr:
        raise SystemExit("not the arm's rate")
    swap(a.net, read=True)
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=NAME(a.net, a.lr, a.seed), split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    """Where L3 is wrong, the contradictions of all four arms (terramind_ft_random_reben.py's count); the new arms' free decisions by the frozen reader."""
    rates = ready()["rates"]
    arms(rates)
    rc = Z.cmd_count(argparse.Namespace(data="reben"))
    import terramind_ft_read as RD
    RD.TF.RUNS, RD.COUNTS = OUT / "runs", OUT / "counts_reben"
    for n, s, v in itertools.product(NETS, SEEDS, SAVES):
        RD.cmd_count(argparse.Namespace(who=f"{NAME(n, rates[n], s)}@{v}", ways="tree,path"))
    return rc


# --------------------------------------------------------------------------------------------------------- the words
CONTROL, CONTROL5, COVERS = 1.4, 2.1, 36.0       # the largest shifts between arms of one design, on reBEN (21.4) and on MM-5B (21); the largest share of wrong pixels that reBEN's covers
MM5 = (0.9, 1.6)                               # MM-5B with linear layers: ours contradicts itself less by so much at the best-scoring save, more by so much at the lowest-loss save, both within a seed gap (25.5; K5 holds them against the stored read)
HEAD = "On reBEN, with one linear layer per level on each, "
NONE = "we found no difference between the two networks in how often their three levels contradict each other where L3 is wrong"
_low = lambda t: t[0].lower() + t[1:]
SCORES = {k: "On reBEN, " + _low(v) for k, v in LT.NETS.items()}
PART = {"ours": {k: "On reBEN, " + _low(v) for k, v in L.UPERNET.items()}, "terramind": {k: "On reBEN, " + _low(v) for k, v in LT.UPERNET.items()}}
PART["ours"]["not found"] = PART["ours"]["not found"].replace("at L3 between", "at L3 for our decoder between")            # it has TerraMind-B's beside it here
PAIRS = {"with linear layers, TerraMind-B minus ours": ("Nlin", "Olin"), "with UPerNet, TerraMind-B minus ours (stored)": ("N", "O"),
         "TerraMind-B, UPerNet minus linear layers": ("N", "Nlin"), "ours, UPerNet minus linear layers": ("O", "Olin")}


_r = lambda x: round(x, 1)                                                             # what is compared with a limit is the number that is printed


def verdict(c: dict, wrong: dict) -> str:
    """c: our linear layers minus TerraMind-B's, in contradictions where L3 is wrong; wrong: arm -> % of the labelled pixels with a level wrong.
    found | shift (no larger than reBEN's control, for the less accurate network) | gap (within a seed gap) | none (the interval reaches 0)."""
    if Z.side(c) == 0:
        return "none"
    if Z.word(c) == "none":
        return "gap"
    return "shift" if _r(abs(c["difference"])) <= CONTROL and weaker_leads(c, wrong) else "found"


def weaker_leads(c: dict, wrong: dict) -> bool:
    """The network with fewer contradictions is the less accurate one."""
    o, n = _r(wrong["Olin"]), _r(wrong["Nlin"])
    return o > n if c["difference"] < 0 else n > o


less = lambda d: "less" if d < 0 else "more"
leader = lambda d: WHO["ours" if d < 0 else "terramind"]


def lead(c: dict, wrong: dict) -> str:
    v, d, (o, n) = verdict(c, wrong), c["difference"], (_r(wrong["Olin"]), _r(wrong["Nlin"]))
    t = HEAD + (NONE if v == "none" else f"our network's three levels contradict each other {less(d)} than TerraMind-B's where L3 is wrong, by {abs(d):.1f} points")
    t += {"none": "", "found": " (two seeds, not confirmed by a third)", "gap": f", but two seeds of one network lie {c['gap']:.1f} points apart: not a finding",
          "shift": f", but {leader(d)} is the less accurate one, and the difference is no larger than the control's shift: not a finding"}[v]
    t += f". A level is wrong in {o:.1f}% of our network's pixels and in {n:.1f}% of TerraMind-B's. The control: two arms of one design on reBEN, 31.2 and 35.8% wrong, lie up to {CONTROL} points apart on this measure, the less accurate one with more contradictions"
    if v == "found" and _r(abs(d)) <= CONTROL:                                        # then the less accurate network does not lead
        t += "; this difference is no larger" + ("" if o == n else ", and it goes the same way, so it may come from accuracy")
    if v == "found" and CONTROL < _r(abs(d)) <= CONTROL5 and weaker_leads(c, wrong):
        t += f". On MM-5B such arms lay up to {CONTROL5} points apart, the less accurate one with fewer contradictions, as {leader(d)} has here, and this difference is no larger"
    return t + (f". No control covers more than {COVERS:.0f}% wrong" if max(o, n) > COVERS else "")


def page(score: tuple, loss: tuple) -> str:
    """The comparison page's sentence. score, loss: (verdict, O_lin minus N_lin) at the two saves."""
    small = lambda v, d: v == "found" and _r(abs(d)) <= CONTROL
    said = lambda v, d: (v, v != "none" and d < 0, small(v, d))                       # two saves that say the same are said once
    by = lambda v, d: f"{abs(d):.1f} points, two seeds" + (f", no larger than the control's shift of {CONTROL}" if small(v, d) else "")
    (v, d), (w, e), x = score, loss, f"{abs(score[1]):.1f}"
    also = said(v, d) != said(w, e)
    only = ("At the best-scoring save, our" if also else "Our") + " network's lead on this measure is {} with three UPerNet decoders only, on both datasets"
    seeds, control = "by no more than two seeds of one network differ", f"by no more than the control's shift, with {leader(d)} the less accurate one"
    mm = f"{MM5[1]} more at the lowest-loss save"
    if v == "found" and d < 0:
        t = f"Our network contradicts itself less than TerraMind-B where L3 is wrong with three UPerNet decoders on both datasets, and with linear layers on reBEN ({by(v, d)}). With linear layers on MM-5B it is {MM5[0]} points less at the best-scoring save and {mm}, both within a seed gap"
    elif v == "found":
        t = f"With three UPerNet decoders our network contradicts itself less than TerraMind-B where L3 is wrong, on both datasets. With linear layers on reBEN it contradicts itself more ({by(v, d)})"
    elif v == "none":
        t = only.format("shown")
    elif d < 0:
        t = f"{only.format('a finding')}. With linear layers it contradicts itself less on both too at the best-scoring save ({MM5[0]} points on MM-5B, {x} on reBEN), but " + (seeds if v == "gap" else f"on MM-5B {seeds}, and on reBEN {control}") + f". On MM-5B it is {mm}, within a seed gap too"
    else:
        t = f"{only.format('a finding')}. With linear layers on reBEN it contradicts itself more, by {x} points, but {seeds if v == 'gap' else control}"
    return t + (". At the lowest-loss save, with linear layers on reBEN: " + ("no difference was found" if w == "none" else f"{less(e)} by " + (by(w, e) if w == "found" else f"{abs(e):.1f} points, not a finding")) if also else "")


def turned(c: dict) -> str:
    """c: (our linear layers minus TerraMind-B's) minus (our UPerNet decoders minus TerraMind-B's). Above 0 our network is less far ahead with linear layers."""
    d, size = c["difference"], f"{c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], largest seed gap {c['gap']:.1f}"
    if Z.word(c) == "none":
        return f"That our network's lead on reBEN depends on what reads the classes, UPerNet decoders or linear layers, is not shown ({size})"
    return f"How far ahead our network is on this measure on reBEN depends on what reads the classes: {abs(d):.1f} points {'less' if d > 0 else 'more'} with linear layers than with UPerNet decoders (two seeds; {size})"


def remarks(r: dict) -> dict:
    """What `state` leaves to be said: a network that reads far below after the searches, and two seeds that ask for a third."""
    why = lambda n: "still reads far below after a search of its rate" if n in r["searched"] else f"reads far below once {WHOSE[OTHER[n]]} rate had been searched, and its own was not"
    near = "".join(f". On the selection patches {WHO[n]} {why(n)}: " + ", ".join(f"{a:+.1f} points below {x} over the levels and {b:+.1f} at L3" for x, (a, b) in r["below"][n].items()) for n in r["still far"])
    apart = {n: f". Its two seeds lie {x:.1f} points apart at L3 on the selection patches, and the third seed that MM-5B's rule asks for then was not run" if x > S.THIRD else "" for n, x in r["seeds apart at L3"].items()}
    return {"near": near, "apart": apart}


def scores(m: dict, RD, note: dict) -> tuple:
    """m: arm -> terramind_ft_read.mean's; note: `remarks`. The differences of the four pairs, and their sentences."""
    D = {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, (x, y) in PAIRS.items()}
    lin, up, tm, own = (D[n] for n in PAIRS)
    common = "" if S.size(lin["miou3_common"]) == S.size(lin["miou3"]) else f". Over the classes with at least 1% of the training pixels the same bar says otherwise: {S.size(lin['miou3_common'])}, {L.points(lin['miou3_common'])}"
    both = "".join(f". {WHO[n][0].upper() + WHO[n][1:]}: i" + x[len(". I"):] for n, x in note["apart"].items() if x)
    return D, {"the two networks at L3, linear layers": S.say(SCORES, lin["miou3"]) + (f" ({LT.READER})" if S.size(lin["miou3"]) == "lower" else "") + common + both + note["near"],
               "UPerNet or a linear layer, TerraMind-B": S.say(PART["terramind"], tm["miou3"]) + note["apart"]["terramind"], "UPerNet or a linear layer, ours": S.say(PART["ours"], own["miou3"]) + note["apart"]["ours"],
               "levels fit the tree with linear layers, TerraMind-B against ours": S.fits_tree(lin["agree"], RD)}


# ---------------------------------------------------------------------------------------------------------- the read
def cmd_read(a) -> int:
    gated()
    r = ready()
    A, note = arms(r["rates"]), remarks(r)
    TF = SR.swap(read=True)
    import terramind_ft_read as RD
    W, z = RD.R.boot_weights(RD.SCENES), dict(np.load(OUT / "contradictions_reben.npz"))
    if str(z["code"]) != CODE:
        raise SystemExit("the read is invalid: contradictions counted by another version")
    done = {(k, s): Z.done("reben", k, s) for k in A for s in SEEDS}
    bad = [f"{k} {s}" for (k, s), d in done.items() if d["views"] != done["N", s]["views"] or d["code_sha256"] != done["N", 42]["code_sha256"] or "TITAN V" not in d["gpu"] or d["cfg"]["lr"] != A[k][2] or d["cfg"]["seed"] != s]
    bad += [f"{k} {s}" for k in LIN.values() for s in SEEDS if (done[k, s]["cfg"]["decoder"], done[k, s]["cfg"]["added_by"]) != ("linear", CODE)]
    if bad or done["N", 42]["views"] == done["N", 43]["views"]:
        raise SystemExit(f"the read is invalid: other patches, another loop, another card, another rate or other decoders: {bad}")
    own = {k: Z.COUNTS["reben"].get(k, OUT / "counts_reben") for k in A}

    def arm(k: str, sv: str, way: str = "alone") -> dict:
        RD.COUNTS = own[k]
        return RD.mean([RD.stats(RD.load(f"{Z.folder('reben', k, s).name}@{sv}", way), W) for s in SEEDS])
    res = {}
    for i, sv in enumerate(SAVES):
        m = {k: arm(k, sv) for k in A}
        off = {k: max(x / max(y, 1e-9) for x, y in zip(arm(k, sv, "wrong")["miou3"]["seeds"], m[k]["miou3"]["seeds"])) for k in A}
        con = {k: [Z.share(z[f"{k}|{sv}|{s}"], W, 4, 3) for s in SEEDS] for k in A}
        known = {k: abs(float(np.mean([q[0] for q in con[k]])) - Z.KNOWN["reben"][k][i]) for k in ("N", "O")}
        if max(off.values()) >= 0.5 or max(known.values()) > 0.051:
            raise SystemExit(f"the read is invalid: another patch's tokens read too well, {off}, or the stored arms' contradictions are not the ones read before, {known}")
        wrong = {k: float(np.mean([100 * z[f"{k}|{sv}|{s}"][:, 1].sum() / z[f"{k}|{sv}|{s}"][:, 0].sum() for s in SEEDS])) for k in A}
        c = {"with linear layers, ours minus TerraMind-B": Z.compare(con["Olin"], con["Nlin"]), "with UPerNet, ours minus TerraMind-B (stored)": Z.compare(con["O"], con["N"]),
             "TerraMind-B, linear layers minus UPerNet": Z.compare(con["Nlin"], con["N"]), "ours, linear layers minus UPerNet": Z.compare(con["Olin"], con["O"])}
        turn = Z.compare(*[[np.mean(con[o], 0) - np.mean(con[n], 0)] for o, n in (("Olin", "Nlin"), ("O", "N"))]) | {"gap": max(Z.spread(q) for q in con.values())}
        D, say = scores(m, RD, note)
        first = c["with linear layers, ours minus TerraMind-B"]
        res[sv] = {"words": {"the lead": lead(first, wrong) + note["near"], "does what reads the classes matter": turned(turn)} | say, "verdict": [verdict(first, wrong), first["difference"]], "contradictions": c, "the lead, linear layers minus UPerNet": turn,
                   "a level wrong, %": wrong, "differences": D, "another_patch_share": off, "seeds": {k: {x: v[x]["seeds"] for x in S.KEYS} | {"contradicting": [float(q[0]) for q in con[k]]} for k, v in m.items()},
                   "free": {w: {k: {x: y["seeds"] for x, y in arm(k, sv, w).items() if x in S.KEYS} for k in A} for w in ("tree", "path")}}
    words = {"the page": page(*(tuple(res[sv]["verdict"]) for sv in SAVES)) + note["near"]} | {k: S.both(x, res["loss"]["words"][k]) for k, x in res["score"]["words"].items()}
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {k: [Z.folder("reben", k, s).name for s in SEEDS] for k in A}, "words": words, "rates and selection": r, "saves": res})
    name = lambda s: "best-scoring save" if s == "score" else "lowest-loss save"
    md = [f"# Both networks on reBEN with one linear layer per level ({TF.now()}; its 4,000 test patches, a further look at them)", ""] + [f"- **{k}:** {x}." for k, x in words.items()]
    md += ["", "Contradictions where L3 is wrong, points:", ""] + [f"- *{n}, {name(s)}:* {Z.size(c)}" for s, q in res.items() for n, c in q["contradictions"].items()] + ["", "Scores:", ""] + S.beside(res, tuple(PAIRS))
    md += [f"- *L3 over the common classes, {n}:* " + "; ".join(f"{name(s)}: {L.points(q['differences'][n]['miou3_common'])}" for s, q in res.items()) for n in PAIRS]
    md += [f"- *Rates with linear layers:* " + "; ".join(f"{WHO[n]} {r['rates'][n]:g}" + (" (searched here)" if n in r["searched"] else " (its UPerNet arm's, not searched here)") for n in NETS) + ". On the selection patches, points below: " +
           "; ".join(f"{WHO[n]}: " + ", ".join(f"{x} {p:+.1f} over the levels and {q:+.1f} at L3" for x, (p, q) in v.items()) for n, v in r["below"].items()) + "."]
    title = {"N": "N, TerraMind-B, three UPerNet decoders", "O": "O, ours, three UPerNet decoders", "Nlin": "N_lin, TerraMind-B, three linear layers", "Olin": "O_lin, ours, three linear layers"}
    cell = lambda q, k: " / ".join(f"{x:.{3 if k == 'agree' else 1}f}" for x in q[k])
    for s, q in res.items():
        md += ["", f"## {name(s).capitalize()}, seeds 42 / 43", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % | L3, common classes | contradicting where L3 is wrong, % | a level wrong, % |", "|---" * 10 + "|"]
        md += [f"| {title[k]} | " + " | ".join(cell(v, x) for x in (*S.KEYS, "contradicting")) + f" | {q['a level wrong, %'][k]:.1f} |" for k, v in q["seeds"].items()]
        md += [f"| *{title[k]}, {'parents from the tree' if w == 'tree' else 'best path of the tree'}* | " + " | ".join(cell(v, x) for x in S.KEYS) + " | 0 | - |" for w, y in q["free"].items() for k, v in y.items()]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def k1_k2() -> tuple:
    import torch
    one, two = {}, {}
    x, (r, c) = torch.randint(0, 15360, (2, 2, 14, 14), generator=torch.Generator().manual_seed(0)), (5, 9)
    for net in NETS:
        got = {}
        for k, TF in (("stored", lambda: Z.swap(net, "stored")), ("random", lambda: Z.swap(net, "random")), ("mine", lambda: swap(net))):
            T = TF()
            m = T.build("tokens", "linear" if k == "mine" else "upernet", (1, 2, 3), 42).eval()
            with torch.no_grad():
                got[k] = (m, T.forward(m, x, "tokens"))
        (s, f), (_, g), (m, h) = got["stored"], got["random"], got["mine"]
        a, b = s.encoder.state_dict(), m.encoder.state_dict()
        same = lambda p, q: len(p) == len(q) == 12 and all(torch.equal(u, v) for u, v in zip(p, q))
        wide = h[-1].shape[-1]
        one[net] = {"ok": set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a) and same(f, h) and tuple(h[-1].shape) == (2, 196, wide) and sum(p.numel() for p in m.levels.parameters()) == (wide + 1) * sum(TF_CLASSES()),
                    "ctrl": not same(f, g), "values a token": wide}
        ok, ctrl = [], []
        with torch.no_grad():
            others = [q if q is h[-1] or torch.equal(q, h[-1]) else q + torch.randn_like(q) for q in h]       # ours names its last layer three times
            moved = [q.clone() for q in h]
            for q in moved[9:] if net == "ours" else moved[11:]:
                q[:, r * 14 + c] += 5.0
            for k in m.levels:
                p, u = m.levels[k], s.levels[k]
                d = (p.cells(moved) - p.cells(h)).abs().amax((0, 1)) > 0
                ok += [torch.equal(p(others, (120, 120)), p(h, (120, 120))), bool(d[r, c]) and int(d.sum()) == 1]
                ctrl.append(not torch.equal(u(others, (120, 120)), u(h, (120, 120))))
        two[net] = {"ok": all(ok) and len(ok) == 6, "ctrl": all(ctrl) and len(ctrl) == 3}
        del got, s, m
    join = lambda q: {"ok": all(v["ok"] for v in q.values()), "ctrl": all(v["ctrl"] for v in q.values()), **q}
    return join(one), join(two)


def TF_CLASSES() -> tuple:
    import terramind_ft_cost as C
    return C.CLASSES["reben"]


def tiny(tag: str, *args, resume: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder. With the weights that did not move."""
    import shutil
    import subprocess
    import torch
    d = OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT", "TMFT_SAME_REBEN_OUT", "TMFT_RANDOM_OUT")} | {"TMFT_LINEAR_REBEN_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        q = go("--die-after", "1")
        assert q.returncode == 9, q.stderr[-3000:]
    q = go()
    if q.returncode or (resume and "resumed after epoch 1" not in q.stdout):
        raise SystemExit(f"{tag}: rc {q.returncode}\n{q.stdout[-1000:]}\n{q.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if tag.endswith("whole"):
        m = swap(args[1]).build("tokens", "linear", (1, 2, 3), 42)
        old, new = m.state_dict(), torch.load(p.parent / "last.pt", map_location="cpu", weights_only=False)["model"]
        names = [n for n, w in m.named_parameters() if w.requires_grad]
        r["still"], r["trained"] = sorted(n for n in names if torch.equal(old[n], new[n])), len(names)
    shutil.rmtree(d)
    return r


def k3() -> dict:
    out = {}
    for net in NETS:
        x = {k: tiny(f"{net}_{k}", "--net", net, "--lr", f"{RATE:g}", "--seed", str(s), resume=q) for k, s, q in (("whole", 42, False), ("resumed", 42, True), ("other", 43, False))}
        h, v = {k: q["last_weights_sha256"] for k, q in x.items()}, {s: Z.done("reben", "N", s)["views"] for s in SEEDS}
        seen = lambda k, s: all(x[k]["views"][e] == v[s][e] for e in x[k]["views"])
        fine = all(not q["diverged"] and math.isfinite(q["best"]["ce"]) for q in x.values())
        out[net] = {"ok": h["whole"] == h["resumed"] and fine and seen("whole", 42) and seen("other", 43) and x["whole"]["code_sha256"] == Z.done("reben", UPER[net], 42)["code_sha256"], "ctrl": h["other"] != h["whole"] and not seen("whole", 43),
                    "weights": x["whole"]["trained"], "that did not move": x["whole"]["still"][:8], "main_memory_GB": max(q["main_memory_GB"] for q in x.values())}
        out[net]["ok"] &= not [n for n in x["whole"]["still"] if n.startswith("levels.")] and len(x["whole"]["still"]) < 0.1 * x["whole"]["trained"]
    return {"ok": all(q["ok"] for q in out.values()), "ctrl": all(q["ctrl"] for q in out.values()), **out}


def k4() -> dict:
    """Walks the rule along made-up selection scores: the score of a run is its network's at that rate."""
    up = {n: upernet(n) for n in NETS}

    def walk(down: dict, may=("terramind",), margin=S.MARGIN) -> tuple:
        """down: (network, rate) -> (points below its UPerNet arm over the levels, at L3); any other rate reads 9 below."""
        done, order = {n: {} for n in NETS}, []
        while "run" in (r := rule(done, up, may, margin)):
            n, lr, s = r["run"]
            assert (lr, s) not in done[n] and len(order) < 20
            order.append(r["run"])
            x, y = down.get((n, lr), (9.0, 9.0))
            done[n][lr, s] = (up[n][0] - x, up[n][1] - y)
        return order, r
    T, O_, first = "terramind", "ours", [("terramind", 2e-5, 42), ("ours", 2e-5, 42), ("terramind", 2e-5, 43), ("ours", 2e-5, 43)]
    good, poor, bad = (0.0, 0.0), (5.0, 5.0), (0.0, 3.4)
    a, r = walk({(T, 2e-5): good, (O_, 2e-5): good})
    ok = {"near: four runs, no search": a == first and r["rates"] == {T: 2e-5, O_: 2e-5} and r["searched"] == r["still far"] == []}
    a, r = walk({(T, 2e-5): poor, (O_, 2e-5): good, (T, 1e-4): good, (T, 5e-4): (1.0, 1.0)})
    ok["TerraMind-B far: its search, and its better rate"] = a == first + [(T, 1e-4, 42), (T, 5e-4, 42), (T, 1e-4, 43), (T, 5e-4, 43)] and r["rates"] == {T: 1e-4, O_: 2e-5} and r["searched"] == [T] and r["still far"] == []
    a, r = walk({(T, 2e-5): poor, (O_, 2e-5): good})
    ok["a search that finds nothing better: read all the same, and it says so"] = a == first + [(T, 1e-4, 42), (T, 4e-6, 42)] and r["rates"][T] == 2e-5 and r["still far"] == [T]
    a, r = walk({(T, 2e-5): good, (O_, 2e-5): poor})
    ok["ours far: a word first"] = a == first and r["ask"] == O_ and "rates" not in r and "its UPerNet decoders" in asks(r) and asks(r).startswith("our network reads 5.0 points below")
    a, r = walk({(T, 2e-5): good, (O_, 2e-5): poor, (O_, 4e-6): good}, may=NETS)
    ok["with the word: our search"] = a == first + [(O_, 1e-4, 42), (O_, 4e-6, 42), (O_, 8e-7, 42), (O_, 4e-6, 43)] and r["rates"][O_] == 4e-6 and r["searched"] == [O_] and r["still far"] == []
    ok["at L3 alone"] = walk({(T, 2e-5): bad, (O_, 2e-5): good})[1]["searched"] == [T]
    a, r = walk({(T, 2e-5): (2.0, 2.0), (O_, 2e-5): (-1.0, -1.0)})
    ok["near its own UPerNet, far below the other's linear layers"] = r["searched"] == [T]
    a, r = walk({(T, 2e-5): poor, (O_, 2e-5): good, (T, 1e-4): (-6.0, -6.0)})
    ok["a network that is overtaken gets no search of its own"] = r["searched"] == [T] and r["still far"] == [O_] and "rates" in r
    over = r
    z, same = np.random.default_rng(0), True
    for _ in range(3000):                                                              # against the rule by hand: who is far on the first look
        q = {n: {(RATE, s): tuple(z.normal(up[n], 2.0)) for s in SEEDS} for n in NETS}
        two = {n: [(q[n][RATE, 42][k] + q[n][RATE, 43][k]) / 2 for k in (0, 1)] for n in NETS}
        far = [n for n in NETS if any(ref[0] - two[n][0] > 2.6343055 or ref[1] - two[n][1] > 3 for ref in (up[n], two[OTHER[n]]))]
        r = rule(q, up, ())
        same &= (r["rates"] == {n: RATE for n in NETS} and not far) if "rates" in r else r["ask"] == far[0]
    ok["3,000 random arms against the rule by hand"] = bool(same)
    r = walk({(T, 2e-5): poor, (O_, 2e-5): good})[1]
    said = remarks(r)["near"]
    ok["what is said then"] = said.startswith(". On the selection patches TerraMind-B still reads far below after a search of its rate: +5.0 points below its UPerNet decoders over the levels and +5.0 at L3") \
        and remarks(over)["near"].startswith(". On the selection patches our network reads far below once TerraMind-B's rate had been searched, and its own was not: +0.0 points below its UPerNet decoders over the levels and +0.0 at L3, +6.") and remarks(walk({(T, 2e-5): good, (O_, 2e-5): good})[1]) == {"near": "", "apart": {T: "", O_: ""}}
    return {"ok": all(ok.values()), "ctrl": walk(both := {(T, 2e-5): (2.0, 2.0), (O_, 2e-5): (2.0, 2.0)})[1].get("searched") == [] and "searched" not in walk(both, margin=1.0)[1], "failed": [k for k, v in ok.items() if not v], "UPerNet on the selection patches": up}


def k5() -> dict:
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    c = lambda d, lo, hi, g=0.3: {"first": 10 + d, "second": 10.0, "difference": d, "ci": [lo, hi], "gap": g, "seeds": [[10 + d] * 2, [10.0] * 2]}
    even, we, they = {"Olin": 35.4, "Nlin": 35.8}, {"Olin": 35.9, "Nlin": 33.0}, {"Olin": 33.0, "Nlin": 37.2}      # nearly as accurate, ours less accurate, TerraMind-B less accurate
    behind = lambda w: f". A level is wrong in {w['Olin']}% of our network's pixels and in {w['Nlin']}% of TerraMind-B's. The control: two arms of one design on reBEN, 31.2 and 35.8% wrong, lie up to 1.4 points apart on this measure, the less accurate one with more contradictions"
    H, X = HEAD + "our network's three levels contradict each other ", " than TerraMind-B's where L3 is wrong, by "
    want = {
        "fewer": (c(-2.4, -3.0, -1.8), even, "found", H + "less" + X + "2.4 points (two seeds, not confirmed by a third)" + behind(even)),
        "fewer, no larger than the control": (c(-0.9, -1.3, -0.4), even, "found", H + "less" + X + "0.9 points (two seeds, not confirmed by a third)" + behind(even) + "; this difference is no larger, and it goes the same way, so it may come from accuracy"),
        "fewer, but the less accurate one": (c(-1.4, -1.9, -0.8), we, "shift", H + "less" + X + "1.4 points, but our network is the less accurate one, and the difference is no larger than the control's shift: not a finding" + behind(we)),
        "fewer by 1.8, the less accurate one": (c(-1.8, -2.4, -1.2), we, "found", H + "less" + X + "1.8 points (two seeds, not confirmed by a third)" + behind(we) + ". On MM-5B such arms lay up to 2.1 points apart, the less accurate one with fewer contradictions, as our network has here, and this difference is no larger"),
        "within a seed gap": (c(-0.9, -1.3, -0.4, 1.3), even, "gap", H + "less" + X + "0.9 points, but two seeds of one network lie 1.3 points apart: not a finding" + behind(even)),
        "none": (c(-0.2, -1.0, 0.8), even, "none", HEAD + NONE + behind(even)),
        "more, TerraMind-B the less accurate one": (c(1.2, 0.7, 1.8), they, "shift", H + "more" + X + "1.2 points, but TerraMind-B is the less accurate one, and the difference is no larger than the control's shift: not a finding" + behind(they) + ". No control covers more than 36% wrong"),
        "more": (c(2.4, 1.8, 3.0), even, "found", H + "more" + X + "2.4 points (two seeds, not confirmed by a third)" + behind(even))}
    ok = {f"the lead: {k}": verdict(q, w) == v and lead(q, w) == s for k, (q, w, v, s) in want.items()}
    P3, LOW = "with three UPerNet decoders", "With linear layers on MM-5B it is 0.9 points less at the best-scoring save and 1.6 more at the lowest-loss save, both within a seed gap"
    first = {("found", -2.4): (f"Our network contradicts itself less than TerraMind-B where L3 is wrong {P3} on both datasets, and with linear layers on reBEN (2.4 points, two seeds). {LOW}",),
             ("found", -0.9): (f"Our network contradicts itself less than TerraMind-B where L3 is wrong {P3} on both datasets, and with linear layers on reBEN (0.9 points, two seeds, no larger than the control's shift of 1.4). {LOW}",),
             ("found", 2.4): (f"With three UPerNet decoders our network contradicts itself less than TerraMind-B where L3 is wrong, on both datasets. With linear layers on reBEN it contradicts itself more (2.4 points, two seeds)",),
             ("found", 1.2): (f"With three UPerNet decoders our network contradicts itself less than TerraMind-B where L3 is wrong, on both datasets. With linear layers on reBEN it contradicts itself more (1.2 points, two seeds, no larger than the control's shift of 1.4)",),
             ("none", -0.2): ("ur network's lead on this measure is shown", f" {P3} only, on both datasets"),
             ("gap", -0.8): ("ur network's lead on this measure is a finding", f" {P3} only, on both datasets. With linear layers it contradicts itself less on both too at the best-scoring save (0.9 points on MM-5B, 0.8 on reBEN), but by no more than two seeds of one network differ. On MM-5B it is 1.6 more at the lowest-loss save, within a seed gap too"),
             ("shift", -1.1): ("ur network's lead on this measure is a finding", f" {P3} only, on both datasets. With linear layers it contradicts itself less on both too at the best-scoring save (0.9 points on MM-5B, 1.1 on reBEN), but on MM-5B by no more than two seeds of one network differ, and on reBEN by no more than the control's shift, with our network the less accurate one. On MM-5B it is 1.6 more at the lowest-loss save, within a seed gap too"),
             ("gap", 0.8): ("ur network's lead on this measure is a finding", f" {P3} only, on both datasets. With linear layers on reBEN it contradicts itself more, by 0.8 points, but by no more than two seeds of one network differ"),
             ("shift", 1.1): ("ur network's lead on this measure is a finding", f" {P3} only, on both datasets. With linear layers on reBEN it contradicts itself more, by 1.1 points, but by no more than the control's shift, with TerraMind-B the less accurate one")}
    then = {("found", -2.4): "less by 2.4 points, two seeds", ("found", -0.9): "less by 0.9 points, two seeds, no larger than the control's shift of 1.4", ("found", 2.4): "more by 2.4 points, two seeds", ("found", 1.2): "more by 1.2 points, two seeds, no larger than the control's shift of 1.4",
            ("none", -0.2): "no difference was found", ("gap", -0.8): "less by 0.8 points, not a finding", ("shift", -1.1): "less by 1.1 points, not a finding", ("gap", 0.8): "more by 0.8 points, not a finding", ("shift", 1.1): "more by 1.1 points, not a finding"}

    def wanted(x, y) -> str:
        head = "".join(first[x]) if len(first[x]) == 1 else ("O" if x == y else "At the best-scoring save, o") + "".join(first[x])
        return head + ("" if x == y else ". At the lowest-loss save, with linear layers on reBEN: " + then[y])
    ok["the page, every pair of saves"] = all(page(x, y) == wanted(x, y) for x in first for y in first) and len({wanted(x, y) for x in first for y in first}) == 81
    ok["the page, saves that say the same"] = page(("none", -0.2), ("none", 0.3)) == wanted(("none", -0.2), ("none", -0.2)) and page(("found", -2.4), ("found", -1.9)) == wanted(("found", -2.4), ("found", -2.4)) and page(("found", -2.4), ("found", -0.9)) == wanted(("found", -2.4), ("found", -0.9))
    mm = json.loads((BASE / "linear_tm" / "read.json").read_text())["contradictions"]                          # TerraMind-B minus ours
    q, w = (mm[s]["difference"] for s in SAVES)
    ok["MM-5B's numbers are the stored ones"] = (_r(q["difference"]), _r(-w["difference"])) == MM5 and q["ci"][0] > 0 and w["ci"][1] < 0 and all(abs(p["difference"]) < p["largest_seed_gap"] for p in (q, w))
    ok["does the reader matter"] = turned(c(1.4, 0.5, 2.6, 0.9)) == "How far ahead our network is on this measure on reBEN depends on what reads the classes: 1.4 points less with linear layers than with UPerNet decoders (two seeds; +1.4 [+0.5, +2.6], largest seed gap 0.9)" \
        and " 1.4 points more with linear layers" in turned(c(-1.4, -2.6, -0.5, 0.9)) and all("is not shown" in turned(q) for q in (c(1.4, 0.5, 2.6, 1.5), c(0.4, -0.5, 1.6)))
    e = {k: z.normal(0, 0.5, n) for k in ("N", "O", "Nlin", "Olin")}

    def arm(k, l3, common=None, gap=0.4, agree=0.94):
        q = lambda v, wide=1.0: {"point": float(np.mean(v)), "reps": np.mean(v) + wide * e[k], "seeds": [float(x) for x in v]}
        two = lambda v: q([v - gap / 2, v + gap / 2])
        return {x: two(l3) for x in S.KEYS if x not in ("agree", "miou3_common")} | {"agree": q([agree, agree], 0.002), "miou3_common": two(l3 if common is None else common)}
    quiet = {"near": "", "apart": {"terramind": "", "ours": ""}}
    play = lambda nl, ol, nn=33.4, oo=32.7, note=quiet, **kw: scores({"N": arm("N", nn), "O": arm("O", oo), "Nlin": arm("Nlin", nl, **kw), "Olin": arm("Olin", ol)}, RD, note)[1]
    A, B, C_, F = "the two networks at L3, linear layers", "UPerNet or a linear layer, TerraMind-B", "UPerNet or a linear layer, ours", "levels fit the tree with linear layers, TerraMind-B against ours"
    x, y, v, u = play(32.0, 31.8), play(26.0, 31.8), play(33.0, 27.0), play(32.0, 31.8, common=36.5)
    ok["the scores"] = x[A] == SCORES["within the bar"] and y[A] == f"{SCORES['lower']} ({LT.READER})" and v[A] == SCORES["higher"] and x[B] == PART["terramind"]["within the bar"] and y[B] == PART["terramind"]["higher"] and v[C_] == PART["ours"]["higher"] \
        and u[A].startswith(SCORES["within the bar"] + ". Over the classes with at least 1% of the training pixels the same bar says otherwise: higher, +4.7 points [") and x[F] == "as consistent" and play(32.0, 31.8, agree=0.90)[F] == "less consistent"
    note = remarks({"still far": ["terramind"], "below": {"terramind": {"its UPerNet decoders": [5.0, 4.0], "our linear layers": [4.5, 3.5]}}, "searched": ["terramind"], "seeds apart at L3": {"terramind": 3.4, "ours": 0.2}})
    w = play(32.0, 31.8, note=note)
    ok["the remarks"] = w[B] == PART["terramind"]["within the bar"] + ". Its two seeds lie 3.4 points apart at L3 on the selection patches, and the third seed that MM-5B's rule asks for then was not run" and w[C_] == PART["ours"]["within the bar"] and w[A] == SCORES["within the bar"] + \
        ". TerraMind-B: its two seeds lie 3.4 points apart at L3 on the selection patches, and the third seed that MM-5B's rule asks for then was not run. On the selection patches TerraMind-B still reads far below after a search of its rate: +5.0 points below its UPerNet decoders over the levels and +4.0 at L3, +4.5 points below our linear layers over the levels and +3.5 at L3"
    texts = [*SCORES.values(), *PART["ours"].values(), *PART["terramind"].values()]
    ok["the scores' sentences differ, and all name reBEN"] = len(set(texts)) == len(texts) == 12 and all(q.startswith("On reBEN, ") for q in texts)
    g = np.random.default_rng(1)
    draw = [c(d, d - a, d + b, q) for d, a, b, q in zip(g.normal(0, 1.8, 6000), g.exponential(1.0, 6000), g.exponential(1.0, 6000), g.exponential(0.8, 6000))]
    ws = [{"Olin": a, "Nlin": b} for a, b in g.normal(35.0, 1.5, (6000, 2))]

    def true(s: str, q: dict, w: dict) -> bool:
        """The lead's sentence against its numbers, read from its words alone."""
        lo, hi, d, big = *q["ci"], q["difference"], abs(q["difference"]) > q["gap"]
        out, (o, m) = lo > 0 or hi < 0, (round(w["Olin"], 1), round(w["Nlin"], 1))
        weak = o > m if d < 0 else m > o
        small = round(abs(d), 1) <= 1.4
        good = ("we found no difference" in s) == (not out) and ("two seeds of one network lie" in s) == (out and not big) and ("(two seeds, not confirmed by a third)" in s) == (out and big and not (weak and small))
        good &= ("control's shift: not a finding" in s) == (out and big and weak and small) and (not out or ("contradict each other less than" in s) == (d < 0)) and ("not a finding" in s) == (out and not (big and not (weak and small)))
        good &= ("no larger, and it goes the same way" in s) == (out and big and small and not weak and o != m) and ("On MM-5B such arms" in s) == (out and big and weak and 1.4 < round(abs(d), 1) <= 2.1)
        return good and ("No control covers" in s) == (max(o, m) > 36.0) and f"{o:.1f}% of our network's" in s and f"{m:.1f}% of TerraMind-B's" in s
    ok["6,000 random intervals, every sentence true"] = all(true(lead(q, w), q, w) for q, w in zip(draw, ws)) and {verdict(q, w) for q, w in zip(draw, ws)} == {"found", "shift", "gap", "none"}
    other = [(verdict(p, w) != verdict(q, w) or (verdict(q, w) != "none" and (p["difference"] < 0) != (q["difference"] < 0)), true(lead(p, w), q, w)) for p, q, w in zip(draw[1:], draw, ws)]     # the next case's sentence, the same accuracy
    fails = [not good for differs, good in other if differs]
    return {"ok": all(ok.values()), "ctrl": all(fails) and len(fails) > 3000 and x[A] != y[A], "failed": [k for k, v in ok.items() if not v], "sentences of another case, all false": len(fails)}


def k6() -> dict:
    """In folders of its own: what the queue is told along an arm that gets done, and when the test patches open."""
    import tempfile
    global OUT
    keep, got = OUT, {}

    def record(n, lr, s, down):
        mean, l3 = upernet(n)
        q = {"run": NAME(n, lr, s), "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": {"L1": mean + (mean - l3) / 2 - down, "L2": mean + (mean - l3) / 2 - down, "L3": l3 - down}}}
        f = OUT / "runs" / NAME(n, lr, s) / "done.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps(q))

    def shut():
        try:
            ready()
            return False
        except SystemExit:
            return True
    try:
        for case, down in (("near", {}), ("TerraMind-B far", {("terramind", 2e-5): 6.0, ("terramind", 1e-4): 0.0}), ("ours far", {("ours", 2e-5): 6.0, ("ours", 4e-6): 6.5})):
            with tempfile.TemporaryDirectory() as t:
                OUT = S.OUT = Path(t)
                seen = []
                while (q := step()) != "ALL" and len(seen) < 40:
                    x = q.split()
                    seen.append(q if q[:4] != "STOP" else "STOP")
                    if x[0] == "cost":
                        (OUT / f"cost_{x[2]}_TITANV.json").write_text(json.dumps({"ok": True, "code_sha256": CODE}))
                    elif x[0] == "train":
                        assert shut(), "the test was open before the arms were finished"
                        record(x[2], float(x[4]), int(x[6]), down.get((x[2], float(x[4])), 9.0 if float(x[4]) != RATE else 0.0))
                    elif x[0] == "predict":
                        assert not shut()
                        f = OUT / "runs" / NAME(x[2], float(x[4]), x[6]) / f"maps_test_{x[8]}" / "metadata.json"
                        f.parent.mkdir(parents=True)
                        f.write_text("{}")
                    else:
                        assert shut() and "SEARCH_OURS" in q
                        (OUT / ASK).write_text("a planted word")
                got[case] = seen
    finally:
        OUT = S.OUT = keep
    base = [f"cost --net {n}" for n in NETS] + [f"train --net {n} --lr 2e-05 --seed {s}" for s in SEEDS for n in NETS]
    tests = lambda a, b: [f"predict --net {n} --lr {lr} --seed {s} --save {v}" for v in SAVES for s in SEEDS for n, lr in (("terramind", a), ("ours", b))]
    want = {"near": base + tests("2e-05", "2e-05"), "TerraMind-B far": base + ["train --net terramind --lr 0.0001 --seed 42", "train --net terramind --lr 0.0005 --seed 42", "train --net terramind --lr 0.0001 --seed 43"] + tests("0.0001", "2e-05"),
            "ours far": base + ["STOP", "train --net ours --lr 0.0001 --seed 42", "train --net ours --lr 4e-06 --seed 42", "train --net ours --lr 4e-06 --seed 43"] + tests("2e-05", "2e-05")}
    return {"ok": got == want, "ctrl": got["near"] != want["TerraMind-B far"] and len(got["near"]) == 14, "got": {k: v[6:-8] for k, v in got.items()}}


CHECKS = {"K1,K2": k1_k2, "K4": k4, "K5": k5, "K6": k6, "K3": k3}


def cmd_gate(a) -> int:
    import time
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    for k in a.only.split("+") if a.only else CHECKS:
        t = time.time()
        r = CHECKS[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=lambda v: v.item()))
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in CHECKS for q in k.split(",") if not (res.get(q, {}).get("ok") is True and res[q].get("ctrl") is True)]
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "cost", "next", "train", "predict", "count", "read")}
    p["gate"].add_argument("--only", default="", help="K4+K5, ... (K1,K2 go together)")
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--net", choices=NETS, required=True)
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("train", "predict"):
        p[n].add_argument("--lr", type=float, required=True)
        p[n].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    a = ap.parse_args()
    return {"gate": cmd_gate, "cost": cmd_cost, "next": cmd_next, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
