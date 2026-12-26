#!/usr/bin/env python
"""Paper C: does the lead of maps drawn directly over our own way of writing them need UPerNet? One new arm on MM-5B, in terramind_ft_same.py's loop:

    O      our pretrained decoder, every weight trained, three UPerNet decoders on four of its layers       (stored)
    O_lin  the same, but each level is one linear layer on the last layer's 196 image tokens                (new, here)
    S      our own way: adapters, map tokens, 8 votes                                                       (stored)
O - O_lin is UPerNet's part, O_lin - S the rest. The loop, crops, loss, length, saves, maps and counts are terramind_ft_same.py's, unchanged.
New here: the linear layers, the order of the runs, and the read. The rule was written before any run (plan, Section 23).

    gate                                    CPU  B1-B8, each with a control that must fail
    cost    --expect-gpu CARD               20 steps on training crops, then half against full precision; nothing saved or scored
    arm                                     CPU  the next run, or the choice
    train   --lr X --seed S --expect-gpu CARD            (--smoke gpu|cpu)
    predict --run R --save score|loss --expect-gpu CARD  the test crops, for the chosen runs of the finished arm; needs linear/GO_TEST
    count, read                             CPU  (--stand-in: a rehearsal on stored runs, in a folder of its own)
B1 the network under the linear layers is O's: first weights and features, bit for bit (control: a random start)
B2 a cell's answer depends on the last layer's state of its own token alone, and cells lie as in O (controls: UPerNet; the cells turned over)
B3 every weight that is used trains (control: with our decoder frozen only the linear layers move)
B4 the order of the runs on made-up scores, every branch (control: another margin)
B5 every sentence comes out of planted numbers and is true of thousands of random intervals (control: another case's)
B6 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
B7 test maps only for the chosen runs of the finished arm (control: the answers change once the last run is there)
B8 one class per 160 m cell, on planted maps (control: cells moved by half a cell)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "linear"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same as S                                                         # noqa: E402

CODE = hashlib.sha256(Path(__file__).read_bytes() + S.CODE.encode()).hexdigest()
RATE, FIRST, SAVES = 1e-4, S.BASE / "same", ("score", "loss")                          # O's chosen rate; O's folder
UPER = ("ours_pretrained_lr0.0001_s42", "ours_pretrained_lr0.0001_s43")
NAME = "ours_linear_lr{:g}_s{}"
SEARCH = "SEARCH"                                                                     # this file allows the rate's search
swap_all = S.swap                                                                     # O's own


# ------------------------------------------------------------------------------------------------------- the network
def linear():
    """The module class, built on first use."""
    import torch.nn.functional as F
    from torch import nn

    class Linear(nn.Module):
        """O's last step alone: dropout, one class vector per place, answers interpolated to the crop. Here a place is a token, 160 m."""

        def __init__(self, n: int):
            super().__init__()
            from terratorch.models.heads import SegmentationHead
            self.head = SegmentationHead(S.DIM, n, dropout=0.1)

        def cells(self, feats):
            x = feats[-1]                                                             # layer 29 after the final norm, the second copy's 196 tokens
            return self.head(x.transpose(1, 2).reshape(len(x), S.DIM, 14, 14))

        def forward(self, feats, size):
            return F.interpolate(self.cells(feats), size=size, mode="bilinear")
    return Linear


def swap(*_):
    """O's encoder in the loop, with a linear layer per level in place of its decoders. Returns terramind_ft."""
    import torch
    import terramind_ft_cost as C
    TF = swap_all("ours", "pretrained")
    every, Linear = TF.build, linear()

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):          # whatever decoder a frozen caller names, this arm has its own
        m = every(source, "upernet", levels, seed, pretrained)
        torch.manual_seed(seed)
        m.levels = torch.nn.ModuleDict({f"L{k}": Linear(C.CLASSES["mm5b"][k - 1]) for k in levels})
        return m
    TF.build = build
    TF.run_name = lambda a: NAME.format(a.lr, a.seed) + ("_smoke" if a.smoke else "")
    return TF


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def selection(d: dict) -> tuple:
    """A run's score on the selection crops at its best-scoring save: the mean over the levels, and L3's."""
    q = d["miou"][str(d["top"])]
    return float(np.mean(list(q.values()))), q["L3"]


def upernet() -> tuple:
    """O's selection scores, the means of its two seeds."""
    return tuple(np.mean([selection(json.loads((FIRST / "runs" / n / "done.json").read_text())) for n in UPER], 0).tolist())


def rule(done: dict, o: tuple, search: bool, margin: float = S.MARGIN) -> dict:
    """{(rate, seed): (selection score, L3's)} -> the next run, or the choice. O's rate at both seeds. Near O (o) on the selection crops, in the mean
    over the levels and at L3, a better rate could only make UPerNet's part smaller, and none is searched. Otherwise O's own rule searches it; where
    that is not allowed the arm ends unread."""
    for s in (42, 43):
        if (RATE, s) not in done:
            return {"run": (RATE, s)}
    gap = [o[k] - (done[RATE, 42][k] + done[RATE, 43][k]) / 2 for k in (0, 1)]
    seen = {"below_O_on_selection": dict(zip(("mean over the levels", "L3"), gap))}
    if gap[0] > margin or gap[1] > S.BAR:
        return S.decide(done, True, margin=margin) | {"searched": True} | seen if search else {"search_needed": True} | seen
    seeds = [42, 43]
    if abs(done[RATE, 42][1] - done[RATE, 43][1]) > S.THIRD:
        if (RATE, 44) not in done:
            return {"run": (RATE, 44), "why": "the two seeds are more than 3 points apart at L3"}
        seeds.append(44)
    return {"choice": RATE, "seeds": seeds, "tried": [RATE], "searched": False} | seen


def state(**kw) -> dict:
    return rule(S.finished("ours", "linear"), upernet(), (S.OUT / SEARCH).exists(), **kw)


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit("the arm is not finished")
    return [NAME.format(r["choice"], s) for s in r["seeds"]]


def cmd_arm(a) -> int:
    r = state()
    print(f"--lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r | {"runs": chosen()}) if "choice" in r else "SEARCH NEEDED " + json.dumps(r))
    return 0


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
        r = state()
        if (a.lr, a.seed) != tuple(r.get("run", ())) and not (S.OUT / "runs" / NAME.format(a.lr, a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    TF = swap()
    return TF.cmd_train(argparse.Namespace(cmd="train", way="frozen" if a.frozen else "all", decoder="linear", lr=a.lr, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3],
                                           smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net="ours", start="linear", added_by=CODE))


def cmd_cost(a) -> int:
    S.swap = swap
    rc = S.cmd_cost(argparse.Namespace(net="ours", start="pretrained", expect_gpu=a.expect_gpu))
    f = S.OUT / f"cost_ours_{a.expect_gpu.replace(' ', '')}.json"
    r = json.loads(f.read_text())
    f.write_text(json.dumps(r | {"loop_code_sha256": r["code_sha256"], "code_sha256": CODE}, indent=1))
    return rc


def cmd_predict(a) -> int:
    gated()
    if a.run not in chosen():
        raise SystemExit("test maps are written for the chosen runs of the finished arm only")
    swap()
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


# ----------------------------------------------------------------------------------------------------------- the counts
def cells(q, by: int = 0) -> np.ndarray:
    """One class per 16 x 16 pixels, a token's 160 m: its most frequent one, the lower number on a tie. `by` moves the cells, for the control."""
    q = np.roll(np.asarray(q), (-by, -by), (0, 1))
    c = np.arange(196).reshape(14, 14).repeat(16, 0).repeat(16, 1)
    top = np.bincount((c * 32 + q).ravel(), minlength=196 * 32).reshape(196, 32).argmax(1)
    return np.roll(top[c].astype(np.uint8), (by, by), (0, 1))


def cmd_count(a) -> int:
    """This arm's counts by the frozen reader; every arm's once more with one class per cell; where L3 is wrong, the contradictions (Section 21)."""
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    R = RD.R
    runs = chosen()
    for n in runs:
        for save in SAVES:
            S.cmd_count(argparse.Namespace(who=f"{n}@{save}"))
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, sig = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.derangement(len(v), 0)
    who = [(f"{n}@{s}", S.OUT) for n in runs for s in SAVES] + [(f"{n}@{s}", FIRST) for n in UPER for s in SAVES] + [(o, S.BASE) for o in RD.OURS]
    (S.OUT / "cells").mkdir(exist_ok=True)
    for n, folder in who:
        f = S.OUT / "cells" / f"{n}.npz"
        if f.exists() and str(np.load(f)["code"]) == CODE:
            continue
        m = AW.at(folder, RD.ways, n)["alone"]
        filled, bad = RD.cached(lambda i: tuple(cells(q) for q in m(i))), np.zeros((len(names), 4))
        z = RD.tally(filled, truth, scene, len(names), sig)
        for i in range(len(v)):                                                       # Section 21's counts: a level wrong, L3 wrong, and contradicting among each
            w, x, w3 = AW.masks(filled(i), np.asarray(truth[i]))
            bad[scene[i]] += (w.sum(), (w & x).sum(), w3.sum(), (w3 & x).sum())
        np.savez(f, code=CODE, bad=bad, **z)
        print("cells", n, flush=True)
    AW.BASE = S.BASE
    return AW.cmd_count(argparse.Namespace(o=runs[:2], folder=S.OUT, out=S.OUT / "among_wrong"))


# --------------------------------------------------------------------------------------------------------- the words
UPERNET = {"higher": "Under this recipe, our decoder scores higher at L3 with UPerNet decoders on four of its layers than with one linear layer per level on the last",
           "lower": "Under this recipe, our decoder scores higher at L3 with one linear layer per level on its last layer than with UPerNet decoders on four",
           "within the bar": "Under this recipe, UPerNet decoders on four layers change our decoder's L3 score by less than 3 points against one linear layer per level on the last",
           "not found": "Under this recipe, we did not find a difference at L3 between UPerNet decoders on four layers and one linear layer per level on the last, and one of 3 points or more is not ruled out"}
_L = "With one linear layer per level on its last layer, trained the way TerraMind was, our decoder scores "
REST = {"higher": _L + "higher at L3 than with our own way", "lower": _L + "lower at L3 than with our own way", "within the bar": _L + "within 3 points of our own way at L3",
        "not found": "We did not find a difference at L3 between our decoder with one linear layer per level, trained the way TerraMind was, and our own way, and one of 3 points or more is not ruled out"}
BOTH = {"rest": "A lead over our own way is there without UPerNet: it clears the bar with one linear layer on the last layer",
        "both": "Both parts clear the bar: some of the lead comes with UPerNet, and some is there without it",
        "upernet": "Only UPerNet's part clears the bar: with one linear layer on the last layer the lead over our own way does not clear it",
        "below": "Only UPerNet's part is a gain: with one linear layer on the last layer our decoder scores below our own way",
        "neither": "Neither part alone is shown to account for the lead"}
RATED = "the rate of the arm with linear layers was not searched"
CROSS = "the linear layers ran on the TITAN V and our own way on A100s, so the difference also includes any effect of the card"
aside = lambda *x: f" ({'; '.join(q for q in x if q)})" if any(x) else ""
GRID = {"higher": "The lead also clears the bar with one class per 160 m cell in both maps, so it is not only detail finer than 160 m",
        "within the bar": "With one class per 160 m cell in both maps, the two are within 3 points of each other",
        "else": "With one class per 160 m cell in both maps, the lead no longer clears the bar"}
DROP = {True: "; detail finer than 160 m is part of the lead: {}", False: "; that detail finer than 160 m is part of the lead is not shown: {}"}
points = lambda c: f"{c['difference']:+.1f} points [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]"
PAIRS = {"UPerNet minus the linear layers": ("all", "lin"), "the linear layers minus our own way": ("lin", "own"), "UPerNet minus our own way": ("all", "own")}
OFF = "no finding (the interval is off 0, but within a seed gap)"
HEADS = {"fewer": "Our network's three parallel heads contradict each other less as linear layers than as UPerNet decoders", "more": "Our network's three parallel heads contradict each other more as linear layers than as UPerNet decoders",
         "no difference found": "We found no difference between linear layers and UPerNet decoders in how often our network's three parallel heads contradict each other", OFF: f"Linear layers against UPerNet decoders, contradictions of our network's three parallel heads: {OFF}"}
ONE, VOTE = ("one coarse-to-fine sequence", ""), ("our vote of 8 sequences", ", and the vote draws 8 samples where the heads make one pass")
STILL = ". The two were also trained differently{}"
WRITE = {"fewer": "{} contradicts itself less than three linear layers on our network" + STILL, "more": "{} contradicts itself more than three linear layers on our network" + STILL,
         "no difference found": "We found no difference in contradictions between {} and three linear layers on our network" + STILL, OFF: f"{{}} against three linear layers on our network, contradictions: {OFF}"}
first_up = lambda t: t[0].upper() + t[1:]


def parts(D: dict) -> str:
    """Both parts in points, then which of them clears the bar."""
    a, b, t = (D[n]["miou3"] for n in PAIRS)
    x, y = S.size(a), S.size(b)
    k = {(True, "higher"): "both", (True, "lower"): "below", (False, "higher"): "rest"}.get((x == "higher", y), "upernet" if x == "higher" else "neither")
    head = "" if S.size(t) == "higher" else "UPerNet's lead over our own way does not clear the bar here, so the parts have no whole to explain. "
    return head + f"Of {t['difference']:+.1f} points at L3 over our own way, {a['difference']:+.1f} are UPerNet's part and {b['difference']:+.1f} the rest. " + BOTH[k]


def filling(m: dict, c: dict) -> dict:
    """What an arm loses at L3 when each 160 m cell is filled with one class: its score as drawn minus its score in cells, seed by seed."""
    a, b = m["miou3"], c["miou3"]
    return {"x": {"point": a["point"] - b["point"], "reps": a["reps"] - b["reps"], "seeds": [p - q for p, q in zip(a["seeds"], b["seeds"])]}}


def detail(plain: dict, cell: dict, drop: dict) -> str:
    """One class per 160 m cell in both maps; said only where UPerNet's part clears the bar as drawn. The drop is tested, not read off the words."""
    if S.size(plain) != "higher":
        return ""
    w = S.size(cell)
    return GRID[w if w in ("higher", "within the bar") else "else"] + DROP[drop["ci"][0] > 0 and drop["over_gaps"]].format(points(drop))


def two_saves(best: str, low: str) -> str:
    """detail()'s sentence for both saves; it may stand at one of them only."""
    if best and low:
        return S.both(best, low)
    no = "UPerNet's part does not clear the bar as drawn"
    return f"{best} (best-scoring save; at the lowest-loss save {no})" if best else f"{low} (lowest-loss save; at the best-scoring save {no})" if low else ""


def one_save(m: dict, cell: dict, RD, searched: bool) -> dict:
    """m, cell: arm -> terramind_ft_read.mean's, on the maps as drawn and with one class per cell. Differences and words at one save."""
    D = {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, (x, y) in PAIRS.items()}
    C = {n: RD.compare(cell[x], cell[y], "miou3") for n, (x, y) in PAIRS.items()}
    a, b, _ = PAIRS
    drop, note = RD.compare(filling(m["all"], cell["all"]), filling(m["lin"], cell["lin"]), "x"), "" if searched else RATED
    fine = detail(D[a]["miou3"], C[a], drop)
    one, own = aside(note), aside(note, CROSS)                                        # against O, and against our own way
    w = {"UPerNet or a linear layer": S.say(UPERNET, D[a]["miou3"]) + one, "the rest": S.say(REST, D[b]["miou3"]) + own, "both parts": parts(D) + own, "detail finer than 160 m": fine and fine + one,
         "levels fit the tree, UPerNet against the linear layers": S.fits_tree(D[a]["agree"], RD) + one, "levels fit the tree, the linear layers against our separate maps": S.fits_tree(D[b]["agree"], RD) + own}
    return {"differences": D, "one_class_per_cell": C, "the_lead_as_drawn_minus_in_cells": drop, "words": w}


def contradictions(W, sv: str, runs: list, searched: bool) -> dict:
    """Of the pixels where L3 is wrong, the share whose levels contradict the tree: the linear layers against UPerNet, our sequences against them."""
    import terramind_ft_among_wrong as AW
    z = {k: dict(np.load(f)) for k, f in (("lin", S.OUT / "among_wrong" / "among_wrong.npz"), ("all", FIRST / "among_wrong.npz"))}
    for k, r in (("lin", runs[:2]), ("all", list(UPER))):
        if str(z[k]["code"]) != AW.CODE or z[k]["o"].tolist() != r:
            raise SystemExit("the read is invalid: contradictions counted by another version or for other runs")
    name = {"lin": dict(zip(AW.SEEDS, runs)), "all": dict(zip(AW.SEEDS, UPER))}
    bad = {k: {s: np.load(S.OUT / "cells" / f"{name[k][s]}@{sv}.npz")["bad"] for s in AW.SEEDS} for k in name}
    own = lambda x: AW.averaged(lambda s: [(z[x][f"O|{sv}|{s}"][:, 3], z[x][f"O|{sv}|{s}"][:, 2])], W)
    filled = lambda x: AW.averaged(lambda s: [(bad[x][s][:, 3], bad[x][s][:, 2])], W)
    wrong = lambda x: float(np.mean([z[x][f"O|{sv}|{s}"][:, 0].sum() for s in AW.SEEDS]))
    c, note = AW.compared(z["lin"], sv, W), "" if searched else RATED
    out = {"heads": (AW.RD.compare(own("lin"), own("all"), "x"), (wrong("lin"), wrong("all"))), "seq": (c["seq_L3"], c["wrong"]["seq"]), "vote": (c["vote_L3"], c["wrong"]["vote"])}
    say = {"heads": lambda w: HEADS[w], "seq": lambda w: first_up(WRITE[w].format(*ONE)), "vote": lambda w: first_up(WRITE[w].format(*VOTE))}
    out = {k: {"words": say[k](AW.word(x)) + AW.noted(x, w) + aside(note, k != "heads" and CROSS), "difference": x, "size": AW.size(x)} for k, (x, w) in out.items()}
    x = AW.RD.compare(filled("lin"), filled("all"), "x")
    return out | {"heads, one class per 160 m cell in both maps": {"difference": x, "size": AW.size(x)}}


# --------------------------------------------------------------------------------------------------------- the read
def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_read as RD
    q, lin = state(), chosen()
    done = {n: json.loads((f / "runs" / n / "done.json").read_text()) for n, f in [(n, S.OUT) for n in lin] + [(n, FIRST) for n in UPER]}
    ref = {s: json.loads((S.BASE / "runs" / S.STORED.format(s) / "done.json").read_text()) for s in (42, 43, 44)}
    bad = [n for n, d in done.items() if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or "TITAN V" not in d["gpu"]]
    bad += [n for n in lin if (done[n]["cfg"]["decoder"], done[n]["cfg"]["added_by"]) != ("linear", CODE) and not a.stand_in]
    if bad or ref[42]["views"] == ref[43]["views"]:
        raise SystemExit(f"the read is invalid: other crops, another loop, another card or other decoders: {bad}")
    W = RD.R.boot_weights(RD.SCENES)

    def stats(who: str, f: Path, way: str = "alone") -> dict:
        RD.COUNTS = f / "counts"
        return RD.stats(RD.load(who, way), W)

    def cell(who: str) -> dict:
        z = dict(np.load(S.OUT / "cells" / f"{who}.npz"))
        z.pop("bad")
        if str(z.pop("code")) != CODE:
            raise SystemExit(f"{who}, one class per cell: counted by another version")
        return RD.stats(z, W)
    arms, out, con = {"lin": (lin, S.OUT), "all": (list(UPER), FIRST)}, {}, {}
    for sv in SAVES:
        st = {k: [stats(f"{n}@{sv}", f) for n in ns] for k, (ns, f) in arms.items()}
        wrong = {n: stats(f"{n}@{sv}", f, "wrong")["miou3"][0] / max(x["miou3"][0], 1e-9) for k, (ns, f) in arms.items() for n, x in zip(ns, st[k])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, S.BASE) for o in RD.OURS]), "own_seq": RD.mean([stats(o, S.BASE, "sequence") for o in RD.OURS])}
        c = {k: RD.mean([cell(f"{n}@{sv}") for n in ns]) for k, (ns, _) in arms.items()} | {"own": RD.mean([cell(o) for o in RD.OURS])}
        out[sv] = one_save(m, c, RD, q["searched"]) | {"seeds": {k: {x: v[x]["seeds"] for x in S.KEYS} for k, v in m.items()}, "cell_seeds": {k: {x: v[x]["seeds"] for x in S.KEYS} for k, v in c.items()}, "another_crop_share": wrong}
        out[sv]["free"] = {w: {k: {x: y["seeds"] for x, y in RD.mean([stats(n if k == "own" else f"{n}@{sv}", f, w) for n in ns]).items() if x in S.KEYS}
                               for k, (ns, f) in (arms | {"own": (list(RD.OURS), S.BASE)}).items()} for w in ("tree", "path")}
        con[sv] = contradictions(W, sv, lin, q["searched"])
    words = {k: (two_saves if k.startswith("detail") else S.both)(x, out["loss"]["words"][k]) for k, x in out["score"]["words"].items()}
    words |= {f"contradictions where L3 is wrong, {t}": S.both(con["score"][k]["words"], con["loss"][k]["words"]) for k, t in (("heads", "linear layers against UPerNet"), ("seq", "one sequence against the linear layers"), ("vote", "the vote of 8 against the linear layers"))}
    words = {k: x for k, x in words.items() if x}
    if len(lin) > 2:
        words["seeds"] = "The scores with linear layers use three seeds, the contradictions two (42 and 43)"
    TF.put(S.OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {"lin": lin, "all": list(UPER)}, "words": words, "rate": q, "saves": out, "contradictions": con, "stand_in": a.stand_in})
    name = lambda s: "Best-scoring" if s == "score" else "Lowest-loss"
    f1 = lambda c: f"{c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], largest seed gap {c['largest_seed_gap']:.1f}"
    md = [f"# One linear layer per level against UPerNet, on our decoder ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += S.beside(out, tuple(PAIRS)) + [f"- *L3 with one class per 160 m cell in both maps, {n}:* " + "; ".join(f"{name(s).lower()} save: {f1(out[s]['one_class_per_cell'][n])}" for s in SAVES) for n in PAIRS]
    md += ["- *UPerNet's part at L3 as drawn, minus the same in cells:* " + "; ".join(f"{name(s).lower()} save: {f1(out[s]['the_lead_as_drawn_minus_in_cells'])}" for s in SAVES)]
    md += [f"- *contradictions where L3 is wrong, {k}, {name(s).lower()} save:* {con[s][k]['size']}" for k in con["score"] for s in SAVES]
    md += [f"- *rate:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}, " + ("searched" if q["searched"] else "not searched") + "; on the selection crops the two seeds at 1e-4 read below UPerNet by " + " and ".join(f"{x:.1f} points ({k})" for k, x in q["below_O_on_selection"].items()),
           "- *cards:* both arms with maps drawn directly on the TITAN V; our own way was trained and wrote its tokens on A100s, and its maps are decoded alike on either workstation card", S.HEAD_TEST]
    title = {"all": "O, three UPerNet decoders", "lin": "O_lin, three linear layers", "own": "S, our own way, each level alone", "own_seq": "S, our own way, coarse to fine, the vote of 8"}
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for sv, r in out.items():
        md += ["", f"## {name(sv)} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += [f"| {title[k]} | {row(r['seeds'][k])} |" for k in title] + [f"| {title[k]}, one class per 160 m cell | {row(s)} |" for k, s in r["cell_seeds"].items()]
        md += [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(s)} |" for w, x in r["free"].items() for k, s in x.items()]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (S.OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def b1() -> dict:
    import torch
    o = swap_all("ours", "pretrained").build("tokens", "upernet", (1, 2, 3), 42).eval()
    r = swap_all("ours", "random").build("tokens", "upernet", (1, 2, 3), 42).eval()
    m = swap().build("tokens", "linear").eval()
    x = torch.randint(0, 15360, (2, 14, 14), generator=torch.Generator().manual_seed(0))
    a, b, c = (q.encoder.state_dict() for q in (m, o, r))
    with torch.no_grad():
        f, g, h = (q.encoder(x) for q in (m, o, r))
    same = lambda p, q: all(torch.equal(s, t) for s, t in zip(p, q))
    n = sum(p.numel() for p in m.levels.parameters())
    return {"ok": set(a) == set(b) and len(a) == 263 and all(torch.equal(a[k], b[k]) for k in a) and same(f, g) and n == 577 * 34 and len(m.levels.state_dict()) == 6,
            "ctrl": not same(f, h) and not torch.equal(a["embed_tokens.weight"], c["embed_tokens.weight"]), "weights in the linear layers": n, "in O's decoders": sum(p.numel() for p in o.levels.parameters())}


def b2() -> dict:
    import torch
    o, m = swap_all("ours", "pretrained").build("tokens", "upernet").eval(), swap().build("tokens", "linear").eval()
    x = torch.randint(0, 15360, (1, 14, 14), generator=torch.Generator().manual_seed(0))
    r, c = 5, 9
    ok, ctrl = [], []
    with torch.no_grad():
        f = m.encoder(x)
        others = [q + (i != 11) * torch.randn_like(q) for i, q in enumerate(f)]
        one = [q.clone() for q in f]
        one[11][:, r * 14 + c] += 5.0
        for k in m.levels:
            p, u = m.levels[k], o.levels[k]
            d = (p.cells(one) - p.cells(f)).abs().amax((0, 1)) > 0
            ok += [torch.equal(p(others, (224, 224)), p(f, (224, 224))), bool(d[r, c]) and int(d.sum()) == 1]
            v = (u(one, (224, 224)) - u(f, (224, 224))).abs().amax((0, 1))
            v[16 * r:16 * r + 16, 16 * c:16 * c + 16] = 0
            ctrl += [not torch.equal(u(others, (224, 224)), u(f, (224, 224))), float(v.max()) > 0]
            grid_ = u.reshape(u.select(f))[-1]                                         # terratorch's own way from tokens to cells, as O uses it
            ok.append(torch.equal(p.head(grid_), p.cells(f)))
            ctrl.append(not torch.equal(p.head(grid_.transpose(2, 3)), p.cells(f)))
    return {"ok": all(ok) and len(ok) == 9, "ctrl": all(ctrl) and len(ctrl) == 9}


def b4() -> dict:
    def play(f, search, **kw):
        done, order = {}, []
        for _ in range(14):
            r = rule(done, (54.9, 33.9), search, **kw)
            if "run" not in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no end")
    hill = lambda top, at, l3=33.0, s43=0.0: lambda lr, s: (at - 4 * abs(math.log(lr / top) / math.log(5)), l3 + (s43 if s == 43 else 0))
    near, on = play(hill(1e-4, 53.0), True)
    apart, oa = play(hill(1e-4, 53.0, 32.0, 3.5), True)
    low, ol = play(hill(1e-4, 45.0), False)
    third, ot = play(hill(1e-4, 53.0, 30.5), False)                                   # near in the mean over the levels, 3.4 points behind at L3
    third_on, oto = play(hill(1e-4, 53.0, 30.5), True)
    found, of = play(hill(5e-4, 50.0), True)
    end, oe = play(hill(2.5e-3, 50.0), True)
    just, _ = play(hill(1e-4, 54.9 - 2.6, 31.0), False)
    lost, _ = play(lambda lr, s: (0.0, 0.0), False)
    other, _ = play(hill(1e-4, 53.0), True, margin=1.0)
    two = [(1e-4, 42), (1e-4, 43)]
    ok = {"near": (near["choice"], near["seeds"], near["searched"], on) == (RATE, [42, 43], False, two), "a third seed": (apart["seeds"], oa[-1]) == ([42, 43, 44], (1e-4, 44)),
          "needed, not allowed": all(r.get("search_needed") and "choice" not in r and q == two for r, q in ((low, ol), (third, ot))) and lost.get("search_needed") is True,
          "L3 alone": third_on["searched"] and len(oto) > 2 and round(third["below_O_on_selection"]["L3"], 6) == 3.4, "found": (found["choice"], found["searched"], of[2:4]) == (5e-4, True, [(2e-5, 42), (5e-4, 42)]) and (5e-4, 43) in of,
          "an end": end["choice"] == 2.5e-3 and end["at_an_end"] and (2.5e-3, 42) in oe, "just near": just["choice"] == RATE and not just["searched"]}
    return {"ok": all(ok.values()), "ctrl": other["searched"], "failed": [k for k, v in ok.items() if not v], "runs": [len(q) for q in (on, oa, ol, oto, of, oe)], "O on the selection crops": upernet()}


def b5() -> dict:
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.8, n) for k in ("all", "lin", "own")}

    def arm(k, l3, gap=0.4, agree=0.9, wide=1.0):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], wide) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}

    def play(o, li, s=23.6, co=None, cl=None, searched=False, **kw):
        m = {"all": arm("all", o, agree=0.95, **kw), "lin": arm("lin", li, agree=0.95, **kw), "own": arm("own", s, agree=0.80)}
        c = {"all": arm("all", co or o, **kw), "lin": arm("lin", cl or li, **kw), "own": arm("own", s)}
        return list(one_save(m, c, RD, searched)["words"].values())
    seed = ", but within a seed gap: not a finding"
    got = {"no need of UPerNet": play(33.5, 33.2), "UPerNet does the work": play(33.5, 24.0, co=31.0, cl=24.0), "half and half": play(33.5, 28.5, co=29.2, cl=28.9), "below our way": play(33.5, 18.0, co=20.0, cl=18.0),
           "neither alone": play(33.5, 28.5, gap=6.0), "the linear layers ahead": play(33.5, 38.0), "wide": play(33.5, 33.0, wide=4.0), "searched": play(33.5, 24.0, searched=True), "no whole": play(24.0, 23.8)}
    want = {"no need of UPerNet": (UPERNET["within the bar"], REST["higher"], "rest", ""), "UPerNet does the work": (UPERNET["higher"], REST["within the bar"], "upernet", GRID["higher"] + DROP[True].format("+2.5 points [+2.5, +2.5]")),
            "half and half": (UPERNET["higher"], REST["higher"], "both", GRID["within the bar"] + DROP[True].format("+4.7 points [+4.7, +4.7]")), "below our way": (UPERNET["higher"], REST["lower"], "below", GRID["else"] + DROP[True].format("+13.5 points [+13.5, +13.5]")),
            "neither alone": (UPERNET["higher"] + seed, REST["higher"] + seed, "neither", ""), "the linear layers ahead": (UPERNET["lower"], REST["higher"], "rest", ""),
            "wide": (UPERNET["not found"], REST["higher"], "rest", ""), "searched": (UPERNET["higher"], REST["within the bar"], "upernet", GRID["higher"] + DROP[False].format("+0.0 points [+0.0, +0.0]")), "no whole": (UPERNET["within the bar"], REST["within the bar"], "neither", "")}
    n_, o_ = (lambda k: "" if k == "searched" else f" ({RATED})"), (lambda k: f" ({CROSS})" if k == "searched" else f" ({RATED}; {CROSS})")
    ok = {k: got[k][0] == w[0] + n_(k) and got[k][1] == w[1] + o_(k) and got[k][2].endswith(BOTH[w[2]] + o_(k)) and got[k][3] == (w[3] and w[3] + n_(k)) for k, w in want.items()}
    ok["no whole is said"] = all(g[2].startswith("UPerNet's lead over our own way does not") == (k == "no whole") for k, g in got.items())
    ok["the parts add up"] = "Of +9.9 points at L3 over our own way, +0.3 are UPerNet's part and +9.6 the rest" in got["no need of UPerNet"][2]
    ok["agreement"] = got["half and half"][4:] == [f"as consistent ({RATED})", f"more consistent ({RATED}; {CROSS})"] and got["searched"][4:] == ["as consistent", f"more consistent ({CROSS})"]
    ok["detail at two saves"] = (two_saves("", ""), two_saves("a", "a")) == ("", "a") and two_saves("a", "").startswith("a (best-scoring save; at the lowest-loss save UPerNet's part does not") \
        and two_saves("", "b").startswith("b (lowest-loss save; at the best-scoring save UPerNet's part does not") and two_saves("a", "b").startswith("a (best-scoring save). At the lowest-loss save: b")
    texts = [*UPERNET.values(), *REST.values(), *BOTH.values(), *GRID.values(), *DROP.values(), *HEADS.values(), *(x.format(*w) for x in WRITE.values() for w in (ONE, VOTE))]
    ok["all sentences differ"] = len(set(texts)) == len(texts) == 4 + 4 + 5 + 3 + 2 + 4 + 8
    ok["no sentence claims more than its reading"] = all((" less" in t) == (w == "fewer") and (" more" in t) == (w == "more") for T in (HEADS, WRITE) for w, t in T.items())

    def true(d, lo, hi, gap, T):
        """A sentence's own conditions, asked of the numbers it was given."""
        t = S.say(T, {"difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap})
        far = max(abs(lo), abs(hi)) >= 3 or gap >= 3
        if t in (T["not found"], T["within the bar"]):
            return lo <= 0 <= hi and far == (t == T["not found"])
        return not lo <= 0 <= hi and t.startswith(T["higher" if d > 0 else "lower"]) and ("not a finding" in t) == (abs(d) < 3 or abs(d) <= gap)
    y = np.random.default_rng(1)
    draw = [(d, d - a, d + b, g) for d, a, b, g in zip(y.normal(0, 4, 4000), y.exponential(2.5, 4000), y.exponential(2.5, 4000), y.exponential(1.5, 4000))]
    ok["4,000 random intervals, every sentence true"] = all(true(*q, T) for q in draw for T in (UPERNET, REST))
    c = lambda d, lo, hi, g: {"difference": d, "ci": [lo, hi], "largest_seed_gap": g, "over_gaps": abs(d) > g}

    def together(p, q):
        """The sentence on both parts, asked of the two parts it was given."""
        t, up, on, un = parts({k: {"miou3": v} for k, v in zip(PAIRS, (p, q, c(p["difference"] + q["difference"], 5, 12, 0.5)))}), S.size(p) == "higher", S.size(q) == "higher", S.size(q) == "lower"
        return t.endswith(BOTH["both"]) == (up and on) and t.endswith(BOTH["rest"]) == (on and not up) and t.endswith(BOTH["below"]) == (up and un) and t.endswith(BOTH["upernet"]) == (up and not on and not un) and t.endswith(BOTH["neither"]) == (not up and not on)
    ok["both parts, 2,000 random pairs"] = all(together(c(*p), c(*q)) for p, q in zip(draw[:2000], draw[2000:]))

    def honest(p, q, r):
        """The sentence on 160 m cells, asked of the lead as drawn, the lead in cells and the drop it was given."""
        s_, clears = detail(p, q, r), S.size(p) == "higher"
        return (s_ == "") == (not clears) and (not clears or (("also clears" in s_) == (S.size(q) == "higher") and ("within 3 points" in s_) == (S.size(q) == "within the bar") and ("is not shown" in s_) == (not (r["ci"][0] > 0 and r["over_gaps"]))))
    ok["cells, 1,300 random triples"] = all(honest(c(*draw[3 * i]), c(*draw[3 * i + 1]), c(*draw[3 * i + 2])) for i in range(1300)) and sum(S.size(c(*q)) == "higher" for q in draw[::3]) > 100
    return {"ok": all(ok.values()), "ctrl": got["no need of UPerNet"][:3] != got["UPerNet does the work"][:3] and BOTH["upernet"] not in got["half and half"][2], "failed": [k for k, v in ok.items() if not v], "got": got["half and half"]}


def tiny(tag: str, *args, resume: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder. With the weights that moved."""
    import shutil
    import subprocess
    import torch
    d = S.OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT")
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if tag in ("whole", "frozen"):
        m0 = swap().build("tokens", "linear", (1, 2, 3), 42).state_dict()
        m1 = torch.load(p.parent / "last.pt", map_location="cpu", weights_only=False)["model"]
        r["moved"] = {k: [sum(not torch.equal(m0[n], m1[n]) for n in m0 if n.startswith(k)), sum(n.startswith(k) for n in m0)] for k in ("encoder.", "levels.")}
        r["same_names"] = set(m0) == set(m1)
    shutil.rmtree(d)
    return r


def b3_b6() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    base = ("--lr", "1e-4", "--seed")
    jobs = {"whole": ((*base, "42"), False), "resumed": ((*base, "42"), True), "other_seed": ((*base, "43"), False), "frozen": ((*base, "42", "--frozen"), False)}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        x = {k: v.result() for k, v in {k: ex.submit(tiny, k, *g, resume=r) for k, (g, r) in jobs.items()}.items()}
    a, f, h = x["whole"]["moved"], x["frozen"]["moved"], {k: v["last_weights_sha256"] for k, v in x.items()}
    three = {"ok": x["whole"]["same_names"] and a == {"encoder.": [263, 263], "levels.": [6, 6]}, "ctrl": f == {"encoder.": [0, 263], "levels.": [6, 6]}, "moved, of": a, "frozen": f}
    fine = all(not v["diverged"] and math.isfinite(v["best"]["ce"]) for v in x.values())
    return three, {"ok": h["whole"] == h["resumed"] and fine, "ctrl": h["other_seed"] != h["whole"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())}


def b7() -> dict:
    import tempfile
    keep, got = S.OUT, {}

    def ask(run: str):
        try:
            return run in chosen()
        except SystemExit:
            return "stops"
    even, behind = lambda v: (v, v, v), (65, 65, 29)                                    # near in the mean, 4.9 points behind at L3
    low = [(1e-4, 42, even(45)), (1e-4, 43, even(45))]
    cases = {"one run short": [(1e-4, 42, even(53))], "finished": [(1e-4, 42, even(53)), (1e-4, 43, even(53))], "a search needed, not allowed": low, "L3 behind, not allowed": [(1e-4, 42, behind), (1e-4, 43, behind)], "a search under way": low,
             "searched": low + [(2e-5, 42, even(40)), (5e-4, 42, even(49)), (2.5e-3, 42, even(41)), (5e-4, 43, even(49))]}
    try:
        for case, runs in cases.items():
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                for lr, s, v in runs:
                    d = S.OUT / "runs" / NAME.format(lr, s)
                    d.mkdir(parents=True)
                    (d / "done.json").write_text(json.dumps({"run": d.name, "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": dict(zip(("L1", "L2", "L3"), v))}}))
                if case in ("a search under way", "searched"):
                    (S.OUT / SEARCH).write_text("")
                got[case] = [ask(n) for n in (NAME.format(1e-4, 42), NAME.format(1e-4, 43), NAME.format(5e-4, 42), UPER[0])]
    finally:
        S.OUT = keep
    want = dict.fromkeys(cases, ["stops"] * 4) | {"finished": [True, True, False, False], "searched": [False, False, True, False]}
    return {"ok": got == want, "ctrl": got["one run short"] != got["finished"] and got["a search under way"] != got["searched"], "got": got}


def b8() -> dict:
    z = np.random.default_rng(0)
    flat = z.integers(1, 19, (14, 14)).astype(np.uint8).repeat(16, 0).repeat(16, 1)
    q = flat.copy()
    for r in range(14):                                                               # up to 7 rows of 16 in every cell get another class: 112 of 256 pixels
        for c in range(14):
            k = int(z.integers(0, 8))
            q[16 * r:16 * r + k, 16 * c:16 * c + 16] = z.integers(1, 19)
    tie = np.full((224, 224), 7, np.uint8)
    tie[:, ::2] = 3
    ok = {"flat stays": np.array_equal(cells(flat), flat), "borders go": np.array_equal(cells(q), flat) and not np.array_equal(q, flat), "a tie takes the lower": bool((cells(tie) == 3).all()), "type": cells(q).dtype == np.uint8}
    return {"ok": all(ok.values()), "ctrl": not np.array_equal(cells(flat, 8), flat), **ok}


def cmd_gate(a) -> int:
    import time
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = S.OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G = {"B1": b1, "B2": b2, "B4": b4, "B5": b5, "B7": b7, "B8": b8, "B3,B6": b3_b6}
    for k in a.only.split("+") if a.only else G:
        t = time.time()
        r = G[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=str))
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in G for q in k.split(",") if not (res.get(q, {}).get("ok") and res[q].get("ctrl"))]
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "cost", "arm", "train", "predict", "count", "read")}
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="", help="B1+B2, ... (B3 and B6 are one: B3,B6)")
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--frozen", action="store_true", help="B3's control only: our decoder frozen")
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    for n in ("count", "read"):
        p[n].add_argument("--stand-in", action="store_true", help="a rehearsal with stored runs; into a folder of its own")
    a = ap.parse_args()
    if a.cmd == "train" and a.frozen and not a.smoke:
        raise SystemExit("a frozen decoder is a control of the checks, not a run")
    return {"gate": cmd_gate, "cost": cmd_cost, "arm": cmd_arm, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
