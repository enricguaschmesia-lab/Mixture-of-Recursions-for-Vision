#!/usr/bin/env python
"""Paper C, C16.TO: the read of our pretrained decoder in TerraMind-B's place on the four tasks, and its sentences. `mor` env, CPU.

The rule is in docs/plans/paper_c_c16_scaling.md, "C16.TO". Training and choice live in terramind_four_ours.py; this file trains nothing and chooses nothing, so a
changed sentence cannot void a run. Three numbers a task, each a Welch 95% interval over the seeds of the chosen runs at their lowest-loss saves:
    N = TK - TO    the two networks, from the same tokens, under one recipe
    W = TO - S     our own way: S is our per-task run under C1.0's recipe
    R = TK - S     the distance on the same tokens, as C16.TK's own read has it; N + W = R
Commands:
    val     what a finished unit says on validation, beside TK's: named as such, and no sentence of the rule
    read    test, once, after TK's own read (its read_test.json), all four tasks at once
    test    O9: every sentence on planted numbers, the worst for us included
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                            # noqa: E402
import terramind_four_ours as O                                               # noqa: E402  first: it points the frozen scripts at this arm's folder

F, K = O.F, O.K
ME = F.sha(__file__)
TASKS, SEEDS, NAME = F.TASKS, F.SEEDS, F.NAME
TK_OUT = Path(os.environ.get("TK_RUNS", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_tok"))      # C16.TK's results: its chosen runs and its read
MAIN, LAST = "lowest_loss", "final"
fmt, side, neg, other, listed = K.fmt, K.side, K.neg, K.other, K.listed
HOLDS = {
    "all": ["every weight trained, against rank-16 adapters on a frozen body",
            "one reading, against many votes",
            "our own recipe was searched for each task, stops on a plateau and keeps its own save, while TerraMind's way is one recipe for all with a rate for each task, so the two see different numbers of examples"],
    "maps": "classes drawn directly, against map tokens that are decoded, with their new rows trained",
    "ben": "a linear head, against written labels",
    "corrected": "our votes are corrected for class frequency",
    "dates": "our own way reads all dates in one sequence, so its map is written with every date in view, while TerraMind's way sends each date through alone and joins the features at the end",
    "told": "our own way is told the dates and TerraMind's way is not",
    "ben_s1": "our own way is told the date and saw S1 in part of its training, while TerraMind's way is told no date and sees no S1"}
CHOSEN_IN = "our own recipe was chosen on validation in macro F1, the rate of TerraMind's way in micro F1"
JOIN = "This difference also holds how S1 and the elevation are joined: TerraMind-B averages their two features, ours are S1's alone, written after the elevation"
CANNOT = ("What this cannot show: the decoders and the weight decay were chosen for TerraMind-B, so part of a lead of TerraMind-B can be the recipe; our network was not pretrained on an input written "
          "twice; the two networks differ in size; and each of these tasks has one level, so this says nothing about consistency.")
JUMPS = 1.5                                                                   # from one validation to the next the loss grows this many times while the training loss falls: a slow overfit is no jump


# ------------------------------------------------------------------------------------------------------- the sentences
def s1(N, name: str) -> str:
    return {1: f"From the same tokens and under one recipe, TerraMind-B scores higher than our pretrained network on {name}, by {fmt(N)}",
         -1: f"From the same tokens and under one recipe, our pretrained network scores higher than TerraMind-B on {name}, by {fmt(neg(N))}",
         0: f"From the same tokens and under one recipe, three seeds do not tell the two networks apart on {name}: {fmt(N)}"}[side(N)] + "."


def s2(W, name: str) -> str:
    return {1: f"On {name} our network scores higher trained TerraMind's way than trained and read our own way, by {fmt(W)}.",
            -1: f"On {name} our network scores higher trained and read our own way than trained TerraMind's way, by {fmt(neg(W))}.",
            0: f"On {name} the seeds do not tell our own way and TerraMind's way apart on our network: {fmt(W)}."}[side(W)]


def s3(N, W, R) -> tuple:
    """(case, sentence): how the distance R on the same tokens splits. Everything is turned so that R lies above 0."""
    r = side(R)
    if r == 0:
        return "R not clear", "On the same tokens TerraMind-B and our specialist are not told apart, so there is nothing to split."
    n, w, R = (x if r == 1 else neg(x) for x in (N, W, R))
    lead = "TerraMind-B" if r == 1 else "our specialist"
    p, ahead = lambda x: f"{x[0]:.2f}", f"by which {lead} is ahead on the same tokens"
    d = f"the {p(R)} points {ahead}"
    whole = lambda x: f"{p(x)} points, {'more than ' if p(x) != p(R) else ''}the whole distance of {p(R)} {ahead}"      # the case is decided unrounded, the words are not to contradict the digits
    a, b = side(n), side(w)
    if a == 1 and b == 1:
        return "both", f"Of {d}, {p(n)} lie between the networks and {p(w)} go with our own way."
    if b == 1 and a == 0:
        rest = f"between the networks no difference was found, and up to {n[2]:.2f} is not ruled out."
        return ("our way", f"Of {d}, {p(w)} go with our own way; {rest}") if w[0] <= R[0] else ("our way, more than all", f"Our own way accounts for {whole(w)}; {rest}")
    if a == 1 and b == 0:
        rest = f"for our own way no difference was found, and up to {w[2]:.2f} is not ruled out."
        return ("networks", f"Of {d}, {p(n)} lie between the networks; {rest}") if n[0] <= R[0] else ("networks, more than all", f"The networks account for {whole(n)}; {rest}")
    if b == 1 and a == -1:
        return "our way, networks take back", f"Our own way accounts for {whole(w)}; the other part takes {-n[0]:.2f} of it back."
    if a == 1 and b == -1:
        return "networks, our way takes back", f"The networks account for {whole(n)}; the other part takes {-w[0]:.2f} of it back."
    return "not split", f"The seeds do not split {d}."


def s4(x, what: str, on: dict) -> str:
    up, down = sum(side(v) == 1 for v in on.values()), sum(side(v) == -1 for v in on.values())
    t = ({1: f"Over the four tasks, from the same tokens and under one recipe, TerraMind-B scores higher than our pretrained network by {fmt(x)} on average",
          -1: f"Over the four tasks, from the same tokens and under one recipe, our pretrained network scores higher than TerraMind-B by {fmt(neg(x))} on average",
          0: f"Over the four tasks, the seeds do not tell the two networks apart on average: {fmt(x)}"} if what == "N" else
         {1: f"Over the four tasks, our network scores higher trained TerraMind's way than trained and read our own way, by {fmt(x)} on average",
          -1: f"Over the four tasks, our network scores higher trained and read our own way than trained TerraMind's way, by {fmt(neg(x))} on average",
          0: f"Over the four tasks, the seeds do not tell our own way and TerraMind's way apart on average: {fmt(x)}"})[side(x)]
    u, v = ("TerraMind-B", "our network") if what == "N" else ("TerraMind's way", "our own way")
    return f"{t}; {u} is clearly ahead on {up} of the 4 tasks and {v} on {down}."


def holds(t: str, avg: str) -> str:
    maps, both = [HOLDS["maps"]] + ([HOLDS["corrected"]] if t in ("pastis", "cloudsen12") else []), {"pastis": ["dates", "told"], "kurosiwo": ["dates"], "ben": ["ben_s1"]}.get(t, [])
    x = HOLDS["all"][:1] + ([HOLDS["ben"]] if t == "ben" else maps) + HOLDS["all"][1:2] + [HOLDS[k] for k in both] + HOLDS["all"][2:] + ([CHOSEN_IN] if t == "ben" and avg == "micro" else [])
    return f"Our own way is compared as a whole, which does not say what part of it matters: {'; '.join(x)}."


def reading(TK: dict, TO: dict, S: dict, form_tk: str = "mean", form_to: str = "mean", avg: str = "micro", ben: dict | None = None, off=(), jumps: dict | None = None) -> dict:
    """TK, TO: {task: {save: [a score a seed]}}; S: {task: {decode: [a score a seed]}} (BEN: headline alone; None if our stored answers were not scored in avg). BEN stands in the
    average that leads, avg. ben: BEN in the other average, {"TK": {save: [...]}, "TO": {save: [...]}, "S": [...] or None}. off: tasks on which C16.T makes no claim against ours.
    jumps: {task: [names of chosen runs whose validation loss jumps]}."""
    w, per, text = F.welch, {}, []
    n_ = lambda a, b, sv: w([(1, a[sv]), (-1, b[sv])])
    for t in TASKS:
        name = f"BEN in {avg} F1" if t == "ben" else NAME[t]
        N, N2 = (n_(TK[t], TO[t], sv) for sv in (MAIN, LAST))
        one = s1(N, name)
        if side(N2) != side(N):
            one = one[:-1] + f"; at the last save the words are others: {fmt(N2)}, {SAYS[side(N2)]}."
        if t == "kurosiwo":
            one += f" {JOIN}" + (f", and how the dates are joined (TerraMind-B's: {K.form_word(form_tk)}; ours: {K.form_word(form_to)})." if form_tk != form_to else ".")
        W, W2, R, R2 = (w([(1, a[t][sv]), (-1, S[t]["headline"])]) for a in (TO, TK) for sv in (MAIN, LAST))
        two, (case, three), (case2, three2) = s2(W, name), s3(N, W, R), s3(N2, W2, R2)
        if side(W2) != side(W):
            two = two[:-1] + f"; at the last save the words are others: {fmt(W2)}, {WAYS[side(W2)]}."
        if (case2, side(R2)) != (case, side(R)):                              # another kind of split, or the same kind with the other one ahead
            three = three[:-1] + f"; at the last save it would read: \"{three2}\""
        alt = {}
        for dec, label in K.DECODES[1:]:
            if dec in S[t]:
                alt[dec] = x = w([(1, TO[t][MAIN]), (-1, S[t][dec])])
                if side(x) != side(W):
                    two = two[:-1] + f"; against our own way {label} ({np.mean(S[t][dec]):.2f}) the words are others: {fmt(x)}, {WAYS[side(x)]}."
        beside = {}
        if t == "ben" and ben:
            o, Nb = other(avg), n_(ben["TK"], ben["TO"], MAIN)
            beside = {"N": Nb}
            add = f"with BEN in {o} F1 TerraMind-B minus our network reads {fmt(Nb)}, {'other words' if side(Nb) != side(N) else 'the same words'}"
            if ben["S"]:
                Wb, Rb = w([(1, ben["TO"][MAIN]), (-1, ben["S"])]), w([(1, ben["TK"][MAIN]), (-1, ben["S"])])
                cb, tb = s3(Nb, Wb, Rb)
                beside |= {"W": Wb, "R": Rb, "case": cb}
                add += f"; TerraMind's way minus our own way reads {fmt(Wb)}, {'other words' if side(Wb) != side(W) else 'the same words'}; the split would {'read: ' + chr(34) + tb + chr(34) if (cb, side(Rb)) != (case, side(R)) else 'be of the same kind, with the same one ahead' if side(R) else 'have nothing to split either'}"
            else:
                add += f"; our stored test answers have not been scored in {o} F1, so our own way does not stand in it"
            three += f" Beside, {add}."
        if t in off:
            two, three = f"No claim: {two}", f"No claim: {three} TerraMind-B alone is more than 3 points under its published score on this task, so the harness may be the reason; the comparison of the two networks stays, since both share the harness."
        if t == "ben" and avg == "macro":
            three += f" {F.NO_MACRO}."
        if jumps and jumps.get(t):
            three += f" The validation loss of {listed(jumps[t])} jumps while its training loss falls."
        text.append(f"{one} {two} {three} ({holds(t, avg)})")
        per[t] = {"N": N, "W": W, "R": R, "case": case, "last_saves": {"N": N2, "W": W2, "R": R2, "case": case2}, "W_by_decode": alt, "in_the_other_average": beside}
        if abs(N[0] + W[0] - R[0]) > 1e-9:
            raise SystemExit(f"{t}: N + W is not R")
    mean = {"N": F.over_tasks([[(1, TK[t][MAIN]), (-1, TO[t][MAIN])] for t in TASKS]), "W": F.over_tasks([[(1, TO[t][MAIN]), (-1, S[t]["headline"])] for t in TASKS])}
    for q in ("N", "W"):
        line = s4(mean[q], q, {t: per[t][q] for t in TASKS})
        text.append(line if q == "N" or not off else f"No claim, because of {listed([NAME[t] for t in off])}: {line}")
    if ben:
        o, at, words = other(avg), lambda who, x, t: (ben[who] if t == "ben" else x[t])[MAIN], lambda x, q: "the same words" if side(x) == side(mean[q]) else "other words"
        x = F.over_tasks([[(1, at("TK", TK, t)), (-1, at("TO", TO, t))] for t in TASKS])
        line = f"These means have BEN in {avg} F1. With BEN in {o} F1 TerraMind-B minus our network reads {fmt(x)} on average, {words(x, 'N')}"
        mean["N with BEN in the other average"] = x
        if ben["S"]:
            y = F.over_tasks([[(1, at("TO", TO, t)), (-1, ben["S"] if t == "ben" else S[t]["headline"])] for t in TASKS])
            line += f"; TerraMind's way minus our own way reads {fmt(y)}, {words(y, 'W')}{', again without a claim' if off else ''}"
            mean["W with BEN in the other average"] = y
        else:
            line += f"; our stored test answers have not been scored in {o} F1, so the mean of our own way stands in {avg} F1 alone"
        text.append(line + ".")
    text += [CANNOT, "Intervals are 95% over the seeds (Welch), both networks at their lowest-loss saves; the last saves and the test samples' intervals stand beside in the record."]
    return {"per_task": per, "means": mean, "ben_score": avg, "no_claim_on_W": list(off), "text": text}


SAYS = {1: "TerraMind-B higher", -1: "our network higher", 0: "not told apart"}
WHOSE = {"TO": "our network's", "TK": "TerraMind-B's"}
WAYS = {1: "TerraMind's way higher", -1: "our own way higher", 0: "not told apart"}


def jumps(d: dict) -> bool:
    """Does the validation loss leap from one validation to the next while the training loss goes on falling?"""
    ups = sorted(int(u) for u in d["val_loss"])
    v, t = ([float(np.mean(list(d[k][str(u)].values()))) for u in ups] for k in ("val_loss", "train_loss"))
    return any(v[i] > JUMPS * v[i - 1] and t[i] <= t[i - 1] for i in range(1, len(ups)))


# ------------------------------------------------------------------------------------------------------- the two reads
def tk_records() -> dict:
    """{(task, rate, seed, form): (folder, record)} of C16.TK's finished runs."""
    out = {}
    for f in sorted((TK_OUT / "runs").glob("*/done.json")):
        d = json.loads(f.read_text())
        if not d["cfg"]["smoke"] and not d["diverged"]:
            c = d["cfg"]
            out[(c["tasks"], c["lr"], c["seed"], c["form"])] = (f.parent, d)
    return out


def cmd_val(a) -> int:
    """Validation only: what each finished run reads at its lowest-loss save, and at its last one, beside TK's. No sentence of the rule is written from it."""
    ours, tk = {tuple(d["cfg"][k] for k in ("tasks", "lr", "seed", "form")): d for _, d in F.records() if not d["diverged"]}, {k: d for k, (_, d) in tk_records().items()}
    lines = ["# C16.TO on VALIDATION: our pretrained network in TerraMind-B's place (TO), beside TerraMind-B from the same tokens (TK)", "",
             "*A reading of validation scores, by which rates and forms were chosen. No statement about the two networks follows from it; that needs the test read.*", "",
             "| Task | Network | Rate | Form | Seed | Lowest-loss save | Last save | Lowest validation loss at | Loss jumps |", "|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        for who, x in (("TO", ours), ("TK", tk)):
            for (q, lr, s, f), d in sorted(x.items()):
                if q == t:
                    lines.append(f"| {NAME[t]} | {who} | {lr:g} | {f if t == 'kurosiwo' else '-'} | {s} | {d[MAIN]['val_score'][t]:.2f} | {d[LAST]['val_score'][t]:.2f} | update {d['best']['update']} | {'yes' if jumps(d) else 'no'} |")
    r = {"when": F.now(), "code": O.CODE, "read_code": ME, "validation_only": True,
         "runs": {who: {F.run_name(*k): {"lowest_loss": d[MAIN]["val_score"], "last": d[LAST]["val_score"], "best_update": d["best"]["update"], "val_loss": d["val_loss"], "train_loss": d["train_loss"], "jumps": jumps(d)} for k, d in x.items()} for who, x in (("TO", ours), ("TK", tk))}}
    F.put(O.OUT / "read_val.json", r)
    (O.OUT / "read_val.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def cmd_read(a) -> int:
    f = O.OUT / "read_test.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the test is read once")
    avg = F.lead()
    d = F.rule(F.finished(), avg)
    names = K.chosen(d)                                                       # refuses while a run is missing or BEN's score is not decided
    F.sound(names)
    tk = json.loads((TK_OUT / "read_test.json").read_text())                  # TK's own read, by its rule, comes first
    if O.K_FROZEN not in tk["code_sha256"] or tk["ben_score"] != avg:
        raise SystemExit("TK's read is not the frozen version's, or it has BEN in the other average")
    ta = json.loads((K.TA_OUT / "read_test.json").read_text())
    if ta["ben_score"] != avg:
        raise SystemExit("TA's read has BEN in the other average")
    res = lambda t, z, x=avg: F.score(t, {k: z[f"{t}_{k}"] for k in (("p", "y") if t == "ben" else ("cm",))}, x)
    TK, TO, bounds, ben, late, losses = {}, {}, {}, {"TK": {}, "TO": {}}, {}, {}
    for t in TASKS:
        TK[t], TO[t], late[t] = tk["scores"]["TK"][t], {}, []
        for sv in (MAIN, LAST):
            fs = [np.load(F.RUNS / F.run_name(t, d["pick"][t], s, d["form"] if t == "kurosiwo" else "mean") / f"test_{sv}.npz") for s in SEEDS]
            gs = [np.load(TK_OUT / "runs" / F.run_name(t, tk["pick"][t], s, tk["form"] if t == "kurosiwo" else "mean") / f"test_{sv}.npz") for s in SEEDS]
            TO[t][sv] = [res(t, z) for z in fs]
            if not np.allclose([res(t, z) for z in gs], TK[t][sv], rtol=0, atol=1e-9):
                raise SystemExit(f"TK's {t} {sv} scores do not read back from its files")
            for z, q in zip(fs, gs):                                          # the same test samples, in the same order
                if t == "ben" and not np.array_equal(z["ben_y"], q["ben_y"]) or t != "ben" and not np.array_equal(z[f"{t}_cm"].sum(-1), q[f"{t}_cm"].sum(-1)):
                    raise SystemExit(f"{t}: TO and TK did not read the same test samples")
            if t == "ben":
                ben["TO"][sv], ben["TK"][sv] = ([res(t, z, other(avg)) for z in x] for x in (fs, gs))
            bounds[f"TO {t} {sv}"] = F.boot(fs, t, avg=avg)
        for who, root, pick, form in (("TO", F.RUNS, d["pick"], d["form"]), ("TK", TK_OUT / "runs", tk["pick"], tk["form"])):
            for s in SEEDS:
                n = F.run_name(t, pick[t], s, form if t == "kurosiwo" else "mean")
                q = json.loads((root / n / "done.json").read_text())
                losses[f"{who} {n}"] = {k: q[k] for k in ("val_loss", "train_loss")}
                late[t] += [f"{WHOSE[who]} seed {s}"] if jumps(q) else []
    S, S2 = K.stored_S(avg)                                                   # refuses if micro leads and our answers have not been scored in micro
    if any(len(v) != 5 for x in S.values() for v in x.values()):
        raise SystemExit("S does not have its five seeds")
    r = {"when": F.now(), "code": O.CODE, "read_code": ME, "split": "test", "pick": d["pick"], "form": d["form"], "note": d["note"], "tk_pick": tk["pick"], "tk_form": tk["form"], "scores": {"TO": TO, "TK": TK}, "ben_in_the_other": {**ben, "S": S2},
         "S": S, "sample_intervals": bounds, "losses": losses, "losses_jump": late, **reading(TK, TO, S, tk["form"], d["form"], avg, {**ben, "S": S2}, ta["no_q2_claim"], late)}
    if any(abs(r["per_task"][t]["R"][i] - tk["per_task"][t]["R"][i]) > 1e-9 for t in TASKS for i in range(3)):
        raise SystemExit("R is not the one in TK's read")
    F.put(f, r)
    print("\n".join(r["text"]))
    return 0


# ------------------------------------------------------------------------------------------------------------ the test
def cmd_test(a) -> int:
    """Planted scores: S sits at 60, TO = S + W, TK = S + W + N, with a small spread over the seeds."""
    j, five = np.array([-.3, 0, .3]), np.array([-.4, -.2, 0, .2, .4])
    f = lambda m, noise=1.0: list(m + noise * j)

    def go(n, w, noise=1.0, last=None, task=None, plain=None, avg="micro", two=None, scored=True, form=("mean", "mean"), off=(), late=None):
        """n, w: N and W on every task, or on `task` alone while the others have (0, 0). last: N and W at the last save. two: N and W of BEN in its other average."""
        nw = lambda t: (n, w) if task in (None, t) else (0.0, 0.0)
        at = lambda t, sv: (last if last and sv == LAST and task in (None, t) else nw(t))
        TO = {t: {sv: f(60 + at(t, sv)[1], noise) for sv in (MAIN, LAST)} for t in TASKS}
        TK = {t: {sv: f(60 + sum(at(t, sv)), noise) for sv in (MAIN, LAST)} for t in TASKS}
        S = {t: {"headline": list(60 + noise * five), **({"plain": list(60 + plain + noise * five), "k8_plain": list(60 + noise * five)} if plain is not None and t != "ben" else {})} for t in TASKS}
        b = two and {"TO": {sv: f(50 + two[1], noise) for sv in (MAIN, LAST)}, "TK": {sv: f(50 + sum(two), noise) for sv in (MAIN, LAST)}, "S": list(50 + noise * five) if scored else None}
        return reading(TK, TO, S, *form, avg, b, off, late)
    case, T = lambda x, t="cloudsen12": x["per_task"][t]["case"], lambda x, i=1: x["text"][i]
    want = {"both": go(3, 5), "our way": go(.1, 5), "our way, more than all": go(-.1, 5), "networks": go(5, .1), "networks, more than all": go(5, -.1), "our way, networks take back": go(-3, 7), "networks, our way takes back": go(7, -3),
            "R not clear": go(3, -3), "not split": go(.7, .7, noise=1.6)}
    turned = {"both": go(-3, -5), "our way": go(-.1, -5), "our way, more than all": go(.1, -5), "networks": go(-5, -.1), "networks, more than all": go(-5, .1), "our way, networks take back": go(3, -7), "networks, our way takes back": go(-7, 3)}
    r = {f"case {k}": case(v) == k for k, v in want.items()} | {f"case {k}, our specialist ahead": case(v) == k and "by which our specialist is ahead" in T(v) and "by which TerraMind-B is ahead" not in T(v) for k, v in turned.items()}
    both, back = T(want["both"]), T(turned["both"])
    r |= {
        "N above": "TerraMind-B scores higher than our pretrained network on CloudSen12, by +3.00 points" in both, "N below, positive points": "our pretrained network scores higher than TerraMind-B on CloudSen12, by +3.00 points" in back,
        "N open": "three seeds do not tell the two networks apart on CloudSen12: +0.10 points" in T(want["our way"]),
        "W above": "our network scores higher trained TerraMind's way than trained and read our own way, by +5.00 points" in both, "W below, positive points": "our network scores higher trained and read our own way than trained TerraMind's way, by +5.00 points" in back,
        "W open": "the seeds do not tell our own way and TerraMind's way apart on our network: +0.10 points" in T(want["networks"]),
        "both parts add up": "Of the 8.00 points by which TerraMind-B is ahead on the same tokens, 3.00 lie between the networks and 5.00 go with our own way." in both and "Of the 8.00 points by which our specialist is ahead on the same tokens, 3.00 lie between the networks and 5.00 go with our own way." in back,
        "the far end": f"up to {want['our way']['per_task']['cloudsen12']['N'][2]:.2f} is not ruled out" in T(want["our way"]) and f"up to {-turned['our way']['per_task']['cloudsen12']['N'][1]:.2f} is not ruled out" in T(turned["our way"]),
        "more than all": "Our own way accounts for 5.00 points, more than the whole distance of 4.90 by which TerraMind-B is ahead on the same tokens; between" in T(want["our way, more than all"]) and "The networks account for 5.00 points, more than the whole distance of 4.90" in T(want["networks, more than all"]),
        "takes back": "Our own way accounts for 7.00 points, more than the whole distance of 4.00 by which TerraMind-B is ahead on the same tokens; the other part takes 3.00 of it back." in T(want["our way, networks take back"]) and "The networks account for 7.00 points" in T(want["networks, our way takes back"]),
        "nothing to split": "so there is nothing to split" in T(want["R not clear"]), "not split": "The seeds do not split the 1.40 points" in T(want["not split"]),
        "the worst for us": "TerraMind-B scores higher than our pretrained network" in T(go(12, .0)) and "Of the 12.00 points by which TerraMind-B is ahead on the same tokens, 12.00 lie between the networks" in T(go(12, .0)),
        "W's list beside every task": all("does not say what part of it matters" in q for q in want["both"]["text"][:4]) and "corrected for class frequency" in both and "corrected for class frequency" not in want["both"]["text"][3] and "acquisition" not in both,
        "dates only where there are some": [("all dates in one sequence" in q) for q in want["both"]["text"][:4]] == [False, False, True, True] and [("told the dates" in q) for q in want["both"]["text"][:4]] == [False, False, True, False],
        "BEN's own list": "written labels" in T(want["both"], 0) and "map tokens" not in T(want["both"], 0) and "saw S1 in part of its training" in T(want["both"], 0) and "written labels" not in both,
        "KuroSiwo's join": [JOIN in q for q in want["both"]["text"][:4]] == [False, False, False, True] and f"[{want['both']['per_task']['kurosiwo']['N'][1]:+.2f}, {want['both']['per_task']['kurosiwo']['N'][2]:+.2f}]. {JOIN}. On KuroSiwo" in T(want["both"], 3)
        and f"{JOIN}, and how the dates are joined (TerraMind-B's: joined in date order; ours: averaged). On" in T(go(3, 5, form=("concat", "mean")), 3) and "our network higher. This difference also holds" in T(go(3, 5, last=(-3, 5)), 3),
        "last save, the same words": "at the last save" not in both, "last save, N": "at the last save the words are others: -3.00 points" in T(go(3, 5, last=(-3, 5))) and "our network higher" in T(go(3, 5, last=(-3, 5))),
        "last save, W and the split": T(go(3, 5, last=(3, -5))).count("at the last save") == 2 and "at the last save it would read: \"Of the 2.00" not in T(go(3, 5, last=(3, 5.5))) and "TerraMind's way" in T(go(3, 5, last=(3, -5))),
        "last save, the same kind with the other one ahead": all(f"at the last save it would read: \"{q}" in T(go(*x, last=y)) for x, y, q in (((.1, 5), (-.1, -5), "Of the 5.10 points by which our specialist is ahead"), ((-3, -5), (3, 5), "Of the 8.00 points by which TerraMind-B is ahead"), ((-3, 7), (3, -7), "Our own way accounts for 7.00")))
        and "at the last save it would read" not in T(go(.1, 5, last=(.2, 5))) and "at the last save it would read" not in T(go(3, -3, last=(-3, 3))),
        "a decode that turns W": "against our own way without the class-frequency correction (66.00) the words are others: -1.00 points" in T(go(3, 5, plain=6)) and "our own way higher" in T(go(3, 5, plain=6)) and "with 8 plain samples" not in T(go(3, 5, plain=6)),
        "a decode that does not": "against our own way" not in T(go(3, 5, plain=1)) and "against our own way" not in T(go(3, 5, plain=6), 0),
        "BEN in two averages": all(q in T(go(3, 5, two=(-2, 5)), 0) for q in ("on BEN in micro F1, by +3.00", "with BEN in macro F1 TerraMind-B minus our network reads -2.00 points", "other words; TerraMind's way minus our own way reads +5.00 points", "the split would read:")) and "the split would be of the same kind, with the same one ahead" in T(go(3, 5, two=(3, 4)), 0)
        and "the split would read: \"Of the 8.00 points by which our specialist is ahead" in T(go(3, 5, two=(-3, -5)), 0) and "the split would have nothing to split either" in T(go(3, -3, two=(-3, 3)), 0),
        "our answers not scored in the other": "have not been scored in micro F1, so our own way does not stand in it" in T(go(3, 5, avg="macro", two=(3, 5), scored=False), 0) and "minus our own way reads" not in T(go(3, 5, avg="macro", two=(3, 5), scored=False), 0),
        "chosen in macro, said": CHOSEN_IN in T(want["both"], 0) and CHOSEN_IN not in T(go(3, 5, avg="macro"), 0) and F.NO_MACRO in T(go(3, 5, avg="macro"), 0) and F.NO_MACRO not in T(want["both"], 0) and CHOSEN_IN not in both,
        "no claim": "No claim: On CloudSen12 our network scores higher" in T(go(3, 5, off=("cloudsen12",))) and "No claim: Of the 8.00" in T(go(3, 5, off=("cloudsen12",))) and "No claim" not in T(go(3, 5, off=("cloudsen12",)), 0)
        and not T(go(3, 5, off=("cloudsen12",))).startswith("No claim") and T(go(3, 5, off=("cloudsen12",)), 5).startswith("No claim, because of CloudSen12: Over") and T(go(3, 5, off=("cloudsen12",)), 4).startswith("Over"),
        "a jump is named": "The validation loss of our network's seed 43 and TerraMind-B's seed 42 jumps" in T(go(3, 5, late={"pastis": ["our network's seed 43", "TerraMind-B's seed 42"]}), 2) and "jumps" not in T(go(3, 5, late={"pastis": ["our network's seed 43"]}), 1),
        "no code names in what is read": not any(re.search(r"\b(TO|TK|TA|S|N|W|R)\b(?!1)", q) for v in [*want.values(), *turned.values(), go(3, 5, two=(-2, 5), plain=6, last=(-3, -5), form=("concat", "mean"), off=("pastis",))] for q in v["text"]),
        "means": T(want["both"], 4).startswith("Over the four tasks, from the same tokens and under one recipe, TerraMind-B scores higher than our pretrained network by +3.00 points") and "TerraMind-B is clearly ahead on 4 of the 4 tasks and our network on 0." in T(want["both"], 4)
        and T(turned["both"], 5).startswith("Over the four tasks, our network scores higher trained and read our own way than trained TerraMind's way, by +5.00") and "TerraMind's way is clearly ahead on 0 of the 4 tasks and our own way on 4." in T(turned["both"], 5)
        and "clearly ahead on 1 of the 4 tasks" in T(go(3, 5, task="pastis"), 4) and "do not tell the two networks apart on average" in T(go(.1, .1, noise=4), 4),
        "the mean with BEN in the other": "With BEN in macro F1 TerraMind-B minus our network reads" in T(go(3, 5, two=(-9, 5)), 6) and "other words" in T(go(3, 5, two=(-9.5, 5)), 6) and len(want["both"]["text"]) == 8 and len(go(3, 5, two=(3, 5))["text"]) == 9,
        "our own way's mean with BEN in the other": [(f"TerraMind's way minus our own way reads {fmt(v['means']['W with BEN in the other average'])}, {q}" in T(v, 6), round(v["means"]["W with BEN in the other average"][0], 9)) for v, q in ((go(3, 5, two=(3, 5)), "the same words."), (go(3, 5, two=(3, -15.5)), "other words."), (go(3, 5, two=(3, 1)), "the same words."))] == [(True, 5.0), (True, -.125), (True, 4.0)]
        and T(go(3, 5, two=(3, 5), off=("pastis",)), 6).endswith("the same words, again without a claim."),
        "or it is said to be missing": T(go(3, 5, avg="macro", two=(3, 5), scored=False), 6).endswith("our stored test answers have not been scored in micro F1, so the mean of our own way stands in macro F1 alone.") and "W with BEN in the other average" not in go(3, 5, avg="macro", two=(3, 5), scored=False)["means"],
        "the words follow the digits": "accounts for 3.01 points, the whole distance of 3.01 by which" in s3((-.0098, -.4, .38), (3.0149, 2, 4), (3.0051, 2, 4))[1] and "accounts for 3.02 points, more than the whole distance of 3.01 by which" in s3((-.0099, -.4, .38), (3.0151, 2, 4), (3.0052, 2, 4))[1],
        "N + W = R": all(abs(v["per_task"][t]["N"][0] + v["per_task"][t]["W"][0] - v["per_task"][t]["R"][0]) < 1e-9 for v in want.values() for t in TASKS),
        "limits, unrounded": side((1, 1e-9, 2)) == 1 and side((1, 0.0, 2)) == 0 and side((1, -1e-9, 2)) == 0 and side((-1, -2, 0.0)) == 0 and side((-1, -2, -1e-9)) == -1,
        "share no larger than R": s3((-.001, -.4, .398), (5.0, 4, 6), (4.999, 4, 6))[0] == "our way, more than all" and s3((0.0, -.4, .4), (5.0, 4, 6), (5.0, 4, 6))[0] == "our way"}
    d = lambda v, t: {"val_loss": {str(i): {"x": q} for i, q in enumerate(v)}, "train_loss": {str(i): {"x": q} for i, q in enumerate(t)}}
    r["jumps"] = jumps(d((1, .5, .9, .4), (3, 2, 1, .5))) and not jumps(d((1, .5, .7, .9), (3, 2, 1, .5))) and not jumps(d((1, .5, .9, .4), (3, 2, 2.5, .5)))
    ctrl = {"another number, another sentence": T(go(3, 5)) != T(go(3, 5.01)), "the signs exchanged": case(go(5, .1)) != case(go(.1, 5)) and T(go(5, .1)) != T(go(.1, 5))}
    bad = [k for k, v in {**r, **ctrl}.items() if not v]
    F.put(O.OUT / "gate_read.json", {"read_code": ME, "O9": {"ok": not bad, "checks": r, "ctrl": ctrl}, "texts": {k: v["text"] for k, v in want.items()}, "texts_turned": {k: v["text"][1] for k, v in turned.items()}})
    for k, v in want.items():
        print(f"\n## {k}\n{T(v)}")
    print("\n" + "\n".join(want["both"]["text"][4:]))
    print(f"\nO9: {len(r)} checks and {len(ctrl)} controls,", "ALL PASS" if not bad else f"NOT PASSED: {bad}")
    return 0 if not bad else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("val", "read", "test"))
    a = p.parse_args()
    return {"val": cmd_val, "read": cmd_read, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
