#!/usr/bin/env python
"""Paper C, C16.TI: the read on validation, by the rule in docs/plans/paper_c_c16_scaling.md, "C16.TI". `mor` env, CPU.

    read [--tasks T ...]     the finished runs of rebuilt_four_train.py beside C16.TOF's own read (its TOF, TO and TA scores); writes read_val.json, which says whether TI4 may run on clouds
    planted FILE.json        the sentences on given numbers: {task: {"TI1"|"TIF"[|"TI4"]|"TA"|"TO"|"TOF"[|"TOR"]: {"final": [3], "lowest_loss": [3]}}}
    test                     P6: every sentence on planted numbers, on both sides of every limit (control: the words of every case with another outcome)

g = TIF - TI1, its parts X = TI4 - TI1 and Z = TIF - TI4, l = TA - TIF, h = TIF - TOF, G = TOF - TO, e = g - G; Welch 95% over seeds. The last save decides; other words at the lowest-loss save are
said in the same sentence. Clear: the whole interval on one side of 0. Numbers are compared unrounded. What the tokens hold is read from h alone, and only where it is clear and at least 1 point.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                            # noqa: E402
from finer_four_read import BAR, LONGER, NAME, SAVES, full, num, sign, turned, welch      # noqa: E402

NOISE = " (part of it may be the decoder's noise averaged away; that is not separated)"
FINE, NORM = "the picture rebuilt from finer tokens", "the one from normal tokens"


def welch4(groups) -> tuple:
    """groups: [(weight, values)]: the weighted sum of the means with its 95% interval (Welch-Satterthwaite); at weights 1 and -1 it is terramind_four.welch."""
    from scipy.stats import t
    d = float(sum(s * np.mean(v) for s, v in groups))
    p = [(s * s * float(np.var(v, ddof=1)) / len(v), len(v) - 1) for s, v in groups]
    q = sum(x for x, _ in p)
    h = 0.0 if q == 0 else float(t.ppf(0.975, q * q / sum(x * x / n for x, n in p)) * math.sqrt(q))
    return d, d - h, d + h


def shares(tif, ti1, tof, to) -> tuple:
    """The difference of the two gains as shares of what was missing to 100, each (end - start) / (100 - start) on the arms' means; its interval by e's own formula, the four arms weighted by the shares' slopes
    (c-consistency, 27 December: taken seed by seed, the clause came in 22% of draws where points and shares must agree)."""
    m = lambda v: float(np.mean(v))
    one = lambda end, start: ((m(end) - m(start)) / (100 - m(start)), 1 / (100 - m(start)), -(100 - m(end)) / (100 - m(start)) ** 2)
    (a, w1, w2), (b, w3, w4) = one(tif, ti1), one(tof, to)
    d, lo, hi = welch4([(w1, tif), (w2, ti1), (-w3, tof), (-w4, to)])
    return a - b, a - b - (d - lo), a - b + (hi - d)


def of_which(x, whole, what: str) -> str:
    return f" (of which {full(x)} come with {what})" if 0 <= x[0] <= whole[0] else f" ({what} changes it by {full(x)})"


def pct(c) -> str:
    return f"{num(100 * c[0])}% [{num(100 * c[1])}, {num(100 * c[2])}]"


def clear(c) -> str:
    return "clear" if sign(c) else "not clear"


# ------------------------------------------------------------------------------------------------- the readings
def r1(t, g, noise: str) -> tuple:
    s = sign(g)
    k = ("higher" if g[0] >= BAR else "higher, small") if s > 0 else "lower" if s < 0 else "none, ruled out" if g[2] < BAR else "none"
    return k, {"higher": f"On {t} TerraMind-B scores higher on {FINE} than on {NORM}, by {full(g)}{noise}", "higher, small": f"On {t} TerraMind-B scores higher on {FINE} than on {NORM}, by {full(g)}, which is under 1 point{noise}",
               "lower": f"On {t} TerraMind-B scores lower on {FINE} than on {NORM}, by {full(turned(g))}, and we do not know why",
               "none, ruled out": f"On {t} we did not find that the finer tokens' picture helps TerraMind-B: {full(g)}; a gain of 1 point or more is ruled out over these seeds",
               "none": f"On {t} three seeds do not show whether the finer tokens' picture helps TerraMind-B: {full(g)}"}[k]


def r2(g, x, z) -> tuple:
    if sign(g) <= 0:
        return "no gain", "There is no clear gain to split"
    a = f"{full(x)} come with averaging the decoder's noise and {full(z)} with the finer tokens"
    head = f"Of the {num(g[0])} points, {a}" if min(x[0], z[0]) >= 0 else f"The {num(g[0])} points are the sum of {a.replace(' come with', ' with')}"
    say = lambda c, w: f"{w} is clear" if sign(c) > 0 else f"{w} is a clear cost" if sign(c) < 0 else f"{w} is not clear"
    tail = "neither part alone is shown" if sign(x) == sign(z) == 0 else say(x, "the noise's part") + ", " + say(z, "the finer tokens' part")
    return f"{sign(x)} {sign(z)} {min(x[0], z[0]) >= 0}", f"{head}; {tail}"


def r3(l, l1) -> tuple:
    was = f"; on the normal tokens' picture it was {full(l1)}"
    return {1: ("behind", f"Even on the finer tokens' picture TerraMind-B, at the rate searched on pixels, stays {full(l)} behind its own input{was}"),
            0: ("not told apart", f"Three seeds do not tell TerraMind-B on the finer tokens' picture, at the rate searched on pixels, from TerraMind-B on its own input: {full(l)}{was}"),
            -1: ("ahead", f"On validation TerraMind-B scores higher on the finer tokens' picture than on its own input, by {full(turned(l))}, and we do not know why{was}")}[sign(l)]


def r4(h, h1) -> tuple:
    beside = f"on the normal tokens the same difference is {full(h1)}"
    if sign(h) > 0 and h[0] >= BAR:
        too = sign(h1) > 0
        return "hold more" + (", so did the normal" if too else ""), (f"A network that reads only the picture rebuilt from the finer tokens scores {full(h)} higher than ours reading the tokens, so they hold more for this task than ours, "
                                                                     f"trained this way, gets out; {beside}" + (", so the same was already true of the normal tokens" if too else ""))
    return "nothing said", f"TerraMind-B on the finer tokens' picture minus ours on the finer tokens: {full(h)}; this says nothing about what the tokens hold ({beside})"


def r5(e, g, G, es, starts, l, noise: str, longer: str) -> tuple:
    """es: the difference of the two gains as shares of what is missing to 100; starts: the means of TI1 and TO."""
    k = ("not told apart" if not sign(e) else "small" if abs(e[0]) < BAR else "more" if e[0] > 0 else "less")
    head = {"more": f"The finer tokens' picture brings TerraMind-B more than the tokens bring ours, by {full(e)}", "less": f"The finer tokens' picture brings TerraMind-B less than the tokens bring ours, by {full(turned(e))}",
            "small": f"The two gains differ by {full(e)}, which is under 1 point", "not told apart": f"Three seeds do not tell the two gains apart: {full(e)}"}[k]
    moves = lambda c: f"gains {full(c)}" if c[0] >= 0 else f"loses {full(turned(c))}"
    body = f". Starting from {starts[0]:.1f}, TerraMind-B {moves(g)}, {clear(g)}{noise}; starting from {starts[1]:.1f}, ours {moves(G)}, {clear(G)}{longer}"
    if sign(es) != sign(e) or (es[0] > 0) != (e[0] > 0) and sign(e):
        k += ", other as shares"
        body += f"; as shares of what is missing to 100 the difference is {pct(es)}, which is {clear(es)}" + ("" if (es[0] > 0) == (e[0] > 0) else " and has the other sign")
    if g[2] < BAR and G[2] < BAR and sign(l) > 0:
        k += ", neither"
        body += f". Neither network gains 1 point or more from the finer tokens, and {num(l[0])} points stay lost for TerraMind-B; that does not show that they are not in them"
    return f"{k} | {sign(g)} {sign(G)}", head + body


def page(task: str, v: dict) -> dict:
    t, r = NAME[task], {"numbers": {}, "sentences": []}
    for s in SAVES:
        a = {k: v[k][s] for k in v}
        n = {"g": welch(a["TIF"], a["TI1"]), "l": welch(a["TA"], a["TIF"]), "l1": welch(a["TA"], a["TI1"]), "h": welch(a["TIF"], a["TOF"]), "h1": welch(a["TI1"], a["TO"]), "G": welch(a["TOF"], a["TO"]),
             "e": welch4([(1, a["TIF"]), (-1, a["TI1"]), (-1, a["TOF"]), (1, a["TO"])]), "e_shares": shares(a["TIF"], a["TI1"], a["TOF"], a["TO"]), "starts": [float(np.mean(a["TI1"])), float(np.mean(a["TO"]))]}
        if "TI4" in a:
            n |= {"X": welch(a["TI4"], a["TI1"]), "Z": welch(a["TIF"], a["TI4"])}
        if "TOR" in a:
            n["X_ours"] = welch(a["TOR"], a["TO"])                            # the longer input alone
        r["numbers"][s] = n

    def words(s):
        n = r["numbers"][s]
        noise = NOISE if "X" not in n and sign(n["g"]) > 0 else ""
        noise5 = of_which(n["X"], n["g"], "averaging the decoder's noise") if "X" in n else noise
        longer = of_which(n["X_ours"], n["G"], "the longer input alone") if "X_ours" in n else LONGER
        return {"picture": r1(t, n["g"], noise), **({"parts": r2(n["g"], n["X"], n["Z"])} if "X" in n and any(sign(r["numbers"][q]["g"]) > 0 for q in SAVES) else {}), "lost": r3(n["l"], n["l1"]), "hold": r4(n["h"], n["h1"]),
                "gains": r5(n["e"], n["g"], n["G"], n["e_shares"], n["starts"], n["l"], noise5, longer)}
    last, low = words("final"), words("lowest_loss")
    for k in last:
        r["sentences"].append(last[k][1] + ("" if last[k][0] == low[k][0] else f". At the lowest-loss save, though: {low[k][1]}") + ".")
    r["classes"] = {s: {k: c for k, (c, _) in w.items()} for s, w in (("final", last), ("lowest_loss", low))}
    r["order"] = list(last)
    r["ti4_may_run"] = task == "cloudsen12" and "TI4" not in v and r["classes"]["final"]["picture"] == "higher"
    return r


# ------------------------------------------------------------------------------------------------- the runs
TOF_READ = "eab32a03b6cd894bb0055888cfc4da93d7356b520cdd02182f7558b809729c74"      # the versions c-consistency tested: this one for the read without TOR,
TOR_READ = "514e9d03b8a521eabbc56ca95ac29527e14336107203100a8d1c76e09ffb0a8c"      # this one for the read with it


def stored(task: str) -> dict:
    import rebuilt_four_train as T
    F, TM = T.F, Path("/data/enric/reports/paper_c/thread1/tm_shared")
    z = json.loads((TM / "tmft4_fine" / f"read_val_{task}.json").read_text())
    if z["code"] != TOF_READ or z["with_tor"]:
        raise SystemExit("C16.TOF's scores are another version's")
    v = {k: z["tasks"][task]["scores"][k] for k in ("TOF", "TO", "TA")}
    f = TM / "tmft4_fine" / f"read_val_tor_{task}.json"
    if f.exists():
        y = json.loads(f.read_text())
        if y["code"] != TOR_READ or not y["with_tor"] or any(y["tasks"][task]["scores"][k] != v[k] for k in v):
            raise SystemExit("the longer input's scores are another version's, or stand beside other runs")
        v["TOR"] = y["tasks"][task]["scores"]["TOR"]
    for arm in T.ARMS:
        rds = [T.runs(arm) / F.run_name(task, T.RATE[task], s, "mean") for s in T.SEEDS]
        if arm == "TI4" and not any((d / "done.json").exists() for d in rds):
            continue
        for s, rd in zip(T.SEEDS, rds):
            r, ta = json.loads((rd / "done.json").read_text()), T.stored(task, s)
            bad = F.faults(rd.name, r) if not r["diverged"] else ["it diverged"]
            if bad or r["cfg"]["smoke"] or (r["cfg"]["tasks"], r["cfg"]["lr"], r["cfg"]["seed"]) != (task, T.RATE[task], s) or r["code_sha256"] != T.CODE or r["ti"]["arm"] != arm or any(p["arm"] != arm or p["fake"] or p["few"] for p in r["ti"]["pictures"].values()):
                raise SystemExit(f"{arm}, {rd.name}: {bad or 'not the run it should be'}: stop and ask")
            if any(r[k] != ta[k] for k in ("init_sha256", "seen", "updates")):
                raise SystemExit(f"{arm}, seed {s}: another start or other examples than TA's")
            for k in SAVES:
                v.setdefault(arm, {}).setdefault(k, []).append(r[k]["val_score"][task])
            if abs(v["TA"]["final"][T.SEEDS.index(s)] - ta["final"]["val_score"][task]) > 1e-9:
                raise SystemExit("TA's scores in C16.TOF's read are not the stored runs'")
    return v


def cmd_read(a) -> int:
    import rebuilt_four_train as T
    f = T.OUT / "read_val.json"
    out = json.loads(f.read_text()) if f.exists() else {"tasks": {}, "ti4_may_run": {}}
    for t in a.tasks:
        v = stored(t)
        out["tasks"][t] = {"scores": v, **page(t, v), "when": T.F.now(), "code": T.F.sha(__file__), "train_code": T.CODE}
        out["ti4_may_run"][t] = out["tasks"][t]["ti4_may_run"]
        print("\n".join([f"== {NAME[t]}", *out["tasks"][t]["sentences"]]))
    T.F.put(f, out)
    print("the mean of four decodes may run on clouds:", out["ti4_may_run"])
    return 0


def cmd_planted(a) -> int:
    for t, v in json.loads(Path(a.file).read_text()).items():
        r = page(t, v)
        print("\n".join([f"== {NAME[t]}", *r["sentences"], f"ti4_may_run {r['ti4_may_run']}", json.dumps(r["classes"])]))
    return 0


# ------------------------------------------------------------------------------------------------- P6
def plant(g=2.0, G=1.0, ti1=65.0, to=65.5, ta=73.0, ti4=None, sd=0.1, sdG=None, low=None, tor=None) -> dict:
    """Three seeds with exact means. sd: every arm's; sdG: TO's and TOF's own. low: other values at the lowest-loss save. tor: TOR's mean over TO."""
    e = np.array([-1.0, 0.0, 1.0])

    def one(g, G, ti1, to, ta, ti4, sd, sdG):
        q = sd if sdG is None else sdG
        r = {"TI1": ti1 + sd * e, "TIF": ti1 + g + sd * e[::-1], "TA": ta + sd * e, "TO": to + q * e, "TOF": to + G + q * e[::-1]}
        return r | ({"TI4": ti1 + ti4 + sd * e} if ti4 is not None else {}) | ({"TOR": to + tor + q * e} if tor is not None else {})
    base = dict(g=g, G=G, ti1=ti1, to=to, ta=ta, ti4=ti4, sd=sd, sdG=sdG)
    p = {"final": one(**base), "lowest_loss": one(**{**base, **(low or {})})}
    return {k: {s: [float(x) for x in p[s][k]] for s in SAVES} for k in p["final"]}


def cmd_test(a) -> int:
    e = 1e-6
    h2 = lambda sd=.1: welch(*[[-sd, 0, sd]] * 2)[2]                          # half-widths at these spreads, two arms and four
    h4 = lambda sd=.1: welch4([(s, [-sd, 0, sd]) for s in (1, -1, -1, 1)])[2]
    H, Q = h2(), h4()
    P, L, W, X, Y = "picture", "lost", "hold", "gains", "parts"
    C = {  # name: (planted, {reading: must hold}, {reading: must not hold}, ti4_may_run)
        "gain, 1 point": (plant(1 + e), {P: ("scores higher on the picture rebuilt from finer tokens", "by 1.0", NOISE)}, {P: ("under 1 point",)}, True),
        "gain, just under 1": (plant(1 - e), {P: ("0.999999 points", "which is under 1 point", NOISE)}, {}, False),
        "gain, just clear": (plant(H + e), {P: ("scores higher", "which is under 1 point")}, {P: ("do not show", "did not find")}, False),
        "gain, just not clear": (plant(H - e), {P: ("we did not find", "ruled out over these seeds")}, {P: ("scores higher", NOISE)}, False),
        "none, upper end just under 1": (plant(1 - h2(.3) - e, sd=.3), {P: ("is ruled out",)}, {P: ("do not show",)}, False),
        "none, upper end just over 1": (plant(1 - h2(.3) + e, sd=.3), {P: ("three seeds do not show",)}, {P: ("ruled out",)}, False),
        "loss, just clear": (plant(-H - e), {P: ("scores lower", "we do not know why")}, {P: (NOISE, "higher")}, False),
        "loss, just not clear": (plant(-H + e), {P: ("we did not find",)}, {P: ("scores lower",)}, False),
        "parts, both": (plant(3, ti4=1), {P: ("by 3.0",), Y: ("Of the 3.0 points, 1.0 points [", "come with averaging the decoder's noise and 2.0 points [", "the noise's part is clear, the finer tokens' part is clear")}, {P: (NOISE,), X: (NOISE,), Y: ("sum of",)}, False),
        "parts, only noise": (plant(3, ti4=2.95), {Y: ("the noise's part is clear, the finer tokens' part is not clear",)}, {P: (NOISE,)}, False),
        "parts, only finer": (plant(3, ti4=.05), {Y: ("the noise's part is not clear, the finer tokens' part is clear",)}, {}, False),
        "parts, neither": (plant(1.2, ti4=.6, sd=.28), {Y: ("neither part alone is shown",)}, {Y: ("part is",)}, False),
        "parts, a cost": (plant(3, ti4=-1), {Y: ("The 3.0 points are the sum of -1.0 points [", "the noise's part is a clear cost")}, {Y: ("Of the",)}, False),
        "parts, the finer a cost": (plant(1, ti4=2), {Y: ("sum of", "the finer tokens' part is a clear cost")}, {Y: ("Of the",)}, False),
        "lost, just clear": (plant(8 - H - e), {L: ("Even on the finer tokens' picture", "at the rate searched on pixels, stays", "on the normal tokens' picture it was 8.0 points [")}, {L: ("Three seeds",)}, True),
        "lost, just not clear": (plant(8 - H + e), {L: ("Three seeds do not tell", "at the rate searched on pixels")}, {L: ("stays",)}, True),
        "nothing lost": (plant(9), {L: ("scores higher on the finer tokens' picture than on its own input, by 1.0", "do not know why")}, {L: ("Even",)}, True),
        "hold, 1 point": (plant(2, G=.5, ti1=65, to=65.5 - e), {W: ("A network that reads only the picture", "1.0 points [", "so they hold more for this task than ours, trained this way, gets out", "on the normal tokens the same difference is -0.5")}, {W: ("already true", "says nothing")}, True),
        "hold, just under 1": (plant(2, G=.5, ti1=65, to=65.5 + e), {W: ("this says nothing about what the tokens hold",)}, {W: ("hold more",)}, True),
        "hold, 2 points but not clear": (plant(4, G=1, ti1=65, to=66, sd=1.2), {W: ("says nothing",)}, {W: ("hold more",)}, True),
        "hold, the normal too": (plant(2, G=1, ti1=67, to=65.5), {W: ("hold more", "already true of the normal tokens")}, {}, True),
        "hold, the normal just not clear": (plant(3, G=1, ti1=65.5 + H - e, to=65.5), {W: ("hold more",)}, {W: ("already true",)}, True),
        "TIF behind": (plant(1, G=3), {W: ("says nothing",)}, {W: ("hold more",)}, True),
        "c-consistency's 1: more gain, same end": (plant(6.6, G=1.1, ti1=60, to=65.5), {W: ("says nothing about what the tokens hold",), X: ("brings TerraMind-B more than the tokens bring ours, by 5.5", "Starting from 60.0", "starting from 65.5")}, {W: ("hold more",), X: ("hold",)}, True),
        "c-consistency's 2: g unclear, ours gains": (plant(.4, G=4, sd=.7, sdG=.1), {P: ("do not show",), X: ("less than the tokens bring ours, by 3.6", "], not clear; starting from 65.5, ours gains 4.0 points", "], clear (its input")}, {X: ("do not tell the two gains apart", "Neither")}, False),
        "c-consistency's 3: ours loses": (plant(.4, G=-4, sd=.7, sdG=.1), {X: ("more than the tokens bring ours, by 4.4", "ours loses 4.0 points [")}, {X: ("do not tell", "Neither")}, False),
        "e, 1 point": (plant(2 + e, G=1), {X: ("more than the tokens bring ours, by 1.0",)}, {X: ("under 1 point", "as shares")}, True),
        "e, just under 1": (plant(2 - e, G=1), {X: ("The two gains differ by 0.999999 points", "which is under 1 point")}, {X: ("more than",)}, True),
        "e, minus 1": (plant(1, G=2 + e), {X: ("less than the tokens bring ours, by 1.0",)}, {X: ("under 1 point",)}, True),
        "e, just over minus 1": (plant(1, G=2 - e), {X: ("The two gains differ by -0.999999 points", "under 1 point")}, {X: ("less than",)}, True),
        "e, just clear": (plant(1 + Q + e, G=1), {X: ("The two gains differ by", "as shares of what is missing to 100", "which is not clear")}, {X: ("do not tell",)}, True),
        "e, just not clear": (plant(1 + Q - 1e-4, G=1), {X: ("Three seeds do not tell the two gains apart", "], clear" + LONGER, NOISE)}, {X: ("differ by",)}, True),
        "shares change it": (plant(3, G=2, ti1=50, to=70), {X: ("more than the tokens bring ours, by 1.0", "as shares of what is missing to 100 the difference is -0.7%", "has the other sign")}, {}, True),
        "shares agree": (plant(4, G=1), {X: ("more than",)}, {X: ("as shares",)}, True),
        "neither": (plant(.05, G=.05, ta=72.95), {X: ("Three seeds do not tell", "Neither network gains 1 point or more from the finer tokens, and 7.9", "does not show that they are not in them")}, {}, False),
        "neither, but ours is open": (plant(.05, G=.7, sdG=.7), {}, {X: ("Neither",)}, False),
        "neither, but g is open": (plant(.7, G=.05, sd=.7, sdG=.1), {}, {X: ("Neither",)}, False),
        "neither, but nothing is lost": (plant(.05, G=.05, ta=65), {}, {X: ("Neither",)}, False),
        "TOR has run": (plant(4, G=2, tor=1.5), {X: ("more than", "ours gains 2.0 points [", "], clear (of which 1.5 points [", "] come with the longer input alone)")}, {X: (LONGER, "changes it by")}, True),
        "TOR has run, all of it": (plant(4, G=2, tor=2 + e), {X: ("(the longer input alone changes it by 2.0 points [",)}, {X: (LONGER, "of which")}, True),
        "TOR has run, a cost": (plant(4, G=2, tor=-.5), {X: ("(the longer input alone changes it by -0.5 points [",)}, {X: (LONGER, "of which")}, True),
        "TI4 has run": (plant(4, G=1, ti4=1.5), {X: ("TerraMind-B gains 4.0 points [", "], clear (of which 1.5 points [", "] come with averaging the decoder's noise)")}, {X: (NOISE,)}, False),
        "TI4 has run, a cost": (plant(4, G=1, ti4=-.5), {X: ("(averaging the decoder's noise changes it by -0.5 points [",)}, {X: (NOISE, "of which")}, False),
        "the other save differs": (plant(2, low=dict(g=0.0)), {P: ("by 2.0", ". At the lowest-loss save, though: On clouds we did not find")}, {}, True),
        "only the other save gains": (plant(0, low=dict(g=2.0)), {P: ("we did not find", "though: On clouds TerraMind-B scores higher")}, {}, False),
        "only the other save holds more": (plant(1, G=1, ti1=65, to=65, low=dict(ti1=68)), {W: ("says nothing", "though: A network that reads only the picture")}, {}, True),
    }
    R = {k: page("cloudsen12", v[0]) for k, v in C.items()}
    S = {k: dict(zip(r["order"], r["sentences"])) for k, r in R.items()}

    def holds(j, want, never, may):
        s = S[j]
        return all(k in s and w in s[k] for k, ws in want.items() for w in ws) and not any(w in s.get(k, "") for k, ws in never.items() for w in ws) and R[j]["ti4_may_run"] == may \
            and any("save, though" in s.get(k, "") for k in want) == any("though:" in w or "save, though" in w for ws in want.values() for w in ws)
    bad = [k for k, v in C.items() if not holds(k, *v[1:])]
    differ = lambda k, j: any(R[k]["classes"][s].get(q) != R[j]["classes"][s].get(q) for q in C[k][1] for s in SAVES)
    pairs = [(k, j) for k in C if C[k][1] for j in C if differ(k, j)]
    passed = [f"{j} passed as {k}" for k, j in pairs if holds(j, *C[k][1:])]
    # points and shares must agree where both networks start at the same level: true gains 3 and 2, every arm's spread 0.5; the control is the interval taken seed by seed
    g, old = np.random.default_rng(7), lambda a, b: [(y - x) / (100 - x) for x, y in zip(a, b)]
    draws = [[m + .5 * g.standard_normal(3) for m in (68, 65, 67, 65)] for _ in range(2000)]
    other = lambda f: float(np.mean([sign(f(*d)) != sign(welch4([(w, x) for w, x in zip((1, -1, -1, 1), d)])) for d in draws]))
    clause = {"by e's formula": other(shares), "seed by seed": other(lambda i, j, k, o: welch(old(j, i), old(o, k)))}
    crops = page("pastis", plant(2))
    x = np.random.default_rng(0).normal(60, 1, (4, 3))
    from terramind_four import now, put, sha, welch as W4
    same = np.allclose(welch4([(1, x[0]), (-1, x[1]), (-1, x[2]), (1, x[3])]), W4([(1, x[0]), (-1, x[1]), (-1, x[2]), (1, x[3])]), atol=1e-12) and np.allclose(welch(x[0], x[1]), W4([(1, x[0]), (-1, x[1])]), atol=1e-12)
    seen = {k: sorted({c.get(k) for r in R.values() for c in r["classes"].values() if c.get(k)}) for k in (P, Y, L, W, X)}
    r = {"ok": not bad and bool(same) and not crops["ti4_may_run"] and "On crops" in crops["sentences"][0] and clause["by e's formula"] < .06, "ctrl": len(pairs) > 500 and not passed and clause["seed by seed"] > .12, "cases": len(C), "pairs_that_must_fail": len(pairs), "failed": bad,
         "another_case_passed": passed, "welch_is_the_frozen_one": bool(same), "clause_on_shares_without_reason": clause, "outcomes": {k: len(v) for k, v in seen.items()}, "code": sha(__file__), "when": now()}
    import os
    put(Path(os.environ.get("TI_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_rebuilt")) / "gate_read.json", r)
    for k in bad + (list(C) if a.show else []):
        print(f"-- {k}\n   " + "\n   ".join(R[k]["sentences"]))
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] and r["ctrl"] else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    q.add_parser("read").add_argument("--tasks", nargs="+", choices=tuple(NAME), default=list(NAME))
    q.add_parser("planted").add_argument("file")
    q.add_parser("test").add_argument("--show", action="store_true")
    a = p.parse_args()
    return {"read": cmd_read, "planted": cmd_planted, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
