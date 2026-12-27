#!/usr/bin/env python
"""Paper C, C16.TOF: the read on validation, by the rule in docs/plans/paper_c_c16_scaling.md, "C16.TOF". `mor` env, CPU.

    read [--tasks T ...] [--with-tor]     the finished runs of finer_four_train.py against C16.TO's and C16.T's stored ones; writes read_val.json, which says whether TOR may run
    planted FILE.json                     the sentences on given numbers: {task: {"TOF": {"final": [3], "lowest_loss": [3]}, "TO": ..., "TA": ..., "cost": {"final": [3], ...}[, "TOR": ...]}}
    test                                  F8: every sentence on planted numbers, on both sides of every limit (control: the words of every case with another outcome)

G = TOF - TO, D = TA - TOF, D0 = TA - TO; Welch 95% intervals over seeds, 3 against 3. The last save decides ("final"); another word at the lowest-loss save is said in the same sentence. Clear: the
whole interval on one side of 0. Numbers are compared unrounded, and printed with enough digits to stand on the right side of 0 and of 1.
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

BAR = 1.0
SAVES = ("final", "lowest_loss")
NAME = {"cloudsen12": "clouds", "pastis": "crops"}
LONGER = " (its input is also longer; that is not separated)"
OWN = "TerraMind-B reading its own input"


def welch(a, b) -> tuple:
    """a - b with its 95% interval, as terramind_four.welch."""
    from scipy.stats import t
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, (p, q) = float(a.mean() - b.mean()), (float(x.var(ddof=1)) / len(x) for x in (a, b))
    v = p + q
    h = 0.0 if v == 0 else float(t.ppf(0.975, v * v / (p * p / (len(a) - 1) + q * q / (len(b) - 1))) * math.sqrt(v))
    return d, d - h, d + h


def paired(x) -> tuple:
    from scipy.stats import t
    x = np.asarray(x, float)
    h = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return float(x.mean()), float(x.mean()) - h, float(x.mean()) + h


def num(x: float) -> str:
    """One decimal, or as many as it takes to stay on its own side of 0 and of 1."""
    side = lambda v: (v > 0, v < 0, v >= BAR, v <= -BAR)
    for k in range(1, 7):
        s = f"{x:.{k}f}"
        if side(float(s)) == side(x):
            return s
    return repr(x)


def full(c) -> str:
    return f"{num(c[0])} points [{num(c[1])}, {num(c[2])}]"


def turned(c) -> tuple:
    return -c[0], -c[2], -c[1]


def sign(c) -> int:
    return 1 if c[1] > 0 else -1 if c[2] < 0 else 0


# ------------------------------------------------------------------------------------------------- the sentences
def gain_class(g) -> str:
    s = sign(g)
    return ("higher" if g[0] >= BAR else "higher, small") if s > 0 else "lower" if s < 0 else "none, ruled out" if g[2] < BAR else "none"


def gain_text(task: str, g, bracket: str) -> str:
    t = NAME[task]
    return {"higher": f"With finer tokens our network scores higher on {t}, by {full(g)}", "higher, small": f"With finer tokens our network scores higher on {t}, by {full(g)}, which is under 1 point",
            "lower": f"With finer tokens our network scores lower on {t}, by {full(turned(g))}, and we do not know why",
            "none, ruled out": f"On {t} we did not find that finer tokens help our network: {full(g)}; a gain of 1 point or more is ruled out over these seeds",
            "none": f"On {t} three seeds do not show whether finer tokens help our network: {full(g)}"}[gain_class(g)] + bracket


def use_class(c) -> str:
    if c[1] > 0:
        return "used" if c[0] >= BAR else "under 1 point"
    return "not settled" if c[2] >= BAR else "small" if c[0] > -BAR else "not worse"


def use_text(g, c) -> str:
    """c: own score minus the score with another picture's finer tokens, paired over the three networks; g the gain at the same save."""
    k, up = use_class(c), sign(g) > 0
    head = {"used": f"Another picture's finer tokens cost it {full(c)}, so it uses them",
            "under 1 point": f"Another picture's finer tokens cost it {full(c)}, which is under 1 point",
            "small": f"It reads almost the same with another picture's finer tokens (they cost it {full(c)})",
            "not worse": f"With another picture's finer tokens it does not read worse (they cost it {full(c)})",
            "not settled": f"Three networks do not settle whether it uses the finer tokens (another picture's cost it {full(c)})"}[k]
    if k != "used":
        return head + (", so the gain is not credited to them" if up else "")
    if up and c[0] < g[0]:
        head += f"; with another picture's it still scores {num(g[0] - c[0])} points above the arm with normal tokens, so not all of the gain can come from this picture's finer tokens"
    return head


def left_class(g, d) -> str:
    return {1: "ahead", 0: "not told apart", -1: "ours ahead"}[sign(d)] + (", won back" if sign(g) > 0 else "")


def left_text(g, d, d0, credited: bool, bracket: str) -> str:
    """bracket: what is said about the longer input, where a gain is named."""
    won, was = sign(g) > 0, f"; on the normal tokens it was {full(d0)}"
    note = "; the gain is not credited to its finer tokens" if won and not credited else ""
    if sign(d) > 0:
        if not won:
            return f"{OWN} stays ahead by {full(d)}{was}"
        who = f"the arm with finer tokens wins back {num(g[0])}{bracket}" if credited else f"this arm wins back {num(g[0])}, not credited to its finer tokens"
        return f"Of the {full(d0)} between our network and {OWN}, {who}; {full(d)} are left"
    if sign(d) < 0:
        return f"On validation, with finer tokens our network scores higher than {OWN}, by {full(turned(d))}" + (bracket if won else "") + note
    return (f"With finer tokens three seeds no longer tell our network from {OWN}: {full(d)}{was}{bracket}{note}" if won else
            f"Three seeds do not tell our network with finer tokens from {OWN}: {full(d)}{was}")


def parts_text(g, x, z, c) -> str:
    """g = TOF - TO, x = TOR - TO (the longer input alone), z = TOF - TOR (the finer tokens), c = another picture's cost."""
    a = f"{full(x)} with the longer input alone and {full(z)} with the finer tokens"
    head = f"Of the {num(g[0])} points, {a.replace(' with the longer', ' come with the longer')}" if min(x[0], z[0]) >= 0 else f"The {num(g[0])} points are the sum of {a}"
    but = "" if use_class(c) == "used" or sign(z) <= 0 else ", though it is not settled that it uses this picture's" if use_class(c) == "not settled" else ", though another picture's finer tokens cost it under 1 point" if use_class(c) == "under 1 point" \
        else ", though another picture's finer tokens do almost as well"
    say = lambda c, w: f"{w} is clear" if sign(c) > 0 else f"{w} is a clear cost" if sign(c) < 0 else f"{w} is not clear"
    return head + ("; neither part alone is shown" if sign(x) == sign(z) == 0 else "; " + say(x, "the longer input's part") + ", " + say(z, "the finer tokens' part")) + but


def page(task: str, v: dict) -> dict:
    """v: {"TOF"|"TO"|"TA"[|"TOR"]: {save: [per seed]}, "cost": {save: [per seed]}} -> numbers, sentences and what may follow."""
    r = {"numbers": {}, "sentences": []}
    for s in SAVES:
        n = {"G": welch(v["TOF"][s], v["TO"][s]), "D": welch(v["TA"][s], v["TOF"][s]), "D0": welch(v["TA"][s], v["TO"][s]), "cost": paired(v["cost"][s])}
        if "TOR" in v:
            n |= {"X": welch(v["TOR"][s], v["TO"][s]), "Z": welch(v["TOF"][s], v["TOR"][s])}
        r["numbers"][s] = n

    def words(s):
        n = r["numbers"][s]
        b = "" if "X" in n else LONGER
        return {"gain": (gain_class(n["G"]), gain_text(task, n["G"], b)), "use": (use_class(n["cost"]) + (", part" if sign(n["G"]) > 0 and use_class(n["cost"]) == "used" and n["cost"][0] < n["G"][0] else ""), use_text(n["G"], n["cost"])),
                "left": (left_class(n["G"], n["D"]) + ("" if sign(n["G"]) <= 0 or use_class(n["cost"]) == "used" else ", not credited"), left_text(n["G"], n["D"], n["D0"], use_class(n["cost"]) == "used", b)),
                **({"parts": (f"{sign(n['X'])} {sign(n['Z'])} {min(n['X'][0], n['Z'][0]) >= 0} {use_class(n['cost'])}", parts_text(n["G"], n["X"], n["Z"], n["cost"]))} if "X" in n else {})}
    last, low = words("final"), words("lowest_loss")
    for k in last:
        r["sentences"].append(last[k][1] + ("" if last[k][0] == low[k][0] else f". At the lowest-loss save, though: {low[k][1]}") + ".")
    r["classes"] = {s: {k: c for k, (c, _) in w.items()} for s, w in (("final", last), ("lowest_loss", low))}
    r["tor_may_run"] = gain_class(r["numbers"]["final"]["G"]) == "higher"
    return r


# ------------------------------------------------------------------------------------------------- the runs
def stored(task: str, with_tor: bool) -> dict:
    import finer_four_train as T
    O, F = T.O, T.F
    TM = Path("/data/enric/reports/paper_c/thread1/tm_shared")
    TA_LR, CODES = {"cloudsen12": 5e-5, "pastis": 2e-5}, {"TOF": T.CODE, "TOR": T.CODE, "TO": f"{O.K_FROZEN[:12]}+{O.S_FROZEN[:12]}+{O.ME}"}
    where = {"TOF": (T.runs("TOF"), T.RATE[task]), "TO": (TM / "tmft4_ours/runs", T.RATE[task]), "TA": (TM / "tmft4/runs", TA_LR[task])} | ({"TOR": (T.runs("TOR"), T.RATE[task])} if with_tor else {})
    out, rec = {}, {}
    for arm, (d, lr) in where.items():
        for s in T.SEEDS:
            rd = d / F.run_name(task, lr, s, "mean")
            rec[arm, s] = r = json.loads((rd / "done.json").read_text())
            bad = F.faults(rd.name, r) if not r["diverged"] else ["it diverged"]
            if bad or r["cfg"]["smoke"] or (r["cfg"]["tasks"], r["cfg"]["lr"], r["cfg"]["seed"]) != (task, lr, s) or arm in CODES and r["code_sha256"] != CODES[arm]:
                raise SystemExit(f"{arm}, {rd.name}: {bad or 'not the run it should be'}: stop and ask")
            for k in SAVES:
                out.setdefault(arm, {}).setdefault(k, []).append(r[k]["val_score"][task])
    for s in T.SEEDS:                                                         # one change: the same start and the same examples as TO
        for arm in ("TOF", "TOR") if with_tor else ("TOF",):
            if any(rec[arm, s][k] != rec["TO", s][k] for k in ("init_sha256", "seen", "updates")):
                raise SystemExit(f"{arm}, seed {s}: another start or other examples than TO's")
        u = json.loads((T.runs("TOF") / F.run_name(task, T.RATE[task], s, "mean") / "use.json").read_text())
        if u["code_sha256"] != T.CODE:
            raise SystemExit("use.json is another version's")
        for k in SAVES:
            out.setdefault("cost", {}).setdefault(k, []).append(u[k]["own"] - u[k]["finer"])
            out.setdefault("cost of another normal block", {}).setdefault(k, []).append(u[k]["own"] - u[k]["normal"])
    return out


def cmd_read(a) -> int:
    import finer_four_train as T
    out = {"when": T.F.now(), "code": T.F.sha(__file__), "train_code": T.CODE, "with_tor": a.with_tor, "tasks": {}}
    for t in a.tasks:
        v = stored(t, a.with_tor)
        out["tasks"][t] = {"scores": v, **page(t, v)}
        print("\n".join([f"== {NAME[t]}", *out["tasks"][t]["sentences"]]))
    out["tor_may_run"] = {t: r["tor_may_run"] for t, r in out["tasks"].items()}
    T.F.put(T.OUT / ("read_val_tor.json" if a.with_tor else "read_val.json"), out)
    print("the control for the longer input may run:", out["tor_may_run"])
    return 0


def cmd_planted(a) -> int:
    for t, v in json.loads(Path(a.file).read_text()).items():
        r = page(t, v)
        print("\n".join([f"== {NAME[t]}", *r["sentences"], f"tor_may_run {r['tor_may_run']}", json.dumps(r["classes"])]))
    return 0


# ------------------------------------------------------------------------------------------------- F8
def plant(g=2.0, d0=8.0, cost=3.0, sd=0.1, low=None, tor=None, csd=0.1) -> dict:
    """Three seeds with exact means: TO at 60, TOF at 60 + g, TA at 60 + d0. low: other values at the lowest-loss save. tor: TOR's mean over TO."""
    e = np.array([-1.0, 0.0, 1.0])
    one = lambda g, d0, cost, sd, tor, csd: {"TO": 60 + sd * e, "TOF": 60 + g + sd * e, "TA": 60 + d0 + sd * e, "cost": cost + csd * e, **({"TOR": 60 + tor + sd * e} if tor is not None else {})}
    base = dict(g=g, d0=d0, cost=cost, sd=sd, tor=tor, csd=csd)
    p = {"final": one(**base), "lowest_loss": one(**{**base, **(low or {})})}
    return {k: {s: [float(x) for x in p[s][k]] for s in SAVES} for k in p["final"]}


def cmd_test(a) -> int:
    e, h = 1e-6, welch([-.1, 0, .1], [-.1, 0, .1])[2]                         # h: the half-width at sd 0.1
    H = 3 * h                                                                 # at sd 0.3
    HC = paired([-.1, 0, .1])[2]
    C = {  # name: (planted, {sentence: must hold}, must not hold, tor_may_run)
        "gain, 1 point": (plant(1 + e), {0: ("scores higher on clouds, by 1.0", LONGER), 1: ("so it uses them",), 2: ("the arm with finer tokens wins back 1.0" + LONGER, "are left")}, ("under 1 point", "though", "not all"), True),
        "gain, just under 1": (plant(1 - e), {0: ("scores higher", "0.999999 points", "which is under 1 point", LONGER)}, ("though",), False),
        "gain, just clear": (plant(h + e), {0: ("scores higher",)}, ("three seeds do not show",), False),
        "gain, just not clear": (plant(h - e), {0: ("we did not find that finer tokens help", "ruled out"), 2: ("stays ahead by", "on the normal tokens it was 8.0 points [")}, ("wins back", "scores higher"), False),
        "none, upper end under 1": (plant(1 - H - e, sd=.3), {0: ("we did not find", "is ruled out")}, ("do not show",), False),
        "none, upper end over 1": (plant(1 - H + e, sd=.3), {0: ("three seeds do not show",)}, ("ruled out",), False),
        "a big gain that is not clear": (plant(2, sd=1.5), {0: ("three seeds do not show",)}, ("ruled out", "wins back"), False),
        "loss, just clear": (plant(-h - e), {0: ("scores lower on clouds, by 0.", "we do not know why", LONGER), 2: ("stays ahead",)}, ("help",), False),
        "loss, just not clear": (plant(-h + e), {0: ("we did not find",)}, ("scores lower",), False),
        "cost just 1": (plant(3, cost=1 + e), {1: ("so it uses them", "still scores 2.0 points above", "not all of the gain")}, ("not credited",), True),
        "cost clear, under 1": (plant(3, cost=1 - e), {1: ("Another picture's finer tokens cost it 0.999999 points", "which is under 1 point, so the gain is not credited to them"), 2: ("this arm wins back 3.0, not credited to its finer tokens",)}, ("so it uses them", "the arm with finer tokens wins back", "almost the same"), True),
        "cost not clear, upper end just under 1": (plant(3, cost=1 - 5 * HC - e, csd=.5), {1: ("reads almost the same", "so the gain is not credited to them"), 2: ("this arm wins back 3.0, not credited",)}, ("so it uses them", "settle"), True),
        "cost not clear, upper end just over 1": (plant(3, cost=1 - 5 * HC + e, csd=.5), {1: ("Three networks do not settle", "so the gain is not credited to them")}, ("almost the same", "so it uses them"), True),
        "c-consistency's costs": ({**plant(3), "cost": {s: [-1.5, .2, 2.8] for s in SAVES}}, {1: ("Three networks do not settle", "0.5 points [-4.9, 5.9]")}, ("almost the same",), True),
        "cost not clear": (plant(3, cost=2, csd=1.5), {1: ("do not settle whether it uses", "not credited to them"), 2: ("not credited to its finer tokens",)}, ("almost the same",), True),
        "cost just clear": (plant(3, cost=HC * 5 + e, csd=.5), {1: ("so it uses them", "not all of the gain")}, ("settle",), True),
        "cost just not clear": (plant(3, cost=HC * 5 - e, csd=.5), {1: ("do not settle",)}, ("so it uses them",), True),
        "cost equal to the gain or more": (plant(3, cost=3 + e), {1: ("so it uses them",)}, ("not all of the gain",), True),
        "cost just under the gain": (plant(3, cost=3 - e), {1: ("so it uses them", "not all of the gain")}, ("not credited",), True),
        "no gain, no use": (plant(0, cost=.2), {1: ("reads almost the same", "0.2 points [-0.05, 0.4]")}, ("credited", "not all of"), False),
        "worse than with another's": (plant(0, cost=-2), {1: ("does not read worse",)}, ("almost the same", "credited"), False),
        "distance just clear, gain": (plant(8 - h - e), {2: ("Of the 8.0 points [", "are left", LONGER)}, ("no longer",), True),
        "distance just not clear, gain": (plant(8 - h + e), {2: ("three seeds no longer tell", "it was 8.0 points [", LONGER)}, ("are left", "not credited"), True),
        "distance not clear, no gain": (plant(0, d0=.1), {2: ("Three seeds do not tell our network with finer tokens", "it was 0.1 points [")}, ("no longer", "wins back"), False),
        "distance closed, not credited": (plant(7.9, cost=.2), {2: ("three seeds no longer tell", LONGER + "; the gain is not credited to its finer tokens")}, ("wins back",), True),
        "ours ahead, not credited": (plant(9, cost=.2), {2: ("scores higher than TerraMind-B", LONGER + "; the gain is not credited to its finer tokens")}, ("no longer",), True),
        "ours ahead": (plant(9, cost=10), {2: ("On validation, with finer tokens our network scores higher than TerraMind-B reading its own input, by 1.0", LONGER)}, ("are left", "not credited"), True),
        "ours ahead, no gain": (plant(0, d0=-1), {2: ("On validation, with finer tokens our network scores higher than",)}, ("stays ahead",), False),
        "the other save differs": (plant(2, low=dict(g=0.0)), {0: ("scores higher", ". At the lowest-loss save, though: On clouds we did not find"), 2: ("though: TerraMind-B reading its own input stays ahead",)}, (), True),
        "only the other save gains": (plant(0, low=dict(g=2.0)), {0: ("we did not find", "though: With finer tokens our network scores higher")}, (), False),
        "parts, both": (plant(3, tor=1), {0: ("scores higher",), 3: ("Of the 3.0 points, 1.0 points [", "come with the longer input alone", "2.0 points [", "the longer input's part is clear, the finer tokens' part is clear")}, (LONGER, "sum of", "though"), True),
        "parts, only finer": (plant(3, tor=.05), {3: ("the longer input's part is not clear, the finer tokens' part is clear",)}, (LONGER,), True),
        "parts, finer clear but not used": (plant(3, tor=1, cost=.2), {3: ("the finer tokens' part is clear, though another picture's finer tokens do almost as well",)}, (LONGER, "settled"), True),
        "parts, finer clear, cost clear but under 1": (plant(3, tor=1, cost=.5), {3: ("the finer tokens' part is clear, though another picture's finer tokens cost it under 1 point",)}, (LONGER, "almost as well", "settled"), True),
        "parts, finer clear, use not settled": (plant(3, tor=1, cost=2, csd=1.5), {3: ("the finer tokens' part is clear, though it is not settled that it uses this picture's",)}, (LONGER, "almost as well"), True),
        "parts, only longer": (plant(3, tor=2.95), {3: ("the longer input's part is clear, the finer tokens' part is not clear",)}, (LONGER,), True),
        "parts, neither": (plant(1.2, tor=.6, sd=.28), {3: ("neither part alone is shown",)}, ("part is",), True),
        "parts, a cost": (plant(3, tor=-1), {3: ("The 3.0 points are the sum of -1.0 points [", "the longer input's part is a clear cost")}, ("Of the 3.0 points, ",), True),
    }

    def holds(r, want, never, tor):
        return all(i < len(r["sentences"]) and w in r["sentences"][i] for i, ws in want.items() for w in ws) and not any(w in s for s in r["sentences"] for w in never) and r["tor_may_run"] == tor and any("save, though" in s for s in r["sentences"]) == any("though:" in w or "save, though" in w for ws in want.values() for w in ws)
    R = {k: page("cloudsen12", v[0]) for k, v in C.items()}
    bad = [k for k, v in C.items() if not holds(R[k], *v[1:])]
    names = list(C)
    key = ("gain", "use", "left", "parts")
    other = lambda k, j: any(R[k]["classes"][s].get(key[i]) != R[j]["classes"][s].get(key[i]) for i in C[k][1] for s in SAVES)
    pairs = [(k, j) for k in names for j in names if other(k, j)]             # every case with another outcome in a sentence that is tested
    ctrl = [f"{j} passed as {k}" for k, j in pairs if holds(R[j], *C[k][1:])]
    import finer_four_train as T
    x, y = np.random.default_rng(0).normal(60, 1, (2, 3))
    same = np.allclose(welch(x, y), T.F.welch([(1, x), (-1, y)]), atol=1e-12)
    ends = {v: any(c[s]["gain"] == v for c in (r["classes"] for r in R.values()) for s in SAVES) for v in ("higher", "higher, small", "lower", "none, ruled out", "none")}
    r = {"ok": not bad and same and all(ends.values()), "ctrl": not ctrl and len(pairs) > 500, "cases": len(C), "pairs_that_must_fail": len(pairs), "failed": bad, "another_case_passed": ctrl, "welch_is_the_frozen_one": bool(same), "every_outcome": ends, "code": T.F.sha(__file__), "when": T.F.now()}
    T.F.put(T.OUT / "gate_read.json", r)
    for k in bad:
        print(k, "\n  ", "\n   ".join(R[k]["sentences"]))
    print(json.dumps(r, indent=1))
    if a.show:
        for k in names:
            print(f"-- {k}\n   " + "\n   ".join(R[k]["sentences"]))
    return 0 if r["ok"] and r["ctrl"] else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    s = q.add_parser("read")
    s.add_argument("--tasks", nargs="+", choices=tuple(NAME), default=list(NAME))
    s.add_argument("--with-tor", action="store_true")
    q.add_parser("planted").add_argument("file")
    q.add_parser("test").add_argument("--show", action="store_true")
    a = p.parse_args()
    return {"read": cmd_read, "planted": cmd_planted, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
