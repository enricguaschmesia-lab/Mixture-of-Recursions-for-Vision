#!/usr/bin/env python
"""Paper C: the read of terramind_ft_adapters2.py's runs, by the rule written before that code (plan, Sections 20.2 and 20.7). CPU, `mor` env.

    count  [--renewed]     every chosen run's counts from its test maps, and the pixels that contradict the tree where L3 is wrong; --renewed: from the maps
                           drawn with renewed averages, in a folder of links beside the others
    read                   the sentences, once
    test                   every sentence on planted numbers -> gate_read.json
The differences, their words and the measure of contradictions are the first try's (terramind_ft_adapters.py), whose runs never gave a result to read. New here:
what the adapters' rate changes in the words, the runs that do not count, how the pair of rates was chosen, the number format alone, and sentences that must
also hold with renewed averages.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft_adapters2 as B                                                    # noqa: E402

A, S, SAVES = B.A, B.S, B.SAVES
CODE = hashlib.sha256(Path(__file__).read_bytes() + B.CODE.encode()).hexdigest()
OWN = B.ADAPTERS[0]                                                                   # our recipe's rate for the adapters, 3e-3
FAIL = "the read is invalid: "
E, W_, P = "every weight or adapters", "our way of writing the map", "the parts"
FIT = ("levels fit the tree, every weight against adapters", "levels fit the tree, adapters against our separate maps")
CON = {"heads": "contradictions where L3 is wrong, every weight against adapters", "seq": "contradictions where L3 is wrong, one sequence against adapters", "vote": "contradictions where L3 is wrong, the vote of 8 against adapters"}


def runs() -> tuple:
    c = B.chosen()
    return [n for n in c if "adapters" in n], [n for n in c if "pretrained" in n]


A.chosen, A.every_runs = (lambda: runs()[0]), (lambda titan=False: (runs()[1], S.OUT))   # the first try's functions, asked for this try's runs


# -------------------------------------------------------------------------------------------------------- the words
def rated(words: dict, rate: float) -> dict:
    """The adapters' rate in the sentences: O against O_a holds at the best rate we found; if that is not our recipe's, O_a against S holds the change of rate too."""
    out = {k: t.replace("with its training", "with its training and its adapters' rate") if rate != OWN else t for k, t in words.items()}
    out[E] += f" (adapters at the best rate we found, {rate:g})"
    return out


bare = lambda t: re.sub(r"[+-]?\d+\.\d+", "#", t)                                    # the words of a sentence, without its decimals


def both_ways(stored: str, again: str | None) -> str:
    """A sentence stands only if its words also hold with the decoders' running averages renewed, where renewing them matters. Its numbers may move."""
    if again is None:
        return stored
    if bare(stored) != bare(again):
        return f"No finding, since the running averages decide it. As stored: {stored} | Renewed: {again}"
    return f"{stored} (also with the decoders' running averages renewed)" if stored == again else f"{stored} (the same words with the decoders' running averages renewed, which reads: {again})"


pair = lambda c: f"adapters {c[0]:g}, decoders {c[1]:g}"
at_seed = lambda k: f"{pair(k)}, seed {k[2]}"


def without(words: dict, r: dict) -> dict:
    """A seed of the chosen pair that is left out raises the adapters' score: said in every sentence, and which way it pushes."""
    n = sum(k[:2] == r["choice"] for k in r["came_apart"])
    if not n:
        return words
    t = f". {n} of the {n + len(r['seeds'])} seeds of the adapters did not stay healthy and {'is' if n == 1 else 'are'} left out"
    way = {E: ", which makes the gain from training every weight look smaller", W_: ", which makes pixels look better against our way of writing the map", P: ", which moves points from the first part to the second"}
    return {k: x + t + way.get(k, "") for k, x in words.items()}


def no_count(r: dict, why: dict) -> str:
    """The runs that count for nothing, by name and reason. why: every run with adapters -> its fault, or None."""
    if not r["came_apart"]:
        return f"All {len(why)} runs with adapters were healthy"
    n = sum(k[:2] == r["choice"] for k in r["came_apart"])
    t = f"{len(r['came_apart'])} of the {len(why)} runs with adapters {'does' if len(r['came_apart']) == 1 else 'do'} not count and {'has' if len(r['came_apart']) == 1 else 'have'} no score: " + "; ".join(f"{at_seed(k)} ({why[tuple(k)]})" for k in r["came_apart"])
    t += f". At the chosen rates that is {n} of {n + len(r['seeds'])} seeds, so the score holds for the seeds that stayed healthy" if n else ". None of them is at the chosen rates"
    return t + (f". The best pair at seed 42 ({'; '.join(map(pair, r['dropped']))}) was dropped because its second seed did not stay healthy" if len(r["dropped"]) == 1 else
                f". Better pairs at seed 42 ({'; '.join(map(pair, r['dropped']))}) were dropped because their second seeds did not stay healthy" if r["dropped"] else "")


def cause(why: dict) -> str:
    """The first try's cell with only the number format changed: one seed of one pair of rates."""
    k = (OWN, B.DECODERS[0], 42)
    if k not in why:
        return "Not tested: the run at our recipe's rate is not there"
    head = f"At our recipe's adapter rate ({pair(k)}, seed 42) the first try's run came apart in 16-bit floats with a range of 65,504, which need a loss scale. "
    return head + ("In bf16, which has a larger range and no loss scale, the same run stayed healthy to its last epoch (one seed)" if why[k] is None else
                   f"Changing the number format alone, and with it leaving out the loss scale, did not keep this run healthy: in bf16 it {why[k]} (one seed)")


def searched(r: dict) -> str:
    """How the pair of rates was chosen, and what the search did not look at."""
    (a, d), q, lead = r["choice"], r["next"], r["lead"]
    t = f"Adapters {a:g}, decoders {d:g}, seeds {', '.join(map(str, r['seeds']))}, out of {len(r['tried'])} pairs tried at seed 42"
    if r["dropped"]:
        t += f"; {' and '.join(map(pair, r['dropped']))} did better at that seed and {'was' if len(r['dropped']) == 1 else 'were'} dropped, because the second seed did not stay healthy"
    if q:
        far = f"{q['behind']:.1f} points behind {'it' if lead == r['choice'] else pair(lead)} at seed 42"
        t += {"not needed": f"; the next best ({pair(q['pair'])}) was {far}, so it got no second seed",
              "healthy": f"; the next best ({pair(q['pair'])}) was only {far}, so both got a second seed, and " + ("over the two seeds the order stayed" if lead == r["choice"] else "over the two seeds it came out ahead"),
              "not healthy": f"; the next best ({pair(q['pair'])}) was only {far}, but its second seed did not stay healthy",
              "not run": f"; **the next best ({pair(q['pair'])}) was only {far}, and the hours did not hold its second seed. So a better pair may have been missed, which would make the gain from training every weight look larger**"}[q["second_seed"]]
    t += "; the adapters' rate is our recipe's own, and a higher one was not tried" if a == OWN else f"; the adapters' rate is not our recipe's ({OWN:g})"
    t += "; **the lowest adapters' rate tried, so a lower one could do better**" if r["at_an_end"][0] else ""
    t += f"; **the {r['at_an_end'][1]} decoders' rate tried at these adapters**" if r["at_an_end"][1] else ""
    return t + (f"; the hours ended before {' and '.join(map(at_seed, r['missing']))} ran" if "missing" in r else "")


# --------------------------------------------------------------------------------------------------------- the read
def folder_of(renewed: bool) -> Path:
    return S.OUT / "renewed" if renewed else S.OUT


def links() -> Path:
    """A folder of links in which the renewed maps carry the plain names. What the job said about its hours goes with them, since it is part of the rule."""
    d = folder_of(True)
    for f in sorted((S.OUT / "runs").glob("ours_*_bf16_*/done.json")):
        to = d / "runs" / f.parent.name
        to.mkdir(parents=True, exist_ok=True)
        for x, y in [("done.json", f)] + [(f"maps_test_{s}", f.parent / f"maps_test_{s}_renewed") for s in SAVES]:
            if y.exists() and not (to / x).exists():
                (to / x).symlink_to(y)
    for x in (B.OVER, B.SHORT):
        if (S.OUT / x).exists() and not (d / x).exists():
            (d / x).symlink_to(S.OUT / x)
    return d


def tested() -> None:
    f = S.OUT / "gate_read.json"
    g = json.loads(f.read_text()) if f.exists() else {}
    if not (g.get("ok") and g.get("code_sha256") == CODE):
        raise SystemExit("the checks on the sentences have not passed on this version")


def cmd_count(a) -> int:
    if a.renewed:
        d = links()
        return subprocess.run([sys.executable, __file__, "count"], env={**{k: v for k, v in os.environ.items() if k != "TMFT_OUT"}, "TMFT_SAME_OUT": str(d)}).returncode
    return A.cmd_count(a)


def one_way(folder: Path, W, RD) -> dict:
    """Both saves' differences and words, read from one folder of counts."""
    ad, all_ = runs()

    def stats(who: str, f: Path, way: str = "alone") -> dict:
        RD.COUNTS = f / "counts"
        return RD.stats(RD.load(who, way), W)
    out, keep = {}, S.OUT
    for sv in SAVES:
        st = {k: [stats(f"{n}@{sv}", folder) for n in ns] for k, ns in (("ad", ad), ("all", all_))}
        wrong = {n: stats(f"{n}@{sv}", folder, "wrong")["miou3"][0] / max(x["miou3"][0], 1e-9) for k, ns in (("ad", ad), ("all", all_)) for n, x in zip(ns, st[k])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(FAIL + f"another crop's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, S.BASE) for o in RD.OURS]), "own_seq": RD.mean([stats(o, S.BASE, "sequence") for o in RD.OURS])}
        r = A.one_save(m, RD) | {"seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in m.items()}, "another_crop_share": wrong}
        r["free"] = {w: {k: {q: x["seeds"] for q, x in RD.mean([stats(n if k == "own" else f"{n}@{sv}", f, w) for n in ns]).items() if q in S.KEYS}
                         for k, ns, f in (("ad", ad, folder), ("all", all_, folder), ("own", list(RD.OURS), S.BASE))} for w in ("tree", "path")}
        try:
            S.OUT = folder
            r["contradictions"] = A.contradictions(W, sv)
        finally:
            S.OUT = keep
        r["words"] |= {CON[k]: x["words"] for k, x in r["contradictions"].items()}
        if folder == S.OUT:                                                           # the format alone: O in bf16 minus O as first repeated, on A100s both
            old = RD.mean([stats(f"ours_pretrained_lr{B.O_RATE:g}_s{s}@{sv}", A.A100) for s in (42, 43)])
            r["format"] = {k: RD.compare(m["all"], old, k) for k in ("miou3", "agree")}
        out[sv] = r
    return out


def cmd_read(a) -> int:
    B.gated()
    tested()
    import terramind_ft as TF
    import terramind_ft_read as RD
    if (S.OUT / "read.json").exists():
        raise SystemExit("read already: this read happens once")
    ad, all_ = runs()
    ref = {s: json.loads((S.BASE / "runs" / S.STORED.format(s) / "done.json").read_text()) for s in (42, 43, 44)}
    done = {n: json.loads((S.OUT / "runs" / n / "done.json").read_text()) for n in ad + all_}
    bad = [n for n, d in done.items() if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or "A100" not in d["gpu"] or d["cfg"].get("numbers") != "bf16"
           or d["cfg"].get("adapters") != ([A.RANK, A.ALPHA, B.key(n)[1], 0.0] if n in ad else None)]
    if bad:
        raise SystemExit(FAIL + f"other crops, another loop, another card, another number format or other adapters: {bad}")
    W, ways = RD.R.boot_weights(RD.SCENES), {"stored": one_way(S.OUT, RD.R.boot_weights(RD.SCENES), RD)}
    if B.matters():
        ways["renewed"] = one_way(folder_of(True), W, RD)
    q, why = B.state(), B.faults()
    said = {w: rated({k: S.both(r["score"]["words"][k], r["loss"]["words"][k]) for k in r["score"]["words"]}, q["choice"][0]) for w, r in ways.items()}
    words = without({k: both_ways(t, said["renewed"][k] if "renewed" in said else None) for k, t in said["stored"].items()}, q)
    fm = ways["stored"]["score"]["format"]["miou3"]
    words |= {"the rates": searched(q), "runs that do not count": no_count(q, why), "what the number format does": cause(why),
              "how low the runs read here went, from epoch 3 on (mean mIoU on the selection crops)": "; ".join(f"{n} {min(B.mean(v) for e, v in done[n]['miou'].items() if int(e) >= B.FROM):.1f}" for n in ad + all_),
              "the format alone, every weight (described, decides nothing)": f"bf16 minus the 16-bit floats of the first runs, both on A100s: {fm['difference']:+.1f} at L3 [{fm['ci'][0]:+.1f}, {fm['ci'][1]:+.1f}]"}
    if len(ad) > 2:
        words["seeds"] = "The scores with adapters use three seeds, the contradictions two (42 and 43)"
    TF.put(S.OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {"ad": ad, "all": all_}, "words": words, "rate": q, "ways": ways, "values": {n: json.loads((S.OUT / "runs" / n / "values.json").read_text()) for n in ad + all_}})
    md = [f"# Every weight against adapters, on our decoder, second try ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    for w, r in ways.items():
        md += S.beside(r, tuple(A.PAIRS), "" if w == "stored" else ", averages renewed")
        md += [f"- *{CON[k]}{'' if w == 'stored' else ', averages renewed'}, {'best-scoring' if s == 'score' else 'lowest-loss'} save:* {r[s]['contradictions'][k]['size']}" for k in CON for s in SAVES]
    md += ["- *cards:* every weight and adapters on A100s; our own way was trained and wrote its tokens on A100s, and its maps are decoded alike on either workstation card", S.HEAD_TEST]
    title = {"all": "O, every weight", "ad": "O_a, adapters", "own": "S, our own way, each level alone", "own_seq": "S, our own way, coarse to fine, the vote of 8"}
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for w, x in ways.items():
        for sv, r in x.items():
            md += ["", f"## {'Best-scoring' if sv == 'score' else 'Lowest-loss'} save, averages {'as stored' if w == 'stored' else 'renewed'}, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
            md += [f"| {title[k]} | {row(r['seeds'][k])} |" for k in title] + [f"| {title[k]}, {'parents from the tree' if f == 'tree' else 'best path'} | {row(s)} |" for f, y in r["free"].items() for k, s in y.items()]
            for n, y in r["differences"].items():
                md += ["", f"**{n}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in y.items())]
    (S.OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the test
def in_a_folder() -> bool:
    """On made-up runs in a folder of their own: the links give the same choice also when a step beyond was left out, or the hours ended; and the read
    refuses while the sentences' own checks have not passed on this version."""
    import tempfile
    keep, fine = S.OUT, []

    def ask(f):
        try:
            return f() or "goes on"
        except SystemExit as x:
            return f"stops: {x}"
    lowest = [(("O_a", a, 1e-4, 42), v) for a, v in zip(B.ADAPTERS, (45, 46, 50))] + [(("O_a", 3e-4, 5e-4, 42), 44), (("O_a", 3e-4, 1e-4, 43), 50)]
    ended = [(("O_a", a, 1e-4, 42), v) for a, v in zip(B.ADAPTERS, (45, 50, 49))] + [(("O_a", 1e-3, 5e-4, 42), 44), (("O_a", 1e-3, 1e-4, 43), 50)]
    try:
        for flag, plan in ((B.SHORT, lowest), (B.OVER, ended)):
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                for k, v in plan + [(("O", 0.0, 1e-4, 42), 53), (("O", 0.0, 1e-4, 43), 54)]:
                    d, m = S.OUT / "runs" / B.name(*k), {str(e): {"L1": v, "L2": v, "L3": v} for e in range(1, 26)}
                    d.mkdir(parents=True)
                    (d / "done.json").write_text(json.dumps({"run": d.name, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 25, "miou": m, "hist": dict.fromkeys(m, 0.5)}))
                fine.append(str(ask(B.chosen)).startswith("stops"))                   # without the job's word it asks for one more run
                (S.OUT / flag).write_text("x")
                here, there = B.chosen(), links()
                S.OUT = there
                fine.append(B.chosen() == here and len(here) == 4)
                (there / flag).unlink()                                               # control: a folder of links without that word asks for the run again
                fine.append(str(ask(B.chosen)).startswith("stops"))
                for g, want in ((None, "stops"), ({"ok": False, "code_sha256": CODE}, "stops"), ({"ok": True, "code_sha256": "0"}, "stops"), ({"ok": True, "code_sha256": CODE}, "goes on")):
                    if g:
                        (S.OUT / "gate_read.json").write_text(json.dumps(g))
                    fine.append(ask(tested).startswith(want))
    finally:
        S.OUT = keep
    return all(fine)


def cmd_test(a) -> int:
    import terramind_ft as TF
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.8, n) for k in ("all", "ad", "own")}

    def arm(k, l3, gap=0.4, agree=0.9):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], 1.0) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}
    play = lambda o, oa, rate, s=23.6: rated(A.one_save({"all": arm("all", o, agree=0.95), "ad": arm("ad", oa, agree=0.95), "own": arm("own", s, agree=0.80)}, RD)["words"], rate)
    own, low = play(34.9, 28.0, OWN), play(34.9, 28.0, 1e-3)
    ok = {}
    ok["the words are the first try's"] = own[W_] == A.REST["higher"] and own[E] == A.EVERY["higher"] + " (adapters at the best rate we found, 0.003)" and tuple(own) == (E, W_, P, *FIT)
    ok["another rate is named in every sentence on what is left"] = low[W_] == A.REST["higher"].replace("with its training", "with its training and its adapters' rate") and "and its adapters' rate" in low[P] and "and its adapters' rate" not in own[P]
    ok["every REST sentence can carry the rate"] = all("with its training" in t for t in A.REST.values())
    ok["the parts add up"] = "+11.3 points" in own[P] and "+6.9 with every weight" in own[P] and "+4.4 with pixels" in own[P]
    ok["no size of what adapters cost"] = not any("cost" in t for x in (own, low) for t in x.values())
    t = {k: both_ways("a", x) for k, x in (("not needed", None), ("the same", "a"), ("another", "b"))}
    ok["renewed averages"] = t == {"not needed": "a", "the same": "a (also with the decoders' running averages renewed)", "another": "No finding, since the running averages decide it. As stored: a | Renewed: b"}
    moved, fallen = both_ways(own[P], play(34.8, 28.0, OWN)[P]), both_ways(own[P], play(34.9, 26.0, OWN)[P])
    ok["numbers may move, words may not"] = "+11.3 points" in moved and "+11.2 points" in moved and "No finding" not in moved and fallen.startswith("No finding") and "Both clear the bar" in fallen and "Only the first clears the bar" in fallen
    sc = lambda m: (m, m)
    first = {(3e-3, 1e-4, 42): None, (1e-3, 1e-4, 42): sc(50), (3e-4, 1e-4, 42): sc(46), (1e-3, 5e-4, 42): sc(45)}
    near = {**first, (3e-4, 1e-4, 42): sc(49), (1e-3, 1e-4, 43): sc(50)}
    cases = {"none": {**first, (3e-3, 1e-4, 42): sc(47), (1e-3, 1e-4, 43): sc(50)}, "another rate": {**first, (1e-3, 1e-4, 43): sc(50)}, "a seed of the chosen pair": {**first, (1e-3, 1e-4, 43): sc(54), (1e-3, 1e-4, 44): None},
             "our recipe's rate": {**first, (3e-3, 1e-4, 42): sc(54), (3e-3, 5e-4, 42): sc(48), (3e-3, 1e-4, 43): sc(54)}, "one below": {**first, (3e-4, 1e-4, 42): sc(51), (3e-4, 5e-4, 42): sc(40), (1e-4, 1e-4, 42): sc(54), (1e-4, 1e-4, 43): sc(54)},
             "decoders want more": {**first, (1e-3, 5e-4, 42): sc(51), (1e-3, 2.5e-3, 42): sc(55), (1e-3, 2.5e-3, 43): sc(55)}, "the best pair dropped": {**first, (1e-3, 1e-4, 43): None, (3e-4, 1e-4, 43): sc(46), (1e-3, 5e-4, 43): sc(44)},
             "two dropped": {**first, (1e-3, 1e-4, 43): None, (3e-4, 1e-4, 43): None, (1e-3, 5e-4, 43): sc(45)}, "close, the order stays": {**near, (3e-4, 1e-4, 43): sc(48)}, "close, the order turns": {**near, (1e-3, 1e-4, 43): sc(47.5), (3e-4, 1e-4, 43): sc(51)},
             "close, its second seed fails": {**near, (3e-4, 1e-4, 43): None}}
    r = {k: B.search(d) for k, d in cases.items()} | {"close, no hours": B.search(near, over=True), "the hours ended": B.search({k: v for k, v in cases["a seed of the chosen pair"].items() if k[2] != 44}, over=True)}
    cases |= {"close, no hours": near, "the hours ended": {k: v for k, v in cases["a seed of the chosen pair"].items() if k[2] != 44}}
    why = {k: {q: None if v else "read under 30 after epochs 3 and 4" for q, v in d.items()} for k, d in cases.items()}
    if any("choice" not in x for x in r.values()):
        raise SystemExit(f"a made-up case has no choice: { {k: x for k, x in r.items() if 'choice' not in x} }")
    said, q, c = {k: no_count(r[k], why[k]) for k in cases}, {k: searched(r[k]) for k in cases}, {k: cause(w) for k, w in why.items()}
    lost = {k: without(own, r[k]) for k in cases}
    ok["every run healthy"] = said["none"] == "All 5 runs with adapters were healthy"
    ok["a run at other rates"] = said["another rate"] == "1 of the 5 runs with adapters does not count and has no score: adapters 0.003, decoders 0.0001, seed 42 (read under 30 after epochs 3 and 4). None of them is at the chosen rates"
    ok["a seed at the chosen rates"] = said["a seed of the chosen pair"].endswith("At the chosen rates that is 1 of 3 seeds, so the score holds for the seeds that stayed healthy") and "2 of the 6 runs with adapters do not count and have no score" in said["a seed of the chosen pair"]
    ok["the best pair dropped is said"] = "The best pair at seed 42 (adapters 0.001, decoders 0.0001) was dropped because its second seed did not stay healthy" in said["the best pair dropped"] and "Better pairs at seed 42 (adapters 0.001, decoders 0.0001; adapters 0.0003, decoders 0.0001) were dropped" in said["two dropped"] \
        and sum("dropped" in x for x in said.values()) == 2 and r["the best pair dropped"]["choice"] == [3e-4, 1e-4] and "adapters 0.001, decoders 0.0001 did better at that seed and was dropped" in q["the best pair dropped"]
    ok["which way a missing seed pushes"] = all(("left out" in x) == (k == "a seed of the chosen pair") for k, w in lost.items() for x in w.values()) and (z := lost["a seed of the chosen pair"])[E].endswith("1 of the 3 seeds of the adapters did not stay healthy and is left out, which makes the gain from training every weight look smaller") \
        and z[W_].endswith("look better against our way of writing the map") and z[P].endswith("moves points from the first part to the second") and all(z[k].endswith("left out") for k in FIT)
    ok["our recipe's rate is named as such"] = "our recipe's own, and a higher one was not tried" in q["our recipe's rate"] and "is not our recipe's (0.003)" in q["another rate"] and "is not our recipe's" not in q["our recipe's rate"]
    ok["the ends"] = "the lowest adapters' rate tried" in q["one below"] and not any("the lowest adapters' rate tried" in q[k] for k in ("none", "our recipe's rate", "decoders want more")) and "the highest decoders' rate tried" in q["decoders want more"] and "the only decoders' rate tried" in q["one below"]
    ok["the next best"] = {k for k, x in q.items() if "so it got no second seed" in x} == {"none", "another rate", "a seed of the chosen pair", "our recipe's rate", "one below", "decoders want more", "the hours ended"} \
        and "the next best (adapters 0.0003, decoders 0.0001) was only 1.0 points behind it at seed 42, so both got a second seed, and over the two seeds the order stayed" in q["close, the order stays"] \
        and "the next best (adapters 0.0003, decoders 0.0001) was only 1.0 points behind adapters 0.001, decoders 0.0001 at seed 42, so both got a second seed, and over the two seeds it came out ahead" in q["close, the order turns"] \
        and r["close, the order turns"]["choice"] == [3e-4, 1e-4] and "but its second seed did not stay healthy" in q["close, its second seed fails"] \
        and [k for k, x in q.items() if "a better pair may have been missed, which would make the gain from training every weight look larger" in x] == ["close, no hours"] and "healthy" == r["the best pair dropped"]["next"]["second_seed"]
    ok["the hours ended"] = q["the hours ended"].endswith("the hours ended before adapters 0.001, decoders 0.0001, seed 44 ran") and q["close, no hours"].endswith("the hours ended before adapters 0.0003, decoders 0.0001, seed 43 ran") and sum("the hours ended" in x for x in q.values()) == 2
    ok["the number format"] = "stayed healthy to its last epoch (one seed)" in c["none"] and "did not keep this run healthy: in bf16 it read under 30 after epochs 3 and 4 (one seed)" in c["another rate"] and "spoils" not in c["another rate"] and all("loss scale" in x for x in c.values()) and cause({}).startswith("Not tested")
    ok["links and refusals"] = in_a_folder()
    texts = [*A.EVERY.values(), *A.REST.values(), *(low[k] for k in (E, W_)), *t.values(), moved, fallen, *set(said.values()), *set(q.values()), *set(c.values())]
    ok["all sentences differ"] = len(set(texts)) == len(texts) and len(set(q.values())) == len(q) - 1 and q["another rate"] == q["a seed of the chosen pair"]      # a lost third seed is not part of the choice
    ctrl = {"another rate's words do not fit": low[W_] != own[W_], "another case's do not fit": said["none"] != said["another rate"] and c["none"] != c["another rate"], "compared whole, moved numbers would undo a finding": own[P] != play(34.8, 28.0, OWN)[P]}
    good = all(ok.values()) and all(ctrl.values())
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(S.OUT / "gate_read.json", {"when": TF.now(), "ok": good, "code_sha256": CODE, "checks": ok, "controls": ctrl})
    print(json.dumps({"ok": good, "checks": len(ok), "failed": [k for k, v in {**ok, **ctrl}.items() if not v], "words": own, "rates": q["close, no hours"], "do not count": said["the best pair dropped"], "format": c["another rate"]}, indent=1))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("count", "read", "test")}
    p["count"].add_argument("--renewed", action="store_true")
    a = ap.parse_args()
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
