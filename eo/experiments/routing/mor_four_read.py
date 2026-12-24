#!/usr/bin/env python
"""The four-depth read (2026-12-23): where a router trained without a price sends tokens when 1..4 passes are on offer, and
which depth is best when every token is forced to one. CPU. The rule was written before any of these runs existed.

    python eo/experiments/routing/mor_four_read.py selftest
    python eo/experiments/routing/mor_four_read.py source --run-dir <r4_mx run> [--depths 4] [--out <json>]      R4's shares, 1-990
    python eo/experiments/routing/mor_four_read.py read --run-42 DIR --run-43 DIR [--forced DIR] [--depths 5 --four <json>] --out <json>
        --forced: captures <tag>_<e1|pastis>_ck<990|3300> of the random routers, tags R4_42 and R4_43 (router_info's format)
    python eo/experiments/routing/mor_four_read.py cells --cell NAME=DIR ... --out <json>      early tables, 1291-1390 only

6a  one run's class from the body positions' shares (two decimals, equality passes nothing): one depth (d); two and three (each
    at least 0.10); past two; the split seen with three depths (S1GRD at one, the rest pooled at two); elsewhere. Its label:
    as before (one depth 2, the split), then up (S1GRD left out: at least 0.10 past two, at most 0.10 at one), else other
6b  the two runs' labels           6c  the forced depths against two passes, margin 0.001 nats with 95% intervals over rows
6d  the answer from both, 6c read at checkpoint 990           beside: each exit's loss in the router's first 100 updates
`source` reads any number of depths; the classes and the answers are written for four and for five (its own rule, --depths 5) and refuse others.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import mor_hx_read as H      # noqa: E402
import mor_hxnp_read as N    # noqa: E402

D4, ONE, MARGIN = 4, 0.90, 0.001
SWITCH, LAST = 990, 3300
WINDOWS = {"anneal": (2971, 3300), "late": (1981, 2970), "early": (1291, 1390)}
SPLIT = "S1GRD"
FIRST = (991, 1090)                       # the router's first 100 updates


def over(x) -> bool:
    return round(float(x), 2) > ONE + 1e-12


def need(shares, what, d=D4):
    if len(shares) != d:
        raise ValueError(f"{what}: {len(shares)} depths, not {d}")


# ================================================================================================ 6a, 6b
def run_class(mods: dict) -> dict:
    """mods {modality: {n, shares}} -> the class, the pooled shares, the modalities' shares."""
    D = len(next(iter(mods.values()))["shares"])
    if D not in (4, 5):
        raise ValueError(f"{D} depths: the classes are written for four and for five")
    for m, v in mods.items():
        need(v["shares"], m, D)

    def pooled(ms):
        c = sum(np.asarray(mods[m]["shares"], dtype=np.float64) * mods[m]["n"] for m in ms)
        return c / c.sum()
    al, d = pooled(mods), None
    d = int(np.argmax(al)) + 1
    rest = [m for m in mods if m != SPLIT]
    if over(al[d - 1]):
        k = f"one depth ({d})"
    elif over(al[1] + al[2]) and min(round(float(x), 2) for x in al[1:3]) >= 0.10:
        k = "two and three"
    elif over(al[2:].sum()):
        k = "past two"
    elif SPLIT in mods and rest and over(mods[SPLIT]["shares"][0]) and over(pooled(rest)[1]):
        k = "slide-61 split"
    elif D == 5 and over(al[1:].sum()) and round(float(al[1]), 2) >= 0.10 and round(float(al[2:].sum()), 2) >= 0.10:
        k = "two and beyond"
    else:
        k = "elsewhere"
    each = all(over(max(v["shares"])) for v in mods.values())
    three = sorted(m for m, v in mods.items() if (over(v["shares"][2]) if each else round(float(v["shares"][2]), 2) >= 0.10))
    no_s1 = pooled(rest) if rest else al                                        # the label leaves S1GRD out
    deep, at1 = round(float(no_s1[2:].sum()), 2), round(float(no_s1[0]), 2)
    label = "as before" if k in ("one depth (2)", "slide-61 split") else "up" if deep >= 0.10 and at1 <= 0.10 else "other"
    used = {m: [d + 1 for d, x in enumerate(v["shares"]) if round(float(x), 2) >= 0.10] for m, v in mods.items()}
    return {"class": k, "label": label, "at_the_middle": bool(D == 5 and over(no_s1[2])), "to_three": three, "used": used, "without_s1grd": {"past_two": deep, "one": at1}, "how": ("by modality" if each else "within modalities") if k in ("two and three", "two and beyond") or D == 5 else None,
            "shares": [round(float(x), 4) for x in al], "mean_passes": round(float((al * np.arange(1, D + 1)).sum()), 4),
            "modalities": {m: [round(float(x), 4) for x in v["shares"]] for m, v in mods.items()}}


def two_runs(a: dict, b: dict) -> dict:
    """6b from two run_class results. The runs are not paired by seed with the three-depth runs: the pair of outcomes is read."""
    ks, ls = sorted((a["class"], b["class"])), {a["label"], b["label"]}
    D = len(a["shares"])
    if len(b["shares"]) != D:
        raise ValueError("the two runs have different numbers of depths")
    nth = {4: "fourth", 5: "fourth and a fifth"}[D]
    if ls == {"as before"}:
        t = {("one depth (2)",) * 2: f"Offered a {nth} depth, the router still gives nearly every token two passes.",
             ("one depth (2)", "slide-61 split"): "One run splits off the radar, the other stays at two, as with three depths.",
             ("slide-61 split",) * 2: "Both runs split off the radar, as one of the two did with three depths."}[tuple(ks)]
        return {"reading": "as before", "text": t, "common_table": ks[0] == ks[1]}
    if ls == {"up"}:
        def name(x):
            return x["class"] if x["class"] != "elsewhere" else "mixed depths: " + ", ".join(f"{m} at {'/'.join(map(str, v))}" for m, v in x["used"].items())
        same = a["class"] == b["class"] and (a["class"] != "two and three" or (a["how"], a["to_three"]) == (b["how"], b["to_three"])) and (
            (a["class"] != "elsewhere" and D == 4) or a["used"] == b["used"])
        if a["at_the_middle"] and b["at_the_middle"]:
            off = {q: x["used"][SPLIT] for q, x in (("first", a), ("second", b)) if SPLIT in x["used"] and x["used"][SPLIT] != [3]}
            return {"reading": "at the middle", "text": "With five depths both routers give nearly every token three passes, the middle"
                    + (f"; {SPLIT} is apart: {off}." if off else "."), "common_table": same}
        return {"reading": "up", "text": f"Two is not special: with a {nth} depth, tokens go past two ({name(a)}; {name(b)})."
                + ("" if same else " There is no common table."), "common_table": same}
    return {"reading": "differs, or other", "text": "Each run is described by modality" + (
        "; both at one speaks against the middle idea." if ks == ["one depth (1)"] * 2 else "."), "common_table": False}


# ================================================================================================ 6c
def forced_unit(d: Path, depths: int = D4) -> dict:
    """A capture's loss per row at each forced depth, the gate draws averaged; exactly 1..depths required."""
    cap = json.loads((Path(d) / "capture.json").read_text())
    m, z = np.load(Path(d) / "meta_arrays.npz"), np.load(Path(d) / "ce.npz")
    sc = m["scored"].astype(bool)
    have = sorted({int(k[1:].split("_s")[0]) for k in z.files if k.startswith("d") and "None" not in k})
    if have != list(range(1, depths + 1)):
        raise ValueError(f"{d}: forced depths {have}, not 1..{depths}")
    g = {"n": sc.sum(1).astype(np.float64)}
    for k in have:
        ks = [x for x in z.files if x.startswith(f"d{k}_s")]
        g[k] = np.mean([np.where(sc, z[x], 0).astype(np.float64) for x in ks], 0).sum(1)
    ids = m["ids"] if "ids" in m.files else None
    return {"checkpoint": int(cap["checkpoint"]), "g": g, "ids": ids}


def forced_seed(g: dict, seed: int) -> dict:
    """One seed: the losses, each depth minus two with its interval, and what that is by the margin."""
    n, ds = g["n"].sum(), sorted(k for k in g if k != "n")
    df = {d: N.boot_diff(g, d, 2, seed + d) for d in ds if d != 2}
    ce = {d: float(g[d].sum() / n) for d in ds}
    low = min(ce, key=ce.get)
    lv = {d: N.boot_diff(g, d, low, seed + 10 + d) for d in ds if d != low}
    return {"ce": ce, "minus_two": df, "lowest": low, "level_with_lowest": [d for d, v in lv.items() if -MARGIN < v["lo"] and v["hi"] < MARGIN], "four_minus_three": N.boot_diff(g, 4, 3, seed + 7),
            "better_than_two": [d for d, v in df.items() if v["mean"] <= -MARGIN and v["hi"] < 0],
            "level_with_two": [d for d, v in df.items() if -MARGIN < v["lo"] and v["hi"] < MARGIN],
            "no_gain": [d for d, v in df.items() if v["lo"] > -MARGIN]}


def forced_read(a: dict, b: dict) -> dict:
    A, B = set(a["better_than_two"]), set(b["better_than_two"])
    ds = set(a["ce"])
    if ds != set(b["ce"]):
        raise ValueError("the two seeds have different depths")
    if A - {1} and B - {1}:
        k = "moves up"
    elif all(set(x["no_gain"]) == ds - {2} for x in (a, b)):
        k = "does not move"
    elif A == B == {1}:
        k = "moves down"
    else:
        k = "not settled"
    return {"reading": k, "better": {"42": sorted(A), "43": sorted(B)},
            "three_better_on_both": bool(3 in A and 3 in B), "flattens_after_two": all(ds - {1, 2} <= set(x["level_with_two"]) for x in (a, b))}


def shift(u4: dict, u3: dict, seed: int) -> dict:
    """(three minus two) with four depths minus the same with three, on the same rows (the models are not a pair)."""
    if u4["ids"] is None or u3["ids"] is None or not np.array_equal(u4["ids"], u3["ids"]) or not np.array_equal(u4["g"]["n"], u3["g"]["n"]):
        raise ValueError("the two captures do not hold the same rows")
    g = {"n": u4["g"]["n"], "a": u4["g"][3] - u4["g"][2], "b": u3["g"][3] - u3["g"][2]}
    return N.boot_diff(g, "a", "b", seed)


# ================================================================================================ the router's own view
def early_exits(L: dict, ab=FIRST) -> dict:
    """Each exit's loss minus exit two's over the router's first 100 updates (explored body positions), pooled and by modality; the
    exit that leads: lower than exit two by the margin, pooled, and in at least 8 of the 10 blocks of ten updates (else two)."""
    bm = H.body_mask(L).reshape(-1)
    nC, D = len(L["classes"]), L["D"]
    T = np.zeros((10, len(bm), 1 + D))
    for x in L["steps"][H.sel(L, *ab)]:
        for k, v in (L["rows"][int(x)].get("dense") or {}).get("by_class", {}).items():
            T[(int(x) - ab[0]) // 10, int(k)] += np.asarray(v[:1 + D], dtype=np.float64)
    T = T * bm[None, :, None]
    if not (T[:, :, 0].sum(1) > 0).all():
        raise ValueError("a block of ten updates has no explored body position")
    P = T.sum(1)
    pooled = P.sum(0)[1:] / P.sum(0)[0]
    blocks = P[:, 1:] / P[:, :1]
    lead = [d for d in range(1, D + 1) if d != 2 and pooled[d - 1] - pooled[1] <= -MARGIN and int((blocks[:, d - 1] < blocks[:, 1]).sum()) >= 8]
    per = {}
    for i, m in enumerate(L["classes"]):
        c = T[:, i::nC].sum((0, 1))
        if c[0] > 0:
            per[m] = {"n": int(c[0]), "minus_two": [round(float((x - c[2]) / c[0]), 5) for x in c[1:]]}
    return {"minus_two": [round(float(x - pooled[1]), 5) for x in pooled], "leads": min(lead, key=lambda d: pooled[d - 1]) if lead else 2,
            "blocks_below_two": [int((blocks[:, d] < blocks[:, 1]).sum()) for d in range(D)], "modalities": per}


# ================================================================================================ 6d
def answer(router: str, forced: str | None) -> str:
    if forced is None:
        return "waiting for the forced depths at 990"
    return {("as before", "does not move"): "A fourth depth changed neither. Two is not chosen for being the middle of 1-3, as far as four depths "
                                            "can show; five is the stronger test.",
            ("up", "moves up"): "The depth follows the range trained with, or the average depth it started from; these runs cannot separate them.",
            ("as before", "moves up"): "The router does not follow the best forced depth. Why is not tested.",
            ("up", "does not move"): "The router moved without the forced depths asking for it: no support for either idea."}.get(
        (router, forced), "Not answered by four depths; both parts are described.")


def answer_five(router: str, forced: str | None, three: bool = False) -> str:
    """6d of the five-depth rule; `three`: depth three is among the better ones on both seeds."""
    if forced is None:
        return "waiting for the forced depths at 990"
    if router == "at the middle":
        if forced == "moves up" and three:
            return ("With five depths the router goes to three, as it went to two with three depths. It follows the middle of the range, or the average "
                    "depth it started from; these runs cannot separate them.")
        if forced == "not settled":
            return "The router goes to the middle, and the forced depths do not settle whether that is the better depth."
        return "The router goes to the middle, and the forced depths do not ask for it at 990."
    return {("up", "moves up"): "The router goes past two, but not to one common middle. The classes are described.",
            ("up", "does not move"): "No support for either idea.",
            ("as before", "does not move"): "Two stays two when three is the middle. The middle idea is not supported, in either of its meanings.",
            ("as before", "moves up"): "The router stays at two although a deeper pass is better when forced. The middle idea is not supported for the "
                                       "router. Why is not tested."}.get((router, forced), "Not answered by five depths; both parts are described.")


def joint(r4: str, a4: str, r5: str, a5: str) -> str | None:
    """The one sentence over four and five depths, or None. r: 6b's reading, a: 6d's answer."""
    if any(a.startswith(("Not answered", "waiting", "no reading")) for a in (a4, a5)):
        return None
    return {("as before", "as before"): "The router keeps two passes whether three, four or five depths are possible.",
            ("up", "at the middle"): "The depth moved with the range, twice.",
            ("as before", "up"): "It moved only once two was no longer a middle depth.",
            ("as before", "at the middle"): "It moved only once two was no longer a middle depth.",
            ("up", "as before"): "The two do not agree."}.get((r4, r5))


# ================================================================================================ the files
def shares_file(run_dir: Path):
    """(header, steps, counts [T, streams x classes, D]) of any arm's depth_shares.jsonl (R4 has no router lines)."""
    hdr, rows = None, {}
    for ln in (Path(run_dir) / "depth_shares.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if "header" in r:
                hdr = r["header"]
            elif "step" in r:
                rows[int(r["step"])] = r["counts"]
    st = sorted(rows)
    return hdr, st, np.asarray([rows[s] for s in st], dtype=np.float64)


def source_read(run_dir: Path, depths: int = D4, last: int = SWITCH) -> dict:
    """A random start counts if every depth holds 1/depths +- 0.01 of the body positions over updates 1..990 and every update has a line."""
    hdr, st, c = shares_file(run_dir)
    need(c[0, 0], str(run_dir), depths)
    L = {"streams": list(hdr["streams"]), "classes": list(hdr["stream_classes"])}
    on = np.asarray(st) <= last
    s = c[on][:, H.body_mask(L).reshape(-1)].sum((0, 1))
    s = s / s.sum()
    full = [x for x in st if x <= last] == list(range(1, last + 1))
    return {"shares": [round(float(x), 5) for x in s], "lines_complete": full,
            "counts": bool(full and np.abs(s - 1 / depths).max() <= 0.01)}


def run_read(run_dir: Path, depths: int = D4) -> dict:
    L = H.load(run_dir)
    need(L["counts"][0, 0, 0], str(run_dir), depths)
    pz, dc = N.price_zero(L), H.dense_check(L)
    st = [int(x) for x in L["steps"]]
    out = {"run": Path(run_dir).name, "price": pz, "dense_check": dc, "lines_complete": st == list(range(SWITCH + 1, LAST + 1)),
           "first_100_updates": early_exits(L), "classes": {w: run_class(N.by_modality(L, *ab)) for w, ab in WINDOWS.items()}}
    out["checks_pass"] = bool(pz["holds"] and dc["holds"] and out["lines_complete"])
    a, b = out["classes"]["late"]["class"], out["classes"]["anneal"]["class"]
    out["changed_at_the_end"] = None if a == b else f"{a} -> {b}"
    return out


def cmd_read(a) -> int:
    r = {s: run_read(d, a.depths) for s, d in (("42", a.run_42), ("43", a.run_43))}
    if not all(x["checks_pass"] for x in r.values()):
        print("a run does not pass its checks: no reading;", {s: x["checks_pass"] for s, x in r.items()})
    rt = two_runs(*(r[s]["classes"]["anneal"] for s in ("42", "43")))
    res = {"runs": r, "router": rt, "forced": {}}
    if a.forced:
        for st in ("e1", "pastis"):
            for ck in (SWITCH, LAST):
                ds = [a.forced / f"R{a.depths}_{s}_{st}{'' if ck == LAST else f'_ck{ck}'}" for s in ("42", "43")]
                if not all((d / "capture.json").exists() for d in ds):
                    continue
                us = [forced_unit(d, a.depths) for d in ds]
                if any(u["checkpoint"] != ck for u in us):
                    raise SystemExit(f"{ds}: another checkpoint than {ck}")
                x = [forced_seed(u["g"], 20261223 + 1000 * i + ck) for i, u in enumerate(us)]
                sh = {}
                for i, s in enumerate(("42", "43")):
                    p = (N.DC990 / f"R{s}_{st}_ck990") if ck == SWITCH else (N.RI / f"R{s}_{st}")
                    sh[s] = shift(us[i], forced_unit(p, 3), 20261323 + 1000 * i + ck) if (p / "capture.json").exists() else None
                res["forced"][f"{st}_{ck}"] = {"42": x[0], "43": x[1], **forced_read(*x), "shift_against_three_depths": sh}
    f = res["forced"].get(f"e1_{SWITCH}")
    res["answer"] = (answer(rt["reading"], f and f["reading"]) if a.depths == 4 else
                     answer_five(rt["reading"], f and f["reading"], bool(f and f["three_better_on_both"])))
    if not all(x["checks_pass"] for x in r.values()):
        res["answer"] = "no reading: a run does not pass its checks"
    elif a.four:
        q = json.loads(a.four.read_text())
        res["four_and_five"] = joint(q["router"]["reading"], q["answer"], rt["reading"], res["answer"])
    res["went_to_the_leading_exit"] = {s: bool(r[s]["classes"]["anneal"]["class"] == f"one depth ({r[s]['first_100_updates']['leads']})")
                                       for s in r}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(rt["reading"], "|", f and f["reading"], "|", res["answer"])
    return 0 if all(x["checks_pass"] for x in r.values()) else 1


def cmd_cells(a) -> int:
    """The swapped pair beside the two main runs: four early tables. Whether an outcome repeats; no rate and no cause."""
    out = {}
    for c in a.cell:
        name, d = c.split("=", 1)
        L = H.load(Path(d))
        need(L["counts"][0, 0, 0], d, a.depths)
        out[name] = {**run_class(N.by_modality(L, *WINDOWS["early"])), "first_100_updates": early_exits(L), "price": N.price_zero(L)["holds"]}
        print(name, out[name]["class"], out[name]["label"], out[name]["shares"])
    a.out.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 0 if all(v["price"] for v in out.values()) else 1


# ================================================================================================ the planted cases
def selftest() -> int:
    import tempfile
    R = []

    def ck(name, got, want):
        R.append(got == want)
        print(("ok    " if got == want else "FAIL  ") + name, "" if got == want else f"got {got!r}, want {want!r}")

    def mods(**k):
        n = {"S2L2A": 40, "S1GRD": 23, "NDVI": 20, "LULC": 17}
        return {m: {"n": n[m], "shares": k.get(m, k["rest"])} for m in n}

    def refused(f):
        try:
            f()
            return False
        except ValueError:
            return True
    two, three = [.01, .97, .01, .01], [.01, .01, .97, .01]
    one, four = [.97, .01, .01, .01], [.01, .01, .01, .97]
    # 6a
    ck("6a one depth, each", [run_class(mods(rest=x))["class"] for x in (one, two, three, four)], [f"one depth ({d})" for d in (1, 2, 3, 4)])
    x = run_class(mods(rest=two, NDVI=three, LULC=three))
    ck("6a two and three by modality", (x["class"], x["how"]), ("two and three", "by modality"))
    x = run_class(mods(rest=[.02, .5, .46, .02]))
    ck("6a two and three within", (x["class"], x["how"]), ("two and three", "within modalities"))
    ck("6a the split", run_class(mods(rest=two, S1GRD=one))["class"], "slide-61 split")
    ck("6a S1GRD at four is elsewhere", run_class(mods(rest=two, S1GRD=four))["class"], "elsewhere")
    ck("6a exactly 0.90 passes nothing", run_class(mods(rest=[.05, .90, 0, .05]))["class"], "elsewhere")
    ck("6a 0.904 rounds to 0.90", run_class(mods(rest=[.05, .452, .452, .046]))["class"], "elsewhere")
    ck("6a three depths refused", refused(lambda: run_class(mods(rest=[.1, .8, .1]))), True)
    ck("6a past two", run_class(mods(rest=[.02, .02, .5, .46]))["class"], "past two")
    ck("6a 0.89 at two and 0.02 at three is elsewhere", run_class(mods(rest=[.05, .89, .02, .04]))["class"], "elsewhere")
    ck("6a 0.85 and 0.10 is two and three", run_class(mods(rest=[.02, .85, .10, .03]))["class"], "two and three")
    # 6b
    c = {"1": run_class(mods(rest=one)), "2": run_class(mods(rest=two)), "3": run_class(mods(rest=three)), "4": run_class(mods(rest=four)),
         "split": run_class(mods(rest=two, S1GRD=one)), "23a": run_class(mods(rest=two, NDVI=three, LULC=three)),
         "23b": run_class(mods(rest=three, NDVI=two)), "23w": run_class(mods(rest=[.02, .5, .46, .02])), "past": run_class(mods(rest=[.02, .02, .5, .46])),
         "else": run_class(mods(rest=[.3, .3, .3, .1])), "spread": run_class(mods(rest=[.02, .35, .33, .30])),
         "s1off": run_class(mods(rest=three, S1GRD=one)), "s1only3": run_class(mods(rest=two, S1GRD=three))}
    ck("6a the spread, and S1GRD at one with the rest at three, have no class name", (c["spread"]["class"], c["s1off"]["class"]), ("elsewhere", "elsewhere"))
    ck("6a the edges: 0.10 past two is up, 0.09 is not; 0.11 at one is not", [run_class(mods(rest=x, S1GRD=one))["label"] for x in
       ([.02, .88, .10, .0], [.03, .88, .09, .0], [.11, .59, .30, .0])], ["up", "other", "other"])
    ck("6b labels", {k: v["label"] for k, v in c.items()}, {"1": "other", "2": "as before", "3": "up", "4": "up", "split": "as before", "23a": "up",
                                                            "23b": "up", "23w": "up", "past": "up", "else": "other",
                                                            "spread": "up", "s1off": "up", "s1only3": "other"})
    for (x, y), want in {("2", "2"): ("as before", True), ("split", "2"): ("as before", False), ("2", "split"): ("as before", False),
                         ("split", "split"): ("as before", True), ("3", "3"): ("up", True), ("3", "23a"): ("up", False), ("past", "past"): ("up", True),
                         ("23a", "23a"): ("up", True), ("23a", "23b"): ("up", False), ("23w", "23a"): ("up", False), ("2", "3"): ("differs, or other", False),
                         ("1", "1"): ("differs, or other", False), ("else", "else"): ("differs, or other", False), ("spread", "spread"): ("up", True), ("s1off", "s1off"): ("up", True),
                         ("spread", "s1off"): ("up", False), ("s1off", "3"): ("up", False), ("split", "s1off"): ("differs, or other", False)}.items():
        t = two_runs(c[x], c[y])
        ck(f"6b {x} and {y}", (t["reading"], t["common_table"]), want)
    ck("6b the split and two reads as with three depths", "as with three depths" in two_runs(c["split"], c["2"])["text"], True)

    # 6c: planted rows, a depth's loss = 5 + its gap, row noise shared by the depths and a little of its own
    def unit(g1, g3, g4, own=2e-3, seed=0):
        r = np.random.default_rng(seed)
        n = np.full(256, 1000.0)
        base = 5 + r.normal(0, .3, 256)
        e = r.normal(0, own, (4, 256))
        e -= e.mean(1, keepdims=True)
        return forced_seed({"n": n, **{d: n * (base + g + e[d - 1]) for d, g in ((1, g1), (2, 0.0), (3, g3), (4, g4))}}, 5 + seed)
    up, flat, down = unit(.01, -.003, -.001), unit(.01, .0004, .0006, seed=1), unit(-.004, .002, .003, seed=2)
    ck("6c moves up", forced_read(up, unit(.01, -.0013, .002, seed=3))["reading"], "moves up")
    ck("6c does not move, flat", (forced_read(flat, flat)["reading"], forced_read(flat, flat)["flattens_after_two"]), ("does not move", True))
    ck("6c not flat at 0.0021", forced_read(flat, unit(.01, .0021, .0025, seed=4))["flattens_after_two"], False)
    ck("6c not settled, one seed", forced_read(up, flat)["reading"], "not settled")
    ck("6c not settled, 0.0013 and 0.0007", forced_read(unit(.01, -.0013, .002, seed=5), unit(.01, -.0007, .002, seed=6))["reading"], "not settled")
    ck("6c three on one seed, four on the other: up", forced_read(unit(.01, -.003, .002), unit(.01, .002, -.003))["reading"], "moves up")
    ck("6c moves down", forced_read(down, down)["reading"], "moves down")
    noisy = unit(.01, .0002, .0004, own=.05, seed=8)
    ck("6c noise does not pass as no movement", forced_read(noisy, noisy)["reading"], "not settled")
    ck("6c a near tie is level, 0.0021 is not", (unit(.01, .0004, .0021, seed=9)["level_with_two"]), [3])
    ck("6c a wide interval is not better", unit(.01, -.0013, .002, own=.05, seed=7)["better_than_two"], [])
    # 6d
    A = {("as before", "does not move"): "A fourth", ("up", "moves up"): "The depth follows", ("as before", "moves up"): "The router does not",
         ("up", "does not move"): "The router moved", ("as before", "not settled"): "Not answered", ("differs, or other", "moves up"): "Not answered",
         ("as before", "moves down"): "Not answered", ("up", "not settled"): "Not answered"}
    ck("6d every row", all(answer(*k).startswith(v) for k, v in A.items()), True)
    ck("6d names no untested cause", any("cause" in answer(*k) for k in A), False)
    ck("6d waits for 990", answer("as before", None), "waiting for the forced depths at 990")

    # five depths (the plan's section 12)
    m5 = lambda k, S=None: run_class(mods(rest=[.96 if i == k else .01 for i in range(1, 6)], **({"S1GRD": [.96 if i == S else .01 for i in range(1, 6)]} if S else {})))  # noqa: E731
    v = {"2": m5(2), "3": m5(3), "3s": m5(3, 1), "4": m5(4), "split": m5(2, 1), "wide": run_class(mods(rest=[.02, .3, .3, .2, .18])),
         "past": run_class(mods(rest=[.02, .03, .35, .3, .3])), "23": run_class(mods(rest=[.02, .5, .45, .02, .01])), "1": m5(1)}
    ck("five: labels", {k: x["label"] for k, x in v.items()}, {"2": "as before", "3": "up", "3s": "up", "4": "up", "split": "as before", "wide": "up", "past": "up",
                                                               "23": "up", "1": "other"})
    ck("five: classes", (v["wide"]["class"], v["past"]["class"], v["23"]["class"]), ("two and beyond", "past two", "two and three"))
    ck("five: at the middle leaves S1GRD out", [k for k, x in v.items() if x["at_the_middle"]], ["3", "3s"])
    for (x, y), want in {("3", "3"): "at the middle", ("3", "3s"): "at the middle", ("3", "4"): "up", ("wide", "wide"): "up", ("2", "split"): "as before",
                         ("2", "3"): "differs, or other", ("1", "1"): "differs, or other"}.items():
        ck(f"five: {x} and {y}", two_runs(v[x], v[y])["reading"], want)
    ck("five: S1GRD apart is said", "S1GRD is apart" in two_runs(v["3"], v["3s"])["text"], True)
    ck("five: four and five depths do not mix", refused(lambda: two_runs(v["3"], c["3"])), True)

    def unit5(gs, own=2e-3, seed=0):
        q = np.random.default_rng(seed)
        e = q.normal(0, own, (5, 256))
        e -= e.mean(1, keepdims=True)
        b, n = 5 + q.normal(0, .3, 256), np.full(256, 1000.0)
        return forced_seed({"n": n, **{d: n * (b + gs[d - 1] + e[d - 1]) for d in range(1, 6)}}, 40 + seed)
    mid, flat5, five = unit5([.01, 0, -.003, -.0028, -.001]), unit5([.01, 0, .0004, .0005, .0006], seed=1), unit5([.01, 0, 0, 0, -.004], seed=2)
    ck("five: 6c", [forced_read(x, y)["reading"] for x, y in ((mid, mid), (flat5, flat5), (mid, five), (mid, flat5))],
       ["moves up", "does not move", "moves up", "not settled"])
    ck("five: 6c three on both, the lowest, what is level with it", (forced_read(mid, mid)["three_better_on_both"], forced_read(mid, five)["three_better_on_both"],
                                                                     mid["lowest"], mid["level_with_lowest"]), (True, False, 3, [4]))
    ck("five: a gain at five alone stops 'does not move'", forced_read(flat5, unit5([.01, 0, .0004, .0005, -.0015], seed=3))["reading"], "not settled")
    A5 = {("at the middle", "moves up", True): "With five depths the router goes to three", ("at the middle", "moves up", False): "The router goes to the middle, and the forced depths do not ask",
          ("at the middle", "not settled", False): "The router goes to the middle, and the forced depths do not settle", ("at the middle", "does not move", False): "The router goes to the middle, and the forced depths do not ask",
          ("up", "moves up", True): "The router goes past two", ("up", "does not move", False): "No support", ("as before", "does not move", False): "Two stays two",
          ("as before", "moves up", True): "The router stays at two", ("as before", "not settled", False): "Not answered", ("differs, or other", "moves up", True): "Not answered"}
    ck("five: 6d every row", [k for k, w in A5.items() if not answer_five(*k).startswith(w)], [])
    ck("five: the joint sentence", [joint(*q) and joint(*q)[:12] for q in (("as before", "A", "as before", "T"), ("up", "T", "at the middle", "W"), ("as before", "A", "up", "T"),
        ("up", "T", "as before", "T"), ("up", "T", "up", "T"), ("up", "Not answered", "at the middle", "W"), ("up", "T", "at the middle", "Not answered"))],
       ["The router k", "The depth mo", "It moved onl", "The two do n", None, None, None])

    # the files: planted runs and captures through the same loaders, and three-depth files refused
    from eo.routing import mx_classes as MX
    S_, C_ = list(MX.STREAMS), list(MX.CLASSES)

    def write(d, steps, sh, router=True, price=0.0, ex=(5.02, 5.01, 5.0, 5.015)):
        hdr = {"streams": S_, "stream_classes": C_, "num_recursion": len(sh)}
        if router:
            hdr["honest"] = "none"
        cnt = [[int(round(10000 * x)) for x in sh]] * (len(S_) * len(C_))
        rows = [json.dumps({"header": hdr})]
        bad = write.bad
        for s in steps:
            r = {"step": s, "counts": cnt}
            if router:
                r.update(ct={"price": price, "next": 0.0}, dense={"n": 1, "check": 1e-5, "by_class": {str(k): [10, *[10 * (e + (.02 if i == 2 and s % 100 // 10 in bad else 0))
                                                                                   for i, e in enumerate(ex)], *[0] * len(ex), 0] for k in range(len(cnt))}})
            rows.append(json.dumps(r))
        Path(d).mkdir(parents=True)
        (Path(d) / "depth_shares.jsonl").write_text("\n".join(rows) + "\n")
        return Path(d)

    def cap(d, ds, ck_=990, off=0):
        Path(d).mkdir(parents=True)
        (Path(d) / "capture.json").write_text(json.dumps({"checkpoint": ck_}))
        np.savez(Path(d) / "meta_arrays.npz", scored=np.ones((8, 5), bool), ids=np.arange(40).reshape(8, 5) + off)
        np.savez(Path(d) / "ce.npz", **{f"d{k}_s{s}": np.full((8, 5), 5 + k + s, np.float32) for k in ds for s in (0, 1)})
        return Path(d)
    write.bad = ()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        full = range(SWITCH + 1, LAST + 1)
        a, b = write(t / "a", full, two), write(t / "b", full, two, price=1e-12)
        ra, rb = run_read(a), run_read(b)
        ck("file: a run at two", (ra["checks_pass"], ra["classes"]["anneal"]["class"], ra["changed_at_the_end"]), (True, "one depth (2)", None))
        ck("file: the exits' losses, three leads", (ra["first_100_updates"]["leads"], ra["first_100_updates"]["minus_two"]), (3, [.01, 0.0, -.01, .005]))
        write.bad = (0, 1, 2)
        ck("file: ahead in 7 blocks of 10 does not lead", run_read(write(t / "j", full, two))["first_100_updates"]["leads"], 2)
        write.bad = ()
        ck("file: a price of 1e-12 does not count", rb["checks_pass"], False)
        ck("file: a missing update does not count", run_read(write(t / "c", list(full)[1:], two))["checks_pass"], False)
        ck("file: three depths refused", refused(lambda: run_read(write(t / "d", full, [.1, .8, .1]))), True)
        ck("source: even draws count", source_read(write(t / "e", range(1, 991), [.25] * 4, router=False))["counts"], True)
        ck("source: 0.265 at one does not", source_read(write(t / "f", range(1, 991), [.265, .245, .245, .245], router=False))["counts"], False)
        ck("source: three depths refused", refused(lambda: source_read(write(t / "g", range(1, 991), [1 / 3] * 3, router=False))), True)
        u = forced_unit(cap(t / "h", (1, 2, 3, 4)))
        ck("capture: the draws averaged", [float(u["g"][d][0] / u["g"]["n"][0]) for d in (1, 2, 3, 4)], [6.5, 7.5, 8.5, 9.5])
        u3 = forced_unit(cap(t / "k", (1, 2, 3)), 3)
        ck("shift: equal gaps give zero", round(shift(u, u3, 1)["mean"], 9), 0.0)
        ck("shift: other rows refused", refused(lambda: shift(u, forced_unit(cap(t / "l", (1, 2, 3), off=1), 3), 1)), True)
        ck("source: five depths, asked for", source_read(write(t / "m", range(1, 991), [.2] * 5, router=False), 5)["counts"], True)
        ck("capture: five depths, asked for", sorted(k for k in forced_unit(cap(t / "n", (1, 2, 3, 4, 5)), 5)["g"] if k != "n"), [1, 2, 3, 4, 5])
        ck("capture: three depths refused", refused(lambda: forced_unit(cap(t / "i", (1, 2, 3)))), True)
    print(f"selftest {sum(R)}/{len(R)}")
    return 0 if all(R) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    s = sp.add_parser("source")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--depths", type=int, default=D4)
    s.add_argument("--out", type=Path, default=None)
    c = sp.add_parser("cells")
    c.add_argument("--cell", action="append", required=True)
    c.add_argument("--depths", type=int, default=D4, choices=(4, 5))
    c.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("read")
    r.add_argument("--run-42", type=Path, required=True)
    r.add_argument("--run-43", type=Path, required=True)
    r.add_argument("--forced", type=Path, default=None)
    r.add_argument("--depths", type=int, default=D4, choices=(4, 5))
    r.add_argument("--four", type=Path, default=None, help="with --depths 5: the four-depth reading's json, for the joint sentence")
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "source":
        x = source_read(a.run_dir, a.depths)
        print(json.dumps(x))
        if a.out:
            a.out.write_text(json.dumps(x, indent=1) + "\n")
        return 0 if x["counts"] else 1
    return cmd_cells(a) if a.cmd == "cells" else cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
