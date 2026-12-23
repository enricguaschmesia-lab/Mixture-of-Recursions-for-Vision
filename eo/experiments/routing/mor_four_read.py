#!/usr/bin/env python
"""The four-depth read (2026-12-23): where a router trained without a price sends tokens when 1..4 passes are on offer, and
which depth is best when every token is forced to one. CPU. The rule was written before any of these runs existed.

    python eo/experiments/routing/mor_four_read.py selftest
    python eo/experiments/routing/mor_four_read.py source --run-dir <r4_mx run> [--depths 4] [--out <json>]      R4's shares, 1-990
    python eo/experiments/routing/mor_four_read.py read --run-42 DIR --run-43 DIR [--forced DIR] --out <json>
        --forced: captures <tag>_<e1|pastis>_ck<990|3300> of the random routers, tags R4_42 and R4_43 (router_info's format)
    python eo/experiments/routing/mor_four_read.py cells --cell NAME=DIR ... --out <json>      early tables, 1291-1390 only

6a  one run's class from the body positions' shares (two decimals, equality passes nothing): one depth (d); two and three (each
    at least 0.10); past two; the split seen with three depths (S1GRD at one, the rest pooled at two); elsewhere. Its label:
    as before, up, other
6b  the two runs' labels           6c  the forced depths against two passes, margin 0.001 nats with 95% intervals over rows
6d  the answer from both, 6c read at checkpoint 990           beside: each exit's loss in the router's first 100 updates
`source` reads any number of depths; the classes and the answer are written for four and refuse another number.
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
    for m, v in mods.items():
        need(v["shares"], m)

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
    elif over(al[2] + al[3]):
        k = "past two"
    elif SPLIT in mods and rest and over(mods[SPLIT]["shares"][0]) and over(pooled(rest)[1]):
        k = "slide-61 split"
    else:
        k = "elsewhere"
    each = all(over(max(v["shares"])) for v in mods.values())
    three = sorted(m for m, v in mods.items() if (over(v["shares"][2]) if each else round(float(v["shares"][2]), 2) >= 0.10))
    label = ("as before" if k in ("one depth (2)", "slide-61 split") else
             "up" if k in ("two and three", "past two", "one depth (3)", "one depth (4)") else "other")
    return {"class": k, "label": label, "to_three": three, "how": ("by modality" if each else "within modalities") if k == "two and three" else None,
            "shares": [round(float(x), 4) for x in al], "mean_passes": round(float((al * np.arange(1, D4 + 1)).sum()), 4),
            "modalities": {m: [round(float(x), 4) for x in v["shares"]] for m, v in mods.items()}}


def two_runs(a: dict, b: dict) -> dict:
    """6b from two run_class results. The runs are not paired by seed with the three-depth runs: the pair of outcomes is read."""
    ks, ls = sorted((a["class"], b["class"])), {a["label"], b["label"]}
    if ls == {"as before"}:
        t = {("one depth (2)",) * 2: "Offered a fourth depth, the router still gives nearly every token two passes.",
             ("one depth (2)", "slide-61 split"): "One run splits off the radar, the other stays at two, as with three depths.",
             ("slide-61 split",) * 2: "Both runs split off the radar, as one of the two did with three depths."}[tuple(ks)]
        return {"reading": "as before", "text": t, "common_table": ks[0] == ks[1]}
    if ls == {"up"}:
        same = a["class"] == b["class"] and (a["class"] != "two and three" or (a["how"], a["to_three"]) == (b["how"], b["to_three"]))
        return {"reading": "up", "text": f"Two is not special: with a fourth depth, tokens go past two ({a['class']}; {b['class']})."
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
    n = g["n"].sum()
    df = {d: N.boot_diff(g, d, 2, seed + d) for d in (1, 3, 4)}
    return {"ce": {d: float(g[d].sum() / n) for d in (1, 2, 3, 4)}, "minus_two": df, "four_minus_three": N.boot_diff(g, 4, 3, seed + 7),
            "better_than_two": [d for d, v in df.items() if v["mean"] <= -MARGIN and v["hi"] < 0],
            "level_with_two": [d for d, v in df.items() if -MARGIN < v["lo"] and v["hi"] < MARGIN],
            "no_gain": [d for d, v in df.items() if v["lo"] > -MARGIN]}


def forced_read(a: dict, b: dict) -> dict:
    A, B = set(a["better_than_two"]), set(b["better_than_two"])
    if A & {3, 4} and B & {3, 4}:
        k = "moves up"
    elif all(set(x["no_gain"]) == {1, 3, 4} for x in (a, b)):
        k = "does not move"
    elif A == B == {1}:
        k = "moves down"
    else:
        k = "not settled"
    return {"reading": k, "better": {"42": sorted(A), "43": sorted(B)},
            "flattens_after_two": all({3, 4} <= set(x["level_with_two"]) for x in (a, b))}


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


def run_read(run_dir: Path) -> dict:
    L = H.load(run_dir)
    need(L["counts"][0, 0, 0], str(run_dir))
    pz, dc = N.price_zero(L), H.dense_check(L)
    st = [int(x) for x in L["steps"]]
    out = {"run": Path(run_dir).name, "price": pz, "dense_check": dc, "lines_complete": st == list(range(SWITCH + 1, LAST + 1)),
           "first_100_updates": early_exits(L), "classes": {w: run_class(N.by_modality(L, *ab)) for w, ab in WINDOWS.items()}}
    out["checks_pass"] = bool(pz["holds"] and dc["holds"] and out["lines_complete"])
    a, b = out["classes"]["late"]["class"], out["classes"]["anneal"]["class"]
    out["changed_at_the_end"] = None if a == b else f"{a} -> {b}"
    return out


def cmd_read(a) -> int:
    r = {s: run_read(d) for s, d in (("42", a.run_42), ("43", a.run_43))}
    if not all(x["checks_pass"] for x in r.values()):
        print("a run does not pass its checks: no reading;", {s: x["checks_pass"] for s, x in r.items()})
    rt = two_runs(*(r[s]["classes"]["anneal"] for s in ("42", "43")))
    res = {"runs": r, "router": rt, "forced": {}}
    if a.forced:
        for st in ("e1", "pastis"):
            for ck in (SWITCH, LAST):
                ds = [a.forced / f"R4_{s}_{st}_ck{ck}" for s in ("42", "43")]
                if not all((d / "capture.json").exists() for d in ds):
                    continue
                us = [forced_unit(d) for d in ds]
                if any(u["checkpoint"] != ck for u in us):
                    raise SystemExit(f"{ds}: another checkpoint than {ck}")
                x = [forced_seed(u["g"], 20261223 + 1000 * i + ck) for i, u in enumerate(us)]
                sh = {}
                for i, s in enumerate(("42", "43")):
                    p = (N.DC990 / f"R{s}_{st}_ck990") if ck == SWITCH else (N.RI / f"R{s}_{st}")
                    sh[s] = shift(us[i], forced_unit(p, 3), 20261323 + 1000 * i + ck) if (p / "capture.json").exists() else None
                res["forced"][f"{st}_{ck}"] = {"42": x[0], "43": x[1], **forced_read(*x), "shift_against_three_depths": sh}
    f = res["forced"].get(f"e1_{SWITCH}")
    res["answer"] = answer(rt["reading"], f and f["reading"])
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
        need(L["counts"][0, 0, 0], d)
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
         "else": run_class(mods(rest=[.3, .3, .3, .1]))}
    ck("6b labels", {k: v["label"] for k, v in c.items()}, {"1": "other", "2": "as before", "3": "up", "4": "up", "split": "as before", "23a": "up",
                                                            "23b": "up", "23w": "up", "past": "up", "else": "other"})
    for (x, y), want in {("2", "2"): ("as before", True), ("split", "2"): ("as before", False), ("2", "split"): ("as before", False),
                         ("split", "split"): ("as before", True), ("3", "3"): ("up", True), ("3", "23a"): ("up", False), ("past", "past"): ("up", True),
                         ("23a", "23a"): ("up", True), ("23a", "23b"): ("up", False), ("23w", "23a"): ("up", False), ("2", "3"): ("differs, or other", False),
                         ("1", "1"): ("differs, or other", False), ("else", "else"): ("differs, or other", False)}.items():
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
    c.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("read")
    r.add_argument("--run-42", type=Path, required=True)
    r.add_argument("--run-43", type=Path, required=True)
    r.add_argument("--forced", type=Path, default=None)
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
