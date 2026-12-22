"""Paper C, MoR, the night of 22-23 Dec 2026 (mor-codetable): the verdict regions of two pre-registered rules, from
stored numbers only, written before either run exists.

* V5-s43 (the 5-layer vanilla's second seed): every verdict against V5, re-read with V5's own two-seed gap
  |V5_43 - V5_42| in place of the borrowed one, seed 43 paired with V5_43 and seed 44 against V5's two-seed mean
  (unpaired). For each row: today's verdict, and the verdict as a function of v = V5_43's value, as intervals of v.
* R44 (the random router's third seed): A against R and CT against R in the three-seed form (note §22.3) with R's
  three-seed gap, the mean of the three pairwise |R_i - R_j|, every seed paired. The verdict as a function of x =
  R44's value.

The forms are mor_codetable_read.py's `compare` (two seeds: gain iff every d_k < -g, behind iff every d_k > +g) and
`compare3` (three seeds: gain iff mean d < -g and at least two of three d_k < -g; behind likewise; level otherwise),
at 4 decimals, strict. "not settled" is reported inside "level" when the mean and the majority disagree (note §22.2's
sense); it never changes the form's verdict. `check` reproduces read3.json's stored CT verdicts and the mor-warmup
reads' HX/HX0 verdicts with these functions, and fails on a planted wrong gap (the control).

The gap wording (note §24.6 and §25.7, added 23 Dec before any V5-s43 or R44 number, at mor-orch's request): a verdict
can turn into a gain because the gap shrank, not because the difference grew. Every row is also read with the older
gap (V5's borrowed gap; R's two-seed gap), and the pair fixes the words (`wording`): a gain under both gaps "beats"; a
gain under the new, smaller gap only is "ahead, but the verdict depends on which seed gap is used"; a gain under the
older gap only leaves the new verdict standing, with the disagreement stated. `--wording` writes where each wording
applies, built on rules.json's stored regions (checked), to rules_wording.json and .md; rules.json is left as written.

    python eo/experiments/routing/mor_ov_rules.py [--out DIR]          # the regions (rules.json, rules.md)
    python eo/experiments/routing/mor_ov_rules.py --wording [--out DIR]   # the wording regions (rules_wording.*)
    python eo/experiments/routing/mor_ov_rules.py --read V5_43|R44 --run-files DIR --e1-dir DIR [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path("/data/enric/reports/paper_c/mor_router_inputs/runs")
READ3 = RUNS / "mor-codetable/read3/read3.json"
HX_READ = RUNS / "mor-warmup/hx/read_two_seeds/read.json"
HX0_READ = RUNS / "mor-warmup/hx/read_hx0_two_seeds/read.json"
OUT = RUNS / "mor-codetable/ov"
MEAS = ("E1", "map3")


def r4(x: float) -> float:
    return round(x, 4)


def form2(d: dict, g: float) -> str:
    """mor_codetable_read.compare's form (plan 6.1.1), two seeds."""
    if all(r4(d[k] + g) < 0 for k in d):
        return "gain"
    if all(r4(d[k] - g) > 0 for k in d):
        return "behind"
    return "level"


def form3(d: dict, g: float) -> str:
    """mor_codetable_read.compare3's form (note §22.3), three seeds."""
    dm = float(np.mean(list(d.values())))
    n_gain = sum(r4(v + g) < 0 for v in d.values())
    n_behind = sum(r4(v - g) > 0 for v in d.values())
    if r4(dm + g) < 0 and n_gain >= 2:
        return "gain"
    if r4(dm - g) > 0 and n_behind >= 2:
        return "behind"
    return "level"


def settled3(d: dict, g: float) -> str:
    """form3, with "level" split: "not settled" iff the mean and the majority disagree on either side."""
    s = form3(d, g)
    if s != "level":
        return s
    dm = float(np.mean(list(d.values())))
    n_gain = sum(r4(v + g) < 0 for v in d.values())
    n_behind = sum(r4(v - g) > 0 for v in d.values())
    if (r4(dm + g) < 0) != (n_gain >= 2) or (r4(dm - g) > 0) != (n_behind >= 2):
        return "not settled"
    return "level"


def load() -> dict:
    r = json.loads(READ3.read_text())["measures"]
    m = {**r["comparators"], **r["CT"]}
    hx = json.loads(HX_READ.read_text())["runs"]
    hx0 = json.loads(HX0_READ.read_text())["runs"]
    for k in (42, 43):
        m[f"HX{k}"] = {q: hx[f"HX990_{k}"][q] for q in MEAS}
        m[f"HX0{k}"] = {q: hx0[f"HX0990_{k}"][q] for q in MEAS}
    return m


def borrowed_gap(m: dict, q: str) -> float:
    """V5's gap as every read so far took it (note §22.6): max(gap_A3, gap_R, gap_V8)."""
    a = [m[f"A{k}"][q] for k in (42, 43, 44)]
    ga3 = float(np.mean([abs(a[0] - a[1]), abs(a[0] - a[2]), abs(a[1] - a[2])]))
    return max(ga3, abs(m["R43"][q] - m["R42"][q]), abs(m["V843"][q] - m["V842"][q]))


# ------------------------------------------------------------------------------------------------------ V5-s43
V5_ROWS = [  # (label, arm, seeds, form, role)
    ("CT, three seeds (note §22.3; read3's row)", "CT", (42, 43, 44), "3", "standing"),
    ("A, two seeds 42-43 (plan 6.1.1's form)", "A", (42, 43), "2", "standing"),
    ("A, three seeds (note §22.3's form; new row: A44 exists)", "A", (42, 43, 44), "3", "new"),
    ("R, two seeds (plan 6.1.1's form)", "R", (42, 43), "2", "standing"),
    ("HX, two seeds (plan 6.1.4's form, mor-warmup's read)", "HX", (42, 43), "2", "standing"),
    ("HX0, two seeds (plan 6.1.4.11's form)", "HX0", (42, 43), "2", "standing"),
    ("U2, two seeds (descriptive: fixed depth)", "U2", (42, 43), "2", "descriptive"),
    ("V8, two seeds (descriptive: depth without recursion)", "V8", (42, 43), "2", "descriptive"),
]


def v5_d(m: dict, arm: str, seeds, q: str, v: float | None) -> dict:
    """d_k = arm_k - V5_k: V5_42 at seed 42; V5_43 = v at seed 43; V5's two-seed mean at seed 44 (unpaired). v None:
    today's reading, V5_42 for every seed."""
    v42 = m["V5"][q]
    ref = {42: v42, 43: v42 if v is None else v, 44: v42 if v is None else (v42 + v) / 2}
    return {k: m[f"{arm}{k}"][q] - ref[k] for k in seeds}


def v5_state(m, arm, seeds, form, q, v, gap=None):
    d = v5_d(m, arm, seeds, q, v)
    g = abs(v - m["V5"][q]) if gap is None else gap
    return (form2 if form == "2" else settled3)(d, g)


def intervals(xs: np.ndarray, states: list) -> list:
    out, start = [], 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or states[i] != states[start]:
            out.append({"from": round(float(xs[start]), 6), "to": round(float(xs[i - 1]), 6), "state": states[start]})
            start = i
    return out


def v5_rule(m: dict, half: float = 0.12, step: float = 1e-5) -> dict:
    res = {}
    for q in MEAS:
        v42 = m["V5"][q]
        xs = np.round(np.arange(v42 - half, v42 + half + step / 2, step), 6)
        bg = borrowed_gap(m, q)
        rows = []
        for label, arm, seeds, form, role in V5_ROWS:
            today = (form2 if form == "2" else settled3)(v5_d(m, arm, seeds, q, None), bg)
            st = [v5_state(m, arm, seeds, form, q, float(x)) for x in xs]
            stb = [v5_state(m, arm, seeds, form, q, float(x), gap=bg) for x in xs]
            rows.append({"row": label, "arm": arm, "seeds": list(seeds), "role": role,
                         "today": today, "today_d": {k: round(v, 5) for k, v in v5_d(m, arm, seeds, q, None).items()},
                         "regions_own_gap": intervals(xs, st),
                         "regions_borrowed_gap_descriptive": intervals(xs, stb)})
        res[q] = {"V5_42": v42, "borrowed_gap": bg, "grid": [float(xs[0]), float(xs[-1]), step], "rows": rows}
    return res


# --------------------------------------------------------------------------------------------------------- R44
def r3_gap(m: dict, q: str, x: float) -> float:
    r42, r43 = m["R42"][q], m["R43"][q]
    return (abs(r42 - r43) + abs(r42 - x) + abs(r43 - x)) / 3


def r44_rule(m: dict, below: float = 0.08, above: float = 0.08, step: float = 1e-5) -> dict:
    res = {}
    for q in MEAS:
        r42, r43 = m["R42"][q], m["R43"][q]
        lo, hi = min(r42, r43) - below, max(r42, r43) + above
        xs = np.round(np.arange(lo, hi + step / 2, step), 6)
        rows = []
        for arm in ("A", "CT"):
            d_two = {k: m[f"{arm}{k}"][q] - m[f"R{k}"][q] for k in (42, 43)}
            today = form2(d_two, abs(r43 - r42))   # A: plan 6.1.1's two-seed row
            if arm == "CT":   # read3's row: seed 44 against R's two-seed mean, R's two-seed gap
                d3 = dict(d_two); d3[44] = m["CT44"][q] - (r42 + r43) / 2
                today = settled3(d3, abs(r43 - r42))
            st, stk = [], []
            for x in xs:
                d = dict(d_two); d[44] = m[f"{arm}44"][q] - float(x)
                st.append(settled3(d, r3_gap(m, q, float(x))))
                stk.append(settled3(d, abs(r43 - r42)))
            rows.append({"row": f"{arm} against R, three seeds paired, R's three-seed gap", "arm": arm,
                         "d_42_43": {k: round(v, 5) for k, v in d_two.items()}, f"{arm}44": m[f"{arm}44"][q],
                         "today": today, "regions": intervals(xs, st),
                         "regions_two_seed_gap_held_descriptive": intervals(xs, stk)})
        res[q] = {"R42": r42, "R43": r43, "two_seed_gap": abs(r43 - r42),
                  "gap_inside_range": 2 * abs(r43 - r42) / 3, "grid": [float(xs[0]), float(xs[-1]), step], "rows": rows}
    return res


# ------------------------------------------------------------------------------------------------------- check
def check(m: dict) -> list:
    """The forms reproduce the stored verdicts; a planted wrong gap fails (the control)."""
    out = []
    r3 = json.loads(READ3.read_text())["verdict"]
    stored = {}

    def walk(o, p=()):
        if isinstance(o, dict):
            if "state" in o and "d" in o and "gap" in o and isinstance(o["d"], dict):
                stored[p] = o
            for k, v in o.items():
                walk(v, p + (k,))
    walk(r3)
    n = 0
    for p, o in stored.items():
        d = {int(k): float(v) for k, v in o["d"].items()}
        f = form3 if len(d) == 3 else form2
        ok = f(d, float(o["gap"])) == o["state"]
        out.append({"check": "read3 " + "/".join(p), "ok": ok, "stored": o["state"]})
        n += 1
    for name, path in (("HX", HX_READ), ("HX0", HX0_READ)):
        two = json.loads(path.read_text())["two_seeds"]["compare"]
        for X, by in two.items():
            for q, o in by.items():
                d = {int(k): float(v) for k, v in o["d"].items()}
                out.append({"check": f"{name} vs {X} {q}", "ok": form2(d, float(o["gap"])) == o["state"],
                            "stored": o["state"]})
    # HX0's own two-seed rows, if the read stored them in the same shape
    hx0 = json.loads(HX0_READ.read_text()).get("HX0", {}).get("two_seeds")
    if isinstance(hx0, dict):
        for X, by in (hx0.get("compare") or {}).items():
            for q, o in by.items():
                d = {int(k): float(v) for k, v in o["d"].items()}
                out.append({"check": f"HX0 (own) vs {X} {q}", "ok": form2(d, float(o["gap"])) == o["state"],
                            "stored": o["state"]})
    # the control: the same comparisons with every stored gap tripled must miss some stored verdicts
    miss = 0
    for p, o in stored.items():
        d = {int(k): float(v) for k, v in o["d"].items()}
        miss += (form3 if len(d) == 3 else form2)(d, 3 * float(o["gap"])) != o["state"]
    out.append({"check": "control: read3's comparisons with each gap tripled miss stored verdicts", "ok": miss > 0,
                "missed": miss})
    # seed 44's margin in CT vs V5 E1 (0.0002) does not decide read3's verdict: seeds 42 and 43 carry it
    d = v5_d(m, "CT", (42, 43, 44), "E1", None)
    bg = borrowed_gap(m, "E1")
    out.append({"check": "CT vs V5 E1: gain at the borrowed gap; still gain with seed 44 moved inside (+0.0003)",
                "ok": form3(d, bg) == "gain" and form3({**d, 44: d[44] + 0.0003}, bg) == "gain"})
    out.append({"check": f"stored verdicts compared: {n} from read3.json (A, R, V5, V8 x E1, map3)", "ok": n == 8})
    return out


# -------------------------------------------------------------------------------------------------------- read
WANT_REC = {"V5_43": "eb0b7206f3b3ac23281d9c59885b8eb5d86ecc3b396039fd7cba1b4b7a9af44c",
            "R44": "592fe708090429e65857280f0efa266084488dbb784b86c1a59f40135feb9885"}


def base(state: str) -> str:
    """The form's verdict: "not settled" is a §22.3 "level"."""
    return "level" if state == "not settled" else state


# ------------------------------------------------------------------------------------------------- the gap wording
def wkey(now: str, older: str) -> str:
    """The wording's case, from the verdict under the new gap and under the older gap (same differences, same form)."""
    n, o = base(now), base(older)
    if n == o and n in ("gain", "behind"):
        return "beats" if n == "gain" else "behind"
    if n in ("gain", "behind"):
        return ("ahead" if n == "gain" else "behind") + ", depends on the gap"
    if o in ("gain", "behind"):
        return f"{now} stands; the older gap: {o}"
    return now


WORDS = {
    "beats": "{beats} (a gain under both gaps)",
    "behind": "behind (under both gaps)",
    "ahead, depends on the gap": "ahead, but the verdict depends on which seed gap is used: a gain only under the new, "
                                 "smaller gap. Not a claim; the text says no more than \"ahead by about a seed gap\"",
    "behind, depends on the gap": "behind, but the verdict depends on which seed gap is used: behind only under the new, "
                                  "smaller gap. Not a claim; the text says no more than \"behind by about a seed gap\"",
}


def wording(now: str, older: str, beats: str = "beats") -> str:
    """mor-orch's words (23 Dec): gain under both gaps "beats"; under the new, smaller gap only "ahead, but the verdict
    depends on which seed gap is used"; under the older gap only, the new verdict stands and the disagreement is stated.
    The same for "behind", which no row of either rule can reach (note §24.3, §25.4)."""
    k = wkey(now, older)
    if k in WORDS:
        return WORDS[k].format(beats=beats)
    if " stands; " in k:
        return f"{now}: the new verdict stands; under the older gap it reads {base(older)}, and the disagreement is stated"
    return f"{now} (the older gap: {older})"


def today_status(m: dict) -> dict:
    """R44's read opens with today's status (mor-orch, 23 Dec): A against R on two seeds, plan 6.1.1's form with R's
    two-seed gap, and the seed that keeps it level."""
    out = {}
    for q in MEAS:
        g2 = abs(m["R43"][q] - m["R42"][q])
        d = {k: m[f"A{k}"][q] - m[f"R{k}"][q] for k in (42, 43)}
        st = form2(d, g2)
        mg = {k: r4(d[k] + g2) for k in d}
        why = "".join(f", because seed {k} is inside R's gap by {mg[k]:.4f}" for k in d if not mg[k] < 0) if st == "level" else ""
        out[q] = {"state": st, "margin": mg, "gap_R2": g2, "d": {k: round(v, 6) for k, v in d.items()},
                  "text": f"A against R on {q} is {st} with two seeds{why}"}
    return out


def read(unit: str, run_files: Path, e1_dir: Path, out: Path) -> int:
    """The run's E1 (pooled CE over image tokens, mor_codetable_read.e1_load) and map3 (the logged eval at 3300,
    mor_codetable_read.logged/map3), then every row of the rule above at that value. Refuses a run that does not count
    (note §24.1 / §25): no train_done.json, a stop or yield file, another data record, E1 not fp32 on the Titan X or
    not the 4,416 rows."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mcr", Path(__file__).with_name("mor_codetable_read.py"))
    mcr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mcr)
    run_files, e1_dir = Path(run_files), Path(e1_dir)
    why = []
    if not (run_files / "train_done.json").is_file():
        why.append("no train_done.json")
    why += [f"{f} present" for f in ("sentinel_stop.json", "record_stop.json", "yielded.json") if (run_files / f).exists()]
    import hashlib
    rec = hashlib.sha256((run_files / "temporal_data.json").read_bytes()).hexdigest() if (run_files / "temporal_data.json").is_file() else None
    if rec != WANT_REC[unit]:
        why.append(f"data record {rec} is not {WANT_REC[unit][:16]}")
    e = mcr.e1_load(e1_dir)
    mt = e["metrics"]
    if mt.get("precision") != "fp32" or "TITAN X" not in str(mt.get("gpu")) or int(mt.get("n_eval_rows", 0)) != 4416:
        why.append(f"E1 not as its siblings: {mt.get('precision')}, {mt.get('gpu')}, {mt.get('n_eval_rows')} rows")
    if bool(mt.get("has_router")):   # only a learned router records True (A42, A44); R42, R43, V5, U2, CT44: False
        why.append(f"has_router {mt.get('has_router')} for {unit}")
    if (e["depth"] is not None) != (unit == "R44"):   # R's random router writes depths; a vanilla none
        why.append(f"depth arrays {'present' if e['depth'] is not None else 'absent'} for {unit}")
    lg = mcr.logged(run_files, 3300)
    val = {"E1": float(e["e1"]), "map3": float(mcr.map3(lg)) if lg else None}
    if val["map3"] is None:
        why.append("no logged eval at 3300")
    m = load()
    res = {"unit": unit, "run_files": str(run_files), "e1_dir": str(e1_dir), "value": val, "counts": not why,
           "why_not": why, "read_at": __import__("time").strftime("%F %T %Z"), "rows": {}}

    def row(label, today, new, older, d, g_new, g_old, beats, **extra):
        flip = base(today) != base(new)
        return {"row": label, "today": today, "now": new, "flip": flip, "older_gap_verdict": older,
                "yardstick_only": flip and base(older) == base(today), "wording": wording(new, older, beats),
                "d": {k: round(x, 6) for k, x in d.items()}, "gap_new": g_new, "gap_older": g_old, **extra}
    if not why and unit == "V5_43":
        for q in MEAS:
            bg = borrowed_gap(m, q)
            for label, arm, seeds, form, role in V5_ROWS:
                f = form2 if form == "2" else settled3
                today = f(v5_d(m, arm, seeds, q, None), bg)
                new = v5_state(m, arm, seeds, form, q, val[q])
                older = v5_state(m, arm, seeds, form, q, val[q], gap=bg)
                res["rows"].setdefault(q, []).append(row(
                    label, today, new, older, v5_d(m, arm, seeds, q, val[q]), abs(val[q] - m["V5"][q]), bg,
                    "beats V5 by more than a seed gap", role=role, gap_V5=abs(val[q] - m["V5"][q]),
                    beside_borrowed_gap=older))
    if not why and unit == "R44":
        res["today_status"] = today_status(m)
        for q in MEAS:
            r42, r43 = m["R42"][q], m["R43"][q]
            g3 = r3_gap(m, q, val[q])
            for arm in ("A", "CT"):
                d = {k: m[f"{arm}{k}"][q] - m[f"R{k}"][q] for k in (42, 43)}
                today = form2(d, abs(r43 - r42))
                if arm == "CT":
                    today = settled3({**d, 44: m["CT44"][q] - (r42 + r43) / 2}, abs(r43 - r42))
                d[44] = m[f"{arm}44"][q] - val[q]
                new = settled3(d, g3)
                older = settled3(d, abs(r43 - r42))
                res["rows"].setdefault(q, []).append(row(
                    f"{arm} against R, three seeds paired, R's three-seed gap", today, new, older, d, g3,
                    abs(r43 - r42), f"{arm} beats random by more than R's seed gap", gap_R3=g3,
                    beside_two_seed_gap_held=older))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"read_{unit}.json").write_text(json.dumps(res, indent=1))
    L = [f"# {unit}: read {res['read_at']}", ""]
    if "today_status" in res:
        L += ["Today's status, by this same rule (two seeds, plan 6.1.1's form, R's two-seed gap): "
              + "; ".join(t["text"] for t in res["today_status"].values()) + ".", ""]
    L += [f"- value: E1 {val['E1']}, map3 {val['map3']}",
          f"- counts: {res['counts']}" + (f" ({'; '.join(why)})" if why else "")]
    older_name = "V5's borrowed gap" if unit == "V5_43" else "R's two-seed gap"
    for q, rows in res["rows"].items():
        L.append(f"\n## {q}\n")
        for r in rows:
            fl = ""
            if r["flip"]:
                fl = (f" (FLIP, the yardstick's alone: under the older gap it stays {base(r['older_gap_verdict'])})"
                      if r["yardstick_only"] else " (FLIP)")
            L.append(f"- **{r['row']}**: today {r['today']} -> now **{r['now']}**{fl}. Beside it, {older_name} held "
                     f"({r['gap_older']:.6f}): {r['older_gap_verdict']}. Wording: {r['wording']}. d {r['d']}; "
                     f"the new gap {r['gap_new']:.6f}.")
    (out / f"read_{unit}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0 if res["counts"] else 3


def wording_rule(m: dict, stored: dict) -> tuple[dict, list]:
    """Where each wording applies, as intervals of v (V5_43) and x (R44), on rules.json's grids. Each row's new-gap and
    older-gap regions must equal rules.json's stored ones (the wording is built on the pre-registered regions)."""
    res, ck, swapped_fails = {"v5_s43": {}, "r44": {}}, [], 0

    def mono(tag, keys, gnew, gold):
        nonlocal swapped_fails
        a = [i for i, k in enumerate(keys) if k.endswith(", depends on the gap")]
        b = [i for i, k in enumerate(keys) if " stands; the older gap: " in k]
        ok = all(gnew[i] < gold[i] for i in a) and all(gnew[i] > gold[i] for i in b)
        swapped_fails += bool(a or b) and not (all(gnew[i] > gold[i] for i in a) and all(gnew[i] < gold[i] for i in b))
        return {"check": f"{tag}: a verdict under one gap only is under the smaller gap ({len(a)} + {len(b)} grid points)",
                "ok": bool(ok)}
    for q in MEAS:
        v42, bg, step = m["V5"][q], borrowed_gap(m, q), 1e-5
        xs = np.round(np.arange(v42 - 0.12, v42 + 0.12 + step / 2, step), 6)
        rows = []
        for i, (label, arm, seeds, form, role) in enumerate(V5_ROWS):
            st = [v5_state(m, arm, seeds, form, q, float(x)) for x in xs]
            so = [v5_state(m, arm, seeds, form, q, float(x), gap=bg) for x in xs]
            s = stored["v5_s43"][q]["rows"][i]
            ck.append({"check": f"V5 {q}, {label}: built on rules.json's own-gap and borrowed-gap regions",
                       "ok": s["row"] == label and intervals(xs, st) == s["regions_own_gap"]
                       and intervals(xs, so) == s["regions_borrowed_gap_descriptive"]})
            keys = [wkey(a, b) for a, b in zip(st, so)]
            ck.append(mono(f"V5 {q}, {label}", keys, np.abs(xs - v42), np.full(len(xs), bg)))
            rows.append({"row": label, "arm": arm, "role": role, "regions": intervals(xs, keys)})
        res["v5_s43"][q] = {"V5_42": v42, "older_gap": bg, "rows": rows}
    for q in MEAS:
        r42, r43, step = m["R42"][q], m["R43"][q], 1e-5
        g2 = abs(r43 - r42)
        xs = np.round(np.arange(min(r42, r43) - 0.08, max(r42, r43) + 0.08 + step / 2, step), 6)
        rows = []
        for i, arm in enumerate(("A", "CT")):
            d2 = {k: m[f"{arm}{k}"][q] - m[f"R{k}"][q] for k in (42, 43)}
            st, so, gn = [], [], []
            for x in xs:
                d = {**d2, 44: m[f"{arm}44"][q] - float(x)}
                g3 = r3_gap(m, q, float(x))
                st.append(settled3(d, g3)); so.append(settled3(d, g2)); gn.append(g3)
            s = stored["r44"][q]["rows"][i]
            ck.append({"check": f"R44 {q}, {arm} against R: built on rules.json's three-seed-gap and two-seed-gap regions",
                       "ok": s["arm"] == arm and intervals(xs, st) == s["regions"]
                       and intervals(xs, so) == s["regions_two_seed_gap_held_descriptive"]})
            keys = [wkey(a, b) for a, b in zip(st, so)]
            ck.append(mono(f"R44 {q}, {arm} against R", keys, np.array(gn), np.full(len(xs), g2)))
            rows.append({"row": f"{arm} against R", "arm": arm, "regions": intervals(xs, keys)})
        res["r44"][q] = {"R42": r42, "R43": r43, "older_gap": g2, "rows": rows}
    ck.append({"check": "control: with the gaps' roles swapped, the smaller-gap check fails on some row", "ok": swapped_fails > 0,
               "rows_failing_swapped": swapped_fails})
    # the words themselves, and a control: the mapping is not symmetric in its two arguments
    w = {p: wording(*p, beats="beats X") for p in [("gain", "gain"), ("gain", "level"), ("gain", "not settled"),
                                                   ("level", "gain"), ("not settled", "gain"), ("level", "level")]}
    ck += [{"check": "wording: gain under both gaps -> 'beats'", "ok": w[("gain", "gain")].startswith("beats X")},
           {"check": "wording: gain under the new gap only -> 'ahead, but the verdict depends on which seed gap is used'",
            "ok": all(w[p].startswith("ahead, but the verdict depends on which seed gap is used") and
                      "ahead by about a seed gap" in w[p] for p in [("gain", "level"), ("gain", "not settled")])},
           {"check": "wording: gain under the older gap only -> the new verdict stands, the disagreement stated",
            "ok": w[("level", "gain")].startswith("level: the new verdict stands")
            and w[("not settled", "gain")].startswith("not settled: the new verdict stands")},
           {"check": "control: the swapped pair (level, gain) does not read 'depends'", "ok": "depends" not in w[("level", "gain")]},
           {"check": "wording: no gain under either gap -> the new verdict", "ok": w[("level", "level")].startswith("level")}]
    # R44's opening line, and a control: seed 42 moved 0.0008 further would make today's two-seed verdict a gain
    ts = today_status(m)["E1"]
    d0 = {k: m[f"A{k}"]["E1"] - m[f"R{k}"]["E1"] for k in (42, 43)}
    ck += [{"check": "today: A against R on E1, two seeds: level, seed 42 inside R's gap by 0.0007, seed 43 not",
            "ok": ts["state"] == "level" and ts["margin"][42] == 0.0007 and ts["margin"][43] < 0, "text": ts["text"]},
           {"check": "control: seed 42 moved by -0.0008 makes it a gain",
            "ok": form2({**d0, 42: d0[42] - 0.0008}, ts["gap_R2"]) == "gain"}]
    return res, ck


def md_wording(w: dict) -> str:
    L = ["# The gap wording's regions (mor_ov_rules.py --wording; note §24.6 and §25.7)", "",
         "Keys: 'beats' = a gain under both gaps; 'ahead, depends on the gap' = a gain under the new, smaller gap only "
         "(the text says no more than \"ahead by about a seed gap\"); '<verdict> stands; the older gap: gain' = the new "
         "verdict stands and the disagreement is stated; otherwise the new verdict.", ""]
    for unit, name in (("v5_s43", "V5-s43: v = V5_43; the older gap is V5's borrowed gap"),
                       ("r44", "R44: x = R44; the older gap is R's two-seed gap")):
        for q, r in w[unit].items():
            L += [f"## {name}, {q} (older gap {r['older_gap']:.6f})", ""]
            for row in r["rows"]:
                L.append(f"- **{row['row']}**: " + "; ".join(f"[{a['from']:.6f}, {a['to']:.6f}] {a['state']}" for a in row["regions"]))
            L.append("")
    return "\n".join(L)


def md(v5: dict, r44: dict) -> str:
    L = ["# Verdict regions (mor_ov_rules.py)", ""]
    for q in MEAS:
        r = v5[q]
        L += [f"## V5-s43, {q}: v = V5_43's {q}; V5_42 = {r['V5_42']:.5f}; borrowed gap {r['borrowed_gap']:.6f}", ""]
        for row in r["rows"]:
            regs = "; ".join(f"[{a['from']:.6f}, {a['to']:.6f}] {a['state']}" for a in row["regions_own_gap"])
            regb = "; ".join(f"[{a['from']:.6f}, {a['to']:.6f}] {a['state']}" for a in row["regions_borrowed_gap_descriptive"])
            L.append(f"- **{row['row']}** ({row['role']}): today {row['today']} (d {row['today_d']}). Own gap: {regs}")
            L.append(f"  - beside, the borrowed gap held: {regb}")
        L.append("")
    for q in MEAS:
        r = r44[q]
        L += [f"## R44, {q}: x = R44's {q}; R42 {r['R42']:.5f}, R43 {r['R43']:.5f}; two-seed gap {r['two_seed_gap']:.6f}, "
              f"three-seed gap {r['gap_inside_range']:.6f} for x inside [R42, R43]", ""]
        for row in r["rows"]:
            regs = "; ".join(f"[{a['from']:.6f}, {a['to']:.6f}] {a['state']}" for a in row["regions"])
            regk = "; ".join(f"[{a['from']:.6f}, {a['to']:.6f}] {a['state']}" for a in row["regions_two_seed_gap_held_descriptive"])
            L.append(f"- **{row['row']}**: d(42, 43) {row['d_42_43']}; today {row['today']}. {regs}")
            L.append(f"  - beside, R's two-seed gap held: {regk}")
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--read", choices=("V5_43", "R44"), help="read the run instead of writing the regions")
    ap.add_argument("--run-files", type=Path, help="the pulled reading files of the run")
    ap.add_argument("--e1-dir", type=Path, help="run_e1_ov.sh's e1_<unit> directory")
    ap.add_argument("--wording", action="store_true", help="write the gap wording's regions (rules_wording.*)")
    ap.add_argument("--stored", type=Path, default=OUT / "rules.json", help="the pre-registered regions to build on")
    a = ap.parse_args()
    if a.read:
        return read(a.read, a.run_files, a.e1_dir, a.out)
    if a.wording:
        m = load()
        w, ck = wording_rule(m, json.loads(a.stored.read_text()))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "rules_wording.json").write_text(json.dumps({"checks": ck, "stored": str(a.stored), **w}, indent=1))
        (a.out / "rules_wording.md").write_text(md_wording(w))
        bad = [c for c in ck if not c["ok"]]
        print(f"wording checks: {len(ck) - len(bad)} of {len(ck)} pass" + ("" if not bad else f"; FAIL: {bad}"))
        print(md_wording(w))
        return 1 if bad else 0
    m = load()
    ck = check(m)
    v5, r44 = v5_rule(m), r44_rule(m)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rules.json").write_text(json.dumps({"checks": ck, "v5_s43": v5, "r44": r44}, indent=1))
    (a.out / "rules.md").write_text(md(v5, r44))
    bad = [c for c in ck if not c["ok"]]
    print(f"checks: {len(ck) - len(bad)} of {len(ck)} pass" + ("" if not bad else f"; FAIL: {bad}"))
    print(md(v5, r44))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
