#!/usr/bin/env python
"""Paper C Thread 1: the reads of C1.2 and C1.4, by the rules fixed on 3 Dec before any number (`.venv`, CPU).

docs/plans/paper_c_thread1.md, C1.2 and C1.4. This collects each model's records and applies the rules. It trains,
decodes and scores nothing: the records are those the existing tools write.
  BEN         eval_ben.py's val metrics, <dir>/val/{S2,S1S2}.json: K = 8, macro F1 at 0.5 (marginal_macro_f1_at_0.5)
              on all 4,000 val patches, decoded at fp32 (autocast none), which binds every N6-based model (5 Dec).
  maps        step52_score.py's score.json: the per-pixel vote of K = 8 samples, GEO-Bench-2's mIoU, on every val
              view (PASTIS-7 482, CloudSen12 4,815, KuroSiwo 1,000), variant full, split val.
  forgetting  eval_forgetting.py's reading (forgetting.json, tokens_ce.npz): the 4,416 held-out rows at fp32, paired
              per token by eo/experiments/temporal/forgetting_compare.compare.
  time        read_ckpt_nc.sh full's margins.json (pilot_margins.margins_nc) and the run.json beside it.
A C1.2 arm is read at its final checkpoint (checkpoint-2222), once: every record must name that checkpoint of its run.
A C1.4 record names the save its run's own rule picked, as S's do.

THE RULES (the plan's, copied; scores in points, x 100)
  bar         per task and BEN row: S-bar - max(1.0, 2 SD*). S-bar is the mean of S's seeds 42-44 at the screening
              decode; SD* the larger of S's sample SD and the recorded K = 8 seed SD on the old base (BEN S2 0.49,
              S1+S2 0.88; PASTIS-7 0.49; CloudSen12 0.19; KuroSiwo none, its own seeds alone).
  parity      M1 >= the bar.
  forgetting  CE(M1) - CE(M0) <= +0.02 overall and <= +0.05 on every modality, on the 4,416 rows. Beside, not ruled:
              CE(M0) - CE(N6 final) and CE(M1) - CE(N6 final), paired the same way although the tables differ in size
              (85,680 against 81,296 ids; every other field of the two readings must agree).
  time        every verdict of margins_nc passes: the same 36 that N6 final and the pilot's checkpoint-2960 passed
              (a verdict missing or provisional fails). Beside: each cell's CE against M0's.
  outcome     (A) every task and row at parity, forgetting and time pass: M1 is the one model, no C1.3.
              (B) forgetting or time fails: C1.3, option R.
              (C) both pass, and some tasks or rows miss parity: C1.3, option D if every miss is at most twice its
                  margin (bar - M1 <= 2 max(1.0, 2 SD*): the plan's "misses its bar by at most twice the bar", read
                  as twice the margin), else option X.
              (D) no task at parity: C1.3, option X2.
              A task is at parity when all its rows are (BEN: S2 and S1+S2). When (B) and (D) both hold, the read
              names both and picks neither: the plan does not order them.
  question 2  per task and BEN row: d = mean(M1+L) - mean(S), seeds 42-44 each; m = max(1.0, 2 SD*), SD* the larger
              of both arms' sample SDs and the recorded one. "Multi-task training is a better starting point" iff
              d > m on at least 3 of the 4 tasks, BEN counting only when both its rows clear m. A loss (d < -m) on any
              task or row is reported. Otherwise level.
  question 3  KuroSiwo at 10% of its labels: d = mean(from M1-K) - mean(from M0), seeds 42-44; m = max(1.0, 2 SD*),
              SD* the larger of the two arms' sample SDs (none recorded). "An output learned on some tasks helps the
              next task that writes it" iff d > m; otherwise a second, consistent negative beside R1. The 1% and 100%
              points and the 0% zero-shot read are reported with it.
  merge       the baseline that fails, and goes no further, if it keeps under 95% of S-bar on any task or BEN row;
              otherwise a competitive baseline.

    python eo/experiments/paper_c/thread1_read.py bars [--out DIR]          S's bars, recomputed from S's records
    python eo/experiments/paper_c/thread1_read.py c12 SPEC.json [--out DIR]   C1.2 (spec: C12_SPEC below)
    python eo/experiments/paper_c/thread1_read.py c14 SPEC.json [--out DIR]   C1.4 (spec: C14_SPEC below)
    python eo/experiments/paper_c/thread1_read.py selftest                    each loader and rule, with controls
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path("/data/enric/reports/paper_c/thread1/read")
BEN_BARS = Path("/data/enric/reports/paper_c/thread1/ben_s/parity_bars.json")
BEN_SEEDS = Path("/data/enric/reports/paper_c/thread1/ben_s/seeds_read/read.json")
BEN_VAL = Path("/data/enric/reports/benv2/opt/val")
MAP_READ = Path("/data/enric/reports/paper_c/thread1/map_s/read/read.json")
N6_MARGINS = Path("/data/enric/reports/temporal/nc/b10cltrxnct_n6/checkpoint-23680/margins.json")
PILOT_MARGINS = Path("/data/enric/reports/temporal/nc/b10cltrxnct_pilot/checkpoint-2960/margins.json")
PILOT_QUARTER = Path("/data/enric/reports/temporal/nc/b10cltrxnct_pilot/checkpoint-740/margins.json")
N6_FORGET = Path("/data/enric/reports/temporal/forgetting/b10cltrxnct_n6/checkpoint-23680")
FINAL = "checkpoint-2222"

ROWS = {"ben": ("S2", "S1S2"), "pastis": ("map",), "cloudsen12": ("map",), "kurosiwo": ("map",)}
TASKS = tuple(ROWS)
CELLS = tuple(f"{t}/{r}" for t, rs in ROWS.items() for r in rs)          # ben/S2, ben/S1S2, pastis/map, ...
MAP_KEY = {"pastis": "p7", "cloudsen12": "c12", "kurosiwo": "ks"}          # read_ms.py's task keys
VIEWS = {"pastis": 482, "cloudsen12": 4815, "kurosiwo": 1000}
RECORDED_SD = {"ben/S2": 0.49, "ben/S1S2": 0.88, "pastis/map": 0.49, "cloudsen12/map": 0.19, "kurosiwo/map": None}
FORGET_ALL, FORGET_MOD = 0.02, 0.05
MERGE_SHARE = 0.95

C12_SPEC = """{
  "bars": "<bars.json written by `bars` (default OUT/bars.json)>",
  "arms": {
    "M1":   {"run": "<run id>", "ben": "<eval_ben.py's output dir: val/S2.json, val/S1S2.json>",
             "pastis": {"score": "<score.json>", "z8": "<its decode's z8_<precision>.json>"},
             "cloudsen12": {"score": ..., "z8": ...}, "kurosiwo": {"score": ..., "z8": ...},
             "forgetting": "<eval_forgetting.py's reading dir>", "margins": "<margins.json>"},
    "M0":   {"run": "...", "forgetting": "...", "margins": "..."},
    "M1-K": {"run": "...", "ben": "...", "pastis": "...", "cloudsen12": "...", "forgetting": "...", "margins": "..."}},
  "n6_final": {"forgetting": "<default: N6's reading>", "margins": "<default: N6's margins.json>"},
  "zero_shot": {"<label>": "<thread1_zeroshot.py's read json>"}
}  (M1 needs every key; M0 forgetting and margins; M1-K and zero_shot are descriptive and optional)"""
C14_SPEC = """{
  "bars": "<bars.json>",
  "m1l": {"ben": [REC, REC, REC], "pastis": [...], "cloudsen12": [...], "kurosiwo": [...]},
  "label_curve": {"M1-K": {"0.01": [REC x 3], "0.10": [...], "1.00": [...]}, "M0": {...}},
  "zero_shot": {"M1-K": "<thread1_zeroshot.py's read json>", "M0": "..."},
  "merge": {"ben": REC, "pastis": REC, "cloudsen12": REC, "kurosiwo": REC}
}  REC = {"path": <a BEN output dir or a score.json>, "run": <run id>, "checkpoint": <the save its rule picked>},
       and for a map task also "z8": <its decode's z8_<precision>.json>"""


# ------------------------------------------------------------------ loaders

def _tail(p) -> tuple:
    """A checkpoint path's (run, checkpoint) names: the records hold lts4 or workstation paths."""
    q = Path(str(p).rstrip("/"))
    return q.parent.name, q.name


def _ben_file(path, row: str) -> Path:
    p = Path(path)
    for f in (p / "val" / f"{row}.json", p / f"{row}.json", p):
        if f.is_file():
            return f
    raise FileNotFoundError(f"no BEN record for {row} under {p}")


def ben_score(path, row: str, run=None, checkpoint=None) -> dict:
    """One BEN row's K = 8 macro F1 at 0.5, in points, from eval_ben.py's val record, after its checks."""
    f = _ben_file(path, row)
    d = json.loads(f.read_text())
    bad = []
    if d.get("condition") != row:
        bad.append(f"condition {d.get('condition')!r}, not {row}")
    for k, want in (("k", 8), ("n", 4000), ("autocast", "none"), ("wrong_input", False), ("limit", None)):
        if d.get(k) != want:
            bad.append(f"{k} {d.get(k)!r}, not {want!r}")
    if run is not None and _tail(d.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"checkpoint {d.get('checkpoint')!r}, not {run}/{checkpoint}")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return {"value": 100.0 * float(d["marginal_macro_f1_at_0.5"]), "file": str(f), "checkpoint": d["checkpoint"]}


def z8_problems(path, task: str, run, checkpoint, precision) -> list:
    """A2's cache check (Z8) for the decode a map read came from: passed, its control fired, same task, checkpoint and
    precision (read_ms.py's validity rule for S)."""
    d = json.loads(Path(path).read_text())
    bad = [f"Z8 {k} {got!r}, not {want!r}" for k, got, want in
           (("pass", d.get("pass"), True), ("control_fires", d.get("control_fires"), True),
            ("task", d.get("task"), task), ("precision", d.get("precision"), precision)) if got != want]
    if _tail(d.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"Z8 of {d.get('checkpoint')!r}, not {run}/{checkpoint}")
    return bad


def map_score(path, task: str, run=None, checkpoint=None, z8=None) -> dict:
    """One map task's K = 8 val mIoU, in points, from step52_score.py's score.json, after its checks (and its Z8
    record's, when given)."""
    f = Path(path)
    d = json.loads(f.read_text())
    s = d.get("source", {})
    bad = []
    if z8 is not None:
        bad += z8_problems(z8, task, run, checkpoint, s.get("precision"))
    for k, got, want in (("task", d.get("task"), task), ("K", d.get("K"), 8), ("views", d.get("views"), VIEWS[task]),
                         ("split", s.get("split"), "val"), ("variant", s.get("variant"), "full"),
                         ("arm", s.get("arm"), "b4375_224"), ("greedy", s.get("greedy"), False),
                         ("temperature", s.get("temperature"), 1.0), ("source task", s.get("task"), task)):
        if got != want:
            bad.append(f"{k} {got!r}, not {want!r}")
    if run is not None and _tail(s.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"checkpoint {s.get('checkpoint')!r}, not {run}/{checkpoint}")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return {"value": 100.0 * float(d["result"]["mIoU"]), "file": str(f), "checkpoint": s["checkpoint"],
            "precision": s.get("precision")}


def score(cell: str, path, run=None, checkpoint=None, z8=None) -> dict:
    """A cell's read. A map read in a spec must name its Z8 record: an M arm's, or a C1.4 run's, is valid only with it."""
    task, row = cell.split("/")
    if task == "ben":
        return ben_score(path, row, run, checkpoint)
    if z8 is None:
        raise ValueError(f"{cell}: a map read needs its Z8 record ({path})")
    return map_score(path, task, run, checkpoint, z8)


def _rec(rec, task: str) -> tuple:
    """REC -> (path, run, checkpoint, z8): {path, run, checkpoint} for BEN, plus z8 for a map task."""
    want = {"path", "run", "checkpoint"} | ({"z8"} if task != "ben" else set())
    if not isinstance(rec, dict) or set(rec) != want:
        raise ValueError(f"a {task} record is {sorted(want)}, got {rec!r}")
    return rec["path"], rec["run"], rec["checkpoint"], rec.get("z8")


# ------------------------------------------------------------------ rules

def margin_of(sds) -> tuple:
    """(SD*, max(1.0, 2 SD*)) over the given SDs, None ones ignored."""
    sd_star = max(x for x in sds if x is not None)
    return sd_star, max(1.0, 2.0 * sd_star)


def bar_row(values, recorded) -> dict:
    """C1.2's bar from S's seed values and the recorded SD (None: S's own seeds alone)."""
    if len(values) != 3:
        raise ValueError(f"S has {len(values)} seeds, not 3")
    m, sd = st.mean(values), st.stdev(values)
    sd_star, mg = margin_of([sd, recorded])
    return {"values": list(values), "S_mean": m, "S_sd": sd, "SD_recorded": recorded, "SD_star": sd_star,
            "margin": mg, "bar": m - mg}


def outcome(parity: dict, forgetting_ok: bool, time_ok: bool) -> dict:
    """C1.2's outcome from {cell: {value, bar, margin}}, the forgetting verdict and the time verdict."""
    for c in CELLS:
        if c not in parity:
            raise ValueError(f"no parity read for {c}")
    at = {c: parity[c]["value"] >= parity[c]["bar"] for c in CELLS}
    task_at = {t: all(at[f"{t}/{r}"] for r in ROWS[t]) for t in TASKS}
    misses = {c: parity[c]["bar"] - parity[c]["value"] for c in CELLS if not at[c]}
    small = all(misses[c] <= 2.0 * parity[c]["margin"] for c in misses)
    flags = []
    if not (forgetting_ok and time_ok):
        flags.append("B")
    if not any(task_at.values()):
        flags.append("D")
    if flags:
        label = "+".join(flags)
        follow = {"B": "C1.3 option R", "D": "C1.3 option X2", "B+D": "both B and D hold: the plan orders neither"}[label]
    elif all(at.values()):
        label, follow = "A", "M1 is the one model; no C1.3, C1.4 starts on M1"
    else:
        label, follow = "C", ("C1.3 option D (every miss at most twice its margin)" if small
                              else "C1.3 option X (a miss over twice its margin)")
    return {"outcome": label, "follows": follow, "cell_at_parity": at, "task_at_parity": task_at,
            "misses": misses, "misses_within_twice_margin": small if misses else None}


def margins_verdicts(doc: dict) -> dict:
    """margins.json's verdicts as {name: passed}: one per group with its own `passed`, else one per member that has
    one (the date task has none: descriptive)."""
    out = {}
    for g, c in doc["verdicts"].items():
        if not isinstance(c, dict):
            continue
        if "passed" in c:
            out[g] = c["passed"]
            continue
        for k, v in c.items():
            if isinstance(v, dict) and "passed" in v:
                out[f"{g}/{k}"] = v["passed"]
    return out


def time_read(margins_path, run=None, checkpoint=FINAL, reference=N6_MARGINS) -> dict:
    """The time rule: a full nc1 pass whose verdicts are the reference's (N6 final's 36), every one True."""
    mp = Path(margins_path)
    doc = json.loads(mp.read_text())
    ref = margins_verdicts(json.loads(Path(reference).read_text()))
    got = margins_verdicts(doc)
    bad = []
    if doc.get("pass") != "full" or doc.get("layouts") != "nc1":
        bad.append(f"a {doc.get('pass')} pass of {doc.get('layouts')}, not a full pass of nc1")
    if run is not None:
        rj = mp.parent / "run.json"
        ck = json.loads(rj.read_text()).get("checkpoint", "") if rj.exists() else ""
        if doc.get("checkpoint") != checkpoint or _tail(ck) != (run, checkpoint):
            bad.append(f"margins of {doc.get('checkpoint')} ({ck or 'no run.json'}), not {run}/{checkpoint}")
    missing = sorted(set(ref) - set(got))
    failing = sorted(k for k, v in got.items() if v is not True)
    return {"file": str(mp), "verdicts": len(got), "reference_verdicts": len(ref), "missing": missing,
            "not_passed": failing, "problems": bad, "passed": not (bad or missing or failing)}


def cell_ces(doc: dict) -> dict:
    """Each margins cell's CE (bars, kits, gains, tasks): the time read's descriptive side."""
    out = {}
    for g in ("bars", "kits", "gain", "tasks_vs_base"):
        for k, v in doc["verdicts"].get(g, {}).items():
            if isinstance(v, dict) and "ce" in v:
                out[f"{g}/{k}"] = v["ce"]
    return out


def _fc():
    spec = importlib.util.spec_from_file_location(
        "forgetting_compare", REPO / "eo/experiments/temporal/forgetting_compare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def forgetting_read(reading, base, beside=False, run=None, checkpoint=FINAL) -> dict:
    """forgetting_compare.compare(reading, base): the C1.2 margin when both are M arms. `beside` (an M arm against N6
    final's A1 reading, named explicitly) is forgetting_compare's across_tables: the table size alone may differ,
    every other field and the scored tokens still equal."""
    fc = _fc()
    doc_c, tok_c = fc.load(Path(reading))
    doc_b, tok_b = fc.load(Path(base))
    if run is not None and _tail(doc_c.get("checkpoint", "")) != (run, checkpoint):
        raise ValueError(f"{reading}: a reading of {doc_c.get('checkpoint')}, not {run}/{checkpoint}")
    try:
        rep = fc.compare(doc_c, tok_c, doc_b, tok_b, across_tables=beside)
    except SystemExit as e:
        raise ValueError(f"{reading} against {base}: {e}") from None
    if (fc.MARGIN_ALL, fc.MARGIN_MOD) != (FORGET_ALL, FORGET_MOD):
        raise ValueError("forgetting_compare's margins are not C1.2's")
    rep.update(reading=str(reading), base=str(base), beside=beside)
    return rep


def q2(s_vals: dict, l_vals: dict) -> dict:
    """Question 2 from {cell: [3 values]} for S and for M1+L."""
    cells = {}
    for c in CELLS:
        a, b = s_vals[c], l_vals[c]
        if len(a) != 3 or len(b) != 3:
            raise ValueError(f"{c}: {len(a)} S and {len(b)} M1+L seeds, not 3 and 3")
        sd_star, mg = margin_of([st.stdev(a), st.stdev(b), RECORDED_SD[c]])
        d = st.mean(b) - st.mean(a)
        cells[c] = {"S_mean": st.mean(a), "M1L_mean": st.mean(b), "diff": d, "SD_star": sd_star, "margin": mg,
                    "above": d > mg, "loss": d < -mg}
    task_above = {t: all(cells[f"{t}/{r}"]["above"] for r in ROWS[t]) for t in TASKS}
    n = sum(task_above.values())
    losses = [c for c in CELLS if cells[c]["loss"]]
    verdict = ("better starting point" if n >= 3 else ("a loss, reported" if losses else "level"))
    return {"cells": cells, "tasks_above": task_above, "n_tasks_above": n, "losses": losses, "verdict": verdict}


def q3(from_m1k: list, from_m0: list) -> dict:
    """Question 3 at 10% of KuroSiwo's labels, from the two arms' 3 seed values each."""
    if len(from_m1k) != 3 or len(from_m0) != 3:
        raise ValueError("question 3 needs 3 seeds from each arm")
    sd_star, mg = margin_of([st.stdev(from_m1k), st.stdev(from_m0)])
    d = st.mean(from_m1k) - st.mean(from_m0)
    return {"from_M1-K": st.mean(from_m1k), "from_M0": st.mean(from_m0), "diff": d, "SD_star": sd_star, "margin": mg,
            "helps": d > mg, "verdict": ("an output learned on some tasks helps the next task that writes it"
                                         if d > mg else "not shown: a second, consistent negative beside R1")}


def merge_read(s_means: dict, merge_vals: dict) -> dict:
    cells = {c: {"S_mean": s_means[c], "merge": merge_vals[c], "share": merge_vals[c] / s_means[c],
                 "under_95": merge_vals[c] < MERGE_SHARE * s_means[c]} for c in CELLS}
    under = [c for c in CELLS if cells[c]["under_95"]]
    return {"cells": cells, "under_95": under,
            "verdict": "fails: goes no further" if under else "a competitive baseline"}


# ------------------------------------------------------------------ the S bars

def ben_bars(recorded=None) -> dict:
    """BEN's two bars, recomputed from S's own val records at the save each run's rule picked."""
    recorded = RECORDED_SD if recorded is None else recorded
    pb = json.loads(BEN_BARS.read_text())
    per_run = json.loads(BEN_SEEDS.read_text())["per_run"]
    out = {}
    for row in ROWS["ben"]:
        vals, files = [], []
        for run in pb["runs"]:
            ck = per_run[run][row]["ck"]
            r = ben_score(BEN_VAL / run / ck, row, run, ck)
            vals.append(r["value"])
            files.append(r["file"])
        b = bar_row(vals, recorded[f"ben/{row}"])
        b.update(runs=pb["runs"], files=files)
        out[f"ben/{row}"] = b
    return out


def map_bars(recorded=None, old_base=False) -> dict:
    """The map tasks' bars from read_ms.py's read.json, each run's value read again from its score.json (old_base:
    the old base's S runs in their place, the control)."""
    recorded = RECORDED_SD if recorded is None else recorded
    if not MAP_READ.exists():
        return {}
    rd = json.loads(MAP_READ.read_text())
    out = {}
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        t = rd["tasks"].get(MAP_KEY[task])
        if not t or t.get("problems") or len([r for r in t["runs"] if r]) != 3:
            continue
        if old_base:                                    # the control: each seed read from an old-base S file instead
            files = [t["old_base"]["files"][i % len(t["old_base"]["files"])] for i in range(3)]
            vals = [100.0 * json.loads(Path(f).read_text())["result"]["mIoU"] for f in files]
        else:
            rs = [map_score(r["score_json"], task, r["run"], r["selected"]) for r in t["runs"]]
            vals, files = [r["value"] for r in rs], [r["file"] for r in rs]
        b = bar_row(vals, recorded[f"{task}/map"])
        b.update(runs=[r["run"] for r in t["runs"]], files=files)
        out[f"{task}/map"] = b
    return out


def bars_check(ben: dict, maps: dict) -> list:
    """Differences between the recomputed bars and the stored ones (parity_bars.json, read_ms.py's read.json)."""
    off = []
    pb = json.loads(BEN_BARS.read_text())["bars"]
    for row in ROWS["ben"]:
        b, s = ben[f"ben/{row}"], pb[row]
        if any(abs(x - y) > 1e-4 for x, y in zip(b["values"], s["k8"])):
            off.append(f"ben/{row} values {b['values']} != {s['k8']}")
        for k in ("S_mean", "SD_star", "margin", "bar"):
            if abs(b[k] - s[k]) > 1e-3:
                off.append(f"ben/{row} {k} {b[k]:.4f} != {s[k]}")
    if maps:
        rd = json.loads(MAP_READ.read_text())["tasks"]
        for c, b in maps.items():
            s = rd[MAP_KEY[c.split("/")[0]]]
            if any(abs(x - r["miou"]) > 1e-9 for x, r in zip(b["values"], s["runs"])):
                off.append(f"{c} values {b['values']} != {[r['miou'] for r in s['runs']]}")
            for k, sk in (("S_mean", "mean"), ("SD_star", "sd_star"), ("margin", "margin"), ("bar", "bar")):
                if abs(b[k] - s[sk]) > 1e-9:
                    off.append(f"{c} {k} {b[k]:.4f} != {s[sk]}")
    return off


def cmd_bars(out: Path) -> int:
    ben, maps = ben_bars(), map_bars()
    off = bars_check(ben, maps)
    if off:
        print("the recomputed bars differ from the stored ones:\n  " + "\n  ".join(off))
        return 1
    rows = {**ben, **maps}
    pending = [c for c in CELLS if c not in rows]
    doc = {"rule": "bar = S-bar - max(1.0, 2 SD*); SD* = max(S's sample SD over seeds 42-44, the recorded old-base "
                   "K = 8 SD); scores in points", "rows": rows, "pending": pending,
           "checked_against": [str(BEN_BARS)] + ([str(MAP_READ)] if maps else [])}
    out.mkdir(parents=True, exist_ok=True)
    (out / "bars.json").write_text(json.dumps(doc, indent=1) + "\n")
    for c, b in rows.items():
        print(f"{c:15s} S {', '.join(f'{v:.2f}' for v in b['values'])}: mean {b['S_mean']:.2f}, SD {b['S_sd']:.2f}, "
              f"SD* {b['SD_star']:.2f}, bar {b['bar']:.2f}")
    print(f"pending: {pending or 'none'}; wrote {out / 'bars.json'}")
    return 0


# ------------------------------------------------------------------ C1.2

def _load_bars(spec) -> dict:
    doc = json.loads(Path(spec.get("bars", OUT / "bars.json")).read_text())
    if doc.get("pending"):
        raise ValueError(f"bars pending for {doc['pending']}: the read needs every bar")
    return doc["rows"]


def cmd_c12(spec_path: Path, out: Path) -> int:
    spec = json.loads(spec_path.read_text())
    bars = _load_bars(spec)
    arms = spec["arms"]
    n6 = {"forgetting": str(N6_FORGET), "margins": str(N6_MARGINS), **spec.get("n6_final", {})}
    rep = {"spec": str(spec_path), "spec_doc": spec, "bars": bars, "arms": {}}
    for arm in ("M1", "M1-K"):
        if arm not in arms:
            continue
        a = arms[arm]
        cells = {}
        for c in CELLS:
            task = c.split("/")[0]
            if task not in a:
                continue
            if task == "ben":
                r = score(c, a[task], a["run"], FINAL)
            else:
                if not isinstance(a[task], dict) or set(a[task]) != {"score", "z8"}:
                    raise ValueError(f"{arm} {task}: a map read is {{score, z8}}, got {a[task]!r}")
                r = score(c, a[task]["score"], a["run"], FINAL, a[task]["z8"])
            r.update(bar=bars[c]["bar"], margin=bars[c]["margin"], S_mean=bars[c]["S_mean"],
                     at_parity=r["value"] >= bars[c]["bar"], minus_bar=r["value"] - bars[c]["bar"])
            cells[c] = r
        rep["arms"][arm] = {"cells": cells}
    m1, m0 = arms["M1"], arms["M0"]
    forg = forgetting_read(m1["forgetting"], m0["forgetting"], run=m1["run"])
    rep["forgetting"] = forg
    beside = {}
    for arm in ("M0", "M1", "M1-K"):
        if arm in arms:
            beside[f"{arm} - N6 final"] = forgetting_read(arms[arm]["forgetting"], n6["forgetting"], beside=True,
                                                          run=arms[arm]["run"])
    if "M1-K" in arms:
        beside["M1-K - M0"] = forgetting_read(arms["M1-K"]["forgetting"], m0["forgetting"], run=arms["M1-K"]["run"])
    rep["forgetting_beside"] = beside
    tm = {arm: time_read(arms[arm]["margins"], arms[arm]["run"]) for arm in ("M1", "M0", "M1-K") if arm in arms}
    tm["N6 final"] = time_read(n6["margins"])
    rep["time"] = tm
    c1 = cell_ces(json.loads(Path(m1["margins"]).read_text()))
    c0 = cell_ces(json.loads(Path(m0["margins"]).read_text()))
    rep["time_ce_M1_minus_M0"] = {k: c1[k] - c0[k] for k in c1 if k in c0}
    rep["outcome"] = outcome(rep["arms"]["M1"]["cells"], forg["passed"], tm["M1"]["passed"])
    rep["zero_shot"] = {k: json.loads(Path(p).read_text()) for k, p in spec.get("zero_shot", {}).items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "c12.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    lines = ["# Thread 1, C1.2: M0, M1 and M1-K, read by the rule of 3 Dec", "",
             "| Task / row | S-bar | Bar | M1 | M1 - bar | M1-K |", "|---|---|---|---|---|---|"]
    for c in CELLS:
        m = rep["arms"]["M1"]["cells"][c]
        k = rep["arms"].get("M1-K", {}).get("cells", {}).get(c)
        mk = f"{k['value']:.2f}" if k else "—"
        lines.append(f"| {c} | {bars[c]['S_mean']:.2f} | {bars[c]['bar']:.2f} | {m['value']:.2f} | "
                     f"{m['minus_bar']:+.2f} {'at parity' if m['at_parity'] else 'MISS'} | {mk} |")
    g = forg["groups"]
    lines += ["", f"Forgetting, M1 - M0: all {g['all']['diff']:+.4f} [{g['all']['ci95'][0]:+.4f}, "
                  f"{g['all']['ci95'][1]:+.4f}] (margin +0.02); per modality "
              + ", ".join(f"{k} {v['diff']:+.4f}" for k, v in g.items() if k != "all")
              + f" (margin +0.05): {'pass' if forg['passed'] else 'FAIL'}",
              "Beside: " + "; ".join(f"{k} {v['groups']['all']['diff']:+.4f}" for k, v in beside.items()),
              f"Time: M1 {tm['M1']['verdicts']} verdicts, not passed {tm['M1']['not_passed'] or 'none'}, missing "
              f"{tm['M1']['missing'] or 'none'}: {'pass' if tm['M1']['passed'] else 'FAIL'}",
              "", f"**Outcome ({rep['outcome']['outcome']}):** {rep['outcome']['follows']}."]
    (out / "c12.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / 'c12.json'} and c12.md")
    return 0


# ------------------------------------------------------------------ C1.4

def _ks(rec) -> float:
    path, run, ck, z8 = _rec(rec, "kurosiwo")
    return map_score(path, "kurosiwo", run, ck, z8)["value"]


def _vals(recs: dict) -> dict:
    """{task: [REC x n]} -> {cell: [values]}"""
    out = {}
    for c in CELLS:
        task = c.split("/")[0]
        if task in recs:
            out[c] = [score(c, *_rec(r, task))["value"] for r in recs[task]]
    return out


def cmd_c14(spec_path: Path, out: Path) -> int:
    spec = json.loads(spec_path.read_text())
    bars = _load_bars(spec)
    rep = {"spec": str(spec_path), "spec_doc": spec}
    s_vals = {c: bars[c]["values"] for c in CELLS}
    if "m1l" in spec:
        rep["question_2"] = q2(s_vals, _vals(spec["m1l"]))
    if "label_curve" in spec:
        lc = spec["label_curve"]
        pts = {arm: {fr: [_ks(x) for x in recs] for fr, recs in lc[arm].items()} for arm in ("M1-K", "M0")}
        rep["label_curve"] = pts
        rep["question_3"] = q3(pts["M1-K"]["0.10"], pts["M0"]["0.10"])
        rep["question_3"]["beside"] = {fr: {arm: st.mean(pts[arm][fr]) for arm in pts} for fr in ("0.01", "1.00")
                                       if all(fr in pts[a] for a in pts)}
        rep["question_3"]["zero_shot"] = {k: json.loads(Path(p).read_text()) for k, p in
                                          spec.get("zero_shot", {}).items()}
    if "merge" in spec:
        mv = {c: score(c, *_rec(spec["merge"][c.split("/")[0]], c.split("/")[0]))["value"] for c in CELLS}
        rep["merge"] = merge_read({c: bars[c]["S_mean"] for c in CELLS}, mv)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c14.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    for k in ("question_2", "question_3", "merge"):
        if k in rep:
            print(f"{k}: {rep[k]['verdict']}")
    print(f"wrote {out / 'c14.json'}")
    return 0


# ------------------------------------------------------------------ self-test

def selftest() -> int:
    res = []

    def check(name, ok, detail):
        res.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    def raises(fn) -> str:
        try:
            fn()
        except (ValueError, FileNotFoundError) as e:
            return str(e)[:160]
        return ""

    # R1: BEN's bars, recomputed from S's records, equal the stored ones; without O7's SD they move
    t0 = time.time()
    ben = ben_bars()
    off = bars_check(ben, {})
    check("R1 BEN bars", not off, f"S2 {ben['ben/S2']['bar']:.4f}, S1+S2 {ben['ben/S1S2']['bar']:.4f} from "
          f"{len(ben['ben/S2']['files']) * 2} val records equal parity_bars.json (off: {off})")
    ctl = ben_bars(recorded={**RECORDED_SD, "ben/S1S2": None})
    off_c = bars_check(ctl, {})
    check("R1 control", bool(off_c), f"S's own SD alone (no recorded SD): {len(off_c)} fields differ, S1+S2's bar "
          f"{ctl['ben/S1S2']['bar']:.4f}")
    # R2: the map bars, once read_ms.py has read the nine runs
    maps = map_bars()
    if maps:
        off = [o for o in bars_check(ben, maps) if not o.startswith("ben/")]
        check("R2 map bars", not off, f"{sorted(maps)} equal read_ms.py's read.json (off: {off})")
        old = map_bars(old_base=True)
        off_c = [o for o in bars_check(ben, old) if not o.startswith("ben/")]
        check("R2 control", bool(off_c), f"the old base's S runs in their place: {len(off_c)} fields differ")
    else:
        print(f"[SKIP] R2 map bars: {MAP_READ} not written yet (the map S reruns)")
    # R3: the record checks
    s42 = "t1bs_s42_20261205_1312"
    r = ben_score(BEN_VAL / s42 / "checkpoint-3756", "S2", s42, "checkpoint-3756")
    check("R3 BEN record", abs(r["value"] - 65.0965) < 1e-3, f"{s42} S2 at checkpoint-3756: {r['value']:.4f}")
    c1 = raises(lambda: ben_score(BEN_VAL / s42 / "checkpoint-3756", "S2", s42, FINAL))
    c2 = raises(lambda: ben_score(BEN_VAL / "a4bo4_s43_20261201_1430" / "checkpoint-3756", "S2"))
    c3 = raises(lambda: ben_score(BEN_VAL / s42 / "checkpoint-3756" / "val" / "S1S2.json", "S2"))
    check("R3 BEN record controls", c1 and c2 and c3, f"another checkpoint: {c1!r}; O7's bf16 decode: {c2!r}; "
          f"the S1+S2 record as S2: {c3!r}")
    ks = Path("/data/enric/reports/a2_seg/umt/g2/gen/ksg2_s42_20261129_122655")
    ksr = "ksg2_s42_20261129_122655"
    r = map_score(ks / "full_k8/score.json", "kurosiwo", ksr, "checkpoint-3375", ks / "z8_bf16.json")
    check("R3 map record", abs(r["value"] - 68.2371) < 1e-3, f"ksg2 s42 K = 8 with its Z8 at bf16: {r['value']:.4f}")
    z8_bad = json.loads((ks / "z8_bf16.json").read_text())
    z8_bad["pass"] = False
    tmp = OUT / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "z8_failed.json").write_text(json.dumps(z8_bad))
    c1 = raises(lambda: map_score(ks / "full_k40/score.json", "kurosiwo"))
    c2 = raises(lambda: map_score(ks / "full_k8/score.json", "cloudsen12"))
    c3 = raises(lambda: map_score(ks / "full_k8/score.json", "kurosiwo", ksr, FINAL))
    c4 = raises(lambda: map_score(ks / "full_k8/score.json", "kurosiwo", ksr, "checkpoint-3375", tmp / "z8_failed.json"))
    c5 = raises(lambda: score("kurosiwo/map", ks / "full_k8/score.json", ksr, "checkpoint-3375"))
    check("R3 map record controls", c1 and c2 and c3 and c4 and c5, f"K = 40: {c1!r}; another task: {c2!r}; another "
          f"checkpoint: {c3!r}; a failed Z8: {c4!r}; no Z8 record in a spec: {c5!r}")
    # R4: the outcome
    bars = {c: {"bar": 60.0, "margin": 1.0} for c in CELLS}

    def at(vals):
        return {c: dict(bars[c], value=v) for c, v in zip(CELLS, vals)}
    cases = [("A", at([61, 61, 61, 61, 61]), True, True), ("B", at([61] * 5), False, True),
             ("B", at([61] * 5), True, False), ("C/D", at([61, 59, 61, 61, 58.5]), True, True),
             ("C/X", at([61, 61, 61, 57.9, 61]), True, True), ("D", at([59, 61, 59.5, 58, 57]), True, True),
             ("B+D", at([59, 61, 59.5, 58, 57]), False, True)]
    got = []
    for want, p, f_ok, t_ok in cases:
        o = outcome(p, f_ok, t_ok)
        lab = o["outcome"] + ("/D" if o["outcome"] == "C" and o["misses_within_twice_margin"] else
                              "/X" if o["outcome"] == "C" else "")
        got.append((want, lab))
    check("R4 outcome", all(w == g for w, g in got), f"(wanted, got): {got}; BEN at parity only with both rows "
          f"(the D case has S1+S2 at parity, S2 not)")
    o1 = outcome(at([61, 61, 61, 61, 59.99]), True, True)["outcome"]
    o2 = outcome(at([61, 61, 61, 61, 57.99]), True, True)
    check("R4 controls", o1 == "C" and not o2["misses_within_twice_margin"],
          f"one row 0.01 under its bar: {o1}, not A; a miss 0.01 over twice its margin: option X")
    # R5: forgetting, through forgetting_compare
    stored = json.loads((N6_FORGET / "forgetting_compare.json").read_text())
    rep = forgetting_read(N6_FORGET, Path(stored["base"]))
    same = all(rep["groups"][k]["diff"] == stored["groups"][k]["diff"] for k in stored["groups"])
    check("R5 forgetting", same and rep["passed"] == stored["passed"],
          f"N6 final against the nc base reproduces forgetting_compare.json: all {rep['groups']['all']['diff']:+.4f}")
    fc = _fc()
    doc, tok = fc.load(N6_FORGET)
    self_rep = fc.compare(doc, tok, doc, tok)
    doc_x = json.loads(json.dumps(doc))
    tok_x = dict(tok)
    doc_x["per_modality"]["NDVI"]["ce"] += 0.06
    tok_x["ce"] = np.where(tok["label_mod"] == 5, tok["ce"].astype(np.float32) + 0.06, tok["ce"]).astype(np.float16)
    over = fc.compare(doc_x, tok_x, doc, tok)
    check("R5 forgetting control", self_rep["passed"] and not over["passed"]
          and [k for k, v in over["groups"].items() if not v["within_margin"]] == ["NDVI"],
          "an arm against itself passes at 0; NDVI raised by 0.06 fails on NDVI alone")
    doc_v = dict(doc, vocab=85_680)

    def _refusal(fn) -> str:
        try:
            fn()
        except SystemExit as e:
            return str(e)
        return ""
    refused = _refusal(lambda: fc.compare(doc_v, tok, doc, tok))
    across = fc.compare(doc_v, tok, doc, tok, across_tables=True)
    allowed = across["passed"] and across.get("tables") == [85_680, int(doc["vocab"])]
    tok_r = dict(tok, rows=tok["rows"][::-1].copy())
    refused_rows = _refusal(lambda: fc.compare(doc_v, tok_r, doc, tok, across_tables=True))
    refused_prec = _refusal(lambda: fc.compare(dict(doc_v, precision="bf16"), tok, doc, tok, across_tables=True))
    stub = OUT / "_selftest" / "r5_reading"                 # the same through forgetting_read, from files
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "forgetting.json").write_text(json.dumps(doc_v))
    np.savez_compressed(stub / "tokens_ce.npz", **tok)
    via = forgetting_read(stub, N6_FORGET, beside=True)
    check("R5 beside", refused and allowed and refused_rows and refused_prec and via.get("tables") == [85_680, 81_296]
          and via["groups"]["all"]["diff"] == 0.0,
          f"85,680 against 81,296: compare refuses ({refused!r}); across_tables lets only the size differ "
          f"({allowed}, tables {across.get('tables')}); rows reordered ({refused_rows!r}) and another precision "
          f"({refused_prec!r}) still refused; forgetting_read(beside) from files: tables {via.get('tables')}, "
          f"diff {via['groups']['all']['diff']}")
    # R6: time
    n6 = time_read(N6_MARGINS)
    pi = time_read(PILOT_MARGINS)
    check("R6 time", n6["passed"] and pi["passed"] and n6["verdicts"] == 36 == pi["verdicts"],
          f"N6 final {n6['verdicts']} verdicts, the pilot's checkpoint-2960 {pi['verdicts']}: all pass")
    d = json.loads(PILOT_MARGINS.read_text())
    d["verdicts"]["lattice"]["passed"] = False
    (tmp / "margins.json").write_text(json.dumps(d))
    flip = time_read(tmp / "margins.json")
    qu = time_read(PILOT_QUARTER)
    wrong = time_read(N6_MARGINS, run="t1m1_s42", checkpoint=FINAL)
    check("R6 controls", not flip["passed"] and not qu["passed"] and not wrong["passed"],
          f"one verdict flipped: not passed {flip['not_passed']}; the pilot's quarter pass: {qu['problems']}, "
          f"{len(qu['missing'])} missing; another checkpoint: {wrong['problems']}")
    # R7: questions 2, 3 and Merge
    s = {c: [60.0, 61.0, 62.0] for c in CELLS}
    plus = {c: [v + 2.5 for v in s[c]] for c in CELLS}
    r2 = q2(s, plus)
    r2b = q2(s, {**plus, "ben/S1S2": s["ben/S1S2"], "pastis/map": s["pastis/map"]})
    r2c = q2(s, {**s, "kurosiwo/map": [v - 2.5 for v in s["kurosiwo/map"]]})
    r3 = q3([65, 66, 67], [62, 63, 64])
    r3c = q3([65, 66, 67], [63.1, 64.1, 65.1])
    mg = merge_read({c: 60.0 for c in CELLS}, {c: 57.0 for c in CELLS})
    mgc = merge_read({c: 60.0 for c in CELLS}, {**{c: 57.0 for c in CELLS}, "ben/S2": 56.99})
    check("R7 questions 2, 3 and Merge", r2["verdict"] == "better starting point" and r3["helps"]
          and mg["verdict"] == "a competitive baseline",
          f"q2 +2.5 everywhere (margin {r2['cells']['ben/S2']['margin']:.2f}): {r2['verdict']}; q3 +3.0 (margin "
          f"{r3['margin']:.2f}): helps; Merge at exactly 95%: {mg['verdict']}")
    check("R7 controls", r2b["verdict"] == "level" and r2b["n_tasks_above"] == 2 and r2c["verdict"] ==
          "a loss, reported" and not r3c["helps"] and mgc["verdict"] == "fails: goes no further",
          f"q2 with BEN's S1+S2 and PASTIS-7 level: {r2b['n_tasks_above']} tasks above, {r2b['verdict']}; q2 with "
          f"KuroSiwo -2.5: {r2c['verdict']}; q3 at +1.9: {r3c['verdict']}; Merge 0.01 under 95% on BEN S2: "
          f"{mgc['verdict']}")
    # R8, R9: c12 and c14 end to end on stand-in records (copies of real ones under a fake run's checkpoint-2222)
    ok8, d8, ok9, d9 = _end_to_end(tmp, ben)
    check("R8 c12 end to end", ok8, d8)
    check("R9 c14 end to end", ok9, d9)
    n_fail = sum(1 for _, ok in res if not ok)
    print(f"\n{len(res)} checks: {len(res) - n_fail} pass, {n_fail} fail ({time.time() - t0:.0f} s)")
    return 1 if n_fail else 0


OLD_MAPS = {"pastis": "/data/enric/reports/a2_seg/step70e/gen/p7j196_s42_20261128_141935/full_k8/score.json",
            "cloudsen12": "/data/enric/reports/a2_seg/step70j3/gen/c12j196_s42_20261128_230103/full_k8/score.json",
            "kurosiwo": "/data/enric/reports/a2_seg/umt/g2/gen/ksg2_s42_20261129_122655/full_k8/score.json"}


def _standin(src: Path, dst: Path, run: str, ck: str, kind: str) -> None:
    """A copy of a real record that names `run/ck` (the end-to-end check's stand-ins)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(src.read_text())
    fake = f"/standin/runs/{run}/{ck}"
    if kind == "map":
        d["source"]["checkpoint"] = fake
    elif kind == "z8":
        d["checkpoint"] = fake
    elif kind == "forgetting":
        d["checkpoint"], d["vocab"] = fake, 85_680
    else:
        d["checkpoint"] = fake
    dst.write_text(json.dumps(d))


def _end_to_end(tmp: Path, ben: dict) -> tuple:
    root = tmp / "e2e"
    bars = dict(ben)
    for t, f in OLD_MAPS.items():
        v = 100.0 * json.loads(Path(f).read_text())["result"]["mIoU"]
        bars[f"{t}/map"] = bar_row([v - 0.5, v, v + 0.5], RECORDED_SD[f"{t}/map"])
    (root).mkdir(parents=True, exist_ok=True)
    (root / "bars.json").write_text(json.dumps({"rows": bars, "pending": []}))
    s42 = BEN_VAL / "t1bs_s42_20261205_1312" / "checkpoint-3756" / "val"
    arms = {}
    for arm, run in (("M1", "standin_m1"), ("M0", "standin_m0")):
        a = {"run": run}
        if arm == "M1":
            for row in ROWS["ben"]:
                _standin(s42 / f"{row}.json", root / arm / "ben" / "val" / f"{row}.json", run, FINAL, "ben")
            a["ben"] = str(root / arm / "ben")
            for t, f in OLD_MAPS.items():
                _standin(Path(f), root / arm / t / "score.json", run, FINAL, "map")
                _standin(Path(f).parent.parent / "z8_bf16.json", root / arm / t / "z8_bf16.json", run, FINAL, "z8")
                a[t] = {"score": str(root / arm / t / "score.json"), "z8": str(root / arm / t / "z8_bf16.json")}
        fd = root / arm / "forgetting"
        _standin(N6_FORGET / "forgetting.json", fd / "forgetting.json", run, FINAL, "forgetting")
        if not (fd / "tokens_ce.npz").exists():
            (fd / "tokens_ce.npz").symlink_to(N6_FORGET / "tokens_ce.npz")
        md = root / arm / "margins"
        md.mkdir(parents=True, exist_ok=True)
        m = json.loads(N6_MARGINS.read_text())
        m["checkpoint"] = FINAL
        (md / "margins.json").write_text(json.dumps(m))
        _standin(N6_MARGINS.parent / "run.json", md / "run.json", run, FINAL, "run")
        a.update(forgetting=str(fd), margins=str(md / "margins.json"))
        arms[arm] = a
    spec = root / "c12_spec.json"
    spec.write_text(json.dumps({"bars": str(root / "bars.json"), "arms": arms}))
    out = root / "out"
    rc = cmd_c12(spec, out)
    r = json.loads((out / "c12.json").read_text()) if rc == 0 else {}
    want = {c: (r["arms"]["M1"]["cells"][c]["value"] >= bars[c]["bar"]) for c in CELLS} if r else {}
    ok8 = (rc == 0 and r["forgetting"]["passed"] and r["forgetting"]["groups"]["all"]["diff"] == 0.0
           and r["time"]["M1"]["passed"] and r["outcome"]["cell_at_parity"] == want)
    bad = dict(arms, M1=dict(arms["M1"], ben=str(s42.parent)))           # the M1 BEN record at S's checkpoint-3756
    spec_c = root / "c12_spec_ctl.json"
    spec_c.write_text(json.dumps({"bars": str(root / "bars.json"), "arms": bad}))
    try:
        cmd_c12(spec_c, root / "out_ctl")
        refused = ""
    except ValueError as e:
        refused = str(e)[:120]
    d8 = (f"stand-ins for M1 and M0 (real records renamed to checkpoint-2222): exit {rc}, outcome "
          f"{r.get('outcome', {}).get('outcome')}, forgetting M1 - M0 {r['forgetting']['groups']['all']['diff'] if r else None}, "
          f"time {r['time']['M1']['verdicts'] if r else None} verdicts; control, M1's BEN record at checkpoint-3756: "
          f"refused {bool(refused)} ({refused!r})")
    ok8 = ok8 and bool(refused)
    recs = {"ben": [{"path": str(BEN_VAL / run / "checkpoint-3756"), "run": run, "checkpoint": "checkpoint-3756"}
                    for run in ben["ben/S2"]["runs"]]}
    for t, f in OLD_MAPS.items():
        run, ck = _tail(json.loads(Path(f).read_text())["source"]["checkpoint"])
        recs[t] = [{"path": f, "run": run, "checkpoint": ck, "z8": str(Path(f).parent.parent / "z8_bf16.json")}] * 3
    ks = recs["kurosiwo"]
    spec14 = root / "c14_spec.json"
    spec14.write_text(json.dumps({"bars": str(root / "bars.json"), "m1l": recs,
                                  "label_curve": {"M1-K": {"0.01": ks, "0.10": ks, "1.00": ks},
                                                  "M0": {"0.01": ks, "0.10": ks, "1.00": ks}},
                                  "merge": {t: v[0] for t, v in recs.items()}}))
    rc = cmd_c14(spec14, out)
    r = json.loads((out / "c14.json").read_text()) if rc == 0 else {}
    ok9 = (rc == 0 and r["question_3"]["diff"] == 0.0 and not r["question_3"]["helps"]
           and abs(r["question_2"]["cells"]["ben/S2"]["diff"]) < 1e-9 and r["question_2"]["verdict"] == "level")
    spec14c = root / "c14_spec_ctl.json"
    spec14c.write_text(json.dumps({"bars": str(root / "bars.json"),
                                   "m1l": dict(recs, ben=[dict(x, checkpoint=FINAL) for x in recs["ben"]])}))
    try:
        cmd_c14(spec14c, root / "out_ctl")
        refused = ""
    except ValueError as e:
        refused = str(e)[:120]
    d9 = (f"S's own BEN records as M1+L and the old base's maps thrice: exit {rc}, q2 BEN S2 diff "
          f"{r['question_2']['cells']['ben/S2']['diff'] if r else None:.2e}, q2 {r.get('question_2', {}).get('verdict')}, "
          f"q3 diff {r.get('question_3', {}).get('diff')}, merge {r.get('merge', {}).get('verdict')}; control, a "
          f"record naming another checkpoint: refused {bool(refused)} ({refused!r})")
    return ok8, d8, ok9 and bool(refused), d9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bars")
    b.add_argument("--out", type=Path, default=OUT)
    for n in ("c12", "c14"):
        p = sub.add_parser(n)
        p.add_argument("spec", type=Path)
        p.add_argument("--out", type=Path, default=OUT)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "bars":
        return cmd_bars(a.out)
    if a.cmd == "c12":
        return cmd_c12(a.spec, a.out)
    if a.cmd == "c14":
        return cmd_c14(a.spec, a.out)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
