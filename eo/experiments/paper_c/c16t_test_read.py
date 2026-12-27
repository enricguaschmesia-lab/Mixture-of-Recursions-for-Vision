#!/usr/bin/env python
"""Paper C Thread 1, C16.2T: E-half's test read against M1' and S (`a2seg` env, CPU). The rule is the C16 plan's
"C16.2T: E-half's test read" (written 27 Dec 2026, 00:34-00:35, before any E-half test decode or number); the plan is the
authority, and this is its summary.

    python eo/experiments/paper_c/c16t_test_read.py check [--out DIR]
    python eo/experiments/paper_c/c16t_test_read.py read  [--out DIR]
    python eo/experiments/paper_c/c16t_test_read.py micro [--out DIR]     after C1.5's micro read exists; opens no label

THE RULE (summarised):
  models   E-half seeds 42-44, each at its final save (the one C16.2 read on val), against C1.5's S and M1' (seeds 42-46,
           read on 14 Dec, values from C1.5's read.json by its SHA-256).
  cells    BEN S2, BEN S1+S2, PASTIS-7, CloudSen12, KuroSiwo, each measured as C1.5's read: the maps' headline (PASTIS-7 the
           stack, CloudSen12 and KuroSiwo K = 40, frequency-corrected at C1.5's refit alpha, fixed, no refit: E-half was not
           in that fit); BEN K = 64 at view 0, on the marginal > 0.5, in macro F1 (C1.5's) and in micro F1 (c15_test_read_
           micro's), both computed and stored for E-half. Which BEN average leads follows Enric's answer to worklog §4
           item 118. S's and M1''s micro come from C1.5's micro read (read_micro.json); until it exists BEN compares in
           macro only, and `micro` later compares from the stored per-model values without opening a label.
  compare  with the seeds as units and Welch's 95% interval (Student's t at Welch's degrees of freedom), C16.2's way:
           1. E-half - M1' (3 against 5), 2. E-half - S (3 against 5), in C16.2's words: "differs (higher | lower)" if the
           interval excludes 0; "at parity" if it includes 0 and its lower end is above -1 point; otherwise "no difference
           found, up to X lower", X its lower end. 3. The cost of sharing, only where M1' - S (5 against 5) is resolved,
           in the plan's fixed sentences; where E-half - M1' is higher, what is left follows E-half - S's own verdict
           (left, not resolved, or E-half above S); points only, no share. 4. The caveat and the sentence on chance, once
           per read (CAVEAT, CHANCE below). The same 1-3 on the mean over C16.T's four tasks (BEN S2, PASTIS-7,
           CloudSen12, KuroSiwo; the maps' headline), once per BEN average, defined as C16.T's M1' - S (-0.82): each
           task's seeds a group weighted 1/4, Welch-Satterthwaite over the groups (terramind_four.over_tasks).
  beside   each E-half model's value; each row's mean, SD and C1.5's bootstrap interval on the mean (1,000 resamples, seed
           0, the models resampled together: T1's mean_of, c15_test_read's ben_row); the plain vote (alpha 0) and K = 8
           plain; the no-overlap subsets (C1.5's file, by SHA-256), each with the same comparisons; C16.2's val difference
           beside the test K = 8 plain difference on the maps. Deciding nothing.
  No place on, or distance to, GEO-Bench-2's leaderboard on BEN is written (item 118 is open). Read once.

VALIDITY, before any test label is opened (the read refuses otherwise): every E-half count passes C1.5's rules (validity
4, split test, the TITAN V, c15_votes.py by its SHA-256, tied to its decode by SHA-256, from the checkpoint the kit's job
script names) and its key's kit record is valid; every E-half BEN decode is the kit's K = 64 decode at view 0, fp32, test
role, prompts only, its npz by SHA-256; the alpha file, the subsets file and C1.5's read.json by their SHA-256.

check (opens test labels only for C1.5's models, whose test numbers were read on 14 Dec; nothing of E-half is read):
  E1  E-half's path (model_values) reproduces C1.5's stored values for M1' seed 42 on every cell and measure from M1''s
      counts and decodes, within 1e-9; control: labels one sample off move a value by more than 1 point;
  E2  C1.5's stored values for all of S and M1' (50 models, every measure, all and no-overlap) recomputed from their
      counts and decodes through the same path and the same bootstraps, within 1e-9 (the read takes them from read.json);
  E3  Welch: against scipy's Welch t-test (its t and degrees of freedom) on planted numbers, and C16.2's five stored rows
      (its welch and verdicts) reproduced from their stored seed values; control: the pooled-variance t differs;
  E4  BEN's micro and macro against torchmetrics on val (c15_test_read_micro's M1, its functions); controls as there;
  E5  every sentence on planted numbers: each branch of items 1-3, the worst case for E-half among them, each no stronger
      than its reading (a cost not resolved says nothing of what is left; a resolved cost with E-half not told apart says
      "not resolved"; what is left follows E-half - S's own verdict); control: a sentence function that skips the
      resolution test is caught;
  E6  the validity rules: a real count and BEN decode of M1' seed 43 accepted under its own checkpoint and refused under
      E-half's; the kit's model lines are C16.2's three saves with their SHA-256; the input files by their SHA-256;
  E7  the four-task mean equals C16.T's over_tasks (terramind_four.py) on planted numbers, and gives M1' - S = -0.82 on
      C1.5's stored values with C16.T's interval; control: the two sides swapped flip the sign.
  E8  the read's comparisons and text end to end on stored M1' values standing in for E-half, without and with a micro
      read: the caveat, the sentence on chance and the four-task mean are written, no share is; BEN's leading average,
      planted micro, macro and open: the headline section and its heading follow it; GO_read's "BEN_LEADS:" line parsed,
      and refused when missing, repeated or another word; micro refused without C1.5's micro read.
read refuses unless check.json passes for this very script, unless GO_read names this script's SHA-256 and holds one line
"BEN_LEADS: micro | macro | open" (the headline section is written in that average; macro while open; micro needs C1.5's
micro read), and if read.json exists. It writes c16t/read/read.{json,md}.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import c15_test_read as R                     # noqa: E402  (its own sys.path set-up imports t1_test_read)
import c15_test_read_micro as MI              # noqa: E402

T1 = R.T1
KIT = Path("/data/enric/rcp_n6/c16t")
EJOB = KIT / "jobs/t1e_dec.sh"
C16T = R.T / "c16t"
EVOTES, EDEC, EVALID = C16T / "votes", C16T / "dec", C16T / "valid"
OUT = C16T / "read"
GO = C16T / "GO_read"
C15READ = R.OUT / "read.json"
C15READ_SHA = "603048f58f51a6b4d50a7ce924f685935e6fc2e905f70a5daefea1195412b6b2"
ALPHA_SHA = "275a612a7fb74fa7b5347841697d2ef05742bbd6ca2e6efec18ebc000b14b0d3"
SUBSETS = R.T / "c15/overlap/subsets.json"
SUBSETS_SHA = "5663223db98b14aa822ef02a415c1e6f3159acf709a6dc9b8dac26bb671a5dd6"
C162 = R.T / "c16/c162/result/20261224_075507/c162.json"
C162_SHA = "9c40cee289d09a88227cc7c08aa5b60b472a783e911ac144b13db8cb7ec465f2"
MICRO = MI.OUT / "read_micro.json"
ESEEDS = (42, 43, 44)
EHALF = {42: ("phase3/t1c16_ehalf_s42_20261220_1343", "checkpoint-6134",
              "fb0b3b5c58856dc11eeee6dd15057eb5cf1dc70489277a99f9d5a054dad88328"),
         43: ("phase3/t1c162_ehalf_s43_20261223_1043", "checkpoint-6136",
              "6fc710790bd0a342dab7c50a20de6b5bcb8350d5bbcd42ba9b30786575badb24"),
         44: ("phase3/t1c162_ehalf_s44_20261223_1257", "checkpoint-6135",
              "53278d93b7a3f8d2ef1fd6698a75b1d9f1b9c3f54321f7435d35eba8d1422c7a")}
CELLS = ("ben_S2", "ben_S1S2", "pastis", "cloudsen12", "kurosiwo")
NAME = {"ben_S2": "BEN S2", "ben_S1S2": "BEN S1+S2", "pastis": "PASTIS-7", "cloudsen12": "CloudSen12",
        "kurosiwo": "KuroSiwo", "four_macro": "the mean over the four tasks (BEN S2 in macro F1, PASTIS-7, CloudSen12, KuroSiwo)",
        "four_micro": "the mean over the four tasks (BEN S2 in micro F1, PASTIS-7, CloudSen12, KuroSiwo)"}
FOUR = ("ben_S2", "pastis", "cloudsen12", "kurosiwo")       # C16.T's four tasks; BEN S2 in each average, the maps' headline
C162_ROW = {"ben_S2": "ben/S2", "ben_S1S2": "ben/S1S2", "pastis": "pastis/map", "cloudsen12": "cloudsen12/map",
            "kurosiwo": "kurosiwo/map"}
MAP_MEASURES = ("headline", "plain", "k8_plain")          # the read's: the headline decides, the other two stand beside
SETS = ("all", "no_overlap")
CAVEAT = ("E-half was proposed after M1′'s test numbers were read, on validation and forgetting; the image reads came "
          "later. Its α was fitted on S and M1′ alone. It has three seeds against their five.")
CHANCE = ("Each cell and the four-task mean are tested on their own, without a correction for testing several, so a "
          "verdict whose interval only just misses 0 can be luck.")
RULE = ("docs/plans/paper_c_c16_scaling.md, C16.2T: E-half's test read (rule written 27 Dec 2026, 00:34-00:35, before any "
        "E-half test decode or number)")


def sha_file(p: Path) -> str:
    return R.sha_file(Path(p))


# ================================================================================================ Welch and the words
def t975(df: float) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


def welch(a: list, b: list) -> dict:
    """C16.2's Welch (c16/c162/c162_read.py: the same formula), mean(a) - mean(b), seeds as units."""
    ma, mb, va, vb = st.mean(a), st.mean(b), st.variance(a), st.variance(b)
    se2 = va / len(a) + vb / len(b)
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    q, d = t975(df), ma - mb
    h = q * math.sqrt(se2)
    return {"diff": d, "ci95": [d - h, d + h], "df": df, "t975": q, "n": [len(a), len(b)]}


def verdict(w: dict) -> str:
    """C16.2's words, with the direction the C16.2T rule adds to "differs"."""
    lo, hi = w["ci95"]
    if lo > 0:
        return "differs (higher)"
    if hi < 0:
        return "differs (lower)"
    return "at parity" if lo > -1 else f"no difference found, up to {-lo:.2f} lower"


def resolved(w: dict) -> bool:
    lo, hi = w["ci95"]
    return lo > 0 or hi < 0


def iv(w: dict) -> str:
    return f"[{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}]"


def sentence_vs(cell: str, who: str, w: dict) -> str:
    """Items 1 and 2."""
    how = ("Welch-Satterthwaite over the four tasks' seeds, as C16.T" if cell.startswith("four")
           else "Welch's 95% interval, three seeds against five")
    nm = NAME[cell][0].upper() + NAME[cell][1:]
    return f"{nm}: E-half − {who} {w['diff']:+.2f} points {iv(w)} ({how}): {verdict(w)}."


def sentence_cost(cell: str, w_ms: dict, w_em: dict, w_es: dict, _skip_resolution: bool = False) -> dict:
    """Item 3: the plan's five fixed sentences. w_ms: M1' - S (5 against 5); w_em: E-half - M1'; w_es: E-half - S.
    _skip_resolution is for check's control only: it drops the test that M1' - S is resolved."""
    t = NAME[cell]
    if not _skip_resolution and not resolved(w_ms):
        return {"branch": "cost not resolved",
                "text": (f"On {t}, the cost of sharing itself is not resolved on test (M1′ − S: {iv(w_ms)}), so nothing is "
                         f"said about how much of it E-half leaves.")}
    if w_ms["diff"] > 0 and (w_ms["ci95"][0] > 0 or _skip_resolution):
        return {"branch": "M1′ above S",
                "text": f"On {t}, M1′ reads above S on test, so sharing costs nothing here to remove."}
    C = -w_ms["diff"]
    if w_em["ci95"][0] > 0:
        A = w_em["diff"]
        head = f"Of the {C:.2f} points that sharing costs M1′ on {t}, E-half removes {A:.2f} {iv(w_em)}"
        if w_es["ci95"][1] < 0:                    # E-half - S resolved below 0: a cost is left
            L = -w_es["diff"]
            left = f"[{-w_es['ci95'][1]:+.2f}, {-w_es['ci95'][0]:+.2f}]"
            return {"branch": "E-half removes part, some left",
                    "text": f"{head} and leaves {L:.2f} {left} (S − E-half)."}
        if w_es["ci95"][0] > 0:                    # resolved above 0
            return {"branch": "E-half removes part, above S",
                    "text": f"{head}: E-half reads above S here (E-half − S: {w_es['diff']:+.2f} {iv(w_es)})."}
        return {"branch": "E-half removes part, left not resolved",
                "text": f"{head}; whether any of it is left is not resolved (E-half − S: {iv(w_es)})."}
    if w_em["ci95"][1] < 0:
        return {"branch": "E-half adds to the cost",
                "text": (f"On {t}, E-half reads below M1′ too ({w_em['diff']:+.2f} {iv(w_em)}), so it adds to the cost of "
                         f"sharing rather than removing it.")}
    return {"branch": "E-half not told apart",
            "text": (f"On {t}, E-half and M1′ are not told apart on test (E-half − M1′: {iv(w_em)}), so how much of the "
                     f"{C:.2f}-point cost of sharing E-half removes is not resolved.")}


def over_tasks(a_by_task: list, b_by_task: list) -> dict:
    """The four-task mean of mean(a) - mean(b), C16.T's way (terramind_four.over_tasks): each task's seeds are a group
    weighted 1/k, the interval Welch-Satterthwaite over all the groups. Checked against C16.T's function in check."""
    k = len(a_by_task)
    groups = [(1 / k, a) for a in a_by_task] + [(-1 / k, b) for b in b_by_task]
    d = sum(g * st.mean(v) for g, v in groups)
    q = [(g * g * st.variance(v) / len(v), len(v) - 1) for g, v in groups]
    var = sum(x for x, _ in q)
    df = var ** 2 / sum(x * x / n for x, n in q)
    t = t975(df)
    h = t * math.sqrt(var)
    return {"diff": d, "ci95": [d - h, d + h], "df": df, "t975": t, "n": [len(a_by_task[0]), len(b_by_task[0])], "tasks": k}


def compare(cell: str, e, m, s, grouped: bool = False) -> dict:
    """Items 1-3 on one cell and one measure: e, m, s are the per-seed values (E-half 42-44, M1' and S 42-46); grouped:
    each is a list of the four tasks' per-seed values, and the comparison is over_tasks's."""
    W = over_tasks if grouped else welch
    w_em, w_es, w_ms = W(e, m), W(e, s), W(m, s)
    return {"e_minus_m": dict(w_em, verdict=verdict(w_em), text=sentence_vs(cell, "M1′", w_em)),
            "e_minus_s": dict(w_es, verdict=verdict(w_es), text=sentence_vs(cell, "S", w_es)),
            "m_minus_s": dict(w_ms, verdict=verdict(w_ms), resolved=resolved(w_ms)),
            "cost": sentence_cost(cell, w_ms, w_em, w_es)}


# ================================================================================================ E-half's units
def e_models(job_script: Path = EJOB) -> dict:
    out = {}
    for m in re.finditer(r'^M\[e(4[2-4])\]="(\S+) (\S+) ([0-9a-f]{64})"$', job_script.read_text(), re.M):
        out[int(m.group(1))] = (m.group(2), m.group(3), m.group(4))
    if out != EHALF:
        raise SystemExit(f"{job_script}: its model lines {out} are not E-half's three saves {EHALF}")
    return out


def e_ck(seed: int) -> str:
    d, ck, _ = EHALF[seed]
    return f"{R.PL}/{d}/{ck}"


def kit_valid(seed: int) -> list:
    p = EVALID / f"e{seed}.json"
    if not p.exists() or json.loads(p.read_text()).get("valid") is not True:
        return [f"{p.name}: the kit's validity record is missing or not valid"]
    return []


def e_map_unit(seed: int, task: str, hash_decode: bool = True) -> dict:
    d = EVOTES / f"e{seed}" / task
    if not (d / "counts.json").exists():
        return {"dir": str(d), "faults": [f"no {d}/counts.json"]}
    meta = json.loads((d / "counts.json").read_text())
    dec = Path(meta["dec"])
    faults = []
    if not str(dec).startswith(str(EDEC / f"e{seed}") + "/"):
        faults.append(f"the count's decode {dec} is not under {EDEC / f'e{seed}'}")
    sh = {"codes": sha_file(dec / "codes.npy"), "record": sha_file(dec / "record.json")} if hash_decode else None
    rec = json.loads((dec / "record.json").read_text())
    faults += R.map_faults(meta, task, e_ck(seed), sh, rec)
    for src in {R.HEAD_SRC[task], "k8"}:
        if not (d / f"counts_{src}.npy").exists():
            faults.append(f"counts_{src}.npy missing")
    if len(meta.get("samples", [])) != R.N_TEST[task]:
        faults.append(f"{len(meta.get('samples', []))} samples, not {R.N_TEST[task]}")
    return {"dir": str(d), "meta": meta, "dec_record": rec, "faults": faults + kit_valid(seed)}


def e_ben_unit(seed: int, cond: str) -> dict:
    ck = EHALF[seed][1]
    npz = EDEC / f"e{seed}" / "ben" / f"t1e_s{seed}" / ck / "test_k64" / f"{cond}.npz"
    if not npz.exists():
        return {"npz": None, "faults": [f"no {npz}"]}
    js = json.loads(npz.with_suffix(".json").read_text())
    return {"npz": str(npz), "json": js, "faults": R.ben_faults(js, cond, e_ck(seed), sha_file(npz)) + kit_valid(seed)}


def e_units(hash_decode: bool = True) -> dict:
    return {"maps": {f"{t}/e{s}": e_map_unit(s, t, hash_decode) for t in R.MAPS for s in ESEEDS},
            "ben": {f"{c}/e{s}": e_ben_unit(s, c) for c in R.BEN_CONDS for s in ESEEDS}}


# ================================================================================================ the values (one path)
def model_cms(task: str, unit_dir: Path, lab: np.ndarray, alpha: float) -> dict:
    """One model's per-sample confusions for the read's map measures (c15_test_read's model_cms, its measures)."""
    meas = {k: v for k, v in R.map_measures(task, alpha).items() if k in MAP_MEASURES}
    return R.model_cms(task, Path(unit_dir), lab, meas)


def map_value(task: str, cm: np.ndarray) -> float:
    return float(T1.miou(cm.sum(0), T1.IGN[task])) * 100


def map_rows(task: str, cms: list, keep: np.ndarray) -> dict:
    """Every measure's row on all samples and the no-overlap ones: c15_test_read's map_row (T1's mean_of)."""
    return {name: {"all": R.map_row(task, [c[name] for c in cms]),
                   "no_overlap": R.map_row(task, [c[name] for c in cms], keep)} for name in MAP_MEASURES}


def ben_rows(ys_ms: list, keep: np.ndarray) -> dict:
    """macro: c15_test_read's ben_row; micro: c15_test_read_micro's row_stats with its micro_f1."""
    return {"macro": {"all": R.ben_row(ys_ms), "no_overlap": R.ben_row(ys_ms, keep)},
            "micro": {"all": MI.row_stats(ys_ms, MI.micro_f1), "no_overlap": MI.row_stats(ys_ms, MI.micro_f1, keep)}}


def test_rows_ben() -> np.ndarray:
    import pandas as pd
    ix = pd.read_parquet(R.BEN_INDEX)
    rows = ix[ix.split == "test"].row.to_numpy()
    if not np.array_equal(rows, np.arange(*R.BEN_ROWS)):
        raise SystemExit("BEN's test rows are not 24000-27999")
    return rows


def marginal_of(npz: str, rows: np.ndarray) -> np.ndarray:
    z = np.load(npz)
    if not np.array_equal(z["rows"], rows):
        raise SystemExit(f"{npz}: its rows are not the test rows in order")
    return z["marginal"].astype(np.float64)


def inputs_faults() -> list:
    f = []
    for p, want in ((C15READ, C15READ_SHA), (R.ALPHA_JSON, ALPHA_SHA), (SUBSETS, SUBSETS_SHA), (C162, C162_SHA)):
        if sha_file(p) != want:
            f.append(f"{p}: SHA-256 is not {want[:12]}")
    f += [f"alpha: {x}" for x in R.alpha_faults(json.loads(R.ALPHA_JSON.read_text()))]
    return f


# ================================================================================================ check
def planted_sentences(sc=sentence_cost) -> list:
    """E5's cases: (name, e, m, s, what must hold). The values are seed lists; none is a real number."""
    m0 = [50.0, 50.4, 49.6, 50.2, 49.8]                  # SD 0.32
    sbig = [x + 3 for x in m0]                            # M1' - S resolved below 0 (about -3)
    ssame = [x + 0.1 for x in [49.0, 51.2, 50.6, 48.9, 50.3]]   # M1' - S not resolved
    slow = [x - 3 for x in m0]                            # M1' - S resolved above 0
    return [
        ("cost resolved, E-half removes part, E-half - S below 0: a cost is left", [51.6, 52.0, 51.8], m0, sbig,
         lambda r: r["cost"]["branch"] == "E-half removes part, some left" and " and leaves " in r["cost"]["text"]
         and r["e_minus_m"]["verdict"] == "differs (higher)" and r["e_minus_s"]["verdict"] == "differs (lower)"),
        ("cost resolved, E-half removes part, E-half - S not resolved: 'whether any is left is not resolved'",
         [52.6, 53.4, 53.0], m0, sbig,
         lambda r: r["cost"]["branch"] == "E-half removes part, left not resolved" and "leaves" not in r["cost"]["text"]
         and "whether any of it is left is not resolved" in r["cost"]["text"]),
        ("cost resolved, E-half removes part, E-half - S above 0: 'E-half reads above S here'", [53.6, 54.0, 53.8], m0, sbig,
         lambda r: r["cost"]["branch"] == "E-half removes part, above S" and "reads above S here" in r["cost"]["text"]
         and "leaves" not in r["cost"]["text"] and r["e_minus_s"]["verdict"] == "differs (higher)"),
        ("cost resolved, E-half not told apart: says not resolved", [49.0, 51.5, 50.6], m0, sbig,
         lambda r: r["cost"]["branch"] == "E-half not told apart" and "not resolved" in r["cost"]["text"]
         and "removes 0" not in r["cost"]["text"] and not r["e_minus_m"]["verdict"].startswith("differs")),
        ("cost resolved, E-half lower (the worst for E-half)", [46.0, 46.3, 45.9], m0, sbig,
         lambda r: r["cost"]["branch"] == "E-half adds to the cost" and r["e_minus_m"]["verdict"] == "differs (lower)"
         and r["e_minus_s"]["verdict"] == "differs (lower)"),
        ("M1' above S: costs nothing", [50.0, 50.2, 49.9], m0, slow,
         lambda r: r["cost"]["branch"] == "M1′ above S"),
        ("cost not resolved, E-half far above: nothing said", [55.0, 55.2, 54.9], m0, ssame,
         lambda r: r["cost"]["branch"] == "cost not resolved"
         and "nothing is said" in r["cost"]["text"] and "removes" not in r["cost"]["text"]),
        ("verdict words: at parity", [49.9, 50.3, 50.0], m0, m0,
         lambda r: r["e_minus_m"]["verdict"] == "at parity"),
        ("verdict words: no difference found, up to X lower", [47.0, 52.5, 50.1], m0, m0,
         lambda r: r["e_minus_m"]["verdict"].startswith("no difference found, up to ")
         and r["e_minus_m"]["verdict"].endswith(" lower") and float(r["e_minus_m"]["verdict"].split()[5]) > 1),
    ]


def cmd_check(a) -> int:
    out = Path(a.out)
    cases, ok = [], True

    def case(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        cases.append({"case": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'} {name}: {detail}", flush=True)

    # E6 first: the inputs and the validity rules (no label opened)
    fi = inputs_faults()
    case("E6 the input files by their SHA-256 (C1.5's read, alpha, subsets, C16.2's result)", not fi, "; ".join(fi) or "all equal")
    try:
        e_models()
        em_ok, em_d = True, "jobs/t1e_dec.sh names E-half's three saves with their SHA-256"
    except SystemExit as e:
        em_ok, em_d = False, str(e)
    c162 = json.loads(C162.read_text())
    seeds_ok = all(c162["seeds"][str(s)]["run"] == EHALF[s][0].split("/")[1] and c162["seeds"][str(s)]["checkpoint"] == EHALF[s][1]
                   for s in ESEEDS)
    case("E6 the kit's models are C16.2's three saves", em_ok and seeds_ok, em_d)
    M = R.kit_models()
    u = R.map_unit("m", 43, "cloudsen12", M, hash_decode=False)
    good = R.map_faults(u["meta"], "cloudsen12", R.checkpoint_of(M, "m", 43, "cloudsen12"), None, u["dec_record"])
    bad = R.map_faults(u["meta"], "cloudsen12", e_ck(43), None, u["dec_record"])
    case("E6 a real count is accepted under its checkpoint", not good, str(good))
    case("E6 control: the same count is refused as E-half's", bool(bad), str(bad[:1]))
    b = R.ben_unit("m", 43, "S2", M)
    gb = R.ben_faults(b["json"], "S2", R.checkpoint_of(M, "m", 43, "benS2"))
    bb = R.ben_faults(b["json"], "S2", e_ck(43))
    case("E6 a real BEN decode is accepted under its checkpoint", not gb, str(gb))
    case("E6 control: the same BEN decode is refused as E-half's", bool(bb), str(bb[:1]))
    ghost = e_map_unit(42, "pastis")
    case("E6 control: a missing E-half count is a fault", bool(ghost["faults"]) if not (EVOTES / "e42/pastis/counts.json").exists()
         else True, str(ghost["faults"][:1]))

    # E3: Welch
    from scipy import stats
    worst = 0.0
    for a_, b_ in (([1.0, 2.0, 2.5], [0.1, 0.7, 0.3, 0.9, 1.4]), ([30.1, 30.6, 30.4], [31.5, 30.9, 31.2, 32.3, 30.6]),
                   ([60.0, 59.1, 61.3], [59.4, 61.0, 61.4, 58.7, 61.7])):
        w = welch(a_, b_)
        sp = stats.ttest_ind(a_, b_, equal_var=False)
        t_mine = w["diff"] / ((w["ci95"][1] - w["diff"]) / w["t975"])
        worst = max(worst, abs(t_mine - float(sp.statistic)), abs(w["df"] - float(sp.df)))
    case("E3 Welch = scipy's Welch t-test (t and df)", worst < 1e-9, f"largest difference {worst:.1e}")
    pooled = stats.ttest_ind([1.0, 2.0, 2.5], [0.1, 0.7, 0.3, 0.9, 1.4], equal_var=True)
    wp = welch([1.0, 2.0, 2.5], [0.1, 0.7, 0.3, 0.9, 1.4])
    case("E3 control: the pooled-variance t differs", abs(float(pooled.df) - wp["df"]) > 0.5 or
         abs(float(pooled.statistic) - wp["diff"] / ((wp["ci95"][1] - wp["diff"]) / wp["t975"])) > 1e-3,
         f"pooled df {float(pooled.df):.2f}, Welch's {wp['df']:.2f}")
    worst, words = 0.0, True
    for c in CELLS:
        r = c162["rows"][C162_ROW[c]]
        w = welch(list(r["seeds"].values()), list(r["m1_seeds"].values()))
        worst = max(worst, abs(w["diff"] - r["welch"]["diff"]), abs(w["df"] - r["welch"]["df"]),
                    *(abs(x - y) for x, y in zip(w["ci95"], r["welch"]["ci95"])))
        words &= verdict(w).split(" (")[0] == r["verdict"]
    case("E3 C16.2's five stored rows reproduced (welch, verdict words)", worst < 1e-4 and words,
         f"largest difference {worst:.1e} (C16.2's t quantile is numerical); words equal {words}")

    # E7: the four-task mean, C16.T's way. terramind_four guards open() against test files when imported, so its
    # over_tasks runs in a process of its own, on the numbers given as JSON.
    def c16t_over_tasks(groups: list) -> tuple:
        import subprocess
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import terramind_four as F; "
                "print(json.dumps(F.over_tasks(json.loads(sys.stdin.read()))))")
        r = subprocess.run([sys.executable, "-c", code, str(HERE.parent)], input=json.dumps(groups), capture_output=True,
                           text=True, check=True)
        return tuple(json.loads(r.stdout.strip().splitlines()[-1]))
    rng = np.random.default_rng(3)
    pa = [[float(x) for x in rng.normal(50, 1, 3)] for _ in FOUR]
    pb = [[float(x) for x in rng.normal(49, 2, 5)] for _ in FOUR]
    mine = over_tasks(pa, pb)
    theirs = c16t_over_tasks([[(1, a_), (-1, b_)] for a_, b_ in zip(pa, pb)])
    dif = max(abs(mine["diff"] - theirs[0]), abs(mine["ci95"][0] - theirs[1]), abs(mine["ci95"][1] - theirs[2]))
    case("E7 the four-task mean = C16.T's over_tasks (terramind_four.py) on planted numbers", dif < 1e-9, f"{dif:.1e}")
    c15s = json.loads(C15READ.read_text())
    m_g = [stored_values(c15s, c, "headline" if c in R.MAPS else None, "m", "all") for c in FOUR]
    s_g = [stored_values(c15s, c, "headline" if c in R.MAPS else None, "s", "all") for c in FOUR]
    w4 = over_tasks(m_g, s_g)
    t4 = c16t_over_tasks([[(1, a_), (-1, b_)] for a_, b_ in zip(m_g, s_g)])
    case("E7 M1′ − S over the four tasks from C1.5's read: −0.82, as C16.T, and C16.T's interval",
         round(w4["diff"], 2) == -0.82 and abs(w4["ci95"][0] - t4[1]) < 1e-9 and abs(w4["ci95"][1] - t4[2]) < 1e-9,
         f"{w4['diff']:+.4f} {iv(w4)}; C16.T's {t4[0]:+.4f} [{t4[1]:+.2f}, {t4[2]:+.2f}]")
    sw = over_tasks(pb, pa)
    case("E7 control: the order of the two sides flips the sign", abs(sw["diff"] + mine["diff"]) < 1e-12 and sw["diff"] != mine["diff"],
         f"{mine['diff']:+.3f} vs {sw['diff']:+.3f}")
    g = compare("four_macro", [[51.6, 52.0, 51.8]] * 4, [[50.0, 50.4, 49.6, 50.2, 49.8]] * 4, [[53, 53.4, 52.6, 53.2, 52.8]] * 4,
                grouped=True)
    case("E7 the four-task sentences (planted: a cost left)", g["cost"]["branch"] == "E-half removes part, some left"
         and "over the four tasks" in g["e_minus_m"]["text"] and "C16.T" in g["e_minus_m"]["text"], g["cost"]["text"][:140])

    # E8: the read's comparisons and text end to end, on stored M1' values standing in for E-half (no label opened)
    fake = {}
    for c in CELLS:
        if c in R.MAPS:
            fake[c] = {n: {st_: dict(c15s["cells"][c]["rows"][n]["m"][st_], values=c15s["cells"][c]["rows"][n]["m"][st_]["values"][:3])
                           for st_ in SETS} for n in MAP_MEASURES}
        else:
            r_ = {st_: dict(c15s["cells"][c]["rows"]["m"][st_], values=c15s["cells"][c]["rows"]["m"][st_]["values"][:3]) for st_ in SETS}
            fake[c] = {"macro": r_, "micro": r_}
    fmicro = {"cells": {c: {"micro": {"m": c15s["cells"][c]["rows"]["m"], "s": c15s["cells"][c]["rows"]["s"]}}
                        for c in ("ben_S2", "ben_S1S2")}}
    texts = {}
    for lead, mi in (("open", None), ("open", fmicro), ("macro", None), ("macro", fmicro), ("micro", fmicro)):
        cp = comparisons(fake, c15s, mi)
        rs = {"rule": RULE, "caveat": CAVEAT, "chance": CHANCE, "script_sha256": "0" * 64, "e_rows": fake, "comparisons": cp,
              "val_beside": val_beside(c162, cp), "written": "planted", "ben_leads": {"average": lead}}
        texts[(lead, mi is not None)] = render(rs, c15s, mi)
    t0, t1_ = texts[("open", False)], texts[("open", True)]

    def first_section(t):
        return t.split("## ")[1]
    hm, hM, hO = texts[("micro", True)], texts[("macro", True)], texts[("open", True)]
    case("E8 planted leads: micro heads the text in micro, macro in macro, open says open",
         "BEN in micro F1, the leading average" in hm and "BEN in micro F1" in first_section(hm).split("\n")[0]
         and "BEN S2 in micro F1" in first_section(hm) and "BEN S2 in macro F1" not in first_section(hm)
         and "BEN in macro F1, the leading average" in hM and "BEN S2 in macro F1" in first_section(hM)
         and "BEN S2 in micro F1" not in first_section(hM)
         and "which average leads is open" in hO and "Enric's answer" not in hO and "item 118" in first_section(hO).split("\n")[0]
         and "which average leads is open" not in hm + hM,
         "micro / macro / open headings as planted")
    case("E8 planted leads: the other average follows (micro read present), and macro alone without it",
         "## BEN in macro F1, the other average" in hm and "## BEN in micro F1, the other average" in hM
         and "the other average" not in texts[("macro", False)], "")
    parsed, refused = [], []
    for txt in ("go 1a2b\nBEN_LEADS: micro\n", "BEN_LEADS: macro", "x\nBEN_LEADS:\topen  \ny"):
        parsed.append(ben_leads_from_go(txt))
    for txt in ("go 1a2b, no line", "BEN_LEADS: maybe", "BEN_LEADS: micro\nBEN_LEADS: macro", "ben_leads: micro"):
        try:
            ben_leads_from_go(txt)
            refused.append(False)
        except SystemExit:
            refused.append(True)
    try:
        leads_check("micro", None)
        mref = False
    except SystemExit:
        mref = True
    leads_check("micro", fmicro); leads_check("open", None); leads_check("macro", None)
    case("E8 GO_read's line: micro, macro, open parsed; missing, another word, two lines, lower case refused; micro without the micro read refused",
         parsed == ["micro", "macro", "open"] and all(refused) and mref, f"parsed {parsed}, refused {refused}, micro alone {mref}")
    case("E8 the read's text end to end (stand-in values): caveat, chance, the four-task mean, no share",
         all(CAVEAT in t and CHANCE in t and "Of the mean" not in t and "share" not in t for t in texts.values())
         and t0.count("the mean over the four tasks") >= 1 and "pending C1.5's micro read" in t0
         and "## BEN in micro F1, the other average" in t1_ and "pending" not in t1_,
         f"{len(t0)} and {len(t1_)} characters")

    # E5: the sentences on planted numbers
    for name, e, m, s, must in planted_sentences():
        r = compare("pastis", e, m, s)
        case(f"E5 planted: {name}", must(r), r["cost"]["text"][:150] + " | " + r["e_minus_m"]["verdict"])
    caught = False
    for name, e, m, s, must in planted_sentences():
        if name.startswith("cost not resolved"):
            w_em, w_es, w_ms = welch(e, m), welch(e, s), welch(m, s)
            r = {"cost": sentence_cost("pastis", w_ms, w_em, w_es, _skip_resolution=True),
                 "e_minus_m": {"verdict": verdict(w_em)}, "e_minus_s": {"verdict": verdict(w_es)}}
            caught = not must(r)
    case("E5 control: a sentence function that skips the resolution test is caught", caught)
    cv = compare("pastis", [51.6, 52.0, 51.8], [50.0, 50.4, 49.6, 50.2, 49.8], [53, 53.4, 52.6, 53.2, 52.8])
    stronger = [k for k in ("e_minus_m", "e_minus_s") if "differs" in cv[k]["text"] and not resolved(cv[k])]
    case("E5 no sentence says 'differs' without a resolved interval", not stronger, str(stronger))

    # E4: BEN micro and macro on val, c15_test_read_micro's way
    worst_mi = worst_ma = 0.0
    gap, ctl = 1e9, 0.0
    for cond in R.BEN_CONDS:
        z = np.load(R.BEN_VAL_REF / f"{cond}.npz")
        y, mg = R.ben_labels(z["rows"], "val"), z["marginal"].astype(np.float64)
        mi, ma = MI.micro_f1(y, mg), R.ben_value(y, mg)
        worst_mi = max(worst_mi, abs(mi - MI.tm_f1(y, mg, "micro")))
        worst_ma = max(worst_ma, abs(ma - MI.tm_f1(y, mg, "macro")))
        gap, ctl = min(gap, abs(mi - ma)), max(ctl, abs(MI.micro_f1(np.roll(y, 1, axis=0), mg) - mi))
    case("E4 BEN micro and macro = torchmetrics on val", worst_mi < 1e-4 and worst_ma < 1e-4,
         f"micro {worst_mi:.1e}, macro {worst_ma:.1e}")
    case("E4 control: micro and macro differ; labels one row off move the micro", gap > 1.0 and ctl > 1.0,
         f"gap {gap:.2f}, moved {ctl:.2f}")

    # E1 and E2: C1.5's stored values through E-half's path (test labels of C1.5's models only)
    c15 = json.loads(C15READ.read_text())
    alpha = json.loads(R.ALPHA_JSON.read_text())["alpha"]
    sub = json.loads(SUBSETS.read_text())
    units = R.all_units(M, hash_decode=False)
    fl = R.unit_faults(units)
    case("E2 C1.5's 30 counts and 20 BEN decodes pass validity", not fl, "; ".join(fl[:3]) or "all valid")
    worst1, worst2, ctl1 = 0.0, 0.0, 0.0
    for task in R.MAPS:
        lab_all, ids_all = T1.test_labels(task)
        cms, samples0 = {}, None
        for row in R.ROWS:
            for seed in R.SEEDS:
                uu = units["maps"][f"{task}/{row}{seed}"]
                samples = uu["meta"]["samples"]
                samples0 = samples0 or samples
                if samples != samples0:
                    raise SystemExit(f"{uu['dir']}: its samples differ from the first model's")
                lab = T1.lookup(task, lab_all, ids_all, samples)
                cms[f"{row}{seed}"] = model_cms(task, uu["dir"], lab, alpha[task])
                if row == "m" and seed == 42:
                    for name in MAP_MEASURES:
                        stored = c15["cells"][task]["rows"][name]["m"]["all"]["values"][0]
                        worst1 = max(worst1, abs(map_value(task, cms["m42"][name]) - stored))
                    src, al = R.map_measures(task, alpha[task])["headline"]
                    bad_cm = T1.cms_of(task, np.load(Path(uu["dir"]) / f"counts_{src}.npy", mmap_mode="r"),
                                       np.roll(lab, 1, axis=0), al)
                    ctl1 = max(ctl1, abs(map_value(task, bad_cm) - c15["cells"][task]["rows"]["headline"]["m"]["all"]["values"][0]))
                print(f"E2 {task} {row}{seed}: counted", flush=True)
        keep = R.subset_index(samples0, sub[task]["no_overlap"])
        for row in R.ROWS:
            got = map_rows(task, [cms[f"{row}{s}"] for s in R.SEEDS], keep)
            for name in MAP_MEASURES:
                for setn in SETS:
                    want = c15["cells"][task]["rows"][name][row][setn]
                    g = got[name][setn]
                    worst2 = max(worst2, *(abs(x - y) for x, y in zip(g["values"], want["values"])),
                                 abs(g["mean"] - want["mean"]), abs(g["lo95"] - want["lo95"]), abs(g["hi95"] - want["hi95"]))
    trows = test_rows_ben()
    y = R.ben_labels(trows, "test")
    keepb = R.subset_index([str(r) for r in trows], [str(r) for r in sub["benv2"]["no_overlap"]])
    for cond in R.BEN_CONDS:
        for row in R.ROWS:
            ym = [(y, marginal_of(units["ben"][f"{cond}/{row}{s}"]["npz"], trows)) for s in R.SEEDS]
            got = ben_rows(ym, keepb)["macro"]
            for setn in SETS:
                want = c15["cells"][f"ben_{cond}"]["rows"][row][setn]
                g = got[setn]
                worst2 = max(worst2, *(abs(x - y_) for x, y_ in zip(g["values"], want["values"])),
                             abs(g["mean"] - want["mean"]), abs(g["lo95"] - want["lo95"]), abs(g["hi95"] - want["hi95"]))
            if row == "m":
                worst1 = max(worst1, abs(R.ben_value(*ym[0]) - c15["cells"][f"ben_{cond}"]["rows"]["m"]["all"]["values"][0]))
                ctl1 = max(ctl1, abs(R.ben_value(np.roll(y, 1, axis=0), ym[0][1]) - c15["cells"][f"ben_{cond}"]["rows"]["m"]["all"]["values"][0]))
    case("E1 E-half's path reproduces M1′ seed 42's stored values (every cell, every measure)", worst1 < 1e-9, f"{worst1:.1e}")
    case("E1 control: labels one sample off move a value by more than 1 point", ctl1 > 1.0, f"{ctl1:.2f} points")
    case("E2 C1.5's stored S and M1′ values recomputed (values, means, intervals; all and no-overlap)", worst2 < 1e-9, f"{worst2:.1e}")

    rec = {"pass": bool(ok), "cases": cases, "script_sha256": sha_file(HERE), "c15_read_sha256": sha_file(C15READ),
           "c15_test_read_sha256": sha_file(Path(R.__file__)), "c15_test_read_micro_sha256": sha_file(Path(MI.__file__)),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"check: {'PASS' if ok else 'FAIL'} ({sum(c['pass'] for c in cases)} of {len(cases)})", flush=True)
    return 0 if ok else 1


# ================================================================================================ the read
def stored_values(c15: dict, cell: str, measure: str, row: str, setn: str) -> list:
    r = c15["cells"][cell]["rows"]
    return (r[measure][row][setn] if cell in R.MAPS else r[row][setn])["values"]


def comparisons(e_rows: dict, c15: dict, micro: dict = None) -> dict:
    """Items 1-3 for every cell, measure and sample set, from per-seed values (E-half's from this read, S's and M1''s from
    C1.5's read, and in micro from C1.5's micro read when given)."""
    out = {}
    for cell in CELLS:
        out[cell] = {}
        if cell in R.MAPS:
            for name in MAP_MEASURES:
                for setn in SETS:
                    e = e_rows[cell][name][setn]["values"]
                    out[cell][f"{name}/{setn}"] = compare(cell, e, stored_values(c15, cell, name, "m", setn),
                                                          stored_values(c15, cell, name, "s", setn))
        else:
            for setn in SETS:
                e = e_rows[cell]["macro"][setn]["values"]
                out[cell][f"macro/{setn}"] = compare(cell, e, stored_values(c15, cell, None, "m", setn),
                                                     stored_values(c15, cell, None, "s", setn))
                if micro is not None:
                    mc = micro["cells"][cell]["micro"]
                    out[cell][f"micro/{setn}"] = compare(cell, e_rows[cell]["micro"][setn]["values"],
                                                         mc["m"][setn]["values"], mc["s"][setn]["values"])
    for avg in ("macro", "micro"):
        if avg == "micro" and micro is None:
            continue
        out[f"four_{avg}"] = four_task(e_rows, c15, micro, avg)
    return out


def four_task(e_rows: dict, c15: dict, micro: dict, avg: str) -> dict:
    """Items 1-3 on the mean over C16.T's four tasks, BEN S2 in the average given, the maps' headline."""
    res = {}
    for setn in SETS:
        g = {"e": [], "m": [], "s": []}
        for c in FOUR:
            n = "headline" if c in R.MAPS else avg
            g["e"].append(e_rows[c][n][setn]["values"])
            for row in ("m", "s"):
                g[row].append(row_values(c15, micro, c, n, row, setn))
        res[f"headline/{setn}"] = compare(f"four_{avg}", g["e"], g["m"], g["s"], grouped=True)
    return res


def val_beside(c162: dict, comps: dict) -> dict:
    """C16.2's val E-half - M1' beside the test K = 8 plain E-half - M1' on the maps (the same measure)."""
    out = {}
    for t in R.MAPS:
        v = c162["rows"][C162_ROW[t]]["welch"]
        tt = comps[t]["k8_plain/all"]["e_minus_m"]
        out[t] = {"val_e_minus_m": v["diff"], "val_ci95": v["ci95"], "test_k8_plain_e_minus_m": tt["diff"],
                  "test_ci95": tt["ci95"]}
    return out


def cmd_read(a) -> int:
    out = Path(a.out)
    me = sha_file(HERE)
    ck = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
    if ck.get("pass") is not True or ck.get("script_sha256") != me:
        raise SystemExit("check.json does not pass for this script: the read stays closed")
    if not GO.exists() or me not in GO.read_text():
        raise SystemExit(f"{GO} does not name this script's SHA-256: no go for E-half's test read")
    leads = ben_leads_from_go(GO.read_text())
    if (out / "read.json").exists():
        raise SystemExit(f"{out / 'read.json'} exists: the test is read once")
    fi = inputs_faults()
    e_models()
    units = e_units()
    faults = fi + [f"{k}: {'; '.join(u['faults'])}" for g in units.values() for k, u in g.items() if u["faults"]]
    if faults:
        raise SystemExit("validity: " + " | ".join(faults))
    micro = None
    if MICRO.exists():
        micro = json.loads(MICRO.read_text())
        if micro.get("stored_read_sha256") != C15READ_SHA:
            raise SystemExit(f"{MICRO} was not made from C1.5's read.json {C15READ_SHA[:12]}")
    leads_check(leads, micro)
    c15 = json.loads(C15READ.read_text())
    c162 = json.loads(C162.read_text())
    alpha = json.loads(R.ALPHA_JSON.read_text())["alpha"]
    sub = json.loads(SUBSETS.read_text())
    # ---- every check passed: test labels are opened from here on
    res = {"rule": RULE, "caveat": CAVEAT, "chance": CHANCE, "script_sha256": me, "c15_read": str(C15READ), "c15_read_sha256": C15READ_SHA,
           "alpha": alpha, "alpha_sha256": ALPHA_SHA, "subsets_sha256": SUBSETS_SHA, "c162_sha256": C162_SHA,
           "micro_read": str(MICRO) if micro else None, "micro_read_sha256": sha_file(MICRO) if micro else None,
           "models": {s: {"run": EHALF[s][0], "checkpoint": EHALF[s][1], "weights_sha256": EHALF[s][2]} for s in ESEEDS},
           "e_rows": {}, "e_values": {}}
    for task in R.MAPS:
        lab_all, ids_all = T1.test_labels(task)
        cms, samples0 = [], None
        for s in ESEEDS:
            u = units["maps"][f"{task}/e{s}"]
            samples = u["meta"]["samples"]
            samples0 = samples0 or samples
            if samples != samples0:
                raise SystemExit(f"{u['dir']}: its samples differ from the first model's")
            ref = c15["cells"][task]
            lab = T1.lookup(task, lab_all, ids_all, samples)
            cms.append(model_cms(task, u["dir"], lab, alpha[task]))
            print(f"{task} e{s}: counted", flush=True)
        if ref["n_all"] != len(samples0):
            raise SystemExit(f"{task}: {len(samples0)} samples, C1.5's read had {ref['n_all']}")
        keep = R.subset_index(samples0, sub[task]["no_overlap"])
        res["e_rows"][task] = map_rows(task, cms, keep)
        res["e_values"][task] = {n: res["e_rows"][task][n]["all"]["values"] for n in MAP_MEASURES}
    trows = test_rows_ben()
    y = R.ben_labels(trows, "test")
    keepb = R.subset_index([str(r) for r in trows], [str(r) for r in sub["benv2"]["no_overlap"]])
    for cond in R.BEN_CONDS:
        ym = [(y, marginal_of(units["ben"][f"{cond}/e{s}"]["npz"], trows)) for s in ESEEDS]
        res["e_rows"][f"ben_{cond}"] = ben_rows(ym, keepb)
        res["e_values"][f"ben_{cond}"] = {k: res["e_rows"][f"ben_{cond}"][k]["all"]["values"] for k in ("macro", "micro")}
    res["comparisons"] = comparisons(res["e_rows"], c15, micro)
    res["val_beside"] = val_beside(c162, res["comparisons"])
    res["ben_leads"] = {"average": leads, "from": str(GO), "go_sha256": sha_file(GO),
                        "note": "macro and micro both stored; the headline section is in the leading average (macro while open)"}
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read.md").write_text(render(res, c15, micro))
    print(render(res, c15, micro), flush=True)
    return 0


def cmd_micro(a) -> int:
    """BEN's micro comparisons from stored per-model values only (E-half's from read.json, S's and M1''s from C1.5's micro
    read): no label is opened. Once."""
    out = Path(a.out)
    rd = json.loads((out / "read.json").read_text())
    if rd.get("micro_read"):
        raise SystemExit("read.json already holds the micro comparisons")
    if (out / "micro.json").exists():
        raise SystemExit("micro.json exists: written once")
    micro = json.loads(MICRO.read_text())
    if micro.get("stored_read_sha256") != C15READ_SHA or sha_file(C15READ) != C15READ_SHA:
        raise SystemExit(f"{MICRO} was not made from C1.5's read.json, or that file changed")
    c15 = json.loads(C15READ.read_text())
    res = {"from": [str(out / "read.json"), str(MICRO)], "read_sha256": sha_file(out / "read.json"),
           "micro_read_sha256": sha_file(MICRO), "caveat": CAVEAT, "chance": CHANCE, "cells": {}}
    for cell in ("ben_S2", "ben_S1S2"):
        mc = micro["cells"][cell]["micro"]
        res["cells"][cell] = {f"micro/{s}": compare(cell, rd["e_rows"][cell]["micro"][s]["values"], mc["m"][s]["values"],
                                                     mc["s"][s]["values"]) for s in SETS}
    res["cells"]["four_micro"] = four_task(rd["e_rows"], c15, micro, "micro")
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "micro.json").write_text(json.dumps(res, indent=1) + "\n")
    print(CAVEAT, CHANCE)
    for cell, c in res["cells"].items():
        x = c.get("micro/all") or c["headline/all"]
        print(x["e_minus_m"]["text"], "|", x["e_minus_s"]["text"], "|", x["cost"]["text"])
    return 0


LEADS_RX = re.compile(r"^BEN_LEADS:[ \t]*(\S+)[ \t]*$", re.M)


def ben_leads_from_go(text: str) -> str:
    """BEN's leading average, from GO_read's one line "BEN_LEADS: micro | macro | open" (the orchestrator, 27 Dec: the text on
    BEN's average must be true on the day of the read). Refused if the line is missing, repeated or another word."""
    found = LEADS_RX.findall(text)
    if len(found) != 1 or found[0] not in ("micro", "macro", "open"):
        raise SystemExit(f"GO_read must hold exactly one line 'BEN_LEADS: micro', 'BEN_LEADS: macro' or 'BEN_LEADS: open'; it holds {found}")
    return found[0]


def leads_check(leads: str, micro) -> None:
    """A micro headline needs S's and M1''s micro F1 (C1.5's micro read)."""
    if leads == "micro" and micro is None:
        raise SystemExit(f"BEN_LEADS: micro, but {MICRO} does not exist: S's and M1''s micro F1 are needed for the headline")


def lead_heading(leads: str) -> tuple:
    """(the average the headline section uses, its heading)."""
    if leads == "micro":
        return "micro", "## On all test samples, the headline measure (BEN in micro F1, the leading average: Enric's answer to item 118)"
    if leads == "macro":
        return "macro", "## On all test samples, the headline measure (BEN in macro F1, the leading average: Enric's answer to item 118)"
    return "macro", "## On all test samples, the headline measure (BEN in macro F1 here; which average leads is open, item 118)"


def row_values(c15: dict, micro: dict, cell: str, n: str, row: str, setn: str) -> list:
    """S's or M1''s per-seed values of one cell, measure and set: C1.5's read, or its micro read for BEN in micro."""
    if n == "micro":
        return micro["cells"][cell]["micro"][row][setn]["values"]
    return stored_values(c15, cell, n if cell in R.MAPS else None, row, setn)


def render(res: dict, c15: dict, micro: dict = None) -> str:
    L = ["# C16.2T: E-half's test read", "", f"_{res['caveat']}_", "", f"_{res['chance']}_", "",
         f"Rule: {res['rule']}. Script {res['script_sha256'][:12]}, written {res.get('written', '')}.", ""]
    lead, head = lead_heading(res["ben_leads"]["average"])
    other = "macro" if lead == "micro" else "micro"

    def section(avg):
        out = []
        for cell in (f"four_{avg}",) + CELLS:
            k = "headline/all" if cell in R.MAPS or cell.startswith("four") else f"{avg}/all"
            c = res["comparisons"][cell][k]
            out += [f"- {c['e_minus_m']['text']}", f"- {c['e_minus_s']['text']}", f"- {c['cost']['text']}"]
        return out
    L += [head, ""] + section(lead)
    if other == "macro" or micro is not None:
        L += ["", f"## BEN in {other} F1, the other average (all test samples; the maps as above)", ""] + section(other)
    L += ["", "## Beside, deciding nothing", "",
          "| Cell | measure | set | E-half (values) | mean [bootstrap 95%] | M1′ mean | S mean | E-half − M1′ [Welch] | E-half − S [Welch] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        names = MAP_MEASURES if cell in R.MAPS else ("macro", "micro")
        for n in names:
            for s in SETS:
                r = res["e_rows"][cell][n][s]
                cp = res["comparisons"][cell].get(f"{n}/{s}")
                if cp is None:
                    mm = ss = "—"
                    em = es = "pending C1.5's micro read"
                else:
                    mm = f"{st.mean(row_values(c15, micro, cell, n, 'm', s)):.2f}"
                    ss = f"{st.mean(row_values(c15, micro, cell, n, 's', s)):.2f}"
                    em = f"{cp['e_minus_m']['diff']:+.2f} {iv(cp['e_minus_m'])}"
                    es = f"{cp['e_minus_s']['diff']:+.2f} {iv(cp['e_minus_s'])}"
                vals = ", ".join(f"{v:.2f}" for v in r["values"])
                L.append(f"| {NAME[cell]} | {n} | {s} | {vals} | {r['mean']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}] | {mm} | {ss} | {em} | {es} |")
    L += ["", "Val beside test on the maps (E-half − M1′; val from C16.2, test at K = 8 plain):", ""]
    for t, v in res["val_beside"].items():
        L.append(f"- {NAME[t]}: val {v['val_e_minus_m']:+.2f} [{v['val_ci95'][0]:+.2f}, {v['val_ci95'][1]:+.2f}]; "
                 f"test {v['test_k8_plain_e_minus_m']:+.2f} [{v['test_ci95'][0]:+.2f}, {v['test_ci95'][1]:+.2f}]")
    return "\n".join(L) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    for n in ("check", "read", "micro"):
        sp.add_parser(n).add_argument("--out", default=str(OUT))
    a = p.parse_args()
    return {"check": cmd_check, "read": cmd_read, "micro": cmd_micro}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
