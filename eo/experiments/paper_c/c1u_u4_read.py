#!/usr/bin/env python
"""Paper C Thread 1, C1.U's U4 read (docs/plans/paper_c_thread1.md, C1.U, "U4's read: the rule", written 14 Dec before
any U4 number). `.venv`, CPU. It trains, decodes and scores nothing: it reads the records U4's Kuma jobs wrote and the
workstation's CPU half (/data/enric/reports/paper_c/c1u/u4read/cpu_half.sh) derived from them, with thread1_read.py's
loaders and rules, imported and used unchanged.

thread1_read.py c12 reads M1 only at checkpoint-2222, and M1'-U ends at checkpoint-3067, so, as C1.3's read did for M1',
this calls c12's own functions (score, forgetting_read, time_read, outcome, cell_ces) with each arm's final checkpoint
named explicitly. Nothing here re-implements a loader or a check.

THE RULE (the plan's, copied)
  C1.2's verdict rule, on the U chain:
    M1 = M1'-U at checkpoint-3067, M0 = M0-U at checkpoint-2222, M1-K = M1'-U-K at checkpoint-3067 (descriptive).
    Bars: S-U's (u3/read/bars.json). Forgetting: on U's rows, paired per token, M1'-U against M0-U (C1.2's +0.02 and
    +0.05); beside, M0-U against U2 final across tables. Time: margins_nc against U's own extended base reading (U2's
    read), every verdict the reference's (U2 final's margins, U's chain; N6 final's names beside). The outcome (A)-(D).
  U over M1', all four must hold:
    1  parity on S-U's bars on 4/4 tasks and 5/5 rows;
    2  forgetting M1'-U - M0-U <= +0.0261 overall (point estimate, as forgetting_compare reads its margin), and
       <= +0.05 on every modality;
    3  head to head, M1'-U against M1' decoded on the same kind of card (L40S) by the same precision rule: on every row
       M1'-U - M1' >= -(the row's C1.2 margin, thread1/read/bars.json), and on at least one row > +margin. A map task whose
       Z8 picked another precision for the two models is not read here (it needs an fp32 decode of both first);
    4  time: every margins_nc verdict of M1'-U passes except the margins' own forgetting verdict (criterion 2 rules).
  All four: U4 passes; U goes on to U5 and is put to Enric as the candidate. Any fails: U is reported as an ablation,
  "LULC through the universal tokenizer"; U5-U6 do not run unless Enric says otherwise.
  LULC's CE is never compared across chains. Zero-shot reads and LULC generation are reported, never ruled.

A U4 RECORD COUNTS ONLY IF its run's train_done.json names its arm, config, the R overrides (the M1' arms) and 3,067 or
2,222 updates' checkpoint, its start (pretrain_init.json) is U's start by SHA-256, every logged loss, grad norm and eval
CE is finite, and every decode and reading names that run and checkpoint (thread1_read's checks). M1''s head-to-head
decodes must come from an L40S (units_done.json) at the same precision per task as M1'-U's.

Controls (`controls`), each must refuse or fail: a planted cell below its bar (1); forgetting at +0.0262 overall, and a
modality at +0.051 (2); M1' raised by 2 margins on one row, and no row above +margin (3); a non-forgetting margins
verdict set False (4); M1'-U's BEN record read as checkpoint-2222; M1''s A100 decode in place of its L40S one; a map
whose two Z8 precisions differ; M0-U's reading paired with U2 final without --across-tables; a start hash changed.

    python eo/experiments/paper_c/c1u_u4_read.py read [--out DIR]
    python eo/experiments/paper_c/c1u_u4_read.py controls
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thread1_read as T  # noqa: E402

KIT = Path("/data/enric/reports/paper_c/c1u/u4kit/runs/20261215_1247")
CPU = Path("/data/enric/reports/paper_c/c1u/u4read")
OUT = CPU / "verdict"
SU_BARS = Path("/data/enric/reports/paper_c/c1u/u3/read/bars.json")
C12_BARS = Path("/data/enric/reports/paper_c/thread1/read/bars.json")
U2_MARGINS = Path("/data/enric/reports/paper_c/c1u/u2read/job_5310611/nc/c1u_u2/checkpoint-23680/margins.json")
U2_FORGET = Path("/data/enric/reports/paper_c/c1u/u2read/job_5310611/forgetting/c1u_u2/checkpoint-23680")
C13_JSON = Path("/data/enric/reports/paper_c/thread1/c13/verdict/full/c13.json")
START_EXT = Path("/data/enric/runs/pretrain/paper_c_u/base/c1u_n6u_ext_map_cu_ckpt20720/extension.json")
R_OVR = ("thread1.task_slots=6 thread1.updates=3067 num_train_steps=3067 stop_steps=3067 num_warmup_steps=153 "
         "lr_scheduler_kwargs.num_decay_steps=583 save_steps=207 eval_steps=207")
FORGET_U = 0.0261                                   # the +0.0261 the meeting of 9 Dec accepted for M1'
STAMP = "20261215_1247"
ARMS = {  # name: (run id, checkpoint, config, R overrides)
    "M1'-U": (f"c1u4m1ru_s42_{STAMP}", "checkpoint-3067", "eo_thread1/m1u", R_OVR),
    "M1'-U-K": (f"c1u4m1rku_s42_{STAMP}", "checkpoint-3067", "eo_thread1/m1ku", R_OVR),
    "M0-U": (f"c1u4m0u_s42_{STAMP}", "checkpoint-2222", "eo_thread1/m0u", ""),
}
M1R = ("t1m1r_s42_20261208_1943", "checkpoint-3067")     # M1', redecoded on an L40S (lane 3)
M1RK = ("t1m1rk_s42_20261209_0937", "checkpoint-3067")   # M1'-K, the same (descriptive)
MAPS = ("pastis", "cloudsen12", "kurosiwo")


# ------------------------------------------------------------------ records

def dec_spec(run: str, ck: str, root: Path = KIT / "dec", tasks=("ben",) + MAPS) -> dict:
    """A model's decode records, as C1.2's spec names them."""
    d = root / run / ck
    a = {"run": run}
    for t in tasks:
        if t == "ben":
            a[t] = str(d / "ben" / run / ck)
        else:
            z = sorted((d / t).glob("z8_*.json"))
            if len(z) != 1:
                raise ValueError(f"{d / t}: {len(z)} Z8 records, not one")
            a[t] = {"score": str(d / t / "full_k8" / "score.json"), "z8": str(z[0])}
    return a


def decode_card(run: str, ck: str, root: Path = KIT / "dec") -> dict:
    u = json.loads((root / run / ck / "units_done.json").read_text())
    if u.get("run") != run or u.get("checkpoint") != ck:
        raise ValueError(f"units_done.json of {u.get('run')}/{u.get('checkpoint')}, not {run}/{ck}")
    return u


def run_checks(name: str, run_root: Path = KIT / "run", start_sha: str = None) -> dict:
    """The run counts: its done record, its start by SHA-256, a finite log."""
    run, ck, cfg, ovr = ARMS[name]
    d = run_root / run
    bad = []
    td = json.loads((d / "train_done.json").read_text())
    for k, want in (("run", run), ("config", cfg), ("r_overrides", ovr), ("vocab_size", 85680)):
        if td.get(k) != want:
            bad.append(f"train_done {k} {td.get(k)!r}, not {want!r}")
    if td.get("overrides") not in ("", "gradient_checkpointing=true"):
        bad.append(f"overrides {td.get('overrides')!r}: only gradient_checkpointing (memory) is allowed")
    pi = json.loads((d / "pretrain_init.json").read_text())
    want = start_sha or json.loads(START_EXT.read_text())["weights_sha256"]
    if pi.get("conversion_weights_sha256") != want or pi.get("variant") != "continue":
        bad.append(f"start {pi.get('conversion_weights_sha256')} ({pi.get('variant')}), not U's start {want}")
    if not (d / ck).is_dir():
        bad.append(f"no {ck}")
    # thread1_read.run_log reads a fine-tune's single eval_loss; an M arm logs one CE per eval set, so its health rule
    # (every logged loss, grad norm and eval CE finite) is applied here to every number in the log
    h = json.loads((d / "trainer_state.json").read_text())
    vals = [(x.get("step"), k, v) for x in h["log_history"] for k, v in x.items()
            if (k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))) and isinstance(v, (int, float))]
    nonfinite = [v for v in vals if not math.isfinite(v[2])]
    if nonfinite or not vals:
        bad.append(f"{len(nonfinite)} of {len(vals)} logged values not finite")
    if h.get("global_step") != int(ck.split("-")[1]):
        bad.append(f"global_step {h.get('global_step')}, not {ck}")
    log = {"values": len(vals), "global_step": h.get("global_step"),
           "evals": sorted({k for _, k, _ in vals if k.startswith("eval_")})}
    if bad:
        raise ValueError(f"{name} ({run}): " + "; ".join(bad))
    return {"run": run, "checkpoint": ck, "train_done": td, "start": want, "log": log}


def arm_cells(a: dict, bars: dict, run: str, ck: str) -> dict:
    """C1.3's arm_cells: each cell through thread1_read.score at the named checkpoint, against the given bars."""
    cells = {}
    for c in T.CELLS:
        task = c.split("/")[0]
        if task not in a:
            continue
        if task == "ben":
            r = T.score(c, a[task], run, ck)
        else:
            r = T.score(c, a[task]["score"], run, ck, a[task]["z8"])
        r.update(bar=bars[c]["bar"], margin=bars[c]["margin"], S_mean=bars[c]["S_mean"],
                 at_parity=r["value"] >= bars[c]["bar"], minus_bar=r["value"] - bars[c]["bar"])
        cells[c] = r
    return cells


# ------------------------------------------------------------------ the four criteria

def crit1(cells: dict) -> dict:
    at = {c: cells[c]["at_parity"] for c in T.CELLS}
    tasks = {t: all(at[f"{t}/{r}"] for r in T.ROWS[t]) for t in T.TASKS}
    return {"rows_at_parity": sum(at.values()), "tasks_at_parity": sum(tasks.values()), "cell_at_parity": at,
            "passed": all(at.values()) and all(tasks.values())}


def crit2(forg: dict) -> dict:
    g = forg["groups"]
    over = [k for k, v in g.items() if v["diff"] > (FORGET_U if k == "all" else T.FORGET_MOD)]
    return {"all": g["all"]["diff"], "ci95": g["all"]["ci95"], "by_modality": {k: v["diff"] for k, v in g.items() if k != "all"},
            "margin_all": FORGET_U, "margin_modality": T.FORGET_MOD, "over": over, "passed": not over}


def crit3(u: dict, r: dict, c12_bars: dict, prec_u: dict, prec_r: dict) -> dict:
    rows, unread = {}, []
    for c in T.CELLS:
        t = c.split("/")[0]
        if t in MAPS and prec_u[t] != prec_r[t]:
            unread.append(f"{t}: Z8 picked {prec_u[t]} for M1'-U and {prec_r[t]} for M1' (decode both at fp32 first)")
            continue
        d, m = u[c]["value"] - r[c]["value"], c12_bars[c]["margin"]
        rows[c] = {"M1'-U": u[c]["value"], "M1'": r[c]["value"], "diff": d, "margin": m,
                   "not_below": d >= -m, "above": d > m}
    if unread:
        return {"rows": rows, "unread": unread, "passed": None}
    return {"rows": rows, "unread": [], "every_row_not_below": all(v["not_below"] for v in rows.values()),
            "rows_above": [c for c, v in rows.items() if v["above"]],
            "passed": all(v["not_below"] for v in rows.values()) and any(v["above"] for v in rows.values())}


def crit4(tm: dict) -> dict:
    rest = [k for k in tm["not_passed"] if k != "forgetting"]
    return {"not_passed_except_forgetting": rest, "missing": tm["missing"], "problems": tm["problems"],
            "passed": not (tm["problems"] or tm["missing"] or rest)}


def verdict(c: dict) -> dict:
    vals = [c[k]["passed"] for k in ("1", "2", "3", "4")]
    if None in vals:
        return {"u4": "not read", "follows": "criterion 3 needs fp32 decodes of both models first"}
    if all(vals):
        return {"u4": "pass", "follows": "U goes on to U5, and U is put to Enric as the candidate (his choice)"}
    failed = [k for k, v in zip(("1", "2", "3", "4"), vals) if not v]
    return {"u4": "fail", "failed": failed,
            "follows": "U is reported as an ablation, 'LULC through the universal tokenizer'; U5-U6 do not run "
                       "unless Enric says otherwise"}


# ------------------------------------------------------------------ the read

def gather(cpu: Path = CPU, kit: Path = KIT) -> dict:
    su, c12b = T._load_bars({"bars": str(SU_BARS)}), T._load_bars({"bars": str(C12_BARS)})
    runs = {n: run_checks(n, kit / "run") for n in ARMS}
    fo = lambda n: str(cpu / "forgetting" / ARMS[n][0] / ARMS[n][1])          # noqa: E731
    mg = lambda n: str(cpu / "nc" / ARMS[n][0] / ARMS[n][1] / "margins.json")  # noqa: E731
    m1u, m1uk, m0u = (ARMS[n][:2] for n in ("M1'-U", "M1'-U-K", "M0-U"))
    dec = {"M1'-U": dec_spec(*m1u, root=kit / "dec"), "M1'-U-K": dec_spec(*m1uk, root=kit / "dec"),
           "M1'": dec_spec(*M1R, root=kit / "dec"), "M1'-K": dec_spec(*M1RK, root=kit / "dec")}
    cards = {"M1'-U": decode_card(*m1u, root=kit / "dec"), "M1'-U-K": decode_card(*m1uk, root=kit / "dec"),
             "M1'": decode_card(*M1R, root=kit / "dec"), "M1'-K": decode_card(*M1RK, root=kit / "dec")}
    for n, u in cards.items():
        if u.get("gpu") != "NVIDIA L40S":
            raise ValueError(f"{n}'s decode ran on {u.get('gpu')!r}, not an L40S")
    return {"su": su, "c12b": c12b, "runs": runs, "fo": fo, "mg": mg, "dec": dec, "cards": cards,
            "m1u": m1u, "m1uk": m1uk, "m0u": m0u}


def read(g: dict) -> dict:
    su, c12b, dec = g["su"], g["c12b"], g["dec"]
    m1u, m1uk, m0u = g["m1u"], g["m1uk"], g["m0u"]
    cu = arm_cells(dec["M1'-U"], su, *m1u)
    if set(cu) != set(T.CELLS):
        raise ValueError(f"M1'-U has no record for {sorted(set(T.CELLS) - set(cu))}")
    cr = arm_cells(dec["M1'"], c12b, *M1R)
    cuk = arm_cells(dec["M1'-U-K"], su, *m1uk)
    crk = arm_cells(dec["M1'-K"], c12b, *M1RK)
    forg = T.forgetting_read(g["fo"]("M1'-U"), g["fo"]("M0-U"), run=m1u[0], checkpoint=m1u[1])
    beside = {"M0-U - U2 final": T.forgetting_read(g["fo"]("M0-U"), U2_FORGET, beside=True, run=m0u[0], checkpoint=m0u[1]),
              "M1'-U-K - M0-U": T.forgetting_read(g["fo"]("M1'-U-K"), g["fo"]("M0-U"), run=m1uk[0], checkpoint=m1uk[1])}
    tm = {"M1'-U": T.time_read(g["mg"]("M1'-U"), m1u[0], m1u[1], reference=U2_MARGINS),
          "M0-U": T.time_read(g["mg"]("M0-U"), m0u[0], m0u[1], reference=U2_MARGINS),
          "M1'-U-K": T.time_read(g["mg"]("M1'-U-K"), m1uk[0], m1uk[1], reference=U2_MARGINS),
          "U2 final": T.time_read(U2_MARGINS, reference=U2_MARGINS)}
    names_u2 = set(T.margins_verdicts(json.loads(U2_MARGINS.read_text())))
    names_n6 = set(T.margins_verdicts(json.loads(T.N6_MARGINS.read_text())))
    oc = T.outcome(cu, forg["passed"], tm["M1'-U"]["passed"])
    oc["follows"] = f"C1.2's rule on M1'-U: outcome {oc['outcome']} (reported; on the U chain no C1.3 option follows)"
    prec = lambda cells: {t: cells[f"{t}/map"]["precision"] for t in MAPS}  # noqa: E731
    crit = {"1": crit1(cu), "2": crit2(forg), "3": crit3(cu, cr, c12b, prec(cu), prec(cr)), "4": crit4(tm["M1'-U"])}
    ce1 = T.cell_ces(json.loads(Path(g["mg"]("M1'-U")).read_text()))
    ce0 = T.cell_ces(json.loads(Path(g["mg"]("M0-U")).read_text()))
    c13 = json.loads(C13_JSON.read_text())["arms"]["M1'"]["cells"]
    return {
        "rule": __doc__.split("THE RULE (the plan's, copied)")[1].split("A U4 RECORD")[0],
        "runs": {n: {k: v for k, v in r.items() if k != "log"} | {"log_finite": True} for n, r in g["runs"].items()},
        "decode_cards": g["cards"], "bars_su": su, "bars_c12": c12b,
        "arms": {"M1'-U": cu, "M1'-U-K": cuk, "M1' (L40S)": cr, "M1'-K (L40S)": crk},
        "forgetting": forg, "forgetting_beside": beside, "time": tm,
        "time_reference": {"U2 final verdicts": len(names_u2), "N6 final verdicts": len(names_n6),
                           "same names": names_u2 == names_n6},
        "time_ce_M1U_minus_M0U": {k: ce1[k] - ce0[k] for k in ce1 if k in ce0},
        "outcome_c12": oc, "criteria": crit, "verdict": verdict(crit),
        "beside": {"M1'-U-K - M1'-K (L40S)": {c: cuk[c]["value"] - crk[c]["value"] for c in cuk if c in crk},
                   "M1' L40S - M1' A100 (C1.3)": {c: cr[c]["value"] - c13[c]["value"] for c in T.CELLS}},
    }


def md(rep: dict) -> str:
    cu, cr, cuk = rep["arms"]["M1'-U"], rep["arms"]["M1' (L40S)"], rep["arms"]["M1'-U-K"]
    c = rep["criteria"]
    L = ["# C1.U, U4's read: M1'-U by C1.2's rule, and U over M1' by the four criteria", "",
         "| Task / row | S-U bar | M1'-U | M1'-U - bar | M1' (L40S) | M1'-U - M1' | C1.2 margin | M1'-U-K |",
         "|---|---|---|---|---|---|---|---|"]
    for k in T.CELLS:
        a, b = cu[k], cr[k]
        kk = f"{cuk[k]['value']:.2f}" if k in cuk else "—"
        L.append(f"| {k} | {a['bar']:.2f} | {a['value']:.2f} | {a['minus_bar']:+.2f} "
                 f"{'at parity' if a['at_parity'] else 'MISS'} | {b['value']:.2f} | {a['value'] - b['value']:+.2f} | "
                 f"{rep['bars_c12'][k]['margin']:.2f} | {kk} |")
    f = c["2"]
    t = rep["time"]["M1'-U"]
    L += ["",
          f"1. Parity on S-U's bars: {c['1']['tasks_at_parity']}/4 tasks, {c['1']['rows_at_parity']}/5 rows: "
          f"{'PASS' if c['1']['passed'] else 'FAIL'}.",
          f"2. Forgetting M1'-U - M0-U: all {f['all']:+.4f} [{f['ci95'][0]:+.4f}, {f['ci95'][1]:+.4f}] (<= +0.0261); "
          + ", ".join(f"{m} {v:+.4f}" for m, v in f["by_modality"].items()) + f" (<= +0.05): "
          f"{'PASS' if f['passed'] else 'FAIL'}.",
          "3. Head to head against M1' (L40S, same precisions): "
          + ("NOT READ: " + "; ".join(c["3"]["unread"]) if c["3"]["passed"] is None else
             f"every row >= -margin {c['3']['every_row_not_below']}, rows above +margin {c['3']['rows_above'] or 'none'}: "
             f"{'PASS' if c['3']['passed'] else 'FAIL'}."),
          f"4. Time: {t['verdicts']} verdicts (reference U2 final's {t['reference_verdicts']}), not passed "
          f"{t['not_passed'] or 'none'}, missing {t['missing'] or 'none'}; without the margins' own forgetting verdict: "
          f"{'PASS' if c['4']['passed'] else 'FAIL'}.",
          "", f"C1.2's rule on M1'-U: outcome ({rep['outcome_c12']['outcome']}). Forgetting at +0.02: "
              f"{'pass' if rep['forgetting']['passed'] else 'FAIL'}; time with its forgetting verdict: "
              f"{'pass' if t['passed'] else 'FAIL'}.",
          "Beside: " + "; ".join(f"{k} {v['groups']['all']['diff']:+.4f}" for k, v in rep["forgetting_beside"].items())
          + ". M1' on the L40S minus M1' on the A100 (C1.3): "
          + ", ".join(f"{k} {v:+.2f}" for k, v in rep["beside"]["M1' L40S - M1' A100 (C1.3)"].items()) + ".",
          "", f"**U4: {rep['verdict']['u4'].upper()}.** {rep['verdict']['follows']}."]
    return "\n".join(L) + "\n"


def cmd_read(out: Path) -> int:
    rep = read(gather())
    out.mkdir(parents=True, exist_ok=True)
    (out / "u4.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / "u4.md").write_text(md(rep))
    print(md(rep))
    print(f"wrote {out / 'u4.json'} and u4.md")
    return 0


# ------------------------------------------------------------------ controls

def _refuses(f) -> bool:
    try:
        f()
    except (ValueError, FileNotFoundError, KeyError, SystemExit):
        return True
    return False


def cmd_controls() -> int:
    g = gather()
    rep = read(g)
    res = []

    def ok(name, cond):
        res.append((name, bool(cond)))
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")

    cu, cr = rep["arms"]["M1'-U"], rep["arms"]["M1' (L40S)"]
    # 1: a cell planted below its bar fails criterion 1
    x = copy.deepcopy(cu)
    x["pastis/map"].update(value=x["pastis/map"]["bar"] - 0.01, at_parity=False)
    ok("C1 a planted miss fails criterion 1", crit1(x)["passed"] is False)
    # 2: +0.0262 overall, and +0.051 on one modality
    f = copy.deepcopy(rep["forgetting"])
    f["groups"]["all"]["diff"] = 0.0262
    ok("C2a forgetting +0.0262 fails criterion 2", crit2(f)["passed"] is False)
    f = copy.deepcopy(rep["forgetting"])
    m = next(k for k in f["groups"] if k != "all")
    f["groups"][m]["diff"] = 0.051
    ok(f"C2b {m} at +0.051 fails criterion 2", crit2(f)["passed"] is False)
    f = copy.deepcopy(rep["forgetting"])
    f["groups"]["all"]["diff"] = 0.0261
    for k in f["groups"]:
        if k != "all":
            f["groups"][k]["diff"] = 0.05
    ok("C2c the edges (+0.0261, +0.05) pass criterion 2", crit2(f)["passed"] is True)
    # 3: M1' raised by 2 margins on one row; and every row within its margin
    prec = {t: cu[f"{t}/map"]["precision"] for t in MAPS}
    y = copy.deepcopy(cr)
    y["cloudsen12/map"]["value"] = cu["cloudsen12/map"]["value"] + 2 * g["c12b"]["cloudsen12/map"]["margin"]
    ok("C3a M1' 2 margins above M1'-U on one row fails criterion 3", crit3(cu, y, g["c12b"], prec, prec)["passed"] is False)
    y = copy.deepcopy(cr)
    for c in T.CELLS:
        y[c]["value"] = cu[c]["value"]
    ok("C3b no row above +margin fails criterion 3", crit3(cu, y, g["c12b"], prec, prec)["passed"] is False)
    y = copy.deepcopy(cr)
    for c in T.CELLS:
        y[c]["value"] = cu[c]["value"] - 2 * g["c12b"][c]["margin"]
    ok("C3c every row above +margin passes criterion 3", crit3(cu, y, g["c12b"], prec, prec)["passed"] is True)
    p2 = dict(prec, kurosiwo="fp32")
    ok("C3d a map whose precisions differ leaves criterion 3 unread",
       crit3(cu, cr, g["c12b"], prec, p2)["passed"] is None and verdict(
           {"1": {"passed": True}, "2": {"passed": True}, "3": {"passed": None}, "4": {"passed": True}})["u4"] == "not read")
    # 4: a non-forgetting verdict set False
    t = copy.deepcopy(rep["time"]["M1'-U"])
    other = next(k for k in T.margins_verdicts(json.loads(Path(g["mg"]("M1'-U")).read_text())) if k != "forgetting")
    t["not_passed"] = sorted(set(t["not_passed"]) | {other})
    ok(f"C4a {other} False fails criterion 4", crit4(t)["passed"] is False)
    t = copy.deepcopy(rep["time"]["M1'-U"])
    t["not_passed"] = ["forgetting"]
    ok("C4b only the margins' forgetting verdict False passes criterion 4", crit4(t)["passed"] is True)
    # the verdict
    ok("V any criterion failing makes U4 fail", verdict(
        {"1": {"passed": True}, "2": {"passed": False}, "3": {"passed": True}, "4": {"passed": True}})["u4"] == "fail")
    # the records
    ok("R1 M1'-U's BEN record read as checkpoint-2222 is refused",
       _refuses(lambda: T.score("ben/S2", g["dec"]["M1'-U"]["ben"], g["m1u"][0], "checkpoint-2222")))
    a100 = Path("/data/enric/reports/paper_c/thread1/c13/dec")
    ok("R2 M1''s A100 decode in place of its L40S one is refused",
       _refuses(lambda: decode_card(*M1R, root=a100)) or
       json.loads((a100 / M1R[0] / M1R[1] / "units_done.json").read_text()).get("gpu") != "NVIDIA L40S")
    ok("R3 M1'-U's map read against M1''s Z8 record is refused",
       _refuses(lambda: T.score("pastis/map", g["dec"]["M1'-U"]["pastis"]["score"], g["m1u"][0], g["m1u"][1],
                                g["dec"]["M1'"]["pastis"]["z8"])))
    ok("R4 M0-U paired with U2 final without across_tables is refused",
       _refuses(lambda: T.forgetting_read(g["fo"]("M0-U"), U2_FORGET, run=g["m0u"][0], checkpoint=g["m0u"][1])))
    ok("R5 a start hash changed is refused", _refuses(lambda: run_checks("M1'-U", KIT / "run", start_sha="0" * 64)))
    ok("R6 M1'-U's time read as checkpoint-2222 has a problem",
       bool(T.time_read(g["mg"]("M1'-U"), g["m1u"][0], "checkpoint-2222", reference=U2_MARGINS)["problems"]))
    bad = [n for n, v in res if not v]
    print(f"controls: {len(res) - len(bad)} of {len(res)} {'pass' if not bad else 'FAIL: ' + ', '.join(bad)}")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("read").add_argument("--out", type=Path, default=OUT)
    sub.add_parser("controls")
    a = ap.parse_args()
    return cmd_read(a.out) if a.cmd == "read" else cmd_controls()


if __name__ == "__main__":
    sys.exit(main())
