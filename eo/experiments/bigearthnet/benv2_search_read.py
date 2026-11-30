#!/usr/bin/env python
"""A4 Step 6: read BEN v2's recipe search on val by the rule pre-registered on 2026-11-30 at 14:13 (`.venv`).

The rule (docs/plans/a4_ben_v2.md, Step 6), as code:
  * every trial is decoded on all 4,000 val patches after every epoch's save, for S2 and for S1S2, at K = 8, bf16, seed 0
    (eo/scripts/eval_ben.py via the RCP job jobs/benv2_cell.sh); the score is macro F1 at 0.5 on the Rao-Blackwellized
    marginal (`marginal_macro_f1_at_0.5`, eo/eval/ben.f1_macro_tm), in points;
  * a trial's ROW SCORE is its best epoch for that row (the two rows may pick different epochs); its SEARCH SCORE is the
    mean of its two row scores;
  * (a) the winner is the highest search score among T1-T5; if it beats T1 (A4's recipe) by less than 0.5 points, T1 is
    kept (one seed cannot separate smaller gaps);
  * (d) a failed trial (no val_done.json after its one rerun) is excluded, and listed.
Beside the rule, not deciding: the greedy set's macro F1 and micro-mAP at each row's chosen epoch, the lowest val
teacher-forced CE and its step, and T4's plateau stop.

    python eo/experiments/bigearthnet/benv2_search_read.py --state /data/enric/rcp_a4ben/state_a4b \\
        --out /data/enric/reports/benv2/step6/search_read
    python eo/experiments/bigearthnet/benv2_search_read.py --selftest

Every decode JSON is checked first: n 4,000, K 8, no limit, bf16, the nc layout, BEN v2, a finite score, and the cache
check within its tolerance. A trial whose decodes fail these checks is refused, never read.

THE FINAL READ (`--final`, after T6 and the K decodes; rules (b) and (c)):
  * (b) T6 is the winner with the acquisition date; the date is kept iff T6's search score is >= 0.5 points above the
    winner's (a failed or refused T6 keeps the winner as it is);
  * (c) on the final configuration's checkpoint for each row, val decoded at K = 16 and K = 64 (jobs/benv2_kdec.sh, pulled
    to /data/enric/reports/benv2/step6/val_k/k<K>/<run>/); K = 8 is the search's decode of that checkpoint. Each row takes
    the smallest K whose score is within 0.2 points of K = 64's.
    python eo/experiments/bigearthnet/benv2_search_read.py --final --search /data/enric/reports/benv2/step6/search_read/read.json \
        --t6 <run-id> --out /data/enric/reports/benv2/step6/final_read
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

VAL = Path("/data/enric/reports/benv2/step6/val")
RUNS = Path("/data/enric/runs/pretrain/phase6")
ROWS = ("S2", "S1S2")
TRIALS = ("T1", "T2", "T3", "T4", "T5")
CONFIGS = {"T1": "eo_ben/benv2_lora", "T2": "eo_ben/benv2_lora_lr3e3", "T3": "eo_ben/benv2_lora_e12",
           "T4": "eo_ben/benv2_lora_plateau", "T5": "eo_ben/benv2_full"}
MARGIN = 0.5            # points: (a)'s margin over T1, and (b)'s for the date
K_TOL = 0.2             # points: (c)'s tolerance to K = 64
K_CHOICES = (8, 16, 64)
VAL_K = Path("/data/enric/reports/benv2/step6/val_k")
STEPS_PER_EPOCH = 313
N_VAL, K_SEARCH = 4000, 8


def check_decode(m: Dict, where: str, k: int = K_SEARCH, date: str = None) -> List[str]:
    """Everything wrong with one eval_ben.py metrics JSON for the search (or a K decode at `k`). Empty = usable.
    `date`, when given, must be the decode's date mode (T6's decodes carry "first")."""
    bad = []
    if int(m.get("n", -1)) != N_VAL:
        bad.append(f"n {m.get('n')}")
    if int(m.get("k", -1)) != int(k):
        bad.append(f"k {m.get('k')}")
    if date is not None and m.get("date", "none") != date:
        bad.append(f"date {m.get('date')}")
    if m.get("limit") not in (None, 0):
        bad.append(f"limit {m.get('limit')}")
    if m.get("autocast") != "bf16":
        bad.append(f"autocast {m.get('autocast')}")
    if m.get("layout") != "eo.data.ben_vocab_nc" or m.get("source") != "benv2":
        bad.append(f"layout {m.get('layout')} source {m.get('source')}")
    if m.get("wrong_input"):
        bad.append("wrong input")
    s = m.get("marginal_macro_f1_at_0.5")
    if s is None or not math.isfinite(float(s)):
        bad.append(f"score {s}")
    cc = m.get("cache_check") or {}
    d = cc.get("max_abs_logit_diff")
    if d is None or not math.isfinite(float(d)):
        bad.append(f"cache check {cc}")
    return [f"{where}: {b}" for b in bad]


def read_trial(run: str, val_root: Path = VAL, runs_root: Path = RUNS, date: str = "none") -> Dict:
    """One trial's per-epoch scores, row scores and search score, from its pulled decodes and records."""
    base = val_root / run
    per: Dict[str, Dict[int, Dict]] = {r: {} for r in ROWS}
    problems: List[str] = []
    for cdir in sorted(base.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        step = int(cdir.name.split("-")[1])
        for row in ROWS:
            f = cdir / "val" / f"{row}.json"
            if not f.is_file():
                problems.append(f"{run} {cdir.name}: no {row} decode")
                continue
            m = json.loads(f.read_text())
            problems += check_decode(m, f"{run} {cdir.name} {row}", date=date)
            per[row][step] = {"score": 100 * float(m["marginal_macro_f1_at_0.5"]),
                              "greedy_macro_f1": 100 * float(m.get("greedy_macro_f1_tm", float("nan"))),
                              "micro_map": float(m.get("micro_map", float("nan"))),
                              "slot_mass": float(m.get("mean_slot_mass", float("nan"))),
                              "labels_greedy": float(m.get("mean_labels_greedy", float("nan")))}
    steps = sorted(set(per["S2"]) & set(per["S1S2"]))
    if not steps:
        problems.append(f"{run}: no checkpoint decoded for both rows")
    rows = {}
    for row in ROWS:
        if per[row]:
            best = max(per[row], key=lambda s: (per[row][s]["score"], -s))   # ties: the earlier save
            rows[row] = {"step": best, "epoch": best / STEPS_PER_EPOCH, **per[row][best]}
    out = {"run": run, "per_step": {r: {str(s): v for s, v in per[r].items()} for r in ROWS}, "rows": rows,
           "problems": problems}
    if len(rows) == 2:
        out["search_score"] = sum(rows[r]["score"] for r in ROWS) / 2
    rd = runs_root / run
    ts = rd / "trainer_state.json"
    if ts.is_file():
        ev = [(h["step"], h["eval_loss"]) for h in json.loads(ts.read_text()).get("log_history", []) if "eval_loss" in h]
        if ev:
            s0, l0 = min(ev, key=lambda x: x[1])
            out["val_ce_min"] = {"step": s0, "eval_loss": l0, "at_step_0": dict(ev).get(0)}
    ps = rd / "plateau_stop.json"
    if ps.is_file():
        out["plateau_stop"] = json.loads(ps.read_text())
    out["val_done"] = (rd / "val_done.json").is_file()
    return out


def decide(trials: Dict[str, Optional[Dict]]) -> Dict:
    """The rule (a) and (d) over T1-T5. `trials` maps a trial to its read, or None when it failed."""
    ok = {t: r for t, r in trials.items() if r is not None and not r["problems"] and "search_score" in r}
    excluded = sorted(set(trials) - set(ok))
    if not ok:
        return {"winner": None, "why": "no usable trial", "excluded": excluded}
    best = max(ok, key=lambda t: (ok[t]["search_score"], -TRIALS.index(t)))   # ties: the lower trial number
    out = {"best_by_score": best, "excluded": excluded,
           "search_scores": {t: round(ok[t]["search_score"], 4) for t in sorted(ok)}}
    if best == "T1":
        out.update(winner="T1", why="T1 has the highest search score")
    elif "T1" not in ok:
        out.update(winner=best, why=f"T1 is excluded ({'failed' if trials.get('T1') is None else 'refused'}); "
                                    f"the highest search score wins")
    else:
        gap = ok[best]["search_score"] - ok["T1"]["search_score"]
        out["gap_over_T1"] = round(gap, 4)
        if gap >= MARGIN:
            out.update(winner=best, why=f"{best} beats T1 by {gap:.2f} >= {MARGIN} points")
        else:
            out.update(winner="T1", why=f"{best} beats T1 by only {gap:.2f} < {MARGIN} points: T1 kept")
    out["winner_config"] = CONFIGS.get(out["winner"])
    return out


def decide_date(winner: Optional[Dict], t6: Optional[Dict]) -> Dict:
    """Rule (b): keep the date iff T6's search score is >= MARGIN points above the winner's."""
    if winner is None or "search_score" not in winner or winner.get("problems"):
        return {"date": None, "why": "the winner has no usable read"}
    if t6 is None or "search_score" not in t6 or t6.get("problems"):
        return {"date": False, "why": "T6 failed or was refused: the winner stays without the date",
                "t6_problems": (t6 or {}).get("problems")}
    gap = t6["search_score"] - winner["search_score"]
    keep = gap >= MARGIN
    return {"date": keep, "gap": round(gap, 4),
            "why": f"T6 is {gap:+.2f} points from the winner: {'>=' if keep else '<'} {MARGIN}, the date "
                   f"{'kept' if keep else 'not kept'}"}


def decide_k(scores: Dict[int, float]) -> Dict:
    """Rule (c) for one row: the smallest K whose score is within K_TOL points of K = 64's."""
    if any(k not in scores or not math.isfinite(scores[k]) for k in K_CHOICES):
        return {"k": None, "why": f"missing scores: {scores}"}
    ref = scores[64]
    k = min(k for k in K_CHOICES if scores[k] >= ref - K_TOL)
    return {"k": k, "scores": {str(k_): round(v, 4) for k_, v in scores.items()},
            "why": f"the smallest K within {K_TOL} of K = 64's {ref:.2f}"}


def read_k(run: str, rows: Dict, final_read: Dict, val_k: Path = VAL_K, date: str = "none") -> Dict:
    """Each row's K = 8 (the search's decode at its chosen step), 16 and 64 (jobs/benv2_kdec.sh) scores, and its K."""
    out = {}
    for row in ROWS:
        step = rows[row]["step"]
        sc = {8: final_read["per_step"][row][str(step)]["score"]}
        probs = []
        for k in (16, 64):
            f = val_k / f"k{k}" / run / f"checkpoint-{step}" / "val" / f"{row}.json"
            if not f.is_file():
                probs.append(f"no K = {k} decode {f}")
                continue
            m = json.loads(f.read_text())
            probs += check_decode(m, f"{run} K{k} {row}", k=k, date=date)
            sc[k] = 100 * float(m["marginal_macro_f1_at_0.5"])
        out[row] = {"step": step, **decide_k(sc), "problems": probs}
    return out


def markdown(reads: Dict[str, Optional[Dict]], verdict: Dict, runs: Dict[str, str]) -> str:
    L = ["# BEN v2, A4 Step 6: the recipe search on val (seed 42)", "",
         "Read by the rule pre-registered on 2026-11-30 at 14:13 (docs/plans/a4_ben_v2.md, Step 6). Scores: macro F1 at 0.5 "
         "on the Rao-Blackwellized marginal, K = 8, all 4,000 val patches, in points; each row at its best epoch.", "",
         "| Trial | Config | Run | S2 (epoch) | S1+S2 (epoch) | Search score | Greedy S2 / S1+S2 | Lowest val CE (step) |",
         "|---|---|---|---|---|---|---|---|"]
    for t in TRIALS:
        r = reads.get(t)
        if r is None:
            L.append(f"| {t} | {CONFIGS[t]} | {runs.get(t, '-')} | failed | | | | |")
            continue
        rw = r["rows"]
        f = lambda row: (f"{rw[row]['score']:.2f} ({rw[row]['epoch']:.0f})" if row in rw else "-")
        g = " / ".join(f"{rw[row]['greedy_macro_f1']:.2f}" if row in rw else "-" for row in ROWS)
        ce = r.get("val_ce_min")
        ce_txt = f"{ce['eval_loss']:.4f} ({ce['step']})" if ce else "-"
        L.append(f"| {t} | {CONFIGS[t]} | {r['run']} | {f('S2')} | {f('S1S2')} | "
                 f"{r.get('search_score', float('nan')):.2f} | {g} | {ce_txt} |")
        if r["problems"]:
            L.append(f"|  | refused: {'; '.join(r['problems'][:3])} | | | | | | |")
    L += ["", f"**Verdict:** {verdict.get('winner')} ({verdict.get('winner_config')}): {verdict.get('why')}.", ""]
    if verdict.get("excluded"):
        L.append(f"Excluded: {', '.join(verdict['excluded'])}.")
    t4 = reads.get("T4")
    if t4 and t4.get("plateau_stop"):
        L.append(f"T4's plateau stop: {json.dumps(t4['plateau_stop'].get('fired'))}.")
    return "\n".join(L) + "\n"


def selftest() -> int:
    """The rule's branches on synthetic reads, each with the case that must go the other way."""
    def r(s2, s12):
        return {"problems": [], "search_score": (s2 + s12) / 2, "rows": {}}
    cases = [
        ("T1 best", {"T1": r(70, 71), "T2": r(69, 70), "T3": r(68, 69), "T4": r(60, 61), "T5": r(65, 66)}, "T1"),
        ("T2 by 0.4: T1 kept", {"T1": r(70, 71), "T2": r(70.4, 71.4), "T3": r(68, 69), "T4": None, "T5": r(65, 66)}, "T1"),
        ("T2 by 0.6: T2 wins", {"T1": r(70, 71), "T2": r(70.6, 71.6), "T3": r(68, 69), "T4": None, "T5": r(65, 66)}, "T2"),
        ("T1 failed: best wins", {"T1": None, "T2": r(70.1, 71), "T3": r(70.3, 71), "T4": None, "T5": None}, "T3"),
        ("T3 refused", {"T1": r(70, 71), "T2": r(69, 70), "T3": {**r(80, 81), "problems": ["n 32"]}, "T4": None,
                        "T5": r(65, 66)}, "T1"),
    ]
    ok = True
    for name, trials, want in cases:
        got = decide(trials)["winner"]
        ok &= got == want
        print(f"  {'PASS' if got == want else 'FAIL'}  {name}: winner {got} (want {want})")
    bad = check_decode({"n": 32, "k": 2, "limit": 32, "autocast": "bf16", "layout": "eo.data.ben_vocab_nc",
                        "source": "benv2", "marginal_macro_f1_at_0.5": 0.1, "cache_check": {"max_abs_logit_diff": 0.0}}, "x")
    good = check_decode({"n": 4000, "k": 8, "limit": None, "autocast": "bf16", "layout": "eo.data.ben_vocab_nc",
                         "source": "benv2", "marginal_macro_f1_at_0.5": 0.7, "cache_check": {"max_abs_logit_diff": 0.01}}, "x")
    ok &= len(bad) == 3 and not good
    print(f"  {'PASS' if len(bad) == 3 and not good else 'FAIL'}  a smoke's decode refused ({len(bad)} problems), a "
          f"search decode accepted ({len(good)})")
    for name, w, t6, want in (("date +0.6: kept", r(70, 71), r(70.6, 71.6), True),
                              ("date +0.4: not kept", r(70, 71), r(70.4, 71.4), False),
                              ("T6 failed: no date", r(70, 71), None, False)):
        got = decide_date(w, t6)["date"]
        ok &= got is want
        print(f"  {'PASS' if got is want else 'FAIL'}  {name}: date {got} (want {want})")
    for name, sc, want in (("K: 8 within 0.2 of 64", {8: 70.0, 16: 70.1, 64: 70.15}, 8),
                           ("K: 16 needed", {8: 69.7, 16: 70.0, 64: 70.1}, 16),
                           ("K: only 64", {8: 69.0, 16: 69.5, 64: 70.0}, 64)):
        got = decide_k(sc)["k"]
        ok &= got == want
        print(f"  {'PASS' if got == want else 'FAIL'}  {name}: K {got} (want {want})")
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def final_plan(a) -> int:
    """Rule (b)'s outcome, for runner_a4b2.sh: the final run, its config and each row's chosen step, as one JSON line."""
    sr = json.loads(a.search.read_text())
    w = sr["verdict"]["winner"]
    wread = sr["trials"].get(w)
    t6 = read_trial(a.t6, date="first") if a.t6 else None
    b = decide_date(wread, t6)
    if b.get("date"):
        run, cfg, rd = a.t6, f"eo_ben/benv2_t6_t{w[1:]}", t6
    else:
        run, cfg, rd = wread["run"], CONFIGS[w], wread
    print(json.dumps({"final_run": run, "final_config": cfg, "date": bool(b.get("date")), "winner": w,
                      "S2": rd["rows"]["S2"]["step"], "S1S2": rd["rows"]["S1S2"]["step"], "why": b["why"]}))
    return 0


def final(a) -> int:
    """Rules (b) and (c): the date, then each row's K on the final configuration's chosen checkpoints."""
    sr = json.loads(a.search.read_text())
    w = sr["verdict"]["winner"]
    wread = sr["trials"].get(w)
    t6 = read_trial(a.t6, date="first") if a.t6 else None
    b = decide_date(wread, t6)
    fin_run, fin_read, fin_date = (a.t6, t6, "first") if b.get("date") else (wread["run"], wread, "none")
    c = read_k(fin_run, fin_read["rows"], fin_read, date=fin_date)
    doc = {"rule": "docs/plans/a4_ben_v2.md Step 6, (b) and (c), pre-registered 2026-11-30 14:13",
           "winner": w, "winner_config": sr["verdict"].get("winner_config"), "winner_run": wread["run"],
           "t6": t6, "date": b, "final_run": fin_run, "final_date": fin_date, "k": c}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    L = ["# BEN v2, A4 Step 6: the final configuration (rules (b) and (c))", "",
         f"- **Recipe (a):** {w} ({sr['verdict'].get('winner_config')}), run {wread['run']}: {sr['verdict'].get('why')}.",
         f"- **Date (b):** {b['why']}." + (f" T6 run {a.t6}: search score {t6.get('search_score', float('nan')):.2f}."
                                          if t6 else ""),
         f"- **Final run:** {fin_run} (date {fin_date})."]
    for row in ROWS:
        L.append(f"- **K (c), {row}:** checkpoint-{c[row]['step']}: K = {c[row].get('k')} ({c[row].get('why')}; "
                 f"scores {c[row].get('scores')})" + (f"; problems {c[row]['problems']}" if c[row]["problems"] else "") + ".")
    (a.out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=None, help="the runner's state dir (queue.txt, <T>.run, .done/.failed)")
    ap.add_argument("--runs", nargs="*", default=None, help="T<n>=<run-id> pairs instead of --state")
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/step6/search_read"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--final", action="store_true", help="rules (b) and (c), after T6 and the K decodes")
    ap.add_argument("--search", type=Path, default=Path("/data/enric/reports/benv2/step6/search_read/read.json"))
    ap.add_argument("--t6", default=None, help="T6's run id (None: T6 failed)")
    ap.add_argument("--final-plan", action="store_true",
                    help="print rule (b)'s final run, its config and each row's step (for the K decodes), as JSON")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.final_plan:
        return final_plan(a)
    if a.final:
        return final(a)
    runs: Dict[str, str] = {}
    failed = set()
    if a.state is not None:
        q = {ln.split()[0]: ln.split()[1] for ln in (a.state / "queue.txt").read_text().splitlines() if ln.strip()}
        for t in TRIALS:
            if t in q:
                rf = a.state / f"{t}.run"
                runs[t] = rf.read_text().strip() if rf.is_file() else q[t]
                if (a.state / f"{t}.failed").is_file():
                    failed.add(t)
    for pair in a.runs or []:
        t, run = pair.split("=", 1)
        runs[t] = run
    reads = {t: (None if t in failed else read_trial(runs[t])) for t in TRIALS if t in runs}
    verdict = decide(reads)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps({"rule": "docs/plans/a4_ben_v2.md Step 6, pre-registered 2026-11-30 14:13",
                                                  "runs": runs, "failed": sorted(failed), "trials": reads,
                                                  "verdict": verdict}, indent=1) + "\n")
    (a.out / "read.md").write_text(markdown(reads, verdict, runs))
    print(markdown(reads, verdict, runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
