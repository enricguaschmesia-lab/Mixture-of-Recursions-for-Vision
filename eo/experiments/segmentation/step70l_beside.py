#!/usr/bin/env python
"""A2 Step 7.0l, beside the read: per-seed readings of M, T1-T3 and T5, and the fine-tunes' early plateau.

NOT pre-registered (docs/plans/a2_segmentation.md, 7.0l, "SD196's two cells"; decided 2026-11-29 about 17:30, after
SD196-s42's score summary and before any S196 - SD196 difference was computed). SD196-s42 never left the fine-tune's
early plateau: its maps ignore the input (Z9 passes only by noise), so the read's two-seed means mix a stall with a
model that learned. This script reads T1-T3 and T5 one seed at a time, by the read's own functions and B1's 1.2 bar
(M's per-seed pairs are the read's own, pre-registered), and tabulates when each PASTIS-7 fine-tune at a 4,375-code
map left the plateau. `.venv`, CPU.

    python eo/experiments/segmentation/step70l_beside.py --sd196 <run s42> <run s43> [--seeds 43] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70l_read as R                            # noqa: E402

S70, K = R.S70, R.K
E784 = {s: r for s, r in zip((42, 43, 44, 45, 46), ("p7e784_s42_20261127_004451", "p7e784_s43_20261127_133608",
                                                    "p7e784_s44_20261127_221544", "p7e784_s45_20261127_221544",
                                                    "p7e784_s46_20261127_221544"))}
EARLY_STEPS = ("37", "74", "111", "148", "185")
LEFT = 7.0                                           # "left the plateau": the first eval below this CE


def plateau_row(run: str) -> dict:
    """The held-out map CE at epochs 1-5, the first epoch below LEFT, the kept save's CE (select41.json)."""
    f = K.RUNS / run / "select41.json"
    if not f.is_file():
        return {"run": run, "hole": f"{f} missing"}
    s = json.loads(f.read_text())
    ev, spe = s["eval_ce"], s["steps_per_epoch"]
    first = next((int(k) // spe for k, v in ev.items() if int(k) > 0 and v < LEFT), None)
    return {"run": run, "steps_per_epoch": spe, "early": {k: ev.get(k) for k in EARLY_STEPS},
            "first_epoch_below": first, "stopped_step": s["global_step"],
            "fired_epoch": (s["plateau_stop"].get("fired") or {}).get("epoch"),
            "selected": s["selected"]["checkpoint"], "selected_ce": s["selected"]["eval_ce"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd196", nargs=2, required=True, help="SD196's runs, seed 42 then seed 43")
    ap.add_argument("--seeds", nargs="+", type=int, default=[43], help="the seeds whose pair is read")
    ap.add_argument("--read", default=str(R.OUT / "read.json"), help="the read's json (precision, per-seed M)")
    ap.add_argument("--out", default=str(R.OUT / "beside"))
    a = ap.parse_args()
    sd = dict(zip(R.SEEDS, a.sd196))
    rd = json.loads(Path(a.read).read_text())
    P = rd["precision"]
    res = {"what": "beside the read, NOT pre-registered: per-seed readings by B1's 1.2 bar, and the early plateau",
           "precision": P, "seeds": a.seeds, "bar": R.BAR_ONE, "pairs": {}}
    for s in a.seeds:
        m = {"S196": R.read_model(R.S196[s], R.B1_SHA), "SD196": R.read_model(sd[s], R.A2_SHA)}
        why = {arm: x["why"] for arm, x in m.items() if x["why"]}
        full = {arm: S70.cm_of(R.gen_dir(x["run"], P) / "full_k8") for arm, x in m.items()}
        line = {(arm, ln): R.line_cm(x, ln, P, "", R.N_FULL) for arm, x in m.items() for ln in R.LINES}
        sf, df = [full["S196"]], [full["SD196"]]
        sc = {ln: [line[("S196", ln)]] for ln in R.LINES}
        dc = {ln: [line[("SD196", ln)]] for ln in R.LINES}
        t = {}
        t1 = R.drops_means(sf, sc["shuffled_dates"], df, dc["shuffled_dates"])
        t["T1"] = {"statistic": "S196's drop - SD196's (drop = full - shuffled_dates)", "value": t1,
                   "call": R.call_bar(t1, R.BAR_ONE)}
        for ln, tn in (("shuffled_order", "T2"), ("packed", "T3")):
            v = R.drops_means(df, dc[ln], sf, sc[ln])
            t[tn] = {"statistic": f"SD196's drop - S196's (drop = full - {ln})", "value": v,
                     "call": R.call_bar(v, R.BAR_ONE)}
        t["T3"]["arms_on_packed"] = R.pair_means(sc["packed"], dc["packed"])
        t5 = R.pair_means(sc["early"], dc["early"])
        t["T5"] = {"statistic": "S196 - SD196 at checkpoint-185, K8 plain", "value": t5,
                   "call": R.call_bar(t5, R.BAR_ONE)}
        t["drops"] = {ln: {"S196": R.pair_means(sf, sc[ln]), "SD196": R.pair_means(df, dc[ln])}
                      for ln in ("shuffled_dates", "shuffled_order", "packed")}
        mseed = {msr: rd["M"]["per_seed"][msr].get(str(s), rd["M"]["per_seed"][msr].get(s)) for msr in R.MEASURES}
        res["pairs"][s] = {"runs": {arm: x["run"] for arm, x in m.items()}, "why": why, "M": mseed, "T": t,
                           "k8": {arm: x["k8"] for arm, x in m.items()}}
    rows = {f"S196_s{s}": plateau_row(r) for s, r in R.S196.items()}
    rows.update({f"SD196_s{s}": plateau_row(r) for s, r in sd.items()})
    rows.update({f"E784_s{s}": plateau_row(r) for s, r in E784.items()})
    res["plateau"] = rows
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "beside.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "beside.md").write_text(render(res))
    print((out / "beside.md").read_text())


def render(res: dict) -> str:
    f = R.fmt
    L = ["# A2 Step 7.0l, beside the read (NOT pre-registered)", "",
         f"Per-seed readings of the valid pair(s), seeds {res['seeds']}, by B1's {res['bar']} bar; precision "
         f"{res['precision']}. SD196-s42 never left the early plateau: its maps ignore the input (Z9 passes only by "
         "noise), so the read's two-seed means mix a stall with a model that learned. M's per-seed rows are the "
         "read's own (pre-registered); T1-T3 and T5 per seed are not.", ""]
    for s, p in res["pairs"].items():
        L += [f"## Seed {s}: {p['runs']['S196']} against {p['runs']['SD196']}", ""]
        if p["why"]:
            L += [f"- validity: {p['why']}", ""]
        L += ["| reading | statistic | value | call |", "|---|---|---|---|"]
        for msr, v in p["M"].items():
            L.append(f"| M {msr} | S196 − SD196 | {f(v.get('pair') if v else None)} | {v.get('call') if v else 'hole'} |")
        for tn in ("T1", "T2", "T3", "T5"):
            o = p["T"][tn]
            L.append(f"| {tn} | {o['statistic']} | {f(o['value'])} | {o['call']} |")
        L += ["", f"- T3 beside: S196 − SD196 on the packed input {f(p['T']['T3']['arms_on_packed'])}"]
        for ln, d in p["T"]["drops"].items():
            L.append(f"- drop (full − {ln}): S196 {f(d['S196'])}, SD196 {f(d['SD196'])}")
        L.append("")
    L += ["## The early plateau (held-out map CE by epoch; first epoch below 7.0)", "",
          "| run | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 | first < 7.0 | plateau fired | kept save | its CE |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["plateau"].items():
        if "hole" in r:
            L.append(f"| {k} | hole | | | | | | | | |")
            continue
        e = [f"{r['early'][x]:.3f}" if r["early"].get(x) is not None else "" for x in EARLY_STEPS]
        L.append(f"| {k} | " + " | ".join(e) + f" | {r['first_epoch_below'] if r['first_epoch_below'] is not None else 'never'}"
                 f" | {r['fired_epoch']} | {r['selected']} | {r['selected_ce']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
