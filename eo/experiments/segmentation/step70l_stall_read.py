#!/usr/bin/env python
"""A2 Step 7.0l-A's read, the stall rate (docs/plans/a2_segmentation.md, Step 7, "7.0l-A"; the rule pre-registered
2026-11-29 about 17:35, before any of its numbers). `.venv` or any Python 3.8+, CPU, records only.

    python eo/experiments/segmentation/step70l_stall_read.py --sd196 <run s42> <run s43> <run s44> <run s45> <run s46>
    python eo/experiments/segmentation/step70l_stall_read.py --selftest

  stalled   the kept save's held-out map CE >= 7.0 (select41.json)
  read      SD196's stalls over its seeds against the pilot's PASTIS-7 runs at a 4,375-code map (S196's two at this
            recipe, E784's five at the 784 grid), Fisher's exact test, one-sided (SD196 stalls more): "the pilot makes
            this fine-tune start reliably" iff p < 0.05; otherwise "not shown". Beside: each run's first epoch below
            7.0 and kept CE, and the count against S196's two alone.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

RUNS = Path("/data/enric/runs/pretrain/a2_seg")
OUT = Path("/data/enric/reports/a2_seg/step70l/stall")
STALL = 7.0
ALPHA = 0.05
PILOT = {"S196_s42": "p7j196_s42_20261128_141935", "S196_s43": "p7j196_s43_20261128_165455",
         "E784_s42": "p7e784_s42_20261127_004451", "E784_s43": "p7e784_s43_20261127_133608",
         "E784_s44": "p7e784_s44_20261127_221544", "E784_s45": "p7e784_s45_20261127_221544",
         "E784_s46": "p7e784_s46_20261127_221544"}


def fisher_greater(a: int, n1: int, b: int, n2: int) -> float:
    """One-sided Fisher's exact p that group 1 (a of n1) has the higher rate than group 2 (b of n2)."""
    N, K = n1 + n2, a + b
    if K == 0:
        return 1.0
    tot = comb(N, K)
    return sum(comb(n1, x) * comb(n2, K - x) for x in range(a, min(n1, K) + 1)) / tot


def call(p: float) -> str:
    return "the pilot makes this fine-tune start reliably" if p < ALPHA else "not shown"


def row(run: str) -> dict:
    f = RUNS / run / "select41.json"
    s = json.loads(f.read_text())
    ev, spe = s["eval_ce"], s["steps_per_epoch"]
    first = next((int(k) // spe for k, v in ev.items() if int(k) > 0 and v < STALL), None)
    ce = s["selected"]["eval_ce"]
    return {"run": run, "kept": s["selected"]["checkpoint"], "kept_ce": ce, "stalled": bool(ce >= STALL),
            "first_epoch_below": first, "fired_epoch": (s["plateau_stop"].get("fired") or {}).get("epoch"),
            "stopped_step": s["global_step"], "finite": s["health"]["all_finite"]}


def selftest() -> None:
    p3 = fisher_greater(3, 5, 0, 7)
    p2 = fisher_greater(2, 5, 0, 7)
    assert abs(p3 - 10 / 220) < 1e-12 and call(p3) != "not shown", p3          # 3 of 5 against 0 of 7: 0.045
    assert abs(p2 - 10 / 66) < 1e-12 and call(p2) == "not shown", p2           # 2 of 5: 0.152
    assert fisher_greater(0, 5, 0, 7) == 1.0                                    # no stall anywhere
    assert abs(fisher_greater(5, 5, 0, 2) - 1 / 21) < 1e-12 and fisher_greater(4, 5, 0, 2) > ALPHA   # S196's two alone
    print(f"selftest: 3/5 vs 0/7 p = {p3:.4f} ({call(p3)}); 2/5 vs 0/7 p = {p2:.4f} ({call(p2)}); "
          f"against S196's two alone 5/5 p = {fisher_greater(5, 5, 0, 2):.4f}, 4/5 p = {fisher_greater(4, 5, 0, 2):.4f}: pass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd196", nargs="+", help="SD196's runs, seeds 42 to 46 in order")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    selftest()
    if a.selftest:
        return
    sd = {f"SD196_s{42 + i}": row(r) for i, r in enumerate(a.sd196)}
    pi = {k: row(r) for k, r in PILOT.items()}
    n1, s1 = len(sd), sum(r["stalled"] for r in sd.values())
    n2, s2 = len(pi), sum(r["stalled"] for r in pi.values())
    s196 = {k: v for k, v in pi.items() if k.startswith("S196")}
    p = fisher_greater(s1, n1, s2, n2)
    p_s196 = fisher_greater(s1, n1, sum(r["stalled"] for r in s196.values()), len(s196))
    res = {"rule": "A2 plan, Step 7, 7.0l-A (pre-registered 2026-11-29 about 17:35)", "stall_ce": STALL,
           "sd196": sd, "pilot": pi, "sd196_stalls": [s1, n1], "pilot_stalls": [s2, n2], "p_one_sided": p,
           "call": call(p), "beside_against_s196_alone": {"stalls": [sum(r["stalled"] for r in s196.values()),
                                                                    len(s196)], "p_one_sided": p_s196},
           "complete": n1 == 5}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stall.json").write_text(json.dumps(res, indent=1))
    L = ["# A2 Step 7.0l-A's read: the stall rate", "",
         f"**{s1} of {n1} SD196 runs stalled, against {s2} of {n2} pilot runs: one-sided Fisher p = {p:.4f} -> "
         f"{res['call']}**" + ("" if res["complete"] else " (INCOMPLETE: fewer than five SD196 seeds)"), "",
         f"- beside, against S196's two alone: p = {p_s196:.4f}", "",
         "| run | kept save | its CE | stalled | first epoch < 7.0 | plateau fired | finite |", "|---|---|---|---|---|---|---|"]
    for k, r in {**sd, **pi}.items():
        L.append(f"| {k} ({r['run']}) | {r['kept']} | {r['kept_ce']:.3f} | {r['stalled']} | "
                 f"{r['first_epoch_below'] if r['first_epoch_below'] is not None else 'never'} | {r['fired_epoch']} | {r['finite']} |")
    (out / "stall.md").write_text("\n".join(L) + "\n")
    print((out / "stall.md").read_text())


if __name__ == "__main__":
    main()
