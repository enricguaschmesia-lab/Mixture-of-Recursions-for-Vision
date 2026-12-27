#!/usr/bin/env python
"""Paper C, C16.G read again with three samples a network (27 Dec; the rule: the C16 plan, "C16.G with three samples a
network", written by the Paper C orchestrator at 09:05 before any of the new samples is scored but one).

Why: M1' and E-half (seeds 42, 43, 44) were all drawn at sample 0, so with the same random numbers, while TerraMind-B
from tokens and the base are means over samples 0, 1 and 2.

What it reads: a network's error on a scene is the mean of its errors with samples 0, 1 and 2; a version is the mean of
its three networks (the check over the three networks stays over networks). TerraMind-B and the base keep their three
stored samples. Everything else is C16.G's, unchanged, through onemodel_gen.py's own functions (load_scores, read_core,
the sentences), which this file only imports.

What it decides: M1' and E-half against TerraMind-B over the nine tasks, replacing the stored sentences. Beside: each
against the base and E-half against M1' over the counting tasks; where a verdict word changes, both readings are given.

Commands (.venv or mor, CPU):
    read      refuses unless all twelve new conditions (six networks, samples 1 and 2) are scored on every pair
    control   with sample 0 only, the restructured path must give back the stored read.json exactly (every number,
              verdict and sentence of the five comparisons); a planted control (one network's sample swapped) must differ
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import onemodel_gen as OG  # noqa: E402

VERSIONS = ("m1", "eh")
SEEDS = (42, 43, 44)
NEW = [f"{r}_s{s}_k{k}" for k in (1, 2) for s in SEEDS for r in VERSIONS]          # the twelve new conditions
KEYS = ("m1_vs_tmtok", "eh_vs_tmtok", "m1_vs_base", "eh_vs_base", "eh_vs_m1")
DECIDES, BESIDE = ("m1_vs_tmtok", "eh_vs_tmtok"), ("m1_vs_base", "eh_vs_base", "eh_vs_m1")


def networks(samples: tuple) -> dict:
    """{version: {seed: [conditions]}} for the given sample indices."""
    return {r: {s: [f"{r}_s{s}_k{k}" for k in samples] for s in SEEDS} for r in VERSIONS}


def load(samples: tuple, swap: bool = False) -> dict:
    """C16.G's load_scores, then each of our networks' per-location errors as the mean over its samples; the version
    is the mean of its three networks. `swap` (the planted control): seed 44's sample 0 replaced by seed 43's."""
    nets = networks(samples)
    groups = {g: ms for g, ms in OG.GROUPS.items() if g not in VERSIONS}
    for r in VERSIONS:
        for s, cs in nets[r].items():
            groups[f"{r}_s{s}"] = cs
    S = OG.load_scores([], groups)
    for p, T in S.items():
        for r in VERSIONS:
            mem = []
            for s in SEEDS:
                g = f"{r}_s{s}"
                if T["have"].get(g) != nets[r][s]:
                    raise SystemExit(f"{p}: {g} has {T['have'].get(g)}, needs {nets[r][s]}")
                mem.append(np.mean(T["members"][g], axis=0))
            if swap and r == "m1":
                mem[2] = mem[1].copy()
            T["members"][r], T["g"][r] = mem, np.mean(mem, axis=0)
    return S


def missing() -> list:
    return [f"{c}/{p}" for c in NEW for p in OG.PAIRS if not (OG.OUT / "score" / c / f"{p}.npy").exists()]


def strip(res: dict) -> dict:
    return {k: res[k] for k in KEYS if k in res}


def cmd_control(a) -> int:
    stored = json.loads((OG.OUT / "read.json").read_text())
    here = strip(OG.read_core(load((0,))))
    same = json.dumps(here, sort_keys=True) == json.dumps(strip(stored), sort_keys=True)
    planted = strip(OG.read_core(load((0,), swap=True)))
    differs = json.dumps(planted, sort_keys=True) != json.dumps(strip(stored), sort_keys=True)
    res = {"ok": bool(same and differs), "sample 0 only gives back the stored read exactly": same,
           "control: seed 44's sample 0 replaced by seed 43's differs": differs,
           "stored_read_code": stored["code_sha256"], "code_sha256": OG.sha(HERE), "made": OG.now()}
    if not same:
        res["first difference"] = next((k for k in KEYS if json.dumps(here.get(k), sort_keys=True)
                                        != json.dumps(stored.get(k), sort_keys=True)), None)
    OG.dump(OG.OUT / "read_three_control.json", res)
    print(res)
    return 0 if res["ok"] else 1


def cmd_read(a) -> int:
    miss = missing()
    if miss:
        raise SystemExit(f"refused: {len(miss)} of {len(NEW) * len(OG.PAIRS)} new score files missing (first: {miss[0]})")
    stored = json.loads((OG.OUT / "read.json").read_text())
    res = OG.read_core(load((0, 1, 2)))
    out = {"rule": "C16 plan, 'C16.G with three samples a network' (orchestrator, 27 Dec 09:05)", "samples": [0, 1, 2],
           "decides": {}, "beside": {}, "counting": res["counting"], "not_counting": res["not_counting"]}
    for k in DECIDES:
        out["decides"][k] = res[k]
    for k in BESIDE:
        c = dict(res[k])
        old = stored[k]["mean"]["verdict"]
        c["stored_verdict"] = old
        c["verdict_changed"] = c["mean"]["verdict"] != old
        if c["verdict_changed"]:
            c["both_readings"] = (f"With one sample a network (sample 0): {stored[k].get('sentence', old)} "
                                  f"With three samples a network: {c.get('sentence', c['mean']['verdict'])}")
        out["beside"][k] = c
    out.update(stored_read_code=stored["code_sha256"], code_sha256=OG.sha(HERE), made=OG.now())
    OG.dump(OG.OUT / "read_three.json", out)
    for k in DECIDES:
        print(f"[{k}] {out['decides'][k]['sentence']}")
    for k in BESIDE:
        b = out["beside"][k]
        print(f"[{k}] {b.get('both_readings') or b.get('sentence') or b['mean']['verdict']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("read"); sp.add_parser("control")
    a = ap.parse_args()
    return {"read": cmd_read, "control": cmd_control}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
