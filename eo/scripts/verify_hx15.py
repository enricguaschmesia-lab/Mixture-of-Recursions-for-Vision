#!/usr/bin/env python
"""Gate for L15 (Paper C MoR analyses, 2026-12-22): eo_mor_mx/hx15_mx(_s43) = HX with the compute target at 1.5 passes.
`.venv`, CPU. Every check has a control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_hx15.py --out <json>

  LT1  The configs. hx15_mx differs from hx_mx in mor.token.compute.target alone (2.0 -> 1.5); hx15_mx_s43 from hx15_mx in
       seed and the replay record alone; the warm start accepts both from r_mx, r_mx_s43
                                          | a stray second key; the other seed's source is refused
  LT2  The controller aims at 1.5. With hx15_mx's own block a hard mean of 1.5 leaves the price where it is, one pass
       everywhere (1.0) lowers it and two passes everywhere (2.0) raises it, so neither uniform depth is a rest point
                                          | hx_mx's block: two passes everywhere is its rest point
  LT3  The budget covers the main cell. Every image modality, BEN and the three map tasks are body classes in every stream
                                          | the same list with S1GRD left out
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
RESULTS: list = []


def record(name, ok, detail, control=False):
    RESULTS.append({"check": name, "ok": bool(ok), "control": control, "detail": detail})
    word = ("fails as it must" if not ok else "DID NOT FAIL") if control else ("PASS" if ok else "FAIL")
    print(f"{'CONTROL ' if control else ''}{word} {name}: {json.dumps(detail, default=str)[:300]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from eo.routing import mx_classes as MX
    from eo.train import compute_target as CT
    from eo.train import warm_start as WS
    P = "eo_mor_mx/"
    C = {n: WS.compose(P + n) for n in ("r_mx", "r_mx_s43", "hx_mx", "hx_mx_s43", "hx15_mx", "hx15_mx_s43")}

    def diff(x, y):
        fx, fy = WS._flat(x), WS._flat(y)
        return {k: [fx.get(k), fy.get(k)] for k in sorted(WS.config_diff(x, y))}

    def accepts(s, t):
        try:
            WS.check_configs(s, t)
            return True
        except ValueError:
            return False
    want = {"mor.token.compute.target": [2.0, 1.5]}
    for s, h, t in (("r_mx", "hx_mx", "hx15_mx"), ("r_mx_s43", "hx_mx_s43", "hx15_mx_s43")):
        d = diff(C[h], C[t])
        record(f"LT1_{t}", d == want and accepts(C[s], C[t]), {"from " + h: d})
    d = diff(C["hx15_mx"], C["hx15_mx_s43"])
    record("LT1_seed_pair", d == diff(C["hx_mx"], C["hx_mx_s43"]) and set(d) == {"seed", "thread1.replay.record"}, d)
    record("LT1_stray_key", diff(C["hx_mx"], WS.compose(P + "hx15_mx", ["mor.token.compute.gain=0.002"])) == want, {}, control=True)
    record("LT1_other_seed_source", accepts(C["r_mx"], C["hx15_mx_s43"]), {}, control=True)

    def moves(cfg):
        b = CT.read_block(cfg)
        return {m: CT.price(b, CT.step(b, CT.initial_state(b), m)) for m in (1.0, 1.5, 2.0)}

    def aims(m):
        return m[1.0] < 0 and m[1.5] == 0 and m[2.0] > 0
    for t in ("hx15_mx", "hx15_mx_s43"):
        record(f"LT2_{t}", aims(moves(C[t])), {"price after one update at a mean of": moves(C[t])})
    record("LT2_hx_mx", aims(moves(C["hx_mx"])), moves(C["hx_mx"]), control=True)
    names = [f"{s}/{c}" for s in MX.STREAMS for c in MX.CLASSES]
    need = {"S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "BEN", "MAP_PASTIS", "MAP_CLOUDSEN12", "MAP_KUROSIWO"}

    def covers(body):
        return all(b == (n.split("/", 1)[1] in need) for n, b in zip(names, body))
    body = CT.body_classes(names)
    record("LT3_body", covers(body), {"body classes": sorted({n.split("/", 1)[1] for n, b in zip(names, body) if b})})
    record("LT3_without_S1GRD", covers([b and not n.endswith("/S1GRD") for n, b in zip(names, body)]), {}, control=True)
    ok = all(r["ok"] != r["control"] for r in RESULTS)
    git = lambda *x: subprocess.run(["git", *x], cwd=str(REPO), capture_output=True, text=True).stdout.strip()  # noqa: E731
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"pass": ok, "head": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain", "-uall").split("\n"),
                                 "checks": RESULTS}, indent=1, default=str) + "\n")
    print("GATE", "PASS" if ok else "FAIL", f"{sum(not r['control'] for r in RESULTS)} checks, {sum(r['control'] for r in RESULTS)} controls")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
