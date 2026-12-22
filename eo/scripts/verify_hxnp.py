#!/usr/bin/env python
"""Gate for the no-price follow-up HXNP (Paper C MoR analyses plan 6.1.4.10, 2026-12-22): eo_mor_mx/hxnp_mx(_s43) = HX0
(hx0_mx) with the compute price held at exactly 0 (mor.token.compute.gain 0 and proportional 0, a fixed price at
price_init 0; eo/train/compute_target.py). `.venv`, CPU. Every check ships with a deliberately broken control that must
fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_hxnp.py --out <dir>/gate.json [--only NP1,NP2]
    (NP3 needs the CPU smokes hx_smoke_hxnp and hx_smoke_hx0np under SMOKES, made by
     /data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hx/make_smoke.sh with ARMS="hxnp=hxnp_mx hx0np=hx0_mx:mor.token.compute.deadband=0.0";
     hx0np's dead band is 0 so that its controller must move off 0 within two updates: at the smoke's hard means,
     2.02-2.03, inside hx0_mx's 0.05 band, its price would stay 0 too and the control could not fail)

  NP1 The configs. hxnp_mx differs from hx0_mx in exactly mor.token.compute.gain and .proportional (both 0.0);
      hxnp_mx_s43 differs from hxnp_mx in exactly seed (43) and thread1.replay.record (null), as hx_mx_s43 from hx_mx;
      warm_start's config check accepts both against their R source (r_mx, r_mx_s43).
                                     | the same diff reader on hx_mx against hx0_mx finds the honest rate (it reads a diff)
  NP2 The price never moves. read_block accepts the block; from price_init 0, 2,000 updates of random gaps (soft and hard
      means 1.0-3.0) leave the price exactly 0.0 at every step.
                                     | hx0_mx's block on the same gaps moves the price; gain 0 with proportional 0.01
                                     | and a negative gain are refused
  NP3 The smoke. hxnp_mx's 2-update CPU smoke: every depth-shares line's ct.price and ct.next are exactly 0.0, its
      compute_target.json files hold gain 0, proportional 0 and price_next 0; hx0_mx's smoke from the same data: update 1
      trains under the same price 0 (hx0np at dead band 0, as the control needs), so checkpoint-1's tensors are equal.
                                     | hx0np's smoke lines (hx0_mx at dead band 0): ct.next is nonzero (its controller
                                     | moves); the check's own test on them fails
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

import verify_router_dense as RD          # noqa: E402  (record, RESULTS)

ARM, ARM43, HX0, HX = "eo_mor_mx/hxnp_mx", "eo_mor_mx/hxnp_mx_s43", "eo_mor_mx/hx0_mx", "eo_mor_mx/hx_mx"
SMOKES = Path("/data/enric/runs/pretrain/mor_router_inputs/mor-warmup")
record, RESULTS = RD.record, RD.RESULTS


def compose(name):
    from eo.train import warm_start as WS
    return WS.compose(name)


def diff(a, b) -> dict:
    from eo.train import warm_start as WS
    fa, fb = WS._flat(a), WS._flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(WS.config_diff(a, b))}


def np1():
    from eo.train import warm_start as WS
    c_np, c_43, c_h0, c_hx = compose(ARM), compose(ARM43), compose(HX0), compose(HX)
    d1, d2 = diff(c_h0, c_np), diff(c_np, c_43)
    ok1 = set(d1) == {"mor.token.compute.gain", "mor.token.compute.proportional"} and all(v[1] == 0.0 for v in d1.values())
    ok2 = set(d2) == {"seed", "thread1.replay.record"} and d2["seed"][1] == 43 and d2["thread1.replay.record"][1] is None
    ws = {}
    for src, tgt in (("eo_mor_mx/r_mx", ARM), ("eo_mor_mx/r_mx_s43", ARM43)):
        try:
            ws[tgt] = {"ok": True, "allowed_diff": sorted(WS.check_configs(compose(src), compose(tgt)).get("diff", []))}
        except Exception as e:  # noqa: BLE001
            ws[tgt] = {"ok": False, "error": repr(e)}
    ok3 = all(v["ok"] for v in ws.values())
    record("NP1_configs", ok1 and ok2 and ok3, {"hx0_to_hxnp": d1, "hxnp_to_s43": d2, "warm_start_check": ws})
    dc = diff(c_h0, c_hx)
    record("NP1_configs", set(dc) == {"mor.token.compute.gain", "mor.token.compute.proportional"},
           {"hx0_to_hx_diff": dc}, control=True)


def np2():
    from eo.train import compute_target as CT
    blk = CT.read_block(compose(ARM))
    rng = np.random.default_rng(20261222)
    meas = rng.uniform(1.0, 3.0, 2000)
    st, prices = CT.initial_state(blk), []
    for m in meas:
        prices.append(CT.price(blk, st))
        st = CT.step(blk, st, float(m))
    prices.append(CT.price(blk, st))
    ok = all(p == 0.0 for p in prices) and blk["gain"] == 0.0 and blk["proportional"] == 0.0 and blk["price_init"] == 0.0
    record("NP2_price_never_moves", ok, {"block": blk, "updates": len(meas), "max_abs_price": max(abs(p) for p in prices)})
    b0 = CT.read_block(compose(HX0))
    st0, mv = CT.initial_state(b0), 0.0
    for m in meas:
        st0 = CT.step(b0, st0, float(m))
        mv = max(mv, abs(CT.price(b0, st0)))
    record("NP2_price_never_moves", mv == 0.0, {"hx0_max_abs_price": mv}, control=True)
    refused = {}
    for nm, ov in (("gain0_prop0.01", {"gain": 0.0, "proportional": 0.01}), ("gain_negative", {"gain": -0.001})):
        c = compose(ARM)
        for k, v in ov.items():
            c.mor.token.compute[k] = v
        try:
            CT.read_block(c)
            refused[nm] = False
        except ValueError:
            refused[nm] = True
    record("NP2_price_never_moves", not all(refused.values()), {"refused": refused}, control=True)


def lines(smoke):
    p = SMOKES / smoke / "depth_shares.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip() and "step" in json.loads(x)]


def np3():
    try:
        ln, l0 = lines("hx_smoke_hxnp"), lines("hx_smoke_hx0np")
    except FileNotFoundError as e:
        record("NP3_smoke", False, {"missing": str(e)})
        return
    cts = [x.get("ct") for x in ln]
    ok_lines = len(cts) == 2 and all(c is not None and c["price"] == 0.0 and c["next"] == 0.0 for c in cts)
    files = {}
    for ck in sorted((SMOKES / "hx_smoke_hxnp").glob("checkpoint-*/compute_target.json")):
        j = json.loads(ck.read_text())
        files[ck.parent.name] = {k: j.get(k) for k in ("gain", "proportional", "price_init", "price_next", "global_step")}
    ok_files = len(files) == 2 and all(v["gain"] == 0.0 and v["proportional"] == 0.0 and v["price_next"] == 0.0
                                       for v in files.values())
    a = torch.load(SMOKES / "hx_smoke_hxnp" / "checkpoint-1" / "pytorch_model.bin", map_location="cpu")
    b = torch.load(SMOKES / "hx_smoke_hx0np" / "checkpoint-1" / "pytorch_model.bin", map_location="cpu")
    eq1 = set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    record("NP3_smoke", ok_lines and ok_files and eq1,
           {"ct": cts, "files": files, "checkpoint1_equal_hx0": eq1})
    c0 = [x.get("ct") for x in l0]
    record("NP3_smoke", all(c is not None and c["next"] == 0.0 for c in c0), {"hx0_ct": c0}, control=True)


CHECKS = {"NP1": np1, "NP2": np2, "NP3": np3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import verify_mor_mx as V
    V._env()
    for c in [c for c in a.only.split(",") if c] or list(CHECKS):
        CHECKS[c]()
    main_ok = all(r["ok"] for r in RESULTS if not r["control"])
    ctl_fail = all(not r["ok"] for r in RESULTS if r["control"])
    doc = {"arm": ARM, "checks": RESULTS, "pass": bool(main_ok and ctl_fail), "every_control_fails": bool(ctl_fail),
           "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO), text=True).strip())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for r in RESULTS:
        print(("CONTROL " if r["control"] else "CHECK   ") + ("ok   " if r["ok"] else "FAIL ") + r["check"])
    print(f"GATE {'PASS' if doc['pass'] else 'FAIL'}: {sum(r['ok'] for r in RESULTS if not r['control'])}/"
          f"{sum(1 for r in RESULTS if not r['control'])} checks, controls all fail: {ctl_fail}")


if __name__ == "__main__":
    main()
