#!/usr/bin/env python
"""MoR claims (2026-12-15), experiment 0: paired intervals for the val cell's parity claims, from stored arrays.

The 1 + 9 + 1 val cell (10 epochs of val_clean, 3,300 steps). A10cR5 (11 unique layers, random depth 1-5 passes,
on average 29 layer applications a token, as B10c's 29 layers) forced to depth d at evaluation, against the 29-layer
vanilla B10c and the 11-layer vanilla B10c-11L; and the routed MoR runs (A10c, A10c-s2, A10cR) against B10c.
E1 = CE over every body token of the 4,416 held-out rows (eval_checkpoint.py's main pass, tokens_router.npz), and
over image tokens alone; top-1 beside. Paired per token, 95% bootstrap over rows (2,000 draws, a0_read's weights).

Checks, each refusing the reading: one card and one precision for both sides (metrics.json); the same sequences
(rows, labels, label and input modalities); CONTROL: B10 on the original tokens must fail that check; a run paired
with itself reads 0 [0, 0]; E1 from the tokens equals metrics.json to 2e-3.

    .venv/bin/python eo/experiments/routing/claims_parity_read.py [--s43]
Writes /data/enric/reports/mor_claims/parity_val/read.{json,txt}. Runs in `.venv` (numpy only).

--s43 (experiment 2, 2026-12-17): the seed-43 runs A10cR5-s2 (a10cr5s2_force{d}) and B10c-s2 (b10cs2) paired against each
other, the seed gaps (b10cs2 - b10c, a10cr5s2_force{2,3} - a10cr5_force{2,3}) and the cross-seed pairs against b10c and
b10c11; CONTROL m3ctl_a10cr5_force3 (seed 42's A10cR5 at depth 3, rescored in the same job) must read
a10cr5_force3's E1 to 1e-6 and pair with it to 0. Writes parity_val/s43/read.{json,txt}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eo.experiments.base import a0_read as a0  # noqa: E402

OUT = Path("/data/enric/reports/mor_claims/parity_val")
CKS = ("checkpoint-1980", "checkpoint-3300")
PAIRS = [(f"a10cr5_force{d}", v) for v in ("b10c", "b10c11") for d in (1, 2, 3, 5)] + [
    ("a10c", "b10c"), ("a10cs2", "b10c"), ("a10cr", "b10c"), ("a10cr", "b10c11"), ("b10c", "b10c11")]
PAIRS43 = ([(f"a10cr5s2_force{d}", "b10cs2") for d in (1, 2, 3, 5)]
           + [("b10cs2", "b10c"), ("a10cr5s2_force3", "a10cr5_force3"), ("a10cr5s2_force2", "a10cr5_force2")]
           + [(f"a10cr5s2_force{d}", v) for v in ("b10c", "b10c11") for d in (1, 2, 3, 5)]
           + [("m3ctl_a10cr5_force3", "a10cr5_force3")])
NAMES = ["all", "image"]


def card(d):
    m = json.loads((d / "metrics.json").read_text())
    assert m.get("token_set", "clean") == "clean" and m.get("n_eval_rows", 4416) == 4416, d
    return m["gpu"], m.get("precision", "fp16"), m["modes"]["router"]["ce_all_body_tokens"]


def main() -> int:
    s43 = "--s43" in sys.argv[1:]
    pairs, out = (PAIRS43, OUT / "s43") if s43 else (PAIRS, OUT)
    doc, lines = {"pairs": {}}, [__doc__.split("\n\n")[1].strip(), ""]
    fmt = lambda p: f"{p['diff']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]"  # noqa: E731
    for ck in CKS:
        lines.append(f"{ck}:")
        cache = {}
        for l, r in pairs:
            ld, rd = a0.AE / l / ck, a0.AE / r / ck
            if not (ld / "tokens_router.npz").exists() or not (rd / "tokens_router.npz").exists():
                lines.append(f"  {l} - {r}: no tokens at {ck}"); continue
            (gl, pl, el), (gr, pr, er) = card(ld), card(rd)
            if (gl, pl) != (gr, pr):
                raise SystemExit(f"{ld} vs {rd}: {gl} {pl} against {gr} {pr}: not one card at one precision")
            ok, why = a0.same_sequences(ld, rd)
            if not ok:
                raise SystemExit(f"{ld} vs {rd}: {why}")
            c_ok, c_why = a0.same_sequences(a0.CONTROL, rd)
            if c_ok:
                raise SystemExit(f"CONTROL PASSED ({a0.CONTROL} vs {rd}): the sequence check is blind")
            for t in (l, r):
                if t not in cache:
                    cache[t] = a0.per_row(a0.tokens(a0.AE / t / ck), NAMES)
            rl, rr = cache[l], cache[r]
            s = a0.paired(rr["all"], rr["all"])
            if s["diff"] or s["lo"] or s["hi"]:
                raise SystemExit(f"self-pair of {r} reads {s}")
            for t, e in ((l, el), (r, er)):
                if abs(a0.mean(cache[t]["all"]) - e) > 2e-3:
                    raise SystemExit(f"{t}: E1 from tokens {a0.mean(cache[t]['all']):.6f} vs metrics {e:.6f}")
            res = {"card": gl, "precision": pl, "pairing": why, "control": c_why,
                   "e1": {"l": a0.mean(rl["all"]), "r": a0.mean(rr["all"])},
                   "all": a0.paired(rl["all"], rr["all"]), "image": a0.paired(rl["image"], rr["image"]),
                   # top-1 of l minus top-1 of r, in percentage points (higher is better for l)
                   "top1_pp": {k: v * 100 for k, v in a0.paired(rl["all"], rr["all"], "top1").items()
                               if k != "rows"}}
            if l.startswith("m3ctl_"):
                if abs(res["e1"]["l"] - res["e1"]["r"]) > 1e-6 or abs(res["all"]["diff"]) > 1e-6:
                    raise SystemExit(f"CONTROL FAILED: {l} {res['e1']['l']:.9f} vs {r} {res['e1']['r']:.9f}")
                res["control_ok"] = True
            doc["pairs"][f"{ck}|{l}-{r}"] = res
            lines.append(f"  {l:15s} - {r:7s} E1 {res['e1']['l']:.4f} - {res['e1']['r']:.4f} = {fmt(res['all'])}; "
                         f"image {fmt(res['image'])}; top-1 {fmt(res['top1_pp'])} pp  ({gl.replace('NVIDIA ', '')} {pl})")
        lines.append("")
    lines.append("Every pair: same sequences (control B10 on the original tokens fails), self-pair 0, E1 = metrics.json.")
    if s43:
        if not any(k.startswith("checkpoint-3300|m3ctl_") for k in doc["pairs"]):
            raise SystemExit("CONTROL MISSING: m3ctl_a10cr5_force3 at checkpoint-3300 was not read")
        lines.append("CONTROL: m3ctl_a10cr5_force3 reproduces a10cr5_force3 (E1 and pairing to 1e-6).")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(doc, indent=1))
    (out / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
