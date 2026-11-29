#!/usr/bin/env python
"""A2 Step 7.0j (docs/plans/a2_segmentation.md, Step 7, "7.0j", pre-registered 2026-11-28): freeze the diagnostic map
tokenizer b224_4375_long (`a2seg`; no GPU), exactly as Step 1 froze its shortlist. It calls step1_O_shortlist's own
collect(), attach_rescores() and freeze(), so the candidate's weights, its loader module and eo/maps/*.py are copied
read-only to /data/enric/reports/a2_seg/step1/frozen/diag_B_b224_4375_long/ with SHA256SUMS and record.json.

The pre-registered bar exception: this arm is frozen WHETHER OR NOT it passes rule 1.3's bar, under its own band name
`diag`, so it can never be mistaken for a Step 1 pick. The record gains `bar_exception` (the rule's reading: passes or
not, per read set) and `passes`. A frozen record is never overwritten (freeze() refuses an existing directory).

    python -m eo.experiments.segmentation.step70j_freeze [B:b224_4375_long]
"""
from __future__ import annotations

import json
import stat
import sys

from eo.experiments.segmentation import step1_O_shortlist as O

CANDIDATE = "B:b224_4375_long"
BAND = "diag"
WANT = {"tokens": 196, "n_codes": 4_375, "grid": [14, 14], "input_size": 224, "fsq_levels": [7, 5, 5, 5, 5]}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else CANDIDATE
    if name != CANDIDATE:
        raise SystemExit(f"7.0j freezes {CANDIDATE} only, not {name}")
    rows = O.collect()
    O.attach_rescores(rows)
    r = {x["name"]: x for x in rows}.get(name)
    if r is None:
        raise SystemExit(f"{name}: not among Step 1's read candidates (B/rcp/b224_4375_long/read_best.json)")
    tok = r["tokenizer"]
    got = {"tokens": r["tokens"], "n_codes": r["n_codes"], "grid": list(tok.get("grid") or []),
           "input_size": tok.get("input_size"), "fsq_levels": list(tok.get("fsq_levels") or [])}
    if got != WANT:
        raise SystemExit(f"{name}: {got}, not the pre-registered {WANT}")
    rec = O.freeze(r, BAND)
    d = O.ROOT / "frozen" / f"{BAND}_{name.replace(':', '_')}"
    rec["passes"] = bool(r["passes"])
    rec["bar_exception"] = {
        "rule": "A2 plan Step 7.0j (pre-registered 2026-11-28): a diagnostic arm, frozen whether or not it passes "
                "rule 1.3's bar, under band 'diag'; never A2's pick by rule 1.3 without a new decision",
        "bar": O.BAR, "ceilings": rec["ceilings"],
        "passes_per_set": {k: bool(rec["ceilings"][k] >= O.BAR[k]) for k in O.DATASETS}, "passes": bool(r["passes"])}
    # record.json was written read-only by freeze(); add the exception, then make it read-only again. SHA256SUMS lists
    # the weights and the code, not record.json (as every frozen record).
    p = d / "record.json"
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"frozen": name, "dir": str(d), "tokens": rec["tokens"], "n_codes": rec["n_codes"],
                      "grid": rec["grid"], "rule": rec["rule"], "ceilings": rec["ceilings"], "passes": rec["passes"],
                      "loader_frozen": rec["loader_frozen"], "files": len(rec["frozen_files_sha256"])}, indent=1))


if __name__ == "__main__":
    main()
