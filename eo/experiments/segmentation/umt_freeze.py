#!/usr/bin/env python
"""A2 universal map tokenizer (docs/plans/a2_universal_map_tokenizer.md, U1-U2, pre-registered 2026-11-28): freeze a
196-token diagnostic tokenizer (`a2seg`; no GPU) exactly as Step 1 froze its shortlist and 7.0j froze b224_4375_long:
step1_O_shortlist's own collect(), attach_rescores() and freeze(), under band `diag`, whether or not the candidate passes
rule 1.3's bar. A frozen record is never overwritten (freeze() refuses an existing directory).

    python -m eo.experiments.segmentation.umt_freeze B:b224_15360_long     # U2b's tokenizer
    python -m eo.experiments.segmentation.umt_freeze B:b224_1000_long      # U2d's, once trained and read
"""
from __future__ import annotations

import json
import stat
import sys

from eo.experiments.segmentation import step1_O_shortlist as O

BAND = "diag"
WANT = {"B:b224_15360_long": {"tokens": 196, "n_codes": 15_360, "grid": [14, 14], "input_size": 224,
                              "fsq_levels": [8, 8, 8, 6, 5]},
        "B:b224_1000_long": {"tokens": 196, "n_codes": 1_000, "grid": [14, 14], "input_size": 224,
                             "fsq_levels": [8, 5, 5, 5]}}


def main():
    name = sys.argv[1]
    if name not in WANT:
        raise SystemExit(f"this plan freezes {sorted(WANT)} only, not {name}")
    rows = O.collect()
    O.attach_rescores(rows)
    r = {x["name"]: x for x in rows}.get(name)
    if r is None:
        raise SystemExit(f"{name}: not among Step 1's read candidates")
    tok = r["tokenizer"]
    got = {"tokens": r["tokens"], "n_codes": r["n_codes"], "grid": list(tok.get("grid") or []),
           "input_size": tok.get("input_size"), "fsq_levels": list(tok.get("fsq_levels") or [])}
    if got != WANT[name]:
        raise SystemExit(f"{name}: {got}, not the pre-registered {WANT[name]}")
    rec = O.freeze(r, BAND)
    d = O.ROOT / "frozen" / f"{BAND}_{name.replace(':', '_')}"
    rec["passes"] = bool(r["passes"])
    rec["bar_exception"] = {
        "rule": "A2 universal map tokenizer plan, U1-U2 (pre-registered 2026-11-28): a diagnostic arm of the codebook "
                "curve at 196 tokens, frozen whether or not it passes rule 1.3's bar, under band 'diag'; never A2's pick "
                "by rule 1.3 without a new decision",
        "bar": O.BAR, "ceilings": rec["ceilings"],
        "passes_per_set": {k: bool(rec["ceilings"][k] >= O.BAR[k]) for k in O.DATASETS}, "passes": bool(r["passes"])}
    p = d / "record.json"
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"frozen": name, "dir": str(d), "tokens": rec["tokens"], "n_codes": rec["n_codes"],
                      "grid": rec["grid"], "rule": rec["rule"], "ceilings": rec["ceilings"], "passes": rec["passes"],
                      "loader_frozen": rec["loader_frozen"], "files": len(rec["frozen_files_sha256"])}, indent=1))


if __name__ == "__main__":
    main()
