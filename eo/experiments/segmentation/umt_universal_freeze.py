#!/usr/bin/env python
"""A2 universal map tokenizer (docs/plans/a2_universal_map_tokenizer.md, "R", pre-registered 2026-11-29): freeze
b224_4375_long again, under band `universal`, as A2's map tokenizer for every map task (`a2seg`; no GPU).

It calls step1_O_shortlist's own collect(), attach_rescores() and freeze(), exactly as step70j_freeze froze the same
candidate under band `diag`: the weights, the loader module and eo/maps/*.py are copied read-only to
/data/enric/reports/a2_seg/step1/frozen/universal_B_b224_4375_long/ with SHA256SUMS and record.json. The diag record
stays as it is (freeze() refuses an existing directory; a frozen record is never overwritten).

Checked before copying: 196 tokens, 4,375 codes, 14 x 14, FSQ 7-5-5-5-5, input 224, the nearest rule, and the weights'
sha256 equal to the diag record's, the weights every 196 x 4,375 result read. The record gains `passes`,
`bar_exception` (rule 1.3's LULC bar, which it fails, dropped for this tokenizer by the decision), `decision` and
`same_weights_as`. Arm b4375_224 (eo/data/map_vocab.py) keeps serving these weights; frozen.UNIVERSAL names the record.

    python -m eo.experiments.segmentation.umt_universal_freeze
"""
from __future__ import annotations

import json
import stat

from eo.experiments.segmentation import step1_O_shortlist as O

NAME, BAND = "B:b224_4375_long", "universal"
DIAG = O.ROOT / "frozen" / "diag_B_b224_4375_long"
WANT = {"tokens": 196, "n_codes": 4_375, "grid": [14, 14], "input_size": 224, "fsq_levels": [7, 5, 5, 5, 5]}
DECISION = {
    "by": "Enric", "date": "2026-11-29", "answer": "Yes, re-freeze",
    "means": "A2's map tokenizer for every map task, replacing Step 4.0's aligned pick (aligned_B_b224_64000_long); "
             "rule 1.3's LULC bar dropped for it; PASTIS-7 on it too (the 784 map stays an ablation arm)",
    "evidence": {"G1": "/data/enric/reports/a2_seg/umt/g1/read.json", "G2": "/data/enric/reports/a2_seg/umt/g2/read.json"},
    "plan": "A2 universal map tokenizer plan, STOP, G and R",
}


def diag_weights_sha() -> str:
    w = [ln.split() for ln in (DIAG / "SHA256SUMS").read_text().splitlines() if ln.split()[1].startswith("weights/")]
    if len(w) != 1:
        raise SystemExit(f"{DIAG}: {len(w)} weight files in SHA256SUMS, expected 1")
    return w[0][0]


def main() -> None:
    rows = O.collect()
    O.attach_rescores(rows)
    r = {x["name"]: x for x in rows}.get(NAME)
    if r is None:
        raise SystemExit(f"{NAME}: not among Step 1's read candidates")
    tok = r["tokenizer"]
    got = {"tokens": r["tokens"], "n_codes": r["n_codes"], "grid": list(tok.get("grid") or []),
           "input_size": tok.get("input_size"), "fsq_levels": list(tok.get("fsq_levels") or [])}
    if got != WANT or r["rule"] != {"rule": "nearest"}:
        raise SystemExit(f"{NAME}: {got}, rule {r['rule']}: not {WANT} with the nearest rule")
    want_sha = diag_weights_sha()
    if tok["sha256"]["weights"] != want_sha:
        raise SystemExit(f"{NAME}: weights {tok['sha256']['weights']} != the diag record's {want_sha}")
    rec = O.freeze(r, BAND)
    d = O.ROOT / "frozen" / f"{BAND}_{NAME.replace(':', '_')}"
    rec["passes"] = bool(r["passes"])
    rec["bar_exception"] = {
        "rule": "A2 universal map tokenizer plan, R (2026-11-29): frozen as A2's map tokenizer for every map task by "
                "the decision, although it fails rule 1.3's LULC bar; no Paper A row reads LULC through it",
        "bar": O.BAR, "ceilings": rec["ceilings"],
        "passes_per_set": {k: bool(rec["ceilings"][k] >= O.BAR[k]) for k in O.DATASETS}, "passes": bool(r["passes"])}
    rec["decision"] = DECISION
    rec["same_weights_as"] = {"record": DIAG.name, "arm": "b4375_224", "weights_sha256": want_sha}
    p = d / "record.json"
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"frozen": NAME, "dir": str(d), "band": rec["band"], "ceilings": rec["ceilings"],
                      "passes": rec["passes"], "weights_sha256": want_sha, "loader_frozen": rec["loader_frozen"],
                      "files": len(rec["frozen_files_sha256"])}, indent=1), flush=True)


if __name__ == "__main__":
    main()
