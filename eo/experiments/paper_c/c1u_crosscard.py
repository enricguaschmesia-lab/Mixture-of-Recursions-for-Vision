#!/usr/bin/env python
"""Paper C Thread 1, C1.U, U0: do the LULC map tokens written on Kuma's L40S equal the workstation's encoding of the
same maps? (`a2seg` env, CPU only: C1.U uses no workstation GPU.)

The artifact (eo/scripts/tokenize_train_lulc_maps.py, run on Kuma and copied back) is checked on its own card by
step26_verify.py (A, B, C). This read is the cross-card one: sampled rows of each done shard, re-read from their tars
on the workstation and encoded through the harness's own path (step26_verify.harness_codes) on the CPU in fp32, against
the artifact's codes.

Rule (written 10 Dec 2026, before any number): PASS if at least 99.9% of the sampled codes are equal (CLAUDE.md:
tokens flip across cards only at FSQ bin boundaries, about 1 in 10^4), and the control, the CPU codes against the
artifact one row off, agrees on less than 90%. Rows that differ are listed with how many codes differ.

    python eo/experiments/paper_c/c1u_crosscard.py --artifact <copied artifact> --raw <root holding LULC/<shard>.tar> \\
        [--raw <another root>] --per-shard 32 --out <report.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/experiments/segmentation"))
import step26_verify as V  # noqa: E402
from eo.maps import frozen  # noqa: E402

AGREE_BAR = 0.999
CONTROL_AGREE = 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--raw", type=Path, action="append", required=True, help="roots holding LULC/<shard>.tar")
    ap.add_argument("--index", type=Path, default=None, help="the index on this machine (default: the card's path)")
    ap.add_argument("--per-shard", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    V.DEVICE = "cpu"

    card = json.loads((a.artifact / "card.json").read_text())
    index = a.index or Path(card["index"])
    if hashlib.sha256(index.read_bytes()).hexdigest() != card["index_sha256"]:
        raise SystemExit(f"{index} is not the index the artifact was written against")
    idx = pd.read_parquet(index)
    tok = frozen.load(card["arm"], device="cpu")
    tokens = np.load(a.artifact / "tokens.npy", mmap_mode="r")
    done = sorted(p.stem for p in (a.artifact / "done").glob("*.json"))
    rng = np.random.default_rng(a.seed)
    rows_all, lab_all, shard_of = [], [], []
    for s in done:
        raw = next((r for r in a.raw if (r / "LULC" / s).exists()), None)
        if raw is None:
            raise SystemExit(f"{s}: no LULC tar under {a.raw}")
        rows = idx[idx.source_shard == s].sort_values("row")
        sub = rows.iloc[np.sort(rng.choice(len(rows), size=min(a.per_shard, len(rows)), replace=False))]
        got = V.read_rows(raw, s, set(sub.stem))
        rows_all.append(sub.row.values)
        lab_all.append(np.stack([got[st] for st in sub.stem]))
        shard_of += [s] * len(sub)
    rows_all, lab_all = np.concatenate(rows_all), np.concatenate(lab_all)
    art = np.asarray(tokens[rows_all]).astype(np.int64)
    t0 = time.time()
    with torch.no_grad():
        cpu = V.harness_codes(tok, lab_all)
    eq = cpu == art
    ctrl = float((cpu[1:] == art[:-1]).mean())
    per_shard = {s: float(eq[np.array(shard_of) == s].mean()) for s in done}
    diff_rows = [{"row": int(r), "shard": sh, "codes_differ": int((~e).sum())}
                 for r, sh, e in zip(rows_all, shard_of, eq) if not e.all()]
    rep = {"artifact": str(a.artifact), "card": card, "reference": f"CPU fp32, torch {torch.__version__}",
           "rows": int(len(rows_all)), "codes_equal": float(eq.mean()), "rows_all_equal": float(eq.all(1).mean()),
           "per_shard": per_shard, "rows_that_differ": diff_rows, "control_one_row_off_agreement": ctrl,
           "bar": AGREE_BAR, "control_bar": CONTROL_AGREE, "seconds": round(time.time() - t0, 1),
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    rep["pass"] = bool(rep["codes_equal"] >= AGREE_BAR and ctrl < CONTROL_AGREE)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("rows", "codes_equal", "rows_all_equal", "control_one_row_off_agreement",
                                          "pass")}), flush=True)
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
