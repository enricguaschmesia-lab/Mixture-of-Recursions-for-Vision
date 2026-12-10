#!/usr/bin/env python
"""Paper C Thread 1, C1.4: the label subsets of KuroSiwo's label curve, drawn once and pinned (2026-12-10).

THE RULE (fixed 10 Dec, 14:03, before any C1.4 number; docs/plans/paper_c_thread1.md, C1.4)
  KuroSiwo's 4,000 training samples in index order (views.parquet, split train) are permuted once by
  numpy.random.default_rng(0). The first 40 are the 1% subset and the first 400 the 10% subset, so they are nested. Every
  seed and both arms use the same two files, named in the configs by SHA-256 (eo/data/seg_subset.py).

    .venv:  python eo/experiments/paper_c/thread1_subsets.py write          eo/data/subsets/kurosiwo_{1,10}pct.json
    a2seg:  python eo/experiments/paper_c/thread1_subsets.py report [--out] each subset's class content and flood events

`write` refuses to replace a file whose content would change. `report` reads the per-sample class shares of test I2
(icl_kurosiwo_pool.py: its gates GI4 and GI5 hold them to GEO-Bench-2's reader and to G2's stored prior) and the events
from GEO-Bench-2's table. It is descriptive: the draw is never repeated to balance a class.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

VIEWS = Path("/data/enric/data/geobench2/kurosiwo/tok/views.parquet")
DEST = REPO / "eo/data/subsets"
SHARES = Path("/data/enric/reports/paper_c/icl/i2/shares.npz")
OUT = Path("/data/enric/reports/paper_c/thread1/c14/subsets")
SEED, N_TOTAL = 0, 4000
SIZES = {1: 40, 10: 400}                                        # percent -> samples
CLASSES = ("No Data", "No Water", "Permanent Water", "Flood")


def file_of(percent: int) -> Path:
    return DEST / f"kurosiwo_{percent}pct.json"


def train_samples(views: Path = VIEWS) -> np.ndarray:
    """KuroSiwo's training samples in index order."""
    import pandas as pd
    v = pd.read_parquet(views, columns=["split", "sample_idx"])
    return np.unique(v.sample_idx.values[v.split.values == "train"]).astype(np.int64)


def draw(samples: np.ndarray) -> dict:
    """{percent: the subset's samples, in the order drawn} by the rule in the module docstring."""
    if len(samples) != N_TOTAL:
        raise ValueError(f"{len(samples)} training samples, not {N_TOTAL}")
    perm = np.random.default_rng(SEED).permutation(len(samples))
    return {p: samples[perm[:n]] for p, n in SIZES.items()}


def content(percent: int, ids: np.ndarray) -> str:
    """The file's text: deterministic, so its SHA-256 pins the draw."""
    return json.dumps({"what": f"Paper C Thread 1, C1.4: KuroSiwo's {percent}% label subset",
                       "task": "kurosiwo", "split": "train", "n_total": N_TOTAL, "n": int(len(ids)),
                       "percent": percent, "seed": SEED,
                       "rule": "numpy.random.default_rng(0).permutation over the training samples in index order; "
                               "the first n (eo/experiments/paper_c/thread1_subsets.py)",
                       "sample_idx": [int(i) for i in ids]}) + "\n"


def cmd_write() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for p, ids in draw(train_samples()).items():
        f, text = file_of(p), content(p, ids)
        if f.exists() and f.read_text() != text:
            raise SystemExit(f"{f} exists and would change: a pinned subset is never redrawn")
        f.write_text(text)
        print(f"{f.relative_to(REPO)}: {len(ids)} samples, SHA-256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


def cmd_report(out: Path) -> int:
    from eo.geobench import sources as GS
    z = np.load(SHARES)
    idx, shares = z["train_idx"], z["train"]
    table = GS.kurosiwo_table()
    table = table[table.split == "train"].reset_index(drop=True)
    samples = train_samples()
    if not (np.array_equal(idx, table.idx.values) and np.array_equal(samples, np.arange(N_TOTAL))):
        raise SystemExit("the shares, GEO-Bench-2's table and the views do not list the same training samples")
    event = table.actid.values
    # views.parquet numbers the training samples as GEO-Bench-2's table lists them (eo/geobench/views.py): sample s is row s
    sets = {"100": samples, **{str(p): np.asarray(json.loads(file_of(p).read_text())["sample_idx"]) for p in SIZES}}
    rep = {"what": __doc__.splitlines()[0], "sets": {}}
    for name, ids in sets.items():
        s = shares[ids]
        rep["sets"][name] = {"samples": int(len(ids)), "events": int(len(np.unique(event[ids]))),
                             "pixel_share": dict(zip(CLASSES, s.mean(0).tolist())),
                             "samples_with": {c: int((s[:, k] > 0).sum()) for k, c in enumerate(CLASSES)},
                             "samples_with_flood_over_1pct": int((s[:, 3] >= 0.01).sum())}
        r = rep["sets"][name]
        print(f"{name:>3}%: {r['samples']} samples from {r['events']} events; pixel shares "
              + ", ".join(f"{c} {100 * v:.2f}%" for c, v in r["pixel_share"].items())
              + f"; samples with flood {r['samples_with']['Flood']} (>= 1% of pixels: {r['samples_with_flood_over_1pct']})")
    full = rep["sets"]["100"]["pixel_share"]
    for p in SIZES:
        sub = rep["sets"][str(p)]["pixel_share"]
        rep["sets"][str(p)]["share_over_full"] = {c: sub[c] / full[c] if full[c] else None for c in CLASSES}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {out / 'report.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write")
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    return cmd_write() if a.cmd == "write" else cmd_report(a.out)


if __name__ == "__main__":
    sys.exit(main())
