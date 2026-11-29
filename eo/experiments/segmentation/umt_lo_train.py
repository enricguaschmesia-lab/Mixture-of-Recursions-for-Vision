"""A2 universal map tokenizer, G1 (docs/plans/a2_universal_map_tokenizer.md, "G1", pre-registered 2026-11-29): agent
B's tokenizer training (step1_B_train, unchanged) with one task's maps held out.

Two things differ from step1_B_train, both forced by holding a dataset out:
  1. the held-out dataset's maps per step must be 0 (`--comp`); checked here before training starts;
  2. the monitor's mean, which starts the decay (step1_B_train.plateau) and picks best.pt, averages the training
     datasets only. The held-out dataset's monitor is still read and logged (its own key, and the mean over all three
     under `mean_nearest_all`), never used.
step1_B_train.plot indexes every dataset's training loss, which a held-out dataset does not have; its records get NaN
there (a gap in the plot).

    python -X faulthandler -u -m eo.experiments.segmentation.umt_lo_train --held-out cloudsen12 \
        --run b224_4375_lo12 --comp 17,0,15 ... (step1_B_train's own arguments)

G1's run: b224_4375_long's command with --comp 17,0,15 (CloudSen12's 10 maps a step to the other two in their 12 : 10
ratio, so a step keeps 32 maps). It trains on PASTIS folds 1-3 and TerraMesh val LULC only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from eo.experiments.segmentation import step1_B_train as BT
from eo.maps import sets


def wrap_monitor(fn, keep: tuple, held: tuple):
    """The monitor read `fn` with its mean over `keep` only; the held-out read stays in the record."""
    def monitor_read(ema, run, step, batch):
        out = fn(ema, run, step, batch)
        out["mean_nearest_all"], out["mean_vote_all"] = out["mean_nearest"], out["mean_vote"]
        out["mean_nearest"] = float(np.mean([out[d]["nearest"]["mIoU"] for d in keep]))
        out["mean_vote"] = float(np.mean([out[d]["vote"]["mIoU"] for d in keep]))
        out["monitor_mean_over"], out["held_out"] = list(keep), list(held)
        return out
    return monitor_read


def wrap_plot(fn):
    def plot(curves, path):
        tr = curves.get("train") or []
        if tr and any(d not in tr[0]["loss"] for d in sets.DATASETS):
            curves = dict(curves, train=[dict(r, loss={d: r["loss"].get(d, float("nan")) for d in sets.DATASETS})
                                         for r in tr])
        return fn(curves, path)
    return plot


def _arg(argv: list, name: str, default=None):
    """The last value of `name` in argv (argparse keeps the last)."""
    val = default
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            val = argv[i + 1]
        elif x.startswith(name + "="):
            val = x.split("=", 1)[1]
    return val


def split_held_out(argv: list) -> tuple[tuple, list]:
    """(held-out datasets, the remaining argv): `--held-out a[,b]` is this module's own argument."""
    held, rest, i = [], [], 0
    while i < len(argv):
        if argv[i] == "--held-out":
            held += argv[i + 1].split(",")
            i += 2
            continue
        if argv[i].startswith("--held-out="):
            held += argv[i].split("=", 1)[1].split(",")
            i += 1
            continue
        rest.append(argv[i])
        i += 1
    return tuple(held), rest


def check(held: tuple, argv: list) -> tuple:
    """The training datasets; refuses an unknown or empty held-out set, or a held-out dataset with maps per step."""
    if not held or any(d not in sets.DATASETS for d in held):
        raise SystemExit(f"--held-out must name some of {sets.DATASETS}, got {held}")
    comp = dict(zip(sets.DATASETS, [int(v) for v in _arg(argv, "--comp", "12,10,10").split(",")]))
    bad = {d: comp[d] for d in held if comp.get(d, 0) != 0}
    if bad:
        raise SystemExit(f"held out {held}, but --comp gives them maps per step: {bad}")
    keep = tuple(d for d in sets.DATASETS if d not in held)
    if not keep or not all(comp.get(d, 0) > 0 for d in keep):
        raise SystemExit(f"the training datasets {keep} need maps per step: {comp}")
    return keep


def main():
    held, rest = split_held_out(sys.argv[1:])
    keep = check(held, rest)
    BT.monitor_read = wrap_monitor(BT.monitor_read, keep, held)
    BT.plot = wrap_plot(BT.plot)
    out = Path(_arg(rest, "--out-root", str(BT.OUT_ROOT))) / _arg(rest, "--run")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"module": "eo.experiments.segmentation.umt_lo_train", "held_out": list(held), "monitor_mean_over": list(keep),
           "plan": "docs/plans/a2_universal_map_tokenizer.md, G1 (pre-registered 2026-11-29)"}
    p = out / "held_out.json"
    if p.exists() and json.loads(p.read_text()) != rec:
        raise SystemExit(f"{p} records another held-out set: {p.read_text()}")
    p.write_text(json.dumps(rec, indent=1))
    print(f"held out {held}; the monitor mean is over {keep}", flush=True)
    sys.argv = [sys.argv[0]] + rest
    BT.main()


if __name__ == "__main__":
    main()
