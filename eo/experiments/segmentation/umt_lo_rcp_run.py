"""One RCP job of the universal map tokenizer plan's G1 (docs/plans/a2_universal_map_tokenizer.md, "G1"): train a
tokenizer with a dataset held out (umt_lo_train) to the end of its schedule, then read best.pt on the three read sets
with the controls (step1_B_read), with the nearest rule fixed: no rule is selected, so the held-out dataset chooses
nothing. step1_B_rcp_run's pattern otherwise.

    python -X faulthandler -u -m eo.experiments.segmentation.umt_lo_rcp_run --run b224_4375_lo12 --held-out cloudsen12 \
        --out-root $H/out/u -- <step1_B_train args ...>

Safe to restart from the top: the training resumes from its ckpt_last.pt and exits at once once done.json exists; the
read is skipped when read_best.json already holds its controls.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

RULE = '{"rule": "nearest"}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--no-read", action="store_true")
    ap.add_argument("train_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    targs = a.train_args[1:] if a.train_args[:1] == ["--"] else a.train_args
    out = Path(a.out_root) / a.run
    py = [sys.executable, "-X", "faulthandler", "-u", "-m"]
    cmd = py + ["eo.experiments.segmentation.umt_lo_train", "--held-out", a.held_out, "--run", a.run,
                "--out-root", a.out_root] + targs
    print("$", shlex.join(cmd), flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)
    if not (out / "done.json").exists():
        print(f"{out}: no done.json after training; not reading", flush=True)
        sys.exit(1)
    if a.no_read:
        return
    rj = out / "read_best.json"
    if rj.exists() and "controls" in json.loads(rj.read_text()):
        print(f"{rj} holds its controls: nothing to read", flush=True)
        return
    cmd = py + ["eo.experiments.segmentation.step1_B_read", "--ckpt", str(out / "best.pt"), "--out", str(rj),
                "--rule", RULE, "--read", "--controls", "--expect-gpu", "A100"]
    print("$", shlex.join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
