# eo/experiments/paper_c/c1u_u2_trace.py
"""Paper C, Thread 1, C1.U's U2 smoke (2026-12-12): N6's trace check (n6_smoke_trace.py), for the U2 overlay.

U2 is N6's temporal stage on the U base, on 4 Kuma L40S where N6 ran on 2 A100s: 16 micro-batches an update, 4 a
rank. Its smoke runs with MOR_TEMPORAL_TRACE, and this runs n6_smoke_trace.py's `expect` and `compare` unchanged,
with the arm set to arm_b10cltrxncut_vanilla (token set clean_lulcmap), so the expected stream is built on the lulcmap
train root and its digests include U's LULC tokens. Pass --ranks 4 --accum 4 to `compare`.

  expect   run from the root of a `git archive` of the commit the smoke ran (cwd), as n6_smoke_trace.py says;
           --root the workstation's train_root_lulcmap.
  compare  as n6_smoke_trace.py.

.venv, CPU.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ARM = "arm_b10cltrxncut_vanilla"


def main():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("n6_smoke_trace", here / "n6_smoke_trace.py")
    n6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n6)
    n6.ARM = ARM
    n6.main()


if __name__ == "__main__":
    main()
