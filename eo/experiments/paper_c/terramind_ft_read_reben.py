#!/usr/bin/env python
"""Paper C, TerraMind-B (one decoder per level) against our decoder on reBEN: terramind_ft_read.py's commands, unchanged, on reBEN's
maps, tree, 45 test tiles and 120 px grid. reBEN's functions are those of our own read there (reben_paths.py).

    selftest | check | predict --run NAME --save score|loss --split val|test [--draws] | count --who .. | lead | read
Test needs OUT/reben_GO_TEST. The arms are in OUT/reben_arms.json ("reference": the run at 2e-5, seed 42, for the retuning condition).
Every output starts with reben_; the counts are in counts_reben/. mor env.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1]), str(HERE)]
import reben_paths as RP                                                             # noqa: E402
import terramind_ft_read as RD                                                       # noqa: E402
import terramind_ft_reben as RB                                                      # noqa: E402

#: the L3 classes with at least 1% of the labelled training pixels (reben_hier/tree.json's train_share; `selftest` checks it)
COMMON3 = (1, 5, 11, 13, 14, 15, 16, 17, 18, 22, 25, 28, 31)


class Data(RB.Data):
    """reBEN's inputs, the test patches among them: `predict` opens this for test only when reben_GO_TEST is there. No test labels."""

    def __init__(self, source: str = "pixels"):
        import pandas as pd
        super().__init__(source)
        self.v = pd.read_parquet(RB.TOK / "views.parquet")
        self.at = {int(w): (int(r), int(p), int(k), s) for w, r, p, k, s in zip(self.v.view, self.v.row, self.v.pos, self.v.k, self.v.split)}


def install() -> None:
    RB.install()
    RD.R, RD.OURS, RD.MAPS5, RD.COMMON3 = RP, {"ours_42": "s42", "ours_43": "s43"}, RP.OUT / "maps", COMMON3
    RD.SIZE, RD.SCENES, RD.COUNTS, RD.PREFIX = 120, 45, RD.OUT / "counts_reben", "reben_"
    RD.SELECTION, RD.STORED, RD.RELEASED = RD.OUT / "ours_selection_reben" / "score.json", RP.OUT / "read.json", None
    mm = json.loads((RD.OUT / "lead.json").read_text())                       # X holds only the rate here, so it is never below MM-5B's
    RD.X_FLOOR = {s: max(3.0, mm[f"{s}, all seeds"]["X"]) for s in RD.SAVES}
    RD.TITLE = "reBEN's test patches"
    RD.CODE = hashlib.sha256((RD.CODE + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    if (RD.OUT / "reben_GO_TEST").exists():
        RD.TF.Data = Data


def main() -> int:
    install()
    if sys.argv[1:2] == ["selftest"]:
        leaves = RP.load_tree()["leaves"]
        assert COMMON3 == tuple(q["index"] for q in leaves if q["train_share"] >= 0.01), "the common classes are not the tree's"
    return RD.main()


if __name__ == "__main__":
    raise SystemExit(main())
