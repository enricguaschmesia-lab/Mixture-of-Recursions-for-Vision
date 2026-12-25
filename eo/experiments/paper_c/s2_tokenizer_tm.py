#!/usr/bin/env python
"""terramind_ft.py's training and terramind_ft_read.py's predict, unchanged, with the last epoch's weights stored too (`mor` env).

    s2_tokenizer_tm.py train ...  |  predict --save score|loss|last ...       their own arguments; run from their frozen folder (S2FT_TMCODE)
They keep the best-scoring and the lowest-loss save only. The training loop hashes the encoder once at the start and once after its last
epoch: at that second call the weights are the last epoch's, and they are saved as last_epoch.pt. done.json then names the file.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("S2FT_TMCODE", "/data/enric/reports/paper_c/consistency/tmft/code7")) / "eo/experiments/paper_c"))
import torch                                                                         # noqa: E402

import terramind_ft as TF                                                            # noqa: E402

K = {"net": None, "calls": 0, "run": None}


def train() -> int:
    build, net_hash, run_name = TF.build, TF.PX.net_hash, TF.run_name

    def my_build(*a, **k):
        K["net"] = build(*a, **k)
        return K["net"]

    def my_name(a):
        K["run"] = run_name(a)
        return K["run"]

    def my_hash(m):
        if K["net"] is not None and m is K["net"].encoder:
            K["calls"] += 1
            if K["calls"] == 2:
                f = TF.RUNS / K["run"] / "last_epoch.pt"
                torch.save(K["net"].state_dict(), f.with_suffix(".tmp"))
                os.replace(f.with_suffix(".tmp"), f)
        return net_hash(m)
    TF.build, TF.PX.net_hash, TF.run_name = my_build, my_hash, my_name
    rc = TF.main()
    d = TF.RUNS / K["run"]
    r = json.loads((d / "done.json").read_text())
    if not rc and not r["diverged"] and "last_file" not in r:
        r |= {"last_file": "last_epoch.pt", "last_sha256": TF.sha(d / "last_epoch.pt"), "last_miou": r["miou"][str(r["epoch"])]}
        TF.put(d / "done.json", r)
    return rc


if __name__ == "__main__":
    if sys.argv[1] == "train":
        raise SystemExit(train())
    import terramind_ft_read as Q
    Q.SAVES["last"] = ("last_file", "last_sha256")
    raise SystemExit(Q.main())
