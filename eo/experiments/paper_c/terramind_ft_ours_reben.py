#!/usr/bin/env python
"""Paper C, TerraMind-B against our decoder on reBEN: our own maps on the 4,000 SELECTION patches (each level written alone, 8 samples, both
seeds), to read the lead over TerraMind before test is opened. terramind_ft_ours.py's twin: reben_paths.py's own `gen` and `decode`, unchanged,
with the test role's patches replaced by the selection patches and the output folder by OURS_REBEN.
    site  this card regenerates chunk 0 of a stored TEST unit bit for bit (control: the other seed's differs)     on lts4
    gen   --model s42|s43 --path dir1|dir2|dir3 [--max-minutes M]       on lts4, from the checkout the test maps came from
    decode --model ..          on the workstation (a2seg env)
    score                      CPU: the vote of 8 against the labels (control: another patch's map, under half the score)
Environment: OURS_REBEN (output); for gen and site OURS_CODE (the checkout), REBEN_PATHS_OUT, REBEN_SITE_DATA, REBEN_SITE_RUNS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

OURS = Path(os.environ.get("OURS_REBEN", "/data/enric/reports/paper_c/consistency/tmft/ours_selection_reben"))
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
N, MODELS, LEVEL_PATHS = 4000, ("s42", "s43"), ("dir1", "dir2", "dir3")


def on_selection(R, out: Path):
    """The module with the selection patches where it has the test patches. Returns it."""
    import pandas as pd

    def views():
        v = pd.read_parquet(R.TOK / "views.parquet")
        s = v[v.split == "val"].sort_values("view").reset_index(drop=True)
        if len(s) != N or (s.k != 0).any() or not np.array_equal(s.pos.to_numpy(), np.arange(N)) or set(s.row) & set(v.row[v.split == "test"]):
            raise RuntimeError(f"not the {N} selection patches at k = 0 in label order, or one is a test patch")
        return s

    def dataset():
        from eo.data import map_vocab as MV
        from eo.data import reben_dataset as RD
        lay = MV.for_total(R.VOCAB)
        ds = RD.RebenDataset(RD.RebenSpec(split="val", root=R.ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix"),
                             max_length=RD.length_of("123"), seed=42)
        if not np.array_equal(ds.views.view.values, views().view.values) or not np.array_equal(ds.seq_order, np.arange(R.G)) or ds.n_inputs != 2:
            raise RuntimeError("the dataset's selection patches, its raster order or its two inputs are not as expected")
        return ds
    R.test_views, R.reben_test_ds, R.base_dir = views, dataset, lambda smoke: out
    return R


def site_module():
    code = Path(os.environ["OURS_CODE"])
    sys.path[:0] = [str(code), str(code / "eo"), str(code / "eo/experiments/paper_c")]
    import reben_paths_site as S
    return S.load(dict(os.environ))


def cmd_gen(a) -> int:
    R = on_selection(site_module(), OURS)
    m = OURS / "gen" / a.model / a.path / "metadata.json"
    if m.exists() and json.loads(m.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{m.parent}: its cache gate did not pass; never resumed")
    sys.argv = ["gen", "gen", "--model", a.model, "--path", a.path, "--expect-gpu", "A100", "--precision", "bf16", "--batch", "256", "--max-minutes", str(a.max_minutes)]
    return R.main()


def cmd_site(a) -> int:
    R = site_module()
    stored = R.OUT / "gen"
    R.base_dir = lambda smoke: OURS / "site"
    sys.argv = ["gen", "gen", "--model", "s42", "--path", "dir3", "--expect-gpu", "A100", "--precision", "bf16", "--batch", "256", "--max-minutes", "0.001"]
    if not (OURS / "site/gen/s42/dir3/chunk_0000.npz").exists():
        R.main()
    new, old, other = (np.load(p / "dir3/chunk_0000.npz") for p in (OURS / "site/gen/s42", stored / "s42", stored / "s43"))
    r = {"equal": bool(all(np.array_equal(new[k], old[k]) for k in old.files)), "ctrl_other_seed_differs": not np.array_equal(new["L3"], other["L3"]), "code_sha256": CODE}
    r["ok"] = r["equal"] and r["ctrl_other_seed_differs"]
    (OURS / "site.json").write_text(json.dumps(r))
    print(json.dumps(r), flush=True)
    return 0 if r["ok"] else 1


def workstation_module():
    repo = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(repo), str(repo / "eo"), str(Path(__file__).resolve().parent)]
    import reben_paths as R
    return on_selection(R, OURS)


def cmd_decode(a) -> int:
    R = workstation_module()
    for p in LEVEL_PATHS:
        if not (OURS / "maps" / a.model / f"decode_{p}.json").exists():
            sys.argv = ["decode", "decode", "--model", a.model, "--path", p, "--expect-gpu", a.expect_gpu]
            if R.main():
                return 1
    return 0


def cms(R, x, y, n: int, other) -> dict:
    """The vote's confusion matrix over the labelled pixels, and that of another patch's vote."""
    votes, out = np.stack([R.vote(np.asarray(q), n + 1) for q in x]), {}
    for k, p in (("full", votes), ("ctrl", votes[other])):
        L = y > 0
        out[k] = np.bincount((y[L].astype(np.int64) - 1) * n + p[L] - 1, minlength=n * n).reshape(n, n)
    return out


def cmd_score(a) -> int:
    R = workstation_module()
    R.test_views()                                                            # label order, checked
    out, other = {}, R.derangement(N, 0)
    for m in MODELS:
        for lv in (1, 2, 3):
            y = np.load(R.ROOT / "reben_hier/labels/val" / f"L{lv}.npy")
            c = cms(R, np.load(OURS / "maps" / m / f"dir{lv}_L{lv}.npy", mmap_mode="r"), y, R.NCLS[lv], other)
            out.setdefault(m, {})[f"L{lv}"] = {k: 100 * float(R.miou(q)) for k, q in c.items()} | {"cm": c["full"].tolist()}
    ok = all(z["ctrl"] < 0.5 * z["full"] for q in out.values() for z in q.values())
    (OURS / "score.json").write_text(json.dumps({"when": time.strftime("%F %T"), "ok": ok, "code_sha256": CODE, "models": out}, indent=1))
    print(ok, {m: {k: (round(z["full"], 2), round(z["ctrl"], 2)) for k, z in q.items()} for m, q in out.items()})
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("site"), sub.add_parser("score")
    g, d = sub.add_parser("gen"), sub.add_parser("decode")
    for p in (g, d):
        p.add_argument("--model", required=True, choices=MODELS)
    g.add_argument("--path", required=True, choices=LEVEL_PATHS)
    g.add_argument("--max-minutes", type=float, default=0.0)
    d.add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    return {"gen": cmd_gen, "site": cmd_site, "decode": cmd_decode, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
