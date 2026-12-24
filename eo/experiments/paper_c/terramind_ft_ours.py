#!/usr/bin/env python
"""Paper C, TerraMind-B against our decoder: our own maps on MM-5B's 1,788 SELECTION crops (each level written alone, 8 samples,
both seeds of S'), so that the lead over TerraMind can be read before test is opened (design: is our recipe tuned enough?).

It runs consistency_step6_read.py's own `gen` and `decode`, unchanged, with the test role's crops replaced by the selection
crops and the output folder by OURS. Nothing is written to that step's folders.
    gen   --model s5_42|s5_43 --path dir1|dir2|dir3 [--max-minutes M]   on lts4, from the checkout the test maps came from
    site  the same card regenerates chunk 0 of a stored TEST unit bit for bit (control: the other seed's differs)
    decode --model ..          on the workstation (a2seg env)
    score                      CPU: the vote of 8 against the labels (control: another crop's map, terramind_ft.py's own; the crop next door is
                               the same scene, and scores up to 0.67 of the right one at L1)
Environment: OURS (output), and for gen and site OURS_CODE (the checkout), STEP6_READ_OUT, STEP6_SITE_DATA, STEP6_SITE_RUNS.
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

OURS = Path(os.environ.get("OURS", "/data/enric/reports/paper_c/consistency/tmft/ours_selection"))
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
N = 1788
MODELS, LEVEL_PATHS = ("s5_42", "s5_43"), ("dir1", "dir2", "dir3")


def on_selection(R, out: Path):
    """The module with the selection crops where it has the test crops. Returns it."""
    import pandas as pd

    def views():
        v = pd.read_parquet(R.TOK / "views.parquet")
        t = set(zip(*(v[v.split == "test"][c] for c in ("scene", "y0", "x0"))))
        s = v[v.split == "val"].sort_values("view").reset_index(drop=True)
        if len(s) != N or (s.k != 0).any() or set(zip(s.scene, s.y0, s.x0)) & t or set(s.scene) & {x[0] for x in t}:
            raise RuntimeError(f"not the {N} selection crops at k = 0, or they touch a test scene")
        s["in_60"] = True
        return s

    def dataset():
        from eo.data import map_vocab as MV
        from eo.data import mm5b_dataset as MD
        lay = MV.for_total(R.VOCAB)
        ds = MD.MM5BDataset(MD.MM5BSpec(split="val", root=R.ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix"),
                            max_length=MD.length_of("123"), seed=42)
        if not np.array_equal(ds.views.view.values, views().view.values) or not np.array_equal(ds.seq_order, np.arange(R.G)):
            raise RuntimeError("the dataset's selection views or its raster order are not as expected")
        return ds
    R.test_views, R.mm5b_test_ds, R.base_dir = views, dataset, lambda smoke: out
    return R


def site_module():
    code = Path(os.environ["OURS_CODE"])
    sys.path[:0] = [str(code), str(code / "eo"), str(code / "eo/experiments/paper_c")]
    import consistency_step6_site as S
    return S.load(dict(os.environ))


def cmd_gen(a, R=None) -> int:
    R = on_selection(site_module(), OURS)
    m = OURS / "gen" / a.model / a.path / "metadata.json"
    if m.exists() and json.loads(m.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{m.parent}: its cache gate did not pass; never resumed")
    sys.argv = ["gen", "gen", "--model", a.model, "--path", a.path, "--expect-gpu", a.expect_gpu, "--precision", a.precision,
                "--batch", str(a.batch), "--max-minutes", str(a.max_minutes)]
    return R.main()


def cmd_site(a) -> int:
    R = site_module()
    stored = R.OUT / "gen"
    R.base_dir = lambda smoke: OURS / "site"
    sys.argv = ["gen", "gen", "--model", "s5_42", "--path", "dir3", "--expect-gpu", "A100", "--precision", "bf16", "--batch", "256", "--max-minutes", "0.001"]
    if not (OURS / "site/gen/s5_42/dir3/chunk_0000.npz").exists():
        R.main()
    new, old, other = (np.load(p / "dir3/chunk_0000.npz") for p in (OURS / "site/gen/s5_42", stored / "s5_42", stored / "s5_43"))
    r = {"equal": bool(all(np.array_equal(new[k], old[k]) for k in old.files)), "ctrl_other_seed_differs": not np.array_equal(new["L3"], other["L3"]), "code_sha256": CODE}
    r["ok"] = r["equal"] and r["ctrl_other_seed_differs"]
    (OURS / "site.json").write_text(json.dumps(r))
    print(json.dumps(r), flush=True)
    return 0 if r["ok"] else 1


def workstation_module():
    repo = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(repo), str(repo / "eo"), str(Path(__file__).resolve().parent)]
    import consistency_step6_read as R
    return on_selection(R, OURS)


def cmd_decode(a) -> int:
    R = workstation_module()
    for p in LEVEL_PATHS:
        if (OURS / "maps" / a.model / f"decode_{p}.json").exists():
            continue
        sys.argv = ["decode", "decode", "--model", a.model, "--path", p, "--expect-gpu", a.expect_gpu]
        if R.main():
            return 1
    return 0


def cmd_score(a) -> int:
    R = workstation_module()
    v = R.test_views()
    lab = R.TOK / "LABELS_L3"
    at = {int(s): i for i, s in enumerate(np.load(lab / "samples.npy"))}
    y = np.load(lab / "labels.npy", mmap_mode="r")
    par = {1: R.P1, 2: R.P2, 3: np.arange(19, dtype=np.uint8)}
    out, other = {}, R.derangement(N, 0)
    for m in MODELS:
        for lv in (1, 2, 3):
            n, x = R.NCLS[lv], np.load(OURS / "maps" / m / f"dir{lv}_L{lv}.npy", mmap_mode="r")
            cm = {k: np.zeros((n, n), np.int64) for k in ("full", "ctrl")}
            votes = np.stack([R.vote(np.asarray(x[i]), n + 1) for i in range(N)])
            for i, s in enumerate(v.sample_idx):
                t = par[lv][np.asarray(y[at[int(s)]])]
                L = t > 0
                for k, q in (("full", votes[i]), ("ctrl", votes[other[i]])):
                    cm[k] += np.bincount((t[L].astype(np.int64) - 1) * n + q[L] - 1, minlength=n * n).reshape(n, n)
            out.setdefault(m, {})[f"L{lv}"] = {k: 100 * float(R.miou(c)) for k, c in cm.items()} | {"cm": cm["full"].tolist()}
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
    g.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--expect-gpu", default="A100")
    d.add_argument("--expect-gpu", default="GTX TITAN X")
    a = ap.parse_args()
    return {"gen": cmd_gen, "site": cmd_site, "decode": cmd_decode, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
