#!/usr/bin/env python
"""How built-up are the images TerraMind's S2L2A tokenizer was trained on? (`mor` env, CPU, about a minute)

Counts TerraMesh's own LULC maps, per corpus: every fourth ssl4eos12 train shard, the four majortom train shards kept
locally. Built-up is LULC class 5. Shares are over pixels with a class (no-data and cloud left out); each shard is one
block for the interval. Mixed at the train split's real row counts, and also with one date per ssl4eos12 location (the
released recipe names `SSL4EOS12/train_single`).
Control: the same count on class 5 shifted by one (bare ground) must differ; shares over all classes sum to 1.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "eo")]
from terramesh_tok import io as tio  # noqa: E402

TM = Path("/data/enric/data/TerraMesh")
OUT = Path("/data/enric/reports/paper_c/s2_tokenizer")
NAMES = ["no data", "water", "trees", "flooded vegetation", "crops", "built-up", "bare ground", "snow/ice", "clouds", "rangeland"]
JOBS = [("ssl4eos12", TM / "train_lulc_raw", f"ssl4eos12_shard_{i:06d}.tar") for i in range(1, 97, 4)]
JOBS += [("majortom", TM / "train_probe", f"majortom_shard_{i:06d}.tar") for i in range(1, 5)]


def shard(j):
    corpus, root, name = j
    c = np.stack([np.bincount(a.reshape(-1), minlength=10) for _, a in tio.iter_shard("LULC", name, root=str(root))])
    return corpus, name, c


def main():
    t0 = time.time()
    with Pool(3) as p:
        res = p.map(shard, JOBS, chunksize=1)
    rng, rep = np.random.default_rng(0), {"when": time.strftime("%F %T"), "corpora": {}}
    n_rows = {"majortom": 8929841 - 958176, "ssl4eos12": 958176}
    boot = {}
    for corpus in ("majortom", "ssl4eos12"):
        cs = [c for k, _, c in res if k == corpus]
        c = np.concatenate(cs)
        ok = c[:, 1:].sum(1) - c[:, 8]
        fr = np.where(ok > 0, c[:, 5] / np.maximum(ok, 1), 0)
        tot = c.sum(0).astype(float)
        tot[[0, 8]] = 0
        # majortom has only four shards: its interval resamples images; ssl4eos12's resamples shards
        if corpus == "majortom":
            b = [(lambda i: c[i, 5].sum() / ok[i].sum())(rng.integers(0, len(c), len(c))) for _ in range(1000)]
        else:
            s5, so = np.array([x[:, 5].sum() for x in cs]), np.array([x[:, 1:].sum() - x[:, 8].sum() for x in cs])
            b = [(lambda i: s5[i].sum() / so[i].sum())(rng.integers(0, len(cs), len(cs))) for _ in range(1000)]
        boot[corpus] = np.array(b)
        rep["corpora"][corpus] = {
            "images": int(len(c)), "share": {n: float(s) for n, s in zip(NAMES, tot / tot.sum())},
            "built_ci": np.percentile(b, [2.5, 97.5]).tolist(),
            "built_per_shard": [float(x[:, 5].sum() / (x[:, 1:].sum() - x[:, 8].sum())) for x in cs],
            "images_with_built_at_least": {str(q): float((fr >= q).mean()) for q in (0.01, 0.1, 0.25, 0.5, 0.75)},
            "cloud_pixels": float(c[:, 8].sum() / c.sum())}
    for tag, w in (("all rows", n_rows), ("one date per ssl4eos12 location", {**n_rows, "ssl4eos12": 239544})):
        W = sum(w.values())
        R = rep["corpora"]
        rep[f"mix: {tag}"] = {
            "rows": W, "built": sum(w[k] * R[k]["share"]["built-up"] for k in w) / W,
            "built_ci": np.percentile(sum(w[k] * boot[k] for k in w) / W, [2.5, 97.5]).tolist(),
            "images_with_built_at_least": {q: sum(w[k] * R[k]["images_with_built_at_least"][q] for k in w) for q in R["majortom"]["images_with_built_at_least"]}}
    (OUT / "census.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
