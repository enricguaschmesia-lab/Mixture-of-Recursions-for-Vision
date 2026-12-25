#!/usr/bin/env python
"""Paper C, C16.T: which example each update shows, for TerraMind-B on the one model's four tasks. `.venv`, CPU.

M1' (the one model) drew its examples with eo/data/thread1_mix.py. This script asks that code for the same draws and writes
them down, so the TerraMind-B runs see the same rows, views and exposure:
    build --seed 42     <OUT>/plan/plan_s42.npz: per task, in the order drawn, the draw epoch, the sample's row in its table, the
                        view's number in <task>/tok/views.parquet (BEN: 8 x row + k) and the crop y0, x0 and turn k
    check --seed 42     the plan against M1's stored data record and against the index files, by a second route (below)

BEN: M1' split each epoch into one-input and two-input examples; here the epoch's permutation is kept whole, because TerraMind-B
gets S2 in every example. Rows, epochs and views are M1's.

CHECKS, each with a control that must fail
P1  each task's data record (rows, samples, epoch size, exposure, seed, settings) equals the one M1' stored at that seed, site
    paths aside (control: another seed's record)
P2  the draws rebuilt from the index files with numpy alone, from the rules as written in the datasets' docstrings, equal the
    plan's (control: the next epoch's draws)
P3  every row is a training row, PASTIS's lie in the pinned 1,200, every epoch shows a sample at most once, and the exposures
    are the config's (control: one validation row planted)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO)]
OUT = Path("/data/enric/reports/paper_c/thread1/tm_shared/tmft4")
GEO = Path("/data/enric/data/geobench2")
RUNS = Path("/data/enric/runs/pretrain/paper_c")
M1 = {42: "t1m1r_s42_20261208_1943", 43: "t1m15_s43_20261211_1522", 44: "t1m15_s44_20261211_1522"}
EXPOSURE = {"ben": 240000, "cloudsen12": 200000, "pastis": 28416, "kurosiwo": 108000}
EPOCH = {"ben": 20000, "cloudsen12": 4000, "pastis": 1184, "kurosiwo": 4000}
TASKS = tuple(EXPOSURE)


def m1_streams(seed: int):
    """M1's own task streams and their records at this seed."""
    from eo.data import thread1_mix as X
    cfg = X.compose("eo_thread1/m1", [f"seed={seed}", "thread1.task_slots=6", f"thread1.updates={3067 if seed == 42 else 3068}"])
    tc = X.Thread1Config.from_cfg(cfg)
    assert {t.name: t.exposure for t in tc.tasks} == EXPOSURE
    streams, records, _ = X.build_tasks(cfg, tc, seed, int(cfg.model_config.vocab_size))
    return X, streams, records


def index(task: str) -> pd.DataFrame:
    if task == "ben":
        return pd.read_parquet(GEO / "benv2/tok/index.parquet")
    return pd.read_parquet(GEO / task / "tok/views.parquet")


def build(seed: int) -> dict:
    _, streams, _ = m1_streams(seed)
    p = {}
    for t in ("pastis", "cloudsen12", "kurosiwo"):
        s = streams[t]
        m = [x for i in range(s.total) for x in s.members(i)]
        view = np.array([s.seg.draw_view(q, e) for e, q in m], np.int64)
        v = index(t).set_index("view").loc[view]
        p[t] = {"epoch": np.array([e for e, _ in m]), "row": np.array([q for _, q in m]), "view": view,
                "y0": v.y0.to_numpy(), "x0": v.x0.to_numpy(), "k": v.k.to_numpy()}
        assert (v.sample_idx.to_numpy() == p[t]["row"]).all()
    parent = streams["ben1"].parent
    ben, ep, row, k = parent.ben, [], [], []
    for b in range(EXPOSURE["ben"] // len(ben)):
        ben.set_epoch(b)
        pos = parent.permutation(b)
        ep.append(np.full(len(pos), b)), row.append(ben.rows[pos]), k.append(np.array([ben.view_for(int(q)) for q in pos]))
    ep, row, k = (np.concatenate(x).astype(np.int64) for x in (ep, row, k))
    seen = np.concatenate([parent.items[1], parent.items[2]])                         # the same (epoch, position) pairs as M1's
    where = {int(r): i for i, r in enumerate(ben.rows)}
    a, b = (np.sort(e * 10 ** 6 + q) for e, q in ((seen[:, 0], seen[:, 1]), (ep, np.array([where[int(r)] for r in row]))))
    assert np.array_equal(a, b)
    p["ben"] = {"epoch": ep, "row": row, "view": 8 * row + k, "y0": 0 * k, "x0": 0 * k, "k": k}
    return p


def by_numpy(seed: int, shift: int = 0) -> dict:
    """The same draws from the index files alone: (epoch, row, k, y0, x0) per task."""
    out = {}
    for t in ("pastis", "cloudsen12", "kurosiwo"):
        v = index(t)
        v = v[v.split == "train"]
        if t == "pastis":
            v = v[v.in_pinned]
        S = np.unique(v.sample_idx)
        per = {int(s): g for s, g in zip(*(lambda o: (o[0], np.split(o[1], len(S))))((S, v.sort_values(["sample_idx", "view"]).view.to_numpy())))}
        rows = []
        for e in range(EXPOSURE[t] // EPOCH[t]):
            for s in S[np.random.default_rng([seed, e + shift]).permutation(len(S))][:EPOCH[t]]:
                g = per[int(s)]
                rows.append((e, int(s), int(g[np.random.default_rng([seed, 7, e + shift, int(s)]).integers(len(g))])))
        r = np.array(rows)
        w = v.set_index("view").loc[r[:, 2]]
        out[t] = np.column_stack([r[:, 0], r[:, 1], w.k, w.y0, w.x0])
    ix = index("ben")
    R = np.flatnonzero((ix.split == "train").to_numpy())
    rows = []
    for e in range(EXPOSURE["ben"] // EPOCH["ben"]):
        for q in np.random.default_rng([seed, 31, e + shift]).permutation(len(R)):
            rows.append((e, R[q], int(np.random.default_rng((seed, e + shift, int(R[q]), 3)).integers(8)), 0, 0))
    out["ben"] = np.array(rows)
    return out


def columns(p) -> dict:
    return {t: np.column_stack([p[t][c] for c in ("epoch", "row", "k", "y0", "x0")]) for t in TASKS}


def rows_ok(p: dict) -> dict:
    bad = {}
    for t in TASKS:
        v = index(t)
        ok = v[v.split == "train"]
        if t == "pastis":
            ok = ok[ok.in_pinned]
        allowed = set(ok.index if t == "ben" else ok.sample_idx)
        e, r = p[t]["epoch"], p[t]["row"]
        if len(r) != EXPOSURE[t] or not set(r.tolist()) <= allowed or len(np.unique(e * 10 ** 6 + r)) != len(r) \
                or set(np.bincount(e).tolist()) != {EPOCH[t]}:
            bad[t] = [len(r), len(set(r.tolist()) - allowed)]
    return bad


def load(seed: int) -> dict:
    z = np.load(OUT / "plan" / f"plan_s{seed}.npz")
    return {t: {c: z[f"{t}_{c}"] for c in ("epoch", "row", "view", "y0", "x0", "k")} for t in TASKS}


def check(seed: int) -> dict:
    p = load(seed)
    _, _, rec = m1_streams(seed)
    clean = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k != "overrides"}, default=str))
    stored = lambda s: {k: clean(v) for k, v in json.loads((RUNS / M1[s] / "temporal_data.json").read_text())["tasks"].items()}
    mine = {k: clean(v) for k, v in rec.items()}
    other = 43 if seed == 42 else 42
    got, want, nxt = columns(p), by_numpy(seed), by_numpy(seed, 1)
    planted = {t: dict(v) for t, v in p.items()}
    v = index("cloudsen12")
    planted["cloudsen12"]["row"] = p["cloudsen12"]["row"].copy()
    planted["cloudsen12"]["row"][5] = int(v[v.split == "val"].sample_idx.iloc[0])
    r = {"seed": seed, "P1": {"ok": mine == stored(seed), "ctrl": mine != stored(other), "differ": [k for k in mine if mine[k] != stored(seed).get(k)]},
         "P2": {"ok": all(np.array_equal(got[t], want[t]) for t in TASKS), "ctrl": all(not np.array_equal(got[t], nxt[t]) for t in TASKS)},
         "P3": {"ok": not rows_ok(p), "ctrl": list(rows_ok(planted)) == ["cloudsen12"], "bad": rows_ok(p)}}
    r["ok"] = all(r[k]["ok"] and r[k]["ctrl"] for k in ("P1", "P2", "P3"))
    return r


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=("build", "check"))
    a.add_argument("--seed", type=int, choices=sorted(M1), required=True)
    a = a.parse_args()
    (OUT / "plan").mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        p = build(a.seed)
        np.savez(OUT / "plan" / f"plan_s{a.seed}.npz", **{f"{t}_{c}": x.astype(np.int32) for t, v in p.items() for c, x in v.items()})
        print({t: len(v["row"]) for t, v in p.items()})
        return 0
    r = check(a.seed)
    (OUT / "plan" / f"check_s{a.seed}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
