# eo/experiments/paper_c/n6_smoke_trace.py
"""Paper C, Thread 1, C1.N6 (docs/plans/paper_c_thread1.md, "The DDP smoke", item 4): does N6's two-rank smoke serve
the stream one GPU would? N6 is A1's full temporal run from step 0 on the rebuilt train root, on two lts4 A100s, from
the pilot's code (f30380c); its smoke runs with MOR_TEMPORAL_TRACE, so the dataset logs one line per training
micro-batch it serves (eo/data/temporal_dataset.py, THE TRACE: draw epoch, index, stream, dates, members and a digest
of the five tensors).

  expect   the arm's micro-batches 0..n-1 at draw epoch 0, each traced by the dataset's own code (MixedMicrobatches
           .__getitem__ with MOR_TEMPORAL_TRACE set), built by the code under --code (a `git archive` of the commit the
           run used, never this checkout) from the train root --root. --seed overrides the arm's seed (the control).
  compare  the smoke's trace files against an expected stream and a control stream:
           C1 every line at draw epoch 0;
           C2 rank r served index i only if i = r (mod ranks), each index once, every rank's indices without a gap,
              and indices 0..updates x accum x ranks - 1 all served (so update u trained u x 16 ... u x 16 + 15);
           C3 every served micro-batch has the expected stream, dates, members, digest and shape.
           Controls, each must fire: C3 against the control stream (seed 43); C2 with the ranks swapped.

.venv, CPU. Run `expect` from the archive's root (cwd), so `eo` resolves to the archive's code.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ARM = "arm_b10cltrxnct_vanilla"
FIELDS = ("time", "host", "rank", "pid", "epoch", "index", "stream", "n_dates", "n_members", "members_sha", "digest",
          "shape")
CONTENT = ("stream", "n_dates", "n_members", "members_sha", "digest", "shape")


def compose(code: Path, overrides):
    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(code / "conf/pretrain_vision/eo_terramesh"), version_base=None):
        return hydra_compose(config_name=ARM, overrides=list(overrides))


def expect(a):
    code = Path(a.code).resolve()
    sys.path.insert(0, str(code))
    from eo.data import temporal_dataset as T
    if not Path(T.__file__).resolve().is_relative_to(code):
        raise RuntimeError(f"eo resolved to {T.__file__}, not the archive {code}")
    os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = str(Path(a.root).resolve())
    cfg = compose(code, [f"seed={a.seed}"] if a.seed is not None else [])
    ds = T.build_train(cfg, a.val_root)
    ds.set_draw_epoch(0)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ[T.TRACE_ENV] = tmp
        for i in range(a.n):
            ds[i]
        del os.environ[T.TRACE_ENV]
        rows = [r for f in sorted(Path(tmp).glob("trace_*.tsv")) for r in read_tsv(f)]
    rows.sort(key=lambda r: int(r["index"]))
    if [int(r["index"]) for r in rows] != list(range(a.n)):
        raise RuntimeError("the expected trace does not hold indices 0..n-1 once each")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    meta = {"code": str(code), "root": os.environ["TERRAMESH_TRAIN_TOK_ROOT"], "seed": cfg.get("seed"),
            "n": a.n, "draw_epoch": 0, "streams": sorted({r["stream"] for r in rows})}
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def read_tsv(path):
    with open(path, newline="") as fh:
        first = fh.readline()
        fh.seek(0)
        if first.startswith("time\t"):
            return list(csv.DictReader(fh, delimiter="\t"))
        return [dict(zip(FIELDS, line.rstrip("\n").split("\t"))) for line in fh if line.strip()]


def rank_problems(lines, ranks: int, need: int, swap: bool = False):
    """C2 (module docstring). With swap, rank r is read as rank ranks - 1 - r: the control."""
    out, served = [], defaultdict(list)
    for r in lines:
        rank = int(r["rank"])
        served[(ranks - 1 - rank) if swap else rank].append(int(r["index"]))
    for rank in range(ranks):
        idx = sorted(served.get(rank, []))
        if not idx:
            out.append(f"rank {rank} served nothing")
            continue
        wrong = [i for i in idx if i % ranks != rank]
        if wrong:
            out.append(f"rank {rank} served {len(wrong)} indices of another rank, first {wrong[:3]}")
        if len(set(idx)) != len(idx):
            out.append(f"rank {rank} served {len(idx) - len(set(idx))} indices twice")
        want = list(range(rank, max(idx) + 1, ranks))
        if not wrong and sorted(set(idx)) != want:
            out.append(f"rank {rank}: a gap in its indices ({len(set(idx))} served, {len(want)} expected to {max(idx)})")
    allidx = {i for v in served.values() for i in v}
    missing = [i for i in range(need) if i not in allidx]
    if missing:
        out.append(f"{len(missing)} of indices 0..{need - 1} never served, first {missing[:3]}")
    return out


def content_problems(lines, expected):
    out = []
    for r in lines:
        e = expected.get(int(r["index"]))
        if e is None:
            out.append(f"index {r['index']} beyond the expected stream")
            continue
        diff = [k for k in CONTENT if r[k] != e[k]]
        if diff:
            out.append(f"index {r['index']}: {', '.join(diff)} differ")
    return out


def compare(a):
    files = sorted(Path(a.trace).glob("trace_*.tsv"))
    lines = [r for f in files for r in read_tsv(f)]
    exp = {int(r["index"]): r for r in read_tsv(a.expect)}
    ctl = {int(r["index"]): r for r in read_tsv(a.control)}
    need = a.updates * a.accum * a.ranks
    c1 = [f"index {r['index']} at draw epoch {r['epoch']}" for r in lines if int(r["epoch"]) != 0]
    c2 = rank_problems(lines, a.ranks, need)
    c3 = content_problems(lines, exp)
    ctl_c3 = content_problems(lines, ctl)
    ctl_c2 = rank_problems(lines, a.ranks, need, swap=True)
    by_rank = defaultdict(int)
    for r in lines:
        by_rank[r["rank"]] += 1
    rep = {
        "trace_files": len(files), "lines": len(lines), "lines_by_rank": dict(by_rank),
        "max_index": max(int(r["index"]) for r in lines) if lines else None,
        "streams": dict(sorted({s: sum(r["stream"] == s for r in lines) for s in {r["stream"] for r in lines}}.items())),
        "C1_epoch0": {"pass": not c1, "problems": c1[:10]},
        "C2_ranks": {"pass": not c2, "problems": c2[:10], "need": need},
        "C3_content": {"pass": not c3, "problems": c3[:10], "compared": len(lines)},
        "control_C3_seed43": {"fired": bool(ctl_c3), "mismatches": len(ctl_c3), "of": len(lines)},
        "control_C2_ranks_swapped": {"fired": bool(ctl_c2), "problems": ctl_c2[:4]},
    }
    rep["pass"] = (rep["C1_epoch0"]["pass"] and rep["C2_ranks"]["pass"] and rep["C3_content"]["pass"]
                   and rep["control_C3_seed43"]["fired"] and rep["control_C2_ranks_swapped"]["fired"])
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("expect")
    e.add_argument("--code", required=True)
    e.add_argument("--root", required=True)
    e.add_argument("--val-root", default="/data/enric/data/TerraMesh/val")
    e.add_argument("--n", type=int, default=1024)
    e.add_argument("--seed", type=int, default=None)
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--trace", required=True)
    c.add_argument("--expect", required=True)
    c.add_argument("--control", required=True)
    c.add_argument("--updates", type=int, default=40)
    c.add_argument("--accum", type=int, default=8)
    c.add_argument("--ranks", type=int, default=2)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    expect(a) if a.cmd == "expect" else compare(a)


if __name__ == "__main__":
    main()
