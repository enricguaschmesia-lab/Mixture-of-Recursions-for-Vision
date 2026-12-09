#!/usr/bin/env python
"""Paper C flagship 2: the RL run's held-out rows, and its counts window's first decisions (docs/plans/paper_c_rl.md
§3.2, R1, R2). `.venv`; `decode` on one GPU (never the TITAN V) or the CPU.

    # R2's train-dev rows: default_rng(20261204).permutation(20000)[:2000] over BEN v2's training rows in index order
    python eo/scripts/rl_counts.py train-dev --out /data/enric/reports/paper_c/rl/train_dev_rows.npy
    # RL12's smoke: 64 of the RL training rows (default_rng(20261205)), and the file holding out every other training row
    python eo/scripts/rl_counts.py smoke-rows --train-dev <train_dev_rows.npy> --out <dir>
    # the counts' first decisions: the start save decodes every RL training input at K = 8, in the condition and view its
    # epoch-0 draw gives it, the prompt cut from its own training example exactly as RLTrainer cuts it
    python eo/scripts/rl_counts.py decode --start <O4b checkpoint-3756> --out <counts npz> [--autocast bf16]

`decode` writes <out>.npz (rows, cond, truth and decision masks, the sample frequencies, the held-out rows) and <out>.json
(provenance: the start's weights SHA-256, which preflight's RL check and RLTrainer hold the run to, the train-dev file's,
K, the seeds, the card, the cache check, the vote's macro F1 at 0.5 per condition). The npz is written once.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

BASE = "/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960"
BENV2_ROOT = "/data/enric/data/geobench2/benv2/tok"
TRAIN_DEV_SEED, N_TRAIN_DEV = 20261204, 2000
SMOKE_SEED, N_SMOKE = 20261205, 64


def _write_rows(out: Path, rows: np.ndarray, doc: dict) -> None:
    from eo.rl.reward import sha256_file
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} exists: a row file is written once")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, rows.astype(np.int64))
    doc = {**doc, "n": int(len(rows)), "sha256": sha256_file(out),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname()}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


def cmd_train_dev(a) -> int:
    from eo.data.ben_dataset import load_index_v2
    idx = load_index_v2(a.root)
    train = np.flatnonzero(idx["train"].to_numpy(bool))
    if len(train) != 20000:
        sys.exit(f"BEN v2 has {len(train)} training rows, the rule draws from 20,000")
    dev = np.sort(train[np.random.default_rng(TRAIN_DEV_SEED).permutation(len(train))[:N_TRAIN_DEV]])
    _write_rows(a.out, dev, {"what": "Paper C flagship 2, R2's train-dev rows: held out of RL's training, the set its "
                                     "settings are chosen on (docs/plans/paper_c_rl.md R2)",
                             "rule": f"numpy.random.default_rng({TRAIN_DEV_SEED}).permutation(20000)[:{N_TRAIN_DEV}] over "
                                     "BEN v2's training rows in the index's order, sorted", "root": str(a.root)})
    return 0


def cmd_smoke_rows(a) -> int:
    from eo.data.ben_dataset import load_index_v2, load_train_dev
    idx = load_index_v2(a.root)
    train = np.flatnonzero(idx["train"].to_numpy(bool))
    dev = load_train_dev(a.train_dev)
    rl_rows = np.setdiff1d(train, dev)
    smoke = np.sort(rl_rows[np.random.default_rng(SMOKE_SEED).permutation(len(rl_rows))[:N_SMOKE]])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(out / "rl12_rows.npy", smoke,
                {"what": "RL12's 64 training inputs (docs/plans/paper_c_rl.md R1)",
                 "rule": f"numpy.random.default_rng({SMOKE_SEED}).permutation(len(rl_rows))[:{N_SMOKE}] over the RL "
                         "training rows (BEN v2's training rows less R2's train-dev rows) in index order, sorted",
                 "train_dev": str(a.train_dev)})
    _write_rows(out / "rl12_holdout_rows.npy", np.setdiff1d(train, smoke),
                {"what": "RL12's held-out rows: every BEN v2 training row but the 64 (ben.train_dev of the smoke)",
                 "smoke_rows": str(out / "rl12_rows.npy")})
    return 0


def epoch0_examples(cfg, limit=None):
    """The RL training set at epoch 0, each example cut as RLTrainer cuts it."""
    import torch
    from eo.data.ben_dataset import from_config
    from eo.eval import ben as E
    from eo.rl.trainer import cut_ben_batch
    ds = from_config(cfg, "train")
    ds.set_epoch(0)
    pos = np.arange(len(ds)) if limit is None else np.sort(np.random.default_rng(0).permutation(len(ds))[:limit])
    out = []
    for p in pos:
        ex = ds[int(p)]
        batch = {k: v.unsqueeze(0) for k, v in ex.items()}
        c = cut_ben_batch(batch, ds.V)[0]
        out.append((int(ds.rows[p]), c, ds.view_for(int(p))))
    return ds, out


def cmd_decode(a) -> int:
    import torch
    from eval_ben import refusal
    from eo.eval import ben as E
    from eo.finetune.init import _weights, build_finetuned
    from eo.rl import reward as RW
    from eo.rl.sample import micro_seed, sample_ben
    out = Path(a.out)
    if out.with_suffix(".npz").exists():
        sys.exit(f"{out.with_suffix('.npz')} exists: the counts are decoded once")
    dev_name = "cpu"
    if torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
        if "TITAN V" in dev_name and not a.allow_titan_v:
            sys.exit("refusing the TITAN V (it stalls under load) without --allow-titan-v, which only a runner with a "
                     "power watchdog passes (/data/enric/reports/paper_c/rl/kit/run_counts_titanv.sh)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ac = {"none": None, "bf16": torch.bfloat16}[a.autocast]
    # The RL overlay itself, so the data is exactly the run's (its ??? keys filled with what the decode does not use).
    ovr = [f"finetune.init_from={a.init_from}", f"finetune.continue_from={a.start}", f"ben.train_dev={a.train_dev}",
           f"ben.root={a.root}", "learning_rate=0", "rl.counts=null", "rl.counts_sha256=null"] + list(a.override)
    model, cfg = build_finetuned(a.config, a.start, device=device, overrides=ovr)
    ds, exs = epoch0_examples(cfg, a.limit)
    if ds.V is not E.layout_of(model):
        sys.exit("layout mismatch")
    t0 = time.time()
    rows = np.array([r for r, _, _ in exs], np.int64)
    cond = np.array([c.cond for _, c, _ in exs])
    truth = np.array([c.truth for _, c, _ in exs], np.int64)
    dec = np.zeros(len(exs), np.int64)
    freq = np.zeros((len(exs), RW.N_CLS), np.float32)
    lens = np.array([int(c.prompt.shape[0]) for _, c, _ in exs])
    checks = {}
    for gi, L in enumerate(sorted(set(lens.tolist()))):
        idx = np.flatnonzero(lens == L)
        probe = torch.stack([exs[i][1].prompt for i in idx[:4]]).to(device)
        ppos = torch.stack([exs[i][1].positions for i in idx[:4]]).to(device)
        cc = E.cache_check(model, probe, autocast=ac, position_ids=ppos)
        why = refusal(cc, E.CACHE_TOL[a.autocast])
        if why:
            sys.exit(why)
        checks[str(L)] = cc
        for bi, b0 in enumerate(range(0, len(idx), a.batch)):
            bidx = idx[b0: b0 + a.batch]
            prompts = torch.stack([exs[i][1].prompt for i in bidx]).to(device)
            pp = torch.stack([exs[i][1].positions for i in bidx]).to(device)
            s = sample_ben(model, prompts, k=a.k, seed=micro_seed(a.seed, bi, gi), autocast=ac, position_ids=pp)
            sets = s["sets"].cpu().numpy()
            dec[bidx] = RW.bool_to_masks(RW.vote(sets))
            freq[bidx] = sets.mean(1)
        print(f"prompt length {L}: {len(idx)} inputs ({time.time() - t0:.0f} s)", flush=True)
    secs = time.time() - t0
    held = np.load(a.train_dev).astype(np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), rows=rows, cond=cond, truth=truth, dec=dec, freq=freq,
                        train_dev_rows=held)
    from eo.eval.ben import f1_macro_tm
    f1 = {c: 100 * f1_macro_tm(RW.masks_to_bool(truth[cond == c]), RW.masks_to_bool(dec[cond == c]))["macro_f1"]
          for c in sorted(set(cond.tolist()))}
    doc = {"what": "Paper C flagship 2: the counts window's first decisions (eo/scripts/rl_counts.py decode)",
           "start": str(a.start), "start_weights_sha256": RW.sha256_file(_weights(Path(a.start))),
           "init_from": str(a.init_from), "config": a.config, "overrides": ovr,
           "train_dev": str(a.train_dev), "train_dev_sha256": RW.sha256_file(a.train_dev),
           "k": a.k, "seed": a.seed, "seed_rule": "eo.rl.sample.micro_seed(seed, batch index within its group, group)",
           "batch": a.batch, "autocast": a.autocast, "device": dev_name, "host": socket.gethostname(),
           "n": int(len(rows)), "by_cond": {c: int((cond == c).sum()) for c in sorted(set(cond.tolist()))},
           "views": {str(v): int(n) for v, n in zip(*np.unique([v for _, _, v in exs], return_counts=True))},
           "orders": {str(o): int(n) for o, n in zip(*np.unique(["/".join(c.order) for _, c, _ in exs],
                                                                     return_counts=True))},
           "limit": a.limit, "cache_check": checks, "vote_macro_f1_at_0.5": f1, "seconds": round(secs, 1),
           "npz_sha256": RW.sha256_file(out.with_suffix(".npz")),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: doc[k] for k in ("n", "by_cond", "views", "orders", "vote_macro_f1_at_0.5", "seconds")}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train-dev")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--root", default=BENV2_ROOT)
    s = sub.add_parser("smoke-rows")
    s.add_argument("--train-dev", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--root", default=BENV2_ROOT)
    s = sub.add_parser("decode")
    s.add_argument("--start", required=True, help="the start save (O4b's checkpoint-3756)")
    s.add_argument("--out", type=Path, required=True, help="path without suffix: <out>.npz and <out>.json")
    s.add_argument("--config", default="eo_ben/benv2_rl")
    s.add_argument("--init-from", default=BASE)
    s.add_argument("--train-dev", default="/data/enric/reports/paper_c/rl/train_dev_rows.npy")
    s.add_argument("--root", default=BENV2_ROOT)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--autocast", choices=("none", "bf16"), default="none")
    s.add_argument("--limit", type=int, default=None, help="tests only: a sorted random subset of the inputs")
    s.add_argument("--allow-titan-v", action="store_true", help="only under a power watchdog (CLAUDE.md)")
    s.add_argument("--override", action="append", default=[], help="more Hydra overrides (e.g. seed=43 for R3)")
    a = ap.parse_args()
    return {"train-dev": cmd_train_dev, "smoke-rows": cmd_smoke_rows, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
