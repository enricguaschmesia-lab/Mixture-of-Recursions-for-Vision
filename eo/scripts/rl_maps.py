#!/usr/bin/env python
"""Paper C flagship 2, the map task's files and decodes (docs/plans/paper_c_rl.md §5 M1, "M1's implementation"). `.venv`.

    # RL18's 32 training patches (CPU): default_rng(20261212).permutation(1200)[:32] over the pinned patches in the views
    # table's order (M0's convention)
    python eo/scripts/rl_maps.py patches --out /data/enric/reports/paper_c/rl/m1/rl18_patches.npz
    # RL18's counts file (CPU): M0's train decode (482 patches x K = 8 at view 0, the same start), each patch's vote
    # counted against its label
    python eo/scripts/rl_maps.py counts-m0 --m0 /data/enric/reports/paper_c/rl/m0 --out /data/enric/reports/paper_c/rl/m1/counts_m0.npz
    # M2's counts file (GPU): the start's K = 8 decode of the 1,200 pinned patches in their epoch-0 views
    python eo/scripts/rl_maps.py counts --save <checkpoint> --init-from <base> --out <npz> [--precision fp32|bf16]
    # a read decode (GPU): a save's K maps of the patch file's patches at view 0, rewards at a counts file's weights
    python eo/scripts/rl_maps.py decode --save <checkpoint> --init-from <base> --patches <npz> --counts <npz> \
        --seed 0 --out <prefix> [--precision fp32|bf16]

Generation is the reads' generator (eo.eval.seg.generate_views, eval_seg.py generate's), after eo.eval.seg.cache_check
and its control (M0's refusal rule); decoding is eo/rl/maps.decode (fp32). Every file is written once, with a json record
beside it (its npz's SHA-256 included). On lts4: --seg-root, --tokenizer-root and A2_MAPS_ROOT name the pushed copies.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CONFIG = "eo_seg/s70j_b4375_rl"
SEG_ROOT = Path("/data/enric/data/geobench2")
N_PINNED = 1200
PATCH_SEED = 20261212
N_PATCHES = 32
K = 8


def commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def pinned(seg_root: Path):
    """The views table and the 1,200 pinned training patches (sample_idx) in the table's order (first appearance)."""
    import pandas as pd
    v = pd.read_parquet(Path(seg_root) / "pastis" / "tok" / "views.parquet")
    t = v[(v.split == "train") & (v.in_pinned == True)]                                     # noqa: E712
    order = np.asarray(list(dict.fromkeys(t.sample_idx.tolist())), np.int64)
    if len(order) != N_PINNED:
        raise SystemExit(f"{len(order)} pinned training patches, not {N_PINNED}")
    return t, order


def write_once(out: Path, arrays: dict, doc: dict) -> dict:
    from eo.rl.reward import sha256_file
    npz = out.with_suffix(".npz")
    if npz.exists() or out.with_suffix(".json").exists():
        raise SystemExit(f"{npz} exists: written once")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **arrays)
    doc = {**doc, "npz_sha256": sha256_file(npz), "fork_commit": commit(), "host": socket.gethostname(),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(f"wrote {npz} ({doc['npz_sha256'][:12]})", flush=True)
    return doc


# ============================================================================== CPU: RL18's patches and counts
def cmd_patches(a) -> int:
    t, order = pinned(Path(a.seg_root))
    pos = np.random.default_rng(PATCH_SEED).permutation(N_PINNED)[:N_PATCHES]
    sidx = order[pos]
    k0 = t[t.k == 0].set_index("sample_idx")
    write_once(Path(a.out), {"sample_idx": sidx, "sample_id": k0.loc[sidx, "sample_id"].to_numpy(np.int64),
                             "view0": k0.loc[sidx, "view"].to_numpy(np.int64)},
               {"what": "Paper C flagship 2, RL18's training patches (docs/plans/paper_c_rl.md §5, M1's implementation)",
                "rule": f"numpy.random.default_rng({PATCH_SEED}).permutation({N_PINNED})[:{N_PATCHES}] over the pinned "
                        "training patches in the views table's order (first appearance in views.parquet, split train, "
                        "in_pinned); view0 is each patch's k = 0 view",
                "n": N_PATCHES, "positions": pos.tolist(), "sample_idx": sidx.tolist(), "seg_root": str(a.seg_root)})
    return 0


def cmd_counts_m0(a) -> int:
    from eo.rl import maps as MP
    from eo.rl import reward as RW
    m0 = Path(a.m0)
    rec = json.loads((m0 / "train_gen" / "record.json").read_text())
    dec = json.loads((m0 / "train_dec" / "decode.json").read_text())
    if rec.get("task") != "pastis" or rec.get("arm") != MP.ARM or int(rec["k"]) != K or rec.get("split") != "train":
        raise SystemExit(f"{m0}/train_gen is not PASTIS-7's training generation on {MP.ARM} at K = {K}")
    if dec.get("codes_sha256") != RW.sha256_file(m0 / "train_gen" / "codes.npy"):
        raise SystemExit(f"{m0}/train_dec was not decoded from train_gen's codes")
    maps = np.load(m0 / "train_dec" / "classmaps.npy", mmap_mode="r")
    views = np.asarray(rec["views"], np.int64)
    if maps.shape[:2] != (len(views), K) or list(dec["views"]) != rec["views"]:
        raise SystemExit(f"classmaps {maps.shape} for {len(views)} views")
    t, _ = pinned(Path(a.seg_root))
    tv = t.set_index("view")
    if not np.isin(views, tv.index.values).all() or (tv.loc[views, "k"].values != 0).any():
        raise SystemExit("M0's views are not pinned training views at k = 0")
    sidx = tv.loc[views, "sample_idx"].to_numpy(np.int64)
    sid = tv.loc[views, "sample_id"].to_numpy(np.int64)
    C, ignore = MP.task_classes()
    truth = MP.Truth()
    entries = np.zeros((len(views), C, 3), np.int64)
    for i in range(len(views)):
        mv = np.asarray(maps[i])
        lab = truth.served(int(sid[i]), 0)
        entries[i] = RW.seg_counts(RW.map_vote(mv[None], C)[:, None], lab[None], C, ignore)[0, 0]
    write_once(Path(a.out), {"entries": entries, "sample_idx": sidx, "sample_id": sid, "view": views},
               {"what": "Paper C flagship 2, RL18's counts file: M0's train decode, each patch's K = 8 vote counted "
                        "against its label at view 0 (docs/plans/paper_c_rl.md §5, M1's implementation)",
                "task": "maps", "k": K, "n": int(len(views)), "classes": C, "ignore": ignore,
                "start_weights_sha256": rec["checkpoint_sha256"], "start": rec["checkpoint"],
                "source": {"generation": str(m0 / "train_gen"), "codes_sha256": dec["codes_sha256"],
                           "classmaps": str(m0 / "train_dec" / "classmaps.npy"),
                           "classmaps_sha256": RW.sha256_file(m0 / "train_dec" / "classmaps.npy"),
                           "generation_precision": rec.get("precision"), "generation_gpu": rec.get("gpu"),
                           "generation_seed": rec.get("seed")},
                "labels": {"root": truth.root, "sha256": truth.labels_sha256}, "order": "M0's generation order"})
    return 0


# ============================================================================== GPU: decodes
def _setup(a):
    """The device, the precision's autocast, and the model of a save, built as eval and as M0 built it."""
    import torch
    from eo.finetune.init import _weights, build_finetuned
    from eo.rl.reward import sha256_file
    dev_name = "cpu"
    if torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
        if "TITAN V" in dev_name:
            raise SystemExit("refusing the TITAN V (it stalls under load)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    ac = {"fp32": None, "bf16": torch.bfloat16}[a.precision]
    ovr = [f"finetune.init_from={a.init_from}", f"finetune.continue_from={a.save}", "learning_rate=0",
           "rl.counts=null", "rl.counts_sha256=null", "rl.kl_guard=null", f"seg.root={a.seg_root}"] + list(a.override)
    model, cfg = build_finetuned(a.config, a.save, device=device, overrides=ovr)
    model.float()                               # the weights at fp32; bf16 runs under autocast, as training does
    return {"torch": torch, "device": device, "dev_name": dev_name, "ac": ac, "model": model, "cfg": cfg,
            "overrides": ovr, "save_sha256": sha256_file(_weights(Path(a.save)))}


def _dataset(cfg):
    from eo.data import seg_dataset as SD
    from eo.rl import maps as MP
    spec = SD.spec_from_cfg(cfg, "train")
    if (spec.task, spec.frames, spec.arm, spec.split, spec.in_pinned) != ("pastis", "p7", MP.ARM, "train", True):
        raise SystemExit(f"the training spec is {spec}, not PASTIS-7's pinned training patches on {MP.ARM}")
    return SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))


def _generate(env, ds, views, k, seed, batch):
    """eval_seg's generator on these views, after the KV-cache check and its control (M0's refusal)."""
    torch = env["torch"]
    from eo.eval import seg as SEG
    model, device, ac = env["model"], env["device"], env["ac"]
    pr = [ds.prompt(int(v)) for v in views[:8]]
    ids = torch.stack([p[0] for p in pr]).to(device)
    pos = torch.stack([p[1] for p in pr]).to(device)
    slot = ds.lay.slot(ds.spec.arm)
    sp = ds.step_positions().to(device)
    cc = SEG.cache_check(model, ids, pos, slot, 6, autocast=ac, step_positions=sp)
    cx = SEG.cache_check(model, ids, pos, slot, 6, autocast=ac, cache_offset=1, step_positions=sp)
    if not (cc["within"] and cc["codes_in_slot"] and cx["max_abs_logit_diff"] > cc["tol"]):
        raise SystemExit(f"refused: the cache check fails or its control does not fire ({cc}, control {cx})")
    t0 = time.time()
    res = SEG.generate_views(model, ds, np.asarray(views, np.int64), "full", k, False, 1.0, seed, batch, device,
                             autocast=ac)
    return res, {"cache_check": cc, "cache_check_control": cx, "generation_seconds": time.time() - t0}


def _tokenizer(a, env):
    from eo.rl import maps as MP
    return MP.load_tokenizer(MP.ARM, env["device"], root=a.tokenizer_root)


def cmd_counts(a) -> int:
    from eo.rl import maps as MP
    from eo.rl import reward as RW
    env = _setup(a)
    ds = _dataset(env["cfg"])
    samples = np.asarray(ds.samples, np.int64)
    if a.limit:
        samples = samples[: a.limit]
    views = np.asarray([ds.draw_view(int(s), 0) for s in samples], np.int64)
    tv = ds.views.set_index("view")
    res, chk = _generate(env, ds, views, K, a.seed, a.batch)
    tok = _tokenizer(a, env)
    C, ignore = MP.task_classes()
    truth = MP.Truth()
    t0 = time.time()
    entries = np.zeros((len(views), C, 3), np.int64)
    per = np.zeros((len(views), K, C, 3), np.int64)
    for i, v in enumerate(views):
        mv = MP.decode(tok, res["codes"][i].astype(np.int64))
        lab = truth.served(int(tv.loc[v, "sample_id"]), int(tv.loc[v, "k"]))
        per[i] = RW.seg_counts(mv[None], lab[None], C, ignore)[0]
        entries[i] = RW.seg_counts(RW.map_vote(mv[None], C)[:, None], lab[None], C, ignore)[0, 0]
    write_once(Path(a.out), {"entries": entries, "sample_idx": samples, "view": views,
                             "sample_id": tv.loc[views, "sample_id"].to_numpy(np.int64),
                             "k": tv.loc[views, "k"].to_numpy(np.int64), "codes": res["codes"],
                             "sample_counts": per},
               {"what": "Paper C flagship 2, a map counts file: the start's K = 8 decode of the pinned training patches "
                        "in their epoch-0 views, each patch's vote counted against its label in the view's frame "
                        "(docs/plans/paper_c_rl.md §3.2, §5 M2)",
                "task": "maps", "k": K, "n": int(len(views)), "classes": C, "ignore": ignore,
                "start": str(a.save), "start_weights_sha256": env["save_sha256"], "init_from": str(a.init_from),
                "config": a.config, "overrides": env["overrides"], "seed": a.seed, "batch": a.batch,
                "precision": a.precision, "device": env["dev_name"], "limit": a.limit, **chk,
                "decode_seconds": time.time() - t0, "tokenizer": tok.frozen,
                "labels": {"root": truth.root, "sha256": truth.labels_sha256},
                "order": "the dataset's training patches (sorted sample_idx), each in draw_view(sample, 0)"})
    return 0


def cmd_decode(a) -> int:
    from eo.rl import maps as MP
    from eo.rl import reward as RW
    env = _setup(a)
    ds = _dataset(env["cfg"])
    p = np.load(a.patches)
    views = np.asarray(p["view0"], np.int64)
    tv = ds.views.set_index("view")
    if (tv.loc[views, "k"].values != 0).any() or not np.array_equal(tv.loc[views, "sample_idx"].values, p["sample_idx"]):
        raise SystemExit(f"{a.patches}: view0 is not each patch's k = 0 view")
    res, chk = _generate(env, ds, views, a.k, a.seed, a.batch)
    tok = _tokenizer(a, env)
    C, ignore = MP.task_classes()
    truth = MP.Truth()
    counts = RW.MapCounts.from_npz(a.counts, ignore)
    hit, fa = counts.weights()
    t0 = time.time()
    maps = np.stack([MP.decode(tok, res["codes"][i].astype(np.int64)) for i in range(len(views))])
    labels = np.stack([truth.served(int(s), 0) for s in p["sample_id"]])
    cnt = RW.seg_counts(maps, labels, C, ignore)
    R = RW.map_reward(cnt, hit, fa)
    vc = RW.seg_counts(RW.map_vote(maps, C)[:, None], labels, C, ignore)[:, 0]
    tp, fp, fn = (vc.sum(0)[:, i].astype(np.float64) for i in range(3))
    U = tp + fp + fn
    ok = (U > 0) & (np.arange(C) != (ignore if ignore is not None else -1))
    vote_miou = float(100 * (tp[ok] / U[ok]).mean())
    write_once(Path(a.out), {"codes": res["codes"], "maps": maps, "R": R, "sample_idx": p["sample_idx"],
                             "sample_id": p["sample_id"], "view": views},
               {"what": "Paper C flagship 2, a read decode on maps (eo/scripts/rl_maps.py decode; RL18's read)",
                "save": str(a.save), "save_weights_sha256": env["save_sha256"], "init_from": str(a.init_from),
                "config": a.config, "overrides": env["overrides"], "patches": str(a.patches),
                "patches_sha256": RW.sha256_file(a.patches), "counts": str(a.counts),
                "counts_sha256": RW.sha256_file(a.counts), "view": 0, "k": a.k, "seed": a.seed, "batch": a.batch,
                "seed_rule": "eo.eval.seg.generate_views: seed * 1_000_003 + j * 7919 + batch start",
                "precision": a.precision, "device": env["dev_name"], **chk, "decode_seconds": time.time() - t0,
                "mean_reward": float(R.mean()), "per_patch_mean_reward": R.mean(1).tolist(),
                "vote_miou_points": vote_miou, "tokenizer": tok.frozen,
                "labels": {"root": truth.root, "sha256": truth.labels_sha256}})
    print(json.dumps({"save": str(a.save), "seed": a.seed, "mean_reward": float(R.mean()), "vote_miou": vote_miou}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("patches")
    x.add_argument("--out", required=True)
    x.add_argument("--seg-root", default=str(SEG_ROOT))
    x = sub.add_parser("counts-m0")
    x.add_argument("--m0", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--seg-root", default=str(SEG_ROOT))
    for name in ("counts", "decode"):
        x = sub.add_parser(name)
        x.add_argument("--save", required=True)
        x.add_argument("--init-from", required=True)
        x.add_argument("--out", required=True)
        x.add_argument("--config", default=CONFIG)
        x.add_argument("--seg-root", default=str(SEG_ROOT))
        x.add_argument("--tokenizer-root", default=None)
        x.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--batch", type=int, default=32)
        x.add_argument("--override", action="append", default=[])
        if name == "counts":
            x.add_argument("--limit", type=int, default=0)
        else:
            x.add_argument("--patches", required=True)
            x.add_argument("--counts", required=True)
            x.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    return {"patches": cmd_patches, "counts-m0": cmd_counts_m0, "counts": cmd_counts, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
