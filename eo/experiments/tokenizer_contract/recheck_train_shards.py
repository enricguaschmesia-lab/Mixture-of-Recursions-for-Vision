#!/usr/bin/env python
"""Re-encode TerraMesh train (or val) shards and compare them with stored tokens, per card (mor env).

Written for the train-split rebuild of 2026-12-03 (the only full root was lost with g49): before the bulk
encode, the card that will encode must reproduce stored tokens. Same card type as the reference: equality.
Another card type: ~5e-5 of tokens differ, each one FSQ digit moved by one level (bin-boundary flips).

    python recheck_train_shards.py train --ref-out OUT --shards majortom_shard_000004.tar ... \
        --work WORK --listing hf_train_listing.json --revision SHA [--expect-gpu A100] [--control precision]
    python recheck_train_shards.py val --val-root ROOT --shards majortom_shard_000001.tar ... [--control precision]

train: the raw tars are downloaded at the pinned revision (sha256 against the listing, train_split._fetch),
encoded by train_split.encode_shard exactly as encode_loop does, and compared with OUT/<MOD>_tok224/shards/.
val: train_split.verify_val (C1) with the same report and controls.

Controls, each must FAIL the comparison it is paired with:
  precision  terratorch's float32 matmul precision "medium" left in place (cudnn TF32 on): on an A100 this
             flipped 0.4-4.9% of tokens (2026-10-25). No effect on Volta/Maxwell, which have no TF32.
  offset     +1000 DN on every S2L2A band: the BOA offset the train split does not carry (NDVI follows).
  crop       the window at offset 0 instead of the centre.
Exit 0 iff every shard and modality is within --max-rate and, unless --any-digit, every differing token is
one FSQ digit moved by one level.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
LEVELS = {15360: (8, 8, 8, 6, 5), 4375: (7, 5, 5, 5, 5)}


def fsq_digits(ids: np.ndarray, levels) -> np.ndarray:
    """(n,) ids -> (n, len(levels)) digits; terratorch's basis is cumprod([1] + levels[:-1])."""
    basis = np.cumprod([1] + list(levels[:-1]))
    return (ids[:, None].astype(np.int64) // basis) % np.asarray(levels)


def classify(a: np.ndarray, b: np.ndarray, codebook: int) -> dict:
    """Differing tokens of a and b, by how many FSQ digits moved and by how much."""
    d = a != b
    out = {"tokens": int(d.size), "differ": int(d.sum()), "rate": float(d.mean()),
           "rows_differ": int(d.any(axis=1).sum()), "max_per_row": int(d.sum(axis=1).max()) if d.size else 0}
    if out["differ"]:
        da, db = fsq_digits(a[d], LEVELS[codebook]), fsq_digits(b[d], LEVELS[codebook])
        moved = (da != db).sum(axis=1)
        step = np.abs(da - db).max(axis=1)
        out["one_digit_one_level"] = int(((moved == 1) & (step == 1)).sum())
        out["other"] = int(out["differ"] - out["one_digit_one_level"])
        out["digits_moved_hist"] = {int(k): int(v) for k, v in zip(*np.unique(moved, return_counts=True))}
    else:
        out["one_digit_one_level"], out["other"] = 0, 0
    return out


def apply_control(TS, control: str | None) -> int | None:
    """Break the contract on purpose. Returns the crop offset to pass (None = the contract's)."""
    if control in (None, "none"):
        return None
    if control == "precision":
        import torch
        orig = TS.load_tokenizers

        def lowered(*a, **k):
            toks = orig(*a, **k)                       # builds, then strict_fp32()
            torch.set_float32_matmul_precision("medium")   # what importing terratorch does
            torch.backends.cudnn.allow_tf32 = True
            return toks
        TS.load_tokenizers = lowered
        TS.assert_strict_fp32 = lambda: None
        return None
    if control == "offset":
        orig_iter = TS._iter_tar

        def with_offset(root, mod, shard, with_cloud_every=0):
            for item in orig_iter(root, mod, shard, with_cloud_every):
                if mod != "S2L2A":
                    yield item
                    continue
                stem, arr, *rest = item
                hi = np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.integer) else np.inf
                bumped = np.clip(arr.astype(np.float64) + 1000, None, hi).astype(arr.dtype)
                yield (stem, bumped, *rest)
        TS._iter_tar = with_offset
        return None
    if control == "crop":
        return 0
    raise SystemExit(f"unknown control {control!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("train", "val"))
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--ref-out", type=Path, help="train: an OUT with <MOD>_tok224/shards/ and tok_index.parquet")
    ap.add_argument("--val-root", type=Path, help="val: the root whose tokens.npy rows are the reference")
    ap.add_argument("--work", type=Path, help="train: where the raw tars go")
    ap.add_argument("--listing", type=Path)
    ap.add_argument("--revision")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--expect-gpu", default=None)
    ap.add_argument("--control", default=None, choices=("none", "precision", "offset", "crop"))
    ap.add_argument("--max-rate", type=float, default=0.0)
    ap.add_argument("--any-digit", action="store_true", help="do not require one-digit-one-level flips")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(a.repo))
    import pandas as pd
    from eo.terramesh_tok import contract as C
    from eo.terramesh_tok import train_split as TS

    crop_off = apply_control(TS, a.control)
    gpu = TS.setup_gpu(a.expect_gpu)
    rep = {"mode": a.mode, "gpu": gpu, "control": a.control, "code": TS.git_rev(), "shards": {},
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    if a.mode == "val":
        r = TS.verify_val(a.val_root, a.shards, a.device, a.expect_gpu, crop_off=crop_off)
        rep["shards"] = r["shards"]
        rep["note"] = "val mode: train_split.verify_val's rates (C1); no digit classification"
    else:
        files = json.loads(a.listing.read_text())["files"]
        base = f"https://huggingface.co/datasets/{TS.HF_REPO}/resolve/{a.revision}/train"
        index = pd.read_parquet(a.ref_out / "tok_index.parquet")
        by_shard = {s: g.sort_values("row").stem.tolist() for s, g in index.groupby("source_shard")}
        toks = TS.load_tokenizers(a.device)
        for shard in a.shards:
            t0, nb = time.time(), 0
            for m in TS.raw_mods(shard):
                f = files[m][shard]
                TS._fetch(f"{base}/{m}/{shard}", a.work / m / shard, f["size"], f["sha256"], conns=a.conns)
                nb += f["size"]
            dl = time.time() - t0
            t1 = time.time()
            res, _, secs = TS.encode_shard(a.work, shard, toks, a.device, by_shard[shard], crop_off=crop_off)
            enc = time.time() - t1
            sr = {"download_s": round(dl, 1), "download_GB": round(nb / 1e9, 3),
                  "download_MBps": round(nb / 1e6 / max(dl, 1e-9), 1), "encode_s": round(enc, 1),
                  "rows": len(by_shard[shard]), "mods": {}}
            for mod, (tk, _) in res.items():
                ref = np.load(a.ref_out / C.tok_dir_name(mod) / "shards" / shard.replace(".tar", ".npy"))
                if ref.shape != tk.shape:
                    raise RuntimeError(f"{mod}/{shard}: re-encoded {tk.shape}, reference {ref.shape}")
                sr["mods"][mod] = {**classify(tk, ref, C.CODEBOOK[mod]),
                                   "scenes_per_s": round(len(tk) / secs[mod], 1)}
            rep["shards"][shard] = sr
            print(shard, json.dumps(sr), flush=True)
            if not a.keep_raw:
                for m in TS.raw_mods(shard):
                    (a.work / m / shard).unlink(missing_ok=True)
    worst, bad_digit = 0.0, 0
    for sr in rep["shards"].values():
        mods = sr["mods"] if "mods" in sr else sr
        for v in mods.values():
            worst = max(worst, v["rate"])
            bad_digit += v.get("other", 0)
    rep["worst_rate"], rep["max_rate_allowed"], rep["non_unit_flips"] = worst, a.max_rate, bad_digit
    rep["pass"] = bool(worst <= a.max_rate and (a.any_digit or bad_digit == 0))
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    TS.atomic_json(rep, a.report)
    print(("PASS" if rep["pass"] else "FAIL") + f": worst rate {worst:.3e} (allowed {a.max_rate}), "
          f"{bad_digit} flips other than one digit by one level; control {a.control}", flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
