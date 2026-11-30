#!/usr/bin/env python
"""Pack and tokenize GEO-Bench-2's BigEarthNet v2 (A4, BEN v2 Step 2; `a2seg` env).

    python eo/scripts/tokenize_benv2.py pack [--workers 8]                       # CPU
    python eo/scripts/tokenize_benv2.py inputs --modality S2L2A --expect-gpu "GTX TITAN X"
    python eo/scripts/tokenize_benv2.py inputs --modality S1GRD --expect-gpu "GTX TITAN X"

pack    reads all 28,000 tortilla positions once and writes them AS STORED, in position order (no resampling,
        scaling, reordering or NaN filling: that is the contract's, eo/geobench/benv2.py):
            <benv2>/packed/S2.npy       (28000, 12, 120, 120) uint16
                          /S1_vhvv.npy  (28000, 2, 120, 120) float32 dB, the file's (VH, VV) order
                          /metadata.json  the source file, its sha256, the arrays' sha256
            <benv2>/tok/index.parquet   row = tortilla position: split, patch_id, date, lat, lon, country
                       /labels19.npy    (28000, 19) int8, canonical order; test rows -1 (never read here)
inputs  TerraMind's S2L2A or S1GRD tokenizer on every row, from the packed arrays, through eo/geobench/benv2.py's
        contract (one bilinear 120 -> 224, v1 stats; S1 reordered to (VV, VH)). Batch 32, the tail padded by
        repeating the chunk's first row (tokens are bit-reproducible only at a fixed batch shape); TF32 off after
        terratorch's import; one card per artifact.
            <benv2>/tok/<MOD>_tok224/tokens.npy  (28000, 196) uint16
                                    /present.npy (28000,) bool
                                    /metadata.json
Resumable and atomic per chunk, as tokenize_kurosiwo.py. Test rows' inputs are tokenized; their labels are not read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eo.geobench import benv2 as B  # noqa: E402

#: CHUNK rows' encoder input is built on the card at once: 256 S2 rows are 0.6 GB at 224 px. 1,024 (2.5 GB, plus the
#: standardization's temporaries and the previous chunk's input) ran the GTX Titan X's 12 GB out of memory on the
#: second chunk (2026-11-30). A multiple of BATCH, so every batch holds the same 32 rows whatever the chunk.
BATCH, CHUNK, N = 32, 256, sum(B.COUNTS.values())
assert CHUNK % BATCH == 0


def _commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def _sha256(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def _pack_worker(args) -> tuple[int, int, int]:
    """Write positions [lo, hi) into the preallocated arrays; return (lo, hi, non-finite S1 pixels)."""
    lo, hi = args
    s2 = np.load(B.PACKED / "S2.npy.tmp", mmap_mode="r+")
    s1 = np.load(B.PACKED / "S1_vhvv.npy.tmp", mmap_mode="r+")
    bad = 0
    for p in range(lo, hi):
        smp = B.sample(p)
        s2[p] = smp["s2"]
        s1[p] = smp["s1"]
        bad += int((~np.isfinite(smp["s1"])).sum())
    s2.flush()
    s1.flush()
    return lo, hi, bad


def cmd_pack(a) -> None:
    from multiprocessing import get_context
    import pandas as pd
    B.PACKED.mkdir(parents=True, exist_ok=True)
    B.TOK_ROOT.mkdir(parents=True, exist_ok=True)
    if (B.PACKED / "metadata.json").exists():
        raise SystemExit(f"{B.PACKED} is already packed; move it aside to repack")
    t0 = time.time()
    tab = B.table()
    assert len(tab) == N and (tab.pos.values == np.arange(N)).all()
    s2 = np.lib.format.open_memmap(B.PACKED / "S2.npy.tmp", mode="w+", dtype=np.uint16, shape=(N, 12, B.NATIVE, B.NATIVE))
    s1 = np.lib.format.open_memmap(B.PACKED / "S1_vhvv.npy.tmp", mode="w+", dtype=np.float32,
                                   shape=(N, 2, B.NATIVE, B.NATIVE))
    del s2, s1
    step = 250
    jobs = [(lo, min(lo + step, N)) for lo in range(0, N, step)]
    bad = 0
    with get_context("fork").Pool(a.workers) as pool:
        for k, (lo, hi, nb) in enumerate(pool.imap_unordered(_pack_worker, jobs)):
            bad += nb
            if k % 10 == 0:
                print(f"  {k + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s", flush=True)
    os.replace(B.PACKED / "S2.npy.tmp", B.PACKED / "S2.npy")
    os.replace(B.PACKED / "S1_vhvv.npy.tmp", B.PACKED / "S1_vhvv.npy")
    lab = np.stack(tab.pop("labels19").values).astype(np.int8)
    np.save(B.TOK_ROOT / "labels19.npy", lab)
    tab.insert(0, "row", tab.pos.values)
    tab.to_parquet(B.TOK_ROOT / "index.parquet", index=False)
    meta = {"source": {"tortilla": str(B.FILE), "sha256": B.SHA256, "revision": B.REV},
            "rows": N, "counts": B.COUNTS, "order": "tortilla position", "s1_band_order": list(B.S1_FILE_ORDER),
            "s2_band_order": list(B.S2_FILE_ORDER), "as_stored": True, "s1_nonfinite_pixels": bad,
            "sha256": {f: _sha256(B.PACKED / f) for f in ("S2.npy", "S1_vhvv.npy")},
            "index_sha256": _sha256(B.TOK_ROOT / "index.parquet"), "labels19_sha256": _sha256(B.TOK_ROOT / "labels19.npy"),
            "test_labels": "not read (labels19 = -1 on every test row)", "fork_commit": _commit(),
            "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (B.PACKED / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


def encode_fixed(tok, x: torch.Tensor) -> np.ndarray:
    from eo.terramesh_tok import preprocess as P, tokenizers as T
    out = []
    for s in range(0, len(x), BATCH):
        xb = x[s:s + BATCH]
        n = len(xb)
        if n < BATCH:
            xb = torch.cat([xb, xb[:1].expand(BATCH - n, *xb.shape[1:])])
        out.append(P.flatten_tokens(T.encode(tok, xb)).cpu().numpy()[:n])
    return np.concatenate(out)


def encoder_input(mod: str, rows: np.ndarray, *, control: str | None = None) -> tuple[torch.Tensor, int]:
    """The contract's encoder input for packed rows `rows` (sorted). `control` names a broken variant for the gate."""
    if mod == "S2L2A":
        x = np.load(B.PACKED / "S2.npy", mmap_mode="r")[rows]
        if control == "reversed":
            return B.s2_input(x, band_perm=list(range(12))[::-1]), 0
        return B.s2_input(x), 0
    x = np.load(B.PACKED / "S1_vhvv.npy", mmap_mode="r")[rows]
    return B.s1_input(x, swap=(control == "swap"))


def cmd_inputs(a) -> None:
    from eo.terramesh_tok import contract as C, tokenizers as T
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    mod = a.modality
    pmeta = json.loads((B.PACKED / "metadata.json").read_text())
    tok = T.build(mod, "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = B.TOK_ROOT / C.tok_dir_name(mod)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").exists():
        prev_gpu = json.loads((out / "metadata.json").read_text()).get("gpu")
        if prev_gpu and prev_gpu != gpu:
            raise SystemExit(f"{out} was written on {prev_gpu}; refusing to add rows from {gpu}")
    tpath, ppath = out / "tokens.npy", out / "present.npy"
    tokens = (np.load(tpath, mmap_mode="r+") if tpath.exists()
              else np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(N, C.TOKENS_PER_SAMPLE)))
    present = np.load(ppath) if ppath.exists() else np.zeros(N, bool)
    todo = np.flatnonzero(~present)
    if a.limit:
        todo = todo[: a.limit]
    print(f"benv2 {mod}: {N} rows, {len(todo)} to go, on {gpu}", flush=True)
    t0, nonfinite = time.time(), 0
    for c0 in range(0, len(todo), CHUNK):
        rows = todo[c0:c0 + CHUNK]
        x, nb = encoder_input(mod, rows)
        nonfinite += nb
        t = encode_fixed(tok, x)
        del x                                           # before the next chunk's input is built
        assert t.shape == (len(rows), C.TOKENS_PER_SAMPLE) and t.min() >= 0 and t.max() < C.CODEBOOK[mod]
        tokens[rows] = t.astype(np.uint16)
        tokens.flush()
        present[rows] = True
        with open(str(ppath) + ".tmp", "wb") as fh:
            np.save(fh, present)
        os.replace(str(ppath) + ".tmp", ppath)
        done = c0 + len(rows)
        print(f"  {done}/{len(todo)}  {done / (time.time() - t0):.1f} rows/s", flush=True)
    tk = np.asarray(tokens[present])
    meta = {"task": "benv2", "modality": mod, "n_rows": N, "n_present": int(present.sum()),
            "complete": bool(present.all()), "tokenizer": C.TOKENIZER[mod], "crop": C.CROP,
            "tokens_per_sample": C.TOKENS_PER_SAMPLE,
            "contract": ("eo/geobench/benv2.py: one bilinear 120 -> 224 (align_corners False), v1 stats; "
                         + ("S1 (VH, VV) -> (VV, VH), dB, non-finite -> v1 mean before the interpolation"
                            if mod == "S1GRD" else "S2 DN as stored, no offset added or removed")),
            "nonfinite_filled_this_pass": nonfinite, "batch": BATCH, "tail_padding": "first row repeated",
            "tf32": False, "flatten_order": C.FLATTEN_ORDER,
            "token_min": int(tk.min()) if len(tk) else None, "token_max": int(tk.max()) if len(tk) else None,
            "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": _commit(),
            "packed": {"dir": str(B.PACKED), "sha256": pmeta["sha256"]}, "index": str(B.TOK_ROOT / "index.parquet"),
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(str(out / "metadata.json") + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(str(out / "metadata.json") + ".tmp", out / "metadata.json")
    print(json.dumps({k: meta[k] for k in ("n_present", "complete", "codes_used", "token_min", "token_max")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("inputs")
    p.add_argument("--modality", required=True, choices=("S2L2A", "S1GRD"))
    p.add_argument("--expect-gpu", default="GTX TITAN X")
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"pack": cmd_pack, "inputs": cmd_inputs}[a.cmd](a)


if __name__ == "__main__":
    main()
