#!/usr/bin/env python
"""Tokenize KuroSiwo for A2 (the universal map tokenizer plan's G2, pre-registered 2026-11-29; `a2seg` env, GPU).

    python eo/scripts/tokenize_kurosiwo.py index
    python eo/scripts/tokenize_kurosiwo.py inputs --modality S1GRD --expect-gpu "GTX TITAN X"
    python eo/scripts/tokenize_kurosiwo.py inputs --modality DEM --expect-gpu "GTX TITAN X"
    python eo/scripts/tokenize_kurosiwo.py maps --arm b4375_224 --expect-gpu "GTX TITAN X"

index   writes <root>/views.parquet and inputs.parquet (eo/geobench/views.py: train 4,000 samples x 8 dihedral
        variants, val 1,000 at k = 0, test never indexed; four input rows a view: dem, pre_1, pre_2, post).
inputs  TerraMind's S1GRD or DEM tokenizer on every input row of that modality (eo/geobench/kurosiwo.py: S1 linear
        sigma0 -> dB, invalid and NaN pixels -> the contract mean; the DEM in metres), the view's dihedral variant
        applied to the native raster first. Batch 32, the tail padded by repeating the first row (tokenize_ben.py's
        rule: tokens are bit-reproducible only at a fixed batch shape); TF32 off after terratorch's import.
            <root>/<MOD>_tok224/tokens.npy  (n_inputs, 196) uint16, rows of other modalities zero
                               /present.npy (n_inputs,) bool, True on this modality's rows
                               /metadata.json
maps    the frozen map tokenizer on every view's label map (its dihedral variant), rendered with KuroSiwo's fixed
        assignment (eo.maps.palette.TASKS["kurosiwo"]), as eo/scripts/tokenize_maps.py does:
            <root>/MAP_<arm>/tokens.npy (n_views, tokens_per_map) uint16, present.npy, metadata.json
Resumable and atomic per chunk; one card per artifact. The root is <geobench2>/kurosiwo/tok (eo/geobench/views.py).
"""
from __future__ import annotations

import argparse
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
from eo.geobench import kurosiwo as K, s2 as G, sources as S, views as V  # noqa: E402

TASK = "kurosiwo"
BATCH, CHUNK = 32, 1024


def _commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def _open(out: Path, n: int, width: int, gpu: str):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").exists():                 # one card per artifact: codes can differ across cards
        prev = json.loads((out / "metadata.json").read_text()).get("gpu")
        if prev and prev != gpu:
            raise SystemExit(f"{out} was written on {prev}; refusing to add rows from {gpu}")
    tpath, ppath = out / "tokens.npy", out / "present.npy"
    if tpath.exists():
        tokens = np.load(tpath, mmap_mode="r+")
        assert tokens.shape == (n, width) and tokens.dtype == np.uint16, tokens.shape
    else:
        tokens = np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(n, width))
    present = np.load(ppath) if ppath.exists() else np.zeros(n, bool)
    return tokens, present, ppath


def _save_present(present: np.ndarray, ppath: Path) -> None:
    with open(str(ppath) + ".tmp", "wb") as fh:
        np.save(fh, present)
    os.replace(str(ppath) + ".tmp", ppath)


def _write_meta(out: Path, meta: dict) -> None:
    with open(str(out / "metadata.json") + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    os.replace(str(out / "metadata.json") + ".tmp", out / "metadata.json")


def input_rasters(rows, views) -> tuple[np.ndarray, int]:
    """(n, C, 224, 224) physical rasters of input rows `rows` (one modality, sample-ordered), dihedral applied, and
    the count of invalid S1 pixels."""
    vv = views.set_index("view")
    xs, cache, n_inv = [], {}, 0
    for r in rows.itertuples():
        v = vv.loc[r.view]
        if v.sample_idx not in cache:
            cache.clear()
            cache[v.sample_idx] = S.kurosiwo_sample(int(v.sample_idx))
        smp = cache[v.sample_idx]
        a = K.physical(smp, r.frame)
        if K.MODALITY[r.frame] == "S1GRD":
            n_inv += int((smp["invalid"] == 0).sum())
        xs.append(G.dihedral(a, int(v.k)))
    return np.stack(xs), n_inv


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


def cmd_index(a) -> None:
    print(json.dumps(V.write(TASK)), flush=True)


def cmd_inputs(a) -> None:
    from eo.terramesh_tok import contract as C, tokenizers as T
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    idx = V.load(TASK)
    views, inputs = idx["views"], idx["inputs"]
    mod = a.modality
    tok = T.build(mod, "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = V.TOK_ROOT[TASK] / C.tok_dir_name(mod)
    tokens, present, ppath = _open(out, len(inputs), C.TOKENS_PER_SAMPLE, gpu)
    sel = inputs[inputs.modality == mod]
    todo = sel[~present[sel.row.values]]
    todo = todo.assign(_s=todo.view.map(views.set_index("view").sample_idx)).sort_values(["_s", "row"])
    if a.limit:
        todo = todo.iloc[: a.limit]
    print(f"{TASK} {mod}: {len(sel)} input rows, {len(todo)} to go, on {gpu}", flush=True)
    t0, nan_filled, n_inv = time.time(), 0, 0
    for c0 in range(0, len(todo), CHUNK):
        ch = todo.iloc[c0:c0 + CHUNK]
        x, ni = input_rasters(ch, views)
        z, nf = K.encoder_input(x, mod)
        nan_filled, n_inv = nan_filled + nf, n_inv + ni
        t = encode_fixed(tok, z.to("cuda"))
        assert t.shape == (len(ch), C.TOKENS_PER_SAMPLE) and t.min() >= 0 and t.max() < C.CODEBOOK[mod]
        tokens[ch.row.values] = t.astype(np.uint16)
        tokens.flush()
        present[ch.row.values] = True
        _save_present(present, ppath)
        done = c0 + len(ch)
        print(f"  {done}/{len(todo)}  {done / (time.time() - t0):.1f} rows/s", flush=True)
    prev = json.loads((out / "metadata.json").read_text()) if (out / "metadata.json").exists() else {}
    want = inputs.row.values[inputs.modality.values == mod]
    tk = np.asarray(tokens[want[present[want]]])
    meta = {"task": TASK, "modality": mod, "inputs": str(V.TOK_ROOT[TASK] / "inputs.parquet"), "n_rows": len(inputs),
            "n_modality_rows": int(len(want)), "n_present": int(present[want].sum()),
            "complete": bool(present[want].all()), "tokenizer": C.TOKENIZER[mod], "crop": C.CROP,
            "tokens_per_sample": C.TOKENS_PER_SAMPLE,
            "contract": "eo/geobench/kurosiwo.py: S1 10 log10(max(x, 1e-5)) dB, invalid/NaN -> v1 mean; DEM metres, "
                        "NaN -> v1 mean; v1 stats (contract.V1_TOK_MEAN/STD); native 224, no resampling",
            "db_floor": K.DB_FLOOR, "nan_pixels_filled": prev.get("nan_pixels_filled", 0) + nan_filled,
            "invalid_s1_pixels_seen": prev.get("invalid_s1_pixels_seen", 0) + n_inv,
            "batch": BATCH, "tail_padding": "first row repeated", "tf32": False, "flatten_order": C.FLATTEN_ORDER,
            "token_min": int(tk.min()) if len(tk) else None, "token_max": int(tk.max()) if len(tk) else None,
            "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": _commit(),
            "source": {"tortilla": str(S.KUROSIWO_FILE), "sha256": S.KUROSIWO_SHA256, "revision": S.KUROSIWO_REV},
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_meta(out, meta)
    print(json.dumps({k: meta[k] for k in ("n_present", "complete", "codes_used", "nan_pixels_filled")}), flush=True)


def view_labels(vs) -> np.ndarray:
    out, cache = [], {}
    for v in vs.itertuples():
        if v.sample_idx not in cache:
            cache.clear()
            cache[v.sample_idx] = S.kurosiwo_sample(int(v.sample_idx))["mask"]
        out.append(G.dihedral(cache[v.sample_idx], int(v.k)))
    return np.stack(out)


def cmd_maps(a) -> None:
    from eo.maps import frozen, harness as H, palette as P
    from tokenize_maps import encode_maps
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    views = V.load(TASK)["views"]
    tok = frozen.load(a.arm)
    T_ = tok.frozen["tokens"]
    out = V.TOK_ROOT[TASK] / f"MAP_{a.arm}"
    tokens, present, ppath = _open(out, len(views), T_, gpu)
    todo = views[~present[views.view.values]]
    if a.limit:
        todo = todo.iloc[: a.limit]
    print(f"{TASK} MAP_{a.arm}: {len(views)} views, {len(todo)} to go, {T_} tokens a map, on {gpu}", flush=True)
    t0 = time.time()
    for c0 in range(0, len(todo), CHUNK):
        ch = todo.iloc[c0:c0 + CHUNK]
        codes = encode_maps(tok, TASK, view_labels(ch))
        assert codes.shape == (len(ch), T_) and codes.min() >= 0 and codes.max() < tok.n_codes
        tokens[ch.view.values] = codes.astype(np.uint16)
        tokens.flush()
        present[ch.view.values] = True
        _save_present(present, ppath)
        done = c0 + len(ch)
        print(f"  {done}/{len(todo)}  {done / (time.time() - t0):.1f} maps/s", flush=True)
    tk = np.asarray(tokens[present])
    meta = {"task": TASK, "arm": a.arm, "views": str(V.TOK_ROOT[TASK] / "views.parquet"),
            "n_views": len(views), "n_present": int(present.sum()),
            "present_by_split": {s: int(present[views.view.values[views.split == s]].sum()) for s in ("train", "val", "test")},
            "frozen": tok.frozen, "tokenizer_record": tok.record(),
            "palette": "eo.maps.palette.UNIVERSAL", "palette_sha256": P.palette_record()["sha256"],
            "assignment": list(H.task_palette(TASK, P.arm_palette(a.arm))[1]), "palette_name": P.arm_palette(a.arm),
            "render": "nearest to the tokenizer's input size", "batch": tok.batch,
            "run_fixed": "cuDNN deterministic, TF32 off, tail padded with zeros", "flatten": "row-major",
            "codes_used": int(len(np.unique(tk))) if len(tk) else 0, "gpu": gpu, "fork_commit": _commit(),
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    assert meta["palette_sha256"] == tok.frozen["palette_sha256"], "palette differs from the frozen record"
    _write_meta(out, meta)
    print(json.dumps({k: meta[k] for k in ("n_present", "present_by_split", "codes_used")}), flush=True)


def main():
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    p = sub.add_parser("inputs")
    p.add_argument("--modality", choices=["S1GRD", "DEM"], required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--expect-gpu", default=None)
    p = sub.add_parser("maps")
    p.add_argument("--arm", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    {"index": cmd_index, "inputs": cmd_inputs, "maps": cmd_maps}[a.cmd](a)


if __name__ == "__main__":
    main()
