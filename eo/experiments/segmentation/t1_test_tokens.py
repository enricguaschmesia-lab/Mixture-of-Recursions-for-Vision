#!/usr/bin/env python
"""A2 T1, the first test read (docs/plans/a2_segmentation.md, Step 7, "T1", pre-registered 2026-12-01 10:02): the test
splits of PASTIS-7, CloudSen12 and KuroSiwo, tokenized exactly as their val splits were, into a SEPARATE root
(`a2seg` env, GPU). Today's artifacts are read, never written.

    python eo/experiments/segmentation/t1_test_tokens.py index                                  # all three, no GPU
    python eo/experiments/segmentation/t1_test_tokens.py pastis_s2   --expect-gpu "GTX TITAN X"  # k != 0 rows
    python eo/experiments/segmentation/t1_test_tokens.py c12_s2                                 # a copy, no GPU
    python eo/experiments/segmentation/t1_test_tokens.py ks_inputs --modality S1GRD --expect-gpu "GTX TITAN X"
    python eo/experiments/segmentation/t1_test_tokens.py ks_inputs --modality DEM   --expect-gpu "GTX TITAN X"
    python eo/experiments/segmentation/t1_test_tokens.py maps --task pastis     --expect-gpu "TITAN V"
    python eo/experiments/segmentation/t1_test_tokens.py maps --task cloudsen12 --expect-gpu "TITAN V"
    python eo/experiments/segmentation/t1_test_tokens.py maps --task kurosiwo   --expect-gpu "GTX TITAN X"

The root, /data/enric/data/geobench2_test/<task>/tok/, holds the test split only, views and input rows numbered from 0:
  pastis      fold 5's 496 patches x 8 dihedral variants, PATCH-MAJOR (view 8 i + k), as 7.0e's TTA root; each view
              with today's 8 input frames (p1, p7_0..6) of its k = 0 view. k = 0's S2 rows are COPIED from Step 2's
              S2L2A_tok224 (which holds the test rows); k != 0 by step70e_tta_tokens.part_s2 (tokenize_geobench's own
              build_inputs and encode_fixed), on the card that wrote today's artifact.
  cloudsen12  the 975 test tiles x 9 crops (8,775 views, k = 0) in today's order; S2 rows COPIED from Step 2's artifact.
  kurosiwo    the 2,000 test samples at k = 0 (views.kurosiwo_views' rule on the test split, which it never indexes),
              four input rows each; DEM and S1GRD by tokenize_kurosiwo.py's own encode path (kurosiwo.encoder_input,
              encode_fixed), reading the test rows through sources.kurosiwo_sample(..., allow_test=True).
  maps        every test view's TRUE b4375_224 tokens, by tokenize_maps.encode_maps on the card that wrote today's map
              artifact of that task. The dataset requires them and the test ceilings read them; no prompt holds them.
Every artifact's metadata.json is today's with the counts, the root and a `t1` record. Resumable per chunk.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SRC = Path("/data/enric/data/geobench2")
TROOT = Path("/data/enric/data/geobench2_test")
ARM = "b4375_224"
T1 = {"what": "A2 T1, the first test read (Enric's go 2026-12-01; docs/plans/a2_segmentation.md, Step 7, 'T1')"}
COUNTS = {"pastis": 496 * 8, "cloudsen12": 975 * 9, "kurosiwo": 2000}
MAP_CARD = {"pastis": "NVIDIA TITAN V", "cloudsen12": "NVIDIA TITAN V", "kurosiwo": "NVIDIA GeForce GTX TITAN X"}


def tok(task: str, root: Path = TROOT) -> Path:
    return root / task / "tok"


# ---------------------------------------------------------------- the index (no GPU)
def pastis_index():
    """(views, inputs, s2_copy {new row: today's row} for k = 0): fold 5 x 8, patch-major."""
    v0, x0 = pd.read_parquet(tok("pastis", SRC) / "views.parquet"), pd.read_parquet(tok("pastis", SRC) / "inputs.parquet")
    te = v0[(v0.split == "test") & (v0.k == 0)].sort_values("view")
    if len(te) != 496 or (v0.split == "test").sum() != 496:
        raise RuntimeError(f"today's PASTIS index holds {len(te)} test views, not 496 at k = 0")
    xin = x0.set_index(["view", "frame"])
    frames = ["p1"] + [f"p7_{j}" for j in range(7)]
    rows, irows, s2_copy = [], [], {}
    for i, r in enumerate(te.itertuples()):
        for k in range(8):
            nv = 8 * i + k
            rows.append((nv, "test", int(r.sample_idx), int(r.sample_id), 0, 0, 128, k, bool(r.in_pinned)))
            for f in frames:
                s = xin.loc[(int(r.view), f)]
                nr = len(irows)
                irows.append((nr, nv, f, int(s.t), int(s.date)))
                if k == 0:
                    s2_copy[nr] = int(s.row)
    views = pd.DataFrame(rows, columns=list(v0.columns)).astype(v0.dtypes.to_dict())
    inputs = pd.DataFrame(irows, columns=list(x0.columns)).astype(x0.dtypes.to_dict())
    return views, inputs, s2_copy


def cloudsen12_index():
    """(views, inputs, s2_copy {new row: today's row}): today's 8,775 test views renumbered 0.., order kept."""
    v0, x0 = pd.read_parquet(tok("cloudsen12", SRC) / "views.parquet"), pd.read_parquet(tok("cloudsen12", SRC) / "inputs.parquet")
    te = v0[v0.split == "test"].sort_values("view")
    if len(te) != 8775 or not (te.k == 0).all():
        raise RuntimeError(f"today's CloudSen12 index holds {len(te)} test views")
    old = te.view.to_numpy()
    xi = x0.set_index("view").loc[old]
    if not np.array_equal(xi.row.to_numpy(), old):
        raise RuntimeError("today's CloudSen12 inputs are not row = view")
    views = te.reset_index(drop=True).copy()
    views["view"] = np.arange(len(views), dtype=v0.view.dtype)
    inputs = views.rename(columns={"view": "row"}).assign(view=views.view.values)[list(x0.columns)]
    inputs = inputs.astype(x0.dtypes.to_dict())
    return views.astype(v0.dtypes.to_dict()), inputs, {int(n): int(o) for n, o in enumerate(old)}


def kurosiwo_index():
    """(views, inputs): the 2,000 test samples at k = 0, as views.kurosiwo_views writes val, with its columns."""
    from eo.geobench import sources as S, views as V
    v0 = pd.read_parquet(tok("kurosiwo", SRC) / "views.parquet")
    x0 = pd.read_parquet(tok("kurosiwo", SRC) / "inputs.parquet")
    t = S.kurosiwo_table()
    rows = [("test", int(r.idx), int(r.idx), 0, 0, 224, 0) for r in t[t.split == "test"].sort_values("idx").itertuples()]
    if len(rows) != 2000:
        raise RuntimeError(f"KuroSiwo's test split holds {len(rows)} samples, not 2,000")
    views = pd.DataFrame(rows, columns=["split", "sample_idx", "sample_id", "y0", "x0", "size", "k"])
    views.insert(0, "view", np.arange(len(views)))
    views = views.astype(v0.dtypes.to_dict())
    inputs = V.kurosiwo_inputs(views).astype(x0.dtypes.to_dict())
    return views, inputs


def _write_df(p: Path, df: pd.DataFrame) -> None:
    if p.exists():
        if not pd.read_parquet(p).equals(df.reset_index(drop=True)):
            raise RuntimeError(f"{p} exists and differs from the index built now; refusing to overwrite")
        return
    df.reset_index(drop=True).to_parquet(p)


def write_index() -> dict:
    out = {}
    for task, fn in (("pastis", pastis_index), ("cloudsen12", cloudsen12_index), ("kurosiwo", kurosiwo_index)):
        r = fn()
        d = tok(task)
        d.mkdir(parents=True, exist_ok=True)
        _write_df(d / "views.parquet", r[0])
        _write_df(d / "inputs.parquet", r[1])
        if len(r) > 2:
            (d / "t1_copy.json").write_text(json.dumps({"s2": {str(k): v for k, v in r[2].items()}}) + "\n")
            # step70e_tta_tokens.part_s2 reads the copy map under its own name
            (d / "tta_copy.json").write_text(json.dumps({"s2": {str(k): v for k, v in r[2].items()}, "map": {}}) + "\n")
        out[task] = {"views": len(r[0]), "inputs": len(r[1]), "copied_s2_rows": len(r[2]) if len(r) > 2 else 0}
    return out


# ---------------------------------------------------------------- shared writers
def _open(path: Path, shape):
    if path.exists():
        a = np.load(path, mmap_mode="r+")
        if a.shape != shape or a.dtype != np.uint16:
            raise RuntimeError(f"{path}: {a.shape} {a.dtype}, expected {shape} uint16")
        return a
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=shape)


def _save_present(path: Path, present: np.ndarray) -> None:
    with open(str(path) + ".tmp", "wb") as fh:
        np.save(fh, present)
    os.replace(str(path) + ".tmp", path)


def _write_meta(src_meta: Path, out_meta: Path, **upd) -> None:
    m = json.loads(src_meta.read_text())
    m.pop("tta", None)
    m.update(upd)
    with open(str(out_meta) + ".tmp", "w") as fh:
        json.dump(m, fh, indent=1, default=str)
    os.replace(str(out_meta) + ".tmp", out_meta)


def _gpu(expect):
    import torch
    g = torch.cuda.get_device_name(0)
    if expect and expect not in g:
        raise SystemExit(f"expected {expect}, CUDA returned {g}")
    return g


# ---------------------------------------------------------------- inputs
def pastis_s2(limit=None) -> None:
    import step70e_tta_tokens as TT
    TT.part_s2(limit, dst=tok("pastis"))
    d = tok("pastis") / "S2L2A_tok224"
    m = json.loads((d / "metadata.json").read_text())
    m.pop("tta", None)
    m["t1"] = dict(T1, layout="fold 5 x 8 dihedral variants, patch-major (view 8 i + k)",
                   k0_rows_copied_from=str(tok("pastis", SRC) / "S2L2A_tok224" / "tokens.npy"),
                   k_ne_0="step70e_tta_tokens.part_s2 (tokenize_geobench.build_inputs, encode_fixed)")
    (d / "metadata.json").write_text(json.dumps(m, indent=1, default=str) + "\n")


def c12_s2() -> None:
    d0, d = tok("cloudsen12", SRC) / "S2L2A_tok224", tok("cloudsen12") / "S2L2A_tok224"
    d.mkdir(parents=True, exist_ok=True)
    copy = {int(k): v for k, v in json.loads((tok("cloudsen12") / "t1_copy.json").read_text())["s2"].items()}
    n = len(copy)
    src_tok, src_pres = np.load(d0 / "tokens.npy", mmap_mode="r"), np.load(d0 / "present.npy")
    old = np.array([copy[i] for i in range(n)])
    if not src_pres[old].all():
        raise RuntimeError("today's CloudSen12 S2 artifact lacks test rows")
    t = _open(d / "tokens.npy", (n, src_tok.shape[1]))
    t[:] = src_tok[old]
    t.flush()
    _save_present(d / "present.npy", np.ones(n, bool))
    _write_meta(d0 / "metadata.json", d / "metadata.json", inputs=str(tok("cloudsen12") / "inputs.parquet"), n_rows=n,
                n_present=n, t1=dict(T1, rows_copied_from=str(d0 / "tokens.npy"), what_rows="today's test rows, in order"))
    print(json.dumps({"cloudsen12_s2_rows": n}), flush=True)


def ks_rasters(rows, views):
    """tokenize_kurosiwo.input_rasters with the test rows opened (allow_test)."""
    from eo.geobench import kurosiwo as K, s2 as G, sources as S
    vv = views.set_index("view")
    xs, cache, n_inv = [], {}, 0
    for r in rows.itertuples():
        v = vv.loc[r.view]
        if v.sample_idx not in cache:
            cache.clear()
            cache[v.sample_idx] = S.kurosiwo_sample(int(v.sample_idx), allow_test=True)
        smp = cache[v.sample_idx]
        a = K.physical(smp, r.frame)
        if K.MODALITY[r.frame] == "S1GRD":
            n_inv += int((smp["invalid"] == 0).sum())
        xs.append(G.dihedral(a, int(v.k)))
    return np.stack(xs), n_inv


def ks_inputs(mod: str, expect=None, limit=None) -> None:
    import torch
    import tokenize_kurosiwo as TK
    from eo.geobench import kurosiwo as K
    from eo.terramesh_tok import contract as C, tokenizers as T
    gpu = _gpu(expect)
    src_meta = tok("kurosiwo", SRC) / C.tok_dir_name(mod) / "metadata.json"
    if json.loads(src_meta.read_text())["gpu"] != gpu:
        raise SystemExit(f"today's KuroSiwo {mod} was written on another card than {gpu}")
    views, inputs = pd.read_parquet(tok("kurosiwo") / "views.parquet"), pd.read_parquet(tok("kurosiwo") / "inputs.parquet")
    tk = T.build(mod, "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = tok("kurosiwo") / C.tok_dir_name(mod)
    out.mkdir(parents=True, exist_ok=True)
    tokens = _open(out / "tokens.npy", (len(inputs), C.TOKENS_PER_SAMPLE))
    present = np.load(out / "present.npy") if (out / "present.npy").exists() else np.zeros(len(inputs), bool)
    sel = inputs[inputs.modality == mod]
    todo = sel[~present[sel.row.values]]
    todo = todo.assign(_s=todo.view.map(views.set_index("view").sample_idx)).sort_values(["_s", "row"])
    if limit:
        todo = todo.iloc[:limit]
    print(f"kurosiwo test {mod}: {len(sel)} rows, {len(todo)} to go, on {gpu}", flush=True)
    t0, nan_filled, n_inv = time.time(), 0, 0
    for c0 in range(0, len(todo), TK.CHUNK):
        ch = todo.iloc[c0:c0 + TK.CHUNK]
        x, ni = ks_rasters(ch, views)
        z, nf = K.encoder_input(x, mod)
        nan_filled, n_inv = nan_filled + nf, n_inv + ni
        t = TK.encode_fixed(tk, z.to("cuda"))
        assert t.shape == (len(ch), C.TOKENS_PER_SAMPLE) and t.min() >= 0 and t.max() < C.CODEBOOK[mod]
        tokens[ch.row.values] = t.astype(np.uint16)
        tokens.flush()
        present[ch.row.values] = True
        _save_present(out / "present.npy", present)
        print(f"  {c0 + len(ch)}/{len(todo)}  {(c0 + len(ch)) / (time.time() - t0):.1f} rows/s", flush=True)
    want = inputs.row.values[inputs.modality.values == mod]
    prev = json.loads((out / "metadata.json").read_text()) if (out / "metadata.json").exists() else {}
    _write_meta(src_meta, out / "metadata.json", inputs=str(tok("kurosiwo") / "inputs.parquet"), n_rows=len(inputs),
                n_modality_rows=int(len(want)), n_present=int(present[want].sum()), complete=bool(present[want].all()),
                nan_pixels_filled=prev.get("nan_pixels_filled", 0) + nan_filled,
                invalid_s1_pixels_seen=prev.get("invalid_s1_pixels_seen", 0) + n_inv,
                codes_used=int(len(np.unique(np.asarray(tokens[want[present[want]]])))), gpu=gpu,
                written=time.strftime("%Y-%m-%d %H:%M:%S"),
                t1=dict(T1, encoder="tokenize_kurosiwo.encode_fixed via kurosiwo.encoder_input; test rows opened "
                                    "with sources.kurosiwo_sample(allow_test=True)"))


# ---------------------------------------------------------------- maps
def view_labels(task: str, vs) -> np.ndarray:
    """tokenize_maps.view_labels (PASTIS, CloudSen12) and tokenize_kurosiwo.view_labels with the test rows opened."""
    if task != "kurosiwo":
        import tokenize_maps as TM
        return TM.view_labels(task, vs)
    from eo.geobench import s2 as G, sources as S
    out, cache = [], {}
    for v in vs.itertuples():
        if v.sample_idx not in cache:
            cache.clear()
            cache[v.sample_idx] = S.kurosiwo_sample(int(v.sample_idx), allow_test=True)["mask"]
        out.append(G.dihedral(cache[v.sample_idx], int(v.k)))
    return np.stack(out)


def maps(task: str, expect=None, limit=None) -> None:
    import tokenize_maps as TM
    from eo.maps import frozen
    gpu = _gpu(expect)
    src_meta = tok(task, SRC) / f"MAP_{ARM}" / "metadata.json"
    if json.loads(src_meta.read_text())["gpu"] != gpu or gpu != MAP_CARD[task]:
        raise SystemExit(f"today's {task} MAP_{ARM} was written on another card than {gpu}")
    views = pd.read_parquet(tok(task) / "views.parquet")
    tk = frozen.load(ARM)
    T_ = tk.frozen["tokens"]
    out = tok(task) / f"MAP_{ARM}"
    out.mkdir(parents=True, exist_ok=True)
    n = len(views)
    tokens = _open(out / "tokens.npy", (n, T_))
    present = np.load(out / "present.npy") if (out / "present.npy").exists() else np.zeros(n, bool)
    todo = views[~present[views.view.values]]
    if limit:
        todo = todo.iloc[:limit]
    print(f"{task} test MAP_{ARM}: {n} views, {len(todo)} to go, on {gpu}", flush=True)
    t0 = time.time()
    for c0 in range(0, len(todo), 2048):
        ch = todo.iloc[c0:c0 + 2048]
        codes = TM.encode_maps(tk, task, view_labels(task, ch))
        assert codes.shape == (len(ch), T_) and codes.min() >= 0 and codes.max() < tk.n_codes
        tokens[ch.view.values] = codes.astype(np.uint16)
        tokens.flush()
        present[ch.view.values] = True
        _save_present(out / "present.npy", present)
        print(f"  {c0 + len(ch)}/{len(todo)}  {(c0 + len(ch)) / (time.time() - t0):.1f} maps/s", flush=True)
    _write_meta(src_meta, out / "metadata.json", views=str(tok(task) / "views.parquet"), n_views=n,
                n_present=int(present.sum()), present_by_split={"test": int(present.sum())}, gpu=gpu,
                codes_used=int(len(np.unique(np.asarray(tokens[present])))),
                written=time.strftime("%Y-%m-%d %H:%M:%S"), t1=dict(T1, encoder="tokenize_maps.encode_maps"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "pastis_s2", "c12_s2", "ks_inputs", "maps"])
    ap.add_argument("--task", choices=list(COUNTS), default=None)
    ap.add_argument("--modality", choices=["S1GRD", "DEM"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    if a.cmd == "index":
        print(json.dumps(write_index()), flush=True)
    elif a.cmd == "c12_s2":
        c12_s2()
    elif a.cmd == "pastis_s2":
        _gpu(a.expect_gpu)
        pastis_s2(a.limit)
    elif a.cmd == "ks_inputs":
        ks_inputs(a.modality, a.expect_gpu, a.limit)
    else:
        maps(a.task, a.expect_gpu, a.limit)


if __name__ == "__main__":
    main()
