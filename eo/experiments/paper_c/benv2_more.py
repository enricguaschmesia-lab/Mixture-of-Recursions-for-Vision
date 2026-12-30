#!/usr/bin/env python
"""BigEarthNet v2 with 4 and 12 times GEO-Bench-2's labelled patches, as token roots that eo/data/ben_dataset.py reads through
ben.root and ben.dihedral (Paper C, the scaling runs; `a2seg` env, the GPU steps on the GTX Titan X).

    P=eo/experiments/paper_c/benv2_more.py
    python $P rows                                             # CPU: which patches, their labels, their v1 rows
    python $P arrays                                           # CPU: x12's token arrays, with every token we already hold
    python $P precheck                                         # GPU: the encoder against stored tokens, before any new one
    python $P tokens --modality S2L2A --rows 24000:44000       # GPU: orientations 1-7 of the added patches, resumable
    python $P recheck --set x4                                 # GPU: a sample of the new tokens, encoded again
    python $P finish --set x4                                  # CPU: the set's files, metadata and SHA256SUMS
    python $P oldval                                           # CPU: the validation patches with v1's S2 tokens

THE PATCHES. GEO-Bench-2 gives 20,000 of the 237,871 training patches of the v2 release (reBEN). The pixels of the others are
in BigEarthNet v1: the release's index names each patch's v1 patch (s2v1_name) and holds its split and labels. An added patch is
in the release's training split, is not one of GEO-Bench-2's, and carries at most MAX_CLASSES = 8 classes, the most that
GEO-Bench-2's training patches carry (one more class would lengthen the longest example, and with it every micro-batch of the
one-model mixture). Labels are the release's, by patch id, never v1's own. The radar products are the same in both versions; the
optical ones were processed again for v2, so an added patch's S2 is close to its v2 pixels and not equal to them.

THE ROWS OF x12. 0-19,999 are GEO-Bench-2's training rows and 20,000-23,999 its validation rows, under their own row numbers: every
draw keyed on (seed, epoch, row) (input condition, orientation, label order) is the one of the 28,000-row root. The test rows are
left out. 24,000-83,999 are 60,000 added patches, drawn at random with SEED_X4 from all of them, and 84,000-241,864 are the rest.
So x4 (80,000 training patches) is x12's first 84,000 rows. Inside each block the rows follow v1's pack order (for reading;
training shuffles them).

THE TOKENS. Stored orientation (view 0): copied, from GEO-Bench-2's root for rows below 24,000 and from v1's for the added ones.
Views 1-7: copied from the 28,000-row dihedral root for rows below 24,000; for the added patches made here, from v1's stored
pixels, the view (eo/geobench/s2.dihedral) taken on the native band sizes before v1's own contract (eo/ben/preprocess.py: each
band straight from its native size to 224 px, v1 statistics). Encoding as every stored BEN token: batches of 32, a short batch
filled with the chunk's first row, TF32 off after terratorch's import, the GTX Titan X. Dihedral roots are patch-major: row
8 i + k holds row i in view k.

No label of a test patch is read here: labels are loaded for the training and validation splits only.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

META = Path("/data/enric/data/reben/metadata_20261230/metadata.parquet")          # the release's index (Zenodo 10891137)
V1 = Path("/data/enric/data/BigEarthNet")                                          # v1: index_v1.parquet, packs, tokens
TODAY = Path("/data/enric/data/geobench2/benv2/tok")                               # GEO-Bench-2's 28,000 patches
TODAY_D8 = Path("/data/enric/data/geobench2_tta/benv2/tok")                        # and their eight orientations
OUT = Path(os.environ.get("BENV2_MORE_OUT", "/data/enric/data/benv2_more"))         # the env: the gate's scratch copy only
MODS = ("S2L2A", "S1GRD")
N_TRAIN0, N_VAL = 20000, 4000
N0 = N_TRAIN0 + N_VAL                                                              # today's rows without the test rows
X4_TRAIN = 80000
N4 = X4_TRAIN + N_VAL
SEED_X4 = 20261230
MAX_CLASSES = 8
VIEWS, TOKENS, CHUNK = 8, 196, 256
SILENT_S = 900                                                                     # a chunk takes ~22 s: longer than this is a stall
GPU = "GTX TITAN X"


# ------------------------------------------------------------------------------------------------------- small things
def _commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def save(path: Path, arr: np.ndarray) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def tdir(root: Path, mod: str) -> Path:
    from eo.terramesh_tok.contract import tok_dir_name
    return root / tok_dir_name(mod)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------------------------------------------- which patches
def release(split: str):
    """The release's rows of one split with their labels. Never the test split."""
    import pandas as pd
    if split not in ("train", "validation"):
        raise ValueError(f"labels are read for train and validation only, not {split!r}")
    d = pd.read_parquet(META, columns=["patch_id", "split", "country", "labels", "s1_name", "s2v1_name"],
                        filters=[("split", "==", split)])
    assert (d["split"] == split).all() and d["patch_id"].is_unique
    return d


def v1_index():
    import pyarrow.parquet as pq
    d = pq.read_table(V1 / "index_v1.parquet", columns=["row", "s2", "s1"]).to_pandas()
    assert (d["row"].to_numpy() == np.arange(len(d))).all() and d["s2"].is_unique
    return d


def date_of(patch_id: str) -> str:
    t = patch_id.split("_")[2]
    return f"{t[:4]}-{t[4:6]}-{t[6:8]}"


def cmd_rows(a) -> None:
    import pandas as pd
    from eo.ben import layout
    from eo.geobench import benv2 as B
    today = pd.read_parquet(TODAY / "index.parquet").iloc[:N0].reset_index(drop=True)
    y0 = np.load(TODAY / "labels19.npy")[:N0]
    assert (today["split"].to_numpy() == np.r_[["train"] * N_TRAIN0, ["val"] * N_VAL]).all() and (y0 >= 0).all()
    tr, va = release("train"), release("validation")
    i1 = v1_index()
    row1, s1of = dict(zip(i1["s2"], i1["row"])), dict(zip(i1["s2"], i1["s1"]))
    # today's rows: their labels as the release gives them, and their v1 rows
    both = pd.concat([tr, va], ignore_index=True).set_index("patch_id")
    mine = both.loc[today["patch_id"]]
    assert (mine["split"].to_numpy() == np.r_[["train"] * N_TRAIN0, ["validation"] * N_VAL]).all()
    y_rel = np.stack([B.multi_hot(v) for v in mine["labels"]])
    assert np.array_equal(y_rel, y0), "the release's labels of today's patches differ from the stored ones"
    # the added patches
    k = tr["labels"].map(len).to_numpy()
    more = k > MAX_CLASSES
    is_today = tr["patch_id"].isin(set(today["patch_id"])).to_numpy()
    assert is_today.sum() == N_TRAIN0 and not (more & is_today).any()
    add = tr[~is_today & ~more].sort_values("patch_id").reset_index(drop=True)
    left_out = tr[more & ~is_today][["patch_id", "s2v1_name"]].assign(classes=k[more & ~is_today])
    pick = np.zeros(len(add), bool)
    pick[np.random.default_rng(SEED_X4).permutation(len(add))[: X4_TRAIN - N_TRAIN0]] = True
    r1 = add["s2v1_name"].map(row1).to_numpy(np.int64)
    assert (add["s2v1_name"].map(s1of).to_numpy() == add["s1_name"].to_numpy()).all(), "a radar name disagrees"
    where, pos = pack_positions("S2", len(i1))
    assert (where[r1] >= 0).all() and (pack_positions("S1", len(i1))[0][r1] >= 0).all()
    order = np.lexsort((pos[r1], where[r1], ~pick))                 # x4's block first, then the rest; pack order inside
    add, r1, pick = add.iloc[order].reset_index(drop=True), r1[order], pick[order]
    n = N0 + len(add)
    idx = pd.concat([
        today.assign(source="geobench2", v1_row=mine["s2v1_name"].map(row1).to_numpy(np.int64)),
        pd.DataFrame({"row": np.arange(N0, n), "pos": -1, "split": "train", "patch_id": add["patch_id"],
                      "date": [date_of(p) for p in add["patch_id"]], "lat": np.nan, "lon": np.nan, "country": add["country"],
                      "source": "v1", "v1_row": r1})], ignore_index=True)
    idx["pack"] = [layout_names()[w] for w in where[idx["v1_row"].to_numpy()]]
    y = np.concatenate([y0, np.stack([B.multi_hot(v) for v in add["labels"]])]).astype(np.int8)
    assert (idx["row"].to_numpy() == np.arange(n)).all() and idx["patch_id"].is_unique and idx["v1_row"].is_unique
    assert list(idx.columns[: today.shape[1]]) == list(today.columns) and y.sum(1).max() == MAX_CLASSES and y.sum(1).min() >= 1
    OUT.mkdir(parents=True, exist_ok=True)
    idx.to_parquet(OUT / "rows.parquet", index=False)
    save(OUT / "labels19.npy", y)
    tr12, tr4 = (idx["split"] == "train").to_numpy(), (idx["split"] == "train").to_numpy() & (np.arange(n) < N4)
    from eo.ben.labels import NEW_LABELS
    cls = {nm: {"today": int(y[:N_TRAIN0, c].sum()), "x4": int(y[tr4, c].sum()), "x12": int(y[tr12, c].sum())}
           for c, nm in enumerate(NEW_LABELS)}
    out = {"rows": n, "train": {"today": N_TRAIN0, "x4": int(tr4.sum()), "x12": int(tr12.sum())}, "val": N_VAL,
           "release_train": len(tr), "left_out_more_than_8_classes": left_out.to_dict("records"), "seed_x4": SEED_X4,
           "added_by_pack": idx["pack"][N0:].value_counts().to_dict(), "added_without_label": int((y[N0:].sum(1) == 0).sum()),
           "countries": {s: idx["country"][m].value_counts().to_dict() for s, m in (("today", np.arange(n) < N_TRAIN0), ("x4", tr4), ("x12", tr12))},
           "dates": [idx["date"][N0:].min(), idx["date"][N0:].max()], "classes": cls,
           "labels_of_todays_24000_equal_the_release": True, "metadata_sha256": sha256(META), "written": now()}
    write_json(OUT / "rows.json", out)
    print(json.dumps(out, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------------- v1's pixels
def layout_names():
    from eo.ben import layout
    return [d.name for d in (layout.PACKED, layout.PACKED_L8, layout.PACKED_L11)]


def packs(kind: str, n_rows: int):
    from eo.ben import layout
    return [layout.load_packed(kind, n_rows, d) for d in (layout.PACKED, layout.PACKED_L8, layout.PACKED_L11)]


def pack_positions(kind: str, n_rows: int):
    """(which pack, position in it) of every index_v1 row; -1 where no pack holds it. A row in two packs raises."""
    where, pos = np.full(n_rows, -1, np.int64), np.full(n_rows, -1, np.int64)
    for i, (_, r2p) in enumerate(packs(kind, n_rows)):
        have = r2p >= 0
        if (where[have] >= 0).any():
            raise RuntimeError(f"{kind}: a row lies in two packs")
        where[have], pos[have] = i, r2p[have]
    return where, pos


class Pixels:
    """v1's stored pixels by index_v1 row, at the native band sizes: {array name: (n, bands, H, W)}."""

    def __init__(self, mod: str, n_rows: int):
        self.kind = "S2" if mod == "S2L2A" else "S1"
        self.packs = packs(self.kind, n_rows)
        self.where, self.pos = pack_positions(self.kind, n_rows)

    def __call__(self, v1_rows: np.ndarray) -> dict:
        v1_rows = np.asarray(v1_rows, np.int64)
        assert (self.where[v1_rows] >= 0).all()
        out = {g: np.empty((len(v1_rows),) + a.shape[1:], a.dtype) for g, a in self.packs[0][0].items()}
        for i in np.unique(self.where[v1_rows]):
            sel = np.flatnonzero(self.where[v1_rows] == i)
            sel = sel[np.argsort(self.pos[v1_rows[sel]], kind="stable")]
            for g, a in self.packs[i][0].items():
                out[g][sel] = a[self.pos[v1_rows[sel]]]
        return out


def view_input(mod: str, px: dict, k: int, device: str = "cuda"):
    """The encoder input of v1 pixels `px` in view k: the view on the stored arrays, then v1's own contract."""
    from eo.ben import preprocess as BP
    from eo.geobench.s2 import dihedral
    if mod == "S2L2A":
        return BP.s2_batch(*(dihedral(px[g], k) for g in ("S2_10m", "S2_20m", "S2_60m")), device)
    return BP.s1_batch(dihedral(px["S1"], k), device, tokenizer="S1GRD")[0]


def encoder(mod: str):
    """(encode(input) -> uint16-range tokens, card name), as every stored BEN token was made; refuses another card."""
    import torch
    from eo.terramesh_tok import contract as C, tokenizers as T
    from tokenize_benv2 import encode_fixed
    gpu = torch.cuda.get_device_name(0)
    if GPU not in gpu:
        raise SystemExit(f"expected {GPU}, CUDA returned {gpu}")
    for d in (tdir(V1, mod), tdir(TODAY, mod), tdir(TODAY_D8, mod)):
        g = json.loads((d / "metadata.json").read_text())["gpu"]
        if g != gpu:
            raise SystemExit(f"{d} was written on {g}, here is {gpu}")
    tok = T.build(mod, "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def encode(x) -> np.ndarray:
        t = encode_fixed(tok, x)
        assert t.shape == (len(x), TOKENS) and t.min() >= 0 and t.max() < C.CODEBOOK[mod]
        return t.astype(np.uint16)
    return encode, gpu


# ------------------------------------------------------------------------------------------------------- the arrays
def rows_table():
    import pandas as pd
    return pd.read_parquet(OUT / "rows.parquet")


def cmd_arrays(a) -> None:
    """x12's four token arrays with everything already known: views 0-7 of today's rows, view 0 of the added ones."""
    from eo.terramesh_tok.contract import CODEBOOK
    idx = rows_table()
    n, r1 = len(idx), idx["v1_row"].to_numpy(np.int64)
    for mod in MODS:
        t0 = np.load(tdir(TODAY, mod) / "tokens.npy", mmap_mode="r")
        d0 = np.load(tdir(TODAY_D8, mod) / "tokens.npy", mmap_mode="r")
        v1, pv = np.load(tdir(V1, mod) / "tokens.npy", mmap_mode="r"), np.load(tdir(V1, mod) / "present.npy")
        assert pv[r1].all() and np.load(tdir(TODAY, mod) / "present.npy")[:N0].all() and np.load(tdir(TODAY_D8, mod) / "present.npy")[: N0 * VIEWS].all()
        assert v1.dtype == t0.dtype == d0.dtype == np.uint16
        tok = np.concatenate([np.asarray(t0[:N0]), v1[r1[N0:]]])
        assert tok.shape == (n, TOKENS) and tok.max() < CODEBOOK[mod]
        d = tdir(OUT / "x12/tok", mod)
        d.mkdir(parents=True, exist_ok=True)
        save(d / "tokens.npy", tok)
        save(d / "present.npy", np.ones(n, bool))
        e = tdir(OUT / "x12/d8", mod)
        e.mkdir(parents=True, exist_ok=True)
        if (e / "tokens.npy").exists():
            raise SystemExit(f"{e / 'tokens.npy'} exists: it may hold new tokens, move it aside first")
        m = np.lib.format.open_memmap(e / "tokens.npy.part", mode="w+", dtype=np.uint16, shape=(n * VIEWS, TOKENS))
        m[: N0 * VIEWS] = d0[: N0 * VIEWS]
        m[N0 * VIEWS:: VIEWS] = tok[N0:]
        m.flush()
        del m
        p = np.zeros((n, VIEWS), bool)
        p[:N0], p[:, 0] = True, True
        save(e / "present.npy", p.reshape(-1))
        os.replace(e / "tokens.npy.part", e / "tokens.npy")
        print(f"{now()} {mod}: tok {tok.shape}, d8 {(n * VIEWS, TOKENS)}, {int((~p).sum()):,} views to make", flush=True)


def cmd_tokens(a) -> None:
    lo, hi = (int(v) for v in a.rows.split(":"))
    mod, idx = a.modality, rows_table()
    n, r1 = len(idx), idx["v1_row"].to_numpy(np.int64)
    if not N0 <= lo < hi <= n:
        raise SystemExit(f"--rows {a.rows}: within {N0}:{n}")
    d = tdir(OUT / "x12/d8", mod)
    tokens = np.load(d / "tokens.npy", mmap_mode="r+")
    present = np.load(d / "present.npy").reshape(n, VIEWS)
    assert tokens.shape == (n * VIEWS, TOKENS) and present[:, 0].all() and present[:N0].all()
    todo = lo + np.flatnonzero(~present[lo:hi].all(1))
    if a.limit:
        todo = todo[: a.limit]
    print(f"{now()} {mod} rows {lo}:{hi}: {len(todo)} patches to go, {len(todo) * (VIEWS - 1):,} images", flush=True)
    if not len(todo):
        return
    faulthandler.dump_traceback_later(SILENT_S, exit=True)          # a stalled card ends the process with its stack
    px = Pixels(mod, len(np.load(tdir(V1, mod) / "present.npy", mmap_mode="r")))
    encode, gpu = encoder(mod)
    t0, k7 = time.time(), np.arange(1, VIEWS)
    for c0 in range(0, len(todo), CHUNK):
        faulthandler.dump_traceback_later(SILENT_S, exit=True)
        r = todo[c0:c0 + CHUNK]
        p = px(r1[r])
        for k in k7:
            tokens[VIEWS * r + k] = encode(view_input(mod, p, int(k)))
        tokens.flush()
        present[r] = True
        save(d / "present.npy", present.reshape(-1))
        done = c0 + len(r)
        if (c0 // CHUNK) % 8 == 7 or done == len(todo):
            s = done * len(k7) / (time.time() - t0)
            print(f"{now()}   {done}/{len(todo)}  {s:.1f} images/s, {(len(todo) - done) * len(k7) / s / 60:.0f} min left", flush=True)
    faulthandler.cancel_dump_traceback_later()
    print(f"{now()} {mod} rows {lo}:{hi}: done on {gpu}", flush=True)


# ------------------------------------------------------------------------------------------------------- the GPU checks
def same_rows(a: np.ndarray, b: np.ndarray) -> int:
    return int((a == b).all(1).sum())


def cmd_precheck(a) -> None:
    """Before any new token. (1) Added patches of each pack, in the stored orientation: the tokens made here equal v1's stored
    ones. (2) Today's training patches from v1's radar pixels, in all eight orientations: equal today's. (3) The same for the
    optical ones, whose pixels differ a little between the versions: most tokens equal in the same orientation (above 0.5), few
    in any other (below 0.2). Controls, each must fail its check: the next patch's tokens, and the next orientation's."""
    idx = rows_table()
    r1, rng, n = idx["v1_row"].to_numpy(np.int64), np.random.default_rng(0), a.n
    pack = idx["pack"].to_numpy()
    new = np.concatenate([np.sort(rng.choice(np.flatnonzero((pack == p) & (np.arange(len(idx)) >= N0)), n, replace=False)) for p in layout_names()])
    old = np.sort(rng.choice(N_TRAIN0, n, replace=False))
    res = {"new_rows": new.tolist(), "today_rows": old.tolist(), "n_per_pack": n}
    faulthandler.dump_traceback_later(SILENT_S, exit=True)
    for mod in MODS:
        px = Pixels(mod, len(np.load(tdir(V1, mod) / "present.npy", mmap_mode="r")))
        encode, gpu = encoder(mod)
        v1 = np.load(tdir(V1, mod) / "tokens.npy", mmap_mode="r")
        t = encode(view_input(mod, px(r1[new]), 0))
        st, nx = v1[r1[new]], v1[r1[np.roll(new, -1)]]
        one = {"patches": len(new), "equal": same_rows(t, st), "tokens_equal": float((t == st).mean()),
               "control_next_patch_equal": same_rows(t, nx), "control_next_patch_tokens_equal": float((t == nx).mean())}
        one["pass"] = one["equal"] == len(new)
        one["control_fails"] = one["control_next_patch_equal"] == 0
        d8 = np.load(tdir(TODAY_D8, mod) / "tokens.npy", mmap_mode="r")
        p = px(r1[old])
        share, rows_eq, nxt = np.zeros((VIEWS, VIEWS)), [], []
        for k in range(VIEWS):
            t = encode(view_input(mod, p, k))
            for j in range(VIEWS):
                share[k, j] = (t == d8[VIEWS * old + j]).mean()
            rows_eq.append(same_rows(t, d8[VIEWS * old + k]))
            nxt.append(same_rows(t, d8[VIEWS * np.roll(old, -1) + k]))
        diag, off = np.diag(share), share[~np.eye(VIEWS, dtype=bool)]
        two = {"patches": n, "patches_equal_by_view": rows_eq, "tokens_equal_same_view": diag.tolist(),
               "tokens_equal_other_view_max": float(off.max()), "control_next_patch_equal_by_view": nxt}
        if mod == "S1GRD":
            two["pass"] = all(v == n for v in rows_eq)
            two["control_fails"] = bool(off.max() < 0.99) and not any(nxt)
        else:
            two["pass"] = bool(diag.min() > 0.5)
            two["control_fails"] = bool(off.max() < 0.2) and not any(nxt)
        res[mod] = {"stored_orientation": one, "today_eight_orientations": two}
        print(mod, json.dumps(res[mod]), flush=True)
    faulthandler.cancel_dump_traceback_later()
    res["pass"] = all(c["pass"] and c["control_fails"] for m in MODS for c in res[m].values())
    res.update(gpu=gpu, at=now(), code_sha256=sha256(Path(__file__)))
    write_json(OUT / "precheck.json", res)
    print("PASS" if res["pass"] else "FAIL", flush=True)
    sys.exit(0 if res["pass"] else 1)


def block(which: str, n: int):
    return (N0, N4) if which == "x4" else (N4, n)


def cmd_recheck(a) -> None:
    """New tokens encoded again: a random sample of the block's patches, orientations 1-7, in batches of other patches than the run's.
    Controls: the next orientation's stored tokens, and the next patch's."""
    idx = rows_table()
    n, r1 = len(idx), idx["v1_row"].to_numpy(np.int64)
    lo, hi = block(a.set, n)
    rows = np.sort(np.random.default_rng(1).choice(np.arange(lo, hi), a.n, replace=False))
    res = {"set": a.set, "block": [lo, hi], "rows": rows.tolist()}
    faulthandler.dump_traceback_later(SILENT_S, exit=True)
    for mod in MODS:
        d = tdir(OUT / "x12/d8", mod)
        st, pr = np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy").reshape(n, VIEWS)
        px = Pixels(mod, len(np.load(tdir(V1, mod) / "present.npy", mmap_mode="r")))
        encode, gpu = encoder(mod)
        p = px(r1[rows])
        eq, cv, cp = [], [], []
        for k in range(1, VIEWS):
            t = encode(view_input(mod, p, k))
            eq.append(same_rows(t, st[VIEWS * rows + k]))
            cv.append(same_rows(t, st[VIEWS * rows + (k % (VIEWS - 1)) + 1]))
            cp.append(same_rows(t, st[VIEWS * np.roll(rows, -1) + k]))
        r = {"complete": bool(pr[lo:hi].all()), "patches": len(rows), "equal_by_view": eq, "control_next_view": cv, "control_next_patch": cp}
        r["pass"] = r["complete"] and all(v == len(rows) for v in eq)
        r["control_fails"] = not any(cv) and not any(cp)
        res[mod] = r
        print(mod, json.dumps(r), flush=True)
    faulthandler.cancel_dump_traceback_later()
    res["pass"] = all(res[m]["pass"] and res[m]["control_fails"] for m in MODS)
    res.update(gpu=gpu, at=now(), code_sha256=sha256(Path(__file__)))
    write_json(OUT / f"recheck_{a.set}.json", res)
    print("PASS" if res["pass"] else "FAIL", flush=True)
    sys.exit(0 if res["pass"] else 1)


# ------------------------------------------------------------------------------------------------------- the finished sets
def sums(root: Path) -> None:
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{sha256(root / f)}  {f}\n" for f in files))
    print(f"{now()} {root}: {len(files)} files, SHA256SUMS written", flush=True)


def token_meta(mod: str, src: Path, **kw) -> dict:
    """The keys the reader checks (modality, crop, tokens_per_sample, n_rows, views), and where the tokens come from."""
    m = json.loads((src / "metadata.json").read_text())
    keep = {k: m[k] for k in ("tokenizer", "crop", "tokens_per_sample", "batch", "gpu")}
    return {"modality": mod, **keep, "tail_padding": "first row repeated", "tf32": False, **kw, "fork_commit": _commit(), "written": now()}


def cmd_finish(a) -> None:
    idx, y = rows_table(), np.load(OUT / "labels19.npy")
    n12 = len(idx)
    n = N4 if a.set == "x4" else n12
    root = OUT / a.set
    pre, re_ = json.loads((OUT / "precheck.json").read_text()), json.loads((OUT / f"recheck_{a.set}.json").read_text())
    if not (pre["pass"] and re_["pass"]):
        raise SystemExit("a GPU check has not passed")
    (root / "tok").mkdir(parents=True, exist_ok=True)
    idx.iloc[:n].to_parquet(root / "tok/index.parquet", index=False)
    save(root / "tok/labels19.npy", y[:n])
    for mod in MODS:
        for part, w in (("tok", 1), ("d8", VIEWS)):
            src, dst = tdir(OUT / "x12" / part, mod), tdir(root / part, mod)
            pr = np.load(src / "present.npy")[: n * w]
            if not pr.all():
                raise SystemExit(f"{src}: {int((~pr).sum())} of the set's rows are not there")
            if a.set == "x4":
                dst.mkdir(parents=True, exist_ok=True)
                save(dst / "tokens.npy", np.asarray(np.load(src / "tokens.npy", mmap_mode="r")[: n * w]))
                save(dst / "present.npy", pr)
            kw = dict(task=f"benv2_more {a.set}" + (" dihedral views" if w == VIEWS else ""), n_rows=n * w, n_present=n * w, complete=True,
                      rows=f"0-{N_TRAIN0 - 1} GEO-Bench-2 train, {N_TRAIN0}-{N0 - 1} GEO-Bench-2 val, {N0}-{n - 1} added (index.parquet: source, v1_row)",
                      added="BigEarthNet v1 pixels, eo/ben/preprocess.py; labels of the v2 release by patch id")
            if w == VIEWS:
                kw.update(views=VIEWS, layout="patch-major: row 8 i + k = index row i in view k (eo/geobench/s2.dihedral)")
            write_json(dst / "metadata.json", token_meta(mod, tdir(V1, mod), **kw))
    for part in ("tok", "d8"):
        sums(root / part)


def cmd_oldval(a) -> None:
    """GEO-Bench-2's rows without test, its 4,000 validation patches carrying v1's tokens (S2 processed the older way; S1 is
    the same). Row numbers, labels and dates are today's. The training rows hold no tokens, and the reader refuses them."""
    idx, y = rows_table().iloc[:N0], np.load(OUT / "labels19.npy")[:N0]
    r1, root = idx["v1_row"].to_numpy(np.int64), OUT / "oldval/tok"
    root.mkdir(parents=True, exist_ok=True)
    idx.to_parquet(root / "index.parquet", index=False)
    save(root / "labels19.npy", y)
    val = np.arange(N_TRAIN0, N0)
    for mod in MODS:
        t = np.zeros((N0, TOKENS), np.uint16)
        t[val] = np.load(tdir(V1, mod) / "tokens.npy", mmap_mode="r")[r1[val]]
        p = np.zeros(N0, bool)
        p[val] = np.load(tdir(V1, mod) / "present.npy")[r1[val]]
        assert p[val].all()
        d = tdir(root, mod)
        d.mkdir(parents=True, exist_ok=True)
        save(d / "tokens.npy", t)
        save(d / "present.npy", p)
        write_json(d / "metadata.json", token_meta(mod, tdir(V1, mod), task="benv2_more oldval", n_rows=N0, n_present=N_VAL, complete=False,
                                                   rows=f"{N_TRAIN0}-{N0 - 1}: GEO-Bench-2's validation patches with BigEarthNet v1's tokens; no other row"))
    sums(root)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("rows", "arrays", "oldval"):
        sub.add_parser(c)
    p = sub.add_parser("precheck")
    p.add_argument("--n", type=int, default=96)
    p = sub.add_parser("tokens")
    p.add_argument("--modality", required=True, choices=MODS)
    p.add_argument("--rows", required=True, help="first:last+1, x12 rows")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("recheck")
    p.add_argument("--set", required=True, choices=("x4", "x12"))
    p.add_argument("--n", type=int, default=96)
    p = sub.add_parser("finish")
    p.add_argument("--set", required=True, choices=("x4", "x12"))
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
