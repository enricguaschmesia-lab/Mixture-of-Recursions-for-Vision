#!/usr/bin/env python
"""BigEarthNet v2 with 4 and 12 times the labelled patches, and today's patches in the older version: the gate (Paper C, the scaling
runs; `.venv`, CPU).

    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_benv2_more.py --set x4|x12|oldval|old20k [--root DIR]

eo/experiments/paper_c/benv2_more.py builds the sets (old20k: benv2_old20k.py, with benv2_more's functions); this file holds them against their sources, which it reads itself (the
release's index, GEO-Bench-2's 28,000-row roots, BigEarthNet v1's index and tokens). Every check has a control that must fail,
and the gate passes only if every check holds and every control fails. Writes <root>/gate_<set>.json.

  ZM1  Today's rows unchanged. The set's first 24,000 rows are GEO-Bench-2's training and validation rows: index, labels, tokens in
       the stored orientation and in all eight. Control: today's rows moved by one; every single comparison must fail.
  ZM2  No held-out patch in training. Every training row lies in the release's training split by patch id; no patch of the
       release's validation or test split is among them, by patch id, by v1 patch or by radar patch; no test row; the
       validation rows are GEO-Bench-2's. Control: one validation and one test patch planted among the training rows; each of
       the four searches must find both.
  ZM3  Labels. Every row's classes are the release's for its patch id (the class names mapped here, not by the builder). Control: the
       labels moved by one row. Beside: how often v1's own labels would have differed.
  ZM4  Pairing. Each row's v1 patch is the one the release names, the radar names agree, and the added rows' tokens in the stored
       orientation are v1's stored ones, in both roots. Control: the pairing shifted by one patch.
  ZM5  The new orientations. All there and in the codebook; the share of tokens an orientation has in common with the stored one is
       today's within 0.02 (S2) or 0.005 (S1); no more constant or unturned patches than today's rate allows. Controls: the
       stored orientation in place of a new one, and rows never written (zeros).
  ZM11 The orientation of every written block. A turned patch's codes lie closest to the stored code grid turned the same way (steps of
       the five code digits, mean over a chunk of 256 patches): in every chunk the run wrote and in every orientation, the nearest
       of the eight turned grids must be the right one, and over all patches the share whose own nearest grid is the right one
       must be today's within 0.03. Controls: the orientations moved on by one, and the patches moved by one.
  ZM6  Nested. x4 is x12's first 84,000 rows, in every file. Control: x12 moved by one row.
  ZM7  The reader, as the one-model mixture calls it (thread1_mix.task_config and BenStreams, 240,000 examples): rows, longest
       example and examples per micro-batch; today's patches give today's examples, bit for bit, at three seeds and three
       epochs, and so does the whole validation set; an added patch's example holds its orientation's tokens, its date and
       its classes. Controls: another seed's draws; a dihedral root of another size is refused.
  ZM8  oldval. Row numbers, labels, dates and radar tokens are today's; the S2 tokens are v1's stored ones (0.6 to 0.8 of them
       equal today's); the reader serves its prompts and refuses its training role. Control: the patches moved by one.
  ZM9  SHA256SUMS matches the files. Control: one byte of one file changed (on a copy).
  ZM10 The GPU checks' records (precheck, recheck) pass, their controls fail, and they were made by this checkout's builder.

old20k (today's 24,000 rows, the training rows' optical images from v1) runs ZM1 to ZM5, ZM11 and ZM9 on its own row ranges: every token
but the training rows' optical ones must be today's (ZM1), and those must be v1's (ZM4, ZM5, ZM11). And:
  ZM12 Against today's optical tokens, all 20,000 patches in all eight orientations: the same patch in the same orientation shares 0.6 to
       0.8 of its tokens, and above 0.5 in every block of 250. Controls: the next patch, the next orientation, today's dihedral root in
       place of this one, and a root with only view 0 replaced; each must fall outside.
  ZM13 The reader, as the one-model mixture calls it: at three seeds the task's record is today's (rows, examples, micro-batches), a radar
       example is today's bit for bit, an example with the optical image differs from today's in exactly the tokens in which the two
       arrays differ, examples equal ones put together by hand, and the validation examples are today's. Controls: today's
       examples against the older arrays, another seed's draws, and either root's orientations under the other's index.
  ZM14 The records of the pairing (no patch without an older counterpart, the radar pixels of both versions equal) and of the GPU checks
       pass, their controls fail, and they were made by this checkout's script with the builder that made x12.

No label of a test patch is read: the release's labels are loaded for its training and validation splits only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ROOT = Path("/data/enric/data/benv2_more")
META = Path("/data/enric/data/reben/metadata_20261230/metadata.parquet")
V1 = Path("/data/enric/data/BigEarthNet")
TODAY, TODAY_D8 = Path("/data/enric/data/geobench2/benv2/tok"), Path("/data/enric/data/geobench2_tta/benv2/tok")
DIR = {"S2L2A": "S2L2A_tok224", "S1GRD": "S1GRD_tok224"}
N_TRAIN0, N0, N4, N12, V = 20000, 24000, 84000, 241865, 8
CODEBOOK = 15360
BAND = {"S2L2A": 0.02, "S1GRD": 0.005}
#: the release's class names in the canonical order (eo/ben/labels.NEW_LABELS, whose only other spelling is "Transitional woodland/shrub")
NAMES = ("Urban fabric", "Industrial or commercial units", "Arable land", "Permanent crops", "Pastures", "Complex cultivation patterns",
         "Land principally occupied by agriculture, with significant areas of natural vegetation", "Agro-forestry areas",
         "Broad-leaved forest", "Coniferous forest", "Mixed forest", "Natural grassland and sparsely vegetated areas",
         "Moors, heathland and sclerophyllous vegetation", "Transitional woodland, shrub", "Beaches, dunes, sands", "Inland wetlands",
         "Coastal wetlands", "Inland waters", "Marine waters")
CFG, EXPOSURE, CAP, VOCAB = "eo_ben/benv2_opt_d8", 240000, 16728, 85680                     # the one model's BEN task (eo_thread1/m1)


def npy(p: Path):
    return np.load(p, mmap_mode="r")


def arr(root: Path, part: str, mod: str, what: str = "tokens"):
    return npy(root / part / DIR[mod] / f"{what}.npy")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


class Set:
    def __init__(self, root: Path, name: str):
        self.name, self.root, self.all = name, root / name, root
        self.idx = pd.read_parquet(self.root / "tok/index.parquet")
        self.y = np.load(self.root / "tok/labels19.npy")
        self.n = len(self.idx)
        older = name == "old20k"
        self.new = {"S2L2A": (0, N_TRAIN0)} if older else {m: (N0, self.n) for m in DIR}                    # rows with v1's tokens
        self.kept = {"S2L2A": (N_TRAIN0, N0), "S1GRD": (0, N0)} if older else {m: (0, N0) for m in DIR}     # rows with today's
        self.word = "older" if older else "added"


# ------------------------------------------------------------------------------------------------------- sources
def ids():
    """Every patch of the release: id, split, radar and v1 names. No label."""
    return pd.read_parquet(META, columns=["patch_id", "split", "s1_name", "s2v1_name"])


def v1_index(cols=("row", "s2", "s1")):
    return pd.read_parquet(V1 / "index_v1.parquet", columns=list(cols))


# ------------------------------------------------------------------------------------------------------- the checks
def zm1(s: Set):
    t, y0 = pd.read_parquet(TODAY / "index.parquet").iloc[:N0], np.load(TODAY / "labels19.npy")[:N0]
    parts = [("tok", TODAY, 1), ("d8", TODAY_D8, V)]

    def same(shift):
        a = s.idx.iloc[:N0][list(t.columns)].reset_index(drop=True)
        b = t.iloc[np.roll(np.arange(N0), -shift)].reset_index(drop=True)
        r = {"index": bool(a.equals(b)), "labels": bool(np.array_equal(s.y[:N0], np.roll(y0, -shift, 0)))}
        for part, src, w in parts:
            for m, (lo, hi) in s.kept.items():
                x = np.asarray(npy(src / DIR[m] / "tokens.npy")[lo * w: hi * w])
                r[f"{part} {m}"] = bool(np.array_equal(arr(s.root, part, m)[lo * w: hi * w], np.roll(x, -shift * w, 0)))
        return r
    ok, ctl = same(0), same(1)
    return all(ok.values()), not any(ctl.values()), {"equal": ok, "control_moved_by_one": ctl}


def zm2(s: Set):
    m, i1 = ids(), v1_index()
    row1 = dict(zip(i1["s2"], i1["row"]))
    split = dict(zip(m["patch_id"], m["split"]))
    held = m[m["split"] != "train"]
    held_id, held_v1, held_s1 = set(held["patch_id"]), set(held["s2v1_name"].map(row1).dropna().astype(int)), set(held["s1_name"])
    s1of = dict(zip(m["patch_id"], m["s1_name"]))

    def find(tr):
        return {"not in the training split": int((tr["patch_id"].map(split) != "train").sum()),
                "held-out patch id": int(tr["patch_id"].isin(held_id).sum()), "held-out v1 patch": int(tr["v1_row"].isin(held_v1).sum()),
                "held-out radar patch": int(tr["patch_id"].map(s1of).isin(held_s1).sum())}
    tr = s.idx[s.idx["split"] == "train"][["patch_id", "v1_row"]].copy()
    got = find(tr)
    t = pd.read_parquet(TODAY / "index.parquet", columns=["patch_id", "split"])
    rest = {"test rows": int((s.idx["split"] == "test").sum()), "splits": s.idx["split"].value_counts().to_dict(),
            "validation is GEO-Bench-2's": s.idx.loc[s.idx["split"] == "val", "patch_id"].tolist() == t.loc[t["split"] == "val", "patch_id"].tolist(),
            "distinct patches": int(s.idx["patch_id"].nunique()), "distinct v1 patches": int(s.idx["v1_row"].nunique())}
    bad = tr.copy()
    for j, sp in enumerate(("validation", "test")):
        p = held[held["split"] == sp].iloc[7]
        bad.iloc[min(N_TRAIN0, len(bad) - 10) + 5 + j] = [p["patch_id"], int(row1[p["s2v1_name"]])]
    ctl = find(bad)
    ok = not any(got.values()) and rest["test rows"] == 0 and rest["validation is GEO-Bench-2's"] and rest["distinct patches"] == rest["distinct v1 patches"] == s.n
    return ok, all(v == 2 for v in ctl.values()), {"found": got, **rest, "control_two_planted": ctl}


def zm3(s: Set):
    from eo.ben import labels as L
    assert [n.replace("woodland, shrub", "woodland/shrub") for n in NAMES] == L.NEW_LABELS
    r = pd.read_parquet(META, columns=["patch_id", "split", "labels"], filters=[("split", "in", ["train", "validation"])])
    assert not (r["split"] == "test").any()
    r = r[r["patch_id"].isin(set(s.idx["patch_id"]))].set_index("patch_id").loc[s.idx["patch_id"]]
    pos = {c: i for i, c in enumerate(NAMES)}
    y = np.zeros((s.n, 19), np.int8)
    ii = np.repeat(np.arange(s.n), r["labels"].map(len))
    y[ii, [pos[c] for v in r["labels"] for c in v]] = 1
    eq = int((y == s.y).all(1).sum())
    ctl = int((np.roll(y, -1, 0) == s.y).all(1).sum())
    m1 = v1_index(("row", "labels19"))["labels19"].to_numpy(np.int64)[s.idx["v1_row"].to_numpy()]
    have = m1 >= 0
    mine = (s.y.astype(np.int64) << np.arange(19)).sum(1)
    k = s.y.sum(1)
    info = {"rows": s.n, "rows equal": eq, "classes per patch": np.bincount(k).tolist(), "control_moved_by_one_equal": ctl,
            "beside: patches whose v1 labels we hold": int(have.sum()), "beside: of them, v1's own labels equal": int((m1[have] == mine[have]).sum()),
            "classes present in training": int((s.y[(s.idx["split"] == "train").to_numpy()].sum(0) > 0).sum())}
    return eq == s.n and k.max() <= 8 and k.min() >= 1 and info["classes present in training"] == 19, ctl < 0.1 * s.n, info


def zm4(s: Set):
    m, i1 = ids().set_index("patch_id"), v1_index()
    row1, s1 = dict(zip(i1["s2"], i1["row"])), i1["s1"].to_numpy()
    rel = m.loc[s.idx["patch_id"]]
    want, r = rel["s2v1_name"].map(row1).to_numpy(np.int64), s.idx["v1_row"].to_numpy(np.int64)
    names = rel["s1_name"].to_numpy()
    info = {"v1 patch is the release's": int((want == r).sum()), "radar names agree": int((s1[r] == names).sum()),
            "control: radar names agree, shifted": int((s1[np.roll(r, -1)] == names).sum())}
    ok, ctl = info["v1 patch is the release's"] == info["radar names agree"] == s.n, info["control: radar names agree, shifted"] < 0.01 * s.n
    for mod, (lo, hi) in s.new.items():
        n1, v1 = hi - lo, npy(V1 / DIR[mod] / "tokens.npy")
        a, b = v1[r[lo:hi]], v1[np.roll(r[lo:hi], -1)]
        t, d = np.asarray(arr(s.root, "tok", mod)[lo:hi]), np.asarray(arr(s.root, "d8", mod)[lo * V: hi * V: V])
        e = {"tok": int((t == a).all(1).sum()), "d8 view 0": int((d == a).all(1).sum()), "control shifted": int((t == b).all(1).sum())}
        info[mod] = {f"{s.word} rows": n1, **e}
        ok, ctl = ok and e["tok"] == e["d8 view 0"] == n1, ctl and e["control shifted"] < 0.01 * n1
    return ok, ctl, info


def shares(d, lo: int, hi: int):
    """Per view: (share of tokens equal to view 0's, patches wholly equal to view 0, patches with one repeated token)."""
    out = np.zeros((V, 3))
    for c in range(lo, hi, 20000):
        x = np.asarray(d[c * V: min(c + 20000, hi) * V]).reshape(-1, V, 196)
        e = x == x[:, :1]
        out += np.stack([e.sum((0, 2)) / 196, e.all(2).sum(0), (x == x[:, :, :1]).all(2).sum(0)], 1)
    return out / (hi - lo)


def zm5(s: Set):
    ok, ctl, info = True, True, {}
    for mod, (lo, hi) in s.new.items():
        d, p = arr(s.root, "d8", mod), arr(s.root, "d8", mod, "present")
        assert d.shape == (s.n * V, 196) and d.dtype == np.uint16 and p.shape == (s.n * V,)
        new, old = shares(d, lo, hi), shares(npy(TODAY_D8 / DIR[mod] / "tokens.npy"), 0, N_TRAIN0)

        def fine(x):                                                    # x: (views, 3) as shares gives them
            return bool((np.abs(x[1:, 0] - old[1:, 0]) <= BAND[mod]).all() and (x[1:, 1] <= old[1:, 1] + 1e-3).all()
                        and (x[1:, 2] <= old[1:, 2] + 1e-3).all())
        mx = max(int(np.asarray(d[c:c + 400000]).max()) for c in range(0, len(d), 400000))
        unturned, zeros = np.tile(new[:1], (V, 1)), np.array([[1.0, 1.0, new[0, 2]]] + [[0.0, 0.0, 1.0]] * (V - 1))
        r = {"complete": bool(np.asarray(p).all()), "largest token": mx, f"share equal to view 0, {s.word}": new[:, 0].tolist(),
             "today": old[:, 0].tolist(), f"patches equal to view 0, {s.word}": new[1:, 1].tolist(), "today, patches": old[1:, 1].tolist(),
             f"constant patches, {s.word}": new[:, 2].tolist(), "constant patches, today": old[:, 2].tolist(),
             "control_unturned_passes": fine(unturned), "control_zeros_passes": fine(zeros)}
        info[mod] = r
        ok = ok and r["complete"] and mx < CODEBOOK and fine(new)
        ctl = ctl and not r["control_unturned_passes"] and not r["control_zeros_passes"]
    return ok, ctl, info


_DIV = np.array([1, 8, 64, 512, 3072])                                   # the codes' five digits: 8 x 8 x 8 x 6 x 5 levels
_LEV = np.array([8, 8, 8, 6, 5])


def turned(d, rows: np.ndarray, roll_view: int = 0, roll_row: int = 0):
    """(n, 8, 8): for each patch and orientation k, the mean digit steps from its codes to the stored grid turned by each j."""
    from eo.geobench.s2 import dihedral
    dig = lambda a: ((a.astype(np.int64)[..., None] // _DIV) % _LEV).astype(np.int8)
    x = np.asarray(d[rows[0] * V: (rows[-1] + 1) * V]).reshape(len(rows), V, 14, 14)
    base = np.roll(x[:, 0], -roll_row, 0)
    grid = np.stack([dig(dihedral(base, j)) for j in range(V)], 1).reshape(len(rows), V, -1)
    out = np.empty((len(rows), V, V), np.float32)
    for k in range(V):
        a = dig(x[:, (k + roll_view - 1) % 7 + 1 if k else 0]).reshape(len(rows), 1, -1)
        out[:, k] = np.abs(a - grid).sum(-1, dtype=np.int32) / 196
    return out


def zm11(s: Set, chunk: int = 256):
    ok, ctl, info = True, True, {}
    want = np.arange(1, V)
    for mod, (lo0, hi0) in s.new.items():
        d, d0 = arr(s.root, "d8", mod), npy(TODAY_D8 / DIR[mod] / "tokens.npy")

        def look(d, lo, hi, **kw):
            wrong = n = 0
            right, worst = np.zeros(V - 1), 0.0
            for c in range(lo, hi, chunk):
                m = turned(d, np.arange(c, min(c + chunk, hi)), **kw)[:, 1:]
                mean = m.mean(0)
                wrong, n = wrong + int((mean.argmin(1) != want).sum()), n + V - 1
                own = mean[np.arange(V - 1), want]
                rest = np.where(np.arange(V) == want[:, None], np.inf, mean).min(1)
                worst = max(worst, float((own / np.maximum(rest, 1e-9)).max()))
                right += (m.argmin(2) == want).sum(0)
            return {"blocks of 256 x orientation": n, "nearest grid wrong": wrong, "largest ratio, right to next": worst, "patches right": (right / (hi - lo)).tolist()}
        new, old = look(d, lo0, hi0), look(d0, 0, N_TRAIN0)
        c1, c2 = look(d, lo0, lo0 + 20 * chunk, roll_view=1), look(d, lo0, lo0 + 20 * chunk, roll_row=1)
        good = new["nearest grid wrong"] == 0 and bool((np.abs(np.subtract(new["patches right"], old["patches right"])) <= 0.03).all())
        info[mod] = {s.word: new, "today": old, "control_next_orientation": c1, "control_next_patch": c2}
        ok = ok and good
        ctl = ctl and c1["nearest grid wrong"] > 0.9 * c1["blocks of 256 x orientation"] and c2["nearest grid wrong"] > 0.3 * c2["blocks of 256 x orientation"]
    return ok, ctl, info


def zm6(s: Set):
    a, b = Set(s.all, "x4") if s.name != "x4" else s, s.all / "x12"

    def same(shift):
        r = {}
        for part, w in (("tok", 1), ("d8", V)):
            for mod in DIR:
                r[f"{part} {mod}"] = bool(np.array_equal(arr(a.root, part, mod), arr(b, part, mod)[shift * w: (N4 + shift) * w]))
        full, y = pd.read_parquet(s.all / "rows.parquet"), np.load(s.all / "labels19.npy")
        r["index"] = bool(a.idx.equals(full.iloc[shift: N4 + shift].reset_index(drop=True)))
        r["labels"] = bool(np.array_equal(a.y, y[shift: N4 + shift]))
        if (b / "tok/index.parquet").exists():
            f2 = pd.read_parquet(b / "tok/index.parquet")
            r["index of x12"] = bool(a.idx.equals(f2.iloc[shift: N4 + shift].reset_index(drop=True))) and len(f2) == N12
            r["labels of x12"] = bool(np.array_equal(a.y, np.load(b / "tok/labels19.npy", mmap_mode="r")[shift: N4 + shift]))
        return r
    ok, ctl = same(0), same(1)
    return all(ok.values()) and a.n == N4, not any(ctl.values()), {"equal": ok, "control_moved_by_one": ctl}


def _ben(tok: Path, d8: Path, seed: int, role: str):
    from eo.data import ben_dataset as B, thread1_mix as TM
    e = TM.TaskEntry("ben", CFG, EXPOSURE, (f"ben.root={tok}", f"ben.dihedral={d8}"))
    c = TM.task_config(e, seed, VOCAB)
    return B.from_config(c, role, max_length=int(c.max_length))


def _same(a, b) -> bool:
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def zm7(s: Set):
    from eo.data import thread1_mix as TM
    tok, d8 = s.root / "tok", s.root / "d8"
    rng, info, ok, ctl = np.random.default_rng(0), {"by_seed": {}}, True, True
    added = np.arange(N_TRAIN0, s.n - 4000)                              # positions in the training role
    for seed in (42, 43, 44):
        new, old = _ben(tok, d8, seed, "train"), _ben(TODAY, TODAY_D8, seed, "train")
        assert (new.rows[:N_TRAIN0] == np.arange(N_TRAIN0)).all() and (new.rows[N_TRAIN0:] == np.arange(N0, s.n)).all()
        r1, r0 = TM.BenStreams(new, EXPOSURE, CAP).record(), TM.BenStreams(old, EXPOSURE, CAP).record()
        keys = ("max_classes", "length", "per", "max_length", "date", "conditions", "loss_on")
        rec = {"rows": r1["rows"], "epochs": r1["epochs"], "microbatches": r1["microbatches"], "today": r0["microbatches"], "examples": r1["examples"],
               **{k: r1[k] for k in ("max_classes", "length", "per")}, "lengths are today's": all(r1[k] == r0[k] for k in keys)}
        eq = n = other = 0
        for e in (0, 1, 2):
            new.set_epoch(e), old.set_epoch(e)
            for p in rng.choice(N_TRAIN0, 200, replace=False):
                eq, n = eq + _same(new[int(p)], old[int(p)]), n + 1
        rec["today's training examples equal"] = f"{eq} of {n}"
        if seed == 42:
            x = _ben(tok, d8, 43, "train")
            new.set_epoch(0), x.set_epoch(0)
            pick = rng.choice(added, 400, replace=False)
            other = sum(_same(new[int(p)], x[int(p)]) for p in pick)
            good = sum(_by_hand(new, s, int(p)) for p in pick)
            rec["added examples right, by hand"], rec["control: equal under another seed"] = f"{good} of 400", other
            ok, ctl = ok and good == 400, ctl and other < 40                 # another seed gives the same inputs and view to 5/18 x 1/8 of them: 14
        v1, v0 = _ben(tok, d8, seed, "val"), _ben(TODAY, TODAY_D8, seed, "val")
        ve = sum(_same(v1[p], v0[p]) for p in range(len(v0)))
        rec["validation examples equal"] = f"{ve} of {len(v0)}"
        ok = ok and rec["lengths are today's"] and eq == n and ve == len(v0) == len(v1) == 4000 and r1["rows"] == s.n - 4000
        info["by_seed"][seed] = rec
    try:
        _ben(tok, TODAY_D8, 42, "train")
        info["control: today's dihedral root with this index"] = "accepted"
        ctl = False
    except RuntimeError as err:
        info["control: today's dihedral root with this index"] = f"refused: {str(err)[-90:]}"
    return ok, ctl, info


def _by_hand(ds, s: Set, p: int) -> bool:
    """Training example p against the arrays: date block, each input's block in the drawn orientation, label block."""
    from eo.data import ben_vocab_nc as NC
    row, x = int(ds.rows[p]), ds[p]
    k, srcs = ds.view_for(p), ds.inputs_for(p)
    y, mo, d = (int(v) for v in s.idx["date"][row].split("-"))
    doy = date(y, mo, d).timetuple().tm_yday
    want = list(NC.date_block(y - 2015, (doy - 1) // 5))
    for q in srcs:
        mod = {"S2": "S2L2A", "S1": "S1GRD"}[q]
        inf = NC.get_modality(mod)
        want += [inf.bo_id] + (np.asarray(arr(s.root, "d8", mod)[V * row + k]).astype(np.int64) + inf.codebook_offset).tolist() + [inf.eo_id]
    n_in = len(want)
    cl = np.flatnonzero(s.y[row]).tolist()
    want += [NC.BO_BEN] + [NC.CLASS_IDS[c] for c in cl] + [NC.EO_BEN]
    got, lab = x["input_ids"].tolist(), x["labels"].tolist()
    return (got[: len(want)] == want and set(got[len(want):]) <= {NC.PAD_ID} and lab[n_in + 1: len(want)] == want[n_in + 1:]
            and all(v == -100 for v in lab[: n_in + 1] + lab[len(want):]) and s.idx["date"][row] == "-".join(
                (s.idx["patch_id"][row].split("_")[2][:4], s.idx["patch_id"][row].split("_")[2][4:6], s.idx["patch_id"][row].split("_")[2][6:8])))


def zm8(s: Set):
    from eo.data import ben_dataset as B, thread1_mix as TM
    t, y0, val = pd.read_parquet(TODAY / "index.parquet").iloc[:N0], np.load(TODAY / "labels19.npy")[:N0], np.arange(N_TRAIN0, N0)
    r1 = s.idx["v1_row"].to_numpy(np.int64)
    v1, now = {m: npy(V1 / DIR[m] / "tokens.npy") for m in DIR}, {m: np.asarray(npy(TODAY / DIR[m] / "tokens.npy")[:N0]) for m in DIR}
    mine = {m: np.asarray(arr(s.root, "tok", m)) for m in DIR}

    def look(shift):
        w = np.roll(val, -shift)
        return {"index": bool(s.idx.iloc[val][list(t.columns)].reset_index(drop=True).equals(t.iloc[w].reset_index(drop=True))),
                "labels": bool(np.array_equal(s.y[val], y0[w])),
                "S1 equal to today's": int((mine["S1GRD"][val] == now["S1GRD"][w]).all(1).sum()),
                "S1 equal to v1's": int((mine["S1GRD"][val] == v1["S1GRD"][r1[w]]).all(1).sum()),
                "S2 equal to v1's": int((mine["S2L2A"][val] == v1["S2L2A"][r1[w]]).all(1).sum()),
                "S2 tokens equal to today's": float((mine["S2L2A"][val] == now["S2L2A"][w]).mean())}
    a, b = look(0), look(1)
    pres = {m: np.asarray(arr(s.root, "tok", m, "present")) for m in DIR}
    ok = s.n == N0 and a["index"] and a["labels"] and a["S1 equal to today's"] == a["S1 equal to v1's"] == a["S2 equal to v1's"] == 4000 \
        and 0.6 < a["S2 tokens equal to today's"] < 0.8 and all((p == (np.arange(N0) >= N_TRAIN0)).all() for p in pres.values())
    ctl = not b["index"] and not b["labels"] and max(b["S1 equal to today's"], b["S1 equal to v1's"], b["S2 equal to v1's"]) < 40 and b["S2 tokens equal to today's"] < 0.2
    c = TM.task_config(TM.TaskEntry("ben", CFG, EXPOSURE, (f"ben.root={s.root / 'tok'}",)), 42, VOCAB)
    ds, d0 = B.from_config(c, "val", max_length=int(c.max_length)), _ben(TODAY, TODAY_D8, 42, "val")
    pr = [bool((ds.prompt(p, q) == d0.prompt(p, q)).all()) for p in range(0, 4000, 40) for q in ("S1", "S2", "S1S2")]
    prom = {"prompts equal to today's, S1": sum(pr[0::3]), "S2": sum(pr[1::3]), "S1S2": sum(pr[2::3]), "of": 100,
            "classes equal": all(ds.classes(int(r)) == d0.classes(int(r)) for r in val), "rows equal": bool((ds.rows == d0.rows).all())}
    ok = ok and prom["prompts equal to today's, S1"] == 100 and prom["S2"] < 5 and prom["S1S2"] < 5 and prom["classes equal"] and prom["rows equal"]
    refused = {}
    for role in ("train", "test"):
        try:
            B.from_config(c, role, max_length=int(c.max_length))
            refused[role] = "accepted"
            ok = False
        except (RuntimeError, ValueError) as err:
            refused[role] = f"refused: {str(err)[-80:]}"
    return ok, ctl, {"validation": a, "control_moved_by_one": b, "reader": prom, "roles": refused}


def zm9(s: Set):
    def diff(root):
        want = dict(reversed(x.split("  ", 1)) for x in (root / "SHA256SUMS").read_text().splitlines())
        have = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
        return sorted(set(want) ^ have) + [f for f in sorted(set(want) & have) if sha(root / f) != want[f]]
    parts = [s.root / p for p in ("tok", "d8") if (s.root / p).exists()]
    bad = {str(p): diff(p) for p in parts}
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        c = Path(td) / "tok"
        shutil.copytree(s.root / "tok", c)
        f = c / "labels19.npy"
        b = bytearray(f.read_bytes())
        b[200] ^= 1
        f.write_bytes(bytes(b))
        ctl = diff(c)
    return not any(bad.values()), ctl == ["labels19.npy"], {"differ": bad, "control_one_byte": ctl}


def zm10(s: Set):
    code = sha(REPO / "eo/experiments/paper_c/benv2_more.py")
    pre, re_ = json.loads((s.all / "precheck.json").read_text()), json.loads((s.all / f"recheck_{s.name}.json").read_text())
    good = {"precheck": all(c["pass"] for m in DIR for c in pre[m].values()), "recheck": all(re_[m]["pass"] for m in DIR),
            "recheck covers the added block": re_["block"] == ([N0, N4] if s.name == "x4" else [N4, N12]),
            "made by this builder": pre["code_sha256"] == re_["code_sha256"] == code}
    ctl = all(c["control_fails"] for m in DIR for c in pre[m].values()) and all(re_[m]["control_fails"] for m in DIR)
    return all(good.values()), ctl, {**good, "builder": code, "gpu": [pre["gpu"], re_["gpu"]], "at": [pre["at"], re_["at"]]}


def zm12(s: Set, block: int = 250):
    a, b = arr(s.root, "d8", "S2L2A"), npy(TODAY_D8 / DIR["S2L2A"] / "tokens.npy")

    def equal(row=0, view=0, a=a):
        """(blocks, 8): the share of tokens a block's patches have in common with today's root, each orientation."""
        out = np.empty((N_TRAIN0 // block, V))
        for j, c in enumerate(range(0, N_TRAIN0, block)):
            x, y = (np.asarray(z[c * V: (c + block) * V]).reshape(block, V, 196) for z in (a, b))
            out[j] = (x == np.roll(np.roll(y, -row, 0), -view, 1)).mean((0, 2))
        return out

    def fine(e):
        return bool((e.mean(0) > 0.6).all() and (e.mean(0) < 0.8).all() and e.min() > 0.5)
    e, nxt, turned_, own = equal(), equal(row=1), equal(view=1), equal(a=npy(TODAY_D8 / DIR["S2L2A"] / "tokens.npy"))
    mixed = np.concatenate([e[:, :1], own[:, 1:]], 1)                    # only view 0 replaced: seven of eight orientations still today's
    info = {"tokens equal to today's, by orientation": e.mean(0).tolist(), "lowest block": float(e.min()), "highest block": float(e.max()),
            "control, next patch: highest block": float(nxt.max()), "control, next orientation: highest block": float(turned_.max()),
            "control, today's dihedral root in its place": {"equal, lowest block": float(own.min()), "passes": fine(own)},
            "control, only view 0 replaced": {"passes": fine(mixed)}}
    return fine(e), not fine(nxt) and not fine(turned_) and max(nxt.max(), turned_.max()) < 0.2 and own.min() == 1 and not fine(own) and not fine(mixed), info


def zm13(s: Set):
    import torch
    from eo.data import ben_vocab_nc as NC, thread1_mix as TM
    tok, d8, lo = s.root / "tok", s.root / "d8", NC.get_modality("S2L2A").codebook_offset
    mine, now = arr(s.root, "d8", "S2L2A"), npy(TODAY_D8 / DIR["S2L2A"] / "tokens.npy")
    rng, info, ok, ctl = np.random.default_rng(0), {"by_seed": {}}, True, True

    def optical_only(x, y, row, k) -> bool:
        """x and y differ in exactly the optical tokens in which the two arrays differ in this orientation."""
        d = x["input_ids"] != y["input_ids"]
        ids = torch.cat([x["input_ids"][d], y["input_ids"][d]])
        return (x.keys() == y.keys() and all(torch.equal(x[q], y[q]) for q in x if q != "input_ids") and bool(((ids >= lo) & (ids < lo + CODEBOOK)).all())
                and int(d.sum()) == int((np.asarray(mine[V * row + k]) != np.asarray(now[V * row + k])).sum()))
    for seed in (42, 43, 44):
        new, old = _ben(tok, d8, seed, "train"), _ben(TODAY, TODAY_D8, seed, "train")
        assert (new.rows == np.arange(N_TRAIN0)).all() and (old.rows == new.rows).all()
        r1, r0 = TM.BenStreams(new, EXPOSURE, CAP).record(), TM.BenStreams(old, EXPOSURE, CAP).record()
        n = {"radar only": 0, "radar only, equal to today's": 0, "with the optical image": 0, "with it, differ as the arrays do": 0}
        for e in (0, 1, 2):
            new.set_epoch(e), old.set_epoch(e)
            for p in (int(v) for v in rng.choice(N_TRAIN0, 200, replace=False)):
                assert new.inputs_for(p) == old.inputs_for(p) and new.view_for(p) == old.view_for(p)
                if "S2" in new.inputs_for(p):
                    n["with the optical image"] += 1
                    n["with it, differ as the arrays do"] += optical_only(new[p], old[p], p, new.view_for(p))
                else:
                    n["radar only"] += 1
                    n["radar only, equal to today's"] += _same(new[p], old[p])
        rec = {"rows": r1["rows"], "epochs": r1["epochs"], "microbatches": r1["microbatches"], "examples": r1["examples"],
               "record is today's": r1 == r0, "fields that differ": sorted(k for k in set(r0) | set(r1) if r0.get(k) != r1.get(k)), "training examples": n}
        if seed == 42:
            x = _ben(tok, d8, 43, "train")
            new.set_epoch(0), old.set_epoch(0), x.set_epoch(0)
            pick = [int(v) for v in rng.choice(N_TRAIN0, 400, replace=False)]
            hand = sum(_by_hand(new, s, p) for p in pick)
            optical = [p for p in pick if "S2" in old.inputs_for(p)]
            today_ = sum(_by_hand(old, s, p) for p in optical)
            other = sum(_same(new[p], x[p]) for p in pick)
            rec.update({"examples right, by hand": f"{hand} of 400", "control: today's optical examples right against the older arrays": f"{today_} of {len(optical)}",
                        "control: equal under another seed": other})
            ok, ctl = ok and hand == 400, ctl and today_ < 0.02 * len(optical) and other < 40
        v1, v0 = _ben(tok, d8, seed, "val"), _ben(TODAY, TODAY_D8, seed, "val")
        ve = sum(_same(v1[p], v0[p]) for p in range(len(v0)))
        rec["validation examples equal"] = f"{ve} of {len(v0)}"
        ok = ok and r1 == r0 and r1["rows"] == N_TRAIN0 and ve == len(v0) == len(v1) == 4000 and min(n.values()) > 100 \
            and n["radar only"] == n["radar only, equal to today's"] and n["with the optical image"] == n["with it, differ as the arrays do"]
        info["by_seed"][seed] = rec
    for what, a, b in (("today's orientations with this index", tok, TODAY_D8), ("these orientations with today's index", TODAY, d8)):
        try:
            _ben(a, b, 42, "train")
            info[f"control: {what}"], ctl = "accepted", False
        except RuntimeError as err:
            info[f"control: {what}"] = f"refused: {str(err)[-90:]}"
    return ok, ctl, info


def zm14(s: Set):
    rec = {k: json.loads((s.all / f"{k}_old20k.json").read_text()) for k in ("pairs", "precheck", "recheck")}
    me, builder = (sha(REPO / f"eo/experiments/paper_c/{f}.py") for f in ("benv2_old20k", "benv2_more"))
    p = rec["pairs"]
    good = {"every patch has its older images": p["patches"] == N_TRAIN0 and not any(p["without an older counterpart"].values()),
            "radar pixels equal in both versions": p["radar pixels equal"] == N_TRAIN0 and p["pass"], "precheck": rec["precheck"]["pass"],
            "recheck": rec["recheck"]["pass"] and rec["recheck"]["block"] == [0, N_TRAIN0] and rec["recheck"]["complete"],
            "made by this script": all(r["code_sha256"] == me for r in rec.values()),
            "with x12's builder": all(r["builder_sha256"] == builder for r in rec.values()) and json.loads((s.all / "gate_x12.json").read_text())["ZM10"]["builder"] == builder}
    ctl = p["control_fails"] and rec["recheck"]["control_fails"] and all(rec["precheck"][m]["control_fails"] for m in DIR)
    return all(good.values()), bool(ctl), {**good, "script": me, "builder": builder, "gpu": [rec[k]["gpu"] for k in ("precheck", "recheck")], "at": [r["at"] for r in rec.values()]}


ALL = (zm1, zm2, zm3, zm4, zm5, zm11, zm6, zm7, zm9, zm10)
CHECKS = {"x4": ALL, "x12": ALL, "oldval": (zm8, zm9), "old20k": (zm1, zm2, zm3, zm4, zm5, zm11, zm12, zm13, zm9, zm14)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=tuple(CHECKS))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--only", default="", help="comma-separated checks (writes no record)")
    a = ap.parse_args()
    s = Set(a.root, a.set)
    want = {"x4": N4, "x12": N12, "oldval": N0, "old20k": N0}[a.set]
    res, all_ok = {"set": a.set, "root": str(a.root), "rows": s.n, "rows_expected": want}, s.n == want
    for f in CHECKS[a.set]:
        name = f.__name__.upper()
        if a.only and name not in a.only.upper().split(","):
            continue
        t = time.time()
        ok, ctl, info = f(s)
        res[name] = {"pass": bool(ok), "control_fails": bool(ctl), **info}
        all_ok = all_ok and ok and ctl
        print(f"{name:5} {'pass' if ok else 'FAIL'}, control {'fails' if ctl else 'DOES NOT FAIL'}  ({time.time() - t:.0f} s)", flush=True)
    res.update(all_pass=bool(all_ok), gate_sha256=sha(Path(__file__)), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.only:
        print(json.dumps(res, indent=1, default=str))
    else:
        (a.root / f"gate_{a.set}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print("ALL PASS" if all_ok else "FAIL", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
