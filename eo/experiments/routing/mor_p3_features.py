#!/usr/bin/env python
"""Paper C, MoR, image features beyond clouds: water, trees, uniform blocks, shadow, rare codes, homogeneous texture,
built. Design, questions and rules: /data/enric/reports/paper_c/mor_router_inputs/notes/mor-features.md (2026-12-20
13:47 CET), fixed before any number of the stages below. Bars as for clouds: A42 and A43, each against R.

    tmap      (a2seg)  every image block of the four time-series eval sets (temporal, temporal_S2L2A, temporal_S1GRD,
                       temporal_S2L2A_S1GRD) -> its val row, by exact token match; static blocks (DEM, LULC) and
                       repeated ones are resolved among the sequence's own date rows. Gates T0 (the input ids are the
                       same in every capture of a set), T1 (the S2L2A rows equal step 3's tmap.npy).
    labels    (mor)    per row and 16 x 16 cell (224 crop): LULC class counts (10), SEnSeI counts (7), S2L2A
                       heterogeneity (M-A3's definition) and brightness (mean standardised reflectance over the 12
                       bands), for E1's rows and every time-series row. Gate L2 (below).
    codefreq  (a2seg)  each modality's code counts over the train split (train_root, present rows): F5's rarity is
                       measured on data the read never uses.
    gates     (a2seg)  L1 (registration) and L2 (reproduction), each with a control that must fail.
    read      (a2seg)  S1 (depth effects), S2 (what carries them), S3 (confirmation on the time series).
    selftest  (a2seg)  the read on synthetic depths with planted effects and a null.
    tlabels   (a2seg)  S0b (F-A4, §R4): the image blocks of the four task eval sets (BEN v2, KuroSiwo, CloudSen12,
                       PASTIS-7) -> example, frame, codes (gate T1: equal to the stored tokens; control: the next
                       example's differ) and their truth class counts per cell.
    s3b       (a2seg)  S3b (F-A4): the features on the task sets against R42's own capture (T2 registration, T3 the
                       same sequences, the pair rule, Holm on the bootstrap and the transplant p, KuroSiwo's events,
                       C1/C2), KuroSiwo's S1 against TerraMesh's and the code-table transfer (descriptive).
    s7        (a2seg)  S7 (F-A4 §7): one worked example per flagship (water, trees, uniform), picked by rule on E1, the
                       time series and BEN; figures fig_s7_<flag>_<feature>.png and s7_picks.json.
    s5e1      (a2seg)  S4's gates and S5 on E1 (F-A5, §R6): the forced-depth E1 units (eval_checkpoint.py, queue
                       s4/queue/run_e1.sh) checked (G1 sequences, G2 forcing, G3 A42's own pass reproduced exactly,
                       G4 finite and gate seeds, G6 the run's identity), then s5_core per modality with E1's spatial
                       groups and R42's own draw as the comparator; S5G2 first (s5_core's defaults reproduce
                       s5_full.json). --gate-only: S5G2 alone.

Outputs: /data/enric/reports/paper_c/mor_point2/features/.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("/data/enric/reports/paper_c/mor_point2/features")
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1/e1_fp32")
VAL = Path("/data/enric/data/TerraMesh/val")
CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
TRAIN = Path("/data/enric/data/TerraMesh/train_root")
MA3 = Path("/data/enric/reports/paper_c/mor_meeting/ma3/pixels.npz")
CLOUD_LABELS = Path("/data/enric/reports/paper_c/mor_point2/clouds/labels.npz")
STEP3 = Path("/data/enric/reports/paper_c/mor_point2/step3")
NC = 196
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
OFFSET = {1: 0, 2: 15360, 3: 30720, 4: 46080, 5: 61440, 6: 76800}          # eo_vocab codebook_offset
CB_SIZE = {1: 15360, 2: 15360, 3: 15360, 4: 15360, 5: 15360, 6: 4375}
TSETS = ("temporal", "temporal_S2L2A", "temporal_S1GRD", "temporal_S2L2A_S1GRD")
LULC_NAMES = ["nodata", "water", "trees", "flooded", "crops", "built", "bare", "snow", "clouds", "rangeland"]
SENSEI = ["land", "water", "snow", "thin", "thick", "shadow", "c6"]
SAVES = (990, 1980, 3300)
SAVES_ALL = (330, 660, 990, 1320, 1650, 1980, 2310, 2640, 2970, 3300)
N_BOOT, SEED = 10_000, 20261220


def cells(a):
    """(..., 224, 224) -> (..., 196, 256): cell j = row-major 16 x 16 blocks (M-A3's)."""
    s = a.shape[:-2]
    return np.moveaxis(a.reshape(*s, 14, 16, 14, 16), -3, -2).reshape(*s, NC, 256)


def runs_of(mods):
    """(mod, start) for each run of one modality of length 196 in a modality row."""
    out, p = [], 0
    for k, g in groupby(mods.tolist()):
        n = len(list(g))
        if k in MODS and n == NC:
            out.append((int(k), p))
        elif k in MODS and n > 1:
            raise AssertionError(f"run of modality {k} with length {n}")
        p += n
    return out


def task_rows(z):
    """A tasks_<set>.npz capture cut into sequences: list of dicts depth, ids, mods (each (L-1,))."""
    out, off = [], 0
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        d, ids, m = (z[k][off:off + n].reshape(B, L) for k in ("depth", "input_ids", "modality_ids"))
        out += [{"depth": d[r], "ids": ids[r], "mods": m[r]} for r in range(B)]
        off += n
    return out


def tcap(run, save, sset):
    return CAPS / run / f"checkpoint-{save}" / "fp32" / f"tasks_{sset}.npz"


# ============================================================================================ tmap (a2seg)

def cmd_tmap(a):
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    from eo.terramesh_tok import contract as C
    keys = {}

    def key_of(m):
        if m not in keys:
            tok = np.asarray(np.load(CLEAN / C.tok_dir_name(MODS[m]) / "tokens.npy", mmap_mode="r"))
            pres = np.load(CLEAN / C.tok_dir_name(MODS[m]) / "present.npy")
            k = {}
            for i in np.flatnonzero(pres):
                k.setdefault(tok[i].astype(np.uint16).tobytes(), []).append(int(i))
            keys[m] = (k, tok)
        return keys[m]
    doc = {}
    for sset in TSETS:
        ref = task_rows(np.load(tcap("A42", 3300, sset)))
        # T0: the same input ids in every capture of this set
        t0 = True
        for run in ("A42", "A43"):
            for s in SAVES:
                other = task_rows(np.load(tcap(run, s, sset)))
                t0 &= len(other) == len(ref) and all(np.array_equal(x["ids"], y["ids"]) for x, y in zip(other, ref))
        Q = len(ref)
        blocks0 = runs_of(ref[0]["mods"])
        K = len(blocks0)
        arr = {k: np.full((Q, K), -1, np.int64) for k in ("mod", "start", "row", "date", "nmatch")}
        dated_mod = 1 if any(m == 1 for m, _ in blocks0) else 2
        date_rows = np.full((Q, 4), -1, np.int64)
        for q, r in enumerate(ref):
            bl = runs_of(r["mods"])
            assert len(bl) == K, (sset, q, len(bl))
            # the sequence's date rows: its blocks of the dated modality, each matched uniquely, in sequence order
            dr = []
            for m, p in bl:
                if m == dated_mod:
                    hit = key_of(m)[0].get((r["ids"][p:p + NC] - OFFSET[m]).astype(np.uint16).tobytes(), [])
                    assert len(hit) == 1, (sset, q, m, len(hit))
                    dr.append(hit[0])
            assert len(dr) == 4, (sset, q, len(dr))
            date_rows[q] = dr
            for k, (m, p) in enumerate(bl):
                kk, tok = key_of(m)
                local = (r["ids"][p:p + NC] - OFFSET[m]).astype(np.uint16)
                cand = [i for i in dr if np.array_equal(tok[i].astype(np.uint16), local)]
                assert cand, (sset, q, m, "no date row of the sequence holds this block")
                arr["mod"][q, k], arr["start"][q, k], arr["row"][q, k] = m, p, cand[0]
                arr["nmatch"][q, k] = len(cand)
                arr["date"][q, k] = dr.index(cand[0]) if len(cand) == 1 else -1
        rec = {"Q": Q, "K": K, "T0_same_ids_all_captures": bool(t0), "dated_modality": MODS[dated_mod],
               "blocks_seq0": [(MODS[m], p) for m, p in blocks0],
               "ambiguous_blocks": {MODS[m]: int(((arr["mod"] == m) & (arr["nmatch"] > 1)).sum()) for m in MODS},
               "unique_rows": int(len(np.unique(date_rows)))}
        if sset == "temporal_S2L2A":
            st3 = np.load(STEP3 / "tmap.npy")
            rec["T1_equals_step3_tmap"] = bool(np.array_equal(date_rows, st3))
            rec["T1_control_shifted_differs"] = bool(not np.array_equal(np.roll(date_rows, 1, 0), st3))
        np.savez_compressed(OUT / "labels" / f"tmap_{sset}.npz", date_rows=date_rows, **arr)
        doc[sset] = rec
        print(sset, json.dumps(rec), flush=True)
    base = np.load(OUT / "labels" / "tmap_temporal_S2L2A.npz")["date_rows"]
    for sset in TSETS:
        dr = np.load(OUT / "labels" / f"tmap_{sset}.npz")["date_rows"]
        doc[sset]["same_locations_as_temporal_S2L2A"] = bool(np.array_equal(np.sort(dr, 1), np.sort(base, 1)))
        doc[sset]["same_dates_in_order"] = bool(np.array_equal(dr, base))
    doc["pass"] = bool(all(doc[s]["T0_same_ids_all_captures"] for s in TSETS) and doc["temporal_S2L2A"]["T1_equals_step3_tmap"]
                       and doc["temporal_S2L2A"]["T1_control_shifted_differs"])
    (OUT / "labels" / "tmap.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("tmap", "PASS" if doc["pass"] else "FAIL")
    return 0 if doc["pass"] else 1


# ============================================================================================ labels (mor)

def _ljob(args):
    from eo.terramesh_tok import clean as CL, contract as C, io as tio, preprocess as PP
    shard, items = args                                    # [(i, stem, offset)]
    want = {s for _, s, _ in items}
    std = np.array(C.V1_TOK_STD["S2L2A"], np.float64)[:, None, None]

    def read(mod, decode_mask=False):
        got = {}
        with tarfile.open(VAL / mod / shard) as tf:
            for m in tf:
                if m.name.endswith(".zarr.zip") and m.name[:-9] in want:
                    raw = tf.extractfile(m).read()
                    got[m.name[:-9]] = (tio._decode_zarr_zip(raw), tio._decode_zarr_zip(raw, "cloud_mask")
                                        if decode_mask else None)
        assert set(got) == want, (mod, shard, len(want - set(got)))
        return got
    s2, lu = read("S2L2A", True), read("LULC")
    out = []
    for i, s, off in items:
        x = PP.center_crop(CL.correct_s2(s2[s][0], bool(off))[0]).astype(np.float64) / std   # (12, 224, 224)
        cx = cells(x)                                                                          # (12, 196, 256)
        het = (cx.std(-1) * 1.0).mean(0)
        bright = cx.mean(-1).mean(0)
        cm = cells(PP.center_crop(s2[s][1][0]).astype(np.int64))
        lc = cells(PP.center_crop(lu[s][0][0, 0]).astype(np.int64))
        out.append((i, np.stack([(lc == k).sum(-1) for k in range(10)], -1).astype(np.uint16),
                    np.stack([(cm == k).sum(-1) for k in range(7)], -1).astype(np.uint16),
                    het.astype(np.float32), bright.astype(np.float32)))
    return out


def all_rows():
    e1 = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    ts = np.concatenate([np.load(OUT / "labels" / f"tmap_{s}.npz")["row"].ravel() for s in TSETS])
    return e1, np.unique(np.concatenate([e1, ts[ts >= 0]]))


def cmd_labels(a):
    import pandas as pd
    from eo.terramesh_tok import clean as CL
    t0 = time.time()
    e1, rows = all_rows()
    idx = pd.read_parquet(VAL / "tok_index.parquet").set_index("row")
    lab = CL.load_labels(CLEAN).set_index("row")
    sub = pd.DataFrame({"i": np.arange(len(rows)), "stem": idx.loc[rows, "stem"].values,
                        "shard": idx.loc[rows, "source_shard"].values, "off": lab.loc[rows, "offset"].values})
    jobs = [(sh, list(zip(g.i, g.stem, g.off))) for sh, g in sub.groupby("shard")]
    n = len(rows)
    lulc, sen = np.zeros((n, NC, 10), np.uint16), np.zeros((n, NC, 7), np.uint16)
    het, bri, done = np.zeros((n, NC), np.float32), np.zeros((n, NC), np.float32), np.zeros(n, bool)
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_ljob, jobs)):
            for i, l, s, h, b in res:
                lulc[i], sen[i], het[i], bri[i], done[i] = l, s, h, b, True
            print("shard", k + 1, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    assert done.all() and (lulc.sum(-1) == 256).all() and (sen.sum(-1) == 256).all()
    np.savez_compressed(OUT / "labels" / "cells.npz", rows=rows, lulc=lulc, sensei=sen, hetero=het, bright=bri)
    print("labels written", n, "rows", round(time.time() - t0), "s")


# ============================================================================================ codefreq (a2seg)

def cmd_codefreq(a):
    from eo.terramesh_tok import contract as C
    t0 = time.time()
    out, meta = {}, {}
    for m, nm in MODS.items():
        d = TRAIN / C.tok_dir_name(nm)
        tok = np.load(d / "tokens.npy", mmap_mode="r")
        pres = np.load(d / "present.npy")
        cnt = np.zeros(CB_SIZE[m], np.int64)
        step = 200_000
        for s in range(0, len(tok), step):
            blk = np.asarray(tok[s:s + step])[pres[s:s + step]]
            cnt += np.bincount(blk.ravel(), minlength=CB_SIZE[m])[:CB_SIZE[m]]
            assert blk.max(initial=0) < CB_SIZE[m]
        out[nm] = cnt
        meta[nm] = {"rows_present": int(pres.sum()), "tokens": int(cnt.sum()), "codes_seen": int((cnt > 0).sum())}
        print(nm, meta[nm], round(time.time() - t0), "s", flush=True)
    np.savez_compressed(OUT / "labels" / "codefreq.npz", **out)
    (OUT / "labels" / "codefreq.json").write_text(json.dumps(meta, indent=1) + "\n")


# ============================================================================================ gates (a2seg)

def dihedral(g):
    """(..., 14, 14) -> dict name -> transformed grid (the 8 dihedral maps)."""
    t = np.swapaxes(g, -1, -2)
    return {"id": g, "rot90": np.rot90(g, 1, (-2, -1)), "rot180": np.rot90(g, 2, (-2, -1)),
            "rot270": np.rot90(g, 3, (-2, -1)), "transpose": t, "flip_ud": g[..., ::-1, :], "flip_lr": g[..., :, ::-1],
            "anti": np.rot90(t, 2, (-2, -1))}


def shifted(g, dr, dc):
    """(..., 14, 14) float grid shifted by (dr, dc); cells shifted in from off the grid are NaN."""
    o = np.full(g.shape, np.nan)
    r0, r1 = max(dr, 0), 14 + min(dr, 0)
    c0, c1 = max(dc, 0), 14 + min(dc, 0)
    o[..., r0:r1, c0:c1] = g[..., r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return o


def code_r(codes, y):
    """codes (n, 196) int, y (n, 196) float (NaN = drop): per-code mean fit on even rows, Pearson r on odd rows."""
    tr_c, tr_y = codes[0::2].ravel(), y[0::2].ravel()
    ok = np.isfinite(tr_y)
    s = np.bincount(tr_c[ok], weights=tr_y[ok], minlength=codes.max() + 1)
    c = np.bincount(tr_c[ok], minlength=codes.max() + 1)
    te_c, te_y = codes[1::2].ravel(), y[1::2].ravel()
    keep = np.isfinite(te_y) & (c[te_c] > 0)
    pred = s[te_c[keep]] / c[te_c[keep]]
    return float(np.corrcoef(pred, te_y[keep])[0, 1])


def registration(codes, y):
    """Identity against the 8 dihedral maps and 8 one-cell shifts: r of the cell's label against its code's mean."""
    g = y.reshape(-1, 14, 14).astype(np.float64)
    reads = {k: code_r(codes, v.reshape(-1, NC)) for k, v in dihedral(g).items()}
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                reads[f"shift{dr:+d}{dc:+d}"] = code_r(codes, shifted(g, dr, dc).reshape(-1, NC))
    best = max(reads, key=reads.get)
    second = max(v for k, v in reads.items() if k != best)
    return {"reads": reads, "best": best, "margin": reads[best] - second}


def e1_blocks():
    """E1 (Read-1's A42 at 3300): input ids per row and the start of each modality's block in the input frame."""
    z = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "tokens_router.npz")
    lab, imod = z["label"], z["input_mod"]
    ids = np.concatenate([np.full((lab.shape[0], 1), -1), lab[:, :-1]], 1)    # input id at position p = label[p - 1]
    starts = [dict((m, p) for m, p in runs_of(imod[r])) for r in range(len(imod))]
    return ids, imod, starts


def cell_codes(ids, starts, m):
    """(rows with modality m) -> row indices and their (n, 196) local codes."""
    rr = [r for r in range(len(starts)) if m in starts[r]]
    return np.array(rr), np.stack([ids[r, starts[r][m]:starts[r][m] + NC] - OFFSET[m] for r in rr]).astype(np.int64)


def cmd_gates(a):
    L = np.load(OUT / "labels" / "cells.npz")
    rows_all = L["rows"]
    pos = {int(r): i for i, r in enumerate(rows_all)}
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    ie1 = np.array([pos[int(r)] for r in e1rows])
    doc = {"time": time.strftime("%F %T")}
    # ---- L2: reproduction
    px, cl = np.load(MA3), np.load(CLOUD_LABELS)
    assert np.array_equal(px["rows"], e1rows) and np.array_equal(cl["rows"], e1rows)
    lu = L["lulc"][ie1].astype(np.int64)
    maj, share = lu.argmax(-1), lu.max(-1) / 256.0
    l2 = {"lulc_major_equal": bool(np.array_equal(maj, px["lulc_major"])),
          "lulc_share_equal": bool(np.array_equal(share.astype(np.float32), px["lulc_share"])),
          "hetero_max_abs_diff": float(np.abs(L["hetero"][ie1] - px["hetero"]).max()),
          "sensei_equal_step2": bool(np.array_equal(L["sensei"][ie1], cl["counts"]))}
    tp = np.load(STEP3 / "tpix.npz")
    its = np.array([pos[int(r)] for r in tp["tmap"].ravel()])
    l2["sensei_equal_step3_tpix"] = bool(np.array_equal(L["sensei"][its].reshape(tp["counts"].shape), tp["counts"]))
    sh = np.roll(ie1, 1)
    l2["control_shifted_rows_lulc_differs"] = bool(not np.array_equal(L["lulc"][sh].argmax(-1), px["lulc_major"]))
    l2["control_shifted_rows_sensei_differs"] = bool(not np.array_equal(L["sensei"][sh], cl["counts"]))
    l2["pass"] = bool(l2["lulc_major_equal"] and l2["lulc_share_equal"] and l2["hetero_max_abs_diff"] < 1e-5
                      and l2["sensei_equal_step2"] and l2["sensei_equal_step3_tpix"]
                      and l2["control_shifted_rows_lulc_differs"] and l2["control_shifted_rows_sensei_differs"])
    doc["L2"] = l2
    # ---- L1: registration (the cell's label against its code's mean, identity must read highest)
    ids, imod, starts = e1_blocks()
    frac = L["lulc"][ie1].astype(np.float64) / 256.0
    l1 = {}
    tests = [("E1_S2L2A_water", 1, frac[..., 1]), ("E1_S2L2A_trees", 1, frac[..., 2]),
             ("E1_NDVI_trees", 5, frac[..., 2]), ("E1_LULC_water", 6, frac[..., 1]),
             ("E1_S1GRD_water", 2, frac[..., 1]), ("E1_S2L2A_hetero", 1, L["hetero"][ie1].astype(np.float64))]
    for name, m, y in tests:
        rr, codes = cell_codes(ids, starts, m)
        reg = registration(codes, y[rr])
        ctl = registration(codes, np.swapaxes(y[rr].reshape(-1, 14, 14), 1, 2).reshape(-1, NC))
        l1[name] = {"n_rows": int(len(rr)), "best": reg["best"], "margin": reg["margin"], "r_identity": reg["reads"]["id"],
                    "control_best": ctl["best"], "pass": bool(reg["best"] == "id" and ctl["best"] == "transpose")}
        print("L1", name, l1[name], flush=True)
    # time series, full set: S2L2A, S1GRD and NDVI blocks against their own row's labels
    tm = np.load(OUT / "labels" / "tmap_temporal.npz")
    caps = task_rows(np.load(tcap("A42", 3300, "temporal")))
    for name, m, k in (("TS_S2L2A_water", 1, 1), ("TS_S1GRD_water", 2, 1), ("TS_NDVI_trees", 5, 2)):
        codes, ys = [], []
        for q, r in enumerate(caps):
            for kk in np.flatnonzero(tm["mod"][q] == m):
                p = tm["start"][q, kk]
                codes.append(r["ids"][p:p + NC] - OFFSET[m])
                ys.append(L["lulc"][pos[int(tm["row"][q, kk])], :, k] / 256.0)
        codes, ys = np.stack(codes).astype(np.int64), np.stack(ys)
        reg = registration(codes, ys)
        ctl = registration(codes, np.swapaxes(ys.reshape(-1, 14, 14), 1, 2).reshape(-1, NC))
        l1[name] = {"n_blocks": int(len(codes)), "best": reg["best"], "margin": reg["margin"],
                    "r_identity": reg["reads"]["id"], "control_best": ctl["best"],
                    "pass": bool(reg["best"] == "id" and ctl["best"] == "transpose")}
        print("L1", name, l1[name], flush=True)
    doc["L1"] = l1
    doc["pass"] = bool(l2["pass"] and all(v["pass"] for v in l1.values()))
    (OUT / "labels" / "gates.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(l2, indent=1))
    print("gates", "PASS" if doc["pass"] else "FAIL")
    return 0 if doc["pass"] else 1


# ============================================================================================ read (a2seg)

RUNS = ("A42", "A43", "R42")
A_ = ("A42", "A43")
WINDOWS = {"early": (330, 660, 990), "plateau": (990, 1320, 1650, 1980, 2310, 2640, 2970),
           "late": (1980, 2310, 2640, 2970, 3300), "anneal": (2970, 3300)}
CELL_FEATS = ("water", "trees", "veg", "built", "shadow", "rare", "homog", "cloud")
BLOCK_FEATS = ("uniform",)
PRIMARY = [("water", 1), ("water", 2), ("water", 5), ("trees", 2), ("trees", 1), ("uniform", 1), ("uniform", 6),
           ("shadow", 1), ("rare", 2), ("rare", 1), ("homog", 1), ("built", 1)]          # F-A1: 12 cells
PRED_SIGN = {"water": -1, "trees": 1, "veg": 1, "uniform": 1, "shadow": -1, "rare": -1, "homog": -1, "built": 1}
BINS = [(0.0, 0.0), (1e-9, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.0 + 1e-9)]


def P2mod():
    import mor_p2_clouds as P2
    return P2


def pv(stats, Rk="R42"):
    """Pair rule: A_k - R excludes 0 on both seeds with the same sign. stats[run] = (point, draws)."""
    P2 = P2mod()
    out = {}
    for m in A_:
        d = stats[m][1] - stats[Rk][1]
        out[f"{m}-R"] = {"point": float(stats[m][0] - stats[Rk][0]), "ci": P2.ci(d), "p": pboot(d)}
    sg = [np.sign(out[f"{m}-R"]["point"]) for m in A_]
    out["pass"] = bool(all(P2.excl0(out[f"{m}-R"]["ci"]) for m in A_) and sg[0] == sg[1] != 0)
    out["sign"] = int(sg[0]) if out["pass"] else 0
    out["p_pair"] = max(out[f"{m}-R"]["p"] for m in A_)
    out["each"] = {k: {"point": float(v[0]), "ci": P2.ci(v[1])} for k, v in stats.items()}
    return out


def pboot(d):
    d = d[np.isfinite(d)]
    if not d.size:
        return 1.0
    lo, hi = (d <= 0).sum(), (d >= 0).sum()
    return float(min(1.0, 2 * (min(lo, hi) + 1) / (d.size + 1)))


class Blocks:
    """One dataset's blocks of one modality: per-save depths (nb, 196) for A42, A43, R42; codes (nb, 196) local;
    label rows into cells.npz; group, date, location."""

    def __init__(self, m, dep, codes, lrow, group, date, loc):
        self.m, self.dep, self.codes, self.lrow = m, dep, codes, lrow
        self.group, self.date, self.loc = group, date, loc
        self.nb = len(lrow)

    def subset(self, keep):
        return Blocks(self.m, {k: v[keep] for k, v in self.dep.items()}, self.codes[keep], self.lrow[keep],
                      self.group[keep], self.date[keep], self.loc[keep])


def load_e1(saves=SAVES, source="read1"):
    """E1's blocks per modality. source read1: P2.load_depths (Read-1 at 3300, full_fp32 at 990 and 1980, as step 3);
    source ma1: M-A1's router.npz at any of the 10 saves."""
    P2 = P2mod()
    from eo.routing import stats as RS
    rows, z = P2.load_depths("R42", 3300)
    mods, lab = z["input_mod"], z["label"].astype(np.int64)
    n = len(rows)
    dep = {}
    for run in RUNS:
        for s in saves:
            if source == "read1":
                rr, zz = P2.load_depths(run, s)
                assert np.array_equal(rr, rows) and np.array_equal(zz["input_mod"], mods)
                dep[(run, s)] = zz["depth"]
            elif run == "R42":                    # M-A1's gate: R42's E1 depths are the same draw at every save
                dep[(run, s)] = z["depth"]
            else:
                zz = np.load(CAPS / run / f"checkpoint-{s}" / "fp32" / "router.npz")
                assert np.array_equal(zz["input_mod"], mods), (run, s)
                dep[(run, s)] = zz["depth"]
    g = RS.eval_groups(rows)
    starts = [P2.block_starts(mods[r]) for r in range(n)]
    out = {}
    for m in MODS:
        rr = np.array([r for r in range(n) if m in starts[r]])
        if not rr.size:
            continue
        st = np.array([starts[r][m] for r in rr])
        pos = st[:, None] + np.arange(NC)[None]
        d = {k: np.take_along_axis(v[rr], pos, 1) for k, v in dep.items()}
        codes = np.take_along_axis(lab[rr], pos - 1, 1) - OFFSET[m]       # input id at p = label[p - 1]
        assert codes.min() >= 0 and codes.max() < CB_SIZE[m], (m, codes.min(), codes.max())
        out[m] = Blocks(m, d, codes, rows[rr], g[rr], np.zeros(len(rr), int), rr)
    return out, int(g.max()) + 1


def load_ts(sset="temporal", saves=SAVES, r_shares=None, exclude_rows=None):
    """A time-series set's blocks per modality; R simulated i.i.d. at R42's E1 image shares (amendment A1's way),
    one draw per modality (seed 4 + m) used at every save. exclude_rows: locations holding any of these rows go."""
    tm = np.load(OUT / "labels" / f"tmap_{sset}.npz")
    seqs = {(run, s): task_rows(np.load(tcap(run, s, sset))) for run in A_ for s in saves}
    ref = seqs[("A42", saves[-1])]
    Q = len(ref)
    keep_loc = np.ones(Q, bool)
    if exclude_rows is not None:
        keep_loc = ~np.isin(tm["date_rows"], exclude_rows).any(1)
    out = {}
    for m in MODS:
        qs, ks = np.nonzero(tm["mod"] == m)
        if not qs.size:
            continue
        sel = keep_loc[qs]
        qs, ks = qs[sel], ks[sel]
        st = tm["start"][qs, ks]
        pos = st[:, None] + np.arange(NC)[None]
        d = {}
        for (run, s), sq in seqs.items():
            d[(run, s)] = np.stack([sq[q]["depth"][p] for q, p in zip(qs, pos)])
        codes = np.stack([ref[q]["ids"][p] for q, p in zip(qs, pos)]).astype(np.int64) - OFFSET[m]
        assert codes.min() >= 0 and codes.max() < CB_SIZE[m]
        sim = np.random.default_rng(4 + m).choice([1, 2, 3], size=d[(A_[0], saves[0])].shape,
                                                  p=np.asarray(r_shares) / np.sum(r_shares)).astype(np.int8)
        for s in saves:
            d[("R42", s)] = sim
        date = tm["date"][qs, ks].copy()
        date[date < 0] = 0
        if m in (4, 6):                                   # static blocks (DEM, LULC): one per location, no date
            date[:] = 0
        gid = np.cumsum(keep_loc) - 1                     # groups renumbered over the kept locations only
        out[m] = Blocks(m, d, codes, tm["row"][qs, ks], gid[qs], date, qs.copy())
    return out, Q, int(keep_loc.sum())


class Labels:
    def __init__(self):
        L = np.load(OUT / "labels" / "cells.npz")
        self.pos = {int(r): i for i, r in enumerate(L["rows"])}
        self.lulc, self.sensei = L["lulc"], L["sensei"]
        self.hetero, self.bright = L["hetero"], L["bright"]
        cf = np.load(OUT / "labels" / "codefreq.npz")
        self.freq = {m: cf[MODS[m]] for m in MODS}

    def of(self, B):
        ix = np.array([self.pos[int(r)] for r in B.lrow])
        return (self.lulc[ix].astype(np.float64) / 256.0, self.sensei[ix].astype(np.float64) / 256.0,
                self.hetero[ix].astype(np.float64), self.bright[ix].astype(np.float64))


def thresholds(e1, LB):
    """Fixed on E1 for every dataset: F6's q10 of S2L2A heterogeneity over all E1 S2L2A cells, and F5's bottom decile
    of train frequency over E1's cells of each modality."""
    _, _, het, _ = LB.of(e1[1])
    th = {"homog_q10": float(np.quantile(het, 0.1)), "rare_q10": {}}
    for m, B in e1.items():
        th["rare_q10"][m] = float(np.quantile(LB.freq[m][B.codes], 0.1))
    return th


def features(B, LB, th):
    """Cell labels (nb, 196) in {1, 0, -1} and continuous cell fractions, per feature (mor-features §R0)."""
    f, s, het, bri = LB.of(B)

    def lab(x):
        o = np.full(x.shape, -1, np.int8)
        o[x >= 0.5] = 1
        o[x == 0] = 0
        return o
    cont = {"water": f[..., 1], "trees": f[..., 2], "veg": f[..., 2] + f[..., 4] + f[..., 9], "built": f[..., 5],
            "shadow": s[..., 5], "cloud": s[..., 3] + s[..., 4], "snow": f[..., 7]}
    labs = {k: lab(cont[k]) for k in ("water", "trees", "veg", "built", "shadow")}
    cl = np.full(f.shape[:2], -1, np.int8)
    cl[cont["cloud"] >= 0.5] = 1
    cl[(s[..., 0] + s[..., 1]) >= 1.0 - 1e-12] = 0
    labs["cloud"] = cl
    fr = LB.freq[B.m][B.codes].astype(np.float64)
    labs["rare"] = (fr <= th["rare_q10"][B.m]).astype(np.int8)
    labs["homog"] = (het <= th["homog_q10"]).astype(np.int8)
    top = np.array([np.bincount(c).max() for c in B.codes]) / NC
    labs["uniform"] = np.repeat((top >= 0.5)[:, None], NC, 1).astype(np.int8)
    cont["rare"] = labs["rare"].astype(np.float64)
    cont["homog"] = labs["homog"].astype(np.float64)
    extra = {"hetero": het, "bright": bri, "logfreq": np.log10(fr + 1.0), "top_share": top}
    return labs, cont, extra


def stat_pw(B, pl, G, W, runs=RUNS, saves=SAVES, J=NC - 1):
    """Delta_pool and Delta_within (mixed blocks >= 5 of each) over input cells 0..J-1, time mean over saves."""
    P2 = P2mod()
    o = {"pool": {}, "within": {}}
    for run in runs:
        xs = [P2.stats_depth(B.dep[(run, s)][:, :J], pl[:, :J], B.group, G, W) for s in saves]
        o["pool"][run] = (float(np.mean([x["pool"] for x in xs])), np.mean([x["pool_b"] for x in xs], 0))
        o["within"][run] = (float(np.mean([x["within"] for x in xs])), np.mean([x["within_b"] for x in xs], 0))
        o["mixed"], o["n1"], o["n0"] = xs[-1]["mixed_rows"], xs[-1]["n_cloudy"], xs[-1]["n_clear"]
    return o


def between(B, pl, xb, G, W, runs=RUNS, saves=SAVES, J=NC - 1, min_n0=20):
    """Image-level effect: slope of the mean depth of a block's NON-feature cells (label 0) on the block's feature
    fraction xb, across blocks with >= min_n0 such cells; date fixed effects by demeaning within date."""
    P2 = P2mod()
    zero = pl[:, :J] == 0
    n0 = zero.sum(1)
    ok = n0 >= min_n0
    o = {"n_blocks": int(ok.sum()), "x_sd": float(xb[ok].std())}
    x = xb[ok].astype(np.float64)
    for dte in np.unique(B.date[ok]):
        mk = B.date[ok] == dte
        x[mk] -= x[mk].mean()
    for run in runs:
        pts, bs = [], []
        for s in saves:
            y = (np.where(zero, B.dep[(run, s)][:, :J], 0).sum(1) / np.maximum(n0, 1))[ok].astype(np.float64)
            for dte in np.unique(B.date[ok]):
                mk = B.date[ok] == dte
                y[mk] -= y[mk].mean()
            S = P2.gsum(np.stack([np.ones_like(x), x, y, x * x, x * y], 1), B.group[ok], G)
            Bw = W @ S

            def slope(T):
                n, sx, sy, sxx, sxy = (T[..., i] for i in range(5))
                with np.errstate(invalid="ignore", divide="ignore"):
                    return (sxy - sx * sy / n) / (sxx - sx * sx / n)
            pts.append(float(slope(S.sum(0))))
            bs.append(slope(Bw))
        o[run] = (float(np.mean(pts)), np.mean(bs, 0))
    return o


def within_code(B, pl, G, W, runs=RUNS, saves=SAVES, J=NC - 1, min_nf=5):
    """Feature cells against non-feature cells of the SAME code anywhere: mean of d_i - mean_nf(code_i) over feature
    cells whose code has >= min_nf non-feature cells; time mean."""
    P2 = P2mod()
    c = B.codes[:, :J]
    one, zero = pl[:, :J] == 1, pl[:, :J] == 0
    V = int(B.codes.max()) + 1
    nn = np.bincount(c[zero], minlength=V)
    cov = one & (nn[c] >= min_nf)
    o = {"coverage": float(cov.sum() / max(one.sum(), 1)), "n": int(cov.sum())}
    for run in runs:
        pts, bs = [], []
        for s in saves:
            d = B.dep[(run, s)][:, :J].astype(np.float64)
            mnf = np.bincount(c[zero], weights=d[zero], minlength=V) / np.maximum(nn, 1)
            r = np.where(cov, d - mnf[c], 0.0)
            S = P2.gsum(np.stack([r.sum(1), cov.sum(1)], 1), B.group, G)
            Bw = W @ S
            pts.append(float(S[:, 0].sum() / max(S[:, 1].sum(), 1)))
            with np.errstate(invalid="ignore", divide="ignore"):
                bs.append(Bw[:, 0] / Bw[:, 1])
        o[run] = (float(np.mean(pts)), np.mean(bs, 0))
    return o


def dose(B, x, pl, xb, runs=RUNS, saves=SAVES, J=NC - 1, bins=BINS):
    """Descriptive. Cell bins: time-mean depth of cells by their fraction x. Image bins: the time-mean depth of the
    block's non-feature cells by the block fraction xb."""
    out = {"cell": [], "image": []}
    tm = {run: np.mean([B.dep[(run, s)][:, :J].astype(np.float64) for s in saves], 0) for run in runs}
    xx = x[:, :J]
    for lo, hi in bins:
        mk = (xx == 0) if hi == 0 else ((xx >= lo) & (xx < hi))
        out["cell"].append({"bin": [lo, hi], "n": int(mk.sum()),
                            **{run: (float(tm[run][mk].mean()) if mk.any() else None) for run in runs}})
    zero = pl[:, :J] == 0
    for lo, hi in bins:
        mb = (xb == 0) if hi == 0 else ((xb >= lo) & (xb < hi))
        mk = zero & mb[:, None]
        out["image"].append({"bin": [lo, hi], "n_blocks": int(mb.sum()), "n_cells": int(mk.sum()),
                             **{run: (float(tm[run][mk].mean()) if mk.any() else None) for run in runs}})
    return out


def regress(B, X, names, G, W, runs=RUNS, saves=SAVES, J=NC - 1, fe="block"):
    """OLS of the time-mean depth on X (nb, J, p): fe='block' demeans X and y within block (cell-level partial
    effects); fe='none' uses block means with date dummies demeaned (image-level partial effects). Group bootstrap."""
    y = {run: np.mean([B.dep[(run, s)][:, :J].astype(np.float64) for s in saves], 0) for run in runs}
    if fe == "block":
        Xc = X - X.mean(1, keepdims=True)
        Yc = {k: v - v.mean(1, keepdims=True) for k, v in y.items()}
        Xr, Yr, gr = Xc.reshape(-1, X.shape[-1]), {k: v.ravel() for k, v in Yc.items()}, np.repeat(B.group, J)
    else:
        Xr = X.mean(1)
        Yr = {k: v.mean(1) for k, v in y.items()}
        for dte in np.unique(B.date):
            mk = B.date == dte
            Xr[mk] -= Xr[mk].mean(0)
            for k in Yr:
                Yr[k][mk] -= Yr[k][mk].mean()
        gr = B.group
    sd = Xr.std(0)
    sd[sd == 0] = 1
    Xr = Xr / sd                                       # per SD of the regressor; reported scaled back per unit below
    p = Xr.shape[1]
    XtX = np.zeros((G, p, p))
    Xty = {k: np.zeros((G, p)) for k in Yr}
    order = np.argsort(gr, kind="stable")
    bounds = np.searchsorted(gr[order], np.arange(G + 1))
    for gi in range(G):
        ix = order[bounds[gi]:bounds[gi + 1]]
        if ix.size:
            Xg = Xr[ix]
            XtX[gi] = Xg.T @ Xg
            for k in Yr:
                Xty[k][gi] = Xg.T @ Yr[k][ix]
    Wd = W
    A = np.einsum("bg,gij->bij", Wd, XtX)
    ridge = 1e-9 * np.eye(p)
    out = {"names": list(names), "sd": sd.tolist(), "n": int(len(Xr))}
    for k in Yr:
        pt = np.linalg.solve(XtX.sum(0) + ridge, Xty[k].sum(0))
        dr = np.linalg.solve(A + ridge, (Wd @ Xty[k])[..., None])[..., 0]
        out[k] = (pt, dr)
    return out


def coef_pairs(reg):
    """Per regressor: the pair rule on A_k - R, per SD of the regressor."""
    res = {}
    for i, nm in enumerate(reg["names"]):
        st = {k: (float(reg[k][0][i]), reg[k][1][:, i]) for k in RUNS}
        res[nm] = pv(st)
        res[nm]["sd_of_regressor"] = reg["sd"][i]
    return res


def var_decomp(B, runs=RUNS, saves=SAVES, J=NC - 1, folds=8):
    """Descriptive: shares of the time-mean depth's variance between blocks, explained by the code table
    (cross-fitted over folds of groups), and by both."""
    out = {}
    c = B.codes[:, :J].ravel()
    fold = np.repeat(B.group % folds, J)
    V = int(c.max()) + 1
    for run in runs:
        y = np.mean([B.dep[(run, s)][:, :J].astype(np.float64) for s in saves], 0)
        yr = y.ravel()
        sst = ((yr - yr.mean()) ** 2).sum()
        bm = y.mean(1, keepdims=True)
        ssb = (((bm - yr.mean()) ** 2) * J).sum()
        yhat = np.empty_like(yr)
        for f in range(folds):
            tr, te = fold != f, fold == f
            sm = np.bincount(c[tr], weights=yr[tr], minlength=V)
            nn = np.bincount(c[tr], minlength=V)
            mu = yr[tr].mean()
            yhat[te] = np.where(nn[c[te]] > 0, sm[c[te]] / np.maximum(nn[c[te]], 1), mu)
        r2c = 1 - ((yr - yhat) ** 2).sum() / sst
        e = (y - bm).ravel()
        xh = (yhat.reshape(y.shape) - yhat.reshape(y.shape).mean(1, keepdims=True)).ravel()
        beta = (e * xh).sum() / max((xh * xh).sum(), 1e-12)
        r2b = 1 - ((e - beta * xh) ** 2).sum() / sst
        out[run] = {"between_block_share": float(ssb / sst), "code_table_r2_crossfit": float(r2c),
                    "block_plus_code_r2": float(r2b)}
    return out


def primary_stat(feat):
    return "pool" if feat in BLOCK_FEATS else "within"


def read_dataset(D, G, LB, th, W, tag, controls=True):
    """S1 and S2 on one dataset (dict m -> Blocks)."""
    P2 = P2mod()
    res = {}
    for m, B in D.items():
        labs, cont, extra = features(B, LB, th)
        e = {}
        for feat in CELL_FEATS + BLOCK_FEATS:
            pl = labs[feat]
            if (pl[:, :NC - 1] == 1).sum() < 200:
                continue
            st = stat_pw(B, pl, G, W)
            r = {"n_feature": int(st["n1"]), "n_other": int(st["n0"]), "mixed_blocks": int(st["mixed"]),
                 "pool": pv(st["pool"]), "within": pv(st["within"]), "primary_stat": primary_stat(feat)}
            if feat in BLOCK_FEATS:
                xb = extra["top_share"]
                # within uniform blocks: cells holding the top code against the others
                topc = np.array([np.bincount(c).argmax() for c in B.codes])
                plu = np.where(labs["uniform"] == 1, (B.codes == topc[:, None]).astype(np.int8), -1).astype(np.int8)
                stu = stat_pw(B, plu, G, W)
                r["top_code_cells_within_uniform_blocks"] = pv(stu["within"])
                r["top_code_mixed_blocks"] = int(stu["mixed"])
                r["dose_top_share"] = dose(B, np.repeat(xb[:, None], NC, 1), np.zeros_like(pl), xb,
                                           bins=[(0.0, 0.0), (1e-9, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0 + 1e-9)])
            else:
                xb = cont[feat][:, :NC - 1].mean(1)
                bt = between(B, pl, xb, G, W)
                r["between"] = pv({k: bt[k] for k in RUNS})
                r["between_n_blocks"], r["between_x_sd"] = bt["n_blocks"], bt["x_sd"]
                r["dose"] = dose(B, cont[feat], pl, xb)
                ws = r["within"]["pass"]
                bs = r["between"]["pass"]
                r["Q2"] = "both" if ws and bs else "cell-level" if ws else "image-level" if bs else "neither"
            wc = within_code(B, pl, G, W)
            r["within_code"] = pv({k: wc[k] for k in RUNS})
            r["within_code_coverage"] = wc["coverage"]
            mp, cp = r["pool"]["pass"], r["within_code"]["pass"]
            r["Q3"] = "context" if cp else ("code" if mp else "no marginal effect")
            e[feat] = r
        # S2: partial effects (cell level within block; image level between blocks)
        names = ["water", "trees", "veg_other", "built", "snow", "cloud", "shadow", "hetero", "bright", "logfreq",
                 "row", "col"]
        J = NC - 1
        rowc = np.repeat((np.arange(NC) // 14)[None, :], B.nb, 0).astype(np.float64)
        colc = np.repeat((np.arange(NC) % 14)[None, :], B.nb, 0).astype(np.float64)
        X = np.stack([cont["water"], cont["trees"], cont["veg"] - cont["trees"], cont["built"], cont["snow"],
                      cont["cloud"], cont["shadow"], extra["hetero"], extra["bright"], extra["logfreq"], rowc, colc],
                     -1)[:, :J]
        e["S2_partial_cell"] = coef_pairs(regress(B, X, names, G, W, fe="block"))
        Xb = np.concatenate([X[..., :10], np.repeat(extra["top_share"][:, None, None], J, 1)], -1)
        e["S2_partial_image"] = coef_pairs(regress(B, Xb, names[:10] + ["top_share"], G, W, fe="none"))
        e["S2_variance"] = var_decomp(B)
        if controls:
            e["controls"] = control_block(B, labs, cont, extra, G, W)
        res[MODS[m]] = e
        print(tag, MODS[m], "done", flush=True)
    return res


def control_block(B, labs, cont, extra, G, W):
    """C1 mask transplant (a fixed derangement of blocks, seed 2): no pair rule may pass. C2 planted (+0.3 on a
    random half of R's feature cells, seed 3): the within (pool for uniform) contrast and the cell-level partial
    coefficient must fire."""
    rng = np.random.default_rng(2)
    der = rng.permutation(B.nb)
    while (der == np.arange(B.nb)).any():
        der = rng.permutation(B.nb)
    out = {"C1": {}, "C2": {}}
    for feat in CELL_FEATS + BLOCK_FEATS:
        pl = labs[feat]
        if (pl[:, :NC - 1] == 1).sum() < 200:
            continue
        plt = pl[der]
        st = stat_pw(B, plt, G, W)
        c1 = {"within": pv(st["within"])["pass"], "pool": pv(st["pool"])["pass"]}
        if feat not in BLOCK_FEATS:
            xb = cont[feat][der][:, :NC - 1].mean(1)
            c1["between"] = pv({k: v for k, v in between(B, plt, xb, G, W).items() if k in RUNS})["pass"]
        out["C1"][feat] = c1
        rs = np.random.default_rng(3)
        plant = (pl == 1) & (rs.random(pl.shape) < 0.5)
        Bp = Blocks(B.m, dict(B.dep), B.codes, B.lrow, B.group, B.date, B.loc)
        for s in SAVES:
            Bp.dep[("A42", s)] = (B.dep[("R42", s)] + 0.3 * plant).astype(np.float64)
            Bp.dep[("A43", s)] = Bp.dep[("A42", s)]
        st2 = stat_pw(Bp, pl, G, W)
        k = primary_stat(feat)
        c2 = {"fires": bool(pv(st2[k])["pass"] and pv(st2[k])["sign"] > 0)}
        if feat in ("water", "trees", "built", "shadow", "cloud"):
            nm = {"water": 0, "trees": 1, "built": 3, "shadow": 6, "cloud": 5}[feat]
            J = NC - 1
            X = np.stack([cont["water"], cont["trees"], cont["veg"] - cont["trees"], cont["built"], cont["snow"],
                          cont["cloud"], cont["shadow"]], -1)[:, :J]
            rg = coef_pairs(regress(Bp, X, ["water", "trees", "veg_other", "built", "snow", "cloud", "shadow"], G, W,
                                    fe="block"))
            c2["regression_recovers"] = bool(rg[["water", "trees", "veg_other", "built", "snow", "cloud", "shadow"][nm]]
                                             ["pass"])
        out["C2"][feat] = c2
    out["C1_pass"] = bool(not any(any(v.values()) for v in out["C1"].values()))
    out["C2_pass"] = bool(all(v["fires"] and v.get("regression_recovers", True) for v in out["C2"].values()))
    return out


def reproduce_step3(e1, G):
    """R1: step 3's T2 points with step 3's definitions (SEnSeI and M-A3 pixel keys, E1 code frequency, W of
    step 3), from this file's block extraction. Must equal step3.json to 1e-9."""
    P2 = P2mod()
    W3 = P2.boot_w(G)
    t2 = json.loads((STEP3 / "step3.json").read_text())["T2"]["cells"]
    px, cl = np.load(MA3), np.load(CLOUD_LABELS)
    pos = {int(r): i for i, r in enumerate(px["rows"])}
    res = {}
    for key, m in (("lulc_water|S2L2A", 1), ("shadow|S2L2A", 1), ("lulc_trees|S1GRD", 2), ("code_rare|S1GRD", 2),
                   ("hetero_bottom|S2L2A", 1), ("block_uniform|LULC", 6)):
        B = e1[m]
        ix = np.array([pos[int(r)] for r in B.lrow])
        fn = key.split("|")[0]
        if fn == "lulc_water":
            F = px["lulc_major"][ix] == 1
        elif fn == "lulc_trees":
            F = px["lulc_major"][ix] == 2
        elif fn == "shadow":
            F = cl["counts"][ix][..., 5] >= 128
        elif fn == "hetero_bottom":
            F = px["hetero"][ix] <= np.quantile(px["hetero"].astype(np.float64), 0.1)
        elif fn == "code_rare":
            vals, cnt = np.unique(B.codes, return_counts=True)
            fr = dict(zip(vals.tolist(), cnt.tolist()))
            f = np.vectorize(fr.get)(B.codes)
            F = f <= np.quantile(f, 0.1)
        else:
            F = np.repeat((np.array([np.bincount(c).max() for c in B.codes]) >= NC // 2)[:, None], NC, 1)
        pl = F.astype(np.int8)
        st = stat_pw(B, pl, G, W3)
        k = t2[key]["stat"]
        got = pv(st[k])
        want = t2[key][k]
        res[key] = {"stat": k, "got": [got["A42-R"]["point"], got["A43-R"]["point"]],
                    "want": [want["A42-R"]["point"], want["A43-R"]["point"]],
                    "ci_got": got["A42-R"]["ci"], "ci_want": want["A42-R"]["ci"]}
        res[key]["equal"] = bool(np.allclose(res[key]["got"], res[key]["want"], atol=1e-9, rtol=0)
                                 and np.allclose(got["A42-R"]["ci"], want["A42-R"]["ci"], atol=1e-9, rtol=0))
    res["pass"] = bool(all(v["equal"] for v in res.values() if isinstance(v, dict)))
    return res


def confirm(e1res, tsres, W_note=""):
    """S3: a primary cell is confirmed iff the pair rule passes on the time series with E1's sign, and Holm over the
    primary cells (p of a cell = the larger of its two seeds' bootstrap p) rejects at 0.05."""
    rows = []
    for feat, m in PRIMARY:
        k = primary_stat(feat)
        e = e1res.get(MODS[m], {}).get(feat)
        t = tsres.get(MODS[m], {}).get(feat)
        if e is None or t is None:
            rows.append({"cell": f"{feat}|{MODS[m]}", "readable": False})
            continue
        esign = PRED_SIGN[feat]                          # F-A1 §2: the selection's sign, fixed before the read
        tt = t[k]
        same = all(np.sign(tt[f"{a}-R"]["point"]) == esign for a in A_)
        rows.append({"cell": f"{feat}|{MODS[m]}", "readable": True, "stat": k, "predicted_sign": esign,
                     "e1_points": [e[k][f"{a}-R"]["point"] for a in A_],
                     "ts_points": [tt[f"{a}-R"]["point"] for a in A_], "ts_ci": [tt[f"{a}-R"]["ci"] for a in A_],
                     "ts_pair_pass": tt["pass"], "same_sign_as_e1": bool(same), "p": tt["p_pair"],
                     "ts_n_feature": t["n_feature"], "ts_mixed_blocks": t["mixed_blocks"]})
    rd = [r for r in rows if r["readable"]]
    order = sorted(range(len(rd)), key=lambda i: rd[i]["p"])
    mtot, stop = len(rd), False
    for rank, i in enumerate(order):
        thr = 0.05 / (mtot - rank)
        rej = (not stop) and rd[i]["p"] <= thr
        stop = stop or not rej
        rd[i]["holm_threshold"], rd[i]["holm_reject"] = thr, bool(rej)
    for r in rd:
        r["confirmed"] = bool(r["holm_reject"] and r["ts_pair_pass"] and r["same_sign_as_e1"])
    return {"cells": rows, "n_primary_readable": mtot, "n_confirmed": int(sum(r["confirmed"] for r in rd))}


def time_course(G, LB, th, W):
    """S6: the primary statistic of each primary cell at each of the 10 saves (M-A1's router captures, E1), and
    the windows of B0."""
    e1, _ = load_e1(SAVES_ALL, source="ma1")
    out = {}
    for feat, m in PRIMARY:
        if m not in e1:
            continue
        B = e1[m]
        labs, cont, extra = features(B, LB, th)
        pl = labs[feat]
        if (pl[:, :NC - 1] == 1).sum() < 200:
            continue
        k = primary_stat(feat)
        per = {}
        for s in SAVES_ALL:
            st = stat_pw(B, pl, G, W, saves=(s,))
            per[s] = st[k]
        cell = {"per_save": {s: pv(per[s]) for s in SAVES_ALL}}
        for wn, ws in WINDOWS.items():
            stw = {run: (float(np.mean([per[s][run][0] for s in ws])), np.mean([per[s][run][1] for s in ws], 0))
                   for run in RUNS}
            cell[wn] = pv(stw)
        cell["settled"] = bool(all(np.sign(cell["plateau"][f"{a}-R"]["point"]) == np.sign(cell["late"][f"{a}-R"]["point"])
                                   and P2mod().excl0(cell["late"][f"{a}-R"]["ci"]) for a in A_))
        out[f"{feat}|{MODS[m]}"] = cell
    return out


def cmd_read(a):
    P2 = P2mod()
    t0 = time.time()
    LB = Labels()
    e1, G = load_e1()
    th = thresholds(e1, LB)
    W = P2.boot_w(G, seed=SEED)
    doc = {"rule": "mor-features.md §4 and §R0 (2026-12-20)", "ran": time.strftime("%F %T"), "thresholds": {
        "homog_q10": th["homog_q10"], "rare_q10": {MODS[m]: v for m, v in th["rare_q10"].items()}}}
    doc["R1_reproduce_step3"] = reproduce_step3(e1, G)
    print("R1", "PASS" if doc["R1_reproduce_step3"]["pass"] else "FAIL", round(time.time() - t0), "s", flush=True)
    if not doc["R1_reproduce_step3"]["pass"]:
        (OUT / "read_R1_fail.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
        return 1
    doc["E1"] = read_dataset(e1, G, LB, th, W, "E1")
    (OUT / "s1_s2_e1.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    ts, Q, Qk = load_ts("temporal", r_shares=shares, exclude_rows=e1rows)
    Wt = P2.boot_w(Qk, seed=SEED)
    doc["TS"] = {"set": "temporal", "locations": Q, "locations_kept_not_in_E1": Qk}
    doc["TS"]["read"] = read_dataset(ts, Qk, LB, th, Wt, "TS")
    doc["S3_confirmation"] = confirm(doc["E1"], doc["TS"]["read"])
    (OUT / "s1_s3.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    doc["S6_time_course"] = time_course(G, LB, th, W)
    doc["seconds"] = round(time.time() - t0)
    (OUT / "s1_s3_s6.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("read done", doc["seconds"], "s; confirmed", doc["S3_confirmation"]["n_confirmed"], "of",
          doc["S3_confirmation"]["n_primary_readable"])
    return 0


def perm_null(B, pl, feat, sign, K=2000, seed=11, J=NC - 1):
    """F-A2 (post hoc, can only withdraw): the primary statistic under K transplants of the feature masks between
    locations, date-aligned (block (q, t) takes the mask of block (pi(q), t)); for the block-level uniform label the
    labels are permuted across locations. Statistic per seed: A_k - R on time-mean depths (linear, so equal to the
    time mean of the statistic). p = (1 + #{min_k s*(A_k - R)_perm >= min_k s*(A_k - R)_obs}) / (K + 1)."""
    y = {run: np.mean([B.dep[(run, s)][:, :J].astype(np.float64) for s in SAVES], 0) for run in RUNS}
    locs = np.unique(B.loc)
    key = {(int(q), int(t)): i for i, (q, t) in enumerate(zip(B.loc, B.date))}
    k_stat = primary_stat(feat)

    def stat(P):
        c, l = P[:, :J] == 1, P[:, :J] == 0
        nc, nl = c.sum(1), l.sum(1)
        out = {}
        for run in RUNS:
            dc, dl = (y[run] * c).sum(1), (y[run] * l).sum(1)
            if k_stat == "pool":
                out[run] = dc.sum() / max(nc.sum(), 1) - dl.sum() / max(nl.sum(), 1)
            else:
                mix = (nc >= 5) & (nl >= 5)
                n = np.where(mix, np.minimum(nc, nl), 0).astype(np.float64)
                with np.errstate(invalid="ignore", divide="ignore"):
                    diff = np.where(mix, dc / np.maximum(nc, 1) - dl / np.maximum(nl, 1), 0.0)
                out[run] = (n * diff).sum() / max(n.sum(), 1)
        return np.array([out[a] - out["R42"] for a in A_])
    obs = stat(pl)
    rng = np.random.default_rng(seed)
    Tobs = float(np.min(sign * obs))
    ge, null = 0, []
    for _ in range(K):
        pi = rng.permutation(len(locs))
        while (pi == np.arange(len(locs))).any():
            pi = rng.permutation(len(locs))
        src = dict(zip(locs.tolist(), locs[pi].tolist()))
        idx = np.array([key.get((src[int(q)], int(t)), -1) for q, t in zip(B.loc, B.date)])
        P = np.full_like(pl, -1)
        ok = idx >= 0
        P[ok] = pl[idx[ok]]
        v = stat(P)
        null.append(v)
        ge += float(np.min(sign * v)) >= Tobs
    null = np.array(null)
    return {"obs": obs.tolist(), "null_mean": null.mean(0).tolist(), "null_sd": null.std(0).tolist(),
            "null_q975_abs": np.quantile(np.abs(null), 0.975, axis=0).tolist(), "K": K,
            "p_one_sided_both": (1 + ge) / (K + 1), "unmatched_blocks_share": float(np.mean(idx < 0))}


def cmd_robust(a):
    """F-A2's permutation null on the confirmation set, and the kit sets' descriptive replications."""
    P2 = P2mod()
    t0 = time.time()
    LB = Labels()
    e1, G = load_e1()
    th = thresholds(e1, LB)
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    doc = {"rule": "mor-features.md R0 F-A1 (confirmation) and F-A2 (post hoc permutation null)",
           "ran": time.strftime("%F %T")}
    ts, Q, Qk = load_ts("temporal", r_shares=shares, exclude_rows=e1rows)
    # check of the permutation null itself, on the real masks of water in S2L2A with synthetic depths
    B = ts[1]
    labs, _, _ = features(B, LB, th)
    chk = {}
    for name, eff in (("planted", -0.3), ("null", 0.0)):
        dep = dict(B.dep)
        for k, run in enumerate(A_):
            for s in SAVES:
                dep[(run, s)] = (np.random.default_rng(50 + k).choice([1.0, 2.0, 3.0], size=(B.nb, NC))
                                 + eff * (labs["water"] == 1))
        Bs = Blocks(1, dep, B.codes, B.lrow, B.group, B.date, B.loc)
        chk[name] = perm_null(Bs, labs["water"], "water", -1, K=200, seed=12)["p_one_sided_both"]
    chk["pass"] = bool(chk["planted"] <= 1 / 201 + 1e-12 and chk["null"] > 0.05)
    doc["perm_check"] = chk
    print("perm check", chk, flush=True)
    assert chk["pass"], chk
    pn = {}
    for feat, m in PRIMARY:
        if m not in ts:
            continue
        B = ts[m]
        labs, cont, extra = features(B, LB, th)
        if (labs[feat][:, :NC - 1] == 1).sum() < 200:
            pn[f"{feat}|{MODS[m]}"] = {"readable": False}
            continue
        pn[f"{feat}|{MODS[m]}"] = perm_null(B, labs[feat], feat, PRED_SIGN[feat])
        print("perm", feat, MODS[m], pn[f"{feat}|{MODS[m]}"]["p_one_sided_both"], round(time.time() - t0), "s",
              flush=True)
    doc["F_A2_permutation_null_temporal"] = pn
    kits = {}
    for sset in ("temporal_S2L2A", "temporal_S1GRD", "temporal_S2L2A_S1GRD"):
        D, Qs, Qks = load_ts(sset, r_shares=shares, exclude_rows=e1rows)
        Wk = P2.boot_w(Qks, seed=SEED)
        kits[sset] = {"locations_kept": Qks, "read": read_dataset(D, Qks, LB, th, Wk, sset, controls=True)}
    doc["kits_descriptive"] = kits
    doc["seconds"] = round(time.time() - t0)
    (OUT / "robust.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("robust done", doc["seconds"], "s")
    return 0


TCAP = Path("/data/enric/reports/paper_c/mor_point2/tcapture")
S5_FEATS = ("water", "trees", "veg", "built", "shadow", "rare", "homog", "cloud")


def cmd_s5ts(a):
    """S5 on temporal_S2L2A, from step 4's forced-depth CE (no GPU): Q4 difficulty (CE2) and Q5 gains (g12, g23) of
    each S2L2A feature on R42 and R43; Q6 within feature (block Spearman of A's own depth with R's CE2 and g12 over
    the feature's cells, against a simulated R) and across features; Q7 value (two-group LP at A's own load, A's
    own forced CE). Target frame, as step 4: target cells 1..195 of each date, at their predicting positions,
    labelled by the target cell. Locations holding an E1 row are left out, as for confirmation."""
    P2 = P2mod()
    import mor_p2_step3 as S3
    from scipy.stats import spearmanr, binomtest
    t0 = time.time()
    LB = Labels()
    e1, _ = load_e1()
    th = thresholds(e1, LB)
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    Z = {}
    for m in ("R42", "R43", "A42", "A43"):
        assert json.loads((TCAP / m / "capture.json").read_text())["checks"]["pass"], m
        Z[m] = np.load(TCAP / m / "ce.npz")
    Q = Z["R42"]["d1_s0"].shape[0]
    m1 = np.load(tcap("A42", 3300, "temporal_S2L2A"))
    cuts = S3.cut(m1)[:Q]
    starts = [st for _, _, st in cuts]
    T = 4
    assert all(len(st) == T for st in starts)
    tm = np.load(OUT / "labels" / "tmap_temporal_S2L2A.npz")
    dr = tm["date_rows"]
    assert dr.shape == (Q, T)
    keep = ~np.isin(dr, e1rows).any(1)
    kq = np.flatnonzero(keep)
    Qk = len(kq)
    Jt = np.arange(1, NC)
    pidx = np.stack([np.stack([st + Jt - 1 for st in s]) for s in starts])          # (Q, T, 195)

    def tg(arr):
        return np.take_along_axis(arr, pidx.reshape(Q, -1), 1).reshape(Q, T, NC - 1).astype(np.float64)[kq]
    CE = {}
    for m, z in Z.items():
        if m.startswith("R"):
            CE[m] = {d: 0.5 * (tg(z[f"d{d}_s0"]) + tg(z[f"d{d}_s1"])) for d in (1, 2, 3)}
        else:
            CE[m] = {d: tg(z[f"d{d}_s0"]) for d in (1, 2, 3)}
            CE[m]["own"] = tg(z["dNone_s0"])
    DEP = {m: tg(Z[m]["depth_dNone_s0"]) for m in A_}
    simr = np.random.default_rng(4).choice([1.0, 2.0, 3.0], size=(Qk, T, NC - 1), p=np.array(shares) / np.sum(shares))
    DEP["R42sim"] = simr
    # labels of the S2L2A blocks, (q, t) order; codes from the capture's ids (equal to the tokens: tmap's T0, G1)
    codes = np.stack([np.stack([ids[p:p + NC] for p in st]) for _, ids, st in cuts]).astype(np.int64) - OFFSET[1]
    Bl = Blocks(1, {}, codes[kq].reshape(-1, NC), dr[kq].ravel(), np.repeat(np.arange(Qk), T),
                np.tile(np.arange(T), Qk), np.repeat(kq, T))
    labs, cont, extra = features(Bl, LB, th)
    unit = np.repeat(np.arange(Qk), T)
    W = P2.boot_w(Qk, seed=SEED)
    doc = {"rule": "mor-features.md §4 (Q4-Q7) with F-A1; S5 on temporal_S2L2A from step 4's capture",
           "ran": time.strftime("%F %T"), "frame": "targets 1..195 of each date; label of the target cell",
           "locations": int(Qk), "ce_frame": "R: mean of gate seeds 0 and 1; A: its own forced passes"}

    def pad(V):                       # (Qk, T, 195) -> (Qk*T, 196) with the target j in column j-1, pad col 195
        out = np.zeros((Qk * T, NC))
        out[:, :NC - 1] = V.reshape(-1, NC - 1)
        return out

    def plab(feat):
        pl = np.full((Qk * T, NC), -1, np.int8)
        pl[:, :NC - 1] = labs[feat][:, 1:]
        return pl
    meas = {"CE2": lambda m: CE[m][2], "g12": lambda m: CE[m][1] - CE[m][2], "g23": lambda m: CE[m][2] - CE[m][3],
            "CE1": lambda m: CE[m][1], "CE3": lambda m: CE[m][3]}
    Rm = ("R42", "R43")

    def contrasts(pl, models=Rm, keys=("CE2", "g12", "g23"), dates=None):
        out = {}
        rows = np.ones(Qk * T, bool) if dates is None else np.isin(np.tile(np.arange(T), Qk), dates)
        for k in keys:
            for m in models:
                V = pad(meas[k](m))
                x = P2.stats_depth(V[rows], pl[rows], unit[rows], Qk, W)
                out[f"{k}|{m}"] = {"within": float(x["within"]), "within_ci": P2.ci(x["within_b"]),
                                   "pool": float(x["pool"]), "pool_ci": P2.ci(x["pool_b"]),
                                   "mixed": int(x["mixed_rows"]), "n1": int(x["n_cloudy"]), "n0": int(x["n_clear"])}
        return out

    def rule(c, k, stat="within"):
        cis = [c[f"{k}|{m}"][f"{stat}_ci"] for m in Rm]
        if all(ci[0] > 0 for ci in cis):
            return "more" if k != "CE2" else "harder"
        if all(ci[1] < 0 for ci in cis):
            return "less" if k != "CE2" else "easier"
        return "neither"
    res = {}
    rng2 = np.random.default_rng(2)
    der = rng2.permutation(Qk)
    while (der == np.arange(Qk)).any():
        der = rng2.permutation(Qk)
    deri = (der[:, None] * T + np.arange(T)[None]).ravel()          # date-aligned transplant between locations
    for feat in S5_FEATS:
        pl = plab(feat)
        if (pl == 1).sum() < 200:
            continue
        c = contrasts(pl)
        r = {"contrasts": c, "Q4": rule(c, "CE2"), "Q5_g12": rule(c, "g12"), "Q5_g23": rule(c, "g23"),
             "n_feature_targets": int((pl == 1).sum())}
        r["Q4_by_date"] = {t: contrasts(pl, keys=("CE2", "g12"), dates=[t]) for t in range(T)}
        # depth in this frame: A's own vs simulated R (the depth shift used across features)
        dst = {}
        for m in DEP:
            x = P2.stats_depth(pad(DEP[m]), pl, unit, Qk, W)
            dst[m] = (float(x["within"]), x["within_b"])
        r["depth_shift_within"] = pv(dst, "R42sim")
        # Q6 within the feature: block Spearman over the feature's targets (>= 10 per block)
        Xd = np.mean([CE[m][2] for m in Rm], 0).reshape(-1, NC - 1)
        Xg = np.mean([CE[m][1] - CE[m][2] for m in Rm], 0).reshape(-1, NC - 1)
        M = (labs[feat][:, 1:] == 1)
        q6 = {}
        for nm, X in (("CE2", Xd), ("g12", Xg)):
            st = {m: S3.rho_stat(*S3.block_rho(D.reshape(-1, NC - 1), X, M), unit, Qk, W) for m, D in DEP.items()}
            q6[nm] = pv(st, "R42sim")
            rs = np.random.default_rng(3)
            Xs = np.take_along_axis(X, np.argsort(rs.random(X.shape), 1), 1)
            cst = {m: S3.rho_stat(*S3.block_rho(D.reshape(-1, NC - 1), Xs, M), unit, Qk, W) for m, D in DEP.items()}
            q6[nm]["C3_pass"] = bool(not pv(cst, "R42sim")["pass"])
            q6[nm]["follows"] = bool(q6[nm]["pass"] and q6[nm]["sign"] > 0)
        r["Q6_within_feature"] = q6
        # Q7 value: two groups (feature, non-feature targets), A's own mix and own forced CE; R at R's shares
        g1, g0 = (labs[feat][:, 1:] == 1).reshape(Qk, T, NC - 1), (labs[feat][:, 1:] == 0).reshape(Qk, T, NC - 1)
        gm = np.stack([g1, g0])
        n_all = Qk * T * (NC - 1)
        q7 = {}
        rs = np.random.default_rng(SEED)
        for m in ("A42", "A43", "R42", "R43"):
            Cm = np.array([[CE[m][d][g].mean() for d in (1, 2, 3)] for g in gm])
            w = gm.reshape(2, -1).sum(1).astype(float)
            share = float(w.sum() / n_all)
            w /= w.sum()
            mix = (np.array([[(DEP[m][g] == d).mean() for d in (1, 2, 3)] for g in gm]) if m in DEP
                   else np.repeat(np.array(shares)[None] / np.sum(shares), 2, 0))
            sn = P2.split_numbers(w, mix, Cm)
            per_row = np.stack([np.stack([np.where(g, CE[m][d], 0).sum((1, 2)) for d in (1, 2, 3)], 1) for g in gm], 1)
            cnt = np.stack([g.sum((1, 2)) for g in gm], 1).astype(float)
            draws = {"regret": [], "value": [], "headroom": []}
            for _ in range(2000):
                wr = rs.multinomial(Qk, [1.0 / Qk] * Qk).astype(float)
                sc, nn = (wr[:, None, None] * per_row).sum(0), (wr[:, None] * cnt).sum(0)
                if (nn == 0).any():
                    continue
                x = P2.split_numbers(nn / nn.sum(), mix, sc / nn[:, None])
                for k in draws:
                    draws[k].append(x[k] * share)
            ent = {k: float(sn[k] * share) for k in ("regret", "value", "headroom")}
            ent.update({f"{k}_ci": P2.ci(np.array(v)) for k, v in draws.items()})
            ent.update({"share_two_groups": share, "w_feature": float(w[0]), "mix_feature": mix[0].tolist(),
                        "mix_other": mix[1].tolist(), "C_feature": Cm[0].tolist(), "C_other": Cm[1].tolist(),
                        "worth_pursuing": bool(sn["headroom"] * share >= P2.BAR_HEAD)})
            q7[m] = ent
        r["Q7_value"] = q7
        r["Q7_bar"] = P2.BAR_HEAD
        # controls: C1 masks transplanted between locations (date-aligned); C4 planted gain on CE1 of R
        plt = pl[deri]
        c1 = contrasts(plt)
        r["C1_transplant"] = {k: rule(c1, k) for k in ("CE2", "g12", "g23")}
        r["C1_pass"] = bool(all(v == "neither" for v in r["C1_transplant"].values()))
        c4 = {}
        for m in Rm:
            V = pad(CE[m][1] + 0.05 * (labs[feat][:, 1:] == 1).reshape(Qk, T, NC - 1) - CE[m][2])
            x = P2.stats_depth(V, pl, unit, Qk, W)
            c4[m] = P2.ci(x["within_b"])
        r["C4_planted_g12"] = c4
        r["C4_fires"] = bool(all(v[0] > 0 for v in c4.values()))
        res[feat] = r
        print("S5", feat, r["Q4"], r["Q5_g12"], r["Q5_g23"], "C1", r["C1_pass"], "C4", r["C4_fires"],
              round(time.time() - t0), "s", flush=True)
    doc["features"] = res
    # Q6 across features (S2L2A only here): depth shift (A_k - R) against the g12 shift (mean of R42, R43)
    pts = {}
    for a_ in A_:
        xs, ys, names = [], [], []
        for f, r in res.items():
            xs.append(r["depth_shift_within"][f"{a_}-R"]["point"])
            ys.append(np.mean([r["contrasts"][f"g12|{m}"]["within"] for m in Rm]))
            names.append(f)
        rho = spearmanr(xs, ys)[0]
        agree = int(sum(np.sign(x) == np.sign(y) for x, y in zip(xs, ys)))
        pts[a_] = {"cells": names, "depth_shift": xs, "g12_shift": ys, "spearman": float(rho), "sign_agree": agree,
                   "n": len(xs), "sign_test_p": float(binomtest(agree, len(xs), 0.5, alternative="greater").pvalue)}
    pts["tracks"] = bool(all(pts[a_]["spearman"] > 0 for a_ in A_) and all(pts[a_]["sign_test_p"] < 0.05 for a_ in A_))
    doc["Q6_across_features_S2L2A"] = pts
    doc["seconds"] = round(time.time() - t0)
    (OUT / "s5_ts2.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("s5ts done", doc["seconds"], "s; across features", {k: (v["spearman"], v["sign_test_p"])
                                                              for k, v in pts.items() if isinstance(v, dict)})
    return 0


S4CAP = OUT / "s4" / "temporal"
S5_MODS = (1, 2, 5, 4, 6)                 # the full set's modalities: S2L2A, S1GRD, NDVI at 4 dates; DEM, LULC static


def s5_load(sset, capdir, m, r_seeds=(0, 1)):
    """One modality's targets on a forced-depth time-series capture (step 4's or S4's), in the target frame: target
    cells 1..195 of each block at their predicting positions. Locations holding an E1 row are left out.
    r_seeds: R's gate seeds averaged (S5G1's controls change it)."""
    Z = {}
    for k in ("R42", "R43", "A42", "A43"):
        cj = json.loads((capdir / k / "capture.json").read_text())
        assert cj["checks"]["pass"] and cj.get("set", "temporal_S2L2A") == sset and cj["checkpoint"] == 3300, (k, capdir)
        Z[k] = np.load(capdir / k / "ce.npz")
    tm = np.load(OUT / "labels" / f"tmap_{sset}.npz")
    Q = tm["mod"].shape[0]
    assert Z["R42"]["d1_s0"].shape[0] == Q
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    kq = np.flatnonzero(~np.isin(tm["date_rows"], e1rows).any(1))
    ks = [np.flatnonzero(tm["mod"][q] == m) for q in range(Q)]
    T = len(ks[0])
    assert T in (1, 4) and all(len(k) == T for k in ks), (m, T)
    starts = np.stack([tm["start"][q, k] for q, k in enumerate(ks)])          # (Q, T), sequence order
    assert T == 1 or (np.diff(starts, axis=1) > 0).all()
    lrow = np.stack([tm["row"][q, k] for q, k in enumerate(ks)])
    tdate = np.stack([tm["date"][q, k] for q, k in enumerate(ks)])
    ref = task_rows(np.load(tcap("A42", 3300, sset)))
    codes = np.stack([np.stack([ref[q]["ids"][p:p + NC] for p in starts[q]]) for q in range(Q)]).astype(np.int64)
    codes -= OFFSET[m]
    assert codes.min() >= 0 and codes.max() < CB_SIZE[m]
    pidx = (starts[:, :, None] + np.arange(1, NC)[None, None] - 1).reshape(Q, -1)

    def tg(arr):
        return np.take_along_axis(arr, pidx, 1).reshape(Q, T, NC - 1).astype(np.float64)[kq]
    CE = {}
    for k, z in Z.items():
        if k.startswith("R"):
            if len(r_seeds) == 2:
                s0, s1 = r_seeds
                CE[k] = {d: 0.5 * (tg(z[f"d{d}_s{s0}"]) + tg(z[f"d{d}_s{s1}"])) for d in (1, 2, 3)}
            else:
                CE[k] = {d: tg(z[f"d{d}_s{r_seeds[0]}"]) for d in (1, 2, 3)}
        else:
            CE[k] = {d: tg(z[f"d{d}_s0"]) for d in (1, 2, 3)}
            CE[k]["own"] = tg(z["dNone_s0"])
    dated_ok = None
    if T > 1:                             # the t-th block in sequence order is date t, where the match is unique
        u = tdate[kq] >= 0
        dated_ok = float((tdate[kq][u] == np.broadcast_to(np.arange(T), tdate[kq].shape)[u]).mean())
    return {"m": m, "T": T, "Q": Q, "kq": kq, "Qk": len(kq), "CE": CE, "dep": {k: tg(Z[k]["depth_dNone_s0"]) for k in A_},
            "codes": codes[kq].reshape(-1, NC), "lrow": lrow[kq].ravel(), "date_in_order": dated_ok,
            "unique_label_rows": int(len(np.unique(lrow[kq])))}


def s5_core(D, LB, th, shares, sim_seed, feats):
    """s5ts's per-feature read (Q4, Q5, Q6 within, Q7, C1, C3, C4), for one modality of any set and any T, with the
    same seeds; uniform takes the pooled statistic (F-A3). Adds C6 (equal per-group costs: headroom 0).
    F-A5 (E1): D may carry "groups" (each block's bootstrap group, 0..G-1) and "G", and a real R42 depth in D["dep"]
    ("R42"), which is then the pair rule's comparator instead of the simulation; without them nothing changes."""
    P2 = P2mod()
    import mor_p2_step3 as S3
    m, T, Qk, kq, CE = D["m"], D["T"], D["Qk"], D["kq"], D["CE"]
    DEP = dict(D["dep"])
    rk = "R42" if "R42" in DEP else "R42sim"
    if rk == "R42sim":
        DEP["R42sim"] = np.random.default_rng(sim_seed).choice([1.0, 2.0, 3.0], size=(Qk, T, NC - 1),
                                                               p=np.array(shares) / np.sum(shares))
    Bl = Blocks(m, {}, D["codes"], D["lrow"], np.repeat(np.arange(Qk), T), np.tile(np.arange(T), Qk),
                np.repeat(kq, T))
    labs, cont, extra = features(Bl, LB, th)
    unit = D["groups"] if "groups" in D else np.repeat(np.arange(Qk), T)
    G = int(D["G"]) if "G" in D else Qk
    W = P2.boot_w(G, seed=SEED)

    def pad(V):
        out = np.zeros((Qk * T, NC))
        out[:, :NC - 1] = V.reshape(-1, NC - 1)
        return out

    def plab(feat):
        pl = np.full((Qk * T, NC), -1, np.int8)
        pl[:, :NC - 1] = labs[feat][:, 1:]
        return pl
    meas = {"CE2": lambda k: CE[k][2], "g12": lambda k: CE[k][1] - CE[k][2], "g23": lambda k: CE[k][2] - CE[k][3],
            "CE1": lambda k: CE[k][1], "CE3": lambda k: CE[k][3]}
    Rm = ("R42", "R43")

    def contrasts(pl, keys=("CE2", "g12", "g23"), dates=None):
        out = {}
        rows = np.ones(Qk * T, bool) if dates is None else np.isin(np.tile(np.arange(T), Qk), dates)
        for k in keys:
            for mm in Rm:
                V = pad(meas[k](mm))
                x = P2.stats_depth(V[rows], pl[rows], unit[rows], G, W)
                out[f"{k}|{mm}"] = {"within": float(x["within"]), "within_ci": P2.ci(x["within_b"]),
                                    "pool": float(x["pool"]), "pool_ci": P2.ci(x["pool_b"]),
                                    "mixed": int(x["mixed_rows"]), "n1": int(x["n_cloudy"]), "n0": int(x["n_clear"])}
        return out

    def rule(c, k, stat):
        cis = [c[f"{k}|{mm}"][f"{stat}_ci"] for mm in Rm]
        if all(ci[0] > 0 for ci in cis):
            return "more" if k != "CE2" else "harder"
        if all(ci[1] < 0 for ci in cis):
            return "less" if k != "CE2" else "easier"
        return "neither"
    res = {}
    rng2 = np.random.default_rng(2)
    der = rng2.permutation(Qk)
    while (der == np.arange(Qk)).any():
        der = rng2.permutation(Qk)
    deri = (der[:, None] * T + np.arange(T)[None]).ravel()
    for feat in feats:
        stat = "pool" if feat in BLOCK_FEATS else "within"
        pl = plab(feat)
        if (pl == 1).sum() < 200:
            continue
        c = contrasts(pl)
        r = {"stat": stat, "contrasts": c, "Q4": rule(c, "CE2", stat), "Q5_g12": rule(c, "g12", stat),
             "Q5_g23": rule(c, "g23", stat), "n_feature_targets": int((pl == 1).sum()),
             "n_feature_blocks": int((pl == 1).any(1).sum())}
        if T > 1:
            r["Q4_by_date"] = {t: contrasts(pl, keys=("CE2", "g12"), dates=[t]) for t in range(T)}
        dst = {}
        for k in DEP:
            x = P2.stats_depth(pad(DEP[k]), pl, unit, G, W)
            dst[k] = (float(x[stat]), x[f"{stat}_b"])
        r["depth_shift"] = pv(dst, rk)
        if stat == "within":
            r["depth_shift_within"] = r["depth_shift"]
        Xd = np.mean([CE[k][2] for k in Rm], 0).reshape(-1, NC - 1)
        Xg = np.mean([CE[k][1] - CE[k][2] for k in Rm], 0).reshape(-1, NC - 1)
        M = (labs[feat][:, 1:] == 1)
        q6 = {}
        for nm, X in (("CE2", Xd), ("g12", Xg)):
            st = {k: S3.rho_stat(*S3.block_rho(Dp.reshape(-1, NC - 1), X, M), unit, G, W) for k, Dp in DEP.items()}
            q6[nm] = pv(st, rk)
            rs = np.random.default_rng(3)
            Xs = np.take_along_axis(X, np.argsort(rs.random(X.shape), 1), 1)
            cst = {k: S3.rho_stat(*S3.block_rho(Dp.reshape(-1, NC - 1), Xs, M), unit, G, W) for k, Dp in DEP.items()}
            q6[nm]["C3_pass"] = bool(not pv(cst, rk)["pass"])
            q6[nm]["follows"] = bool(q6[nm]["pass"] and q6[nm]["sign"] > 0)
        r["Q6_within_feature"] = q6
        g1, g0 = (labs[feat][:, 1:] == 1).reshape(Qk, T, NC - 1), (labs[feat][:, 1:] == 0).reshape(Qk, T, NC - 1)
        gm = np.stack([g1, g0])
        n_all = Qk * T * (NC - 1)
        q7, c6 = {}, {}
        rs = np.random.default_rng(SEED)
        for k in ("A42", "A43", "R42", "R43"):
            Cm = np.array([[CE[k][d][g].mean() for d in (1, 2, 3)] for g in gm])
            w = gm.reshape(2, -1).sum(1).astype(float)
            share = float(w.sum() / n_all)
            w /= w.sum()
            mix = (np.array([[(DEP[k][g] == d).mean() for d in (1, 2, 3)] for g in gm]) if k in DEP
                   else np.repeat(np.array(shares)[None] / np.sum(shares), 2, 0))
            sn = P2.split_numbers(w, mix, Cm)
            per_row = np.stack([np.stack([np.where(g, CE[k][d], 0).sum((1, 2)) for d in (1, 2, 3)], 1) for g in gm], 1)
            cnt = np.stack([g.sum((1, 2)) for g in gm], 1).astype(float)
            draws = {"regret": [], "value": [], "headroom": []}
            for _ in range(2000):
                wr = rs.multinomial(Qk, [1.0 / Qk] * Qk).astype(float)
                sc, nn = (wr[:, None, None] * per_row).sum(0), (wr[:, None] * cnt).sum(0)
                if (nn == 0).any():
                    continue
                x = P2.split_numbers(nn / nn.sum(), mix, sc / nn[:, None])
                for kk in draws:
                    draws[kk].append(x[kk] * share)
            ent = {kk: float(sn[kk] * share) for kk in ("regret", "value", "headroom")}
            ent.update({f"{kk}_ci": P2.ci(np.array(v)) for kk, v in draws.items()})
            ent.update({"share_two_groups": share, "w_feature": float(w[0]), "mix_feature": mix[0].tolist(),
                        "mix_other": mix[1].tolist(), "C_feature": Cm[0].tolist(), "C_other": Cm[1].tolist(),
                        "worth_pursuing": bool(sn["headroom"] * share >= P2.BAR_HEAD)})
            q7[k] = ent
            eq = P2.split_numbers(w, mix, np.repeat(Cm.mean(0, keepdims=True), 2, 0))
            c6[k] = float(max(abs(eq["headroom"]), abs(eq["regret"]), abs(eq["value"])))
        r["Q7_value"] = q7
        r["Q7_bar"] = P2.BAR_HEAD
        r["C6_equal_costs_max_abs"] = c6
        r["C6_pass"] = bool(max(c6.values()) <= 1e-9)
        plt = pl[deri]
        c1 = contrasts(plt)
        r["C1_transplant"] = {k: rule(c1, k, stat) for k in ("CE2", "g12", "g23")}
        r["C1_pass"] = bool(all(v == "neither" for v in r["C1_transplant"].values()))
        c4 = {}
        for mm in Rm:
            V = pad(CE[mm][1] + 0.05 * (labs[feat][:, 1:] == 1).reshape(Qk, T, NC - 1) - CE[mm][2])
            x = P2.stats_depth(V, pl, unit, G, W)
            c4[mm] = P2.ci(x[f"{stat}_b"])
        r["C4_planted_g12"] = c4
        r["C4_fires"] = bool(all(v[0] > 0 for v in c4.values()))
        res[feat] = r
    return res


def tree_equal(a, b, tol=1e-9, path=""):
    """(n compared leaves, list of mismatching paths) over the keys both trees hold; numbers within tol."""
    n, bad = 0, []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            kb = k if k in b else (int(k) if isinstance(k, str) and k.isdigit() and int(k) in b else None)
            if kb is None:
                n, bad = n + 1, bad + [f"{path}/{k} (missing)"]
                continue
            n1, b1 = tree_equal(a[k], b[kb], tol, f"{path}/{k}")
            n, bad = n + n1, bad + b1
        return n, bad
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return 1, [path + " (length)"]
        for i, (x, y) in enumerate(zip(a, b)):
            n1, b1 = tree_equal(x, y, tol, f"{path}[{i}]")
            n, bad = n + n1, bad + b1
        return n, bad
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return 1, ([] if a == b else [path])
    x, y = float(a), float(b)
    same = (np.isnan(x) and np.isnan(y)) or abs(x - y) <= tol
    return 1, ([] if same else [path])


def cmd_s5full(a):
    """S5 on the full temporal set from S4's forced-depth capture (mor-features notes §R2, F-A3): every modality,
    every readable feature cell; Q6 across features over all modalities; S5G1 first (the code reproduces s5_ts2.json
    on step 4's capture). --gate-only: S5G1 alone (no S4 needed)."""
    from scipy.stats import spearmanr, binomtest
    t0 = time.time()
    LB = Labels()
    e1, _ = load_e1()
    th = thresholds(e1, LB)
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    doc = {"rule": "mor-features.md §R2 (F-A3): S5 on the full temporal set from S4's capture",
           "ran": time.strftime("%F %T")}
    # S5G1: s5_core on step 4's capture with s5ts's seeds reproduces s5_ts2.json; controls: swapped gate-seed order
    # reproduces it too (the mean is symmetric), gate seed 0 alone does not
    ref = json.loads((OUT / "s5_ts2.json").read_text())["features"]
    D4 = s5_load("temporal_S2L2A", TCAP, 1)
    r4 = s5_core(D4, LB, th, shares, 4, S5_FEATS)
    n, bad = tree_equal(ref, clean(r4))
    D4s = s5_load("temporal_S2L2A", TCAP, 1, r_seeds=(1, 0))
    rs_ = s5_core(D4s, LB, th, shares, 4, ("water",))
    ns, bads = tree_equal(ref["water"], clean(rs_["water"]))
    D4c = s5_load("temporal_S2L2A", TCAP, 1, r_seeds=(0,))
    rc_ = s5_core(D4c, LB, th, shares, 4, ("water",))
    nc_, badc = tree_equal(ref["water"], clean(rc_["water"]))
    doc["S5G1"] = {"leaves_compared": n, "mismatches": bad[:20], "n_mismatch": len(bad),
                   "swap_control_leaves": ns, "swap_control_mismatches": len(bads),
                   "seed0_control_leaves": nc_, "seed0_control_mismatches": len(badc),
                   "pass": bool(n > 500 and not bad and not bads and len(badc) > 0)}
    print("S5G1", json.dumps({k: v for k, v in doc["S5G1"].items() if k != "mismatches"}), round(time.time() - t0),
          "s", flush=True)
    if not doc["S5G1"]["pass"]:
        print("S5G1 FAILS:", bad[:10], badc[:3])
    if a.gate_only or not doc["S5G1"]["pass"]:
        (OUT / ("s5_full_gate.json" if a.gate_only else "s5_full.json")).write_text(json.dumps(clean(doc), indent=1) + "\n")
        return 0 if doc["S5G1"]["pass"] else 1
    caps = {k: json.loads((S4CAP / k / "capture.json").read_text()) for k in ("R42", "R43", "A42", "A43")}
    doc["S4_checks"] = {k: v["checks"] for k, v in caps.items()}
    doc["S4_cards"] = {k: (v["card"], v["precision"], v["seconds"]) for k, v in caps.items()}
    res, ctx = {}, {}
    for m in S5_MODS:
        D = s5_load("temporal", S4CAP, m)
        ctx[MODS[m]] = {"T": D["T"], "locations": D["Qk"], "date_in_order": D["date_in_order"],
                        "unique_label_rows": D["unique_label_rows"],
                        "mean_CE": {k: {str(d): float(np.mean(D["CE"][k][d])) for d in (1, 2, 3, "own") if d in D["CE"][k]}
                                    for k in D["CE"]},
                        "A_own_shares": {k: [float((D["dep"][k] == d).mean()) for d in (1, 2, 3)] for k in A_}}
        res[MODS[m]] = s5_core(D, LB, th, shares, 4 + m, S5_FEATS + BLOCK_FEATS)
        print("S5full", MODS[m], {f: (r["Q4"], r["Q5_g12"], r["Q5_g23"], r["C1_pass"], r["C4_fires"])
                                  for f, r in res[MODS[m]].items()}, round(time.time() - t0), "s", flush=True)
    doc["context"] = ctx
    doc["modalities"] = res
    conf = json.loads((OUT / "s1_s3_s6.json").read_text())["S3_confirmation"]["cells"]
    confirmed = [c["cell"] for c in conf if c.get("confirmed")]
    sets = {"a_confirmed": confirmed,
            "b_all_readable": [f"{f}|{mn}" for mn, rr in res.items() for f in rr]}
    acr = {}
    for nm, cells_ in sets.items():
        pts = {}
        for a_ in A_:
            xs, ys, names = [], [], []
            for cell in cells_:
                f, mn = cell.split("|")
                r = res.get(mn, {}).get(f)
                if r is None:
                    continue
                st = r["stat"]
                xs.append(r["depth_shift"][f"{a_}-R"]["point"])
                ys.append(float(np.mean([r["contrasts"][f"g12|{mm}"][st] for mm in ("R42", "R43")])))
                names.append(cell)
            rho = spearmanr(xs, ys)[0]
            agree = int(sum(np.sign(x) == np.sign(y) for x, y in zip(xs, ys)))
            pts[a_] = {"cells": names, "depth_shift": xs, "g12_shift": ys, "spearman": float(rho), "sign_agree": agree,
                       "n": len(xs), "sign_test_p": float(binomtest(agree, len(xs), 0.5, alternative="greater").pvalue)}
        pts["tracks"] = bool(all(pts[a_]["spearman"] > 0 and pts[a_]["sign_test_p"] < 0.05 for a_ in A_))
        acr[nm] = pts
    doc["Q6_across_features"] = acr
    doc["seconds"] = round(time.time() - t0)
    (OUT / "s5_full.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("s5full done", doc["seconds"], "s; across features",
          {nm: {k: (v["spearman"], v["sign_test_p"]) for k, v in p.items() if isinstance(v, dict)} for nm, p in acr.items()})
    return 0


S4E1 = OUT / "s4" / "e1"
E1_UNITS = (["A42_own"] + [f"{k}_d{d}_g{g}" for k in ("R42", "R43") for g in (0, 1) for d in (1, 2, 3)]
            + [f"{k}_d{d}" for k in A_ for d in (1, 2, 3)])
E1_MODS = (1, 2, 3, 5, 4, 6)              # E1's modalities: S2L2A, S1GRD, S1RTC, NDVI, DEM, LULC (one block a row each)
E1_IDENT = ("arm_config", "model_config", "token_set", "token_root", "n_eval_rows", "gpu", "precision", "vocab",
            "vocab_layout", "step")


def e1_tokens(u, _cache={}):
    """One E1 unit's tokens_router.npz as a dict (Read-1's if u starts with 'read1:')."""
    if u not in _cache:
        if u.startswith("read1:"):
            p = READ1 / f"e1_{u[6:]}" / "checkpoint-3300"
        else:
            p = S4E1 / f"e1_{u}" / "checkpoint-3300"
        _cache[u] = dict(np.load(p / "tokens_router.npz"))
    return _cache[u]


def s4e1_gates():
    """F-A5's gates on every E1 unit (G1 sequences, G2 forcing, G3 the reproduction, G4 finite and gate seeds, G6 the
    run's identity), each with its control. A unit that fails one is not read."""
    def ident(d):
        return {**{k: d.get(k) for k in E1_IDENT}, "loaded": d["loaded"]["checkpoint"]}
    m1 = {k: json.loads((READ1 / f"e1_{k}" / "checkpoint-3300" / "metrics.json").read_text())
          for k in ("A42", "A43", "R42", "R43", "U2")}
    rows1 = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    out, ctrl = {}, {}
    for u in E1_UNITS:
        p = S4E1 / f"e1_{u}" / "checkpoint-3300"
        k = u.split("_")[0]
        if not (p / "metrics.json").exists():
            out[u] = {"present": False, "pass": False}
            continue
        mj = json.loads((p / "metrics.json").read_text())
        z, r1 = e1_tokens(u), e1_tokens("read1:" + k)
        valid = z["label"] >= 0
        D = None if u.endswith("_own") else int(u.split("_")[1][1])
        g1 = bool(np.array_equal(np.load(p / "eval_rows.npy"), rows1) and np.array_equal(z["label"], r1["label"])
                  and np.array_equal(z["input_mod"], r1["input_mod"]))
        g2 = bool(mj.get("force_depth") == D and (D is None or (z["depth"][valid] == D).all()))
        g4 = bool(np.isfinite(z["ce"][valid].astype(np.float64)).all())
        g6 = ident(mj) == ident(m1[k])
        gs = mj.get("gate_seed", 0)
        gs_ok = (gs == int(u.split("_g")[1])) if "_g" in u else True
        out[u] = {"present": True, "G1": g1, "G2": g2, "G4_finite": g4, "G6": g6, "gate_seed_recorded": gs_ok,
                  "mean_ce": float(z["ce"][valid].astype(np.float64).mean()), "seconds": mj["modes"]["router"].get("seconds"),
                  "mean_depth": float(z["depth"][valid].mean())}
        out[u]["pass"] = bool(g1 and g2 and g4 and g6 and gs_ok)
    # controls
    lab = e1_tokens("read1:A42")["label"]
    ctrl["G1_rolled_label_differs"] = bool(not np.array_equal(np.roll(lab, 1, 0), lab))
    dA = e1_tokens("read1:A42")["depth"][lab >= 0]
    ctrl["G2_own_depth_uses_three"] = bool(len(np.unique(dA)) == 3)
    ctrl["G6_U2_differs"] = bool(ident(m1["U2"]) != ident(m1["A42"]))
    # G3: A42_own equals Read-1's e1_A42 exactly; control: Read-1's e1_A43 CE differs
    if out["A42_own"].get("present"):
        z, r1, r3 = e1_tokens("A42_own"), e1_tokens("read1:A42"), e1_tokens("read1:A43")
        eq = {k_: bool(np.array_equal(z[k_], r1[k_])) for k_ in ("ce", "depth", "label", "input_mod", "label_mod")}
        out["A42_own"]["G3_equal"] = eq
        out["A42_own"]["G3"] = bool(all(eq.values()))
        ctrl["G3_A43_differs"] = bool(not np.array_equal(r3["ce"], r1["ce"]))
        out["A42_own"]["pass"] = bool(out["A42_own"]["pass"] and out["A42_own"]["G3"])
    # G4: R's gate seeds differ, and their mean CE differs by < 0.01 nats at each depth
    g4s = {}
    for k in ("R42", "R43"):
        for d in (1, 2, 3):
            u0, u1 = f"{k}_d{d}_g0", f"{k}_d{d}_g1"
            if not (out[u0].get("present") and out[u1].get("present")):
                continue
            a0, a1 = e1_tokens(u0)["ce"], e1_tokens(u1)["ce"]
            v = e1_tokens(u0)["label"] >= 0
            gap = abs(float(a0[v].astype(np.float64).mean() - a1[v].astype(np.float64).mean()))
            g4s[f"{k}_d{d}"] = {"differ": bool(not np.array_equal(a0, a1)), "mean_gap": gap,
                                "pass": bool(not np.array_equal(a0, a1) and gap < 0.01)}
            for u_ in (u0, u1):
                out[u_]["pass"] = bool(out[u_]["pass"] and g4s[f"{k}_d{d}"]["pass"])
    return {"units": out, "controls": ctrl, "G4_gate_seeds": g4s,
            "controls_pass": bool(all(ctrl.values())),
            "all_pass": bool(all(v["pass"] for v in out.values()) and all(ctrl.values()) and len(g4s) == 6)}


def s5e1_load(m, r_seeds=(0, 1)):
    """One modality's targets on E1 (F-A5) in s5_load's form: target cells 1..195 of each block at their predicting
    positions (position p predicts label[p] = input p + 1), T = 1, every E1 row holding the modality. R's CE is the mean
    of gate seeds r_seeds; A's own CE and depth are Read-1's (equal to A42_own's by G3); R42's own depth (Read-1's real
    draw) is the comparator; bootstrap groups are E1's spatial groups."""
    P2 = P2mod()
    from eo.routing import stats as RS
    rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    r1 = {k: e1_tokens("read1:" + k) for k in ("A42", "A43", "R42")}
    im, lab = r1["A42"]["input_mod"], r1["A42"]["label"].astype(np.int64)
    starts = [P2.block_starts(im[r]) for r in range(len(rows))]
    kq = np.array([r for r in range(len(rows)) if m in starts[r]])
    st = np.array([starts[r][m] for r in kq])
    pidx = st[:, None] + np.arange(NC - 1)[None]

    def tg(arr):
        return np.take_along_axis(arr[kq], pidx, 1).astype(np.float64)[:, None, :]
    assert (np.take_along_axis(lab[kq], pidx, 1) >= 0).all()
    CE = {}
    for k in ("R42", "R43"):
        CE[k] = {d: np.mean([tg(e1_tokens(f"{k}_d{d}_g{g}")["ce"]) for g in r_seeds], 0) for d in (1, 2, 3)}
    for k in A_:
        CE[k] = {d: tg(e1_tokens(f"{k}_d{d}")["ce"]) for d in (1, 2, 3)}
        CE[k]["own"] = tg(r1[k]["ce"])
    codes = np.take_along_axis(lab[kq], st[:, None] + np.arange(NC)[None] - 1, 1) - OFFSET[m]
    assert codes.min() >= 0 and codes.max() < CB_SIZE[m]
    g = RS.eval_groups(rows)[kq]
    gu, gi = np.unique(g, return_inverse=True)
    return {"m": m, "T": 1, "Q": len(rows), "kq": kq, "Qk": len(kq), "CE": CE,
            "dep": {k: tg(r1[k]["depth"]) for k in ("A42", "A43", "R42")}, "codes": codes, "lrow": rows[kq],
            "groups": gi, "G": len(gu), "date_in_order": None, "unique_label_rows": int(len(np.unique(rows[kq])))}


def cmd_s5e1(a):
    """S4's gates and S5 on E1 (mor-features notes §R6, F-A5): S5G2 first (s5_core with its defaults reproduces
    s5_full.json's S2L2A; control: random groups change it), then the gates on every unit, then s5_core per modality,
    Q6 across features and the comparison with the time series. --gate-only: S5G2 alone (no E1 unit needed)."""
    from scipy.stats import spearmanr, binomtest
    t0 = time.time()
    LB = Labels()
    e1, _ = load_e1()
    th = thresholds(e1, LB)
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    doc = {"rule": "mor-features.md §R6 (F-A5): S4 and S5 on E1", "ran": time.strftime("%F %T")}
    ref = json.loads((OUT / "s5_full.json").read_text())["modalities"]["S2L2A"]
    D = s5_load("temporal", S4CAP, 1)
    r_ = s5_core(D, LB, th, shares, 5, S5_FEATS + BLOCK_FEATS)
    n, bad = tree_equal(ref, clean(r_))
    Dc = dict(D)
    Dc["groups"] = np.random.default_rng(7).integers(0, D["Qk"] // 3, D["Qk"] * D["T"])
    Dc["G"] = int(Dc["groups"].max()) + 1
    rc = s5_core(Dc, LB, th, shares, 5, ("water",))
    nc_, badc = tree_equal(ref["water"], clean(rc["water"]))
    doc["S5G2"] = {"leaves_compared": n, "n_mismatch": len(bad), "mismatches": bad[:20],
                   "control_random_groups_leaves": nc_, "control_mismatches": len(badc),
                   "pass": bool(n > 100 and not bad and len(badc) > 0)}
    print("S5G2", json.dumps({k: v for k, v in doc["S5G2"].items() if k != "mismatches"}), round(time.time() - t0),
          "s", flush=True)
    if a.gate_only or not doc["S5G2"]["pass"]:
        (OUT / ("s5_e1_gate.json" if a.gate_only else "s5_e1.json")).write_text(json.dumps(clean(doc), indent=1) + "\n")
        return 0 if doc["S5G2"]["pass"] else 1
    gates = s4e1_gates()
    doc["S4E1_gates"] = gates
    print("S4E1 gates", {u: v["pass"] for u, v in gates["units"].items()}, gates["controls"], flush=True)
    if not gates["all_pass"]:
        print("S4E1: a gate fails or a unit is missing; no read")
        (OUT / "s5_e1.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
        return 1
    res, ctx = {}, {}
    for m in E1_MODS:
        D = s5e1_load(m)
        ctx[MODS[m]] = {"rows": D["Qk"], "groups": D["G"], "unique_label_rows": D["unique_label_rows"],
                        "mean_CE": {k: {str(d): float(np.mean(D["CE"][k][d])) for d in (1, 2, 3, "own") if d in D["CE"][k]}
                                    for k in D["CE"]},
                        "own_shares": {k: [float((D["dep"][k] == d).mean()) for d in (1, 2, 3)] for k in D["dep"]}}
        res[MODS[m]] = s5_core(D, LB, th, shares, 4 + m, S5_FEATS + BLOCK_FEATS)
        print("S5e1", MODS[m], {f: (r["Q4"], r["Q5_g12"], r["Q5_g23"], r["C1_pass"], r["C4_fires"])
                                for f, r in res[MODS[m]].items()}, round(time.time() - t0), "s", flush=True)
    doc["context"] = ctx
    doc["modalities"] = res
    conf = json.loads((OUT / "s1_s3_s6.json").read_text())["S3_confirmation"]["cells"]
    sets = {"a_confirmed": [c["cell"] for c in conf if c.get("confirmed")],
            "b_all_readable": [f"{f}|{mn}" for mn, rr in res.items() for f in rr]}
    acr = {}
    for nm, cells_ in sets.items():
        pts = {}
        for a_ in A_:
            xs, ys, names = [], [], []
            for cell in cells_:
                f, mn = cell.split("|")
                r = res.get(mn, {}).get(f)
                if r is None:
                    continue
                st = r["stat"]
                xs.append(r["depth_shift"][f"{a_}-R"]["point"])
                ys.append(float(np.mean([r["contrasts"][f"g12|{mm}"][st] for mm in ("R42", "R43")])))
                names.append(cell)
            agree = int(sum(np.sign(x) == np.sign(y) for x, y in zip(xs, ys)))
            pts[a_] = {"cells": names, "depth_shift": xs, "g12_shift": ys, "n": len(xs), "sign_agree": agree,
                       "spearman": float(spearmanr(xs, ys)[0]) if len(xs) > 2 else None,
                       "sign_test_p": float(binomtest(agree, len(xs), 0.5, alternative="greater").pvalue) if xs else None}
        pts["tracks"] = bool(all(pts[a_]["spearman"] is not None and pts[a_]["spearman"] > 0
                                 and pts[a_]["sign_test_p"] < 0.05 for a_ in A_))
        acr[nm] = pts
    doc["Q6_across_features"] = acr
    ts = json.loads((OUT / "s5_full.json").read_text())["modalities"]
    cons = {}
    for mn, rr in res.items():
        for f, r in rr.items():
            t = ts.get(mn, {}).get(f)
            if t is None:
                continue
            ks = ("Q4", "Q5_g12", "Q5_g23")
            cons[f"{f}|{mn}"] = {"e1": [r[k] for k in ks], "ts": [t[k] for k in ks],
                                 "consistent": bool(all(r[k] == t[k] for k in ks))}
    doc["vs_time_series"] = cons
    doc["seconds"] = round(time.time() - t0)
    (OUT / "s5_e1.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("s5e1 done", doc["seconds"], "s; across features",
          {nm: {k: (v["spearman"], v["sign_test_p"]) for k, v in p_.items() if isinstance(v, dict)} for nm, p_ in acr.items()})
    return 0


def cmd_s5dates(a):
    """Post hoc, descriptive (written after S5's numbers, 2026-12-20 17:15 CET by `date`): A's own depth contrast of each
    feature at each date of the dynamic modalities (target frame, S4's capture at 3300), beside R's CE2 contrast at
    that date (T9). Does depth move with history as difficulty does? Across (feature, modality) cells: the Spearman
    between the change from date 0 to date 3 in the CE2 contrast and in the depth contrast, per seed."""
    P2 = P2mod()
    from scipy.stats import spearmanr
    t0 = time.time()
    LB = Labels()
    e1, _ = load_e1()
    th = thresholds(e1, LB)
    s5 = json.loads((OUT / "s5_full.json").read_text())
    doc = {"note": "post hoc, descriptive; written after S5's numbers (notes §R3)", "ran": time.strftime("%F %T")}
    pts = {k: ([], [], []) for k in A_}
    for m in (1, 2, 5):
        D = s5_load("temporal", S4CAP, m)
        T, Qk, kq = D["T"], D["Qk"], D["kq"]
        Bl = Blocks(m, {}, D["codes"], D["lrow"], np.repeat(np.arange(Qk), T), np.tile(np.arange(T), Qk),
                    np.repeat(kq, T))
        labs, _, _ = features(Bl, LB, th)
        unit = np.repeat(np.arange(Qk), T)
        dates = np.tile(np.arange(T), Qk)
        W = P2.boot_w(Qk, seed=SEED)
        res = {"_all_mean_depth": {k: [float(D["dep"][k][:, t].mean()) for t in range(T)] for k in A_}}
        for feat in S5_FEATS:
            pl = np.full((Qk * T, NC), -1, np.int8)
            pl[:, :NC - 1] = labs[feat][:, 1:]
            if (pl == 1).sum() < 200:
                continue
            r = {"depth": {}, "depth_ci": {}}
            for k in A_:
                V = np.zeros((Qk * T, NC))
                V[:, :NC - 1] = D["dep"][k].reshape(-1, NC - 1)
                r["depth"][k], r["depth_ci"][k] = [], []
                for t in range(T):
                    rows = dates == t
                    x = P2.stats_depth(V[rows], pl[rows], unit[rows], Qk, W)
                    r["depth"][k].append(float(x["within"]))
                    r["depth_ci"][k].append(P2.ci(x["within_b"]))
            bd = s5["modalities"][MODS[m]][feat]["Q4_by_date"]
            r["CE2"] = [float(np.mean([bd[str(t)][f"CE2|{mm}"]["within"] for mm in ("R42", "R43")])) for t in range(T)]
            for k in A_:
                pts[k][0].append(r["CE2"][-1] - r["CE2"][0])
                pts[k][1].append(r["depth"][k][-1] - r["depth"][k][0])
                pts[k][2].append(f"{feat}|{MODS[m]}")
            res[feat] = r
        doc[MODS[m]] = res
        print("s5dates", MODS[m], round(time.time() - t0), "s", flush=True)
    doc["change_0_to_3"] = {k: {"cells": v[2], "dCE2": v[0], "ddepth": v[1], "spearman": float(spearmanr(v[0], v[1])[0]),
                                "n": len(v[0])} for k, v in pts.items()}
    (OUT / "s5_dates.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("s5dates done", {k: round(v["spearman"], 3) for k, v in doc["change_0_to_3"].items()})
    return 0


def cmd_tables(a):
    """Markdown tables for the notes, generated from the stored JSONs only (features/tables.md)."""
    d = json.loads((OUT / "s1_s3_s6.json").read_text())
    rb = json.loads((OUT / "robust.json").read_text())
    s5 = json.loads((OUT / "s5_ts2.json").read_text())
    L = []

    def pp(x, k="point", nd=2):
        return f"{x['A42-R'][k]:+.{nd}f} / {x['A43-R'][k]:+.{nd}f}"

    def ci2(x):
        return " ; ".join(f"[{x[f'{a}-R']['ci'][0]:+.2f}, {x[f'{a}-R']['ci'][1]:+.2f}]" for a in A_)
    L.append("### T1. Confirmation (S3, F-A1/F-A2): primary statistic, A42 − R / A43 − R, in passes\n")
    L.append("| cell | stat | E1 (selection) | time series, 502 locations | 95% CI (A42 ; A43) | Holm | transplant null sd | confirmed |")
    L.append("|---|---|---|---|---|---|---|---|")
    pn = rb["F_A2_permutation_null_temporal"]
    for r in d["S3_confirmation"]["cells"]:
        if not r["readable"]:
            L.append(f"| {r['cell'].replace('|', chr(92) + '|')} | – | – | not readable (no block with ≥ 98 equal codes) | – | – | – | not testable |")
            continue
        q = pn[r["cell"]]
        L.append(f"| {r['cell'].replace('|', chr(92) + '|')} | {r['stat']} | {r['e1_points'][0]:+.2f} / {r['e1_points'][1]:+.2f} | "
                 f"{r['ts_points'][0]:+.2f} / {r['ts_points'][1]:+.2f} | "
                 f"[{r['ts_ci'][0][0]:+.2f}, {r['ts_ci'][0][1]:+.2f}] ; [{r['ts_ci'][1][0]:+.2f}, {r['ts_ci'][1][1]:+.2f}] | "
                 f"p {r['p']:.4f} ≤ {r['holm_threshold']:.4f} | {q['null_sd'][0]:.3f} / {q['null_sd'][1]:.3f}, p {q['p_one_sided_both']:.4f} | "
                 f"{'yes' if r['confirmed'] else 'no'} |")
    L.append("\n### T2. Cell or image (Q2), code or context (Q3), on the time series (502 locations)\n")
    L.append("| cell | Δ_within | between slope | Δ_pool | within-code (coverage) | Q2 | Q3 | own, cell level (per SD) | own, image level (per SD) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    regkey = {"water": "water", "trees": "trees", "veg": "veg_other", "built": "built", "shadow": "shadow",
              "rare": "logfreq", "homog": "hetero", "cloud": "cloud", "uniform": "top_share"}
    T = d["TS"]["read"]
    for feat, m in PRIMARY + [("veg", 1), ("veg", 5), ("cloud", 1)]:
        e = T.get(MODS[m], {}).get(feat)
        if e is None:
            continue

        def st(x):
            return pp(x) + ("*" if x["pass"] else "")
        pc = T[MODS[m]]["S2_partial_cell"].get(regkey[feat])
        pi = T[MODS[m]]["S2_partial_image"].get(regkey[feat])
        L.append(f"| {feat}\\|{MODS[m]} | {st(e['within']) if feat != 'uniform' else '–'} | "
                 f"{st(e['between']) if 'between' in e else '–'} | {st(e['pool'])} | "
                 f"{st(e['within_code'])} ({e['within_code_coverage']:.2f}) | {e.get('Q2', 'block')} | {e['Q3']} | "
                 f"{(regkey[feat] + ' ' + st(pc)) if pc else '–'} | {(regkey[feat] + ' ' + st(pi)) if pi else '–'} |")
    L.append("\n\\* the pair rule passes. Rare: the within-code contrast is empty by definition (rarity is a property of the code), so Q3 = code is a tautology there; its own effect is read on log10 train frequency (frequent → positive). Homogeneous: own effect read on heterogeneity (continuous).\n")
    L.append("### T3. What a code table explains (S2, descriptive): share of the time-mean depth's variance\n")
    L.append("| data | modality | between blocks A42 / A43 | code table, cross-fitted, A42 / A43 | block + code A42 / A43 | R42 code table |")
    L.append("|---|---|---|---|---|---|")
    for ds, D in (("E1", d["E1"]), ("time series", T)):
        for m, e in D.items():
            v = e["S2_variance"]
            L.append(f"| {ds} | {m} | {v['A42']['between_block_share']:.2f} / {v['A43']['between_block_share']:.2f} | "
                     f"{v['A42']['code_table_r2_crossfit']:.2f} / {v['A43']['code_table_r2_crossfit']:.2f} | "
                     f"{v['A42']['block_plus_code_r2']:.2f} / {v['A43']['block_plus_code_r2']:.2f} | "
                     f"{v['R42']['code_table_r2_crossfit']:+.2f} |")
    L.append("\n### T4. Difficulty, gain, depth and value on temporal_S2L2A (S5; target frame, R = mean of gate seeds 0, 1)\n")
    L.append("| feature | targets | CE2 (R42 / R43) | Q4 | g12 (R42 / R43) | g23 (R42 / R43) | Q5 | depth A − R (A42 / A43) | ρ(depth, CE2) within the feature | headroom per S2L2A target A42 / A43 (bar 0.002) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for f, r in s5["features"].items():
        c = r["contrasts"]

        def g(k):
            return f"{c[k + '|R42']['within']:+.3f} / {c[k + '|R43']['within']:+.3f}"
        q5 = ", ".join(x for x in (("g12 " + r["Q5_g12"]) if r["Q5_g12"] != "neither" else "",
                                   ("g23 " + r["Q5_g23"]) if r["Q5_g23"] != "neither" else "") if x) or "neither"
        ds_ = r["depth_shift_within"]
        q6 = r["Q6_within_feature"]["CE2"]
        L.append(f"| {f} | {r['n_feature_targets']} | {g('CE2')} | {r['Q4']} | {g('g12')} | {g('g23')} | {q5} | "
                 f"{pp(ds_)}{'*' if ds_['pass'] else ''} | {pp(q6, nd=3)}{'*' if q6['pass'] else ''} | "
                 f"{r['Q7_value']['A42']['headroom']:.4f} / {r['Q7_value']['A43']['headroom']:.4f} |")
    q = s5["Q6_across_features_S2L2A"]
    L.append(f"\nAcross the {q['A42']['n']} S2L2A features: Spearman(depth shift, g12 shift) = {q['A42']['spearman']:+.2f} (A42), "
             f"{q['A43']['spearman']:+.2f} (A43); signs agree in {q['A42']['sign_agree']} and {q['A43']['sign_agree']} of "
             f"{q['A42']['n']} (sign test p {q['A42']['sign_test_p']:.3f}, {q['A43']['sign_test_p']:.3f}). Tracks: {q['tracks']}.\n")
    L.append("### T5. When it appears (S6, E1, primary statistic per window; * the pair rule passes)\n")
    L.append("| cell | early 330–990 | plateau 990–2970 | late 1980–3300 | anneal 2970–3300 | settled |")
    L.append("|---|---|---|---|---|---|")
    for cell, c in d["S6_time_course"].items():
        L.append(f"| {cell.replace('|', chr(92) + '|')} | " + " | ".join(pp(c[w]) + ("*" if c[w]["pass"] else "") for w in WINDOWS)
                 + f" | {'yes' if c['settled'] else 'no'} |")
    L.append("\n### T6. Kit sets (descriptive): the primary statistic with less in context, 502 locations\n")
    L.append("| set | modality | " + " | ".join(("water", "trees", "veg", "built", "shadow", "rare", "homog", "cloud")) + " |")
    L.append("|---|---|" + "---|" * 8)
    for sset, K in rb["kits_descriptive"].items():
        for m, e in K["read"].items():
            L.append(f"| {sset} | {m} | " + " | ".join(
                (pp(e[f]["within"]) + ("*" if e[f]["within"]["pass"] else "")) if f in e else "–"
                for f in ("water", "trees", "veg", "built", "shadow", "rare", "homog", "cloud")) + " |")
    ctl = []
    for ds, D in (("E1", d["E1"]), ("time series", T)):
        for m, e in D.items():
            c = e["controls"]
            bad = [f"{f} {k}" for f, v in c["C1"].items() for k, x in v.items() if x]
            bad2 = [f for f, v in c["C2"].items() if not (v["fires"] and v.get("regression_recovers", True))]
            ctl.append(f"| {ds} | {m} | {'pass' if c['C1_pass'] else 'fires: ' + ', '.join(bad)} | "
                       f"{'pass' if c['C2_pass'] else 'misses: ' + ', '.join(bad2)} |")
    L.append("\n### T7. Controls (S1–S3)\n")
    L.append("| data | modality | C1 transplant (nothing may pass) | C2 planted +0.3 (must fire, regression must recover) |")
    L.append("|---|---|---|---|")
    L += ctl
    if (OUT / "s5_full.json").exists():
        L += s5_full_tables(json.loads((OUT / "s5_full.json").read_text()), pp)
    if (OUT / "s5_dates.json").exists():
        sd = json.loads((OUT / "s5_dates.json").read_text())
        L.append("\n### T11. Depth by date (post hoc, descriptive; S4 at 3300, target frame): the feature's CE2 contrast "
                 "(mean of R42, R43) and A's own depth contrast at dates 0 / 1 / 2 / 3\n")
        L.append("| modality | feature | CE2 contrast | A42 depth contrast | A43 depth contrast |")
        L.append("|---|---|---|---|---|")
        for mn in ("S2L2A", "S1GRD", "NDVI"):
            for f, r in sd[mn].items():
                if f.startswith("_"):
                    continue
                L.append(f"| {mn} | {f} | " + " / ".join(f"{x:+.2f}" for x in r["CE2"]) + " | " +
                         " | ".join(" / ".join(f"{x:+.2f}" for x in r["depth"][k]) for k in A_) + " |")
            L.append(f"| {mn} | (all targets: mean depth) | – | " + " | ".join(
                " / ".join(f"{x:.2f}" for x in sd[mn]["_all_mean_depth"][k]) for k in A_) + " |")
        ch = sd["change_0_to_3"]
        L.append(f"\nAcross the {ch['A42']['n']} cells, Spearman(change in CE2 contrast, change in depth contrast) from "
                 f"date 0 to date 3 = {ch['A42']['spearman']:+.2f} (A42), {ch['A43']['spearman']:+.2f} (A43).\n")
    if (OUT / "s3b.json").exists():
        L += s3b_tables(json.loads((OUT / "s3b.json").read_text()), d)
    if (OUT / "s5_e1.json").exists():
        se = json.loads((OUT / "s5_e1.json").read_text())
        if "modalities" in se:
            L += s5_e1_tables(se, pp)
    if (OUT / "freq" / "tables_freq.md").exists():          # T19-T21, written by mor_p3_freq.py read (F-A6)
        L.append("\n" + (OUT / "freq" / "tables_freq.md").read_text().rstrip("\n"))
    if (OUT / "swap" / "tables_swap.md").exists():          # T22-T23, written by mor_p3_swap.py read (F-A7)
        L.append("\n" + (OUT / "swap" / "tables_swap.md").read_text().rstrip("\n"))
    if (OUT / "value" / "tables_value.md").exists():        # T24-T25, written by mor_p3_value.py read (F-A8)
        L.append("\n" + (OUT / "value" / "tables_value.md").read_text().rstrip("\n"))
    if (OUT / "kappa" / "tables_kappa.md").exists():        # T26, written by mor_p3_kappa.py read (F-A9)
        L.append("\n" + (OUT / "kappa" / "tables_kappa.md").read_text().rstrip("\n"))
    if (OUT / "swap" / "s990" / "tables_swap_s990.md").exists():   # T27, mor_p3_swap.py read --save 990 (F-A9)
        L.append("\n" + (OUT / "swap" / "s990" / "tables_swap_s990.md").read_text().rstrip("\n"))
    if (OUT / "s8" / "s8.md").exists():                       # T28-T30, mor_p3_s8.py build (S8, F-A10)
        L.append("\n" + (OUT / "s8" / "s8.md").read_text().rstrip("\n"))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("tables ->", OUT / "tables.md")
    return 0


def s5_full_tables(s, pp):
    """T8-T10 (S5 on the full temporal set, F-A3) from s5_full.json."""
    L = ["\n### T8. Difficulty, gain, depth and value on the full temporal set (S5, F-A3; S4's capture at 3300; "
         "target frame; R = mean of gate seeds 0, 1; 502 locations)\n",
         "Contrasts are the feature's targets minus the other targets of the same block (within), or of other blocks "
         "(pool, for uniform). * the pair rule passes (depth: A − simulated R on both seeds, same sign; ρ: the same "
         "for the block Spearman within the feature). Controls: C1 transplant (no rule may fire), C3 shuffled "
         "(Q6 may not pass), C4 planted g12 +0.05 (must fire), C6 equal costs (headroom 0).\n",
         "| modality | feature | stat | targets (blocks) | CE2 R42 / R43 | Q4 | g12 R42 / R43 | g23 R42 / R43 | Q5 | "
         "depth A − R (A42 / A43) | ρ(depth, CE2) | ρ(depth, g12) | headroom per target A42 / A43 | controls |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    conf = set(s["Q6_across_features"]["a_confirmed"]["A42"]["cells"])
    for mn, F in s["modalities"].items():
        for f, r in F.items():
            st, c = r["stat"], r["contrasts"]

            def g(k):
                return f"{c[k + '|R42'][st]:+.3f} / {c[k + '|R43'][st]:+.3f}"
            q5 = ", ".join(x for x in (("g12 " + r["Q5_g12"]) if r["Q5_g12"] != "neither" else "",
                                       ("g23 " + r["Q5_g23"]) if r["Q5_g23"] != "neither" else "") if x) or "neither"
            ds_, qa, qb = r["depth_shift"], r["Q6_within_feature"]["CE2"], r["Q6_within_feature"]["g12"]
            ctl = [("C1" if r["C1_pass"] else "C1 FIRES " + ",".join(k for k, v in r["C1_transplant"].items()
                                                                       if v != "neither")),
                   "C3" if (qa["C3_pass"] and qb["C3_pass"]) else "C3 FAILS",
                   "C4" if r["C4_fires"] else "C4 MISSES", "C6" if r["C6_pass"] else "C6 FAILS"]
            hv = r["Q7_value"]
            cell = f"{f}|{mn}"
            L.append(f"| {mn} | {f}{' (confirmed)' if cell in conf else ''} | {st} | {r['n_feature_targets']} "
                     f"({r['n_feature_blocks']}) | {g('CE2')} | {r['Q4']} | {g('g12')} | {g('g23')} | {q5} | "
                     f"{pp(ds_)}{'*' if ds_['pass'] else ''} | {pp(qa, nd=3)}{'*' if qa['pass'] else ''} | "
                     f"{pp(qb, nd=3)}{'*' if qb['pass'] else ''} | {hv['A42']['headroom']:.4f} / {hv['A43']['headroom']:.4f}"
                     f"{' (worth it)' if (hv['A42']['worth_pursuing'] or hv['A43']['worth_pursuing']) else ''} | "
                     f"{' '.join(ctl)} |")
    for nm, lab in (("a_confirmed", "(a) the cells confirmed in S3, primary"),
                    ("b_all_readable", "(b) every readable cell, descriptive")):
        q = s["Q6_across_features"][nm]
        L.append(f"\nAcross features, {lab}: Spearman(depth shift, g12 shift) = {q['A42']['spearman']:+.2f} (A42), "
                 f"{q['A43']['spearman']:+.2f} (A43) over {q['A42']['n']} cells; signs agree in {q['A42']['sign_agree']} "
                 f"and {q['A43']['sign_agree']} (sign test p {q['A42']['sign_test_p']:.3f}, {q['A43']['sign_test_p']:.3f}). "
                 f"Tracks: {q['tracks']}.")
    L.append("\n### T9. By date (descriptive): CE2 and g12 contrasts at each date, mean of R42 and R43\n")
    L.append("| modality | feature | CE2 at dates 0 / 1 / 2 / 3 | g12 at dates 0 / 1 / 2 / 3 |")
    L.append("|---|---|---|---|")
    for mn, F in s["modalities"].items():
        for f, r in F.items():
            if "Q4_by_date" not in r or r["stat"] != "within":
                continue
            bd = r["Q4_by_date"]

            def row(k):
                return " / ".join(f"{np.mean([bd[str(t)][f'{k}|{m}']['within'] for m in ('R42', 'R43')]):+.2f}"
                                  for t in range(4))
            L.append(f"| {mn} | {f} | {row('CE2')} | {row('g12')} |")
    L.append("\n### T10. Context per modality (S4, 502 locations, targets 1..195): mean CE at forced depth, and A's own depth shares\n")
    L.append("| modality | R42 CE1 / CE2 / CE3 | R43 CE1 / CE2 / CE3 | A42 CE1 / CE2 / CE3 / own | A43 CE1 / CE2 / CE3 / own | A42 shares d1/d2/d3 | A43 shares |")
    L.append("|---|---|---|---|---|---|---|")
    for mn, cx in s["context"].items():
        mc = cx["mean_CE"]

        def ce(k, keys):
            return " / ".join(f"{mc[k][d]:.3f}" for d in keys)
        L.append(f"| {mn} | {ce('R42', '123')} | {ce('R43', '123')} | {ce('A42', ['1', '2', '3', 'own'])} | "
                 f"{ce('A43', ['1', '2', '3', 'own'])} | " + " / ".join(f"{x:.2f}" for x in cx["A_own_shares"]["A42"])
                 + " | " + " / ".join(f"{x:.2f}" for x in cx["A_own_shares"]["A43"]) + " |")
    return L


def s5_e1_tables(s, pp):
    """T17-T18 (S4 and S5 on E1, F-A5) from s5_e1.json."""
    g = s["S4E1_gates"]
    L = ["\n### T17. Difficulty, gain, depth and value on E1 (S5, F-A5; forced-depth E1 at 3300 through eval_checkpoint.py; "
         "target frame; R = mean of gate seeds 0, 1; 4,416 rows; bootstrap over E1's spatial groups)\n",
         f"Gates: S5G2 {'passes' if s['S5G2']['pass'] else 'FAILS'} ({s['S5G2']['leaves_compared']} leaves; random groups "
         f"change {s['S5G2']['control_mismatches']}); S4's units {sum(v['pass'] for v in g['units'].values())} of "
         f"{len(g['units'])} pass G1, G2, G4, G6 (A42_own also G3, exact); controls {'pass' if g['controls_pass'] else 'FAIL'}; "
         "R's gate-seed gaps " + ", ".join(f"{k} {v['mean_gap']:.1e}" for k, v in g["G4_gate_seeds"].items()) + ".\n",
         "Contrasts are the feature's targets minus the other targets of the same block (within), or of other blocks "
         "(pool, for uniform). * the pair rule passes (depth: A − R42's own E1 draw on both seeds, same sign; ρ: the same "
         "for the block Spearman within the feature). Controls as T8. Last column: the time series' Q4 / Q5 verdicts "
         "(T8), and whether all three agree.\n",
         "| modality | feature | stat | targets (blocks) | CE2 R42 / R43 | Q4 | g12 R42 / R43 | g23 R42 / R43 | Q5 | "
         "depth A − R (A42 / A43) | ρ(depth, CE2) | ρ(depth, g12) | headroom per target A42 / A43 | controls | time series |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    conf = set(s["Q6_across_features"]["a_confirmed"]["A42"]["cells"])
    vt = s.get("vs_time_series", {})
    undef_cells = []
    for mn, F in s["modalities"].items():
        for f, r in F.items():
            st, c = r["stat"], r["contrasts"]
            # an interval is undefined (NaN) where some bootstrap draws hold none of the cell's blocks (2026-12-21,
            # notes §R7): its interval-based verdicts are then not read, rather than printed as "neither" or a miss
            undef = any(x != x for x in c["CE2|R42"][f"{st}_ci"] + c["CE2|R43"][f"{st}_ci"])
            dag = "†" if undef else ""

            def g_(k):
                return f"{c[k + '|R42'][st]:+.3f} / {c[k + '|R43'][st]:+.3f}"
            q5 = ", ".join(x for x in (("g12 " + r["Q5_g12"]) if r["Q5_g12"] != "neither" else "",
                                       ("g23 " + r["Q5_g23"]) if r["Q5_g23"] != "neither" else "") if x) or "neither"
            ds_, qa, qb = r["depth_shift"], r["Q6_within_feature"]["CE2"], r["Q6_within_feature"]["g12"]
            # with an undefined interval a control can still be seen to fire, but not to pass
            ctl = [(("C1 n/a†" if undef else "C1") if r["C1_pass"] else
                    "C1 FIRES " + ",".join(k for k, v in r["C1_transplant"].items() if v != "neither")),
                   ("C3 n/a†" if undef else "C3") if (qa["C3_pass"] and qb["C3_pass"]) else "C3 FAILS",
                   "C4 n/a†" if undef else ("C4" if r["C4_fires"] else "C4 MISSES"),
                   "C6" if r["C6_pass"] else "C6 FAILS"]
            hv = r["Q7_value"]
            cell = f"{f}|{mn}"
            if undef:
                undef_cells.append(cell)
            t = vt.get(cell)
            tcol = "—" if t is None else (f"{t['ts'][0]}; g12 {t['ts'][1]}, g23 {t['ts'][2]}"
                                          f"{' (consistent)' if t['consistent'] else ''}")
            L.append(f"| {mn} | {f}{' (confirmed)' if cell in conf else ''} | {st} | {r['n_feature_targets']} "
                     f"({r['n_feature_blocks']}) | {g_('CE2')} | {'n/a†' if undef else r['Q4']} | {g_('g12')} | "
                     f"{g_('g23')} | {'n/a†' if undef else q5} | "
                     f"{pp(ds_)}{dag or ('*' if ds_['pass'] else '')} | {pp(qa, nd=3)}{dag or ('*' if qa['pass'] else '')} | "
                     f"{pp(qb, nd=3)}{dag or ('*' if qb['pass'] else '')} | {hv['A42']['headroom']:.4f} / {hv['A43']['headroom']:.4f}"
                     f"{' (worth it)' if (hv['A42']['worth_pursuing'] or hv['A43']['worth_pursuing']) else ''} | "
                     f"{' '.join(ctl)} | {tcol} |")
    if undef_cells:
        L.append(f"\n† Interval undefined: some bootstrap draws hold none of the cell's blocks ({', '.join(undef_cells)}; "
                 "E1's spatial groups, see notes §R7), so its percentile interval is NaN. The cell's interval-based "
                 "verdicts (Q4, Q5, the pair rule, and C1, C3 and C4 unless they fire) are not read; its point "
                 "estimates and its headroom (row bootstrap) stand.")
    for nm, lab in (("a_confirmed", "(a) the cells confirmed in S3, primary"),
                    ("b_all_readable", "(b) every readable cell, descriptive")):
        q = s["Q6_across_features"][nm]

        def sp_(k):
            return "n/a" if q[k]["spearman"] is None else f"{q[k]['spearman']:+.2f}"
        L.append(f"\nAcross features on E1, {lab}: Spearman(depth shift, g12 shift) = {sp_('A42')} (A42), "
                 f"{sp_('A43')} (A43) over {q['A42']['n']} cells; signs agree in {q['A42']['sign_agree']} "
                 f"and {q['A43']['sign_agree']} (sign test p {q['A42']['sign_test_p']:.3f}, {q['A43']['sign_test_p']:.3f}). "
                 f"Tracks: {q['tracks']}.")
    vt_r = {k: v for k, v in vt.items() if k not in undef_cells}
    nc = sum(v["consistent"] for v in vt_r.values())
    agree = [sum(v["e1"][i] == v["ts"][i] for v in vt_r.values()) for i in range(3)]
    L.append(f"\nAgainst the time series (descriptive): {nc} of {len(vt_r)} cells read on both sets have the same Q4, "
             f"Q5 g12 and Q5 g23 verdicts (Q4 alone {agree[0]}, g12 {agree[1]}, g23 {agree[2]})"
             + (f"; {', '.join(k for k in vt if k in undef_cells)} left out (†)." if len(vt_r) < len(vt) else "."))
    L.append("\n### T18. Context per modality on E1 (targets 1..195): mean CE at forced depth, and each run's own depth shares\n")
    L.append("| modality | rows (groups) | R42 CE1 / CE2 / CE3 | R43 CE1 / CE2 / CE3 | A42 CE1 / CE2 / CE3 / own | "
             "A43 CE1 / CE2 / CE3 / own | A42 shares d1/d2/d3 | A43 shares | R42 shares |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for mn, cx in s["context"].items():
        mc = cx["mean_CE"]

        def ce(k, keys):
            return " / ".join(f"{mc[k][d]:.3f}" for d in keys)
        sh = cx["own_shares"]
        L.append(f"| {mn} | {cx['rows']} ({cx['groups']}) | {ce('R42', '123')} | {ce('R43', '123')} | "
                 f"{ce('A42', ['1', '2', '3', 'own'])} | {ce('A43', ['1', '2', '3', 'own'])} | "
                 + " | ".join(" / ".join(f"{x:.2f}" for x in sh[k]) for k in ("A42", "A43", "R42")) + " |")
    return L


def cmd_figures(a):
    """Three figures from the stored JSONs: the confirmation, depth against difficulty and gain, the code table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads((OUT / "s1_s3_s6.json").read_text())
    s5 = json.loads((OUT / "s5_ts2.json").read_text())
    C1, C2, TX, TX2, GR = "#257de0", "#f47230", "#191919", "#666666", "#bdbdbd"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GR, "axes.labelcolor": TX, "xtick.color": TX2,
                         "ytick.color": TX2, "axes.spines.top": False, "axes.spines.right": False})
    name = {"water": "water", "trees": "trees", "uniform": "uniform block", "shadow": "shadow", "rare": "rare code",
            "homog": "homogeneous", "built": "built", "veg": "vegetation", "cloud": "cloud"}
    # ---- A: confirmation
    rows = [r for r in d["S3_confirmation"]["cells"] if r["readable"]]
    rows = sorted(rows, key=lambda r: np.mean(r["ts_points"]))
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for i, r in enumerate(rows):
        for k, (col, dy) in enumerate(((C1, 0.14), (C2, -0.14))):
            lo, hi = r["ts_ci"][k]
            ax.plot([lo, hi], [i + dy] * 2, color=col, lw=1.5, solid_capstyle="round")
            ax.plot(r["ts_points"][k], i + dy, "o", color=col, ms=6.5, mec="white", mew=1.2, zorder=3)
            ax.plot(r["e1_points"][k], i + dy, "o", ms=6.5, mfc="white", mec=col, mew=1.3, zorder=2)
    ax.axvline(0, color=TX2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{name[r['cell'].split('|')[0]]} · {r['cell'].split('|')[1]}" for r in rows], color=TX)
    ax.set_xlabel("depth shift against the random router (passes; learned − R)")
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C1, marker="o", lw=1.5, mec="white", label="A42 − R"),
         Line2D([], [], color=C2, marker="o", lw=1.5, mec="white", label="A43 − R"),
         Line2D([], [], color=TX2, marker="o", lw=0, label="new locations (time series, 95% CI)"),
         Line2D([], [], color=TX2, marker="o", lw=0, mfc="white", label="E1, where the features were chosen")]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=8.5)
    fig.suptitle("Every selected feature moves depth the same way on new locations",
                 x=0.02, ha="left", fontsize=11.5, color=TX, fontweight="bold")
    ax.set_title(f"{sum(r['confirmed'] for r in rows)} of {len(rows)} readable cells confirmed on both seeds "
                 f"(pair rule, Holm, transplant null)\n{d['TS']['locations_kept_not_in_E1']} time-series locations, "
                 f"none of them in E1", loc="left", fontsize=9, color=TX2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_confirmation.png", dpi=180)
    plt.close(fig)
    # ---- B: depth against difficulty and gain (S2L2A, temporal_S2L2A, checkpoint 3300)
    F = s5["features"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, key, xl in ((axs[0], "CE2", "harder than other cells → (CE at depth 2, nats; random-router bodies)"),
                        (axs[1], "g12", "gains more from a second pass → (CE1 − CE2, nats)")):
        for f, r in F.items():
            x = np.mean([r["contrasts"][f"{key}|{m}"]["within"] for m in ("R42", "R43")])
            ys = [r["depth_shift_within"][f"{a_}-R"]["point"] for a_ in A_]
            ax.plot([x, x], ys, color=GR, lw=1, zorder=1)
            ax.plot(x, ys[0], "o", color=C1, ms=6.5, mec="white", mew=1.2, zorder=3)
            ax.plot(x, ys[1], "o", color=C2, ms=6.5, mec="white", mew=1.2, zorder=3)
            off = {("CE2", "built"): (6, -14), ("CE2", "vegetation"): (-62, 6), ("CE2", "rare code"): (-66, -18),
                   ("CE2", "cloud"): (6, 2), ("g12", "rare code"): (-24, -16), ("g12", "trees"): (6, 4),
                   ("g12", "cloud"): (6, 2)}.get((key, name[f]), (4, 5))
            ax.annotate(name[f], (x, max(ys)), xytext=off, textcoords="offset points", fontsize=8.5, color=TX,
                        arrowprops=dict(arrowstyle="-", color=GR, lw=0.7, shrinkA=0, shrinkB=3)
                        if abs(off[0]) > 30 or off[1] < -10 else None)
        ax.axhline(0, color=TX2, lw=1)
        ax.axvline(0, color=TX2, lw=1)
        ax.set_xlabel(xl, fontsize=9)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("depth shift, learned − R (passes)")
    axs[1].legend(handles=h[:2], loc="lower right", frameon=False, fontsize=8.5)
    q = s5["Q6_across_features_S2L2A"]
    fig.suptitle("In S2L2A, depth follows neither difficulty nor the gain from depth", x=0.02, ha="left",
                 fontsize=11.5, color=TX, fontweight="bold")
    fig.text(0.02, 0.905, f"Feature cells against other cells of the same image, temporal_S2L2A, checkpoint 3300. "
             f"Across features, Spearman(depth shift, gain) = {q['A42']['spearman']:+.2f} (A42), "
             f"{q['A43']['spearman']:+.2f} (A43)", fontsize=8.5, color=TX2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_depth_vs_difficulty_gain.png", dpi=180)
    plt.close(fig)
    # ---- C: code table
    T = d["TS"]["read"]
    mods = [m for m in ("S2L2A", "S1GRD", "NDVI", "DEM", "LULC") if m in T]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(mods))
    for k, (run, col, dy) in enumerate((("A42", C1, -0.18), ("A43", C2, 0.18))):
        v = [T[m]["S2_variance"][run]["code_table_r2_crossfit"] for m in mods]
        ax.barh(y + dy, v, height=0.34, color=col, label=run)
        for yi, vi in zip(y + dy, v):
            ax.text(vi + 0.01, yi, f"{vi:.2f}", va="center", fontsize=8.5, color=TX)
    vr = [T[m]["S2_variance"]["R42"]["code_table_r2_crossfit"] for m in mods]
    ax.plot(np.maximum(vr, 0), y, "|", color=TX, ms=12, mew=1.6, label="R42 (content-blind)")
    ax.set_yticks(y)
    ax.set_yticklabels(mods, color=TX)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("share of the depth variance a code → depth table explains (cross-fitted)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("The learned router is mostly a table from token code to depth", x=0.02,
                 ha="left", fontsize=11.5, color=TX, fontweight="bold")
    ax.set_title("within each modality; time-series locations, time means of 990, 1980 and 3300", loc="left",
                 fontsize=9, color=TX2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_code_table.png", dpi=180)
    plt.close(fig)
    if (OUT / "s5_full.json").exists():
        fig_s5_full(json.loads((OUT / "s5_full.json").read_text()), plt, name, h, (C1, C2, TX, TX2, GR))
    if (OUT / "s5_e1.json").exists() and "modalities" in json.loads((OUT / "s5_e1.json").read_text()):
        fig_s5_full(json.loads((OUT / "s5_e1.json").read_text()), plt, name, h, (C1, C2, TX, TX2, GR),
                    fname="fig_s5_e1.png", desc="E1, 4,416 held-out val rows, checkpoint 3300 (R: R42's own draw)")
    if (OUT / "s3b.json").exists():
        fig_s3b(d, json.loads((OUT / "s3b.json").read_text()), plt, name, (C1, C2, TX, TX2, GR))
    print("figures ->", OUT)
    return 0


def fig_s5_full(s, plt, name, h, cols, fname="fig_s5_full.png",
                desc="Full time-series set, 502 locations, checkpoint 3300"):
    """D: depth shift against difficulty and gain, every readable feature x modality cell of the full set (S5, F-A3);
    the confirmed cells drawn and numbered (key on the right), the others as small grey points. E1 (F-A5) draws the
    same from s5_e1.json with fname and desc; a confirmed cell not readable on the set is left out."""
    C1, C2, TX, TX2, GR = cols
    conf = s["Q6_across_features"]["a_confirmed"]["A42"]["cells"]
    rows = []
    for cell in conf:
        f, mn = cell.split("|")
        r = s["modalities"].get(mn, {}).get(f)
        if r is not None:
            rows.append((cell, r))
    rows.sort(key=lambda t: np.mean([t[1]["depth_shift"][f"{a_}-R"]["point"] for a_ in A_]))
    fig = plt.figure(figsize=(11.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.08)
    axs = [fig.add_subplot(gs[0]), None, fig.add_subplot(gs[2])]
    axs[1] = fig.add_subplot(gs[1], sharey=axs[0])
    for ax, key, xl in ((axs[0], "CE2", "harder than the block's other targets → (CE2, nats)"),
                        (axs[1], "g12", "gains more from a second pass → (CE1 − CE2, nats; a 100× finer scale)")):
        for mn, F in s["modalities"].items():
            for f, r in F.items():
                if f"{f}|{mn}" in conf:
                    continue
                x = np.mean([r["contrasts"][f"{key}|{m}"][r["stat"]] for m in ("R42", "R43")])
                ys = [r["depth_shift"][f"{a_}-R"]["point"] for a_ in A_]
                ax.plot([x, x], ys, color="#e6e6e6", lw=0.8, zorder=0)
                ax.plot([x, x], ys, "o", color="#cccccc", ms=3.2, zorder=1)
        anchors = []
        for k, (cell, r) in enumerate(rows, 1):
            x = np.mean([r["contrasts"][f"{key}|{m}"][r["stat"]] for m in ("R42", "R43")])
            ys = [r["depth_shift"][f"{a_}-R"]["point"] for a_ in A_]
            ax.plot([x, x], ys, color=GR, lw=1, zorder=2)
            ax.plot(x, ys[0], "o", color=C1, ms=6.2, mec="white", mew=1.1, zorder=3)
            ax.plot(x, ys[1], "o", color=C2, ms=6.2, mec="white", mew=1.1, zorder=3)
            anchors.append((k, x, max(ys)))
        ax.axhline(0, color=TX2, lw=1)
        ax.axvline(0, color=TX2, lw=1)
        ax.set_xlabel(xl, fontsize=9)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        fig.canvas.draw()
        placed = []
        for k, x, y in anchors:            # numbers above each cell, nudged up in display space until they clear
            px, py = ax.transData.transform((x, y))
            ty = py + 6
            while any(abs(ty - qy) < 10 and abs(px - qx) < 14 for qx, qy in placed):
                ty += 10
            placed.append((px, ty))
            xd, yd = ax.transData.inverted().transform((px, ty))
            ax.text(xd, yd, str(k), fontsize=7.6, color=TX, ha="center", va="bottom", zorder=4)
    plt.setp(axs[1].get_yticklabels(), visible=False)
    axs[0].set_ylabel("depth shift, learned − R (passes)")
    kx = axs[2]
    kx.axis("off")
    kx.text(0.02, 1.0, "confirmed cells", fontsize=8.6, color=TX, fontweight="bold", va="top")
    for k, (cell, r) in enumerate(rows, 1):
        f, mn = cell.split("|")
        kx.text(0.02, 0.94 - 0.058 * (k - 1), f"{k:>2}  {name[f]} · {mn}", fontsize=8.2, color=TX, va="top")
    from matplotlib.lines import Line2D
    hh = h[:2] + [Line2D([], [], color="#cccccc", marker="o", lw=0, ms=3.2, label="other readable cells")]
    kx.legend(handles=hh, loc="lower left", frameon=False, fontsize=8.2, bbox_to_anchor=(0.0, 0.0))
    qa, qb = s["Q6_across_features"]["a_confirmed"], s["Q6_across_features"]["b_all_readable"]
    fig.suptitle("Across modalities, depth follows neither difficulty nor the gain from depth" if not qa["tracks"]
                 else "Across modalities, depth tracks the gain from depth", x=0.02, ha="left", fontsize=11.5,
                 color=TX, fontweight="bold")
    fig.text(0.02, 0.905, f"{desc}; a feature's targets against the "
             "block's other targets (uniform: against other blocks).", fontsize=8.2, color=TX2)
    fig.text(0.02, 0.868, f"Spearman(depth shift, gain): confirmed cells {qa['A42']['spearman']:+.2f} / "
             f"{qa['A43']['spearman']:+.2f}, all {qb['A42']['n']} readable cells {qb['A42']['spearman']:+.2f} / "
             f"{qb['A43']['spearman']:+.2f} (A42 / A43); signs agree in {qa['A42']['sign_agree']} and "
             f"{qa['A43']['sign_agree']} of {qa['A42']['n']} confirmed cells.", fontsize=8.2, color=TX2)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.83, bottom=0.12)
    fig.savefig(OUT / fname, dpi=180)
    plt.close(fig)


# ============================================================================================ S3b (F-A4, a2seg)

GEO = Path("/data/enric/data/geobench2")
REBEN = Path("/data/enric/data/reben_hier")
TASKS3 = ("ben", "kurosiwo", "cloudsen12", "pastis")
N_CLASSES = {"ben": 16, "kurosiwo": 4, "cloudsen12": 4, "pastis": 20}
TOKDIRS = {"ben": {1: "benv2/tok/S2L2A_tok224", 2: "benv2/tok/S1GRD_tok224"},
           "kurosiwo": {4: "kurosiwo/tok/DEM_tok224", 2: "kurosiwo/tok/S1GRD_tok224"},
           "cloudsen12": {1: "cloudsen12/tok/S2L2A_tok224"}, "pastis": {1: "pastis/tok/S2L2A_tok224"}}
# F-A4 §2/§4: the primary cells testable on each set, and the descriptive ones (feature, modality)
S3B_PRIMARY = {"ben": [("water", 1), ("water", 2), ("trees", 1), ("trees", 2), ("built", 1), ("rare", 1), ("rare", 2),
                       ("uniform", 1)],
               "kurosiwo": [("water", 2), ("rare", 2)],
               "cloudsen12": [("shadow", 1), ("rare", 1), ("uniform", 1)],
               "pastis": [("rare", 1), ("uniform", 1)]}
S3B_DESC = {"ben": [("veg", 1), ("veg", 2)], "kurosiwo": [("flood", 2)], "cloudsen12": [("cloud", 1)],
            "pastis": [("parcels", 1)]}
KS_FR = ("dem", "pre_1", "pre_2", "post")


def native_index(n):
    """224-px pixel -> the native pixel under its centre (bilinear resize, align_corners False): floor((i + .5) n / 224)."""
    return np.floor((np.arange(224) + 0.5) * n / 224).astype(np.int64)


def class_counts(lab224, C):
    """(224, 224) class map -> (196, C) uint16 pixel counts per 16 x 16 cell."""
    c = cells(lab224.astype(np.int64))
    return np.stack([(c == k).sum(-1) for k in range(C)], -1).astype(np.uint16)


def task_examples(task):
    """The set's eval examples in order (M-A1's capture order): sample, group, event, and per modality the token row
    of each of its blocks in sequence order (rows[m] = list of rows)."""
    import pandas as pd
    if task == "ben":
        idx = pd.read_parquet(GEO / "benv2" / "tok" / "index.parquet")
        rows = idx.row.values[idx.split.values == "val"]
        rix = pd.read_parquet(REBEN / "labels" / "index.parquet").set_index("row")
        assert (rix.loc[rows, "patch_id"].values == idx.set_index("row").loc[rows, "patch_id"].values).all()
        gid = pd.factorize(rix.loc[rows, "tile"].values, sort=True)[0]
        return [{"sample": int(r), "group": int(g), "event": -1, "rows": {1: [int(r)], 2: [int(r)]}}
                for r, g in zip(rows, gid)]
    tok = GEO / task / "tok"
    views = pd.read_parquet(tok / "views.parquet")
    inputs = pd.read_parquet(tok / "inputs.parquet")
    v = views[views.split == "val"].reset_index(drop=True)
    if task == "kurosiwo":
        from eo.geobench import sources as S
        kt = S.kurosiwo_table()
        piv = inputs.pivot(index="view", columns="frame", values="row")[list(KS_FR)].loc[v.view]
        ev = pd.factorize(kt.actid.values[v.sample_idx.values], sort=True)[0]
        return [{"sample": int(s), "group": i, "event": int(e), "rows": {4: [int(p.dem)], 2: [int(p.pre_1), int(p.pre_2),
                 int(p.post)]}} for i, (s, e, (_, p)) in enumerate(zip(v.sample_idx.values, ev, piv.iterrows()))]
    if task == "cloudsen12":
        from eo.geobench import sources as S
        ct = S.cloudsen12_table()
        g = pd.factorize(ct.roi_id.values[v.sample_idx.values], sort=True)[0]
        rr = inputs.set_index("view").loc[v.view, "row"].values
        return [{"sample": int(s), "group": int(gg), "event": -1, "rows": {1: [int(r)]}, "y0": int(y0), "x0": int(x0)}
                for s, gg, r, y0, x0 in zip(v.sample_idx.values, g, rr, v.y0.values, v.x0.values)]
    P7 = [f"p7_{j}" for j in range(7)]
    x = inputs[inputs.frame.isin(P7)]
    piv = x.pivot(index="view", columns="frame", values="row")[P7].loc[v.view]
    return [{"sample": int(s), "group": i, "event": -1, "rows": {1: [int(r) for r in p]}}
            for i, (s, (_, p)) in enumerate(zip(v.sample_idx.values, piv.iterrows()))]


def task_truth(task, ex):
    """(n_examples, 196, C) uint16 class counts per cell of each example's truth (F-A4 §2)."""
    n, C = len(ex), N_CLASSES[task]
    out = np.zeros((n, NC, C), np.uint16)
    if task == "ben":
        L2 = np.load(REBEN / "labels" / "val" / "L2.npy", mmap_mode="r")
        L1 = np.load(REBEN / "labels" / "val" / "L1.npy", mmap_mode="r")
        rows = np.load(REBEN / "labels" / "val" / "rows.npy")
        par = np.array(json.loads((REBEN / "tree.json").read_text())["parent_L2_to_L1"])
        pos = {int(r): i for i, r in enumerate(rows)}
        ni = native_index(120)
        for i, e in enumerate(ex):
            j = pos[e["sample"]]
            l2 = np.asarray(L2[j])
            assert np.array_equal(par[l2], np.asarray(L1[j])), "L1 is not L2's parent map"
            out[i] = class_counts(l2[np.ix_(ni, ni)], C)
        return out
    from eo.geobench import sources as S
    if task == "kurosiwo":
        for i, e in enumerate(ex):
            out[i] = class_counts(S.kurosiwo_sample(e["sample"])["mask"], C)
        return out
    if task == "cloudsen12":
        cache = {}
        for i, e in enumerate(ex):
            if e["sample"] not in cache:
                cache = {e["sample"]: S.cloudsen12_sample(e["sample"])[1]}
            m = cache[e["sample"]]
            out[i] = class_counts(m[e["y0"]:e["y0"] + 224, e["x0"]:e["x0"] + 224], C)
        return out
    ni = native_index(128)
    for i, e in enumerate(ex):
        sem = np.asarray(S.pastis_sample(e["sample"], what=("semantic",))["semantic"])
        assert sem.shape == (128, 128), sem.shape
        out[i] = class_counts(sem[np.ix_(ni, ni)], C)
    return out


def cmd_tlabels(a):
    """S0b: every image block of the four task sets -> example, modality, frame, codes (T1 against the stored tokens),
    and its example's truth class counts; groups and events. One npz per set."""
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    doc = {"time": time.strftime("%F %T"), "rule": "mor-features.md §R4 (F-A4), 2026-12-20 21:13"}
    for task in (a.sets or TASKS3):
        t0 = time.time()
        ex = task_examples(task)
        seqs = task_rows(np.load(tcap("A42", 3300, task)))
        assert len(seqs) == len(ex), (task, len(seqs), len(ex))
        tok = {m: np.load(GEO / d / "tokens.npy", mmap_mode="r") for m, d in TOKDIRS[task].items()}
        bl = {k: [] for k in ("seq", "start", "mod", "frame", "group", "event", "codes")}
        bad, ctl_same, n_ctl = 0, 0, 0
        for i, (sq, e) in enumerate(zip(seqs, ex)):
            k_of = {}
            for m, st in runs_of(sq["mods"]):
                if m not in TOKDIRS[task]:
                    raise AssertionError(f"{task} example {i}: block of modality {m}")
                k = k_of.get(m, 0)
                k_of[m] = k + 1
                codes = sq["ids"][st:st + NC].astype(np.int64) - OFFSET[m]
                want = np.asarray(tok[m][e["rows"][m][k]]).astype(np.int64)
                bad += int(not np.array_equal(codes, want))
                j = (i + 1) % len(ex)                                   # control: the next example's block
                if m in ex[j]["rows"] and k < len(ex[j]["rows"][m]):
                    n_ctl += 1
                    ctl_same += int(np.array_equal(codes, np.asarray(tok[m][ex[j]["rows"][m][k]]).astype(np.int64)))
                fr = (1 if m == 1 else 2) if task == "ben" else (KS_FR.index("dem") if m == 4 else 1 + k) \
                    if task == "kurosiwo" else k
                for key, val in (("seq", i), ("start", st), ("mod", m), ("frame", fr), ("group", e["group"]),
                                 ("event", e["event"]), ("codes", codes)):
                    bl[key].append(val)
            want_mods = {m: len(r) for m, r in e["rows"].items()} if task != "ben" else None
            if want_mods is not None and k_of != want_mods:
                raise AssertionError(f"{task} example {i}: blocks {k_of}, the view holds {want_mods}")
        truth = task_truth(task, ex)
        arr = {k: np.array(v) for k, v in bl.items()}
        arr["codes"] = arr["codes"].astype(np.uint16)
        arr["counts"] = truth[arr["seq"]]
        assert (arr["counts"].astype(np.int64).sum(-1) == 256).all(), task
        t1 = {"blocks": int(len(arr["seq"])), "blocks_not_equal_stored": bad, "control_blocks": n_ctl,
              "control_equal_next_example": ctl_same}
        t1["pass"] = bool(bad == 0 and n_ctl > 0 and ctl_same <= 0.01 * n_ctl)
        arr["sample"] = np.array([e["sample"] for e in ex])
        np.savez_compressed(OUT / "labels" / f"task_{task}.npz", **arr)
        doc[task] = {"examples": len(ex), "T1": t1, "mods": {MODS[m]: int((arr["mod"] == m).sum())
                                                             for m in np.unique(arr["mod"])},
                     "groups": int(arr["group"].max()) + 1, "seconds": round(time.time() - t0)}
        print(task, json.dumps(doc[task]), flush=True)
    prev = OUT / "labels" / "task_gates.json"
    old = json.loads(prev.read_text()) if prev.exists() else {}
    old.update(doc)
    prev.write_text(json.dumps(clean(old), indent=1) + "\n")
    return 0 if all(doc[t]["T1"]["pass"] for t in (a.sets or TASKS3)) else 1


def task_fracs(task, counts, frame, mod):
    """F-A4 §2: per feature, the cell's fraction (nb, 196) and its binary label in {1, 0, -1}."""
    f = counts.astype(np.float64) / 256.0

    def lab(x):
        o = np.full(x.shape, -1, np.int8)
        o[x >= 0.5] = 1
        o[x == 0] = 0
        return o
    cont, labs = {}, {}
    if task == "ben":
        cont["water"] = f[..., 14] + f[..., 15]
        cont["trees"] = f[..., 9]
        cont["built"] = f[..., 1] + f[..., 2]
        cont["veg"] = f[..., 5:9].sum(-1) + f[..., 9] + f[..., 10]
        labs = {k: lab(v) for k, v in cont.items()}
    elif task == "kurosiwo":
        pre = np.isin(frame, (1, 2))[:, None]
        post = (frame == 3)[:, None]
        nod = f[..., 0] >= 0.5
        cont["water"] = np.where(post, f[..., 2] + f[..., 3], f[..., 2])
        w = lab(cont["water"])
        w[(pre & (counts[..., 3] > 0)) | nod] = -1
        w[~(pre | post)[:, 0]] = -1                               # DEM blocks: no water label
        labs["water"] = w
        cont["flood"] = np.where(post, f[..., 3], 0.0)
        fl = np.full(f.shape[:2], -1, np.int8)
        fl[post & (f[..., 3] >= 0.5)] = 1
        fl[post & ((f[..., 2] + f[..., 3]) == 0)] = 0
        fl[nod] = -1
        labs["flood"] = fl
    elif task == "cloudsen12":
        cont["shadow"] = f[..., 3]
        labs["shadow"] = lab(cont["shadow"])
        cont["cloud"] = f[..., 1] + f[..., 2]
        cl = np.full(f.shape[:2], -1, np.int8)
        cl[cont["cloud"] >= 0.5] = 1
        cl[f[..., 0] >= 1.0 - 1e-12] = 0
        labs["cloud"] = cl
    else:
        cont["parcels"] = f[..., 1:19].sum(-1)
        p = lab(cont["parcels"])
        p[f[..., 19] >= 0.5] = -1
        labs["parcels"] = p
    return labs, cont


def load_task(task, saves=SAVES):
    """S3b's blocks per modality (Blocks: loc = example, date = frame), the truth counts, and gate T3 (every capture
    holds A42-3300's input ids; control: another set's capture does not). BEN (F-A4'): its eval draws each patch's
    inputs from the run's seed, so A43 (seed 43) reads other sequences; BEN keeps the blocks whose (patch, modality)
    both captures hold, each run's depth at its own position, and T3' checks A43's saves against A43's 3300 and the
    kept blocks' codes equal in A43's and A42's captures."""
    L = np.load(OUT / "labels" / f"task_{task}.npz")
    ref = np.load(tcap("A42", 3300, task))
    own43 = task == "ben"
    ref43 = np.load(tcap("A43", 3300, task)) if own43 else ref
    t3, caps = {}, {}
    for run in RUNS:
        rr = ref43 if run == "A43" else ref
        for s in saves:
            z = np.load(tcap(run, s, task))
            t3[f"{run}_{s}"] = bool(np.array_equal(z["input_ids"], rr["input_ids"])
                                    and np.array_equal(z["shapes"], rr["shapes"]))
            caps[(run, s)] = task_rows(z)
    other = TASKS3[(TASKS3.index(task) + 1) % len(TASKS3)]
    zo = np.load(tcap("A42", 3300, other))
    t3["control_other_set_differs"] = bool(not (zo["input_ids"].shape == ref["input_ids"].shape
                                                and np.array_equal(zo["input_ids"], ref["input_ids"])))
    seqs, mods, starts = L["seq"], L["mod"], L["start"]
    keep, start43 = np.ones(len(seqs), bool), starts.copy()
    if own43:
        a43, a42 = caps[("A43", 3300)], caps[("A42", 3300)]
        assert len(a43) == len(a42), "A43's BEN capture holds another number of patches"
        st43 = {(q, m): st for q, sq in enumerate(a43) for m, st in runs_of(sq["mods"])}
        keep = np.array([(int(q), int(m)) in st43 for q, m in zip(seqs, mods)])
        start43 = np.array([st43.get((int(q), int(m)), -1) for q, m in zip(seqs, mods)])
        t3["ben_blocks_kept"] = int(keep.sum())
        t3["ben_blocks_of_A42"] = int(len(keep))
        t3["ben_kept_codes_equal_A43_A42"] = bool(all(
            np.array_equal(a43[q]["ids"][s4:s4 + NC], a42[q]["ids"][p:p + NC])
            for q, s4, p, k in zip(seqs, start43, starts, keep) if k))
    t3["pass"] = bool(all(v for k, v in t3.items() if isinstance(v, bool)))
    D, counts = {}, {}
    for m in np.unique(mods):
        bi = np.flatnonzero((mods == m) & keep)
        seq, st, s43 = seqs[bi], starts[bi], start43[bi]
        dep = {}
        for (run, s), c in caps.items():
            sp = s43 if run == "A43" else st
            dep[(run, s)] = np.stack([c[q]["depth"][p:p + NC] for q, p in zip(seq, sp)])
        codes = L["codes"][bi].astype(np.int64)
        assert np.array_equal(codes, np.stack([caps[("A42", 3300)][q]["ids"][p:p + NC] for q, p in zip(seq, st)])
                              - OFFSET[int(m)])
        D[int(m)] = Blocks(int(m), dep, codes, bi, L["group"][bi], L["frame"][bi], seq.copy())
        D[int(m)].event = L["event"][bi]
        counts[int(m)] = L["counts"][bi]
    return D, counts, int(L["group"].max()) + 1, t3


def code_cells(B, th_rare, freq):
    """Code-defined labels: rare (E1's threshold of train frequency, F-A1) and uniform (top code >= 98 of 196)."""
    fr = freq[B.m][B.codes].astype(np.float64)
    rare = (fr <= th_rare).astype(np.int8)
    top = np.array([np.bincount(c).max() for c in B.codes]) / NC
    uni = np.repeat((top >= 0.5)[:, None], NC, 1).astype(np.int8)
    return rare, uni, top


def readable(feat, pl, J=NC - 1):
    one, zero = pl[:, :J] == 1, pl[:, :J] == 0
    nf = int(one.sum())
    if feat in BLOCK_FEATS:
        nbk = int((pl[:, 0] == 1).sum())
        return nf >= 200 and nbk >= 10, {"n_feature": nf, "feature_blocks": nbk}
    mixed = int(((one.sum(1) >= 5) & (zero.sum(1) >= 5)).sum())
    return nf >= 200 and mixed >= 20, {"n_feature": nf, "mixed_blocks": mixed}


def s3b_cell(B, pl, feat, cont, G, W, primary, events=None):
    """One (set, modality, feature) cell: the statistics of F-A4 §4 and §6, controls C1 and C2."""
    st = stat_pw(B, pl, G, W)
    k = primary_stat(feat)
    r = {"primary_stat": k, "pool": pv(st["pool"]), "within": pv(st["within"]), "n_other": int(st["n0"])}
    if feat not in BLOCK_FEATS and cont is not None:
        xb = cont[:, :NC - 1].mean(1)
        bt = between(B, pl, xb, G, W)
        r["between"] = pv({kk: bt[kk] for kk in RUNS})
        r["between_n_blocks"] = bt["n_blocks"]
        r["dose"] = dose(B, cont, pl, xb)
    wc = within_code(B, pl, G, W)
    r["within_code"] = pv({kk: wc[kk] for kk in RUNS})
    r["within_code_coverage"] = wc["coverage"]
    rng = np.random.default_rng(2)                                  # C1: one transplant (a fixed derangement)
    der = rng.permutation(B.nb)
    while (der == np.arange(B.nb)).any():
        der = rng.permutation(B.nb)
    s1 = stat_pw(B, pl[der], G, W)
    r["C1_pass_fires"] = bool(pv(s1[k])["pass"])
    plant = (pl == 1) & (np.random.default_rng(3).random(pl.shape) < 0.5)   # C2: +0.3 on half of R's feature cells
    Bp = Blocks(B.m, dict(B.dep), B.codes, B.lrow, B.group, B.date, B.loc)
    for s in SAVES:
        Bp.dep[("A42", s)] = (B.dep[("R42", s)] + 0.3 * plant).astype(np.float64)
        Bp.dep[("A43", s)] = Bp.dep[("A42", s)]
    s2 = pv(stat_pw(Bp, pl, G, W)[k])
    r["C2_fires"] = bool(s2["pass"] and s2["sign"] > 0)
    if primary:
        r["perm"] = perm_null(B, pl, feat, PRED_SIGN[feat], K=2000)
    if events is not None:                                          # F-A4 §4(d): KuroSiwo's events
        per = {}
        for ev in np.unique(B.event):
            sub = B.subset(B.event == ev)
            sub.event = B.event[B.event == ev]
            ok, info = readable(feat, pl[B.event == ev])
            if info.get("mixed_blocks", 0) < 20:
                per[int(ev)] = {"mixed_blocks": info.get("mixed_blocks", 0), "read": False}
                continue
            se = stat_pw(sub, pl[B.event == ev], G, W)[k]
            per[int(ev)] = {"mixed_blocks": info["mixed_blocks"], "read": True,
                            "A42-R": se["A42"][0] - se["R42"][0], "A43-R": se["A43"][0] - se["R42"][0]}
        r["events"] = per
    return r


def cmd_s3b(a):
    """S3b (F-A4): Q1/Q2 on the task sets, confirmation with Holm on the bootstrap and the transplant p, controls,
    KuroSiwo's S1 against TerraMesh's, and the code-table transfer from the full time-series set."""
    P2 = P2mod()
    t0 = time.time()
    base = json.loads((OUT / "s1_s3_s6.json").read_text())
    rq = {m: base["thresholds"]["rare_q10"][MODS[m]] for m in MODS}
    cf = np.load(OUT / "labels" / "codefreq.npz")
    freq = {m: cf[MODS[m]] for m in MODS}
    gates = json.loads((OUT / "labels" / "task_gates.json").read_text())
    doc = {"rule": "mor-features.md §R4 (F-A4), 2026-12-20 21:13 CET", "ran": time.strftime("%F %T"), "sets": {}}
    # the full time-series set's per-code time-mean depth (code-table transfer, descriptive)
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    ts, _, _ = load_ts("temporal", r_shares=shares)
    table = {}
    for m in (1, 2):
        B = ts[m]
        c = B.codes[:, :NC - 1].ravel()
        for run in A_:
            y = np.mean([B.dep[(run, s)][:, :NC - 1].astype(np.float64) for s in SAVES], 0).ravel()
            table[(run, m)] = (np.bincount(c, weights=y, minlength=CB_SIZE[m]), np.bincount(c, minlength=CB_SIZE[m]))
    for task in (a.sets or TASKS3):
        if not gates[task]["T1"]["pass"]:
            doc["sets"][task] = {"read": False, "why": "T1 failed"}
            continue
        D, counts, G, t3 = load_task(task)
        W = P2.boot_w(G, seed=SEED)
        res = {"T3": t3, "groups": G, "T2": {}, "cells": {}, "descriptive": {}, "transfer": {}}
        if not t3["pass"]:
            res["read"] = False
            doc["sets"][task] = res
            continue
        for m, B in D.items():
            labs, cont = task_fracs(task, counts[m], B.date, m)
            rare, uni, top = code_cells(B, rq[m], freq)
            labs["rare"], labs["uniform"] = rare, uni
            # T2 registration (F-A4 §3) on the labels it names
            for feat in {"ben": ("water",), "kurosiwo": ("water",), "cloudsen12": ("cloud", "shadow"),
                         "pastis": ("parcels",)}[task]:
                if feat not in cont or m not in (1, 2):
                    continue
                if task == "kurosiwo" and m != 2:
                    continue
                keep = B.date == 3 if task == "kurosiwo" else np.ones(B.nb, bool)
                y = cont[feat][keep]
                reg = registration(B.codes[keep], y)
                ctl = registration(B.codes[keep], np.swapaxes(y.reshape(-1, 14, 14), 1, 2).reshape(-1, NC))
                res["T2"][f"{feat}|{MODS[m]}"] = {"best": reg["best"], "margin": reg["margin"],
                                                  "r_identity": reg["reads"]["id"], "control_best": ctl["best"],
                                                  "pass": bool(reg["best"] == "id" and ctl["best"] == "transpose")}
            if m == 2:
                fr = freq[2][B.codes[:, :NC - 1]]
                res["descriptive"]["rare_share_S1GRD"] = float((fr <= rq[2]).mean())
            for run in A_ + ("R42",):                               # code-table transfer (descriptive)
                if m not in (1, 2):
                    continue
                c = B.codes[:, :NC - 1].ravel()
                y = np.mean([B.dep[(run, s)][:, :NC - 1].astype(np.float64) for s in SAVES], 0).ravel()
                o = {}
                for a_ in A_:
                    sm, nn = table[(a_, m)]
                    seen = nn[c] > 0
                    pred = sm[c[seen]] / nn[c[seen]]
                    yy = y[seen]
                    ss = ((yy - yy.mean()) ** 2).sum()
                    beta = np.polyfit(pred, yy, 1)
                    o[f"table_of_{a_}"] = {"r": float(np.corrcoef(pred, yy)[0, 1]),
                                           "r2_affine": float(1 - ((yy - np.polyval(beta, pred)) ** 2).sum() / ss),
                                           "unseen_share": float(1 - seen.mean())}
                res["transfer"][f"{run}|{MODS[m]}"] = o
            if task == "kurosiwo" and m == 2:                       # per-code depth, KuroSiwo against the time series
                c = B.codes[:, :NC - 1].ravel()
                y = np.mean([B.dep[("A42", s)][:, :NC - 1].astype(np.float64) for s in SAVES], 0).ravel()
                sk, nk = np.bincount(c, weights=y, minlength=CB_SIZE[2]), np.bincount(c, minlength=CB_SIZE[2])
                st_, nt = table[("A42", 2)]
                both = (nk >= 20) & (nt >= 20)
                from scipy.stats import spearmanr
                res["descriptive"]["A42_code_depth_spearman_vs_ts"] = {
                    "codes": int(both.sum()), "rho": float(spearmanr(sk[both] / nk[both], st_[both] / nt[both])[0])}
            for feat, mm in S3B_PRIMARY[task] + S3B_DESC[task]:
                if mm != m or feat not in labs:
                    continue
                pl = labs[feat]
                ok, info = readable(feat, pl)
                key = f"{feat}|{MODS[m]}"
                prim = (feat, mm) in S3B_PRIMARY[task]
                if not ok:
                    res["cells" if prim else "descriptive"][key] = {"readable": False, **info}
                    continue
                cell = s3b_cell(B, pl, feat, cont.get(feat), G, W, prim,
                                events=(task == "kurosiwo" and prim and feat != "uniform") or None)
                cell.update({"readable": True, **info})
                res["cells" if prim else "descriptive"][key] = cell
                print(task, key, "pair", cell[cell["primary_stat"]]["pass"], round(time.time() - t0), "s",
                      flush=True)
        doc["sets"][task] = res
        (OUT / "s3b.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    doc["confirmation"] = s3b_confirm(doc)
    doc["seconds"] = round(time.time() - t0)
    (OUT / "s3b.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    print("s3b done", doc["seconds"], "s", json.dumps(clean(doc["confirmation"]["per_feature"])))
    return 0


def cmd_s3bconfirm(a):
    """The confirmation recomputed from s3b.json (no statistic recomputed), after the first read showed that its T2
    condition dropped every truth label of a set when any one test failed, against F-A4 §3's text ("a failing test
    removes that label"); and, descriptive, the C1 transplant's own points for every readable primary cell."""
    P2 = P2mod()
    path = OUT / "s3b.json"
    doc = json.loads(path.read_text())
    doc["confirmation_first"] = doc["confirmation"]
    doc["confirmation"] = s3b_confirm(doc)
    doc["confirmation_note"] = ("2026-12-20: recomputed with T2 per label (F-A4 §3's text); the first read's "
                                "per-set T2 is kept as confirmation_first")
    base = json.loads((OUT / "s1_s3_s6.json").read_text())
    rq = {m: base["thresholds"]["rare_q10"][MODS[m]] for m in MODS}
    cf = np.load(OUT / "labels" / "codefreq.npz")
    freq = {m: cf[MODS[m]] for m in MODS}
    c1v = {}
    for task, res in doc["sets"].items():
        keys = [k for k, c in res.get("cells", {}).items() if c.get("readable")]
        if not keys:
            continue
        D, counts, G, _ = load_task(task)
        W = P2.boot_w(G, seed=SEED)
        for key in keys:
            feat, mname = key.split("|")
            m = [k for k, v in MODS.items() if v == mname][0]
            B = D[m]
            labs, _ = task_fracs(task, counts[m], B.date, m)
            labs["rare"], labs["uniform"], _ = code_cells(B, rq[m], freq)
            pl = labs[feat]
            rng = np.random.default_rng(2)
            der = rng.permutation(B.nb)
            while (der == np.arange(B.nb)).any():
                der = rng.permutation(B.nb)
            k = primary_stat(feat)
            r = pv(stat_pw(B, pl[der], G, W)[k])
            c1v[f"{task}|{key}"] = {"A42-R": r["A42-R"], "A43-R": r["A43-R"], "pass": r["pass"],
                                    "observed": [res["cells"][key][k][f"{x}-R"]["point"] for x in A_],
                                    "perm_null_sd": res["cells"][key]["perm"]["null_sd"]}
            print(task, key, "C1", round(r["A42-R"]["point"], 4), round(r["A43-R"]["point"], 4), r["pass"], flush=True)
    doc["C1_values"] = c1v
    path.write_text(json.dumps(clean(doc), indent=1) + "\n")
    print(json.dumps(clean(doc["confirmation"]["per_feature"])))
    return 0


def cmd_s3bc1(a):
    """Post hoc, descriptive (2026-12-20, after S3b's read): C1's own calibration. C1 is one transplant (seed 2) read
    through the cell's statistic and the pair rule; two cells fired. Here every readable primary cell gets 20 more
    derangements (seeds 100..119) through the same statistic and rule: how often one transplant passes, against
    the 2,000-transplant null's spread. No verdict changes."""
    P2 = P2mod()
    doc = json.loads((OUT / "s3b.json").read_text())
    base = json.loads((OUT / "s1_s3_s6.json").read_text())
    rq = {m: base["thresholds"]["rare_q10"][MODS[m]] for m in MODS}
    cf = np.load(OUT / "labels" / "codefreq.npz")
    freq = {m: cf[MODS[m]] for m in MODS}
    seeds = list(range(100, 120))
    out = {"note": cmd_s3bc1.__doc__.split("\n\n")[0].strip(), "seeds": seeds, "cells": {}}
    for task, res in doc["sets"].items():
        keys = [k for k, c in res.get("cells", {}).items() if c.get("readable")]
        if not keys:
            continue
        D, counts, G, _ = load_task(task)
        W = P2.boot_w(G, seed=SEED)
        for key in keys:
            feat, mname = key.split("|")
            m = [k for k, v in MODS.items() if v == mname][0]
            B = D[m]
            labs, _ = task_fracs(task, counts[m], B.date, m)
            labs["rare"], labs["uniform"], _ = code_cells(B, rq[m], freq)
            pl = labs[feat]
            k = primary_stat(feat)
            pts, fires, halfw = [], 0, []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                der = rng.permutation(B.nb)
                while (der == np.arange(B.nb)).any():
                    der = rng.permutation(B.nb)
                r = pv(stat_pw(B, pl[der], G, W)[k])
                pts.append([r[f"{x}-R"]["point"] for x in A_])
                halfw.append([(r[f"{x}-R"]["ci"][1] - r[f"{x}-R"]["ci"][0]) / 2 for x in A_])
                fires += bool(r["pass"])
            pts = np.array(pts)
            out["cells"][f"{task}|{key}"] = {
                "fires": fires, "of": len(seeds), "points": pts.tolist(),
                "mean": pts.mean(0).tolist(), "sd": pts.std(0, ddof=1).tolist(),
                "ci_halfwidth_mean": np.mean(halfw, 0).tolist(),
                "perm_null_sd": res["cells"][key]["perm"]["null_sd"]}
            print(task, key, "fires", fires, "/", len(seeds), "mean", np.round(pts.mean(0), 4),
                  "sd", np.round(pts.std(0, ddof=1), 4), "halfw", np.round(np.mean(halfw, 0), 4), flush=True)
    (OUT / "s3b_c1draws.json").write_text(json.dumps(clean(out), indent=1) + "\n")
    return 0


def s3b_confirm(doc):
    """F-A4 §4: (a) pair rule with the predicted sign, (b) Holm on the bootstrap p, (c) Holm on the transplant p,
    (d) KuroSiwo's events; C1 must not fire. Then per feature: holds / contradicted / not shown."""
    rows = []
    for task, res in doc["sets"].items():
        if not res.get("T3", {}).get("pass", False):
            continue
        t2 = res["T2"]
        for key, c in res["cells"].items():
            if not c.get("readable"):
                continue
            feat = key.split("|")[0]
            k = c["primary_stat"]
            s = PRED_SIGN[feat]
            pts = [c[k][f"{x}-R"]["point"] for x in A_]
            ev_ok = True
            if "events" in c:
                ev_ok = all(np.sign(v["A42-R"]) == s and np.sign(v["A43-R"]) == s for v in c["events"].values()
                            if v["read"])
            # T2 gates the truth labels only: a failing test removes THAT label (F-A4 §3); a label with no test of its
            # own (BEN's trees, built) rests on its set's tests of the same truth
            own = t2.get(key)
            label_ok = feat in ("rare", "uniform") or (own["pass"] if own is not None
                                                        else all(v["pass"] for v in t2.values()))
            rows.append({"set": task, "cell": key, "points": pts, "ci": [c[k][f"{x}-R"]["ci"] for x in A_],
                         "pair_pass": c[k]["pass"], "sign_ok": bool(all(np.sign(p) == s for p in pts)),
                         "opposite": bool(c[k]["pass"] and c[k]["sign"] == -s), "p_boot": c[k]["p_pair"],
                         "p_perm": c["perm"]["p_one_sided_both"], "events_ok": bool(ev_ok),
                         "C1_fires": c["C1_pass_fires"], "C2_fires": c["C2_fires"], "labels_ok": bool(label_ok)})
    for pk, hk in (("p_boot", "holm_boot"), ("p_perm", "holm_perm")):
        order = sorted(range(len(rows)), key=lambda i: rows[i][pk])
        stop = False
        for rank, i in enumerate(order):
            thr = 0.05 / (len(rows) - rank)
            rej = (not stop) and rows[i][pk] <= thr
            stop = stop or not rej
            rows[i][hk] = bool(rej)
    for r in rows:
        r["confirmed"] = bool(r["pair_pass"] and r["sign_ok"] and r["holm_boot"] and r["holm_perm"] and r["events_ok"]
                              and not r["C1_fires"] and r["labels_ok"])
    per = {}
    for feat, m in sorted({(c.split("|")[0], c.split("|")[1]) for c in (r["cell"] for r in rows)}):
        rr = [r for r in rows if r["cell"] == f"{feat}|{m}"]
        if any(r["opposite"] for r in rr):
            v = "contradicted"
        elif any(r["confirmed"] for r in rr):
            v = "holds"
        else:
            v = "not shown"
        per[f"{feat}|{m}"] = {"verdict": v, "sets": {r["set"]: r["confirmed"] for r in rr}}
    return {"cells": rows, "family": len(rows), "per_feature": per}


# ============================================================================================ S7 (F-A4 §7, a2seg)

LULC_HEX = ["#000000", "#419BDF", "#397D49", "#7A87C6", "#E49635", "#C4281B", "#A59B8F", "#A8EBFF", "#616161",
            "#E3E2C3"]                                       # ESRI 10 m LULC's colours, TerraMesh's classes 0..9
L1_HEX = ["#BDBDBD", "#C4281B", "#E49635", "#397D49", "#7A87C6", "#419BDF"]     # reBEN L1 0..5, matched to them
L1_NAMES = ["unlabelled", "artificial", "agricultural", "forest, semi-natural", "wetlands", "water"]
S7_FLAGS = (("F1", "water", 1), ("F2", "trees", 2), ("F3", "uniform", 6))


def s7_pick(pl, frac, keys, uniform=False, balanced=False):
    """F-A4 §7: among mixed blocks (>= 5 feature and >= 5 non-feature cells in 0..194) the highest feature fraction
    over 0..194, ties by keys (ascending). Uniform: frac is the top code's count over 0..194; among uniform blocks,
    the highest top-code share that leaves >= 5 cells of other codes."""
    J = NC - 1
    if uniform:
        ok = (pl[:, 0] == 1) & ((J - frac) >= 5)
        fr = frac / J
    else:
        nf, n0 = (pl[:, :J] == 1).sum(1), (pl[:, :J] == 0).sum(1)
        ok = (nf >= 5) & (n0 >= 5)
        fr = frac[:, :J].mean(1)
    if not ok.any():
        return None
    if balanced:                       # S7b (post hoc, after S7's figures): the fraction closest to one half
        dist = np.abs(fr - 0.5)
        cand = np.flatnonzero(ok & (dist == dist[ok].min()))
    else:
        best = fr[ok].max()
        cand = np.flatnonzero(ok & (fr == best))
    order = np.lexsort([k[cand] for k in keys[::-1]])
    return int(cand[order[0]])


def tm_rasters(row):
    """A TerraMesh val row at the 224 crop: S2L2A without the BOA offset (12, 224, 224), S1GRD (2, 224, 224), LULC."""
    import pandas as pd
    from eo.terramesh_tok import clean as CL, io as tio, preprocess as PP
    idx = pd.read_parquet(VAL / "tok_index.parquet").set_index("row")
    off = bool(CL.load_labels(CLEAN).set_index("row").loc[int(row), "offset"])
    stem, shard = idx.loc[int(row), "stem"], idx.loc[int(row), "source_shard"]
    out = {}
    for mod in ("S2L2A", "S1GRD", "LULC"):
        try:
            with tarfile.open(VAL / mod / shard) as tf:
                raw = tf.extractfile(tf.getmember(stem + ".zarr.zip")).read()
        except (KeyError, FileNotFoundError):                    # majortom rows hold S1RTC, not S1GRD
            out[mod] = None
            continue
        a = tio._decode_zarr_zip(raw)
        out[mod] = a
    s2 = PP.center_crop(CL.correct_s2(out["S2L2A"][0], off)).astype(np.float64)
    s1 = None if out["S1GRD"] is None else PP.center_crop(np.asarray(out["S1GRD"][0], np.float64))
    lu = PP.center_crop(np.asarray(out["LULC"][0, 0]))
    return {"s2": s2, "s1": s1, "lulc": lu, "stem": stem, "offset": off}


def stretch(x):
    lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)


SETNAME = {"ben": "BEN", "kurosiwo": "KuroSiwo", "cloudsen12": "CloudSen12", "pastis": "PASTIS"}
S3B_ORDER = ["water|S2L2A", "water|S1GRD", "trees|S2L2A", "trees|S1GRD", "built|S2L2A", "shadow|S2L2A", "rare|S2L2A",
             "rare|S1GRD"]


def s3b_why(c):
    """The confirmation rule's first unmet condition(s), in words."""
    if c["confirmed"]:
        return "confirmed"
    w = []
    if not c["pair_pass"]:
        w.append("seeds disagree" if c["points"][0] * c["points"][1] < 0 else "a CI includes 0")
    elif not c["sign_ok"]:
        w.append("against the prediction")
    if not (c["holm_boot"] and c["holm_perm"]):
        w.append("Holm")
    if c["C1_fires"]:
        w.append("C1 fired")
    if not c["labels_ok"]:
        w.append("labels (T2)")
    if not c["events_ok"]:
        w.append("events")
    return ", ".join(w)


def s3b_sorted(s):
    return sorted(s["confirmation"]["cells"], key=lambda c: (S3B_ORDER.index(c["cell"]), list(SETNAME).index(c["set"])))


def s3b_tables(s, d):
    """T12-T16 from s3b.json, s3b_c1draws.json, s7_picks.json and s7b_picks.json (S3b and S7, F-A4)."""
    ts = {r["cell"]: r for r in d["S3_confirmation"]["cells"] if r["readable"]}
    L = ["\n### T12. S3b confirmation (F-A4): primary statistic, learned − R42, in passes; TerraMesh's time series "
         "(S3) beside\n",
         "| set | cell | A42 − R [95% CI] | A43 − R [95% CI] | time series (S3) | p boot / p transplant | "
         "C1 (A42 / A43) | verdict |", "|---|---|---|---|---|---|---|---|"]
    c1v = s.get("C1_values", {})
    for c in s3b_sorted(s):
        t = ts.get(c["cell"])
        cv = c1v.get(f"{c['set']}|{c['cell']}")
        L.append(f"| {SETNAME[c['set']]} | {c['cell'].replace('|', ' · ')} | " + " | ".join(
            f"{c['points'][k]:+.3f} [{c['ci'][k][0]:+.3f}, {c['ci'][k][1]:+.3f}]" for k in (0, 1)) +
            (f" | {t['ts_points'][0]:+.3f} / {t['ts_points'][1]:+.3f}" if t else " | –") +
            f" | {c['p_boot']:.4f} / {c['p_perm']:.4f} | " +
            (f"{cv['A42-R']['point']:+.3f} / {cv['A43-R']['point']:+.3f}" if cv else "–") + f" | {s3b_why(c)} |")
    pf = s["confirmation"]["per_feature"]
    L.append("\nPer feature: " + "; ".join(f"{k.replace('|', ' · ')} {v['verdict']}" for k, v in sorted(pf.items()))
             + ".")
    if "confirmation_note" in s:
        L.append(f"Note: {s['confirmation_note']}.")
    # T13: descriptive companions of the primary cells, and the descriptive features
    L += ["\n### T13. S3b, descriptive: the primary cells' pooled, between-block and within-code contrasts, and the "
          "descriptive features (A42 − R / A43 − R, passes)\n",
          "| set | cell | pool | between | within code (coverage) | mixed blocks |", "|---|---|---|---|---|---|"]
    for task, res in s["sets"].items():
        for key, c in res.get("cells", {}).items():
            if not c.get("readable"):
                L.append(f"| {SETNAME[task]} | {key.replace('|', ' · ')} | unreadable ({c.get('feature_blocks', 0)} blocks) | | | |")
                continue
            b = c.get("between", {})
            bt = (f"{b['A42-R']['point']:+.2f} / {b['A43-R']['point']:+.2f}" if b.get("A42-R") and
                  b["A42-R"]["point"] == b["A42-R"]["point"] else "–")
            wc = c["within_code"]
            L.append(f"| {SETNAME[task]} | {key.replace('|', ' · ')} | {c['pool']['A42-R']['point']:+.2f} / {c['pool']['A43-R']['point']:+.2f}"
                     f" | {bt} | " + (f"{wc['A42-R']['point']:+.2f} / {wc['A43-R']['point']:+.2f} "
                                      f"({c['within_code_coverage']:.2f})" if c["within_code_coverage"] > 0 else "–")
                     + f" | {c.get('mixed_blocks')} |")
    L += ["", "| set | descriptive feature | within (A42 / A43) | pair rule | C1 fired | mixed blocks |",
          "|---|---|---|---|---|---|"]
    for task, res in s["sets"].items():
        for key, c in res.get("descriptive", {}).items():
            if isinstance(c, dict) and "within" in c:
                w = c[c["primary_stat"]]
                L.append(f"| {SETNAME[task]} | {key.replace('|', ' · ')} | {w['A42-R']['point']:+.2f} / {w['A43-R']['point']:+.2f} | "
                         f"{w['pass']} | {c['C1_pass_fires']} | {c.get('mixed_blocks')} |")
    # T14: code-table transfer
    L += ["\n### T14. S3b, descriptive: each run's depth on the task set predicted by a per-code table from TerraMesh's "
          "time series (r over positions)\n",
          "| set | modality | run | own table r (affine r²) | other seed's table r | unseen codes |",
          "|---|---|---|---|---|---|"]
    for task, res in s["sets"].items():
        for rk, v in res.get("transfer", {}).items():
            run, mn = rk.split("|")
            own = "table_of_A43" if run == "A43" else "table_of_A42"
            oth = "table_of_A42" if run == "A43" else "table_of_A43"
            L.append(f"| {SETNAME[task]} | {mn} | {run} | {v[own]['r']:+.2f} ({v[own]['r2_affine']:.2f}) | "
                     f"{v[oth]['r']:+.2f} | {v[own]['unseen_share']:.4f} |")
    kd = s["sets"].get("kurosiwo", {}).get("descriptive", {})
    if "A42_code_depth_spearman_vs_ts" in kd:
        sp_ = kd["A42_code_depth_spearman_vs_ts"]
        L.append(f"\nKuroSiwo S1GRD, A42's mean depth per code against the time series' (codes with ≥ 20 cells in "
                 f"each): Spearman {sp_['rho']:+.2f} over {sp_['codes']} codes. Rare share of S1GRD cells: " +
                 ", ".join(f"{SETNAME[t]} {r['descriptive']['rare_share_S1GRD']:.3f}" for t, r in s["sets"].items()
                           if "rare_share_S1GRD" in r.get("descriptive", {})) + ".")
    # T15: C1's calibration (post hoc)
    if (OUT / "s3b_c1draws.json").exists():
        cd = json.loads((OUT / "s3b_c1draws.json").read_text())
        L += ["\n### T15. C1's calibration (post hoc, descriptive): 20 more transplants per primary cell through the "
              "cell's statistic and the pair rule\n",
              "| set | cell | fired | mean (A42 / A43) | sd over draws | transplant null sd (K = 2,000) | "
              "mean CI half-width |", "|---|---|---|---|---|---|---|"]
        for k, v in cd["cells"].items():
            task, key = k.split("|", 1)
            L.append(f"| {SETNAME[task]} | {key.replace('|', ' · ')} | {v['fires']} of {v['of']} | {v['mean'][0]:+.3f} / {v['mean'][1]:+.3f}"
                     f" | {v['sd'][0]:.3f} / {v['sd'][1]:.3f} | {v['perm_null_sd'][0]:.3f} / {v['perm_null_sd'][1]:.3f}"
                     f" | {v['ci_halfwidth_mean'][0]:.3f} / {v['ci_halfwidth_mean'][1]:.3f} |")
    # T16: S7's picks
    rows = []
    for f, tag in (("s7_picks.json", "highest fraction (F-A4 §7)"), ("s7b_picks.json", "closest to one half (S7b)")):
        if (OUT / f).exists():
            for k, v in json.loads((OUT / f).read_text())["picks"].items():
                if v:
                    rows.append(f"| {k.split('|')[0]} | {v['row_label']} | {tag} | {v['feature_cells']} | " + " | ".join(
                        f"{v['mean_depth_feature'][r]:.2f} / {v['mean_depth_other'][r]:.2f}" for r in RUNS) + " |")
    if rows:
        L += ["\n### T16. S7's worked examples: time-mean depth on the feature's cells / on the others (cells 0..194)\n",
              "| flagship | block | pick | feature cells | A42 | A43 | R42 |", "|---|---|---|---|---|---|---|"] + rows
    return L


def fig_s3b(d, s, plt, name, cols):
    """E: S3b on the task sets, each primary cell's statistic (A − R42, 95% CI, filled) beside the same feature's
    value on TerraMesh's time series (S3, hollow), with the rule's verdict per row."""
    C1, C2, TX, TX2, GR = cols
    from matplotlib.lines import Line2D
    ts = {r["cell"]: r for r in d["S3_confirmation"]["cells"] if r["readable"]}
    cells = s3b_sorted(s)
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    for i, c in enumerate(cells):
        for k, (col, dy) in enumerate(((C1, 0.15), (C2, -0.15))):
            lo, hi = c["ci"][k]
            ax.plot([lo, hi], [i + dy] * 2, color=col, lw=1.5, solid_capstyle="round")
            ax.plot(c["points"][k], i + dy, "o", color=col, ms=6.5, mec="white", mew=1.2, zorder=3)
            if c["cell"] in ts:
                ax.plot(ts[c["cell"]]["ts_points"][k], i + dy, "o", ms=6.5, mfc="white", mec=col, mew=1.3, zorder=2)
        ax.text(1.02, i, s3b_why(c), transform=ax.get_yaxis_transform(), fontsize=8.5, va="center",
                color=TX if c["confirmed"] else TX2, fontweight="bold" if c["confirmed"] else "normal")
    ax.axvline(0, color=TX2, lw=1)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([f"{name[c['cell'].split('|')[0]]} · {c['cell'].split('|')[1]} · {SETNAME[c['set']]}"
                        for c in cells], color=TX)
    ax.invert_yaxis()
    ax.set_xlabel("depth shift against the random router (passes; learned − R42)")
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    h = [Line2D([], [], color=C1, marker="o", lw=1.5, mec="white", label="A42 − R42"),
         Line2D([], [], color=C2, marker="o", lw=1.5, mec="white", label="A43 − R42"),
         Line2D([], [], color=TX2, marker="o", lw=0, label="task set (95% CI over tiles or scenes)"),
         Line2D([], [], color=TX2, marker="o", lw=0, mfc="white", label="TerraMesh time series (S3)")]
    ax.legend(handles=h, loc="upper right", frameon=False, fontsize=8.5)
    n = sum(c["confirmed"] for c in cells)
    sub = (f"{n} of {len(cells)} task-set cells confirmed by F-A4's rule (pair rule, Holm on both p, C1, labels); "
           f"right: the rule's verdict")
    if (OUT / "s3b_c1draws.json").exists():
        cd = json.loads((OUT / "s3b_c1draws.json").read_text())["cells"]
        sub += (f"\nC1 is one transplant: 20 more per cell pass the pair rule {sum(v['fires'] for v in cd.values())} "
                f"times in {sum(v['of'] for v in cd.values())} (T15)")
    fig.suptitle("Most depth shifts found on TerraMesh recur on the task sets; rare S2L2A codes do not, off BEN",
                 x=0.02, ha="left", fontsize=11, color=TX, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=9, color=TX2)
    fig.savefig(OUT / "fig_s3b.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def cmd_s7(a):
    """S7: one worked example per flagship (E1, the time series, and BEN for F1 and F2), picked by F-A4 §7's rule."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import pandas as pd
    t0 = time.time()
    LB = Labels()
    e1, _ = load_e1()
    base = json.loads((OUT / "s1_s3_s6.json").read_text())
    th = {"homog_q10": base["thresholds"]["homog_q10"],
          "rare_q10": {m: base["thresholds"]["rare_q10"][MODS[m]] for m in MODS}}
    shares = json.loads((STEP3 / "step3.json").read_text())["T4_R_shares"]
    e1rows = np.load(READ1 / "e1_A42" / "checkpoint-3300" / "eval_rows.npy")
    ts, _, _ = load_ts("temporal", r_shares=shares, exclude_rows=e1rows)
    ben, bcounts, _, _ = load_task("ben")
    bidx = pd.read_parquet(GEO / "benv2" / "tok" / "index.parquet").set_index("row")
    bsamp = np.load(OUT / "labels" / "task_ben.npz")["sample"]
    S2B = np.load(GEO / "benv2" / "packed" / "S2.npy", mmap_mode="r")
    S1B = np.load(GEO / "benv2" / "packed" / "S1_vhvv.npy", mmap_mode="r")
    L1V = np.load(REBEN / "labels" / "val" / "L1.npy", mmap_mode="r")
    l1pos = {int(r): i for i, r in enumerate(np.load(REBEN / "labels" / "val" / "rows.npy"))}
    bal = a.rule == "balanced"
    doc = {"rule": ("S7b, post hoc (2026-12-20 21:36 CET by `date`, after S7's figures): among mixed blocks the feature fraction "
                    "closest to 0.5" if bal else "mor-features.md §R4 (F-A4) §7, 2026-12-20 21:13 CET"),
           "ran": time.strftime("%F %T"), "picks": {}}
    cmap = plt.get_cmap("Blues")
    for flag, feat, m in S7_FLAGS:
        if bal and feat == "uniform":
            continue
        rows = []
        for src in ("E1", "TS", "BEN"):
            if src == "BEN" and m not in ben:
                continue
            B = {"E1": e1, "TS": ts, "BEN": ben}[src][m]
            if src == "BEN":
                labs, cont = task_fracs("ben", bcounts[m], B.date, m)
            else:
                labs, cont, _ = features(B, LB, th)
            if feat == "uniform":
                topc = np.array([np.bincount(c[:NC - 1]).argmax() for c in B.codes])
                topn = np.array([np.bincount(c[:NC - 1]).max() for c in B.codes])
                pl = labs.get("uniform")
                if pl is None:
                    continue
                keys = [B.lrow] if src == "E1" else [B.loc, B.date]
                i = s7_pick(pl, topn.astype(np.float64), keys, uniform=True)
                fcell = (B.codes == topc[:, None]).astype(np.int8) if i is not None else None
            else:
                pl = labs[feat]
                keys = [B.lrow] if src == "E1" else ([B.loc, B.date] if src == "TS" else [B.loc])
                i = s7_pick(pl, cont[feat], keys, balanced=bal)
                fcell = (pl == 1).astype(np.int8)
            if i is None:
                doc["picks"][f"{flag}|{src}"] = None
                continue
            dm = {run: np.mean([B.dep[(run, s)][i].astype(np.float64) for s in SAVES], 0) for run in RUNS}
            fm = fcell[i][:NC - 1] == 1
            info = {"block": i, "feature_cells": int(fm.sum()),
                    "mean_depth_feature": {r: float(v[:NC - 1][fm].mean()) for r, v in dm.items()},
                    "mean_depth_other": {r: float(v[:NC - 1][~fm].mean()) for r, v in dm.items()}}
            if src == "BEN":
                row = int(bsamp[int(B.loc[i])])
                pos = int(bidx.loc[row, "pos"])
                info.update({"ben_row": row, "patch_id": str(bidx.loc[row, "patch_id"]), "tortilla_pos": pos})
                s2 = np.asarray(S2B[pos], np.float64)
                img = np.stack([stretch(s2[k]) for k in (3, 2, 1)], -1) if m == 1 else stretch(np.asarray(S1B[pos][1]))
                lab = np.asarray(L1V[l1pos[row]])
                labmap, lcols, lnames = lab, L1_HEX, L1_NAMES
                name = f"BEN val, patch {bidx.loc[row, 'patch_id'][-22:]}"
            else:
                row = int(B.lrow[i])
                R = tm_rasters(row)
                info.update({"val_row": row, "stem": str(R["stem"])})
                if src == "TS":
                    info.update({"location": int(B.loc[i]), "date_index": int(B.date[i])})
                img = np.stack([stretch(R["s2"][k]) for k in (3, 2, 1)], -1) if m != 2 else stretch(R["s1"][0])
                labmap, lcols, lnames = R["lulc"], LULC_HEX, LULC_NAMES
                name = (f"E1, val row {row}" if src == "E1" else
                        f"time series, location {int(B.loc[i])}, date {int(B.date[i])}")
            info["row_label"] = name
            doc["picks"][f"{flag}|{src}"] = info
            rows.append((name, img, labmap, lcols, lnames, dm, fcell[i]))
        if not rows:
            continue
        fig, ax = plt.subplots(len(rows), 5, figsize=(13.5, 2.9 * len(rows) + 0.9), squeeze=False,
                               gridspec_kw={"wspace": 0.12, "hspace": 0.32})
        for r, (name, img, labmap, lcols, lnames, dm, fc) in enumerate(rows):
            ax[r, 0].imshow(img, cmap="gray" if img.ndim == 2 else None, interpolation="nearest")
            ax[r, 0].set_ylabel(name, fontsize=8.5)
            ax[r, 1].imshow(labmap, cmap=ListedColormap(lcols), vmin=-0.5, vmax=len(lcols) - 0.5,
                            interpolation="nearest")
            present = [k for k in np.unique(labmap) if 0 <= k < len(lnames)]
            ax[r, 1].text(0.5, -0.04, ", ".join(lnames[k] for k in present), transform=ax[r, 1].transAxes,
                          fontsize=6.5, ha="center", va="top", color="#333333", wrap=True)
            for c, run in enumerate(RUNS):
                g = dm[run].copy()
                g[NC - 1] = np.nan
                im = ax[r, 2 + c].imshow(g.reshape(14, 14), cmap=cmap, vmin=1, vmax=3, interpolation="nearest")
                fcg = fc.reshape(14, 14)
                for (yy, xx) in zip(*np.nonzero(fcg)):
                    if yy * 14 + xx < NC - 1:
                        ax[r, 2 + c].add_patch(plt.Rectangle((xx - .5, yy - .5), 1, 1, fill=False, ec="#E8A33D",
                                                             lw=0.9))
                fm = fc[:NC - 1] == 1
                ax[r, 2 + c].set_title(f"{run}: {np.nanmean(g[:NC - 1][fm]):.2f} on, "
                                       f"{np.nanmean(g[:NC - 1][~fm]):.2f} off", fontsize=8)
            for c in range(5):
                ax[r, c].set_xticks([])
                ax[r, c].set_yticks([])
        ax[0, 0].set_title("image" + (" (S1 VV)" if m == 2 else " (S2 RGB)"), fontsize=8.5)
        ax[0, 1].set_title("land cover", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax[:, 2:].ravel().tolist(), shrink=0.6, pad=0.01)
        cb.set_label("time-mean depth (passes)", fontsize=8)
        what = {"water": "water cells", "trees": "tree cells", "uniform": "cells holding the block's top code"}[feat]
        fig.suptitle(f"{flag} {feat} in {MODS[m]}: depth per cell, mean of saves 990, 1980, 3300; orange = {what}; "
                     + ("picked post hoc: the fraction closest to one half (S7b)" if bal else
                        "picked by rule: the highest fraction (F-A4 §7)"), fontsize=9.5)
        fig.savefig(OUT / f"fig_s7{'b' if bal else ''}_{flag}_{feat}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(flag, "figure", len(rows), "rows", round(time.time() - t0), "s", flush=True)
    doc["seconds"] = round(time.time() - t0)
    (OUT / f"s7{'b' if bal else ''}_picks.json").write_text(json.dumps(clean(doc), indent=1) + "\n")
    return 0


def cmd_selftest(a):
    """Synthetic depths on E1's real S2L2A blocks and labels; R = R42's real draw, A42 and A43 = fresh uniform draws
    plus a plant. One mechanism per scenario, because the real features overlap (water is homogeneous, has few
    trees, ...), so a plant on one feature moves the marginal statistics of the others:
      cell:  -0.5 on water cells                  -> water cell-level (within yes, between no), context (within-code)
      image: +0.6 x the block's trees fraction     -> trees image-level (between yes, within no)
      code:  +0.5 on codes whose cells are > 10% built -> built carried by the code (pool yes, within-code no)
      mixed: all three                             -> the cell-level partial finds water, the image-level partial trees
      null:  no plant                              -> nothing passes, and no cell is confirmed"""
    P2 = P2mod()
    t0 = time.time()
    LB = Labels()
    e1, G = load_e1()
    th = thresholds(e1, LB)
    W = P2.boot_w(G, seed=SEED)
    B = e1[1]
    labs, cont, extra = features(B, LB, th)
    V = int(B.codes.max()) + 1
    bs = np.bincount(B.codes.ravel(), weights=cont["built"].ravel(), minlength=V) / np.maximum(
        np.bincount(B.codes.ravel(), minlength=V), 1)
    nn = np.bincount(B.codes.ravel(), minlength=V)
    codeset = (bs > 0.1) & (nn >= 20)     # 1,261 codes: 27% of built cells, 6.5% of the others (> 0.3: 8 codes)
    plants = {"cell": -0.5 * (labs["water"] == 1),
              "image": 0.6 * np.repeat(cont["trees"][:, :NC - 1].mean(1, keepdims=True), NC, 1),
              "code": 0.5 * codeset[B.codes]}
    plants["mixed"] = plants["cell"] + plants["image"] + plants["code"]
    plants["null"] = np.zeros((B.nb, NC))
    res = {}
    for name, plant in plants.items():
        dep = {}
        for k, run in enumerate(RUNS):
            for s in SAVES:
                if run == "R42":
                    dep[(run, s)] = B.dep[(run, s)].astype(np.float64)
                else:
                    sim = np.random.default_rng(100 * k + s).choice([1.0, 2.0, 3.0], size=(B.nb, NC))
                    dep[(run, s)] = sim + plant
        Bs = Blocks(1, dep, B.codes, B.lrow, B.group, B.date, B.loc)
        res[name] = read_dataset({1: Bs}, G, LB, th, W, f"selftest-{name}",
                                 controls=name in ("mixed", "null"))["S2L2A"]
        print(name, round(time.time() - t0), "s", flush=True)
    c, im, co, mx, nu = (res[k] for k in ("cell", "image", "code", "mixed", "null"))

    def conf(r):
        return {x["cell"]: x for x in confirm({"S2L2A": r}, {"S2L2A": r})["cells"] if x["readable"]}
    statk = ("within", "pool", "between", "within_code")
    checks = {
        "cell_water_within_neg": c["water"]["within"]["pass"] and c["water"]["within"]["sign"] < 0,
        "cell_water_between_not": not c["water"]["between"]["pass"],
        "cell_water_Q2_cell": c["water"]["Q2"] == "cell-level",
        "cell_water_Q3_context": c["water"]["Q3"] == "context",
        "cell_partial_water": c["S2_partial_cell"]["water"]["pass"] and c["S2_partial_cell"]["water"]["sign"] < 0,
        "cell_confirms_water": conf(c)["water|S2L2A"]["confirmed"],
        "image_trees_between_pos": im["trees"]["between"]["pass"] and im["trees"]["between"]["sign"] > 0,
        "image_trees_within_not": not im["trees"]["within"]["pass"],
        "image_trees_Q2_image": im["trees"]["Q2"] == "image-level",
        "image_partial_image_trees": im["S2_partial_image"]["trees"]["pass"]
        and im["S2_partial_image"]["trees"]["sign"] > 0,
        "image_partial_cell_trees_not": not im["S2_partial_cell"]["trees"]["pass"],
        "code_built_pool_pos": co["built"]["pool"]["pass"] and co["built"]["pool"]["sign"] > 0,
        "code_built_within_code_not": not co["built"]["within_code"]["pass"],
        "code_built_Q3_code": co["built"]["Q3"] == "code",
        "mixed_partial_cell_water": mx["S2_partial_cell"]["water"]["pass"]
        and mx["S2_partial_cell"]["water"]["sign"] < 0,
        "mixed_partial_image_trees": mx["S2_partial_image"]["trees"]["pass"]
        and mx["S2_partial_image"]["trees"]["sign"] > 0,
        "mixed_controls": mx["controls"]["C1_pass"] and mx["controls"]["C2_pass"],
        "null_passes_nothing": not any(v[k]["pass"] for f, v in nu.items() if f in CELL_FEATS + BLOCK_FEATS
                                       for k in statk if k in v),
        "null_partials_nothing": not any(v["pass"] for part in ("S2_partial_cell", "S2_partial_image")
                                         for v in nu[part].values()),
        "null_confirms_nothing": not any(x["confirmed"] for x in conf(nu).values()),
        "null_controls": nu["controls"]["C1_pass"] and nu["controls"]["C2_pass"],
    }
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    ok = all(checks.values())
    (OUT / "selftest.json").write_text(json.dumps(clean({"checks": checks, **res}), indent=1) + "\n")
    print("selftest", "PASS" if ok else "FAIL", round(time.time() - t0), "s")
    return 0 if ok else 1


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tmap")
    lb = sp.add_parser("labels")
    lb.add_argument("--workers", type=int, default=3)
    sp.add_parser("codefreq")
    sp.add_parser("gates")
    sp.add_parser("read")
    sp.add_parser("selftest")
    sp.add_parser("robust")
    sp.add_parser("s5ts")
    s5 = sp.add_parser("s5full")
    s5.add_argument("--gate-only", action="store_true")
    sp.add_parser("s5dates")
    s5e = sp.add_parser("s5e1")
    s5e.add_argument("--gate-only", action="store_true")
    tl = sp.add_parser("tlabels")
    tl.add_argument("--sets", nargs="*", choices=TASKS3)
    s3 = sp.add_parser("s3b")
    s3.add_argument("--sets", nargs="*", choices=TASKS3)
    sp.add_parser("s3bconfirm")
    sp.add_parser("s3bc1")
    s7 = sp.add_parser("s7")
    s7.add_argument("--rule", choices=("max", "balanced"), default="max")
    sp.add_parser("tables")
    sp.add_parser("figures")
    a = ap.parse_args()
    return {"tmap": cmd_tmap, "labels": cmd_labels, "codefreq": cmd_codefreq, "gates": cmd_gates,
            "read": cmd_read, "selftest": cmd_selftest, "robust": cmd_robust, "s5ts": cmd_s5ts, "s5full": cmd_s5full, "s5e1": cmd_s5e1,
            "s5dates": cmd_s5dates, "tlabels": cmd_tlabels, "s3b": cmd_s3b, "s3bconfirm": cmd_s3bconfirm, "s3bc1": cmd_s3bc1, "s7": cmd_s7, "tables": cmd_tables,
            "figures": cmd_figures}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
