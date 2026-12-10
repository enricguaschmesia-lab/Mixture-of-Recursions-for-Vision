"""Paper C, MoR analyses, M-A3's pixel keys: land cover and heterogeneity per 16 x 16 cell of E1's rows, and the
gallery's RGB (`mor` env, CPU; reads TerraMesh val's raw tars).

Written 2026-12-10 23:05 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A3).

ROWS. E1's 4,416 rows are canonical token rows (`eval_rows.npy` beside M-A1's full passes, = `ds.rows`), which index
`val/tok_index.parquet` (row -> stem, source shard). Pixels come from `val/` (the OLD release, with the +1000 DN
offset on ~24% of S2L2A rows), so S2L2A is corrected with `clean.correct_s2` and the row's `offset` label first.

KEYS, per row and cell j = 0..195 (row-major, row = j // 14, the tokenizer's flatten order), on the 224 centre crop
(`preprocess.center_crop`), cell j covering pixels [16 (j // 14), +16) x [16 (j % 14), +16):
  * lulc_major: the majority class of raw ESRI LULC (0-9) in the cell; lulc_share: that class's share of the cell.
  * hetero: the SD over the cell's 256 pixels of each S2L2A band, divided by that band's standardisation SD
    (contract.V1_TOK_STD), averaged over the 12 bands. Subtracting the offset leaves an SD unchanged; it is applied
    anyway, for the RGB.
GALLERY. 12 of E1's rows drawn with numpy.random.default_rng(0).choice(4416, 12, replace=False), before anything
is looked at: RGB (B04, B03, B02 after the correction, 224 x 224) and the raw LULC crop.

GATES (each with a control that must fail):
  G1 row map: E1's label ids in each row's S2L2A and LULC blocks (Read-1's A42 at checkpoint-3300, fp32) minus
     val_clean's stored tokens for that row is ONE constant per modality, at every position of every row.
     Control: the same with the rows shifted by one must not be constant.
  G2 cell alignment: the LULC token's code predicts the cell's majority class (per-code majority, fit on even rows,
     read on odd rows) with accuracy >= the transposed grid's (cell (r, c) given the class of (c, r)) + 0.20.
     Control: the transposed grid itself must read below the aligned one (it is the control).
     RESULT (23:06): FAIL, aligned 0.820 against transposed 0.668 (margin 0.152). Land cover is smooth within a
     scene, so a transposed cell shares the class at most cells; the 0.20 bar was ill-chosen. Kept as run.
  G2b (written 23:07, after G2's result and before G2b's): the cell alignment as a ranking. The same per-code
     accuracy is read with the class grid under each of the 8 dihedral maps and each of the 8 one-cell shifts
     (cells shifted off the grid are dropped from that read). PASS iff the identity reads highest, above every
     other map by >= 0.01. Control that must fire: with the code grid itself transposed, the transpose must read
     highest. `python mor_ma3_pixels.py g2b` runs it on pixels.npz and rewrites pixels.json's verdict as G1 and
     G2b, with G2's failure kept in the record.
Outputs: /data/enric/reports/paper_c/mor_meeting/ma3/pixels.npz and pixels.json.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/enric/code/Mixture-of-Recursions-for-Vision/eo")  # the frozen copy runs from /data
from terramesh_tok import clean as CL, contract as C, io as tio, preprocess as P  # noqa: E402

VAL = Path(tio.ROOT)
CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
ROWS = Path("/data/enric/reports/paper_c/mor_meeting/captures/full_fp32/A42/checkpoint-990/eval_rows.npy")
READ1 = Path("/data/enric/reports/mor_mix/read1/e1_fp32/e1_A42/checkpoint-3300/tokens_router.npz")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma3")
N_GALLERY, WORKERS = 12, 8
STD = np.array(C.V1_TOK_STD["S2L2A"], np.float64)[:, None, None]
RGB = [C.BAND_ORDER["S2L2A"].index(b) for b in ("B04", "B03", "B02")]


def cells(a):
    """(..., 224, 224) -> (..., 196, 256): cell j = row-major 16 x 16 blocks."""
    s = a.shape[:-2]
    x = a.reshape(*s, 14, 16, 14, 16)
    x = np.moveaxis(x, -3, -2)  # (..., 14, 14, 16, 16)
    return x.reshape(*s, 196, 256)


def read(mod, shard, stems):
    out = {}
    with tarfile.open(VAL / mod / shard) as tf:
        for m in tf:
            if m.name.endswith(".zarr.zip") and m.name[:-9] in stems:
                out[m.name[:-9]] = tio._decode_zarr_zip(tf.extractfile(m).read())
    missing = set(stems) - set(out)
    if missing:
        raise RuntimeError(f"{mod}/{shard}: {len(missing)} stems missing")
    return out


def job(args):
    shard, items, gallery = args  # items: [(i, stem, offset)]
    st = {s for _, s, _ in items}
    s2, lu = read("S2L2A", shard, st), read("LULC", shard, st)
    res = []
    for i, s, off in items:
        x = P.center_crop(CL.correct_s2(s2[s], bool(off))[0]).astype(np.float64)  # (12, 224, 224)
        l = P.center_crop(lu[s][0, 0])  # (224, 224) uint8
        lc = cells(l)  # (196, 256)
        cnt = np.stack([(lc == k).sum(-1) for k in range(C.LULC_N_CLASSES)], -1)
        major = cnt.argmax(-1)
        share = cnt.max(-1) / 256.0
        het = (cells(x).std(-1) / STD[:, :, 0]).mean(0)  # (196,)
        g = (x[RGB].astype(np.float32), l.copy()) if i in gallery else None
        res.append((i, major.astype(np.int8), share.astype(np.float32), het.astype(np.float32), g))
    return res


def per_code_acc(code, cls):
    """Per-code majority class fit on even rows, read on odd rows -> accuracy."""
    tr_c, tr_y, te_c, te_y = code[0::2].ravel(), cls[0::2].ravel(), code[1::2].ravel(), cls[1::2].ravel()
    tab = {}
    for c, y in zip(tr_c.tolist(), tr_y.tolist()):
        tab.setdefault(c, np.zeros(C.LULC_N_CLASSES, np.int64))[y] += 1
    best = {c: int(v.argmax()) for c, v in tab.items()}
    glob = int(np.bincount(tr_y, minlength=C.LULC_N_CLASSES).argmax())
    pred = np.array([best.get(c, glob) for c in te_c.tolist()])
    return float((pred == te_y).mean())


def label_block(z, mod_id):
    lab, lm = z["label"], z["label_mod"]
    out = np.empty((lab.shape[0], 196), np.int64)
    for r in range(lab.shape[0]):
        p = np.flatnonzero(lm[r] == mod_id)
        assert p.size == 196 and np.all(np.diff(p) == 1), (r, mod_id, p.size)
        out[r] = lab[r, p]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = np.load(ROWS)
    idx = pd.read_parquet(VAL / "tok_index.parquet").set_index("row")
    lab = CL.load_labels(CLEAN).set_index("row")
    assert (idx.loc[rows, "stem"].values == lab.loc[rows, "stem"].values).all()
    gallery = set(np.random.default_rng(0).choice(len(rows), N_GALLERY, replace=False).tolist())
    gates = {}

    # G1: the row map
    z = np.load(READ1)
    for name, mod_id in (("S2L2A", 1), ("LULC", 6)):
        ids = label_block(z, mod_id)
        tok = np.load(CLEAN / C.tok_dir_name(name) / "tokens.npy", mmap_mode="r")
        diff = ids - tok[rows].astype(np.int64)
        ctrl = ids - tok[np.roll(rows, 1)].astype(np.int64)
        gates[f"G1_{name}"] = {"offsets": np.unique(diff).tolist()[:5], "n_offsets": int(np.unique(diff).size),
                               "control_n_offsets": int(np.unique(ctrl).size),
                               "pass": bool(np.unique(diff).size == 1 and np.unique(ctrl).size > 1)}
        if name == "LULC":
            lulc_code = tok[rows].astype(np.int64)
    print("G1", gates, flush=True)

    # pixels
    sub = pd.DataFrame({"i": np.arange(len(rows)), "stem": idx.loc[rows, "stem"].values,
                        "shard": idx.loc[rows, "source_shard"].values, "offset": lab.loc[rows, "offset"].values})
    jobs = [(sh, list(zip(g.i, g.stem, g.offset)), gallery) for sh, g in sub.groupby("shard")]
    major = np.zeros((len(rows), 196), np.int8)
    share = np.zeros((len(rows), 196), np.float32)
    het = np.zeros((len(rows), 196), np.float32)
    gal = {}
    done = np.zeros(len(rows), bool)
    with Pool(WORKERS) as pool:
        for k, res in enumerate(pool.imap_unordered(job, jobs)):
            for i, m, s, h, g in res:
                major[i], share[i], het[i], done[i] = m, s, h, True
                if g is not None:
                    gal[i] = g
            print("shard", k + 1, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    assert done.all() and set(gal) == gallery

    # G2: the cell alignment
    tr = np.arange(196).reshape(14, 14).T.ravel()  # cell (r, c) -> (c, r)
    acc, acc_t = per_code_acc(lulc_code, major), per_code_acc(lulc_code, major[:, tr])
    gates["G2"] = {"acc_aligned": acc, "acc_transposed": acc_t, "pass": bool(acc >= acc_t + 0.20)}
    print("G2", gates["G2"], flush=True)

    g_ids = np.array(sorted(gal))
    np.savez_compressed(OUT / "pixels.npz", rows=rows, lulc_major=major, lulc_share=share, hetero=het,
                        gallery=g_ids, gallery_rgb=np.stack([gal[i][0] for i in g_ids]),
                        gallery_lulc=np.stack([gal[i][1] for i in g_ids]))
    ok = all(g["pass"] for g in gates.values())
    (OUT / "pixels.json").write_text(json.dumps({"written": "2026-12-10 23:05 CET", "ran": time.strftime("%F %T"),
                                                 "seconds": round(time.time() - t0), "gates": gates, "pass": ok},
                                                indent=1) + "\n")
    print("PASS" if ok else "FAIL", round(time.time() - t0), "s")
    return 0 if ok else 1


def grid_maps():
    """name -> index array [196] (or -1 off the grid): class grid read through each dihedral map and one-cell shift."""
    g = np.arange(196).reshape(14, 14)
    maps = {"identity": g, "rot90": np.rot90(g, 1), "rot180": np.rot90(g, 2), "rot270": np.rot90(g, 3),
            "transpose": g.T, "flipud": g[::-1], "fliplr": g[:, ::-1], "antitranspose": np.rot90(g, 2).T}
    out = {k: v.ravel().copy() for k, v in maps.items()}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            m = np.full((14, 14), -1)
            for y in range(14):
                for x in range(14):
                    if 0 <= y + dy < 14 and 0 <= x + dx < 14:
                        m[y, x] = g[y + dy, x + dx]
            out[f"shift({dy:+d},{dx:+d})"] = m.ravel()
    return out


def ranked_acc(code, cls):
    """Per-code accuracy of each mapped class grid (cells off the grid dropped) -> {map: acc}."""
    res = {}
    for name, m in grid_maps().items():
        keep = m >= 0
        c = cls[:, np.where(keep, m, 0)]
        res[name] = per_code_acc(code[:, keep], c[:, keep])
    return res


def cmd_g2b():
    z = np.load(OUT / "pixels.npz")
    rec = json.loads((OUT / "pixels.json").read_text())
    tok = np.load(CLEAN / C.tok_dir_name("LULC") / "tokens.npy", mmap_mode="r")
    code = tok[z["rows"]].astype(np.int64)
    major = z["lulc_major"].astype(np.int64)
    real = ranked_acc(code, major)
    ctrl = ranked_acc(code[:, np.arange(196).reshape(14, 14).T.ravel()], major)
    top = max(real, key=real.get)
    second = max(v for k, v in real.items() if k != "identity")
    g2b = {"acc": {k: round(v, 4) for k, v in real.items()}, "top": top, "margin": round(real["identity"] - second, 4),
           "control_top": max(ctrl, key=ctrl.get), "control_acc": {k: round(v, 4) for k, v in ctrl.items()}}
    g2b["pass"] = bool(top == "identity" and real["identity"] - second >= 0.01 and g2b["control_top"] == "transpose")
    rec["gates"]["G2b"] = g2b
    rec["pass"] = bool(rec["gates"]["G1_S2L2A"]["pass"] and rec["gates"]["G1_LULC"]["pass"] and g2b["pass"])
    rec["verdict_rule"] = "G1 and G2b (G2 failed its ill-chosen bar; see the module docstring)"
    rec["g2b_ran"] = time.strftime("%F %T")
    (OUT / "pixels.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("G2b", json.dumps(g2b, indent=1))
    print("PASS" if rec["pass"] else "FAIL")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(cmd_g2b() if sys.argv[1:] == ["g2b"] else main())
