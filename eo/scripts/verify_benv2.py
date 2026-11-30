#!/usr/bin/env python
"""Gate for GEO-Bench-2's BigEarthNet v2 data (A4, BEN v2 Step 3; `a2seg` env). Every check has a control that fails it.

    python eo/scripts/verify_benv2.py                    # ZB1-ZB4, CPU
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python eo/scripts/verify_benv2.py --tokens   # + ZB5 on the card

ZB1  the file and the index: the recorded sha256 is GeoBenchV2 0.9's, the size is the Hub's, the split counts are
     20,000 / 4,000 / 4,000, and 300 random index rows carry the tortilla's patch_id at their position.
     Control: the same rows read one position off disagree.
ZB2  S1's order: after the contract's reorder, VV is brighter than VH in >= 95% of 500 train rows, and each band's
     mean is within 2 dB of BEN v1's (VV -12.37, VH -18.65). Control: the file's order fails both.
ZB3  labels: labels19.npy equals the multi-hot of the tortilla's names (GEO-Bench-2's spelling aliased) on 300 train
     and val rows; every test row is -1. Control: the names read without the alias raise, and a permuted class order
     disagrees.
ZB4  the contract's arithmetic: s2_input and s1_input equal an independent computation (bilinear, align_corners
     False, v1 stats; S1 reordered) to 1e-5 on 8 rows. Controls: reversed S2 bands and swapped S1 differ.
ZB5  (--tokens) the stored tokens: complete, inside the codebook, and rows 0-31 (the first batch of the first chunk)
     re-encoded on the same card equal the stored ones bit for bit. Control: the same rows through the broken input
     (S2 reversed, S1 swapped) differ on most tokens.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eo.geobench import benv2 as B  # noqa: E402
from eo.terramesh_tok import contract as C  # noqa: E402

HUB_SIZE = 9_099_097_346
BEN_V1_DB = {"VV": -12.37, "VH": -18.65}            # /data/enric/reports/ben/step1_roundtrip.json, S1_band_mean_dB
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def zb1(idx: pd.DataFrame) -> None:
    rec = (B.ROOT / "download.sha256").read_text().split()[0]
    size = B.FILE.stat().st_size
    counts = idx.split.value_counts().to_dict()
    df = B._taco()
    rows = np.sort(np.random.default_rng(0).choice(len(idx), 300, replace=False))
    tort = [str(df["patch_id"].values[r]) for r in rows]
    same = all(idx.patch_id.values[r] == t for r, t in zip(rows, tort))
    off = [str(df["patch_id"].values[(r + 1) % len(idx)]) for r in rows]
    ctrl = sum(idx.patch_id.values[r] == t for r, t in zip(rows, off))
    check("ZB1 file and index", rec == B.SHA256 and size == HUB_SIZE and counts == B.COUNTS and same,
          f"sha256 recorded {rec[:12]}…, size {size:,}, counts {counts}, 300 patch_ids match {same}")
    check("ZB1 control (one position off)", ctrl == 0, f"{ctrl} of 300 match one position off (must be 0)")


def zb2(idx: pd.DataFrame) -> None:
    s1 = np.load(B.PACKED / "S1_vhvv.npy", mmap_mode="r")
    rows = np.sort(np.random.default_rng(1).choice(idx.row.values[idx.split.values == "train"], 500, replace=False))
    x = np.asarray(s1[rows], np.float64)

    def stat(a):
        m = a.reshape(len(a), 2, -1).mean(-1)
        return float((m[:, 0] > m[:, 1]).mean()), float(m[:, 0].mean()), float(m[:, 1].mean())

    share, vv, vh = stat(B.s1_contract_order(x))
    ok = share >= 0.95 and abs(vv - BEN_V1_DB["VV"]) < 2 and abs(vh - BEN_V1_DB["VH"]) < 2
    check("ZB2 S1 order", ok, f"VV brighter in {share:.3f}; VV {vv:.2f} dB, VH {vh:.2f} dB (BEN v1 -12.37, -18.65)")
    cs, cvv, cvh = stat(x)
    cok = cs >= 0.95 and abs(cvv - BEN_V1_DB["VV"]) < 2 and abs(cvh - BEN_V1_DB["VH"]) < 2
    check("ZB2 control (file order)", not cok, f"as stored: 'VV' brighter in {cs:.3f}, {cvv:.2f} / {cvh:.2f} dB (must fail)")


def zb3(idx: pd.DataFrame) -> None:
    lab = np.load(B.TOK_ROOT / "labels19.npy")
    df = B._taco()
    tv = idx.row.values[idx.split.values != "test"]
    rows = np.sort(np.random.default_rng(2).choice(tv, 300, replace=False))
    names = {int(r): list(df["labels"].values[r]) for r in rows}
    same = all((lab[r] == B.multi_hot(names[r])).all() for r in rows)
    test_ok = bool((lab[idx.split.values == "test"] == -1).all())
    check("ZB3 labels", same and test_ok and lab.shape == (len(idx), B.N_CLASSES),
          f"300 train/val rows equal their names' multi-hot: {same}; every test row -1: {test_ok}")
    try:
        for r in rows:
            B.multi_hot(names[r], alias={})
        raised = False
    except KeyError:
        raised = True
    perm = np.roll(np.arange(B.N_CLASSES), 1)
    differ = sum(not (lab[r] == B.multi_hot(names[r])[perm]).all() for r in rows)
    check("ZB3 controls", raised and differ > 250,
          f"names without the alias raise: {raised}; a rolled class order disagrees on {differ} of 300")


def zb4(idx: pd.DataFrame) -> None:
    rows = np.arange(8)
    s2 = np.load(B.PACKED / "S2.npy", mmap_mode="r")[rows]
    s1 = np.load(B.PACKED / "S1_vhvv.npy", mmap_mode="r")[rows]
    m2 = torch.tensor(C.V1_TOK_MEAN["S2L2A"]).view(1, -1, 1, 1)
    d2 = torch.tensor(C.V1_TOK_STD["S2L2A"]).view(1, -1, 1, 1)
    ref2 = (F.interpolate(torch.tensor(s2.astype(np.float32)), size=(224, 224), mode="bilinear",
                          align_corners=False) - m2) / d2
    m1 = torch.tensor(C.V1_TOK_MEAN["S1GRD"]).view(1, -1, 1, 1)
    d1 = torch.tensor(C.V1_TOK_STD["S1GRD"]).view(1, -1, 1, 1)
    ref1 = (F.interpolate(torch.tensor(np.ascontiguousarray(s1[:, ::-1])), size=(224, 224), mode="bilinear",
                          align_corners=False) - m1) / d1
    got2 = B.s2_input(s2, device="cpu")
    got1 = B.s1_input(s1, device="cpu")[0]
    e2, e1 = float((got2 - ref2).abs().max()), float((got1 - ref1).abs().max())
    check("ZB4 contract arithmetic", e2 < 1e-5 and e1 < 1e-5, f"max |delta| S2 {e2:.2e}, S1 {e1:.2e}")
    c2 = float((B.s2_input(s2, device="cpu", band_perm=list(range(12))[::-1]) - ref2).abs().max())
    c1 = float((B.s1_input(s1, device="cpu", swap=True)[0] - ref1).abs().max())
    check("ZB4 controls", c2 > 0.1 and c1 > 0.1, f"reversed S2 {c2:.2f}, swapped S1 {c1:.2f} (must exceed 0.1)")


def zb5() -> None:
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    import tokenize_benv2 as TB
    from eo.terramesh_tok import tokenizers as T
    gpu = torch.cuda.get_device_name(0)
    rows = np.arange(32)
    for mod, ctrl in (("S2L2A", "reversed"), ("S1GRD", "swap")):
        d = B.TOK_ROOT / C.tok_dir_name(mod)
        meta = json.loads((d / "metadata.json").read_text())
        tokens, present = np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy")
        tok = T.build(mod, "cuda")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        again = TB.encode_fixed(tok, TB.encoder_input(mod, rows)[0])
        same = bool((again == np.asarray(tokens[rows])).all())
        ok = present.all() and int(np.asarray(tokens).max()) < C.CODEBOOK[mod] and same and meta.get("gpu") == gpu
        check(f"ZB5 {mod} tokens", ok, f"complete {bool(present.all())}, max {int(np.asarray(tokens).max())}, "
              f"rows 0-31 re-encoded equal: {same}, card {meta.get('gpu')} (now {gpu})")
        broken = TB.encode_fixed(tok, TB.encoder_input(mod, rows, control=ctrl)[0])
        frac = float((broken != np.asarray(tokens[rows])).mean())
        check(f"ZB5 {mod} control ({ctrl})", frac > 0.5, f"{frac:.3f} of tokens differ (must exceed 0.5)")
        del tok
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", action="store_true", help="also ZB5 (needs the card the tokens were written on)")
    a = ap.parse_args()
    idx = pd.read_parquet(B.TOK_ROOT / "index.parquet")
    zb1(idx)
    zb2(idx)
    zb3(idx)
    zb4(idx)
    if a.tokens:
        zb5()
    n_ok = sum(ok for _, ok, _ in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} pass")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
