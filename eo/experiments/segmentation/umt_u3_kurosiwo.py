#!/usr/bin/env python
"""A2 universal map tokenizer, U3 (plan: docs/plans/a2_universal_map_tokenizer.md, "U3", pre-registered 2026-11-28): a
held-out task's ceiling. KuroSiwo is the plan's held-out task: no tokenizer this plan trains sees a KuroSiwo map.
`a2seg`, one GPU by name. Only the train and val masks are read; the test split is never opened.

    python eo/experiments/segmentation/umt_u3_kurosiwo.py labels                 # val masks + a fixed train subset
    python eo/experiments/segmentation/umt_u3_kurosiwo.py read --expect-gpu "GTX TITAN X"

Data: GEO-Bench-2's aialliance/kuro_siwo (one tortilla, sha256 checked against GeoBenchV2 0.9's sha256str), masks
remapped by GeoBenchV2's CLASS_MAPPING (0 No Data, 1 No Water, 2 Permanent Water, 3 Flood). GeoBenchV2 0.9 has no
ignore index for KuroSiwo, so all four classes are scored, as CloudSen12's (A2 Step 2). Native 224 px, one crop a map.
Palette (decision 6's rule, palette._assign): Permanent Water reuses LULC's water colour (1); No Data, No Water and Flood
take colours 10, 11, 12.
Read, per tokenizer (b4375_224, b15360_224, aligned, c4375_224): the ceiling through the frozen decoder and its rule, with
the original codes and with canonical pure codes (U1's definition, the table from the train subset); per class; code
statistics (distinct codes, bits per token, the share of val tokens whose code the train subset never uses). Beside: one
class a cell at 14 x 14 and 28 x 28 (Route B's ceiling, majority per cell). Descriptive, deciding nothing.
Output: /data/enric/reports/a2_seg/umt/u3/{labels.json, read.json, read.md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

OUT = Path("/data/enric/reports/a2_seg/umt/u3")
TORTILLA = Path("/data/enric/data/geobench2/kuro_siwo/geobench_kuro_siwo.tortilla")
SHA = "4830fe6f23bf9750dee0c765850724b55026bf5d47cb67162d3ef7dcb04c3bbd"          # GeoBenchV2 0.9's sha256str
CLASS_MAPPING = {0: 1, 1: 2, 2: 3, 3: 0}                                          # GeoBenchV2 0.9 KuroSiwo
NAMES = ("No Data", "No Water", "Permanent Water", "Flood")
N_CLS, NATIVE = 4, 224
N_TRAIN_SUB = 1000
ARMS = ("b4375_224", "b15360_224", "aligned", "c4375_224")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cmd_labels(a):
    import rasterio
    import tacoreader
    OUT.mkdir(parents=True, exist_ok=True)
    got = sha256(TORTILLA)
    if got != SHA:
        raise SystemExit(f"{TORTILLA}: sha256 {got} != GeoBenchV2's {SHA}")
    taco = tacoreader.load(str(TORTILLA))
    split = taco["tortilla:data_split"].values
    rec = {"tortilla": str(TORTILLA), "sha256": got, "splits": {s: int((split == s).sum()) for s in np.unique(split)}}
    rng = np.random.default_rng(0)
    take = {"val": np.where(split == "validation")[0],
            "train_sub": np.sort(rng.choice(np.where(split == "train")[0], N_TRAIN_SUB, replace=False))}
    for name, idx in take.items():
        masks = []
        for i in idx:
            row = taco.read(int(i))
            with rasterio.open(row.read(4)) as s:
                m = s.read()[0].astype(np.int64)
            out = np.zeros_like(m)
            for o, n in CLASS_MAPPING.items():
                out[m == o] = n
            assert out.shape == (NATIVE, NATIVE), out.shape
            masks.append(out.astype(np.uint8))
        arr = np.stack(masks)
        np.save(OUT / f"kurosiwo_{name}.npy", arr)
        rec[name] = {"n": len(arr), "rows": [int(i) for i in idx], "sha256": sha256(OUT / f"kurosiwo_{name}.npy"),
                     "class_share": {NAMES[c]: float((arr == c).mean()) for c in range(N_CLS)}}
    assert not any(s == "test" for s in take), "the test split is never read"
    (OUT / "labels.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("val", "train_sub")}, indent=1),
          {k: rec[k]["class_share"] for k in take})


def load_labels(name: str) -> np.ndarray:
    rec = json.loads((OUT / "labels.json").read_text())
    p = OUT / f"kurosiwo_{name}.npy"
    if sha256(p) != rec[name]["sha256"]:
        raise SystemExit(f"{p} changed")
    return np.load(p)


def assignment():
    from eo.maps import palette as P
    return P._assign(N_CLS, None, {2: 1})


def encode(tok, labels: np.ndarray, device: str) -> np.ndarray:
    from eo.maps import palette as P
    from eo.maps.tokenizers import run_fixed
    out = []
    for s in range(0, len(labels), 64):
        x = P.render(torch.as_tensor(labels[s:s + 64], device=device), assignment(), tok.input_size, P.UNIVERSAL)
        out.append(run_fixed(tok.encode, x, tok.batch).int().cpu().numpy())
    return np.concatenate(out)


def miou_of(tok, codes: np.ndarray, labels: np.ndarray, rule: dict, device: str) -> dict:
    from eo.maps import decode as D, scoring as S
    from eo.maps.tokenizers import run_fixed
    conf = S.Confusion(N_CLS, None, device)
    with torch.no_grad():
        for s in range(0, len(labels), 32):
            ib = torch.as_tensor(codes[s:s + 32], device=device).long()
            out = run_fixed(tok.decode, ib, tok.batch)
            sc = D.to_native(D.logit_scores(out, assignment()), NATIVE)
            conf.update(torch.as_tensor(labels[s:s + 32], device=device).long(), D.apply_rule(sc, None, rule, tok.output))
    return conf.result()


def pure_of(labels: np.ndarray, size: int, grid: int):
    x = torch.from_numpy(labels.astype(np.int64))[:, None].float()
    cv = F.interpolate(x, size=(size, size), mode="nearest")[:, 0].long()
    s = size // grid
    b = cv.reshape(len(cv), grid, s, grid, s).permute(0, 1, 3, 2, 4).reshape(len(cv), grid, grid, s * s)
    lo, hi = b.min(-1).values, b.max(-1).values
    return (lo == hi).numpy(), lo.numpy()


def cell_ceiling(labels: np.ndarray, grid: int) -> dict:
    """One class a cell: the cell's majority class, upsampled nearest (Route B's ceiling)."""
    from eo.maps import scoring as S
    x = torch.from_numpy(labels.astype(np.int64))
    s = NATIVE // grid
    b = x.reshape(len(x), grid, s, grid, s).permute(0, 1, 3, 2, 4).reshape(len(x), grid, grid, s * s)
    maj = F.one_hot(b, N_CLS).sum(-2).argmax(-1)
    pred = maj.repeat_interleave(s, 1).repeat_interleave(s, 2)
    conf = S.Confusion(N_CLS, None, "cpu")
    conf.update(x, pred)
    return conf.result()


def entropy_bits(codes: np.ndarray) -> float:
    c = np.bincount(codes.ravel()).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def cmd_read(a):
    from eo.maps import frozen
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    val, tr = load_labels("val"), load_labels("train_sub")
    res = {"gpu": gpu, "assignment": list(assignment()), "classes": NAMES, "arms": {},
           "cells": {f"{g}x{g}": cell_ceiling(val, g) for g in (14, 28)}}
    for arm in ARMS:
        t0 = time.time()
        tok = frozen.load(arm, "cuda")
        rule = tok.frozen["rule"]
        cv, ct = encode(tok, val, "cuda"), encode(tok, tr, "cuda")
        g = cv.shape[1]
        pv, lv = pure_of(val, tok.input_size, g)
        pt, lt = pure_of(tr, tok.input_size, g)
        table = {}
        for c in range(N_CLS):
            m = pt & (lt == c)
            if m.any():
                table[c] = int(np.bincount(ct[m]).argmax())
        cp = cv.copy()
        for c, code in table.items():
            cp[pv & (lv == c)] = code
        orig, can = miou_of(tok, cv, val, rule, "cuda"), miou_of(tok, cp, val, rule, "cuda")
        seen = np.zeros(tok.n_codes, bool)
        seen[np.unique(ct)] = True
        rec = frozen.record(arm)
        res["arms"][arm] = {"tokens": int(g * g), "codes": tok.n_codes, "ceiling": orig["mIoU"], "ceiling_cp": can["mIoU"],
                            "delta_cp_points": 100 * (can["mIoU"] - orig["mIoU"]),
                            "per_class": orig["iou_per_class"], "per_class_cp": can["iou_per_class"],
                            "pixel_acc": orig["pixel_acc"], "boundary_acc": orig["boundary_acc"],
                            "distinct_codes_val": int(len(np.unique(cv))), "bits_per_token_val": entropy_bits(cv),
                            "val_tokens_unseen_in_train_sub": float((~seen[cv]).mean()),
                            "pure_share_val": float(pv.mean()), "cloudsen12_val_ceiling": rec["ceilings"]["cloudsen12"],
                            "pastis_f4_ceiling": rec["ceilings"]["pastis"], "seconds": time.time() - t0}
        print(f"{arm}: KuroSiwo val ceiling {orig['mIoU']:.4f} (CP {can['mIoU']:.4f}); per class "
              f"{[round(x, 3) if x is not None else None for x in orig['iou_per_class']]}; CloudSen12 "
              f"{rec['ceilings']['cloudsen12']:.4f}", flush=True)
    (OUT / "read.json").write_text(json.dumps(res, indent=1))
    L = ["# A2 universal map tokenizer, U3: KuroSiwo (held out) val ceilings", "",
         "| tokenizer | tokens | codes | KuroSiwo val | CP | per class (No Data, No Water, Perm. Water, Flood) | "
         "CloudSen12 val | PASTIS f4 | val tokens unseen in train_sub | bits/token |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, r in res["arms"].items():
        pc = ", ".join(f"{100 * x:.1f}" if x is not None else "-" for x in r["per_class"])
        L.append(f"| {arm} | {r['tokens']} | {r['codes']} | {r['ceiling']:.4f} | {r['ceiling_cp']:.4f} | {pc} | "
                 f"{r['cloudsen12_val_ceiling']:.4f} | {r['pastis_f4_ceiling']:.4f} | "
                 f"{100 * r['val_tokens_unseen_in_train_sub']:.2f}% | {r['bits_per_token_val']:.2f} |")
    for k, r in res["cells"].items():
        L.append(f"| one class a cell, {k} | | | {r['mIoU']:.4f} | | "
                 f"{', '.join(f'{100 * x:.1f}' if x is not None else '-' for x in r['iou_per_class'])} | | | | |")
    (OUT / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    r = sub.add_parser("read")
    r.add_argument("--expect-gpu", required=True)
    a = ap.parse_args()
    {"labels": cmd_labels, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
