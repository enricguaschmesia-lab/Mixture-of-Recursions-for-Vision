#!/usr/bin/env python
"""A2 Step 7.0l, test T6 (docs/plans/a2_segmentation.md, Step 7, "7.0l"; pre-registered 2026-11-29 before any of its
numbers): zero-shot, does the temporal pilot read PASTIS's date series better than the single-date base? `.venv`,
fp32 on the GTX Titan X (score_locked.sh), or CPU for the gate.

Both map-extended bases, with no fine-tune, teacher-forced on fold 4's PASTIS-7 input sequences (the prompt up to
BO_MAP, k = 0 views; eo/data/seg_dataset.py's layouts, arm b4375_224's spec, which does not touch the inputs):
  full            the seven groups [BO_Date d EO_Date][BO_S2L2A 196 EO_S2L2A] in date order, on the lattice;
  alone (j)       group j alone as a one-date sequence (seg_dataset DATES = (j,)): no other date before it;
  shuffled_dates  the seven days deranged, the images in place (the read's T1 control);
  shuffled_order  the seven groups deranged, each image with its own date block (T2's control).
Per view and group j: the mean full-softmax CE (the model's whole vocabulary, A1's forgetting measure) of the 196 S2
tokens of date j, each predicted from everything before it. A group is found in a prompt by its tokens (each group's
196 S2 codes, read from its one-date sequence; the gate checks they are unique within every view).

  H (history gain) = mean over j = 1..6 of CE_alone(j) - CE_full(j), per view; the statistic is H(pilot) - H(single),
  a bootstrap over the views (1,000 resamples, seed 0): gains iff >= 0.02 nats with the lower end > 0.
  Beside: CE_full and CE_alone per base and date; the change of the mean CE over all seven S2 blocks under
  shuffled_dates and under shuffled_order, per base, with the same bootstrap.
  Check: date 0 has the same context in `full` and `alone (0)`, so its CE must agree (|diff| <= 1e-4).

    python eo/experiments/segmentation/step70l_zeroshot.py [--limit N] [--device cuda|cpu] [--out DIR]
        [--bases single pilot] [--shift-labels]       # --shift-labels: the gate's broken control
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

BASE_ROOT = Path("/data/enric/runs/pretrain/a2_seg/base")
BASES = {"single": (BASE_ROOT / "b10cltrxnc_ext_map_nc_ckpt33000",
                    "6ed2e0cd8b7da5538f4823746c4c417e297ed530ccfee13b621c350d29fbb009"),
         "pilot": (BASE_ROOT / "b10cltrxnct_ext_map_nc_ckpt2960",
                   "e9caba474221966571a30a6a5f8f5f7288e3eb58cf362cb81898552c10db50f8")}
CONFIG = "eo_seg/s70j_b4375"
OUT = Path("/data/enric/reports/a2_seg/step70l/zeroshot")
N_GROUPS = 7
CONDS = ("full", "shuffled_dates", "shuffled_order")
N_BOOT, BOOT_SEED, MIN_GAIN, ID_TOL = 1000, 0, 0.02, 1e-4


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def s2_blocks(ids: np.ndarray, lo: int, hi: int) -> List[np.ndarray]:
    """The prompt indices of each S2 block's codes, in sequence order (codes = ids in [lo, hi))."""
    m = (ids >= lo) & (ids < hi)
    idx = np.flatnonzero(m)
    if len(idx) % 196:
        raise RuntimeError(f"{len(idx)} S2 codes, not a whole number of 196-token blocks")
    blocks = [idx[i:i + 196] for i in range(0, len(idx), 196)]
    for b in blocks:
        if b[-1] - b[0] != 195:
            raise RuntimeError("an S2 block's codes are not contiguous")
    return blocks


def token_ce(model, ids: torch.Tensor, pos: torch.Tensor, at: np.ndarray, device: str, shift: bool = False) -> np.ndarray:
    """Full-softmax CE (nats) of ids[t] from the logits at t - 1, for t in `at` (the gate's control: ids[t + 1])."""
    with torch.no_grad():
        out = model(input_ids=ids[None].to(device), position_ids=pos[None].to(device), use_cache=False)
        lg = out.logits[0].float()
        t = torch.as_tensor(at, device=device)
        tgt = ids.to(device)[t + 1] if shift else ids.to(device)[t]
        lp = torch.log_softmax(lg[t - 1], dim=-1)
        return (-lp.gather(1, tgt[:, None])[:, 0]).double().cpu().numpy()


def boot(x: np.ndarray, seed: int = BOOT_SEED) -> dict:
    """Mean of per-view values with a bootstrap over the views."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    d = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
            "share_positive": float((d > 0).mean()), "n": int(n)}


def call(b: dict) -> str:
    if b["mean"] >= MIN_GAIN and b["lo95"] > 0:
        return "gains"
    if b["mean"] <= -MIN_GAIN and b["hi95"] < 0:
        return "costs"
    return "level"


def read_base(name: str, views: np.ndarray, device: str, shift: bool) -> Dict[str, np.ndarray]:
    from eo.data import seg_dataset as SD
    from eo.finetune.init import build_finetuned
    path, want = BASES[name]
    got = sha256(path / "model.safetensors")
    if got != want:
        raise RuntimeError(f"{path}: model.safetensors {got[:12]}, not {want[:12]}")
    model, cfg = build_finetuned(CONFIG, None, device=device, overrides=[f"finetune.init_from={path}"])
    model.float()
    spec = SD.spec_from_cfg(cfg, "eval")
    dss = {c: SD.SegDataset(replace(spec, variant=c), max_length=None, seed=42) for c in CONDS}
    alone = [SD.SegDataset(replace(spec, dates=(j,)), max_length=None, seed=42) for j in range(N_GROUPS)]
    info = dss["full"].V.get_modality(SD.INPUT)
    lo, hi = int(info.codebook_offset), int(info.codebook_offset + info.codebook_size)
    n = len(views)
    ce = {c: np.full((n, N_GROUPS), np.nan) for c in CONDS + ("alone",)}
    order = np.full((n, N_GROUPS), -1, np.int64)       # shuffled_order: the group at each block position
    t0 = time.time()
    for i, v in enumerate(views):
        v = int(v)
        codes = []
        for j in range(N_GROUPS):                     # each group alone: its CE, and its codes to find it elsewhere
            ids, pos = alone[j].prompt(v, "full")
            b = s2_blocks(ids.numpy(), lo, hi)
            if len(b) != 1:
                raise RuntimeError(f"view {v} group {j}: {len(b)} S2 blocks in a one-date sequence")
            codes.append(ids.numpy()[b[0]])
            ce["alone"][i, j] = token_ce(model, ids, pos, b[0], device, shift).mean()
        keys = [c.tobytes() for c in codes]
        if len(set(keys)) != N_GROUPS:
            raise RuntimeError(f"view {v}: two groups share their S2 codes; groups cannot be found by tokens")
        for c in CONDS:
            ids, pos = dss[c].prompt(v, c)
            blocks = s2_blocks(ids.numpy(), lo, hi)
            if len(blocks) != N_GROUPS:
                raise RuntimeError(f"view {v} {c}: {len(blocks)} S2 blocks")
            per = token_ce(model, ids, pos, np.concatenate(blocks), device, shift).reshape(N_GROUPS, 196).mean(1)
            for k, b in enumerate(blocks):
                j = keys.index(ids.numpy()[b].tobytes())
                ce[c][i, j] = per[k]
                if c == "shuffled_order":
                    order[i, k] = j
                elif j != k:
                    raise RuntimeError(f"view {v} {c}: block {k} holds group {j}'s image")
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"  {name}: {i + 1}/{n} views ({time.time() - t0:.0f} s)", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {**{f"ce_{k}": v for k, v in ce.items()}, "order": order, "seconds": np.array(time.time() - t0)}


def summarise(R: Dict[str, Dict[str, np.ndarray]]) -> dict:
    s = {"rule": "A2 plan, Step 7, 7.0l, T6 (pre-registered 2026-11-29)", "min_gain_nats": MIN_GAIN}
    H = {}
    for b, r in R.items():
        h = (r["ce_alone"][:, 1:] - r["ce_full"][:, 1:]).mean(1)
        H[b] = h
        s[b] = {"H": boot(h),
                "ce_full_by_date": [float(x) for x in r["ce_full"].mean(0)],
                "ce_alone_by_date": [float(x) for x in r["ce_alone"].mean(0)],
                "gain_by_date": [float(x) for x in (r["ce_alone"] - r["ce_full"]).mean(0)],
                "shuffled_dates_minus_full": boot(r["ce_shuffled_dates"].mean(1) - r["ce_full"].mean(1)),
                "shuffled_order_minus_full": boot(r["ce_shuffled_order"].mean(1) - r["ce_full"].mean(1)),
                "date0_full_minus_alone_max_abs": float(np.abs(r["ce_full"][:, 0] - r["ce_alone"][:, 0]).max()),
                "seconds": float(r["seconds"])}
        s[b]["date0_identity_ok"] = bool(s[b]["date0_full_minus_alone_max_abs"] <= ID_TOL)
    if {"single", "pilot"} <= set(R):
        d = boot(H["pilot"] - H["single"])
        s["T6"] = {"H_pilot_minus_H_single": d, "call": call(d),
                   "meaning": {"gains": "temporal pretraining transfers zero-shot to PASTIS's series",
                               "level": "no measurable zero-shot transfer to PASTIS's series",
                               "costs": "the pilot reads PASTIS's history worse than the single-date base"}[call(d)]}
        for k in ("shuffled_dates_minus_full", "shuffled_order_minus_full"):
            a = R["pilot"]["ce_" + k.split("_minus")[0]].mean(1) - R["pilot"]["ce_full"].mean(1)
            b = R["single"]["ce_" + k.split("_minus")[0]].mean(1) - R["single"]["ce_full"].mean(1)
            s["T6"][f"{k}_pilot_minus_single"] = boot(a - b)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="the first N fold-4 views (the gate)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--expect-gpu", default=None)
    ap.add_argument("--bases", nargs="+", default=["single", "pilot"], choices=sorted(BASES))
    ap.add_argument("--shift-labels", action="store_true", help="the gate's broken control: score ids[t + 1]")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.device == "cuda" and a.expect_gpu and a.expect_gpu not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {torch.cuda.get_device_name(0)}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from eo.data import seg_dataset as SD
    import pandas as pd
    v = pd.read_parquet(SD.ROOT / "pastis" / "tok" / "views.parquet")
    views = v[(v.split == "val") & (v.k == 0)].view.values
    views = views if a.limit is None else views[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = {}
    for b in a.bases:
        R[b] = read_base(b, views, a.device, a.shift_labels)
        np.savez(out / f"per_view_{b}.npz", views=views, **R[b])
    s = summarise(R)
    s.update({"views": int(len(views)), "device": a.device,
              "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu",
              "shift_labels": bool(a.shift_labels), "config": CONFIG,
              "bases": {b: {"path": str(BASES[b][0]), "sha256": BASES[b][1]} for b in a.bases}})
    (out / "zeroshot.json").write_text(json.dumps(s, indent=1))
    for b in a.bases:
        print(f"{b}: H {s[b]['H']['mean']:+.4f} [{s[b]['H']['lo95']:+.4f}, {s[b]['H']['hi95']:+.4f}]; date-0 identity "
              f"max |diff| {s[b]['date0_full_minus_alone_max_abs']:.2e}")
    if "T6" in s:
        t = s["T6"]["H_pilot_minus_H_single"]
        print(f"T6: H(pilot) - H(single) = {t['mean']:+.4f} [{t['lo95']:+.4f}, {t['hi95']:+.4f}] -> {s['T6']['call']}")
    print(f"wrote {out}/zeroshot.json")


if __name__ == "__main__":
    main()
