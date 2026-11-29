#!/usr/bin/env python
"""A2 universal map tokenizer, U1 (plan: docs/plans/a2_universal_map_tokenizer.md, "U1", pre-registered 2026-11-28):
what do canonical pure codes cost in ceiling? `a2seg`, one GPU (by name), validation maps only.

    python eo/experiments/segmentation/umt_u1_canonical.py --arms b4375_224,aligned,c4375_224,b15360_224 \
        --expect-gpu "GTX TITAN X"

Per tokenizer and dataset (PASTIS fold 4, CloudSen12 val, LULC val; the harness's own renders, crops and codes):
  table   for each palette colour, the most common code among the pure blocks (every input pixel of the block that
          colour) of the dataset's `train_sub` renders; ties to the smaller id
  CP      every pure block of the val renders takes its colour's table code; mixed blocks keep theirs; a colour with
          no table entry keeps its codes (counted)
  control the table shifted by one colour (each pure block written as the next colour's table code)
The ceiling of each code set through the harness's scoring path (the frozen decoder, the arm's frozen rule, GEO-Bench-2's
mIoU on the native grid): Delta_CP = CP - original, per set and per class. Rule (U1): free iff Delta_CP >= -0.5 point
on all three sets, cheap iff >= -1.0 on all three, otherwise costly. Gate ZU1: the original codes reproduce the frozen
record's ceiling (1e-4: the records were read on an A100, and codes flip about 1 in 8,192 across cards); the control
loses >= 5 points on every set.
Output: /data/enric/reports/a2_seg/umt/u1/<arm>.json (tables included), read.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.experiments.segmentation import step1_B_tok as T  # noqa: E402
from eo.maps import decode as D, frozen, harness as H, palette as P, scoring as S, sets, tiling  # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/umt/u1")
DATASETS = ("pastis", "cloudsen12", "lulc")
CHUNK = {"pastis": 64, "lulc": 32, "cloudsen12": 4}
LUT = T.colour_lut()


def render_index(labels: np.ndarray, ds: str, pal: str, size: int, device: str) -> torch.Tensor:
    """Maps -> palette indices of the tokenizer inputs, (N * crops, size, size), exactly the harness's renders."""
    x = H.render_crops(labels, ds, pal, size, "crop224", device)
    return T.rgb_to_index(x, LUT.to(device))


def pure_blocks(idx: torch.Tensor, h: int, w: int):
    """(n, S, S) palette indices -> (pure (n, h, w) bool, colour (n, h, w) long; -1 where mixed)."""
    n, s = idx.shape[0], idx.shape[1] // h
    b = idx.reshape(n, h, s, w, s).permute(0, 1, 3, 2, 4).reshape(n, h, w, s * s)
    lo, hi = b.min(-1).values, b.max(-1).values
    pure = lo == hi
    return pure, torch.where(pure, lo, torch.full_like(lo, -1))


def table_from_train(tok, ds: str, pal: str, device: str):
    codes = H.tokens(tok, ds, "train_sub", pal, "crop224", cache=False, device=device)
    labels, _ = sets.load(ds, "train_sub")
    h, w = codes.shape[1:]
    n_crops = len(tiling.plan(ds, P.TASKS[ds].native, "crop224"))
    joint = {}
    for s in range(0, len(labels), CHUNK[ds]):
        ix = render_index(np.ascontiguousarray(labels[s:s + CHUNK[ds]]), ds, pal, tok.input_size, device)
        pure, col = pure_blocks(ix, h, w)
        c = torch.as_tensor(codes[s * n_crops:(s + len(ix) // n_crops) * n_crops], device=device).long()
        for k in torch.unique(col[pure]).tolist():
            sel = c[pure & (col == k)]
            joint.setdefault(int(k), []).append(torch.bincount(sel, minlength=tok.n_codes).cpu().numpy())
    table, counts = {}, {}
    for k, v in joint.items():
        tot = np.sum(v, 0)
        table[k] = int(np.argmax(tot))                    # argmax: the smaller id on a tie
        counts[k] = {"pure_blocks": int(tot.sum()), "distinct_codes": int((tot > 0).sum()),
                     "top_share": float(tot.max() / tot.sum())}
    return table, counts


def ceiling_of(tok, ds: str, pal: str, idx: np.ndarray, rule: dict, device: str) -> dict:
    """The harness's sweep loop on given codes: one rule, the val set."""
    task = P.TASKS[ds]
    labels, _ = sets.load(ds, "val")
    n_crops = len(tiling.plan(ds, task.native, "crop224"))
    conf = S.Confusion(task.n_classes, task.ignore, device)
    with torch.no_grad():
        for s in range(0, len(labels), CHUNK[ds]):
            gt = torch.as_tensor(np.ascontiguousarray(labels[s:s + CHUNK[ds]]), device=device).long()
            ib = torch.as_tensor(idx[s * n_crops:(s + len(gt)) * n_crops], device=device).long()
            out = H.class_scores(tok, ib, ds, pal, "crop224", with_votes=rule["rule"] == "vote")
            sc, votes = out if rule["rule"] == "vote" else (out, None)
            conf.update(gt, D.apply_rule(sc, task.ignore, rule, tok.output, votes))
    return conf.result()


def run_arm(arm: str, device: str) -> dict:
    tok = frozen.load(arm, device)
    pal = P.arm_palette(arm)
    rule = tok.frozen["rule"]
    rec_ceil = json.loads((frozen.FROZEN_ROOT / frozen.ALL[arm] / "record.json").read_text())["ceilings"] \
        if hasattr(frozen, "FROZEN_ROOT") else \
        json.loads((Path(tok.frozen["dir"]) / "record.json").read_text())["ceilings"]
    res = {"arm": arm, "frozen": tok.frozen["dir"], "rule": rule, "palette": pal, "gpu": torch.cuda.get_device_name(0),
           "sets": {}}
    for ds in DATASETS:
        t0 = time.time()
        table, tcounts = table_from_train(tok, ds, pal, device)
        codes = H.tokens(tok, ds, "val", pal, "crop224", cache=False, device=device)
        labels, _ = sets.load(ds, "val")
        h, w = codes.shape[1:]
        n_crops = len(tiling.plan(ds, P.TASKS[ds].native, "crop224"))
        cp, ctrl = codes.copy(), codes.copy()
        keys = sorted(table)
        nxt = {k: table[keys[(i + 1) % len(keys)]] for i, k in enumerate(keys)}
        n_pure = n_untab = 0
        for s in range(0, len(labels), CHUNK[ds]):
            ix = render_index(np.ascontiguousarray(labels[s:s + CHUNK[ds]]), ds, pal, tok.input_size, device)
            pure, col = pure_blocks(ix, h, w)
            pure, col = pure.cpu().numpy(), col.cpu().numpy()
            sl = slice(s * n_crops, s * n_crops + len(ix))
            for k in np.unique(col[pure]):
                m = pure & (col == k)
                if int(k) in table:
                    cp[sl][m] = table[int(k)]
                    ctrl[sl][m] = nxt[int(k)]
                else:
                    n_untab += int(m.sum())
            n_pure += int(pure.sum())
        r_orig = ceiling_of(tok, ds, pal, codes, rule, device)
        r_cp = ceiling_of(tok, ds, pal, cp, rule, device)
        r_ctrl = ceiling_of(tok, ds, pal, ctrl, rule, device)
        d = 100 * (r_cp["mIoU"] - r_orig["mIoU"])
        res["sets"][ds] = {
            "recorded_ceiling": rec_ceil[ds], "original": r_orig["mIoU"], "cp": r_cp["mIoU"], "control": r_ctrl["mIoU"],
            "delta_cp_points": d, "delta_control_points": 100 * (r_ctrl["mIoU"] - r_orig["mIoU"]),
            "per_class_original": r_orig.get("iou_per_class"), "per_class_cp": r_cp.get("iou_per_class"),
            "tokens": int(codes.size), "pure_tokens": n_pure, "pure_share": n_pure / codes.size,
            "pure_untabled": n_untab, "distinct_codes_original": int(len(np.unique(codes))),
            "distinct_codes_cp": int(len(np.unique(cp))), "table": {str(k): v for k, v in table.items()},
            "table_counts": {str(k): v for k, v in tcounts.items()}, "seconds": time.time() - t0}
        print(f"{arm}/{ds}: recorded {rec_ceil[ds]:.6f} original {r_orig['mIoU']:.6f} CP {r_cp['mIoU']:.6f} "
              f"(delta {d:+.2f} pt) control {r_ctrl['mIoU']:.6f}; pure share {n_pure / codes.size:.3f}", flush=True)
    return res


def read(arms: list[str]) -> dict:
    out = {"rule": "free iff delta_CP >= -0.5 point on all three sets; cheap iff >= -1.0 on all three; else costly",
           "gate_ZU1": {}, "arms": {}}
    for arm in arms:
        r = json.loads((OUT / f"{arm}.json").read_text())
        ds = r["sets"]
        dmin = min(ds[k]["delta_cp_points"] for k in DATASETS)
        label = "free" if dmin >= -0.5 else ("cheap" if dmin >= -1.0 else "costly")
        repro = {k: abs(ds[k]["original"] - ds[k]["recorded_ceiling"]) for k in DATASETS}
        ctrl = {k: ds[k]["delta_control_points"] for k in DATASETS}
        out["gate_ZU1"][arm] = {"reproduces_record_1e-4": all(v <= 1e-4 for v in repro.values()), "abs_diff": repro,
                                "control_loses_5pt": all(v <= -5.0 for v in ctrl.values()), "control_points": ctrl}
        out["arms"][arm] = {"label": label, "delta_cp_points": {k: ds[k]["delta_cp_points"] for k in DATASETS},
                            "pastis_free_or_cheap": ds["pastis"]["delta_cp_points"] >= -1.0,
                            "pure_share": {k: ds[k]["pure_share"] for k in DATASETS},
                            "distinct_codes": {k: (ds[k]["distinct_codes_original"], ds[k]["distinct_codes_cp"])
                                               for k in DATASETS}}
    out["gate_pass"] = all(g["reproduces_record_1e-4"] and g["control_loses_5pt"] for g in out["gate_ZU1"].values())
    (OUT / "read.json").write_text(json.dumps(out, indent=1))
    lines = ["# A2 universal map tokenizer, U1's read: canonical pure codes against the original codes", "",
             f"- gate ZU1: {'PASS' if out['gate_pass'] else 'FAIL'}", "",
             "| arm | set | recorded | original | CP | Δ_CP (pt) | control Δ (pt) | pure share | distinct codes → CP |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        r = json.loads((OUT / f"{arm}.json").read_text())
        for k in DATASETS:
            d = r["sets"][k]
            lines.append(f"| {arm} | {k} | {d['recorded_ceiling']:.4f} | {d['original']:.4f} | {d['cp']:.4f} | "
                         f"{d['delta_cp_points']:+.2f} | {d['delta_control_points']:+.2f} | {100 * d['pure_share']:.1f}% | "
                         f"{d['distinct_codes_original']} → {d['distinct_codes_cp']} |")
    lines += ["", "| arm | label | runs its U2 cell (PASTIS free or cheap) |", "|---|---|---|"]
    for arm in arms:
        a = out["arms"][arm]
        lines.append(f"| {arm} | **{a['label']}** | {a['pastis_free_or_cheap']} |")
    (OUT / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="b4375_224,aligned,c4375_224,b15360_224")
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--read-only", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.read_only:
        gpu = torch.cuda.get_device_name(0)
        if a.expect_gpu not in gpu:
            raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for arm in arms:
            if (OUT / f"{arm}.json").exists():
                continue
            r = run_arm(arm, "cuda")
            (OUT / f"{arm}.json").write_text(json.dumps(r, indent=1))
    read(arms)


if __name__ == "__main__":
    main()
