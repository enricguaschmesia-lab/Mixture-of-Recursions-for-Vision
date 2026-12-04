#!/usr/bin/env python
"""Paper C, flagship 1, test I1: can the frozen universal map tokenizer carry the synthetic task families?
(docs/plans/paper_c_icl.md, "Tests before the plan", I1; its rule was written before any number here.)

    rows   (.venv) the 544 dev locations of val_clean at S2's draw dates t and t' (step 1's draw.json), their token
           rows, and each row's tar shard and stem from tok_index.parquet -> <out>/rows.json
    run    (a2seg, one GPU) the raw LULC, NDVI and DEM of those rows from val's own tars (none is offset: all are
           ssl4eos12 rows), centre-cropped to 224 (train_split.crop); each family's label maps; a palette per map
           (palette.shuffled_assignment over colours 1-31, seeded); rendered, encoded and decoded by the frozen
           `universal` arm at its fixed batch (run_fixed), each class scored by log-softmax at its colour (as
           decode.logit_scores), void masked, argmax (the nearest rule); pooled GEO-Bench-2 mIoU per family; the gates
           GI1-GI3; the rule (enter / coarsen once with a 7x7 mode filter / drop) -> <out>/i1.json, <out>/i1.md

Families (classes are each family's own ids; void, where there is one, is LULC's no data, class 0):
    L0          LULC, its fixed assignment (class c -> colour c): A2's own read, the reference
    F1          LULC's 9 classes, shuffled palette
    F2g{2..5}   LULC's 9 classes merged into g groups (ids 1..g) by a random surjection per map
    F3          one class drawn per map among those >= 1% of its scored pixels (id 2) against the rest (id 1)
    HNb{2,3,4}  NDVI cut at b-1 thresholds drawn per map from {0.1, ..., 0.8} without replacement (band index)
    HDb{2,3}    DEM cut at the scene's own quantiles (median; terciles)
    HCt{0.1,0.2} NDVI(t) - NDVI(t'): 0 loss (< -tau), 1 stable, 2 gain (> +tau)

    source .venv/bin/activate && python eo/experiments/paper_c/icl_families.py rows
    /data/enric/reports/paper_c/icl/kit/gpu_locked.sh i1 3600 a2seg eo/experiments/paper_c/icl_families.py run [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

VAL_CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
VAL_RAW = Path("/data/enric/data/TerraMesh/val")
DRAW = Path("/data/enric/reports/paper_c/step1/s2/draw.json")
OUT = Path("/data/enric/reports/paper_c/icl/i1")
SEED = 20261204
CROP = 224
BAR_MIOU, BAR_CLASS = 0.85, 0.70            # the rule
MODE_K = 7                                  # the one coarsening: a 7 x 7 mode filter on the label map
F3_MIN = 0.01                               # F3's class: >= 1% of the map's scored pixels
HN_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
HELD_COLOURS = (29, 30, 31)                 # the colours T1 would hold out (descriptive only here)
GI3_DROP, GI3_ROLL = 0.2, 0.3               # GI3: the next map's truth loses >= 0.2; the rolled palette reads < 0.3
CHUNK = 64                                  # maps per render / encode / decode chunk (a multiple of the batch, 16)
N_GATE = 64
FAMILIES = ("L0", "F1", "F2g2", "F2g3", "F2g4", "F2g5", "F3", "HNb2", "HNb3", "HNb4", "HDb2", "HDb3", "HCt0.1",
            "HCt0.2")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


# ============================================================================== rows (.venv)
def cmd_rows(out: Path) -> None:
    import pandas as pd
    from eo.eval import temporal as ET
    from eo.terramesh_tok import clean
    temporal, _ = ET.dev_temporal(VAL_CLEAN, vocab="nc")
    queries = [int(q) for q in temporal.location_ids]
    dr = json.loads(DRAW.read_text())
    if dr["q"] != queries:
        raise SystemExit("S2's draw is not over val_clean's dev locations in their order")
    idx = pd.read_parquet(VAL_CLEAN / "tok_index.parquet")
    if not (idx.row.values == np.arange(len(idx))).all():
        raise SystemExit("tok_index rows are not 0..n-1")
    labels = clean.load_labels(VAL_CLEAN).set_index("row")
    recs = []
    for i, q in enumerate(queries):
        r = [int(x) for x in temporal.rows(q)]
        t, tp = int(dr["t"][i]), int(dr["t_prime"][i])
        rec = {"i": i, "q": q, "t": t, "t_prime": tp, "row_t": r[t], "row_tp": r[tp]}
        for k, row in (("t", r[t]), ("tp", r[tp])):
            rec[f"stem_{k}"] = str(idx.stem.iloc[row])
            rec[f"shard_{k}"] = str(idx.source_shard.iloc[row])
            if idx.corpus.iloc[row] != "ssl4eos12" or bool(labels.offset.loc[row]):
                raise SystemExit(f"row {row}: corpus {idx.corpus.iloc[row]}, offset {labels.offset.loc[row]}")
        recs.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    blob = {"what": "I1's rows: val_clean's dev locations at S2's draw dates t and t'", "draw": str(DRAW),
            "draw_sha256": sha256_bytes(DRAW.read_bytes()), "tok_index": str(VAL_CLEAN / "tok_index.parquet"),
            "n": len(recs), "all_ssl4eos12_no_offset": True, "rows": recs}
    (out / "rows.json").write_text(json.dumps(blob, indent=1))
    print(f"{len(recs)} rows -> {out / 'rows.json'}; e.g. {recs[0]}", flush=True)


# ============================================================================== raw maps (a2seg)
def read_members(mod: str, shard: str, stems: set) -> dict:
    """{stem: (224, 224) array} of the wanted members of one of val's raw tars, centre-cropped as the contract crops."""
    from eo.terramesh_tok import io as tio
    from eo.terramesh_tok import train_split as TS
    out = {}
    with tarfile.open(VAL_RAW / mod / shard) as tf:
        for m in tf:
            if not m.name.endswith(".zarr.zip"):
                continue
            stem = m.name[: -len(".zarr.zip")]
            if stem not in stems:
                continue
            arr = tio._decode_zarr_zip(tf.extractfile(m).read(), "bands")
            out[stem] = np.asarray(TS.crop(arr)).reshape(CROP, CROP)
    missing = stems - set(out)
    if missing:
        raise SystemExit(f"{mod}/{shard}: {len(missing)} wanted members absent, e.g. {sorted(missing)[:2]}")
    return out


def load_raw(rows: list) -> dict:
    need: dict = {}
    for r in rows:
        for mod, k in (("LULC", "t"), ("NDVI", "t"), ("DEM", "t"), ("NDVI", "tp")):
            need.setdefault((mod, r[f"shard_{k}"]), set()).add(r[f"stem_{k}"])
    got: dict = {}
    for (mod, shard), stems in sorted(need.items()):
        for stem, a in read_members(mod, shard, stems).items():
            got[(mod, stem)] = a
    lulc = np.stack([got[("LULC", r["stem_t"])] for r in rows]).astype(np.int64)
    ndvi = np.stack([got[("NDVI", r["stem_t"])] for r in rows]).astype(np.float32)
    ndvi_tp = np.stack([got[("NDVI", r["stem_tp"])] for r in rows]).astype(np.float32)
    dem = np.stack([got[("DEM", r["stem_t"])] for r in rows]).astype(np.float32)
    for name, a in (("NDVI", ndvi), ("NDVI t'", ndvi_tp), ("DEM", dem)):
        if not np.isfinite(a).all():
            raise SystemExit(f"{name}: {int((~np.isfinite(a)).sum())} non-finite pixels; the families define no void")
    if lulc.min() < 0 or lulc.max() > 9:
        raise SystemExit(f"LULC values outside 0..9: {np.unique(lulc)}")
    return {"lulc": lulc, "ndvi": ndvi, "ndvi_tp": ndvi_tp, "dem": dem}


# ============================================================================== the families
def family_rng(name: str) -> np.random.Generator:
    return np.random.default_rng([SEED, FAMILIES.index(name)])


def family_gen(name: str):
    import torch
    return torch.Generator().manual_seed(SEED * 100 + FAMILIES.index(name))


def build_family(name: str, raw: dict):
    """-> (labels (N, 224, 224) int64, n_classes, ignore, kept (N,) bool, draws per map)."""
    lulc, ndvi, ndvi_tp, dem = raw["lulc"], raw["ndvi"], raw["ndvi_tp"], raw["dem"]
    n = len(lulc)
    rng = family_rng(name)
    kept = np.ones(n, dtype=bool)
    draws: list = []
    if name in ("L0", "F1"):
        return lulc.copy(), 10, 0, kept, draws
    if name.startswith("F2g"):
        g = int(name[3:])
        lab = np.empty_like(lulc)
        for i in range(n):
            while True:
                grp = rng.integers(1, g + 1, 9)
                if len(set(grp.tolist())) == g:
                    break
            m = np.concatenate([[0], grp])
            lab[i] = m[lulc[i]]
            draws.append(grp.tolist())
        return lab, g + 1, 0, kept, draws
    if name == "F3":
        lab = np.zeros_like(lulc)
        for i in range(n):
            cnt = np.bincount(lulc[i].ravel(), minlength=10)[1:]
            tot = cnt.sum()
            elig = [c + 1 for c in range(9) if tot > 0 and cnt[c] / tot >= F3_MIN]
            if not elig:
                kept[i] = False
                draws.append(None)
                continue
            c = int(rng.choice(elig))
            lab[i] = np.where(lulc[i] == 0, 0, np.where(lulc[i] == c, 2, 1))
            draws.append(c)
        return lab, 3, 0, kept, draws
    if name.startswith("HNb"):
        b = int(name[3:])
        lab = np.empty_like(lulc)
        for i in range(n):
            th = np.sort(rng.choice(np.asarray(HN_GRID), b - 1, replace=False))
            lab[i] = np.digitize(ndvi[i], th)
            draws.append(th.round(2).tolist())
        return lab, b, None, kept, draws
    if name.startswith("HDb"):
        b = int(name[3:])
        lab = np.empty_like(lulc)
        for i in range(n):
            q = np.quantile(dem[i], [j / b for j in range(1, b)])
            lab[i] = np.digitize(dem[i], q)
            draws.append(q.round(3).tolist())
        return lab, b, None, kept, draws
    if name.startswith("HCt"):
        tau = float(name[3:])
        d = ndvi - ndvi_tp
        lab = np.ones_like(lulc)
        lab[d < -tau] = 0
        lab[d > tau] = 2
        return lab, 3, None, kept, draws
    raise ValueError(name)


def assignment(name: str, n_maps: int, n_classes: int, ignore):
    import torch
    from eo.maps import palette as P
    if name == "L0":
        return torch.as_tensor(P.TASKS["lulc"].assign, dtype=torch.long)[None].repeat(n_maps, 1)
    return P.shuffled_assignment(n_maps, n_classes, ignore, generator=family_gen(name))


def rolled(assign, n_classes: int, ignore):
    """Each scored class's colour moved to the next scored class (void stays void): GI3's rolled palette."""
    scored = [c for c in range(n_classes) if c != ignore]
    out = assign.clone()
    out[:, scored] = assign[:, scored[1:] + scored[:1]]
    return out


def mode_filter(labels, n_classes: int, ignore, k: int = MODE_K):
    """(B, H, W) -> the k x k mode of the non-void classes at each pixel (ties: the lowest id); void stays void."""
    import torch
    import torch.nn.functional as F
    oh = F.one_hot(labels.long(), n_classes).permute(0, 3, 1, 2).float()
    if ignore is not None:
        oh[:, ignore] = 0
    cnt = F.avg_pool2d(oh, k, stride=1, padding=k // 2, count_include_pad=False)
    mode = cnt.argmax(1)
    if ignore is not None:
        mode = torch.where(labels.long() == ignore, labels.long(), mode)
    return mode


# ============================================================================== the read
def gather_scores(logits, assign):
    """(B, 32, S, S) palette logits, (B, n) per-map assignment -> (B, n, S, S) log-probability of each class's colour
    (decode.logit_scores with one assignment per map)."""
    import torch.nn.functional as F
    lp = F.log_softmax(logits.float(), dim=1)
    B, _, H, W = lp.shape
    return lp.gather(1, assign[:, :, None, None].expand(B, assign.shape[1], H, W))


def nearest(sc, ignore):
    from eo.maps import decode as D
    return D.snap_nearest(sc, ignore)


def read_maps(tok, labels, assign, n_classes: int, ignore, device: str) -> dict:
    """Render, encode, decode, score. -> preds, preds at the rolled palette, codes (all on CPU), seconds."""
    import torch
    from eo.maps import palette as P
    from eo.maps.tokenizers import run_fixed
    roll = rolled(assign, n_classes, ignore)
    preds, preds_r, codes = [], [], []
    t0 = time.time()
    for s in range(0, len(labels), CHUNK):
        lab = labels[s:s + CHUNK].to(device)
        a = assign[s:s + CHUNK].to(device)
        x = P.render(lab, assign[s:s + CHUNK].numpy(), tok.input_size)     # render takes the table on the host
        idx = run_fixed(tok.encode, x, tok.batch)
        logits = run_fixed(tok.decode, idx, tok.batch)
        preds.append(nearest(gather_scores(logits, a), ignore).to(torch.uint8).cpu())
        preds_r.append(nearest(gather_scores(logits, roll[s:s + CHUNK].to(device)), ignore).to(torch.uint8).cpu())
        codes.append(idx.to(torch.int32).cpu())
        del logits, x
    torch.cuda.synchronize()
    return {"pred": torch.cat(preds), "pred_roll": torch.cat(preds_r), "codes": torch.cat(codes),
            "seconds": time.time() - t0}


def confusion(gt, pred, n_classes: int, ignore, device: str) -> dict:
    from eo.maps import scoring as S
    c = S.Confusion(n_classes, ignore, device)
    for s in range(0, len(gt), CHUNK):
        c.update(gt[s:s + CHUNK].to(device), pred[s:s + CHUNK].to(device))
    return c.result()


def per_map_miou(gt, pred, n_classes: int, ignore, device: str) -> float:
    from eo.maps import scoring as S
    vals = []
    for i in range(len(gt)):
        c = S.Confusion(n_classes, ignore, device)
        c.update(gt[i:i + 1].to(device), pred[i:i + 1].to(device))
        vals.append(c.result()["mIoU"])
    return float(np.mean(vals))


def colour_accuracy(gt, pred, assign, ignore) -> dict:
    """Pixel accuracy by the colour of the pixel's true class: colours 1-28 against 29-31 (descriptive)."""
    import torch
    held = torch.zeros(32, dtype=torch.bool)
    held[list(HELD_COLOURS)] = True
    ok = {"seen": [0, 0], "held": [0, 0]}
    for s in range(0, len(gt), CHUNK):
        g = gt[s:s + CHUNK].long()
        p = pred[s:s + CHUNK].long()
        col = torch.gather(assign[s:s + CHUNK], 1, g.reshape(len(g), -1)).reshape(g.shape)
        valid = g != ignore if ignore is not None else torch.ones_like(g, dtype=torch.bool)
        h = held[col]
        for key, m in (("seen", valid & ~h), ("held", valid & h)):
            ok[key][0] += int(((p == g) & m).sum())
            ok[key][1] += int(m.sum())
    return {k: {"acc": (v[0] / v[1]) if v[1] else None, "pixels": v[1]} for k, v in ok.items()}


def passes(res: dict) -> bool:
    return res["mIoU"] >= BAR_MIOU and all(v >= BAR_CLASS for v in res["iou_per_class"] if v is not None)


def summary(res: dict) -> dict:
    return {k: res[k] for k in ("mIoU", "iou_per_class", "pixel_acc", "boundary_acc", "interior_acc",
                                "boundary_share", "classes_scored", "pixels")}


def read_family(name: str, tok, raw: dict, device: str) -> dict:
    import torch
    lab_np, n_cls, ignore, kept, draws = build_family(name, raw)
    lab = torch.as_tensor(lab_np[kept])
    assign = assignment(name, int(kept.sum()), n_cls, ignore)
    out = {"family": name, "n_maps": int(kept.sum()), "n_dropped_maps": int((~kept).sum()), "n_classes": n_cls,
           "ignore": ignore, "draws_sha256": sha256_bytes(json.dumps(draws).encode()),
           "assign_sha256": sha256_bytes(assign.numpy().tobytes()),
           "label_share": (np.bincount(lab_np[kept].ravel(), minlength=n_cls) / lab_np[kept].size).round(5).tolist()}
    for stage, gt in (("raw", lab), ("coarse", mode_filter(lab.to(device), n_cls, ignore).cpu())):
        r = read_maps(tok, gt, assign, n_cls, ignore, device)
        res = confusion(gt, r["pred"], n_cls, ignore, device)
        nxt = confusion(gt.roll(-1, 0), r["pred"], n_cls, ignore, device)
        rol = confusion(gt, r["pred_roll"], n_cls, ignore, device)
        out[stage] = {**summary(res), "passes": passes(res),
                      "per_map_mean_mIoU": per_map_miou(gt, r["pred"], n_cls, ignore, device),
                      "distinct_codes": int(torch.unique(r["codes"]).numel()),
                      "colour_accuracy": colour_accuracy(gt, r["pred"], assign, ignore),
                      "maps_per_s": len(gt) / r["seconds"],
                      "control_next_truth_mIoU": nxt["mIoU"], "control_rolled_palette_mIoU": rol["mIoU"],
                      "gi3": {"next_truth_drop": res["mIoU"] - nxt["mIoU"], "rolled": rol["mIoU"],
                              "fires": (res["mIoU"] - nxt["mIoU"] >= GI3_DROP) and rol["mIoU"] < GI3_ROLL}}
        if stage == "raw":
            out["coarse_changed_share"] = float((mode_filter(lab.to(device), n_cls, ignore).cpu() != lab).float().mean())
    if out["raw"]["passes"]:
        out["verdict"] = "enters"
    elif out["coarse"]["passes"]:
        out["verdict"] = "enters coarsened"
    else:
        out["verdict"] = "dropped"
    return out


# ============================================================================== gates
def gate_gi1(tok, lulc, device: str) -> dict:
    import torch
    from eo.maps import palette as P
    from eo.maps.tokenizers import run_fixed
    lab = torch.as_tensor(lulc[:N_GATE]).to(device)
    fixed = torch.as_tensor(P.TASKS["lulc"].assign, dtype=torch.long)
    per = fixed[None].repeat(len(lab), 1)
    x1 = P.render(lab, P.TASKS["lulc"].assign, tok.input_size)
    x2 = P.render(lab, per.numpy(), tok.input_size)
    c1 = run_fixed(tok.encode, x1, tok.batch)
    c2 = run_fixed(tok.encode, x2, tok.batch)
    same = torch.equal(x1, x2) and torch.equal(c1, c2)
    shift = per.clone()
    shift[0, 1:] = fixed[1:] + 1
    x3 = P.render(lab, shift.numpy(), tok.input_size)
    c3 = run_fixed(tok.encode, x3, tok.batch)
    fired = (not torch.equal(x3[0], x1[0])) and (not torch.equal(c3[0], c1[0])) and torch.equal(c3[1:], c1[1:])
    return {"check": "GI1 the per-map render equals the fixed path (RGB and codes)",
            "status": "PASS" if same and fired else "FAIL", "equal": same, "control_fired": fired,
            "detail": f"{len(lab)} maps; control: row 0 shifted by one colour differs in RGB and codes, the rest equal"}


def gate_gi2(tok, lulc, device: str) -> dict:
    import torch
    from eo.maps import harness as H
    from eo.maps import palette as P
    from eo.maps.tokenizers import run_fixed
    lab = torch.as_tensor(lulc[:N_GATE]).to(device)
    per = torch.as_tensor(P.TASKS["lulc"].assign, dtype=torch.long)[None].repeat(len(lab), 1)
    idx = run_fixed(tok.encode, P.render(lab, per.numpy(), tok.input_size), tok.batch)
    mine = gather_scores(run_fixed(tok.decode, idx, tok.batch), per.to(device))
    ref = H.class_scores(tok, idx, "lulc", "universal", "crop224")
    diff = float((mine - ref).abs().max())
    alt = gather_scores(run_fixed(tok.decode, idx, tok.batch), rolled(per, 10, 0).to(device))
    fired = not torch.equal(alt, ref)
    ok = torch.equal(mine, ref)
    return {"check": "GI2 the per-map scorer equals harness.class_scores on LULC's fixed palette",
            "status": "PASS" if ok and fired else "FAIL", "max_abs_diff": diff, "control_fired": fired,
            "detail": f"{len(lab)} maps; control: the assignment rolled by one class differs"}


# ============================================================================== run
def write_md(out: Path, rep: dict) -> None:
    lines = [f"# I1, the synthetic families through the universal map tokenizer ({rep['written']})", "",
             f"{rep['n_rows']} maps (val_clean dev locations at S2's draw date), card {rep['gpu']}, "
             f"seed {SEED}. Rule: mIoU >= {BAR_MIOU} and every class >= {BAR_CLASS}; else a {MODE_K}x{MODE_K} mode "
             "filter once; else dropped.", "",
             "| Family | maps | classes | mIoU | worst class | per-map mean | mIoU coarsened | worst | changed px | "
             "next-truth ctl | rolled ctl | GI3 | verdict |", "|" + "---|" * 13]
    for f in rep["families"]:
        r, c = f["raw"], f["coarse"]
        worst = min(v for v in r["iou_per_class"] if v is not None)
        cworst = min(v for v in c["iou_per_class"] if v is not None)
        lines.append(f"| {f['family']} | {f['n_maps']} | {f['n_classes'] - (f['ignore'] is not None)} | "
                     f"{r['mIoU']:.4f} | {worst:.4f} | {r['per_map_mean_mIoU']:.4f} | {c['mIoU']:.4f} | "
                     f"{cworst:.4f} | {f['coarse_changed_share']:.3f} | {r['control_next_truth_mIoU']:.3f} | "
                     f"{r['control_rolled_palette_mIoU']:.3f} | {'fires' if r['gi3']['fires'] else 'NO'} | "
                     f"**{f['verdict']}** |")
    lines += ["", "Gates: " + "; ".join(f"{g['check']}: {g['status']}" for g in rep["gates"]), "",
              "Colour accuracy (raw, pixels of classes on colours 1-28 vs 29-31): " +
              "; ".join(f"{f['family']} {f['raw']['colour_accuracy']['seen']['acc']:.4f} / "
                        f"{(f['raw']['colour_accuracy']['held']['acc'] or float('nan')):.4f}" for f in rep["families"])]
    (out / "i1.md").write_text("\n".join(lines) + "\n")


def cmd_run(out: Path, limit: int | None, only: list | None) -> None:
    import torch
    from eo.maps import frozen
    rows_blob = json.loads((out / "rows.json").read_text())
    rows = rows_blob["rows"][:limit] if limit else rows_blob["rows"]
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"{len(rows)} rows on {gpu}", flush=True)
    t0 = time.time()
    raw = load_raw(rows)
    print(f"raw maps read in {time.time() - t0:.1f} s", flush=True)
    tok = frozen.load("universal", device)
    gates = [gate_gi1(tok, raw["lulc"], device), gate_gi2(tok, raw["lulc"], device)]
    for g in gates:
        print(json.dumps(g), flush=True)
    fams = []
    for name in (only or FAMILIES):
        f = read_family(name, tok, raw, device)
        fams.append(f)
        r = f["raw"]
        print(f"{name}: mIoU {r['mIoU']:.4f} worst {min(v for v in r['iou_per_class'] if v is not None):.4f} "
              f"coarse {f['coarse']['mIoU']:.4f} ctl {r['control_next_truth_mIoU']:.3f}/"
              f"{r['control_rolled_palette_mIoU']:.3f} -> {f['verdict']} ({r['maps_per_s']:.1f} maps/s)", flush=True)
    gi3_all = all(f["raw"]["gi3"]["fires"] for f in fams)
    gates.append({"check": "GI3 the read can fail (every family: next truth -0.2, rolled palette < 0.3)",
                  "status": "PASS" if gi3_all else "FAIL",
                  "failed": [f["family"] for f in fams if not f["raw"]["gi3"]["fires"]]})
    rep = {"what": "Paper C ICL plan, test I1 (docs/plans/paper_c_icl.md)", "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "fork_commit": git_commit(), "gpu": gpu, "n_rows": len(rows), "limit": limit, "seed": SEED,
           "rows_sha256": sha256_bytes((out / "rows.json").read_bytes()),
           "rule": {"miou": BAR_MIOU, "class": BAR_CLASS, "coarsen": f"{MODE_K}x{MODE_K} mode filter, once"},
           "tokenizer": {k: v for k, v in getattr(tok, "frozen", {}).items()}, "gates": gates, "families": fams,
           "seconds": time.time() - t0,
           "all_gates_pass": all(g["status"] == "PASS" for g in gates)}
    out.mkdir(parents=True, exist_ok=True)
    name = "i1.json" if not limit and not only else f"i1_smoke_{len(rows)}.json"
    (out / name).write_text(json.dumps(rep, indent=1, default=str))
    if not limit and not only:
        write_md(out, rep)
    print(f"gates: {[g['status'] for g in gates]}; verdicts: {[(f['family'], f['verdict']) for f in fams]}; "
          f"{time.time() - t0:.0f} s -> {out / name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("rows", "run"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma-separated families (smoke runs)")
    a = ap.parse_args()
    if a.cmd == "rows":
        cmd_rows(a.out)
    else:
        cmd_run(a.out, a.limit, a.only.split(",") if a.only else None)


if __name__ == "__main__":
    main()
