#!/usr/bin/env python
"""MoR router inputs, router-pos (15 Dec 2026): the eval units and the read for P1-mx / P0-mx against A, R and U2.
The rule is the notes file's (/data/enric/reports/paper_c/mor_router_inputs/notes/router-pos.md, section 3, written
15 Dec 16:00 and amended 16:02, before any P run was submitted). `.venv`.

    python router_pos_read.py tasks --tag P1_42 --conf eo_mor_mx/p1_mx --ckpt <run>/checkpoint-3300   # TITAN V, fp16
    python router_pos_read.py read                                                                   # CPU

tasks: Read-1 item 3's unit (/data/enric/rcp_mormx/read1/read1_tasks.py), unchanged in what it measures: every eval set of
thread1_mix.build_eval (single, temporal and its three subsets, ben, pastis, cloudsen12, kurosiwo), in its micro-batches,
fp16 autocast, `eval_loss` = mean over micro-batches of the mean CE over labelled tokens, per label-frame class the CE
and depth counts, and per micro-batch the mean CE (paired reads). Added, for the descriptive read (3.6): per set, the
counts of the depth taken by (own_mod, own_row, own_col, block, tgt_mod) cell (CELL_FEATURES) at every labelled
position, from eo/train/router_inputs.features (any model: the features are the layout's, not the model's).
Outputs <out>/<tag>_c<ckpt>_<set>.json and <tag>_c<ckpt>_<set>_cells.npz.

read: the rule (notes 3.2-3.5) on E1 (eval_checkpoint.py's per-token arrays, TITAN V fp16) and map3 (the three map sets'
eval_loss), with the card control, the screen and the verdict; writes <runs>/read.json and read.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")

OUT = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-pos")
R1 = Path("/data/enric/reports/mor_mix/read1")
SETS = ("single", "temporal", "temporal_S2L2A", "temporal_S1GRD", "temporal_S2L2A_S1GRD", "ben", "pastis", "cloudsen12",
        "kurosiwo")
MAPS = ("pastis", "cloudsen12", "kurosiwo")
REFS = ("A42", "A43", "R42", "R43", "U2", "V5")
#: the joint kept for the descriptive read: the target's row and column follow from the own row and column inside a block
#: (k -> k + 1), and at a BO they are (0, 0) with tgt_mod naming the block, so these five carry nearly all seven
CELL_FEATURES = ("own_mod", "own_row", "own_col", "block", "tgt_mod")


# ================================================================================================================ tasks
def cmd_tasks(a):
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible card"
    name = torch.cuda.get_device_name(0)
    assert a.expect_gpu in name, f"card {name!r}, expected {a.expect_gpu!r}"
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    from eo.routing.telemetry import find_mor_layers
    from eo.scripts.eval_forgetting import build_temporal
    from eo.train import depth_table as DT
    from eo.train import router_inputs as RI
    from verify_mor_mx_eval import compose_cfg
    ck = Path(a.ckpt)
    step = int(ck.name.split("-")[1])
    t0 = time.time()
    cfg = compose_cfg(a.conf, ["thread1.replay.record=null"])
    sets = TM.build_eval(cfg)
    model, _, loaded = build_temporal(a.conf, ck, device="cuda")
    mor = find_mor_layers(model)
    layer = mor[0] if mor else None
    table = layer if (layer is not None and getattr(layer, "eo_table", None) is not None) else None
    key = MX.MixKey(int(model.config.vocab_size))
    NC = len(MX.CLASSES)
    grabbed = []
    if layer is not None:
        layer.register_forward_hook(lambda _m, _i, out: grabbed.append(out.token_expert_indices.detach()))
    a.out.mkdir(parents=True, exist_ok=True)
    shape = tuple(RI.SIZES[f] for f in CELL_FEATURES) + (3,)
    print(f"{a.tag} {ck} card {name} router_inputs {getattr(layer, 'mor_router_in', None) is not None}", flush=True)
    for sname in a.sets.split(","):
        tag = f"{a.tag}_c{step}_{sname}"
        if (a.out / f"{tag}.json").exists():
            print(f"skip {tag}", flush=True)
            continue
        ds = sets[sname]
        torch.manual_seed(0)
        nmb = len(ds) if not a.limit else min(a.limit, len(ds))
        ce_c = np.zeros(NC); n_c = np.zeros(NC, dtype=np.int64); dep_c = np.zeros((NC, 3), dtype=np.int64)
        cells = np.zeros(int(np.prod(shape)), dtype=np.int64)
        mb_mean, mb_n = [], []
        t1 = time.time()
        for i in range(nmb):
            mb = ds[i]
            inputs = {k: mb[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}
            mids = mb["modality_ids"].cuda()
            lab = mb["labels"][:, 1:].cuda()
            if table is not None:
                table.eo_table_slot = DT.slot_key_for(table.eo_table, inputs, mids)
                table.eo_table_seed = DT.draw_seed(table.eo_table["seed"], "eval", i, 0)
            grabbed.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs).logits
            cls = key.position_class(inputs["input_ids"], mids, inputs["attention_mask"])[:, :-1]
            valid = lab.ne(-100)
            ce = torch.zeros(valid.shape, device="cuda", dtype=torch.float32)
            for r in range(0, logits.shape[0], 2):
                v = valid[r:r + 2]
                if bool(v.any()):
                    lg = logits[r:r + 2, :-1][v].float()
                    ce[r:r + 2][v] = F.cross_entropy(lg, lab[r:r + 2][v], reduction="none")
                    del lg
            del logits
            n = int(valid.sum())
            mb_mean.append(float(ce.sum() / max(n, 1))); mb_n.append(n)
            cv = torch.where(valid, cls, torch.full_like(cls, -1))
            onehot = (cv.unsqueeze(-1) == torch.arange(NC, device="cuda"))
            ce_c += (onehot * ce.unsqueeze(-1)).sum((0, 1)).double().cpu().numpy()
            n_c += onehot.sum((0, 1)).cpu().numpy()
            if layer is not None:
                d = grabbed[-1].long()[:, :-1]
                for k in range(3):
                    dep_c[:, k] += (onehot & d.eq(k).unsqueeze(-1)).sum((0, 1)).cpu().numpy()
                f = RI.features(inputs["input_ids"], int(model.config.vocab_size))
                flat = torch.zeros_like(d)
                for fn in CELL_FEATURES:
                    flat = flat * RI.SIZES[fn] + f[fn][:, :-1]
                flat = flat * 3 + d
                cells += torch.bincount(flat[valid], minlength=cells.size).cpu().numpy()
            if table is not None:
                table.eo_table_slot = table.eo_table_seed = None
        res = {"run": a.tag, "ckpt": str(ck), "step": step, "conf": a.conf, "set": sname, "n_microbatches": nmb,
               "of": len(ds), "card": name, "load": str(loaded.get("load")), "eval_loss": float(np.mean(mb_mean)),
               "ce_token_mean": float(ce_c.sum() / max(n_c.sum(), 1)), "n_tokens": int(n_c.sum()),
               "classes": {MX.CLASSES[c]: {"n": int(n_c[c]), "ce": float(ce_c[c] / n_c[c]), "depth": dep_c[c].tolist()}
                           for c in range(NC) if n_c[c]},
               "mb_mean": mb_mean, "mb_n": mb_n, "seconds": round(time.time() - t1)}
        if layer is not None:
            np.savez_compressed(a.out / f"{tag}_cells.npz", cells=cells.reshape(shape), features=np.array(CELL_FEATURES))
        (a.out / f"{tag}.json").write_text(json.dumps(res) + "\n")
        print(f"{sname}: eval_loss {res['eval_loss']:.4f} token {res['ce_token_mean']:.4f} n {res['n_tokens']} "
              f"({nmb} mb, {res['seconds']} s)", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


# ================================================================================================================ read
def boot_mean(diff: np.ndarray, n: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def e1_rows(d: Path):
    """Per-row (sum CE, count) over image-token labels from eval_checkpoint.py's arrays (Read-1's E1 pooled)."""
    z = np.load(d / "tokens_router.npz")
    lm = z["label_mod"].astype(np.int64)
    ce = z["ce"].astype(np.float64)
    m = (lm >= 1) & (lm <= 6)
    return (ce * m).sum(1), m.sum(1)


def e1_unit(tag: str, fp: str = "fp16") -> Path:
    if tag in REFS:
        return R1 / f"e1_{fp}" / f"e1_{tag}" / "checkpoint-3300"
    return OUT / "e1" / f"e1_{tag}" / "checkpoint-3300"


def task_unit(tag: str, s: str) -> Path:
    return (R1 / "tasks" / f"{tag}_c3300_{s}.json") if tag in REFS else (OUT / "tasks" / f"{tag}_c3300_{s}.json")


def measures(tag: str):
    """{'E1': (per-row sums, counts) or None, 'map': {task: per-micro-batch means}}; None where a unit is missing."""
    out = {"E1": None, "map": {}, "sets": {}}
    d = e1_unit(tag)
    if (d / "tokens_router.npz").exists():
        out["E1"] = e1_rows(d)
    for s in SETS:
        p = task_unit(tag, s)
        if p.exists():
            j = json.loads(p.read_text())
            out["sets"][s] = j["eval_loss"]
            if s in MAPS:
                out["map"][s] = np.asarray(j["mb_mean"], dtype=np.float64)
    return out


def pooled(e1):
    s, n = e1
    return float(s.sum() / n.sum())


def paired(m_p, m_x, what: str):
    """(mean diff, lo, hi) of P - X on `what` (E1: ratio estimator over rows; map3: mean of per-task bootstraps)."""
    if what == "E1":
        (sp, npx), (sx, nx) = m_p["E1"], m_x["E1"]
        assert np.array_equal(npx, nx), "E1: the two units count different tokens per row"
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(sp), size=(10000, len(sp)))
        tot = npx[idx].sum(1)
        bs = (sp[idx].sum(1) - sx[idx].sum(1)) / tot
        return float((sp.sum() - sx.sum()) / npx.sum()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    rng = np.random.default_rng(0)
    means, draws = [], []
    for t in MAPS:
        a, b = m_p["map"][t], m_x["map"][t]
        assert len(a) == len(b), t
        d = a - b
        means.append(d.mean())
        draws.append(d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1))
    bs = np.mean(draws, 0)
    return float(np.mean(means)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def value(m, what):
    if what == "E1":
        return pooled(m["E1"]) if m["E1"] is not None else None
    return float(np.mean([m["sets"][t] for t in MAPS])) if all(t in m["sets"] for t in MAPS) else None


def cmd_read(a):
    M = {t: measures(t) for t in REFS + tuple(a.runs.split(","))}
    prim = ("E1", "map3")
    val = {t: {w: value(m, "E1" if w == "E1" else "map") for w in prim} for t, m in M.items()}
    gap_a = {w: abs(val["A43"][w] - val["A42"][w]) for w in prim}
    gap_r = {w: abs(val["R43"][w] - val["R42"][w]) for w in prim}
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "values": val, "gap_A": gap_a, "gap_R": gap_r, "card_control": {},
           "comparisons": {}, "screen": None, "verdict": None}
    # card control: A42 rescored on the P units' card against Read-1's stored numbers (notes 3.2/3.2a)
    if "A42cc" in M:
        cc = M["A42cc"]
        e1d = abs(value(cc, "E1") - val["A42"]["E1"]) if cc["E1"] is not None else None
        td = {s: abs(cc["sets"][s] - M["A42"]["sets"][s]) for s in SETS if s in cc["sets"] and s in M["A42"]["sets"]}
        ok = e1d is not None and e1d <= 5e-4 and len(td) == len(SETS) and max(td.values()) <= 2e-3
        out["card_control"] = {"E1_absdiff": e1d, "sets_absdiff": td, "ok": bool(ok)}
    else:
        out["card_control"] = {"ok": False, "why": "no A42cc unit"}

    def cmp(p, x, w, scale):
        if val[p][w] is None or val[x][w] is None:
            return None
        d, lo, hi = paired(M[p], M[x], "E1" if w == "E1" else "map")
        return {"diff": d, "lo": lo, "hi": hi, "scale": scale, "beats": bool(d < -scale and hi < 0),
                "hurts": bool(d > scale and lo > 0)}
    for p in a.runs.split(","):
        if p == "A42cc" or all(val[p][w] is None for w in prim):
            continue
        s = p[-2:]
        c = {}
        for w in prim:
            c[w] = {"U2": cmp(p, "U2", w, gap_a[w]), f"A{s}": cmp(p, f"A{s}", w, gap_a[w]),
                    f"R{s}": cmp(p, f"R{s}", w, max(gap_a[w], gap_r[w]))}
            if p.startswith("P1") and f"P0_{s}" in val and val[f"P0_{s}"][w] is not None:
                c[w][f"P0_{s}"] = cmp(p, f"P0_{s}", w, gap_a[w])
        out["comparisons"][p] = c
    # the seed-43 screen (3.5), on P1_42
    c42 = out["comparisons"].get("P1_42")
    if c42:
        out["screen"] = {"pass": bool(any((c42[w]["A42"] or {}).get("beats") or (c42[w]["U2"] or {}).get("beats")
                                          for w in prim)), "card_control_ok": out["card_control"].get("ok")}
    # the verdict (3.4)
    seeds = [p for p in ("P1_42", "P1_43") if p in out["comparisons"]]
    if seeds:
        def allp(key_fn):
            return all(all((out["comparisons"][p][w][key_fn(p)] or {}).get("beats") for w in prim) for p in seeds)
        sup = allp(lambda p: "U2") and allp(lambda p: f"R{p[-2:]}")
        part = allp(lambda p: f"A{p[-2:]}") and allp(lambda p: f"R{p[-2:]}")
        if len(seeds) == 2:
            v = "supported" if sup else ("partial" if part else "not shown")
        else:
            c = out["comparisons"]["P1_42"]
            sug = any((c[w]["U2"] or {}).get("beats") for w in prim) or any(
                (c[w]["A42"] or {}).get("beats") and (c[w]["R42"] or {}).get("beats") for w in prim)
            v = ("suggestive" if sug else "not shown") + " (one seed)"
        out["verdict"] = v
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read.json").write_text(json.dumps(out, indent=1))
    lines = [f"# router-pos read ({out['time']})", "", f"card control: {out['card_control']}", "",
             "| run | measure | value | vs U2 | vs A (same seed) | vs R (same seed) | vs P0 |", "|---|---|---|---|---|---|---|"]
    for p, c in out["comparisons"].items():
        for w in prim:
            def f(x):
                return "-" if x is None else (f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] (scale {x['scale']:.4f})"
                                              + (" **beats**" if x["beats"] else (" hurts" if x["hurts"] else "")))
            s = p[-2:]
            v = "-" if val[p][w] is None else f"{val[p][w]:.4f}"
            lines.append(f"| {p} | {w} | {v} | {f(c[w]['U2'])} | {f(c[w][f'A{s}'])} | {f(c[w][f'R{s}'])} | "
                         f"{f(c[w].get(f'P0_{s}'))} |")
    lines += ["", f"references: {json.dumps({t: val[t] for t in REFS})}", f"gap_A {gap_a}, gap_R {gap_r}", "",
              f"seed-43 screen: {out['screen']}", f"verdict on H-in (explicit position and target): **{out['verdict']}**"]
    (OUT / "read.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_cells(a):
    """Descriptive (notes 3.6, no verdict): per unit and set, from the depth counts by feature cell, the share of the depth
    variance (depth 1..3 as a number) explained by the cell means of own_mod alone, of (own_mod, tgt_mod), and of all five
    CELL_FEATURES; and the share of positions at their own_mod's majority depth (how far depth is a per-modality table)."""
    rows = []
    F = CELL_FEATURES
    for tag in a.tags.split(","):
        for s in a.sets.split(","):
            p = OUT / "tasks" / f"{tag}_c{a.ckpt}_{s}_cells.npz"
            if not p.exists():
                continue
            c = np.load(p)["cells"].astype(np.float64)              # (*features, 3)
            dep = np.arange(1, 4, dtype=np.float64)
            n = c.sum()
            mean = (c * dep).sum() / n
            tot = (c * (dep - mean) ** 2).sum()

            def r2(keep):
                ax = tuple(i for i in range(len(F)) if F[i] not in keep)
                m = c.sum(axis=ax) if ax else c                    # (*kept, 3)
                cnt = m.sum(-1)
                mu = np.where(cnt > 0, (m * dep).sum(-1) / np.maximum(cnt, 1), 0.0)
                within = (m * (dep - mu[..., None]) ** 2).sum()
                return float(1 - within / tot) if tot > 0 else float("nan")
            om = c.sum(axis=tuple(range(1, len(F))))         # (own_mod, 3)
            table = float(om.max(-1).sum() / n)
            rows.append({"tag": tag, "set": s, "n": int(n), "mean_depth": mean,
                         "share": (c.sum(axis=tuple(range(len(F)))) / n).round(4).tolist(),
                         "r2_own_mod": r2({"own_mod"}), "r2_own_tgt_mod": r2({"own_mod", "tgt_mod"}),
                         "r2_all": r2(set(F)), "table_share": table})
    (OUT / f"cells_c{a.ckpt}.json").write_text(json.dumps(rows, indent=1))
    print("| unit | set | n | depth shares | R2 own_mod | R2 own+tgt mod | R2 all 5 | at own_mod's majority |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['tag']} | {r['set']} | {r['n']:,} | {r['share']} | {r['r2_own_mod']:.3f} | {r['r2_own_tgt_mod']:.3f} | "
              f"{r['r2_all']:.3f} | {r['table_share']:.3f} |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("--tag", required=True)
    t.add_argument("--conf", required=True)
    t.add_argument("--ckpt", required=True)
    t.add_argument("--sets", default=",".join(SETS))
    t.add_argument("--out", type=Path, default=OUT / "tasks")
    t.add_argument("--expect-gpu", default="TITAN V")
    t.add_argument("--limit", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--runs", default="A42cc,P1_42,P0_42,P1_43")
    c = sub.add_parser("cells")
    c.add_argument("--tags", default="A42cc,P1_42,P0_42,P1_43")
    c.add_argument("--sets", default=",".join(SETS))
    c.add_argument("--ckpt", type=int, default=3300)
    a = ap.parse_args()
    {"tasks": cmd_tasks, "read": cmd_read, "cells": cmd_cells}[a.cmd](a)


if __name__ == "__main__":
    main()
