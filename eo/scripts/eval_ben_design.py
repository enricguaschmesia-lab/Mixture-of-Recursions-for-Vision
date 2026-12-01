#!/usr/bin/env python
"""Score one checkpoint of an A4 output-design fine-tune on BEN v2, per input condition (`.venv`).

    python eo/scripts/eval_ben_design.py --config eo_ben/benv2d_q --checkpoint <run>/checkpoint-313 --tag <run> \\
        --role val --conditions S2,S1S2 --autocast bf16 --out-root /data/enric/reports/benv2/design/val
    # the untrained base: --checkpoint none;  the wrong-input control: --wrong-input

The design comes from the config's `ben.output` (eo/data/ben_design.py; docs/plans/a4_ben_v2_design.md): `queries` and
`mil` are scored in one pass, `map` by K sampled maps (--k) with the first-occurrence estimator, after
eo/eval/ben.cache_check on real prompts (refused above its tolerance, eval_ben.refusal's rule). Writes
<out-root>/<tag>/<checkpoint>/<role>/<condition>[_wrong].{npz,json}, as eval_ben.py does, with GEO-Bench-2's headline
`marginal_macro_f1_at_0.5` (the design's P(c) strictly above 0.5, macro F1 as torchmetrics computes it). Resumable per
(condition, wrong) unit. eval_ben.py, the set design's scorer, is untouched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eo.ben import labels as L  # noqa: E402
from eo.data import ben_design as BDZ  # noqa: E402
from eo.data.ben_dataset import CONDITIONS  # noqa: E402
from eo.eval import ben as E  # noqa: E402
from eo.eval import ben_design as ED  # noqa: E402
from eo.finetune.init import build_finetuned  # noqa: E402


def refusal(cc, tol, res=None):
    """eval_ben.refusal's rule (copied: eval_ben.py stays untouched): a non-finite or too large cached-vs-uncached
    difference, unless within E.CACHE_ULPS rounding steps at the largest logit; then non-finite scores."""
    if cc is not None:
        d = cc["max_abs_logit_diff"]
        if not np.isfinite(d):
            return f"non-finite cached-vs-uncached logit difference: {cc}"
        if d > tol and not cc.get("max_ulp_diff", np.inf) <= E.CACHE_ULPS:
            return f"KV cache disagrees with uncached decoding: {cc}"
    if res is not None:
        bad = [k for k in ("marginal", "slot_mass") if not np.isfinite(res[k]).all()]
        if bad:
            return f"non-finite {bad}: an overflow under this autocast; nothing written"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="checkpoint dir, or 'none' = the base (finetune.init_from)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--role", default="val")
    ap.add_argument("--conditions", default="S2,S1S2")
    ap.add_argument("--wrong-input", action="store_true")
    ap.add_argument("--k", type=int, default=8, help="map: sampled maps per patch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="first N patches of a fixed shuffle")
    ap.add_argument("--autocast", choices=["none", "fp16", "bf16"], default="none")
    ap.add_argument("--out-root", type=Path, default=Path("/data/enric/reports/benv2/design/val"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default="/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960")
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = a.device
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    if "TITAN V" in gpu:
        sys.exit("refusing the TITAN V: it stalls within seconds under load (worklog 2026-10-12)")
    ck = None if a.checkpoint.lower() == "none" else a.checkpoint
    ck_name = "base" if ck is None else Path(ck).name
    out = a.out_root / a.tag / ck_name / a.role
    out.mkdir(parents=True, exist_ok=True)
    ac = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.autocast]

    model, cfg = build_finetuned(a.config, ck, device=dev,
                                 overrides=[f"finetune.init_from={a.init_from}"] + list(a.override))
    design = BDZ.output_of(cfg)
    if design == "set":
        sys.exit("ben.output is set: score it with eo/scripts/eval_ben.py")
    probe_ds = BDZ.from_config(cfg, a.role, condition=CONDITIONS[0])
    idx = probe_ds.index_frame
    if probe_ds.V is not E.layout_of(model):
        sys.exit(f"the config's BEN layout {probe_ds.V.__name__} is not the model's {E.layout_of(model).__name__}")
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    cells = probe_ds.cells if design == "map" else None
    if cells is None and design != "map":
        try:                                  # the localisation read of mil (beside): the cells, when present
            root = (cfg.get("ben") or {}).get("refmap", None) or BDZ.REFMAP_ROOT
            cells = BDZ.load_cells(root, n_rows=len(idx))
        except (FileNotFoundError, RuntimeError):
            cells = None

    for cond in [c for c in a.conditions.split(",") if c]:
        name = cond + ("_wrong" if a.wrong_input else "")
        npz = out / f"{name}.npz"
        if npz.exists():
            print(f"[skip] {npz}")
            continue
        ds = BDZ.from_config(cfg, a.role, condition=cond, index=idx)
        pos = np.arange(len(ds))
        if a.limit:
            pos = np.sort(np.random.default_rng(a.seed).permutation(len(ds))[: a.limit])
        rows = ds.rows[pos]
        inp_rows = rows[E.derangement(len(rows), a.seed + 1)] if a.wrong_input else rows
        pp0 = ds.prompt_positions(int(pos[0]), cond)
        ppos = (lambda n: None) if pp0 is None else (lambda n: pp0.unsqueeze(0).expand(n, -1).contiguous().to(dev))

        cc = None
        if design == "map":
            probe = torch.stack([ds.prompt(int(p), cond, input_row=int(r)) for p, r in zip(pos[:4], inp_rows[:4])]).to(dev)
            cc = E.cache_check(model, probe, autocast=ac, position_ids=ppos(probe.shape[0]))
            why = refusal(cc, E.CACHE_TOL[a.autocast])
            if why:
                sys.exit(why)

        t0 = time.time()
        acc = {}
        for b0 in range(0, len(pos), a.batch):
            bp, br = pos[b0:b0 + a.batch], inp_rows[b0:b0 + a.batch]
            prompts = torch.stack([ds.prompt(int(p), cond, input_row=int(r)) for p, r in zip(bp, br)]).to(dev)
            if design == "queries":
                r = ED.score_queries(model, prompts, autocast=ac, position_ids=ppos(prompts.shape[0]))
            elif design == "mil":
                r = ED.score_mil(model, prompts, autocast=ac, position_ids=ppos(prompts.shape[0]))
            else:
                r = ED.decode_map(model, prompts, k_samples=a.k, greedy=True, seed=a.seed * 1_000_003 + b0,
                                  autocast=ac, position_ids=ppos(prompts.shape[0]))
            for k, v in r.items():
                acc.setdefault(k, []).append(v)
            if (b0 // a.batch) % 20 == 0:
                print(f"  {design} {cond}{' wrong' if a.wrong_input else ''}: {b0 + len(bp)}/{len(pos)} "
                      f"{(b0 + len(bp)) / (time.time() - t0):.1f} patches/s", flush=True)
        res = {k: np.concatenate(v) for k, v in acc.items()}
        why = refusal(cc, E.CACHE_TOL[a.autocast], res)
        if why:
            sys.exit(why)
        truth = np.stack([ds.truth(int(rw)) for rw in rows])
        np.savez_compressed(npz, rows=rows, input_rows=inp_rows, truth=truth, **res)
        tm = E.f1_macro_tm(truth, res["marginal"] > 0.5)
        m = {"design": design, "condition": cond, "wrong_input": a.wrong_input, "n": int(len(rows)),
             "k": a.k if design == "map" else None, "source": ds.source, "layout": ds.V.__name__, "date": ds.date,
             "marginal_macro_f1_at_0.5": tm["macro_f1"], "marginal_per_class_f1_at_0.5": tm["per_class_f1"],
             **{k: v for k, v in E.map_scores(truth, res["marginal"]).items() if k != "per_class_ap"},
             "mean_slot_mass": float(res["slot_mass"].mean()),
             "mean_labels_true": float(truth.sum(1).mean()),
             "mean_labels_at_0.5": float((res["marginal"] > 0.5).sum(1).mean()),
             "seconds": round(time.time() - t0, 1), "patches_per_s": round(len(rows) / (time.time() - t0), 2),
             "cache_check": cc, "config": a.config, "overrides": list(a.override), "checkpoint": ck, "gpu": gpu,
             "autocast": a.autocast, "fork_commit": commit, "limit": a.limit}
        if design == "map":
            m["greedy_macro_f1_tm"] = E.f1_macro_tm(truth, res["greedy"])["macro_f1"]
            if not a.wrong_input:
                m["greedy_cells"] = {k: v for k, v in ED.cell_scores(res["greedy_cells"], ds.cells[rows]).items()
                                     if k != "per_class_iou"}
        if design == "mil" and cells is not None and not a.wrong_input:
            m["cells_vs_refmap"] = {k: v for k, v in ED.cell_scores(res["cell_class"], cells[rows]).items()
                                    if k != "per_class_iou"}
        (out / f"{name}.json").write_text(json.dumps(m, indent=2) + "\n")
        print(f"{a.tag} {ck_name} {a.role} {design} {name}: macro-F1@0.5 {m['marginal_macro_f1_at_0.5']:.4f}  "
              f"micro-mAP {m['micro_map']:.4f}  macro-mAP {m['macro_map']:.4f}  slot {m['mean_slot_mass']:.3f}  "
              f"({m['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
