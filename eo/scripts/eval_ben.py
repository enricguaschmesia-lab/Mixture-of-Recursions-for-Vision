#!/usr/bin/env python
"""Generate BEN label blocks for one checkpoint, per input condition (Phase 6 Step 5, `.venv`).

    python eo/scripts/eval_ben.py --config eo_ben/b10_full --checkpoint <run>/checkpoint-487 \\
        --role ft_valsel --tag b10_full --out-root /data/enric/reports/ben
    # the extended base (no fine-tune): --checkpoint none
    # the wrong-input control: --wrong-input (inputs from another patch, truth unchanged)

Writes <out-root>/<tag>/<checkpoint>/<role>/<condition>[_wrong].npz with rows, truth, the
greedy set, the Rao-Blackwellized marginals over K sampled blocks, and the first-step slot
mass; plus a metrics JSON beside each. Resumable per (condition, wrong) unit. Metrics against
the class prior and thresholds chosen on val are computed by ben_report.py, not here.

Before any number: `cache_check` compares KV-cached against uncached decoding on real
prompts and refuses above its tolerance.

BEN v2 (A4 Step 4, 2026-11-30): the data source, its root and the id layout come from the config
(`ben.source`, `ben.root`, `multimodal.vocab`; eo/data/ben_dataset.from_config), and the decoder checks
the prompts against the model's own layout. Every metrics JSON also carries GEO-Bench-2's headline,
`marginal_macro_f1_at_0.5` (the Rao-Blackwellized marginal strictly above 0.5, macro F1 as torchmetrics
computes it, eo/eval/ben.f1_macro_tm), and the greedy set's macro F1 the same way.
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
from eo.data.ben_dataset import CONDITIONS, from_config  # noqa: E402
from eo.eval import ben as E  # noqa: E402
from eo.finetune.init import build_finetuned  # noqa: E402

CACHE_TOL, derangement = E.CACHE_TOL, E.derangement   # moved to eo/eval/ben.py (2026-10-13)


def refusal(cc, tol, res=None):
    """Why this condition's numbers must not be kept, or None (2026-11-02).

    `diff > tol` is False for a NaN, so non-finite values are refused explicitly: an fp16 overflow
    would otherwise pass the cache check and write NaN marginals (T360 is decoded at fp16, since a
    trained T360's logits reach 32-64, where one bf16 rounding step, 0.25, exceeds bf16's tolerance).
    A difference above tol is still kept if it is within E.CACHE_ULPS rounding steps at the largest
    logit's magnitude (2026-11-04: on the A100 four 50-epoch LoRA checkpoints differed by 0.0625, two
    fp16 steps at their logits' ~40).
    """
    d = cc["max_abs_logit_diff"]
    if not np.isfinite(d):
        return f"non-finite cached-vs-uncached logit difference: {cc}"
    if d > tol and not cc.get("max_ulp_diff", np.inf) <= E.CACHE_ULPS:
        return f"KV cache disagrees with uncached decoding: {cc}"
    if res is not None:
        bad = [k for k in ("marginal", "sample_freq", "slot_mass") if not np.isfinite(res[k]).all()]
        if bad:
            return f"non-finite {bad}: an overflow under this autocast; nothing written"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="checkpoint dir, or 'none' = the extended base")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--role", default="ft_valsel")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--wrong-input", action="store_true")
    ap.add_argument("--k", type=int, default=8, help="sampled blocks per patch for the marginals")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N patches of a fixed shuffle")
    ap.add_argument("--autocast", choices=["none", "fp16", "bf16"], default="none")
    ap.add_argument("--out-root", type=Path, default=Path("/data/enric/reports/ben"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default="/data/enric/runs/pretrain/phase6/base/b10_ext_ckpt3300",
                    help="the extended base (finetune.init_from); used by --checkpoint none")
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="a Hydra override for the composed config, repeatable (e.g. ben.root=<the site's token root>)")
    a = ap.parse_args()

    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    if "TITAN V" in gpu:
        sys.exit("refusing the TITAN V: it stalls within seconds under load (worklog 2026-10-12)")
    ck = None if a.checkpoint.lower() == "none" else a.checkpoint
    ck_name = "extended_base" if ck is None else Path(ck).name
    out = a.out_root / a.tag / ck_name / a.role
    out.mkdir(parents=True, exist_ok=True)
    ac = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.autocast]

    model, cfg = build_finetuned(a.config, ck, device=dev,
                                 overrides=[f"finetune.init_from={a.init_from}"] + list(a.override))
    from eo.generate import uncached as UN
    model = UN.for_decoding(model)       # M6: a MoR model decodes through UncachedMoR; any other model is unchanged
    # gen_s2=None: as before, this script reads only the real inputs (an L10 config's generated S2 dir is not opened)
    probe_ds = from_config(cfg, a.role, condition=CONDITIONS[0], gen_s2=None)
    idx = probe_ds.index_frame           # read once; each condition's dataset below reuses it
    if probe_ds.V is not E.layout_of(model):
        sys.exit(f"the config's BEN layout {probe_ds.V.__name__} is not the model's {E.layout_of(model).__name__}")
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse",
                             "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    for cond in [c for c in a.conditions.split(",") if c]:
        name = cond + ("_wrong" if a.wrong_input else "")
        npz = out / f"{name}.npz"
        if npz.exists():
            print(f"[skip] {npz}")
            continue
        ds = from_config(cfg, a.role, condition=cond, index=idx, gen_s2=None)
        # A4 optimisation O5b: a model trained on random label orders decodes with the any-order constraint
        dec_order = "any" if getattr(ds, "order", "canonical") == "random" else None
        pos = np.arange(len(ds))
        if a.limit:
            pos = np.sort(np.random.default_rng(a.seed).permutation(len(ds))[: a.limit])
        rows = ds.rows[pos]
        inp_rows = rows[derangement(len(rows), a.seed + 1)] if a.wrong_input else rows

        # A date input (A4 Step 6's T6) puts the prompt on the lattice: its positions go with it, never 0..L-1.
        pp0 = ds.prompt_positions(int(pos[0]), cond)
        ppos = (lambda n: None) if pp0 is None else (lambda n: pp0.unsqueeze(0).expand(n, -1).contiguous().to(dev))
        # Cache check on this condition's real prompts, before any number is kept.
        probe = torch.stack([ds.prompt(int(p), cond, input_row=int(r))
                             for p, r in zip(pos[:4], inp_rows[:4])]).to(dev)
        cc = E.cache_check(model, probe, autocast=ac, position_ids=ppos(probe.shape[0]))
        why = refusal(cc, CACHE_TOL[a.autocast])
        if why:
            sys.exit(why)
        if isinstance(model, UN.UncachedMoR):
            # the uncached decode against ONE teacher-forced forward over the decoded sequence (UN.prefix_gate)
            g = UN.prefix_gate(model, probe, ppos(probe.shape[0]), list(probe_ds.V.CLASS_IDS), 3, autocast=ac)
            if not g["within"]:
                sys.exit(f"MoR prefix gate: max |dlogit| {g['max_abs_logit_diff']:.3e} > {g['tol']:.3e}")
            cc["mor_prefix_gate"] = {k: g[k] for k in ("max_abs_logit_diff", "tol", "within")}

        t0 = time.time()
        acc = {k: [] for k in ("greedy", "marginal", "sample_freq", "slot_mass")}
        steps = []
        for b0 in range(0, len(pos), a.batch):
            bp, br = pos[b0:b0 + a.batch], inp_rows[b0:b0 + a.batch]
            prompts = torch.stack([ds.prompt(int(p), cond, input_row=int(r)) for p, r in zip(bp, br)]).to(dev)
            r = E.decode_labels(model, prompts, k_samples=a.k, greedy=True,
                                seed=a.seed * 1_000_003 + b0, autocast=ac, position_ids=ppos(prompts.shape[0]),
                                **({} if dec_order is None else {"order": dec_order}))
            for k in acc:
                acc[k].append(r[k])
            steps.append(r["greedy_steps"])
            if (b0 // a.batch) % 50 == 0:
                print(f"  {cond}{' wrong' if a.wrong_input else ''}: {b0 + len(bp)}/{len(pos)} "
                      f"{(b0 + len(bp)) / (time.time() - t0):.1f} patches/s", flush=True)
        res = {k: np.concatenate(v) for k, v in acc.items()}
        why = refusal(cc, CACHE_TOL[a.autocast], res)
        if why:
            sys.exit(why)
        truth = np.stack([np.isin(np.arange(L.N_CLASSES), ds.classes(int(rw))) for rw in rows])
        np.savez_compressed(npz, rows=rows, input_rows=inp_rows, truth=truth, **res)
        tm_marg = E.f1_macro_tm(truth, res["marginal"] > 0.5)
        tm_greedy = E.f1_macro_tm(truth, res["greedy"])
        m = {"condition": cond, "wrong_input": a.wrong_input, "n": int(len(rows)), "k": a.k,
             "source": ds.source, "layout": ds.V.__name__, "date": ds.date,
             **({} if dec_order is None else {"order": ds.order, "decode_order": dec_order}),
             "marginal_macro_f1_at_0.5": tm_marg["macro_f1"], "marginal_per_class_f1_at_0.5": tm_marg["per_class_f1"],
             "greedy_macro_f1_tm": tm_greedy["macro_f1"],
             **{f"greedy_{k}": v for k, v in E.f1_scores(truth, res["greedy"]).items() if k != "per_class_f1"},
             **{k: v for k, v in E.map_scores(truth, res["marginal"]).items() if k != "per_class_ap"},
             "mean_slot_mass": float(res["slot_mass"].mean()),
             "mean_labels_true": float(truth.sum(1).mean()), "mean_labels_greedy": float(res["greedy"].sum(1).mean()),
             "seconds": round(time.time() - t0, 1), "patches_per_s": round(len(rows) / (time.time() - t0), 2),
             "cache_check": cc, "config": a.config, "overrides": list(a.override), "checkpoint": ck, "gpu": gpu,
             "autocast": a.autocast,
             "fork_commit": commit, "limit": a.limit}
        (out / f"{name}.json").write_text(json.dumps(m, indent=2) + "\n")
        print(f"{a.tag} {ck_name} {a.role} {name}: macro-F1@0.5 {m['marginal_macro_f1_at_0.5']:.4f}  "
              f"micro-F1 {m['greedy_micro_f1']:.4f}  "
              f"micro-mAP {m['micro_map']:.4f}  macro-mAP {m['macro_map']:.4f}  "
              f"slot {m['mean_slot_mass']:.3f}  ({m['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
