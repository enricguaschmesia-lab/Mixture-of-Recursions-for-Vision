#!/usr/bin/env python
"""BEN v2 optimisation: decodes beyond eval_ben.py (docs/plans/a4_ben_v2_optimize.md, O4b and O5a; `.venv`, one GPU).

    # O4b's voting: val decoded in dihedral views k (eo/experiments/bigearthnet/benv2_opt_d8.py's root), K samples each
    python eo/experiments/bigearthnet/benv2_opt_decode.py views --config eo_ben/benv2_t6_t3 --checkpoint <ck> \\
        --tag <run> --views 0,1,2,3,4,5,6,7 --d8-root <root> --init-from <base> [--override ben.root=...]
    # O5a: every sampled path's steps recorded (the 20-way restricted distribution at each step, and the token taken)
    python eo/experiments/bigearthnet/benv2_opt_decode.py steps --config eo_ben/benv2_t6_t3 --checkpoint <ck> --tag <run> ...
    # O5a's analysis of a steps npz (CPU)
    python eo/experiments/bigearthnet/benv2_opt_decode.py skips --npz <steps npz> [--out JSON]

Both GPU modes write <out-root>/<tag>/<checkpoint>/<mode dir>/<cond>.{npz,json} and refuse to keep numbers unless the
KV-cache check passes (eval_ben.refusal). Seeds: view k's batch at offset b0 decodes with seed k * 1,000,003 + b0, so view 0
(and `steps`) use eval_ben.py's own seeds at --seed 0: on the same card, batch and autocast, view 0's marginal reproduces
eval_ben's (a validity check, `--compare`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eo/scripts"))
from eo.ben import labels as L  # noqa: E402
from eo.data.ben_dataset import from_config  # noqa: E402
from eo.eval import ben as E  # noqa: E402

N_CLS = 19
EO = 19


@torch.no_grad()
def decode_steps(model, prompts, *, k_samples: int, seed: int, autocast=None, position_ids=None):
    """decode_labels' sampling, unchanged (the same restricted distribution, the same generator calls), with every step
    recorded: emitted (B, K, 20) int8 (class index, 19 = EO_BEN, -1 once stopped) and probs (B, K, 20, 20) float16 (the
    restricted distribution over [classes..., EO_BEN] at each step; 0 once stopped). The marginal is the RB sum."""
    dev = prompts.device
    B = prompts.shape[0]
    bv = E.layout_of(model)
    E._check_prompts(prompts, bv)
    allowed = E.allowed_ids(bv)
    ctx = torch.autocast("cuda", dtype=autocast) if autocast is not None else E._null()
    with ctx:
        out = model(input_ids=prompts, use_cache=True, logits_to_keep=1,
                    **({} if position_ids is None else {"position_ids": position_ids}))
    first = out.logits[:, -1, :].float()
    slot_mass = torch.softmax(first, -1)[:, allowed].sum(-1)
    n = B * k_samples
    cache = E._expand_cache(out.past_key_values, k_samples)
    logits = first.repeat_interleave(k_samples, 0)
    lpos = None if position_ids is None else position_ids[:, -1].repeat_interleave(k_samples, 0)
    g = torch.Generator(device=dev).manual_seed(seed)
    last = torch.full((n,), -1, dtype=torch.long, device=dev)
    stopped = torch.zeros(n, dtype=torch.bool, device=dev)
    chosen = torch.zeros(n, N_CLS, dtype=torch.bool, device=dev)
    rb = torch.zeros(n, N_CLS, dtype=torch.float32, device=dev)
    emitted = torch.full((n, N_CLS + 1), -1, dtype=torch.int8, device=dev)
    probs = torch.zeros(n, N_CLS + 1, N_CLS + 1, dtype=torch.float16, device=dev)
    steps = 0
    for t in range(N_CLS + 1):
        lp = E._restricted(logits, last, allowed)
        p = lp.exp()
        live = (~stopped).unsqueeze(1)
        rb += p[:, :N_CLS] * live
        probs[:, t] = (p * live).half()
        x = torch.multinomial(p, 1, generator=g).squeeze(1)
        x = torch.where(stopped, torch.full_like(x, EO), x)
        emitted[:, t] = torch.where(stopped, torch.full_like(x, -1), x).to(torch.int8)
        is_cls = (x < N_CLS) & ~stopped
        chosen[is_cls, x[is_cls]] = True
        last = torch.where(is_cls, x, last)
        stopped |= x == EO
        steps += 1
        if bool(stopped.all()):
            break
        ids = torch.tensor(allowed, device=dev)[x].unsqueeze(1)
        kw = {} if lpos is None else {"position_ids": (lpos + steps).unsqueeze(1)}
        with ctx:
            o = model(input_ids=ids, past_key_values=cache, use_cache=True, **kw)
        cache = o.past_key_values
        logits = o.logits[:, -1, :].float()
    return {"slot_mass": slot_mass.cpu().numpy(),
            "marginal": rb.view(B, k_samples, -1).mean(1).cpu().numpy(),
            "sample_freq": chosen.view(B, k_samples, -1).float().mean(1).cpu().numpy(),
            "emitted": emitted.view(B, k_samples, -1).cpu().numpy(),
            "probs": probs.view(B, k_samples, N_CLS + 1, N_CLS + 1).cpu().numpy()}


def skips(z) -> dict:
    """O5a: for every (patch, true class), where its miss mass goes, over the K recorded paths (canonical order only).
    A path misses true class c if c is never emitted. It is SKIPPED by the first emitted class above c while c was
    reachable (that class true or false), or STOPPED (EO_BEN while c was reachable). Also: the probability c had at the
    step it was skipped or stopped. Plus a validity check: the recorded probabilities' RB sum equals the stored marginal."""
    y, em, pr, mg = z["truth"].astype(bool), z["emitted"], z["probs"].astype(np.float32), z["marginal"]
    B, K, T = em.shape
    rb = np.zeros((B, N_CLS))
    for t in range(T):
        rb += pr[:, :, t, :N_CLS].mean(1)
    rb_err = float(np.abs(rb - mg).max())
    out = {"paths": int(B * K), "rb_from_steps_max_abs_err": rb_err}
    cnt = {"emitted": 0, "skipped_true": 0, "skipped_false": 0, "stopped": 0}
    near = {"skipped_true": [], "skipped_false": [], "stopped": []}
    per_class = np.zeros((N_CLS, 4))
    for b in range(B):
        tc = np.flatnonzero(y[b])
        for k in range(K):
            seq = [int(v) for v in em[b, k] if v >= 0]
            for c in tc:
                if c in seq:
                    cnt["emitted"] += 1
                    per_class[c, 0] += 1
                    continue
                # the first step at which c became unreachable: an emitted class > c, or EO
                for t, v in enumerate(seq):
                    if v == EO or v > c:
                        kind = "stopped" if v == EO else ("skipped_true" if y[b, v] else "skipped_false")
                        cnt[kind] += 1
                        per_class[c, {"skipped_true": 1, "skipped_false": 2, "stopped": 3}[kind]] += 1
                        near[kind].append(float(pr[b, k, t, c]))
                        break
    tot = sum(cnt.values())
    miss = tot - cnt["emitted"]
    out["true_class_paths"] = tot
    out["share_emitted"] = cnt["emitted"] / tot
    out["miss_split"] = {k: cnt[k] / max(miss, 1) for k in ("skipped_true", "skipped_false", "stopped")}
    out["prob_at_miss_step"] = {k: dict(mean=float(np.mean(v)) if v else None,
                                        share_ge_0_2=float(np.mean(np.array(v) >= 0.2)) if v else None,
                                        share_ge_0_4=float(np.mean(np.array(v) >= 0.4)) if v else None, n=len(v))
                                for k, v in near.items()}
    out["per_class"] = {L.NEW_LABELS[c]: dict(zip(("emitted", "skipped_true", "skipped_false", "stopped"),
                                                  (per_class[c] / max(per_class[c].sum(), 1)).round(4).tolist()))
                        for c in range(N_CLS)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("views", "steps", "skips"))
    ap.add_argument("--config")
    ap.add_argument("--checkpoint")
    ap.add_argument("--tag")
    ap.add_argument("--views", default="0")
    ap.add_argument("--d8-root", default=None)
    ap.add_argument("--conditions", default="S2,S1S2")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--autocast", choices=["none", "fp16", "bf16"], default="bf16")
    ap.add_argument("--init-from", default="/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--out-root", type=Path, default=Path("/data/enric/reports/benv2/opt/decodes"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subdir", default=None, help="views mode, one view: the output dir's name (e.g. k64), not view<k>")
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.mode == "skips":
        res = skips(np.load(a.npz))
        txt = json.dumps(res, indent=1)
        (a.out or a.npz.with_suffix(".skips.json")).write_text(txt + "\n")
        print(txt)
        return
    from eval_ben import refusal
    from eo.finetune.init import build_finetuned
    gpu = torch.cuda.get_device_name(0)
    if "TITAN V" in gpu:
        sys.exit("refusing the TITAN V (it stalls under load)")
    ac = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.autocast]
    model, cfg = build_finetuned(a.config, a.checkpoint, device="cuda",
                                 overrides=[f"finetune.init_from={a.init_from}"] + list(a.override))
    views = [int(v) for v in a.views.split(",")] if a.mode == "views" else [0]
    kw = {"dihedral": a.d8_root} if a.d8_root else {}
    probe = from_config(cfg, "val", condition="S2", gen_s2=None, **kw)
    idx = probe.index_frame
    if probe.V is not E.layout_of(model):
        sys.exit("layout mismatch")
    if getattr(probe, "order", "canonical") != "canonical" and a.mode == "steps":
        sys.exit("steps' analysis is written for the canonical order")
    ck_name = Path(a.checkpoint).name
    for v in views:
        if v and not a.d8_root:
            sys.exit("views above 0 need --d8-root")
        for cond in [c for c in a.conditions.split(",") if c]:
            sub = (a.subdir or f"view{v}") if a.mode == "views" else "steps"
            if a.subdir and len(views) != 1:
                sys.exit("--subdir names one view's output")
            out = a.out_root / a.tag / ck_name / sub
            out.mkdir(parents=True, exist_ok=True)
            npz = out / f"{cond}.npz"
            if npz.exists():
                print(f"[skip] {npz}")
                continue
            ds = from_config(cfg, "val", condition=cond, index=idx, gen_s2=None, **kw)
            dec_order = "any" if getattr(ds, "order", "canonical") == "random" else None
            pos = np.arange(len(ds))
            if a.limit:
                pos = np.sort(np.random.default_rng(0).permutation(len(ds))[: a.limit])
            rows = ds.rows[pos]
            pp0 = ds.prompt_positions(int(pos[0]), cond)
            ppos = (lambda n: None) if pp0 is None else (lambda n: pp0.unsqueeze(0).expand(n, -1).contiguous().cuda())
            probe_p = torch.stack([ds.prompt(int(p), cond, view=v) for p in pos[:4]]).cuda()
            cc = E.cache_check(model, probe_p, autocast=ac, position_ids=ppos(4))
            why = refusal(cc, E.CACHE_TOL[a.autocast])
            if why:
                sys.exit(why)
            t0 = time.time()
            acc = {}
            for b0 in range(0, len(pos), a.batch):
                bp = pos[b0:b0 + a.batch]
                prompts = torch.stack([ds.prompt(int(p), cond, view=v) for p in bp]).cuda()
                seed = v * 1_000_003 + b0
                if a.mode == "views":
                    r = E.decode_labels(model, prompts, k_samples=a.k, greedy=True, seed=seed, autocast=ac,
                                        position_ids=ppos(len(bp)), **({} if dec_order is None else {"order": dec_order}))
                    r = {k_: r[k_] for k_ in ("greedy", "marginal", "sample_freq", "slot_mass")}
                else:
                    r = decode_steps(model, prompts, k_samples=a.k, seed=seed, autocast=ac, position_ids=ppos(len(bp)))
                for k_, x in r.items():
                    acc.setdefault(k_, []).append(x)
            res = {k_: np.concatenate(x) for k_, x in acc.items()}
            why = refusal(cc, E.CACHE_TOL[a.autocast], res)
            if why:
                sys.exit(why)
            truth = np.stack([np.isin(np.arange(L.N_CLASSES), ds.classes(int(rw))) for rw in rows])
            np.savez_compressed(npz, rows=rows, truth=truth, **res)
            m = {"mode": a.mode, "view": v, "condition": cond, "n": int(len(rows)), "k": a.k,
                 "marginal_macro_f1_at_0.5": E.f1_macro_tm(truth, res["marginal"] > 0.5)["macro_f1"],
                 "cache_check": cc, "config": a.config, "checkpoint": a.checkpoint, "overrides": a.override,
                 "d8_root": a.d8_root, "decode_order": dec_order, "gpu": gpu, "autocast": a.autocast,
                 "seconds": round(time.time() - t0, 1), "limit": a.limit}
            (out / f"{cond}.json").write_text(json.dumps(m, indent=1) + "\n")
            print(f"{a.tag} {ck_name} {sub} {cond}: macro-F1@0.5 {m['marginal_macro_f1_at_0.5']:.4f} ({m['seconds']} s)",
                  flush=True)


if __name__ == "__main__":
    main()
