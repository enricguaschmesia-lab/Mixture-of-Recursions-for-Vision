#!/usr/bin/env python
"""Paper C flagship 2, test X2: can the K sampled label blocks of one patch share ONE prompt pass, with gradients?
(docs/plans/paper_c_rl.md, "X2"; CPU, `.venv`.)

RLOO's loss for a patch is -sum_k A_k log pi(y_k | prompt), over K sampled label blocks y_k. Computed naively, each of the
K sequences repeats the patch's 200-400 prompt tokens, so an update costs K fine-tuning steps. Shared, the prompt runs once
with gradients, its KV cache is expanded K times (eo/eval/ben._expand_cache, differentiable), and only the short label
blocks run K times. The test: on O4b's model (LoRA wrapped, the lattice positions of the dated prompt), the LoRA and BEN-row
gradients of the shared loss equal the replicated loss's to fp32 round-off. Control: the cache expanded in the wrong
order (patches' prompts paired with other patches' samples) gives different gradients.

    python eo/experiments/paper_c/rl_shared_prompt_check.py --out <json>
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
sys.path.insert(0, str(REPO / "eo/experiments/bigearthnet"))

N_CLS = 19
CKPT = "/data/enric/runs/pretrain/paper_c/a4bo4_s42_20261201_1430/checkpoint-3756"
CONFIG = "eo_ben/benv2_opt_d8"
BASE = "/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960"


def restricted_logp(E, logits, last, allowed):
    """(n, V) logits, (n,) last class index (-1 at the start) -> (n, 20) log-probs over [classes..., EO_BEN]."""
    return E._restricted(logits, last, allowed)


def seq_logps(E, step_logits, emitted, allowed):
    """step_logits (n, T, V) for steps 0..T-1; emitted (n, T) class index (19 = EO, -1 once stopped) -> (n,) sum of the
    sampled tokens' restricted log-probs over the live steps."""
    n, T = emitted.shape
    last = torch.full((n,), -1, dtype=torch.long)
    tot = torch.zeros(n)
    for t in range(T):
        y = emitted[:, t]
        live = y >= 0
        if not bool(live.any()):
            break
        lp = restricted_logp(E, step_logits[:, t], last, allowed)
        tot = tot + torch.where(live, lp.gather(1, y.clamp(min=0).unsqueeze(1)).squeeze(1), torch.zeros(n))
        last = torch.where(live & (y < N_CLS), y, last)
    return tot


def loss_replicated(model, E, prompts, ppos, emitted, A, allowed):
    """Each (patch, sample) sequence alone: prompt + its sampled tokens (all but the last), one forward each."""
    B, K, T = emitted.shape
    total = 0.0
    for b in range(B):
        for k in range(K):
            e = emitted[b, k]
            m = int((e >= 0).sum())
            toks = torch.tensor(allowed)[e[: m - 1].clamp(min=0)] if m > 1 else torch.zeros(0, dtype=torch.long)
            ids = torch.cat([prompts[b], toks]).unsqueeze(0)
            pos = None if ppos is None else torch.cat([ppos[b], ppos[b, -1] + 1 + torch.arange(len(toks))]).unsqueeze(0)
            out = model(input_ids=ids, **({} if pos is None else {"position_ids": pos}))
            L = prompts.shape[1]
            step_logits = out.logits[:, L - 1: L - 1 + m]                      # predicts tokens 1..m
            lp = seq_logps(E, step_logits, e[:m].unsqueeze(0), allowed)
            total = total - A[b, k] * lp.sum()
    return total / (B * K)


def loss_shared(model, E, prompts, ppos, emitted, A, allowed, wrong_order: bool = False):
    """The prompt once with gradients; its cache expanded K times; the K continuations in one forward."""
    B, K, T = emitted.shape
    out = model(input_ids=prompts, use_cache=True, **({} if ppos is None else {"position_ids": ppos}))
    cache = out.past_key_values
    if wrong_order:                                           # the control: repeat (b0 b1 b0 b1 ..), not interleave
        from transformers import DynamicCache
        new = DynamicCache()
        for layer, (kk, vv) in enumerate(zip(cache.key_cache, cache.value_cache)):
            new.update(kk.repeat(K, 1, 1, 1), vv.repeat(K, 1, 1, 1), layer)
        cache, first = new, out.logits[:, -1].repeat(K, 1)
    else:
        cache, first = E._expand_cache(cache, K), out.logits[:, -1].repeat_interleave(K, 0)
    em = emitted.reshape(B * K, T)
    m = (em >= 0).sum(1)
    Tm = int(m.max())
    feed = em[:, : Tm - 1].clone()
    feed[feed < 0] = N_CLS                                   # padding after a stop: EO_BEN, never scored
    toks = torch.tensor(allowed)[feed]
    kw = {}
    if ppos is not None:
        lastpos = ppos[:, -1].repeat_interleave(K, 0)
        kw["position_ids"] = lastpos.unsqueeze(1) + 1 + torch.arange(Tm - 1).unsqueeze(0)
    o2 = model(input_ids=toks, past_key_values=cache, use_cache=True, **kw) if Tm > 1 else None
    step_logits = first.unsqueeze(1) if o2 is None else torch.cat([first.unsqueeze(1), o2.logits], 1)
    lp = seq_logps(E, step_logits, em[:, :Tm], allowed)
    return -(A.reshape(-1) * lp).sum() / (B * K)


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    from benv2_opt_decode import decode_steps
    from eo.data.ben_dataset import from_config
    from eo.eval import ben as E
    from eo.finetune.init import build_finetuned

    model, cfg = build_finetuned(CONFIG, CKPT, device="cpu", overrides=[f"finetune.init_from={BASE}"])
    model.eval()                                             # no dropout: the two losses must be the same function
    bv = E.layout_of(model)
    allowed = E.allowed_ids(bv)
    res = {"model": CKPT, "config": CONFIG, "n_patches": a.n, "k": a.k, "conditions": {}}
    ok_all = True
    for cond in ("S2", "S1S2"):
        ds = from_config(cfg, "train", condition=cond)
        pos = np.arange(a.n)
        prompts = torch.stack([ds.prompt(int(p), cond) for p in pos])
        pp = ds.prompt_positions(0, cond)
        ppos = None if pp is None else pp.unsqueeze(0).expand(a.n, -1).contiguous()
        with torch.no_grad():
            r = decode_steps(model, prompts, k_samples=a.k, seed=0, autocast=None, position_ids=ppos)
        emitted = torch.from_numpy(r["emitted"].astype(np.int64))               # (B, K, 20)
        A = torch.randn(a.n, a.k, generator=torch.Generator().manual_seed(1))
        out = {}
        for name, fn in (("replicated", lambda: loss_replicated(model, E, prompts, ppos, emitted, A, allowed)),
                         ("shared", lambda: loss_shared(model, E, prompts, ppos, emitted, A, allowed)),
                         ("control_wrong_order", lambda: loss_shared(model, E, prompts, ppos, emitted, A, allowed, True))):
            model.zero_grad(set_to_none=True)
            t0 = time.time()
            loss = fn()
            loss.backward()
            out[name] = (float(loss), grads(model), time.time() - t0)
        g_r, g_s, g_c = out["replicated"][1], out["shared"][1], out["control_wrong_order"][1]
        scale = max(float(v.abs().max()) for v in g_r.values())
        d_s = max(float((g_s[n] - g_r[n]).abs().max()) for n in g_r)
        d_c = max(float((g_c[n] - g_r[n]).abs().max()) for n in g_r)
        same_keys = set(g_r) == set(g_s)
        ok = same_keys and d_s <= 1e-4 * scale and abs(out["shared"][0] - out["replicated"][0]) <= 1e-5 * max(
            1.0, abs(out["replicated"][0]))
        ctl = d_c > 1e-2 * scale
        ok_all &= ok and ctl
        res["conditions"][cond] = {
            "prompt_len": int(prompts.shape[1]), "lengths": ((emitted >= 0).sum(-1)).tolist(),
            "loss": {k_: v[0] for k_, v in out.items()}, "seconds_cpu": {k_: round(v[2], 2) for k_, v in out.items()},
            "trainable_tensors_with_grad": len(g_r), "max_abs_grad": scale,
            "max_abs_diff_shared": d_s, "rel_diff_shared": d_s / scale,
            "max_abs_diff_control": d_c, "rel_diff_control": d_c / scale,
            "status": "PASS" if (ok and ctl) else "FAIL", "control_fired": ctl}
        print(cond, json.dumps({k_: v for k_, v in res["conditions"][cond].items() if k_ != "lengths"}), flush=True)
    res["status"] = "PASS" if ok_all else "FAIL"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
