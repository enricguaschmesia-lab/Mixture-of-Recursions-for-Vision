"""The router's probability as a key bias in the deeper passes (router-ideas idea 1; session router-ctxbias, 15 Dec 2026).

Opt-in by `mor.token.ctx_bias` on a learned token-choice router (model/mor_model/token_choice_router.py). Absent, the
layer runs upstream's loop unchanged.

What changes. Every pass runs over every position (as K-mx's sharing path does), each position carrying its own state
from pass to pass. At pass k (k = 2, 3; pass 1 takes none), each KEY j gets an additive bias on the attention logits:

    training:   b_j(k) = log P_tau,j(depth >= k),  P_tau = softmax(z_j / tau)   (z_j the router's logits)
    evaluation: b_j(k) = 0 if j's top-1 depth >= k, else NEG                    (hard routing)

so a position routed shallower than k is invisible to pass k at evaluation, exactly as A's packing makes it
(A packs the positions routed at >= k and lets them attend only to each other; here the same keys are visible and
the rest are masked; a gate in verify_ctx_bias.py checks the two agree). Each position's own output is A's: its
input plus the gate (its top-1 probability at temperature 1, `gating: weighted`) times its state after its top-1 depth.

What it gives the router. With the soft bias, the router of a source position j gets a gradient from every later
position that reads j at passes 2-3: its value as context, which the gate never carries (README F4). The control
arm (`detach: true`) runs the same forward with the bias detached, so the router gets only A's gradients.

Training to evaluation. tau is annealed geometrically from tau_start to tau_end over `anneal_steps` optimizer updates
and held at tau_end after (the trainer hands the layer its update count, eo_ctx_step, on every training forward; a
training forward without it raises). As tau -> 0, P_tau(depth >= k) -> 1 or 0 by the top-1 depth, so the soft
bias tends to the hard mask the evaluation uses. Why not a hard forward with a straight-through soft gradient: the
gradient of the loss with respect to a key's bias is its attention weight times (value - output) . grad, and a key
masked in the forward has weight 0, so a position routed shallower than k would get no context gradient at all; the
router could only learn to withdraw a position from the deeper passes' context, never to add one.

Config (all keys required when the block is present):
    mor.token.ctx_bias:
      tau_start: 1.0
      tau_end: 0.05
      anneal_steps: 2970        # optimizer updates; held at tau_end after
      detach: false             # true: the control (no gradient through the bias)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

NEG = -1.0e4        # a masked key's bias: exp(NEG) is 0 in fp16 and fp32; the soft bias is clamped to it too
KEYS = ("tau_start", "tau_end", "anneal_steps", "detach")


def read(cfg) -> Optional[dict]:
    """The layer's ctx_bias settings, or None when the block is absent (the default path)."""
    blk = cfg.mor.token.get("ctx_bias", None)
    if blk is None:
        return None
    blk = dict(blk)
    if set(blk) != set(KEYS):
        raise ValueError(f"mor.token.ctx_bias keys {sorted(blk)}: need exactly {sorted(KEYS)}")
    if cfg.mor.rand_router:
        raise ValueError("mor.token.ctx_bias needs a learned router (mor.rand_router: false)")
    if cfg.get("kv_sharing", None) is not None and cfg.kv_sharing.get("enable", False):
        raise ValueError("mor.token.ctx_bias and kv_sharing on one model: two definitions of the deeper passes' keys")
    if cfg.mor.token.get("router_func", "softmax") != "softmax":
        raise ValueError("mor.token.ctx_bias needs router_func softmax (P(depth >= k) from the router's softmax)")
    if cfg.mor.token.get("balancing", None) == "loss_free":
        raise ValueError("mor.token.ctx_bias with loss_free balancing: the top-1 would not be the softmax's")
    if int(cfg.mor.token.get("bal_warmup_step", 0) or 0) != 0:
        raise ValueError("mor.token.ctx_bias with a balancing warm-up: the forced depth would not be the bias's")
    out = {"tau_start": float(blk["tau_start"]), "tau_end": float(blk["tau_end"]),
           "anneal_steps": int(blk["anneal_steps"]), "detach": bool(blk["detach"])}
    if not (0 < out["tau_end"] <= out["tau_start"]) or out["anneal_steps"] < 1:
        raise ValueError(f"mor.token.ctx_bias: need 0 < tau_end <= tau_start and anneal_steps >= 1, got {out}")
    if not isinstance(blk["detach"], bool):
        raise ValueError("mor.token.ctx_bias.detach must be true or false")
    return out


def tau(ctx: dict, step: int) -> float:
    """tau at optimizer update `step`: geometric from tau_start to tau_end over anneal_steps, then tau_end."""
    f = min(1.0, max(0, int(step)) / ctx["anneal_steps"])
    return ctx["tau_start"] * math.exp(f * math.log(ctx["tau_end"] / ctx["tau_start"]))


def soft_bias(router_weights: torch.Tensor, k: int, t: float) -> torch.Tensor:
    """log P_t(depth >= k+1) per position, k the 0-based pass index (>= 1): [bs, L] in fp32, clamped to NEG."""
    z = router_weights.float() / t
    return (torch.logsumexp(z[..., k:], -1) - torch.logsumexp(z, -1)).clamp(min=NEG)


def hard_bias(top: torch.Tensor, k: int) -> torch.Tensor:
    """0 where the top-1 depth (0-based) reaches pass k, NEG elsewhere: [bs, L] fp32."""
    return torch.where(top >= k, 0.0, NEG).to(torch.float32)


def base_mask(attention_mask: Optional[torch.Tensor], bs: int, L: int, device, dtype) -> torch.Tensor:
    """The causal (and padding) mask as a float [bs or 1, 1, L, L], the model's own when it gave a 4D one."""
    if attention_mask is None:
        m = torch.full((L, L), torch.finfo(dtype).min, dtype=dtype, device=device).triu(1)
        return m.view(1, 1, L, L)
    if attention_mask.dim() != 4:
        raise NotImplementedError(f"ctx_bias: a {attention_mask.dim()}D attention mask")
    m = attention_mask[:, :, :, :L]
    if m.shape[-2] != L or m.dtype == torch.bool:
        raise NotImplementedError(f"ctx_bias: mask {tuple(m.shape)} {m.dtype} for {L} positions (incremental decoding "
                                  "and boolean masks are not supported)")
    return m


def run_passes(layer, x, router_weights, top, weights, attention_mask, position_ids, past_key_value, output_attentions,
               use_cache, cache_position, position_embeddings, kwargs):
    """Every pass over every position with the key bias at passes >= 2; returns (final_x, the last layer's outputs).

    final_x = x + w * h_{top}, h_d the state after pass d (A's exit and gate)."""
    ctx = layer.eo_ctx
    bs, L, hid = x.shape
    if cache_position is not None and int(cache_position.reshape(-1)[0]) != 0:
        raise NotImplementedError("ctx_bias: incremental decoding (a cache that already holds keys) is not supported")
    soft = layer.training
    if soft:
        step = getattr(layer, "eo_ctx_step", None)
        if step is None:
            raise RuntimeError("ctx_bias: a training forward without the update count (eo_ctx_step); the trainer sets it")
        t = tau(ctx, step)
        layer.eo_ctx_tau = t
    elif getattr(layer, "eo_ctx_eval_tau", None) is not None:    # diagnostic only: the soft forward at a given tau
        soft, t = True, float(layer.eo_ctx_eval_tau)
    base = None
    h = x
    states = []
    outputs = None
    for index, block in enumerate(layer.block_list):
        if index == 0:
            mask = attention_mask                     # pass 1: every key at bias 0, the model's own mask
        else:
            if base is None:
                base = base_mask(attention_mask, bs, L, x.device, x.dtype)
            b = soft_bias(router_weights, index, t) if soft else hard_bias(top, index)
            if soft and ctx["detach"]:
                b = b.detach()
            mask = base + b.to(base.dtype)[:, None, None, :]
        for blk in block:
            outputs = blk(h, attention_mask=mask, position_ids=position_ids, past_key_value=past_key_value,
                          output_attentions=output_attentions, use_cache=use_cache, cache_position=cache_position,
                          position_embeddings=position_embeddings, **kwargs)
            h = outputs[0]
        states.append(h)
    hs = torch.stack(states, 0)                                           # [Nr, bs, L, hid]
    sel = torch.gather(hs, 0, top.view(1, bs, L, 1).expand(1, bs, L, hid))[0]
    if layer.cfg.mor.token.get("gating", "weighted") == "weighted":
        sel = sel * weights
    return x + sel.to(x.dtype), outputs
