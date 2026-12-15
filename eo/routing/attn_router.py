"""Routers that see other tokens (MoR router inputs, session router-attn, 2026-12-15).

A token-choice MoR router (model/mor_model/token_choice_router.py) decides each position's depth from one vector, the
residual state entering the shared recursion block. It sees no other token except through what layer 0 wrote into that
state, and no explicit relative position (RoPE rotates only Q and K). This module gives it both, opt-in by config:

  mor.router_type: attn_mlp         AttnMLPRouter: a small causal attention of the router's own before arm A's MLP.
  mor.router_attn: {heads: 2, head_dim: 64}   (optional; these are the defaults)

    z      = x                                   (the router's input as the layer hands it: x / mor.temp)
    q,k,v  = W_q n, W_k n, W_v n,  n = RMSNorm(z)          heads x head_dim each, no bias
    q,k    = RoPE(q, k) with the layer's own rotary rows (per row: the mixture's lattice positions)
    a      = W_o SDPA(q, k, v; the layer's own causal / padding mask)
    logits = MLP(z + a),  MLP = arm A's MLPRouter (h -> 2h -> n, GELU, no bias)

The layer hands the router its mask and rotary rows through `RouterContext`, a plain object shared by the layer
(`eo_router_ctx`) and the router (`eo_ctx`): no parameter, nothing in the state dict, and the router is still called as
`mor_router(x)`, so evaluation wrappers around it (eo/eval/teacher_forced.DepthOverride) keep working.

The module is named `mor_router` in the layer, like arm A's, so the trainer treats it exactly as A's router (the main
optimizer group, weight decay on its matrices, the joint gradient clip; docs PAPER_B_PLAN intervention 8's note).

Refused: a forward without context (a layer that never set it), a cached incremental forward (cache_position not
starting at 0: the router's attention would see only the new tokens), a 2-D mask (flash attention's padding form).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.mor_model.util import MLPRouter


class RouterContext:
    """What the MoR layer hands its router for one forward: the 4-D additive mask the blocks see (None = plain causal,
    SDPA's no-padding form), the rotary (cos, sin) rows, and whether the forward continues a cache."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.attention_mask: Optional[torch.Tensor] = None
        self.position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.incremental = False
        self.ready = False

    def set(self, attention_mask, position_embeddings, cache_position=None) -> None:
        self.attention_mask = attention_mask
        self.position_embeddings = position_embeddings
        self.incremental = bool(cache_position is not None and cache_position.numel() > 0 and int(cache_position.reshape(-1)[0]) != 0)
        self.ready = True


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class _RMSNorm(nn.Module):
    """LlamaRMSNorm's arithmetic (fp32 variance, weight times the normalised input in the input's dtype)."""

    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


class RouterAttention(nn.Module):
    def __init__(self, config, heads: int = 2, head_dim: Optional[int] = None):
        super().__init__()
        h = config.hidden_size
        self.heads = int(heads)
        self.head_dim = int(head_dim or getattr(config, "head_dim", None) or h // config.num_attention_heads)
        self.norm = _RMSNorm(h, float(getattr(config, "rms_norm_eps", 1e-6)))
        self.q_proj = nn.Linear(h, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, h, bias=False)
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            lin.weight.data.normal_(mean=0.0, std=config.initializer_range)

    def forward(self, x, attention_mask, position_embeddings):
        bs, L, _ = x.shape
        n = self.norm(x)
        q = self.q_proj(n).view(bs, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(n).view(bs, L, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(n).view(bs, L, self.heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        if cos.shape[-1] != self.head_dim:
            raise ValueError(f"router attention: head_dim {self.head_dim}, rotary rows of {cos.shape[-1]}")
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)          # (b or 1, 1, L, d)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        mask = attention_mask
        if mask is not None:
            if mask.dim() != 4:
                raise ValueError(f"router attention: a {mask.dim()}-D mask; it reads the 4-D additive mask the blocks see")
            mask = mask[:, :, :, :L]
        o = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mask,
                                           is_causal=bool(mask is None and L > 1))
        return self.o_proj(o.transpose(1, 2).reshape(bs, L, self.heads * self.head_dim))


class AttnMLPRouter(nn.Module):
    """Arm A's MLP router behind a small causal attention of its own (module docstring)."""

    def __init__(self, config, out_dim: int = 1, heads: int = 2, head_dim: Optional[int] = None):
        super().__init__()
        self.config = config
        self.attn = RouterAttention(config, heads=heads, head_dim=head_dim)
        self.mlp = MLPRouter(config, out_dim=out_dim)
        self.eo_ctx = RouterContext()
        self.eo_attn_scale = 1.0        # the gate's use check (eval): 0 zeroes the attention's contribution

    def forward(self, x):
        ctx = self.eo_ctx
        if not ctx.ready:
            raise RuntimeError("attn_mlp router: no context for this forward (the MoR layer sets eo_router_ctx)")
        if ctx.incremental:
            raise RuntimeError("attn_mlp router: a cached incremental forward; the router's attention needs the whole "
                               "sequence (decode uncached)")
        a = self.attn(x, ctx.attention_mask, ctx.position_embeddings)
        if self.eo_attn_scale != 1.0:
            a = a * self.eo_attn_scale
        return self.mlp(x + a)


def build_router(config, cfg, out_dim: int):
    """The layer's router for mor.router_type attn_mlp (None for any other type: the layer builds its own)."""
    if cfg.mor.get("router_type", None) != "attn_mlp":
        if cfg.mor.get("router_attn", None) is not None:
            raise ValueError("mor.router_attn is set but mor.router_type is not attn_mlp")
        return None
    kw = dict(cfg.mor.get("router_attn", None) or {})
    unknown = set(kw) - {"heads", "head_dim"}
    if unknown:
        raise ValueError(f"mor.router_attn: unknown keys {sorted(unknown)}")
    return AttnMLPRouter(config, out_dim=out_dim, **kw)
