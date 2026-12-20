# eo/routing/honest_exits.py
"""Honest exits (Paper C MoR analyses plan, 6.1.4, 2026-12-20): keep every depth trained for every slot while a learned
router chooses. `.venv`, torch only.

WHY. A learned token-choice router trains only the depths it sends positions to. A depth a slot is no longer routed to
stops learning for that slot, goes stale, and looks worse to the router the longer it is not chosen (a lock-in). Under
router-dense's arm (dense_mx) the router's signal is the exact marginal over the nested exits; on top of it, this block
keeps the exits honest: on each training forward a seeded share of the BODY positions (the compute target's body:
image, BEN class and map-cell positions; eo/train/compute_target.body_classes) is sent to a depth drawn uniformly from
1..Nr, whatever the router says. Those positions are trained by the LM loss at the drawn depth like any other, and are
left out of everything the router learns from or is priced on:
  * the dense exploration (the trainer removes them from the explore mask, so no marginal is computed on them);
  * the compute price's soft term (the MoR layer drops them from the priced body);
  * the controller's hard mean (the trainer subtracts their counts from the update's per-class depth counts).
The router's z-loss is unchanged (as in A and D: every position, padding included).
From update `until` + 1 on (the anneal) no position is drawn: the router alone routes.

CONFIG (`mor.token.honest`, absent = off; `read_block`):
    rate   share of the body positions drawn per training forward, 0 <= rate < 1 (0: off, the forward is dense_mx's
           bit for bit; gate HX1)
    seed   the draw's seed (per forward: draw_seed(seed, global_step, micro-batch, rank))
    until  the last update (1-based, the trainer's global_step + 1 during it) that draws; later updates draw nothing
and it needs router-dense's `mor.token.dense` (and so a learned softmax router, gating one, balancing compute,
row_index batch).

Per update the trainer writes `honest` into the depth-shares line: the drawn positions' counts per class and depth
(the same layout as `counts`, which INCLUDES them: the router's own table is counts - honest.counts), their number,
and whether the update drew.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional, Tuple

import torch

KEYS = ("rate", "seed", "until")


def _get(node, key, default=None):
    if node is None:
        return default
    try:
        return node.get(key, default)
    except AttributeError:
        return getattr(node, key, default)


def read_block(cfg) -> Optional[Dict]:
    """`mor.token.honest` checked, or None when absent. Raises ValueError with the reason."""
    mor = _get(cfg, "mor") or {}
    tok = _get(mor, "token") or {}
    blk = _get(tok, "honest")
    if blk is None:
        return None
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(blk):
            blk = OmegaConf.to_container(blk, resolve=True)
    except ImportError:
        pass
    blk = dict(blk)
    extra, missing = sorted(set(blk) - set(KEYS)), [k for k in KEYS if k not in blk]
    if extra or missing:
        raise ValueError(f"mor.token.honest must hold exactly {list(KEYS)}: unknown {extra}, missing {missing}")
    rate = blk["rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)):
        raise ValueError(f"mor.token.honest.rate must be a finite number, got {rate!r}")
    if not 0.0 <= float(rate) < 1.0:
        raise ValueError(f"mor.token.honest.rate {rate} must lie in [0, 1)")
    for k in ("seed", "until"):
        if isinstance(blk[k], bool) or not isinstance(blk[k], int):
            raise ValueError(f"mor.token.honest.{k} must be an integer, got {blk[k]!r}")
    if int(blk["until"]) < 0:
        raise ValueError(f"mor.token.honest.until {blk['until']} must be >= 0")
    p = []
    if _get(tok, "dense") is None:
        p.append("router-dense's mor.token.dense (honest exits are defined on its arm)")
    else:
        from eo.routing import dense_exits as DE
        DE.read_block(cfg)          # raises with its own reasons (router, gating one, compute, row_index batch)
    if p:
        raise ValueError("mor.token.honest needs " + "; ".join(p))
    return {"rate": float(rate), "seed": int(blk["seed"]), "until": int(blk["until"])}


def draw_seed(seed: int, *parts) -> int:
    """A 63-bit generator seed from the block's seed and the forward's identity, the same on any card; tagged apart
    from router-dense's draw so the two never share a stream."""
    h = hashlib.blake2b(repr(("honest", int(seed)) + tuple(parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & ((1 << 63) - 1)


def active(block: Dict, update: int) -> bool:
    """Whether update `update` (1-based) draws."""
    return float(block["rate"]) > 0.0 and int(update) <= int(block["until"])


def draw(cls: torch.Tensor, body_classes: torch.Tensor, rate: float, seed: int, n_depth: int
         ) -> Tuple[torch.Tensor, torch.Tensor]:
    """(mask, depth), each (B, L) on cls's device: each body position (cls >= 0 and body_classes[cls]) drawn with
    probability `rate`, and a depth index 0..n_depth-1 drawn uniformly for every position (used where mask is True).
    From a CPU generator: the same draw on any card."""
    B, L = cls.shape
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.rand((B, L), generator=g, dtype=torch.float64)
    dep = torch.randint(0, int(n_depth), (B, L), generator=g, dtype=torch.long)
    c = cls.detach().cpu()
    body = body_classes.detach().cpu().bool()[c.clamp(min=0)] & (c >= 0)
    mask = (u < float(rate)) & body
    return mask.to(cls.device), dep.to(cls.device)


def counts(cls: torch.Tensor, mask: torch.Tensor, depth: torch.Tensor, n_classes: int, n_depth: int) -> torch.Tensor:
    """(n_classes, n_depth) long: the drawn positions by class and drawn depth (the layout of the depth shares)."""
    c = cls.clamp(min=0).reshape(-1)
    flat = c * int(n_depth) + depth.reshape(-1)
    w = (mask & (cls >= 0)).long().reshape(-1)
    return torch.zeros(int(n_classes) * int(n_depth), dtype=torch.long, device=cls.device
                       ).scatter_add_(0, flat, w).view(int(n_classes), int(n_depth))
