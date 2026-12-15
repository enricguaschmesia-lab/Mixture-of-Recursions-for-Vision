# eo/routing/dense_exits.py
"""router-dense (MoR router inputs, 2026-12-15): dense counterfactual training of the token-choice router over the
nested exits (router-ideas' idea 2; DMO's exact marginal, PonderNet). `.venv`, torch only.

WHY. The token-choice router's only LM gradient is its gate (`x_in + w * h_d`): "scale this token's output", never
"another depth would have been better". Depths are nested, so a position run through every pass has all its exits:
exit d is x_in + h_d (gating `one`), then the last unique layer, the norm and the head, p_d(y) for d = 1..Nr. On a random
share of the positions every exit is scored, and the router learns from

    L_router = mean over explored positions of  -log sum_d pi_d * p_d(y)          (pi = softmax of the router's logits)

with p_d held fixed (no graph): nothing on the scored path (the recursion blocks, the last layer, the norm, the head) learns
from it, and the router gets a counterfactual signal about depth. Under `gating: one` the router has no other LM path. Like
A's router terms (gate, balancing, z), the loss also reaches layer 0 and the embeddings through the router's input.
A compute price (eo/train/compute_target.py, B1's controller) on the body positions' soft depth holds the hard mean.

WHAT IS EXACT. Each explored position's exits are its single-token counterfactuals: the forward with THAT position alone
moved to depth d and every other position at its routed depth.
  * In the passes (model/mor_model/token_choice_router.py): an explored position runs every pass; in a pass deeper than
    its routed depth it sees the pass's routed tokens and itself, and no other position sees it as a key. So the other
    positions' states are the plain forward's, and its own state at pass k is what it would be had it been routed to k.
    Its effect on others' context at the deeper passes (README F5, H-ctx) is not counted: the per-token marginal.
  * In the last layer (`exit_logprobs`): its query and its own key and value come from the exit's state, every other key
    and value from the realised states entering that layer.
At the routed depth the exit is the realised forward's own prediction (the trainer checks it every update).

CONFIG (`mor.token.dense`, absent = off; `read_block`):
    rate   share of the positions with a target explored per micro-batch, 0 < rate <= 1
    seed   the exploration draw's seed (per forward: draw_seed(seed, global_step, micro-batch, rank))
    coeff  the marginal loss's weight beside the micro-batch's mean CE (1.0: both are nats per position)
and it needs a learned softmax router at alpha 1.0, `gating: one`, no KV sharing, and `balancing: compute`.

FOR router-dyn. `exit_logprobs(last_layer, norm, head, final, exits, rows, cols, mask4d, rotary, targets)` scores any set
of per-position candidate states against a realised sequence (it is not tied to the MoR layer), and `marginal` is the
loss on any (n, D) router log-probabilities against (n, D) exit log-likelihoods.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

KEYS = ("rate", "seed", "coeff")


def _get(node, key, default=None):
    if node is None:
        return default
    try:
        return node.get(key, default)
    except AttributeError:
        return getattr(node, key, default)


def read_block(cfg) -> Optional[Dict]:
    """`mor.token.dense` checked, or None when absent. Raises ValueError with the reason."""
    mor = _get(cfg, "mor") or {}
    tok = _get(mor, "token") or {}
    blk = _get(tok, "dense")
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
        raise ValueError(f"mor.token.dense must hold exactly {list(KEYS)}: unknown {extra}, missing {missing}")
    rate, coeff = blk["rate"], blk["coeff"]
    for k, v in (("rate", rate), ("coeff", coeff)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"mor.token.dense.{k} must be a finite number, got {v!r}")
    if not 0.0 < float(rate) <= 1.0:
        raise ValueError(f"mor.token.dense.rate {rate} must lie in (0, 1]")
    if not float(coeff) > 0.0:
        raise ValueError(f"mor.token.dense.coeff {coeff} must be positive")
    if isinstance(blk["seed"], bool) or not isinstance(blk["seed"], int):
        raise ValueError(f"mor.token.dense.seed must be an integer, got {blk['seed']!r}")
    p = []
    if not _get(mor, "enable") or _get(mor, "type") != "token":
        p.append("a token-choice MoR (mor.enable true, mor.type token)")
    if _get(mor, "rand_router"):
        p.append("a learned router (mor.rand_router false)")
    if _get(tok, "router_func", "softmax") != "softmax" or float(_get(tok, "alpha", 1.0)) != 1.0:
        p.append("a softmax router at alpha 1.0")
    if _get(tok, "gating", "weighted") != "one":
        p.append("mor.token.gating one (an exit is x_in + h_d; the gate would be a second path to the router)")
    if _get(tok, "balancing") != "compute":
        p.append("mor.token.balancing compute (the price holds the compute; the marginal alone prefers depth)")
    if str(_get(tok, "row_index", "packed")) != "batch":
        p.append("mor.token.row_index batch (upstream's packed-row indexing misreads rows after an empty one, and "
                 "exploration changes which rows are empty: the realised forward would move)")
    kv = _get(cfg, "kv_sharing") or {}
    if _get(kv, "enable"):
        p.append("kv_sharing off (exploration packs the passes)")
    rec = _get(cfg, "recursive") or {}
    if _get(rec, "sharing") != "middle_cycle":
        p.append("recursive.sharing middle_cycle (a last unique layer to score the exits with)")
    if _get(cfg, "gradient_checkpointing"):
        p.append("gradient_checkpointing off (the MoR layer would run twice)")
    if p:
        raise ValueError("mor.token.dense needs " + "; ".join(p))
    return {"rate": float(rate), "seed": int(blk["seed"]), "coeff": float(coeff)}


def draw_seed(seed: int, *parts) -> int:
    """A 63-bit generator seed from the block's seed and the forward's identity, the same on any card."""
    h = hashlib.blake2b(repr(("dense", int(seed)) + tuple(parts)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") & ((1 << 63) - 1)


def explore_mask(labels: torch.Tensor, rate: float, seed: int) -> torch.Tensor:
    """(B, L) bool: each position whose next token is a target (labels[:, t + 1] != -100) explored with probability
    `rate`, from a CPU generator (the same draw on any card). The last position predicts nothing and is never drawn."""
    B, L = labels.shape
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.rand((B, L), generator=g, dtype=torch.float64)
    has = torch.zeros((B, L), dtype=torch.bool)
    has[:, :-1] = labels[:, 1:].detach().cpu() != -100
    return ((u < rate) & has).to(labels.device)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rope(x, cos, sin):
    """x (..., heads, hd) with cos, sin (..., hd): the Llama rotation (apply_rotary_pos_emb's, on one tensor)."""
    return x * cos.unsqueeze(-2) + _rotate_half(x) * sin.unsqueeze(-2)


@torch.no_grad()
def exit_logprobs(layer, norm, head, final: torch.Tensor, exits: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor,
                  mask4d: Optional[torch.Tensor], rotary: Tuple[torch.Tensor, torch.Tensor], targets: torch.Tensor,
                  chunk: int = 256, self_key: bool = True) -> torch.Tensor:
    """log p(target) at each candidate state, through the last unique layer, the norm and the head. (n, D) float32.

    final   (B, L, H) the realised states entering `layer` (its keys and values for every other position)
    exits   (n, D, H) candidate states of the n positions (rows[i], cols[i]); D candidates each (the exits)
    mask4d  the additive (B or 1, 1, L, L) mask the layer received, or None (plain causal)
    rotary  (cos, sin), (B or 1, L, head_dim), the rows the layer received
    targets (n,) the token each position predicts
    self_key  False: the position's own key and value stay the realised ones (the gate's control; not a counterfactual)
    Queries are taken a row at a time, `chunk` at once, against that row's keys and values.
    """
    attn = layer.self_attn
    hd, scaling = attn.head_dim, attn.scaling
    n_rep = attn.num_key_value_groups
    B, L, H = final.shape
    n, D, _ = exits.shape
    cos, sin = rotary
    out = torch.empty((n, D), dtype=torch.float32, device=final.device)
    ar = torch.arange(L, device=final.device)
    for b in torch.unique(rows).tolist():
        at = torch.nonzero(rows == b).flatten()
        cb, sb = cos[b if cos.shape[0] > 1 else 0], sin[b if sin.shape[0] > 1 else 0]       # (L, hd)
        hs = layer.input_layernorm(final[b])
        Kb = _rope(attn.k_proj(hs).view(L, -1, hd), cb, sb).repeat_interleave(n_rep, dim=1)   # (L, heads, hd)
        Vb = attn.v_proj(hs).view(L, -1, hd).repeat_interleave(n_rep, dim=1)
        for s in range(0, at.numel(), chunk):
            i = at[s:s + chunk]
            c = cols[i]
            m = i.numel()
            # the additive mask row of each query over every key; its own column is the exit's key (self_key)
            if mask4d is None:
                mrow = torch.where(ar.unsqueeze(0) <= c.unsqueeze(1), 0.0, float("-inf"))
            else:
                mrow = mask4d[b if mask4d.shape[0] > 1 else 0, 0][c, :L].float()
                mrow = torch.where(mrow <= torch.finfo(mask4d.dtype).min / 2, float("-inf"), mrow)
            mself = mrow[torch.arange(m, device=final.device), c].clone()
            if self_key:
                mrow = mrow.masked_fill(ar.unsqueeze(0) == c.unsqueeze(1), float("-inf"))
            cr, sr = cb[c], sb[c]
            for d in range(D):
                z = exits[i, d].to(final.dtype)
                hz = layer.input_layernorm(z)
                q = _rope(attn.q_proj(hz).view(m, -1, hd), cr, sr)
                logit = torch.einsum("mhd,lhd->mhl", q, Kb).float() * scaling + mrow.unsqueeze(1)
                if self_key:
                    ks = _rope(attn.k_proj(hz).view(m, -1, hd), cr, sr).repeat_interleave(n_rep, dim=1)
                    vs = attn.v_proj(hz).view(m, -1, hd).repeat_interleave(n_rep, dim=1)
                    lself = (q * ks).sum(-1).float() * scaling + mself.unsqueeze(1)
                    w = torch.softmax(torch.cat([logit, lself.unsqueeze(-1)], dim=-1), dim=-1)
                    o = torch.einsum("mhl,lhd->mhd", w[..., :L].to(Vb.dtype), Vb) + w[..., L:].to(vs.dtype) * vs
                else:
                    w = torch.softmax(logit, dim=-1)
                    o = torch.einsum("mhl,lhd->mhd", w.to(Vb.dtype), Vb)
                a = attn.o_proj(o.reshape(m, -1).to(z.dtype))
                z2 = z + a
                z3 = z2 + layer.mlp(layer.post_attention_layernorm(z2))
                lp = F.log_softmax(head(norm(z3)).float(), dim=-1)
                out[i, d] = lp.gather(-1, targets[i].view(-1, 1)).squeeze(-1)
    return out


def marginal(router_logits: torch.Tensor, exit_logp: torch.Tensor) -> torch.Tensor:
    """Per position -log sum_d pi_d p_d(y), pi = softmax(router_logits), in float32; exit_logp is held fixed."""
    logpi = F.log_softmax(router_logits.float(), dim=-1)
    return -torch.logsumexp(logpi + exit_logp.detach().float(), dim=-1)


def score(model, ctx: Dict, labels: torch.Tensor) -> Dict:
    """The trainer's call: the explored positions' exit log-likelihoods for a MoRLlamaForCausalLM `model` (unwrapped)
    from the MoR layer's eo_dense_out `ctx`, and the router's loss on them with its graph."""
    rows, cols = ctx["rows"], ctx["cols"]
    targets = labels[rows, cols + 1]
    if bool((targets < 0).any()):
        raise RuntimeError("router-dense: an explored position has no target")
    logp = exit_logprobs(model.model.layers[-1], model.model.norm, model.lm_head, ctx["final"], ctx["exits"],
                         rows, cols, ctx["attention_mask"], ctx["position_embeddings"], targets)
    per = marginal(ctx["logits"], logp)
    return {"logp": logp, "per": per, "loss": per.mean() if per.numel() else ctx["logits"].sum() * 0.0}
