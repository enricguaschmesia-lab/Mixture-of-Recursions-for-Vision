# eo/train/router_inputs.py
"""Explicit router inputs for the token-choice MoR router (MoR router-inputs exploration, router-pos, 15 Dec 2026).

`mor.token.router_inputs` (absent: the router reads the raw residual x, as every earlier run, bit for bit):

    mor:
      token:
        router_inputs:
          norm: rms                 # rms: a learned-gain RMSNorm on x (LlamaRMSNorm, gain 1 at init); none: x itself
          features: [own_mod, own_row, own_col, block, tgt_mod, tgt_row, tgt_col]   # [] = P0 (normalisation only)
          code: learned             # learned: one nn.Embedding per feature; sincos (P2): row, column and block as a
                                    #   fixed 2D sinusoidal code, the two modalities learned
          init_std: null            # the embeddings' init std; null = 1 / sqrt(number of features)

The router then reads z = norm(x) + sum_f E_f(feature_f) in place of x (temperature as before). Arms: P0
(eo_mor_mx/p0_mx: norm rms, no features) isolates the normalisation; P1 (eo_mor_mx/p1_mx) adds the features.

THE FEATURES are a function of the token ids alone (and so of the prefix: a position's features never read a later
token), so training, teacher-forced evaluation and uncached decoding compute the same ones without a sixth batch key
(CLAUDE.md's closed five keys). MoRLlamaModel.forward hands the layer its input_ids (`eo_router_ids`) for the forward.
Modality ids are eo.generate.uncached.modality_ids_of's (image codes 1-6, BEN classes 8, dates 9, map codes 10, the rest
0), with map codes split by the row's task token (BO_MAP_<task>, which precedes them in every row):

  own_mod   the token's class: 0 other (delimiters, task tokens, padding), 1-6 S2L2A..LULC, 8 BEN class, 9 date,
            10/11/12 map code of PASTIS/CLOUDSEN12/KUROSIWO, 13 map code under another task token; 14 classes.
  own_row,  for a token of a GRID block (a run of one image or map class, 196 long in every layout of the mixture, raster
  own_col   order): k // 14 and k % 14 for its index k in the run; 14 ("none") for any other token.
  block     the number of grid blocks started at or before the position, capped at 15 (block order in the sequence).
  tgt_mod,  the token the position PREDICTS, as far as the layout fixes it from the prefix:
  tgt_row,    a grid token at k < 195 -> its own class at k + 1; at k = 195 -> 0 (the block's EO follows), none;
  tgt_col     an image BO (BO_S2L2A ..) or BO_MAP_<task> -> that class at (0, 0);
              BO_BEN or a BEN class -> 8 (BEN's labels follow until EO_BEN), none;
              BO_DATE or a date token -> 9, none;   anything else -> 0, none.
            In teacher forcing this equals the next token's class wherever the layout fixes it (gate RI2 measures where
            it differs: an EO followed by a BO, the end of a BEN or date run).

Gate: eo/scripts/verify_router_inputs.py.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

FEATURES = ("own_mod", "own_row", "own_col", "block", "tgt_mod", "tgt_row", "tgt_col")
N_CLASS, N_RC, N_BLOCK = 14, 15, 16
SIZES = {"own_mod": N_CLASS, "own_row": N_RC, "own_col": N_RC, "block": N_BLOCK,
         "tgt_mod": N_CLASS, "tgt_row": N_RC, "tgt_col": N_RC}
GRID, SIDE, NONE_RC = 196, 14, 14
MAP_TASKS = ("PASTIS", "CLOUDSEN12", "KUROSIWO")
C_OTHER, C_BEN, C_DATE, C_MAP0, C_MAP_OTHER = 0, 8, 9, 10, 13
_LUT: Dict[int, dict] = {}


def read_block(cfg) -> Optional[dict]:
    """The validated `mor.token.router_inputs` block as a plain dict, or None when absent."""
    mor = cfg.get("mor", None) if hasattr(cfg, "get") else None
    tok = mor.get("token", None) if mor is not None else None
    blk = tok.get("router_inputs", None) if tok is not None else None
    if blk is None:
        return None
    blk = dict(blk)
    unknown = set(blk) - {"norm", "features", "code", "init_std"}
    if unknown:
        raise ValueError(f"mor.token.router_inputs: unknown keys {sorted(unknown)}")
    norm = str(blk.get("norm", "rms"))
    feats = [str(f) for f in (blk.get("features", None) or [])]
    code = str(blk.get("code", "learned"))
    if norm not in ("rms", "none"):
        raise ValueError(f"mor.token.router_inputs.norm {norm!r}: rms or none")
    bad = [f for f in feats if f not in FEATURES]
    if bad or len(set(feats)) != len(feats):
        raise ValueError(f"mor.token.router_inputs.features {feats}: each once, from {FEATURES}")
    if code not in ("learned", "sincos"):
        raise ValueError(f"mor.token.router_inputs.code {code!r}: learned or sincos")
    if norm == "none" and not feats:
        raise ValueError("mor.token.router_inputs with norm none and no features is the default path: omit the block")
    std = blk.get("init_std", None)
    std = float(std) if std is not None else (1.0 / math.sqrt(len(feats)) if feats else 0.0)
    if mor.get("rand_router", False):
        raise ValueError("mor.token.router_inputs needs a learned router (mor.rand_router false)")
    if str(tok.get("balancing_scope", "micro_batch") or "micro_batch") != "micro_batch":
        raise ValueError("mor.token.router_inputs: balancing_scope update's pre-pass reads mor_router on x; not supported")
    return {"norm": norm, "features": feats, "code": code, "init_std": std}


def _tables(vocab_size: int) -> dict:
    t = _LUT.get(int(vocab_size))
    if t is not None:
        return t
    from eo.data import ben_vocab_nc as BV, map_vocab as MV, temporal_vocab_nc as TV
    lay = MV.for_total(int(vocab_size))
    bo = torch.full((int(vocab_size),), -1, dtype=torch.long)      # BO token -> the class it opens
    for i, m in enumerate(("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC"), start=1):
        bo[int(TV.get_modality(m).bo_id)] = i
    task = {}
    for name, tid in dict(lay.bo_map).items():
        cls = C_MAP0 + MAP_TASKS.index(name) if name in MAP_TASKS else C_MAP_OTHER
        bo[int(tid)] = cls
        task[int(tid)] = cls
    bo[int(BV.BO_BEN)] = C_BEN
    bo[int(TV.BO_DATE)] = C_DATE
    t = {"bo": bo, "task": task}
    _LUT[int(vocab_size)] = t
    return t


@torch.no_grad()
def features(ids: torch.Tensor, vocab_size: int) -> Dict[str, torch.Tensor]:
    """(B, L) long ids -> {feature: (B, L) long}, every feature in FEATURES (module docstring)."""
    from eo.generate.uncached import modality_ids_of
    if ids.dim() != 2:
        raise ValueError(f"router inputs: ids of shape {tuple(ids.shape)}, (B, L) expected")
    tb = _tables(vocab_size)
    dev = ids.device
    B, L = ids.shape
    mid = modality_ids_of(ids, vocab_size)
    # map codes split by the row's task token (the first BO_MAP_<task> of the row; none -> "another task")
    row_task = torch.full((B,), C_MAP_OTHER, dtype=torch.long, device=dev)
    found = torch.zeros(B, dtype=torch.bool, device=dev)
    for tid, cls in tb["task"].items():
        hit = (ids == tid).any(dim=1) & ~found
        row_task = torch.where(hit, torch.full_like(row_task, cls), row_task)
        found |= hit
    own = torch.where(mid == 10, row_task.unsqueeze(1).expand(B, L), mid)
    grid = ((own >= 1) & (own <= 6)) | ((own >= C_MAP0) & (own <= C_MAP_OTHER))
    prev_own = torch.cat([torch.full_like(own[:, :1], -1), own[:, :-1]], dim=1)
    prev_grid = torch.cat([torch.zeros_like(grid[:, :1]), grid[:, :-1]], dim=1)
    start = grid & ~(prev_grid & (prev_own == own))
    pos = torch.arange(L, device=dev).unsqueeze(0).expand(B, L)
    last_start = torch.cummax(torch.where(start, pos, torch.full_like(pos, -1)), dim=1).values
    k = torch.where(grid, (pos - last_start) % GRID, torch.zeros_like(pos))
    none = torch.full_like(pos, NONE_RC)
    own_row = torch.where(grid, k // SIDE, none)
    own_col = torch.where(grid, k % SIDE, none)
    block = torch.cumsum(start.long(), dim=1).clamp(max=N_BLOCK - 1)
    # the target, from the prefix
    bo_cls = tb["bo"].to(dev)[ids]
    in_grid_next = grid & (k < GRID - 1)
    tgt = torch.where(in_grid_next, own, torch.zeros_like(own))
    tgt = torch.where(~grid & (bo_cls >= 0), bo_cls, tgt)
    tgt = torch.where(~grid & (bo_cls < 0) & ((own == C_BEN) | (own == C_DATE)), own, tgt)
    opens_grid = ~grid & (((bo_cls >= 1) & (bo_cls <= 6)) | (bo_cls >= C_MAP0))
    kn = k + 1
    tgt_row = torch.where(in_grid_next, kn // SIDE, torch.where(opens_grid, torch.zeros_like(pos), none))
    tgt_col = torch.where(in_grid_next, kn % SIDE, torch.where(opens_grid, torch.zeros_like(pos), none))
    return {"own_mod": own, "own_row": own_row, "own_col": own_col, "block": block,
            "tgt_mod": tgt, "tgt_row": tgt_row, "tgt_col": tgt_col}


def _sincos(n: int, dim: int, scale: float) -> torch.Tensor:
    """(n, dim) fixed sinusoidal code of 0..n-1 (the last index, "none", is the zero vector), rms `scale`."""
    p = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(dim // 2, dtype=torch.float64)
    w = 1.0 / (16.0 ** (2 * i / dim))       # periods from 2 pi to ~2 pi x 16: rows, columns and blocks are < 16
    code = torch.zeros(n, dim, dtype=torch.float64)
    code[:, 0:dim // 2 * 2:2] = torch.sin(p * w)
    code[:, 1:dim // 2 * 2:2] = torch.cos(p * w)
    code[-1] = 0.0
    return (code * scale * math.sqrt(2.0)).float()


class RouterInputs(nn.Module):
    """z = norm(x) + sum_f E_f(f); see the module docstring. Built by MoRLlamaDecoderLayer when the block is set."""

    def __init__(self, config, block: dict):
        super().__init__()
        self.block = dict(block)
        self.vocab_size = int(config.vocab_size)
        h = int(config.hidden_size)
        if block["norm"] == "rms":
            from transformers.models.llama.modeling_llama import LlamaRMSNorm
            self.norm = LlamaRMSNorm(h, eps=float(getattr(config, "rms_norm_eps", 1e-6)))
        else:
            self.norm = None
        self.names: List[str] = list(block["features"])
        self.emb = nn.ModuleDict()
        std = float(block["init_std"])
        for f in self.names:
            if block["code"] == "sincos" and f not in ("own_mod", "tgt_mod"):
                self.register_buffer(f"code_{f}", _sincos(SIZES[f], h, std), persistent=False)
            else:
                e = nn.Embedding(SIZES[f], h)
                e.weight.data.normal_(mean=0.0, std=std)
                self.emb[f] = e
        # gate controls only (eo/scripts/verify_router_inputs.py): "zero" drops the features, "shuffle" permutes each
        # feature's values across the positions of the batch. Never set in training or evaluation.
        self.control: Optional[str] = None

    def table(self, f: str) -> torch.Tensor:
        return self.emb[f].weight if f in self.emb else getattr(self, f"code_{f}")

    def forward(self, x: torch.Tensor, ids: Optional[torch.Tensor]) -> torch.Tensor:
        z = self.norm(x) if self.norm is not None else x
        if not self.names:
            return z
        if ids is None:
            raise RuntimeError("mor.token.router_inputs: this forward has no input ids (eo_router_ids); the features "
                               "are never left out silently")
        if tuple(ids.shape) != tuple(x.shape[:2]):
            raise RuntimeError(f"mor.token.router_inputs: ids {tuple(ids.shape)} for a {tuple(x.shape[:2])} forward "
                               "(a cached decode step? the features need the whole prefix)")
        feats = features(ids, self.vocab_size)
        add = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for f in self.names:
            v = feats[f]
            if self.control == "shuffle":
                g = torch.Generator(device="cpu").manual_seed(1234 + FEATURES.index(f))
                perm = torch.randperm(v.numel(), generator=g).to(v.device)
                v = v.reshape(-1)[perm].reshape(v.shape)
            add = add + self.table(f).float()[v]
        if self.control == "zero":
            add = torch.zeros_like(add)
        return z + add.to(z.dtype)
