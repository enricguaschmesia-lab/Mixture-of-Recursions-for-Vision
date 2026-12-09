"""Decoding a MoR model without a KV cache (M6 of the MoR task-mixture plan, 2026-12-07). `.venv`.

WHY. The token-choice MoR layer (model/mor_model/token_choice_router.py) runs each recursion pass on a PACKED batch: the
positions routed at least that deep, row by row, padded to the longest. Its KV cache inherits that packing, so a cached
step whose rows route the new token to different depths hands a pass a batch of fewer rows than the cache holds, and
the cache update raises (measured on A-mx at 4 rows: "Sizes of tensors must match ... Expected size 4 but got size 2");
at one row it runs, but padded keys and per-row selections are not what a full pass sees. eo/eval/ben.py, eo/eval/seg.py
and eo/generate/cached.py therefore refuse a MoR model (`refuse_mor`), and a MoR model decodes through `UncachedMoR`.

WHAT. `UncachedMoR(model)` has the call signature those decoders use (input_ids, position_ids, past_key_values,
use_cache, logits_to_keep) and answers every call with ONE full forward over the whole sequence so far, use_cache=False.
Its "cache" is a transformers DynamicCache whose layer 0 holds the sequence's ids and positions ((B, L, 1) each) and
layer 1 each row's draw id ((B, 1, 1)), so eo/eval/ben.py's _copy_cache and _expand_cache (K samples per prompt) work
on it unchanged. Cost: step t recomputes all L + t positions (quadratic in the decoded length; maps are 64 tokens, BEN
label blocks at most 20).

THE DEPTHS of a forward must be the ones a single teacher-forced forward over the final sequence would take, or a
decoded token was chosen under depths the scored sequence never had:
  learned router  the depth is a function of the position's state after layer 0, which is causal: nothing to do.
  random router   the trained layer draws torch.rand(B, L, Nr) afresh at each forward, so a re-forward would redraw the
                  prompt's depths at every step. Here each position's uniforms are a function of (seed, row's draw id,
                  column) alone (`uniforms`), handed to the layer through its rand_override hook: the same distribution
                  as training's draw, fixed per position for the whole decode.
  depth table     (mor.token.depth_table, U2-mx) the layer's own _eo_table_draw is replaced for the forward by the same
                  computation on these uniforms (depth from the slot's CDF, gate `draw` = the uniforms' max or `one`),
                  with the slot key computed from the ids (`modality_ids_of` + depth_table.slot_key_for, the trainer's
                  mixture key). The LAST position predicts the token being decoded, which is not known yet: it is keyed
                  by the decode's slot, read from the last token (after BO_MAP_<task> or a map code: that task's map
                  slot; after BO_BEN or a BEN class: BEN's slot). ⚠ A position that will predict EO_BEN is therefore
                  keyed BEN in decoding but -1 (deepest) in training's frame: on U2-mx that is depth 2 against 3 at the
                  step that stops a label block. Maps have no such step (a map is a fixed number of codes).
A gate (verify_mor_mx_eval.py) holds each kind to a full re-forward at every step through the decoders' own
cache_check, with a control that redraws the uniforms at every forward and fails it.

Not supported (refused): a padded attention_mask, a model with another rand_override installed (the depth sweep's
RandomDepthForce), a MoR model with more than one recursion layer.
"""
from __future__ import annotations

from typing import Optional

import torch

from eo.train import depth_table as DT

_CHUNK = 1024        # uniforms are generated per (row, chunk of columns), so a column's value never depends on L


def mor_layers(model):
    if not isinstance(model, torch.nn.Module):
        return []
    from eo.routing.telemetry import find_mor_layers
    return find_mor_layers(model)


def refuse_mor(model, where: str) -> None:
    """Raise when a cached decoder is handed a MoR model (module docstring, WHY)."""
    if mor_layers(model):
        raise ValueError(f"{where}: a MoR model cannot decode through the KV cache (packed recursion passes); "
                         f"wrap it in eo.generate.uncached.UncachedMoR")


def for_decoding(model, seed: int = 0):
    """The model itself when it has no MoR layer (vanilla: unchanged), else UncachedMoR(model, seed)."""
    return UncachedMoR(model, seed=seed) if mor_layers(model) else model


def modality_ids_of(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """(B, L) modality ids from token ids, in the nc layouts the mixture uses (85,680 map_c): image codes 1-6, BEN's
    classes 8, date ids 9, map codes 10, everything else (BO/EO, BO_DATE/EO_DATE, BO_BEN/EO_BEN, task tokens, EO_MAP,
    PAD) 0, as sequence assembly writes them (checked against real micro-batches in verify_mor_mx_eval D0)."""
    lut = _MID_LUT.get(int(vocab_size))
    if lut is None:
        from eo.data import ben_vocab_nc as BV, eo_vocab_nc as NC, map_vocab as MV, temporal_vocab_nc as TV
        lay = MV.for_total(int(vocab_size))
        lut = torch.zeros(int(vocab_size), dtype=torch.long)
        for name, mid in NC.MODALITY_TO_ID.items():
            m = NC.MODALITIES[name]
            lut[m.codebook_offset:m.codebook_offset + m.codebook_size] = mid
        lut[list(BV.CLASS_IDS)] = TV.MODALITY_TO_ID["BEN"]
        lut[TV.BASE:TV.BO_DATE] = 9
        for off, size in dict(lay.slots).values():
            lut[off:off + size] = MV.MAP_MODALITY_ID
        _MID_LUT[int(vocab_size)] = lut
    return lut.to(ids.device)[ids]


_MID_LUT = {}


class _Out:
    def __init__(self, logits, past_key_values):
        self.logits, self.past_key_values = logits, past_key_values


class UncachedMoR:
    """A MoR model behind the cached decoders' call signature (module docstring). `control` exists for the gate's
    controls only: "fresh" draws new uniforms at every forward (the trained layer's own behaviour under re-forwarding);
    "last_unkeyed" keys a table model's last position -1, as the training frame does a position predicting nothing."""

    def __init__(self, model, seed: int = 0, control: Optional[str] = None):
        if control not in (None, "fresh", "last_unkeyed"):
            raise ValueError(f"control {control!r}")
        fresh = control == "fresh"
        self.control = control
        layers = mor_layers(model)
        if len(layers) != 1:
            raise ValueError(f"UncachedMoR needs a model with one MoR layer, found {len(layers)}")
        layer = layers[0]
        self.model, self.layer, self.seed, self.fresh = model, layer, int(seed), bool(fresh)
        self.config = model.config
        self.n = int(layer.num_recursion)
        if hasattr(layer, "mor_router"):
            self.kind = "learned"
        elif getattr(layer, "eo_table", None) is not None:
            self.kind = "table"
        else:
            self.kind = "random"
        if self.kind != "learned" and getattr(layer, "rand_override", None) is not None:
            raise ValueError("UncachedMoR: the layer already has a rand_override (a depth sweep's); not supported")
        self._rows = {}
        self._calls = 0
        self._ctx = None

    def __getattr__(self, name):            # .device, .dtype, .eval, ... from the model
        return getattr(self.__dict__["model"], name)

    # ------------------------------------------------------------------ the per-position draws
    def _row_uniforms(self, r: int, L: int) -> torch.Tensor:
        have = self._rows.get(r)
        k = 0 if have is None else have.shape[0] // _CHUNK
        while have is None or have.shape[0] < L:
            g = torch.Generator(device="cpu").manual_seed(DT.draw_seed(self.seed, "uncached", int(r), k))
            part = torch.rand(_CHUNK, self.n, generator=g, dtype=torch.float64)
            have = part if have is None else torch.cat([have, part])
            k += 1
        self._rows[r] = have
        return have[:L]

    def uniforms(self, rows: torch.Tensor, L: int) -> torch.Tensor:
        """(B, L, Nr) float64 uniforms: row b's are a function of (seed, rows[b], column) only."""
        if self.fresh:
            self._calls += 1
            g = torch.Generator(device="cpu").manual_seed(DT.draw_seed(self.seed, "fresh", self._calls))
            return torch.rand(len(rows), L, self.n, generator=g, dtype=torch.float64)
        return torch.stack([self._row_uniforms(int(r), L) for r in rows.tolist()])

    # ------------------------------------------------------------------ one full forward
    def _forward(self, ids, pos, rows, keep: int):
        B, L = ids.shape
        layer, dev = self.layer, ids.device
        if self.kind == "learned":
            return self.model(input_ids=ids, position_ids=pos, use_cache=False, logits_to_keep=keep).logits
        u = self.uniforms(rows, L).to(dev)
        if self.kind == "random":
            layer.rand_override = lambda r: u.to(r.dtype)
            try:
                return self.model(input_ids=ids, position_ids=pos, use_cache=False, logits_to_keep=keep).logits
            finally:
                layer.rand_override = None
        slot = self.slot_key(ids)
        cdf, gate, n = layer.eo_table_cdf, layer.eo_table["gate"], self.n

        def draw(r):
            if tuple(r.shape) != (B, L, n):
                raise RuntimeError(f"UncachedMoR: the layer drew {tuple(r.shape)} for a ({B}, {L}) forward")
            c = cdf.to(dev)[slot.clamp(min=0)]
            d = (u[..., 0].unsqueeze(-1) >= c).sum(-1).clamp_max(n - 1)
            d = torch.where(slot >= 0, d, torch.full_like(d, n - 1))
            w = u.amax(-1) if gate == "draw" else torch.ones_like(u[..., 0])
            out = torch.zeros_like(r)
            out.scatter_(-1, d.unsqueeze(-1), w.clamp_min(1e-4).to(r.dtype).unsqueeze(-1))
            return out

        layer._eo_table_draw = draw          # an instance attribute shadows the method for this forward only
        layer.eo_table_slot, layer.eo_table_seed = slot, 0
        try:
            return self.model(input_ids=ids, position_ids=pos, use_cache=False, logits_to_keep=keep).logits
        finally:
            del layer._eo_table_draw
            layer.eo_table_slot = layer.eo_table_seed = None

    def slot_key(self, ids: torch.Tensor) -> torch.Tensor:
        """The trainer's mixture slot key of `ids` (depth_table.slot_key_for), the last position keyed by the decode's
        slot (module docstring, THE DEPTHS)."""
        from eo.data import ben_vocab_nc as BV, map_vocab as MV
        V = int(self.config.vocab_size)
        lay = MV.for_total(V)
        off = dict(lay.slots)[next(iter(dict(lay.slots)))][0]
        last = ids[:, -1]
        is_map = (last >= off) & (last < off + dict(lay.slots)[next(iter(dict(lay.slots)))][1])
        for t in lay.bo_map.values():
            is_map |= last == int(t)
        is_ben = (last == BV.BO_BEN) | ((last >= BV.CLASS_IDS[0]) & (last <= BV.CLASS_IDS[-1]))
        nxt = torch.where(is_map, torch.full_like(last, off),
                          torch.where(is_ben, torch.full_like(last, BV.CLASS_IDS[0]), torch.full_like(last, -1)))
        ext = torch.cat([ids, nxt.clamp(min=0).unsqueeze(1)], 1)
        mids = modality_ids_of(ext, V)
        mids[:, -1] = torch.where(nxt >= 0, mids[:, -1], torch.zeros_like(mids[:, -1]))
        att = torch.ones_like(ext)
        key = DT.slot_key_for(self.layer.eo_table, {"input_ids": ext, "attention_mask": att}, mids)[:, :-1]
        if self.control == "last_unkeyed":
            key = key.clone()
            key[:, -1] = -1
        return key

    # ------------------------------------------------------------------ the decoders' interface
    @torch.no_grad()
    def __call__(self, input_ids, position_ids=None, past_key_values=None, use_cache=None, logits_to_keep=0,
                 attention_mask=None, **kw):
        if kw:
            raise TypeError(f"UncachedMoR: unsupported arguments {sorted(kw)}")
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            raise ValueError("UncachedMoR: a padded attention_mask is not supported")
        B, n_new = input_ids.shape
        dev = input_ids.device
        if past_key_values is not None:
            ids0 = past_key_values.key_cache[0][..., 0]
            pos0 = past_key_values.value_cache[0][..., 0]
            rows = past_key_values.key_cache[1][:, 0, 0]
            if ids0.shape[0] != B:
                raise ValueError(f"UncachedMoR: {B} new rows for a cache of {ids0.shape[0]}")
            if position_ids is None:
                position_ids = pos0[:, -1:] + 1 + torch.arange(n_new, device=dev)
            ids, pos = torch.cat([ids0, input_ids], 1), torch.cat([pos0, position_ids.to(pos0.dtype)], 1)
        else:
            rows = torch.arange(B, device=dev)
            if position_ids is None:
                position_ids = torch.arange(n_new, device=dev).unsqueeze(0).expand(B, -1)
            ids, pos = input_ids, position_ids
        keep = int(logits_to_keep or 0)
        logits = self._forward(ids, pos, rows, keep if keep else n_new)   # a cached call's logits: the new tokens'
        cache = None
        if use_cache or past_key_values is not None:
            from transformers import DynamicCache
            cache = DynamicCache()
            cache.update(ids.unsqueeze(-1), pos.unsqueeze(-1), 0)
            r3 = rows.view(-1, 1, 1)
            cache.update(r3, r3, 1)
        return _Out(logits, cache)


@torch.no_grad()
def prefix_gate(dec, prompts: torch.Tensor, positions: Optional[torch.Tensor], allowed, n_steps: int,
                step_positions: Optional[torch.Tensor] = None, position_offset: int = 0,
                autocast: Optional[torch.dtype] = None) -> dict:
    """The decode against teacher forcing: `n_steps` greedy tokens over `allowed` (a list of ids, or an (offset, size)
    slot) through `dec`'s cached interface, then ONE forward over the final sequence; step t's logits over `allowed`
    must equal that forward's at the position that predicted token t. Unlike a cache check against a re-forward of
    the same prefix (whose last position is keyed and drawn the same way in both), this holds the decode to what a
    teacher-forced pass over the decoded sequence computes. `position_offset` moves the decoded steps' positions: the
    gate's control. Tolerance: eo/eval/ben.py's rule (CACHE_TOL for the autocast mode, or CACHE_ULPS steps)."""
    from eo.eval.ben import CACHE_TOL, CACHE_ULPS, rounding_step
    dev = prompts.device
    ids_allowed = (torch.arange(allowed[0], allowed[0] + allowed[1], device=dev) if isinstance(allowed, tuple)
                   else torch.as_tensor(list(allowed), device=dev))
    B, L = prompts.shape
    pos = positions if positions is not None else torch.arange(L, device=dev).unsqueeze(0).expand(B, -1)
    ctx = torch.autocast("cuda", dtype=autocast) if autocast is not None else _Null()
    steps, seq, spos = [], prompts, pos
    with ctx:
        out = dec(input_ids=prompts, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache, logits = out.past_key_values, out.logits[:, -1, :].float()
        for t in range(n_steps):
            sub = logits[:, ids_allowed]
            steps.append(sub)
            x = ids_allowed[sub.argmax(-1)].unsqueeze(1)
            p = (pos[:, -1:] + 1 + t if step_positions is None
                 else step_positions[t].to(dev).view(1, 1).expand(B, 1)) + int(position_offset)
            seq, spos = torch.cat([seq, x], 1), torch.cat([spos, p - int(position_offset)], 1)
            if t == n_steps - 1:
                break
            o = dec(input_ids=x, position_ids=p, past_key_values=cache, use_cache=True)
            cache, logits = o.past_key_values, o.logits[:, -1, :].float()
        full = dec(input_ids=seq, position_ids=spos, use_cache=False).logits.float()
    ref = torch.stack([full[:, L - 1 + t, ids_allowed] for t in range(n_steps)], 1)
    got = torch.stack(steps, 1)
    d = (got - ref).abs().max()
    m = torch.maximum(got.abs(), ref.abs()).max()
    mode = {None: "none", torch.float16: "fp16", torch.bfloat16: "bf16"}[autocast]
    step = rounding_step(m, autocast or torch.float32)
    tol = max(float(CACHE_TOL[mode]), float(CACHE_ULPS * step))
    return {"max_abs_logit_diff": float(d), "max_abs_logit": float(m), "tol": tol, "within": bool(float(d) <= tol),
            "steps": int(n_steps), "batch": int(B), "decoded": seq[:, L:].tolist()}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
