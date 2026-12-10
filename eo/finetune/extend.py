"""Grow a pretrained EO checkpoint's vocabulary by appended rows (PHASE6_PLAN Step 2.3/2.4, D6.4).

⚠ NOT `resize_token_embeddings`. On the recursive class HF's resize finds no
`get_output_embeddings` (worklog §5 item 26), resizes the input side only and silently
leaves `lm_head` at the old size and untied. The resize here is explicit and identical for
every class that has `.model.embed_tokens` and `.lm_head`: build one new embedding, point
`lm_head.weight` at THE SAME Parameter, and assert identity (`is`), not equality.

New rows start at the mean of the existing rows plus small noise (HF's `mean_resizing`
idea): their logits then start in the bulk of the distribution rather than at an extreme.

The identity control (2.4): on a fixed TerraMesh held-out batch, the logits over ids
0..87,555 must be unchanged by the extension, in fp32. Hidden states cannot move (no input
contains a new id) and the old output rows are copied, so any difference above GEMM
round-off means a row moved. `insert_before_pad=True` builds the broken layout the check
must reject (BEN ids inserted before PAD, which shifts PAD).
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn


def embedding_and_head(model):
    emb = model.model.embed_tokens
    head = model.lm_head
    return emb, head


def assert_tied(model) -> None:
    emb, head = embedding_and_head(model)
    if head.weight is not emb.weight:
        raise AssertionError("lm_head.weight is not embed_tokens.weight (the tie is broken)")
    if head.weight.shape[0] != model.config.vocab_size:
        raise AssertionError(f"vocab {head.weight.shape[0]} != config {model.config.vocab_size}")


@torch.no_grad()
def extend_vocab(model, n_new: int, seed: int = 0, noise: float = 0.01,
                 insert_before_pad: bool = False, pad_id: int = None) -> Dict:
    """In place. Returns a record of what was done (for the identity artifact)."""
    assert_tied(model)
    emb, _ = embedding_and_head(model)
    old = emb.weight.data
    v_old, d = old.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    mean = old.float().mean(0, keepdim=True).cpu()
    std = old.float().std(0, keepdim=True).cpu()
    new_rows = (mean + noise * std * torch.randn(n_new, d, generator=g)).to(old.dtype)

    if insert_before_pad:
        # THE BROKEN CONTROL: BEN rows placed before PAD, so PAD (and anything after it)
        # moves to a new id. Never used for a real checkpoint.
        assert pad_id is not None
        w = torch.cat([old[:pad_id].cpu(), new_rows, old[pad_id:].cpu()], 0)
    else:
        w = torch.cat([old.cpu(), new_rows], 0)

    new_emb = nn.Embedding(v_old + n_new, d, padding_idx=emb.padding_idx,
                           device=old.device, dtype=old.dtype)
    new_emb.weight.data.copy_(w.to(old.device))
    model.model.embed_tokens = new_emb
    new_head = nn.Linear(d, v_old + n_new, bias=False, device=old.device, dtype=old.dtype)
    new_head.weight = new_emb.weight               # THE tie: one Parameter, two modules
    model.lm_head = new_head
    model.config.vocab_size = v_old + n_new
    if hasattr(model, "vocab_size"):
        model.vocab_size = v_old + n_new
    assert_tied(model)
    return {"vocab_before": int(v_old), "vocab_after": int(v_old + n_new), "n_new": int(n_new),
            "init": "mean + noise*std*N(0,1)", "noise": noise, "seed": seed,
            "insert_before_pad": bool(insert_before_pad)}


@torch.no_grad()
def reset_rows(model, rows, ref: int, n_draw: int, seed: int = 0, noise: float = 0.01) -> Dict:
    """In place: rows [lo, hi) of the tied table set to extend_vocab's init over the rows below `ref`.

    That is mean + noise*std*N(0,1), with mean and std over rows [0, ref) taken in fp32 on the table's device, and
    the noise the first hi - lo rows of an (n_draw, d) draw from a CPU generator seeded `seed`: exactly what
    extend_vocab wrote when it appended n_draw rows after `ref` rows. For rows a base reserves and never trains
    (BEN's 21 in an nc temporal base, A4 Step 4): reset before a task uses them (temporal_vocab's docstring),
    so on a base fresh from the extension it reproduces the stored rows, and on a base trained since (the temporal
    pilot) it replaces rows that were only ever pushed down. The tie is kept: one Parameter, edited in place."""
    import hashlib
    assert_tied(model)
    lo, hi = (int(r) for r in rows)
    emb, _ = embedding_and_head(model)
    w = emb.weight.data
    v, d = w.shape
    if not (0 < ref <= lo < hi <= v and hi - lo <= n_draw):
        raise ValueError(f"reset of rows [{lo}, {hi}) over the rows below {ref} with {n_draw} drawn: "
                         f"not a block above the reference inside a {v}-row table")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    old = w[:ref]
    mean = old.float().mean(0, keepdim=True).cpu()
    std = old.float().std(0, keepdim=True).cpu()
    new = (mean + float(noise) * std * torch.randn(int(n_draw), d, generator=g))[: hi - lo].to(w.dtype)
    before = w[lo:hi].detach().float().cpu().clone()
    w[lo:hi] = new.to(w.device)
    assert_tied(model)
    after = w[lo:hi].detach().float().cpu()
    rel = (before - after).norm(dim=1) / before.norm(dim=1).clamp_min(1e-12)
    return {"rows": [lo, hi], "ref": int(ref), "n_draw": int(n_draw), "seed": int(seed), "noise": float(noise),
            "init": "mean + noise*std*N(0,1) over the rows below ref; the first hi-lo rows of the (n_draw, d) draw",
            "max_abs_change": float((before - after).abs().max()), "rel_change_median": float(rel.median()),
            "dtype": str(w.dtype), "device": str(w.device),
            "rows_sha256": hashlib.sha256(after.numpy().tobytes()).hexdigest()}


@torch.no_grad()
def compact_map_rows(base_rows: torch.Tensor, lay, seed: int = 0, noise: float = 0.01) -> torch.Tensor:
    """The compact map layout's new rows as extend_checkpoint.py --layout map_c writes them after `base_rows` (Paper C's
    C1.4, 2026-12-10): mean + noise * std * N(0,1) over those rows, the FULL layout's rows drawn in order from a CPU
    generator seeded `seed`, then the rows the compact layout keeps (MapLayout.full_ids). Returns (n_new, d) on the CPU,
    row i for id lay.base_vocab + i. On N6 final's rows it gives N6's map base's own rows (gate T14)."""
    if base_rows.shape[0] != lay.base_vocab:
        raise ValueError(f"{base_rows.shape[0]} base rows, not the layout's {lay.base_vocab}")
    old = base_rows.detach().cpu()
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    mean, std = old.float().mean(0, keepdim=True), old.float().std(0, keepdim=True)
    full = mean + float(noise) * std * torch.randn(lay.full().n_new, old.shape[1], generator=g)
    keep = torch.as_tensor(lay.full_ids()[lay.base_vocab:], dtype=torch.long) - lay.base_vocab
    return full[keep].to(old.dtype)


@torch.no_grad()
def select_rows(model, ids) -> Dict:
    """In place: the tied table becomes its rows `ids`, in that order (2026-12-06, Paper C's compact map layout: a
    compact table is a row selection of a full one, eo/data/map_vocab.MapLayout.full_ids). The tie is kept, one new
    Parameter for both modules, as extend_vocab keeps it. Refuses ids out of range or repeated. Returns a record."""
    import hashlib
    assert_tied(model)
    emb, _ = embedding_and_head(model)
    old = emb.weight.data
    v_old, d = old.shape
    keep = [int(i) for i in ids]
    if not keep or min(keep) < 0 or max(keep) >= v_old or len(set(keep)) != len(keep):
        raise ValueError(f"a selection of {len(keep)} rows from a {v_old}-row table must be distinct ids in "
                         f"[0, {v_old})")
    w = old[torch.as_tensor(keep, dtype=torch.long, device=old.device)]
    new_emb = nn.Embedding(len(keep), d, padding_idx=emb.padding_idx, device=old.device, dtype=old.dtype)
    new_emb.weight.data.copy_(w)
    model.model.embed_tokens = new_emb
    new_head = nn.Linear(d, len(keep), bias=False, device=old.device, dtype=old.dtype)
    new_head.weight = new_emb.weight               # THE tie, as in extend_vocab
    model.lm_head = new_head
    model.config.vocab_size = len(keep)
    if hasattr(model, "vocab_size"):
        model.vocab_size = len(keep)
    assert_tied(model)
    runs = []
    for i in keep:
        if runs and runs[-1][1] == i:
            runs[-1][1] += 1
        else:
            runs.append([i, i + 1])
    return {"vocab_before": int(v_old), "vocab_after": len(keep), "ranges": runs,
            "ids_sha256": hashlib.sha256(",".join(map(str, keep)).encode()).hexdigest()}


@torch.no_grad()
def logits_on(model, batch: Dict[str, torch.Tensor], device) -> torch.Tensor:
    """fp32 logits for a TerraMesh batch (no autocast)."""
    out = model(input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                position_ids=batch["position_ids"].to(device))
    return out.logits.float()


def identity_report(before: torch.Tensor, after: torch.Tensor, attention_mask: torch.Tensor,
                    v_old: int) -> Dict:
    """Max |Δlogit| over ids < v_old at real (non-pad) positions, and where it peaks."""
    m = attention_mask.bool().to(before.device)
    a, b = before[m][:, :v_old], after[m][:, :v_old]
    diff = (a - b).abs()
    col = diff.max(0).values
    return {"positions": int(m.sum()), "ids": int(v_old),
            "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "worst_id": int(col.argmax()), "ids_with_diff_gt_1e-3": int((col > 1e-3).sum()),
            "logit_scale": float(a.abs().mean())}
