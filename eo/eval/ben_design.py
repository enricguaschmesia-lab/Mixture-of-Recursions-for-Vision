"""Scoring A4's other BEN v2 output designs (docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-01 14:45). `.venv`.

    queries  one pass on `inputs BO_BEN c_0 .. c_18`: P(c) = the softmax over {c, EO_BEN} of the logits at c's query.
    mil      one pass on `inputs BO_BEN x 196`: P(c) = sigmoid(z_c), z_c the log-sum-exp pool (r = 5) over the 196 cells of
             logit(c) - logit(EO_BEN) (eo/data/ben_design.mil_scores, the training loss's own).
    map      K maps sampled autoregressively, each step restricted to the 19 class ids (the map holds only those). The
             label set is the map's classes, so P(c) = P(c appears in a sampled map), estimated without bias by the
             Rao-Blackwellized FIRST-OCCURRENCE estimator: each path adds p_t(c | h_t) at every step t before c first
             appears in it. (c first appears at step t with probability p_t(c | h_t) given the history, if it has not
             appeared yet; summing those chances over t gives P(c appears), path by path in expectation.) The greedy
             map beside.

Every score is a probability per class, thresholded strictly above 0.5 by the caller (eo/eval/ben.f1_macro_tm), as for the
set design's marginal. KV cache (map only): vanilla Llama with DynamicCache, as eo/eval/ben.py; the caller runs
eo/eval/ben.cache_check on map prompts (they end in BO_BEN) before any number is kept.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from eo.data.ben_design import MIL_R, N_CELLS, mil_scores
from eo.eval import ben as E


def _ctx(autocast):
    return torch.autocast("cuda", dtype=autocast) if autocast is not None else E._null()


def _check_tail(prompts: torch.Tensor, tail, what: str):
    t = torch.as_tensor(tail, device=prompts.device)
    if prompts.shape[1] < t.numel() or not bool((prompts[:, -t.numel():] == t.unsqueeze(0)).all()):
        raise ValueError(f"{what}: the prompts do not end in this model's {what} tail (a prompt of another layout?)")


@torch.no_grad()
def score_queries(model, prompts: torch.Tensor, *, autocast: Optional[torch.dtype] = None,
                  position_ids: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
    """P-Q: (B, L) prompts ending in BO_BEN c_0 .. c_18 -> marginal (B, 19) and the slot mass (B,): the full softmax's
    mass on {c, EO_BEN}, averaged over the 19 queries."""
    bv = E.layout_of(model)
    n = bv.N_CLASSES
    _check_tail(prompts, [bv.BO_BEN] + list(bv.CLASS_IDS), "queries")
    with _ctx(autocast):
        out = model(input_ids=prompts, logits_to_keep=n, **({} if position_ids is None else {"position_ids": position_ids}))
    lg = out.logits.float()                                                     # (B, 19, V): the logits at c_0 .. c_18
    cls = torch.tensor(list(bv.CLASS_IDS), device=lg.device)
    ar = torch.arange(n, device=lg.device)
    yes = lg[:, ar, cls]                                                        # logit of class k at query k
    no = lg[:, :, bv.EO_BEN]
    p = torch.sigmoid(yes - no)                                                 # the softmax over {c_k, EO_BEN}
    full = torch.softmax(lg, -1)
    slot = (full[:, ar, cls] + full[:, :, bv.EO_BEN]).mean(1)
    return {"marginal": p.cpu().numpy(), "slot_mass": slot.cpu().numpy()}


@torch.no_grad()
def score_mil(model, prompts: torch.Tensor, *, autocast: Optional[torch.dtype] = None,
              position_ids: Optional[torch.Tensor] = None, r: float = MIL_R) -> Dict[str, np.ndarray]:
    """P-M: (B, L) prompts ending in BO_BEN x 196 -> marginal (B, 19); per cell the best class and its sigmoid(s_i(c))
    (B, 196), for the localisation read; the slot mass (B,): the full softmax's mass on the 20 ids, averaged over cells."""
    bv = E.layout_of(model)
    _check_tail(prompts, [bv.BO_BEN] * N_CELLS, "mil")
    with _ctx(autocast):
        out = model(input_ids=prompts, logits_to_keep=N_CELLS,
                    **({} if position_ids is None else {"position_ids": position_ids}))
    lg = out.logits.float()                                                     # (B, 196, V)
    ids = list(bv.CLASS_IDS) + [bv.EO_BEN]
    sub = lg[..., ids]
    z = mil_scores(sub, list(range(bv.N_CLASSES)), bv.N_CLASSES, r)
    s = sub[..., :bv.N_CLASSES] - sub[..., bv.N_CLASSES:]
    best = s.max(-1)
    slot = torch.softmax(lg, -1)[..., ids].sum(-1).mean(1)
    return {"marginal": torch.sigmoid(z).cpu().numpy(), "cell_class": best.indices.to(torch.int8).cpu().numpy(),
            "cell_prob": torch.sigmoid(best.values).to(torch.float16).cpu().numpy(), "slot_mass": slot.cpu().numpy()}


def first_occurrence_step(p: torch.Tensor, seen: torch.Tensor, rb: torch.Tensor) -> None:
    """One step of the first-occurrence estimator, in place: rb += p_t(c) for every class c not yet in the path."""
    rb += p * (~seen)


@torch.no_grad()
def decode_map(model, prompts: torch.Tensor, *, k_samples: int = 8, greedy: bool = True, seed: int = 0,
               autocast: Optional[torch.dtype] = None, position_ids: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
    """P-R: (B, L) prompts ending in BO_BEN -> 196 cells generated per path, each step restricted to the 19 class ids.

    Returns the first-occurrence marginal (B, 19) over k_samples paths, the sampled maps' class frequency (B, 19), the
    greedy map (B, 196) int8 and its classes (B, 19), and the first step's slot mass (B,): the full softmax's mass on the
    19 class ids. `position_ids` (B, L), as eo/eval/ben.decode_labels: the t-th generated cell sits at the prompt's last
    position + 1 + t; None is the model's own positions."""
    dev = prompts.device
    B = prompts.shape[0]
    bv = E.layout_of(model)
    E._check_prompts(prompts, bv)
    cls_ids = torch.tensor(list(bv.CLASS_IDS), device=dev)
    nc = bv.N_CLASSES
    ctx = _ctx(autocast)
    with ctx:
        out = model(input_ids=prompts, use_cache=True, logits_to_keep=1,
                    **({} if position_ids is None else {"position_ids": position_ids}))
    first = out.logits[:, -1, :].float()
    last_pos = None if position_ids is None else position_ids[:, -1]
    res = {"slot_mass": torch.softmax(first, -1)[:, cls_ids].sum(-1).cpu().numpy()}

    def run(cache, first_logits, n, sample: bool, gen, lpos):
        seen = torch.zeros(n, nc, dtype=torch.bool, device=dev)
        rb = torch.zeros(n, nc, dtype=torch.float32, device=dev)
        cells = torch.zeros(n, N_CELLS, dtype=torch.long, device=dev)
        logits = first_logits
        ar = torch.arange(n, device=dev)
        for t in range(N_CELLS):
            p = torch.softmax(logits[:, cls_ids], -1)
            first_occurrence_step(p, seen, rb)
            x = torch.multinomial(p, 1, generator=gen).squeeze(1) if sample else p.argmax(-1)
            cells[:, t] = x
            seen[ar, x] = True
            if t == N_CELLS - 1:
                break
            step_kw = {} if lpos is None else {"position_ids": (lpos + t + 1).unsqueeze(1)}
            with ctx:
                o = model(input_ids=cls_ids[x].unsqueeze(1), past_key_values=cache, use_cache=True, **step_kw)
            cache = o.past_key_values
            logits = o.logits[:, -1, :].float()
        return seen, rb, cells

    if greedy:
        seen_g, _, cells_g = run(E._copy_cache(out.past_key_values), first, B, False, None, last_pos)
        res["greedy"] = seen_g.cpu().numpy()
        res["greedy_cells"] = cells_g.to(torch.int8).cpu().numpy()
    if k_samples:
        g = torch.Generator(device=dev).manual_seed(seed)
        cache = E._expand_cache(out.past_key_values, k_samples)
        seen, rb, _ = run(cache, first.repeat_interleave(k_samples, 0), B * k_samples, True, g,
                          None if last_pos is None else last_pos.repeat_interleave(k_samples, 0))
        res["marginal"] = rb.view(B, k_samples, nc).mean(1).cpu().numpy()
        res["sample_freq"] = seen.view(B, k_samples, nc).float().mean(1).cpu().numpy()
    return res


def cell_scores(pred: np.ndarray, true: np.ndarray, n_classes: int = 19) -> Dict[str, object]:
    """A predicted cell map against cells19 (both (N, 196) class indices): cell accuracy and the mean IoU over the classes
    present in either (val only; beside the rules)."""
    pred, true = np.asarray(pred, np.int64), np.asarray(true, np.int64)
    acc = float((pred == true).mean())
    cm = np.bincount(true.ravel() * n_classes + pred.ravel(), minlength=n_classes ** 2).reshape(n_classes, n_classes)
    inter = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return {"cell_accuracy": acc, "miou": float(np.nanmean(iou)), "per_class_iou": iou.tolist()}
