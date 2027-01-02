# eo/train/expert_choice.py
"""Expert-choice MoR on the task mixture (`.venv`, 2027-01-02): which settings may train, and the depth counts a run
writes at every update.

WHAT MAY TRAIN. `config_problems` lists every way a config leaves the settings that gate eo/scripts/verify_mor_expert.py
tests; eo/data/thread1_mix.py and MoRTrainer refuse a run with any. Tested are the 1 + 3 + 1 block with three passes, a
linear router, sigmoid scores, capacities 1, 2/3 and 1/3, the auxiliary loss at 0.016, and three arms:
  repaired       alpha 1, ranking on fp32 scores, fp16, shared attention, padding left out of the ranking
  random         the same, each pass taking its tokens at random (mor.expert.select random), gate and losses learned as there
  as configured  the CLEVR expert configs' alpha 0.1, ranking as coded in bf16, and upstream's layer as it is: attention
                 weights of its own per pass, padding in the ranking
each also at precision fp32 for CPU checks.

WHY 0.016. Upstream adds 0.001 x the auxiliary loss to every micro-batch's share of the update's loss without dividing it
by the accumulation steps; at the CLEVR configs' 16 steps that weighs 0.016 against the mean loss. Under
training.loss_per_microbatch each micro-batch's total is divided by the steps, so the coefficient is written out.

THE COUNTS. Every pass counts the positions it selected, per key; a position's depth is the number of passes that took it.
<output_dir>/expert_shares.jsonl gets one line per update:
  class  per (stream, class) of eo/routing/mx_classes.py in its label frame (the token the position predicts)
  band   per (stream, tenth of the row's real length) of the position itself
each as rows [selected by pass 1, by pass 2, by pass 3]. `ties`: per pass, the mean over rows of the share of candidates
whose score equals the lowest selected score; 1 / candidates means no tie, 0 a pass that takes all.
"""
from __future__ import annotations

import json
import os
import time
from typing import List

import torch

BANDS = 10
FILE = "expert_shares.jsonl"
#: (alpha, rank, select, share_attention, mask_padding, precision)
TESTED = {(a, r, s, k, k, p) for a, r, s, k, ps in ((1.0, "fp32", "score", True, ("fp16", "fp32")), (1.0, "fp32", "random", True, ("fp16", "fp32")),
                                                   (0.1, "as_coded", "score", False, ("bf16", "fp32"))) for p in ps}


def _get(c, k, d=None):
    return c.get(k, d) if c is not None else d


def config_problems(cfg) -> List[str]:
    """Why this config is not an expert-choice run the gate covers; [] when it is one."""
    mor, rec = _get(cfg, "mor") or {}, _get(cfg, "recursive") or {}
    e, tok = _get(mor, "expert") or {}, _get(mor, "token") or {}
    p = []

    def need(name, got, want):
        if got != want:
            p.append(f"{name} {got!r} (need {want!r})")
    need("mor.type", _get(mor, "type"), "expert")
    need("recursive.enable", bool(_get(rec, "enable")), True)
    need("recursive.num_recursion", _get(rec, "num_recursion"), 3)
    need("recursive.sharing", _get(rec, "sharing"), "middle_cycle")
    cap = _get(mor, "capacity")
    if cap is not None:
        try:
            ok = all(abs(float(a) - b) < 1e-9 for a, b in zip(str(cap).split(","), (1.0, 2 / 3, 1 / 3), strict=True))
        except ValueError:
            ok = False
        if not ok:
            p.append(f"mor.capacity {cap!r} (need null: 1, 2/3, 1/3)")
    need("mor.router_type", _get(mor, "router_type"), "linear")
    need("mor.z_loss", bool(_get(mor, "z_loss", False)), False)
    need("mor.temp", float(_get(mor, "temp", 1.0)), 1.0)
    need("mor.expert.cap_warmup_step", _get(e, "cap_warmup_step"), 0)
    need("mor.expert.router_func", _get(e, "router_func"), "sigmoid")
    need("mor.expert.sampling", _get(e, "sampling"), "aux_loss")
    need("mor.expert.include_first", bool(_get(e, "include_first", True)), True)
    need("mor.expert.coeff", float(_get(e, "coeff", 0.01)), 0.016)
    need("mor.expert.gating", _get(e, "gating", "weighted"), "weighted")
    need("mor.rand_router", bool(_get(mor, "rand_router", False)), False)
    combo = (float(_get(e, "alpha", 0.1)), str(_get(e, "rank", "as_coded")), str(_get(e, "select", "score")), bool(_get(e, "share_attention", False)),
             bool(_get(e, "mask_padding", False)), str(_get(cfg, "precision")))
    if combo not in TESTED:
        p.append(f"(mor.expert.alpha, rank, select, share_attention, mask_padding, precision) {combo} (need one of {sorted(TESTED)})")
    if _get(_get(cfg, "kv_sharing") or {}, "enable"):
        p.append("kv_sharing with expert choice")
    if _get(_get(cfg, "relaxation") or {}, "enable"):
        p.append("relaxation with expert choice")
    if _get(cfg, "gradient_checkpointing"):
        p.append("gradient_checkpointing (the checkpointed path hands no pass its predecessor's tokens)")
    if _get(tok, "depth_table") is not None or _get(tok, "balancing") != "loss" \
            or str(_get(tok, "balancing_scope", "micro_batch") or "micro_batch") != "micro_batch":
        p.append("a token-choice mechanism (depth_table, balancing, balancing_scope) on an expert-choice run")
    return p


def layers_of(model) -> list:
    return [m for m in model.modules() if getattr(m, "mor_type", None) == "expert"]


def bands(attention_mask: torch.Tensor, stream_index: int) -> torch.Tensor:
    """(B, L) long: stream x BANDS + the tenth of the row's real length each position lies in; -1 on padding."""
    am = attention_mask.long()
    n = am.sum(1, keepdim=True).clamp(min=1)
    pos = torch.arange(am.shape[1], device=am.device).expand_as(am)
    b = (pos * BANDS // n).clamp(max=BANDS - 1) + stream_index * BANDS
    return torch.where(am > 0, b, torch.full_like(b, -1))


class ExpertShares:
    """The trainer's counter: `before` a training forward, `after` it, `flush` once per update."""

    def __init__(self, cfg, model, output_dir: str):
        from eo.routing import mx_classes as MX
        self.layers = layers_of(model)
        if len(self.layers) != int(cfg.recursive.num_recursion):
            raise ValueError(f"expert-choice counts need {cfg.recursive.num_recursion} passes, found {len(self.layers)}")
        self.MX, self.key = MX, MX.MixKey(int(cfg.model_config.vocab_size))
        self.sizes = (len(MX.STREAMS) * len(MX.CLASSES), len(MX.STREAMS) * BANDS)
        self.path, self.acc, self.ties, self.last, self.started = os.path.join(output_dir, FILE), None, None, None, False

    def before(self, inputs, modality_ids) -> None:
        am = inputs["attention_mask"]
        stream, cls = self.key.stream_class(inputs["input_ids"], modality_ids, am)
        keys = [(cls, self.sizes[0]), (bands(am, self.MX.STREAM_INDEX[stream]), self.sizes[1])]
        for m in self.layers:
            m.eo_count_keys, m.eo_pass_counts, m.eo_cut_ties = keys, None, None

    def after(self) -> None:
        got, ties = [], []
        for m in self.layers:
            if m.eo_pass_counts is None:
                raise RuntimeError("an expert-choice pass counted nothing on a training forward")
            got.append(m.eo_pass_counts)
            ties.append(torch.stack([torch.as_tensor(float(v), device=got[0][0].device) if not torch.is_tensor(v) else v.float()
                                     for v in (m.eo_cut_ties or (0.0, 1.0))]))
            m.eo_count_keys = m.eo_pass_counts = m.eo_cut_ties = None
        cur = [torch.stack([g[k] for g in got], 1) for k in range(len(self.sizes))]
        self.acc = cur if self.acc is None else [a + c for a, c in zip(self.acc, cur)]
        t = torch.stack(ties)
        self.ties = t if self.ties is None else self.ties + t

    def flush(self, step: int) -> None:
        if self.acc is None or self.last == step:       # a partial chunk without a step folds into the next update's line
            return
        self.last = step
        acc, ties, self.acc, self.ties = self.acc, self.ties, None, None
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as f:
            if not self.started:
                f.write(json.dumps({"header": {
                    "streams": list(self.MX.STREAMS), "classes": list(self.MX.CLASSES), "bands": BANDS,
                    "class": "(stream x class, pass): positions each pass selected, label frame",
                    "band": "(stream x tenth of the row, pass): the same by the position itself",
                    "ties": "per pass, mean share of candidates whose score equals the cut's", "start_global_step": step - 1,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
                self.started = True
            f.write(json.dumps({"step": step, "class": acc[0].tolist(), "band": acc[1].tolist(),
                                "ties": [round(float(a / b), 6) for a, b in ties.tolist()]}) + "\n")
