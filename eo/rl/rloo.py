"""Online RLOO's pieces (docs/plans/paper_c_rl.md §3.1). `.venv`.

THE LOSS, per micro-batch of B inputs with K samples each:

    L = -(1/BK) sum_bk (A_bk / sigma) log pi(y_bk | prompt_b)  +  beta (1/BK) sum_bk sum_t KL[pi(. | h_bkt) || pi_ref(. | h_bkt)]

* A_bk = R_bk - mean of the other K - 1 rewards of input b (`loo_advantages`): unbiased, no critic, zero for an
  all-equal group, and summing to zero over each input.
* sigma (`RunningSigma`): the RMS of the advantages over the micro-batches of the last 50 updates, the current one
  included (the advantages have mean exactly zero, so this is their SD). One running value, never per input, so the
  reward's scale never sets the step size. It is saved with each checkpoint.
* log pi(y) sums the sample's tokens under the distribution the sampler draws from: BEN's 20-way restricted
  distribution (eo/eval/ben._restricted: the classes after the last one emitted, plus EO_BEN).
* The KL is exact at each live step, over the same 20 tokens, against a frozen reference (the start save), summed over
  the sample's steps.
* The K samples of one input share ONE prompt pass (X2, eo/experiments/paper_c/rl_shared_prompt_check.py): the prompt runs
  once, its KV cache is expanded K times (eo/eval/ben._expand_cache, differentiable), and the K continuations run in one
  forward, padded with EO_BEN after a stop (never scored).
HF divides the returned micro-batch loss by the accumulation steps (the trainer sets model_accepts_loss_kwargs False), so
an update's gradient is the gradient of L over its B * accumulation inputs (gate RL6).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from eo.eval import ben as E

N_CLS = 19
EO = N_CLS                                  # EO_BEN's column in the 20-way restricted distribution


def loo_advantages(R) -> np.ndarray:
    """R (B, K) -> A (B, K) = R_k - (1/(K-1)) sum_{j != k} R_j, in float64."""
    R = np.asarray(R, dtype=np.float64)
    K = R.shape[1]
    if K < 2:
        raise ValueError("RLOO needs K >= 2 samples per input")
    return R - (R.sum(1, keepdims=True) - R) / (K - 1)


class RunningSigma:
    """sqrt(mean A^2) over the advantages added in the last `window` updates (the current update's micro-batches
    included). `value()` is 0 before any non-zero advantage; the trainer then divides by 1 (every A is 0 there)."""

    def __init__(self, window: int = 50):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = int(window)
        self.hist: "OrderedDict[int, list]" = OrderedDict()      # update -> [sum A^2, n]

    def add(self, update: int, A) -> None:
        A = np.asarray(A, dtype=np.float64)
        u = int(update)
        s = self.hist.setdefault(u, [0.0, 0])
        s[0] += float((A * A).sum())
        s[1] += int(A.size)
        for old in [k for k in self.hist if k <= u - self.window]:
            del self.hist[old]

    def value(self) -> float:
        ss = sum(v[0] for v in self.hist.values())
        n = sum(v[1] for v in self.hist.values())
        return math.sqrt(ss / n) if n and ss > 0 else 0.0

    def divisor(self) -> float:
        v = self.value()
        return v if v > 0 else 1.0

    def state_dict(self) -> Dict:
        return {"window": self.window, "hist": [[k, v[0], v[1]] for k, v in self.hist.items()]}

    def load_state_dict(self, sd: Dict) -> None:
        self.window = int(sd["window"])
        self.hist = OrderedDict((int(k), [float(a), int(b)]) for k, a, b in sd["hist"])


class KLGuard:
    """R2's KL guard (docs/plans/paper_c_rl.md R2, its exact statistic written 2026-12-04 12:33, before any grid number).

    G_t is the mean KL per sample over the samples of the last `window` updates, t - window + 1 ... t (fewer at the start):
    each update enters as the sum of its samples' KL (the loss's, exact and summed over the sample's steps) and their
    count, so each sample counts once. With a `limit` the guard trips at the first update whose G_t passes it (> limit) or
    is not finite; the trainer then stops after that update and writes no checkpoint at it. With `limit` None it only
    keeps G_t, for the log (control B, which is read at the selected save's update)."""

    def __init__(self, limit: Optional[float], window: int = 10):
        if int(window) < 1:
            raise ValueError("the KL guard's window must be >= 1 update")
        if limit is not None and not (math.isfinite(float(limit)) and float(limit) > 0):
            raise ValueError(f"the KL guard's limit {limit!r} must be a positive number, or None (off)")
        self.limit = None if limit is None else float(limit)
        self.window = int(window)
        self.hist: "OrderedDict[int, list]" = OrderedDict()      # update -> [sum of its samples' KL, its samples]
        self.tripped_at: Optional[int] = None

    def add(self, update: int, kl_sum: float, n: int) -> float:
        """Enter update `update` (1-based, in order, once each); returns G_t after it."""
        u = int(update)
        if self.hist and u <= next(reversed(self.hist)):
            raise ValueError(f"update {u} entered after update {next(reversed(self.hist))}: once each, in order")
        if int(n) < 1:
            raise ValueError(f"update {u} has no samples")
        self.hist[u] = [float(kl_sum), int(n)]
        for old in [k for k in self.hist if k <= u - self.window]:
            del self.hist[old]
        g = self.value()
        if self.limit is not None and self.tripped_at is None and not (g <= self.limit):
            self.tripped_at = u
        return g

    def value(self) -> float:
        n = sum(v[1] for v in self.hist.values())
        return sum(v[0] for v in self.hist.values()) / n if n else 0.0

    def window_record(self) -> Dict:
        return {"updates": list(self.hist), "kl_sums": [v[0] for v in self.hist.values()],
                "samples": [v[1] for v in self.hist.values()]}


def recount_kl_guard(lines: Sequence[Dict], limit: Optional[float], window: int = 10) -> Dict:
    """G_t recounted from a run's rl_updates.jsonl lines (each update's `kl`, the mean over its `samples`), and the first
    update it trips at. Used by gate RL23 and by eo/scripts/rl_read.py's R2 selection."""
    g = KLGuard(limit, window)
    stats = [g.add(int(d["update"]), float(d["kl"]) * int(d["samples"]), int(d["samples"])) for d in lines]
    return {"updates": [int(d["update"]) for d in lines], "G": stats, "tripped_at": g.tripped_at}


# ------------------------------------------------------------------ scoring sampled label blocks

def _ctx(autocast: Optional[torch.dtype], device_type: str):
    return torch.autocast(device_type, dtype=autocast) if autocast is not None else E._null()


def last_before(emitted: torch.Tensor) -> torch.Tensor:
    """emitted (n, T) -> (n, T): the last class emitted BEFORE each step (-1 at the start). In the canonical order that is
    the largest class so far; EO_BEN and the -1 padding never count."""
    n, T = emitted.shape
    is_cls = (emitted >= 0) & (emitted < N_CLS)
    c = torch.where(is_cls, emitted, torch.full_like(emitted, -1))
    run = torch.cummax(c, dim=1).values                                  # last class up to and including step t
    return torch.cat([torch.full((n, 1), -1, dtype=emitted.dtype, device=emitted.device), run[:, :-1]], 1)


def block_logprobs(model, prompts: torch.Tensor, ppos: Optional[torch.Tensor], emitted: torch.Tensor,
                   allowed: Sequence[int], *, autocast: Optional[torch.dtype] = None,
                   wrong_order: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """The K sampled label blocks of each prompt, in one shared pass (X2).

    prompts (B, L) equal-length prompts ending in BO_BEN; ppos (B, L) their positions or None; emitted (B, K, T) long
    (class index, 19 = EO_BEN, -1 once stopped). Grad follows the caller's mode (no_grad for the reference).
    Returns lp (B*K, Tm, 20) float32, the restricted log-probs at each step (-inf where masked), and live (B*K, Tm) bool,
    the steps the sample took; Tm is the longest sample's length. `wrong_order` is gate RL6's control: the cache repeated
    (b0 b1 b0 b1 ...) instead of interleaved, pairing each prompt with another prompt's samples.
    """
    B, K, T = emitted.shape
    dev = prompts.device
    dt = dev.type
    with _ctx(autocast, dt):
        out = model(input_ids=prompts, use_cache=True, logits_to_keep=1,
                    **({} if ppos is None else {"position_ids": ppos}))
    cache = out.past_key_values
    first = out.logits[:, -1, :]
    if wrong_order:
        from transformers import DynamicCache
        new = DynamicCache()
        for layer, (kk, vv) in enumerate(zip(cache.key_cache, cache.value_cache)):
            new.update(kk.repeat(K, 1, 1, 1), vv.repeat(K, 1, 1, 1), layer)
        cache, first = new, first.repeat(K, 1)
    else:
        cache, first = E._expand_cache(cache, K), first.repeat_interleave(K, 0)
    em = emitted.reshape(B * K, T).to(dev)
    live_all = em >= 0
    Tm = int(live_all.sum(1).max())
    em = em[:, :Tm]
    allowed_t = torch.tensor(list(allowed), device=dev)
    step_logits = [first[:, list(allowed)].float()]
    if Tm > 1:
        feed = em[:, : Tm - 1].clone()
        feed[feed < 0] = EO                                       # after a stop: EO_BEN, never scored
        kw = {}
        if ppos is not None:
            lastpos = ppos[:, -1].repeat_interleave(K, 0) if not wrong_order else ppos[:, -1].repeat(K)
            kw["position_ids"] = lastpos.unsqueeze(1) + 1 + torch.arange(Tm - 1, device=dev).unsqueeze(0)
        with _ctx(autocast, dt):
            o2 = model(input_ids=allowed_t[feed], past_key_values=cache, use_cache=True, **kw)
        cont = o2.logits[:, :, list(allowed)].float()             # (B*K, Tm - 1, 20)
        step_logits += [cont[:, t] for t in range(Tm - 1)]
    last = last_before(em)
    # The restricted distribution of step t from the 20 allowed logits: classes <= last masked, EO_BEN always allowed.
    cls = torch.arange(N_CLS, device=dev)
    lps = []
    for t, lg in enumerate(step_logits):
        bad = cls.unsqueeze(0) <= last[:, t].unsqueeze(1)
        bad = torch.cat([bad, torch.zeros_like(bad[:, :1])], 1)
        lps.append(torch.log_softmax(lg.masked_fill(bad, float("-inf")), -1))
    return torch.stack(lps, 1), live_all[:, :Tm]


def sequence_logp(lp: torch.Tensor, emitted: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """(n, Tm, 20) log-probs, emitted (n or B x K, T), live (n, Tm) -> (n,) the sum of the taken tokens' log-probs."""
    n, Tm, _ = lp.shape
    em = emitted.reshape(n, -1)[:, :Tm].to(lp.device).clamp(min=0)
    tok = lp.gather(2, em.unsqueeze(2)).squeeze(2)
    return torch.where(live, tok, torch.zeros_like(tok)).sum(1)


def sequence_kl(lp: torch.Tensor, lp_ref: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """(n,) sum over the live steps of KL[pi || pi_ref], exact over the 20 tokens. Masked tokens (-inf in both, the same
    mask: it depends on the history only) contribute 0."""
    # Masked entries are replaced by 0 BEFORE the product: p * (-inf - -inf) would be nan, and a nan in the branch
    # torch.where discards still poisons the backward (0 * inf).
    finite = torch.isfinite(lp)
    zero = torch.zeros_like(lp)
    lp_s, ref_s = torch.where(finite, lp, zero), torch.where(finite, lp_ref, zero)
    kl_t = (lp.exp() * (lp_s - ref_s)).sum(-1)
    return torch.where(live, kl_t, torch.zeros_like(kl_t)).sum(1)


def rl_terms(lp, lp_ref, live, emitted, weights: torch.Tensor, beta: float):
    """The micro-batch's loss, mean over its samples: -(w * log pi) + beta * KL, with w = A / sigma (RL) or the equal
    weight (control B). Returns (loss, logp (n,), kl (n,))."""
    logp = sequence_logp(lp, emitted, live)
    kl = sequence_kl(lp, lp_ref, live) if beta else torch.zeros_like(logp)
    w = weights.reshape(-1).to(logp.device, logp.dtype)
    loss = -(w * logp).mean() + float(beta) * kl.mean()
    return loss, logp, kl


# ------------------------------------------------------------------ scoring sampled maps (M1, docs/plans/paper_c_rl.md §5)

def slot_weight(model, off: int, size: int) -> torch.Tensor:
    """The LM head's rows [off, off + size) (the map slot), without building the full table: the policy's slot logits are
    the final hidden states times these rows. With eo/finetune/lora.SplitLMHead (tied to SplitEmbedding's parts) the rows
    are sliced from the part that holds them, so the gradient reaches the trainable map rows; a plain head's weight is
    sliced. Refuses a head with a bias."""
    m = getattr(model, "module", model)
    head = m.get_output_embeddings()
    if getattr(head, "bias", None) is not None:
        raise ValueError("the LM head has a bias; the slot's logits would need it")
    emb = getattr(head, "_emb", None)
    if emb is not None and hasattr(emb, "_parts"):
        start = 0
        for part in emb._parts():
            n = int(part.shape[0])
            if start <= off and off + size <= start + n:
                return part[off - start: off - start + size]
            start += n
        return torch.cat(emb._parts(), 0)[off:off + size]
    return head.weight[off:off + size]


def map_logprobs(model, prompts: torch.Tensor, positions: torch.Tensor, codes: torch.Tensor, slot: Tuple[int, int],
                 step_positions: torch.Tensor, *, autocast: Optional[torch.dtype] = None,
                 wrong_order: bool = False) -> torch.Tensor:
    """The K sampled maps of each prompt, in one shared pass (X2, extended to the maps' fixed-length continuations).

    prompts (B, L) equal-length prompts ending in BO_MAP, positions (B, L); codes (B, K, G) long, slot indices in sequence
    order; step_positions (G,) the codes' positions. Grad follows the caller's mode (no_grad for the reference). The
    prompt runs once with its cache; the cache is expanded K times (rows b0 x K, b1 x K, ...); the first G - 1 codes run
    in one continuation forward through the body (model.model), and the slot's logits are its final hidden states times
    the slot's rows (`slot_weight`): the full 161,665-way logits of B K (G - 1) positions are never built. Step 0's logits
    are the prompt pass's last position's (the full head there, cut to the slot). Returns lp (B*K, G, size) float32, the
    slot's log-softmax at each step. `wrong_order` is gate RL16's control: the cache repeated (b0 b1 b0 b1 ...)."""
    B, K, G = codes.shape
    dev = prompts.device
    dt = dev.type
    off, size = int(slot[0]), int(slot[1])
    m = getattr(model, "module", model)
    with _ctx(autocast, dt):
        out = model(input_ids=prompts, position_ids=positions, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    first = out.logits[:, -1, off:off + size]
    if wrong_order:
        from transformers import DynamicCache
        new = DynamicCache()
        for layer, (kk, vv) in enumerate(zip(cache.key_cache, cache.value_cache)):
            new.update(kk.repeat(K, 1, 1, 1), vv.repeat(K, 1, 1, 1), layer)
        cache, first = new, first.repeat(K, 1)
    else:
        cache, first = E._expand_cache(cache, K), first.repeat_interleave(K, 0)
    em = codes.reshape(B * K, G).to(dev)
    steps = [first.float().unsqueeze(1)]
    if G > 1:
        pos = step_positions.to(dev)[: G - 1].view(1, G - 1).expand(B * K, G - 1)
        with _ctx(autocast, dt):
            h = m.model(input_ids=em[:, : G - 1] + off, past_key_values=cache, position_ids=pos, use_cache=True)[0]
            cont = torch.nn.functional.linear(h, slot_weight(model, off, size))
        steps.append(cont.float())
    return torch.log_softmax(torch.cat(steps, 1), -1)
