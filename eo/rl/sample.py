"""On-policy sampling for the RL loop (docs/plans/paper_c_rl.md §3.5). `.venv`.

`sample_ben` is the reads' sampler, `decode_steps` of eo/experiments/bigearthnet/benv2_opt_decode.py (itself
eo/eval/ben.decode_labels' sampling): the same prompt pass, the same cache expansion, the same restricted distribution
and the same generator calls in the same order, so the same seed draws the same label blocks (gate RL5's twin check).
It adds each sample's log-probability under the distribution it was drawn from, summed over its steps in fp32 (gate RL5
compares it with the trainer's shared-prompt pass), and drops what the trainer does not use (the recorded
distributions, the Rao-Blackwellized marginal).

`temperature` exists only for gate RL5's control (1.3); the loop samples at 1.0, the read's temperature, where the
logits are used as they are.

Seeds: the trainer seeds micro-batch m's group g with `micro_seed(seed, m, g)`, a function of the run's seed and the
micro-batch counter, so the stream needs no generator state to resume or to record.

`sample_map` (M1, PASTIS-7's maps) is the map reads' generator, eo/eval/seg.generate (eval_seg.py generate's), behind one
shared prompt pass for B prompts x K samples, with each map's log-probability (gates RL17 (a) and (b)).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from eo.eval import ben as E

N_CLS = 19
EO = 19
_SEED_TAG = 20261204


def micro_seed(seed: int, micro: int, group: int = 0) -> int:
    """A sampling seed for micro-batch `micro`'s prompt group `group`, from the run's seed."""
    return int(np.random.SeedSequence([int(seed), int(micro), int(group), _SEED_TAG]).generate_state(1, np.uint64)[0]
               % (2 ** 62))


@torch.no_grad()
def sample_ben(model, prompts: torch.Tensor, *, k: int, seed: int, autocast: Optional[torch.dtype] = None,
               position_ids: Optional[torch.Tensor] = None, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
    """K label blocks per prompt, drawn as decode_steps draws them. prompts (B, L) ending in BO_BEN.

    Returns, on the prompts' device: emitted (B, K, 20) long (class index, 19 = EO_BEN, -1 once stopped), logp (B, K)
    float32 (each sample's log-probability under the distribution it was drawn from), sets (B, K, 19) bool, and steps
    (the loop's length).
    """
    dev = prompts.device
    B = prompts.shape[0]
    bv = E.layout_of(model)
    E._check_prompts(prompts, bv)
    allowed = E.allowed_ids(bv)
    ctx = torch.autocast(dev.type, dtype=autocast) if autocast is not None else E._null()
    with ctx:
        out = model(input_ids=prompts, use_cache=True, logits_to_keep=1,
                    **({} if position_ids is None else {"position_ids": position_ids}))
    first = out.logits[:, -1, :].float()
    n = B * k
    cache = E._expand_cache(out.past_key_values, k)
    logits = first.repeat_interleave(k, 0)
    lpos = None if position_ids is None else position_ids[:, -1].repeat_interleave(k, 0)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    last = torch.full((n,), -1, dtype=torch.long, device=dev)
    stopped = torch.zeros(n, dtype=torch.bool, device=dev)
    chosen = torch.zeros(n, N_CLS, dtype=torch.bool, device=dev)
    emitted = torch.full((n, N_CLS + 1), -1, dtype=torch.long, device=dev)
    logp = torch.zeros(n, dtype=torch.float32, device=dev)
    steps = 0
    allowed_t = torch.tensor(allowed, device=dev)
    for t in range(N_CLS + 1):
        lp = E._restricted(logits if temperature == 1.0 else logits / float(temperature), last, allowed)
        p = lp.exp()
        x = torch.multinomial(p, 1, generator=g).squeeze(1)
        x = torch.where(stopped, torch.full_like(x, EO), x)
        logp += torch.where(stopped, torch.zeros_like(logp), lp.gather(1, x.unsqueeze(1)).squeeze(1))
        emitted[:, t] = torch.where(stopped, torch.full_like(x, -1), x)
        is_cls = (x < N_CLS) & ~stopped
        chosen[is_cls, x[is_cls]] = True
        last = torch.where(is_cls, x, last)
        stopped |= x == EO
        steps += 1
        if bool(stopped.all()):
            break
        ids = allowed_t[x].unsqueeze(1)
        kw = {} if lpos is None else {"position_ids": (lpos + steps).unsqueeze(1)}
        with ctx:
            o = model(input_ids=ids, past_key_values=cache, use_cache=True, **kw)
        cache = o.past_key_values
        logits = o.logits[:, -1, :].float()
    return {"emitted": emitted.view(B, k, -1), "logp": logp.view(B, k), "sets": chosen.view(B, k, -1),
            "steps": steps}


@torch.no_grad()
def sample_map(model, prompts: torch.Tensor, positions: torch.Tensor, *, k: int, seed: int,
               slot: Tuple[int, int], n_tokens: int, step_positions: torch.Tensor,
               autocast: Optional[torch.dtype] = None, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
    """K maps per prompt, drawn as eval_seg's generator draws them (eo/eval/seg.generate, greedy False): the slot's logits
    of the full LM head's output, softmax at T, `torch.multinomial` with one generator, each code fed back at its position
    in the training layout (`step_positions`, SegDataset.step_positions). The B prompts run once; their KV cache is
    expanded K times (rows b0 x K, b1 x K, ...), so with B = K = 1 the draws are generate's own at the same seed (gate
    RL17 (a)). Adds each map's log-probability under the distribution it was drawn from (the slot's softmax at T), summed
    over its codes in fp32 (gate RL17 (b) compares it with the trainer's shared-prompt pass).

    prompts (B, L) ending in BO_MAP; positions (B, L). Returns codes (B, K, n_tokens) long (slot index, in SEQUENCE order)
    and logp (B, K) float32."""
    dev = prompts.device
    B = prompts.shape[0]
    off, size = int(slot[0]), int(slot[1])
    sp = step_positions.to(dev)
    ctx = torch.autocast(dev.type, dtype=autocast) if autocast is not None else E._null()
    with ctx:
        out = model(input_ids=prompts, position_ids=positions, use_cache=True, logits_to_keep=1)
    n = B * k
    cache = E._expand_cache(out.past_key_values, k)
    logits = out.logits[:, -1, :].float().repeat_interleave(k, 0)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    toks = []
    logp = torch.zeros(n, dtype=torch.float32, device=dev)
    for t in range(int(n_tokens)):
        sl = logits[:, off:off + size]
        x = torch.multinomial(torch.softmax(sl / float(temperature), -1), 1, generator=g).squeeze(1)
        logp += torch.log_softmax(sl / float(temperature), -1).gather(1, x.unsqueeze(1)).squeeze(1)
        toks.append(x)
        if t == int(n_tokens) - 1:
            break
        pos = sp[t].view(1, 1).expand(n, 1)
        with ctx:
            o = model(input_ids=(x + off).unsqueeze(1), past_key_values=cache, position_ids=pos, use_cache=True)
        cache, logits = o.past_key_values, o.logits[:, -1, :].float()
    return {"codes": torch.stack(toks, 1).view(B, k, -1), "logp": logp.view(B, k)}
