"""Late routing: the MoR router reads the state AFTER pass 1 (MoR router inputs, session router-attn, 2026-12-15).

Opt-in: mor.token.route_after: 1 (model/mor_model/token_choice_router.py). Default 0: upstream's order, untouched.

In the token-choice layer, pass 1 (block 0 of the recursion) runs over every position whatever the router says:
`select_tokens_and_batch_with_padding(..., index=0)` keeps `top >= 0`, i.e. all of them. So the router can wait until
pass 1 is done and read its output, which holds what each token attended to through the block's layers over the whole
sequence, at no extra compute. `pass_one` runs pass 1 exactly as the layer's loop would (the same packing call, the
same block calls and arguments), returns its output as the router's input, and hands the loop a block list whose first
entry replays those outputs instead of recomputing them. Everything else is arm A's: the depth choice (top-1 of the
softmax), the gate (x_in + w * h_d, w the chosen depth's probability), the balancing and z terms, and the packing of
passes 2 and 3 (tokens routed to depth 1 leave the deeper passes' context).
"""
from __future__ import annotations

import torch


class _Replay:
    """Stands in for block 0's layers in the loop: returns pass 1's outputs, computed once in pass_one."""

    def __init__(self, outputs, packed_shape):
        self.outputs, self.packed_shape = outputs, tuple(packed_shape)

    def __call__(self, batched_x, **_kw):
        if tuple(batched_x.shape) != self.packed_shape:
            raise RuntimeError(f"late routing: the loop packed pass 1 as {tuple(batched_x.shape)}, pass_one as "
                               f"{self.packed_shape}")
        return self.outputs


def pass_one(layer, x, attention_mask, position_ids, past_key_value, output_attentions, use_cache, cache_position,
             position_embeddings, **kwargs):
    """Pass 1 over every position, as the layer's loop runs it at index 0. Returns (state after pass 1 [bs, L, h],
    the block list for the loop with block 0 replayed)."""
    bs, L, _ = x.shape
    every = torch.zeros(bs, L, dtype=torch.long, device=x.device)
    bx, mask, pid, cpos, pemb, sel_b, sel_s = layer.select_tokens_and_batch_with_padding(
        x, attention_mask=attention_mask, position_ids=position_ids, cache_position=cache_position,
        position_embeddings=position_embeddings, top_expert_indices=every, index=0)
    packed_shape = tuple(bx.shape)
    outputs = None
    for blk in layer.block_list[0]:
        outputs = blk(bx, attention_mask=mask, position_ids=pid, past_key_value=past_key_value,
                      output_attentions=output_attentions, use_cache=use_cache, cache_position=cpos,
                      position_embeddings=pemb, **kwargs)
        bx = outputs[0]
    # every row is selected with every position in order, so the packed batch is the sequence itself
    if sel_b != list(range(bs)) or tuple(bx.shape[:2]) != (bs, L):
        raise RuntimeError(f"late routing: pass 1 packed rows {sel_b} into {tuple(bx.shape)} for a ({bs}, {L}) batch")
    return bx, [[_Replay(outputs, packed_shape)]] + list(layer.block_list[1:])
