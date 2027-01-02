from typing import Callable, List, Optional, Tuple, Union

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.processing_utils import Unpack
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import logging

from model.kv_caches.cache_utils import Cache, StaticCache, DynamicCache, RecursiveDynamicCache
from model.mor_model.util import ROUTER_TYPES, MoRLayerOutputWithPast
from model.base_model.modeling_llama import apply_rotary_pos_emb, eager_attention_forward, LlamaAttention
from util.misc import get_param_dtype

logger = logging.get_logger(__name__)


class MoRLlamaAttention(LlamaAttention):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)            
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # This class is for hybrid KV sharing that leverages shared caches 
            # for inactive positions while updating active ones through actual computation
            if "selected_tokens" in kwargs:
                cache_kwargs["selected_tokens"] = kwargs["selected_tokens"]
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
    
    
class MoRLlamaDecoderLayer(nn.Module):
    """The Mixtures of Depth Block that dynamically which tokens to process in a block.
    Wraps around decoder block to allow for token dropping.
    """

    def __init__(self, config, block, cfg, capacity_factor=1.0, cap_warmup_step=0,):
        super().__init__()
        self.mor = True
        self.mor_type = "expert"
        
        self.config = config
        self.block = block
        self.cfg = cfg
        self.capacity_factor = capacity_factor
        self.cap_warmup_step = cap_warmup_step  # warm_up step for capacity_factor
        
        torch_dtype = get_param_dtype(cfg)
        # EO (expert choice on the task mixture, 2027-01-02). Every key below is absent from upstream's configs, and then
        # nothing changes (gate verify_mor_expert.py EC1).
        #   mor.expert.share_attention: keep the block's attention weights. Upstream builds a NEW attention per pass here,
        #     after the sharing step, so the passes share their MLPs and norms but not their attention.
        #   mor.expert.mask_padding: padding takes no part in the ranking or the auxiliary loss.
        #   mor.expert.rank "fp32": the router runs outside autocast and tokens are ranked by its raw output. "as_coded"
        #     (default) ranks sigmoid(score) * alpha in the autocast's dtype, where close scores become equal, and topk
        #     then chooses among equals by index.
        #   mor.expert.select "random": each pass takes its tokens at random; the router still gives the gate and learns
        #     from the same auxiliary loss. mor.rand_router draws the gate at random too.
        for blk in self.block:
            if cfg.mor.expert.get("share_attention", False):
                blk.self_attn.__class__ = MoRLlamaAttention     # same modules and weights, the router's forward
            else:
                blk.self_attn = MoRLlamaAttention(config, blk.self_attn.layer_idx).to(torch_dtype)

        self.training_step = 0
        
        self.router_func = cfg.mor.expert.router_func
        self.alpha = cfg.mor.expert.alpha
        self.sampling = cfg.mor.expert.sampling
        
        torch_dtype = get_param_dtype(cfg)
        
        if not cfg.mor.rand_router:
            self.mor_router = ROUTER_TYPES[cfg.mor.router_type](config).to(torch_dtype)

        if cfg.mor.expert.sampling == "aux_router":
            self.mlp_router = ROUTER_TYPES[cfg.mor.router_type](config).to(torch_dtype)
            
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="sum")

        self.eo_mask_padding = bool(cfg.mor.expert.get("mask_padding", False))
        self.eo_rank = str(cfg.mor.expert.get("rank", "as_coded") or "as_coded")
        if self.eo_rank not in ("as_coded", "fp32"):
            raise ValueError(f"mor.expert.rank {self.eo_rank!r}: as_coded or fp32")
        if self.eo_rank == "fp32" and self.router_func != "sigmoid":
            raise ValueError("mor.expert.rank fp32 is written for router_func sigmoid")
        self.eo_select = str(cfg.mor.expert.get("select", "score") or "score")
        if self.eo_select not in ("score", "random") or (self.eo_select == "random" and cfg.mor.rand_router):
            raise ValueError(f"mor.expert.select {self.eo_select!r}: score, or random with a learned router")
        self.eo_loss_per_microbatch = bool((cfg.get("training", None) or {}).get("loss_per_microbatch", False))
        # Plain attributes, nothing in the state dict:
        self.eo_count_keys = None       # [(key (bs, seq_len) long, -1 = not counted; n)], set by eo/train/expert_choice.py
        self.eo_pass_counts = None      # per key: (n,) long, the positions this pass selected
        self.eo_cut_ties = None         # (sum over rows of the share of candidates whose score equals the cut's, rows)
        self.eo_cut = None              # evaluation: select score >= eo_cut, a fixed number, in place of the top-k
        self.eo_force = None            # evaluation: (bs, seq_len) bool, the positions this pass takes
        self.eo_scores = None           # evaluation: with eo_keep_scores, this pass's raw scores (bs, seq_len), nan = no candidate
        self.eo_keep_scores = False

    @staticmethod
    def _eo_padding(attention_mask, bs, seq_len):
        """(bs, seq_len) bool, True on padding, from the mask the model built; None when it holds none. Padding is on the
        right, so the last row of a causal mask hides exactly the padded columns."""
        if attention_mask is None:
            return None
        if attention_mask.dim() == 2:
            return attention_mask == 0
        return (attention_mask[:, 0, -1, :seq_len] < 0).expand(bs, -1)

    def _eo_masked_pass(self, total_x, select, weights, attention_mask, position_ids, position_embeddings, **kw):
        """One pass over the positions in `select` (bs, seq_len) when rows take different numbers of them (evaluation
        only): the block runs on the full sequence with every unselected key hidden, and only selected positions are
        updated. A selected token attends to the same keys as in the gathered pass (gate EC4)."""
        bs, seq_len, _ = total_x.shape
        lo = torch.finfo(total_x.dtype).min
        ok = torch.ones(seq_len, seq_len, dtype=torch.bool, device=total_x.device).tril()[None, None]
        if attention_mask is not None:
            ok = ok & (attention_mask[:, :, :, :seq_len] >= 0)
        ok = ok & select[:, None, None, :]
        ok = ok | torch.eye(seq_len, dtype=torch.bool, device=total_x.device)[None, None]
        mask = torch.zeros(bs, 1, seq_len, seq_len, dtype=total_x.dtype, device=total_x.device).masked_fill(~ok, lo)
        h = total_x
        for blk in self.block:
            out = blk(h, attention_mask=mask, position_ids=position_ids, past_key_value=None, output_attentions=False,
                      use_cache=False, cache_position=None, position_embeddings=position_embeddings, **kw)
            h = out[0]
        upd = h * weights if self.cfg.mor.expert.get("gating", "weighted") == "weighted" else h
        return torch.where(select.unsqueeze(-1), total_x + upd, total_x), out

    def _eo_eval_pass(self, total_x, attention_mask, position_ids, position_embeddings, prev, **kw):
        """A pass whose tokens come from a fixed cut (eo_cut) or from outside (eo_force). `prev` is the bool mask of the
        positions still running, None at the first pass."""
        bs, seq_len, _ = total_x.shape
        if self.cfg.mor.rand_router or (self.eo_select == "random" and self.eo_force is None):
            raise RuntimeError("eo_cut / eo_force need a learned router, and a cut needs selection by score")
        if prev is not None and prev.dtype != torch.bool:
            raise RuntimeError("eo_cut / eo_force must be set on every pass or on none")
        alive = (torch.ones(bs, seq_len, dtype=torch.bool, device=total_x.device) if prev is None else prev.squeeze(-1))
        raw, probs, rank = self._eo_scores(total_x)
        if self.eo_force is not None:
            select = self.eo_force.to(total_x.device) & alive
        else:
            select = alive & (rank.squeeze(-1).float() >= float(self.eo_cut))
            pad = self._eo_padding(attention_mask, bs, seq_len) if self.eo_mask_padding else None
            if pad is not None and prev is not None:
                select = select & ~pad
        if self.eo_keep_scores:
            self.eo_scores = rank.squeeze(-1).detach().float().masked_fill(~alive, float("nan"))
        x, out = self._eo_masked_pass(total_x, select, probs, attention_mask, position_ids, position_embeddings, **kw)
        return MoRLayerOutputWithPast(hidden_state=x, attention_weights=out[1:], selected_tokens=select.unsqueeze(-1))

    def _eo_scores(self, x):
        """(raw router output, gate, the quantity tokens are ranked by), each (bs, n, 1), for router_func sigmoid."""
        if self.eo_rank == "fp32":
            with torch.autocast(device_type=x.device.type, enabled=False):
                raw = self.mor_router(x.float() / self.cfg.mor.temp)
            return raw, F.sigmoid(raw) * self.cfg.mor.expert.alpha, raw
        raw = self.mor_router(x / self.cfg.mor.temp)
        probs = F.sigmoid(raw) * self.cfg.mor.expert.alpha
        return raw, probs, probs
                                        
    def reset_parameters(self):
        for blk in self.block:
            blk.reset_parameters()

    def set_activation_checkpointing(self, strategy):
        for blk in self.block:
            blk.set_activation_checkpointing(strategy)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        prev_selected_tokens: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs]
    ):          
        total_x = x
        bs, seq_len, hidden_dim = total_x.shape
        if self.eo_loss_per_microbatch and kwargs.get("num_items_in_batch", None) is not None:
            raise RuntimeError("training.loss_per_microbatch, but the forward received num_items_in_batch")
        if self.eo_cut is not None or self.eo_force is not None:
            if self.training:
                raise RuntimeError("eo_cut / eo_force are for evaluation")
            return self._eo_eval_pass(total_x, attention_mask, position_ids, position_embeddings, prev_selected_tokens, **kwargs)
        
        if self.training:
            self.training_step += 1
            if self.cap_warmup_step > 0:
                step_ratio = min(1.0, self.training_step / self.cap_warmup_step)
                decay_factor = 0.5 * (1.0 + math.cos(math.pi * step_ratio))
            else:
                decay_factor = 0.0
            capacity_factor = self.capacity_factor + (1.0 - self.capacity_factor) * decay_factor
        else:
            capacity_factor = self.capacity_factor

        top_k = max(1, int(capacity_factor * seq_len))
        
        # gather the tokens that were processed in the previous layer
        if prev_selected_tokens is not None:
            x = torch.gather(x, 1, index=prev_selected_tokens.expand(-1, -1, hidden_dim))
        
        """STEP 1: get logits and top_k tokens"""
        if not self.cfg.mor.rand_router:
            _router_weights = self.mor_router(x / self.cfg.mor.temp) if self.eo_rank != "fp32" else None # [bs, seq_len, 1]
        
            if self.eo_rank == "fp32":
                _router_weights, router_probs, _ = self._eo_scores(x)
                router_weights = F.sigmoid(_router_weights)
            elif self.router_func is None:
                router_probs = router_weights = _router_weights
            elif self.router_func == "sigmoid":
                router_weights = F.sigmoid(_router_weights)
                router_probs = router_weights * self.cfg.mor.expert.alpha
            elif self.router_func == "tanh":
                router_weights = F.tanh(_router_weights)
                router_probs = router_weights * self.cfg.mor.expert.alpha
            else:
                raise NotImplementedError("Router function is not implemented")
            
        else:
            router_weights = _router_weights = torch.rand(bs, x.shape[1], 1, device=x.device, dtype=x.dtype)
            router_probs = router_weights * self.cfg.mor.expert.get("alpha", 0.1)
            
        eo_pad = self._eo_padding(attention_mask, bs, seq_len) if self.eo_mask_padding else None
        if eo_pad is not None and prev_selected_tokens is not None:
            eo_pad = torch.gather(eo_pad, 1, prev_selected_tokens.squeeze(-1))
        if self.eo_rank == "fp32" or eo_pad is not None or self.eo_select == "random":
            rank = _router_weights if (self.eo_rank == "fp32" and not self.cfg.mor.rand_router) else router_probs
            if self.eo_select == "random":
                rank = torch.rand(bs, x.shape[1], 1, device=x.device)
            if eo_pad is not None:
                rank = rank.masked_fill(eo_pad.unsqueeze(-1), float("-inf"))
            _, selected_tokens = torch.topk(rank, top_k, dim=1, sorted=False)
            weights = torch.gather(router_probs, 1, selected_tokens)
        else:
            rank = router_probs
            weights, selected_tokens = torch.topk(router_probs, top_k, dim=1, sorted=False) # [bs, k, 1]
        if self.eo_keep_scores and not self.training:
            full = torch.full((bs, seq_len), float("nan"), device=x.device)
            at = (torch.arange(seq_len, device=x.device).expand(bs, -1) if prev_selected_tokens is None
                  else prev_selected_tokens.squeeze(-1))
            self.eo_scores = full.scatter(1, at, rank.detach().float().squeeze(-1))
        if self.eo_count_keys is not None and top_k < x.shape[1]:
            with torch.no_grad():
                r = rank.detach().squeeze(-1)
                cut = torch.gather(r, 1, selected_tokens.squeeze(-1)).amin(1, keepdim=True)
                self.eo_cut_ties = ((r == cut).float().mean(1).sum(), bs)
        # IMPORTANT: need to sort indices to keep causal order for those tokens that are processed in a block
        selected_tokens, index = torch.sort(selected_tokens, dim=1)
        weights = torch.gather(weights, dim=1, index=index)
        
        """STEP 2: expand indices to process batches with _reduced_ seqlen"""
        # We need to expand indices' dimensions from
        # [bs, k, 1] to [bs, k, hidden_size] for gathering
        indices_expanded = selected_tokens.expand(-1, -1, hidden_dim)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)
        
        sampling_loss = None
        sampling_acc = None
        topk_acc = None
        uniformity = None
        dead_token_seq = None
        
        if self.training and not self.cfg.mor.rand_router:
            targets = torch.zeros_like(router_probs, dtype=router_probs.dtype)
            src = torch.ones_like(selected_tokens, dtype=targets.dtype)
            targets.scatter_(1, selected_tokens, src)
            
            if self.sampling == "aux_router":
                logits = self.mlp_router(x.clone().detach())
                sampling_loss = self.bce_loss(logits.view(-1), targets.view(-1)) / (bs * logits.shape[1])
                prediction = (F.sigmoid(logits) >= 0.5)
                correct_predictions = (prediction == targets).view(-1)
                sampling_acc = correct_predictions.sum() / (bs * logits.shape[1])
                
                aux_router_topk = torch.topk(logits, top_k, dim=1, sorted=False)[1]
                topk_acc = torch.tensor(0.0, device=logits.device)
                for b in range(bs):
                    topk_acc += torch.isin(selected_tokens[b].view(-1), aux_router_topk[b].view(-1)).sum()
                topk_acc = topk_acc / (bs * top_k)
                
            elif self.sampling == "aux_loss":
                if eo_pad is not None:
                    keep = ~eo_pad.view(-1)
                    sampling_loss = F.binary_cross_entropy_with_logits(
                        _router_weights.view(-1), targets.view(-1).to(_router_weights.dtype), weight=keep.to(_router_weights.dtype),
                        reduction="sum") / keep.sum()
                    prediction = (router_weights >= 0.5)
                elif self.router_func is None or self.router_func == "sigmoid":
                    sampling_loss = self.bce_loss(_router_weights.view(-1), targets.view(-1)) / (bs * router_weights.shape[1])
                    prediction = (router_weights >= 0.5)
                elif self.router_func == "tanh":
                    sampling_loss = self.bce_loss(_router_weights.view(-1), targets.view(-1)) / (bs * router_weights.shape[1])
                    prediction = (router_weights >= 0.)
                correct_predictions = (prediction == targets).view(-1)
                sampling_acc = correct_predictions.sum() / (bs * router_weights.shape[1])
                topk_acc = None
            
        """STEP 3: based on total seqlen, prepare input for block forward"""
        # recompute selected_tokens based on total tokens        
        if prev_selected_tokens is not None:
            selected_tokens = torch.gather(prev_selected_tokens, dim=1, index=selected_tokens)
            indices_expanded = selected_tokens.expand(-1, -1, hidden_dim)
        if self.eo_count_keys is not None:
            with torch.no_grad():
                self.eo_pass_counts = []
                for key, n in self.eo_count_keys:
                    at = torch.gather(key, 1, selected_tokens.squeeze(-1)).reshape(-1)
                    self.eo_pass_counts.append(torch.zeros(n, dtype=torch.long, device=at.device).scatter_add_(
                        0, at.clamp(min=0), (at >= 0).long()))

        if "kv_sharing" in self.cfg and self.cfg.kv_sharing.enable and "update_cache" in self.cfg.kv_sharing and self.cfg.kv_sharing.update_cache:
            kwargs["selected_tokens"] = selected_tokens
        
        """STEP 4: forward block"""     
        if "kv_sharing" in self.cfg and self.cfg.kv_sharing.enable:
            top_k_tokens = total_x.clone()
                
            for blk in self.block:
                outputs = blk(
                    top_k_tokens,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs
                )
                top_k_tokens = outputs[0]
            top_k_tokens_processed = torch.gather(outputs[0], dim=1, index=indices_expanded)
            
        else:
            if attention_mask is not None: 
                if attention_mask.dim() == 4: 
                    row_indices = selected_tokens.unsqueeze(1).expand(bs, 1, top_k, attention_mask.shape[-1])  
                    mask_rows_selected = torch.gather(attention_mask, 2, row_indices)
                    if isinstance(past_key_value, RecursiveDynamicCache):
                        # K,V come from the full-sequence recursion-1 cache → keep all columns.
                        attention_mask = mask_rows_selected          # (bs, 1, top_k, full_seq)
                    else:
                        col_indices = selected_tokens.unsqueeze(1).transpose(2, 3).expand(bs, 1, top_k, top_k)
                        attention_mask = torch.gather(mask_rows_selected, 3, col_indices)  # (bs, 1, top_k, top_k)
                elif attention_mask.dim() == 2:
                    # Padding-mask (B, N) -> gather columns for the selected token positions -> (B, top_k).
                    # This branch fires during generation/inference with padding-aware attention;
                    # training with SDPA always produces a 4D causal mask above.
                    attention_mask = torch.gather(attention_mask, 1, selected_tokens.squeeze(-1))
                else: 
                    raise NotImplementedError("Attention mask has unexpected dimensions")
            
            if position_ids is not None: 
                position_ids = position_ids[:, :top_k]            
            if position_embeddings is not None:
                head_dim = position_embeddings[0].shape[-1]
                position_embeddings = tuple([torch.gather(emb.expand(bs, -1, -1), dim=1, index=selected_tokens.expand(-1, -1, head_dim)) 
                                                for emb in position_embeddings])
            if cache_position is not None:
                cache_position = torch.gather(cache_position.expand(bs, -1), dim=1, index=selected_tokens.squeeze(-1)) 
                
            for blk in self.block:
                outputs = blk(
                    top_k_tokens,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs
                )
                top_k_tokens = outputs[0]
            top_k_tokens_processed = outputs[0]
            
        """STEP 5: combine results"""
        _src = top_k_tokens_processed * weights if self.cfg.mor.expert.get("gating", "weighted") == "weighted" else top_k_tokens_processed
        total_x = torch.scatter_add(
            total_x,
            dim=1,
            index=indices_expanded,
            src=_src,
        )
        
        if self.training and "z_loss" in self.cfg.mor and self.cfg.mor.z_loss:            
            router_z_loss = torch.logsumexp(_router_weights, dim=-1)
            router_z_loss = torch.square(router_z_loss)
            router_z_loss = router_z_loss.mean() / (kwargs["num_items_in_batch"] / bs / seq_len)
        else:
            router_z_loss = None
                
        return MoRLayerOutputWithPast(
            hidden_state=total_x,
            attention_weights=outputs[1:],
            selected_tokens=selected_tokens,
            sampling_loss=sampling_loss if self.training else None,
            sampling_acc=sampling_acc if self.training else None,
            sampling_topk_acc=topk_acc if self.training else None,
            uniformity=uniformity if self.training else None,
            dead_token_seq=dead_token_seq if self.training else None,
            balancing_loss=None,
            balancing_ratio=None,
            router_z_loss=router_z_loss if self.training else None,
        )
