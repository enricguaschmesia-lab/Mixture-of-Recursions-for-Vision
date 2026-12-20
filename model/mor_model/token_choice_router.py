from typing import Callable, List, Optional, Tuple, Union

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from transformers.processing_utils import Unpack
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs

from model.kv_caches.cache_utils import Cache, StaticCache, DynamicCache
from model.mor_model.util import ROUTER_TYPES, MoRLayerOutputWithPast
from util.misc import get_param_dtype


class MoRLlamaDecoderLayer(nn.Module):
    """
    Token-choice MoR wrapper around a list of recursive decoder blocks.

    For each token, a router assigns a recursion depth in {0, ..., Nr-1}.
    A token assigned to depth d is processed by blocks 0..d and then exits.
    This implements adaptive per-token computation while keeping the recursive
    blocks shared/structured according to the selected sharing strategy.

    Expected input shape:
        x: [batch_size, seq_len, hidden_dim]

    Main routing tensors:
        router_weights:      [batch_size, seq_len, num_recursion]
        router_probs:        [batch_size, seq_len, num_recursion]
        top_expert_indices:  [batch_size, seq_len], 0-based assigned depth
        weights:             [batch_size, seq_len, 1], selected router weight
    """

    def __init__(self, config, block_list, cfg, bal_warmup_step=0):
        super().__init__()
        self.mor = True
        self.mor_type = "token"
        
        self.config = config
        self.block_list = block_list
        self.cfg = cfg
        self.bal_warmup_step = bal_warmup_step
        
        self.training_step = 0
        self.num_recursion = cfg.recursive.num_recursion
        assert len(block_list) == self.num_recursion, "Number of recursion should be equal to number of blocks"
        
        torch_dtype = get_param_dtype(cfg)
        
        if not cfg.mor.rand_router:
            # EO (router-attn, 2026-12-15): mor.router_type attn_mlp is eo/routing/attn_router.py's router (its own causal
            # attention before arm A's MLP); build_router returns None, allocating nothing, for every other type.
            from eo.routing.attn_router import build_router
            _router = build_router(config, cfg, self.num_recursion)
            self.mor_router = (_router if _router is not None else
                               ROUTER_TYPES[cfg.mor.router_type](config, out_dim=self.num_recursion)).to(torch_dtype)
        # EO (router-attn): a router that reads the layer's mask and rotary rows exposes `eo_ctx`; the layer fills it
        # before each call. A plain attribute: nothing in the state dict. None for arm A's routers.
        self.eo_router_ctx = getattr(getattr(self, "mor_router", None), "eo_ctx", None)
        # EO (router-attn): mor.token.route_after 1 routes on the state AFTER pass 1 instead of the state entering it.
        # Pass 1 runs over every position whatever the router says (index 0 keeps top >= 0), so it is computed once
        # before the router and replayed by the loop: the same packing, the same compute. 0/absent: upstream's order.
        self.eo_route_after = int(self.cfg.mor.token.get("route_after", 0) or 0)
        if self.eo_route_after not in (0, 1):
            raise ValueError(f"mor.token.route_after {self.eo_route_after}: 0 or 1")
        if self.eo_route_after and (cfg.mor.rand_router or ('kv_sharing' in cfg and cfg.kv_sharing.enable)
                                    or str(cfg.mor.token.get("balancing_scope", "micro_batch")) != "micro_batch"):
            raise ValueError("mor.token.route_after 1 needs a learned router, no kv_sharing, balancing_scope micro_batch")

        # EO (router-dense, 2026-12-15): upstream's loop reads a packed row's depths and gate weights by its PACKED index
        # (top_expert_indices[i], weights[i]), but select_tokens_and_batch_with_padding skips rows with no token in a
        # pass, so after an empty row every later row of passes 2-3 reads another row's. mor.token.row_index 'batch'
        # reads them by the row's own index (batch_idx); 'packed' (the default, absent) keeps upstream's indexing, bit
        # for bit. eo_row_trigger: True when this forward had such an empty row (upstream's indexing would misread).
        self.eo_row_index = str(self.cfg.mor.token.get("row_index", "packed") or "packed")
        if self.eo_row_index not in ("packed", "batch"):
            raise ValueError(f"mor.token.row_index {self.eo_row_index!r}: 'packed' (upstream) or 'batch'")
        self.eo_row_trigger = None

        if self.cfg.mor.token.balancing == "loss_free":
            self.register_parameter("router_bias", torch.nn.Parameter(torch.zeros(self.num_recursion), requires_grad=False))
                
        # EO (wave 1, 2026-11-11): each position's modality class, set by the EO trainer for the duration of
        # a TRAINING forward (util/trainer_pt.py, MoRTrainer._eo_depth_*), and the per-(class, depth) counts of
        # this layer's routing decision on that batch. Plain attributes: no parameter, no buffer, nothing in
        # the state dict, and nothing in the forward pass reads them (gate W31: logits bit for bit).
        self.eo_position_class = None   # (bs, seq_len) long; -1 = not counted
        self.eo_n_classes = 0
        self.eo_depth_counts = None     # (eo_n_classes, num_recursion) long, after a training forward
        # EO (B1, 2026-11-15): on the same forwards, a learned router also leaves the per-class sums of its SOFT
        # expected depth sum_d d * p_d (no grad, for depth_shares.jsonl), and with mor.token.balancing "compute"
        # (Paper B intervention 1, eo/train/compute_target.py) the sum over BODY positions WITH its graph and their
        # count, which the trainer prices. Classes 1 .. eo_n_classes - 3 are the modalities, then delim, pad
        # (MoRTrainer._eo_depth_setup). Plain attributes, as above: the forward pass reads none of them.
        self.eo_soft_by_class = None    # (eo_n_classes,) float64, no grad
        self.eo_soft_depth = None       # (sum over body positions, count), "compute" only
        # EO (B1 Step 7b, 2026-11-17): under "compute", the body positions' router entropy -sum_d p_d log p_d (nats),
        # as (sum, count), WITH its graph when mor.token.compute.confidence > 0 (the trainer prices it), else a
        # no-grad reading for the logs. A plain attribute, as above: the forward pass reads none of it.
        self.eo_router_entropy = None
        _blk = self.cfg.mor.token.get("compute", None) if self.cfg.mor.token.get("balancing", None) == "compute" else None
        self.eo_confidence = float((_blk.get("confidence", 0.0) if _blk is not None else 0.0) or 0.0)
        # EO (B1 Step 8, 2026-11-18): mor.token.depth_table (eo/train/depth_table.py) replaces the RANDOM router's depth
        # draw with one from a per-modality table. Whoever runs the forward hands it the positions' slots and the draw's
        # seed for that forward (the trainer, run_pass); a forward without them raises, so a table model never falls back
        # to the random draw. Plain attributes: no parameter, no buffer, nothing in the state dict. Absent = untouched.
        self.eo_table = None
        self.eo_table_slot = None       # (bs, seq_len) long: depth_table.slot_key of the batch, set per forward
        self.eo_table_seed = None       # int: depth_table.draw_seed of the forward, set per forward
        if self.cfg.mor.token.get("depth_table", None) is not None:
            from eo.train import depth_table as DT
            if not self.cfg.mor.rand_router:
                raise ValueError("mor.token.depth_table needs a random router (mor.rand_router: true)")
            self.eo_table = DT.read_block(self.cfg)
            if self.eo_table["n"] != self.num_recursion:
                raise ValueError(f"mor.token.depth_table: rows over {self.eo_table['n']} depths, the layer has {self.num_recursion}")
            self.eo_table_cdf = DT.cdf(self.eo_table)
            self._eo_draw_depths = DT.draw_depths
        # EO (MoR task mixture, P0 M3, 2026-12-07): under training.loss_per_microbatch (Paper C Thread 1's weighting) the
        # trainer passes no num_items_in_batch and divides each micro-batch's total by the accumulation steps itself, so the
        # balancing and z terms are left unscaled: 0.1 x B against the micro-batch's mean CE (docs plan mor_task_mixture,
        # P0's definitions). A num_items_in_batch arriving anyway raises. Absent/false: upstream's scaling, unchanged.
        self.eo_loss_per_microbatch = bool((cfg.get("training", None) or {}).get("loss_per_microbatch", False))
        # EO (P0 M8): mor.token.balancing_scope "update" takes f_i from the whole update's top-1 counts, which the trainer
        # counts in a router-only pre-pass and hands over as eo_update_counts ((num_recursion,) long) for every training
        # forward of that update; a training forward without them raises. "micro_batch" (default): upstream's per-forward
        # bincount, unchanged. A plain attribute: no parameter, nothing in the state dict.
        self.eo_balancing_scope = str(self.cfg.mor.token.get("balancing_scope", "micro_batch") or "micro_batch")
        if self.eo_balancing_scope not in ("micro_batch", "update"):
            raise ValueError(f"mor.token.balancing_scope {self.eo_balancing_scope!r}: micro_batch or update")
        if self.eo_balancing_scope == "update" and (self.cfg.mor.rand_router or self.cfg.mor.token.balancing != "loss"):
            raise ValueError("mor.token.balancing_scope update needs a learned router with balancing: loss")
        self.eo_update_counts = None
        self.eo_expect_top1 = None      # P0 M8: the pre-pass's top-1 for this forward, set by the trainer
        self.eo_top1_mismatch = None    # P0 M8: positions where this forward's top-1 differed from it
        # EO (MoR router inputs, router-dense, 2026-12-15; eo/routing/dense_exits.py): a forward handed eo_dense_explore
        # ((bs, seq_len) bool) runs those positions through EVERY pass while their own output stays their routed depth's;
        # in a pass deeper than its routed depth such a position is hidden from every other position's keys (it sees the
        # pass's routed tokens and itself), so the other positions' states are those of the plain forward. Its state at
        # each exit is left in eo_dense_out for the trainer to score. Plain attributes, nothing in the state dict; absent
        # (None), the forward is the plain one.
        self.eo_dense_explore = None
        self.eo_dense_out = None
        self.eo_body_classes = None     # router-dense: (n_classes,) bool, the classes the compute price counts (None: B1's)
        # EO (honest exits, Paper C plan 6.1.4, 2026-12-20; eo/routing/honest_exits.py): a training forward handed
        # eo_honest = (mask, depth), each (bs, seq_len), runs the masked positions at the drawn depth index whatever the
        # router says, and leaves them out of the priced body. Plain attribute, nothing in the state dict; None: off.
        self.eo_honest = None

    def _eo_table_draw(self, r: torch.Tensor) -> torch.Tensor:
        """B1 Step 8: each position's depth from the table, by the slot of the token it predicts (eo/train/depth_table.py);
        the gate the top of r (`draw`, the random router's own) or 1 (`one`, times alpha downstream). Returns r's shape
        with the gate at the drawn depth and 0 elsewhere, so the top-1 below takes the table's depth (the gate is at
        least 1e-4, never a tie with the zeros)."""
        slot, seed = self.eo_table_slot, self.eo_table_seed
        if slot is None or seed is None:
            raise RuntimeError("mor.token.depth_table: this forward has no slot key or draw seed (eo_table_slot, "
                               "eo_table_seed); a table model never falls back to the random draw")
        bs, seq_len, _ = r.shape
        if tuple(slot.shape) != (bs, seq_len):
            raise ValueError(f"mor.token.depth_table: slot key {tuple(slot.shape)} for a ({bs}, {seq_len}) batch")
        dep = self._eo_draw_depths(slot.to(r.device), seed, self.eo_table_cdf)
        w = r.amax(-1) if self.eo_table["gate"] == "draw" else torch.ones_like(r[..., 0])
        out = torch.zeros_like(r)
        out.scatter_(-1, dep.unsqueeze(-1), w.clamp_min(1e-4).to(r.dtype).unsqueeze(-1))
        return out

    # ---- router-dense (MoR router inputs, 2026-12-15; eo/routing/dense_exits.py) ------------------------------------
    def _eo_dense_begin(self, top):
        """The explored positions, the depth every position runs to, and the per-pass exit-state buffers."""
        if 'kv_sharing' in self.cfg and self.cfg.kv_sharing.enable:
            raise ValueError("router-dense: exploration needs the packed passes (kv_sharing off)")
        if self.cfg.mor.rand_router:
            raise ValueError("router-dense: exploration needs a learned router")
        if self.cfg.mor.token.get("gating", "weighted") != "one":
            raise ValueError("router-dense: exploration needs mor.token.gating one (an exit is x_in + h_d)")
        explore = self.eo_dense_explore.to(top.device).bool()
        if tuple(explore.shape) != tuple(top.shape):
            raise ValueError(f"router-dense: explore mask {tuple(explore.shape)} for a {tuple(top.shape)} forward")
        if self.eo_honest is not None and bool((explore & self.eo_honest[0].to(top.device).bool()).any()):
            raise RuntimeError("honest exits: an explored position was also drawn (the trainer removes them)")
        run_top = torch.where(explore, torch.full_like(top, self.num_recursion - 1), top)
        return explore, run_top, [None] * self.num_recursion

    @torch.no_grad()
    def _eo_dense_record(self, exit_h, index, explore, batch_idx, processed_indices, processed_unpad_x):
        """Pass `index`'s output at the explored positions of row batch_idx (no graph: the exits are scored, not trained)."""
        ex = explore[batch_idx, processed_indices]
        if not bool(ex.any()):
            return
        if exit_h[index] is None:
            bs, seq_len = explore.shape
            exit_h[index] = processed_unpad_x.new_zeros(bs, seq_len, processed_unpad_x.shape[-1])
        exit_h[index][batch_idx, processed_indices[ex]] = processed_unpad_x[ex].detach()

    def _eo_dense_finish(self, explore, exit_h, x_in, final_x, router_weights, top, attention_mask, position_embeddings):
        """eo_dense_out: per explored position (row-major order) its row and column, its exits' states x_in + h_d
        (n, Nr, hidden), no graph, the router's logits WITH their graph, its routed depth, and what the scorer needs to
        run the last layer: the realised states entering it (no graph), the mask and the rotary rows."""
        rows, cols = torch.nonzero(explore, as_tuple=True)
        n = rows.numel()
        hid = x_in.shape[-1]
        with torch.no_grad():
            z = x_in.detach()[rows, cols].unsqueeze(1).repeat(1, self.num_recursion, 1)
            for d in range(self.num_recursion):
                if exit_h[d] is None:
                    if n:
                        raise RuntimeError(f"router-dense: no explored position ran pass {d + 1}")
                    continue
                z[:, d] = z[:, d] + exit_h[d][rows, cols].to(z.dtype)
        self.eo_dense_out = {
            "rows": rows, "cols": cols, "exits": z.view(n, self.num_recursion, hid),
            "logits": router_weights[rows, cols], "top": top[rows, cols].detach(),
            "final": final_x.detach(), "attention_mask": attention_mask, "position_embeddings": position_embeddings,
        }

    def reset_parameters(self):
        for block in self.block_list:
            if isinstance(block, nn.ModuleList):
                for blk in block:
                    blk.reset_parameters()
            else:
                block.reset_parameters()

    def set_activation_checkpointing(self, strategy):
        for block in self.block_list:
            if isinstance(block, nn.ModuleList):
                for blk in block:
                    blk.set_activation_checkpointing(strategy)
            else:
                block.set_activation_checkpointing(strategy)
        
    def select_tokens_and_batch_with_padding(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        top_expert_indices: Optional[torch.Tensor] = None, 
        index: Optional[int] = None, 
        padding_value: float = 0.0,
        eo_hidden: Optional[torch.Tensor] = None,
    ):
        """
        Select tokens active at recursion step `index` and pack them into a padded batch.

        A token is active at step `index` if:
            top_expert_indices[b, t] >= index

        Args:
            x: [batch_size, seq_len, hidden_dim]
            top_expert_indices: [batch_size, seq_len], assigned final recursion depth.
            index: current recursion step.

        Returns:
            batched_x: [new_batch_size, max_selected_tokens, hidden_dim]
            new_attention_mask: [new_batch_size, 1, max_selected_tokens, max_selected_tokens]
            selected_batch_indices: list of original batch indices
            selected_seq_indices: list of 1D tensors containing selected token positions
        """
        batched_x = []
        selected_batch_indices = []
        selected_seq_indices = []
        
        for i in range(x.shape[0]):  
            indices = torch.where(top_expert_indices[i] >= index)[0]
            
            if indices.numel() == 0:
                continue
            else:
                selected_batch_indices.append(i)
                selected_seq_indices.append(indices)
                
            batched_x.append(x[i, indices])
        
        if len(batched_x) == 0:
            return None, None, None, None, None, None, None
        
        batched_x = rnn_utils.pad_sequence(
            batched_x, 
            batch_first=True, 
            padding_value=padding_value,
        ).to(x.device)
        
        new_bs, new_seq_len, _ = batched_x.shape
        bs, seq_len, _ = x.shape
                
        dtype = x.dtype
        min_val = torch.finfo(dtype).min

        def _build_causal_padding_mask():
            """4D causal mask that also zeroes out padded positions per sample."""
            mask = torch.full(
                (new_bs, 1, new_seq_len, new_seq_len),
                min_val, dtype=dtype, device=x.device,
            )
            for b in range(new_bs):
                s = selected_seq_indices[b].numel()
                tri = torch.triu(
                    torch.ones((s, s), dtype=torch.bool, device=x.device), diagonal=1,
                )
                block = torch.zeros((s, s), dtype=dtype, device=x.device).masked_fill(tri, min_val)
                mask[b, 0, :s, :s] = block
            return mask
        if attention_mask is None:
            # SDPA's "ignore causal mask" optimization returned None for no-padding training.
            # Token-choice produces ragged batches, so we must build a 4D causal+padding mask.
            new_attention_mask = _build_causal_padding_mask()
        elif attention_mask.dim() == 4:
            new_attention_mask = torch.full(
                (new_bs, 1, new_seq_len, new_seq_len),
                torch.finfo(attention_mask.dtype).min,
                dtype=attention_mask.dtype, device=attention_mask.device,
            )
            for b, sample_idx in enumerate(selected_batch_indices):
                indices = selected_seq_indices[b]
                s = indices.numel()
                # Gather rows then columns from THIS sample's mask only
                sample_mask = attention_mask[sample_idx:sample_idx+1]   # [1, 1, seq_len, seq_len]
                rows = torch.gather(
                    sample_mask, 2,
                    indices.view(1, 1, s, 1).expand(1, 1, s, seq_len),
                )
                block = torch.gather(
                    rows, 3,
                    indices.view(1, 1, 1, s).expand(1, 1, s, s),
                )
                new_attention_mask[b, :, :s, :s] = block[0]

        elif attention_mask.dim() == 2:
            # Proper handling for 2D padding masks (was previously `pass`).
            new_attention_mask = _build_causal_padding_mask()

        else:
            raise NotImplementedError("Attention mask has unexpected dimensions")

        if eo_hidden is not None:
            # router-dense: positions running this pass only to be scored are no key for any other position
            for b, sample_idx in enumerate(selected_batch_indices):
                hid = torch.nonzero(eo_hidden[sample_idx, selected_seq_indices[b]]).squeeze(1)
                if hid.numel() == 0:
                    continue
                blk = new_attention_mask[b, 0]
                diag = blk[hid, hid].clone()
                blk[:, hid] = torch.finfo(new_attention_mask.dtype).min
                blk[hid, hid] = diag


        new_position_ids = None
        if position_ids is not None:
            new_position_ids = torch.arange(new_seq_len, dtype=torch.long, device=x.device).unsqueeze(0).to(position_ids.device)
        
        new_position_embeddings = None                
        if position_embeddings is not None:
            head_dim = position_embeddings[0].shape[-1]            
            new_position_embeddings = ()
            
            for i, emb in enumerate(position_embeddings):
                new_position_embeddings += (torch.zeros(
                    (new_bs, new_seq_len, head_dim),
                    dtype=emb.dtype,
                    device=emb.device,
                ),)
                for b in range(new_bs):
                    indices = selected_seq_indices[b]
                    s = indices.numel()
                    # EO (MoR task mixture, P0 M4, 2026-12-07): each selected row takes ITS OWN rotary rows. Upstream read
                    # row 0's for every row, which is right only when every row has the same position ids (the cell's
                    # arange rows: bit-identical either way); the mixture's lattice positions differ by row.
                    src = emb[selected_batch_indices[b]] if emb.shape[0] > 1 else emb[0]
                    new_position_embeddings[i][b, :s] = torch.gather(src, dim=0, index=indices.view(s, 1).expand(-1, head_dim))
        
        new_cache_position = None                    
        if cache_position is not None:
            new_cache_position = torch.zeros(
                (new_bs, new_seq_len),
                dtype=cache_position.dtype,
                device=cache_position.device,
            )
            for b in range(new_bs):
                indices = selected_seq_indices[b]
                s = indices.numel()
                
                new_cache_position[b, :s] = torch.gather(cache_position, dim=0, index=indices)
        
        return batched_x, new_attention_mask, new_position_ids, new_cache_position, new_position_embeddings, selected_batch_indices, selected_seq_indices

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
        bs, seq_len, hidden_dim =  x.shape
                
        if self.training:
            self.training_step += 1
                    
        final_x, updates = x.clone(), x.clone()

        # EO (router-attn): late routing runs pass 1 first (eo/routing/late_route.pass_one); blocks is what the loop runs
        r_in, blocks = x, self.block_list
        if self.eo_route_after:
            from eo.routing.late_route import pass_one
            r_in, blocks = pass_one(self, x, attention_mask, position_ids, past_key_value, output_attentions, use_cache,
                                    cache_position, position_embeddings, **kwargs)
        if self.eo_router_ctx is not None:
            self.eo_router_ctx.set(attention_mask, position_embeddings, cache_position)

        if not self.cfg.mor.rand_router:
            # Top-1 token-choice routing
            router_weights = self.mor_router(r_in / self.cfg.mor.temp)
            if self.eo_router_ctx is not None:
                self.eo_router_ctx.clear()
            if "router_func" in self.cfg.mor.token and self.cfg.mor.token.router_func == "sigmoid":
                router_probs = _router_probs = F.sigmoid(router_weights) * self.cfg.mor.token.get("alpha", 0.1) 
            else:
                router_probs = _router_probs = F.softmax(router_weights, dim=-1) * self.cfg.mor.token.get("alpha", 1.0)
            
            if self.cfg.mor.token.balancing == "loss_free":
                router_probs = _router_probs + self.router_bias
            
        else:
            router_weights = torch.rand(bs, seq_len, self.num_recursion, device=x.device, dtype=x.dtype)
            # EO evaluation hook (eo/eval/teacher_forced.py, the depth sweep): rewrites the random draw,
            # e.g. to put every token at one depth. Never set in training.
            if getattr(self, "rand_override", None) is not None:
                router_weights = self.rand_override(router_weights)
            if self.eo_table is not None:
                if getattr(self, "rand_override", None) is not None:
                    raise RuntimeError("mor.token.depth_table and an evaluation rand_override on one layer: which depth wins "
                                       "is not defined")
                router_weights = self._eo_table_draw(router_weights)
            router_probs = _router_probs = router_weights * self.cfg.mor.token.get("alpha", 0.1)
        
        if self.training and self.training_step < self.bal_warmup_step:
            top_expert_indices = torch.ones(bs, seq_len, 1, device=x.device, dtype=torch.long) * (self.num_recursion - 1)
            if self.cfg.mor.token.balancing == "loss_free":
                self.router_bias *= 0.0
        else:
            _, top_expert_indices = torch.topk(router_probs, 1, dim=-1, sorted=False)
        weights = torch.gather(_router_probs, dim=-1, index=top_expert_indices) # [bs, seq_len, 1]
        top_expert_indices = top_expert_indices.squeeze(-1)  # [bs, seq_len]
        # EO honest exits (see __init__): the drawn positions take their drawn depth; their gate weight is read at it
        honest = None
        if self.training and self.eo_honest is not None:
            if self.cfg.mor.rand_router or self.cfg.mor.token.get("gating", "weighted") != "one":
                raise ValueError("honest exits need a learned router and mor.token.gating one")
            hm, hd = self.eo_honest
            hm, hd = hm.to(top_expert_indices.device).bool(), hd.to(top_expert_indices.device).long()
            if tuple(hm.shape) != tuple(top_expert_indices.shape) or tuple(hd.shape) != tuple(top_expert_indices.shape):
                raise ValueError(f"honest exits: mask {tuple(hm.shape)} for a {tuple(top_expert_indices.shape)} forward")
            if bool(((hd < 0) | (hd >= self.num_recursion)).any()):
                raise ValueError("honest exits: a drawn depth outside 0..Nr-1")
            honest = hm
            top_expert_indices = torch.where(hm, hd, top_expert_indices)
            weights = torch.gather(_router_probs, dim=-1, index=top_expert_indices.unsqueeze(-1))
        # EO (P0 M8): the trainer's router-only pre-pass hands each training forward the top-1 it counted for this
        # micro-batch; the number of positions where this forward's own top-1 differs is left for the trainer to log.
        if self.training and getattr(self, "eo_expect_top1", None) is not None:
            with torch.no_grad():
                exp = self.eo_expect_top1.to(top_expert_indices.device)
                if tuple(exp.shape) != tuple(top_expert_indices.shape):
                    raise RuntimeError(f"pre-pass top-1 {tuple(exp.shape)} for a {tuple(top_expert_indices.shape)} forward")
                self.eo_top1_mismatch = (exp != top_expert_indices).sum()
        
        # EO per-update depth shares (see __init__): count the depth each position actually takes, by its class.
        # A fixed-size scatter_add_, not bincount or a boolean mask, so the count never syncs the device.
        if self.training and self.eo_position_class is not None:
            with torch.no_grad():
                cls = self.eo_position_class
                flat = (cls.clamp(min=0) * self.num_recursion + top_expert_indices).reshape(-1)
                self.eo_depth_counts = torch.zeros(
                    self.eo_n_classes * self.num_recursion, dtype=torch.long, device=flat.device
                ).scatter_add_(0, flat, (cls >= 0).long().reshape(-1)).view(self.eo_n_classes, self.num_recursion)
            if not self.cfg.mor.rand_router:
                # soft expected depth per position in passes 1..Nr, from the router's own probabilities (before any
                # loss-free bias); the normaliser is 1 at alpha 1.0 and is kept so the number is a depth regardless.
                # Only the compute target keeps its graph; for every other run it is a no-grad reading.
                priced = self.cfg.mor.token.balancing == "compute"
                with torch.set_grad_enabled(priced and torch.is_grad_enabled()):
                    p = _router_probs.float()
                    soft = (p * torch.arange(1, self.num_recursion + 1, device=p.device, dtype=p.dtype)).sum(-1) / p.sum(-1)
                with torch.no_grad():
                    self.eo_soft_by_class = torch.zeros(self.eo_n_classes, dtype=torch.float64, device=p.device
                        ).scatter_add_(0, cls.clamp(min=0).reshape(-1), (soft.detach().double() * (cls >= 0)).reshape(-1))
                if priced:
                    if self.eo_body_classes is None:
                        body = ((cls >= 1) & (cls <= self.eo_n_classes - 3)).to(soft.dtype)
                    else:   # router-dense: the trainer's body classes (the mixture's stream/class key)
                        body = (self.eo_body_classes.to(cls.device)[cls.clamp(min=0)] & (cls >= 0)).to(soft.dtype)
                    if honest is not None:      # honest exits: the drawn positions are not the router's to price
                        body = body * (~honest).to(body.dtype)
                    self.eo_soft_depth = ((soft * body).sum(), body.sum())
                    # B1 Step 7b: the router's entropy per position from its own logits (alpha is 1.0 under
                    # "compute"), in fp32 through log_softmax so a vanishing probability never takes a log of 0
                    with torch.set_grad_enabled(self.eo_confidence > 0 and torch.is_grad_enabled()):
                        logp = F.log_softmax(router_weights.float(), dim=-1)
                        ent = -(logp.exp() * logp).sum(-1)
                        self.eo_router_entropy = ((ent * body).sum(), body.sum())

        # router-dense (see __init__): explored positions run every pass; run_top is the depth each position RUNS to
        run_top, explore, exit_h, x_in = top_expert_indices, None, None, x
        if self.eo_dense_explore is not None:
            explore, run_top, exit_h = self._eo_dense_begin(top_expert_indices)

        if self.eo_row_index == "batch":
            with torch.no_grad():                # rows with no token in pass k >= 1 ahead of a row with one (realised depths)
                trig = False
                for k in range(1, self.num_recursion):
                    has = (top_expert_indices >= k).any(-1)
                    empty = torch.nonzero(~has).flatten()
                    if empty.numel() and bool(has[int(empty[0]) + 1:].any()):
                        trig = True
                self.eo_row_trigger = trig
        for index, block in enumerate(blocks):
                        
            if 'kv_sharing' in self.cfg and self.cfg.kv_sharing.enable:
                batched_x = x.clone()
                new_attention_mask = attention_mask
                new_position_ids = position_ids
                new_cache_position = cache_position
                new_position_embeddings = position_embeddings
                        
            else: 
                batched_x, new_attention_mask, new_position_ids, new_cache_position, new_position_embeddings, \
                    selected_batch_indices, selected_seq_indices = \
                        self.select_tokens_and_batch_with_padding(
                            x,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                            top_expert_indices=run_top, 
                            index=index, 
                            eo_hidden=None if explore is None or index == 0 else explore & (top_expert_indices < index),
                        )
                
                if batched_x is None:
                    continue
            
            for blk in block: 
                outputs = blk(
                    batched_x,
                    attention_mask=new_attention_mask,
                    position_ids=new_position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=new_cache_position,
                    position_embeddings=new_position_embeddings,
                    **kwargs
                )
                batched_x = outputs[0]
                
            if 'kv_sharing' in self.cfg and self.cfg.kv_sharing.enable:
                batched_x_processed, _, _, _, _, selected_batch_indices, selected_seq_indices = \
                    self.select_tokens_and_batch_with_padding(
                            batched_x,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                            top_expert_indices=top_expert_indices, 
                            index=index, 
                        )
                if selected_batch_indices is None:
                    continue
            else:
                batched_x_processed = outputs[0]
        
            for i, batch_idx in enumerate(selected_batch_indices):
                
                processed_indices = selected_seq_indices[i] 
                processed_unpad_x = batched_x_processed[i, :processed_indices.numel()] 
                ri = batch_idx if self.eo_row_index == "batch" else i     # see __init__ (mor.token.row_index)
                processed_expert_indices = torch.gather(top_expert_indices[ri], dim=0, index=processed_indices)
                if explore is not None:
                    self._eo_dense_record(exit_h, index, explore, batch_idx, processed_indices, processed_unpad_x)
                
                finished_indices = torch.where(processed_expert_indices == index)[0]
                finished_indices_in_total = processed_indices[finished_indices]
                
                finished_x = torch.gather(processed_unpad_x, dim=0, index=finished_indices.view(-1, 1).expand(-1, hidden_dim)) 
                finished_w = torch.gather(weights[ri], dim=0, index=finished_indices_in_total.view(-1, 1)) 
                finished_src = finished_x * finished_w if self.cfg.mor.token.get("gating", "weighted") == "weighted" else finished_x
            
                final_x[batch_idx] = torch.scatter_add(
                    final_x[batch_idx],
                    dim=0,
                    index=finished_indices_in_total.view(-1,1).expand(-1,hidden_dim),
                    src=finished_src.to(x.dtype)
                )
                
                if index < self.num_recursion - 1:
                    processed_run = processed_expert_indices if explore is None else \
                        torch.gather(run_top[ri], dim=0, index=processed_indices)
                    unfinished_indices = torch.where(processed_run > index)[0]
                    unfinished_indices_in_total = processed_indices[unfinished_indices]
                    
                    unfinished_src = torch.gather(processed_unpad_x, dim=0, index=unfinished_indices.view(-1, 1).expand(-1, hidden_dim)) 
                    
                    updates[batch_idx] = torch.scatter(
                        x[batch_idx],
                        dim=0,
                        index=unfinished_indices_in_total.view(-1,1).expand(-1,hidden_dim),
                        src=unfinished_src.to(x.dtype)  
                    )
            x = updates
        if explore is not None:
            self._eo_dense_finish(explore, exit_h, x_in, final_x, router_weights, top_expert_indices,
                                  attention_mask, position_embeddings)
                
        balancing_loss = None
        balancing_ratio = None
        router_z_loss = None
        
        if self.training and not self.cfg.mor.rand_router:
            if self.eo_loss_per_microbatch and kwargs.get("num_items_in_batch", None) is not None:
                raise RuntimeError("training.loss_per_microbatch, but the forward received num_items_in_batch: the "
                                   "router's terms would be scaled per token while the LM loss is per micro-batch")
            if self.cfg.mor.token.balancing == "loss":
                P_i = torch.sum(router_probs, dim=(0,1)) / (bs * seq_len)
                balancing_ratio = torch.bincount(top_expert_indices.view(-1), minlength=self.num_recursion) / (bs * seq_len)
                if self.eo_balancing_scope == "update":
                    # P0 M8: the update's load (every position of every micro-batch, padding included, as the bincount)
                    cnt = self.eo_update_counts
                    if cnt is None:
                        raise RuntimeError("mor.token.balancing_scope update: this training forward has no update counts "
                                           "(eo_update_counts); the term never falls back to the micro-batch's own")
                    cnt = cnt.to(top_expert_indices.device)
                    f_i = self.num_recursion * (cnt / int(cnt.sum()))
                else:
                    f_i = self.num_recursion * balancing_ratio
                if self.eo_loss_per_microbatch:
                    balancing_loss = sum(P_i * f_i)
                else:
                    balancing_loss = sum(P_i * f_i) / (kwargs["num_items_in_batch"] / bs / seq_len)
                
            elif self.cfg.mor.token.balancing in ("loss_free", "compute"):
                # "compute" (EO, B1): no balancing loss; the price on the soft depth is added by the trainer
                balancing_loss = None
                balancing_ratio = torch.bincount(top_expert_indices.view(-1), minlength=self.num_recursion) / (bs * seq_len)
                
            if "z_loss" in self.cfg.mor and self.cfg.mor.z_loss:   
                router_z_loss = torch.logsumexp(router_weights, dim=-1)
                router_z_loss = torch.square(router_z_loss)
                if self.eo_loss_per_microbatch:
                    router_z_loss = router_z_loss.mean()
                else:
                    router_z_loss = router_z_loss.mean() / (kwargs["num_items_in_batch"] / bs / seq_len)
            
        return MoRLayerOutputWithPast(
            hidden_state=final_x,
            attention_weights=outputs[1:],
            selected_tokens=None,
            token_expert_indices=top_expert_indices.detach(),
            sampling_loss=None,
            sampling_acc=None,
            sampling_topk_acc=None,
            uniformity=None,
            dead_token_seq=None,
            balancing_loss=balancing_loss if self.training else None,
            balancing_ratio=balancing_ratio if self.training else None,
            router_z_loss=router_z_loss if self.training else None,
        )