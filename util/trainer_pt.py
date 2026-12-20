import os
import math
import time
import glob
import pickle
import shutil
import warnings
import functools
import contextlib
from packaging import version
from typing import Dict, Union, Any, Optional

import torch
from torch import nn 
import torch.distributed as dist
from transformers import Trainer 
from transformers.trainer import _is_peft_model, _get_fsdp_ckpt_kwargs
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.training_args import OptimizerNames, ParallelMode
from transformers.trainer_utils import TrainOutput, SaveStrategy, speed_metrics
from transformers.trainer_pt_utils import get_model_param_count, reissue_pt_warnings
from transformers.optimization import get_scheduler
from transformers.utils import (
    is_torch_xla_available,
    is_sagemaker_mp_enabled,
    is_apex_available,
    is_accelerate_available,
    is_torch_hpu_available,
    is_torch_mlu_available,
    is_torch_mps_available,
    is_torch_musa_available,
    is_torch_npu_available,
    is_torch_xla_available,
    is_torch_xpu_available,
    logging,
)
from transformers.trainer_callback import (
    ExportableState,
    TrainerState,
)
from transformers.debug_utils import DebugOption
from transformers.integrations.deepspeed import deepspeed_init, deepspeed_load_checkpoint, is_deepspeed_available
from transformers.integrations.tpu import tpu_spmd_dataloader
from transformers.modeling_utils import PreTrainedModel, load_sharded_checkpoint, unwrap_model
if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp
    from smdistributed.modelparallel import __version__ as SMP_VERSION
    from transformers.trainer_pt_utils import smp_forward_backward
    IS_SAGEMAKER_MP_POST_1_10 = version.parse(SMP_VERSION) >= version.parse("1.10")
else:
    IS_SAGEMAKER_MP_POST_1_10 = False
if is_apex_available():
    from apex import amp
if is_accelerate_available():
    from accelerate import Accelerator, skip_first_batches
    from accelerate.utils import DistributedType, load_fsdp_optimizer
    if is_deepspeed_available():
        from accelerate.utils import DeepSpeedSchedulerWrapper
    
from util.losses import DISTILL_LOSSES
from util.misc import get_iterator
from util.callback import MoRCallbackHandler, MorSaveCallback
from lm_dataset.modality_registry import get_id_to_modality

TRAINER_STATE_NAME = "trainer_state.json"

logger = logging.get_logger(__name__)


class PerModalityLossMixin:
    """Per-modality cross-entropy logging, shared by BOTH arms (Phase 3 Step 5).

    ⚠ WHY THIS EXISTS. Per-modality loss used to live inside MoRTrainer, and
    `pretrain.py` builds MoRTrainer only when `mor.enable` is true. So the
    recursion-OFF arm produced no per-modality loss at all -- the exact
    quantity the two-arm comparison is about. Step 1 then added evaluation to
    MoRTrainer only, reproducing the same asymmetry on the eval axis, which is
    the axis the Plan 1 / Plan 2 call is read off. Both halves are fixed by
    putting the logic here and mixing it into both trainers.

    ⚠ `modality_ids` reaches compute_loss only because
    `remove_unused_columns=False`. With HF's default the collator strips it and
    every per-modality number silently disappears -- no warning, no error.

    Train and eval accumulators are kept SEPARATE rather than reset-and-shared:
    an eval runs in the middle of a logging interval, so folding eval batches
    into `loss_<modality>` would quietly corrupt the training curve.
    """

    def _get_train_sampler(self, train_dataset=None):
        """A dataset that orders its own epochs (the temporal stage's micro-batches) is read in index
        order. HF's shuffled sampler is replayed in epoch 0's order after a mid-epoch resume on one
        process: accelerate's skip_first_batches loader resets it (eo/data/temporal_dataset.py)."""
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if getattr(dataset, "orders_itself", False):
            return torch.utils.data.SequentialSampler(dataset)
        return super()._get_train_sampler(train_dataset)

    def init_per_modality(self, cfg):
        """Call from __init__ AFTER super().__init__ (needs self.args.device).

        The registry is selected from cfg, NOT imported at module scope. It used
        to be CLEVR's unconditionally, which on an EO run mislabelled every
        modality (DEM -> 'caption') and dropped LULC and Coords entirely, since
        CLEVR has only 5 ids. These numbers feed Phase 5.
        """
        self.id_to_modality = get_id_to_modality(cfg)
        dev = self.args.device
        self.modality_tr_loss = {n: torch.tensor(0.0).to(dev) for n in self.id_to_modality.values()}
        self.modality_tr_count = {n: torch.tensor(0.0).to(dev) for n in self.id_to_modality.values()}
        self.modality_ev_loss = {n: torch.tensor(0.0).to(dev) for n in self.id_to_modality.values()}
        self.modality_ev_count = {n: torch.tensor(0.0).to(dev) for n in self.id_to_modality.values()}

    def _per_modality_ce(self, outputs, labels, modality_ids) -> Dict[str, torch.Tensor]:
        """Logging-only per-modality CE, attributed via modality_ids."""
        per_modality_loss: Dict[str, torch.Tensor] = {}
        if modality_ids is None or labels is None:
            return per_modality_loss
        with torch.no_grad():
            logits = outputs.logits if isinstance(outputs, dict) else outputs[1]
            # Causal LM shift: predict token t+1 from position t.
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            shift_modality_ids = modality_ids[:, 1:]
            flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
            flat_labels = shift_labels.reshape(-1)
            flat_mids = shift_modality_ids.reshape(-1)
            flat_valid = flat_labels.ne(-100)
            for mid, name in self.id_to_modality.items():
                mask = flat_valid & flat_mids.eq(mid)
                if mask.any():
                    per_modality_loss[name] = torch.nn.functional.cross_entropy(
                        flat_logits[mask], flat_labels[mask], reduction="mean"
                    )
        return per_modality_loss

    def _accumulate_per_modality(self, per_modality_loss, *, evaluating: bool):
        tot = self.modality_ev_loss if evaluating else self.modality_tr_loss
        cnt = self.modality_ev_count if evaluating else self.modality_tr_count
        for name, ce in per_modality_loss.items():
            tot[name] = tot[name] + ce.to(tot[name].device)
            cnt[name] = cnt[name] + 1

    def log(self, logs, start_time=None):
        """Drain the TRAIN accumulators into a training log line.

        ⚠ Guarded on a training log. `log` is also called for eval metrics, and
        draining there would attribute a partial interval's training batches to
        an eval line and reset the counters mid-interval.

        This replaces the drain that used to sit inline in MoRTrainer's
        `_maybe_log_save_evaluate`, immediately before its own `self.log(...)`
        call -- so it runs at exactly the same moment and produces exactly the
        same values, while now also covering the non-MoR arm.
        """
        if isinstance(logs, dict) and "loss" in logs and not any(
            k.startswith("eval_") for k in logs
        ):
            for name in list(self.modality_tr_loss.keys()):
                tot = self._nested_gather(self.modality_tr_loss[name]).sum().item()
                cnt = self._nested_gather(self.modality_tr_count[name]).sum().item()
                # ⚠ zero_(), not `x -= x`: nan - nan is nan, so one non-finite batch
                #   (an fp16 overflow, a skipped step) used to stick for the rest of
                #   the run. B10cL lost every per-modality curve to it (2026-10-28).
                self.modality_tr_loss[name].zero_()
                self.modality_tr_count[name].zero_()
                if cnt > 0:
                    logs[f"loss_{name}"] = round(tot / cnt, 4)
        return super().log(logs, start_time)

    def evaluate(self, *args, **kwargs):
        """Teacher-forced evaluation, with per-modality eval loss (D3.2/D3.6).

        ⚠ `prediction_loss_only=True` is required on this path -- eval logits
        are (B, 1048, 87556) and gathering them across the eval set needs
        hundreds of GB -- so the per-modality CE has to be accumulated inside
        compute_loss, where the logits still exist, and folded in here.

        ⚠ A DICT OF EVAL SETS (the temporal stage's `single` and `temporal`). HF's evaluate calls
        self.evaluate once per set, with metric_key_prefix "eval_<name>", and each of those calls
        logs its own per-modality CE. The outer call must add nothing: its accumulators hold the
        LAST set's values, which it would log again as plain `eval_loss_<modality>` (A1 finding 12).
        """
        if getattr(self, "_dt", None) is not None:     # B1 Step 8: each evaluation draws the table's depths from batch 0
            self._dt["eval_idx"] = -1
        named = kwargs.get("eval_dataset", args[0] if args else None)
        if isinstance(getattr(self, "eval_dataset", None) if named is None else named, dict):
            return super().evaluate(*args, **kwargs)

        for name in self.modality_ev_loss:                # zero_(): see log()
            self.modality_ev_loss[name].zero_()
            self.modality_ev_count[name].zero_()

        metrics = super().evaluate(*args, **kwargs)

        prefix = kwargs.get("metric_key_prefix", "eval")
        extra = {}
        for name in list(self.modality_ev_loss.keys()):
            tot = self._nested_gather(self.modality_ev_loss[name]).sum().item()
            cnt = self._nested_gather(self.modality_ev_count[name]).sum().item()
            if cnt > 0:
                extra[f"{prefix}_loss_{name}"] = round(tot / cnt, 4)
        if extra and isinstance(metrics, dict):
            metrics.update(extra)
            self.log(extra)
        return metrics


class EOTrainer(PerModalityLossMixin, Trainer):
    """The NON-MoR arm's trainer: a stock Trainer that also logs per-modality loss.

    ⚠ This class exists so the two arms' logs are indistinguishable except for
    the routing metrics. Without it arm B logs `loss` and `eval_loss` and
    nothing per modality, and the comparison the whole phase exists to make is
    read off quantities only one arm produces.

    It deliberately does NOT reimplement the loss: `super().compute_loss` does
    exactly what the stock Trainer does, and the per-modality CE is computed
    from the outputs afterwards, under no_grad. Arm B's training is therefore
    unchanged by this class -- only its logging.
    """

    def __init__(self, *args, cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.init_per_modality(cfg)
        # Paper C Thread 1 (2026-12-06): `training.loss_per_microbatch` gives each micro-batch of an update one weight.
        # With model_accepts_loss_kwargs False, HF passes no num_items_in_batch to the model, whose loss is then the
        # micro-batch's mean over its labelled tokens, and training_step divides it by the accumulation steps. HF's
        # default weighs every labelled token of the update alike. Absent or false: HF's default, as before.
        self.loss_per_microbatch = bool(((cfg.get("training") or {}) if cfg is not None else {})
                                        .get("loss_per_microbatch", False))
        if self.loss_per_microbatch:
            if self.compute_loss_func is not None:
                raise ValueError("training.loss_per_microbatch with a compute_loss_func: HF would not divide by "
                                 "the accumulation steps")
            self.model_accepts_loss_kwargs = False
        from eo.train.stream_losses import StreamLosses
        self._streams = StreamLosses.from_cfg(cfg, self.args.device)    # Thread 1's per-stream training loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # ⚠ Pop modality_ids before the forward. The model tolerates it today
        # only because LlamaForCausalLM.forward takes **kwargs and silently
        # ignores unknown keys -- which is luck, not a contract.
        modality_ids = inputs.pop("modality_ids", None)
        labels = inputs.get("labels", None)
        stream = None
        if self._streams is not None and not return_outputs:
            stream = self._streams.classifier.classify(inputs["input_ids"])

        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        self._accumulate_per_modality(
            self._per_modality_ce(outputs, labels, modality_ids), evaluating=return_outputs
        )
        if stream is not None:
            self._streams.add(stream, self._streams.microbatch_mean(
                loss, labels, None if self.loss_per_microbatch else num_items_in_batch))
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        """The per-stream drain (eo/train/stream_losses.py), on training log lines only, as the per-modality one."""
        if self._streams is not None and isinstance(logs, dict) and "loss" in logs and not any(
                k.startswith("eval_") for k in logs):
            logs.update(self._streams.drain(self._nested_gather))
        return super().log(logs, start_time)


class MoRTrainer(PerModalityLossMixin, Trainer):
    def __init__(self, *args, cfg=None, **kwargs):
        # MoR task mixture (P0 M3, 2026-12-07; docs plan mor_task_mixture): `training.loss_per_microbatch` on a MoR run.
        # Until then refused here, because the router's balancing and z terms divide by num_items_in_batch, which a
        # per-micro-batch loss withholds. The token-choice layer now leaves both terms unscaled under that key (its
        # eo_loss_per_microbatch, read from the same cfg), the model receives no num_items_in_batch, and training_step
        # divides each micro-batch's total by the accumulation steps: each micro-batch weighs (mean CE + 0.1 B + 0.001 Z)/M.
        # Expert-choice, the compute target and a compute_loss_func stay refused.
        self.loss_per_microbatch = bool(cfg is not None and (cfg.get("training") or {}).get("loss_per_microbatch", False))
        if self.loss_per_microbatch:
            problems = []
            if cfg.mor.get("type") != "token":
                problems.append(f"mor.type {cfg.mor.get('type')!r} (token-choice only)")
            # router-dense (2026-12-15): the compute target too. Its term is price * the micro-batch's body soft mean,
            # divided by the accumulation steps with the rest (model_accepts_loss_kwargs is False below, so _ct_term
            # does not divide again): each micro-batch weighs (mean CE + price * soft + ...) / M, as the balancing term.
            if cfg.mor.token.get("balancing") not in ("loss", "compute") and not cfg.mor.get("rand_router", False):
                problems.append(f"mor.token.balancing {cfg.mor.token.get('balancing')!r} (loss or compute only)")
            if kwargs.get("compute_loss_func", None) is not None:
                problems.append("a compute_loss_func (HF would not divide by the accumulation steps)")
            if problems:
                raise ValueError("training.loss_per_microbatch on a MoR run: " + "; ".join(problems))
        super().__init__(*args, **kwargs)
        if self.loss_per_microbatch:
            self.model_accepts_loss_kwargs = False
            layers = [m for m in self.model.modules() if getattr(m, "mor_type", None) == "token"]
            if not layers or not all(getattr(m, "eo_loss_per_microbatch", False) for m in layers):
                raise ValueError("training.loss_per_microbatch: the model's MoR layer was not built with it "
                                 "(its balancing and z terms would keep the per-token scaling)")
        from eo.train.stream_losses import StreamLosses
        self._streams = StreamLosses.from_cfg(cfg, self.args.device)    # Thread 1's per-stream training loss
        self.sam_tr_loss = torch.tensor(0.0).to(self.args.device)  # for logging sampling_loss from MoR
        self.sam_tr_acc = torch.tensor(0.0).to(self.args.device)  # for logging sampling_acc from MoR
        self.sam_tr_topk_acc = torch.tensor(0.0).to(self.args.device)  # for logging sampling_topk_acc from MoR
        self.bal_tr_loss = torch.tensor(0.0).to(self.args.device)  # for logging balancing_loss from MoR
        self.bal_tr_ratio = torch.tensor([0.0] * cfg.recursive.num_recursion).to(self.args.device)  # for logging balancing_ratio from MoR
        self.bal_tr_entropy = torch.tensor(0.0).to(self.args.device)  # for logging balancing_entropy from MoR
        self.router_z_loss = torch.tensor(0.0).to(self.args.device)  # for logging router_z_loss from MoR
        # Per-modality CE accumulators (logging-only; main loss is unchanged).
        # Steps where a modality is absent don't contribute, so we track a count too.
        #
        # The registry is selected from cfg, NOT imported at module scope. It used
        # to be CLEVR's unconditionally, which on an EO run mislabelled every
        # modality (DEM -> 'caption') and dropped LULC and Coords entirely, since
        # CLEVR has only 5 ids. These numbers feed Phase 5, so the mislabelling
        # would have been read as a result. See lm_dataset/modality_registry.py.
        self.init_per_modality(cfg)      # shared with EOTrainer, see the mixin
        self.cfg = cfg
        self._eo_depth_setup()
        self._ct_setup()
        self._dt_setup()
        self._mx_prepass_setup()
        self._dense_setup()
        self._honest_setup()

    def log(self, logs, start_time=None):
        """The per-stream drain (eo/train/stream_losses.py) on training log lines, as EOTrainer's (MoR task mixture)."""
        if getattr(self, "_streams", None) is not None and isinstance(logs, dict) and "loss" in logs and not any(
                k.startswith("eval_") for k in logs):
            logs.update(self._streams.drain(self._nested_gather))
        return super().log(logs, start_time)

    # ---- EO: per-update depth shares by modality (wave 1, 2026-11-11; Paper B plan, B1) ----------------------
    # B0 found that a learned router's allocation at one checkpoint is one draw (a tied modality swings whole
    # between two depths every 3-4 updates), so criteria 1-2 are read on time means. This writes, at EVERY update,
    # how many positions of the training batch took each depth, per class, to <output_dir>/depth_shares.jsonl,
    # with no extra forward pass. The classes are B0's label frame (eo/routing/telemetry.capture_router): position
    # t counts under the modality of the token it predicts (t + 1) when that is a body token, under "delim" when t
    # is a real token whose label is a BO/EO (or the padding after the last EO), under "pad" on padding; the last
    # position predicts nothing and is not counted. The MoR layer counts its own top-1 decision under no_grad, so
    # training is unchanged (gate W31). EO single-date token-choice runs only; CLEVR runs are untouched. A resume
    # appends: a reader keeps the last line of each step.
    _EO_DEPTH_FILE = "depth_shares.jsonl"

    def _eo_depth_setup(self):
        self._eo_depth = None
        cfg = self.cfg
        if (cfg.get("dataset") == "thread1_mix" and cfg.mor.get("enable", False)
                and cfg.mor.get("type") == "token"):
            # MoR task mixture (P0 M2, 2026-12-07): the same counts per (stream, class), the class key and the stream
            # eo/routing/mx_classes.py's (label frame; stream read from each micro-batch's content). The layer counts
            # n_streams x n_classes combined classes (stream-major); the line's "counts" is that flat list, and the
            # header names "streams" and "stream_classes" so a reader reshapes it (n_streams, n_classes, Nr).
            from eo.routing import mx_classes as MX
            layers = [m for m in self.model.modules() if getattr(m, "mor_type", None) == "token"]
            if len(layers) != 1:
                raise ValueError(f"per-update depth shares need one token-choice MoR layer, found {len(layers)}")
            self._eo_depth = {
                "layer": layers[0],
                "classes": [f"{s}/{c}" for s in MX.STREAMS for c in MX.CLASSES],
                "streams": list(MX.STREAMS), "stream_classes": list(MX.CLASSES),
                "mix": MX.MixKey(int(cfg.model_config.vocab_size)),
                "n_rec": int(cfg.recursive.num_recursion), "acc": None, "soft": None, "started": False,
                "delim": None, "pad": None,
            }
            return
        if not (cfg.get("dataset") == "terramesh_multimodal" and cfg.mor.get("enable", False)
                and cfg.mor.get("type") == "token"):
            return
        layers = [m for m in self.model.modules() if getattr(m, "mor_type", None) == "token"]
        ids = sorted(self.id_to_modality)
        if len(layers) != 1 or not ids or ids != list(range(1, len(ids) + 1)):
            raise ValueError(f"per-update depth shares need one token-choice MoR layer and modality ids 1..n: "
                             f"found {len(layers)} layer(s) and ids {ids}")
        n = len(ids)
        self._eo_depth = {
            "layer": layers[0],
            "classes": ["none"] + [self.id_to_modality[i] for i in ids] + ["delim", "pad"],
            "n_rec": int(cfg.recursive.num_recursion),
            "acc": None,
            "soft": None,       # B1: per-class sums of the router's soft expected depth (learned routers only)
            "started": False,
        }
        self._eo_depth["delim"], self._eo_depth["pad"] = n + 1, n + 2

    def _eo_position_class(self, modality_ids, attention_mask):
        """(bs, L) class of each position in B0's label frame; -1 at the last position."""
        d = self._eo_depth
        lab = modality_ids[:, 1:]
        real = attention_mask[:, :-1].bool()
        cls = torch.full_like(modality_ids, -1)
        cls[:, :-1] = torch.where(lab > 0, lab, torch.where(real, torch.full_like(lab, d["delim"]),
                                                            torch.full_like(lab, d["pad"])))
        return cls

    def _eo_depth_flush(self):
        """Write one line for the update that just ended (called once per update, from _maybe_log_save_evaluate,
        and again at an epoch's end).

        ⚠ B1 (2026-11-15): an epoch whose length is not a whole number of updates (val: 330.75) ends on a partial
        accumulation chunk that takes no optimizer step; HF folds its gradients into the next epoch's first update
        (CLAUDE.md, Resume). Its counts fold the same way: no line is written while the global step has not moved
        since the last one, so they go into the next update's line. Seen in B1's first smoke, where the epoch-end call
        wrote a second line for step 1654 (48 micro-batches) and a reader keeping the last line per step lost the real
        update. The train split never ends an epoch within a run, so its files are unchanged."""
        d = self._eo_depth
        if d is None or d["acc"] is None:
            return
        if d.get("last_step") == int(self.state.global_step):
            return
        d["last_step"] = int(self.state.global_step)      # on every rank, before the gather, so all ranks agree
        acc, d["acc"] = d["acc"], None
        soft, d["soft"] = d["soft"], None
        if self.args.world_size > 1:
            acc = self._nested_gather(acc.unsqueeze(0)).sum(0)
            if soft is not None:
                soft = self._nested_gather(soft.unsqueeze(0)).sum(0)
        if not self.is_world_process_zero():
            return
        import json as _json
        ct = getattr(self, "_ct", None)
        path = os.path.join(self.args.output_dir, self._EO_DEPTH_FILE)
        os.makedirs(self.args.output_dir, exist_ok=True)
        with open(path, "a") as f:
            if not d["started"]:
                hdr = {
                    "classes": d["classes"], "num_recursion": d["n_rec"], "depth": "passes 1..num_recursion",
                    "frame": "label_mod: position t counted under the class of the token it predicts (t+1); "
                             "delim = a real token predicting BO/EO or padding; pad = padding; last position not counted",
                    "start_global_step": int(self.state.global_step) - 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if d.get("mix") is not None:
                    hdr["streams"], hdr["stream_classes"] = d["streams"], d["stream_classes"]
                    hdr["frame"] += ("; MoR task mixture (eo/routing/mx_classes.py): classes are stream/class, stream-major, "
                                     "reshape counts to (len(streams), len(stream_classes), num_recursion)")
                    if getattr(self, "_mx", None) is not None:
                        hdr["balancing_scope"] = "update: f_i from the update's router-only pre-pass (P0 M8); "\
                                                 "prepass_mismatch = positions whose forward top-1 differed from it"
                if soft is not None:
                    hdr["soft"] = ("per class, the sum over its counted positions of the router's soft expected depth "
                                   "sum_d d*p_d; divide by the class's counts for its mean (B1, 2026-11-15)")
                if ct is not None:
                    hdr["compute_target"] = dict(ct["block"], rule="eo/train/compute_target.py: ct.price = the price the "
                                                 "update trained under, ct.soft_mean and ct.hard_mean = its body positions' "
                                                 "soft and top-1 means, ct.measure = the one the controller read, "
                                                 "ct.in_band = its gap was inside the deadband, ct.next = the price after it, "
                                                 "ct.entropy = its body positions' mean router entropy in nats, priced "
                                                 "at ct.confidence (B1 Step 7b, 2026-11-17)")
                if getattr(self, "_dense", None) is not None:
                    hdr["dense"] = dict(self._dense["block"], rule=(
                        "eo/routing/dense_exits.py, per update over its explored positions: n; ce[d] = mean CE at exit "
                        "d+1; ce_routed at the routed depth; ce_best = mean min_d; marginal = the router's loss "
                        "-log sum_d pi_d p_d; marginal_uniform = the same at pi uniform; pi = mean router probabilities; "
                        "routed = top-1 shares; check = max |realised CE - exit CE at the routed depth| (<= 64 a forward); "
                        "by_class[class index] = [explored n, the exits' CE SUMS (d = 1..Nr), routed counts (d = 1..Nr), "
                        "the CE SUM at the routed depth]"))
                if getattr(self, "_honest", None) is not None:
                    hdr["honest"] = dict(self._honest["block"], rule=(
                        "eo/routing/honest_exits.py, per update: counts[class][depth] = the positions drawn to a uniform "
                        "depth (included in `counts`; the router's own table is counts - honest.counts), n = their "
                        "number, active = whether the update drew (update <= until and rate > 0); left out of the dense "
                        "exploration, the price's soft term and the controller's hard mean"))
                f.write(_json.dumps({"header": hdr}) + "\n")
                d["started"] = True
            row = {"step": int(self.state.global_step), "counts": acc.tolist()}
            rt = d.pop("row_trigger", None)     # router-attn: mor.token.row_index batch (see the training forward)
            if rt is not None:
                row["row_trigger"] = rt
            if soft is not None:
                row["soft"] = [round(float(v), 4) for v in soft.tolist()]
            if ct is not None and ct["last"] is not None:
                row["ct"] = ct["last"]
                ct["last"] = None
            dense_row = self._dense_flush()
            if dense_row is not None:
                row["dense"] = dense_row
            honest_row = self._honest_flush()
            if honest_row is not None:
                row["honest"] = honest_row
            mx = getattr(self, "_mx", None)
            if mx is not None and mx["last"] is not None:      # P0 M8: the update's pre-pass, checked
                row.update(mx["last"])
                mx["last"] = None
            f.write(_json.dumps(row) + "\n")

    # ---- EO: the update-level balancing load (MoR task mixture, P0 M8, 2026-12-07) -----------------------------------
    # mor.token.balancing_scope "update": before an update's micro-batches train, a router-only pass over all of them
    # (embedding, layer 0, the router; no gradient; stopped at the router as eo/routing/telemetry.capture_router does)
    # counts the top-1 depth of every position, padding included as the layer's own bincount does. The MoR layer then
    # takes its balancing f_i from that count (eo_update_counts) with each micro-batch's own mean probabilities, and
    # compares its own top-1 with the pre-pass's position by position (eo_expect_top1 -> eo_top1_mismatch). The update's
    # mismatch total goes into its depth_shares.jsonl line ("prepass_mismatch"); above MX_MISMATCH_MAX of the update's
    # positions the run stops, since the count would then not be the forwards' load. One process only. Gate MX8.
    MX_MISMATCH_MAX = 1e-3

    def _mx_prepass_setup(self):
        self._mx = None
        cfg = self.cfg
        scope = str(cfg.mor.token.get("balancing_scope", "micro_batch") or "micro_batch")
        if scope == "micro_batch":
            return
        if scope != "update":
            raise ValueError(f"mor.token.balancing_scope {scope!r}: micro_batch or update")
        if self.args.world_size > 1:
            raise ValueError("mor.token.balancing_scope update is gated on one process only")
        layers = [m for m in self.model.modules() if getattr(m, "mor_type", None) == "token" and hasattr(m, "mor_router")]
        if len(layers) != 1:
            raise ValueError(f"mor.token.balancing_scope update needs one learned token-choice router, found {len(layers)}")
        tok = cfg.mor.token
        if tok.get("router_func", "softmax") != "softmax" or tok.get("balancing") != "loss" or float(cfg.mor.get("temp", 1.0)) != 1.0:
            raise ValueError("mor.token.balancing_scope update mirrors softmax routing at temp 1 with balancing: loss")
        if int(tok.get("bal_warmup_step", 0) or 0) > 0:
            raise ValueError("mor.token.balancing_scope update with bal_warmup_step > 0")
        self._mx = {"layer": layers[0], "queue": [], "mismatch": 0, "positions": 0, "last": None}

    def _mx_prepass(self, model, batch_samples, n_skip: int):
        """Count the update's top-1 load before its forwards (see above). `n_skip`: micro-batches HF will skip (resume)."""
        mx = self._mx
        layer = mx["layer"]
        n_skip = int(max(n_skip, 0))
        if n_skip >= len(batch_samples):
            return
        if n_skip:
            raise RuntimeError(f"balancing_scope update: a resume that skips {n_skip} of an update's {len(batch_samples)} "
                               "micro-batches (checkpoints are whole updates)")
        if mx["queue"]:
            raise RuntimeError(f"balancing_scope update: {len(mx['queue'])} pre-pass top-1s left from the last update")
        import torch.nn.functional as F
        from eo.routing.telemetry import _RouterDone
        alpha = float(layer.cfg.mor.token.get("alpha", 1.0))
        cap = {}

        def hook(_m, _inputs, w):
            probs = F.softmax(w, dim=-1) * alpha
            cap["d"] = torch.topk(probs, 1, dim=-1, sorted=False).indices.squeeze(-1)
            raise _RouterDone

        handle = layer.mor_router.register_forward_hook(hook)
        step0 = layer.training_step
        counts = None
        try:
            with torch.no_grad():
                for inputs in batch_samples:
                    inp = {k: v for k, v in self._prepare_inputs(dict(inputs)).items()
                           if k not in ("modality_ids", "labels")}
                    cap.clear()
                    try:
                        with self.compute_loss_context_manager():
                            model(**inp)
                    except _RouterDone:
                        pass
                    if "d" not in cap:
                        raise RuntimeError("balancing_scope update: the pre-pass never reached the router")
                    d = cap["d"]
                    mx["queue"].append(d)
                    c = torch.bincount(d.reshape(-1), minlength=layer.num_recursion)
                    counts = c if counts is None else counts + c
        finally:
            handle.remove()
            layer.training_step = step0
        layer.eo_update_counts = counts
        mx["positions"] = int(counts.sum())
        mx["mismatch_t"] = None

    def _mx_before_forward(self):
        mx = self._mx
        if not mx["queue"]:
            raise RuntimeError("balancing_scope update: a training forward with no pre-pass top-1 left for it")
        mx["layer"].eo_expect_top1 = mx["queue"].pop(0)
        mx["layer"].eo_top1_mismatch = None

    def _mx_after_forward(self):
        mx, layer = self._mx, self._mx["layer"]
        layer.eo_expect_top1 = None
        m, layer.eo_top1_mismatch = layer.eo_top1_mismatch, None
        if m is None:
            raise RuntimeError("balancing_scope update: the MoR layer compared no top-1 on a training forward")
        mx["mismatch_t"] = m if mx.get("mismatch_t") is None else mx["mismatch_t"] + m

    def _mx_end_update(self):
        """After an update's optimizer step: its mismatch total, checked, and the counts cleared."""
        mx = self._mx
        if mx is None or mx["layer"].eo_update_counts is None:
            return
        if mx["queue"]:
            raise RuntimeError(f"balancing_scope update: {len(mx['queue'])} pre-pass top-1s never met their forward")
        mism = int(mx["mismatch_t"]) if mx.get("mismatch_t") is not None else 0
        mx["last"] = {"prepass_mismatch": mism, "prepass_positions": mx["positions"],
                      "update_counts": mx["layer"].eo_update_counts.tolist()}
        mx["layer"].eo_update_counts = None
        mx["mismatch_t"] = None
        if mism > self.MX_MISMATCH_MAX * max(mx["positions"], 1):
            raise RuntimeError(f"balancing_scope update: the forwards' top-1 differed from the pre-pass at {mism} of "
                               f"{mx['positions']} positions (> {self.MX_MISMATCH_MAX:.0e}): the load is not the forwards'")

    # ---- EO: training under a fixed depth table (B1 Step 8, 2026-11-18; eo/train/depth_table.py) ---------------------
    # mor.token.depth_table: the MoR layer takes each position's depth from a per-modality table in place of the random
    # router's draw. On EVERY forward, training and evaluation, it needs the slot of the token each position predicts
    # and the draw's seed; _dt_forward hands them over and clears them after. Training forwards draw from (seed, "train",
    # global step, micro-batch, rank), so a resume repeats them; evaluation forwards from (seed, "eval", batch index,
    # rank), the index restarting at every evaluate(), so every evaluation draws the same depths. Gate W37.
    def _dt_setup(self):
        from eo.train import depth_table as DT
        self._dt = None
        table = DT.read_block(self.cfg)
        if table is None:
            return
        problems = DT.config_problems(self.cfg, n_gpus=self.args.world_size)
        layers = [m for m in self.model.modules() if getattr(m, "eo_table", None) is not None]
        if len(layers) != 1:
            problems.append(f"one MoR layer holding the table (found {len(layers)})")
        if problems:
            raise ValueError("depth table: " + "; ".join(problems))
        self._dt = {"layer": layers[0], "table": table, "seed": table["seed"], "rank": int(self.args.process_index),
                    "step": None, "micro": -1, "eval_idx": -1}

    def _dt_forward(self, model, inputs, modality_ids, train_forward: bool):
        """model(**inputs), with the depth table's per-forward key and seed handed to the MoR layer when there is one."""
        dt = getattr(self, "_dt", None)
        if dt is None:
            return model(**inputs)
        from eo.train import depth_table as DT
        if modality_ids is None:
            raise RuntimeError("depth table: a forward without modality_ids has no slot key")
        if train_forward:
            gs = int(self.state.global_step)
            if dt["step"] != gs:
                dt["step"], dt["micro"] = gs, -1
            dt["micro"] += 1
            seed = DT.draw_seed(dt["seed"], "train", gs, dt["micro"], dt["rank"])
        else:
            dt["eval_idx"] += 1
            seed = DT.draw_seed(dt["seed"], "eval", dt["eval_idx"], dt["rank"])
        layer = dt["layer"]
        layer.eo_table_slot, layer.eo_table_seed = DT.slot_key_for(dt["table"], inputs, modality_ids), seed
        try:
            return model(**inputs)
        finally:
            layer.eo_table_slot = layer.eo_table_seed = None

    # ---- EO: the compute target (Paper B intervention 1; B1, 2026-11-15) ----------------------------------------------
    # mor.token.balancing "compute" (eo/train/compute_target.py): no balancing loss; each micro-batch's loss gains
    # price * (its body positions' soft mean depth) / accumulation steps, so an update trains under price * m; after the
    # optimizer step the controller moves in proportion to the update's gap from the target (compute_target.step), read
    # on the soft mean or, with `measure: hard` (B1 Step 6, 2026-11-16), on the update's top-1 body mean, with a
    # deadband. The soft depth is the MoR layer's eo_soft_depth, on the classes the depth shares hand it, and the top-1
    # counts are the depth shares' own. The controller is written to
    # <checkpoint>/compute_target.json at every save (_save_rng_state) and read back on a resume, which is refused
    # without it (_ct_load). Gate W34 in eo/scripts/verify_phase3.py.
    def _ct_setup(self):
        from eo.train import compute_target as CT
        self._ct = None
        block = CT.read_block(self.cfg)
        if block is None:
            return
        problems = CT.config_problems(self.cfg, n_gpus=self.args.world_size)
        if getattr(self, "_eo_depth", None) is None:
            problems.append("the per-position classes of the per-update depth shares (EO single-date token-choice runs)")
        if problems:
            raise ValueError("compute target: " + "; ".join(problems))
        self._ct = {"block": block, "state": CT.initial_state(block), "sum": None, "cnt": None, "term": None,
                    "conf_term": None, "ent_sum": None, "ent_cnt": None, "last": None, "log": [0.0, 0.0, 0, 0.0]}
        if self._eo_depth.get("mix") is not None:
            # router-dense (2026-12-15): the mixture's body classes (compute_target.body_classes), for the layer's priced
            # soft depth and the controller's hard mean; the single-date cell keeps the layer's own rule (None)
            body = CT.body_classes(self._eo_depth["classes"])
            self._ct["body"] = body
            self._eo_depth["layer"].eo_body_classes = torch.tensor(body, dtype=torch.bool)

    def _ct_term(self):
        """This micro-batch's priced term: price * its body positions' soft mean / accumulation steps, plus, with
        `confidence` > 0 (B1 Step 7b, 2026-11-17), confidence * their mean router entropy / accumulation steps."""
        from eo.train import compute_target as CT
        ct = self._ct
        term, ct["term"] = ct["term"], None
        conf_term, ct["conf_term"] = ct["conf_term"], None
        if term is None:
            raise RuntimeError("compute target: no soft depth from this micro-batch's forward")
        # The LM loss of a micro-batch is already its share of the update (num_items_in_batch) when the model takes
        # loss kwargs, and training_step divides total_loss by the accumulation steps itself when it does not.
        div = self.args.gradient_accumulation_steps if self.model_accepts_loss_kwargs else 1
        out = CT.price(ct["block"], ct["state"]) * term / div
        conf = float(ct["block"]["confidence"])
        if conf > 0:
            if conf_term is None or not conf_term.requires_grad:
                raise RuntimeError("compute target: confidence > 0 but this micro-batch left no entropy with its graph")
            out = out + conf * conf_term / div
        return out

    def _ct_update(self, skipped: bool):
        """After an optimizer step: the update's soft and hard body means over all its micro-batches, and the
        controller's step on the one its block measures (B1 Step 6, 2026-11-16: `measure` soft or hard; the hard mean
        comes from the per-class top-1 counts this update accumulated for the depth shares, which are flushed after
        this call). A step the grad scaler skipped moves nothing, so the controller does not move either (no wind-up)."""
        from eo.train import compute_target as CT
        ct = self._ct
        if ct["sum"] is None:
            raise RuntimeError("compute target: an update ended with no soft depth accumulated")
        acc = self._eo_depth["acc"]
        if acc is None:
            raise RuntimeError("compute target: an update ended with no depth counts accumulated")
        m_soft = float(ct["sum"] / ct["cnt"])
        hn = getattr(self, "_honest", None)
        if hn is not None and hn["acc"] is not None:
            # honest exits (6.1.4, HX6): the controller reads the router-routed positions only
            acc = acc - hn["acc"].to(acc.device)
        m_hard = CT.hard_body_mean(acc, ct.get("body"))
        m_ent = float(ct["ent_sum"] / ct["ent_cnt"]) if ct["ent_sum"] is not None else float("nan")
        blk = ct["block"]
        m = m_hard if blk["measure"] == "hard" else m_soft
        used = CT.price(blk, ct["state"])
        if not skipped:
            ct["state"] = CT.step(blk, ct["state"], m)
        ct["last"] = {"price": used, "soft_mean": m_soft, "hard_mean": m_hard, "measure": blk["measure"],
                      "in_band": CT.gap(blk, m) == 0.0, "next": CT.price(blk, ct["state"]), "skipped": bool(skipped),
                      "entropy": round(m_ent, 6), "confidence": float(blk["confidence"])}
        ct["sum"] = ct["cnt"] = ct["ent_sum"] = ct["ent_cnt"] = None
        ct["log"][0] += m_soft
        ct["log"][1] += m_hard
        ct["log"][2] += 1
        ct["log"][3] += m_ent

    # ---- EO: router-dense (MoR router inputs, 2026-12-15; eo/routing/dense_exits.py) ---------------------------------
    # mor.token.dense: on each training forward a random share of the positions with a target runs every pass (the MoR
    # layer keeps the other positions' states those of the plain forward), every exit is scored through the last layer,
    # the norm and the head, and the router learns from the exact marginal -log sum_d pi_d p_d(y) with p_d held fixed.
    # The term is added to the micro-batch's loss at `coeff` beside its mean CE (training_step); per update, the
    # explored positions' exit CEs, the marginal and a realised-vs-exit check go into the depth-shares line ("dense").
    def _dense_setup(self):
        from eo.routing import dense_exits as DE
        self._dense = None
        block = DE.read_block(self.cfg)
        if block is None:
            return
        problems = []
        if getattr(self, "_eo_depth", None) is None:
            problems.append("the per-update depth shares (an EO token-choice run)")
        if getattr(self, "_ct", None) is None:
            problems.append("the compute target (mor.token.balancing compute)")
        if getattr(self, "_mx", None) is not None:
            problems.append("balancing_scope micro_batch (no pre-pass)")
        if int(self.args.world_size) != 1:
            problems.append("one process")
        if problems:
            raise ValueError("router-dense: needs " + "; ".join(problems))
        self._dense = {"block": block, "layer": self._eo_depth["layer"], "rank": int(self.args.process_index),
                       "step": None, "micro": -1, "term": None, "acc": None}

    def _dense_before(self, labels):
        """Before a training forward: this forward's explored positions, handed to the MoR layer."""
        from eo.routing import dense_exits as DE
        dn = self._dense
        if labels is None:
            raise RuntimeError("router-dense: a training forward without labels")
        gs = int(self.state.global_step)
        if dn["step"] != gs:
            dn["step"], dn["micro"] = gs, -1
        dn["micro"] += 1
        seed = DE.draw_seed(dn["block"]["seed"], "train", gs, dn["micro"], dn["rank"])
        explore = DE.explore_mask(labels, dn["block"]["rate"], seed)
        hn = getattr(self, "_honest", None)
        if hn is not None and hn["mask"] is not None:
            explore = explore & ~hn["mask"].to(explore.device)     # honest exits: drawn positions are not explored
        dn["layer"].eo_dense_explore = explore
        dn["cls"] = dn["layer"].eo_position_class       # the depth shares' class key, for the per-class statistics

    def _dense_after(self, model, outputs, labels):
        """After it: the exits scored, the router's term kept for training_step, the update's statistics accumulated."""
        from eo.routing import dense_exits as DE
        dn = self._dense
        layer = dn["layer"]
        ctx, layer.eo_dense_out, layer.eo_dense_explore = layer.eo_dense_out, None, None
        if ctx is None:
            raise RuntimeError("router-dense: the MoR layer left no exits on a training forward")
        # mor.token.row_index batch (read_block requires it). Read, not cleared (mor-warmup, 2026-12-20): the training
        # forward clears it after this call and logs it as the depth-shares line's top-level row_trigger too
        trig = layer.eo_row_trigger
        if trig is None:
            raise RuntimeError("router-dense: the MoR layer reported no row-index trigger (mor.token.row_index batch)")
        res = DE.score(self.accelerator.unwrap_model(model), ctx, labels)
        dn["term"] = res["loss"]
        with torch.no_grad():
            logp, per, top = res["logp"], res["per"].detach(), ctx["top"]
            n, D = logp.shape
            ce = -logp.double()
            pi = torch.softmax(ctx["logits"].detach().float(), dim=-1).double()
            unif = -(torch.logsumexp(logp.double(), dim=-1) - math.log(D))
            ar = torch.arange(n, device=logp.device)
            # the realised forward's own CE at (up to) 64 explored positions against their exit at the routed depth
            k = min(n, 64)
            if k:
                lg = outputs.logits[ctx["rows"][:k], ctx["cols"][:k]].float()
                real = -torch.log_softmax(lg, dim=-1).gather(-1, labels[ctx["rows"][:k], ctx["cols"][:k] + 1].view(-1, 1)).squeeze(-1)
                chk = float((real.double() - ce[ar[:k], top[:k]]).abs().max())
            else:
                chk = 0.0
            row = torch.cat([torch.tensor([float(n)], dtype=torch.float64, device=ce.device), ce.sum(0),
                             ce[ar, top].sum().view(1), ce.min(-1).values.sum().view(1), per.double().sum().view(1),
                             unif.sum().view(1), pi.sum(0),
                             torch.bincount(top, minlength=D).double()]).cpu()
            # per class (the depth shares' key): explored count, the exits' CE sums, the routed depths' counts
            cls, dn["cls"] = dn.get("cls"), None
            if cls is None:
                raise RuntimeError("router-dense: no position classes on a training forward")
            ce_c = cls.to(logp.device)[ctx["rows"], ctx["cols"]].clamp(min=0)
            nc = int(self._eo_depth["layer"].eo_n_classes or len(self._eo_depth["classes"]))
            byc = torch.zeros((nc, 2 + 2 * D), dtype=torch.float64, device=logp.device)
            byc[:, 0].index_add_(0, ce_c, torch.ones(n, dtype=torch.float64, device=logp.device))
            byc[:, 1:1 + D].index_add_(0, ce_c, ce)
            byc[:, 1 + D:1 + 2 * D].index_add_(0, ce_c, torch.nn.functional.one_hot(top, D).double())
            byc[:, 1 + 2 * D].index_add_(0, ce_c, ce[ar, top])
            byc = byc.cpu()
            if dn["acc"] is None:
                dn["acc"] = {"sum": row, "check": chk, "by_class": byc, "micro": 0, "row_trigger": 0}
            else:
                dn["acc"]["sum"] += row
                dn["acc"]["by_class"] += byc
                dn["acc"]["check"] = max(dn["acc"]["check"], chk)
            # micro-batches of the update, and those where upstream's packed-row indexing would have read another row's
            # depths (a row empty in a deeper pass ahead of a non-empty one; model/mor_model/token_choice_router.py)
            dn["acc"]["micro"] += 1
            dn["acc"]["row_trigger"] += int(bool(trig))

    def _dense_term(self):
        dn = self._dense
        term, dn["term"] = dn["term"], None
        if term is None:
            raise RuntimeError("router-dense: no marginal from this micro-batch's forward")
        return dn["block"]["coeff"] * term

    def _dense_flush(self):
        """The update's statistics for the depth-shares line, or None."""
        dn = getattr(self, "_dense", None)
        if dn is None or dn["acc"] is None:
            return None
        a, dn["acc"] = dn["acc"], None
        v = a["sum"].tolist()
        n = v[0]
        D = (len(v) - 5) // 3
        if not n > 0:
            return {"n": 0, "check": a["check"], "micro": a["micro"], "row_trigger": a["row_trigger"]}
        r = lambda x: round(x / n, 6)
        return {"n": int(n), "ce": [r(x) for x in v[1:1 + D]], "ce_routed": r(v[1 + D]), "ce_best": r(v[2 + D]),
                "marginal": r(v[3 + D]), "marginal_uniform": r(v[4 + D]), "pi": [r(x) for x in v[5 + D:5 + 2 * D]],
                "routed": [r(x) for x in v[5 + 2 * D:5 + 3 * D]], "check": round(a["check"], 6),
                "micro": a["micro"], "row_trigger": a["row_trigger"],
                "by_class": {str(i): [int(b[0])] + [round(x, 4) for x in b[1:1 + D]] + [int(x) for x in b[1 + D:1 + 2 * D]]
                             + [round(b[1 + 2 * D], 4)] for i, b in enumerate(a["by_class"].tolist()) if b[0] > 0}}

    # ---- EO: honest exits (Paper C plan 6.1.4, 2026-12-20; eo/routing/honest_exits.py) ----------------------------
    # mor.token.honest: on each training forward up to `until` a seeded share of the body positions runs at a depth
    # drawn uniformly, whatever the router says; they are left out of the dense exploration, the price's soft term (the
    # MoR layer) and the controller's hard mean (_ct_update). Per update their counts go into the depth-shares line.
    def _honest_setup(self):
        from eo.routing import honest_exits as HE
        self._honest = None
        block = HE.read_block(self.cfg)
        if block is None:
            return
        problems = []
        if getattr(self, "_dense", None) is None:
            problems.append("router-dense's exploration (mor.token.dense)")
        ct = getattr(self, "_ct", None)
        if ct is None or ct.get("body") is None:
            problems.append("the compute target on the mixture's body classes")
        if int(self.args.world_size) != 1:
            problems.append("one process")
        if problems:
            raise ValueError("honest exits: needs " + "; ".join(problems))
        layer = self._eo_depth["layer"]
        self._honest = {"block": block, "layer": layer, "rank": int(self.args.process_index), "step": None,
                        "micro": -1, "mask": None, "acc": None, "n": 0, "active": None,
                        "body": torch.tensor(ct["body"], dtype=torch.bool), "D": int(layer.num_recursion)}

    def _honest_before(self):
        """Before a training forward (after its position classes are set): this forward's drawn positions."""
        from eo.routing import honest_exits as HE
        hn = self._honest
        layer = hn["layer"]
        gs = int(self.state.global_step)
        if hn["step"] != gs:
            hn["step"], hn["micro"] = gs, -1
        hn["micro"] += 1
        act = HE.active(hn["block"], gs + 1)
        if hn["active"] is not None and hn["active"] != act and hn["acc"] is not None:
            raise RuntimeError("honest exits: an update both drew and did not")
        hn["active"] = act
        hn["mask"] = None
        layer.eo_honest = None
        if not act:
            return
        cls = layer.eo_position_class
        if cls is None:
            raise RuntimeError("honest exits: no position classes on a training forward")
        seed = HE.draw_seed(hn["block"]["seed"], "train", gs, hn["micro"], hn["rank"])
        mask, dep = HE.draw(cls, hn["body"], hn["block"]["rate"], seed, hn["D"])
        hn["mask"], hn["dep"], hn["cls"] = mask, dep, cls
        layer.eo_honest = (mask, dep)

    def _honest_after(self):
        """After it: the drawn positions' counts by class and depth, accumulated for the update."""
        from eo.routing import honest_exits as HE
        hn = self._honest
        hn["layer"].eo_honest = None
        nc = int(hn["layer"].eo_n_classes)
        if hn["mask"] is None:
            c = torch.zeros((nc, hn["D"]), dtype=torch.long)
        else:
            c = HE.counts(hn["cls"], hn["mask"], hn["dep"], nc, hn["D"]).cpu()
        hn["mask"] = hn["dep"] = hn["cls"] = None
        hn["acc"] = c if hn["acc"] is None else hn["acc"] + c

    def _honest_flush(self):
        """The update's honest-exit counts for the depth-shares line, or None."""
        hn = getattr(self, "_honest", None)
        if hn is None or hn["acc"] is None:
            return None
        a, hn["acc"] = hn["acc"], None
        act, hn["active"] = hn["active"], None
        return {"counts": a.tolist(), "n": int(a.sum()), "active": bool(act)}

    def _ct_load(self, checkpoint):
        """On a resume: the controller saved with the checkpoint, refused if absent or under other settings. A
        checkpoint that carries one is a compute-target run's, and a run without the compute target may not resume it."""
        if checkpoint is None:
            return
        from eo.train import compute_target as CT
        ct = getattr(self, "_ct", None)
        if ct is None:
            if os.path.isfile(os.path.join(checkpoint, CT.FILE)):
                raise RuntimeError(f"{checkpoint} carries {CT.FILE}: it is a compute-target run's checkpoint, and "
                                   f"this run has no compute target")
            return
        ct["state"] = CT.read_state(checkpoint, ct["block"])
        logger.info(f"compute target: controller restored from {checkpoint}: {ct['state']}, "
                    f"next price {CT.price(ct['block'], ct['state']):.6g}")

    def _save_rng_state(self, output_dir):
        super()._save_rng_state(output_dir)
        ct = getattr(self, "_ct", None)
        if ct is not None and self.args.should_save:
            from eo.train import compute_target as CT
            CT.write_state(output_dir, ct["block"], ct["state"], self.state.global_step, origin="MoRTrainer save")
        dt = getattr(self, "_dt", None)
        if dt is not None and self.args.should_save:    # B1 Step 8: the table this checkpoint was trained under
            from eo.train import depth_table as DT
            DT.write_record(output_dir, dt["table"], self.state.global_step, origin="MoRTrainer save")

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() if (n in decay_parameters and "mlp_router" not in n and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in opt_model.named_parameters() if (n not in decay_parameters and "mlp_router" not in n and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            # Overwrite `params` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for GaLore optimizer.
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")

            # Overwrite `model` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for LOMO optimizer.
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")

            # For layer-wise dummy optimizers we overwrite optimizer_grouped_parameters with `optimizer_dict`
            # to avoid arguments conflicts.
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped / 2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped / 2**20}M params")

        if is_sagemaker_mp_enabled():
            self.optimizer = smp.DistributedOptimizer(self.optimizer)

        return self.optimizer
        
    def create_sampling_optimizer_and_scheduler(self, num_training_steps):
        self.create_sampling_optimizer()
        if IS_SAGEMAKER_MP_POST_1_10 and smp.state.cfg.fp16:
            # If smp >= 1.10 and fp16 is enabled, we unwrap the optimizer
            optimizer = self.sam_optimizer.optimizer
        else:
            optimizer = self.sam_optimizer
        self.create_sampling_scheduler(num_training_steps=num_training_steps, optimizer=optimizer)
        
    def create_sampling_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model

        if not hasattr(self, "sam_optimizer"):
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() if ("mlp_router" in n and p.requires_grad)],
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.learning_rate * 10.0,
                },
            ]

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            # Overwrite `params` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for GaLore optimizer.
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")

            # Overwrite `model` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for LOMO optimizer.
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")

            # For layer-wise dummy optimizers we overwrite optimizer_grouped_parameters with `optimizer_dict`
            # to avoid arguments conflicts.
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.sam_optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped / 2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped / 2**20}M params")

        if is_sagemaker_mp_enabled():
            self.sam_optimizer = smp.DistributedOptimizer(self.sam_optimizer)
            
        self.sam_optimizer = self.accelerator.prepare_optimizer(self.sam_optimizer)
        return self.sam_optimizer
    
    def create_sampling_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        if not hasattr(self, "sam_lr_scheduler"):
            self.sam_lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                optimizer=self.sam_optimizer if optimizer is None else optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
                scheduler_specific_kwargs=self.args.lr_scheduler_kwargs,
            )
        self.sam_lr_scheduler = self.accelerator.prepare_scheduler(self.sam_lr_scheduler)
        return self.sam_lr_scheduler
    
    def _load_sam_optimizer_and_sam_scheduler(self, checkpoint):
        """If optimizer and scheduler states exist, load them."""
        if checkpoint is None:
            return

        if self.is_deepspeed_enabled:
            # deepspeed loads optimizer/lr_scheduler together with the model in deepspeed_init
            if not isinstance(self.sam_lr_scheduler, DeepSpeedSchedulerWrapper):
                with warnings.catch_warnings(record=True) as caught_warnings:
                    self.sam_lr_scheduler.load_state_dict(
                        torch.load(os.path.join(checkpoint, "sam_lr_scheduler.pt"), weights_only=True)
                    )
                reissue_pt_warnings(caught_warnings)
            return

        checkpoint_file_exists = (
            glob.glob(os.path.join(checkpoint, "sam_optimizer.pt") + "_*")
            if is_sagemaker_mp_enabled()
            else (
                os.path.isfile(os.path.join(checkpoint, "sam_optimizer.pt"))
                or os.path.isfile(os.path.join(checkpoint, "sam_optimizer.bin"))
                or (
                    os.path.isdir(checkpoint)
                    and any(
                        "sam_optimizer.bin".split(".")[0] in folder_name
                        for folder_name in os.listdir(checkpoint)
                        if os.path.isdir(os.path.join(checkpoint, folder_name))
                    )
                )
            )
        )
        checkpoint_file_exists = (
            glob.glob(os.path.join(checkpoint, f"rank*-of-{self.args.world_size}-sam_optimizer.pt"))
            if self.is_fsdp_xla_v1_enabled
            else checkpoint_file_exists
        )
        if checkpoint_file_exists and os.path.isfile(os.path.join(checkpoint, "sam_lr_scheduler.pt")):
            # Load in optimizer and scheduler states
            if is_torch_xla_available():
                # On TPU we have to take some extra precautions to properly load the states on the right device.
                if self.is_fsdp_xla_v1_enabled:
                    optimizer_state = torch.load(
                        os.path.join(
                            checkpoint, f"rank{self.args.process_index}-of-{self.args.world_size}-sam_optimizer.pt"
                        ),
                        map_location="cpu",
                        weights_only=True,
                    )
                    # We only need `optimizer` when resuming from checkpoint
                    optimizer_state = optimizer_state["optimizer"]
                else:
                    optimizer_state = torch.load(
                        os.path.join(checkpoint, "sam_optimizer.pt"), map_location="cpu", weights_only=True
                    )
                with warnings.catch_warnings(record=True) as caught_warnings:
                    lr_scheduler_state = torch.load(
                        os.path.join(checkpoint, "sam_lr_scheduler.pt"), map_location="cpu", weights_only=True
                    )
                reissue_pt_warnings(caught_warnings)

                xm.send_cpu_data_to_device(optimizer_state, self.args.device)
                xm.send_cpu_data_to_device(lr_scheduler_state, self.args.device)

                self.sam_optimizer.load_state_dict(optimizer_state)
                self.sam_lr_scheduler.load_state_dict(lr_scheduler_state)
            else:
                if is_sagemaker_mp_enabled():
                    if os.path.isfile(os.path.join(checkpoint, "user_content.pt")):
                        # Optimizer checkpoint was saved with smp >= 1.10
                        def opt_load_hook(mod, opt):
                            opt.load_state_dict(smp.load(os.path.join(checkpoint, "sam_optimizer.pt"), partial=True))

                    else:
                        # Optimizer checkpoint was saved with smp < 1.10
                        def opt_load_hook(mod, opt):
                            if IS_SAGEMAKER_MP_POST_1_10:
                                opt.load_state_dict(
                                    smp.load(os.path.join(checkpoint, "sam_optimizer.pt"), partial=True, back_compat=True)
                                )
                            else:
                                opt.load_state_dict(smp.load(os.path.join(checkpoint, "sam_optimizer.pt"), partial=True))

                    self.model_wrapped.register_post_step_hook(opt_load_hook)
                else:
                    # We use the CPU when training on one GPU to avoid OOM for GPU RAM when training big models.
                    # In distributed training however, we load directly on each GPU and risk the GPU OOM as it's more
                    # likely to get OOM on CPU (since we load num_gpu times the optimizer state
                    map_location = self.args.device if self.args.world_size > 1 else "cpu"
                    if self.is_fsdp_enabled:
                        load_fsdp_optimizer(
                            self.accelerator.state.fsdp_plugin,
                            self.accelerator,
                            self.sam_optimizer,
                            self.model,
                            checkpoint,
                            **_get_fsdp_ckpt_kwargs(),
                        )
                    else:
                        self.sam_optimizer.load_state_dict(
                            torch.load(
                                os.path.join(checkpoint, "sam_optimizer.pt"), map_location=map_location, weights_only=True
                            )
                        )
                with warnings.catch_warnings(record=True) as caught_warnings:
                    self.sam_lr_scheduler.load_state_dict(
                        torch.load(os.path.join(checkpoint, "sam_lr_scheduler.pt"), weights_only=True)
                    )
                reissue_pt_warnings(caught_warnings)
    
    def _load_training_step(self, checkpoint):
        if checkpoint is None:
            return
        
        if os.path.isfile(os.path.join(checkpoint, "training_step.pickle")):
            with open(os.path.join(checkpoint, "training_step.pickle"), 'rb') as f:
                training_step = pickle.load(f)
                
            for layer_idx in range(len(self.model.model.layers)):
                if hasattr(self.model.model.layers[layer_idx], "training_step"):
                    self.model.model.layers[layer_idx].training_step = training_step
    
    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        self.accelerator.free_memory()
        self._train_batch_size = batch_size
        if self.args.auto_find_batch_size:
            if self.state.train_batch_size != self._train_batch_size:
                from accelerate.utils import release_memory

                (self.model_wrapped,) = release_memory(self.model_wrapped)
                self.model_wrapped = self.model

                # Check for DeepSpeed *after* the initial pass and modify the config
                if self.is_deepspeed_enabled:
                    # Temporarily unset `self.args.train_batch_size`
                    original_bs = self.args.per_device_train_batch_size
                    self.args.per_device_train_batch_size = self._train_batch_size // max(1, self.args.n_gpu)
                    self.propagate_args_to_deepspeed(True)
                    self.args.per_device_train_batch_size = original_bs
            self.state.train_batch_size = self._train_batch_size
        logger.debug(f"Currently training with a batch size of: {self._train_batch_size}")
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()
        if self.is_fsdp_xla_v2_enabled:
            train_dataloader = tpu_spmd_dataloader(train_dataloader)

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = self._train_batch_size * args.gradient_accumulation_steps * args.world_size
        (
            num_train_epochs,
            num_update_steps_per_epoch,
            num_examples,
            num_train_samples,
            epoch_based,
            len_dataloader,
            max_steps,
        ) = self.set_initial_training_values(args, train_dataloader, total_train_batch_size)

        num_train_tokens = None
        if self.args.include_tokens_per_second:
            num_train_tokens = self.num_tokens(train_dataloader, None if epoch_based else max_steps)
            # If going by epochs, multiply tokens linearly
            if len_dataloader is not None and epoch_based:
                num_train_tokens *= args.num_train_epochs
            # Otherwise since its steps, we just multiply by grad accum
            else:
                num_train_tokens *= args.gradient_accumulation_steps

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                # nn.DataParallel(model) replicates the model, creating new variables and module
                # references registered here no longer work on other gpus, breaking the module
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torchrun or torch.distributed.launch (deprecated))."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = is_sagemaker_mp_enabled() or self.is_fsdp_xla_enabled or self.is_fsdp_enabled

        # We need to reset the scheduler, as its parameters may be different on subsequent calls
        if self._created_lr_scheduler:
            self.lr_scheduler = None
            self._created_lr_scheduler = False

        if self.is_deepspeed_enabled:
            self.optimizer, self.lr_scheduler = deepspeed_init(self, num_training_steps=max_steps)

        if not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)
            if self.cfg.mor.type == "expert":
                if self.cfg.mor.expert.sampling == "aux_router":
                    self.create_sampling_optimizer_and_scheduler(num_training_steps=max_steps)
                else:
                    self.sam_optimizer, self.sam_lr_scheduler = None, None
                self.mor_callback_handler = MoRCallbackHandler([MorSaveCallback(self.cfg.save_steps)], self.model, self.processing_class, self.optimizer, self.lr_scheduler, self.sam_optimizer, self.sam_lr_scheduler)
                
        self.state = TrainerState(
            stateful_callbacks=[
                cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
            ]
        )
        self.state.is_hyper_param_search = trial is not None
        self.state.train_batch_size = self._train_batch_size

        # Compute absolute values for logging, eval, and save if given as ratio
        self.state.compute_steps(args, max_steps)

        # Activate gradient checkpointing if needed
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs)

        model = self._wrap_model(self.model_wrapped)

        # as the model is wrapped, don't use `accelerator.prepare`
        # this is for unhandled cases such as
        # FSDP-XLA, SageMaker MP/DP, DataParallel, IPEX
        use_accelerator_prepare = True if model is self.model else False

        if use_accelerator_prepare and self.is_fsdp_enabled:
            # In case of auto_find_batch_size=True
            # Remove FSDP wrapping from sub-models.
            self.model = unwrap_model(self.model, recursive=True)

        if delay_optimizer_creation:
            if use_accelerator_prepare:
                # configure fsdp plugin for qlora if any
                self._fsdp_qlora_plugin_updates()
                if self.accelerator.mixed_precision != "fp8":
                    self.model = self.accelerator.prepare(self.model)
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # prepare using `accelerator` prepare
        if use_accelerator_prepare:
            self.model.train()
            if hasattr(self.lr_scheduler, "step"):
                if self.use_apex:
                    model = self.accelerator.prepare(self.model)
                else:
                    model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)
            else:
                # to handle cases wherein we pass "DummyScheduler" such as when it is specified in DeepSpeed config.
                model, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
                    self.model, self.optimizer, self.lr_scheduler
                )
        elif self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            # In this case we are in DDP + LOMO, which should be supported
            self.optimizer = self.accelerator.prepare(self.optimizer)

        if self.is_fsdp_enabled:
            self.model = self.model_wrapped = model

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model:
            self.model_wrapped = model

        # backward compatibility
        if self.is_deepspeed_enabled:
            self.deepspeed = self.model_wrapped

        # ckpt loading
        if resume_from_checkpoint is not None:
            if self.is_deepspeed_enabled:
                deepspeed_load_checkpoint(
                    self.model_wrapped, resume_from_checkpoint, load_module_strict=not _is_peft_model(self.model)
                )
            elif is_sagemaker_mp_enabled() or self.is_fsdp_enabled:
                self._load_from_checkpoint(resume_from_checkpoint, self.model_wrapped)

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(resume_from_checkpoint)
        self._load_scaler(resume_from_checkpoint)
        self._load_training_step(resume_from_checkpoint)
        self._ct_load(resume_from_checkpoint)       # EO compute target (B1): its controller, or a refusal
        if self.cfg.mor.type == "expert":
            if self.cfg.mor.expert.sampling == "aux_router":
                self._load_sam_optimizer_and_sam_scheduler(resume_from_checkpoint)
            
        # important: at this point:
        # self.model         is the Transformers Model
        # self.model_wrapped is DDP(Transformers Model), Deepspeed(Transformers Model),
        # FSDP(Transformers Model), Dynamo Optimized Module(Transformers Model) etc.

        # Train!
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples:,}")
        logger.info(f"  Num Epochs = {num_train_epochs:,}")
        logger.info(f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size:,}")
        if self.args.per_device_train_batch_size != self._train_batch_size:
            logger.info(f"  Training with DataParallel so batch size has been adjusted to: {self._train_batch_size:,}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size:,}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps:,}")
        logger.info(f"  Number of trainable parameters = {get_model_param_count(model, trainable_only=True):,}")

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Check if continuing training from a checkpoint
        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            self.compare_trainer_and_checkpoint_args(self.args, self.state)
            self._load_callback_state()
            epochs_trained = int(self.state.global_step // num_update_steps_per_epoch)
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first"
                    f" {steps_trained_in_current_epoch} batches in the first epoch."
                )

        # Update the references
        for attr in ("model", "optimizer", "lr_scheduler"):
            setattr(self.callback_handler, attr, getattr(self, attr))
        self.callback_handler.train_dataloader = train_dataloader

        self.state.init_training_references(self, max_steps, num_train_epochs, trial)

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()
        grad_norm: Optional[float] = None
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        if args.eval_on_start:
            self._evaluate(trial, ignore_keys_for_eval, skip_scheduler=True)

        for epoch in range(epochs_trained, num_train_epochs):
            epoch_dataloader = train_dataloader
            if hasattr(epoch_dataloader, "set_epoch"):
                epoch_dataloader.set_epoch(epoch)

            # Reset the past mems state at the beginning of each epoch if necessary.
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_dataloader)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            rng_to_sync = False
            steps_skipped = 0
            if steps_trained_in_current_epoch > 0:
                epoch_dataloader = skip_first_batches(epoch_dataloader, steps_trained_in_current_epoch)
                steps_skipped = steps_trained_in_current_epoch
                steps_trained_in_current_epoch = 0
                rng_to_sync = True

            step = -1
            epoch_iterator = iter(epoch_dataloader)
            # We chunkify the epoch iterator into gradient accumulation steps `n` batches
            remainder = num_examples % args.gradient_accumulation_steps
            if remainder == 0:
                remainder = args.gradient_accumulation_steps
            update_step = -1
            total_updates = steps_in_epoch // args.gradient_accumulation_steps + 1
            if args.gradient_accumulation_steps == 1:
                total_updates -= 1
            for _ in range(total_updates):
                update_step += 1
                num_batches = args.gradient_accumulation_steps if update_step != (total_updates - 1) else remainder
                batch_samples, num_items_in_batch = self.get_batch_samples(epoch_iterator, num_batches, args.device)
                if getattr(self, "_mx", None) is not None:      # P0 M8: the update's load, before its forwards
                    self._mx_prepass(model, batch_samples, steps_trained_in_current_epoch)
                for i, inputs in enumerate(batch_samples):
                    step += 1
                    do_sync_step = (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
                    # Since we perform prefetching, we need to manually set sync_gradients
                    self.accelerator.gradient_state._set_sync_gradients(do_sync_step)

                    if self.args.include_num_input_tokens_seen:
                        main_input_name = getattr(self.model, "main_input_name", "input_ids")
                        if main_input_name not in inputs:
                            logger.warning(
                                "Tried to track the number of tokens seen, however the current model is "
                                "not configured properly to know what item is the input. To fix this, add "
                                "a `main_input_name` attribute to the model class you are using."
                            )
                        else:
                            input_tokens = inputs[main_input_name].numel()
                            input_tokens = torch.tensor(input_tokens, device=self.args.device, dtype=torch.int64)
                            self.state.num_input_tokens_seen += (
                                self.accelerator.gather(input_tokens).sum().cpu().item()
                            )
                    if rng_to_sync:
                        self._load_rng_state(resume_from_checkpoint)
                        rng_to_sync = False

                    # Skip past any already trained steps if resuming training
                    if steps_trained_in_current_epoch > 0:
                        steps_trained_in_current_epoch -= 1
                        if steps_trained_progress_bar is not None:
                            steps_trained_progress_bar.update(1)
                        if steps_trained_in_current_epoch == 0:
                            self._load_rng_state(resume_from_checkpoint)
                        continue
                    elif steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.close()
                        steps_trained_progress_bar = None

                    if step % args.gradient_accumulation_steps == 0:
                        self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                    # We explicitly want to avoid relying on `accelerator.accumulate` for generation training
                    context = (
                        functools.partial(self.accelerator.no_sync, model=model)
                        if i != len(batch_samples) - 1
                        and self.accelerator.distributed_type != DistributedType.DEEPSPEED
                        else contextlib.nullcontext
                    )
                    with context():
                        tr_loss_step = self.training_step(model, inputs, num_items_in_batch)

                    if (
                        args.logging_nan_inf_filter
                        and not is_torch_xla_available()
                        and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                    ):
                        # if loss is nan or inf simply add the average of previous logged losses
                        tr_loss = tr_loss + tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                    else:
                        if tr_loss.device != tr_loss_step.device:
                            raise ValueError(
                                f"Calculated loss must be on the original device: {tr_loss.device} but device in use is {tr_loss_step.device}"
                            )
                        tr_loss = tr_loss + tr_loss_step

                    self.current_flos += float(self.floating_point_ops(inputs))

                    if do_sync_step:
                        # Since we perform prefetching, we need to manually set sync_gradients to True
                        self.accelerator.gradient_state._set_sync_gradients(True)

                        # Gradient clipping
                        if args.max_grad_norm is not None and args.max_grad_norm > 0:
                            if is_sagemaker_mp_enabled() and args.fp16:
                                _grad_norm = self.optimizer.clip_master_grads(args.max_grad_norm)
                            elif self.use_apex:
                                # Revert to normal clipping otherwise, handling Apex or full precision
                                _grad_norm = nn.utils.clip_grad_norm_(
                                    amp.master_params(self.optimizer),
                                    args.max_grad_norm,
                                )
                            else:
                                # MoR clips in TWO groups -- the router separately from
                                # everything else.
                                #
                                # ⚠ One unscale, not two. accelerator.clip_grad_norm_
                                # calls unscale_gradients() internally, so two of them
                                # raise "unscale_() has already been called on this
                                # optimizer since the last update()" the moment a
                                # GradScaler exists -- which is to say, the moment fp16
                                # works. fp32 and bf16 never hit it because neither uses
                                # a scaler, so this sat here undetected until Phase 3
                                # Step 2. Unscale once, then clip each group directly.
                                # Without a scaler unscale_gradients() is a no-op and
                                # clip_grad_norm_ is what accelerator's wrapper would
                                # have called anyway, so fp32/bf16 are unchanged.
                                self.accelerator.unscale_gradients()

                                param_dict = {n : p for n, p in model.named_parameters() if 'mlp_router' not in n}
                                _grad_norm = nn.utils.clip_grad_norm_(
                                    get_iterator(param_dict),
                                    args.max_grad_norm,
                                )

                                param_dict = {n : p for n, p in model.named_parameters() if 'mlp_router' in n}
                                _ = nn.utils.clip_grad_norm_(
                                    get_iterator(param_dict),
                                    args.max_grad_norm,
                                )

                            if (
                                is_accelerate_available()
                                and self.accelerator.distributed_type == DistributedType.DEEPSPEED
                            ):
                                grad_norm = model.get_global_grad_norm()
                                # In some cases the grad norm may not return a float
                                if hasattr(grad_norm, "item"):
                                    grad_norm = grad_norm.item()
                            else:
                                grad_norm = _grad_norm

                        self.control = self.callback_handler.on_pre_optimizer_step(args, self.state, self.control)

                        self.optimizer.step()
                        if hasattr(self, "sam_optimizer") and self.sam_optimizer is not None:
                            self.sam_optimizer.step()

                        self.control = self.callback_handler.on_optimizer_step(args, self.state, self.control)

                        if not self.accelerator.optimizer_step_was_skipped:
                            # Delay optimizer scheduling until metrics are generated
                            if not isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                                self.lr_scheduler.step()
                                if hasattr(self, "sam_lr_scheduler") and self.sam_lr_scheduler is not None:
                                    self.sam_lr_scheduler.step()

                        if self.cfg.mor.type == "token":
                            self.bal_tr_ratio = self.bal_tr_ratio / self.args.gradient_accumulation_steps
                            
                            if self.cfg.mor.token.balancing == "loss_free":
                                with torch.no_grad():
                                    avg_expert_ratio = torch.mean(self.bal_tr_ratio).expand(self.bal_tr_ratio.numel())
                                    eps_i = avg_expert_ratio - self.bal_tr_ratio

                                    if self.cfg.recursive.sharing == "cycle":
                                        self.model.model.layers.router_bias.data += self.cfg.mor.token.u * torch.sign(eps_i)
                                    elif self.cfg.recursive.sharing == "middle_cycle":
                                        self.model.model.layers[1].router_bias.data += self.cfg.mor.token.u * torch.sign(eps_i)
                            elif getattr(self, "_ct", None) is not None:
                                # EO compute target (B1): the controller steps on this update's soft mean
                                self._ct_update(self.accelerator.optimizer_step_was_skipped)

                            self.bal_tr_entropy += -torch.sum(self.bal_tr_ratio * torch.log(self.bal_tr_ratio + 1e-10))
                            self.bal_tr_ratio -= self.bal_tr_ratio

                        model.zero_grad()
                        self.state.global_step += 1
                        self.state.epoch = epoch + (step + 1 + steps_skipped) / steps_in_epoch
                        self.control = self.callback_handler.on_step_end(args, self.state, self.control)
                        self._maybe_log_save_evaluate(
                            tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time
                        )
                        
                    else:
                        self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                    # PyTorch/XLA relies on the data loader to insert the mark_step for
                    # each step. Since we are breaking the loop early, we need to manually
                    # insert the mark_step here.
                    if self.control.should_epoch_stop or self.control.should_training_stop:
                        if is_torch_xla_available():
                            xm.mark_step()
                        break
                # We also need to break out of the nested loop
                if self.control.should_epoch_stop or self.control.should_training_stop:
                    if is_torch_xla_available():
                        xm.mark_step()
                    break
            if step < 0:
                logger.warning(
                    "There seems not to be a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time)

            if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
                if is_torch_xla_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        if args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sure the model has been saved by process 0.
            if is_torch_xla_available():
                xm.rendezvous("load_best_model_at_end")
            elif args.parallel_mode == ParallelMode.DISTRIBUTED:
                dist.barrier()
            elif is_sagemaker_mp_enabled():
                smp.barrier()

            self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        effective_global_step = max(self.state.global_step, 0.001)  # Avoid ZeroDivisionError
        train_loss = self._total_loss_scalar / effective_global_step

        metrics = speed_metrics(
            "train",
            start_time,
            num_samples=num_train_samples,
            num_steps=self.state.max_steps,
            num_tokens=num_train_tokens,
        )
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)

        self.log(metrics)

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint and process allowed to save.
        if self.args.should_save and self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if not os.path.samefile(checkpoint, self.state.best_model_checkpoint):
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint, ignore_errors=True)

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        # Wait for the checkpoint to be uploaded.
        self._finish_current_push()

        # After training we make sure to retrieve back the original forward pass method
        # for the embedding layer by removing the forward post hook.
        if self.neftune_noise_alpha is not None:
            self._deactivate_neftune(self.model)

        return TrainOutput(self.state.global_step, train_loss, metrics)
    
    def update_metric(self, metric, key=""):
        metric_step = metric.detach()
        # Retrieve the current value associated with the key.
        current_metric = getattr(self, key)
        
        if (
            self.args.logging_nan_inf_filter
            and not is_torch_xla_available()
            and (torch.isnan(metric_step.sum()) or torch.isinf(metric_step).sum())
        ):
            # if the metric is NaN or Inf, add the average of previous logged losses
            new_metric = current_metric + current_metric / (1 + self.state.global_step - self._globalstep_last_logged)
        else:
            if current_metric.device != metric_step.device:
                raise ValueError(
                    f"Calculated loss must be on the original device: {current_metric.device} but device in use is {metric_step.device}"
                )
            new_metric = current_metric + metric_step
        
        # Update the attribute using setattr.
        setattr(self, key, new_metric)
        
    def training_step(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], num_items_in_batch=None) -> torch.Tensor:
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()
        if hasattr(self, "sam_optimizer") and self.sam_optimizer is not None \
            and hasattr(self.sam_optimizer, "train") and callable(self.sam_optimizer.train):
                self.sam_optimizer.train()
            
        inputs = self._prepare_inputs(inputs)        

        if is_sagemaker_mp_enabled():
            loss_mb = smp_forward_backward(model, inputs, self.args.gradient_accumulation_steps)
            return loss_mb.reduce_mean().detach().to(self.args.device)
        
        with self.compute_loss_context_manager():
            loss, sampling_loss, sampling_acc, sampling_topk_acc, uniformity, dead_token_seq, balancing_loss, balancing_ratio, router_z_loss, per_modality_loss \
                = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            
        if self.cfg.mor.type == "expert":
            if self.cfg.mor.expert.sampling == "aux_loss":
                coeff = self.cfg.mor.expert.get("coeff", 0.01)
                total_loss = loss + coeff * sampling_loss
            elif self.cfg.mor.expert.sampling == "aux_router": 
                total_loss = loss
        elif self.cfg.mor.type == "token":
            if self.cfg.mor.token.balancing == "loss":
                coeff = self.cfg.mor.token.get("coeff", 0.01)
                total_loss = loss + coeff * balancing_loss
            elif self.cfg.mor.token.balancing == "loss_free":
                total_loss = loss
            elif self.cfg.mor.token.balancing == "compute":
                # EO compute target (B1, eo/train/compute_target.py): the price on the soft depth, no balancing loss
                total_loss = loss + self._ct_term()
            if getattr(self, "_dense", None) is not None:
                # router-dense (eo/routing/dense_exits.py): the router's marginal over the explored positions' exits
                total_loss = total_loss + self._dense_term()
        else:
            raise ValueError(f"Invalid MOR type: {self.cfg.mor.type}")
            
        if "z_loss" in self.cfg.mor and self.cfg.mor.z_loss:
            z_coeff = self.cfg.mor.get("z_coeff", 0.001)
            total_loss = total_loss + z_coeff * router_z_loss
            
        del inputs
        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            if is_torch_xpu_available():
                torch.xpu.empty_cache()
            elif is_torch_mlu_available():
                torch.mlu.empty_cache()
            elif is_torch_musa_available():
                torch.musa.empty_cache()
            elif is_torch_npu_available():
                torch.npu.empty_cache()
            elif is_torch_mps_available(min_version="2.0"):
                torch.mps.empty_cache()
            elif is_torch_hpu_available():
                logger.warning(
                    "`torch_empty_cache_steps` is set but HPU device/backend does not support empty_cache()."
                )
            else:
                torch.cuda.empty_cache()
        
        # Handle main loss optimization
        kwargs = {}
        
        # For LOMO optimizers you need to explicitly use the learning rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()
        
        # Backward pass for LM loss
        if self.args.n_gpu > 1:
            total_loss = total_loss.mean()  # mean() to average on multi-gpu parallel training
            
        if self.use_apex:
            with amp.scale_loss(total_loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()  # retain graph for aux loss
        else:
            # Normalize the loss for reporting
            if not self.model_accepts_loss_kwargs and self.compute_loss_func is None:
                total_loss = total_loss / self.args.gradient_accumulation_steps

            # Turning off loss scaling w.r.t. gradient accumulation when DeepSpeed is enabled
            # https://github.com/huggingface/transformers/pull/35808
            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs["scale_wrt_gas"] = False

            self.accelerator.backward(total_loss, **kwargs, retain_graph=True) # retain_graph
            
        if self.cfg.mor.type == "expert" and self.cfg.mor.expert.sampling == "aux_router":
            # Backward pass for auxiliary loss
            if self.args.n_gpu > 1:
                sampling_loss = sampling_loss.mean()
                
            # Backward pass for auxiliary loss
            if self.use_apex:
                with amp.scale_loss(sampling_loss, self.sam_optimizer) as scaled_sampling_loss:
                    scaled_sampling_loss.backward()
            else:
                # Normalize aux loss if needed
                if not self.model_accepts_loss_kwargs and self.compute_loss_func is None:
                    sampling_loss = sampling_loss / self.args.gradient_accumulation_steps
    
                self.accelerator.backward(sampling_loss, **kwargs)
            
        if self.cfg.mor.type == "expert":
            self.update_metric(sampling_loss, key="sam_tr_loss")
            self.update_metric(sampling_acc, key="sam_tr_acc")
            self.update_metric(sampling_topk_acc, key="sam_tr_topk_acc")
        
        # P0 (MoR task mixture): under loss_per_microbatch each micro-batch's router terms are unscaled, so their logs
        # take the update's mean, as the loss's (the cell's terms were already scaled by num_items_in_batch)
        _per_mb = self.args.gradient_accumulation_steps if getattr(self, "loss_per_microbatch", False) else 1
        if self.cfg.mor.type == "token":
            self.update_metric(balancing_loss if balancing_loss is None or _per_mb == 1 else balancing_loss / _per_mb,
                               key="bal_tr_loss")
            self.update_metric(balancing_ratio, key="bal_tr_ratio")
        
        self.update_metric(router_z_loss if router_z_loss is None or _per_mb == 1 else router_z_loss / _per_mb,
                           key="router_z_loss")

        self._accumulate_per_modality(per_modality_loss, evaluating=False)

        if getattr(self, "loss_per_microbatch", False):
            # P0 (MoR task mixture): the logged loss is the update's mean of micro-batch mean CEs, as EOTrainer's;
            # without this the log read 16x (the gradient was right: total_loss is divided above)
            return (loss / self.args.gradient_accumulation_steps).detach()
        return loss.detach()
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # How the loss is computed by Trainer. By default, all models return the loss in the first element.
        # Subclass and override for custom behavior.
        # Strip modality_ids before forward: the model doesn't accept it, we use it
        # only to compute logging-only per-modality CE from outputs.logits.
        modality_ids = inputs.pop("modality_ids", None)
        labels_for_per_modality = inputs.get("labels", None)
        if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        if self.model_accepts_loss_kwargs:
            loss_kwargs = {}
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            inputs = {**inputs, **loss_kwargs}

        # EO per-update depth shares: training forwards only (never an eval's), see _eo_depth_setup.
        eo_depth = self._eo_depth if (getattr(self, "_eo_depth", None) is not None and not return_outputs
                                      and model.training and modality_ids is not None) else None
        # MoR task mixture: the micro-batch's stream (per-stream losses, P0 M4) and, under balancing_scope update, the
        # pre-pass's top-1 for this forward (P0 M8). Training forwards only.
        train_fwd = bool(model.training and not return_outputs)
        stream = None
        if getattr(self, "_streams", None) is not None and train_fwd:
            stream = self._streams.classifier.classify(inputs["input_ids"])
        mx = getattr(self, "_mx", None) if train_fwd else None
        if mx is not None:
            self._mx_before_forward()
        if eo_depth is not None:
            layer = eo_depth["layer"]
            layer.eo_n_classes = len(eo_depth["classes"])
            if eo_depth.get("mix") is not None:
                _, layer.eo_position_class = eo_depth["mix"].stream_class(inputs["input_ids"], modality_ids,
                                                                          inputs["attention_mask"])
            else:
                layer.eo_position_class = self._eo_position_class(modality_ids, inputs["attention_mask"])
            layer.eo_depth_counts = layer.eo_soft_by_class = layer.eo_soft_depth = layer.eo_router_entropy = None
            dense = getattr(self, "_dense", None)
            honest = getattr(self, "_honest", None)
            if honest is not None:
                self._honest_before()       # before the exploration draw, which leaves the drawn positions out
            if dense is not None:
                self._dense_before(labels_for_per_modality)
            try:
                outputs = self._dt_forward(model, inputs, modality_ids, True)
            finally:
                layer.eo_position_class = None
                if dense is not None:
                    layer.eo_dense_explore = None
                if honest is not None:
                    layer.eo_honest = None
            if dense is not None:
                self._dense_after(model, outputs, labels_for_per_modality)
            if honest is not None:
                self._honest_after()
            if layer.eo_depth_counts is None:
                raise RuntimeError("the MoR layer counted no depths on a training forward")
            counts, layer.eo_depth_counts = layer.eo_depth_counts, None
            eo_depth["acc"] = counts if eo_depth["acc"] is None else eo_depth["acc"] + counts
            # router-attn (2026-12-15): under mor.token.row_index batch the layer flags a forward where upstream's
            # packed-row indexing would have misread; the update's line gets [flagged, micro-batches] as "row_trigger"
            rt, layer.eo_row_trigger = getattr(layer, "eo_row_trigger", None), None
            if rt is not None:
                eo_depth["row_trigger"] = [eo_depth.get("row_trigger", [0, 0])[0] + int(bool(rt)),
                                           eo_depth.get("row_trigger", [0, 0])[1] + 1]
            soft, layer.eo_soft_by_class = layer.eo_soft_by_class, None
            if soft is not None:
                eo_depth["soft"] = soft if eo_depth["soft"] is None else eo_depth["soft"] + soft
            ct = getattr(self, "_ct", None)
            if ct is not None:      # EO compute target (B1): this micro-batch's body soft depth, with its graph
                sd, layer.eo_soft_depth = layer.eo_soft_depth, None
                if sd is None:
                    raise RuntimeError("compute target: the MoR layer left no soft depth on a training forward")
                s, n = sd
                ct["term"] = s / n.clamp(min=1.0)
                ct["sum"] = s.detach().double() if ct["sum"] is None else ct["sum"] + s.detach().double()
                ct["cnt"] = n.detach().double() if ct["cnt"] is None else ct["cnt"] + n.detach().double()
                # B1 Step 7b: the body positions' router entropy, priced when confidence > 0, else only logged
                en, layer.eo_router_entropy = layer.eo_router_entropy, None
                if en is None:
                    raise RuntimeError("compute target: the MoR layer left no router entropy on a training forward")
                es, ec = en
                ct["conf_term"] = es / ec.clamp(min=1.0)
                ct["ent_sum"] = es.detach().double() if ct["ent_sum"] is None else ct["ent_sum"] + es.detach().double()
                ct["ent_cnt"] = ec.detach().double() if ct["ent_cnt"] is None else ct["ent_cnt"] + ec.detach().double()
        else:
            outputs = self._dt_forward(model, inputs, modality_ids,
                                       bool(model.training and not return_outputs))
        if mx is not None:
            self._mx_after_forward()

        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            if self.compute_loss_func is not None:
                loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        
        sampling_loss = outputs.sampling_loss if isinstance(outputs, dict) else outputs[-8]
        sampling_acc = outputs.sampling_acc if isinstance(outputs, dict) else outputs[-7]
        sampling_topk_acc = outputs.sampling_topk_acc if isinstance(outputs, dict) else outputs[-6]
        uniformity = outputs.uniformity if isinstance(outputs, dict) else outputs[-5]
        dead_token_seq = outputs.dead_token_seq if isinstance(outputs, dict) else outputs[-4]
        balancing_loss = outputs.balancing_loss if isinstance(outputs, dict) else outputs[-3]
        balancing_ratio = outputs.balancing_ratio if isinstance(outputs, dict) else outputs[-2]
        router_z_loss = outputs.router_z_loss if isinstance(outputs, dict) else outputs[-1]

        if (
            self.args.average_tokens_across_devices
            and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            and num_items_in_batch is not None
        ):
            loss *= self.accelerator.num_processes
            sampling_loss *= self.accelerator.num_processes
            balancing_loss *= self.accelerator.num_processes
            router_z_loss *= self.accelerator.num_processes
            
        per_modality_loss = self._per_modality_ce(outputs, labels_for_per_modality, modality_ids)
        if stream is not None:      # the micro-batch's mean CE, as EOTrainer logs it (eo/train/stream_losses.py)
            self._streams.add(stream, self._streams.microbatch_mean(
                loss, labels_for_per_modality, None if self.loss_per_microbatch else num_items_in_batch))

        # ⚠ return_outputs is HF's contract, and it used to be ignored here.
        # Trainer.prediction_step does `loss, outputs = self.compute_loss(...,
        # return_outputs=True)`, which against the 10-tuple below unpacks into
        # a ValueError -- so MoRTrainer.evaluate() could not run at all. Nothing
        # had hit it because no eval strategy was ever configured; turning
        # evaluation on would have failed at the first eval step, hours into a
        # run. Fixed in Phase 3 Step 1.5.
        #
        # The 10-tuple stays the TRAINING path (training_step unpacks it
        # positionally) and is deliberately not reshaped into HF's convention:
        # doing so would touch the arms' training numbers, which Step 5's
        # refactor has to hold bit-identical.
        if return_outputs:
            # prediction_step discards everything but the loss, so the
            # per-modality CE is accumulated here or it is lost.
            self._accumulate_per_modality(per_modality_loss, evaluating=True)
            return (loss, outputs)

        return (loss, sampling_loss, sampling_acc, sampling_topk_acc, uniformity, dead_token_seq, \
            balancing_loss, balancing_ratio, router_z_loss, per_modality_loss)

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time):
        self._mx_end_update()           # P0 M8: the update's pre-pass checked and cleared, before its line is written
        self._eo_depth_flush()          # once per update: the depth shares of the update that just ended
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            if is_torch_xla_available():
                xm.mark_step()
                
            logs: Dict[str, float] = {}
            
            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
            router_z_loss_scalar = self._nested_gather(self.router_z_loss).mean().item()
            
            if self.cfg.mor.type == "expert":
                sam_tr_loss_scalar = self._nested_gather(self.sam_tr_loss).mean().item()
                sam_tr_acc_scalar = self._nested_gather(self.sam_tr_acc).mean().item()
                sam_tr_topk_acc_scalar = self._nested_gather(self.sam_tr_topk_acc).mean().item()
                
            elif self.cfg.mor.type == "token":
                bal_tr_loss_scalar = self._nested_gather(self.bal_tr_loss).mean().item()
                bal_tr_entropy_scalar = self._nested_gather(self.bal_tr_entropy).mean().item()
                
            # reset tr_loss to zero
            tr_loss -= tr_loss
            self.router_z_loss -= self.router_z_loss
            
            if self.cfg.mor.type == "expert":
                self.sam_tr_loss -= self.sam_tr_loss
                self.sam_tr_acc -= self.sam_tr_acc
                self.sam_tr_topk_acc -= self.sam_tr_topk_acc
                
            elif self.cfg.mor.type == "token":
                self.bal_tr_loss -= self.bal_tr_loss
                self.bal_tr_entropy -= self.bal_tr_entropy
                
            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            
            if self.cfg.mor.type == "expert":
                denominator = self.cfg.recursive.num_recursion - 1 if ("include_first" in self.cfg.mor.expert and not self.cfg.mor.expert.include_first) else self.cfg.recursive.num_recursion
                logs["sampling_loss"] = round(sam_tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
                logs["sampling_loss"] = round(logs["sampling_loss"] / denominator / self.args.gradient_accumulation_steps, 4) 
                logs["sampling_acc"] = round(sam_tr_acc_scalar / self.args.gradient_accumulation_steps / (self.state.global_step - self._globalstep_last_logged), 4)
                logs["sampling_topk_acc"] = round(sam_tr_topk_acc_scalar / self.args.gradient_accumulation_steps / (self.state.global_step - self._globalstep_last_logged), 4)
                logs["router_z_loss"] = round(router_z_loss_scalar / self.cfg.recursive.num_recursion / (self.state.global_step - self._globalstep_last_logged), 4)
            
            elif self.cfg.mor.type == "token":
                logs["balancing_loss"] = round(bal_tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
                logs["balancing_entropy"] = round(bal_tr_entropy_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
                logs["router_z_loss"] = round(router_z_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
                ct = getattr(self, "_ct", None)
                if ct is not None:      # EO compute target (B1): the price ahead, the window's mean body depths
                    from eo.train import compute_target as CT
                    logs["ct_price"] = round(CT.price(ct["block"], ct["state"]), 6)
                    if ct["log"][2]:
                        logs["ct_soft_depth"] = round(ct["log"][0] / ct["log"][2], 4)
                        logs["ct_hard_depth"] = round(ct["log"][1] / ct["log"][2], 4)
                        logs["ct_router_entropy"] = round(ct["log"][3] / ct["log"][2], 4)
                    ct["log"] = [0.0, 0.0, 0, 0.0]
            
            # ⚠ The per-modality drain used to sit here. It now lives in
            # PerModalityLossMixin.log(), which self.log(logs, start_time)
            # below reaches -- same moment, same values, and the non-MoR arm
            # gets it too.

            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            logs["learning_rate"] = self._get_learning_rate()
            
            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()
            
            self.log(logs, start_time)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)
            is_new_best_metric = self._determine_best_metric(metrics=metrics, trial=trial)

            if self.args.save_strategy == SaveStrategy.BEST:
                self.control.should_save = is_new_best_metric

        if self.control.should_save:
            self._save_checkpoint(model, trial)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            if hasattr(self, "mor_callback_handler"):
                self.mor_callback_handler.on_save(self.args, self.state, self.control)