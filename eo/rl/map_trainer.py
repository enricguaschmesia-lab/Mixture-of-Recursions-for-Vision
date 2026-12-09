"""MapRLTrainer: online RLOO on PASTIS-7's mIoU (docs/plans/paper_c_rl.md §3, §5 M1; gates eo/scripts/verify_rl.py). `.venv`.

pretrain.py selects it under `rl.enable` with `rl.task: maps`; BEN's RLTrainer (eo/rl/trainer.py) is left as it is, and this
class reuses its records, its checkpoint hook, its log and its update callback. The model, the optimizer, the schedule,
accumulation and saving stay HF's; only the loss is RL's. Each micro-batch:

  1. CUT. The batch is the fine-tune's own five-key batch (eo/data/seg_dataset.SegDataset, the 1,200 pinned training
     patches, each in the view its epoch draws). Each example is cut at its BO_MAP_PASTIS: the prompt is everything up to
     and including it, its positions the batch's (the date blocks' lattice); the labels must be the view's 196 map codes
     then EO_MAP, at the layout's code positions. The input's identity (patch, view, k) is the view table's entry for
     the prompt's SHA-1 (eo/rl/maps.ViewTable), and the labels' codes must equal that view's map tokens.
  2. SAMPLE. The current policy draws K maps per prompt with the reads' generator (eo/rl/sample.sample_map), seeded by
     (run seed, micro-batch counter).
  3. SCORE. Each map is decoded by the frozen map tokenizer (eo/rl/maps.decode, fp32) and scored against the label in
     the view's frame (s2.dihedral(label, k)) at the window's counts AS THEY STAND (eo/rl/reward.map_reward); RLOO's
     leave-one-out advantages; sigma, the running RMS of the advantages over the last 50 updates.
  4. LOSS. The policy scores its own maps in one shared prompt pass (eo/rl/rloo.map_logprobs) with gradients; the frozen
     reference (a copy of the start save) in the same pass without; loss = -(A / sigma) log pi + beta * KL over the
     slot's 4,375 codes at each of the 196 steps, the micro-batch mean. HF divides it by the accumulation steps.
  5. COUNT. Each input's vote (per pixel the class most of its K maps wrote, ties to the lower class), counted against
     its truth, enters the window; as many of the oldest leave.

Precision (gate RL17, M1's implementation item 3): bf16 if RL17 passed at bf16 on the A100, else fp32 with full fp32
matmuls (refused otherwise). The sampler and both log-prob passes run under the training precision's autocast; the
tokenizer always decodes at fp32. Controls: `rl.control` B (equal weights, the RL run's mean |A / sigma| an update) and
`perm` (RL18's control); control A is the fine-tune's own trainer (s70j_b4375_rl_ctlA.yaml). Records as BEN's:
rl_record.json, rl_updates.jsonl, rl_state.pt in every checkpoint, kl_guard.json at a trip.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from eo.rl import maps as MP
from eo.rl import reward as RW
from eo.rl import rloo as RO
from eo.rl.sample import micro_seed, sample_map
from eo.rl.trainer import (CONTROLS, FIVE_KEYS, KL_GUARD, RL_RECORD, RL_UPDATES, RLTrainer, _UpdateCallback,
                           load_update_weights)
from util.trainer_pt import EOTrainer

STATE_VERSION = 1


@dataclass
class MapExample:
    prompt: torch.Tensor          # (L,) long, ends in BO_MAP_<task>
    positions: torch.Tensor       # (L,) long
    sample_idx: int
    view: int
    k: int
    sample_id: int


class _MapAcc:
    """Sums of the per-micro-batch statistics, drained into a log line or an update's record."""

    def __init__(self, C: int):
        self.n_samples = 0
        self.n_inputs = 0
        self.sums = {k: 0.0 for k in ("reward", "abs_w", "kl", "onpolicy", "z", "loss", "seconds")}
        self.written = np.zeros(C, np.int64)
        self.max_onpolicy = 0.0

    def add(self, *, n_in, n_s, reward, abs_w, kl, onpolicy, z, loss, seconds, written, max_onpolicy):
        self.n_inputs += n_in
        self.n_samples += n_s
        for k, v in (("reward", reward), ("abs_w", abs_w), ("kl", kl), ("onpolicy", onpolicy)):
            self.sums[k] += float(v) * n_s
        self.sums["z"] += float(z) * n_in
        self.sums["loss"] += float(loss)
        self.sums["seconds"] += float(seconds)
        self.written += written
        self.max_onpolicy = max(self.max_onpolicy, float(max_onpolicy))

    def means(self) -> Dict[str, float]:
        if not self.n_samples:
            return {}
        s, n = self.sums, self.n_samples
        return {"rl_reward": s["reward"] / n, "rl_abs_w": s["abs_w"] / n, "rl_kl": s["kl"] / n,
                "rl_onpolicy_dlogp": s["onpolicy"] / n, "rl_z": s["z"] / max(self.n_inputs, 1),
                "rl_seconds": s["seconds"]}


class MapRLTrainer(RLTrainer):
    def __init__(self, *args, cfg=None, **kwargs):
        EOTrainer.__init__(self, *args, cfg=cfg, **kwargs)        # not RLTrainer's: that one is BEN's
        rl = cfg.rl
        if (rl.get("task", None) or "ben") != "maps":
            raise ValueError("MapRLTrainer is the map task's (rl.task: maps)")
        self.rl_task = "maps"
        self.rl_k = int(rl.k)
        self.rl_beta = float(rl.beta)
        self.rl_control = rl.get("control", None) or None
        if self.rl_control not in CONTROLS:
            raise ValueError(f"rl.control must be one of {CONTROLS} (control A is the fine-tune's own trainer)")
        if self.rl_k < 2 or self.rl_beta < 0:
            raise ValueError(f"rl.k {self.rl_k} must be >= 2 and rl.beta {self.rl_beta} >= 0")
        if self.args.gradient_checkpointing:
            raise ValueError("RL shares the prompt's KV cache with gradients; gradient checkpointing turns the cache off")
        if not (cfg.get("finetune") or {}).get("continue_from"):
            raise ValueError("an RL run starts from a fine-tuned save: finetune.continue_from")
        if self.args.fp16:
            raise ValueError("maps' RL trains at bf16 or fp32 (gate RL17), never fp16")
        self.model_accepts_loss_kwargs = False
        ds = self.train_dataset
        sp = getattr(ds, "spec", None)
        if sp is None or (sp.task, sp.frames, sp.split, sp.map_order, sp.variant) != ("pastis", "p7", "train", "raster",
                                                                                      "full"):
            raise ValueError(f"maps' RL trains on PASTIS-7's training patches, raster maps (got {sp})")
        if sp.arm != MP.ARM:
            raise ValueError(f"maps' RL decodes arm {MP.ARM}'s tokenizer; the data is arm {sp.arm}")
        self.ds = ds
        self.slot = tuple(int(x) for x in ds.lay.slot(sp.arm))
        self.n_map = int(ds.n_map)
        self.task_token = int(ds.task_token)
        self.eo_map = int(ds.lay.eo_map)
        self.step_pos = ds.step_positions().clone()
        self.C, self.ignore = MP.task_classes(sp.task)
        self.truth = MP.Truth(sp.task)
        self.table = MP.ViewTable(ds)
        self.counts = RW.MapCounts.from_npz(str(rl.counts), self.ignore)
        if self.counts.C != self.C:
            raise ValueError(f"the counts file has {self.counts.C} classes, PASTIS {self.C}")
        self.sigma = RO.RunningSigma(int(rl.get("sigma_window", 50)))
        self.rl_seed = int(cfg.get("seed", 42))
        self.micro = 0
        guard = rl.get("kl_guard", None)
        self.kl_guard = RO.KLGuard(None if guard is None else float(guard), int(rl.get("kl_guard_window", 10) or 10))
        if self.kl_guard.limit is not None and int(self.args.world_size) != 1:
            raise ValueError("the KL guard is kept per process: an RL run with a guard runs on one GPU")
        self.ref_autocast = torch.bfloat16 if self.args.bf16 else None
        self.policy_autocast = self.ref_autocast
        if self.ref_autocast is None and (torch.get_float32_matmul_precision() != "highest"
                                          or torch.backends.cuda.matmul.allow_tf32):
            raise RuntimeError("an fp32 RL run needs full fp32 matmuls: float32_matmul_precision "
                               f"{torch.get_float32_matmul_precision()!r}, allow_tf32 {torch.backends.cuda.matmul.allow_tf32}")
        self.ref = copy.deepcopy(self.model).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.update_weights = None
        if self.rl_control == "B":
            self.update_weights = load_update_weights(str(rl.control_b_from))
        root = rl.get("tokenizer_root", None)
        self.tok = MP.load_tokenizer(MP.ARM, str(self.args.device), root=(str(root) if root else None))
        sids = [int(s) for s in ds.views.set_index("sample_idx").loc[ds.samples, "sample_id"].groupby(level=0).first()]
        self.rare = MP.rare_classes(self.truth, sids, self.C, self.ignore)
        self._acc_log, self._acc_upd = _MapAcc(self.C), _MapAcc(self.C)
        self._lr_used: Optional[float] = None
        self.add_callback(_UpdateCallback(self))
        self.record = self._write_record(cfg)

    # ---------------------------------------------------------------- records
    def _write_record(self, cfg) -> Dict:
        rl = cfg.rl
        cont = Path(str(cfg.finetune.continue_from))
        samples = rl.get("samples", None)
        rec = {"what": "Paper C flagship 2, an RL run on maps (eo/rl/map_trainer.py; docs/plans/paper_c_rl.md §5)",
               "task": "maps", "dataset_task": self.ds.spec.task, "arm": self.ds.spec.arm,
               "control": self.rl_control, "k": self.rl_k, "beta": self.rl_beta,
               "sigma_window": self.sigma.window, "seed": self.rl_seed, "temperature": 1.0,
               "learning_rate": float(self.args.learning_rate),
               "per_device_train_batch_size": int(self.args.per_device_train_batch_size),
               "gradient_accumulation_steps": int(self.args.gradient_accumulation_steps),
               "max_steps": int(self.args.max_steps), "warmup_steps": int(self.args.warmup_steps),
               "precision": "bf16" if self.args.bf16 else "fp32",
               "float32_matmul_precision": torch.get_float32_matmul_precision(),
               "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "start": str(cont), "counts": str(rl.counts), "counts_sha256": RW.sha256_file(str(rl.counts)),
               "counts_record": RW.load_counts_record(str(rl.counts)),
               "samples": str(samples) if samples else None,
               "samples_sha256": RW.sha256_file(str(samples)) if samples else None,
               "training_patches": int(len(self.ds.samples)), "epoch_size": int(self.ds.epoch_size),
               "steps_per_epoch": int(self.ds.steps_per_epoch()),
               "view_table": {"views": self.table.n, "sha256": self.table.digest()},
               "labels": {"root": self.truth.root, "sha256": self.truth.labels_sha256},
               "tokenizer": self.tok.frozen, "slot": list(self.slot), "n_map": self.n_map,
               "classes": self.C, "ignore": self.ignore, "rare7": [int(c) for c in self.rare],
               "trainable_tensors": len(self._trainable_names()),
               "reference_trainable_digest": self._trainable_digest(self.ref),
               "policy_trainable_digest_at_start": self._trainable_digest(self.model),
               "control_b_from": str(rl.get("control_b_from", None)) if self.rl_control == "B" else None,
               "kl_guard": self.kl_guard.limit, "kl_guard_window": self.kl_guard.window,
               "window_sizes": {"maps": self.counts.size()}}
        if rec["reference_trainable_digest"] != rec["policy_trainable_digest_at_start"]:
            raise RuntimeError("the reference is not the policy at the start")
        if self.args.should_save:
            os.makedirs(self.args.output_dir, exist_ok=True)
            Path(self.args.output_dir, RL_RECORD).write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec

    def rl_state(self) -> Dict:
        return {"version": STATE_VERSION, "task": "maps", "counts": self.counts.state_dict(),
                "sigma": self.sigma.state_dict(), "micro": int(self.micro), "update": int(self.state.global_step),
                "seed": self.rl_seed}

    def load_rl_state(self, sd: Dict) -> None:
        if int(sd.get("version", -1)) != STATE_VERSION or sd.get("task") != "maps" or int(sd["seed"]) != self.rl_seed:
            raise ValueError("an rl_state of another version, task or seed")
        self.counts.load_state_dict(sd["counts"])
        self.sigma.load_state_dict(sd["sigma"])
        self.micro = int(sd["micro"])

    def _flush_update(self, update: int) -> bool:
        """Write update `update`'s line and enter it in the KL guard. Returns True when the guard trips at it."""
        a = self._acc_upd
        m = a.means()
        g, tripped = None, False
        if a.n_samples:
            g = self.kl_guard.add(update, a.sums["kl"], a.n_samples)
            tripped = self.kl_guard.tripped_at == int(update)
        if m and self.args.should_save:
            tot = int(a.written.sum())
            line = {"update": int(update), "lr": self._lr_used, "inputs": a.n_inputs, "samples": a.n_samples,
                    "reward": m["rl_reward"], "sigma": self.sigma.value(), "mean_abs_adv_over_sigma": m["rl_abs_w"],
                    "kl": m["rl_kl"], "kl_guard_stat": g, "z": m["rl_z"],
                    "onpolicy_abs_dlogp": m["rl_onpolicy_dlogp"], "onpolicy_max_abs_dlogp": a.max_onpolicy,
                    "written_px": a.written.tolist(),
                    "rare7_share_of_written_px": float(a.written[self.rare].sum() / tot) if tot else None,
                    "seconds": m["rl_seconds"], "window_pushed": dict(self.counts.pushed), "time": time.time(),
                    "peak_mem_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else None}
            with open(Path(self.args.output_dir) / RL_UPDATES, "a") as fh:
                fh.write(json.dumps(line) + "\n")
            if tripped:
                save = int(self.args.save_steps)
                Path(self.args.output_dir, KL_GUARD).write_text(json.dumps({
                    "what": "Paper C flagship 2, the KL guard tripped on maps (eo/rl/rloo.KLGuard): the run stopped after "
                            "this update and wrote no checkpoint at it; it is read at its last save before it",
                    "tripped_at_update": int(update), "statistic": g, "limit": self.kl_guard.limit,
                    "window": self.kl_guard.window, "window_entries": self.kl_guard.window_record(),
                    "saves_before": [u for u in range(save, int(update), save)] if save > 0 else [],
                    "max_steps": int(self.args.max_steps), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                    indent=1) + "\n")
        self._acc_upd = _MapAcc(self.C)
        self._lr_used = None
        return tripped

    def log(self, logs, start_time=None):
        if isinstance(logs, dict) and "loss" in logs and not any(k.startswith("eval_") for k in logs):
            m = self._acc_log.means()
            logs.update({k: round(v, 6) for k, v in m.items()})
            if m:
                logs["rl_sigma"] = round(self.sigma.value(), 6)
                tot = int(self._acc_log.written.sum())
                if tot:
                    logs["rl_rare7_px"] = round(float(self._acc_log.written[self.rare].sum() / tot), 6)
            self._acc_log = _MapAcc(self.C)
        return EOTrainer.log(self, logs, start_time)

    # ---------------------------------------------------------------- the cut
    def cut_map_batch(self, inputs: Dict[str, torch.Tensor]) -> List[MapExample]:
        """Each example cut at its BO_MAP (module docstring, step 1); raises unless the labels are the 196 codes then EO_MAP
        right after it, at the layout's positions, and equal to the identified view's map tokens."""
        ids, lab, pos = (inputs[k] for k in ("input_ids", "labels", "position_ids"))
        off, size = self.slot
        G = self.n_map
        sp = self.step_pos.to(pos.device)
        out = []
        for b in range(ids.shape[0]):
            j = (ids[b] == self.task_token).nonzero().flatten()
            if j.numel() != 1:
                raise ValueError(f"example {b}: {j.numel()} BO_MAP tokens")
            j = int(j)
            kept = (lab[b] != -100).nonzero().flatten()
            if kept.numel() != G + 1 or not torch.equal(kept, torch.arange(j + 1, j + 2 + G, device=kept.device)):
                raise ValueError(f"example {b}: the labels are not the {G} codes and EO_MAP after BO_MAP (at {j})")
            codes = lab[b, j + 1: j + 1 + G] - off
            if int(lab[b, j + 1 + G]) != self.eo_map or int(codes.min()) < 0 or int(codes.max()) >= size:
                raise ValueError(f"example {b}: the label block is not slot codes then EO_MAP")
            if not torch.equal(pos[b, j + 1: j + 1 + G], sp):
                raise ValueError(f"example {b}: the codes' positions are not the layout's")
            s_idx, view, k, sid = self.table.lookup(ids[b, : j + 1])
            want = np.asarray(self.ds.maps[view]).astype(np.int64)[self.ds.seq_order]
            if not np.array_equal(codes.cpu().numpy(), want):
                raise ValueError(f"example {b}: its labels are not view {view}'s map tokens (the identity is wrong)")
            out.append(MapExample(prompt=ids[b, : j + 1], positions=pos[b, : j + 1], sample_idx=s_idx, view=view, k=k,
                                  sample_id=sid))
        if len({int(e.prompt.shape[0]) for e in out}) != 1:
            raise ValueError("PASTIS-7's prompts have one length")
        return out

    # ---------------------------------------------------------------- the loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise RuntimeError("an RL run has no teacher-forced evaluation (seg.eval_split is null)")
        t0 = time.time()
        if set(inputs) != set(FIVE_KEYS):
            raise RuntimeError(f"the batch is not the five-key set: {sorted(inputs)}")
        if self._lr_used is None and self.optimizer is not None:
            self._lr_used = float(self.optimizer.param_groups[0]["lr"])
        update = int(self.state.global_step)                  # the update being built, 0-based
        ex = self.cut_map_batch(inputs)
        hit, fa = self.counts.weights()                       # the counts as they stand, before this micro-batch
        dev = inputs["input_ids"].device
        B, K, G = len(ex), self.rl_k, self.n_map
        prompts = torch.stack([e.prompt for e in ex]).to(dev)
        ppos = torch.stack([e.positions for e in ex]).to(dev)
        s = sample_map(model, prompts, ppos, k=K, seed=micro_seed(self.rl_seed, self.micro, 0), slot=self.slot,
                       n_tokens=G, step_positions=self.step_pos, autocast=self.policy_autocast)
        codes = s["codes"]                                    # (B, K, G), sequence order
        raster = self.ds.to_raster(codes.reshape(B * K, G).cpu().numpy())
        maps = MP.decode(self.tok, raster).reshape(B, K, *self.truth.labels.shape[1:])
        truth = np.stack([self.truth.served(e.sample_id, e.k) for e in ex])
        cnt = RW.seg_counts(maps, truth, self.C, self.ignore)          # (B, K, C, 3)
        R = RW.map_reward(cnt, hit, fa)
        A = RO.loo_advantages(R)
        self.sigma.add(update, A)
        sig = self.sigma.divisor()
        if self.rl_control == "perm":                          # RL18's control: the advantages lose their samples
            perm = np.random.default_rng((self.rl_seed, self.micro, 7)).permutation(A.size)
            A = A.ravel()[perm].reshape(A.shape)
        if self.rl_control == "B":
            if update + 1 not in self.update_weights:
                raise RuntimeError(f"control B has no RL weight for update {update + 1}")
            w = np.full(A.shape, self.update_weights[update + 1])
        else:
            w = A / sig
        w_t = torch.as_tensor(w, dtype=torch.float32, device=dev)
        lp = RO.map_logprobs(model, prompts, ppos, codes, self.slot, self.step_pos, autocast=self.policy_autocast)
        with torch.no_grad():
            lp_ref = RO.map_logprobs(self.ref, prompts, ppos, codes, self.slot, self.step_pos,
                                     autocast=self.ref_autocast)
        live = torch.ones(B * K, G, dtype=torch.bool, device=dev)
        loss, logp, kl = RO.rl_terms(lp, lp_ref, live, codes.reshape(B * K, G), w_t, self.rl_beta)
        dlp = (logp.detach() - s["logp"].reshape(-1).float()).abs()
        votes = RW.map_vote(maps, self.C)                      # the micro-batch's votes enter, after every reward
        self.counts.push(RW.seg_counts(votes[:, None], truth, self.C, self.ignore)[:, 0],
                         keys=[e.sample_idx for e in ex])
        written = np.bincount(maps.ravel().astype(np.int64), minlength=self.C)[: self.C].astype(np.int64)
        stats = dict(n_in=B, n_s=B * K, reward=float(R.mean()), abs_w=float(np.abs(w).mean()),
                     kl=float(kl.detach().mean()), onpolicy=float(dlp.mean()), z=float(np.mean(np.ptp(R, 1) == 0)),
                     loss=float(loss.detach()), seconds=time.time() - t0, written=written,
                     max_onpolicy=float(dlp.max()))
        self._acc_log.add(**stats)
        self._acc_upd.add(**stats)
        # Kept for gate RL13 (c) (a reward never sees its own micro-batch's votes) and RL17: what the rewards used.
        self._last_micro = {"weights": (hit, fa), "R": R, "counts": cnt, "truth": truth, "maps": maps,
                            "codes": codes.detach().cpu(), "logp_s": s["logp"].detach().cpu(),
                            "logp_t": logp.detach().cpu(), "identity": [(e.sample_idx, e.view, e.k) for e in ex]}
        self.micro += 1
        return loss
