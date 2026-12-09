"""RLTrainer: online RLOO on BEN v2's macro F1 (docs/plans/paper_c_rl.md §3; gates eo/scripts/verify_rl.py). `.venv`.

pretrain.py selects it under `rl.enable`, as it selects SegHeadTrainer under seg_head.enable. The model, the optimizer,
the schedule, accumulation, saving and logging stay HF's; only the loss is RL's. Each micro-batch:

  1. CUT. The batch is the fine-tune's own five-key batch (CLAUDE.md: no sixth key). Each example is cut at its BO_BEN:
     the prompt is everything up to and including it, its positions are the batch's (the date block's lattice), the
     truth is the label block's classes read from `labels`, and the condition is read from `modality_ids`
     (`cut_ben_batch`; gates RL3, RL4).
  2. SAMPLE. The current policy draws K label blocks per prompt with the reads' sampler (eo/rl/sample.py), prompts grouped
     by length (S2 and S1+S2), each group seeded by (run seed, micro-batch counter, group).
  3. SCORE. Each sample's reward at the counts of its condition's window AS THEY STAND (eo/rl/reward.py); RLOO's
     leave-one-out advantages; sigma, the running RMS of the advantages over the last 50 updates.
  4. LOSS. The policy scores its own samples in the shared prompt pass (X2) with gradients; the frozen reference (a copy
     of the start save, made here) in the same pass without; loss = -(A / sigma) log pi + beta * KL, the micro-batch mean.
     HF divides it by the accumulation steps (model_accepts_loss_kwargs is set False: gate RL6).
  5. COUNT. The micro-batch's votes enter its conditions' windows; as many of the oldest leave.

Controls (§3.3): `rl.control` B gives every sample the RL run's mean |A / sigma| at the same update (read from that run's
rl_updates.jsonl), with RL's KL; `perm` (RL12's control) permutes the advantages across the micro-batch's samples. Control
A, more fine-tuning, is the fine-tune's own trainer on the same data (benv2_rl_ctlA.yaml), not this class.

Records: `rl_record.json` in the run directory (settings, the files' and the start's SHA-256), `rl_updates.jsonl` (one line
per update: LR, reward, sigma, mean |A / sigma|, KL, the KL guard's G_t, z, the on-policy log-prob gap, the classes
written, seconds), and `rl_state.pt` in every checkpoint (the counts windows, sigma's history, the micro-batch counter).
An RL run is a fine-tune: it is rerun, never resumed (preflight's `init from` check refuses a fine-tune's --resume).

The KL guard (R2, `rl.kl_guard`, `rl.kl_guard_window`; eo/rl/rloo.KLGuard): at the first update whose G_t, the mean KL
per sample over the last 10 updates' samples, passes the limit (or is not finite), the run stops after that update, no
checkpoint is written at it, and `kl_guard.json` records the trip. The saves before it are the run's candidates; the
weights pretrain.py writes at the end of a stopped run are never read. `rl.kl_guard: null` keeps G_t in the log only.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from eo.eval import ben as E
from eo.rl import reward as RW
from eo.rl import rloo as RO
from eo.rl.sample import micro_seed, sample_ben
from util.trainer_pt import EOTrainer

FIVE_KEYS = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
CONTROLS = (None, "B", "perm")
RL_STATE = "rl_state.pt"
RL_RECORD = "rl_record.json"
RL_UPDATES = "rl_updates.jsonl"
KL_GUARD = "kl_guard.json"
N_CLS = 19
BEN_PRIOR = Path("/data/enric/reports/benv2/opt/class_prior.json")      # A4's train class frequencies (the rare 6)


# ------------------------------------------------------------------ cutting the five-key batch

@dataclass
class CutExample:
    prompt: torch.Tensor          # (L,) long, ends in BO_BEN
    positions: torch.Tensor       # (L,) long
    truth: int                    # the label block's classes, a 19-bit mask
    cond: str                     # "S2", "S1" or "S1S2" (the window's key; the order is kept apart)
    order: Tuple[str, ...]        # the inputs in sequence order, e.g. ("S1", "S2")


def condition_of(mids: torch.Tensor, bv) -> Tuple[str, Tuple[str, ...]]:
    """The input condition of a prompt's modality ids: which of S2 and S1 it holds, in order of appearance."""
    ids = {bv.MODALITY_TO_ID["S2L2A"]: "S2", bv.MODALITY_TO_ID["S1GRD"]: "S1"}
    order: List[str] = []
    for m in mids.tolist():
        s = ids.get(int(m))
        if s is not None and s not in order:
            order.append(s)
    if not order:
        raise ValueError("a prompt with neither S2 nor S1")
    return ("S1S2" if len(order) == 2 else order[0]), tuple(order)


def cut_ben_batch(inputs: Dict[str, torch.Tensor], bv) -> List[CutExample]:
    """Each example of a BEN five-key batch, cut at its BO_BEN (module docstring, step 1). Raises unless every example has
    exactly one BO_BEN, its label block follows it in `labels` (classes in canonical order, then EO_BEN) and nothing else
    carries a label."""
    ids, lab, pos, mids = (inputs[k] for k in ("input_ids", "labels", "position_ids", "modality_ids"))
    cls_of = {int(c): i for i, c in enumerate(bv.CLASS_IDS)}
    out = []
    for b in range(ids.shape[0]):
        j = (ids[b] == bv.BO_BEN).nonzero().flatten()
        if j.numel() != 1:
            raise ValueError(f"example {b}: {j.numel()} BO_BEN tokens")
        j = int(j)
        kept = (lab[b] != -100).nonzero().flatten()
        if kept.numel() < 1 or int(kept[0]) != j + 1 or not torch.equal(kept, torch.arange(j + 1, j + 1 + kept.numel(),
                                                                                             device=kept.device)):
            raise ValueError(f"example {b}: the labels are not the block after BO_BEN (at {j})")
        blk = lab[b, kept].tolist()
        if blk[-1] != bv.EO_BEN or any(t not in cls_of for t in blk[:-1]):
            raise ValueError(f"example {b}: the label block is not classes then EO_BEN")
        c = [cls_of[t] for t in blk[:-1]]
        if c != sorted(set(c)):
            raise ValueError(f"example {b}: the label block is not in canonical order")
        cond, order = condition_of(mids[b, :j], bv)
        out.append(CutExample(prompt=ids[b, : j + 1], positions=pos[b, : j + 1],
                              truth=int(sum(1 << x for x in c)), cond=cond, order=order))
    return out


def group_by_length(ex: Sequence[CutExample]) -> List[np.ndarray]:
    """Indices of the examples, grouped by prompt length (S2's, S1+S2's), in order of first appearance."""
    lens = [int(e.prompt.shape[0]) for e in ex]
    seen: List[int] = []
    for n in lens:
        if n not in seen:
            seen.append(n)
    return [np.flatnonzero(np.asarray(lens) == n) for n in seen]


def ben_rare() -> Optional[np.ndarray]:
    """The 6 rarest classes by A4's train frequencies (rl_signal.ben_rare), for logging only; None if the file is absent."""
    try:
        f = np.asarray(json.loads(BEN_PRIOR.read_text())["f"], dtype=np.float64)
    except (OSError, KeyError, ValueError):
        return None
    return np.sort(np.argsort(f, kind="stable")[:6])


def load_update_weights(path) -> Dict[int, float]:
    """Control B's weights: update (1-based) -> the RL run's mean |A / sigma| at that update (its rl_updates.jsonl)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[int(d["update"])] = float(d["mean_abs_adv_over_sigma"])
    if not out:
        raise ValueError(f"{path}: no update")
    return out


class _Acc:
    """Sums of the per-micro-batch statistics, drained into a log line or an update's record."""

    def __init__(self):
        self.n_samples = 0
        self.n_inputs = 0
        self.sums = {k: 0.0 for k in ("reward", "abs_w", "kl", "len", "onpolicy", "z", "loss", "seconds")}
        self.by_cond = {}
        self.written = np.zeros(N_CLS, np.int64)

    def add(self, *, n_in, n_s, reward, abs_w, kl, length, onpolicy, z, loss, seconds, written, by_cond):
        self.n_inputs += n_in
        self.n_samples += n_s
        for k, v in (("reward", reward), ("abs_w", abs_w), ("kl", kl), ("len", length), ("onpolicy", onpolicy)):
            self.sums[k] += float(v) * n_s
        self.sums["z"] += float(z) * n_in
        self.sums["loss"] += float(loss)
        self.sums["seconds"] += float(seconds)
        self.written += written
        for c, n in by_cond.items():
            self.by_cond[c] = self.by_cond.get(c, 0) + int(n)

    def means(self) -> Dict[str, float]:
        if not self.n_samples:
            return {}
        s, n = self.sums, self.n_samples
        return {"rl_reward": s["reward"] / n, "rl_abs_w": s["abs_w"] / n, "rl_kl": s["kl"] / n,
                "rl_len": s["len"] / n, "rl_onpolicy_dlogp": s["onpolicy"] / n, "rl_z": s["z"] / max(self.n_inputs, 1),
                "rl_seconds": s["seconds"]}


class _UpdateCallback(TrainerCallback):
    def __init__(self, trainer: "RLTrainer"):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        # Added after HF's DefaultFlowCallback, so it runs after it and overrides a save that one asked for here.
        if self.trainer._flush_update(int(state.global_step)):
            control.should_training_stop = True       # R2's KL guard: stop after this update ...
            control.should_save = False               # ... and write no checkpoint at it (it is past the guard)
        return control


class RLTrainer(EOTrainer):
    def __init__(self, *args, cfg=None, **kwargs):
        super().__init__(*args, cfg=cfg, **kwargs)
        rl = cfg.rl
        if (rl.get("task", None) or "ben") != "ben":
            raise NotImplementedError("RL on maps is M1 (docs/plans/paper_c_rl.md §5); this trainer is BEN's")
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
        # HF divides the returned loss by the accumulation steps only when the model does not take the loss kwargs.
        self.model_accepts_loss_kwargs = False
        self.bv = E.layout_of(self.model)
        self.allowed = E.allowed_ids(self.bv)
        self.counts = RW.BenCounts.from_npz(str(rl.counts))
        self.sigma = RO.RunningSigma(int(rl.get("sigma_window", 50)))
        self.rl_seed = int(cfg.get("seed", 42))
        self.micro = 0
        guard = rl.get("kl_guard", None)
        self.kl_guard = RO.KLGuard(None if guard is None else float(guard), int(rl.get("kl_guard_window", 10) or 10))
        if self.kl_guard.limit is not None and int(self.args.world_size) != 1:
            raise ValueError("the KL guard is kept per process: an RL run with a guard runs on one GPU")
        self.ref_autocast = torch.bfloat16 if self.args.bf16 else (torch.float16 if self.args.fp16 else None)
        if self.ref_autocast is None and (torch.get_float32_matmul_precision() != "highest"
                                          or torch.backends.cuda.matmul.allow_tf32):
            # fp32 is RL's precision because the sampler and the trainer then agree (gate RL5); TF32 would undo that
            raise RuntimeError("an fp32 RL run needs full fp32 matmuls: float32_matmul_precision "
                               f"{torch.get_float32_matmul_precision()!r}, allow_tf32 {torch.backends.cuda.matmul.allow_tf32}")
        self.ref = copy.deepcopy(self.model).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.update_weights = None
        if self.rl_control == "B":
            self.update_weights = load_update_weights(str(rl.control_b_from))
        self.rare = ben_rare()
        self._acc_log, self._acc_upd = _Acc(), _Acc()
        self._lr_used: Optional[float] = None
        self.add_callback(_UpdateCallback(self))
        self.record = self._write_record(cfg)

    # ---------------------------------------------------------------- records
    def _trainable_digest(self, model) -> str:
        import hashlib
        h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad or n in self._trainable_names():
                h.update(n.encode())
                h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def _trainable_names(self):
        if not hasattr(self, "_tnames"):
            self._tnames = {n for n, p in self.model.named_parameters() if p.requires_grad}
        return self._tnames

    def _write_record(self, cfg) -> Dict:
        rl = cfg.rl
        cont = Path(str(cfg.finetune.continue_from))
        rec = {"what": "Paper C flagship 2, an RL run (eo/rl/trainer.py; docs/plans/paper_c_rl.md)",
               "control": self.rl_control, "k": self.rl_k, "beta": self.rl_beta,
               "sigma_window": self.sigma.window, "seed": self.rl_seed, "temperature": 1.0,
               "learning_rate": float(self.args.learning_rate),
               "per_device_train_batch_size": int(self.args.per_device_train_batch_size),
               "gradient_accumulation_steps": int(self.args.gradient_accumulation_steps),
               "max_steps": int(self.args.max_steps), "warmup_steps": int(self.args.warmup_steps),
               "precision": "bf16" if self.args.bf16 else ("fp16" if self.args.fp16 else "fp32"),
               "float32_matmul_precision": torch.get_float32_matmul_precision(),
               "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "start": str(cont), "counts": str(rl.counts), "counts_sha256": RW.sha256_file(str(rl.counts)),
               "counts_record": RW.load_counts_record(str(rl.counts)),
               "train_dev": (cfg.get("ben") or {}).get("train_dev", None),
               "trainable_tensors": len(self._trainable_names()),
               "reference_trainable_digest": self._trainable_digest(self.ref),
               "policy_trainable_digest_at_start": self._trainable_digest(self.model),
               "control_b_from": str(rl.get("control_b_from", None)) if self.rl_control == "B" else None,
               "kl_guard": self.kl_guard.limit, "kl_guard_window": self.kl_guard.window,
               "window_sizes": {c: self.counts.size(c) for c in self.counts.conds}}
        td = rec["train_dev"]
        rec["train_dev_sha256"] = RW.sha256_file(str(td)) if td else None
        if rec["reference_trainable_digest"] != rec["policy_trainable_digest_at_start"]:
            raise RuntimeError("the reference is not the policy at the start")
        if self.args.should_save:
            os.makedirs(self.args.output_dir, exist_ok=True)
            Path(self.args.output_dir, RL_RECORD).write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec

    def rl_state(self) -> Dict:
        return {"version": 1, "counts": self.counts.state_dict(), "sigma": self.sigma.state_dict(),
                "micro": int(self.micro), "update": int(self.state.global_step), "seed": self.rl_seed}

    def load_rl_state(self, sd: Dict) -> None:
        if int(sd.get("version", -1)) != 1 or int(sd["seed"]) != self.rl_seed:
            raise ValueError("an rl_state of another version or seed")
        self.counts.load_state_dict(sd["counts"])
        self.sigma.load_state_dict(sd["sigma"])
        self.micro = int(sd["micro"])

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        if self.args.should_save:
            out = Path(self._get_output_dir(trial=trial)) / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
            torch.save(self.rl_state(), out / RL_STATE)

    def _flush_update(self, update: int) -> bool:
        """Write update `update`'s line and enter it in the KL guard. Returns True when the guard trips at it."""
        m = self._acc_upd.means()
        g, tripped = None, False
        if self._acc_upd.n_samples:
            g = self.kl_guard.add(update, self._acc_upd.sums["kl"], self._acc_upd.n_samples)
            tripped = self.kl_guard.tripped_at == int(update)
        if m and self.args.should_save:
            line = {"update": int(update), "lr": self._lr_used, "inputs": self._acc_upd.n_inputs,
                    "samples": self._acc_upd.n_samples, "by_cond": self._acc_upd.by_cond,
                    "reward": m["rl_reward"], "sigma": self.sigma.value(), "mean_abs_adv_over_sigma": m["rl_abs_w"],
                    "kl": m["rl_kl"], "kl_guard_stat": g, "z": m["rl_z"], "len": m["rl_len"],
                    "onpolicy_abs_dlogp": m["rl_onpolicy_dlogp"],
                    "written": self._acc_upd.written.tolist(), "seconds": m["rl_seconds"],
                    "window_pushed": dict(self.counts.pushed),
                    # RL12's cost (gate eo/scripts/verify_rl.py): the wall clock at the update's end, so consecutive lines
                    # give the whole update (backward and optimizer step included), and the card's peak memory so far.
                    "time": time.time(),
                    "peak_mem_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else None}
            if self.rare is not None and self._acc_upd.written.sum():
                line["rare6_share_of_written"] = float(self._acc_upd.written[self.rare].sum() / self._acc_upd.written.sum())
            with open(Path(self.args.output_dir) / RL_UPDATES, "a") as fh:
                fh.write(json.dumps(line) + "\n")
            if tripped:
                save = int(self.args.save_steps)
                Path(self.args.output_dir, KL_GUARD).write_text(json.dumps({
                    "what": "Paper C flagship 2, R2's KL guard tripped (eo/rl/rloo.KLGuard; docs/plans/paper_c_rl.md R2): "
                            "the run stopped after this update and wrote no checkpoint at it; its candidates are its "
                            "saves before it",
                    "tripped_at_update": int(update), "statistic": g, "limit": self.kl_guard.limit,
                    "window": self.kl_guard.window, "window_entries": self.kl_guard.window_record(),
                    "saves_before": [u for u in range(save, int(update), save)] if save > 0 else [],
                    "max_steps": int(self.args.max_steps), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                    indent=1) + "\n")
        self._acc_upd = _Acc()
        self._lr_used = None
        return tripped

    def log(self, logs, start_time=None):
        if isinstance(logs, dict) and "loss" in logs and not any(k.startswith("eval_") for k in logs):
            m = self._acc_log.means()
            logs.update({k: round(v, 6) for k, v in m.items()})
            if m:
                logs["rl_sigma"] = round(self.sigma.value(), 6)
            self._acc_log = _Acc()
        return super().log(logs, start_time)

    # ---------------------------------------------------------------- the loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise RuntimeError("an RL run has no teacher-forced evaluation (ben.eval_role is null)")
        t0 = time.time()
        if set(inputs) != set(FIVE_KEYS):
            raise RuntimeError(f"the batch is not the five-key set: {sorted(inputs)}")
        if self._lr_used is None and self.optimizer is not None:
            self._lr_used = float(self.optimizer.param_groups[0]["lr"])
        update = int(self.state.global_step)                  # the update being built, 0-based
        ex = cut_ben_batch(inputs, self.bv)
        unknown = sorted({e.cond for e in ex} - set(self.counts.conds))
        if unknown:
            raise RuntimeError(f"examples in conditions {unknown}, which have no counts window")
        wts = {c: self.counts.weights(c) for c in self.counts.conds}     # the counts as they stand, before this batch
        dev = inputs["input_ids"].device
        groups = group_by_length(ex)
        n_all = len(ex) * self.rl_k
        per = []
        for gi, idx in enumerate(groups):
            prompts = torch.stack([ex[i].prompt for i in idx]).to(dev)
            ppos = torch.stack([ex[i].positions for i in idx]).to(dev)
            s = sample_ben(model, prompts, k=self.rl_k, seed=micro_seed(self.rl_seed, self.micro, gi),
                           position_ids=ppos)
            sets = s["sets"].cpu().numpy()
            truth = RW.masks_to_bool([ex[i].truth for i in idx])
            hit = np.stack([wts[ex[i].cond][0] for i in idx])
            fa = np.stack([wts[ex[i].cond][1] for i in idx])
            R = RW.ben_reward(sets, truth, hit, fa)
            per.append({"idx": idx, "prompts": prompts, "ppos": ppos, "emitted": s["emitted"], "logp_s": s["logp"],
                        "sets": sets, "truth": truth, "R": R, "A": RO.loo_advantages(R)})
        A_all = np.concatenate([p["A"].ravel() for p in per])
        self.sigma.add(update, A_all)
        sig = self.sigma.divisor()
        if self.rl_control == "perm":                          # RL12's control: the advantages lose their samples
            perm = np.random.default_rng((self.rl_seed, self.micro, 7)).permutation(A_all.size)
            A_all = A_all[perm]
            o = 0
            for p in per:
                p["A"] = A_all[o: o + p["A"].size].reshape(p["A"].shape)
                o += p["A"].size
        loss = torch.zeros((), device=dev)
        st = {"kl": 0.0, "onpolicy": 0.0, "abs_w": 0.0}
        for p in per:
            if self.rl_control == "B":
                if update + 1 not in self.update_weights:
                    raise RuntimeError(f"control B has no RL weight for update {update + 1}")
                w = np.full(p["A"].shape, self.update_weights[update + 1])
            else:
                w = p["A"] / sig
            w_t = torch.as_tensor(w, dtype=torch.float32, device=dev)
            lp, live = RO.block_logprobs(model, p["prompts"], p["ppos"], p["emitted"], self.allowed)
            with torch.no_grad():
                lp_ref, _ = RO.block_logprobs(self.ref, p["prompts"], p["ppos"], p["emitted"], self.allowed,
                                              autocast=self.ref_autocast)
            loss_g, logp, kl = RO.rl_terms(lp, lp_ref, live, p["emitted"], w_t, self.rl_beta)
            n_g = p["A"].size
            loss = loss + loss_g * (n_g / n_all)
            st["kl"] += float(kl.detach().sum())
            st["onpolicy"] += float((logp.detach() - p["logp_s"].reshape(-1).float()).abs().sum())
            st["abs_w"] += float(np.abs(w).sum())
        for c in self.counts.conds:                            # the micro-batch's votes enter, after every reward
            sel = [(p, j) for p in per for j, i in enumerate(p["idx"]) if ex[i].cond == c]
            if sel:
                t = RW.bool_to_masks(np.stack([p["truth"][j] for p, j in sel]))
                d = RW.bool_to_masks(np.stack([RW.vote(p["sets"][j: j + 1])[0] for p, j in sel]))
                self.counts.push(c, t, d)
        R_all = np.concatenate([p["R"].ravel() for p in per])
        sets_all = np.concatenate([p["sets"].reshape(-1, N_CLS) for p in per])
        z = float(np.mean(np.concatenate([np.ptp(p["R"], 1) == 0 for p in per])))
        by_cond = {}
        for e in ex:
            by_cond[e.cond] = by_cond.get(e.cond, 0) + 1
        stats = dict(n_in=len(ex), n_s=n_all, reward=float(R_all.mean()), abs_w=st["abs_w"] / n_all,
                     kl=st["kl"] / n_all, length=float(sets_all.sum(1).mean()), onpolicy=st["onpolicy"] / n_all, z=z,
                     loss=float(loss.detach()), seconds=time.time() - t0, written=sets_all.sum(0).astype(np.int64),
                     by_cond=by_cond)
        self._acc_log.add(**stats)
        self._acc_upd.add(**stats)
        # Kept for gate RL2 (a reward never sees its own micro-batch's votes): the weights the rewards used.
        self._last_micro = {"weights": wts, "R": [p["R"] for p in per], "truth": [p["truth"] for p in per],
                            "sets": [p["sets"] for p in per], "conds": [[ex[i].cond for i in p["idx"]] for p in per]}
        self.micro += 1
        return loss
