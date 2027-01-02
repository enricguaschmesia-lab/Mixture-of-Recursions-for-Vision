# eo/data/thread1_mix.py
"""Paper C Thread 1's mixture (`.venv` / `mor-eo`): the training and eval sets of the M arms (M0, M1, M1-K), one model
trained on replay and on four tasks at once. Gate: eo/scripts/verify_thread1.py, T3-T8, T11, T12.

ONE INDEX = ONE MICRO-BATCH, for the whole run: index i is update i // M, slot i % M (M = total_batch_size, 16), and
every micro-batch holds one stream, at most `thread1.tokens_cap` tokens (16,728 = 6 x 2,788, the replay's largest).
  * single, temporal: the REPLAY. The run's config inherits N6's arm (eo_terramesh/arm_b10cltrxnct_vanilla), whose
    training set (eo/data/temporal_dataset.MixedMicrobatches) is rebuilt here unchanged and continued from its draw
    epoch `thread1.replay.first_epoch` (28: N6's stable save, checkpoint-20720, is 28 epochs of 740 steps). N6 serves
    its two kinds interleaved at random within an epoch; here each kind is a queue read in N6's own index order, so
    the q-th single micro-batch is N6's q-th single one from epoch 28 on, built by N6's code at N6's (seed, epoch,
    index) (gate T4). `thread1.replay.record` names N6's temporal_data.json, and the replay's settings must equal it.
    `thread1.replay.seed` (optional; Paper C C1.5, 2026-12-11) draws the replay at that seed while the tasks and the
    trainer keep the run's: N6's own stream (seed 42) under another seed's tasks (gate T19). Unset, it is the run's
    seed and the run's record is as before.
  * ben1, ben2: BEN's training examples with one input (S1 or S2) and with two (S2 and S1). BEN epoch b is a
    permutation of the training role keyed on (seed, BEN_KEY, b); each example is the specialist's own
    (BenTokenDataset at epoch b: its inputs, dihedral view, date block, label block and loss mask), and the epoch's
    examples go to ben1 or ben2 by their input count, in the permutation's order.
  * pastis, cloudsen12, kurosiwo: the specialist's own epochs. Epoch e is SegDataset.order(e), keyed on (seed, e)
    and cut to the specialist's batch, each example in its view drawn at e: exactly the examples, in the order, that
    the specialist (S, same seed) trains on (gate T3).
  * mm5b (Paper C's consistency thread, Step 4's H-full, 2026-12-12; only when thread1.tasks names it): MM-5B's
    specialist's own epochs, as for the three maps above, from eo/data/mm5b_dataset.py (its five formats, format mix).
    Its examples have three lengths (396, 594 or 792 tokens), so a micro-batch holds tokens_cap // 792 of them, cut to
    its longest (gate verify_hfull.py H2). TASKS, SEG_TASKS, TASK_STREAMS and STREAMS keep M1's values, which the gates
    and scripts read; the mixture's own code reads the ALL_ tuples, which end with mm5b, so every stream keeps its code.
  Each task stream's examples follow one another across its epochs, `per` = tokens_cap // L to a micro-batch (L the
  stream's longest example: every map example of a task has one length; BEN's longest is its date block, its inputs and
  the training role's largest label block), so a stream's last micro-batch may be partial. The exposure (examples over
  the run) fixes each stream's micro-batch total. Examples are built at their own length (maps) or at the specialist's
  max_length (BEN) and a micro-batch is cut to its longest real sequence (temporal_dataset.stack_trim): every real
  token's five keys are the specialist's, and the specialist's own tail is padding only (T3).

THE SCHEDULE (`build_schedule`). The task slots of update u:
  * `thread1.task_slots` null: the task totals' sum T spread evenly, floor((u+1)T/U) - floor(uT/U) slots (8 or 9 for
    M1's 18,402 over 2,222 updates), every exposure exact;
  * an int: that many in every update, refused when the totals do not fit; the spare slots are replay.
  The task slots of an update come first, then its replay slots. Over the task slots in index order, a smooth weighted
  round robin over the task streams (and the spare, as a pseudo-stream), weighted by their totals, names each slot's
  stream: every total exact, each stream spread evenly (gate T6). `thread1.train_tasks` false (M0) gives every slot to
  replay. `thread1.as_replay` (M1-K: [kurosiwo]) keeps M1's schedule and serves replay in that task's slots. The
  replay slots, in index order over the whole run, alternate single, temporal, single, ...: M0 8/8 in every update.

LOSS. One weight per micro-batch: `training.loss_per_microbatch` (util/trainer_pt.EOTrainer), so that BEN's short
sequences are not 0.26% of the gradient.

THE ORDER. The dataset orders itself (`orders_itself`, a SequentialSampler, util/trainer_pt.py) and has no
`set_epoch`: an index names its micro-batch for the whole run, and HF's one epoch is the run (len = U * M), so a resume
skips to the very micro-batches an uninterrupted run reads (gate T8). Every draw is a pure function of the index.
The builder refuses num_train_steps > U (HF would start the mixture again).

EVAL (`build_eval`). N6's five temporal sets (temporal_dataset.build_eval on the run's config) and each task's val set
as its specialist builds it (fixed views; BEN at epoch 0), in micro-batches of at most tokens_cap tokens:
eval_<name>_loss for single, temporal, temporal_S2L2A, temporal_S1GRD, temporal_S2L2A_S1GRD, ben, pastis, cloudsen12,
kurosiwo, and mm5b when the block names it (MM-5B's selection set: the val role, format mix).

THE RECORD. `data_settings` (written by pretrain.py as temporal_data.json beside pretrain_init.json; a resume that
changes it is refused): the thread1 block, the replay's own settings, each task's composed settings and the
schedule's hash. Site paths (BEN's and GEO-Bench-2's roots) are left out, so a run reads the same record anywhere.

Ids: the model is the compact map layout's (85,680, eo/data/map_vocab_c.py). The replay's ids are temporal_vocab_nc's
and BEN's ben_vocab_nc's, both inside the 81,296-row base that map_c keeps unchanged; the maps' are map_c's.
`thread1.replay.lulc_rows: map` (optional; Paper C, C1.U's U4, 2026-12-14) moves the replay's LULC ids, in training and
in the five temporal eval sets, by a fixed shift onto map_c's b4375_224 slot (LULC's 4,375 codes there are the universal
map tokenizer's on the U chain), so that LULC and the task maps share rows; input_ids and labels only, the other keys as
served (`LulcRowsToMap`). Unset, every record and draw is as before.

THE LABEL SHARES (Paper C's scaling plan, 2026-12-30; optional `thread1.tasks.<task>.subset` and `subset_sha256`, both or
neither, for ben, pastis, cloudsen12 and kurosiwo): a pinned file of training samples (eo/experiments/paper_c/
scaling_subsets.py: nested 1/2, 1/4, 1/8 draws, one per seed). The exposure stays the block's, so each sample is seen more
often. A map task's stream becomes seg_subset.SegSubsetDataset's: an epoch stays the full set's, the subset served R = N/n
times, pass p = e R + j its own permutation keyed on (seed, p), each view drawn at p. BEN's epoch b permutes the subset's
rows by BEN's own key. With the whole set as the subset, both streams are the full ones, index for index. A specialist
config that names seg.subset itself is still refused. The record gains each subset's file, hash and n only when set
(gate eo/scripts/verify_scaling_labels.py).

Runs in `.venv`, and in `mor-eo` on RCP: numpy, torch, hydra; never terratorch.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import TrainerCallback

from eo.data.temporal_dataset import KEYS, stack_trim, unwrap_microbatch

DATASET = "thread1_mix"
REPLAY = ("single", "temporal")
BEN_STREAMS = ("ben1", "ben2")
SEG_TASKS = ("pastis", "cloudsen12", "kurosiwo")
TASKS = ("ben",) + SEG_TASKS
TASK_STREAMS = BEN_STREAMS + SEG_TASKS
STREAMS = REPLAY + TASK_STREAMS                    # a stream's code is its index here
SPARE = "spare"                                    # the leftover task slots of an int task_slots: replay
BEN_KEY = 31                                       # BEN's epoch permutation: (seed, BEN_KEY, epoch)
MM5B = "mm5b"                                      # Paper C consistency, H-full: MM-5B (eo/data/mm5b_dataset.py)
EXTRA_TASKS = (MM5B,)                              # tasks beyond M1's four, reached only through thread1.tasks
ALL_TASKS = TASKS + EXTRA_TASKS                    # the mixture's own lists (module docstring, mm5b): a stream's
ALL_TASK_STREAMS = TASK_STREAMS + EXTRA_TASKS      # code is its index in ALL_STREAMS, so M1's are unchanged
ALL_STREAMS = STREAMS + EXTRA_TASKS
CONF_DIR = Path(__file__).resolve().parents[2] / "conf" / "pretrain_vision"
BLOCK_KEYS = ("updates", "tokens_cap", "task_slots", "train_tasks", "as_replay", "replay", "tasks")
REPLAY_KEYS = ("first_epoch", "record")
REPLAY_OPTIONAL = ("seed", "lulc_rows")            # C1.5: the replay's own seed; unset, the run's. C1.U: lulc_rows
LULC_ROWS = ("map",)                                # thread1.replay.lulc_rows: LULC's ids on map_c's map slot
TASK_KEYS = ("config", "exposure", "overrides")
TASK_OPTIONAL = ("subset", "subset_sha256")         # the scaling plan's label shares: both or neither (THE LABEL SHARES)


def stream_of_task(task: str) -> Tuple[str, ...]:
    return BEN_STREAMS if task == "ben" else (task,)


def task_of_stream(stream: str) -> Optional[str]:
    if stream in BEN_STREAMS:
        return "ben"
    return stream if stream in SEG_TASKS or stream in EXTRA_TASKS else None


# --------------------------------------------------------------------------- the block
@dataclass(frozen=True)
class TaskEntry:
    name: str
    config: str
    exposure: int
    overrides: Tuple[str, ...] = ()
    subset: Optional[str] = None                     # a pinned file of training samples (THE LABEL SHARES)
    subset_sha256: Optional[str] = None


@dataclass(frozen=True)
class Thread1Config:
    """The `thread1` block (module docstring)."""
    updates: int
    tokens_cap: int
    task_slots: Optional[int]
    train_tasks: bool
    as_replay: Tuple[str, ...]
    first_epoch: int
    replay_record: Optional[str]
    tasks: Tuple[TaskEntry, ...]
    replay_seed: Optional[int] = None                # thread1.replay.seed; None: the run's seed
    replay_lulc_rows: Optional[str] = None           # thread1.replay.lulc_rows; None: LULC's own rows

    @classmethod
    def from_cfg(cls, cfg) -> "Thread1Config":
        from omegaconf import OmegaConf
        raw = cfg.get("thread1", None)
        if raw is None:
            raise ValueError(f"dataset {DATASET} needs a thread1 block")
        if OmegaConf.is_config(raw):
            raw = OmegaConf.to_container(raw, resolve=True)
        raw = dict(raw)
        unknown = sorted(set(raw) - set(BLOCK_KEYS))
        missing = [k for k in BLOCK_KEYS if k not in raw]
        if unknown or missing:
            raise ValueError(f"thread1: unknown keys {unknown}, missing keys {missing} (keys: {list(BLOCK_KEYS)})")
        rep = dict(raw["replay"] or {})
        if not set(REPLAY_KEYS) <= set(rep) or not set(rep) <= set(REPLAY_KEYS) | set(REPLAY_OPTIONAL):
            raise ValueError(f"thread1.replay must hold {list(REPLAY_KEYS)} and may hold {list(REPLAY_OPTIONAL)}, "
                             f"got {sorted(rep)}")
        tasks = []
        for name, t in (raw["tasks"] or {}).items():
            t = dict(t or {})
            if not set(TASK_KEYS) <= set(t) or not set(t) <= set(TASK_KEYS) | set(TASK_OPTIONAL):
                raise ValueError(f"thread1.tasks.{name} must hold {list(TASK_KEYS)} and may hold {list(TASK_OPTIONAL)}, "
                                 f"got {sorted(t)}")
            sub = {k: t.get(k, None) for k in TASK_OPTIONAL}
            if any(v is None for v in sub.values()) and any(v is not None for v in sub.values()):
                raise ValueError(f"thread1.tasks.{name}: subset and subset_sha256 go together, got {sub}")
            tasks.append(TaskEntry(name=str(name), config=str(t["config"]), exposure=_int(t["exposure"], f"{name}.exposure"),
                                   overrides=tuple(str(o) for o in (t["overrides"] or ())),
                                   subset=None if sub["subset"] is None else str(sub["subset"]),
                                   subset_sha256=None if sub["subset_sha256"] is None else str(sub["subset_sha256"])))
        slots = raw["task_slots"]
        out = cls(updates=_int(raw["updates"], "updates"), tokens_cap=_int(raw["tokens_cap"], "tokens_cap"),
                  task_slots=None if slots is None else _int(slots, "task_slots"),
                  train_tasks=_bool(raw["train_tasks"], "train_tasks"),
                  as_replay=tuple(str(x) for x in (raw["as_replay"] or ())),
                  first_epoch=_int(rep["first_epoch"], "replay.first_epoch", lo=0),
                  replay_record=None if rep["record"] is None else str(rep["record"]),
                  tasks=tuple(sorted(tasks, key=lambda e: ALL_TASKS.index(e.name) if e.name in ALL_TASKS else 99)),
                  replay_seed=None if rep.get("seed") is None else _int(rep["seed"], "replay.seed", lo=0),
                  replay_lulc_rows=None if rep.get("lulc_rows") is None else str(rep["lulc_rows"]))
        out.validate()
        return out

    def validate(self) -> None:
        names = [t.name for t in self.tasks]
        bad = [n for n in names if n not in ALL_TASKS]
        if bad:
            raise ValueError(f"thread1.tasks: unknown tasks {bad} (known: {list(ALL_TASKS)})")
        if not names:
            raise ValueError("thread1.tasks is empty: every arm evaluates its tasks, and M1's schedule is theirs")
        for t in self.tasks:
            if t.exposure < 1:
                raise ValueError(f"thread1.tasks.{t.name}.exposure must be >= 1")
            if t.subset is not None and t.name not in TASKS:
                raise ValueError(f"thread1.tasks.{t.name}: a subset is for {list(TASKS)} only")
        if not set(self.as_replay) <= set(names):
            raise ValueError(f"thread1.as_replay {list(self.as_replay)} names tasks outside thread1.tasks {names}")
        if len(set(self.as_replay)) != len(self.as_replay):
            raise ValueError(f"thread1.as_replay repeats a task: {list(self.as_replay)}")
        if not self.train_tasks and (self.as_replay or self.task_slots is not None):
            raise ValueError("thread1.train_tasks false (replay only) takes no as_replay and task_slots null")
        if self.task_slots is not None and self.task_slots < 1:
            raise ValueError("thread1.task_slots must be null or >= 1")
        if self.replay_lulc_rows is not None and self.replay_lulc_rows not in LULC_ROWS:
            raise ValueError(f"thread1.replay.lulc_rows must be unset or one of {list(LULC_ROWS)}, not {self.replay_lulc_rows!r}")

    def task(self, name: str) -> TaskEntry:
        for t in self.tasks:
            if t.name == name:
                return t
        raise KeyError(name)

    def trained(self) -> Tuple[str, ...]:
        """The tasks whose examples this arm trains on."""
        if not self.train_tasks:
            return ()
        return tuple(t.name for t in self.tasks if t.name not in self.as_replay)

    def record(self) -> Dict:
        replay = {"first_epoch": self.first_epoch, "record": self.replay_record}
        if self.replay_seed is not None:                 # unset, the record is the one runs before C1.5 wrote
            replay["seed"] = self.replay_seed
        if self.replay_lulc_rows is not None:            # unset, the record is the one runs before C1.U's U4 wrote
            replay["lulc_rows"] = self.replay_lulc_rows
        return {"updates": self.updates, "tokens_cap": self.tokens_cap, "task_slots": self.task_slots,
                "train_tasks": self.train_tasks, "as_replay": list(self.as_replay),
                "replay": replay,
                "tasks": {t.name: {"config": t.config, "exposure": t.exposure, "overrides": list(t.overrides),
                                   **({} if t.subset is None else {"subset": t.subset, "subset_sha256": t.subset_sha256})}
                          for t in self.tasks}}      # unset, the record runs before the label shares wrote


def _int(v, what: str, lo: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"thread1.{what} must be an integer >= {lo}, got {v!r}")
    return int(v)


def _bool(v, what: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"thread1.{what} must be true or false, got {v!r}")
    return v


# --------------------------------------------------------------------------- composing the specialists
def compose(name: str, overrides: Sequence[str] = ()):
    """A config of conf/pretrain_vision by name: inside pretrain.py's Hydra app through its GlobalHydra, else in a
    context of its own (gates, scripts)."""
    from hydra import compose as h_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    if GlobalHydra.instance().is_initialized():
        return h_compose(config_name=name, overrides=list(overrides))
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return h_compose(config_name=name, overrides=list(overrides))


def task_overrides(entry: TaskEntry, seed: int, vocab_size: int) -> List[str]:
    """The overrides a task's specialist config is composed with: the run's seed and, for the maps, the run's table
    (the size names the map layout, map_vocab.for_total). BEN's ids are ben_vocab_nc's at any size. Then the entry's
    own (site roots, say)."""
    out = [f"seed={int(seed)}"]
    if entry.name in SEG_TASKS or entry.name == MM5B:
        out.append(f"model_config.vocab_size={int(vocab_size)}")
    return out + list(entry.overrides)


def task_config(entry: TaskEntry, seed: int, vocab_size: int):
    tcfg = compose(entry.config, task_overrides(entry, seed, vocab_size))
    want = "ben_multimodal" if entry.name == "ben" else "geobench_seg"
    if tcfg.get("dataset") != want:
        raise ValueError(f"thread1.tasks.{entry.name}: {entry.config} is dataset {tcfg.get('dataset')!r}, not {want}")
    if (entry.name in SEG_TASKS or entry.name == MM5B) and str((tcfg.get("seg") or {}).get("task")) != entry.name:
        raise ValueError(f"thread1.tasks.{entry.name}: {entry.config} is task {(tcfg.get('seg') or {}).get('task')!r}")
    return tcfg


def replay_config(cfg):
    """The run's config as the temporal dataset reads it: N6's arm, which the M arms inherit, as dataset
    terramesh_temporal, at thread1.replay.seed when the block sets it (the replay's draws and N6's eval sets; the
    tasks and the trainer keep the run's seed)."""
    from omegaconf import OmegaConf
    c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    c.dataset = "terramesh_temporal"
    s = Thread1Config.from_cfg(cfg).replay_seed
    if s is not None:
        c.seed = int(s)
    return c


# --------------------------------------------------------------------------- streams
class LulcRowsToMap:
    """thread1.replay.lulc_rows: map (module docstring, Ids): a replay micro-batch with LULC's ids moved onto map_c's
    b4375_224 slot, in input_ids and labels; the other keys as served."""

    def __init__(self):
        from eo.data import map_vocab as MV
        from eo.data import temporal_vocab_nc as TV
        m = TV.get_modality("LULC")
        off, n = MV.LAYOUT_C.slot(MV.COMPACT_ARM)
        if int(m.codebook_size) != int(n):
            raise RuntimeError(f"LULC holds {m.codebook_size} codes, map_c's {MV.COMPACT_ARM} slot {n}: no shared rows")
        self.lo, self.n, self.shift = int(m.codebook_offset), int(n), int(off) - int(m.codebook_offset)

    def __call__(self, mb: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = dict(mb)
        for k in ("input_ids", "labels"):
            t = mb[k]
            out[k] = torch.where((t >= self.lo) & (t < self.lo + self.n), t + self.shift, t)
        return out


class LulcRowsEval(Dataset):
    """A temporal eval set served through LulcRowsToMap."""

    def __init__(self, ds, remap: LulcRowsToMap):
        super().__init__()
        self.ds, self.remap = ds, remap
        if hasattr(ds, "collate_fn"):
            self.collate_fn = ds.collate_fn

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i):
        return self.remap(self.ds[i])


class ReplayQueue:
    """N6's micro-batches of one kind from draw epoch `first` on, in N6's index order (module docstring)."""

    def __init__(self, mm, kind: str, first_epoch: int, remap: Optional[LulcRowsToMap] = None):
        if kind not in REPLAY:
            raise ValueError(kind)
        self.mm, self.kind, self.first, self.remap = mm, kind, int(first_epoch), remap
        self.per_epoch = int(mm.n_single if kind == "single" else mm.n_temporal)
        if self.per_epoch < 1:
            raise ValueError(f"N6's epoch holds no {kind} micro-batch")
        self._idx: Tuple[int, Optional[np.ndarray]] = (-1, None)

    def indices(self, epoch: int) -> np.ndarray:
        """N6's indices of this kind in draw epoch `epoch`, in index order."""
        if self._idx[0] != int(epoch):
            a = self.mm.assignment(int(epoch))
            self._idx = (int(epoch), np.flatnonzero(a < 0) if self.kind == "single" else np.flatnonzero(a >= 0))
        return self._idx[1]

    def locate(self, q: int) -> Tuple[int, int]:
        """(N6's draw epoch, N6's index) of this queue's q-th micro-batch."""
        e = self.first + int(q) // self.per_epoch
        return e, int(self.indices(e)[int(q) % self.per_epoch])

    def members(self, q: int) -> List[Tuple[int, int]]:
        return [self.locate(q)]

    def microbatch(self, q: int) -> Dict[str, torch.Tensor]:
        e, i = self.locate(q)
        self.mm.set_draw_epoch(e)
        out = self.mm[i]
        return out if self.remap is None else self.remap(out)


class SegStream:
    """A map task's examples in its specialist's order: example g is epoch g // E's (g % E)-th, E the epoch size."""

    def __init__(self, seg, exposure: int, cap: int):
        self.seg, self.exposure = seg, int(exposure)
        self.E = len(seg)
        self.passes = getattr(seg, "passes", None)       # a SegSubsetDataset: its subset served `passes` times an epoch
        self.length = int(seg.required)
        self.per = int(cap) // self.length
        if self.per < 1:
            raise ValueError(f"{seg.spec.task}: one example of {self.length} tokens exceeds tokens_cap {cap}")
        self.total = math.ceil(self.exposure / self.per)
        self._order: Tuple[int, Optional[np.ndarray]] = (-1, None)

    def order(self, e: int) -> np.ndarray:
        if self._order[0] != int(e):
            self._order = (int(e), self.seg.order(int(e)))
        return self._order[1]

    def members(self, m: int) -> List[Tuple[int, int]]:
        """(epoch, sample id) of micro-batch m's examples."""
        lo, hi = int(m) * self.per, min((int(m) + 1) * self.per, self.exposure)
        if not 0 <= lo < hi:
            raise IndexError(m)
        if self.passes is None:
            return [(g // self.E, int(self.order(g // self.E)[g % self.E])) for g in range(lo, hi)]
        # a subset (THE LABEL SHARES): position i of epoch e is pass p = e R + i // n, its (i % n)-th sample, and the
        # view is drawn at p (seg_subset.SegSubsetDataset.view_at); with the whole set as the subset, p = e and the same
        n = len(self.seg.samples)
        out = []
        for g in range(lo, hi):
            e, i = divmod(g, self.E)
            j, at = divmod(i, n)
            p = e * self.passes + j
            out.append((p, int(self.seg.pass_order(p)[at])))
        return out

    def example(self, epoch: int, sample: int) -> Dict[str, torch.Tensor]:
        self.seg.set_draw_epoch(int(epoch))            # the specialist's groups at e (a date curriculum)
        return self.seg.sequence(self.seg.draw_view(int(sample), int(epoch)))

    def microbatch(self, m: int) -> Dict[str, torch.Tensor]:
        return stack_trim([self.example(e, s) for e, s in self.members(m)])

    def record(self) -> Dict:
        spec = asdict(self.seg.spec)
        spec.pop("root", None)                          # a site path (module docstring, THE RECORD)
        return {"spec": json.loads(json.dumps(spec, default=str)), "seed": int(self.seg.seed),
                "batch": int(self.seg.batch), "samples": int(len(self.seg.samples)), "epoch_size": self.E,
                "length": self.length, "per": self.per, "exposure": self.exposure,
                "epochs": self.exposure / self.E, "microbatches": self.total,
                **({} if self.passes is None else
                   {"subset": {"file": Path(str(self.seg.subset_path)).name, "sha256": self.seg.subset_sha256,
                               "n": int(len(self.seg.samples)), "n_total": int(self.seg.subset["n_total"]),
                               "passes": int(self.passes)}})}


class BenStreams:
    """BEN's examples by input count (module docstring): `items[c]` is (n_c, 2) of (epoch, position) in order."""

    def __init__(self, ben, exposure: int, cap: int, subset: Optional[Tuple[str, str]] = None):
        from eo.data import ben_dataset as B
        if ben.oversample:
            raise ValueError("thread1: BEN with ben.oversample is not supported (one example per row and epoch)")
        if ben.teacher is not None or ben.prompts_only or ben.condition != "random":
            raise ValueError("thread1: BEN's training role must be the specialist's own (random condition, true labels)")
        self.ben, self.exposure = ben, int(exposure)
        self.subset = None if subset is None else load_ben_subset(subset[0], subset[1], ben)
        # the positions served: every row, or the subset's (THE LABEL SHARES); epoch b permutes them, so with every row
        # as the subset the stream is the full one, index for index
        self.pos = np.arange(len(ben), dtype=np.int64) if self.subset is None else self.subset["positions"]
        self.n = len(self.pos)
        n_lab = np.array([bin(int(m)).count("1") for m in ben.labels19[ben.rows]])
        self.max_classes = int(n_lab.max())
        date = B.DATE_WIDTH if ben.date != "none" else 0
        self.length = {c: date + c * B.INPUT_WIDTH + 2 + self.max_classes for c in (1, 2)}
        if self.length[2] > int(ben.max_length):
            raise RuntimeError(f"BEN's longest two-input example ({self.length[2]}) exceeds its max_length {ben.max_length}")
        self.per = {c: int(cap) // self.length[c] for c in (1, 2)}
        if min(self.per.values()) < 1:
            raise ValueError(f"BEN: an example of {self.length[2]} tokens exceeds tokens_cap {cap}")
        lists: Dict[int, list] = {1: [], 2: []}
        for b in range(math.ceil(self.exposure / self.n)):
            take = self.permutation(b)[: self.exposure - b * self.n]
            ben.set_epoch(b)
            k = np.array([len(ben.inputs_for(int(p))) for p in take])
            if not np.isin(k, (1, 2)).all():
                raise RuntimeError("BEN: an example with neither one nor two inputs")
            for c in (1, 2):
                sel = take[k == c]
                lists[c].append(np.stack([np.full(len(sel), b, dtype=np.int64), sel.astype(np.int64)], 1))
        self.items = {c: np.concatenate(lists[c]) if lists[c] else np.zeros((0, 2), np.int64) for c in (1, 2)}
        self.total = {c: math.ceil(len(self.items[c]) / self.per[c]) for c in (1, 2)}

    def permutation(self, b: int) -> np.ndarray:
        return self.pos[np.random.default_rng([int(self.ben.seed), BEN_KEY, int(b)]).permutation(self.n)]

    def stream(self, c: int) -> "BenStream":
        return BenStream(self, c)

    def record(self) -> Dict:
        b = self.ben
        return {"source": b.source, "role": b.role, "conditions": list(b.conditions), "date": b.date, "order": b.order,
                "dihedral": bool(b.dihedral), "loss_on": b.loss_on, "seed": int(b.seed), "rows": int(self.n),
                "max_length": int(b.max_length), "max_classes": self.max_classes,
                "length": {f"ben{c}": self.length[c] for c in (1, 2)}, "per": {f"ben{c}": self.per[c] for c in (1, 2)},
                "examples": {f"ben{c}": int(len(self.items[c])) for c in (1, 2)}, "exposure": self.exposure,
                "epochs": self.exposure / self.n, "microbatches": {f"ben{c}": self.total[c] for c in (1, 2)},
                **({} if self.subset is None else
                   {"subset": {k: self.subset[k] for k in ("file", "sha256", "n", "n_total")}})}


def load_ben_subset(path: str, sha256: str, ben) -> Dict:
    """A BEN subset file (eo/experiments/paper_c/scaling_subsets.py; seg_subset.load's keys, sample_idx = positions in
    BEN's index, `ben.rows` values), after its checks: the hash, task "ben", split "train", n distinct rows, n_total the
    training role's row count, every row one of the role's. Returns the record with `positions` (into ben.rows), sorted."""
    from eo.data import seg_subset
    d = seg_subset.load(path, sha256, "ben")
    ids = np.asarray(d["sample_idx"], np.int64)
    rows = np.asarray(ben.rows, np.int64)
    if int(d["n_total"]) != len(rows):
        raise ValueError(f"{path}: a subset of {d['n_total']} rows, BEN's training role has {len(rows)}")
    where = {int(r): i for i, r in enumerate(rows)}
    missing = [int(x) for x in ids if int(x) not in where]
    if missing:
        raise ValueError(f"{path}: {len(missing)} rows are not training rows of BEN, e.g. {missing[:3]}")
    return {"file": Path(path).name, "sha256": sha256, "n": int(len(ids)), "n_total": int(len(rows)),
            "positions": np.sort(np.array([where[int(x)] for x in ids], np.int64))}


class BenStream:
    """One of BEN's two streams: micro-batch m holds items[c][m * per: (m + 1) * per]."""

    def __init__(self, parent: BenStreams, c: int):
        self.parent, self.c = parent, int(c)
        self.per, self.total = parent.per[self.c], parent.total[self.c]

    def members(self, m: int) -> List[Tuple[int, int]]:
        it = self.parent.items[self.c][int(m) * self.per: (int(m) + 1) * self.per]
        if not len(it) or m < 0:
            raise IndexError(m)
        return [(int(e), int(p)) for e, p in it]

    def example(self, epoch: int, pos: int) -> Dict[str, torch.Tensor]:
        ben = self.parent.ben
        ben.set_epoch(int(epoch))
        return ben[int(pos)]

    def microbatch(self, m: int) -> Dict[str, torch.Tensor]:
        return stack_trim([self.example(e, p) for e, p in self.members(m)])


# --------------------------------------------------------------------------- the schedule
@dataclass
class Schedule:
    codes: np.ndarray          # (U * M,) int8: ALL_STREAMS index of each micro-batch, in index order
    ordinals: np.ndarray       # (U * M,) int64: its ordinal within its stream
    task_slots: np.ndarray     # (U,) task slots of each update (before as_replay)
    totals: Dict[str, int]     # micro-batches each stream serves
    updates: int
    microbatches: int

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.codes, dtype=np.int8).tobytes())
        h.update(np.ascontiguousarray(self.ordinals, dtype=np.int64).tobytes())
        return h.hexdigest()

    def record(self) -> Dict:
        return {"totals": dict(self.totals), "task_slots_per_update": [int(self.task_slots.min()),
                                                                       int(self.task_slots.max())],
                "sha256": self.sha256()}


def swrr(weights: Sequence[int]) -> np.ndarray:
    """Smooth weighted round robin over sum(weights) picks: each k picked exactly weights[k] times, spread evenly;
    ties go to the earlier k."""
    w = np.asarray([int(x) for x in weights], dtype=np.int64)
    if (w < 0).any():
        raise ValueError(f"negative weight in {w.tolist()}")
    W = int(w.sum())
    cur = np.zeros_like(w)
    out = np.empty(W, dtype=np.int64)
    for j in range(W):
        cur += w
        k = int(np.argmax(cur))
        out[j] = k
        cur[k] -= W
    if not np.array_equal(np.bincount(out, minlength=len(w)), w):
        raise RuntimeError("smooth weighted round robin missed a total")
    return out


def build_schedule(task_totals: Mapping[str, int], updates: int, microbatches: int, task_slots: Optional[int],
                   train_tasks: bool, as_replay: Sequence[str] = ()) -> Schedule:
    """The (update, slot) -> stream table (module docstring, THE SCHEDULE). `task_totals`: micro-batches per task
    stream (TASK_STREAMS names), including the as_replay tasks', whose slots become replay."""
    U, M = int(updates), int(microbatches)
    names = [s for s in ALL_TASK_STREAMS if s in task_totals]
    weights = [int(task_totals[s]) for s in names]
    T = int(sum(weights)) if train_tasks else 0
    if not train_tasks:
        n_u = np.zeros(U, dtype=np.int64)
    elif task_slots is None:
        u = np.arange(U + 1, dtype=np.int64)
        n_u = np.diff((u * T) // U)
    else:
        if T > U * int(task_slots):
            raise ValueError(f"the tasks need {T:,} micro-batches, more than {U:,} updates x {task_slots} task slots = "
                             f"{U * int(task_slots):,}: lengthen the run, cut an exposure, or set task_slots null")
        n_u = np.full(U, int(task_slots), dtype=np.int64)
        spare = U * int(task_slots) - T
        if spare:
            names, weights = names + [SPARE], weights + [spare]
    if int(n_u.max(initial=0)) > M:
        raise ValueError(f"an update needs {int(n_u.max())} task slots, more than its {M} micro-batches")
    picks = swrr(weights) if train_tasks and weights else np.zeros(0, dtype=np.int64)
    if len(picks) != int(n_u.sum()):
        raise RuntimeError(f"{len(picks)} picks for {int(n_u.sum())} task slots")
    relabel = {s for t in as_replay for s in stream_of_task(t)} | {SPARE}
    codes = np.empty(U * M, dtype=np.int8)
    j = r = 0
    for u in range(U):
        for k in range(M):
            name = None
            if k < n_u[u]:
                name = names[int(picks[j])]
                j += 1
                if name in relabel:
                    name = None
            if name is None:
                name = REPLAY[r % 2]
                r += 1
            codes[u * M + k] = ALL_STREAMS.index(name)
    ordinals = np.empty(U * M, dtype=np.int64)
    totals = {}
    for c, s in enumerate(ALL_STREAMS):
        at = np.flatnonzero(codes == c)
        ordinals[at] = np.arange(len(at))
        if len(at):
            totals[s] = int(len(at))
    for s in names:
        if s in ALL_STREAMS and s not in relabel and train_tasks and totals.get(s, 0) != int(task_totals[s]):
            raise RuntimeError(f"stream {s}: {totals.get(s, 0)} slots for {task_totals[s]} micro-batches")
    return Schedule(codes=codes, ordinals=ordinals, task_slots=n_u, totals=totals, updates=U, microbatches=M)


# --------------------------------------------------------------------------- the training set
class Thread1Mixture(Dataset):
    """The M arms' training set (module docstring)."""

    collate_fn = staticmethod(unwrap_microbatch)
    orders_itself = True
    data_settings: Optional[Dict] = None

    def __init__(self, tc: Thread1Config, schedule: Schedule, streams: Mapping[str, object]):
        super().__init__()
        self.tc, self.schedule, self.streams = tc, schedule, dict(streams)
        for s, n in schedule.totals.items():
            if s not in self.streams:
                raise ValueError(f"the schedule serves stream {s}, which was not built")
            tot = getattr(self.streams[s], "total", None)
            if tot is not None and n > tot:
                raise ValueError(f"the schedule takes {n} micro-batches of {s}, which has {tot}")

    @property
    def updates(self) -> int:
        return self.schedule.updates

    @property
    def microbatches_per_update(self) -> int:
        return self.schedule.microbatches

    def __len__(self) -> int:
        return self.schedule.updates * self.schedule.microbatches

    def stream_at(self, i: int) -> Tuple[str, int]:
        if not 0 <= int(i) < len(self):
            raise IndexError(i)
        return ALL_STREAMS[int(self.schedule.codes[int(i)])], int(self.schedule.ordinals[int(i)])

    def describe(self, i: int) -> Dict:
        """Index i's update, slot, stream, ordinal and members: (N6 epoch, N6 index) for replay, (epoch, sample or
        position) for a task."""
        s, q = self.stream_at(i)
        return {"index": int(i), "update": int(i) // self.schedule.microbatches,
                "slot": int(i) % self.schedule.microbatches, "stream": s, "ordinal": q,
                "members": self.streams[s].members(q)}

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        s, q = self.stream_at(i)
        out = self.streams[s].microbatch(q)
        if tuple(sorted(out)) != tuple(sorted(KEYS)):
            raise RuntimeError(f"stream {s} served keys {sorted(out)}")
        return out

    def epoch_callback(self, verbose: bool = True) -> "Thread1Callback":
        return Thread1Callback(self, verbose)


class Thread1Callback(TrainerCallback):
    """Checks, at HF's epoch start, that HF's epoch is the whole mixture (one micro-batch per index, M of them an
    update) and that the loader unwraps micro-batches. The mixture holds no epoch state, so nothing is set."""

    def __init__(self, dataset: Thread1Mixture, verbose: bool = True):
        self.dataset, self.verbose = dataset, bool(verbose)

    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kwargs):
        ds = self.dataset
        if int(args.max_steps) > ds.updates:
            raise RuntimeError(f"max_steps {args.max_steps} > the mixture's {ds.updates} updates: HF would serve it again")
        checked = ""
        if train_dataloader is not None:
            n, ga = len(train_dataloader), int(args.gradient_accumulation_steps)
            if ga != ds.microbatches_per_update or n != len(ds) or n // ga != ds.updates:
                raise RuntimeError(f"HF's epoch is {n} micro-batches / {ga} accumulation; the mixture is {ds.updates} "
                                   f"updates of {ds.microbatches_per_update}: total_batch_size must be "
                                   f"{ds.microbatches_per_update} and per_device_train_batch_size 1, on one process")
            collate = getattr(train_dataloader, "collate_fn", None)
            if collate is not unwrap_microbatch:
                raise RuntimeError(f"the training loader collates with {getattr(collate, '__name__', collate)!r}, "
                                   f"not unwrap_microbatch")
            checked = f"; HF's epoch {n} micro-batches / {ga} = {n // ga} updates; collator {collate.__name__}"
        if self.verbose and getattr(state, "is_world_process_zero", True):
            print(f"Thread1Callback: global_step {int(state.global_step)} -> index {int(state.global_step) * ds.microbatches_per_update}"
                  f" of {len(ds)}{checked}", flush=True)


# --------------------------------------------------------------------------- eval sets
class ExampleMicrobatches(Dataset):
    """A per-example eval set in micro-batches of `per` consecutive examples, each cut to its longest real one."""

    collate_fn = staticmethod(unwrap_microbatch)

    def __init__(self, ds, per: int):
        super().__init__()
        if int(per) < 1:
            raise ValueError("per must be >= 1")
        self.ds, self.per = ds, int(per)

    def __len__(self) -> int:
        return math.ceil(len(self.ds) / self.per)

    def __getitem__(self, m: int) -> Dict[str, torch.Tensor]:
        lo, hi = int(m) * self.per, min((int(m) + 1) * self.per, len(self.ds))
        if not 0 <= lo < hi:
            raise IndexError(m)
        return stack_trim([self.ds[j] for j in range(lo, hi)])


# --------------------------------------------------------------------------- builders (pretrain.py)
def _check_run(cfg, tc: Thread1Config) -> Tuple[int, int, int]:
    for key in ("per_device_train_batch_size", "per_device_eval_batch_size"):
        if int(cfg.get(key) or 0) != 1:
            raise ValueError(f"{key} must be 1: one index of the mixture is one micro-batch")
    M = int(cfg.get("total_batch_size"))
    steps = int(cfg.get("num_train_steps"))
    if steps > tc.updates:
        raise ValueError(f"num_train_steps {steps} > thread1.updates {tc.updates}: HF would serve the mixture again")
    # MoR task mixture (P0, 2026-12-07; docs plan mor_task_mixture): a token-choice MoR arm trains on the mixture too, since
    # MoRTrainer and the token-choice layer honour training.loss_per_microbatch (gate verify_mor_mx.py MX3). Expert-choice
    # and a recursive model without a router stay refused.
    mor, rec = (cfg.get("mor") or {}), (cfg.get("recursive") or {})
    if mor.get("enable") and mor.get("type") == "expert":
        # 2027-01-02: expert choice, only in the settings gate verify_mor_expert.py covers (eo/train/expert_choice.py)
        from eo.train.expert_choice import config_problems
        problems = config_problems(cfg)
        if problems:
            raise ValueError("the Thread 1 mixture trains an expert-choice MoR only in its tested settings: " + "; ".join(problems))
    elif mor.get("enable") and (mor.get("type") != "token" or not rec.get("enable")):
        raise ValueError("the Thread 1 mixture trains the vanilla arm or a token-choice MoR (mor.type token, recursive)")
    if rec.get("enable") and not mor.get("enable"):
        raise ValueError("the Thread 1 mixture trains the vanilla arm or a token-choice MoR, not a recursive model without "
                         "a router")
    if (cfg.get("training") or {}).get("loss_per_microbatch", False) is not True:
        raise ValueError("the Thread 1 mixture weighs each micro-batch once: training.loss_per_microbatch must be true "
                         "(under HF's default every labelled token weighs alike, and BEN gets 0.26% of the gradient)")
    vocab = int(cfg.model_config.vocab_size)
    from eo.data import map_vocab as MV
    if MV.for_total(vocab).name != MV.COMPACT:
        raise ValueError(f"the Thread 1 mixture is on the compact map layout ({MV.TOTAL_VOCAB_SIZE_C}), not {vocab}")
    return M, steps, vocab


def build_tasks(cfg, tc: Thread1Config, seed: int, vocab: int) -> Tuple[Dict[str, object], Dict[str, Dict], Dict]:
    """(streams by name, records by task, composed configs by task) for every task in the block."""
    from eo.data import ben_dataset as B
    from eo.data import seg_dataset as SD
    streams, records, configs = {}, {}, {}
    cap = tc.tokens_cap
    for entry in tc.tasks:
        tcfg = task_config(entry, seed, vocab)
        configs[entry.name] = tcfg
        if entry.name == "ben":
            bcfg = tcfg.get("ben") or {}
            if (bcfg.get("output", None) or "set") != "set" or bcfg.get("unlab", None):
                raise ValueError(f"thread1: BEN's config {entry.config} is not the label-set design")
            role = bcfg.get("train_role", None) or "train"
            ben = B.from_config(tcfg, role, max_length=int(tcfg.max_length))
            bs = BenStreams(ben, entry.exposure, cap,
                            subset=None if entry.subset is None else (entry.subset, entry.subset_sha256))
            for c in (1, 2):
                streams[f"ben{c}"] = bs.stream(c)
            records["ben"] = {"config": entry.config, "overrides": task_overrides(entry, seed, vocab), **bs.record()}
        elif entry.name == MM5B:                         # MM-5B's five formats (module docstring, mm5b)
            from eo.data import mm5b_dataset as M5
            spec = M5.spec_from_cfg(tcfg, "train")
            seg = M5.MM5BDataset(spec, max_length=None, seed=int(tcfg.get("seed", 42)),
                                 batch=int(tcfg.get("total_batch_size") or 1))
            if int(seg.lay.total) != vocab:
                raise RuntimeError(f"{entry.name}: the specialist's map layout is {seg.lay.name} ({seg.lay.total}), "
                                   f"not the run's {vocab}")
            st = SegStream(seg, entry.exposure, cap)
            streams[entry.name] = st
            records[entry.name] = {"config": entry.config, "overrides": task_overrides(entry, seed, vocab),
                                   **st.record()}
        else:
            spec = SD.spec_from_cfg(tcfg, "train")       # refuses a specialist config naming seg.subset (seg_subset.py)
            kw = dict(max_length=None, seed=int(tcfg.get("seed", 42)), batch=int(tcfg.get("total_batch_size") or 1))
            if entry.subset is None:
                seg = SD.SegDataset(spec, **kw)
            else:                                         # THE LABEL SHARES: the block's pinned subset
                from eo.data import seg_subset
                seg = seg_subset.SegSubsetDataset(spec, entry.subset, entry.subset_sha256, **kw)
                seg.subset_path = entry.subset
            if int(seg.lay.total) != vocab:
                raise RuntimeError(f"{entry.name}: the specialist's map layout is {seg.lay.name} ({seg.lay.total}), "
                                   f"not the run's {vocab}")
            st = SegStream(seg, entry.exposure, cap)
            streams[entry.name] = st
            records[entry.name] = {"config": entry.config, "overrides": task_overrides(entry, seed, vocab),
                                   **st.record()}
    return streams, records, configs


def task_totals(streams: Mapping[str, object]) -> Dict[str, int]:
    return {s: int(streams[s].total) for s in ALL_TASK_STREAMS if s in streams}


def check_replay_record(tc: Thread1Config, settings: Mapping) -> Optional[Dict]:
    """The replay's settings must equal N6's record, when the block names it. Raises RuntimeError."""
    from eo.data import temporal_dataset as T
    if tc.replay_record is None:
        return None
    p = Path(tc.replay_record)
    if not p.is_file():
        raise FileNotFoundError(f"thread1.replay.record {p} does not exist")
    rec = json.loads(p.read_text())
    changes = T.data_record_changes(rec, settings)
    if changes:
        raise RuntimeError(f"the replay is not N6's data: {p} records {changes[:6]}")
    return rec


@dataclass
class Plan:
    """Everything the mixture is, short of the replay's train root: what preflight and branch.py compute."""
    tc: Thread1Config
    microbatches: int
    vocab: int
    seed: int
    replay_cfg: object
    replay_settings: Dict
    task_streams: Dict[str, object]
    task_records: Dict[str, Dict]
    schedule: Schedule
    settings: Dict


def plan(cfg) -> Plan:
    """The block read and checked, the replay's settings (checked against N6's record), the tasks' streams and the
    schedule, and the data settings the run records. Builds the task datasets, never the replay."""
    from eo.data import temporal_dataset as T
    tc = Thread1Config.from_cfg(cfg)
    M, _, vocab = _check_run(cfg, tc)
    seed = int(cfg.get("seed", 42))
    rcfg = replay_config(cfg)
    T.validate_config(rcfg)
    replay_settings = T.data_settings(rcfg)
    check_replay_record(tc, replay_settings)
    tstreams, records, _ = build_tasks(cfg, tc, seed, vocab)
    sched = build_schedule(task_totals(tstreams), tc.updates, M, tc.task_slots, tc.train_tasks, tc.as_replay)
    settings = json.loads(json.dumps({
        "dataset": DATASET, "thread1": tc.record(), "replay": replay_settings, "tasks": records,
        "schedule": sched.record(), "total_batch_size": M, "max_length": int(cfg.max_length), "seed": seed,
        "vocab_size": vocab}))
    return Plan(tc=tc, microbatches=M, vocab=vocab, seed=seed, replay_cfg=rcfg, replay_settings=replay_settings,
                task_streams=tstreams, task_records=records, schedule=sched, settings=settings)


def run_dir_of(cfg) -> Path:
    """The run directory pretrain.py writes into (SAVE_DIR/pretrain/<output_dir>)."""
    from paths import SAVE_DIR
    return Path(SAVE_DIR) / "pretrain" / str(cfg.output_dir)


def build_train(cfg) -> Thread1Mixture:
    """pretrain.py's builder (lm_dataset/load_dataset.py, dataset thread1_mix). On a resume, eo/train/branch.py's
    check_resume runs first: a run directory holding a checkpoint but no data record is refused, and so is a branch
    whose start no longer hashes to its branch.json."""
    from eo.data import temporal_dataset as T
    from eo.train import branch as BR
    from lm_dataset.load_dataset import MULTIMODAL_DATASETS

    p = plan(cfg)
    tc, M, sched = p.tc, p.microbatches, p.schedule
    if cfg.get("output_dir") is not None:
        BR.check_resume(run_dir_of(cfg), p.settings, bool(cfg.get("resume_from_checkpoint")))
    mm = T.build_train(p.replay_cfg, MULTIMODAL_DATASETS["terramesh_temporal"]["root_dir"])
    if int(mm.microbatches_per_step) != M:
        raise RuntimeError(f"the replay's epoch is built for {mm.microbatches_per_step} micro-batches a step, not {M}")
    remap = LulcRowsToMap() if tc.replay_lulc_rows == "map" else None
    streams: Dict[str, object] = {k: ReplayQueue(mm, k, tc.first_epoch, remap) for k in REPLAY}
    streams.update(p.task_streams)
    records = p.task_records
    ds = Thread1Mixture(tc, sched, streams)
    ds.data_settings = p.settings
    reps = {k: sched.totals.get(k, 0) for k in REPLAY}
    last = {k: streams[k].locate(max(reps[k] - 1, 0))[0] for k in REPLAY}
    print(f"Thread 1 mixture: {tc.updates} updates of {M} micro-batches (<= {tc.tokens_cap} tokens each); trained tasks "
          f"{list(tc.trained())}, as replay {list(tc.as_replay)}; task slots an update {sched.task_slots.min()}-"
          f"{sched.task_slots.max()} ({'spread' if tc.task_slots is None else tc.task_slots}); totals {sched.totals}; "
          f"replay from N6's draw epoch {tc.first_epoch} to {last} (single, temporal), {mm.n_single} + {mm.n_temporal} an "
          f"epoch; schedule {sched.sha256()[:12]}")
    for name, r in records.items():
        print(f"  {name}: {json.dumps({k: v for k, v in r.items() if k not in ('spec',)})}")
    return ds


def build_eval(cfg) -> Dict[str, Dataset]:
    """N6's five temporal sets and the tasks' val sets (module docstring, EVAL)."""
    from eo.data import ben_dataset as B
    from eo.data import seg_dataset as SD
    from lm_dataset.load_dataset import _build_temporal

    tc = Thread1Config.from_cfg(cfg)
    _, _, vocab = _check_run(cfg, tc)
    seed = int(cfg.get("seed", 42))
    out = dict(_build_temporal(replay_config(cfg), want="eval"))
    if tc.replay_lulc_rows == "map":
        rm = LulcRowsToMap()
        out = {k: LulcRowsEval(v, rm) for k, v in out.items()}
        print(f"Thread 1 eval: the temporal sets' LULC ids moved by +{rm.shift} onto map_c's map slot (thread1.replay.lulc_rows)")
    for entry in tc.tasks:
        if entry.name in out:
            raise RuntimeError(f"eval set {entry.name} named twice")
        tcfg = task_config(entry, seed, vocab)
        if entry.name == "ben":
            role = (tcfg.get("ben") or {}).get("eval_role", None)
            if role is None:
                raise ValueError(f"{entry.config} has no ben.eval_role")
            ds = B.from_config(tcfg, role, max_length=int(tcfg.max_length))
        elif entry.name == MM5B:                         # MM-5B's selection set: the val role, format mix
            from eo.data import mm5b_dataset as M5
            spec = M5.spec_from_cfg(tcfg, "eval")
            if spec is None:
                raise ValueError(f"{entry.config} has no seg.eval_split")
            ds = M5.MM5BDataset(spec, max_length=None, seed=int(tcfg.get("seed", 42)), batch=1)
        else:
            spec = SD.spec_from_cfg(tcfg, "eval")
            if spec is None:
                raise ValueError(f"{entry.config} has no seg.eval_split")
            ds = SD.SegDataset(spec, max_length=None, seed=int(tcfg.get("seed", 42)), batch=1)
        per = tc.tokens_cap // int(ds.max_length)
        out[entry.name] = ExampleMicrobatches(ds, per)
        print(f"Thread 1 eval {entry.name}: {len(ds)} examples ({entry.config}), {len(out[entry.name])} micro-batches of "
              f"<= {per} at <= {ds.max_length} tokens")
    return out
