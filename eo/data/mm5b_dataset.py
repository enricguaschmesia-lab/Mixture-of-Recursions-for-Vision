# eo/data/mm5b_dataset.py
"""MM-5B's hierarchical maps as sequences: the five formats (Paper C's consistency thread, Step 4, build step 3; `.venv`).

MM-5B (HieraRS, arXiv 2507.08741) labels each Sentinel-2 scene at three levels of a strict tree: L1 (4 classes), L2 (9)
and L3 (18). Its token root (`<root>/mm5b/tok`, built by eo/experiments/paper_c/mm5b_root.py) holds one row per view in
the format SegDataset reads for CloudSen12: views.parquet and inputs.parquet, row-aligned; S2L2A_tok224; and one map
artifact per level, MAP_b4375_224_L1..L3 (the universal map tokenizer's 196 codes of 4,375). A config selects it with
`seg.task: mm5b` and `seg.root` (the directory that holds mm5b/), and seg_dataset.build hands such a config to `build`.

THE SEQUENCES. The crop's S2 block, then n map blocks (1 <= n <= 3), each behind its level's task token
(map_vocab.TASK_TAGS["mm5b"]: L1 -> BO_MAP_SPARE1, L2 -> BO_MAP_LULC, L3 -> BO_MAP_BURNSCARS):

    [BO_S2L2A s1..s196 EO_S2L2A] [BO_MAP_<mm5b_l{l_1}> m1..m196 EO_MAP] ... [BO_MAP_<mm5b_l{l_n}> .. EO_MAP]   198 (n + 1)

  A FORMAT is the ordered tuple of distinct levels written, named by its digits: "1", "2", "3" (D1-D3), "123" (C), and
  F's 15 orders, every ordered non-empty subset ("1", "2", "3" and "123" among them). Aliases: d1, d2, d3, c.
  * Positions run from 0 with no gaps (the lattice with no date block, as CloudSen12's); padding continues the count.
    So every map code sits 198 positions after the same cell in the block before it, and 198 j after its S2 code.
  * Labels: each map block's 196 codes and its EO_MAP. Never the S2 block, never a BO_MAP: the task token is the
    instruction, given at inference, and in F the next level is random.
  * Modality ids: S2L2A's on S2's codes, map_vocab.MAP_MODALITY_ID on each map's codes, 0 on BO, EO and padding
    (assemble_sequence's convention, as SegDataset's).
  * Codes: the level's artifact row of the view, in raster order, cast to int64 before the slot's offset.

THE MIX (format "mix", the default; the plan's 4.9 item 5). On `train`, one example per crop an epoch, in SegDataset's
order (keyed on (seed, epoch)), its view drawn among the crop's 8 as SegDataset draws it: the format changes only which
levels the example writes. The epoch's examples are split EXACTLY over the 19 slots of SLOTS by the largest remainder
(`apportion`): D1, D2 and D3 at 1/6 each, C at 1/4, F's 15 orders at 1/60 each, ties to the earlier slot. The slots are
dealt to the epoch's positions by a permutation keyed on (seed, FORMAT_KEY, epoch) (`deal`). At batch 32 an epoch is
5,280 examples: 880 of each D, 1,320 of C and 88 of each F order. F is uniform over its 15 orders (the plan's 4.14).
  With no format given, `sequence(view)` on `train` takes the format the current draw epoch deals the view's crop, so
  set_draw_epoch(e) and then sequence(draw_view(sample, e)) is epoch e's own example (thread1_mix's SegStream path).

THE SELECTION SET (`val`, the 15 selection scenes; the plan's 4.9 item 12 (a)). With format "mix", each view once, its
format by the same split over the role's views, dealt by a permutation keyed on (EVAL_KEY, FORMAT_KEY), never on the
run's seed: both seeds pick their saves on the same sequences, and the trainer's eval loss over it is the map CE, all
formats pooled. `seg.eval_format` names another.

FIXED FORMATS (a format name): every view of the role under that format. `given` replaces a level's codes (generated
ones, say) and nothing else; `prompt(view, fmt, given)` is the prefix up to and including the task token of the format's
first level not given; `step_positions(fmt, block)` the positions of a block's codes.

CONFIG (dataset geobench_seg, seg.task mm5b): seg.root, seg.arm (b4375_224), seg.frames (single), seg.train_split,
seg.eval_split, seg.format (training; default mix), seg.eval_format (default mix). The map layout comes from the model's
size (map_vocab.for_total): 85,680 is map_c, 161,665 the full one. Refused: any other task, frame or arm; a map order,
shift, chain, S2 crop, dates, date curriculum, in_pinned, subset or route head; a variant other than full; a max_length
below the longest format the spec writes.

⚠ The `test` role (MM-5B's 29 released val scenes) is refused unless allow_test: Step 4's read only.

THE VOID RULE (Paper C consistency, Step 6, 6.2; opt-in, off by default). `seg.void: ignored` sets the label to -100 on
every map code whose 16 x 16 cell holds no labelled pixel, at every level the example writes; the EO_MAP labels, the
inputs, positions, modality ids and attention mask are unchanged, and so is every other key's meaning. The mask is the
root's VOID_224/void.npy, (n_views, 196) bool in raster order, True where the view's cell (after its dihedral) holds no
labelled pixel, written with the 5% root by eo/experiments/paper_c/consistency_step6_root.py; a root without it is
refused. `seg.void: kept` (the default) is the rule every run before it used: every code is a target. The rule is the
dataset's argument `void`, never an MM5BSpec field: thread1_mix records a stream's spec by `asdict`, and a new field
would change H-full's recorded data settings. `build` reads seg.void; spec_from_cfg refuses "ignored" unless build asks
(void_ok), so a mixture, which builds its stream from spec_from_cfg, cannot drop the rule silently.
Gate: eo/experiments/paper_c/consistency_step6_void.py (G1-G3).

REPEAT-FACTOR SAMPLING (Paper C consistency, Step 6, 6.7's E2; opt-in, off by default). `seg.repeat: rfs` (with
`seg.repeat_t`, default 0.1) serves each training crop r times an epoch on average, by LVIS's rule: class c gets
r_c = max(1, sqrt(t / f_c)), f_c the share of the role's crops holding at least 64 labelled px of c at L3, and a crop's
r is the largest r_c of its classes (1 if it holds none). The presence comes from the root's RFS_L3/ (samples.npy, the
crop ids; present.npy, (crops, 18) bool), written by eo/experiments/paper_c/consistency_step6_rfs.py; a root without it
is refused. Each draw epoch e, keyed on (seed, RFS_KEY, e): every crop gets floor(r) copies, and the extra copies are a
systematic sample over a random order of the crops with inclusion probability exactly r - floor(r) (so each crop
appears r times in expectation, and the extras number floor or ceil of their sum); the multiset is permuted and cut to
epoch_size = (sum floor(r) + floor(sum (r - floor r))) cut to whole batches, the same every epoch, as HF and
SegEpochCallback need. The j-th occurrence of a crop in an epoch draws its view among the crop's own views, the first
(j = 0) by SegDataset's key and a repeat by (seed, the view stream, e, crop, j). The train role only: the selection
set, the test role and every default run are unchanged. Like the void rule it is the dataset's argument, never an
MM5BSpec field; `build` reads it, spec_from_cfg refuses it unless build asks (repeat_ok), so a mixture cannot drop it
silently, and format_of_view (thread1_mix's path) refuses an rfs dataset.
Gate: eo/experiments/paper_c/consistency_step6_rfs.py.

Gate: eo/scripts/verify_mm5b_formats.py (F1-F6). Runs in `.venv`: numpy, pandas, torch. Never imports terratorch.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from eo.data import map_vocab as MV
from eo.data import seg_dataset as SD
from eo.data.temporal_dataset import lattice_positions
from eo.terramesh_tok.contract import TOKENS_PER_SAMPLE
from lm_dataset.sequence_assembly import assemble_sequence

TASK = "mm5b"
ROOT = Path("/data/enric/data")                  # holds mm5b/tok
ARM = MV.COMPACT_ARM                             # b4375_224: the root's three map artifacts
LEVELS = (1, 2, 3)
LEVEL_TASK = {lv: f"mm5b_l{lv}" for lv in LEVELS}   # map_vocab.TASK_TAGS["mm5b"]
BLOCK = SD.BLOCK                                 # 198: BO + 196 codes + EO
FORMAT_KEY = 71                                  # the format deal's RNG key tag (SegDataset's: 7 views, 70 orders)
EVAL_KEY = SD.DERANGE_SEED                       # the selection set's deal: a constant, never the run's seed
MIX = "mix"
VOIDS = ("kept", "ignored")                      # the void rule (module docstring): "kept" is every earlier run's
VOID_DIR = "VOID_224"                            # <root>/mm5b/tok/VOID_224/void.npy: (n_views, 196) bool
REPEATS = ("none", "rfs")                        # repeat-factor sampling (module docstring): "none" is every earlier run's
RFS_DIR = "RFS_L3"                               # <root>/mm5b/tok/RFS_L3/{samples,present}.npy and metadata.json
RFS_KEY = 73                                     # the RFS draw's RNG key tag
RFS_MIN_PX = 64                                  # a crop holds class c when at least this many of its L3 px are c
RFS_T = 0.1                                      # LVIS's t, the default
RFS_CLASSES = 18                                 # L3's classes
ORDERS: Tuple[str, ...] = tuple("".join(map(str, p)) for n in LEVELS for p in itertools.permutations(LEVELS, n))
ALIASES = {"d1": "1", "d2": "2", "d3": "3", "c": "123"}
#: The mix's slots in order, (name, format, share): ties in the split go to the earlier slot.
SLOTS: Tuple[Tuple[str, str, Fraction], ...] = (
    ("D1", "1", Fraction(1, 6)), ("D2", "2", Fraction(1, 6)), ("D3", "3", Fraction(1, 6)), ("C", "123", Fraction(1, 4)),
) + tuple((f"F{o}", o, Fraction(1, 60)) for o in ORDERS)
assert len(ORDERS) == 15 and sum(s for _, _, s in SLOTS) == 1 and len({n for n, _, _ in SLOTS}) == len(SLOTS)


def canonical(fmt) -> str:
    """A format name -> its digits ("d3" -> "3", "c" -> "123"); "mix" stays. Anything else is refused."""
    f = ALIASES.get(str(fmt).strip().lower(), str(fmt).strip().lower())
    if f == MIX or f in ORDERS:
        return f
    raise ValueError(f"format {fmt!r}: 'mix', one of {sorted(ALIASES)}, or an order of distinct levels 1-3 "
                     f"({', '.join(ORDERS)})")


def levels_of(fmt) -> Tuple[int, ...]:
    f = canonical(fmt)
    if f == MIX:
        raise ValueError("'mix' is a draw over formats, not one format")
    return tuple(int(c) for c in f)


def length_of(fmt) -> int:
    """Tokens a format writes; for 'mix', the longest it deals."""
    f = canonical(fmt)
    return BLOCK * (1 + (len(LEVELS) if f == MIX else len(f)))


def apportion(n: int, shares: Sequence[Fraction]) -> np.ndarray:
    """Hamilton's largest remainder: n split over shares that sum to 1, exactly; ties go to the earlier share."""
    if sum(shares) != 1 or int(n) < 0:
        raise ValueError(f"apportion({n}): shares sum to {sum(shares)}")
    quota = [Fraction(int(n)) * s for s in shares]
    counts = [int(q) for q in quota]                      # floors (quotas are non-negative)
    for i in sorted(range(len(quota)), key=lambda i: (-(quota[i] - counts[i]), i))[: int(n) - sum(counts)]:
        counts[i] += 1
    return np.asarray(counts, dtype=np.int64)


def deal(n: int, key: Sequence[int]) -> np.ndarray:
    """(n,) indices into SLOTS: apportion's counts, permuted by an RNG keyed on `key`."""
    slots = np.repeat(np.arange(len(SLOTS)), apportion(n, [s for _, _, s in SLOTS]))
    return slots[np.random.default_rng([int(k) for k in key]).permutation(int(n))]


@dataclass
class MM5BSpec(SD.SegSpec):
    """SegSpec's fields, MM-5B's defaults, and the format (`fmt`): "mix" or one format name."""
    task: str = TASK
    arm: str = ARM
    frames: str = "single"
    root: Path = ROOT
    fmt: str = MIX

    def __post_init__(self):
        super().__post_init__()
        self.fmt = canonical(self.fmt)

    def validate(self, allow_test: bool = False) -> None:
        if self.task != TASK:
            raise ValueError(f"task {self.task!r}: MM5BSpec is {TASK}'s")
        if self.frames != "single":
            raise ValueError(f"{TASK} takes frames ('single',), not {self.frames!r}")
        if self.arm != ARM:
            raise ValueError(f"arm {self.arm!r}: the root's maps are arm {ARM}'s")
        if self.map_layout not in (MV.FULL, MV.COMPACT):
            raise ValueError(f"map_layout {self.map_layout!r}: {MV.FULL} or {MV.COMPACT}")
        if (self.map_order != "raster" or int(self.map_shift) or self.chain or int(self.s2_crop) != 224
                or self.dates is not None or self.date_curriculum is not None or self.in_pinned is not None):
            raise ValueError(f"{TASK}'s sequences take no map order, shift, chain, S2 crop, dates, date curriculum or "
                             f"in_pinned")
        if self.variant != "full":
            raise ValueError(f"variant {self.variant!r}: {TASK} writes the full sequences only")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split {self.split!r}")
        if self.split == "test" and not allow_test:
            raise PermissionError(f"{TASK}'s test role (the 29 released val scenes) is refused: only Step 4's read "
                                  f"opens it (allow_test)")


class MM5BDataset(SD.SegDataset):
    """MM-5B's crops under the five formats (module docstring). SegDataset's epoch order, view draw, view_at, __len__,
    S2 block and epoch callback are inherited unchanged."""

    orders_itself = True

    def __init__(self, spec: MM5BSpec, max_length: Optional[int] = None, seed: int = 42, batch: int = 1,
                 allow_test: bool = False, void: str = "kept", repeat: str = "none",
                 repeat_t: Optional[float] = None):
        if not isinstance(spec, MM5BSpec):
            raise TypeError(f"{TASK} takes an MM5BSpec, not {type(spec).__name__}")
        spec.validate(allow_test)
        if void not in VOIDS:
            raise ValueError(f"void {void!r}: one of {VOIDS}")
        if repeat not in REPEATS:
            raise ValueError(f"repeat {repeat!r}: one of {REPEATS}")
        if repeat == "none" and repeat_t is not None:
            raise ValueError("repeat_t is rfs's: repeat 'none' takes none")
        if repeat == "rfs":
            if spec.split != "train":
                raise ValueError(f"repeat 'rfs' is the train role's; role {spec.split} is served whole")
            repeat_t = RFS_T if repeat_t is None else float(repeat_t)
            if not 0 < repeat_t <= 1:
                raise ValueError(f"repeat_t {repeat_t}: in (0, 1]")
        self.void_rule = void
        self.repeat_rule, self.repeat_t = repeat, repeat_t
        self.repeat_factor: Optional[np.ndarray] = None              # rfs: each crop's r, aligned with self.samples
        self._rfs: Tuple[Optional[int], Optional[Tuple[np.ndarray, np.ndarray]]] = (None, None)
        self.spec, self.seed, self.batch = spec, int(seed), max(int(batch), 1)
        self.lay = MV.for_base(spec.base_vocab, spec.map_layout)
        self.V = self.lay.base
        if getattr(self.V, "NAME", None) != "nc":
            raise ValueError(f"{TASK}'s sequences are on the nc layout; base {spec.base_vocab} is "
                             f"{getattr(self.V, 'NAME', 'v1')}")
        self.task_token = None                                       # one a level: task_tokens
        self.task_tokens = {lv: self.lay.bo(LEVEL_TASK[lv]) for lv in LEVELS}
        self.map_off, self.map_size = self.lay.slot(spec.arm)
        self.n_map, self.side = MV.spec(spec.arm)[1], MV.spec(spec.arm)[2]
        if self.n_map != TOKENS_PER_SAMPLE:
            raise ValueError(f"arm {spec.arm} writes {self.n_map} tokens a map, not {TOKENS_PER_SAMPLE}")
        self.native, self.inner = False, SD.INPUT_SIDE
        self.seq_order = np.arange(self.n_map)                       # raster: to_raster is the identity
        self.lulc = self.by_mod = self.in_dates = None
        self.required = length_of(spec.fmt)
        self.max_length = self.required if max_length is None else int(max_length)
        if self.max_length < self.required:
            raise ValueError(f"max_length {self.max_length} < the {self.required} tokens of {TASK} format {spec.fmt}")
        self._load()
        self.draw_epoch = 0
        self._dealt: Tuple[Optional[int], Optional[Tuple[np.ndarray, Dict[int, int]]]] = (None, None)

    # ------------------------------------------------------------------ data
    def _load(self) -> None:
        sp = self.spec
        tok = Path(sp.root) / TASK / "tok"
        views = pd.read_parquet(tok / "views.parquet")
        inputs = pd.read_parquet(tok / "inputs.parquet")
        if not np.array_equal(views.view.values, np.arange(len(views))):
            raise RuntimeError(f"{tok}/views.parquet is not numbered 0..n-1")
        if not (np.array_equal(inputs.view.values, views.view.values)
                and np.array_equal(inputs.row.values, np.arange(len(inputs)))):
            raise RuntimeError(f"{tok}: inputs.parquet is not one row per view, row-aligned with views.parquet")
        idir = tok / f"{SD.INPUT}_tok224"
        imeta = json.loads((idir / "metadata.json").read_text())
        if (imeta.get("task") != TASK or int(imeta["n_rows"]) != len(inputs)
                or int(imeta["tokens_per_sample"]) != TOKENS_PER_SAMPLE or int(imeta.get("crop", -1)) != 224):
            raise RuntimeError(f"{idir}/metadata.json is not {TASK}'s 224-px S2 over these {len(inputs)} rows")
        self.s2 = np.load(idir / "tokens.npy", mmap_mode="r")
        s2_present = np.load(idir / "present.npy")
        if self.s2.shape != (len(inputs), TOKENS_PER_SAMPLE) or s2_present.shape != (len(inputs),) \
                or not s2_present.all():
            raise RuntimeError(f"{idir}: not every row's S2 tokens are there")
        self.maps, self.map_metas, tokenizers = {}, {}, set()
        sel = (views.split == sp.split).to_numpy()
        for lv in LEVELS:
            mdir = tok / f"MAP_{sp.arm}_L{lv}"
            meta = json.loads((mdir / "metadata.json").read_text())
            fz = meta.get("frozen") or {}
            if (meta.get("task") != TASK or meta.get("level") != f"L{lv}" or meta.get("arm") != sp.arm
                    or int(meta["n_views"]) != len(views) or int(fz.get("tokens", -1)) != self.n_map
                    or int(fz.get("n_codes", -1)) != self.map_size):
                raise RuntimeError(f"{mdir}/metadata.json is not level L{lv}'s arm-{sp.arm} map over these "
                                   f"{len(views)} views")
            arr = np.load(mdir / "tokens.npy", mmap_mode="r")
            present = np.load(mdir / "present.npy")
            if arr.shape != (len(views), self.n_map) or present.shape != (len(views),):
                raise RuntimeError(f"{mdir}: tokens {arr.shape} and present {present.shape} are not one row per view")
            if not present[sel].all():
                raise RuntimeError(f"{mdir}: {int((~present[sel]).sum())} views of role {sp.split} have no map")
            tokenizers.add((fz.get("weights_sha256"), meta.get("palette_sha256")))
            self.maps[lv], self.map_metas[lv] = arr, meta
        if len(tokenizers) != 1 or None in next(iter(tokenizers)):
            raise RuntimeError(f"{tok}: the three levels are not one frozen tokenizer's and palette's: {sorted(tokenizers)}")
        self.map_meta, self.input_meta = self.map_metas[3], imeta
        self.void = None                                             # the void rule's mask (module docstring)
        if self.void_rule == "ignored":
            vdir = tok / VOID_DIR
            if not (vdir / "void.npy").is_file() or not (vdir / "metadata.json").is_file():
                raise RuntimeError(f"{tok} has no {VOID_DIR}: void 'ignored' needs the root's void mask "
                                   f"(eo/experiments/paper_c/consistency_step6_root.py)")
            vmeta = json.loads((vdir / "metadata.json").read_text())
            void = np.load(vdir / "void.npy")
            if (vmeta.get("task") != TASK or int(vmeta.get("n_views", -1)) != len(views)
                    or int(vmeta.get("cells", -1)) != self.n_map or void.dtype != np.bool_
                    or void.shape != (len(views), self.n_map)):
                raise RuntimeError(f"{vdir}: not {TASK}'s void mask over these {len(views)} views ({void.shape}, "
                                   f"{void.dtype})")
            self.void = void
        self.in_rows = inputs.row.to_numpy(np.int64)[:, None]
        self.views = views[sel].reset_index(drop=True)
        if len(self.views) == 0:
            raise RuntimeError(f"{tok}: role {sp.split} has no views")
        self.samples = np.unique(self.views.sample_idx.values)
        self._sample_views = {int(s): g.view.to_numpy(np.int64) for s, g in self.views.groupby("sample_idx", sort=True)}
        self._sample_of = dict(zip(self.views.view.tolist(), self.views.sample_idx.tolist()))
        self._index_of = {int(v): i for i, v in enumerate(self.views.view.tolist())}
        if sp.split == "train":
            self.epoch_size = (len(self.samples) // self.batch) * self.batch
            if self.epoch_size == 0:
                raise ValueError(f"{len(self.samples)} crops < one batch of {self.batch}")
            self._eval_deal = None
            if self.repeat_rule == "rfs":
                self._rfs_load(tok)
        else:
            self.epoch_size = len(self.views)
            self._eval_deal = deal(self.epoch_size, (EVAL_KEY, FORMAT_KEY))
        self._derange = None

    # ------------------------------------------------------------------ repeat-factor sampling (module docstring)
    def _rfs_load(self, tok: Path) -> None:
        d = tok / RFS_DIR
        if not all((d / f).is_file() for f in ("samples.npy", "present.npy", "metadata.json")):
            raise RuntimeError(f"{tok} has no {RFS_DIR}: repeat 'rfs' needs the root's class presence "
                               f"(eo/experiments/paper_c/consistency_step6_rfs.py)")
        meta = json.loads((d / "metadata.json").read_text())
        samples, present = np.load(d / "samples.npy"), np.load(d / "present.npy")
        if (meta.get("task") != TASK or meta.get("level") != "L3" or int(meta.get("min_px", -1)) != RFS_MIN_PX
                or present.dtype != np.bool_ or present.shape != (len(samples), RFS_CLASSES)
                or len(np.unique(samples)) != len(samples)):
            raise RuntimeError(f"{d}: not {TASK}'s L3 presence at >= {RFS_MIN_PX} px ({present.shape}, {present.dtype})")
        at = np.argsort(samples)
        if not np.array_equal(samples[at], self.samples):
            raise RuntimeError(f"{d}: its crops are not role {self.spec.split}'s {len(self.samples)} crops")
        has = present[at]
        f = has.mean(0)
        rc = np.where(f > 0, np.maximum(1.0, np.sqrt(self.repeat_t / np.maximum(f, 1e-12))), 1.0)
        r = np.maximum(np.where(has.any(1), (has * rc[None]).max(1), 1.0), 1.0)
        self.repeat_class_factor, self.repeat_factor = rc, r
        self._rfs_base = np.floor(r).astype(np.int64)
        self._rfs_frac = r - self._rfs_base
        n = int(self._rfs_base.sum()) + int(np.floor(self._rfs_frac.sum() + 1e-9))
        self.epoch_size = (n // self.batch) * self.batch

    def _rfs_epoch(self, epoch: int) -> Tuple[np.ndarray, np.ndarray]:
        """(the epoch's crops in order, each one's occurrence j within the epoch), length epoch_size."""
        e = int(epoch)
        if self._rfs[0] != e:
            n = len(self.samples)
            rng = np.random.default_rng([self.seed, RFS_KEY, e])
            perm = rng.permutation(n)
            cum = np.cumsum(self._rfs_frac[perm])
            u = float(rng.random())
            m = int(np.ceil(cum[-1] - u)) if n and cum[-1] > u else 0
            extra = perm[np.searchsorted(cum, u + np.arange(m), side="right")]
            multi = np.concatenate([np.repeat(np.arange(n), self._rfs_base), extra])
            if len(multi) < self.epoch_size:
                raise RuntimeError(f"draw epoch {e}: {len(multi)} examples < epoch_size {self.epoch_size}")
            idx = multi[rng.permutation(len(multi))][: self.epoch_size]
            occ, seen = np.zeros(len(idx), np.int64), np.zeros(n, np.int64)
            for j, s in enumerate(idx):
                occ[j] = seen[s]
                seen[s] += 1
            self._rfs = (e, (self.samples[idx], occ))
        return self._rfs[1]

    def order(self, epoch: int) -> np.ndarray:
        """SegDataset's order; under rfs the epoch's crops with their repeats (module docstring)."""
        if self.repeat_rule == "rfs":
            return self._rfs_epoch(epoch)[0]
        return super().order(epoch)

    def view_at(self, i: int, epoch: Optional[int] = None) -> int:
        if self.repeat_rule != "rfs":
            return super().view_at(i, epoch)
        e = self.draw_epoch if epoch is None else int(epoch)
        samp, occ = self._rfs_epoch(e)
        s, j = int(samp[int(i)]), int(occ[int(i)])
        if j == 0:
            return self.draw_view(s, e)
        vs = self._sample_views[s]
        rng = np.random.default_rng([self.seed, SD._DRAW_STREAM, e, s, j])
        return int(vs[rng.integers(len(vs))])

    # ------------------------------------------------------------------ formats
    def _epoch_deal(self, epoch: int) -> Tuple[np.ndarray, Dict[int, int]]:
        """(the epoch's slot per position, crop -> position) on `train`."""
        if self._dealt[0] != int(epoch):
            d = deal(self.epoch_size, (self.seed, FORMAT_KEY, int(epoch)))
            self._dealt = (int(epoch), (d, {int(s): i for i, s in enumerate(self.order(int(epoch)))}))
        return self._dealt[1]

    def slot_at(self, i: int, epoch: Optional[int] = None) -> str:
        """The SLOTS name the i-th example is dealt (the mix); with a fixed format, that format's name."""
        if self.spec.fmt != MIX:
            return self.spec.fmt
        if self.spec.split != "train":
            return SLOTS[int(self._eval_deal[int(i)])][0]
        return SLOTS[int(self._epoch_deal(self.draw_epoch if epoch is None else int(epoch))[0][int(i)])][0]

    def format_at(self, i: int, epoch: Optional[int] = None) -> str:
        """The format of the i-th example (at draw epoch `epoch` on train; default the current one)."""
        if self.spec.fmt != MIX:
            return self.spec.fmt
        name = self.slot_at(i, epoch)
        return next(f for n, f, _ in SLOTS if n == name)

    def format_of_view(self, view: int, epoch: Optional[int] = None) -> str:
        """The format a view is served under: on train, the one its crop is dealt at the draw epoch (the crop must be
        served that epoch); on another role, its own."""
        if self.spec.fmt != MIX:
            return self.spec.fmt
        v = int(view)
        if v not in self._sample_of:
            raise KeyError(f"view {v} is not in role {self.spec.split}")
        if self.spec.split != "train":
            return self.format_at(self._index_of[v])
        if self.repeat_rule == "rfs":
            raise ValueError("repeat 'rfs' serves a crop more than once an epoch, so a view has no one format: "
                             "index the dataset (format_at) instead")
        e = self.draw_epoch if epoch is None else int(epoch)
        pos = self._epoch_deal(e)[1].get(int(self._sample_of[v]))
        if pos is None:
            raise KeyError(f"view {v}'s crop {self._sample_of[v]} is not served in draw epoch {e} (an epoch is cut "
                           f"to {self.epoch_size} of {len(self.samples)} crops)")
        return self.format_at(pos, e)

    # ------------------------------------------------------------------ chunks
    def input_chunks(self, view: int, variant: Optional[str] = None):
        if (self.spec.variant if variant is None else variant) != "full":
            raise ValueError(f"{TASK} writes the full sequences only")
        return [self._s2_chunk(int(self.in_rows[int(view), 0]))], [SD.INPUT]

    def map_chunk(self, view: int, level: int = 3, codes: Optional[Sequence[int]] = None) -> torch.Tensor:
        """[BO_MAP_<mm5b_l{level}>, the level's codes (+ the slot's offset), EO_MAP]; `codes` (raster order) replace the
        view's own."""
        if int(level) not in LEVELS:
            raise ValueError(f"level {level}: {LEVELS}")
        c = np.asarray(self.maps[int(level)][int(view)] if codes is None else codes).astype(np.int64)   # uint16 first
        if c.shape != (self.n_map,):
            raise ValueError(f"level {level}: {c.shape} codes, not ({self.n_map},)")
        return torch.tensor(self.lay.map_block(self.spec.arm, LEVEL_TASK[int(level)], c), dtype=torch.long)

    # ------------------------------------------------------------------ sequences
    def sequence(self, view: int, variant: Optional[str] = None, fmt: Optional[str] = None,
                 given: Optional[Mapping[int, Sequence[int]]] = None) -> Dict[str, torch.Tensor]:
        """The five-key example of `view` under a format (default: the one it is served under), with `given`
        replacing the named levels' codes."""
        f = self.format_of_view(view) if fmt is None else canonical(fmt)
        levels = levels_of(f)
        given = {int(k): v for k, v in (given or {}).items()}
        if set(given) - set(levels):
            raise ValueError(f"given levels {sorted(set(given) - set(levels))} are not in format {f}")
        chunks, mods = self.input_chunks(view, variant)
        chunks = chunks + [self.map_chunk(view, lv, given.get(lv)) for lv in levels]
        widths = [int(c.shape[0]) for c in chunks]
        if sum(widths) > self.max_length:
            raise ValueError(f"format {f}: {sum(widths)} tokens > max_length {self.max_length}")
        ids = [self.V.MODALITY_TO_ID[m] for m in mods] + [MV.MAP_MODALITY_ID] * len(levels)
        out = assemble_sequence(chunks=chunks, chunk_modality_ids=ids, chunk_shufflable=[False] * len(chunks),
                                max_length=self.max_length, pad_id=self.lay.pad_id, rng=np.random.default_rng(0),
                                shuffle_image_patches=False)
        out["position_ids"] = lattice_positions(widths, [False] * len(widths), self.max_length)
        labels = torch.full_like(out["labels"], -100)
        at = widths[0]
        for w in widths[1:]:                                         # each map's codes and EO_MAP; not its BO_MAP
            labels[at + 1: at + w] = out["input_ids"][at + 1: at + w]
            at += w
        if self.void is not None:                                    # the void rule: no target on a void cell's code
            mask = torch.from_numpy(np.asarray(self.void[int(view)], dtype=bool))
            at = widths[0]
            for w in widths[1:]:
                labels[at + 1: at + 1 + self.n_map][mask] = -100
                at += w
        out["labels"] = labels
        return out

    def prompt(self, view: int, variant: Optional[str] = None, fmt: Optional[str] = None,
               given: Optional[Mapping[int, Sequence[int]]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """(input_ids, position_ids) up to and including the task token of the format's first level not given."""
        f = self.format_of_view(view) if fmt is None else canonical(fmt)
        levels, given = levels_of(f), dict(given or {})
        first = next((j for j, lv in enumerate(levels) if lv not in given), None)
        if first is None:
            raise ValueError(f"format {f}: every level is given, so nothing is left to write")
        s = self.sequence(view, variant, f, given)
        end = BLOCK * (first + 1) + 1
        assert int(s["input_ids"][end - 1]) == self.task_tokens[levels[first]], "the prompt does not end in its token"
        return s["input_ids"][:end].clone(), s["position_ids"][:end].clone()

    def step_positions(self, variant: Optional[str] = None, fmt: Optional[str] = None, block: int = 0) -> torch.Tensor:
        """(G,) the positions of block `block`'s codes under a format, read off a built sequence."""
        f = canonical(self.spec.fmt if fmt is None else fmt)
        if not 0 <= int(block) < len(levels_of(f)):
            raise ValueError(f"format {f} has no block {block}")
        s = self.sequence(int(self.views.view.values[0]), variant, f)
        lo = BLOCK * (int(block) + 1) + 1
        return s["position_ids"][lo: lo + self.n_map].clone()

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        v = self.view_at(i)
        return self.sequence(v, fmt=self.format_at(i))


# --------------------------------------------------------------------------- builders (seg_dataset.build)
_REFUSED = ("subset", "subset_sha256", "chain", "dates", "date_curriculum", "in_pinned")


def void_of(cfg) -> str:
    """seg.void (module docstring, THE VOID RULE): "kept" when absent."""
    v = (cfg.get("seg") or {}).get("void", None)
    v = "kept" if v is None else str(v)
    if v not in VOIDS:
        raise ValueError(f"seg.void {v!r}: one of {VOIDS}")
    return v


def repeat_of(cfg) -> Tuple[str, Optional[float]]:
    """(seg.repeat, seg.repeat_t) (module docstring, REPEAT-FACTOR SAMPLING): ("none", None) when absent."""
    sc = cfg.get("seg") or {}
    r = sc.get("repeat", None)
    r = "none" if r is None else str(r)
    if r not in REPEATS:
        raise ValueError(f"seg.repeat {r!r}: one of {REPEATS}")
    t = sc.get("repeat_t", None)
    if r == "none":
        if t is not None:
            raise ValueError(f"seg.repeat_t {t!r} is rfs's: seg.repeat is 'none'")
        return r, None
    t = RFS_T if t is None else float(t)
    if not 0 < t <= 1:
        raise ValueError(f"seg.repeat_t {t}: in (0, 1]")
    return r, t


def spec_from_cfg(cfg, want: str, void_ok: bool = False, repeat_ok: bool = False) -> Optional[MM5BSpec]:
    sc = cfg.get("seg") or {}
    if str(sc.get("task")) != TASK:
        raise ValueError(f"seg.task {sc.get('task')!r}: this builder is {TASK}'s")
    if void_of(cfg) != "kept" and not void_ok:
        raise ValueError(f"seg.void {void_of(cfg)!r}: only {TASK}'s own build() applies the void rule; this caller "
                         f"would drop it")
    if repeat_of(cfg)[0] != "none" and not repeat_ok:
        raise ValueError(f"seg.repeat {repeat_of(cfg)[0]!r}: only {TASK}'s own build() applies repeat-factor "
                         f"sampling; this caller would drop it")
    for k in _REFUSED:
        if sc.get(k, None) is not None:
            raise ValueError(f"seg.{k} {sc.get(k)!r}: {TASK}'s sequences take none")
    if (int(sc.get("map_shift", 0) or 0) or str(sc.get("map_order", "raster") or "raster") != "raster"
            or int(sc.get("s2_crop", 224) or 224) != 224):
        raise ValueError(f"{TASK}'s maps are raster, unshifted, under the 224-px S2")
    if str(sc.get("route", "map") or "map") != "map":
        raise ValueError(f"seg.route {sc.get('route')!r}: {TASK} is the map route")
    split = sc.get("train_split", "train") if want == "train" else sc.get("eval_split", "val")
    if split is None:
        return None
    lay = MV.for_total(int(cfg.model_config.vocab_size))   # the model's size names the map layout
    fmt = sc.get("format", MIX) if want == "train" else sc.get("eval_format", MIX)
    return MM5BSpec(task=TASK, arm=str(sc.get("arm", ARM)), frames=str(sc.get("frames", "single")), split=str(split),
                    root=Path(str(sc.get("root", ROOT))), base_vocab=lay.base_vocab, map_layout=lay.name,
                    fmt=str(fmt if fmt is not None else MIX))


def build(cfg, want: str = "train") -> Optional[MM5BDataset]:
    if str((cfg.get("seg") or {}).get("route", "map") or "map") == "head":   # Paper C consistency, Step 6, E6: Route C
        from eo.data.mm5b_head_dataset import build as build_head            # here: it imports this module
        return build_head(cfg, want)
    spec = spec_from_cfg(cfg, want, void_ok=True, repeat_ok=True)
    if spec is None:
        return None
    batch = int(cfg.get("total_batch_size") or 1) if want == "train" else 1
    void = void_of(cfg)
    repeat, repeat_t = repeat_of(cfg) if want == "train" else ("none", None)   # the selection set is served whole
    ds = MM5BDataset(spec, max_length=int(cfg.max_length), seed=int(cfg.get("seed", 42)), batch=batch, void=void,
                     **({"repeat": repeat, "repeat_t": repeat_t} if repeat != "none" else {}))
    print(f"seg {want}: {TASK} arm {spec.arm} split {spec.split} format {spec.fmt} layout {spec.map_layout}: "
          f"{len(ds.samples)} crops, {len(ds)} examples an epoch, {ds.required} tokens (max_length {ds.max_length})"
          + (f"; void cells ignored ({float(ds.void[ds.views.view.values].mean()):.4f} of the role's cells)"
             if ds.void is not None else "")
          + (f"; repeat-factor sampling at t {ds.repeat_t} (mean r {float(ds.repeat_factor.mean()):.4f}, "
             f"{int((ds.repeat_factor > 1).sum())} crops repeated)" if ds.repeat_rule == "rfs" else ""))
    return ds
