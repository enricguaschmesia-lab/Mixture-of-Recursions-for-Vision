# eo/data/reben_dataset.py
"""reBEN's CORINE hierarchy as sequences: the five formats (Paper C's consistency thread, Step 5, 5.3; `.venv`).

reBEN's reference maps (CORINE Land Cover 2018 on BigEarthNet v2's 120 x 120 patches) labelled at three levels of a
strict tree: CORINE's L1 (5 classes) and L2 (15), and L3 pruned to 31 leaves (5.1's rule, the plan's "5.1"). The token
root (`<root>/reben_hier/tok`, built by eo/experiments/paper_c/reben_root.py) holds one row per view: views.parquet and
inputs.parquet, row-aligned; S2L2A_tok224 and S1GRD_tok224, BEN v2's input tokens copied into view order (train: A4's
dihedral roots at row 8 i + k; val and test: BEN v2's roots at row i); and one map artifact per level,
MAP_b4375_224_L1..L3 (the universal map tokenizer's 196 codes of 4,375, each view's map turned as its inputs). A config
selects it with `seg.task: reben` and `seg.root` (the directory that holds reben_hier/), and seg_dataset.build hands
such a config to `build`.

THE SEQUENCES. The patch's S2 block, its S1 block (BEN's fixed order: ben_dataset's condition S1S2), then n map blocks
(1 <= n <= 3), each behind its level's task row:

    [BO_S2L2A s1..s196 EO_S2L2A] [BO_S1GRD s1..s196 EO_S1GRD] [BO_MAP_<row of l_1> m1..m196 EO_MAP] ...   198 (n + 2)

  * The task rows are MM-5B's, named by row (LEVEL_ROW): L1 -> SPARE1, L2 -> LULC, L3 -> BURNSCARS, which are
    map_vocab.TASK_TAGS["mm5b"]'s mm5b_l1..l3. So reBEN and MM-5B must never share one model without new rows first.
  * A FORMAT is the ordered tuple of distinct levels written, named by its digits: "1", "2", "3" (D1-D3), "123" (C),
    and F's 15 orders, every ordered non-empty subset. Aliases: d1, d2, d3, c. As MM-5B's.
  * Positions run from 0 with no gaps; padding continues the count. A map code sits 198 positions after the same cell
    in the block before it, and 198 (j + 1) after its S2 code (j = 1..3, its place among the maps; at most 792).
  * Labels: each map block's 196 codes and its EO_MAP. Never an input block, never a BO_MAP: the task token is the
    instruction, given at inference, and in F the next level is random.
  * Modality ids: S2L2A's on S2's codes, S1GRD's on S1's, map_vocab.MAP_MODALITY_ID on each map's codes, 0 on BO, EO
    and padding (assemble_sequence's convention, as SegDataset's).
  * Codes: the artifacts' rows of the view, in raster order, cast to int64 before the slot's offset.
  * Unlabelled cells stay targets, as MM-5B's S (CORINE's no-data is 0.014% of train's pixels): no void rule.

THE MIX (format "mix", the default), MM-5B's unchanged. On `train`, one example per patch an epoch, in SegDataset's
order (keyed on (seed, epoch)), its view drawn among the patch's 8 as SegDataset draws it. The epoch's examples are
split EXACTLY over the 19 slots of SLOTS by the largest remainder (`apportion`): D1-D3 1/6 each, C 1/4, F's 15 orders
1/60 each, ties to the earlier slot, dealt to the epoch's positions by a permutation keyed on (seed, FORMAT_KEY,
epoch) (`deal`). At batch 32 an epoch is 20,000 examples: 3,334 of each D, 5,000 of C, 334 of each of F's orders 1, 2
and 3, and 333 of each of the other twelve.

THE SELECTION SET (`val`, 4,000 views at k = 0). With format "mix", each view once, its format by the same split over
the role's views, dealt on (EVAL_KEY, FORMAT_KEY), never on the run's seed: both seeds select on the same sequences.

FIXED FORMATS, `given`, `prompt` and `step_positions` as MM-5B's (mm5b_dataset's docstring), with two input blocks
before the maps.

CONFIG (dataset geobench_seg, seg.task reben): seg.root, seg.arm (b4375_224), seg.frames (single), seg.train_split,
seg.eval_split, seg.format (training; default mix), seg.eval_format (default mix). The model's size must be map_c's
85,680 (N6 final's map base). Refused: any other task, frame, arm or layout; a map order, shift, chain, S2 crop,
dates, date curriculum, in_pinned, subset, route head or void rule; a variant other than full; a max_length below the
longest format the spec writes.

⚠ The `test` role (BEN v2's 4,000 test patches) is refused unless allow_test: 5.5's read only.

What it shares with eo/data/mm5b_dataset.py (the format names, the slots and their shares, `apportion`, `deal`,
FORMAT_KEY and EVAL_KEY) is copied here with the same values, never imported: the gate R3 holds `deal` equal to
mm5b_dataset's at HEAD. Gate: eo/scripts/verify_reben_formats.py (R1-R6). Runs in `.venv`: numpy, pandas, torch.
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

TASK = "reben"
TASK_DIR = "reben_hier"                          # <root>/reben_hier/tok
ROOT = Path("/data/enric/data")                  # holds reben_hier/tok
ARM = MV.COMPACT_ARM                             # b4375_224: the root's three map artifacts
LEVELS = (1, 2, 3)
LEVEL_ROW = {1: "SPARE1", 2: "LULC", 3: "BURNSCARS"}   # MM-5B's rows (map_vocab.TASK_TAGS["mm5b"]), by row name
INPUTS = ("S2L2A", "S1GRD")                      # BEN's fixed order (ben_dataset, condition S1S2)
BLOCK = SD.BLOCK                                 # 198: BO + 196 codes + EO
FORMAT_KEY = 71                                  # mm5b_dataset's
EVAL_KEY = SD.DERANGE_SEED                       # the selection set's deal: a constant, never the run's seed
MIX = "mix"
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
    return BLOCK * (len(INPUTS) + (len(LEVELS) if f == MIX else len(f)))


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
class RebenSpec(SD.SegSpec):
    """SegSpec's fields, reBEN's defaults, and the format (`fmt`): "mix" or one format name."""
    task: str = TASK
    arm: str = ARM
    frames: str = "single"
    root: Path = ROOT
    map_layout: str = MV.COMPACT
    fmt: str = MIX

    def __post_init__(self):
        super().__post_init__()
        self.fmt = canonical(self.fmt)

    def validate(self, allow_test: bool = False) -> None:
        if self.task != TASK:
            raise ValueError(f"task {self.task!r}: RebenSpec is {TASK}'s")
        if self.frames != "single":
            raise ValueError(f"{TASK} takes frames ('single',), not {self.frames!r}")
        if self.arm != ARM:
            raise ValueError(f"arm {self.arm!r}: the root's maps are arm {ARM}'s")
        if self.map_layout != MV.COMPACT:
            raise ValueError(f"map_layout {self.map_layout!r}: {TASK}'s sequences are on {MV.COMPACT} (85,680 ids, "
                             f"N6 final's map base) only")
        if (self.map_order != "raster" or int(self.map_shift) or self.chain or int(self.s2_crop) != 224
                or self.dates is not None or self.date_curriculum is not None or self.in_pinned is not None):
            raise ValueError(f"{TASK}'s sequences take no map order, shift, chain, S2 crop, dates, date curriculum or "
                             f"in_pinned")
        if self.variant != "full":
            raise ValueError(f"variant {self.variant!r}: {TASK} writes the full sequences only")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split {self.split!r}")
        if self.split == "test" and not allow_test:
            raise PermissionError(f"{TASK}'s test role (BEN v2's 4,000 test patches) is refused: only Step 5's read "
                                  f"opens it (allow_test)")


class RebenDataset(SD.SegDataset):
    """reBEN's patches under the five formats (module docstring). SegDataset's epoch order, view draw, view_at,
    __len__ and epoch callback are inherited unchanged."""

    orders_itself = True

    def __init__(self, spec: RebenSpec, max_length: Optional[int] = None, seed: int = 42, batch: int = 1,
                 allow_test: bool = False):
        if not isinstance(spec, RebenSpec):
            raise TypeError(f"{TASK} takes a RebenSpec, not {type(spec).__name__}")
        spec.validate(allow_test)
        self.spec, self.seed, self.batch = spec, int(seed), max(int(batch), 1)
        self.lay = MV.for_base(spec.base_vocab, spec.map_layout)
        self.V = self.lay.base
        if getattr(self.V, "NAME", None) != "nc":
            raise ValueError(f"{TASK}'s sequences are on the nc layout; base {spec.base_vocab} is "
                             f"{getattr(self.V, 'NAME', 'v1')}")
        self.task_token = None                                       # one a level: task_tokens
        self.task_tokens = {lv: self.lay.bo(LEVEL_ROW[lv]) for lv in LEVELS}
        self.map_off, self.map_size = self.lay.slot(spec.arm)
        self.n_map, self.side = MV.spec(spec.arm)[1], MV.spec(spec.arm)[2]
        if self.n_map != TOKENS_PER_SAMPLE:
            raise ValueError(f"arm {spec.arm} writes {self.n_map} tokens a map, not {TOKENS_PER_SAMPLE}")
        self.n_inputs = len(INPUTS)
        self.native, self.inner = False, SD.INPUT_SIDE
        self.seq_order = np.arange(self.n_map)                       # raster: to_raster is the identity
        self.lulc = self.by_mod = self.in_dates = self.s2 = None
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
        tok = Path(sp.root) / TASK_DIR / "tok"
        views = pd.read_parquet(tok / "views.parquet")
        inputs = pd.read_parquet(tok / "inputs.parquet")
        if not np.array_equal(views.view.values, np.arange(len(views))):
            raise RuntimeError(f"{tok}/views.parquet is not numbered 0..n-1")
        if not (np.array_equal(inputs.view.values, views.view.values)
                and np.array_equal(inputs.row.values, np.arange(len(inputs)))):
            raise RuntimeError(f"{tok}: inputs.parquet is not one row per view, row-aligned with views.parquet")
        sel = (views.split == sp.split).to_numpy()
        self.inputs, self.input_metas = {}, {}
        for mod in INPUTS:
            idir = tok / f"{mod}_tok224"
            imeta = json.loads((idir / "metadata.json").read_text())
            if (imeta.get("task") != TASK or imeta.get("modality") != mod or int(imeta["n_rows"]) != len(inputs)
                    or int(imeta["tokens_per_sample"]) != TOKENS_PER_SAMPLE or int(imeta.get("crop", -1)) != 224):
                raise RuntimeError(f"{idir}/metadata.json is not {TASK}'s 224-px {mod} over these {len(inputs)} rows")
            arr = np.load(idir / "tokens.npy", mmap_mode="r")
            present = np.load(idir / "present.npy")
            if arr.shape != (len(inputs), TOKENS_PER_SAMPLE) or present.shape != (len(inputs),):
                raise RuntimeError(f"{idir}: tokens {arr.shape} and present {present.shape} are not one row per view")
            if not present[sel].all():
                raise RuntimeError(f"{idir}: {int((~present[sel]).sum())} views of role {sp.split} have no {mod} tokens")
            self.inputs[mod], self.input_metas[mod] = arr, imeta
        self.maps, self.map_metas, tokenizers = {}, {}, set()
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
            tokenizers.add((fz.get("weights_sha256"), meta.get("palette_sha256"), meta.get("views_sha256")))
            self.maps[lv], self.map_metas[lv] = arr, meta
        if len(tokenizers) != 1 or None in next(iter(tokenizers)):
            raise RuntimeError(f"{tok}: the three levels are not one frozen tokenizer's and palette's over one index: "
                               f"{sorted(map(str, tokenizers))}")
        self.map_meta = self.map_metas[3]
        self.in_rows = inputs.row.to_numpy(np.int64)
        self.views = views[sel].assign(sample_idx=views.row[sel]).reset_index(drop=True)
        if len(self.views) == 0:
            raise RuntimeError(f"{tok}: role {sp.split} has no views")
        self.samples = np.unique(self.views.sample_idx.values)
        self._sample_views = {int(s): g.view.to_numpy(np.int64) for s, g in self.views.groupby("sample_idx", sort=True)}
        self._sample_of = dict(zip(self.views.view.tolist(), self.views.sample_idx.tolist()))
        self._index_of = {int(v): i for i, v in enumerate(self.views.view.tolist())}
        if sp.split == "train":
            self.epoch_size = (len(self.samples) // self.batch) * self.batch
            if self.epoch_size == 0:
                raise ValueError(f"{len(self.samples)} patches < one batch of {self.batch}")
            self._eval_deal = None
        else:
            self.epoch_size = len(self.views)
            self._eval_deal = deal(self.epoch_size, (EVAL_KEY, FORMAT_KEY))
        self._derange = None

    # ------------------------------------------------------------------ formats
    def _epoch_deal(self, epoch: int) -> Tuple[np.ndarray, Dict[int, int]]:
        """(the epoch's slot per position, patch -> position) on `train`."""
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
        """The format a view is served under: on train, the one its patch is dealt at the draw epoch (the patch must
        be served that epoch); on another role, its own."""
        if self.spec.fmt != MIX:
            return self.spec.fmt
        v = int(view)
        if v not in self._sample_of:
            raise KeyError(f"view {v} is not in role {self.spec.split}")
        if self.spec.split != "train":
            return self.format_at(self._index_of[v])
        e = self.draw_epoch if epoch is None else int(epoch)
        pos = self._epoch_deal(e)[1].get(int(self._sample_of[v]))
        if pos is None:
            raise KeyError(f"view {v}'s patch {self._sample_of[v]} is not served in draw epoch {e} (an epoch is cut "
                           f"to {self.epoch_size} of {len(self.samples)} patches)")
        return self.format_at(pos, e)

    # ------------------------------------------------------------------ chunks
    def _in_chunk(self, mod: str, view: int) -> torch.Tensor:
        """[BO_<mod>, the view's codes (+ the modality's offset), EO_<mod>]."""
        info = self.V.get_modality(mod)
        body = torch.from_numpy(np.asarray(self.inputs[mod][int(self.in_rows[int(view)])]).astype(np.int64))
        return torch.cat([torch.tensor([info.bo_id]), body + info.codebook_offset, torch.tensor([info.eo_id])])

    def input_chunks(self, view: int, variant: Optional[str] = None):
        if (self.spec.variant if variant is None else variant) != "full":
            raise ValueError(f"{TASK} writes the full sequences only")
        return [self._in_chunk(m, view) for m in INPUTS], list(INPUTS)

    def map_chunk(self, view: int, level: int = 3, codes: Optional[Sequence[int]] = None) -> torch.Tensor:
        """[BO_MAP_<row of level>, the level's codes (+ the slot's offset), EO_MAP]; `codes` (raster order) replace
        the view's own."""
        if int(level) not in LEVELS:
            raise ValueError(f"level {level}: {LEVELS}")
        c = np.asarray(self.maps[int(level)][int(view)] if codes is None else codes).astype(np.int64)   # uint16 first
        if c.shape != (self.n_map,):
            raise ValueError(f"level {level}: {c.shape} codes, not ({self.n_map},)")
        return torch.tensor(self.lay.map_block(self.spec.arm, LEVEL_ROW[int(level)], c), dtype=torch.long)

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
        at = sum(widths[: len(mods)])
        for w in widths[len(mods):]:                                 # each map's codes and EO_MAP; not its BO_MAP
            labels[at + 1: at + w] = out["input_ids"][at + 1: at + w]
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
        end = BLOCK * (self.n_inputs + first) + 1
        assert int(s["input_ids"][end - 1]) == self.task_tokens[levels[first]], "the prompt does not end in its token"
        return s["input_ids"][:end].clone(), s["position_ids"][:end].clone()

    def step_positions(self, variant: Optional[str] = None, fmt: Optional[str] = None, block: int = 0) -> torch.Tensor:
        """(G,) the positions of map block `block`'s codes under a format, read off a built sequence."""
        f = canonical(self.spec.fmt if fmt is None else fmt)
        if not 0 <= int(block) < len(levels_of(f)):
            raise ValueError(f"format {f} has no block {block}")
        s = self.sequence(int(self.views.view.values[0]), variant, f)
        lo = BLOCK * (self.n_inputs + int(block)) + 1
        return s["position_ids"][lo: lo + self.n_map].clone()

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        v = self.view_at(i)
        return self.sequence(v, fmt=self.format_at(i))


# --------------------------------------------------------------------------- builders (seg_dataset.build)
_REFUSED = ("subset", "subset_sha256", "chain", "dates", "date_curriculum", "in_pinned")


def spec_from_cfg(cfg, want: str) -> Optional[RebenSpec]:
    sc = cfg.get("seg") or {}
    if str(sc.get("task")) != TASK:
        raise ValueError(f"seg.task {sc.get('task')!r}: this builder is {TASK}'s")
    for k in _REFUSED:
        if sc.get(k, None) is not None:
            raise ValueError(f"seg.{k} {sc.get(k)!r}: {TASK}'s sequences take none")
    if sc.get("void", None) not in (None, "kept"):
        raise ValueError(f"seg.void {sc.get('void')!r}: {TASK} has no void rule (every cell is a target, as S)")
    if (int(sc.get("map_shift", 0) or 0) or str(sc.get("map_order", "raster") or "raster") != "raster"
            or int(sc.get("s2_crop", 224) or 224) != 224):
        raise ValueError(f"{TASK}'s maps are raster, unshifted, under the 224-px S2")
    if str(sc.get("route", "map") or "map") != "map":
        raise ValueError(f"seg.route {sc.get('route')!r}: {TASK} is the map route")
    split = sc.get("train_split", "train") if want == "train" else sc.get("eval_split", "val")
    if split is None:
        return None
    lay = MV.for_total(int(cfg.model_config.vocab_size))   # the model's size names the map layout
    if lay.name != MV.COMPACT:
        raise ValueError(f"model_config.vocab_size {int(cfg.model_config.vocab_size)}: {TASK} is on {MV.COMPACT} "
                         f"({lay.name} given)")
    fmt = sc.get("format", MIX) if want == "train" else sc.get("eval_format", MIX)
    return RebenSpec(task=TASK, arm=str(sc.get("arm", ARM)), frames=str(sc.get("frames", "single")), split=str(split),
                     root=Path(str(sc.get("root", ROOT))), base_vocab=lay.base_vocab, map_layout=lay.name,
                     fmt=str(fmt if fmt is not None else MIX))


def build(cfg, want: str = "train") -> Optional[RebenDataset]:
    spec = spec_from_cfg(cfg, want)
    if spec is None:
        return None
    batch = int(cfg.get("total_batch_size") or 1) if want == "train" else 1
    ds = RebenDataset(spec, max_length=int(cfg.max_length), seed=int(cfg.get("seed", 42)), batch=batch)
    print(f"seg {want}: {TASK} arm {spec.arm} split {spec.split} format {spec.fmt} layout {spec.map_layout}: "
          f"{len(ds.samples)} patches, {len(ds)} examples an epoch, {ds.required} tokens (max_length {ds.max_length})")
    return ds
