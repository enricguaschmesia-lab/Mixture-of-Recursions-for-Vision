# eo/data/ben_vocab_nc.py
"""BigEarthNet's label vocabulary on the Coords-free temporal table "nc": the 21 ids temporal_vocab_nc
reserves for BEN (`.venv`; A4 Step 4, 2026-11-30).

    [0, 81,188)          eo_vocab_nc, untouched: the six image codebooks, their BO/EO pairs, PAD = 81,187
    81,188 + c           BEN class c, c in 0..18, in the canonical 19-class order (eo/ben/labels.NEW_LABELS)
    81,207               BO_BEN
    81,208               EO_BEN
    [81,209, 81,296)     temporal_vocab_nc's 87 date ids: in the table, never in a BEN sequence
                         TOTAL_VOCAB_SIZE = 81,296

WHY THESE IDS. temporal_vocab_nc reserved them, in ben_vocab's shape, so that a BEN fine-tune of an nc temporal
base finds them there. Both candidate bases of A4 (the single-date base extended to the temporal nc layout, and the
temporal pilot) have this 81,296-id table, so the BEN model is built at that size and nothing is appended.
Every id here is temporal_vocab_nc's, asserted at import.

WHAT A FINE-TUNE TRAINS. `TRAIN_ROWS` is BEN's block, 21 rows: LoRA and head split the table into [0, 81,188)
frozen, these 21 trainable, and the date rows [81,209, 81,296) frozen (eo/finetune/lora.py, the tail).

THE RESET (`RESET`). BEN's rows never occur in pretraining or in the temporal stage, and the table is tied, so
those stages only ever push them down (temporal_vocab's docstring): on the temporal pilot they moved by 0.57 of
their norm. Before a fine-tune uses them they are reset to what extend_checkpoint.py --layout temporal_nc wrote:
mean + 0.01·std·N(0,1) over the base's 81,188 nc rows, generator seed 0, the first 21 of its 108 × d draw
(eo/finetune/extend.reset_rows). On a base fresh from that extension it reproduces the stored rows.

⚠ An nc BEN sequence fed to a v1 model does not raise: its ids are image or Coords ids there. Take the layout
from the checkpoint's vocab_size (`for_vocab_size`), never from the data alone.

Same public surface as ben_vocab: BASE, N_CLASSES, CLASS_IDS, BO_BEN, EO_BEN, TOTAL_VOCAB_SIZE, N_NEW, PAD_ID,
BEN, MODALITIES, MODALITY_TO_ID, ID_TO_MODALITY, INPUT_MODALITIES, get_modality, label_block, decode_label_block,
layout_problems. Import does no file I/O.
"""
from __future__ import annotations

from types import ModuleType
from typing import Dict, List, Sequence

from eo.data import ben_vocab as _ben
from eo.data import eo_vocab_nc as _nc
from eo.data import temporal_vocab as _tv1
from eo.data import temporal_vocab_nc as _tnc
from eo.data.eo_vocab import ModalityInfo

NAME = "nc"

BASE = _tnc.BEN_BASE                       # 81,188: the first BEN id, temporal_vocab_nc's reserved block
N_CLASSES = _ben.N_CLASSES                 # 19
CLASS_IDS: List[int] = [BASE + c for c in range(N_CLASSES)]
BO_BEN = BASE + N_CLASSES                  # 81,207
EO_BEN = BASE + N_CLASSES + 1              # 81,208
N_NEW = _ben.N_NEW                         # 21: BEN's block
TOTAL_VOCAB_SIZE = _tnc.TOTAL_VOCAB_SIZE   # 81,296: the table of the bases this runs on
PAD_ID = _tnc.PAD_ID                       # 81,187, eo_vocab_nc's

#: [lo, hi): the rows a BEN fine-tune trains under LoRA or head (eo/finetune/init.py); the rest stay frozen.
TRAIN_ROWS = (BASE, BASE + N_NEW)
#: The reset of BEN's rows before a fine-tune (eo/finetune/extend.reset_rows): extend_checkpoint's draw for
#: --layout temporal_nc (`n_draw` rows of noise, mean and std over the `ref` rows below them), BEN's the first 21.
RESET = {"rows": TRAIN_ROWS, "ref": _nc.TOTAL_VOCAB_SIZE, "n_draw": _tnc.N_APPENDED, "seed": 0, "noise": 0.01}

BEN: ModalityInfo = _tnc.BEN
MODALITIES: Dict[str, ModalityInfo] = dict(_tnc.MODALITIES)
MODALITY_TO_ID: Dict[str, int] = dict(_tnc.MODALITY_TO_ID)
ID_TO_MODALITY: Dict[int, str] = dict(_tnc.ID_TO_MODALITY)
INPUT_MODALITIES: Dict[str, str] = dict(_ben.INPUT_MODALITIES)   # S2 -> S2L2A, S1 -> S1GRD, as on v1
#: The v1 BEN id of an nc BEN id is nc + SHIFT (decode_label_block delegates to ben_vocab through it).
SHIFT = _ben.BASE - BASE                   # 6,368


def layout_problems(class_ids: Sequence[int], bo_ben: int, eo_ben: int, total: int,
                    reserved=(_tnc.BEN_BASE, _tnc.BASE), nc_total: int = _nc.TOTAL_VOCAB_SIZE,
                    pad_id: int = _nc.PAD_ID, table: int = _tnc.TOTAL_VOCAB_SIZE) -> List[str]:
    """Everything wrong with a proposed nc BEN layout. Empty = valid. The gate feeds it broken ones."""
    out = []
    new = list(class_ids) + [bo_ben, eo_ben]
    if len(set(new)) != len(new):
        out.append("BEN ids are not distinct")
    clash = sorted(i for i in new if 0 <= i < nc_total)
    if clash:
        out.append(f"{len(clash)} BEN ids collide with eo_vocab_nc's ids (e.g. {clash[:3]}): the 'token:8' rule")
    if sorted(new) != list(range(*reserved)):
        out.append(f"BEN ids are not temporal_vocab_nc's reserved block [{reserved[0]}, {reserved[1]})")
    if pad_id != nc_total - 1:
        out.append(f"PAD moved: {pad_id} != {nc_total - 1}")
    if total != table:
        out.append(f"the table is {total}, not the temporal nc table's {table}")
    if list(class_ids) != sorted(class_ids) or bo_ben != max(class_ids) + 1 or eo_ben != bo_ben + 1:
        out.append("not ben_vocab's shape (classes ascending, then BO_BEN, then EO_BEN)")
    return out


# --- Import-time invariants ------------------------------------------------
assert not layout_problems(CLASS_IDS, BO_BEN, EO_BEN, TOTAL_VOCAB_SIZE), \
    layout_problems(CLASS_IDS, BO_BEN, EO_BEN, TOTAL_VOCAB_SIZE)
assert (BEN.codebook_offset, BEN.bo_id, BEN.eo_id, BEN.codebook_size) == (BASE, BO_BEN, EO_BEN, N_CLASSES), \
    "temporal_vocab_nc's reserved BEN block moved"
assert [i + SHIFT for i in CLASS_IDS + [BO_BEN, EO_BEN]] == _ben.CLASS_IDS + [_ben.BO_BEN, _ben.EO_BEN], \
    "not ben_vocab's block, shifted"
assert MODALITY_TO_ID["BEN"] == _ben.MODALITY_TO_ID["BEN"] == 8, "BEN's modality id moved"
assert all(_nc.get_modality(m) == MODALITIES[m] for m in INPUT_MODALITIES.values()), "an input slot moved"
assert "Coords" not in MODALITY_TO_ID
assert RESET["ref"] == BASE and RESET["n_draw"] >= N_NEW


def get_modality(name: str) -> ModalityInfo:
    return _tnc.get_modality(name)            # BEN, Date and the six image modalities; refuses Coords


#: A4 Step 6's T6 (2026-11-30): a patch's acquisition date as an input block, in the temporal table's own date ids
#: (`[BO_Date Y D EO_Date]`, temporal_vocab_nc.date_block), as the temporal pilot was trained with them.
date_block = _tnc.date_block
decode_date_block = _tnc.decode_date_block


def label_block(classes) -> List[int]:
    """Sorted, de-duplicated class indices -> [BO_BEN, ids..., EO_BEN] (ben_vocab.label_block's rule)."""
    return [i - SHIFT for i in _ben.label_block(classes)]


def decode_label_block(ids: Sequence[int], strict: bool = True) -> List[int]:
    """ben_vocab.decode_label_block on nc ids: every id is shifted by SHIFT, which maps exactly this block onto
    v1's and every other nc id onto a non-BEN v1 id, so the strict and lenient rules are v1's own."""
    return _ben.decode_label_block([int(t) + SHIFT for t in ids], strict=strict)


# --- BEN's layout by a checkpoint's size -----------------------------------
def for_vocab_size(vocab_size: int) -> ModuleType:
    """BEN's id layout for a model of this vocabulary size: 87,577 (an extended v1 base) or 87,664 (a v1 temporal
    base, whose BEN ids are ben_vocab's) -> ben_vocab; 81,296 (an nc temporal base) -> this module. Refuses others."""
    import sys
    v = int(vocab_size)
    if v in (_ben.TOTAL_VOCAB_SIZE, _tv1.TOTAL_VOCAB_SIZE):
        return _ben
    if v == TOTAL_VOCAB_SIZE:
        return sys.modules[__name__]
    raise ValueError(f"vocab_size {v}: no BEN layout (v1 {_ben.TOTAL_VOCAB_SIZE} or {_tv1.TOTAL_VOCAB_SIZE}, "
                     f"nc {TOTAL_VOCAB_SIZE})")


def layout(name) -> ModuleType:
    """BEN's registry by EO layout name: "v1" (ben_vocab, the default) or "nc" (this module)."""
    import sys
    if name in (None, "", "v1"):
        return _ben
    if name == NAME:
        return sys.modules[__name__]
    raise ValueError(f"unknown EO vocabulary layout {name!r}: v1 (ben_vocab) or nc (ben_vocab_nc)")
