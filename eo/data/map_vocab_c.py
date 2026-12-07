# eo/data/map_vocab_c.py
"""The compact map layout's registry surface (`map_c`, 85,680 ids; `.venv` and `a2seg`).

Defines no id of its own: every name below is read off eo/data/map_vocab.LAYOUT_C, where the layout and its rules
live (map_vocab's module docstring, THE COMPACT LAYOUT). It exists so that lm_dataset/modality_registry.get_registry
can hand a run whose model has 85,680 ids a registry whose TOTAL_VOCAB_SIZE, EO_MAP, BO_MAP and SLOTS are map_c's,
as eo_vocab_nc does for nc: the config's size check (assert_vocab_size, preflight's check_config) then holds at
85,680, and no consumer can read the full layout's EO_MAP or BO_MAP for a compact model.

Selected by SIZE (dataset geobench_seg with model_config.vocab_size 85,680): the map layouts are told apart by the
model's vocabulary, as seg_dataset.spec_from_cfg and the fine-tune path read them (map_vocab.for_total).
"""
from __future__ import annotations

from typing import Dict

from eo.data import map_vocab as _MV
from eo.data import temporal_vocab_nc as _tvnc
from eo.data.eo_vocab import ModalityInfo

NAME = _MV.COMPACT                                  # "map_c"
LAYOUT = _MV.LAYOUT_C
BASE_VOCAB = LAYOUT.base_vocab                      # 81,296
TOTAL_VOCAB_SIZE = LAYOUT.total                     # 85,680
PAD_ID = LAYOUT.pad_id                              # 81,187, unchanged
EO_MAP = LAYOUT.eo_map                              # 85,671
BO_MAP = dict(LAYOUT.bo_map)                        # 85,672 .. 85,679
SLOTS = dict(LAYOUT.slots)                          # {"b4375_224": (81,296, 4,375)}
ARM = _MV.COMPACT_ARM
MAP = _MV.MAP
MAP_MODALITY_ID = _MV.MAP_MODALITY_ID

MODALITIES: Dict[str, ModalityInfo] = dict(_tvnc.MODALITIES)
MODALITIES[f"{MAP}_{ARM}"] = ModalityInfo(name=f"{MAP}_{ARM}", codebook_size=SLOTS[ARM][1], data_type="map",
                                          tokens_per_sample=_MV.spec(ARM)[1], codebook_offset=SLOTS[ARM][0],
                                          bo_id=BO_MAP["PASTIS"], eo_id=EO_MAP)
MODALITY_TO_ID: Dict[str, int] = dict(_MV.MODALITY_TO_ID)
ID_TO_MODALITY: Dict[int, str] = dict(_MV.ID_TO_MODALITY)

assert TOTAL_VOCAB_SIZE == _MV.TOTAL_VOCAB_SIZE_C == 85_680 and LAYOUT.name == NAME
assert SLOTS[ARM] == _MV.SLOTS["aligned"][0:1] + (4_375,), "b4375_224's codes are the full layout's ids"


def get_modality(name: str) -> ModalityInfo:
    if name.startswith(MAP + "_"):
        return MODALITIES[name]
    return _tvnc.get_modality(name)
