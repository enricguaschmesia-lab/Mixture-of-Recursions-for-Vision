# eo/routing/mx_classes.py
"""The MoR task-mixture cell's class key (`.venv` / `mor-eo`): which class and stream every position of a Paper C
Thread 1 micro-batch counts under, for the per-update depth shares, the depth table and the criteria (docs plan
mor_task_mixture.md, P0's M1, definitions fixed 2026-12-07 12:27).

THE FRAME is B0's label frame, as the cell's (util/trainer_pt.MoRTrainer._eo_position_class): position t counts under
the class of the token it PREDICTS (t + 1); the last position predicts nothing and is not counted (-1).
  * S2L2A, S1GRD, S1RTC, DEM, NDVI, LULC   image tokens, by modality id (1-6), in every stream
  * BEN          BEN v2's class tokens (modality id 8)
  * Date         date tokens (modality id 9)
  * MAP_<task>   map codes (modality id 10), split by the row's BO_MAP task token: PASTIS, CLOUDSEN12, KUROSIWO
  * Task         a position predicting the task token itself
  * delim        a real position predicting any other delimiter (BO/EO, BO_DATE/EO_DATE, BO_BEN/EO_BEN, EO_MAP) or
                 the padding after the last real token
  * pad          a padding position
Index 0 ("none") is never assigned; it keeps the cell's convention that classes[0] is not a class.
A map code in a row without exactly one of the three known task tokens raises, and so does any modality id outside
{0, 1-6, 8, 9, 10} (Coords, 7: the mixture is Coords-free).

THE STREAM of a micro-batch is read from its content (eo/train/stream_losses.StreamClassifier), with BEN split by its
input count (the mixture buckets BEN's micro-batches by it): single, temporal, ben1, ben2, pastis, cloudsen12,
kurosiwo. A micro-batch whose rows disagree on BEN's input count, or that the classifier calls "mixed", raises.

THE NINE PRIMARY SLOTS (the criteria's): S2L2A, S1 (S1GRD + S1RTC), DEM, NDVI, LULC on stream `single`; BEN on ben1 and
ben2; PASTIS, CLOUDSEN12, KUROSIWO on their own streams (`primary_slot`). THE TABLE KEY (`table_slot_key`, M5): the
image slots apply to that modality in every stream, BEN to BEN's class tokens, each map slot to its task's codes; every
other position (dates, task tokens, delimiters, padding, the last position) is -1 and takes the deepest depth.

Gate: eo/scripts/verify_mor_mx.py (MX1). Runs in `.venv`: torch only, no terratorch.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

IMAGE = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC")
MAP_TASKS = ("PASTIS", "CLOUDSEN12", "KUROSIWO")
CLASSES: Tuple[str, ...] = ("none",) + IMAGE + ("BEN", "Date") + tuple(f"MAP_{t}" for t in MAP_TASKS) + (
    "Task", "delim", "pad")
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
STREAMS: Tuple[str, ...] = ("single", "temporal", "ben1", "ben2", "pastis", "cloudsen12", "kurosiwo")
STREAM_INDEX = {s: i for i, s in enumerate(STREAMS)}
MAP_STREAM = {"PASTIS": "pastis", "CLOUDSEN12": "cloudsen12", "KUROSIWO": "kurosiwo"}

SLOTS: Tuple[str, ...] = ("S2L2A", "S1", "DEM", "NDVI", "LULC", "BEN", "PASTIS", "CLOUDSEN12", "KUROSIWO")
IMAGE_SLOTS = SLOTS[:5]
#: each class's table slot (M5), -1 for none
TABLE_SLOT_OF_CLASS = {"S2L2A": 0, "S1GRD": 1, "S1RTC": 1, "DEM": 2, "NDVI": 3, "LULC": 4, "BEN": 5,
                       "MAP_PASTIS": 6, "MAP_CLOUDSEN12": 7, "MAP_KUROSIWO": 8}
#: modality ids of the mixture (eo/data/map_vocab_c.ID_TO_MODALITY); 7 (Coords) has none
MODALITY_ID = {"S2L2A": 1, "S1GRD": 2, "S1RTC": 3, "DEM": 4, "NDVI": 5, "LULC": 6, "BEN": 8, "Date": 9, "MAP": 10}


def primary_slot(stream: str, cls: str) -> Optional[str]:
    """The primary slot a (stream, class) cell belongs to, or None (reported beside)."""
    if stream == "single":
        if cls in ("S1GRD", "S1RTC"):
            return "S1"
        return cls if cls in IMAGE else None
    if stream in ("ben1", "ben2"):
        return "BEN" if cls == "BEN" else None
    for task, s in MAP_STREAM.items():
        if stream == s and cls == f"MAP_{task}":
            return task
    return None


def primary_cells() -> Dict[str, List[Tuple[int, int]]]:
    """slot -> [(stream index, class index)] over every cell that slot pools."""
    out: Dict[str, List[Tuple[int, int]]] = {s: [] for s in SLOTS}
    for si, s in enumerate(STREAMS):
        for ci, c in enumerate(CLASSES):
            p = primary_slot(s, c)
            if p is not None:
                out[p].append((si, ci))
    return out


class MixKey:
    """The class key for one vocabulary size (85,680: map_c). Holds the lookup tables on CPU; every method takes and
    returns tensors on the caller's device."""

    def __init__(self, vocab_size: int):
        from eo.data import map_vocab as MV
        from eo.data import temporal_vocab_nc as TV
        from eo.train.stream_losses import StreamClassifier
        lay = MV.for_total(int(vocab_size))
        if lay.name != MV.COMPACT:
            raise ValueError(f"the mixture's class key is for the compact map layout ({MV.TOTAL_VOCAB_SIZE_C}), "
                             f"not {vocab_size} ({lay.name})")
        self.vocab_size = int(vocab_size)
        self.task_ids = {t: int(lay.bo(t)) for t in MAP_TASKS}
        self.other_task_ids = sorted(int(v) for k, v in lay.bo_map.items() if k not in MAP_TASKS)
        self.image_bo = [int(TV.get_modality(m).bo_id) for m in IMAGE]
        self.classifier = StreamClassifier(int(vocab_size))
        lut = torch.full((11,), -2, dtype=torch.long)       # modality id -> class index; -2 refused; MAP resolved per row
        lut[0] = -1
        for m in IMAGE:
            lut[MODALITY_ID[m]] = CLASS_INDEX[m]
        lut[MODALITY_ID["BEN"]] = CLASS_INDEX["BEN"]
        lut[MODALITY_ID["Date"]] = CLASS_INDEX["Date"]
        lut[MODALITY_ID["MAP"]] = -3
        self.lut = lut
        slot = torch.full((len(CLASSES),), -1, dtype=torch.long)
        for c, s in TABLE_SLOT_OF_CLASS.items():
            slot[CLASS_INDEX[c]] = s
        self.slot_of_class = slot

    # ------------------------------------------------------------------ streams
    @torch.no_grad()
    def stream(self, input_ids: torch.Tensor) -> str:
        s = self.classifier.classify(input_ids)
        if s == "mixed":
            raise ValueError("a micro-batch the stream classifier calls mixed: the mixture serves one stream a micro-batch")
        if s != "ben":
            return s
        n = torch.stack([(input_ids == b).any(dim=1) for b in self.image_bo], dim=1).sum(dim=1)
        vals = sorted(set(int(v) for v in n.tolist()))
        if len(vals) != 1 or vals[0] not in (1, 2):
            raise ValueError(f"a BEN micro-batch whose rows hold {vals} image inputs (one count of 1 or 2 expected)")
        return f"ben{vals[0]}"

    # ------------------------------------------------------------------ classes
    @torch.no_grad()
    def row_task(self, input_ids: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        """(B,) class index of each row's map codes (MAP_<task>), -1 for a row without map codes. Raises on a map row
        without exactly one known task token, or with another layout task token."""
        has_map = (modality_ids == MODALITY_ID["MAP"]).any(dim=1)
        hits = torch.stack([(input_ids == self.task_ids[t]).sum(dim=1) for t in MAP_TASKS], dim=1)
        other = torch.zeros_like(has_map)
        for t in self.other_task_ids:
            other |= (input_ids == t).any(dim=1)
        out = torch.full(has_map.shape, -1, dtype=torch.long, device=input_ids.device)
        if bool(other.any()):
            raise ValueError("a row holds a task token outside PASTIS, CLOUDSEN12, KUROSIWO")
        ok = (hits.sum(dim=1) == 1)
        if bool((has_map & ~ok).any()):
            raise ValueError("a row with map codes holds no single known task token")
        idx = hits.argmax(dim=1)
        cls = torch.tensor([CLASS_INDEX[f"MAP_{t}"] for t in MAP_TASKS], device=input_ids.device)[idx]
        return torch.where(has_map, cls, out)

    @torch.no_grad()
    def position_class(self, input_ids: torch.Tensor, modality_ids: torch.Tensor,
                       attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, L) long class index of each position in the label frame; -1 at the last position (module docstring)."""
        mids = modality_ids.long()
        if int(mids.min()) < 0 or int(mids.max()) >= self.lut.numel():
            raise ValueError(f"modality ids outside 0..{self.lut.numel() - 1}: {sorted(torch.unique(mids).tolist())}")
        lut = self.lut.to(mids.device)
        nxt = lut[mids[:, 1:]]
        if bool((nxt == -2).any()):
            bad = sorted(torch.unique(mids[:, 1:][nxt == -2]).tolist())
            raise ValueError(f"a position predicts modality id(s) {bad}, which the mixture's class key does not know")
        task = self.row_task(input_ids, mids)                             # (B,)
        nxt = torch.where(nxt == -3, task.unsqueeze(1).expand_as(nxt), nxt)
        nxt_id = input_ids[:, 1:]
        is_task = torch.zeros_like(nxt_id, dtype=torch.bool)
        for t in self.task_ids.values():
            is_task |= nxt_id == t
        real = attention_mask[:, :-1].bool()
        zero = torch.where(is_task, torch.full_like(nxt, CLASS_INDEX["Task"]),
                           torch.where(real, torch.full_like(nxt, CLASS_INDEX["delim"]),
                                       torch.full_like(nxt, CLASS_INDEX["pad"])))
        out = torch.full_like(mids, -1)
        out[:, :-1] = torch.where(nxt >= 0, nxt, zero)
        return out

    @torch.no_grad()
    def stream_class(self, input_ids, modality_ids, attention_mask) -> Tuple[str, torch.Tensor]:
        """(stream, (B, L) combined key stream_index * len(CLASSES) + class, -1 at the last position)."""
        s = self.stream(input_ids)
        cls = self.position_class(input_ids, modality_ids, attention_mask)
        return s, torch.where(cls >= 0, cls + STREAM_INDEX[s] * len(CLASSES), cls)

    @torch.no_grad()
    def table_slot_key(self, input_ids, modality_ids, attention_mask) -> torch.Tensor:
        """(B, L) long table slot (index into SLOTS) of each position, -1 where none (module docstring)."""
        cls = self.position_class(input_ids, modality_ids, attention_mask)
        return torch.where(cls >= 0, self.slot_of_class.to(cls.device)[cls.clamp(min=0)], cls)


def input_frame_class(key: MixKey, input_ids, modality_ids, attention_mask) -> torch.Tensor:
    """THE CONTROL (MX1): each position keyed by its OWN token's class (the input frame) instead of the next one's.
    Built from position_class on a sequence shifted one position right, so it is the same key applied to the wrong
    token."""
    pad = torch.zeros_like(modality_ids[:, :1])
    shifted = torch.cat([pad, modality_ids], dim=1)
    ids = torch.cat([input_ids[:, :1], input_ids], dim=1)
    am = torch.cat([attention_mask[:, :1], attention_mask], dim=1)
    return key.position_class(ids, shifted, am)[:, :-1]


def map_as_input_class(key: MixKey, input_ids, modality_ids, attention_mask) -> torch.Tensor:
    """THE SECOND CONTROL (MX1): map positions keyed as their task's input modality (S2L2A for PASTIS and CloudSen12,
    S1GRD for KuroSiwo), i.e. no class of their own."""
    cls = key.position_class(input_ids, modality_ids, attention_mask)
    sub = {CLASS_INDEX["MAP_PASTIS"]: CLASS_INDEX["S2L2A"], CLASS_INDEX["MAP_CLOUDSEN12"]: CLASS_INDEX["S2L2A"],
           CLASS_INDEX["MAP_KUROSIWO"]: CLASS_INDEX["S1GRD"]}
    out = cls.clone()
    for a, b in sub.items():
        out[cls == a] = b
    return out


def shares_by_slot(counts, streams: Sequence[str] = STREAMS, classes: Sequence[str] = CLASSES):
    """counts (n_streams, n_classes, Nr) -> {slot: (Nr,) pooled counts} over the primary cells (numpy or torch)."""
    import numpy as np
    c = np.asarray(counts)
    out = {}
    for slot in SLOTS:
        acc = np.zeros(c.shape[-1], dtype=np.int64)
        for si, s in enumerate(streams):
            for ci, k in enumerate(classes):
                if primary_slot(s, k) == slot:
                    acc += c[si, ci].astype(np.int64)
        out[slot] = acc
    return out
