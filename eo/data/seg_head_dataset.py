# eo/data/seg_head_dataset.py
"""A2 Step 4.2's Route C examples: the view's S2 block written twice, and the view's native label map (`.venv`).

    input_ids      [BO_S2L2A s1..s196 EO_S2L2A][BO_S2L2A s1..s196 EO_S2L2A]   396 tokens, the same block twice
    position_ids   0..395: the second copy at the base's 198-token lattice offset (temporal_dataset's lattice with no
                   date block is sequential)
    modality_ids   S2L2A's on the image tokens, 0 on every BO/EO (assemble_sequence's convention)
    attention_mask ones
    seg_labels     (native, native) int64: the view's label crop and dihedral variant (eo/maps/cells.view_labels, cut as
                   Step 2 cut the map tokens) from eo/maps/sets' train or val set; PASTIS 128 x 128 with void 19,
                   CloudSen12 224 x 224
No `labels`: the head's own loss reads `seg_labels` (eo/finetune/seg_head.py). Everything else is SegDataset's: the views,
the per-(seed, epoch, sample) view draw, the epoch order and its callback (`orders_itself`), the wrong-input derangement.
SegDataset is built with the config's map arm (aligned), whose artifact indexes the views; no map token is read.

Variants: `full`, and `wrong` (another sample's S2 under SegDataset's fixed derangement, the own view's labels: the
wrong-input control). A test split is refused (SegSpec.validate).

PASTIS-7 (Paper C flagship 2, A1 = A2's plan-B item B2, "Route C on PASTIS-7"; docs/plans/paper_c_rl.md §5, A1): the
seven date blocks exactly as Route A's PASTIS-7 sequence writes them (SegDataset.input_chunks), then a second copy of
the LAST date's S2 block where Route A's map sits, with no date block of its own:

    7 x ([BO_Date D EO_Date] [BO_S2L2A s1..s196 EO_S2L2A]), chronological   1,407 tokens; S2 block j at 198 j
    [BO_S2L2A s1..s196 EO_S2L2A]  (group 6's tokens again)                  BO at position 1,386 = Route A's BO_MAP
                                                                            1,605 tokens in all
  position_ids  the lattice (temporal_dataset.lattice_positions: date blocks rewind), so the copy's image token i sits
                at 1,387 + i, 198 after the last date's own token i, and every token of it sees all seven dates
  the head      reads the copy's 196 image tokens: sequence indices P7_COPY_START = 1,408 .. 1,603
                (seg_head.copy_start in eo_seg/s70j_c_p7.yaml; gate RL20 in eo/scripts/verify_rl.py)
  `wrong`       the deranged view's seven blocks and its copy, the view's own labels.
All seven dates only: `seg.dates` and `seg.date_curriculum` are refused here.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from eo.data.seg_dataset import DATE_WIDTH, INPUT, P7, SegDataset, SegSpec
from eo.data.temporal_dataset import lattice_positions
from eo.terramesh_tok.contract import TOKENS_PER_SAMPLE
from lm_dataset.sequence_assembly import assemble_sequence

BLOCK = TOKENS_PER_SAMPLE + 2              # 198
LENGTH = 2 * BLOCK                         # 396
P7_LENGTH = len(P7) * (DATE_WIDTH + BLOCK) + BLOCK          # 1,605: seven dated blocks, then the copy
P7_COPY_START = len(P7) * (DATE_WIDTH + BLOCK) + 1          # 1,408: the copy's first image token (sequence index)
P7_COPY_POSITION = len(P7) * BLOCK                          # 1,386: the copy's BO on the lattice (Route A's BO_MAP)


class SegHeadDataset(SegDataset):
    def __init__(self, spec: SegSpec, max_length: Optional[int] = None, seed: int = 42, batch: int = 1,
                 allow_test: bool = False):
        self.p7 = spec.frames == "p7"
        if self.p7 and (spec.dates is not None or spec.date_curriculum is not None):
            raise ValueError("Route C on PASTIS-7 writes all seven dates: seg.dates and seg.date_curriculum are refused")
        if spec.variant not in ("full", "wrong"):
            raise ValueError(f"Route C's variants are full and wrong, not {spec.variant!r}")
        super().__init__(spec, max_length=None, seed=seed, batch=batch, allow_test=allow_test)
        length = P7_LENGTH if self.p7 else LENGTH
        if max_length is not None and int(max_length) != length:
            raise ValueError(f"Route C's sequence is {length} tokens ("
                             + ("seven dated blocks, then the last S2 block again" if self.p7 else "the S2 block twice")
                             + f"), not max_length {max_length}")
        self.max_length = length
        self.copy_start = P7_COPY_START if self.p7 else BLOCK + 1
        from eo.maps import cells, sets
        self.label_set, ids = sets.load(spec.task, spec.split)
        rows = cells.set_rows(spec.task, ids, self.views.sample_id.tolist())
        self._label_row = dict(zip(self.views.view.values.tolist(), rows.tolist()))
        self._geom = {int(r.view): (int(r.y0), int(r.x0), int(r.size), int(r.k)) for r in self.views.itertuples()}
        mid = self.V.MODALITY_TO_ID[INPUT]
        one = torch.tensor([0] + [mid] * TOKENS_PER_SAMPLE + [0], dtype=torch.long)
        self._modality_ids = torch.cat([one, one])

    def view_label(self, view: int) -> np.ndarray:
        from eo.maps import cells
        y0, x0, size, k = self._geom[int(view)]
        return cells.view_labels(self.label_set, [self._label_row[int(view)]], [y0], [x0], [size], [k])[0]

    def head_item(self, view: int, variant: Optional[str] = None) -> Dict[str, torch.Tensor]:
        variant = self.spec.variant if variant is None else variant
        if variant not in ("full", "wrong"):
            raise ValueError(f"Route C's variants are full and wrong, not {variant!r}")
        if self.p7:
            return self._p7_item(int(view), variant)
        src = self.derangement()[int(view)] if variant == "wrong" else int(view)
        s2 = self._s2_chunk(int(self.in_rows[src][0]))
        ids = torch.cat([s2, s2])
        return {"input_ids": ids, "attention_mask": torch.ones(LENGTH, dtype=torch.long),
                "position_ids": torch.arange(LENGTH, dtype=torch.long), "modality_ids": self._modality_ids.clone(),
                "seg_labels": torch.from_numpy(self.view_label(int(view)).astype(np.int64))}

    def _p7_item(self, view: int, variant: str) -> Dict[str, torch.Tensor]:
        """PASTIS-7's Route C example (module docstring): SegDataset's seven dated blocks under the variant, then the
        last S2 block again, assembled as SegDataset assembles (modality 0 on every BO/EO), on the lattice."""
        chunks, mods = self.input_chunks(view, variant)
        if len(chunks) != 2 * len(P7) or mods[-1] != INPUT or mods[-2] != "Date":
            raise RuntimeError(f"view {view}: {len(chunks)} input blocks {mods[:4]}..., not seven dated S2 blocks")
        chunks, mods = chunks + [chunks[-1].clone()], mods + [INPUT]
        widths = [int(c.shape[0]) for c in chunks]
        if sum(widths) != P7_LENGTH:
            raise RuntimeError(f"view {view}: {sum(widths)} tokens, not {P7_LENGTH}")
        out = assemble_sequence(chunks=chunks, chunk_modality_ids=[self.V.MODALITY_TO_ID[x] for x in mods],
                                chunk_shufflable=[False] * len(chunks), max_length=P7_LENGTH,
                                pad_id=self.lay.pad_id, rng=np.random.default_rng(0), shuffle_image_patches=False)
        pos = lattice_positions(widths, [x == "Date" for x in mods], P7_LENGTH)
        if int(pos[P7_COPY_START - 1]) != P7_COPY_POSITION:
            raise RuntimeError(f"the copy's BO sits at position {int(pos[P7_COPY_START - 1])}, not {P7_COPY_POSITION}")
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"], "position_ids": pos,
                "modality_ids": out["modality_ids"],
                "seg_labels": torch.from_numpy(self.view_label(int(view)).astype(np.int64))}

    def sequence(self, view: int, variant: Optional[str] = None):
        raise RuntimeError("Route C's examples are head_item(); a map sequence has no meaning here")

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return self.head_item(self.view_at(i))
