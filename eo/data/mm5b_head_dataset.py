# eo/data/mm5b_head_dataset.py
"""Route C's examples on MM-5B (Paper C consistency, Step 6, E6; docs/plans/paper_c_mm5b_accuracy.md, 6.10; `.venv`).

A2's Route C (eo/data/seg_head_dataset.py, eo/finetune/seg_head.py), unchanged in form, on MM-5B's crops and one level:

    input_ids      [BO_S2L2A s1..s196 EO_S2L2A][BO_S2L2A s1..s196 EO_S2L2A]   396 tokens, the same block twice
    position_ids   0..395
    modality_ids   S2L2A's on the image tokens, 0 on every BO/EO
    attention_mask ones
    seg_labels     (224, 224) int64: the view's L3 label crop at its dihedral k, 0 = unlabelled (ignored), 1..18

The crops, the epoch order, the view draws and the epoch's length are MM5BDataset's with seed and batch, so a run sees the
views the map route sees (E6's match with S'). The parent is built with format "3" (one 396-token map sequence), whose map
codes are never served here; `seg.void: ignored` loads the root's void mask, used only to check the labels.

THE LABELS. <root>/mm5b/tok/LABELS_L3/: labels.npy, (crops, 224, 224) uint8 at k = 0, samples.npy, the crops' sample_idx,
and metadata.json, written by eo/experiments/paper_c/consistency_step6_head.py labels for the training and selection crops
only. A root without it is refused, and so is the test role: E6's read feeds the test crops through `head_input`, which
serves no label. For every view served, the label's void cells must equal the root's VOID_224 row when it is loaded (a wrong
crop or dihedral raises).

Selected by seg.task mm5b with seg.route head (mm5b_dataset.build's hook). `wrong` in head_input: another crop's S2.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from eo.data import mm5b_dataset as M
from eo.data import seg_dataset as SD
from eo.terramesh_tok.contract import TOKENS_PER_SAMPLE

LABEL_DIR = "LABELS_L3"
LEVEL, FMT = 3, "3"
N_CLASSES, IGNORE, NATIVE = 19, 0, 224          # L3's 18 classes behind the unlabelled 0 (seg_head.wrap_model's hook)
LENGTH = 2 * M.BLOCK                            # 396


class MM5BHeadDataset(M.MM5BDataset):
    def __init__(self, spec: M.MM5BSpec, max_length: Optional[int] = None, seed: int = 42, batch: int = 1,
                 allow_test: bool = False, void: str = "kept", labels: bool = True):
        if spec.fmt != FMT:
            raise ValueError(f"the head reads one level, L{LEVEL}: seg.format and seg.eval_format are {FMT!r}, "
                             f"not {spec.fmt!r}")
        if max_length is not None and int(max_length) != LENGTH:
            raise ValueError(f"Route C's sequence is {LENGTH} tokens (the S2 block twice), not max_length {max_length}")
        super().__init__(spec, max_length=LENGTH, seed=seed, batch=batch, allow_test=allow_test, void=void)
        self.copy_start = M.BLOCK + 1
        mid = self.V.MODALITY_TO_ID[SD.INPUT]
        one = torch.tensor([0] + [mid] * TOKENS_PER_SAMPLE + [0], dtype=torch.long)
        self._modality_ids = torch.cat([one, one])
        self._k = dict(zip(self.views.view.tolist(), self.views.k.tolist()))
        self.labels = None
        if labels:
            self._load_labels()

    def _load_labels(self) -> None:
        if self.spec.split == "test":
            raise PermissionError("the test role has no labels here: E6's read scores it from the read's own truth")
        d = Path(self.spec.root) / M.TASK / "tok" / LABEL_DIR
        if not all((d / f).is_file() for f in ("labels.npy", "samples.npy", "metadata.json")):
            raise RuntimeError(f"{d} is missing: the head needs the root's L3 labels "
                               f"(eo/experiments/paper_c/consistency_step6_head.py labels)")
        meta = json.loads((d / "metadata.json").read_text())
        lab, samples = np.load(d / "labels.npy", mmap_mode="r"), np.load(d / "samples.npy")
        if (meta.get("task") != M.TASK or meta.get("level") != f"L{LEVEL}" or lab.dtype != np.uint8
                or lab.shape != (len(samples), NATIVE, NATIVE) or len(np.unique(samples)) != len(samples)):
            raise RuntimeError(f"{d}: not {M.TASK}'s L{LEVEL} crops ({lab.shape}, {lab.dtype})")
        self._label_row = {int(s): i for i, s in enumerate(samples)}
        missing = [int(s) for s in self.samples if int(s) not in self._label_row]
        if missing:
            raise RuntimeError(f"{d}: {len(missing)} crops of role {self.spec.split} have no label, e.g. {missing[:3]}")
        self.labels = lab

    def view_label(self, view: int) -> np.ndarray:
        """(224, 224) uint8: the view's L3 labels (0 unlabelled) at its dihedral, eo/geobench/s2.dihedral's."""
        from eo.geobench.s2 import dihedral
        v = int(view)
        lab = dihedral(np.asarray(self.labels[self._label_row[int(self._sample_of[v])]]), int(self._k[v]))
        if self.void is not None:
            g = NATIVE // self.side
            void = ~(lab > 0).reshape(self.side, g, self.side, g).any((1, 3)).reshape(-1)
            if not np.array_equal(void, np.asarray(self.void[v], bool)):
                raise RuntimeError(f"view {v}: its label's void cells are not the root's VOID_224 row")
        return lab

    def head_input(self, view: int, source: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """The four input tensors of `view`; `source` names another view whose S2 is written instead (a control)."""
        s2 = self._s2_chunk(int(self.in_rows[int(view if source is None else source), 0]))
        return {"input_ids": torch.cat([s2, s2]), "attention_mask": torch.ones(LENGTH, dtype=torch.long),
                "position_ids": torch.arange(LENGTH, dtype=torch.long), "modality_ids": self._modality_ids.clone()}

    def head_item(self, view: int) -> Dict[str, torch.Tensor]:
        out = self.head_input(view)
        out["seg_labels"] = torch.from_numpy(self.view_label(view).astype(np.int64))
        return out

    def sequence(self, *a, **k):
        raise RuntimeError("Route C's examples are head_item(); a map sequence has no meaning here")

    prompt = sequence

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return self.head_item(self.view_at(i))


def build(cfg, want: str = "train") -> Optional[MM5BHeadDataset]:
    """mm5b_dataset.build's hook for seg.route head. The map route's own checks run on a copy that names the map route."""
    c = copy.deepcopy(cfg)
    c.seg.route = "map"
    if M.repeat_of(cfg)[0] != "none":
        raise ValueError("the head runs on S''s recipe: seg.repeat is refused")
    spec = M.spec_from_cfg(c, want, void_ok=True)
    if spec is None:
        return None
    batch = int(cfg.get("total_batch_size") or 1) if want == "train" else 1
    ds = MM5BHeadDataset(spec, max_length=int(cfg.max_length), seed=int(cfg.get("seed", 42)), batch=batch,
                         void=M.void_of(cfg))
    print(f"seg {want}: {M.TASK} route head L{LEVEL} split {spec.split}: {len(ds.samples)} crops, {len(ds)} examples an "
          f"epoch, {LENGTH} tokens; labels checked against the void mask: {ds.void is not None}")
    return ds
