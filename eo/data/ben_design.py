# eo/data/ben_design.py
"""BigEarthNet v2's other output designs (A4, docs/plans/a4_ben_v2_design.md, pre-registered 2026-12-01 14:45), behind the
config key `ben.output` (`.venv`).

    set       absent or "set": eo/data/ben_dataset.py's label block, exactly as before. This module is not even imported
              (lm_dataset/load_dataset._build_ben routes here only for another value).
    queries   P-Q: 19 class queries answered in one pass.
    map       P-R: an aligned 196-token class map, from reBEN's reference maps.
    mil       P-M: 196 aligned cells, pooled to the image's labels (multiple-instance learning).

INPUTS. Exactly the set design's: the design dataset COMPOSES a BenTokenDataset (ben_dataset.from_config, the same keys) and
asks it for each example's inputs, `inputs_for(pos)`, keyed on (seed, epoch, row) as ever, so every design sees T1's input
sets and order example by example (gate ZD2). With `ben.dihedral` (O4b's 8 views, training role only; added 2026-12-02 for
design (D), M with the views), each example's inputs are read in the view the base draws for it, `view_for(pos)`, so the
design sees O4b's inputs example by example (gate ZD12); without it `view_for` is 0 and every example is as before. Prompts
stay in view 0 (val is decoded in view 0, as O4b's). `ben.oversample` and `ben.order` change only the set design's examples,
so a design refuses them. Only this surface of BenTokenDataset is used: inputs_for(pos), view_for(pos),
_chunk(src, row, view), date_chunk(row), classes(row), set_epoch(epoch), rows, date, V, seed, epoch, index_frame, condition,
oversample, order.

THE BLOCKS (after the inputs, where the label block sits; with the date, on the lattice as before):

    queries   BO_BEN c_0 c_1 ... c_18 EO_BEN                21 ids. At class k's query the next-token target is c_k if
                                                             class k is present, else EO_BEN: label[pos(c_{k+1})] is
                                                             class k's answer, label[pos(EO_BEN)] class 18's.
    map       BO_BEN m_1 ... m_196 EO_BEN                   198 ids. m_i = CLASS_IDS[cells19[row, i - 1]]: cell i's
                                                             dominant class (raster 14 r + c). BO_BEN at 198 x (input
                                                             blocks), so m_i is 198 (or 396) positions after its input
                                                             token. Next-token targets on m_1 .. m_196 and EO_BEN.
    mil       BO_BEN x 196, EO_BEN                           197 ids. Cell i is read at BO_BEN's position + i - 1 (where
                                                             `map` predicts m_i). Its labels carry the patch's 19 answers
                                                             (c_k or EO_BEN) at the last 19 cells' label positions, so the
                                                             batch stays the closed five keys; `mil_loss` pools and scores.

Ids: only BEN's 21 (ben_vocab_nc's block), so the table, the reset and LoRA's trainable rows are the set design's.
Every label outside the block is -100 (loss on the output only, as `loss_on: labels`).

THE CELLS (`ben.refmap`, a directory): cells19.npy, (rows of the BEN v2 index, 196) int8, -1 on rows without a map (the
test split), written by eo/experiments/bigearthnet/benv2_design_refmaps.py `cells`; its SHA-256 is pinned here.

Runs in `.venv`.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from lm_dataset.sequence_assembly import assemble_sequence

OUTPUTS = ("set", "queries", "map", "mil")
N_CELLS = 196
GRID = 14
REFMAP_ROOT = "/data/enric/data/reben/benv2_refmaps"
CELLS_FILE = "cells19.npy"
#: cells19.npy as written on 2026-12-01 (benv2_design_refmaps.py cells; /data/enric/data/reben/benv2_refmaps/cells19.json)
CELLS_SHA256 = "957d75e45a21b10ee6a55e3333b648937afa3e755a0afa78a5103353c4315cb7"
#: P-M's pooling: log-sum-exp with this sharpness (pre-registered)
MIL_R = 5.0
BLOCK_WIDTH = {"queries": 21, "map": N_CELLS + 2, "mil": N_CELLS + 1}


def output_of(cfg) -> str:
    out = ((cfg.get("ben") or {}).get("output", None)) or "set"
    if out not in OUTPUTS:
        raise ValueError(f"ben.output {out!r}: one of {OUTPUTS}")
    return out


def load_cells(root: str, n_rows: Optional[int] = None, check_sha: bool = True) -> np.ndarray:
    """cells19.npy under `root`, its SHA-256 checked against the pinned one (the file on RCP must be the same bytes)."""
    p = Path(root) / CELLS_FILE
    a = np.load(p)
    if check_sha:
        h = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        if h != CELLS_SHA256:
            raise RuntimeError(f"{p}: array sha256 {h[:12]}… is not the pinned {CELLS_SHA256[:12]}…")
    if a.ndim != 2 or a.shape[1] != N_CELLS or a.dtype != np.int8:
        raise RuntimeError(f"{p}: {a.shape} {a.dtype}, expected (rows, {N_CELLS}) int8")
    if n_rows is not None and a.shape[0] != n_rows:
        raise RuntimeError(f"{p}: {a.shape[0]} rows, the index has {n_rows}")
    return a


class BenDesignDataset(Dataset):
    """One of P-Q's, P-R's or P-M's examples per patch, on a BenTokenDataset's inputs (module docstring)."""

    def __init__(self, base, output: str, max_length: Optional[int] = None, cells: Optional[np.ndarray] = None):
        super().__init__()
        if output not in BLOCK_WIDTH:
            raise ValueError(f"output {output!r}: one of {tuple(BLOCK_WIDTH)} (\"set\" is ben_dataset's own)")
        if getattr(base, "prompts_only", False) or getattr(base, "teacher", None) is not None:
            raise ValueError("a design dataset needs a labelled BenTokenDataset (no prompts_only, no teacher)")
        if getattr(base, "source", None) != "benv2":
            raise ValueError("the output designs exist for BEN v2 only")
        if getattr(base, "oversample", None) or getattr(base, "order", "canonical") != "canonical":
            raise ValueError("ben.oversample and ben.order change the set design's examples only; a design refuses them")
        self.base, self.output, self.V = base, output, base.V
        self.rows = base.rows
        self.date = base.date
        if output == "map":
            if cells is None:
                raise ValueError("output map needs the reference map cells (ben.refmap)")
            if len(cells) != base.n_rows:
                raise ValueError(f"cells cover {len(cells)} rows, the index has {base.n_rows}")
            if (cells[self.rows] < 0).any():
                raise RuntimeError(f"{int((cells[self.rows] < 0).any(1).sum())} selected rows have no map cells")
        self.cells = cells
        from eo.data.ben_dataset import DATE_WIDTH, INPUT_WIDTH, _COND_INPUTS
        self._cond_inputs, self._input_width, self._date_width = _COND_INPUTS, INPUT_WIDTH, DATE_WIDTH
        conds = base.conditions if base.condition == "random" else (base.condition,)
        n_inputs = max(len(_COND_INPUTS[c]) for c in conds)
        self.required_length = n_inputs * INPUT_WIDTH + BLOCK_WIDTH[output] + (DATE_WIDTH if self.date != "none" else 0)
        if max_length is None:
            self.max_length = self.required_length
        elif int(max_length) < self.required_length:
            raise ValueError(f"max_length={max_length} < required {self.required_length} for output {output}")
        else:
            self.max_length = int(max_length)

    # --- the base's plumbing ------------------------------------------------
    def set_epoch(self, epoch: int):
        self.base.set_epoch(epoch)

    @property
    def epoch(self) -> int:
        return self.base.epoch

    @property
    def index_frame(self):
        return self.base.index_frame

    @property
    def source(self):
        return self.base.source

    @property
    def conditions(self):
        return self.base.conditions

    @property
    def loss_on(self):
        return f"output:{self.output}"

    def classes(self, row: int) -> List[int]:
        return self.base.classes(row)

    def __len__(self) -> int:
        return len(self.base)

    # --- the output block ------------------------------------------------------
    def truth(self, row: int) -> np.ndarray:
        """(19,) bool: the patch's classes."""
        t = np.zeros(self.V.N_CLASSES, dtype=bool)
        t[self.base.classes(int(row))] = True
        return t

    def block_ids(self, row: int) -> List[int]:
        V = self.V
        if self.output == "queries":
            return [V.BO_BEN] + list(V.CLASS_IDS) + [V.EO_BEN]
        if self.output == "map":
            return [V.BO_BEN] + [V.CLASS_IDS[int(c)] for c in self.cells[int(row)]] + [V.EO_BEN]
        return [V.BO_BEN] * N_CELLS + [V.EO_BEN]                       # mil

    def answers(self, row: int) -> List[int]:
        """The 19 answer ids of P-Q and P-M: c_k if class k is present, else EO_BEN."""
        t = self.truth(row)
        return [self.V.CLASS_IDS[k] if t[k] else self.V.EO_BEN for k in range(self.V.N_CLASSES)]

    def block_labels(self, row: int) -> torch.Tensor:
        """The block's labels, aligned with block_ids (HF shifts: label j is the target of the logits at j - 1)."""
        w = BLOCK_WIDTH[self.output]
        lab = torch.full((w,), -100, dtype=torch.long)
        if self.output == "queries":
            lab[2: 2 + self.V.N_CLASSES] = torch.tensor(self.answers(row))           # pos(c_{k+1}) = 2 + k; EO_BEN = 20
        elif self.output == "map":
            lab[1:] = torch.tensor(self.block_ids(row)[1:])                           # m_1 .. m_196, EO_BEN
        else:
            lab[w - self.V.N_CLASSES: w] = torch.tensor(self.answers(row))            # the last 19 cells' label positions
        return lab

    def _chunks(self, pos: int, row: int, srcs: Sequence[str], input_row: Optional[int] = None, view: int = 0):
        r_in = row if input_row is None else int(input_row)
        chunks = [self.base._chunk(s, r_in, view) for s in srcs]
        mids = [self.V.MODALITY_TO_ID[self.V.INPUT_MODALITIES[s]] for s in srcs]
        if self.date != "none":
            chunks = [self.base.date_chunk(r_in)] + chunks
            mids = [self.V.MODALITY_TO_ID["Date"]] + mids
        return chunks, mids

    def __getitem__(self, pos: int) -> Dict[str, torch.Tensor]:
        row = int(self.rows[pos])
        srcs = self.base.inputs_for(int(pos))
        view = self.base.view_for(int(pos))                    # O4b's view draw; 0 without ben.dihedral
        chunks, mids = self._chunks(pos, row, srcs, view=view)
        block = torch.tensor(self.block_ids(row), dtype=torch.long)
        out = assemble_sequence(chunks=chunks + [block], chunk_modality_ids=mids + [self.V.MODALITY_TO_ID["BEN"]],
                                chunk_shufflable=[False] * (len(chunks) + 1), max_length=self.max_length,
                                pad_id=self.V.PAD_ID, rng=np.random.default_rng(0), shuffle_image_patches=False)
        if self.date != "none":
            from eo.data.temporal_dataset import lattice_positions
            out["position_ids"] = lattice_positions([int(c.shape[0]) for c in chunks + [block]],
                                                    [True] + [False] * len(chunks), self.max_length)
        n_in = sum(int(c.shape[0]) for c in chunks)
        labels = torch.full_like(out["labels"], -100)
        labels[n_in: n_in + int(block.shape[0])] = self.block_labels(row)
        out["labels"] = labels
        return out

    # --- prompts for scoring -----------------------------------------------------
    def prompt(self, pos: int, condition: str, input_row: Optional[int] = None) -> torch.Tensor:
        """The scoring prompt: the inputs, then
            queries  BO_BEN c_0 .. c_18          (read: the logits at the last 19 positions)
            map      BO_BEN                       (then 196 generated cells)
            mil      BO_BEN x 196                 (read: the logits at the last 196 positions)
        `input_row` substitutes another patch's inputs (the wrong-input control); the truth stays this patch's."""
        row = int(self.rows[pos])
        chunks, _ = self._chunks(pos, row, self._cond_inputs[condition], input_row)
        V = self.V
        tail = {"queries": [V.BO_BEN] + list(V.CLASS_IDS), "map": [V.BO_BEN], "mil": [V.BO_BEN] * N_CELLS}[self.output]
        return torch.cat(chunks + [torch.tensor(tail, dtype=torch.long)])

    def prompt_positions(self, pos: int, condition: str) -> Optional[torch.Tensor]:
        """None without a date (the model's 0..L-1); with one, the lattice: the date at 0..3, then everything from 0."""
        if self.date == "none":
            return None
        from eo.data.temporal_dataset import lattice_positions
        n_tail = {"queries": 1 + self.V.N_CLASSES, "map": 1, "mil": N_CELLS}[self.output]
        widths = [self._date_width] + [self._input_width] * len(self._cond_inputs[condition]) + [n_tail]
        return lattice_positions(widths, [True] + [False] * (len(widths) - 1), sum(widths))


def from_config(cfg, role: str, condition: str = "random", **kw) -> BenDesignDataset:
    """The design dataset a run's config names: ben_dataset.from_config's BenTokenDataset for the inputs (the same keys:
    source, root, date, conditions, seed), wrapped for `ben.output`; `ben.refmap` names the cells' directory (map only)."""
    from eo.data import ben_dataset as BD
    output = output_of(cfg)
    if output == "set":
        raise ValueError("ben.output set is ben_dataset's own: use eo.data.ben_dataset.from_config")
    max_length = kw.pop("max_length", None)
    if max_length is None:
        max_length = cfg.get("max_length", None)
    base = BD.from_config(cfg, role, condition=condition, max_length=BD.MAX_LENGTH_BOUND + 4, **kw)
    cells = None
    if output == "map":
        root = (cfg.get("ben") or {}).get("refmap", None) or REFMAP_ROOT
        cells = load_cells(root, n_rows=base.n_rows)
    return BenDesignDataset(base, output, max_length=max_length, cells=cells)


def build(cfg, want: str = "train"):
    """lm_dataset/load_dataset._build_ben's route for ben.output != set: the train role, or the eval role (None if none)."""
    bcfg = cfg.get("ben", {}) or {}
    if bcfg.get("unlab", None):
        raise ValueError("ben.unlab (teacher blocks) exists for the set design only")
    role = bcfg.get("train_role", "train") if want == "train" else bcfg.get("eval_role", None)
    if role is None:
        return None
    ds = from_config(cfg, role, max_length=cfg.max_length)
    print(f"BEN {want} (design {ds.output}): source {ds.source}, layout {ds.V.__name__}, role {role}, {len(ds)} patches, "
          f"conditions {ds.conditions}, date {ds.date}, max_length {ds.max_length} (required {ds.required_length}), "
          f"views {ds.base.dihedral or 'none'}")
    return ds


# ------------------------------------------------------------------------------------------------ P-M's loss
def mil_scores(cell_logits: torch.Tensor, class_ids: Sequence[int], eo_id: int, r: float = MIL_R) -> torch.Tensor:
    """cell_logits (B, 196, V) or (B, 196, n) restricted -> (B, 19) pooled logits z_c:
    s_i(c) = logit(c) - logit(EO_BEN) at cell i; z_c = (1/r) (logsumexp_i r s_i(c) - log 196)."""
    s = cell_logits[..., list(class_ids)].float() - cell_logits[..., [eo_id]].float()          # (B, 196, 19)
    return (torch.logsumexp(r * s, dim=1) - np.log(s.shape[1])) / r


def mil_loss(logits: torch.Tensor, labels: torch.Tensor, V, num_items_in_batch=None, r: float = MIL_R) -> torch.Tensor:
    """P-M's loss from HF's (logits, labels): per row the last labelled position q holds class 18's answer, the 19 answers
    sit at q - 18 .. q, and the 196 cells are read from the logits at q - 196 .. q - 1. BCE of the pooled score against the
    answers, summed, divided by num_items_in_batch (HF's count of labelled positions over the accumulated micro-batches:
    19 per patch) or, without it, by this batch's 19 x B: the mean over (patch, class) either way."""
    B, L = labels.shape
    lab = labels != -100
    if not bool((lab.sum(1) == V.N_CLASSES).all()):
        raise RuntimeError(f"mil_loss: each row must carry exactly {V.N_CLASSES} labels, got {lab.sum(1).tolist()}")
    q = L - 1 - torch.argmax(lab.flip(1).to(torch.int64), dim=1)                                  # (B,) last labelled
    if bool((q < N_CELLS).any()):
        raise RuntimeError("mil_loss: a row's cells would start before position 0")
    ar = torch.arange(N_CELLS, device=labels.device)
    cell_pos = (q.unsqueeze(1) - N_CELLS + ar.unsqueeze(0))                                       # (B, 196): q-196 .. q-1
    ans_pos = (q.unsqueeze(1) - (V.N_CLASSES - 1) + torch.arange(V.N_CLASSES, device=labels.device).unsqueeze(0))
    ans = torch.gather(labels, 1, ans_pos)                                                        # (B, 19)
    cls = torch.tensor(list(V.CLASS_IDS), device=labels.device)
    if not bool(((ans == cls.unsqueeze(0)) | (ans == V.EO_BEN)).all()):
        raise RuntimeError("mil_loss: an answer is neither its class id nor EO_BEN")
    y = (ans == cls.unsqueeze(0)).float()
    ids = torch.tensor(list(V.CLASS_IDS) + [V.EO_BEN], device=logits.device)
    sub = logits.index_select(-1, ids)                                                             # (B, L, 20)
    sub = torch.gather(sub, 1, cell_pos.unsqueeze(-1).expand(-1, -1, sub.shape[-1]))               # (B, 196, 20)
    z = mil_scores(sub, list(range(V.N_CLASSES)), V.N_CLASSES, r)
    tot = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum")
    if num_items_in_batch is None:
        return tot / (B * V.N_CLASSES)
    n = num_items_in_batch.to(tot.device) if torch.is_tensor(num_items_in_batch) else torch.tensor(float(num_items_in_batch))
    return tot / n.to(tot.dtype)


def compute_loss_func(cfg):
    """pretrain.py's hook: HF Trainer's `compute_loss_func` for ben.output mil, None for every other run."""
    if (cfg.get("dataset") != "ben_multimodal") or output_of(cfg) != "mil":
        return None
    from lm_dataset.modality_registry import get_registry
    V = get_registry(cfg)

    def f(outputs, labels, num_items_in_batch=None):
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs[0]
        return mil_loss(logits, labels, V, num_items_in_batch)
    return f
