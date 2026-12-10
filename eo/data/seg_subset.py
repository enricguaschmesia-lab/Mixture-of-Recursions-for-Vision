# eo/data/seg_subset.py
"""A pinned subset of a map task's training samples, cycled to the full set's epoch (`.venv`).

Paper C Thread 1, C1.4: KuroSiwo's label curve fine-tunes on 1%, 10% and 100% of its 4,000 training samples. The 100%
runs take SegDataset unchanged; the other two take this class, named in the config by a file and its SHA-256:

    seg:
      subset: eo/data/subsets/kurosiwo_10pct.json     # relative to the repository, or absolute
      subset_sha256: <the file's SHA-256>

Both keys or neither (`from_cfg`), training only: evaluation always reads its whole split. Every training path builds
its spec with seg_dataset.spec_from_cfg, which refuses a config that names a subset unless the caller is
seg_dataset.build, so a path that does not know the subset (the mixture, the replay set) stops instead of training on
every sample.

THE FILE (eo/experiments/paper_c/thread1_subsets.py writes it): the task, the split "train", n_total, n, the draw's seed
and rule, and sample_idx, the n samples in the order drawn. The order in the file plays no part here.

THE EPOCH. With N training samples and a subset of n, n must divide N. An epoch stays the full set's, N examples cut to
whole batches, so an eval interval is the specialist's (KuroSiwo: 125 steps of 32): the subset is served R = N / n
times. Pass p = e R + j (j = 0 .. R - 1) of epoch e is its own permutation of the subset, keyed on (seed, p), and draws
each sample's view at p (SegDataset.draw_view). With the whole training set as the subset, R = 1 and p = e, so the
stream is SegDataset's own, index for index (gate T15, verify_thread1.py).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from eo.data.seg_dataset import SegDataset, SegSpec

REPO = Path(__file__).resolve().parents[2]
KEYS = ("subset", "subset_sha256")


def from_cfg(cfg) -> Optional[Dict[str, str]]:
    """{"subset": path, "subset_sha256": hash} of a config that names a subset, or None. One key alone is refused: a
    file nobody pinned, or a pin whose file is missing (which would train on every sample)."""
    sc = cfg.get("seg") or {}
    got = {k: sc.get(k, None) for k in KEYS}
    if all(v is None for v in got.values()):
        return None
    if any(not v for v in got.values()):
        raise ValueError(f"seg.subset and seg.subset_sha256 go together, got {got}")
    return {k: str(v) for k, v in got.items()}


def load(path: str, sha256: str, task: str) -> Dict:
    """The subset's record, after its checks: the file's SHA-256, the task, the training split, n distinct samples."""
    p = Path(path)
    p = p if p.is_absolute() else REPO / p
    if not p.is_file():
        raise FileNotFoundError(f"seg.subset {p} does not exist")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise RuntimeError(f"{p} does not hash to seg.subset_sha256 {sha256[:12]}")
    d = json.loads(raw)
    ids = d.get("sample_idx")
    if d.get("task") != task or d.get("split") != "train":
        raise ValueError(f"{p} is a subset of {d.get('task')!r} {d.get('split')!r}, not of {task!r} 'train'")
    if not ids or len(set(ids)) != len(ids) or int(d["n"]) != len(ids):
        raise ValueError(f"{p}: sample_idx must hold its n = {d.get('n')} samples, each once")
    return d


class SegSubsetDataset(SegDataset):
    """SegDataset's training split restricted to a pinned subset, cycled to the full epoch (module docstring)."""

    def __init__(self, spec: SegSpec, subset: str, subset_sha256: str, **kw):
        if spec.split != "train" or spec.date_curriculum is not None:
            raise ValueError("a subset restricts a training split, without a date curriculum")
        self.subset = load(subset, subset_sha256, spec.task)
        self.subset_sha256 = subset_sha256
        super().__init__(spec, **kw)

    def _load(self) -> None:
        super()._load()
        full = self.samples
        ids = np.sort(np.asarray(self.subset["sample_idx"], np.int64))
        missing = np.setdiff1d(ids, full)
        if missing.size:
            raise ValueError(f"the subset holds {missing.size} samples that are not training samples of "
                             f"{self.spec.task}, e.g. {missing[:3].tolist()}")
        if int(self.subset["n_total"]) != len(full) or len(full) % len(ids):
            raise ValueError(f"a subset of {len(ids)} from {self.subset['n_total']} samples: the training split has "
                             f"{len(full)}, which must be the same and a whole number of passes")
        self.passes = len(full) // len(ids)
        self.samples = ids
        self._sample_views = {int(s): self._sample_views[int(s)] for s in ids}
        self.views = self.views[self.views.sample_idx.isin(ids)].reset_index(drop=True)
        # epoch_size stays the full set's (super()._load): N examples, cut to whole batches

    def pass_order(self, p: int) -> np.ndarray:
        """Pass p's samples: a permutation of the subset keyed on (seed, p), SegDataset.order's rule."""
        rng = np.random.default_rng([self.seed, int(p)])
        return self.samples[rng.permutation(len(self.samples))]

    def order(self, epoch: int) -> np.ndarray:
        first = int(epoch) * self.passes
        return np.concatenate([self.pass_order(p) for p in range(first, first + self.passes)])[: self.epoch_size]

    def view_at(self, i: int, epoch: Optional[int] = None) -> int:
        e = self.draw_epoch if epoch is None else int(epoch)
        if not 0 <= int(i) < self.epoch_size:
            raise IndexError(i)
        j, at = divmod(int(i), len(self.samples))
        p = e * self.passes + j
        return self.draw_view(int(self.pass_order(p)[at]), p)
