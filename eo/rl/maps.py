"""The map task's pieces for the RL loop (docs/plans/paper_c_rl.md §3.5 and §5 M1). `.venv`.

* THE DECODE. A sampled map is 196 codes of A2's frozen map tokenizer (arm b4375_224, the universal tokenizer's
  weights). `load_tokenizer` loads it with `eo.maps.frozen.load`, every file of its frozen directory re-hashed against
  SHA256SUMS first; `root` points at a pushed copy of that directory (lts4 has no /data/enric), whose loader string is
  rewritten to it. `decode` is M0's decode (eo/experiments/paper_c/rl_map_signal.decode_codes): `harness.class_scores`
  (crop224) then `decode.apply_rule` with the frozen record's rule, giving uint8 class maps on PASTIS's native 128-pixel
  grid. It runs at fp32 with autocast off and cuDNN deterministic (`tokenizers.run_fixed`, fixed batch shape), whatever
  the policy's precision (gate RL14 holds it equal to the stored val class maps on the A100).
* IDENTITY. A map's truth needs its input's identity, and the five-key batch carries none (CLAUDE.md: no sixth key). The
  trainer recovers it from the prompt: `ViewTable` maps the SHA-1 of each training view's prompt tokens (int64 bytes, up
  to and including BO_MAP, exactly `SegDataset.prompt`) to (patch, view, k); a repeated key is refused (gate RL15 (a)).
* THE FRAME. A view is the patch under the k-th dihedral transform (views.parquet's k; every PASTIS view is the whole
  128-pixel patch). Its label is served in the view's frame, `eo.geobench.s2.dihedral(label, k)`, the transform the
  view's inputs and map tokens were built under (gate RL15 (b), (c)). Labels come from `eo.maps.sets.load('pastis',
  'train')` (its manifest's SHA-256 checked; A2_MAPS_ROOT names a pushed copy on lts4).
* `restrict_samples`: RL18's smoke trains on a fixed set of training patches (`rl.samples`), applied by pretrain.py to
  the seg dataset before its epoch callback is built.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

ARM, TASK = "b4375_224", "pastis"
CROP_MODE = "crop224"


def task_classes(task: str = TASK) -> Tuple[int, Optional[int]]:
    """(number of classes, the ignore label) of a map task (eo/maps/palette.TASKS): PASTIS 20 and 19."""
    from eo.maps import palette as P
    t = P.TASKS[task]
    return int(t.n_classes), (None if t.ignore is None else int(t.ignore))


# ------------------------------------------------------------------ the tokenizer and the decode

def load_tokenizer(arm: str = ARM, device: str = "cuda", root: Optional[str] = None):
    """The frozen map tokenizer of `arm` (eo.maps.frozen.load), from its frozen directory under `root` (default the
    workstation's eo.maps.frozen.FROZEN). Every file is re-hashed against the directory's SHA256SUMS; the record's
    loader string names the weights under the default root, so it is rewritten to `root`."""
    from eo.maps import frozen as F
    if root is None or Path(root).resolve() == F.FROZEN.resolve():
        return F.load(arm, device)
    old_root, old_record = F.FROZEN, F.record

    def record(a):
        rec = dict(old_record(a))                   # read under the new root (F.FROZEN below)
        rec["loader_frozen"] = rec["loader_frozen"].replace(str(old_root), str(root))
        return rec

    F.FROZEN, F.record = Path(root), record
    try:
        tok = F.load(arm, device)
    finally:
        F.FROZEN, F.record = old_root, old_record
    if not str(tok.frozen["weights"]).startswith(str(root)):
        raise RuntimeError(f"the tokenizer's weights {tok.frozen['weights']} are not under {root}")
    return tok


def decode(tok, codes, *, task: str = TASK, arm: str = ARM, chunk: int = 256) -> np.ndarray:
    """codes (N, 196) slot indices in RASTER order (numpy or torch) -> (N, H, W) uint8 class maps on the task's native
    grid. fp32, autocast off, no grad; the tokenizer's own device. Equal per map to M0's decode_codes (fixed batch shape)."""
    from eo.maps import decode as D, harness as H, palette as P
    t = P.TASKS[task]
    dev = torch.device(tok.device) if getattr(tok, "device", None) is not None else \
        next(tok.model.parameters()).device
    c = torch.as_tensor(np.asarray(codes.cpu() if hasattr(codes, "cpu") else codes).astype(np.int64))
    if c.ndim != 2 or c.shape[1] != 196:
        raise ValueError(f"codes {tuple(c.shape)}: expected (N, 196)")
    out = np.zeros((len(c), t.native, t.native), np.uint8)
    rule = tok.frozen["rule"]
    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        for s in range(0, len(c), int(chunk)):
            ib = c[s:s + chunk].to(dev)
            sc = H.class_scores(tok, ib.view(-1, 14, 14), task, P.arm_palette(arm), CROP_MODE)
            out[s:s + len(ib)] = D.apply_rule(sc.float(), t.ignore, rule, tok.output).to(torch.uint8).cpu().numpy()
    return out


# ------------------------------------------------------------------ identity

def prompt_key(ids) -> str:
    """SHA-1 of a prompt's tokens as int64 bytes (a torch or numpy 1-D array, up to and including BO_MAP)."""
    a = np.ascontiguousarray(np.asarray(ids.cpu() if hasattr(ids, "cpu") else ids, dtype=np.int64))
    if a.ndim != 1:
        raise ValueError(f"a prompt is 1-D, got {a.shape}")
    return hashlib.sha1(a.tobytes()).hexdigest()


class ViewTable:
    """prompt key -> (sample_idx, view, k, sample_id) over every view of the dataset's training patches (`ds.samples`)."""

    def __init__(self, ds, samples: Optional[Iterable[int]] = None, variant: Optional[str] = None):
        v = ds.views
        keep = np.isin(v.sample_idx.values, np.asarray(list(ds.samples if samples is None else samples), np.int64))
        rows = v[keep]
        self.by_key: Dict[str, Tuple[int, int, int, int]] = {}
        self.dup = []
        for view, s, k, sid in zip(rows.view.values, rows.sample_idx.values, rows.k.values, rows.sample_id.values):
            key = prompt_key(ds.prompt(int(view), variant)[0])
            if key in self.by_key:
                self.dup.append((int(view), self.by_key[key][1]))
            self.by_key[key] = (int(s), int(view), int(k), int(sid))
        if self.dup:
            raise RuntimeError(f"{len(self.dup)} training views share a prompt with another view, e.g. {self.dup[:3]}")
        self.n = len(self.by_key)

    def lookup(self, prompt_ids) -> Tuple[int, int, int, int]:
        key = prompt_key(prompt_ids)
        if key not in self.by_key:
            raise KeyError("a prompt that is no training view's (its SHA-1 is not in the view table)")
        return self.by_key[key]

    def digest(self) -> str:
        h = hashlib.sha256()
        for key in sorted(self.by_key):
            h.update(key.encode())
            h.update(np.asarray(self.by_key[key], np.int64).tobytes())
        return h.hexdigest()


# ------------------------------------------------------------------ the truth, in the view's frame

class Truth:
    """PASTIS's training labels (eo.maps.sets.load, manifest SHA-256 checked) by patch id, served in a view's frame."""

    def __init__(self, task: str = TASK):
        from eo.maps import sets
        labels, ids = sets.load(task, "train")
        ids = np.asarray(ids).astype(np.int64)
        self.where = {int(i): n for n, i in enumerate(ids)}
        if len(self.where) != len(ids):
            raise RuntimeError(f"sets.load('{task}', 'train')'s ids are not unique")
        self.labels = labels
        self.root = str(sets.ROOT)
        ent = sets.manifest()["sets"][f"{task}/train"]
        self.labels_sha256 = ent["labels_sha256"]

    def label(self, sample_id: int) -> np.ndarray:
        if int(sample_id) not in self.where:
            raise KeyError(f"patch {sample_id} is not in the training set")
        return np.asarray(self.labels[self.where[int(sample_id)]])

    def served(self, sample_id: int, k: int) -> np.ndarray:
        """The label in view k's frame: eo.geobench.s2.dihedral(label, k)."""
        from eo.geobench.s2 import dihedral
        return dihedral(self.label(sample_id), int(k))


def rare_classes(truth: "Truth", sample_ids: Sequence[int], C: int, ignore: Optional[int], n: int = 7) -> np.ndarray:
    """The n rarest classes by true pixel count over these patches' labels, among the classes present (not the ignore
    label): S1's rarest-7 rule (rl_signal.cmd_seg) read on training labels. For logging only."""
    px = np.zeros(C, np.int64)
    for s in sample_ids:
        px += np.bincount(truth.label(int(s)).ravel().astype(np.int64), minlength=C)[:C]
    present = px > 0
    if ignore is not None:
        present[ignore] = False
    order = [int(c) for c in np.argsort(px, kind="stable") if present[c]]
    return np.asarray(sorted(order[:n]), np.int64)


# ------------------------------------------------------------------ RL18: a fixed set of training patches

def load_samples(path, sha256: Optional[str] = None) -> np.ndarray:
    """A patch file (eo/scripts/rl_maps.py): `sample_idx` in an npz, or a 1-D int npy; its SHA-256 checked if given."""
    from eo.rl.reward import sha256_file
    p = Path(path)
    if sha256 is not None and sha256_file(p) != str(sha256):
        raise RuntimeError(f"{p} does not hash to {sha256}")
    z = np.load(p, allow_pickle=False)
    s = np.asarray(z["sample_idx"] if hasattr(z, "files") else z, np.int64)
    if s.ndim != 1 or len(np.unique(s)) != len(s) or not len(s):
        raise ValueError(f"{p}: the patches must be a non-empty 1-D set without repeats")
    return s


def restrict_samples(ds, path, sha256: Optional[str] = None) -> np.ndarray:
    """Restrict a training SegDataset to the patches in `path` (all of which it must hold): its samples, its epoch size
    ((n // batch) * batch) and so its steps an epoch; its order and view draw stay the fine-tune's key over the kept
    patches. Called by pretrain.py before the epoch callback reads steps_per_epoch."""
    if getattr(ds, "spec", None) is None or ds.spec.split != "train":
        raise ValueError("rl.samples restricts a training SegDataset only")
    s = load_samples(path, sha256)
    miss = np.setdiff1d(s, ds.samples)
    if miss.size:
        raise ValueError(f"{path}: {miss.size} patches are not training patches of this dataset, e.g. {miss[:3].tolist()}")
    ds.samples = np.sort(s)
    ds.epoch_size = (len(ds.samples) // ds.batch) * ds.batch
    if ds.epoch_size == 0:
        raise ValueError(f"{len(ds.samples)} patches < one batch of {ds.batch}")
    ds.restricted_to = {"path": str(path), "n": int(len(s)), "sha256": sha256}
    print(f"rl.samples: the training set restricted to {len(s)} patches ({path}); {ds.epoch_size} examples an epoch, "
          f"{ds.steps_per_epoch()} steps", flush=True)
    return ds.samples


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str) + "\n")
