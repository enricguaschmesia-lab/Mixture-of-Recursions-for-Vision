"""The reward of a sampled answer, and the counts it is taken at (docs/plans/paper_c_rl.md §3.2). `.venv`, numpy only.

BEN v2, in macro-F1 points. A sample's reward is the first-order change in the dataset's macro F1 (GEO-Bench-2's,
eo/eval/ben.f1_macro_tm: all 19 classes in the mean) if its input's answer were this sample, at the counts of the
current decisions:

    R = 100 * (1/19) * sum_c [ hit_c * (2 - F_c) / D_c  -  fa_c * F_c / D_c ]

hit_c: c in the sample and in the truth; fa_c: c in the sample and not in the truth; F_c = 2 TP_c / D_c and
D_c = 2 TP_c + FP_c + FN_c at the counts. A miss adds nothing: it is the same for every sample of the input, so it
cancels in the leave-one-out advantage. `ben_weights` and `ben_reward` are eo/experiments/paper_c/rl_signal.py's, made
importable; gate RL1 (eo/scripts/verify_rl.py) holds them equal to it on S1's stored decodes.

THE COUNTS (`BenCounts`): TP, FP and FN per class over a window of input-level DECISIONS, an input's decision being the
vote of its K samples (class c in it iff more than half of the samples hold it: `vote`). One FIFO window per condition
(S2 and S1S2), as long as the condition's share of one epoch:
  * initialised from the start model's K = 8 decode of every RL training input, in the condition and view its epoch-0
    draw gives it (eo/scripts/rl_counts.py; `from_npz`), oldest first in the file's order;
  * after every micro-batch, the micro-batch's new votes enter and as many of the oldest leave (`push`);
  * a sample's reward is taken BEFORE its own micro-batch's votes enter (the trainer's order of calls);
  * train only, never val (X1: val's counts weight some classes at a fifth of train's).
The window is saved with each checkpoint (`state_dict`, in rl_state.pt).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

N_CLS = 19
BEN_CONDITIONS = ("S2", "S1S2")          # the windows; RL draws S2 and S1+S2 only (BEN v2's two rows)
_BITS = np.arange(N_CLS, dtype=np.int64)


# ------------------------------------------------------------------ sets and masks

def masks_to_bool(m) -> np.ndarray:
    """(N,) 19-bit int masks -> (N, 19) bool."""
    m = np.asarray(m, dtype=np.int64)
    if (m < 0).any() or (m >= 1 << N_CLS).any():
        raise ValueError("masks outside 19 bits")
    return ((m[:, None] >> _BITS) & 1).astype(bool)


def bool_to_masks(b) -> np.ndarray:
    """(N, 19) bool -> (N,) int64 19-bit masks."""
    b = np.asarray(b, dtype=bool)
    if b.ndim != 2 or b.shape[1] != N_CLS:
        raise ValueError(f"expected (N, {N_CLS}) bool, got {b.shape}")
    return (b.astype(np.int64) << _BITS).sum(1)


def sets_from_emitted(emitted) -> np.ndarray:
    """emitted (N, K, S) (class index per step, 19 = EO_BEN, -1 once stopped) -> sets (N, K, 19) bool.
    rl_signal.ben_sets, for numpy or torch input."""
    e = np.asarray(emitted.cpu() if hasattr(emitted, "cpu") else emitted).astype(np.int64)
    N, K, S = e.shape
    sets = np.zeros((N, K, N_CLS), bool)
    for s in range(S):
        c = e[:, :, s]
        n, k = np.nonzero((c >= 0) & (c < N_CLS))
        sets[n, k, c[n, k]] = True
    return sets


def vote(sets: np.ndarray) -> np.ndarray:
    """(N, K, 19) bool -> (N, 19) bool: class c in the decision iff MORE than half of the K samples hold it (the read's
    rule at 0.5 of the sample frequency, as S1 and X1 read it)."""
    sets = np.asarray(sets, dtype=bool)
    return 2 * sets.sum(1) > sets.shape[1]


# ------------------------------------------------------------------ the reward

def weights_from_counts(tp, fp, fn) -> Tuple[np.ndarray, np.ndarray]:
    """Per class, the first-order change in macro F1 (a fraction) of one more hit and of one more false alarm, at these
    counts: a hit adds (2 - F_c) / D_c, a false alarm takes F_c / D_c, each over 19 classes; 0 where D_c = 0."""
    tp, fp, fn = (np.asarray(x, dtype=np.float64) for x in (tp, fp, fn))
    D = 2 * tp + fp + fn
    safe = np.where(D > 0, D, 1.0)
    F = np.where(D > 0, 2 * tp / safe, 0.0)
    return np.where(D > 0, (2 - F) / safe, 0.0) / N_CLS, np.where(D > 0, F / safe, 0.0) / N_CLS


def ben_weights(truth: np.ndarray, ref: np.ndarray):
    """rl_signal.ben_weights: the weights at the counts of decisions `ref` (N, 19) against `truth` (N, 19)."""
    truth, ref = np.asarray(truth, bool), np.asarray(ref, bool)
    tp = (truth & ref).sum(0)
    fp = (~truth & ref).sum(0)
    fn = (truth & ~ref).sum(0)
    return weights_from_counts(tp, fp, fn)


def ben_reward(sets: np.ndarray, truth: np.ndarray, hit: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """rl_signal.ben_reward: sets (N, K, 19), truth (N, 19), weights (19,) or per input (N, 19) -> R (N, K), points."""
    sets, truth = np.asarray(sets, bool), np.asarray(truth, bool)
    t = truth[:, None, :]
    hit, fa = np.asarray(hit, np.float64), np.asarray(fa, np.float64)
    if hit.ndim == 2:
        hit, fa = hit[:, None, :], fa[:, None, :]
    return 100 * (((sets & t) * hit).sum(-1) - ((sets & ~t) * fa).sum(-1))


# ------------------------------------------------------------------ the counts window

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class BenCounts:
    """One FIFO window of input-level decisions per condition, with its TP/FP/FN per class kept exact (int64)."""

    def __init__(self, windows: Dict[str, Tuple[np.ndarray, np.ndarray]]):
        """windows: condition -> (truth masks (N,), decision masks (N,)), oldest first."""
        self.conds = tuple(windows)
        self.truth: Dict[str, np.ndarray] = {}
        self.dec: Dict[str, np.ndarray] = {}
        self.head: Dict[str, int] = {}
        self.tp: Dict[str, np.ndarray] = {}
        self.fp: Dict[str, np.ndarray] = {}
        self.fn: Dict[str, np.ndarray] = {}
        self.pushed: Dict[str, int] = {}
        for c, (t, d) in windows.items():
            t, d = np.asarray(t, np.int64).copy(), np.asarray(d, np.int64).copy()
            if t.shape != d.shape or t.ndim != 1 or not len(t):
                raise ValueError(f"window {c}: truth {t.shape} and decisions {d.shape} must be the same non-empty (N,)")
            self.truth[c], self.dec[c], self.head[c], self.pushed[c] = t, d, 0, 0
            self.tp[c], self.fp[c], self.fn[c] = self._count(t, d)

    @staticmethod
    def _count(t_masks, d_masks):
        t, d = masks_to_bool(t_masks), masks_to_bool(d_masks)
        return ((t & d).sum(0).astype(np.int64), (~t & d).sum(0).astype(np.int64), (t & ~d).sum(0).astype(np.int64))

    def size(self, cond: str) -> int:
        return int(len(self.truth[cond]))

    def counts(self, cond: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.tp[cond].copy(), self.fp[cond].copy(), self.fn[cond].copy()

    def weights(self, cond: str) -> Tuple[np.ndarray, np.ndarray]:
        """(hit, fa), each (19,): the reward's weights at this window's counts."""
        return weights_from_counts(self.tp[cond], self.fp[cond], self.fn[cond])

    def push(self, cond: str, truth_masks, dec_masks, evict: bool = True) -> None:
        """The new decisions enter (in order) and as many of the oldest leave. `evict=False` exists only for gate RL2's
        control (the window then over-counts)."""
        t, d = np.asarray(truth_masks, np.int64), np.asarray(dec_masks, np.int64)
        n, N = len(t), self.size(cond)
        if len(d) != n:
            raise ValueError("truth and decisions differ in length")
        if n == 0:
            return
        if n > N:
            raise ValueError(f"{n} decisions pushed into a window of {N}")
        pos = (self.head[cond] + np.arange(n)) % N
        if evict:
            o_tp, o_fp, o_fn = self._count(self.truth[cond][pos], self.dec[cond][pos])
            self.tp[cond] -= o_tp
            self.fp[cond] -= o_fp
            self.fn[cond] -= o_fn
        n_tp, n_fp, n_fn = self._count(t, d)
        self.tp[cond] += n_tp
        self.fp[cond] += n_fp
        self.fn[cond] += n_fn
        self.truth[cond][pos], self.dec[cond][pos] = t, d
        self.head[cond] = int((self.head[cond] + n) % N)
        self.pushed[cond] += n

    def recount(self, cond: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The window's TP/FP/FN counted afresh from its entries (gate RL2's direct count)."""
        return self._count(self.truth[cond], self.dec[cond])

    def state_dict(self) -> Dict:
        return {"conds": list(self.conds),
                **{f"{k}/{c}": (v[c].copy() if isinstance(v[c], np.ndarray) else v[c])
                   for c in self.conds for k, v in (("truth", self.truth), ("dec", self.dec), ("head", self.head),
                                                    ("tp", self.tp), ("fp", self.fp), ("fn", self.fn),
                                                    ("pushed", self.pushed))}}

    def load_state_dict(self, sd: Dict) -> None:
        if list(sd["conds"]) != list(self.conds):
            raise ValueError(f"windows {sd['conds']} against {self.conds}")
        for c in self.conds:
            self.truth[c] = np.asarray(sd[f"truth/{c}"], np.int64).copy()
            self.dec[c] = np.asarray(sd[f"dec/{c}"], np.int64).copy()
            self.head[c] = int(sd[f"head/{c}"])
            self.pushed[c] = int(sd[f"pushed/{c}"])
            self.tp[c], self.fp[c], self.fn[c] = (np.asarray(sd[f"{k}/{c}"], np.int64).copy() for k in ("tp", "fp", "fn"))
            if any(not np.array_equal(a, b) for a, b in zip(self.recount(c), (self.tp[c], self.fp[c], self.fn[c]))):
                raise ValueError(f"window {c}: the stored counts are not its entries' counts")

    @classmethod
    def from_npz(cls, path, conds: Sequence[str] = BEN_CONDITIONS) -> "BenCounts":
        """The initial window from eo/scripts/rl_counts.py's npz (rows, cond, truth, dec), oldest first in file order."""
        z = np.load(path, allow_pickle=False)
        cond = z["cond"].astype(str)
        out = {}
        for c in conds:
            sel = cond == c
            if not sel.any():
                raise ValueError(f"{path}: no decision in condition {c}")
            out[c] = (z["truth"][sel], z["dec"][sel])
        extra = sorted(set(cond) - set(conds))
        if extra:
            raise ValueError(f"{path}: decisions in conditions {extra}, which have no window")
        return cls(out)


def load_counts_record(npz) -> Dict:
    """The provenance json beside a counts npz (rl_counts.py)."""
    return json.loads(Path(npz).with_suffix(".json").read_text())


def check_counts_file(npz, *, start_sha256: Optional[str] = None, held_out_rows: Optional[Iterable[int]] = None,
                      train_rows: Optional[Iterable[int]] = None, k: Optional[int] = None) -> Dict:
    """The counts file against a run. It was decoded from the run's start weights, at the run's K; its rows cover the
    run's training rows; and every row it held out (its train-dev rows) the run holds out too, so the window never
    holds a decision on a row R2 selects on. R2's runs hold out exactly the counts' rows; RL12's smoke, which trains on
    64 rows, holds out more. Raises with the reason; returns the record."""
    rec = load_counts_record(npz)
    if rec.get("npz_sha256") and rec["npz_sha256"] != sha256_file(npz):
        raise RuntimeError(f"{npz} does not hash to its record's npz_sha256: it changed after it was written")
    if start_sha256 is not None and rec.get("start_weights_sha256") != start_sha256:
        raise RuntimeError(f"{npz}: decoded from weights {str(rec.get('start_weights_sha256'))[:12]}, the run starts from "
                           f"{start_sha256[:12]}")
    if k is not None and int(rec.get("k", -1)) != int(k):
        raise RuntimeError(f"{npz}: decoded at K = {rec.get('k')}, the run samples K = {k}")
    z = np.load(npz)
    if held_out_rows is not None:
        miss = np.setdiff1d(z["train_dev_rows"], np.asarray(list(held_out_rows), np.int64))
        if miss.size:
            raise RuntimeError(f"{npz}: {miss.size} rows it held out are training rows of this run")
    if train_rows is not None:
        miss = np.setdiff1d(np.asarray(list(train_rows), np.int64), z["rows"])
        if miss.size:
            raise RuntimeError(f"{npz}: {miss.size} of the run's training rows have no initial decision")
    return rec


# ================================================================== PASTIS-7's maps (M1, docs/plans/paper_c_rl.md §5)
#
# On the native 128-pixel grid, over the scored classes, PASTIS's void label (19) never scored:
#
#     R = 100 * (1/n) * sum_c [ tp_c - IoU_c * fp_c ] / U_c
#
# tp_c / fp_c: the sample's pixels of class c written rightly / wrongly; U_c = TP_c + FP_c + FN_c and IoU_c = TP_c / U_c at
# the counts; n the number of scored classes. `seg_weights`, `seg_counts` and `map_reward` are
# eo/experiments/paper_c/rl_signal.py's (seg_weights, seg_cm + counts_of, cmd_seg's R), made importable, op for op; gate
# RL13 (a) holds them equal to it on S1's stored val read. `MapCounts` is the map task's window (§3.2): each entry one
# input's VOTE (per pixel the class most of its K samples wrote, ties to the lower class: eo/eval/seg.vote) counted
# against its truth, (C, 3) tp/fp/fn; the window's counts are the sum of its entries.

def seg_counts(maps, truth, C: int, ignore: Optional[int]) -> np.ndarray:
    """maps (N, K, H, W) and truth (N, H, W) -> (N, K, C, 3) int64 tp/fp/fn of each sample over the truth's valid pixels
    (rl_signal.seg_cm then counts_of: Confusion.update's confusion, rows the truth, columns the map)."""
    maps, truth = np.asarray(maps), np.asarray(truth)
    if maps.ndim != 4 or truth.shape != (maps.shape[0],) + maps.shape[2:]:
        raise ValueError(f"maps {maps.shape} and truth {truth.shape}: expected (N, K, H, W) and (N, H, W)")
    N, K = maps.shape[:2]
    out = np.zeros((N, K, C, 3), np.int64)
    for n in range(N):
        g = truth[n].astype(np.int64).ravel()
        valid = g != ignore if ignore is not None else np.ones_like(g, bool)
        m = maps[n].reshape(K, -1)[:, valid].astype(np.int64)
        if m.size and (m.min() < 0 or m.max() >= C):
            raise ValueError(f"input {n}: a class outside 0..{C - 1}")
        gv = g[valid]
        idx = (np.arange(K, dtype=np.int64)[:, None] * (C * C) + gv[None, :] * C + m).ravel()
        cm = np.bincount(idx, minlength=K * C * C).reshape(K, C, C)
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        out[n] = np.stack([tp, cm.sum(-2) - tp, cm.sum(-1) - tp], -1)
    return out


def map_vote(maps, C: int) -> np.ndarray:
    """(N, K, H, W) -> (N, H, W): per pixel the class most of the K samples wrote, ties to the lower class
    (eo/eval/seg.vote, rl_signal.vote)."""
    maps = np.asarray(maps)
    return np.stack([(maps == c).sum(1) for c in range(C)], 1).argmax(1)


def map_weights_from_counts(tp, fp, fn, ignore: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(hit, fa), each (C,): one more right pixel of class c adds 1 / U_c, one more wrong one takes IoU_c / U_c, each over
    the n scored classes (not the ignore label, U_c > 0); 0 elsewhere. rl_signal.seg_weights on summed counts."""
    tp, fp, fn = (np.asarray(x).astype(np.float64) for x in (tp, fp, fn))
    U = tp + fp + fn
    w = np.ones(len(tp))
    if ignore is not None:
        w[ignore] = 0
    w[(2 * tp + fp + fn) == 0] = 0
    ok = (w > 0) & (U > 0)
    safe = np.where(U > 0, U, 1.0)
    iou = np.where(U > 0, tp / safe, 0.0)
    n = ok.sum()
    return np.where(ok, 1 / safe, 0.0) / n, np.where(ok, iou / safe, 0.0) / n


def seg_weights(ref, ignore: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """rl_signal.seg_weights: the weights at the counts of decisions `ref` (V, C, 3), summed over V."""
    ref = np.asarray(ref)
    return map_weights_from_counts(ref.sum(0)[:, 0], ref.sum(0)[:, 1], ref.sum(0)[:, 2], ignore)


def map_reward(counts, hit, fa) -> np.ndarray:
    """rl_signal.cmd_seg's R: counts (..., C, 3) of each sample, weights (C,) -> R (...), in mIoU points."""
    counts = np.asarray(counts)
    return 100 * ((counts[..., 0] * hit).sum(-1) - (counts[..., 1] * fa).sum(-1))


class MapCounts:
    """The map task's FIFO window (§3.2): N entries, each one input's vote counted against its truth, (C, 3) int64."""

    conds = ("maps",)

    def __init__(self, entries, ignore: Optional[int], keys=None):
        e = np.asarray(entries)
        if e.ndim != 3 or e.shape[2] != 3 or not len(e) or not np.issubdtype(e.dtype, np.integer) or (e < 0).any():
            raise ValueError(f"entries {e.shape} {e.dtype}: expected non-empty non-negative integer (N, C, 3)")
        self.entries = e.astype(np.int64).copy()
        self.C = int(e.shape[1])
        self.ignore = None if ignore is None else int(ignore)
        self.keys = None if keys is None else np.asarray(keys, np.int64).copy()     # (N,) ids, for the record only
        self.head = 0
        self.pushed = {"maps": 0}
        self.total = self.entries.sum(0)

    def size(self, cond: str = "maps") -> int:
        return int(len(self.entries))

    def counts(self, cond: str = "maps") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.total[:, 0].copy(), self.total[:, 1].copy(), self.total[:, 2].copy()

    def weights(self, cond: str = "maps") -> Tuple[np.ndarray, np.ndarray]:
        """(hit, fa), each (C,): the reward's weights at the window's counts as they stand."""
        return map_weights_from_counts(self.total[:, 0], self.total[:, 1], self.total[:, 2], self.ignore)

    def push(self, new_entries, evict: bool = True, keys=None) -> None:
        """The new decisions' counts enter (in order) and as many of the oldest leave. `evict=False` exists only for gate
        RL13 (b)'s control (the window then over-counts)."""
        e = np.asarray(new_entries, np.int64)
        n, N = len(e), self.size()
        if n == 0:
            return
        if e.shape[1:] != (self.C, 3) or (e < 0).any():
            raise ValueError(f"entries {e.shape}: expected non-negative (n, {self.C}, 3)")
        if n > N:
            raise ValueError(f"{n} decisions pushed into a window of {N}")
        pos = (self.head + np.arange(n)) % N
        if evict:
            self.total -= self.entries[pos].sum(0)
        self.total += e.sum(0)
        self.entries[pos] = e
        if self.keys is not None:
            self.keys[pos] = -1 if keys is None else np.asarray(keys, np.int64)
        self.head = int((self.head + n) % N)
        self.pushed["maps"] += n

    def recount(self, cond: str = "maps") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The window's TP/FP/FN summed afresh from its entries (gate RL13 (b)'s direct count)."""
        s = self.entries.sum(0)
        return s[:, 0], s[:, 1], s[:, 2]

    def state_dict(self) -> Dict:
        return {"conds": list(self.conds), "entries": self.entries.copy(), "total": self.total.copy(),
                "head": int(self.head), "pushed": int(self.pushed["maps"]), "ignore": self.ignore,
                "keys": None if self.keys is None else self.keys.copy()}

    def load_state_dict(self, sd: Dict) -> None:
        e = np.asarray(sd["entries"], np.int64)
        if e.shape != self.entries.shape:
            raise ValueError(f"a window of {e.shape} against {self.entries.shape}")
        if (None if sd.get("ignore") is None else int(sd["ignore"])) != self.ignore:
            raise ValueError("a window of another ignore label")
        tot = np.asarray(sd["total"], np.int64)
        if not np.array_equal(tot, e.sum(0)):
            raise ValueError("the stored counts are not its entries' counts")
        self.entries, self.total = e.copy(), tot.copy()
        self.head, self.pushed = int(sd["head"]), {"maps": int(sd["pushed"])}
        self.keys = None if sd.get("keys") is None else np.asarray(sd["keys"], np.int64).copy()

    @classmethod
    def from_npz(cls, path, ignore: Optional[int]) -> "MapCounts":
        """The initial window from a map counts file (eo/scripts/rl_maps.py): `entries` (N, C, 3), oldest first."""
        z = np.load(path, allow_pickle=False)
        return cls(z["entries"], ignore, keys=z["sample_idx"] if "sample_idx" in z.files else None)


def check_map_counts_file(npz, *, start_sha256: Optional[str] = None, k: Optional[int] = None,
                          n_classes: Optional[int] = None, sample_idx: Optional[Iterable[int]] = None) -> Dict:
    """A map counts file against a run: unchanged since written, decoded from the run's start weights at its K, over its
    classes; with `sample_idx`, every training patch of the run has an entry (M2: the 1,200 in their epoch-0 views; RL18's
    file holds M0's 482, not the 32 it trains on, and is checked without it). Raises with the reason; returns the record."""
    rec = load_counts_record(npz)
    if rec.get("npz_sha256") and rec["npz_sha256"] != sha256_file(npz):
        raise RuntimeError(f"{npz} does not hash to its record's npz_sha256: it changed after it was written")
    if rec.get("task") != "maps":
        raise RuntimeError(f"{npz}: a counts file of task {rec.get('task')!r}, not maps")
    if start_sha256 is not None and rec.get("start_weights_sha256") != start_sha256:
        raise RuntimeError(f"{npz}: decoded from weights {str(rec.get('start_weights_sha256'))[:12]}, the run starts from "
                           f"{start_sha256[:12]}")
    if k is not None and int(rec.get("k", -1)) != int(k):
        raise RuntimeError(f"{npz}: decoded at K = {rec.get('k')}, the run samples K = {k}")
    z = np.load(npz, allow_pickle=False)
    if n_classes is not None and z["entries"].shape[1:] != (int(n_classes), 3):
        raise RuntimeError(f"{npz}: entries {z['entries'].shape}, not (N, {n_classes}, 3)")
    if sample_idx is not None:
        miss = np.setdiff1d(np.asarray(list(sample_idx), np.int64), z["sample_idx"])
        if miss.size:
            raise RuntimeError(f"{npz}: {miss.size} of the run's training patches have no initial decision")
    return rec
