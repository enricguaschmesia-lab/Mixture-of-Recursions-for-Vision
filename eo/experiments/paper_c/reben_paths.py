#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 5's 5.5 (reBEN): step 7's inference paths at K = 8 and its read on a second
dataset, reBEN's CORINE Land Cover 2018 maps on BEN v2's 4,000 test patches, for reBEN's specialist S at seeds 42 and
43, which decide. Does MM-5B's chained consistency generalise? A new version of step 7's consistency_step4.py (frozen
at sha256 73a802ef in step7/code), which is left unchanged (docs/plans/paper_c_reben_hierarchy.md, 5.5's rules, written
18 Dec 2026, 12:40, before any number of 5.5).

What differs from step 7's file, and nothing else:
ROWS     reBEN's test role: BEN v2's 4,000 test patches at view 0 (views 164,000-167,999, in view order). Only this
         step opens it (allow_test). The bootstrap's unit is the S2 tile (MGRS), 45 on test, in step 7's scene's place.
TREE     5.1's frozen tree (reben_hier/tree.json, sha256 464dbf93): 5 classes at L1, 15 at L2, 31 leaves at L3. Its
         parent tables are constants here, so a pod needs no tree; `labels` refuses them unless they equal tree.json's.
         The masking baseline's fallback is tree.json's (each L1 and L2 class's leaf with the most train pixels).
INPUTS   two input blocks, S2L2A then S1GRD: RebenDataset (eo/data/reben_dataset.py) at max_length 990, so a prompt
         for map block b is 198 (2 + b) + 1 tokens (397, 595, 793).
TRUTH    5.1's test maps at the native 120 x 120 (reben_hier/labels/test/L1-L3.npy), each view's row from the root's
         `pos`; a pixel is read if it is labelled (5.1's T2: the same pixels at every level).
DECODE   to the native grid by 5.2's M5 path (reben_root.decode_native with reben_root.assign's palette): uint8 class
         maps (patches, K, 120, 120) per path and level, and the floor (the stored true tokens), one card.
MODELS   s42, s43  reBEN's specialist S (eo_seg/reben_s) at the save its run selected on val (5.4), LoRA as trained
                   (build_finetuned). They DECIDE; there is no model beside.
BESIDE   deciding nothing: S1's numbers again on the patches with at least 3 true L3 leaves (item 6) and, on Enric's
         yes, on those whose true token maps differ at both steps, each with its own sigma, floor and tile bootstrap;
         the leaves-per-patch and identical-maps shares; item 7 (each decision's L3 map grouped to BEN-19 against the
         patch's label set, GEO-Bench-2's macro F1, the true map's ceiling beside); each decision's mIoU over the
         truth's classes and the absent classes it writes; each class's IoU.
GATES    step 7's P1-P4 and G1-G4 on reBEN's rows, tree and models, and:
         P1  the frozen file's one-input-block cut must fail on every path (a control)
         P2  each view's BEN v2 row against 5.1's rows.npy at its pos (control: pos moved by one); chance's spread
         G1  the weights are the save the run selected (its selected_sha256.txt)
         G3  (a) val's stored tokens decoded on the decoding card equal 5.2's M5 ceiling within 0.001 per level;
             (b) test's floor, scored; a level below 1.2's floors (0.95, 0.85, 0.85) stops the read

    .venv  python reben_paths.py labels                     (CPU: the truth, gate P2, the fallback, chance's spread)
    .venv  python reben_paths.py layout                     (CPU: gate P1)
    .venv  python reben_paths.py selftest                   (CPU: gates P3 and P4)
    .venv  python reben_paths.py weights                    (CPU: gate G1, both models)
    .venv  python reben_paths.py gen --model M --path P --expect-gpu NAME --precision fp32|bf16 [--smoke]
    a2seg  python reben_paths.py decode --model M|floor --expect-gpu NAME [--smoke]    (floor: gate G3)
    .venv  python reben_paths.py read [--smoke] [--subsets at3 [differ]]   (CPU; refuses unless every gate passed)
REBEN_PATHS_OUT moves the reports (tests, and the site wrapper's runs).

Step 7's description, unchanged in this version (only its rows, tree, inputs and models differ):
PATHS    K = 8 draws at T = 1, sampled over the map slot only, KV-cached (eo/eval/seg.generate). Every prompt is the
         dataset's prompt(view, fmt, given), the training sequence's own prefix, at step_positions(fmt, block).
  dir1 dir2 dir3   formats 1, 2, 3: each level from the input alone, in its own sequence
  chain            format 123: L1, then L2 with that L1 given, then L3 with both given (draw j's levels: one chain)
  rev              format 321: L3, then L2, then L1
  oracle1          format 13: L3 with the TRUE L1 tokens given
  oracle12         format 123: L3 with the true L1 and L2 tokens given
  P-derive and the valid-path rule are read off P-dir's draws: no generation.
READ     on pixels labelled at all three levels, summed per tile; 10,000 bootstraps of the tiles (default_rng(0)),
         one resampling per model shared by all its quantities. v = the valid-path rate, c its chance (patch i's L1,
         sigma(i)'s L2, sigma^2(i)'s L3; sigma one cycle over the patches, seed 0), cc = (v - c) / (1 - c).
  S1 (deciding; each of P-chain and P-rev against P-dir, on each seed of S):
    1 at one sample: R = (cc_floor - cc_path) / (cc_floor - cc_dir) <= 0.5 with its interval below 1
    2 at the joint vote: cc_path - cc_dir with its interval above 0
    3 no cost: each level's mIoU (per-level vote) >= the best of P-dir's and P-derive's - 1.0 point (point values)
    4 coupling: the cross-paired chain (draws j, j + 1, j + 2 by writing order) must NOT meet bar 1
    passes only if all four hold for both paths on both seeds. 4.6's controls first (G4), or there is no reading.
  S2 (beside): P-oracle(L1)'s L3 mIoU >= the masking baseline's + 2.0 points, interval above 0.
  S3 (beside): the energy's AUC for P-dir's full-path errors >= the matched vote entropy's + 0.02, interval above 0.
GPU work: one process per model and path, resumable by chunk (32 patches x 8 draws); --max-minutes leaves the card
after the chunk that passes it (exit 75), so a queue can share the card.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for _p in (REPO, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("REBEN_PATHS_OUT", "/data/enric/reports/paper_c/consistency/reben/paths"))
ROOT = Path("/data/enric/data")                         # holds reben_hier/tok (RebenDataset's root)
TOK = ROOT / "reben_hier" / "tok"
TREE_JSON = ROOT / "reben_hier" / "tree.json"           # 5.1's tree: read on the workstation only (labels, selftest, read)
TREE_SHA256 = "464dbf938a0bb8df20cd8bb80908a2e8192c921dc0a4843780af1c38e6064c7e"
RUNS = Path("/data/enric/runs/pretrain")
K, CHUNK, SMOKE_EACH, BOOT, VOCAB, G = 8, 32, 16, 10_000, 85_680, 196
N_TEST, N_TILES, NATIVE, N19 = 4_000, 45, 120, 19      # test patches, S2 tiles, the maps' grid, BEN's 19 classes
LEVELS = (1, 2, 3)
NCLS = {1: 5, 2: 15, 3: 31}
H_BIN = 1e-4                                            # S3's entropy bin, nats
EPS = 1e-12                                             # a bar's edge counts as met (rounding only)
NB_TOTAL = int(np.ceil(sum(np.log(min(NCLS[lv], 2 * K)) for lv in LEVELS) / H_BIN)) + 2
NB_LEVEL = {lv: int(np.ceil(np.log(min(NCLS[lv], 2 * K)) / H_BIN)) + 2 for lv in LEVELS}
DISCLOSURE = "the read decoded reBEN's test reference maps, which also determine BEN v2's test labels"

# The tree (5.1's tree.json, frozen by its gate): each L3 leaf's L2 class, and each L2 class's L1 class. Index 0
# (unlabelled) -> 0. `labels` refuses to run unless these equal tree.json's.
PARENT_L3_TO_L2 = (0, 1, 2, 3, 4, 5, 5, 5, 6, 6, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 12, 12, 13, 14, 14, 15,
                   15, 15)
PARENT_L2_TO_L1 = (0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5)
P2 = np.asarray(PARENT_L3_TO_L2, np.uint8)
P12 = np.asarray(PARENT_L2_TO_L1, np.uint8)
P1 = P12[P2]
assert len(P2) == NCLS[3] + 1 and len(P12) == NCLS[2] + 1 and P2[0] == 0 and P12[0] == 0
assert sorted(set(P2[1:].tolist())) == list(range(1, NCLS[2] + 1)), "every L2 class holds a leaf"
assert sorted(set(P12[1:].tolist())) == list(range(1, NCLS[1] + 1)), "every L1 class holds an L2 class"
PARENT = {1: P1, 2: P2}                                 # L3 class -> its level-k ancestor

BASE = RUNS / "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"     # N6 final's map base (finetune.init_from)
MODELS = {
    "s42": {"kind": "lora", "config": "eo_seg/reben_s", "seed": 42,
            "ckpt": RUNS / "a2_seg/rebens_s42_20261217_2146/checkpoint-14375", "init_from": BASE},
    "s43": {"kind": "lora", "config": "eo_seg/reben_s", "seed": 43,
            "ckpt": RUNS / "a2_seg/rebens_s43_20261217_2146/checkpoint-20000", "init_from": BASE},
}
DECIDING = ("s42", "s43")
OTHER_SEED = {"s42": "s43", "s43": "s42"}
#: name -> (format, levels written in order, levels given TRUE)
PATHS = {
    "dir1": ("1", (1,), ()), "dir2": ("2", (2,), ()), "dir3": ("3", (3,), ()),
    "chain": ("123", (1, 2, 3), ()), "rev": ("321", (3, 2, 1), ()),
    "oracle1": ("13", (3,), (1,)), "oracle12": ("123", (3,), (1, 2)),
}
PATH_ID = {p: i + 1 for i, p in enumerate(PATHS)}
CPU_GATES = ("P1", "P2", "P3", "P4", "G1")


# ================================================================================================== small helpers
def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def code_sha() -> str:
    return sha256(Path(__file__))


def fork_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def dump(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(path)


def base_dir(smoke: bool) -> Path:
    return OUT / "smoke" if smoke else OUT


def gate_ok(name: str, smoke: bool = False) -> bool:
    f = (base_dir(smoke) if name == "G3" else OUT) / "gate" / f"{name}.json"
    return f.exists() and bool(json.loads(f.read_text()).get("ok"))


def test_views():
    """The test role's views in view order (the order every array of this step follows)."""
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet")
    v = v[v.split == "test"].sort_values("view").reset_index(drop=True)
    if (len(v) != N_TEST or (v.k != 0).any() or v.tile.nunique() != N_TILES
            or not np.array_equal(v.pos.to_numpy(), np.arange(N_TEST))):
        raise RuntimeError(f"the test role is not 4,000 patches at k = 0 over 45 tiles in 5.1's order: {len(v)}, "
                           f"{v.tile.nunique()}")
    return v


def smoke_positions(views) -> np.ndarray:
    """The smoke's patches: the first 16 of each of the first two tiles, as positions in the full order."""
    tiles = list(dict.fromkeys(views.tile.tolist()))[:2]
    return np.concatenate([np.flatnonzero((views.tile == s).to_numpy())[:SMOKE_EACH] for s in tiles])


def positions(smoke: bool, views=None) -> np.ndarray:
    views = test_views() if views is None else views
    return smoke_positions(views) if smoke else np.arange(len(views))


def scene_index(views, pos: np.ndarray) -> tuple:
    sc = views.tile.to_numpy()[pos]                     # the bootstrap's unit: the S2 tile (step 7's scene)
    names = list(dict.fromkeys(sc.tolist()))
    return np.asarray([names.index(s) for s in sc]), names


def derangement(n: int, seed: int) -> np.ndarray:
    """sigma as one cycle over n crops in a seeded random order: sigma(order[t]) = order[t + 1]. For n >= 3 neither
    sigma nor sigma^2 has a fixed point."""
    order = np.random.default_rng(seed).permutation(n)
    sig = np.empty(n, np.int64)
    sig[order] = np.roll(order, -1)
    check_derangement(sig)
    return sig


def check_derangement(sig: np.ndarray) -> None:
    n = np.arange(len(sig))
    if (sig == n).any() or (sig[sig] == n).any():
        raise ValueError("sigma or sigma^2 has a fixed point: chance would pair a crop with itself")


# ================================================================================================== decisions (numpy)
def valid3(a, b, c) -> np.ndarray:
    return (P2[c] == b) & (P1[c] == a)


def counts(x: np.ndarray, n: int) -> np.ndarray:
    """x (K, ...) classes 1..n -> (n + 1, ...) the count of each class over axis 0 (row 0: class 0's)."""
    return np.stack([(x == c).sum(0) for c in range(n + 1)])


def vote(x: np.ndarray, n: int) -> np.ndarray:
    """A2's per-level vote: the per-pixel majority over axis 0, ties to the lower class (never class 0)."""
    cnt = counts(x, n)
    cnt[0] = -1
    return cnt.argmax(0).astype(np.uint8)


def _same(x: np.ndarray) -> np.ndarray:
    return (x[:, None] == x[None, :]).sum(1)


def joint_vote(a, b, c) -> tuple:
    """(K, H, W) draws of L1, L2, L3 -> the most frequent (L1, L2, L3) tuple per pixel. Ties: the tuple whose classes
    hold the most per-level votes, then the lowest draw index (4.17, 4.18)."""
    k = a.shape[0]
    code = (a.astype(np.int32) * 32 + b) * 32 + c
    score = _same(code) * 1000 + (_same(a) + _same(b) + _same(c)) * 10 + (k - 1 - np.arange(k)).reshape(-1, 1, 1)
    j = score.argmax(0)[None]
    return tuple(np.take_along_axis(x, j, 0)[0] for x in (a, b, c))


def masking(d3: np.ndarray, given: np.ndarray, level: int, fallback: np.ndarray) -> np.ndarray:
    """S2's masking baseline: P-dir's L3 draws (K, H, W) restricted to the children of the given level-`level` class,
    the most frequent (ties to the lowest class); with no child among them, the given class's most frequent child in
    train (`fallback`, indexed by the given class)."""
    child = PARENT[level][d3] == given[None]
    cnt = np.stack([((d3 == c) & child).sum(0) for c in range(NCLS[3] + 1)])
    cnt[0] = -1
    out = cnt.argmax(0).astype(np.uint8)
    none = cnt[1:].max(0) == 0
    out[none] = fallback[given[none]]
    return out


def valid_path_rule(d1, d2, d3) -> tuple:
    """Per pixel, the tree path maximizing sum_k log(c_k + 0.5), c_k = P-dir's level-k draws equal to the path's class;
    ties to the lowest L3 class. Consistent by construction."""
    l1, l2, l3 = (np.log(counts(d, NCLS[lv]) + 0.5) for d, lv in ((d1, 1), (d2, 2), (d3, 3)))
    sc = np.stack([l3[c] + l2[P2[c]] + l1[P1[c]] for c in range(1, NCLS[3] + 1)])
    L3 = (sc.argmax(0) + 1).astype(np.uint8)
    return P1[L3], P2[L3], L3


def energy(dirv: dict, derv: dict, chv: dict) -> dict:
    """Per level: (the number of distinct classes among P-dir's vote, P-derive's decision, P-chain's vote) - 1."""
    out = {}
    for lv in LEVELS:
        x, y, z = dirv[lv], derv[lv], chv[lv]
        out[lv] = (y != x).astype(np.int64) + ((z != x) & (z != y)).astype(np.int64)
    return out


def entropy(draws: np.ndarray, n: int) -> np.ndarray:
    """The entropy (nats) of each pixel's class histogram over axis 0."""
    cnt = counts(draws, n)[1:].astype(np.float64)
    p = cnt / cnt.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(0)


def hbin(h: np.ndarray) -> np.ndarray:
    return np.floor(h / H_BIN + 1e-9).astype(np.int64)


# ================================================================================================== statistics
def boot_weights(n_scenes: int, boot: int = BOOT, seed: int = 0) -> np.ndarray:
    """(boot, S): how often each scene is drawn in each bootstrap replicate."""
    idx = np.random.default_rng(seed).integers(0, n_scenes, size=(boot, n_scenes))
    w = np.zeros((boot, n_scenes), np.float64)
    np.add.at(w, (np.repeat(np.arange(boot), n_scenes), idx.ravel()), 1.0)
    return w


def interval(reps: np.ndarray) -> list:
    r = np.asarray(reps, np.float64)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def rate(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> tuple:
    """Per-scene counts -> (the pooled rate, its replicates). num (S,) or (S, K): with K, the mean over K of the
    per-draw rates."""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    if num.ndim == 1:
        return float(num.sum() / den.sum()), (W @ num) / (W @ den)
    return float((num.sum(0) / den.sum()).mean()), ((W @ num) / (W @ den)[:, None]).mean(1)


def cc(v, c):
    return (np.asarray(v) - np.asarray(c)) / (1.0 - np.asarray(c))


def miou(cm: np.ndarray) -> np.ndarray:
    """GEO-Bench-2's macro Jaccard (eo/maps/scoring.Confusion) over (..., n, n) confusion matrices, rows the target."""
    cm = np.asarray(cm, np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    tot = cm.sum(-2) + cm.sum(-1)
    denom = tot - tp
    iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1.0), 0.0)
    w = (tot > 0).astype(np.float64)
    return (w * iou).sum(-1) / w.sum(-1)


def miou_stat(cm_s: np.ndarray, W: np.ndarray) -> tuple:
    return float(miou(cm_s.sum(0))), miou(np.einsum("bs,sij->bij", W, cm_s))


def auc_hist(err: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """AUC = P(score of an error > score of a correct pixel) + half the ties, from histograms over (..., bins)."""
    err = np.asarray(err, np.float64)
    ok = np.asarray(ok, np.float64)
    below = np.cumsum(ok, -1) - ok
    return (err * (below + 0.5 * ok)).sum(-1) / (err.sum(-1) * ok.sum(-1))


def auc_stat(err_s: np.ndarray, ok_s: np.ndarray, W: np.ndarray, rows: int = 500) -> tuple:
    reps = np.concatenate([auc_hist(W[i:i + rows] @ err_s, W[i:i + rows] @ ok_s) for i in range(0, len(W), rows)])
    return float(auc_hist(err_s.sum(0), ok_s.sum(0))), reps


def ratio_R(ccf, ccp, ccd) -> np.ndarray:
    """R = (cc_floor - cc_path) / (cc_floor - cc_dir); +inf where P-dir has no shortfall from the floor (nothing to
    close: bar 1 cannot be met there)."""
    ccf, ccp, ccd = (np.asarray(x, np.float64) for x in (ccf, ccp, ccd))
    den = ccf - ccd
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (ccf - ccp) / np.where(den > 0, den, 1.0), np.inf)


def stat(point, reps) -> dict:
    return {"point": float(point), "ci": interval(reps)}


def miou_truth(cm: np.ndarray) -> np.ndarray:
    """Beside (5.5): the macro Jaccard over the classes present in the TARGET (rows) only, so a class that a decision
    writes but the truth lacks does not enter the mean."""
    cm = np.asarray(cm, np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows = cm.sum(-1)
    denom = rows + cm.sum(-2) - tp
    iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1.0), 0.0)
    w = (rows > 0).astype(np.float64)
    return (w * iou).sum(-1) / w.sum(-1)


def class_iou(cm: np.ndarray) -> list:
    """Each class's IoU from one (n, n) confusion matrix (rows the target); None for a class absent from both."""
    cm = np.asarray(cm, np.float64)
    tp, rows, cols = np.diagonal(cm), cm.sum(1), cm.sum(0)
    denom = rows + cols - tp
    return [float(tp[c] / denom[c]) if denom[c] > 0 else None for c in range(len(cm))]


def absent_written(cm: np.ndarray) -> dict:
    """{class (1-based): pixels} for each class a decision writes on labelled pixels where the truth has none."""
    cm = np.asarray(cm)
    rows, cols = cm.sum(1), cm.sum(0)
    return {str(c + 1): int(cols[c]) for c in range(len(cm)) if rows[c] == 0 and cols[c] > 0}


def f1_macro(tp, fp, fn) -> tuple:
    """GEO-Bench-2's macro F1 (eo/eval/ben.f1_macro_tm) from per-class counts (..., C): per class 2TP / (2TP + FP + FN),
    0 where that is 0/0, and the plain mean over all C classes. Returns (macro, per class)."""
    tp, fp, fn = (np.asarray(x, np.float64) for x in (tp, fp, fn))
    den = 2 * tp + fp + fn
    per = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)
    return per.mean(-1), per


def ben_sets(l3: np.ndarray, of_leaf: np.ndarray) -> np.ndarray:
    """(..., H, W) L3 leaf maps -> (..., 19) bool. Item 7: a BEN-19 class is in a map's set iff at least one of the map's
    pixels is a leaf grouped to it (5.1's grouping, tree.json's ben19); a leaf grouped to "none" (-1) names nothing."""
    l3 = np.asarray(l3)
    flat = l3.reshape(l3.shape[:-2] + (-1,))
    out = np.zeros(l3.shape[:-2] + (N19,), bool)
    for c in range(1, NCLS[3] + 1):
        g = int(of_leaf[c])
        if g >= 0:
            out[..., g] |= (flat == c).any(-1)
    return out


def item7_stat(pred: np.ndarray, y: np.ndarray, scene: np.ndarray, S: int, W: np.ndarray) -> dict:
    """Item 7 (beside): (N, 19) predicted sets against (N, 19) label sets. The macro F1 with the tile bootstrap's interval
    (per-class TP, FP and FN are sums over patches, so a replicate reweights each tile's sums), per-class F1, and the
    share of patches whose set is exact."""
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    cnt = {}
    for k_, x in (("tp", y & pred), ("fp", ~y & pred), ("fn", y & ~pred)):
        cnt[k_] = np.zeros((S, N19), np.float64)
        np.add.at(cnt[k_], scene, x.astype(np.float64))
    point, per = f1_macro(*(cnt[k_].sum(0) for k_ in ("tp", "fp", "fn")))
    reps, _ = f1_macro(*(W @ cnt[k_] for k_ in ("tp", "fp", "fn")))
    return {"macro_f1": stat(point, reps), "per_class_f1": [float(x) for x in per],
            "exact_set": float((pred == y).all(1).mean())}


# ================================================================================================== the verdict
def bars(p: dict) -> dict:
    """One path on one seed. p: R and R_cross ({point, ci}), joint_diff ({point, ci}), miou {decision: {level: x}}."""
    b1 = p["R"]["point"] <= 0.5 + EPS and p["R"]["ci"][1] < 1.0
    b2 = p["joint_diff"]["ci"][0] > 0.0
    cost = {lv: p["miou"][p["name"]][lv] - max(p["miou"]["dir"][lv], p["miou"]["derive"][lv]) for lv in LEVELS}
    b3 = all(cost[lv] >= -0.01 - EPS for lv in LEVELS)
    meets_x = p["R_cross"]["point"] <= 0.5 + EPS and p["R_cross"]["ci"][1] < 1.0
    return {"1": bool(b1), "2": bool(b2), "3": bool(b3), "4": bool(not meets_x),
            "cost": {lv: float(cost[lv]) for lv in LEVELS}, "all": bool(b1 and b2 and b3 and not meets_x)}


def verdict(per: dict, controls_ok: bool) -> dict:
    """per[seed][path] = bars(...). S1 passes only if every bar holds for both paths on both seeds (4.17)."""
    if not controls_ok:
        return {"reading": False, "s1": None, "wording": "No reading: 4.6's controls failed (G4)."}
    seeds, paths = sorted(per), ("chain", "rev")
    ok = {s: {p: per[s][p]["all"] for p in paths} for s in seeds}
    passes = all(ok[s][p] for s in seeds for p in paths)
    if passes:
        return {"reading": True, "s1": True, "clauses": [], "wording": "S1 passes"}
    clauses = []
    names = {"chain": "coarse to fine", "rev": "fine to coarse"}
    for s in seeds:
        for p in paths:
            b = per[s][p]
            if b["all"]:
                continue
            if not b["1"]:
                clauses.append(f"{names[p]}, seed {s}: no more consistent at one sample than levels written separately")
            elif not b["2"]:
                clauses.append(f"{names[p]}, seed {s}: the chain makes single samples consistent, but its votes are "
                               f"no more consistent than separate levels' votes")
            if not b["3"]:
                worst = min(b["cost"], key=b["cost"].get)
                clauses.append(f"{names[p]}, seed {s}: consistent, at a cost of {-100 * b['cost'][worst]:.1f} points "
                               f"at level {worst}")
            if not b["4"]:
                clauses.append(f"{names[p]}, seed {s}: the levels agree, but pairing them across samples keeps the "
                               f"gain: the gain is sharper levels, not coupling")
    one_path = [p for p in paths if all(ok[s][p] for s in seeds)]
    if len(one_path) == 1:
        other = [p for p in paths if p not in one_path][0]
        clauses.append(f"{names[one_path[0]]} but not {names[other]}")
    one_seed = [s for s in seeds if all(ok[s].values())]
    if len(one_seed) == 1:
        clauses.append(f"held on seed {one_seed[0]} only: not reproduced")
    return {"reading": True, "s1": False, "clauses": clauses,
            "wording": "Chained consistency does not hold on reBEN: " + "; ".join(clauses)}


# ================================================================================================== the read of one model
def read_model(maps: dict, truth: dict, lab: np.ndarray, scene: np.ndarray, S: int, sig0: np.ndarray,
               sig1: np.ndarray, floor: dict, fallback: dict, W: np.ndarray, floor_cc: dict,
               ben: dict | None = None) -> dict:
    """maps[path][lv] (N, K, H, W) uint8 (memmaps, or Rows of them); truth/floor[lv] (N, H, W); lab (N, H, W) bool.
    Returns every number of 4.17's read for one model, and 5.5's numbers beside: each decision's mIoU over the truth's
    classes, the absent classes it writes and each class's IoU, and, given `ben` ({"y": (N, 19) the patches' BEN-19
    label sets, "of_leaf": each leaf's BEN-19 class or -1}), item 7's macro F1 for each L3 decision."""
    N = lab.shape[0]
    lab_s = np.bincount(scene, weights=lab.reshape(N, -1).sum(1), minlength=S)
    draws = {"dir": {1: maps["dir1"][1], 2: maps["dir2"][2], 3: maps["dir3"][3]},
             "chain": {lv: maps["chain"][lv] for lv in LEVELS}, "rev": {lv: maps["rev"][lv] for lv in LEVELS}}
    acc = {}

    def add(key, i, val, shape=()):
        if key not in acc:
            acc[key] = np.zeros((S,) + tuple(shape), np.float64)
        acc[key][scene[i]] += val

    # pass 1: the decisions of every crop (kept for the joint vote's chance pairing)
    dec = {}
    for name in ("dir", "chain", "rev"):
        for kind in ("vote", "joint"):
            for lv in LEVELS:
                dec[(name, kind, lv)] = np.zeros(lab.shape, np.uint8)
    for lv in (1, 2):
        dec[("derive", "vote", lv)] = np.zeros(lab.shape, np.uint8)
    for key in (("oracle1", 3), ("oracle12", 3), ("mask1", 3), ("mask12", 3), ("vpr", 3)):
        dec[(key[0], "vote", key[1])] = np.zeros(lab.shape, np.uint8)
    for i in range(N):
        d = {name: {lv: np.asarray(draws[name][lv][i]) for lv in LEVELS} for name in draws}
        for name in d:
            for lv in LEVELS:
                dec[(name, "vote", lv)][i] = vote(d[name][lv], NCLS[lv])
            j = joint_vote(d[name][1], d[name][2], d[name][3])
            for lv in LEVELS:
                dec[(name, "joint", lv)][i] = j[lv - 1]
        dv3 = dec[("dir", "vote", 3)][i]
        dec[("derive", "vote", 1)][i], dec[("derive", "vote", 2)][i] = P1[dv3], P2[dv3]
        dec[("oracle1", "vote", 3)][i] = vote(np.asarray(maps["oracle1"][3][i]), NCLS[3])
        dec[("oracle12", "vote", 3)][i] = vote(np.asarray(maps["oracle12"][3][i]), NCLS[3])
        dec[("mask1", "vote", 3)][i] = masking(d["dir"][3], floor[1][i], 1, fallback[1])
        dec[("mask12", "vote", 3)][i] = masking(d["dir"][3], floor[2][i], 2, fallback[2])
        dec[("vpr", "vote", 3)][i] = valid_path_rule(d["dir"][1], d["dir"][2], d["dir"][3])[2]

    def decision(name, lv):
        if name == "derive":
            return dec[("dir", "vote", 3)] if lv == 3 else dec[("derive", "vote", lv)]
        if name == "vpr":
            v3 = dec[("vpr", "vote", 3)]
            return v3 if lv == 3 else PARENT[lv][v3]
        return dec[(name, "vote", lv)]

    shift = {"chain": {1: 0, 2: 1, 3: 2}, "rev": {3: 0, 2: 1, 1: 2}}    # the cross pairing, by writing order
    nb_t = NB_TOTAL
    # pass 2: per-crop counts, summed per scene
    for i in range(N):
        m = lab[i]
        i1, i2 = sig0[i], sig0[sig0[i]]
        j1, j2 = sig1[i], sig1[sig1[i]]
        for name in ("dir", "chain", "rev"):
            a, b, c = (np.asarray(draws[name][lv][i]) for lv in LEVELS)
            b_s, c_s = np.asarray(draws[name][2][i1]), np.asarray(draws[name][3][i2])
            add(f"v1_{name}", i, valid3(a, b, c)[:, m].sum(1), (K,))
            add(f"c1_{name}", i, valid3(a, b_s, c_s)[:, m].sum(1), (K,))
            add(f"p12_{name}", i, (P12[b] == a)[:, m].sum(1), (K,))
            add(f"p23_{name}", i, (P2[c] == b)[:, m].sum(1), (K,))
            if name == "dir":
                add("c1s1_dir", i, valid3(a, np.asarray(draws[name][2][j1]),
                                          np.asarray(draws[name][3][j2]))[:, m].sum(1), (K,))
            if name in shift:
                r = {lv: (np.arange(K) + shift[name][lv]) % K for lv in LEVELS}
                add(f"v1x_{name}", i, valid3(a[r[1]], b[r[2]], c[r[3]])[:, m].sum(1), (K,))
                add(f"c1x_{name}", i, valid3(a[r[1]], b_s[r[2]], c_s[r[3]])[:, m].sum(1), (K,))
            ja, jb, jc = (dec[(name, "joint", lv)] for lv in LEVELS)
            add(f"vj_{name}", i, valid3(ja[i], jb[i], jc[i])[m].sum())
            add(f"cj_{name}", i, valid3(ja[i], jb[i1], jc[i2])[m].sum())
            add(f"fj_{name}", i, ((ja[i] == truth[1][i]) & (jb[i] == truth[2][i]) & (jc[i] == truth[3][i]))[m].sum())
        for name in ("dir", "chain", "rev", "derive", "vpr"):
            dl = {lv: decision(name, lv)[i] for lv in LEVELS}
            for lv in LEVELS:
                n = NCLS[lv]
                cmv = np.bincount((truth[lv][i][m].astype(np.int64) - 1) * n + (dl[lv][m].astype(np.int64) - 1),
                                  minlength=n * n).reshape(n, n)
                add(f"cm_{name}_{lv}", i, cmv, (n, n))
            add(f"fv_{name}", i, ((dl[1] == truth[1][i]) & (dl[2] == truth[2][i]) & (dl[3] == truth[3][i]))[m].sum())
        n3 = NCLS[3]
        for name in ("oracle1", "oracle12", "mask1", "mask12"):
            p = dec[(name, "vote", 3)][i]
            cmv = np.bincount((truth[3][i][m].astype(np.int64) - 1) * n3 + (p[m].astype(np.int64) - 1),
                              minlength=n3 * n3).reshape(n3, n3)
            add(f"cm_{name}_3", i, cmv, (n3, n3))
        # P-oracle's consistency with its given level (the floor's map), and chance (the given map of sigma(i))
        o1, o12 = dec[("oracle1", "vote", 3)], dec[("oracle12", "vote", 3)]
        add("og_oracle1", i, (P1[o1[i]] == floor[1][i])[m].sum())
        add("ogc_oracle1", i, (P1[o1[i1]] == floor[1][i])[m].sum())
        add("og_oracle12", i, (P2[o12[i]] == floor[2][i])[m].sum())
        add("ogc_oracle12", i, (P2[o12[i1]] == floor[2][i])[m].sum())
        # S3: the energy and the matched entropy, against P-dir's full-path errors (and per level)
        dirv = {lv: dec[("dir", "vote", lv)][i] for lv in LEVELS}
        derv = {lv: decision("derive", lv)[i] for lv in LEVELS}
        chv = {lv: dec[("chain", "vote", lv)][i] for lv in LEVELS}
        e = energy(dirv, derv, chv)
        h = {lv: entropy(np.concatenate([np.asarray(draws["dir"][lv][i]), np.asarray(draws["chain"][lv][i])]),
                         NCLS[lv]) for lv in LEVELS}
        err_l = {lv: dirv[lv] != truth[lv][i] for lv in LEVELS}
        err = (err_l[1] | err_l[2] | err_l[3])[m]
        et = (e[1] + e[2] + e[3])[m]
        ht = hbin(h[1] + h[2] + h[3])[m]
        add("e_err", i, np.bincount(et[err], minlength=6)[:6], (6,))
        add("e_ok", i, np.bincount(et[~err], minlength=6)[:6], (6,))
        add("h_err", i, np.bincount(ht[err], minlength=nb_t)[:nb_t], (nb_t,))
        add("h_ok", i, np.bincount(ht[~err], minlength=nb_t)[:nb_t], (nb_t,))
        for lv in LEVELS:
            el, hl, er = e[lv][m], hbin(h[lv])[m], err_l[lv][m]
            nb = NB_LEVEL[lv]
            add(f"e{lv}_err", i, np.bincount(el[er], minlength=3)[:3], (3,))
            add(f"e{lv}_ok", i, np.bincount(el[~er], minlength=3)[:3], (3,))
            add(f"h{lv}_err", i, np.bincount(hl[er], minlength=nb)[:nb], (nb,))
            add(f"h{lv}_ok", i, np.bincount(hl[~er], minlength=nb)[:nb], (nb,))

    # ---- the statistics (one resampling W for everything of this model)
    res = {"lab_pixels": float(lab_s.sum())}
    ccv = {}
    for name in ("dir", "chain", "rev"):
        v, vr = rate(acc[f"v1_{name}"], lab_s, W)
        c, cr = rate(acc[f"c1_{name}"], lab_s, W)
        vj, vjr = rate(acc[f"vj_{name}"], lab_s, W)
        cj, cjr = rate(acc[f"cj_{name}"], lab_s, W)
        ccv[name] = {"one": (cc(v, c), cc(vr, cr)), "joint": (cc(vj, cj), cc(vjr, cjr))}
        res[name] = {"one_sample": {"v": stat(v, vr), "c": stat(c, cr), "cc": stat(*ccv[name]["one"])},
                     "joint_vote": {"v": stat(vj, vjr), "c": stat(cj, cjr), "cc": stat(*ccv[name]["joint"]),
                                    "full_path_acc": stat(*rate(acc[f"fj_{name}"], lab_s, W))},
                     "pair_L1L2": stat(*rate(acc[f"p12_{name}"], lab_s, W)),
                     "pair_L2L3": stat(*rate(acc[f"p23_{name}"], lab_s, W))}
        if name in shift:
            vx, vxr = rate(acc[f"v1x_{name}"], lab_s, W)
            cx, cxr = rate(acc[f"c1x_{name}"], lab_s, W)
            ccv[name]["cross"] = (cc(vx, cx), cc(vxr, cxr))
            res[name]["cross_one_sample"] = {"v": stat(vx, vxr), "c": stat(cx, cxr), "cc": stat(*ccv[name]["cross"])}
    v_s1, v_s1r = rate(acc["c1s1_dir"], lab_s, W)
    c0, c0r = rate(acc["c1_dir"], lab_s, W)
    res["control_sigma1_dir"] = {"cc": stat(cc(v_s1, c0), cc(v_s1r, c0r)),
                                 "ok": bool(abs(cc(v_s1, c0)) <= 0.02)}
    res["yang2021_invalid_share_dir_one_sample"] = 1.0 - res["dir"]["one_sample"]["v"]["point"]
    mi = {}
    for name in ("dir", "chain", "rev", "derive", "vpr"):
        mi[name] = {lv: miou_stat(acc[f"cm_{name}_{lv}"], W) for lv in LEVELS}
        res.setdefault("miou", {})[name] = {str(lv): stat(*mi[name][lv]) for lv in LEVELS}
        res.setdefault("full_path_acc_vote", {})[name] = stat(*rate(acc[f"fv_{name}"], lab_s, W))
    for name in ("oracle1", "oracle12", "mask1", "mask12"):
        mi[name] = {3: miou_stat(acc[f"cm_{name}_3"], W)}
        res["miou"][name] = {"3": stat(*mi[name][3])}
    # 5.5's numbers beside, deciding nothing: the mIoU over the truth's classes, the absent classes each decision
    # writes, each class's IoU, and item 7 (each L3 decision's BEN-19 sets; "dir" is P-dir's vote, P-derive's L3)
    for name in ("dir", "chain", "rev", "derive", "vpr"):
        cm_s = {lv: acc[f"cm_{name}_{lv}"] for lv in LEVELS}
        res.setdefault("miou_truth_classes", {})[name] = {
            str(lv): stat(miou_truth(cm_s[lv].sum(0)), miou_truth(np.einsum("bs,sij->bij", W, cm_s[lv])))
            for lv in LEVELS}
        res.setdefault("absent_written", {})[name] = {str(lv): absent_written(cm_s[lv].sum(0)) for lv in LEVELS}
        res.setdefault("class_iou", {})[name] = {str(lv): class_iou(cm_s[lv].sum(0)) for lv in LEVELS}
    if ben is not None:
        res["item7"] = {name: item7_stat(ben_sets(decision(name, 3), ben["of_leaf"]), ben["y"], scene, S, W)
                        for name in ("dir", "chain", "rev", "vpr")}
    # S1's inputs per path
    ccf, ccfr = floor_cc["point"], floor_cc["reps"]
    res["S1"] = {}
    for name in ("chain", "rev"):
        R = ratio_R(ccf, ccv[name]["one"][0], ccv["dir"]["one"][0])
        Rr = ratio_R(ccfr, ccv[name]["one"][1], ccv["dir"]["one"][1])
        Rx = ratio_R(ccf, ccv[name]["cross"][0], ccv["dir"]["one"][0])
        Rxr = ratio_R(ccfr, ccv[name]["cross"][1], ccv["dir"]["one"][1])
        jd = ccv[name]["joint"][0] - ccv["dir"]["joint"][0]
        jdr = ccv[name]["joint"][1] - ccv["dir"]["joint"][1]
        dx, dp = ccv[name]["cross"][0] - ccv["dir"]["one"][0], ccv[name]["one"][0] - ccv["dir"]["one"][0]
        p = {"name": name, "R": stat(R, Rr), "R_cross": stat(Rx, Rxr), "joint_diff": stat(jd, jdr),
             "miou": {n: {lv: mi[n][lv][0] for lv in LEVELS} for n in (name, "dir", "derive")},
             "kept_gain_share_cross": float(dx / dp) if dp != 0 else None}
        p["bars"] = bars(p)
        res["S1"][name] = p
    # S2 (beside)
    s2 = {}
    for orc, msk in (("oracle1", "mask1"), ("oracle12", "mask12")):
        d, dr = mi[orc][3][0] - mi[msk][3][0], mi[orc][3][1] - mi[msk][3][1]
        e, er = mi[orc][3][0] - mi["dir"][3][0], mi[orc][3][1] - mi["dir"][3][1]
        og, ogr = rate(acc[f"og_{orc}"], lab_s, W)
        ogc, ogcr = rate(acc[f"ogc_{orc}"], lab_s, W)
        s2[orc] = {"minus_masking": stat(d, dr), "minus_dir": stat(e, er),
                   "consistency_with_given": {"v": stat(og, ogr), "c": stat(ogc, ogcr), "cc": stat(cc(og, ogc),
                                                                                              cc(ogr, ogcr))},
                   "holds": bool(d >= 0.02 - EPS and interval(dr)[0] > 0)}
    res["S2"] = s2
    # S3 (beside)
    ae, aer = auc_stat(acc["e_err"], acc["e_ok"], W)
    ah, ahr = auc_stat(acc["h_err"], acc["h_ok"], W)
    s3 = {"auc_energy": stat(ae, aer), "auc_entropy16": stat(ah, ahr), "diff": stat(ae - ah, aer - ahr),
          "holds": bool(ae - ah >= 0.02 - EPS and interval(aer - ahr)[0] > 0), "per_level": {}}
    for lv in LEVELS:
        a1, a1r = auc_stat(acc[f"e{lv}_err"], acc[f"e{lv}_ok"], W)
        a2, a2r = auc_stat(acc[f"h{lv}_err"], acc[f"h{lv}_ok"], W)
        s3["per_level"][str(lv)] = {"auc_energy": stat(a1, a1r), "auc_entropy16": stat(a2, a2r),
                                    "diff": stat(a1 - a2, a1r - a2r)}
    res["S3"] = s3
    return res


def floor_read(floor: dict, truth: dict, lab: np.ndarray, scene: np.ndarray, S: int, sig0, sig1, W) -> dict:
    """The floor's consistency (one decode of the true tokens) and 4.6's controls on the truth and the floor (G4)."""
    N = lab.shape[0]
    lab_s = np.bincount(scene, weights=lab.reshape(N, -1).sum(1), minlength=S)
    k = {x: np.zeros(S) for x in ("v", "c", "c_s1", "p12", "p23", "tv", "planted")}
    rng = np.random.default_rng(0)
    for i in range(N):
        m = lab[i]
        a, b, c = floor[1][i], floor[2][i], floor[3][i]
        s = scene[i]
        k["v"][s] += valid3(a, b, c)[m].sum()
        k["c"][s] += valid3(a, floor[2][sig0[i]], floor[3][sig0[sig0[i]]])[m].sum()
        k["c_s1"][s] += valid3(a, floor[2][sig1[i]], floor[3][sig1[sig1[i]]])[m].sum()
        k["p12"][s] += (P12[b] == a)[m].sum()
        k["p23"][s] += (P2[c] == b)[m].sum()
        t1, t2, t3 = truth[1][i], truth[2][i], truth[3][i]
        k["tv"][s] += valid3(t1, t2, t3)[m].sum()
        t2p = t2.copy()
        where = np.flatnonzero(m.ravel())
        moved = rng.permutation(where)[: len(where) // 2]
        t2p.ravel()[moved] = t2.ravel()[moved] % NCLS[2] + 1                    # another L2 class: never L3's parent
        k["planted"][s] += valid3(t1, t2p, t3)[m].sum()
    v, vr = rate(k["v"], lab_s, W)
    c, cr = rate(k["c"], lab_s, W)
    cs1 = rate(k["c_s1"], lab_s, W)[0]
    tv = float(k["tv"].sum() / lab_s.sum())
    pl = float(k["planted"].sum() / lab_s.sum())
    ctl = {"truth_v": tv, "truth_v_is_1": bool(tv == 1.0), "planted_v": pl,
           "planted_ok": bool(abs(pl - 0.5) <= 0.001), "floor_sigma1_cc": float(cc(cs1, c)),
           "floor_sigma1_ok": bool(abs(cc(cs1, c)) <= 0.02)}
    ctl["ok"] = bool(ctl["truth_v_is_1"] and ctl["planted_ok"] and ctl["floor_sigma1_ok"])
    return {"v": stat(v, vr), "c": stat(c, cr), "cc": stat(cc(v, c), cc(vr, cr)), "cc_reps": cc(vr, cr),
            "cc_point": float(cc(v, c)), "pair_L1L2": stat(*rate(k["p12"], lab_s, W)),
            "pair_L2L3": stat(*rate(k["p23"], lab_s, W)), "controls": ctl}


# ================================================================================================== CPU subcommands
def load_tree() -> dict:
    """5.1's tree.json, refused unless it is the frozen file (TREE_SHA256) and 5.1's tree gate passed on it."""
    import reben_tree as T
    if Path(T.TREE) != TREE_JSON:
        raise SystemExit(f"reben_tree reads {T.TREE}, not {TREE_JSON}")
    if sha256(TREE_JSON) != TREE_SHA256:
        raise SystemExit(f"{TREE_JSON} is not 5.1's frozen tree")
    return T.load_tree()


def cmd_labels(a) -> int:
    """(.venv, CPU) The truth of every read patch (5.1's test maps at the native 120 x 120, in view order), gate P2, the
    masking baseline's fallback (tree.json's, recounted) and chance's spread on the truth (deciding nothing)."""
    import pandas as pd
    import reben_tree as T
    tree = load_tree()
    gt = json.loads((T.REPORT / "gate_tree.json").read_text())
    gl = json.loads((T.REPORT / "gate_labels.json").read_text())
    lsha = sha256(T.LAB / "meta.json")
    files_ok = bool(gt.get("pass") and gt.get("tree_sha256") == TREE_SHA256 and gl.get("pass")
                    and gl.get("tree_sha256") == TREE_SHA256 and gl.get("labels_meta_sha256") == lsha)
    tables_ok = bool(list(tree["parent_L3_to_L2"]) == list(PARENT_L3_TO_L2)
                     and list(tree["parent_L2_to_L1"]) == list(PARENT_L2_TO_L1)
                     and tree["n_leaves"] == NCLS[3] and len(tree["L2"]) == NCLS[2] and len(tree["L1"]) == NCLS[1])
    leaves = sorted(tree["leaves"], key=lambda lf: lf["index"])
    leaves_ok = bool([lf["index"] for lf in leaves] == list(range(1, NCLS[3] + 1))
                     and all(int(P2[lf["index"]]) == lf["parent2_index"] and int(P1[lf["index"]]) == lf["parent1_index"]
                             for lf in leaves))
    views = test_views()
    N = len(views)
    idx = pd.read_parquet(T.LAB / "index.parquet")
    it = idx[idx.split == "test"].reset_index(drop=True)
    rows = np.load(T.LAB / "test" / "rows.npy")
    pos = views.pos.to_numpy()
    row_ok = bool(len(rows) == N and np.array_equal(rows[pos], views.row.to_numpy())
                  and np.array_equal(it.row.to_numpy(), rows))
    pid_ok = bool(np.array_equal(it.patch_id.astype(str).to_numpy()[pos], views.patch_id.astype(str).to_numpy()))
    ctl_moved = bool(not np.array_equal(rows[(pos + 1) % len(rows)], views.row.to_numpy()))
    out = OUT / "labels"
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for lv in LEVELS:
        truth[lv] = np.ascontiguousarray(T.load("test", f"L{lv}", allow_test=True)[pos])
        np.save(out / f"truth_L{lv}.npy", truth[lv])
    lab = truth[3] > 0
    share = lab.reshape(N, -1).mean(1)
    d_share = float(np.abs(share - it.labelled_share.to_numpy()[pos]).max())
    same_pixels = bool(((truth[1] > 0) == lab).all() and ((truth[2] > 0) == lab).all())
    tree_holds = bool(valid3(truth[1][lab], truth[2][lab], truth[3][lab]).all())
    classes = {lv: sorted(np.unique(truth[lv][lab]).tolist()) for lv in LEVELS}
    absent = {lv: [c for c in range(1, NCLS[lv] + 1) if c not in classes[lv]] for lv in LEVELS}
    # the masking baseline's fallback: tree.json's, and a recount from its leaves' train pixels (ties to the lower index)
    fallback, recount = {}, {}
    for lv, key, par in ((1, "L1", "parent1_index"), (2, "L2", "parent2_index")):
        fallback[str(lv)] = [0] + [int(tree["fallback"][key][str(g)]) for g in range(1, NCLS[lv] + 1)]
        recount[str(lv)] = [0] + [int(min((lf for lf in leaves if lf[par] == g),
                                          key=lambda lf: (-int(lf["train_pixels"]), lf["index"]))["index"])
                                  for g in range(1, NCLS[lv] + 1)]
    fallback_ok = bool(fallback == recount and all(int(PARENT[lv][c]) == g for lv in (1, 2)
                                                    for g, c in enumerate(fallback[str(lv)]) if g))
    # chance's spread on the truth (deciding nothing): c at derangement seeds 0-20, and the cc between derangements
    lab_n = float(lab.sum())

    def chance(seed: int) -> float:
        sg = derangement(N, seed)
        return float(sum(int(valid3(truth[1][i], truth[2][sg[i]], truth[3][sg[sg[i]]])[lab[i]].sum())
                         for i in range(N)) / lab_n)
    cs = [chance(sd) for sd in range(21)]
    spread = {"c_seed0": cs[0], "c_seeds_1_20": cs[1:], "c_mean_1_20": float(np.mean(cs[1:])),
              "c_sd_1_20": float(np.std(cs[1:], ddof=1)), "cc_vs_seed0": [float(cc(x, cs[0])) for x in cs[1:]]}
    spread["cc_range"] = [min(spread["cc_vs_seed0"]), max(spread["cc_vs_seed0"])]
    rec = {"when": now(), "code_sha256": code_sha(), "n_patches": N, "tiles": int(views.tile.nunique()),
           "tree_sha256": TREE_SHA256, "labels_meta_sha256": lsha, "gated_files_51": files_ok,
           "tables_equal_tree_json": tables_ok, "leaves_parents_equal": leaves_ok,
           "rows_equal_51_at_pos": row_ok, "patch_ids_equal": pid_ok, "control_pos_moved_fails": ctl_moved,
           "labelled_share_max_diff": d_share, "share_ok": d_share <= 1e-6,
           "levels_labelled_on_same_pixels": same_pixels, "tree_holds": tree_holds, "classes_present": classes,
           "classes_absent": absent, "fallback_child": fallback, "fallback_recount": recount,
           "fallback_ok": fallback_ok, "chance_spread": spread,
           "truth_sha256": {lv: sha256(out / f"truth_L{lv}.npy") for lv in LEVELS}}
    rec["ok"] = bool(files_ok and tables_ok and leaves_ok and row_ok and pid_ok and ctl_moved and rec["share_ok"]
                     and same_pixels and tree_holds and fallback_ok and N == N_TEST)
    dump(out / "children.json", {"fallback_child": fallback, "tree_sha256": TREE_SHA256})
    dump(OUT / "gate" / "P2.json", rec)
    print(json.dumps({k: rec[k] for k in ("n_patches", "tiles", "gated_files_51", "tables_equal_tree_json",
                                          "leaves_parents_equal", "rows_equal_51_at_pos", "patch_ids_equal",
                                          "control_pos_moved_fails", "labelled_share_max_diff",
                                          "levels_labelled_on_same_pixels", "tree_holds", "classes_absent",
                                          "fallback_ok", "ok")}))
    print("chance's spread:", json.dumps({k: spread[k] for k in ("c_seed0", "c_mean_1_20", "c_sd_1_20", "cc_range")}))
    return 0 if rec["ok"] else 1


def reben_test_ds():
    from eo.data import map_vocab as MV
    from eo.data import reben_dataset as RD
    lay = MV.for_total(VOCAB)
    spec = RD.RebenSpec(split="test", root=ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix")
    ds = RD.RebenDataset(spec, max_length=RD.length_of("123"), seed=42, allow_test=True)
    if not np.array_equal(ds.views.view.values, test_views().view.values):
        raise RuntimeError("the dataset's test views are not test_views()'s order")
    if not np.array_equal(ds.seq_order, np.arange(G)):
        raise RuntimeError("reBEN's codes are not in raster order")
    if ds.n_inputs != 2:
        raise RuntimeError(f"{ds.n_inputs} input blocks: reBEN's sequences hold two (S2L2A, S1GRD)")
    return ds


def cmd_layout(a) -> int:
    """Gate P1: every path's prompts are the training sequence's own prefix, with reBEN's two input blocks."""
    import torch
    from eo.data import reben_dataset as RD
    ds = reben_test_ds()
    NI = ds.n_inputs
    views = ds.views.view.values[:64]
    rng = np.random.default_rng(0)
    share = {}
    for name, fmt, s in RD.SLOTS:
        share[fmt] = share.get(fmt, 0) + float(s)
    rec = {"when": now(), "code_sha256": code_sha(), "input_blocks": NI, "paths": {}, "controls": {}}
    ok = True
    one_block_fails = {}
    for path, (fmt, writes, true) in PATHS.items():
        levels = RD.levels_of(fmt)
        for step, lv in enumerate(writes):
            b = levels.index(lv)
            n = RD.BLOCK * (NI + b) + 1
            n_one = RD.BLOCK * (b + 1) + 1                   # the frozen file's cut, one input block (the control)
            sp = ds.step_positions(fmt=fmt, block=b)
            bad, one_bad = [], 0
            for v in views:
                v = int(v)
                given = {l: np.asarray(ds.maps[l][v]) for l in true}
                for l in writes[:step]:
                    given[l] = rng.integers(0, ds.map_size, G)
                ids, pos = ds.prompt(v, fmt=fmt, given=given)
                seq = ds.sequence(v, fmt=fmt, given=given)
                one_bad += int(not (len(ids) == n_one and int(ids[-1]) == ds.task_tokens[lv]
                                    and int(seq["input_ids"][n_one - 1]) == ds.task_tokens[lv]))
                if not writes[:step]:
                    # only true levels given (or none): the prompt is the training sequence's own prefix, built
                    # from the dataset's stored codes with nothing passed in (not circular in `given`)
                    seq0 = ds.sequence(v, fmt=fmt)
                    if not (torch.equal(ids, seq0["input_ids"][:n]) and torch.equal(pos, seq0["position_ids"][:n])):
                        bad.append(v)
                        continue
                checks = [len(ids) == n, torch.equal(ids, seq["input_ids"][:n]),
                          torch.equal(pos, seq["position_ids"][:n]), torch.equal(pos, torch.arange(n)),
                          int(ids[-1]) == ds.task_tokens[lv],
                          torch.equal(ids[:RD.BLOCK], ds._in_chunk("S2L2A", v)),
                          torch.equal(ids[RD.BLOCK:2 * RD.BLOCK], ds._in_chunk("S1GRD", v)),
                          torch.equal(sp, torch.arange(n, n + G))]
                for l, codes in given.items():
                    lo = RD.BLOCK * (NI + levels.index(l))
                    checks += [int(ids[lo]) == ds.task_tokens[l],
                               torch.equal(ids[lo + 1: lo + 1 + G], torch.as_tensor(np.asarray(codes, np.int64)) +
                                           ds.map_off)]
                if not all(checks):
                    bad.append(v)
            rec["paths"][f"{path}_L{lv}"] = {"format": fmt, "block": b, "prompt_len": n, "views": len(views),
                                             "bad": bad[:5], "ok": not bad, "train_share": share.get(fmt, 0.0),
                                             "one_block_cut_fails_on": one_bad}
            one_block_fails[f"{path}_L{lv}"] = one_bad == len(views)
            ok &= (not bad) and share.get(fmt, 0.0) > 0
    # controls: another view's true L1 in P-oracle(L1)'s block; L3's task token where L1's is expected; the frozen
    # file's one-input-block cut, which must fail on every path
    v0, v1 = int(views[0]), int(views[1])
    ids, _ = ds.prompt(v0, fmt="13", given={1: np.asarray(ds.maps[1][v0])})
    lo = RD.BLOCK * NI
    fires1 = not torch.equal(ids[lo + 1: lo + 1 + G], torch.as_tensor(np.asarray(ds.maps[1][v1], np.int64)) + ds.map_off)
    ids3, _ = ds.prompt(v0, fmt="3")
    fires2 = int(ids3[-1]) != ds.task_tokens[1]
    fires3 = bool(all(one_block_fails.values()) and len(one_block_fails) == 11)
    rec["controls"] = {"another_views_given_codes_fire": bool(fires1), "wrong_task_token_fires": bool(fires2),
                       "one_input_block_cut_fails_on_every_path": fires3}
    rec["ok"] = bool(ok and fires1 and fires2 and fires3)
    dump(OUT / "gate" / "P1.json", rec)
    print(json.dumps({"ok": rec["ok"], "controls": rec["controls"],
                      "paths": {k: (v["ok"], v["prompt_len"], round(v["train_share"], 4)) for k, v in rec["paths"].items()}}))
    return 0 if rec["ok"] else 1


def load_model(tag: str, ckpt: str | None = None, init_from: str | None = None):
    m = MODELS[tag]
    ck = Path(ckpt or m["ckpt"])
    if m["kind"] == "full":
        from eo.finetune.init import strict_load
        from eo.generate import conditional as GC
        model, _ = GC.build_model(m["config"], None, device="cpu", overrides=[f"model_config.vocab_size={VOCAB}"])
        strict_load(model, ck)
    else:
        from eo.finetune.init import build_finetuned
        model, _ = build_finetuned(m["config"], str(ck), device="cpu",
                                   overrides=[f"finetune.init_from={init_from or m['init_from']}"])
    return model.eval(), ck


def weight_file(ck: Path) -> Path:
    for n in ("model.safetensors", "pytorch_model.bin"):
        if (ck / n).exists():
            return ck / n
    raise FileNotFoundError(f"{ck}: no weights")


def state_equal(model, ck: Path) -> tuple:
    import torch
    from eo.finetune.init import _load_state
    st = _load_state(weight_file(ck))
    msd = model.state_dict()
    keys = [k for k in st if k in msd]
    diff = [k for k in keys if not torch.equal(msd[k].cpu(), st[k].to(msd[k].dtype))]
    return len(keys), len(st), diff


def cmd_weights(a) -> int:
    """Gate G1: each model as built for generation holds exactly its checkpoint's tensors, and its weights are the save
    its run selected (the run folder's selected_sha256.txt, 5.4); the other seed's checkpoint differs."""
    rec = {"when": now(), "code_sha256": code_sha(), "models": {}}
    ok = True
    for tag in a.models:
        model, ck = load_model(tag)
        n, n_file, diff = state_equal(model, ck)
        other = MODELS[OTHER_SEED[tag]]["ckpt"]
        _, _, diff_other = state_equal(model, other)
        wf = weight_file(ck)
        wsha = sha256(wf)
        sel = (Path(ck).parent / "selected_sha256.txt").read_text().split()
        selected = bool(sel == [wsha, f"{Path(ck).name}/{wf.name}"])
        r = {"ckpt": str(ck), "weights": str(wf), "weights_sha256": wsha, "selected_sha256_txt": sel,
             "is_the_selected_save": selected, "tensors_compared": n, "tensors_in_file": n_file, "unequal": diff[:5],
             "control_other_seed_unequal_tensors": len(diff_other),
             "ok": bool(n == n_file and not diff and len(diff_other) > 0 and selected)}
        rec["models"][tag] = r
        ok &= r["ok"]
        print(tag, {k: r[k] for k in ("tensors_compared", "tensors_in_file", "unequal", "is_the_selected_save",
                                      "control_other_seed_unequal_tensors", "ok")}, flush=True)
        del model
    rec["ok"] = bool(ok and set(rec["models"]) == set(MODELS))
    dump(OUT / "gate" / "G1.json", rec)
    return 0 if rec["ok"] else 1


# ================================================================================================== selftest (P3, P4)
def _tree_refs() -> tuple:
    """The loop references' parents: tree.json's leaves (5.1), not this file's tables."""
    tree = load_tree()
    return ({int(lf["index"]): int(lf["parent2_index"]) for lf in tree["leaves"]},
            {int(lf["index"]): int(lf["parent1_index"]) for lf in tree["leaves"]}, tree)


def _slow_valid_chance(a, b, c, lab, sig, ref2, ref1):
    """Reference, by loops: per draw j, valid and chance counts summed over patches (one tile)."""
    N, k = a.shape[:2]
    v = np.zeros(k)
    ch = np.zeros(k)
    for i in range(N):
        for j in range(k):
            for y, x in zip(*np.nonzero(lab[i])):
                p3 = int(c[i, j, y, x])
                v[j] += (ref2[p3] == b[i, j, y, x]) and (ref1[p3] == a[i, j, y, x])
                q3 = int(c[sig[sig[i]], j, y, x])
                ch[j] += (ref2[q3] == b[sig[i], j, y, x]) and (ref1[q3] == a[i, j, y, x])
    return v, ch


def _slow_joint(a, b, c):
    k = len(a)
    tup = [(int(a[j]), int(b[j]), int(c[j])) for j in range(k)]
    lvv = [sum(int(x[j] == x[jj]) for jj in range(k) for x in (a, b, c)) for j in range(k)]
    best = max(range(k), key=lambda j: (tup.count(tup[j]), lvv[j], -j))
    return tup[best]


def _random_paths(rng, shape):
    l3 = rng.integers(1, NCLS[3] + 1, size=shape).astype(np.uint8)
    return P1[l3], P2[l3], l3


def _planted_read(rng, N: int = 12, H: int = 8, tiles: int = 3) -> tuple:
    """A small planted model for the read's plumbing: views (a `tile` column), truth, floor, seven paths, label sets."""
    import pandas as pd
    tr = dict(zip(LEVELS, _random_paths(rng, (N, H, H))))
    lab = rng.random((N, H, H)) < 0.9
    for lv in LEVELS:
        tr[lv][~lab] = 0
    fl = {lv: np.where(lab, tr[lv], rng.integers(1, NCLS[lv] + 1, size=lab.shape)).astype(np.uint8) for lv in LEVELS}
    maps = {}
    for p, (fmt, writes, true) in PATHS.items():
        a3 = rng.integers(1, NCLS[3] + 1, size=(N, K, H, H)).astype(np.uint8)
        lv_maps = {1: P1[a3], 2: P2[a3], 3: a3}
        noisy = rng.random((N, K, H, H)) < 0.3
        lv_maps[2] = np.where(noisy, rng.integers(1, NCLS[2] + 1, size=noisy.shape), lv_maps[2]).astype(np.uint8)
        maps[p] = {lv: lv_maps[lv] for lv in writes}
    views = pd.DataFrame({"tile": [f"T{i % tiles}" for i in range(N)]})
    y = rng.random((N, N19)) < 0.2
    return views, tr, fl, maps, y


def cmd_selftest(a) -> int:
    rng = np.random.default_rng(7)
    ref2, ref1, tree = _tree_refs()
    t = {}
    # --- v and chance against loops, on random draws (one tile)
    N, k, H = 5, K, 6
    l1, l2, l3 = _random_paths(rng, (N, k, H, H))
    noisy = rng.random((N, k, H, H)) < 0.3
    l2 = np.where(noisy, rng.integers(1, NCLS[2] + 1, size=l2.shape), l2).astype(np.uint8)
    lab = rng.random((N, H, H)) < 0.8
    sig = derangement(N, 0)
    v_ref, c_ref = _slow_valid_chance(l1, l2, l3, lab, sig, ref2, ref1)
    v_vec = np.array([sum(valid3(l1[i], l2[i], l3[i])[:, lab[i]].sum(1)[j] for i in range(N)) for j in range(k)])
    c_vec = np.array([sum(valid3(l1[i], l2[sig[i]], l3[sig[sig[i]]])[:, lab[i]].sum(1)[j] for i in range(N))
                      for j in range(k)])
    t["valid_chance_vs_loops"] = bool(np.array_equal(v_ref, v_vec) and np.array_equal(c_ref, c_vec))
    # --- the joint vote against loops, and its hand-built ties
    jv = joint_vote(l1[0], l2[0], l3[0])
    ok = all(_slow_joint(l1[0][:, y, x], l2[0][:, y, x], l3[0][:, y, x]) == tuple(int(z[y, x]) for z in jv)
             for y in range(H) for x in range(H))
    tup = [(1, 1, 1), (1, 1, 1), (2, 4, 6), (2, 4, 6), (1, 1, 2), (3, 5, 9), (3, 5, 9), (4, 9, 18)]
    A, B, C = (np.array([[[t_[q]]] for t_ in tup], np.uint8) for q in range(3))
    tie1 = tuple(int(z[0, 0]) for z in joint_vote(A, B, C)) == (1, 1, 1)          # level votes break the count tie
    tup2 = [(2, 4, 6), (1, 1, 1), (2, 4, 6), (1, 1, 1), (3, 5, 9), (4, 9, 18), (3, 6, 10), (4, 9, 18)]
    A, B, C = (np.array([[[t_[q]]] for t_ in tup2], np.uint8) for q in range(3))
    tie2 = tuple(int(z[0, 0]) for z in joint_vote(A, B, C)) == (2, 4, 6)          # then the lowest draw index
    t["joint_vote"] = bool(ok and tie1 and tie2)
    # --- the per-level vote's ties, P-derive, the valid-path rule
    x = np.array([[[3]], [[1]], [[3]], [[1]], [[2]], [[5]], [[6]], [[7]]], np.uint8)
    t["vote_ties_lower"] = bool(vote(x, NCLS[2])[0, 0] == 1)
    d1 = np.array([[[1]]] * 5 + [[[3]]] * 3, np.uint8)
    d2 = np.array([[[1]]] * 4 + [[[5]]] * 4, np.uint8)
    d3 = np.array([[[2]]] * 3 + [[[9]]] * 2 + [[[1]]] * 3, np.uint8)
    v1_, v2_, v3_ = valid_path_rule(d1, d2, d3)
    sc = {c: np.log((d3 == c).sum() + 0.5) + np.log((d2 == ref2[c]).sum() + 0.5) + np.log((d1 == ref1[c]).sum() + 0.5)
          for c in range(1, NCLS[3] + 1)}
    best = max(range(1, NCLS[3] + 1), key=lambda c: (sc[c], -c))
    # a case where the rule and the plain L3 vote differ: permanently irrigated land (leaf 6) wins L3's vote, urban
    # fabric (leaf 1: L2 1, L1 1) every other level
    e3 = np.array([[[6]]] * 4 + [[[1]]] * 3 + [[[2]]], np.uint8)
    w1, w2, w3 = valid_path_rule(np.ones((8, 1, 1), np.uint8), np.ones((8, 1, 1), np.uint8), e3)
    t["valid_path_rule"] = bool(int(v3_[0, 0]) == best and valid3(v1_, v2_, v3_).all() and int(w3[0, 0]) == 1
                                and int(vote(e3, NCLS[3])[0, 0]) == 6 and ref2[1] == 1 and ref1[1] == 1)
    # --- the masking baseline on reBEN's tree (L1 2 holds leaves 5-15, not 1; L2 6 holds leaves 8-10, not 3): its
    # children, its ties, its fallback
    fb1 = np.array([0, 1, 6, 17, 25, 31], np.uint8)
    m1 = masking(np.array([[[6]], [[7]], [[7]], [[1]], [[1]], [[1]], [[1]], [[1]]], np.uint8), np.array([[2]], np.uint8),
                 1, fb1)
    m2 = masking(np.array([[[7]], [[6]], [[1]], [[1]], [[1]], [[1]], [[1]], [[1]]], np.uint8), np.array([[2]], np.uint8),
                 1, fb1)
    m3 = masking(np.array([[[1]]] * 8, np.uint8), np.array([[2]], np.uint8), 1, fb1)
    fb2 = np.zeros(NCLS[2] + 1, np.uint8)
    fb2[6] = 10
    m4 = masking(np.array([[[9]], [[8]], [[8]], [[3]], [[3]], [[3]], [[3]], [[3]]], np.uint8), np.array([[6]], np.uint8),
                 2, fb2)
    m5 = masking(np.array([[[3]]] * 8, np.uint8), np.array([[6]], np.uint8), 2, fb2)
    t["masking"] = bool(m1[0, 0] == 7 and m2[0, 0] == 6 and m3[0, 0] == 6 and m4[0, 0] == 8 and m5[0, 0] == 10
                        and ref1[6] == ref1[7] == 2 and ref1[1] != 2 and ref2[8] == ref2[9] == 6 and ref2[3] != 6)
    # --- the energy, entropy and AUC
    dirv = {1: np.array([1, 1, 2]), 2: np.array([1, 1, 4]), 3: np.array([1, 2, 6])}
    derv = {1: np.array([1, 2, 2]), 2: np.array([1, 1, 4]), 3: np.array([1, 2, 6])}
    chv = {1: np.array([1, 3, 3]), 2: np.array([1, 2, 5]), 3: np.array([1, 2, 7])}
    e = energy(dirv, derv, chv)
    # P-derive and P-chain agreeing against P-dir: two classes, energy 1 (5.5's mutation test found step 7's case lacked it)
    e_tie = energy({lv: np.array([1]) for lv in LEVELS}, {lv: np.array([2]) for lv in LEVELS},
                   {lv: np.array([2]) for lv in LEVELS})
    t["energy"] = bool(e[1].tolist() == [0, 2, 1] and e[2].tolist() == [0, 1, 1] and e[3].tolist() == [0, 0, 1]
                       and all(e_tie[lv].tolist() == [1] for lv in LEVELS))
    h = entropy(np.array([[[1]]] * 8 + [[[2]]] * 8, np.uint8), 9)
    t["entropy"] = bool(abs(float(h[0, 0]) - np.log(2)) < 1e-12)
    perfect = auc_hist(np.array([0, 0, 5.0]), np.array([4.0, 0, 0]))
    reverse = auc_hist(np.array([5.0, 0, 0]), np.array([0, 0, 4.0]))
    tied = auc_hist(np.array([0, 3.0, 0]), np.array([0, 7.0, 0]))
    sc_e, sc_o = rng.random(200), rng.random(300)
    ref = np.mean([(e_ > o) + 0.5 * (e_ == o) for e_ in hbin(sc_e) for o in hbin(sc_o)])
    hb = np.bincount(hbin(sc_e), minlength=12000)
    ho = np.bincount(hbin(sc_o), minlength=12000)
    t["auc"] = bool(perfect == 1.0 and reverse == 0.0 and tied == 0.5 and abs(auc_hist(hb, ho) - ref) < 1e-12)
    # --- mIoU equals eo/maps/scoring's
    import torch
    from eo.maps import scoring as SC
    keep = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9])                 # class 5 absent from both: GEO-Bench-2 weighs it 0
    gt = keep[rng.integers(0, 9, size=(4, 16, 16))]
    pr = keep[rng.integers(1, 9, size=(4, 16, 16))]
    conf = SC.Confusion(10, 0, "cpu")
    conf.update(torch.as_tensor(gt), torch.as_tensor(pr))
    m = gt > 0
    cm = np.bincount((gt[m] - 1) * 9 + (pr[m] - 1), minlength=81).reshape(9, 9)
    t["miou_matches_scoring"] = bool(abs(miou(cm) - conf.result()["mIoU"]) < 1e-12)
    # --- the bootstrap: reproducible, tile weights sum to S
    W1, W2 = boot_weights(N_TILES, 50), boot_weights(N_TILES, 50)
    t["bootstrap"] = bool(np.array_equal(W1, W2) and (W1.sum(1) == N_TILES).all())
    # --- the derangement: sigma and sigma^2 without fixed points; a 2-cycle refused
    try:
        check_derangement(np.array([1, 0, 3, 2]))
        refused = False
    except ValueError:
        refused = True
    sg = derangement(N_TEST, 0)
    t["derangement"] = bool(refused and (sg != np.arange(N_TEST)).all() and (sg[sg] != np.arange(N_TEST)).all()
                            and not np.array_equal(sg, derangement(N_TEST, 1)))
    # --- P3's verdict branches: each bar fails alone; the wording names it, and reBEN
    def p_(R=0.3, Rhi=0.6, jd_lo=0.01, cost=0.0, Rx=0.9, Rxhi=1.2):
        mi = {"chain": {lv: 0.5 + cost for lv in LEVELS}, "dir": {lv: 0.5 for lv in LEVELS},
              "derive": {lv: 0.49 for lv in LEVELS}}
        return {"name": "chain", "R": {"point": R, "ci": [R - 0.1, Rhi]}, "joint_diff": {"point": 0.02,
                "ci": [jd_lo, 0.03]}, "miou": mi, "R_cross": {"point": Rx, "ci": [Rx - 0.2, Rxhi]}}

    def run(**kw):
        per = {s: {"chain": bars(p_()), "rev": bars(p_())} for s in (42, 43)}
        if kw:
            per[43]["chain"] = bars(p_(**kw))
        return verdict(per, True)
    v_all = run()
    cases = {"1": run(R=0.7, Rhi=0.9), "1ci": run(R=0.4, Rhi=1.1), "2": run(jd_lo=-0.001), "3": run(cost=-0.011),
             "4": run(Rx=0.4, Rxhi=0.8)}
    words = {"1": "no more consistent at one sample", "1ci": "no more consistent at one sample",
             "2": "its votes are no more consistent", "3": "at a cost of", "4": "pairing them across samples keeps"}
    branch = {k_: bool(v_["s1"] is False and any(words[k_] in c_ for c_ in v_["clauses"])
                       and any("held on seed 42 only" in c_ for c_ in v_["clauses"])) for k_, v_ in cases.items()}
    edge = bars(p_(cost=-0.01))["3"] and bars(p_(R=0.5, Rhi=0.99))["1"]          # the bars' edges hold
    no_read = verdict({42: {"chain": bars(p_()), "rev": bars(p_())}}, False)
    t["verdict"] = bool(v_all["s1"] is True and all(branch.values()) and edge and no_read["reading"] is False)
    t["verdict_branches"] = branch
    t["verdict_names_reben"] = bool(all(v_["wording"].startswith("Chained consistency does not hold on reBEN: ")
                                        for v_ in cases.values()))
    t["R_no_shortfall_is_inf"] = bool(np.isinf(ratio_R(0.9, 0.95, 0.9)) and abs(ratio_R(0.9, 0.85, 0.8) - 0.5) < 1e-12)
    # --- 5.5's added code. The mIoU over the truth's classes, the absent classes written and each class's IoU, on a
    # hand case: class 3 is absent from the truth and written on one pixel of class 1
    cmw = np.array([[5, 1, 1], [2, 6, 0], [0, 0, 0]])
    iou1, iou2 = 5 / 9, 6 / 9
    t["miou_truth_classes"] = bool(abs(miou_truth(cmw) - (iou1 + iou2) / 2) < 1e-12
                                   and abs(miou(cmw) - (iou1 + iou2) / 3) < 1e-12
                                   and absent_written(cmw) == {"3": 1} and absent_written(cmw[:2, :2]) == {}
                                   and class_iou(cmw) == [iou1, iou2, 0.0]
                                   and class_iou(np.array([[5, 1, 0], [2, 6, 0], [0, 0, 0]]))[2] is None)
    # item 7: each leaf's BEN class (tree.json); a "none" leaf names nothing; one pixel adds a class
    of_leaf = leaf_ben(tree)
    named = [c for c in range(1, NCLS[3] + 1) if of_leaf[c] >= 0]
    a_leaf = named[0]
    b_leaf = next(c for c in named if of_leaf[c] != of_leaf[a_leaf])
    none_leaf = next(c for c in range(1, NCLS[3] + 1) if of_leaf[c] < 0)
    mp = np.full((3, 6, 6), a_leaf, np.uint8)
    mp[1, 2, 3] = b_leaf
    mp[2] = none_leaf
    want = np.zeros((3, N19), bool)
    want[0, of_leaf[a_leaf]] = want[1, of_leaf[a_leaf]] = want[1, of_leaf[b_leaf]] = True
    t["item7_sets"] = bool(np.array_equal(ben_sets(mp, of_leaf), want) and len(named) == 29)
    # its macro F1 equals eo/eval/ben's (a class with no support and no prediction counts 0)
    from eo.eval.ben import f1_macro_tm
    r7 = np.random.default_rng(3)
    yy, pp = r7.random((40, N19)) < 0.3, r7.random((40, N19)) < 0.3
    yy[:, 5] = pp[:, 5] = False
    st = item7_stat(pp, yy, np.repeat(np.arange(4), 10), 4, boot_weights(4, 20))
    ft = f1_macro_tm(yy, pp)
    t["item7_f1"] = bool(abs(st["macro_f1"]["point"] - ft["macro_f1"]) < 1e-12
                         and np.allclose(st["per_class_f1"], ft["per_class_f1"], rtol=0, atol=1e-12))
    # the truth's sets: CORINE codes through 5.1's T4 path; 999 (no CLC data) names nothing
    from eo.experiments.bigearthnet import benv2_design_refmaps as R
    lut = R.code_to_class()
    codes = np.full((1, NATIVE, NATIVE), 211, np.uint16)
    codes[0, :10, :10] = 312
    codes[0, 50, 50] = 999                                      # no CLC data: names nothing
    codes[0, 60, 60] = 311                                      # one pixel: names its class
    codes[0, 70, 70] = 131                                      # a code outside BEN-19: names nothing
    want_t = np.zeros((1, N19), bool)
    want_t[0, lut[211]] = want_t[0, lut[312]] = want_t[0, lut[311]] = True
    t["item7_truth_path"] = bool(np.array_equal(ben_truth_from_codes(codes), want_t) and lut[999] >= N19
                                 and lut[131] >= N19 and len({lut[211], lut[312], lut[311]}) == 3)
    # the subset read: Rows of the stored maps give the read of the same rows sliced by hand; rows moved by one differ
    views_p, tr_p, fl_p, maps_p, y_p = _planted_read(np.random.default_rng(11))
    fbt = {lv: np.asarray([0] + [tree["fallback"][f"L{lv}"][str(g)] for g in range(1, NCLS[lv] + 1)], np.uint8)
           for lv in (1, 2)}
    pos_p = np.arange(len(views_p))
    sel = np.array([0, 2, 3, 5, 6, 8, 9, 11])
    sub = read_rows(sel, {"m": maps_p}, tr_p, fl_p, views_p, pos_p, fbt, y_p, of_leaf, boot=200)
    trs, fls = ({lv: d[lv][sel] for lv in LEVELS} for d in (tr_p, fl_p))
    labs = trs[3] > 0
    scs, nms = scene_index(views_p, pos_p[sel])
    s0, s1_ = derangement(len(sel), 0), derangement(len(sel), 1)
    Ws = boot_weights(len(nms), 200)
    frs = floor_read(fls, trs, labs, scs, len(nms), s0, s1_, Ws)
    fcc = {"point": frs.pop("cc_point"), "reps": frs.pop("cc_reps")}
    mps = {p: {lv: np.ascontiguousarray(mm[sel]) for lv, mm in d.items()} for p, d in maps_p.items()}
    hand = read_model(mps, trs, labs, scs, len(nms), s0, s1_, fls, fbt, Ws, fcc, ben={"y": y_p[sel], "of_leaf": of_leaf})
    js = lambda d: json.dumps(d, sort_keys=True, default=str)                    # noqa: E731
    moved = read_rows((sel + 1) % len(views_p), {"m": maps_p}, tr_p, fl_p, views_p, pos_p, fbt, y_p, of_leaf, boot=200)
    t["subset_read"] = bool(js(sub["models"]["m"]) == js(hand) and js(sub["floor"]) == js(frs)
                            and js(moved["models"]["m"]) != js(hand) and sub["crops"] == len(sel))
    p3 = {"when": now(), "code_sha256": code_sha(), "tests": t}
    p3["ok"] = bool(all(v_ is True for k_, v_ in t.items() if k_ != "verdict_branches"))
    dump(OUT / "gate" / "P3.json", p3)
    # --- P4: 4.6's controls on a planted truth (floor_read's own code)
    N4, H4, S4 = 40, 64, 4
    tr = dict(zip(LEVELS, _random_paths(rng, (N4, H4, H4))))
    lab4 = rng.random((N4, H4, H4)) < 0.9
    for lv in LEVELS:
        tr[lv][~lab4] = 0
    scene4 = np.repeat(np.arange(S4), N4 // S4)
    fl = {lv: np.where(lab4, tr[lv], rng.integers(1, NCLS[lv] + 1, size=lab4.shape)).astype(np.uint8)
          for lv in LEVELS}
    W4 = boot_weights(S4, 100)
    fr = floor_read(fl, tr, lab4, scene4, S4, derangement(N4, 0), derangement(N4, 1), W4)
    ctl = fr["controls"]
    # a planted floor with L2 off its tree on half the pixels must read v near 0.5 in floor_read's own measure
    fl2 = {lv: fl[lv].copy() for lv in LEVELS}
    half = rng.random(lab4.shape) < 0.5
    fl2[2] = np.where(half, fl2[2] % NCLS[2] + 1, fl2[2]).astype(np.uint8)
    fr2 = floor_read(fl2, tr, lab4, scene4, S4, derangement(N4, 0), derangement(N4, 1), W4)
    p4 = {"when": now(), "code_sha256": code_sha(), "truth_v": ctl["truth_v"], "planted_v": ctl["planted_v"],
          "floor_v_true_floor": fr["v"]["point"], "floor_v_half_off_tree": fr2["v"]["point"],
          "floor_sigma1_cc": ctl["floor_sigma1_cc"], "two_cycle_refused": refused}
    p4["ok"] = bool(ctl["truth_v_is_1"] and ctl["planted_ok"] and fr["v"]["point"] == 1.0
                    and abs(fr2["v"]["point"] - 0.5) < 0.01 and refused)
    dump(OUT / "gate" / "P4.json", p4)
    print(json.dumps({"P3": p3["ok"], "tests": t, "P4": p4}, default=str))
    return 0 if p3["ok"] and p4["ok"] else 1


# ================================================================================================== GPU subcommands
def device(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1:
        raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=...)")
    gpu = torch.cuda.get_device_name(0)
    if not a.expect_gpu or a.expect_gpu not in gpu:
        raise SystemExit(f"CUDA sees {gpu!r}, expected {a.expect_gpu!r}")
    return "cuda", gpu


def cmd_gen(a) -> int:
    import torch
    from eo.data import reben_dataset as RD
    from eo.eval import seg as SG
    from eo.generate.uncached import for_decoding
    for name in CPU_GATES:
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed ({OUT}/gate/{name}.json)")
    dev, gpu = device(a)
    if a.precision == "bf16" and "A100" not in gpu:
        raise SystemExit("bf16 generation runs on an A100 only (C1.5's protocol)")
    fmt, writes, true = PATHS[a.path]
    unit = base_dir(a.smoke) / "gen" / a.model / a.path
    unit.mkdir(parents=True, exist_ok=True)
    model, ck = load_model(a.model, a.ckpt, a.init_from)
    wsha = sha256(weight_file(ck))
    g1 = json.loads((OUT / "gate" / "G1.json").read_text())["models"][a.model]
    if a.ckpt is None and wsha != g1["weights_sha256"]:
        raise SystemExit(f"{ck}: weights differ from gate G1's")
    model = for_decoding(model.float()).to(dev).eval()
    autocast = None if a.precision == "fp32" else torch.bfloat16
    ds = reben_test_ds()
    views = ds.views.view.values[positions(a.smoke)]
    slot = (ds.map_off, ds.map_size)
    levels = RD.levels_of(fmt)
    sp = {lv: ds.step_positions(fmt=fmt, block=levels.index(lv)).to(dev) for lv in writes}
    meta_f = unit / "metadata.json"
    meta = {"model": a.model, "path": a.path, "format": fmt, "writes": list(writes), "given_true": list(true),
            "ckpt": str(ck), "weights_sha256": wsha, "precision": a.precision, "gpu": gpu, "batch": a.batch,
            "k": K, "chunk": CHUNK, "temperature": 1.0, "smoke": a.smoke, "n_views": len(views),
            "seed_rule": "((PATH_ID * 10 + level) * 10000 + chunk) * 100 + micro_batch",
            "code_sha256": code_sha(), "fork_commit": fork_commit()}
    if meta_f.exists():
        old = json.loads(meta_f.read_text())
        for key in ("weights_sha256", "precision", "batch", "n_views", "gpu", "code_sha256"):
            if old.get(key) != meta[key]:
                raise SystemExit(f"{unit}: resuming with {key} {meta[key]!r}, the unit was started with {old.get(key)!r}")
        meta = old
    else:
        # gate G2: A2's cache check at this precision on 16 prompts of each written level (true codes as the given
        # levels), every code in the slot; its control, positions one off, must fail
        cache = {}
        for lv in writes:
            idx = list(views[:16])
            pr = [ds.prompt(int(v), fmt=fmt, given={l: np.asarray(ds.maps[l][int(v)])
                                                     for l in tuple(true) + tuple(writes[:writes.index(lv)])})
                  for v in idx]
            ids = torch.stack([p[0] for p in pr]).to(dev)
            pos = torch.stack([p[1] for p in pr]).to(dev)
            chk = SG.cache_check(model, ids, pos, slot, n_steps=4, autocast=autocast, step_positions=sp[lv])
            ctl = SG.cache_check(model, ids, pos, slot, n_steps=4, autocast=autocast, step_positions=sp[lv],
                                 cache_offset=1)
            ratio = ctl["max_abs_logit_diff"] / max(chk["max_abs_logit_diff"], 1e-30)
            good = bool((chk["within"] or ratio >= 1000.0) and chk["codes_in_slot"] and not ctl["within"])
            cache[str(lv)] = {"check": chk, "control": ctl, "control_ratio": ratio, "ok": good}
            print(f"G2 {a.model} {a.path} L{lv}: diff {chk['max_abs_logit_diff']:.2e} (tol {chk['tol']:.2e}), "
                  f"control {ctl['max_abs_logit_diff']:.3f}: {'pass' if good else 'FAIL'}", flush=True)
            if not good:
                dump(meta_f, dict(meta, cache_gate=cache, cache_ok=False))
                raise SystemExit("gate G2 (cache) failed")
        meta.update({"cache_gate": cache, "cache_ok": True, "started": now()})
        dump(meta_f, meta)
    t0, made, stopped = time.time(), 0, False
    n_chunks = (len(views) + CHUNK - 1) // CHUNK
    for ci in range(n_chunks):
        f = unit / f"chunk_{ci:04d}.npz"
        if f.exists():
            continue
        vs = [int(v) for v in views[ci * CHUNK:(ci + 1) * CHUNK]]
        R = len(vs) * K
        codes, mass = {}, {}
        for lv in writes:
            earlier = writes[:writes.index(lv)]
            ids, pos = [], []
            for r in range(R):
                v, j = vs[r // K], r % K
                if j and not earlier:                            # the same prompt for every draw of a view
                    ids.append(ids[-1])
                    pos.append(pos[-1])
                    continue
                given = {l: np.asarray(ds.maps[l][v]) for l in true}
                given.update({l: codes[l][r] for l in earlier})
                p_ids, p_pos = ds.prompt(v, fmt=fmt, given=given)
                ids.append(p_ids)
                pos.append(p_pos)
            ids_t, pos_t = torch.stack(ids), torch.stack(pos)
            out_c = np.zeros((R, G), np.int64)
            out_m = np.zeros(R, np.float32)
            for mb, r0 in enumerate(range(0, R, a.batch)):
                seed = ((PATH_ID[a.path] * 10 + lv) * 10_000 + ci) * 100 + mb
                c, m = SG.generate(model, ids_t[r0:r0 + a.batch].to(dev), pos_t[r0:r0 + a.batch].to(dev), slot, G,
                                   greedy=False, temperature=1.0, seed=seed, autocast=autocast,
                                   step_positions=sp[lv])
                out_c[r0:r0 + a.batch] = c.cpu().numpy()
                out_m[r0:r0 + a.batch] = m.float().cpu().numpy()
            if (out_c < 0).any() or (out_c >= ds.map_size).any():
                raise SystemExit(f"chunk {ci} L{lv}: a code outside the slot")
            codes[lv], mass[lv] = out_c, out_m
        arrs = {"views": np.asarray(vs, np.int64)}
        for lv in writes:
            arrs[f"L{lv}"] = codes[lv].reshape(len(vs), K, G).astype(np.uint16)
            arrs[f"mass_L{lv}"] = mass[lv].reshape(len(vs), K)
        tmp = unit / f"chunk_{ci:04d}.tmp.npz"
        np.savez(tmp, **arrs)
        tmp.replace(f)
        made += len(vs) * K * len(writes)
        el = time.time() - t0
        print(f"{a.model} {a.path}: chunk {ci + 1}/{n_chunks}, {made} maps in {el:.0f} s ({el / made:.3f} s a map)",
              flush=True)
        if a.max_minutes and el > 60 * a.max_minutes and ci + 1 < n_chunks:
            stopped = True                                       # leave the card; the queue resumes the unit
            break
    done = all((unit / f"chunk_{ci:04d}.npz").exists() for ci in range(n_chunks))
    el = time.time() - t0
    meta.update({"complete": done, "finished": now() if done else None, "seconds_last_process": el,
                 "maps_last_process": made, "seconds_per_map_last_process": el / made if made else None})
    dump(meta_f, meta)
    return 0 if done else (75 if stopped else 1)


def cmd_decode(a) -> int:
    """(a2seg) Codes -> uint8 class maps at the native 120 x 120 by 5.2's M5 path (reben_root.decode_native, the level's
    palette from reben_root.assign); `--model floor` decodes the stored true tokens and runs gate G3: (a) val's stored
    tokens on this card against 5.2's M5 ceiling, (b) test's floor; each with the next patch's labels as its control."""
    import pandas as pd
    import torch
    import reben_root as RR
    import reben_tree as T
    from eo.maps import frozen
    from eo.maps import scoring as SC
    dev, gpu = device(a)
    tok = frozen.load(RR.ARM, "cuda")
    tree = load_tree()
    asg = {lv: RR.assign(tree, f"L{lv}") for lv in LEVELS}
    views = test_views()
    pos = positions(a.smoke, views)
    bd = base_dir(a.smoke)
    t0 = time.time()

    def decode_all(codes: np.ndarray, lv: int) -> np.ndarray:
        codes = np.asarray(codes)
        flat = codes.reshape(-1, G)
        out = np.zeros((len(flat), NATIVE, NATIVE), np.uint8)
        for s in range(0, len(flat), 64):                    # 64 maps at a time, as 5.2's M5
            out[s:s + 64] = RR.decode_native(tok, flat[s:s + 64], asg[lv]).to(torch.uint8).cpu().numpy()
        if out.min() < 1 or out.max() > NCLS[lv]:
            raise SystemExit(f"L{lv}: decoded classes outside 1..{NCLS[lv]}")
        return out.reshape(codes.shape[:-1] + (NATIVE, NATIVE))

    rec = {"when": now(), "gpu": gpu, "tokenizer": frozen.record(RR.ARM), "code_sha256": code_sha(),
           "reben_root_sha256": sha256(Path(RR.__file__)), "assignment": {str(lv): list(asg[lv]) for lv in LEVELS},
           "smoke": a.smoke}
    if a.model == "floor":
        md = bd / "maps" / "floor"
        md.mkdir(parents=True, exist_ok=True)
        truth = {lv: np.load(OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in LEVELS}
        m5 = json.loads((RR.REPORT / "gate_gpu.json").read_text())
        allv = pd.read_parquet(TOK / "views.parquet")
        val = allv[allv.split == "val"].sort_values("view").reset_index(drop=True)
        g3 = {}
        for lv in LEVELS:
            tokens = np.load(TOK / f"MAP_{RR.ARM}_L{lv}" / "tokens.npy", mmap_mode="r")

            def score(lab_, pred):
                conf = SC.Confusion(NCLS[lv] + 1, 0, "cpu")
                conf.update(torch.as_tensor(np.asarray(lab_).astype(np.int64)), torch.as_tensor(pred.astype(np.int64)))
                return conf.result()
            vlab = T.load("val", f"L{lv}")[val.pos.to_numpy()]
            vpred = decode_all(tokens[val.view.to_numpy()], lv)
            ra, rac = score(vlab, vpred), score(np.roll(vlab, 1, axis=0), vpred)
            want = m5["M5"][f"L{lv}"]["ceiling"]
            maps = decode_all(tokens[views.view.values[pos]], lv)
            np.save(md / f"L{lv}.npy", maps)
            tl = np.asarray(truth[lv][pos])
            rb, rbc = score(tl, maps), score(np.roll(tl, 1, axis=0), maps)
            fl12 = RR.FLOORS[f"L{lv}"]
            g3[str(lv)] = {
                "a_val": {"miou": ra["mIoU"], "m5_titan_v": want, "diff": ra["mIoU"] - want,
                          "control_next_patch": rac["mIoU"],
                          "ok": bool(abs(ra["mIoU"] - want) <= 0.001 and rac["mIoU"] < 0.5)},
                "b_test_floor": {"miou": rb["mIoU"], "per_class": rb["iou_per_class"][1:],
                                 "pixel_acc": rb.get("pixel_acc"), "control_next_patch": rbc["mIoU"],
                                 "floor_1_2": fl12, "meets_1_2_floor": bool(a.smoke or rb["mIoU"] >= fl12),
                                 "ok": bool(rbc["mIoU"] < 0.5)}}
            print(f"G3 L{lv}: (a) val {ra['mIoU']:.6f} vs M5's {want:.6f}, control {rac['mIoU']:.3f}; "
                  f"(b) test's floor {rb['mIoU']:.6f}, control {rbc['mIoU']:.3f}", flush=True)
        rec.update({"levels": g3, "m5_record": str(RR.REPORT / "gate_gpu.json"), "seconds": time.time() - t0})
        rec["ok"] = all(v["a_val"]["ok"] and v["b_test_floor"]["ok"] and v["b_test_floor"]["meets_1_2_floor"]
                        for v in g3.values())
        dump(bd / "gate" / "G3.json", rec)
        return 0 if rec["ok"] else 1
    md = bd / "maps" / a.model
    md.mkdir(parents=True, exist_ok=True)
    paths = [a.path] if a.path else list(PATHS)
    for path in paths:
        unit = bd / "gen" / a.model / path
        meta = json.loads((unit / "metadata.json").read_text())
        if not (meta.get("complete") and meta.get("cache_ok")):
            raise SystemExit(f"{unit}: not complete, or its cache gate did not pass")
        chunks = sorted(unit.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
        vs = np.concatenate([np.load(c)["views"] for c in chunks])
        if not np.array_equal(vs, views.view.values[pos]):
            raise SystemExit(f"{unit}: the chunks' views are not the read's patches in order")
        for lv in PATHS[path][1]:
            f = md / f"{path}_L{lv}.npy"
            mm = np.lib.format.open_memmap(f.with_suffix(".tmp.npy"), "w+", np.uint8, (len(vs), K, NATIVE, NATIVE))
            at = 0
            for c in chunks:
                z = np.load(c)[f"L{lv}"]
                mm[at:at + len(z)] = decode_all(z, lv)
                at += len(z)
            mm.flush()
            del mm
            f.with_suffix(".tmp.npy").replace(f)
            print(f"{a.model} {path} L{lv}: decoded {len(vs) * K} maps ({time.time() - t0:.0f} s)", flush=True)
        rec.setdefault("paths", {})[path] = {"gen_meta": {k: meta[k] for k in ("weights_sha256", "precision", "gpu",
                                                                              "batch", "code_sha256")}}
    rec["seconds"] = time.time() - t0
    dump(md / f"decode_{'_'.join(paths) if a.path else 'all'}.json", rec)
    return 0


# ================================================================================================== the read
class Rows:
    """A row subset of an (N, ...) array, read lazily: rows[i] is arr[idx[i]] (the read's subsets, without copying)."""

    def __init__(self, arr, idx):
        self.arr, self.idx = arr, np.asarray(idx, np.int64)
        self.shape = (len(self.idx),) + tuple(arr.shape[1:])

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        return self.arr[int(self.idx[i])]


def ben_truth_from_codes(codes: np.ndarray) -> np.ndarray:
    """(N, 120, 120) CORINE codes -> (N, 19) bool BEN-19 label sets by 5.1's T4 path (A4's D0.3): code_to_class, then
    labels_from_map at one pixel. Item 7's truth: computed inside the read, never stored."""
    import reben_tree as T
    from eo.experiments.bigearthnet import benv2_design_refmaps as R
    return R.labels_from_map(T.apply_lut(R.code_to_class().astype(np.uint8), np.asarray(codes)), 1)


def ben_truth(views, pos: np.ndarray) -> np.ndarray:
    import reben_tree as T
    codes = T.load("test", "codes", allow_test=True)
    return ben_truth_from_codes(codes[views.pos.to_numpy()[pos]])


def leaf_ben(tree: dict) -> np.ndarray:
    """(n3 + 1,) each leaf's BEN-19 class (tree.json's ben19), -1 for "none" and for index 0."""
    of_leaf = np.full(NCLS[3] + 1, -1, np.int64)
    for lf in tree["leaves"]:
        of_leaf[int(lf["index"])] = int(lf["ben19"])
    return of_leaf


def subsets_of(views, pos: np.ndarray, truth: dict) -> tuple:
    """The read's subsets beside (5.5), as masks over the read's patches, and the shares reported beside them:
    at3     at least 3 true L3 leaves (item 6)
    differ  the true token maps differ at both steps, L1 != L2 and L2 != L3 (read only on Enric's yes)"""
    n3 = np.array([len(np.unique(x[x > 0])) for x in truth[3]])
    tok = {lv: np.asarray(np.load(TOK / f"MAP_b4375_224_L{lv}" / "tokens.npy", mmap_mode="r")[views.view.values[pos]])
           for lv in LEVELS}
    e12, e23 = (tok[1] == tok[2]).all(1), (tok[2] == tok[3]).all(1)
    shares = {"leaves_ge2": float((n3 >= 2).mean()), "leaves_ge3": float((n3 >= 3).mean()),
              "same_L1_L2": float(e12.mean()), "same_L2_L3": float(e23.mean()), "same_all": float((e12 & e23).mean()),
              "differ_both": float((~e12 & ~e23).mean())}
    return {"at3": n3 >= 3, "differ": ~e12 & ~e23}, shares


def read_rows(sel, maps_all: dict, truth_all: dict, floor_all: dict, views, pos_all: np.ndarray, fallback: dict,
              y19: np.ndarray | None = None, of_leaf: np.ndarray | None = None, boot: int = BOOT) -> dict:
    """One read (4.17's, and 5.5's numbers beside) on the read's patches `sel` (positions in the read's order), with its
    own tiles, sigma (seeds 0 and 1), floor read and bootstrap. The full read is sel = all of them."""
    sel = np.asarray(sel, np.int64)
    pos = pos_all[sel]
    scene, names = scene_index(views, pos)
    S, N = len(names), len(sel)
    truth = {lv: np.asarray(truth_all[lv])[sel] for lv in LEVELS}
    lab = truth[3] > 0
    floor = {lv: np.asarray(floor_all[lv])[sel] for lv in LEVELS}
    sig0, sig1 = derangement(N, 0), derangement(N, 1)
    W = boot_weights(S, boot)
    fr = floor_read(floor, truth, lab, scene, S, sig0, sig1, W)
    floor_cc = {"point": fr.pop("cc_point"), "reps": fr.pop("cc_reps")}
    out = {"crops": int(N), "tiles": int(S), "floor": fr, "models": {}}
    if y19 is not None:
        out["item7_ceiling"] = item7_stat(ben_sets(truth[3], of_leaf), y19[sel], scene, S, W)
    for tag, maps in maps_all.items():
        mp = {p: {lv: Rows(mm, sel) for lv, mm in d.items()} for p, d in maps.items()}
        ben = None if y19 is None else {"y": y19[sel], "of_leaf": of_leaf}
        out["models"][tag] = read_model(mp, truth, lab, scene, S, sig0, sig1, floor, fallback, W, floor_cc, ben=ben)
    return out


def cmd_read(a) -> int:
    for name in CPU_GATES:
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed")
    if not gate_ok("G3", a.smoke):
        raise SystemExit("gate G3 (decoding) has not passed")
    for name in ("P3", "P4"):
        if json.loads((OUT / "gate" / f"{name}.json").read_text())["code_sha256"] != code_sha():
            raise SystemExit(f"gate {name} tested another version of this file: rerun selftest")
    bd = base_dir(a.smoke)
    views = test_views()
    pos = positions(a.smoke, views)
    truth = {lv: np.asarray(np.load(OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos]) for lv in LEVELS}
    floor = {lv: np.load(bd / "maps" / "floor" / f"L{lv}.npy") for lv in LEVELS}
    fb = json.loads((OUT / "labels" / "children.json").read_text())["fallback_child"]
    fallback = {int(k_): np.asarray(v_, np.uint8) for k_, v_ in fb.items()}
    of_leaf = leaf_ben(load_tree())
    y19 = ben_truth(views, pos)
    maps_all, metas_all = {}, {}
    for tag in a.models:
        md = bd / "maps" / tag
        need = [md / f"{p}_L{lv}.npy" for p in PATHS for lv in PATHS[p][1]]
        if not all(f.exists() for f in need):
            print(f"{tag}: not decoded, skipped", flush=True)
            continue
        metas = {p: json.loads((bd / "gen" / tag / p / "metadata.json").read_text()) for p in PATHS}
        if len({(m["precision"], m["gpu"]) for m in metas.values()}) != 1:
            raise SystemExit(f"{tag}: its paths were generated at different precisions or cards")
        maps_all[tag] = {p: {lv: np.load(md / f"{p}_L{lv}.npy", mmap_mode="r") for lv in PATHS[p][1]} for p in PATHS}
        metas_all[tag] = metas
    t0 = time.time()
    full = read_rows(np.arange(len(pos)), maps_all, truth, floor, views, pos, fallback, y19, of_leaf)
    res = {"when": now(), "code_sha256": code_sha(), "smoke": a.smoke, "crops": full["crops"], "tiles": full["tiles"],
           "boot": BOOT, "disclosure": DISCLOSURE, "floor": full["floor"], "item7_ceiling": full["item7_ceiling"],
           "models": full["models"], "seconds_full_read": time.time() - t0}
    for tag, metas in metas_all.items():
        res["models"][tag]["generation"] = {p: {k_: m[k_] for k_ in ("precision", "gpu", "weights_sha256", "batch",
                                                                     "code_sha256")} for p, m in metas.items()}
    masks, shares = subsets_of(views, pos, truth)
    res["shares_beside"] = shares

    def controls(r: dict) -> bool:
        return bool(r["floor"]["controls"]["ok"] and all(r["models"][t]["control_sigma1_dir"]["ok"] for t in r["models"]))

    def s1_verdict(r: dict, ok: bool) -> dict:
        deciding = [t for t in DECIDING if t in r["models"]]
        if len(deciding) == 2 and not a.smoke:
            per = {MODELS[t]["seed"]: {p: r["models"][t]["S1"][p]["bars"] for p in ("chain", "rev")} for t in deciding}
            return verdict(per, ok)
        return {"reading": False, "s1": None, "wording": "No verdict: " + ("the smoke is never read" if a.smoke else
                                                                           "both seeds of S are needed")}
    res["controls_ok"] = controls(res)
    res["verdict"] = s1_verdict(res, res["controls_ok"])
    res["subsets"] = {}
    for name in a.subsets:
        sel = np.flatnonzero(masks[name])
        if len(sel) < 3:
            res["subsets"][name] = {"crops": int(len(sel)), "skipped": "fewer than 3 patches"}
            continue
        t1 = time.time()
        sub = read_rows(sel, maps_all, truth, floor, views, pos, fallback, y19, of_leaf)
        sub["controls_ok"] = controls(sub)
        sub["verdict_beside"] = s1_verdict(sub, sub["controls_ok"])
        sub["seconds"] = time.time() - t1
        res["subsets"][name] = sub
    dump(bd / "read.json", res)
    write_md(bd / "read.md", res)
    print(res["verdict"]["wording"], flush=True)
    return 0


def write_md(path: Path, res: dict) -> None:
    def f(s, scale=1.0, d=3):
        return f"{s['point'] * scale:.{d}f} [{s['ci'][0] * scale:.{d}f}, {s['ci'][1] * scale:.{d}f}]"

    def s1_rows(models: dict) -> list:
        L_ = ["| model | path | R | joint cc - dir's | R cross | bars 1-4 | cost L1/L2/L3 (points) |",
              "|---|---|---|---|---|---|---|"]
        for tag, r in models.items():
            for name, p in r["S1"].items():
                b = p["bars"]
                flags = "".join("Y" if b[k_] else "n" for k_ in "1234")
                costs = " / ".join("%+.2f" % (100 * b["cost"][lv]) for lv in LEVELS)
                L_.append(f"| {tag} | {name} | {f(p['R'])} | {f(p['joint_diff'])} | {f(p['R_cross'])} | {flags} | "
                          f"{costs} |")
        return L_
    fl = res["floor"]
    L = [f"# Paper C, Step 5's 5.5: the read on reBEN{' (SMOKE: never read as a result)' if res['smoke'] else ''}", "",
         f"{res['when']}; code {res['code_sha256'][:12]}; {res['crops']} patches, {res['tiles']} tiles, "
         f"{res['boot']} bootstraps.", "",
         f"**Verdict (S1, the specialist's two seeds):** {res['verdict']['wording']}", "",
         f"Note: {res['disclosure']}.", "",
         f"Floor (true tokens decoded): v {f(fl['v'])}, c {f(fl['c'])}, cc {f(fl['cc'])}. Controls: "
         f"{json.dumps(fl['controls'])}", ""]
    for tag, r in res["models"].items():
        L += [f"## {tag}", "", "| decision | v | c | cc |", "|---|---|---|---|"]
        for name in ("dir", "chain", "rev"):
            for kind in ("one_sample", "joint_vote"):
                q = r[name][kind]
                L.append(f"| {name} {kind} | {f(q['v'])} | {f(q['c'])} | {f(q['cc'])} |")
            if "cross_one_sample" in r[name]:
                q = r[name]["cross_one_sample"]
                L.append(f"| {name} cross-paired | {f(q['v'])} | {f(q['c'])} | {f(q['cc'])} |")
        L += [""] + s1_rows({tag: r})
        L += ["", "| mIoU (x100) | L1 | L2 | L3 |", "|---|---|---|---|"]
        for name, q in r["miou"].items():
            L.append(f"| {name} | " + " | ".join(f(q[str(lv)], 100, 2) if str(lv) in q else "" for lv in LEVELS) + " |")
        L += ["", "| beside: mIoU over the truth's classes (x100) | L1 | L2 | L3 | absent classes written (pixels) |",
              "|---|---|---|---|---|"]
        for name, q in r["miou_truth_classes"].items():
            ab = "; ".join(f"L{lv} {r['absent_written'][name][str(lv)]}" for lv in LEVELS
                           if r["absent_written"][name][str(lv)])
            L.append(f"| {name} | " + " | ".join(f(q[str(lv)], 100, 2) for lv in LEVELS) + f" | {ab or '-'} |")
        L += ["", f"S2: oracle1 - masking {f(r['S2']['oracle1']['minus_masking'], 100, 2)} points "
                  f"(holds: {r['S2']['oracle1']['holds']}); oracle12 - masking "
                  f"{f(r['S2']['oracle12']['minus_masking'], 100, 2)}",
              f"S3: AUC energy {f(r['S3']['auc_energy'])} vs entropy {f(r['S3']['auc_entropy16'])}, diff "
              f"{f(r['S3']['diff'])} (holds: {r['S3']['holds']})",
              f"P-dir's invalid share at one sample: {r['yang2021_invalid_share_dir_one_sample']:.4f} "
              f"(Yang 2021: 0.073-0.095); sigma1 control cc {f(r['control_sigma1_dir']['cc'])}"]
        if "item7" in r:
            L.append("Item 7 (beside), each L3 decision's BEN-19 sets, macro F1 (x100): " + "; ".join(
                f"{n} {f(x['macro_f1'], 100, 2)} (exact sets {100 * x['exact_set']:.1f}%)" for n, x in r["item7"].items()))
        L.append("")
    L += ["## Beside, deciding nothing", "",
          "Shares of the read patches: " + ", ".join(f"{k_} {100 * v_:.1f}%" for k_, v_ in res["shares_beside"].items()),
          ""]
    if res.get("item7_ceiling"):
        c7 = res["item7_ceiling"]
        L += [f"Item 7's ceiling (the true L3 map through 5.1's grouping): macro F1 {f(c7['macro_f1'], 100, 2)}, exact "
              f"sets {100 * c7['exact_set']:.1f}%.", ""]
    for name, sub in res["subsets"].items():
        if "skipped" in sub:
            L += [f"### Subset {name}: skipped ({sub['crops']} patches)", ""]
            continue
        L += [f"### Subset {name}: {sub['crops']} patches, {sub['tiles']} tiles", "",
              f"Floor cc {f(sub['floor']['cc'])}; controls ok: {sub['controls_ok']}.", "",
              f"**S1 on this subset (beside, deciding nothing):** {sub['verdict_beside']['wording']}", ""]
        L += s1_rows(sub["models"]) + [""]
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("labels")
    sp.add_parser("layout")
    sp.add_parser("selftest")
    w = sp.add_parser("weights")
    w.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    g = sp.add_parser("gen")
    g.add_argument("--model", required=True, choices=list(MODELS))
    g.add_argument("--path", required=True, choices=list(PATHS))
    g.add_argument("--expect-gpu", required=True)
    g.add_argument("--precision", required=True, choices=("fp32", "bf16"))
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--max-minutes", type=float, default=0.0, help="leave after the chunk that passes it (exit 75)")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--ckpt")
    g.add_argument("--init-from")
    d = sp.add_parser("decode")
    d.add_argument("--model", required=True, choices=list(MODELS) + ["floor"])
    d.add_argument("--path", choices=list(PATHS))
    d.add_argument("--expect-gpu", required=True)
    d.add_argument("--smoke", action="store_true")
    r = sp.add_parser("read")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    r.add_argument("--subsets", nargs="*", default=["at3"], choices=("at3", "differ"),
                   help="beside, deciding nothing: at3 (item 6); differ only on Enric's yes (5.5's question)")
    a = ap.parse_args()
    return {"labels": cmd_labels, "layout": cmd_layout, "selftest": cmd_selftest, "weights": cmd_weights,
            "gen": cmd_gen, "decode": cmd_decode, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
