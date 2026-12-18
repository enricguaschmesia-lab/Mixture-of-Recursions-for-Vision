#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 6's 6.4 (MM-5B's accuracy): step 7's read of MM-5B's inference paths on the
5% root, for the specialist S' (S trained on the 5% root with the void rule, eo_seg/mm5b_s5) and S, on two crop sets.
A new version of step 7's consistency_step4.py (frozen at sha256 73a802ef in step7/code), which is left unchanged
(docs/plans/paper_c_mm5b_accuracy.md, 6.4's rules, 17 Dec 22:10).

What differs from step 7's file, and nothing else:
ROOT     the 5% root (/data/enric/data/mm5b_r5, holding mm5b/tok): HieraRS's crop rule (a crop kept at >= 5%
         labelled). Its test role is 3,389 crops at k = 0 over the 29 released val scenes; 1,953 of them are in_60,
         step 7's crops, in step 7's order.
CROPS    the read runs on two crop sets: all (3,389) and in_60 (1,953). Generation and decoding run once, on all; a
         crop set selects its rows. Both sets hold the 29 scenes in the same order, so the scene bootstrap (10,000,
         default_rng(0)) is one resampling for every model and both sets; on in_60 it is step 7's.
MODELS   s5_42, s5_43  S' at the save its run selected (its run folder's selected_checkpoint.txt, the weights checked
                       against selected_sha256.txt), LoRA as trained (build_finetuned)
         s42, s43      S at step 7's saves (5280, 6435)
         S' runs all seven paths; S runs P-dir's three (dir1-3): each level's mIoU, P-derive and the valid-path rule
         come from them. read_model reads a model with P-dir's paths alone (no S1, S2 or S3 then).
GAP      6.5's numbers, per crop set, decision (dir, derive, vpr) and level: each model's mIoU, the seed means of S'
         and of S, S' - S on the seed means with its paired 95% interval (one scene resampling), each class's IoU.
         On in_60, S's new numbers against step 7's intervals for S (a check of the new generation, statistical).
GATES    step 7's P1-P4 and G1-G3 on the new rows and models, and:
         P2' (labels)   the in_60 rows' truth crops equal step 7's labels/truth_L*.npy bit for bit; train's fallback
                        children equal step 7's; control: the rows shifted by one differ
         P5 (readcheck) this file's read of step 7's stored maps, labels and floor for S s42 (1,953 crops)
                        reproduces step 7's read.json (the floor and s42) number for number, and the P-dir-only read
                        reproduces its P-dir numbers; control: P-dir's L3 draws shifted by one crop change them
         G1             per model: a model is generated or read only once its own entry passed (S' after its runs)
         G3'            the floor's in_60 rows equal step 7's decoded floor bit for bit (the same card); control: the
                        rows shifted by one differ
         G4 (reproduce) this file run on lts4 by its site wrapper on the 60% root regenerates S s42's dir3 chunk 0
                        (A100, bf16, batch 256) equal to step 7's stored chunk bit for bit, codes and masses;
                        control: step 7's s43 chunk 0 (the same crops and seeds, the other weights) differs
STEP7    read only: step 7's labels, decoded floor, read.json and chunks (P2', P5, G3', G4, the check against step 7)

    mor    python consistency_step6_read.py labels                (CPU: the truth crops, gates P2 and P2')
    .venv  python consistency_step6_read.py layout                (CPU: gate P1)
    .venv  python consistency_step6_read.py selftest              (CPU: gates P3 and P4)
    .venv  python consistency_step6_read.py readcheck             (CPU: gate P5, about an hour)
    .venv  python consistency_step6_read.py weights [--models M]  (CPU: gate G1, per model)
    .venv  python consistency_step6_read.py gen --model M --path P --expect-gpu NAME --precision fp32|bf16 [--smoke]
    .venv  python consistency_step6_read.py reproduce --unit DIR  (CPU: gate G4, on the site run's unit)
    a2seg  python consistency_step6_read.py decode --model M|floor --expect-gpu NAME [--smoke]    (floor: G3, G3')
    .venv  python consistency_step6_read.py read --crops all|in_60 [--smoke]   (CPU; refuses unless every gate passed)
STEP6_READ_OUT moves the reports (tests, and the site wrapper's runs).

Step 7's description, unchanged in this version (only its rows and models differ):
PATHS    K = 8 draws at T = 1, sampled over the map slot only, KV-cached (eo/eval/seg.generate). Every prompt is
         MM5BDataset.prompt(view, fmt, given), the training sequence's own prefix, at step_positions(fmt, block).
  dir1 dir2 dir3   formats 1, 2, 3: each level from the input alone, in its own sequence
  chain            format 123: L1, then L2 with that L1 given, then L3 with both given (draw j's levels: one chain)
  rev              format 321: L3, then L2, then L1
  oracle1          format 13: L3 with the TRUE L1 tokens given
  oracle12         format 123: L3 with the true L1 and L2 tokens given
  P-derive and the valid-path rule are read off P-dir's draws: no generation.
DECODE   the frozen universal map tokenizer (arm b4375_224, which 1.2 loaded as `universal`), by mm5b_root.decode_chunk:
         uint8 class maps (crops, K, 224, 224) per path and level, and the floor (the stored true tokens), one card.
READ     on pixels labelled at all three levels, summed per scene; 10,000 bootstraps of the scenes (default_rng(0)),
         one resampling shared by every quantity. v = the valid-path rate, c its chance (crop i's L1, sigma(i)'s L2,
         sigma^2(i)'s L3; sigma one cycle over the crop set's crops, seed 0), cc = (v - c) / (1 - c).
  S1 (descriptive here: it decided on H-full only; each of P-chain and P-rev against P-dir, per seed):
    1 at one sample: R = (cc_floor - cc_path) / (cc_floor - cc_dir) <= 0.5 with its interval below 1
    2 at the joint vote: cc_path - cc_dir with its interval above 0
    3 no cost: each level's mIoU (per-level vote) >= the best of P-dir's and P-derive's - 1.0 point (point values)
    4 coupling: the cross-paired chain (draws j, j + 1, j + 2 by writing order) must NOT meet bar 1
  S2 (beside): P-oracle(L1)'s L3 mIoU >= the masking baseline's + 2.0 points, interval above 0.
  S3 (beside): the energy's AUC for P-dir's full-path errors >= the matched vote entropy's + 0.02, interval above 0.
GPU work: one process per model and path, resumable by chunk (32 crops x 8 draws); --max-minutes leaves the card after
the chunk that passes it (exit 75), so a queue can share the card.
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

import mm5b_checks as MC  # noqa: E402   (stdlib and numpy at import)

OUT = Path(os.environ.get("STEP6_READ_OUT", "/data/enric/reports/paper_c/consistency/step6/read"))
STEP7 = Path("/data/enric/reports/paper_c/consistency/step7")   # read only: step 7's records (P2', P5, G3', G4)
ROOT = Path("/data/enric/data/mm5b_r5")                 # holds mm5b/tok: the 5% root
TOK = ROOT / "mm5b" / "tok"
RUNS = Path("/data/enric/runs/pretrain")
K, CHUNK, SMOKE_EACH, BOOT, VOCAB, G = 8, 32, 16, 10_000, 85_680, 196
LEVELS = (1, 2, 3)
NCLS = {1: 4, 2: 9, 3: 18}
H_BIN = 1e-4                                            # S3's entropy bin, nats
EPS = 1e-12                                             # a bar's edge counts as met (rounding only)
NB_TOTAL = int(np.ceil((np.log(4) + np.log(9) + np.log(16)) / H_BIN)) + 2
NB_LEVEL = {lv: int(np.ceil(np.log(min(NCLS[lv], 2 * K)) / H_BIN)) + 2 for lv in LEVELS}

# The tree (the release's merges, mm5b_checks): parent lookups by L3 class, and L2 -> L1. Index 0 (unlabelled) -> 0.
P2 = np.zeros(19, np.uint8)
P1 = np.zeros(19, np.uint8)
for _c3, _c2 in MC.L3_TO_L2.items():
    P2[_c3] = _c2
for _c3, _c1 in MC.L3_TO_L1.items():
    P1[_c3] = _c1
P12 = np.zeros(10, np.uint8)
for _c3 in range(1, 19):
    assert P12[P2[_c3]] in (0, P1[_c3]), "the tree is not strict"
    P12[P2[_c3]] = P1[_c3]
PARENT = {1: P1, 2: P2}                                 # L3 class -> its level-k ancestor

BASE = RUNS / "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"       # N6's map base: S's and S''s start
S5_RUNS = {42: "a2_seg/mm5bs5_s42_20261217_2206", 43: "a2_seg/mm5bs5_s43_20261217_2206"}


def selected_save(run: Path):
    """S''s save: the one its run selected (the kit's selected_checkpoint.txt; None until the run is pulled)."""
    f = Path(run) / "selected_checkpoint.txt"
    return Path(run) / f.read_text().strip() if f.exists() else None


MODELS = {
    "s5_42": {"kind": "lora", "config": "eo_seg/mm5b_s5", "seed": 42, "run": RUNS / S5_RUNS[42], "init_from": BASE},
    "s5_43": {"kind": "lora", "config": "eo_seg/mm5b_s5", "seed": 43, "run": RUNS / S5_RUNS[43], "init_from": BASE},
    "s42": {"kind": "lora", "config": "eo_seg/mm5b_s", "seed": 42,
            "ckpt": RUNS / "a2_seg/mm5bs_s42_20261212_1020/checkpoint-5280", "init_from": BASE},
    "s43": {"kind": "lora", "config": "eo_seg/mm5b_s", "seed": 43,
            "ckpt": RUNS / "a2_seg/mm5bs_s43_20261212_1020/checkpoint-6435", "init_from": BASE},
}
for _t in ("s5_42", "s5_43"):
    MODELS[_t]["ckpt"] = selected_save(MODELS[_t]["run"])
SPRIME, SPEC = ("s5_42", "s5_43"), ("s42", "s43")
#: G1's control: another model's checkpoint, whose tensors must differ (S' against S at its seed: always on disk)
CONTROL_OF = {"s5_42": "s42", "s5_43": "s43", "s42": "s43", "s43": "s42"}
#: name -> (format, levels written in order, levels given TRUE)
PATHS = {
    "dir1": ("1", (1,), ()), "dir2": ("2", (2,), ()), "dir3": ("3", (3,), ()),
    "chain": ("123", (1, 2, 3), ()), "rev": ("321", (3, 2, 1), ()),
    "oracle1": ("13", (3,), (1,)), "oracle12": ("123", (3,), (1, 2)),
}
PATH_ID = {p: i + 1 for i, p in enumerate(PATHS)}
DIR_PATHS = ("dir1", "dir2", "dir3")
MODEL_PATHS = {"s5_42": tuple(PATHS), "s5_43": tuple(PATHS), "s42": DIR_PATHS, "s43": DIR_PATHS}
CROPS = ("all", "in_60")
GAP_NAMES = ("dir", "derive", "vpr")
#: HieraRS's published mIoU, L1 / L2 / L3 (the plan's Step 2), beside 6.5's numbers
HIERARS = {"flat DeepLabv3+": (82.1, 69.1, 59.0), "Swin-L with BHCCM": (84.4, 72.6, 64.6)}
CPU_GATES = ("P1", "P2", "P3", "P4")                    # G1 is per model: g1_ok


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


def g1_ok(tag: str) -> bool:
    """G1 per model: the model's own entry passed, tested by this version of the file."""
    f = OUT / "gate" / "G1.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())["models"].get(tag, {})
    return bool(r.get("ok")) and r.get("code_sha256") == code_sha()


def test_views():
    """The test role's views in view order (the order every array of this step follows). On the 5% root: 3,389 crops
    at k = 0 over the 29 released val scenes, 1,953 of them in_60. On the 60% root (G4's site run only): step 7's
    1,953, every one in_60."""
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet")
    v = v[v.split == "test"].sort_values("view").reset_index(drop=True)
    want = (3389, 1953)
    if "in_60" not in v.columns:                            # the 60% root
        v["in_60"] = True
        want = (1953, 1953)
    if ((len(v), int(v.in_60.sum())) != want or (v.k != 0).any() or v.scene.nunique() != 29
            or v[v.in_60].scene.nunique() != 29):
        raise RuntimeError(f"the test role is not {want[0]} crops ({want[1]} in_60) at k = 0 over 29 scenes: "
                           f"{len(v)}, {int(v.in_60.sum())}, {v.scene.nunique()}")
    return v


def smoke_positions(views, base: np.ndarray) -> np.ndarray:
    """The smoke's crops: the first 16 of each of the crop set's first two scenes, as positions in the full order."""
    sc = views.scene.to_numpy()[base]
    scenes = list(dict.fromkeys(sc.tolist()))[:2]
    return np.concatenate([base[sc == s][:SMOKE_EACH] for s in scenes])


def positions(smoke: bool, views=None, crops: str = "all") -> np.ndarray:
    """A crop set's positions in test_views()'s order: every crop (all) or the in_60 ones (step 7's, in its order).
    Generation and decoding run on all; a read selects its crop set's rows."""
    views = test_views() if views is None else views
    if crops not in CROPS:
        raise ValueError(f"crops is one of {CROPS}, not {crops!r}")
    base = np.arange(len(views)) if crops == "all" else np.flatnonzero(views.in_60.to_numpy())
    return smoke_positions(views, base) if smoke else base


class Rows:
    """A crop set's rows of a decoded (N, K, H, W) array: rows[i] is the array's row sel[i]."""

    def __init__(self, arr, sel):
        self.arr, self.sel = arr, np.asarray(sel, np.int64)
        self.shape = (len(self.sel),) + tuple(arr.shape[1:])

    def __len__(self) -> int:
        return len(self.sel)

    def __getitem__(self, i):
        return self.arr[self.sel[i]]


def scene_index(views, pos: np.ndarray) -> tuple:
    sc = views.scene.to_numpy()[pos]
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
    cnt = np.stack([((d3 == c) & child).sum(0) for c in range(19)])
    cnt[0] = -1
    out = cnt.argmax(0).astype(np.uint8)
    none = cnt[1:].max(0) == 0
    out[none] = fallback[given[none]]
    return out


def valid_path_rule(d1, d2, d3) -> tuple:
    """Per pixel, the tree path maximizing sum_k log(c_k + 0.5), c_k = P-dir's level-k draws equal to the path's class;
    ties to the lowest L3 class. Consistent by construction."""
    l1, l2, l3 = (np.log(counts(d, NCLS[lv]) + 0.5) for d, lv in ((d1, 1), (d2, 2), (d3, 3)))
    sc = np.stack([l3[c] + l2[P2[c]] + l1[P1[c]] for c in range(1, 19)])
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
            "wording": "Chained consistency does not hold on MM-5B: " + "; ".join(clauses)}


# ================================================================================================== the read of one model
def read_model(maps: dict, truth: dict, lab: np.ndarray, scene: np.ndarray, S: int, sig0: np.ndarray,
               sig1: np.ndarray, floor: dict, fallback: dict, W: np.ndarray, floor_cc: dict,
               keep: dict | None = None) -> dict:
    """maps[path][lv] (N, K, H, W) uint8 (memmaps or Rows); truth/floor[lv] (N, H, W); lab (N, H, W) bool. Returns
    every number of 4.17's read for one model. With P-dir's three paths alone: the numbers P-dir's draws give (P-dir's
    consistency, each level's mIoU of P-dir, P-derive and the valid-path rule), no S1, S2 or S3. `keep`, if given,
    receives the per-scene confusion matrices of dir, derive and vpr (6.5's paired read)."""
    N = lab.shape[0]
    full = all(p in maps for p in PATHS)
    if not full and not all(p in maps for p in DIR_PATHS):
        raise ValueError(f"read_model reads every path or P-dir's three, not {sorted(maps)}")
    lab_s = np.bincount(scene, weights=lab.reshape(N, -1).sum(1), minlength=S)
    draws = {"dir": {1: maps["dir1"][1], 2: maps["dir2"][2], 3: maps["dir3"][3]}}
    if full:
        draws.update({"chain": {lv: maps["chain"][lv] for lv in LEVELS}, "rev": {lv: maps["rev"][lv] for lv in LEVELS}})
    acc = {}

    def add(key, i, val, shape=()):
        if key not in acc:
            acc[key] = np.zeros((S,) + tuple(shape), np.float64)
        acc[key][scene[i]] += val

    # pass 1: the decisions of every crop (kept for the joint vote's chance pairing)
    dec = {}
    for name in draws:
        for kind in ("vote", "joint"):
            for lv in LEVELS:
                dec[(name, kind, lv)] = np.zeros(lab.shape, np.uint8)
    for lv in (1, 2):
        dec[("derive", "vote", lv)] = np.zeros(lab.shape, np.uint8)
    for key in (("oracle1", 3), ("oracle12", 3), ("mask1", 3), ("mask12", 3), ("vpr", 3)):
        if full or key[0] == "vpr":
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
        if full:
            dec[("oracle1", "vote", 3)][i] = vote(np.asarray(maps["oracle1"][3][i]), 18)
            dec[("oracle12", "vote", 3)][i] = vote(np.asarray(maps["oracle12"][3][i]), 18)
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
        for name in draws:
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
        for name in tuple(draws) + ("derive", "vpr"):
            dl = {lv: decision(name, lv)[i] for lv in LEVELS}
            for lv in LEVELS:
                n = NCLS[lv]
                cmv = np.bincount((truth[lv][i][m].astype(np.int64) - 1) * n + (dl[lv][m].astype(np.int64) - 1),
                                  minlength=n * n).reshape(n, n)
                add(f"cm_{name}_{lv}", i, cmv, (n, n))
            add(f"fv_{name}", i, ((dl[1] == truth[1][i]) & (dl[2] == truth[2][i]) & (dl[3] == truth[3][i]))[m].sum())
        if not full:
            continue
        for name in ("oracle1", "oracle12", "mask1", "mask12"):
            p = dec[(name, "vote", 3)][i]
            cmv = np.bincount((truth[3][i][m].astype(np.int64) - 1) * 18 + (p[m].astype(np.int64) - 1),
                              minlength=324).reshape(18, 18)
            add(f"cm_{name}_3", i, cmv, (18, 18))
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
    for name in draws:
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
    for name in tuple(draws) + ("derive", "vpr"):
        mi[name] = {lv: miou_stat(acc[f"cm_{name}_{lv}"], W) for lv in LEVELS}
        res.setdefault("miou", {})[name] = {str(lv): stat(*mi[name][lv]) for lv in LEVELS}
        res.setdefault("full_path_acc_vote", {})[name] = stat(*rate(acc[f"fv_{name}"], lab_s, W))
    if keep is not None:
        keep.update({f"{name}_{lv}": acc[f"cm_{name}_{lv}"].copy() for name in GAP_NAMES for lv in LEVELS})
    if not full:
        return res
    for name in ("oracle1", "oracle12", "mask1", "mask12"):
        mi[name] = {3: miou_stat(acc[f"cm_{name}_3"], W)}
        res["miou"][name] = {"3": stat(*mi[name][3])}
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
        t2p.ravel()[moved] = t2.ravel()[moved] % 9 + 1                    # another L2 class: never L3's parent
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
def cmd_labels(a) -> int:
    """(mor) The true L1-L3 of every read crop from the release's masks, gates P2 and P2', and train's most frequent
    child of each L1 and L2 class (the masking baseline's fallback)."""
    import pandas as pd
    views = test_views()
    out = OUT / "labels"
    out.mkdir(parents=True, exist_ok=True)
    N = len(views)
    truth = {lv: np.lib.format.open_memmap(out / f"truth_L{lv}.npy", "w+", np.uint8, (N, 224, 224)) for lv in LEVELS}
    for scene, g in views.groupby("scene", sort=False):
        masks = {lv: MC.read_mask(scene, f"L{lv}")[0] for lv in LEVELS}
        for i, y0, x0 in zip(g.index, g.y0, g.x0):
            for lv in LEVELS:
                truth[lv][i] = masks[lv][y0:y0 + 224, x0:x0 + 224]
    for lv in LEVELS:
        truth[lv].flush()
    lab = truth[3] > 0
    share = lab.reshape(N, -1).mean(1)
    d_share = float(np.abs(share - views.labelled.to_numpy()).max())
    ctl_share = float(np.abs(np.roll(share, 1) - views.labelled.to_numpy()).max())
    same_pixels = bool(((truth[1] > 0) == lab).all() and ((truth[2] > 0) == lab).all())
    tree = bool(valid3(truth[1][lab], truth[2][lab], truth[3][lab]).all())
    classes = {lv: sorted(np.unique(truth[lv][lab]).tolist()) for lv in LEVELS}
    # train's most frequent child of each class (all labelled pixels of the 86 training scenes)
    allv = pd.read_parquet(TOK / "views.parquet")
    train_scenes = sorted(allv[allv.split == "train"].scene.unique())
    n3 = np.zeros(19, np.int64)
    for sc in train_scenes:
        l3 = MC.read_mask(sc, "L3")[0]
        n3 += np.bincount(l3[l3 > 0].ravel(), minlength=19)[:19]
    fallback = {}
    for lv, n in ((1, 4), (2, 9)):
        fb = [0] * (n + 1)
        for g_ in range(1, n + 1):
            kids = [c for c in range(1, 19) if PARENT[lv][c] == g_]
            fb[g_] = int(max(kids, key=lambda c: (n3[c], -c)))
        fallback[str(lv)] = fb
    rec = {"when": now(), "code_sha256": code_sha(), "n_crops": N, "scenes": int(views.scene.nunique()),
           "labelled_share_max_diff": d_share, "share_ok": d_share <= 1e-6,
           "control_next_crop_max_diff": ctl_share, "control_fires": ctl_share > 1e-6,
           "levels_labelled_on_same_pixels": same_pixels, "tree_holds": tree, "classes_present": classes,
           "train_scenes": len(train_scenes), "train_L3_counts": n3.tolist(), "fallback_child": fallback,
           "truth_sha256": {lv: sha256(out / f"truth_L{lv}.npy") for lv in LEVELS}}
    rec["ok"] = bool(rec["share_ok"] and rec["control_fires"] and same_pixels and tree and len(train_scenes) == 86)
    # P2': the in_60 rows are step 7's crops in step 7's order: their truth equals step 7's bit for bit, and train's
    # fallback children equal step 7's. Control: the rows shifted by one differ.
    p60 = np.flatnonzero(views.in_60.to_numpy())
    eq, shifted = {}, {}
    for lv in LEVELS:
        s7 = np.load(STEP7 / "labels" / f"truth_L{lv}.npy", mmap_mode="r")
        eq[str(lv)] = bool(s7.shape == (len(p60), 224, 224) and np.array_equal(truth[lv][p60], s7))
        shifted[str(lv)] = bool(not np.array_equal(truth[lv][np.roll(p60, 1)], s7))
    fb7 = json.loads((STEP7 / "labels" / "children.json").read_text())["fallback_child"]
    rec["p2prime"] = {"in_60": int(len(p60)), "truth_equal_step7": eq, "control_shifted_differs": shifted,
                      "fallback_equal_step7": bool(fb7 == fallback)}
    rec["ok"] = bool(rec["ok"] and all(eq.values()) and all(shifted.values()) and fb7 == fallback)
    dump(out / "children.json", {"fallback_child": fallback, "train_L3_counts": n3.tolist()})
    dump(OUT / "gate" / "P2.json", rec)
    print(json.dumps({k: rec[k] for k in ("n_crops", "labelled_share_max_diff", "control_next_crop_max_diff",
                                          "levels_labelled_on_same_pixels", "tree_holds", "fallback_child",
                                          "p2prime", "ok")}))
    return 0 if rec["ok"] else 1


def mm5b_test_ds():
    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as MD
    lay = MV.for_total(VOCAB)
    spec = MD.MM5BSpec(split="test", root=ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix")
    ds = MD.MM5BDataset(spec, max_length=MD.length_of("123"), seed=42, allow_test=True)
    if not np.array_equal(ds.views.view.values, test_views().view.values):
        raise RuntimeError("the dataset's test views are not test_views()'s order")
    if not np.array_equal(ds.seq_order, np.arange(G)):
        raise RuntimeError("MM-5B's codes are not in raster order")
    return ds


def cmd_layout(a) -> int:
    """Gate P1: every path's prompts are the training sequence's own prefix."""
    import torch
    from eo.data import mm5b_dataset as MD
    ds = mm5b_test_ds()
    views = ds.views.view.values[:64]
    rng = np.random.default_rng(0)
    share = {}
    for name, fmt, s in MD.SLOTS:
        share[fmt] = share.get(fmt, 0) + float(s)
    rec = {"when": now(), "code_sha256": code_sha(), "paths": {}, "controls": {}}
    ok = True
    for path, (fmt, writes, true) in PATHS.items():
        levels = MD.levels_of(fmt)
        for step, lv in enumerate(writes):
            b = levels.index(lv)
            n = MD.BLOCK * (b + 1) + 1
            sp = ds.step_positions(fmt=fmt, block=b)
            bad = []
            for v in views:
                v = int(v)
                given = {l: np.asarray(ds.maps[l][v]) for l in true}
                for l in writes[:step]:
                    given[l] = rng.integers(0, ds.map_size, G)
                ids, pos = ds.prompt(v, fmt=fmt, given=given)
                seq = ds.sequence(v, fmt=fmt, given=given)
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
                          torch.equal(ids[:MD.BLOCK], ds._s2_chunk(int(ds.in_rows[v, 0]))),
                          torch.equal(sp, torch.arange(n, n + G))]
                for l, codes in given.items():
                    lo = MD.BLOCK * (levels.index(l) + 1)
                    checks += [int(ids[lo]) == ds.task_tokens[l],
                               torch.equal(ids[lo + 1: lo + 1 + G], torch.as_tensor(np.asarray(codes, np.int64)) +
                                           ds.map_off)]
                if not all(checks):
                    bad.append(v)
            rec["paths"][f"{path}_L{lv}"] = {"format": fmt, "block": b, "prompt_len": n, "views": len(views),
                                             "bad": bad[:5], "ok": not bad, "train_share": share.get(fmt, 0.0)}
            ok &= (not bad) and share.get(fmt, 0.0) > 0
    # controls: another view's true L1 in P-oracle(L1)'s block; L3's task token where L1's is expected
    v0, v1 = int(views[0]), int(views[1])
    ids, _ = ds.prompt(v0, fmt="13", given={1: np.asarray(ds.maps[1][v0])})
    lo = MD.BLOCK
    fires1 = not torch.equal(ids[lo + 1: lo + 1 + G], torch.as_tensor(np.asarray(ds.maps[1][v1], np.int64)) + ds.map_off)
    ids3, _ = ds.prompt(v0, fmt="3")
    fires2 = int(ids3[-1]) != ds.task_tokens[1]
    rec["controls"] = {"another_views_given_codes_fire": bool(fires1), "wrong_task_token_fires": bool(fires2)}
    rec["ok"] = bool(ok and fires1 and fires2)
    dump(OUT / "gate" / "P1.json", rec)
    print(json.dumps({"ok": rec["ok"], "controls": rec["controls"],
                      "paths": {k: (v["ok"], v["prompt_len"], round(v["train_share"], 4)) for k, v in rec["paths"].items()}}))
    return 0 if rec["ok"] else 1


def load_model(tag: str, ckpt: str | None = None, init_from: str | None = None):
    m = MODELS[tag]
    if not (ckpt or m["ckpt"]):
        raise SystemExit(f"{tag}: no save yet (its run is not pulled: {m.get('run')})")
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
    """Gate G1, per model: the model as built for generation holds exactly its checkpoint's tensors, another model's
    differ (CONTROL_OF), and S''s weights are the ones its run selected (selected_sha256.txt). Entries merge into
    G1.json: a model is generated or read only once its own entry passed, on this version of the file."""
    f = OUT / "gate" / "G1.json"
    rec = json.loads(f.read_text()) if f.exists() else {"models": {}}
    for tag in a.models:
        model, ck = load_model(tag)
        n, n_file, diff = state_equal(model, ck)
        _, _, diff_other = state_equal(model, MODELS[CONTROL_OF[tag]]["ckpt"])
        r = {"when": now(), "code_sha256": code_sha(), "ckpt": str(ck), "weights": str(weight_file(ck)),
             "weights_sha256": sha256(weight_file(ck)), "tensors_compared": n, "tensors_in_file": n_file,
             "unequal": diff[:5], "control_of": CONTROL_OF[tag], "control_other_unequal_tensors": len(diff_other)}
        r["ok"] = bool(n == n_file and not diff and len(diff_other) > 0)
        if "run" in MODELS[tag]:
            sel = (Path(MODELS[tag]["run"]) / "selected_sha256.txt").read_text().split()
            r["selected_sha256"] = sel
            r["selected_ok"] = bool(sel[0] == r["weights_sha256"] and
                                    sel[1] == f"{ck.name}/{weight_file(ck).name}")
            r["ok"] = bool(r["ok"] and r["selected_ok"])
        rec["models"][tag] = r
        print(tag, {k: r[k] for k in ("tensors_compared", "tensors_in_file", "unequal", "control_of",
                                      "control_other_unequal_tensors", "ok")}, flush=True)
        del model
    rec["when"] = now()
    rec["ok"] = bool(rec["models"] and all(r["ok"] for r in rec["models"].values()))
    rec["complete"] = bool(set(rec["models"]) == set(MODELS))
    dump(f, rec)
    return 0 if all(rec["models"][t]["ok"] for t in a.models) else 1


# ================================================================================================== selftest (P3, P4)
def _slow_valid_chance(a, b, c, lab, sig):
    """Reference, by loops: per draw j, valid and chance counts summed over crops (one scene)."""
    N, k = a.shape[:2]
    v = np.zeros(k)
    ch = np.zeros(k)
    for i in range(N):
        for j in range(k):
            for y, x in zip(*np.nonzero(lab[i])):
                p3 = int(c[i, j, y, x])
                v[j] += (MC.L3_TO_L2[p3] == b[i, j, y, x]) and (MC.L3_TO_L1[p3] == a[i, j, y, x])
                q3 = int(c[sig[sig[i]], j, y, x])
                ch[j] += (MC.L3_TO_L2[q3] == b[sig[i], j, y, x]) and (MC.L3_TO_L1[q3] == a[i, j, y, x])
    return v, ch


def _slow_joint(a, b, c):
    k = len(a)
    tup = [(int(a[j]), int(b[j]), int(c[j])) for j in range(k)]
    lvv = [sum(int(x[j] == x[jj]) for jj in range(k) for x in (a, b, c)) for j in range(k)]
    best = max(range(k), key=lambda j: (tup.count(tup[j]), lvv[j], -j))
    return tup[best]


def _random_paths(rng, shape):
    l3 = rng.integers(1, 19, size=shape).astype(np.uint8)
    return P1[l3], P2[l3], l3


def cmd_selftest(a) -> int:
    rng = np.random.default_rng(7)
    t = {}
    # --- v and chance against loops, on random draws (one scene)
    N, k, H = 5, K, 6
    l1, l2, l3 = _random_paths(rng, (N, k, H, H))
    noisy = rng.random((N, k, H, H)) < 0.3
    l2 = np.where(noisy, rng.integers(1, 10, size=l2.shape), l2).astype(np.uint8)
    lab = rng.random((N, H, H)) < 0.8
    sig = derangement(N, 0)
    v_ref, c_ref = _slow_valid_chance(l1, l2, l3, lab, sig)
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
    t["vote_ties_lower"] = bool(vote(x, 9)[0, 0] == 1)
    d1 = np.array([[[1]]] * 5 + [[[3]]] * 3, np.uint8)
    d2 = np.array([[[1]]] * 4 + [[[5]]] * 4, np.uint8)
    d3 = np.array([[[2]]] * 3 + [[[9]]] * 2 + [[[1]]] * 3, np.uint8)
    v1_, v2_, v3_ = valid_path_rule(d1, d2, d3)
    sc = {c: np.log((d3 == c).sum() + 0.5) + np.log((d2 == P2[c]).sum() + 0.5) + np.log((d1 == P1[c]).sum() + 0.5)
          for c in range(1, 19)}
    best = max(range(1, 19), key=lambda c: (sc[c], -c))
    # a case where the rule and the plain L3 vote differ: water wins L3's vote, vegetation every other level
    e3 = np.array([[[6]]] * 4 + [[[1]]] * 3 + [[[2]]], np.uint8)
    w1, w2, w3 = valid_path_rule(np.ones((8, 1, 1), np.uint8), np.ones((8, 1, 1), np.uint8), e3)
    t["valid_path_rule"] = bool(int(v3_[0, 0]) == best and valid3(v1_, v2_, v3_).all() and int(w3[0, 0]) == 1
                                and int(vote(e3, 18)[0, 0]) == 6)
    # --- the masking baseline: children, ties, the fallback
    fb1 = np.array([0, 2, 6, 10, 18], np.uint8)
    m1 = masking(np.array([[[6]], [[7]], [[7]], [[1]], [[1]], [[1]], [[1]], [[1]]], np.uint8), np.array([[2]], np.uint8),
                 1, fb1)
    m2 = masking(np.array([[[7]], [[6]], [[1]], [[1]], [[1]], [[1]], [[1]], [[1]]], np.uint8), np.array([[2]], np.uint8),
                 1, fb1)
    m3 = masking(np.array([[[1]]] * 8, np.uint8), np.array([[2]], np.uint8), 1, fb1)
    fb2 = np.zeros(10, np.uint8)
    fb2[4] = 7
    m4 = masking(np.array([[[9]], [[8]], [[8]], [[3]], [[3]], [[3]], [[3]], [[3]]], np.uint8), np.array([[4]], np.uint8),
                 2, fb2)
    t["masking"] = bool(m1[0, 0] == 7 and m2[0, 0] == 6 and m3[0, 0] == 6 and m4[0, 0] == 8)
    # --- the energy, entropy and AUC
    dirv = {1: np.array([1, 1, 2]), 2: np.array([1, 1, 4]), 3: np.array([1, 2, 6])}
    derv = {1: np.array([1, 2, 2]), 2: np.array([1, 1, 4]), 3: np.array([1, 2, 6])}
    chv = {1: np.array([1, 3, 3]), 2: np.array([1, 2, 5]), 3: np.array([1, 2, 7])}
    e = energy(dirv, derv, chv)
    t["energy"] = bool(e[1].tolist() == [0, 2, 1] and e[2].tolist() == [0, 1, 1] and e[3].tolist() == [0, 0, 1])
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
    # --- the bootstrap: reproducible, scene weights sum to S
    W1, W2 = boot_weights(29, 50), boot_weights(29, 50)
    t["bootstrap"] = bool(np.array_equal(W1, W2) and (W1.sum(1) == 29).all())
    # --- the derangement: sigma and sigma^2 without fixed points; a 2-cycle refused
    try:
        check_derangement(np.array([1, 0, 3, 2]))
        refused = False
    except ValueError:
        refused = True
    sg = derangement(1953, 0)
    t["derangement"] = bool(refused and (sg != np.arange(1953)).all() and (sg[sg] != np.arange(1953)).all()
                            and not np.array_equal(sg, derangement(1953, 1)))
    # --- P3's verdict branches: each bar fails alone; the wording names it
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
    t["R_no_shortfall_is_inf"] = bool(np.isinf(ratio_R(0.9, 0.95, 0.9)) and abs(ratio_R(0.9, 0.85, 0.8) - 0.5) < 1e-12)
    # --- 6.5's paired read (gap_read) against brute force: every model's mIoU, the seed means and S' - S with its
    # interval from replicates summed scene by scene; control: S' and S swapped flips every difference
    Sg, Bg = 5, 60
    Wg = boot_weights(Sg, Bg)
    cms_g = {tg: {f"{n}_{lv}": rng.integers(0, 50, size=(Sg, NCLS[lv], NCLS[lv])).astype(np.float64)
                  for n in GAP_NAMES for lv in LEVELS} for tg in SPRIME + SPEC}
    gr = gap_read(cms_g, Wg)
    ok_g = True
    for n in GAP_NAMES:
        for lv in LEVELS:
            kk = f"{n}_{lv}"
            pt = {tg: float(miou(cms_g[tg][kk].sum(0))) for tg in cms_g}
            rp = {tg: np.array([miou(sum(Wg[b, s_] * cms_g[tg][kk][s_] for s_ in range(Sg))) for b in range(Bg)])
                  for tg in cms_g}
            d_pt = (pt["s5_42"] + pt["s5_43"]) / 2 - (pt["s42"] + pt["s43"]) / 2
            d_rp = (rp["s5_42"] + rp["s5_43"]) / 2 - (rp["s42"] + rp["s43"]) / 2
            got = gr["sprime_minus_s"][n][str(lv)]
            ok_g &= bool(abs(got["point"] - d_pt) < 1e-12 and np.allclose(got["ci"], interval(d_rp), atol=1e-12, rtol=0))
            ok_g &= all(abs(gr["models"][tg][n][str(lv)]["point"] - pt[tg]) < 1e-12 for tg in cms_g)
            ok_g &= bool(abs(gr["means"]["sprime"][n][str(lv)]["point"] - (pt["s5_42"] + pt["s5_43"]) / 2) < 1e-12)
    sw = gap_read({"s5_42": cms_g["s42"], "s5_43": cms_g["s43"], "s42": cms_g["s5_42"], "s43": cms_g["s5_43"]}, Wg)
    flips = all(abs(sw["sprime_minus_s"][n][str(lv)]["point"] + gr["sprime_minus_s"][n][str(lv)]["point"]) < 1e-12
                for n in GAP_NAMES for lv in LEVELS)
    moved = any(abs(gr["sprime_minus_s"][n][str(lv)]["point"]) > 1e-6 for n in GAP_NAMES for lv in LEVELS)
    t["gap_read"] = bool(ok_g and flips and moved)
    ci_ = class_iou(np.array([[3, 1, 0], [0, 2, 0], [0, 0, 0]]))
    t["class_iou"] = bool(ci_[0] == 0.75 and abs(ci_[1] - 2 / 3) < 1e-15 and ci_[2] is None)
    # --- the check against step 7: step 7's own numbers read as within, every gap 0; one moved by +4 points flagged
    s7m = json.loads((STEP7 / "read.json").read_text())["models"]
    res7 = {"models": {tg: {"miou": {n: {str(lv): {"point": s7m[tg]["miou"][n][str(lv)]["point"]} for lv in LEVELS}
                                     for n in GAP_NAMES}} for tg in SPEC}}
    c_same = check_vs_step7(res7)
    res7["models"]["s42"]["miou"]["dir"]["3"]["point"] += 0.04
    c_moved = check_vs_step7(res7)
    t["check_vs_step7"] = bool(c_same["all_within"] and not c_same["any_over_1_5_points"]
                               and c_same["max_abs_diff_points"] == 0.0 and not c_moved["all_within"]
                               and c_moved["any_over_1_5_points"])
    # --- Rows: a crop set's rows of an array
    arr_ = rng.integers(0, 9, size=(7, 2, 3, 3))
    sel_ = np.array([5, 0, 3])
    rw = Rows(arr_, sel_)
    t["rows"] = bool(rw.shape == (3, 2, 3, 3) and len(rw) == 3 and all(np.array_equal(rw[i], arr_[sel_[i]]) for i in range(3)))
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
    fl2[2] = np.where(half, fl2[2] % 9 + 1, fl2[2]).astype(np.uint8)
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
    from eo.data import mm5b_dataset as MD
    from eo.eval import seg as SG
    from eo.generate.uncached import for_decoding
    for name in CPU_GATES:
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed ({OUT}/gate/{name}.json)")
    if not g1_ok(a.model):
        raise SystemExit(f"gate G1 has not passed for {a.model} on this file ({OUT}/gate/G1.json)")
    if a.path not in MODEL_PATHS[a.model]:
        raise SystemExit(f"{a.model} runs {MODEL_PATHS[a.model]} only (6.4's rules)")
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
    ds = mm5b_test_ds()
    views = ds.views.view.values[positions(a.smoke)]
    slot = (ds.map_off, ds.map_size)
    levels = MD.levels_of(fmt)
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
    """(a2seg) Codes -> uint8 class maps through the frozen map tokenizer (mm5b_root.decode_chunk); `--model floor`
    decodes the stored true tokens and runs gate G3."""
    import torch
    import mm5b_root as MR
    from eo.maps import frozen
    from eo.maps import scoring as SC
    dev, gpu = device(a)
    tok = frozen.load(MR.ARM_12, "cuda")
    rule = tok.frozen["rule"]
    asg = {lv: MC.palette_assign(f"L{lv}") for lv in LEVELS}
    views = test_views()
    pos = positions(a.smoke, views)
    bd = base_dir(a.smoke)
    t0 = time.time()

    def decode_all(codes: np.ndarray, lv: int) -> np.ndarray:
        flat = np.asarray(codes).reshape(-1, G)
        out = np.zeros((len(flat), 224, 224), np.uint8)
        for s in range(0, len(flat), 32):
            out[s:s + 32] = MR.decode_chunk(tok, flat[s:s + 32], asg[lv], rule).to(torch.uint8).cpu().numpy()
        if out.min() < 1 or out.max() > NCLS[lv]:
            raise SystemExit(f"L{lv}: decoded classes outside 1..{NCLS[lv]}")
        return out.reshape(codes.shape[:-1] + (224, 224))

    rec = {"when": now(), "gpu": gpu, "tokenizer": frozen.record(MR.ARM_12), "code_sha256": code_sha(),
           "smoke": a.smoke}
    if a.model == "floor":
        md = bd / "maps" / "floor"
        md.mkdir(parents=True, exist_ok=True)
        truth = {lv: np.load(OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in LEVELS}
        ceil = json.loads(Path("/data/enric/reports/paper_c/mm5b/ceiling.json").read_text())
        g3 = {}
        r60 = np.flatnonzero(views.in_60.to_numpy()[pos])     # the in_60 rows among the decoded ones
        for lv in LEVELS:
            codes = np.load(TOK / f"MAP_b4375_224_L{lv}" / "tokens.npy", mmap_mode="r")[views.view.values[pos]]
            maps = decode_all(np.asarray(codes), lv)
            np.save(md / f"L{lv}.npy", maps)

            def score(pred, rows):
                conf = SC.Confusion(NCLS[lv] + 1, 0, "cpu")
                conf.update(torch.as_tensor(np.asarray(truth[lv][pos[rows]]).astype(np.int64)),
                            torch.as_tensor(pred[rows].astype(np.int64)))
                return conf.result()["mIoU"]
            # 1.2's ceiling was read on step 7's crops: compare on the in_60 rows; the floor on all is descriptive
            mi, ctl = score(maps, r60), score(np.roll(maps, 1, axis=0), r60)
            mi_all = score(maps, np.arange(len(pos)))
            want = ceil["levels"][f"L{lv}"]["universal"]["ceiling"]
            g3[str(lv)] = {"miou": mi, "miou_all": mi_all, "ceiling_1_2_titan_v": want, "diff": mi - want,
                           "control_next_crop": ctl, "ok": bool((a.smoke or abs(mi - want) <= 0.001) and ctl < 0.5)}
            if not a.smoke:
                # G3': the in_60 rows equal step 7's decoded floor bit for bit (decoded on the same card)
                s7 = np.load(STEP7 / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")
                same = bool(s7.shape == (len(r60), 224, 224) and np.array_equal(maps[r60], s7))
                shifted = bool(not np.array_equal(maps[np.roll(r60, 1)], s7))
                g3[str(lv)].update({"g3prime_equal_step7_floor": same, "g3prime_control_shifted_differs": shifted})
                g3[str(lv)]["ok"] = bool(g3[str(lv)]["ok"] and same and shifted)
            print(f"G3 L{lv}: mIoU {mi:.6f} vs 1.2's {want:.6f}, control {ctl:.3f}; all crops {mi_all:.6f}; "
                  f"G3' {g3[str(lv)].get('g3prime_equal_step7_floor')}", flush=True)
        g7 = json.loads((STEP7 / "gate" / "G3.json").read_text())
        rec.update({"levels": g3, "seconds": time.time() - t0, "step7_floor_gpu": g7.get("gpu")})
        rec["ok"] = bool(all(v["ok"] for v in g3.values()) and (a.smoke or g7.get("gpu") == gpu))
        dump(bd / "gate" / "G3.json", rec)
        return 0 if rec["ok"] else 1
    md = bd / "maps" / a.model
    md.mkdir(parents=True, exist_ok=True)
    if a.path and a.path not in MODEL_PATHS[a.model]:
        raise SystemExit(f"{a.model} runs {MODEL_PATHS[a.model]} only (6.4's rules)")
    paths = [a.path] if a.path else list(MODEL_PATHS[a.model])
    for path in paths:
        unit = bd / "gen" / a.model / path
        meta = json.loads((unit / "metadata.json").read_text())
        if not (meta.get("complete") and meta.get("cache_ok")):
            raise SystemExit(f"{unit}: not complete, or its cache gate did not pass")
        chunks = sorted(unit.glob("chunk_[0-9][0-9][0-9][0-9].npz"))
        vs = np.concatenate([np.load(c)["views"] for c in chunks])
        if not np.array_equal(vs, views.view.values[pos]):
            raise SystemExit(f"{unit}: the chunks' views are not the read's crops in order")
        for lv in PATHS[path][1]:
            f = md / f"{path}_L{lv}.npy"
            mm = np.lib.format.open_memmap(f.with_suffix(".tmp.npy"), "w+", np.uint8, (len(vs), K, 224, 224))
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
def class_iou(cm: np.ndarray) -> list:
    """Each class's IoU over a pooled (n, n) confusion matrix (rows the target); None where the class is absent from
    both the target and the decision."""
    cm = np.asarray(cm, np.float64)
    tp = np.diagonal(cm)
    den = cm.sum(0) + cm.sum(1) - tp
    return [float(t / d) if d > 0 else None for t, d in zip(tp, den)]


def gap_read(cms: dict, W: np.ndarray) -> dict:
    """6.5's numbers on one crop set: each model's mIoU per decision and level, the seed means of S' and of S, S' - S
    on the seed means with its 95% interval (paired: every model's replicates use the one resampling W), each class's
    IoU (pooled; seed means) and each class's labelled pixels."""
    out = {"hierars_published": {k: list(v) for k, v in HIERARS.items()}, "models": {}, "means": {},
           "sprime_minus_s": {}, "class_iou": {}, "class_pixels": {}}
    reps = {}
    for tag, keep in cms.items():
        for name in GAP_NAMES:
            for lv in LEVELS:
                cm = keep[f"{name}_{lv}"]
                p, r = miou_stat(cm, W)
                reps[(tag, name, lv)] = (p, r)
                out["models"].setdefault(tag, {}).setdefault(name, {})[str(lv)] = stat(p, r)
                out["class_iou"].setdefault(tag, {}).setdefault(name, {})[str(lv)] = class_iou(cm.sum(0))
                out["class_pixels"][str(lv)] = cm.sum(0).sum(1).tolist()
    for grp, tags in (("sprime", SPRIME), ("s", SPEC)):
        if not all(t in cms for t in tags):
            continue
        for name in GAP_NAMES:
            for lv in LEVELS:
                p = float(np.mean([reps[(t, name, lv)][0] for t in tags]))
                r = np.mean([reps[(t, name, lv)][1] for t in tags], 0)
                reps[(grp, name, lv)] = (p, r)
                out["means"].setdefault(grp, {}).setdefault(name, {})[str(lv)] = stat(p, r)
                per = [out["class_iou"][t][name][str(lv)] for t in tags]
                out["class_iou"].setdefault(grp, {}).setdefault(name, {})[str(lv)] = [
                    None if any(x[c] is None for x in per) else float(np.mean([x[c] for x in per]))
                    for c in range(NCLS[lv])]
    if all(t in cms for t in SPRIME + SPEC):
        for name in GAP_NAMES:
            for lv in LEVELS:
                p = reps[("sprime", name, lv)][0] - reps[("s", name, lv)][0]
                r = reps[("sprime", name, lv)][1] - reps[("s", name, lv)][1]
                out["sprime_minus_s"].setdefault(name, {})[str(lv)] = stat(p, r)
    return out


def check_vs_step7(res: dict) -> dict:
    """On in_60: S's numbers from the new generation against step 7's for S (the same model and crops, other draws).
    A statistical check of the new version: within step 7's interval, and never more than 1.5 points away (6.4's
    rules: a larger gap is reported and explained before 6.5 is written)."""
    s7 = json.loads((STEP7 / "read.json").read_text())["models"]
    per = {}
    for tag in SPEC:
        if tag not in res["models"]:
            continue
        for name in GAP_NAMES:
            for lv in LEVELS:
                new = res["models"][tag]["miou"][name][str(lv)]["point"]
                old = s7[tag]["miou"][name][str(lv)]
                d = 100.0 * (new - old["point"])
                per.setdefault(tag, {}).setdefault(name, {})[str(lv)] = {
                    "new": new, "step7": old["point"], "step7_ci": old["ci"], "diff_points": d,
                    "within_step7_ci": bool(old["ci"][0] <= new <= old["ci"][1]), "over_1_5_points": bool(abs(d) > 1.5)}
    cells = [c for t in per.values() for n in t.values() for c in n.values()]
    return {"per": per, "all_within": bool(cells and all(c["within_step7_ci"] for c in cells)),
            "any_over_1_5_points": bool(any(c["over_1_5_points"] for c in cells)),
            "max_abs_diff_points": max((abs(c["diff_points"]) for c in cells), default=None)}


def cmd_read(a) -> int:
    for name in CPU_GATES:
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed")
    if not gate_ok("G3", a.smoke):
        raise SystemExit("gate G3 (decoding) has not passed")
    later = () if a.smoke else ("P5", "G4")
    for name in later:
        if not gate_ok(name):
            raise SystemExit(f"gate {name} has not passed")
    for name in ("P3", "P4") + later:
        if json.loads((OUT / "gate" / f"{name}.json").read_text())["code_sha256"] != code_sha():
            raise SystemExit(f"gate {name} tested another version of this file: rerun it")
    if a.smoke and a.crops != "all":
        raise SystemExit("the smoke reads the crop set all only (its in_60 crops were not all generated)")
    for tag in a.models:
        if not g1_ok(tag):
            raise SystemExit(f"gate G1 has not passed for {tag} on this file")
    bd = base_dir(a.smoke)
    views = test_views()
    gen_pos = positions(a.smoke, views)                 # the generated and decoded rows (the crop set all)
    pos = positions(a.smoke, views, a.crops)            # this crop set's rows
    rows = np.searchsorted(gen_pos, pos)                # their places among the decoded rows
    if not (np.all(rows < len(gen_pos)) and np.array_equal(gen_pos[np.minimum(rows, len(gen_pos) - 1)], pos)):
        raise SystemExit("a crop of this crop set was not generated")
    scene, names = scene_index(views, pos)
    if not a.smoke and names != scene_index(views, gen_pos)[1]:
        raise SystemExit("the crop sets order the scenes differently: the bootstrap would not be one resampling")
    S, N = len(names), len(pos)
    truth = {lv: np.asarray(np.load(OUT / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[pos]) for lv in LEVELS}
    lab = truth[3] > 0
    floor = {lv: np.asarray(np.load(bd / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")[rows]) for lv in LEVELS}
    fb = json.loads((OUT / "labels" / "children.json").read_text())["fallback_child"]
    fallback = {int(k_): np.asarray(v_, np.uint8) for k_, v_ in fb.items()}
    sig0, sig1 = derangement(N, 0), derangement(N, 1)
    W = boot_weights(S)
    fr = floor_read(floor, truth, lab, scene, S, sig0, sig1, W)
    floor_cc = {"point": fr.pop("cc_point"), "reps": fr.pop("cc_reps")}
    res = {"when": now(), "code_sha256": code_sha(), "smoke": a.smoke, "crop_set": a.crops, "crops": N, "scenes": S,
           "scene_order": names, "boot": BOOT, "floor": fr, "models": {}}
    cms = {}
    for tag in a.models:
        md = bd / "maps" / tag
        paths = MODEL_PATHS[tag]
        need = [md / f"{p}_L{lv}.npy" for p in paths for lv in PATHS[p][1]]
        if not all(f.exists() for f in need):
            print(f"{tag}: not decoded, skipped", flush=True)
            continue
        maps = {p: {lv: Rows(np.load(md / f"{p}_L{lv}.npy", mmap_mode="r"), rows) for lv in PATHS[p][1]}
                for p in paths}
        metas = {p: json.loads((bd / "gen" / tag / p / "metadata.json").read_text()) for p in paths}
        if len({(m["precision"], m["gpu"]) for m in metas.values()}) != 1:
            raise SystemExit(f"{tag}: its paths were generated at different precisions or cards")
        g1w = json.loads((OUT / "gate" / "G1.json").read_text())["models"][tag]["weights_sha256"]
        if any(m["weights_sha256"] != g1w for m in metas.values()):
            raise SystemExit(f"{tag}: a path was generated from weights other than gate G1's")
        t0 = time.time()
        keep = {}
        r = read_model(maps, truth, lab, scene, S, sig0, sig1, floor, fallback, W, floor_cc, keep)
        r["generation"] = {p: {k_: m[k_] for k_ in ("precision", "gpu", "weights_sha256", "batch", "code_sha256")}
                           for p, m in metas.items()}
        r["paths"] = list(paths)
        r["seconds"] = time.time() - t0
        res["models"][tag] = r
        cms[tag] = keep
        print(f"{tag}: read in {r['seconds']:.0f} s", flush=True)
    res["controls_ok"] = bool(fr["controls"]["ok"] and
                              all(res["models"][t]["control_sigma1_dir"]["ok"] for t in res["models"]))
    sp = [t for t in SPRIME if t in res["models"]]
    if len(sp) == 2:
        per = {MODELS[t]["seed"]: {p: res["models"][t]["S1"][p]["bars"] for p in ("chain", "rev")} for t in sp}
        res["s1_descriptive_sprime"] = verdict(per, res["controls_ok"])
    if not a.smoke:
        res["gap"] = gap_read(cms, W)
        if a.crops == "in_60":
            res["check_vs_step7"] = check_vs_step7(res)
    tag_ = f"{a.crops}" + (f"_{'_'.join(a.models)}" if set(a.models) != set(MODELS) else "")
    dump(bd / f"read_{tag_}.json", res)
    np.savez(bd / f"read_{tag_}_cms.npz", W_sha256=np.array(hashlib.sha256(W.tobytes()).hexdigest()),
             **{f"{t}__{k}": v for t, keep in cms.items() for k, v in keep.items()})
    write_md(bd / f"read_{tag_}.md", res)
    print(f"read: {bd / f'read_{tag_}.md'}", flush=True)
    return 0


def cmd_readcheck(a) -> int:
    """Gate P5 (CPU): this file's read on step 7's own inputs (S s42's stored maps of its 1,953 crops, step 7's
    labels, decoded floor and fallback children; the in_60 rows' scene order, sigma and bootstrap) reproduces step 7's
    read.json, the floor and s42, number for number; the P-dir-only read reproduces its P-dir numbers. Control: P-dir's
    L3 draws shifted by one crop change them."""
    s7 = json.loads((STEP7 / "read.json").read_text())
    views = test_views()
    pos = positions(False, views, "in_60")
    scene, names = scene_index(views, pos)
    S, N = len(names), len(pos)
    truth = {lv: np.asarray(np.load(STEP7 / "labels" / f"truth_L{lv}.npy", mmap_mode="r")) for lv in LEVELS}
    lab = truth[3] > 0
    floor = {lv: np.asarray(np.load(STEP7 / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")) for lv in LEVELS}
    fb = json.loads((STEP7 / "labels" / "children.json").read_text())["fallback_child"]
    fallback = {int(k_): np.asarray(v_, np.uint8) for k_, v_ in fb.items()}
    sig0, sig1 = derangement(N, 0), derangement(N, 1)
    W = boot_weights(S)
    t0 = time.time()
    fr = floor_read(floor, truth, lab, scene, S, sig0, sig1, W)
    floor_cc = {"point": fr.pop("cc_point"), "reps": fr.pop("cc_reps")}
    md = STEP7 / "maps" / "s42"
    every = np.arange(N)
    maps = {p: {lv: Rows(np.load(md / f"{p}_L{lv}.npy", mmap_mode="r"), every) for lv in PATHS[p][1]} for p in PATHS}

    def js(x):
        return json.loads(json.dumps(x, default=str))

    def diffs(a_, b_, at=""):
        """Every leaf where a_ and b_ differ, with the largest numeric gap."""
        out = []
        if isinstance(a_, dict) and isinstance(b_, dict):
            for k_ in sorted(set(a_) | set(b_)):
                out += diffs(a_.get(k_), b_.get(k_), f"{at}/{k_}")
        elif isinstance(a_, list) and isinstance(b_, list) and len(a_) == len(b_):
            for i_, (x, y) in enumerate(zip(a_, b_)):
                out += diffs(x, y, f"{at}[{i_}]")
        elif a_ != b_:
            gap = abs(a_ - b_) if isinstance(a_, (int, float)) and isinstance(b_, (int, float)) else None
            out.append((at, gap))
        return out
    full = js(read_model(maps, truth, lab, scene, S, sig0, sig1, floor, fallback, W, floor_cc))
    t_full = time.time() - t0
    want = {k_: v_ for k_, v_ in s7["models"]["s42"].items() if k_ not in ("generation", "seconds")}
    d_full, d_floor = diffs(full, want), diffs(js(fr), s7["floor"])
    dmaps = {p: maps[p] for p in DIR_PATHS}
    dir_only = js(read_model(dmaps, truth, lab, scene, S, sig0, sig1, floor, fallback, W, floor_cc))
    dir_keys = ("lab_pixels", "dir", "control_sigma1_dir", "yang2021_invalid_share_dir_one_sample")
    want_dir = {k_: want[k_] for k_ in dir_keys}
    want_dir["miou"] = {n: want["miou"][n] for n in GAP_NAMES}
    want_dir["full_path_acc_vote"] = {n: want["full_path_acc_vote"][n] for n in GAP_NAMES}
    d_dir = diffs(dir_only, want_dir)
    shifted = dict(dmaps)
    shifted["dir3"] = {3: Rows(np.load(md / "dir3_L3.npy", mmap_mode="r"), np.roll(every, 1))}
    ctl = js(read_model(shifted, truth, lab, scene, S, sig0, sig1, floor, fallback, W, floor_cc))
    d_ctl = diffs({n: ctl["miou"][n]["3"] for n in ("dir", "vpr")}, {n: want["miou"][n]["3"] for n in ("dir", "vpr")})
    rec = {"when": now(), "code_sha256": code_sha(), "crops": N, "scenes": S, "scene_order_step7": names,
           "floor_differs_at": d_floor[:10], "s42_differs_at": d_full[:10], "dir_only_differs_at": d_dir[:10],
           "control_shifted_dir3_differs_at": d_ctl[:10], "seconds_full": t_full, "seconds": time.time() - t0}
    rec["ok"] = bool(not d_floor and not d_full and not d_dir and len(d_ctl) > 0)
    dump(OUT / "gate" / "P5.json", rec)
    print(json.dumps({k_: rec[k_] for k_ in ("floor_differs_at", "s42_differs_at", "dir_only_differs_at",
                                            "control_shifted_dir3_differs_at", "ok")}, default=str), flush=True)
    return 0 if rec["ok"] else 1


def cmd_reproduce(a) -> int:
    """Gate G4 (CPU): the site run of this file on the 60% root regenerated S s42's dir3 chunk 0 (A100, bf16, batch
    256); it must equal step 7's stored chunk bit for bit, codes and masses, from the same weights and settings.
    Control: step 7's s43 chunk 0 (the same crops and seeds, the other seed's weights) differs from it."""
    unit = Path(a.unit)
    new = np.load(unit / "chunk_0000.npz")
    old = np.load(STEP7 / "gen" / "s42" / "dir3" / "chunk_0000.npz")
    other = np.load(STEP7 / "gen" / "s43" / "dir3" / "chunk_0000.npz")
    m_new = json.loads((unit / "metadata.json").read_text())
    m_old = json.loads((STEP7 / "gen" / "s42" / "dir3" / "metadata.json").read_text())
    same = {k_: bool(np.array_equal(new[k_], old[k_])) for k_ in old.files}
    settings = ("model", "path", "format", "writes", "given_true", "weights_sha256", "precision", "gpu", "batch", "k",
                "chunk", "temperature", "n_views", "seed_rule")
    meta_same = {k_: m_new.get(k_) == m_old.get(k_) for k_ in settings}
    ctl = {"same_views": bool(np.array_equal(other["views"], old["views"])),
           "codes_differ": bool(not np.array_equal(other["L3"], new["L3"]))}
    rec = {"when": now(), "code_sha256": code_sha(), "unit": str(unit), "files": sorted(new.files),
           "equal_step7": same, "settings_equal": meta_same, "gpu": m_new.get("gpu"),
           "site_code_sha256": m_new.get("code_sha256"), "site_fork_commit": m_new.get("fork_commit"),
           "cache_ok": m_new.get("cache_ok"), "control_s43": ctl}
    rec["ok"] = bool(sorted(new.files) == sorted(old.files) and all(same.values()) and all(meta_same.values())
                     and m_new.get("code_sha256") == code_sha() and m_new.get("cache_ok") is True
                     and ctl["same_views"] and ctl["codes_differ"])
    dump(OUT / "gate" / "G4.json", rec)
    print(json.dumps(rec, default=str), flush=True)
    return 0 if rec["ok"] else 1


def write_md(path: Path, res: dict) -> None:
    def f(s, scale=1.0, d=3):
        return f"{s['point'] * scale:.{d}f} [{s['ci'][0] * scale:.{d}f}, {s['ci'][1] * scale:.{d}f}]"

    def pts(x):
        return "" if x is None else f"{100 * x:.1f}"
    fl = res["floor"]
    L = [f"# Paper C, Step 6's read (6.4): the crop set {res['crop_set']}"
         f"{' (SMOKE: never read as a result)' if res['smoke'] else ''}", "",
         f"{res['when']}; code {res['code_sha256'][:12]}; {res['crops']} crops, {res['scenes']} scenes, "
         f"{res['boot']} bootstraps; controls ok: {res['controls_ok']}.", "",
         f"Floor (true tokens decoded): v {f(fl['v'])}, c {f(fl['c'])}, cc {f(fl['cc'])}. Controls: "
         f"{json.dumps(fl['controls'])}", ""]
    g = res.get("gap")
    if g:
        L += ["## 6.5's numbers: mIoU (x100), each model, the seed means, S' - S on the seed means (paired 95% "
              "interval)", "", "| decision | level | S' s42 | S' s43 | S s42 | S s43 | S' mean | S mean | S' - S |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name in GAP_NAMES:
            for lv in LEVELS:
                cells = [f(g["models"][t][name][str(lv)], 100, 2) if t in g["models"] else "" for t in SPRIME + SPEC]
                cells += [f(g["means"][grp][name][str(lv)], 100, 2) if grp in g["means"] else ""
                          for grp in ("sprime", "s")]
                cells.append(f(g["sprime_minus_s"][name][str(lv)], 100, 2) if name in g["sprime_minus_s"] else "")
                L.append(f"| {name} | L{lv} | " + " | ".join(cells) + " |")
        L += ["", "HieraRS, published (L1 / L2 / L3): " +
              "; ".join(f"{k_} {v_[0]} / {v_[1]} / {v_[2]}" for k_, v_ in g["hierars_published"].items()), ""]
        for lv in LEVELS:
            L += [f"### Each class's IoU (x100), P-dir, L{lv}", "",
                  "| class | labelled pixels | S' mean | S mean | S' - S |", "|---|---|---|---|---|"]
            for c in range(NCLS[lv]):
                sp_ = g["class_iou"].get("sprime", {}).get("dir", {}).get(str(lv))
                s_ = g["class_iou"].get("s", {}).get("dir", {}).get(str(lv))
                a_, b_ = (sp_[c] if sp_ else None), (s_[c] if s_ else None)
                d_ = "" if a_ is None or b_ is None else f"{100 * (a_ - b_):+.1f}"
                L.append(f"| {c + 1} {MC.NAMES[f'L{lv}'][c]} | {int(g['class_pixels'][str(lv)][c]):,} | {pts(a_)} | "
                         f"{pts(b_)} | {d_} |")
            L.append("")
    cv = res.get("check_vs_step7")
    if cv:
        L += ["## S on step 7's crops: the new generation against step 7's (points)", "",
              f"All within step 7's intervals: {cv['all_within']}; any more than 1.5 points away: "
              f"{cv['any_over_1_5_points']}; the largest gap {cv['max_abs_diff_points']:.2f}.", "",
              "| model | decision | level | new | step 7 [interval] | new - step 7 |", "|---|---|---|---|---|---|"]
        for tag, t_ in cv["per"].items():
            for name, n_ in t_.items():
                for lv, c_ in n_.items():
                    L.append(f"| {tag} | {name} | L{lv} | {100 * c_['new']:.2f} | {100 * c_['step7']:.2f} "
                             f"[{100 * c_['step7_ci'][0]:.2f}, {100 * c_['step7_ci'][1]:.2f}] | "
                             f"{c_['diff_points']:+.2f} |")
        L.append("")
    for tag, r in res["models"].items():
        L += [f"## {tag} (paths: {', '.join(r['paths'])})", "", "| decision | v | c | cc |", "|---|---|---|---|"]
        for name in ("dir", "chain", "rev"):
            if name not in r:
                continue
            for kind in ("one_sample", "joint_vote"):
                q = r[name][kind]
                L.append(f"| {name} {kind} | {f(q['v'])} | {f(q['c'])} | {f(q['cc'])} |")
            if "cross_one_sample" in r[name]:
                q = r[name]["cross_one_sample"]
                L.append(f"| {name} cross-paired | {f(q['v'])} | {f(q['c'])} | {f(q['cc'])} |")
        if "S1" in r:
            L += ["", "| path | R | joint cc - dir's | R cross | bars 1-4 | cost L1/L2/L3 (points) |",
                  "|---|---|---|---|---|---|"]
            for name, p in r["S1"].items():
                b = p["bars"]
                flags = "".join("Y" if b[k] else "n" for k in "1234")
                costs = " / ".join("%+.2f" % (100 * b["cost"][lv]) for lv in LEVELS)
                L.append(f"| {name} | {f(p['R'])} | {f(p['joint_diff'])} | {f(p['R_cross'])} | {flags} | {costs} |")
        L += ["", "| mIoU (x100) | L1 | L2 | L3 |", "|---|---|---|---|"]
        for name, q in r["miou"].items():
            L.append(f"| {name} | " + " | ".join(f(q[str(lv)], 100, 2) if str(lv) in q else "" for lv in LEVELS) + " |")
        L.append("")
        if "S2" in r:
            L += [f"S2: oracle1 - masking {f(r['S2']['oracle1']['minus_masking'], 100, 2)} points "
                  f"(holds: {r['S2']['oracle1']['holds']}); oracle12 - masking "
                  f"{f(r['S2']['oracle12']['minus_masking'], 100, 2)}",
                  f"S3: AUC energy {f(r['S3']['auc_energy'])} vs entropy {f(r['S3']['auc_entropy16'])}, diff "
                  f"{f(r['S3']['diff'])} (holds: {r['S3']['holds']})"]
        L += [f"P-dir's invalid share at one sample: {r['yang2021_invalid_share_dir_one_sample']:.4f} "
              f"(Yang 2021: 0.073-0.095); sigma1 control cc {f(r['control_sigma1_dir']['cc'])}", ""]
    if "s1_descriptive_sprime" in res:
        L += [f"**S1 on S', descriptive (it decided on H-full only):** {res['s1_descriptive_sprime']['wording']}", ""]
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("labels")
    sp.add_parser("layout")
    sp.add_parser("selftest")
    sp.add_parser("readcheck")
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
    rp = sp.add_parser("reproduce")
    rp.add_argument("--unit", required=True, help="the site run's regenerated unit (gen/s42/dir3), pulled")
    d = sp.add_parser("decode")
    d.add_argument("--model", required=True, choices=list(MODELS) + ["floor"])
    d.add_argument("--path", choices=list(PATHS))
    d.add_argument("--expect-gpu", required=True)
    d.add_argument("--smoke", action="store_true")
    r = sp.add_parser("read")
    r.add_argument("--crops", required=True, choices=CROPS)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    a = ap.parse_args()
    return {"labels": cmd_labels, "layout": cmd_layout, "selftest": cmd_selftest, "readcheck": cmd_readcheck,
            "weights": cmd_weights, "gen": cmd_gen, "reproduce": cmd_reproduce, "decode": cmd_decode,
            "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
