#!/usr/bin/env python
"""A2 T1, the first test read of the three map rows (docs/plans/a2_segmentation.md, Step 7, "T1", pre-registered
2026-12-01 10:02, before any test number). `a2seg` env; the GPU stages on the GTX Titan X (under its lock).

    python eo/experiments/segmentation/t1_test_read.py labels  --task <pastis|cloudsen12|kurosiwo>      # CPU
    python eo/experiments/segmentation/t1_test_read.py check   --expect-gpu "GTX TITAN X"   # validity 1 (val only)
    python eo/experiments/segmentation/t1_test_read.py ceiling --task <t> --expect-gpu "GTX TITAN X"   # validity 2, 5
    python eo/experiments/segmentation/t1_test_read.py counts  --name <model> --expect-gpu "GTX TITAN X" # validity 4
    python eo/experiments/segmentation/t1_test_read.py read                                            # CPU

The test labels are read HERE, in this process, from the sources eo/maps/build_sets.py reads for val (PASTIS-R's
TARGET channel 0 for fold 5 and the CloudSen12 tortilla's test masks, by Step 1.3's own readers; the KuroSiwo
tortilla's test masks through sources.kurosiwo_sample(..., allow_test=True)). The committed guards (eo/maps/sets.py,
eo/eval/seg.gt_for_views) stay closed: the scorer is called with gt_for_views replaced in this process only, as
Step 1.3 did.

Every measure is one pure path from per-sample vote counts (N, C, H, W): the frequency-corrected vote argmax_c w_c V_c
(w_c = f_c ** -alpha from the task's fixed class prior; alpha 0 is the plain vote; ties to the lower class), per-sample
confusion matrices against the labels, GEO-Bench-2's mIoU of their sum, and a sample bootstrap (1,000 resamples,
seed 0). Alpha is FIXED from val (ALPHA below); nothing is chosen on test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from step4_score import per_patch_cm                 # noqa: E402
from step53_verdict import iou_per_class, miou       # noqa: E402

A2 = Path("/data/enric/reports/a2_seg")
OUT = A2 / "t1"
TROOT = Path("/data/enric/data/geobench2_test")
ARM = "b4375_224"
N_BOOT, BOOT_SEED = 1000, 0
NC = {"pastis": 20, "cloudsen12": 4, "kurosiwo": 4}
IGN = {"pastis": 19, "cloudsen12": None, "kurosiwo": None}
PRIOR = {"pastis": A2 / "step70e/class_prior.json", "cloudsen12": A2 / "step70i/class_prior_cloudsen12.json",
         "kurosiwo": A2 / "umt/g2/class_prior_kurosiwo.json"}
#: alpha per measure, fixed from val (both halves chose it for every model; plan T1, "Measures")
ALPHA = {"pastis": {"stack": 0.5, "k8_corrected": 0.25, "k8_plain": 0.0, "tta64_plain": 0.0},
         "cloudsen12": {"k40_corrected": 0.25, "k40_plain": 0.0, "k8_plain": 0.0, "k8_corrected": 0.25},
         "kurosiwo": {"k40_corrected": 0.0, "k8_plain": 0.0}}
HEADLINE = {"pastis": "stack", "cloudsen12": "k40_corrected", "kurosiwo": "k40_corrected"}
#: each measure's vote counts
SOURCE = {"stack": "tta64", "tta64_plain": "tta64", "k8_plain": "k8", "k8_corrected": "k8",
          "k40_corrected": "k40", "k40_plain": "k40"}
MODELS = {
    "s196_s42": {"task": "pastis", "run": "p7j196_s42_20261128_141935", "checkpoint": "checkpoint-925"},
    "s196_s43": {"task": "pastis", "run": "p7j196_s43_20261128_165455", "checkpoint": "checkpoint-851"},
    "c196_s42": {"task": "cloudsen12", "run": "c12j196_s42_20261128_230103", "checkpoint": "checkpoint-6250"},
    "ks_s42": {"task": "kurosiwo", "run": "ksg2_s42_20261129_122655", "checkpoint": "checkpoint-3375"},
}
GEN = OUT / "gen"                 # <name>/codes.npy, record.json, pulled from RCP
VOTES = OUT / "votes"             # <name>/counts_<src>.npy
TARGET = {"pastis": 41.1, "cloudsen12": 61.9, "kurosiwo": 66.4}
LB_NAME = {"pastis": "pastis", "cloudsen12": "cloudsen12", "kurosiwo": "kuro_siwo"}
LB = A2 / "leaderboard/gb2_space_2025-11-20"
LB_MAIN, LB_SAR, LB_FROZEN = "114be1f0-5a41-43a5-b4e6-7fb683bc01ec", "2ce4a907-7ae3-45d3-a07a-558f8d0d758b", \
    "80100fc6-dc1a-4514-b946-341157eaf816"
STEP1_BAR = {"pastis": 0.85, "cloudsen12": 0.95, "kurosiwo": 0.95}
STEP13_SHA = {"pastis": A2 / "step13_test/ceiling_pastis.json", "cloudsen12": A2 / "step13_test/ceiling_cloudsen12.json"}


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ====================================================================== the pure path (the gate tests it)
def weights(task: str, alpha: float) -> np.ndarray:
    """w_c = f_c ** -alpha over the scored classes (step70e_votes.class_weights / step70i_c12_read.weights); 1 on void."""
    prior = json.loads(PRIOR[task].read_text())
    w = np.ones(NC[task], dtype=np.float64)
    for name, i in prior["class_index"].items():
        if i == IGN[task]:
            continue
        w[i] = float(prior["share"][name]) ** (-float(alpha)) if alpha else 1.0
    return w


def pred_of(counts_i: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(C, H, W) votes -> (H, W): argmax_c w_c V_c, ties to the lower class (w > 0, so an unwritten class never wins:
    step70e_votes.weighted_vote and step70i_c12_read.weighted_pred agree with it)."""
    return np.argmax(np.asarray(counts_i).astype(np.float64) * w[:, None, None], axis=0).astype(np.uint8)


def cms_of(task: str, counts: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    w = weights(task, alpha)
    pred = np.stack([pred_of(counts[i], w) for i in range(len(counts))])
    return per_patch_cm(pred, labels, NC[task], IGN[task])


def boot_idx(n: int) -> np.ndarray:
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))


def measure(task: str, cm: np.ndarray) -> dict:
    ig = IGN[task]
    v = np.array([miou(cm[i].sum(0), ig) for i in boot_idx(len(cm))]) * 100
    return {"mIoU": miou(cm.sum(0), ig) * 100, "lo95": float(np.percentile(v, 2.5)),
            "hi95": float(np.percentile(v, 97.5)), "n": int(len(cm)),
            "per_class": [float(x) * 100 for x in iou_per_class(cm.sum(0), ig)]}


def mean_of(task: str, cms: list) -> dict:
    """The mean of several models' mIoU on the same samples, one sample resample shared by all."""
    ig = IGN[task]
    n = len(cms[0])
    assert all(len(c) == n for c in cms)
    v = np.array([np.mean([miou(c[i].sum(0), ig) for c in cms]) for i in boot_idx(n)]) * 100
    return {"mIoU": float(np.mean([miou(c.sum(0), ig) for c in cms]) * 100), "lo95": float(np.percentile(v, 2.5)),
            "hi95": float(np.percentile(v, 97.5)), "n": int(n), "models": len(cms)}


def counts_from_classmaps(maps: np.ndarray, n_classes: int) -> np.ndarray:
    """(N, M, H, W) class maps -> (N, C, H, W) uint8 votes."""
    out = np.zeros((maps.shape[0], n_classes) + maps.shape[2:], np.uint8)
    for c in range(n_classes):
        out[:, c] = (maps == c).sum(1)
    return out


def pastis_counts(classmaps, ks) -> tuple:
    """A TTA run's class maps (8 S views patch-major, K, H, W) -> (counts of all 64 maps brought back to k = 0, counts
    of k = 0's K samples), each (S, 20, H, W)."""
    import step70e_votes as VT
    ks = np.asarray(ks)
    S_ = len(ks) // 8
    if not (ks.reshape(S_, 8) == np.arange(8)).all():
        raise RuntimeError("the views are not patch-major k = 0..7")
    H, W = classmaps.shape[-2:]
    tta = np.zeros((S_, 20, H, W), np.uint8)
    k8 = np.zeros((S_, 20, H, W), np.uint8)
    for i in range(S_):
        st = np.concatenate([VT.to_k0(np.asarray(classmaps[8 * i + k]), k) for k in range(8)])     # (64, H, W)
        tta[i] = counts_from_classmaps(st[None], 20)[0]
        k8[i] = counts_from_classmaps(np.asarray(classmaps[8 * i])[None], 20)[0]
    return tta, k8


# ====================================================================== labels
def labels_split(task: str, split: str):
    """(labels (S, H, W) uint8, ids) of a split, read from the sources (test opened here only)."""
    import step13_test_ceiling as S13
    if task == "pastis":
        return S13.pastis_labels({"val": 4, "test": 5}[split])
    if task == "cloudsen12":
        return S13.cloudsen12_labels({"val": "validation", "test": "test"}[split])
    from eo.geobench import sources as S
    t = S.kurosiwo_table()
    ids = t[t.split == split].sort_values("idx").idx.to_numpy()
    lab = np.stack([S.kurosiwo_sample(int(i), allow_test=(split == "test"))["mask"] for i in ids])
    return np.ascontiguousarray(lab.astype(np.uint8)), ids


def key(task: str):
    return (lambda s: str(s)) if task == "cloudsen12" else (lambda s: int(s))


def lookup(task: str, lab, ids, sample_ids) -> np.ndarray:
    k = key(task)
    where = {k(i): n for n, i in enumerate(ids)}
    return np.asarray(lab[[where[k(s)] for s in sample_ids]])


def test_labels(task: str):
    f = OUT / "labels" / f"{task}_test.npz"
    if not f.exists():
        raise SystemExit(f"{f}: run `labels --task {task}` first")
    z = np.load(f, allow_pickle=False)
    return z["lab"], z["ids"]


def gt_patch(task: str, lab, ids, split: str):
    """eo.eval.seg.gt_for_views's lookup over the given labels (Step 1.3's gt_lookup, KuroSiwo included)."""
    k = key(task)
    where = {k(i): n for n, i in enumerate(ids)}

    def gt(task_: str, views):
        assert task_ == task and set(views.split) == {split}, (task_, sorted(set(views.split)))
        samples = list(dict.fromkeys(views.sample_id.tolist()))
        take = [where[k(s)] for s in samples]
        s_of = {s: n for n, s in enumerate(samples)}
        return np.asarray(lab[take]), np.asarray([s_of[s] for s in views.sample_id.tolist()])
    return gt


def cmd_labels(a) -> None:
    task = a.task
    lab, ids = labels_split(task, "test")
    out = OUT / "labels"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"task": task, "n": int(len(ids)), "shape": list(lab.shape), "labels_sha256": sha(lab),
           "source": {"pastis": "PASTIS-R ANNOTATIONS/TARGET_<id>.npy channel 0, fold 5 (step13_test_ceiling.pastis_labels)",
                      "cloudsen12": "the CloudSen12 tortilla's test masks (step13_test_ceiling.cloudsen12_labels)",
                      "kurosiwo": "the KuroSiwo tortilla's test masks (sources.kurosiwo_sample, allow_test)"}[task],
           "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    if task in STEP13_SHA:
        ref = json.loads(STEP13_SHA[task].read_text())["labels_sha256"]
        rec["step13_labels_sha256"] = ref
        rec["equal_to_step13"] = bool(ref == rec["labels_sha256"])
        if not rec["equal_to_step13"]:
            raise SystemExit(f"{task}: the test labels differ from Step 1.3's ({ref[:12]} vs {rec['labels_sha256'][:12]})")
    np.savez(out / f"{task}_test.npz", lab=lab, ids=ids.astype(str) if task == "cloudsen12" else ids)
    (out / f"{task}_test.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


# ====================================================================== validity 1: the path reproduces the val reads
def val_refs() -> dict:
    j = {n: json.loads((A2 / p).read_text()) for n, p in
         (("j42", "step70j/read.json"), ("j43", "step70j/s43/read.json"), ("j3", "step70j3/read.json"),
          ("g2", "umt/g2/read.json"))}
    c = j["j3"]["pairs"]["i_c196_minus_r0"]
    g = j["g2"]["measures"]
    return {
        "s196_s42": {"stack": j["j42"]["pairs"]["stack"]["i_s196_minus_b1"]["x"], "k8_plain": j["j42"]["stack_k8_vs_s196_k8"]["x"]},
        "s196_s43": {"stack": j["j43"]["pairs"]["stack"]["i_s196_minus_b1"]["x"], "k8_plain": j["j43"]["stack_k8_vs_s196_k8"]["x"]},
        "c196_s42": {m: c[m]["x"] for m in ("k8_plain", "k8_corrected", "k40_plain", "k40_corrected")},
        "ks_s42": {"k8_plain": g["k8_plain"]["mIoU"], "k40_corrected": g["k40_corrected"]["mIoU"]},
    }


def val_counts(name: str) -> tuple:
    """(task, {src: counts}, sample ids) of a model's stored VAL maps."""
    task = MODELS[name]["task"]
    if task == "pastis":
        stack = {"s196_s42": "p7jstack_20261128_141935", "s196_s43": "p7jstack_20261128_165455"}[name]
        d = A2 / "step70e/votes" / stack
        vj = json.loads((d / "views.json").read_text())
        tta, k8 = pastis_counts(np.load(d / "classmaps.npy", mmap_mode="r"), vj["k"])
        return task, {"tta64": tta, "k8": k8}, [vj["sample_id"][8 * i] for i in range(len(tta))]
    if task == "cloudsen12":
        d = A2 / "step70j3/c12_votes" / MODELS[name]["run"]
        meta = json.loads((d / "votes.json").read_text())
        return task, {"k40": np.load(d / "counts_k40.npy", mmap_mode="r"),
                      "k8": np.load(d / "counts_k8.npy", mmap_mode="r")}, meta["tiles"]
    d = A2 / "umt/g2/votes" / MODELS[name]["run"]
    from eo.data import seg_dataset as SD
    ids = SD.SegDataset(SD.SegSpec("kurosiwo", ARM, "dem_s1x3", "val")).views.sample_id.tolist()
    return task, {"k40": np.load(d / "counts_k40.npy", mmap_mode="r"),
                  "k8": np.load(d / "counts_k8.npy", mmap_mode="r")}, ids


def cmd_check(a) -> int:
    """Validity 1 on val only: this script's labels and measure path reproduce every stored val read to 1e-6; its
    control (labels one sample off) reads far below. Also: this script's val labels equal eo/maps/sets.load's."""
    from eo.maps import sets
    _gpu(a.expect_gpu, need=False)
    refs = val_refs()
    rec, ok = {"stage": "check (val only)", "models": {}, "labels": {}}, True
    labs = {}
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        lab, ids = labels_split(task, "val")
        rl, rids = sets.load(task, "val")
        eq = bool(np.array_equal(lab, np.asarray(rl)) and
                  np.array_equal(np.asarray(ids).astype(str), np.asarray(rids).astype(str)))
        rec["labels"][task] = {"equal_to_sets_load": eq, "n": int(len(ids)), "sha256": sha(lab)}
        ok &= eq
        labs[task] = (lab, ids)
    for name in MODELS:
        task, cts, sids = val_counts(name)
        lab = lookup(task, *labs[task], sids)
        r = {}
        for m, ref in refs[name].items():
            got = measure(task, cms_of(task, cts[SOURCE[m]], lab, ALPHA[task][m]))["mIoU"]
            r[m] = {"ref": ref, "this_path": got, "equal_1e-6": bool(abs(got - ref) <= 1e-6)}
            ok &= r[m]["equal_1e-6"]
        hm = HEADLINE[task] if HEADLINE[task] in refs[name] else list(refs[name])[0]
        ctl = measure(task, cms_of(task, cts[SOURCE[hm]], np.roll(lab, 1, axis=0), ALPHA[task][hm]))["mIoU"]
        r["control_labels_one_off"] = {"measure": hm, "mIoU": ctl, "fires": bool(ctl < refs[name][hm] - 10.0)}
        ok &= r["control_labels_one_off"]["fires"]
        rec["models"][name] = r
        print(f"{name}: " + "; ".join(f"{m} {v['this_path']:.6f} vs {v['ref']:.6f}" for m, v in r.items()
                                      if "ref" in v) + f"; control {ctl:.2f}", flush=True)
    rec["pass"] = bool(ok)
    rec["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(f"check {'PASS' if ok else 'FAIL'} -> {OUT / 'check.json'}", flush=True)
    return 0 if ok else 1


# ====================================================================== GPU stages on test
def _gpu(expect, need=True):
    import torch
    if not torch.cuda.is_available():
        if need:
            raise SystemExit("no CUDA device")
        return "cpu"
    g = torch.cuda.get_device_name(0)
    if expect and expect not in g:
        raise SystemExit(f"expected {expect}, CUDA returned {g}")
    return g


def _test_views(task: str):
    from eo.data import seg_dataset as SD
    frames = {"pastis": "p7", "cloudsen12": "single", "kurosiwo": "dem_s1x3"}[task]
    ds = SD.SegDataset(SD.SegSpec(task, ARM, frames, "test", root=TROOT), allow_test=True)
    return ds


def cmd_ceiling(a) -> int:
    """Validity 2 (the true tokens' test ceiling >= Step 1's bar; control: one sample off) and, for PASTIS, 5 (every
    orientation brought back scores within 0.005 of k = 0's)."""
    from eo.eval import seg as SEG
    import step70e_votes as VT
    task = a.task
    gpu = _gpu(a.expect_gpu)
    lab, ids = test_labels(task)
    ds = _test_views(task)
    views = ds.views
    codes = np.asarray(ds.maps[views.view.values])[:, None]
    rec = {"task": task, "gpu": gpu, "views": int(len(views))}
    orig = SEG.gt_for_views
    SEG.gt_for_views = gt_patch(task, lab, ids, "test")
    try:
        if task == "pastis":
            v0 = views[views.k == 0]
            res = SEG.score(task, ARM, codes[views.k.values == 0], v0, device="cuda")
            ctl = SEG.score(task, ARM, np.roll(codes[views.k.values == 0], 1, axis=0), v0, device="cuda")
        else:
            res = SEG.score(task, ARM, codes, views, device="cuda")
            n_crops = len(views) // views.sample_id.nunique()
            ctl = SEG.score(task, ARM, np.roll(codes, n_crops, axis=0), views, device="cuda")
    finally:
        SEG.gt_for_views = orig
    c = res["result"]["mIoU"]
    rec["ceiling"] = {"mIoU": c, "per_class": res["result"].get("per_class_iou"), "pixel_acc": res["result"]["pixel_acc"]}
    rec["control_one_sample_off"] = ctl["result"]["mIoU"]
    rec["validity2"] = bool(c >= STEP1_BAR[task] and ctl["result"]["mIoU"] < c - 0.10)
    if task == "pastis":
        tmp = OUT / "ceiling" / "pastis_truth"
        if not (tmp / "decode.json").exists():
            VT.decode_codes("pastis", ARM, codes, views, tmp, device="cuda")
        cm = np.load(tmp / "classmaps.npy", mmap_mode="r")
        sids = views.sample_id.values[::8]
        L = lookup(task, lab, ids, sids)
        per_k = {}
        for k in range(8):
            pred = np.stack([VT.to_k0(np.asarray(cm[8 * i + k, 0]), k) for i in range(len(sids))])
            per_k[k] = miou(per_patch_cm(pred, L, 20, 19).sum(0), 19)
        rec["per_orientation"] = per_k
        rec["k0_equal_scorer"] = bool(abs(per_k[0] - c) <= 1e-9)
        rec["validity5"] = bool(rec["k0_equal_scorer"] and all(abs(v - per_k[0]) <= 0.005 for v in per_k.values()))
    rec["pass"] = bool(rec["validity2"] and rec.get("validity5", True))
    out = OUT / "ceiling"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{task}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "per_orientation"}, default=str), flush=True)
    return 0 if rec["pass"] else 1


def cmd_counts(a) -> int:
    """A test generation -> its vote counts. PASTIS: each view decoded (step70e_votes.decode_codes, the scorer's
    functions), brought back to k = 0, counted over all 64 maps and over k = 0's 8. CloudSen12 and KuroSiwo: each
    sample j through eo.eval.seg.score (return_pred) with the test labels patched in, counted over all K and over the
    first 8. Validity 4: the plain vote of each count array equals the scorer's own K-sample vote on the same maps."""
    from eo.eval import seg as SEG
    from eo.maps import frozen
    import step70e_votes as VT
    name = a.name
    task = MODELS[name]["task"]
    gpu = _gpu(a.expect_gpu)
    g = GEN / name
    rec = json.loads((g / "record.json").read_text())
    if rec["split"] != "test" or rec["task"] != task or rec["arm"] != ARM:
        raise SystemExit(f"{g}: {rec['task']} {rec['split']} {rec['arm']}")
    if MODELS[name]["run"] not in rec["checkpoint"] or MODELS[name]["checkpoint"] not in rec["checkpoint"]:
        raise SystemExit(f"{g}: checkpoint {rec['checkpoint']} is not {name}'s kept save")
    out = VOTES / name
    if (out / "counts.json").exists():
        print(f"{out} done already", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    codes = np.load(g / "codes.npy", mmap_mode="r")
    ds = _test_views(task)
    views = ds.views.set_index("view").loc[rec["views"]].reset_index()
    if len(views) != len(ds.views):
        raise SystemExit(f"{g}: {len(views)} views of {len(ds.views)} (a limited run)")
    lab, ids = test_labels(task)
    tok = frozen.load(ARM, "cuda")
    t0 = time.time()
    orig = SEG.gt_for_views
    SEG.gt_for_views = gt_patch(task, lab, ids, "test")
    try:
        if task == "pastis":
            cdir = out / "classmaps"
            if not (cdir / "decode.json").exists():
                VT.decode_codes(task, ARM, np.asarray(codes), views, cdir, tok=tok, device="cuda")
            tta, k8 = pastis_counts(np.load(cdir / "classmaps.npy", mmap_mode="r"), views.k.values)
            np.save(out / "counts_tta64.npy", tta)
            np.save(out / "counts_k8.npy", k8)
            v0 = views[views.k == 0]
            sc = SEG.score(task, ARM, np.ascontiguousarray(codes[views.k.values == 0]), v0, device="cuda", tok=tok,
                           return_pred=True)
            chk = {"k8": bool(np.array_equal(sc["pred"], np.stack([pred_of(c, np.ones(20)) for c in k8])))}
            sids = v0.sample_id.tolist()
        else:
            K = codes.shape[1]
            cK = cE = None
            for j in range(K):
                pr = SEG.score(task, ARM, np.ascontiguousarray(codes[:, j:j + 1]), views, device="cuda", tok=tok,
                               return_pred=True)["pred"]
                if cK is None:
                    cK = np.zeros((pr.shape[0], NC[task]) + pr.shape[1:], np.uint8)
                for c in range(NC[task]):
                    cK[:, c] += (pr == c)
                if j == 7:
                    cE = cK.copy()
                print(f"  {name}: sample {j + 1}/{K}, {time.time() - t0:.0f} s", flush=True)
            np.save(out / f"counts_k{K}.npy", cK)
            np.save(out / "counts_k8.npy", cE)
            chk = {}
            for nm, kk, arr in (("k8", 8, cE), (f"k{K}", K, cK)):
                sc = SEG.score(task, ARM, np.ascontiguousarray(codes[:, :kk]), views, device="cuda", tok=tok,
                               return_pred=True)
                chk[nm] = bool(np.array_equal(sc["pred"], np.stack([pred_of(c, np.ones(NC[task])) for c in arr])))
            sids = list(dict.fromkeys(views.sample_id.tolist()))
    finally:
        SEG.gt_for_views = orig
    meta = {"name": name, "task": task, "gen": str(g), "record": {k: rec[k] for k in ("checkpoint", "k", "precision",
            "seed", "temperature", "gpu", "seconds", "fork_commit") if k in rec}, "samples": [str(s) for s in sids],
            "validity4_plain_equals_scorer": chk, "pass": bool(all(chk.values())), "gpu": gpu,
            "seconds": time.time() - t0, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "counts.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "samples"}), flush=True)
    return 0 if meta["pass"] else 1


# ====================================================================== the read (CPU)
def leaderboard(task: str) -> dict:
    import pandas as pd
    out = {}
    for tag, sub, mode in (("full_ft", LB_MAIN, "full_ft"), ("full_ft_sar", LB_SAR, "full_ft"),
                           ("frozen", LB_FROZEN, "frozen")):
        d = pd.read_csv(LB / sub / "results_and_parameters.csv")
        d = d[(d.dataset == LB_NAME[task]) & (d.frozen_or_full_ft == mode) & (d.partition_name == "default")
              & (d.decoder == "UNet")]
        g = d.groupby("backbone")["test metric"].agg(["mean", "std", "count"]).reset_index()
        g["mean"], g["std"] = g["mean"] * 100, g["std"] * 100
        out[tag] = sorted(({"model": r.backbone, "mean": float(r["mean"]), "sd": float(r["std"]), "n": int(r["count"])}
                           for _, r in g.iterrows()), key=lambda x: -x["mean"])
    return out


def place(x: dict, entries: list) -> dict:
    """Rank of the point estimate among the entries (1 = best), and the entries whose mean lies inside x's interval."""
    above = [e for e in entries if e["mean"] > x["mIoU"]]
    inside = [e["model"] for e in entries if x["lo95"] <= e["mean"] <= x["hi95"]]
    return {"rank": len(above) + 1, "of": len(entries) + 1, "above": [e["model"] for e in above],
            "inside_interval": inside, "best": entries[0] if entries else None}


def cmd_read(a) -> int:
    ck = json.loads((OUT / "check.json").read_text())
    if not ck.get("pass"):
        raise SystemExit("check.json does not pass: the read stays closed")
    if ck["script_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise SystemExit("this script changed since its check ran: rerun the check first")
    refs = val_refs()
    res = {"rule": "docs/plans/a2_segmentation.md, Step 7, 'T1' (pre-registered 2026-12-01 10:02)", "alpha": ALPHA,
           "valid": {}, "models": {}, "rows": {}, "leaderboard": {}, "why": []}
    cms_keep = {}
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        cf = OUT / "ceiling" / f"{task}.json"
        ce = json.loads(cf.read_text()) if cf.exists() else None
        res["valid"][f"ceiling_{task}"] = bool(ce and ce["pass"])
        if ce:
            res.setdefault("ceilings", {})[task] = {"mIoU": ce["ceiling"]["mIoU"] * 100,
                                                    "per_orientation": ce.get("per_orientation")}
    for name, m in MODELS.items():
        task = m["task"]
        d = VOTES / name
        meta = json.loads((d / "counts.json").read_text())
        res["valid"][f"counts_{name}"] = bool(meta["pass"])
        lab = lookup(task, *test_labels(task), meta["samples"])
        r = {}
        for meas, al in ALPHA[task].items():
            src = SOURCE[meas]
            f = d / f"counts_{src}.npy"
            cm = cms_of(task, np.load(f, mmap_mode="r"), lab, al)
            cms_keep[(name, meas)] = cm
            r[meas] = measure(task, cm)
            if meas in refs[name]:
                r[meas]["val"] = refs[name][meas]
                r[meas]["test_minus_val"] = r[meas]["mIoU"] - refs[name][meas]
        r["record"] = meta["record"]
        res["models"][name] = r
    # rows
    for task, names in (("pastis", ["s196_s42", "s196_s43"]), ("cloudsen12", ["c196_s42"]), ("kurosiwo", ["ks_s42"])):
        lb = leaderboard(task)
        res["leaderboard"][task] = lb
        row = {"models": names, "headline_measure": HEADLINE[task]}
        for meas in (HEADLINE[task], "k8_plain"):
            x = (mean_of(task, [cms_keep[(n, meas)] for n in names]) if len(names) > 1
                 else dict(res["models"][names[0]][meas]))
            x["place_full_ft"] = place(x, lb["full_ft"])
            x["place_frozen"] = place(x, lb["frozen"])
            tml = [e for e in lb["full_ft"] if e["model"] == "terramind_v1_large"]
            x["terramind_l"] = tml[0]["mean"] if tml else None
            x["minus_terramind_l"] = x["mIoU"] - x["terramind_l"] if tml else None
            x["target"] = TARGET[task]
            x["meets_target"] = bool(x["mIoU"] >= TARGET[task])
            row[meas] = x
        res["rows"][task] = row
    res["valid_all"] = bool(all(res["valid"].values()))
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (OUT / "read.md").write_text(render(res) + "\n")
    print(render(res), flush=True)
    return 0


def render(res: dict) -> str:
    L = ["# A2 T1: the first test read of the three map rows", "",
         f"Rule: {res['rule']}. Valid: {res['valid_all']} ({res['valid']}).", "",
         "| row | measure | test mIoU [95%] | val | test − val | rank (full FT) | target | TerraMind-L | best |",
         "|---|---|---|---|---|---|---|---|---|"]
    for task, row in res["rows"].items():
        for meas in (row["headline_measure"], "k8_plain"):
            x = row[meas]
            vals = [res["models"][n][meas].get("val") for n in row["models"]]
            val = np.mean(vals) if all(v is not None for v in vals) else None
            p = x["place_full_ft"]
            vs = "" if val is None else f"{val:.2f}"
            dv = "" if val is None else f"{x['mIoU'] - val:+.2f}"
            L.append(f"| {task} ({len(row['models'])} model{'s' if len(row['models']) > 1 else ''}) | {meas} | "
                     f"{x['mIoU']:.2f} [{x['lo95']:.2f}, {x['hi95']:.2f}] | {vs} | {dv} | {p['rank']} of {p['of']} | "
                     f"{x['target']} ({'meets' if x['meets_target'] else 'short'}) | {x['terramind_l']:.2f} | "
                     f"{p['best']['model']} {p['best']['mean']:.2f} |")
    L += ["", "Per model:", ""]
    for name, r in res["models"].items():
        L.append(f"- {name}: " + "; ".join(f"{m} {v['mIoU']:.2f} [{v['lo95']:.2f}, {v['hi95']:.2f}]"
                                          for m, v in r.items() if isinstance(v, dict) and "mIoU" in v))
    if "ceilings" in res:
        L += ["", "Test ceilings (true b4375_224 tokens): " +
              ", ".join(f"{t} {c['mIoU']:.2f}" for t, c in res["ceilings"].items())]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "check", "ceiling", "counts", "read"])
    ap.add_argument("--task", choices=list(NC), default=None)
    ap.add_argument("--name", choices=list(MODELS), default=None)
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    rc = {"labels": lambda: cmd_labels(a) or 0, "check": lambda: cmd_check(a), "ceiling": lambda: cmd_ceiling(a),
          "counts": lambda: cmd_counts(a), "read": lambda: cmd_read(a)}[a.cmd]()
    sys.exit(rc)


if __name__ == "__main__":
    main()
