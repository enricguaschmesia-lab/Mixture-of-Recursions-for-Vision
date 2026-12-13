#!/usr/bin/env python
"""Paper C Thread 1, C1.5's read: each map decode's per-pixel class votes (`a2seg` env; one GPU, named on the command
line).

    python eo/experiments/paper_c/c15_votes.py counts --dec <decode dir> --out <dir> --expect-gpu "TITAN V"
    python eo/experiments/paper_c/c15_votes.py compare --a <counts dir> --b <counts dir>
    python eo/experiments/paper_c/c15_votes.py selftest --dec-root <dir> [--dec-root <dir> ...]      (CPU)

counts   A decode dir (codes.npy and record.json, as eval_seg.py generate writes them) -> <out>/counts_*.npy and
         counts.json, counted as A2's T1 counted its test decodes (eo/experiments/segmentation/t1_test_read.py,
         cmd_counts): the same steps, through its functions.
           PASTIS-7    every view decoded (step70e_votes.decode_codes) into classmaps/, brought back to k = 0 and
                       counted over the 64 maps of a patch (counts_tta64.npy) and over k = 0's 8 (counts_k8.npy);
           CloudSen12, KuroSiwo   each sample j through eo.eval.seg.score (return_pred), counted over all 40
                       (counts_k40.npy) and over the first 8 (counts_k8.npy).
         Validity 4, as T1's: the plain vote of each count array equals the scorer's own K-sample vote on the same
         maps. Test labels go into eo.eval.seg.gt_for_views as T1 patches them in (T1's labels/<task>_test.npz). Val
         uses the scorer's own val labels.
         The decode must be one of C1.5's (check_record):
           - arm b4375_224, bf16 on an A100, seed 0, T 1.0, variant full, sampled, K 8 (PASTIS-7) or 40;
           - every view of its split under its root. Test: T1's test root. Val: geobench2, and PASTIS-7 on
             geobench2_tta (A2 Step 7.0e's dihedral root, 8 views a patch).
         counts.json is written last, so a unit that has it is done.
compare  Two count dirs of one decode: the number of differing count cells and of pixels whose plain vote differs
         (the cross-card check: T1's counts were made on the GTX Titan X).
selftest check_record passes a C1.5 test record and refuses each field broken (one control per field). Every
         record under each --dec-root resolves to all of its root's views (CPU, the local roots). The test label
         files cover every test sample.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SEGX = REPO / "eo/experiments/segmentation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SEGX))
import t1_test_read as T1            # noqa: E402

VROOT = Path("/data/enric/data/geobench2")
TTAROOT = Path("/data/enric/data/geobench2_tta")
ROOT = {("test", "pastis"): T1.TROOT, ("test", "cloudsen12"): T1.TROOT, ("test", "kurosiwo"): T1.TROOT,
        ("val", "pastis"): TTAROOT, ("val", "cloudsen12"): VROOT, ("val", "kurosiwo"): VROOT}
FRAMES = {"pastis": "p7", "cloudsen12": "single", "kurosiwo": "dem_s1x3"}
K_OF = {"pastis": 8, "cloudsen12": 40, "kurosiwo": 40}
N_VIEWS = {("test", "pastis"): 3968, ("test", "cloudsen12"): 8775, ("test", "kurosiwo"): 2000,
           ("val", "pastis"): 3856, ("val", "cloudsen12"): 4815, ("val", "kurosiwo"): 1000}
FIXED = {"arm": T1.ARM, "precision": "bf16", "seed": 0, "temperature": 1.0, "variant": "full", "greedy": False,
         "map_order": "raster", "map_shift": 0, "codes_order": "raster"}
G = 196


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_record(rec: dict, codes_shape, split: str) -> list:
    """The problems that make a decode not one of C1.5's (empty: it is one)."""
    task = rec.get("task")
    if task not in K_OF:
        return [f"task {task!r}"]
    p = []
    if rec.get("split") != split:
        p.append(f"split {rec.get('split')!r}, not {split}")
    for k, v in FIXED.items():
        if rec.get(k) != v:
            p.append(f"{k} {rec.get(k)!r}, not {v!r}")
    if rec.get("frames") != FRAMES[task]:
        p.append(f"frames {rec.get('frames')!r}, not {FRAMES[task]}")
    if rec.get("k") != K_OF[task]:
        p.append(f"k {rec.get('k')!r}, not {K_OF[task]}")
    if not str(rec.get("gpu", "")).startswith("NVIDIA A100"):
        p.append(f"gpu {rec.get('gpu')!r}, not an A100")
    n = N_VIEWS.get((split, task))
    v = rec.get("views") or []
    if len(v) != n or len(set(v)) != n:
        p.append(f"{len(v)} views ({len(set(v))} distinct), not {n}")
    if tuple(codes_shape) != (n, K_OF[task], G):
        p.append(f"codes {tuple(codes_shape)}, not {(n, K_OF[task], G)}")
    if Path(str(rec.get("root"))).name != ROOT[(split, task)].name:
        p.append(f"root {rec.get('root')!r}, not a {ROOT[(split, task)].name}")
    if (split == "test") != (rec.get("allow_test") is True):
        p.append(f"allow_test {rec.get('allow_test')!r} on {split}")
    return p


def views_of(task: str, split: str, rec: dict):
    """The record's views, in its row order, from the local copy of its root; refuses a limited run."""
    from eo.data import seg_dataset as SD
    kw = {"allow_test": True} if split == "test" else {}
    ds = SD.SegDataset(SD.SegSpec(task, T1.ARM, FRAMES[task], split, root=ROOT[(split, task)]), **kw)
    views = ds.views.set_index("view").loc[rec["views"]].reset_index()
    if len(views) != len(ds.views):
        raise SystemExit(f"{len(views)} views of {len(ds.views)} under {ROOT[(split, task)]} (a limited run)")
    return views


SAVE_EVERY = int(os.environ.get("C15V_SAVE_EVERY", 5))       # partial counts saved every SAVE_EVERY samples
# Samples a validity chunk: a multiple of eo.eval.seg.score's own chunk (CloudSen12 4 tiles, KuroSiwo 64 samples), so
# every decoder batch holds the same maps in the same places as in the counting pass (as in T1's one-call validity).
VCHUNK = {"cloudsen12": 64, "kurosiwo": 256}


def save_npy(p: Path, arr) -> None:
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, p)


def save_state(part: Path, st: dict) -> None:
    tmp = part / "progress.json.tmp"
    tmp.write_text(json.dumps(st, indent=1) + "\n")
    os.replace(tmp, part / "progress.json")


def resume_state(part: Path, dec: Path, gpu: str) -> dict:
    """A unit's partial progress (CloudSen12, KuroSiwo), if it is this decode's on this kind of card; else a fresh one.
    A TITAN V hang (the queue's watchdog aborts it) then costs at most SAVE_EVERY samples or one validity chunk."""
    part.mkdir(parents=True, exist_ok=True)
    want = {"codes_sha256": sha_file(dec / "codes.npy"), "record_sha256": sha_file(dec / "record.json"), "gpu": gpu}
    p = part / "progress.json"
    if p.exists():
        st = json.loads(p.read_text())
        if all(st.get(k) == v for k, v in want.items()):
            st.setdefault("resumed", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "j_done": st["j_done"],
                                                 "validity": json.loads(json.dumps(st["validity"]))})
            return st
        print(f"  {part}: a partial of another decode or card ({ {k: st.get(k) for k in want} }): starting afresh",
              flush=True)
    st = {**want, "j_done": 0, "validity": {}}
    save_state(part, st)
    return st


def die_hook(var: str, n: int) -> None:
    """The kit's resumption tests only: exit as a killed unit would, after the n-th sample or validity chunk."""
    if os.environ.get(var) and int(os.environ[var]) == n:
        print(f"  {var}={n}: exiting here (a test of the resumption)", flush=True)
        os._exit(3)


def cmd_counts(a) -> int:
    from eo.eval import seg as SEG
    from eo.maps import frozen
    import step70e_votes as VT
    dec, out = Path(a.dec), Path(a.out)
    rec = json.loads((dec / "record.json").read_text())
    codes = np.load(dec / "codes.npy", mmap_mode="r")
    split = rec.get("split")
    if split not in ("test", "val"):
        raise SystemExit(f"{dec}: split {split!r}")
    probs = check_record(rec, codes.shape, split)
    if probs:
        raise SystemExit(f"{dec}: not one of C1.5's decodes: " + "; ".join(probs))
    task = rec["task"]
    if (out / "counts.json").exists():
        print(f"{out} done already", flush=True)
        return 0
    gpu = T1._gpu(a.expect_gpu)
    out.mkdir(parents=True, exist_ok=True)
    views = views_of(task, split, rec)
    tok = frozen.load(T1.ARM, "cuda")
    nc = T1.NC[task]
    t0 = time.time()
    orig = SEG.gt_for_views
    if split == "test":
        lab, ids = T1.test_labels(task)
        SEG.gt_for_views = T1.gt_patch(task, lab, ids, "test")
    try:
        if task == "pastis":
            cdir = out / "classmaps"
            if not (cdir / "decode.json").exists():
                VT.decode_codes(task, T1.ARM, np.asarray(codes), views, cdir, tok=tok, device="cuda")
            tta, k8 = T1.pastis_counts(np.load(cdir / "classmaps.npy", mmap_mode="r"), views.k.values)
            np.save(out / "counts_tta64.npy", tta)
            np.save(out / "counts_k8.npy", k8)
            k0 = views.k.values == 0
            v0 = views[k0]
            sc = SEG.score(task, T1.ARM, np.ascontiguousarray(codes[k0]), v0, device="cuda", tok=tok,
                           return_pred=True)
            chk = {"k8": bool(np.array_equal(sc["pred"], np.stack([T1.pred_of(c, np.ones(nc)) for c in k8])))}
            sids = v0.sample_id.tolist()
            resumed = []
        else:
            K = codes.shape[1]
            part = out / "partial"
            st = resume_state(part, dec, gpu)
            cK = np.load(part / f"cK_{st['j_done']:02d}.npy") if st["j_done"] > 0 else None
            cE = np.load(part / "cE.npy") if st["j_done"] >= 8 else None
            if st["j_done"]:
                print(f"  {dec}: resumed after sample {st['j_done']}/{K}, validity {st['validity']}", flush=True)
            for j in range(st["j_done"], K):
                pr = SEG.score(task, T1.ARM, np.ascontiguousarray(codes[:, j:j + 1]), views, device="cuda", tok=tok,
                               return_pred=True)["pred"]
                if cK is None:
                    cK = np.zeros((pr.shape[0], nc) + pr.shape[1:], np.uint8)
                for c in range(nc):
                    cK[:, c] += (pr == c)
                if j == 7:
                    cE = cK.copy()
                    save_npy(part / "cE.npy", cE)
                if (j + 1) % SAVE_EVERY == 0 or j + 1 == K:
                    save_npy(part / f"cK_{j + 1:02d}.npy", cK)       # named by its count: the state names the file
                    st["j_done"] = j + 1
                    save_state(part, st)
                    for f in part.glob("cK_*.npy"):
                        if f.name != f"cK_{j + 1:02d}.npy":
                            f.unlink()
                print(f"  {dec}: sample {j + 1}/{K}, {time.time() - t0:.0f} s", flush=True)
                die_hook("C15V_DIE_AFTER_SAMPLE", j + 1)
            samples = list(dict.fromkeys(views.sample_id.tolist()))
            pos = views.sample_id.map({s_: n for n, s_ in enumerate(samples)}).to_numpy()
            vch = int(os.environ.get("C15V_VCHUNK", VCHUNK[task]))
            if "C15V_VCHUNK" not in os.environ and vch % {"cloudsen12": 4, "kurosiwo": 64}[task]:
                raise RuntimeError(f"validity chunk {vch} is not a multiple of the scorer's chunk")
            starts = list(range(0, len(samples), vch))
            chk = {}
            for nm, kk, arr in (("k8", 8, cE), (f"k{K}", K, cK)):
                v = st["validity"].setdefault(nm, {"chunks_done": 0, "equal": True})
                for ci in range(v["chunks_done"], len(starts)):
                    s0, s1 = starts[ci], min(starts[ci] + vch, len(samples))
                    rows = np.flatnonzero((pos >= s0) & (pos < s1))
                    if rows[-1] - rows[0] + 1 != len(rows):
                        raise RuntimeError(f"the views of samples {s0}-{s1} are not one block of rows")
                    sc = SEG.score(task, T1.ARM, np.ascontiguousarray(codes[rows, :kk]), views.iloc[rows], device="cuda",
                                   tok=tok, return_pred=True)
                    eq = bool(np.array_equal(sc["pred"], np.stack([T1.pred_of(arr[i], np.ones(nc)) for i in range(s0, s1)])))
                    v["equal"] = bool(v["equal"] and eq)
                    v["chunks_done"] = ci + 1
                    save_state(part, st)
                    print(f"  {dec}: validity {nm} chunk {ci + 1}/{len(starts)} equal {eq}, {time.time() - t0:.0f} s",
                          flush=True)
                    die_hook("C15V_DIE_AFTER_CHUNK", sum(x["chunks_done"] for x in st["validity"].values()))
                chk[nm] = v["equal"]
            np.save(out / f"counts_k{K}.npy", cK)
            np.save(out / "counts_k8.npy", cE)
            sids = samples
            resumed = st.get("resumed", [])
    finally:
        SEG.gt_for_views = orig
    meta = {"dec": str(dec), "task": task, "split": split,
            "record": {k: rec[k] for k in ("config", "checkpoint", "init_from", "k", "precision", "seed", "temperature",
                                           "variant", "root", "gpu", "seconds", "fork_commit") if k in rec},
            "record_sha256": sha_file(dec / "record.json"), "codes_sha256": sha_file(dec / "codes.npy"),
            "local_root": str(ROOT[(split, task)]), "samples": [str(s) for s in sids],
            "validity4_plain_equals_scorer": chk, "pass": bool(all(chk.values())), "gpu": gpu, "resumed": resumed,
            "seconds": time.time() - t0, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_sha256": sha_file(Path(__file__)), "t1_test_read_sha256": sha_file(Path(T1.__file__))}
    (out / "counts.json").write_text(json.dumps(meta, indent=1) + "\n")
    for f in (out / "partial").glob("c[KE]*.npy"):              # the counts are written: the partial arrays go
        f.unlink()
    print(json.dumps({k: v for k, v in meta.items() if k != "samples"}), flush=True)
    return 0 if meta["pass"] else 1


def cmd_compare(a) -> int:
    """Two count dirs of one decode: cells and plain-vote pixels that differ, per count file."""
    A, B = Path(a.a), Path(a.b)
    ja, jb = (json.loads((d / "counts.json").read_text()) for d in (A, B))
    if ja["samples"] != jb["samples"]:
        raise SystemExit("the two count dirs hold different samples")
    nc = T1.NC[ja["task"]]
    res = {"a": str(A), "b": str(B), "gpu_a": ja["gpu"], "gpu_b": jb["gpu"], "files": {}}
    for f in sorted(p.name for p in A.glob("counts_*.npy")):
        x, y = np.load(A / f, mmap_mode="r"), np.load(B / f, mmap_mode="r")
        cells = vote = pix = 0
        for i in range(len(x)):
            xi, yi = np.asarray(x[i]), np.asarray(y[i])
            cells += int((xi != yi).sum())
            pix += int(xi[0].size)
            vote += int((T1.pred_of(xi, np.ones(nc)) != T1.pred_of(yi, np.ones(nc))).sum())
        res["files"][f] = {"cells_differ": cells, "cells": int(np.prod(x.shape)), "vote_pixels_differ": vote,
                           "pixels": pix}
    print(json.dumps(res, indent=1), flush=True)
    return 0


def cmd_selftest(a) -> int:
    from eo.data import seg_dataset as SD
    ok = True

    def case(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}", flush=True)

    recs = sorted(r for d in a.dec_root for r in Path(d).glob("*/*/full_k*/record.json")
                  if re.fullmatch(r"[sm]4[2-6]-(c12|ks|p7|p7ben)", r.parents[2].name))
    case(f"{len(recs)} decode records found under {', '.join(a.dec_root)}", len(recs) > 0)
    for r in recs:
        rec = json.loads(r.read_text())
        split, task = rec["split"], rec["task"]
        shape = np.load(r.parent / "codes.npy", mmap_mode="r").shape
        probs = check_record(rec, shape, split)
        case(f"{r.parent}: one of C1.5's decodes{'' if not probs else ' (' + '; '.join(probs) + ')'}", not probs)
        try:
            v = views_of(task, split, rec)
            case(f"{r.parent}: all {len(v)} views resolve under {ROOT[(split, task)]}", len(v) == N_VIEWS[(split, task)])
        except SystemExit as e:
            case(f"{r.parent}: views resolve ({e})", False)
    # one control per field, on the first record of each task
    seen = set()
    for r in recs:
        rec = json.loads(r.read_text())
        if rec["task"] in seen:
            continue
        seen.add(rec["task"])
        shape = np.load(r.parent / "codes.npy", mmap_mode="r").shape
        split = rec["split"]
        broken = {f: (lambda x, f=f: x.__setitem__(f, "x")) for f in FIXED}
        broken.update({
            "split": lambda x: x.__setitem__("split", "val" if split == "test" else "test"),
            "frames": lambda x: x.__setitem__("frames", "p1"),
            "k": lambda x: x.__setitem__("k", 64),
            "gpu": lambda x: x.__setitem__("gpu", "NVIDIA L40S"),
            "views (one dropped)": lambda x: x.__setitem__("views", x["views"][:-1]),
            "views (one repeated)": lambda x: x.__setitem__("views", x["views"][:-1] + x["views"][:1]),
            "root": lambda x: x.__setitem__("root", "/x/a2_seg/geobench2_other"),
            "allow_test": lambda x: x.__setitem__("allow_test", not x.get("allow_test")),
        })
        for name, f in broken.items():
            b = copy.deepcopy(rec)
            f(b)
            case(f"control {rec['task']}: {name} broken is refused", bool(check_record(b, shape, split)))
        case(f"control {rec['task']}: codes of another K are refused",
             bool(check_record(rec, (shape[0], shape[1] + 1, shape[2]), split)))
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        lab, ids = T1.test_labels(task)
        ds = SD.SegDataset(SD.SegSpec(task, T1.ARM, FRAMES[task], "test", root=T1.TROOT), allow_test=True)
        k = T1.key(task)
        have = {k(i) for i in ids}
        miss = [s for s in dict.fromkeys(ds.views.sample_id.tolist()) if k(s) not in have]
        case(f"{task}: T1's test labels ({len(ids)}) cover all {ds.views.sample_id.nunique()} test samples", not miss)
        for split in ("val",):
            dv = SD.SegDataset(SD.SegSpec(task, T1.ARM, FRAMES[task], split, root=ROOT[(split, task)]))
            case(f"{task}: {len(dv.views)} {split} views under {ROOT[(split, task)]}, "
                 f"{N_VIEWS[(split, task)]} expected", len(dv.views) == N_VIEWS[(split, task)])
    print(f"selftest {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["counts", "compare", "selftest"])
    ap.add_argument("--dec")
    ap.add_argument("--out")
    ap.add_argument("--expect-gpu")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--dec-root", action="append", default=[])
    a = ap.parse_args()
    if a.cmd == "counts" and not (a.dec and a.out and a.expect_gpu):
        ap.error("counts needs --dec, --out and --expect-gpu")
    sys.exit({"counts": cmd_counts, "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a))


if __name__ == "__main__":
    main()
