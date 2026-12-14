#!/usr/bin/env python
"""Paper C Thread 1, C1.5's test read (docs/plans/paper_c_thread1.md, C1.5, "The test read's rule", written 14 Dec 2026,
18:25, before any C1.5 test score; `a2seg` env, CPU).

    python eo/experiments/paper_c/c15_test_read.py check [--out DIR]
    python eo/experiments/paper_c/c15_test_read.py read --subsets FILE --subsets-sha SHA [--out DIR]

THE RULE (the plan's, summarised; the plan is the authority):
  models   S and M1', seeds 42-46 each, at the test decodes' checkpoints (the test kit's job script names them).
  cells    BEN S2, BEN S1+S2, PASTIS-7, CloudSen12, KuroSiwo.
  maps     each task's headline as T1's: PASTIS-7 the stack (TTA-64 frequency-corrected), CloudSen12 and KuroSiwo K = 40
           frequency-corrected, each at the refit's alpha for its task (c15v/alpha/alpha.json, one alpha for both rows).
           mIoU is GEO-Bench-2's at native resolution, the confusion summed over the samples (PASTIS ignores void),
           through T1's own functions (t1_test_read: test_labels, lookup, cms_of, miou, mean_of) on the test votes.
  BEN      K = 64 at view 0, macro F1 at 0.5 on the marginal over the 19 classes (eo.eval.ben.f1_macro_tm on
           marginal > 0.5, eval_ben.py's marginal_macro_f1_at_0.5). Test labels from GEO-Bench-2's own BEN v2 file,
           read in this process only.
  reported each model's value; each row's five-seed mean and sample SD; M1''s mean minus S's; a 95% interval on each
           row's mean (sample bootstrap, 1,000 resamples, seed 0, the five models resampled together: T1's mean_of);
           on all test samples (the headline) and on the test samples with no spatial overlap (--subsets).
  beside   the maps' plain vote (alpha 0), T1's alpha and K = 8 plain; GEO-Bench-2's leaderboard as T1 reads it (and
           BEN v2 from the same snapshot); T1's specialists' test numbers. Not ruled.
  No verdict changes (M1' is the headline). Nothing is chosen on test. Read once.

VALIDITY, checked before any test label is opened (the read refuses otherwise): every count passes validity 4, split
test, on the TITAN V, by c15_votes.py (its SHA-256), tied to its decode by SHA-256, from the checkpoint the test kit
names; every BEN decode is the kit's valid K = 64 decode at view 0, fp32, test role, prompts only, its npz by SHA-256;
the alpha file is the refit's read (its rule and script); the subsets file matches the SHA-256 given.

check   (no C1.5 test label is read; nothing of C1.5 is scored), each case with a control that must fail:
  K1  T1's test read reproduced from T1's stored test counts through this script's path: every per-model measure
      within 1e-6 of a2_seg/t1/read.json, and the PASTIS-7 row's two-model mean (mean_of); control: the labels one
      sample off move a value by more than 1 point;
  K2  the BEN path on val: S s42's stored val K = 64 decodes (benv2/opt/decodes/t1bs_s42_20261205_1312) reproduce
      their marginal_macro_f1_at_0.5 within 1e-9 with labels read here from GEO-Bench-2's file, and those labels equal
      the npz's truth and labels19.npy; controls: labels one row off differ; asking test labels for val rows (and val
      labels for test rows) is refused before any label is parsed;
  K3  the validity rules refuse each planted fault (count: pass False, validity 4 False, split val, another card,
      another vote script, a wrong checkpoint, a codes hash off, a decode record at split val; BEN: bf16, view 1,
      K = 8, role val, an npz hash off;
      alpha: another rule, another script, two cards) and accept the real records;
  K4  the read's inputs: all 30 counts and all 20 BEN decodes pass validity (no label opened);
  K5  the arithmetic: the subset restriction with every id equals the whole; an unknown id is refused; the row
      statistics on made-up numbers.
read refuses unless check.json passes for this very script (its SHA-256).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SEGX = REPO / "eo/experiments/segmentation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SEGX))
import t1_test_read as T1                     # noqa: E402

T = Path("/data/enric/reports/paper_c/thread1")
TVOTES = T / "c15t/votes"
TDEC = T / "c15t/dec"
TVALID = T / "c15t/valid"
ALPHA_JSON = T / "c15v/alpha/alpha.json"
OUT = T / "c15t/read"
TJOB = Path("/data/enric/rcp_n6/c15t/jobs/t1t_dec.sh")
PL = "/mnt/lts4-students/scratch/students/guasch/mor-eo-rcp/runs/pretrain"
BEN_INDEX = Path("/data/enric/data/geobench2/benv2/tok/index.parquet")
BEN_LABELS19 = Path("/data/enric/data/geobench2/benv2/tok/labels19.npy")
BEN_VAL_REF = Path("/data/enric/reports/benv2/opt/decodes/t1bs_s42_20261205_1312/checkpoint-3756/k64")
VOTE_SCRIPT_SHA = "fdcb9e459d7d0d627a4f8218172b0da5cf5a8a50b0a92d5d3d5c931dbf67901c"   # c15_votes.py at f63d86d
ALPHA_SCRIPT_SHA = "c5f77ddff259bd298a99b9b83d5667e6c2ce56f4b90a2fc58ad5c9fdb77d9208"  # c15_alpha.py at e7316aa
ALPHA_RULE = "docs/plans/paper_c_thread1.md, C1.5, The α refit (pre-registered 13 Dec 2026, 16:48)"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ROWS = ("s", "m")
ROW_NAME = {"s": "S", "m": "M1′"}
SEEDS = (42, 43, 44, 45, 46)
MAPS = ("pastis", "cloudsen12", "kurosiwo")
GRP = {"pastis": "p7ben", "cloudsen12": "c12", "kurosiwo": "ks"}
HEAD_SRC = {"pastis": "tta64", "cloudsen12": "k40", "kurosiwo": "k40"}
N_TEST = {"pastis": 496, "cloudsen12": 975, "kurosiwo": 2000, "benv2": 4000}
BEN_CONDS = ("S2", "S1S2")
BEN_ROWS = (24000, 28000)            # the token index's test rows (row == tortilla position, checked)
CARD = "NVIDIA TITAN V"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ================================================================================================ the models
def kit_models(job_script: Path = TJOB) -> dict:
    """The test kit's model lines: key -> (dir under runs/pretrain, checkpoint, weights SHA-256)."""
    import re
    out = {}
    for m in re.finditer(r'^M\[([sm]4[2-6]:\w+)\]="(\S+) (\S+) ([0-9a-f]{64})"$', job_script.read_text(), re.M):
        out[m.group(1)] = (m.group(2), m.group(3), m.group(4))
    want = {f"m{s}:any" for s in SEEDS} | {f"s{s}:{t}" for s in SEEDS for t in ("pastis", "cloudsen12", "kurosiwo",
                                                                            "benS2", "benS1S2")}
    if set(out) != want:
        raise SystemExit(f"{job_script}: model keys {sorted(set(out) ^ want)} differ from the 30 expected")
    return out


def checkpoint_of(M: dict, row: str, seed: int, what: str) -> str:
    d, ck, _ = M[f"m{seed}:any"] if row == "m" else M[f"s{seed}:{what}"]
    return f"{PL}/{d}/{ck}"


# ================================================================================================ validity (pure)
def map_faults(meta: dict, task: str, want_ck: str, dec_sha: dict = None, dec_record: dict = None) -> list:
    """A test count's faults (empty: valid). dec_sha: {"codes": sha, "record": sha} recomputed from the decode;
    dec_record: the decode's own record.json (the count's `record` is a subset of it, without the split)."""
    f = []
    if meta.get("split") != "test" or meta.get("task") != task:
        f.append(f"split {meta.get('split')} task {meta.get('task')}")
    v = meta.get("validity4_plain_equals_scorer")
    if meta.get("pass") is not True or not isinstance(v, dict) or not v or not all(x is True for x in v.values()):
        f.append(f"validity 4: pass {meta.get('pass')} {v}")
    if meta.get("gpu") != CARD:
        f.append(f"card {meta.get('gpu')}")
    if meta.get("script_sha256") != VOTE_SCRIPT_SHA:
        f.append(f"vote script {str(meta.get('script_sha256'))[:12]}")
    if (meta.get("record") or {}).get("checkpoint") != want_ck:
        f.append(f"checkpoint {(meta.get('record') or {}).get('checkpoint')}, not the kit's {want_ck}")
    if dec_record is not None:
        if dec_record.get("split") != "test":
            f.append(f"decode split {dec_record.get('split')}")
        if dec_record.get("checkpoint") != want_ck:
            f.append(f"decode checkpoint {dec_record.get('checkpoint')}")
    if dec_sha is not None:
        if dec_sha.get("codes") != meta.get("codes_sha256"):
            f.append("codes.npy differs from the count's codes_sha256")
        if dec_sha.get("record") != meta.get("record_sha256"):
            f.append("record.json differs from the count's record_sha256")
    return f


def ben_faults(js: dict, cond: str, want_ck: str, npz_sha: str = None) -> list:
    f = []
    want = {"mode": "prompts_only", "role": "test", "view": 0, "condition": cond, "n": N_TEST["benv2"], "k": 64,
            "autocast": "none", "limit": None, "checkpoint": want_ck}
    for k, v in want.items():
        if js.get(k) != v:
            f.append(f"{k} {js.get(k)!r}, not {v!r}")
    if not str(js.get("gpu", "")).startswith("NVIDIA A100"):
        f.append(f"card {js.get('gpu')}")
    if npz_sha is not None and npz_sha != js.get("npz_sha256"):
        f.append("the npz differs from its npz_sha256")
    return f


def alpha_faults(a: dict) -> list:
    f = []
    if a.get("rule") != ALPHA_RULE:
        f.append(f"rule {a.get('rule')!r}")
    if a.get("script_sha256") != ALPHA_SCRIPT_SHA:
        f.append(f"alpha script {str(a.get('script_sha256'))[:12]}")
    if a.get("one_card") is not True:
        f.append(f"cards {a.get('gpus')}")
    al = a.get("alpha") or {}
    if set(al) != set(MAPS) or any(al[t] not in ALPHAS for t in al):
        f.append(f"alpha {al}")
    for t in MAPS:
        r = (a.get("tasks") or {}).get(t) or {}
        if r.get("alpha") != al.get(t) or r.get("models") != 10:
            f.append(f"{t}: alpha {r.get('alpha')} models {r.get('models')}")
    return f


# ================================================================================================ units
def map_unit(row: str, seed: int, task: str, M: dict, hash_decode: bool = True) -> dict:
    d = TVOTES / f"{row}{seed}-{GRP[task]}" / task
    meta = json.loads((d / "counts.json").read_text())
    dec = Path(meta["dec"])
    sh = {"codes": sha_file(dec / "codes.npy"), "record": sha_file(dec / "record.json")} if hash_decode else None
    rec = json.loads((dec / "record.json").read_text())
    faults = map_faults(meta, task, checkpoint_of(M, row, seed, task), sh, rec)
    for src in {HEAD_SRC[task], "k8"}:
        if not (d / f"counts_{src}.npy").exists():
            faults.append(f"counts_{src}.npy missing")
    if len(meta.get("samples", [])) != N_TEST[task]:
        faults.append(f"{len(meta.get('samples', []))} samples, not {N_TEST[task]}")
    return {"dir": str(d), "meta": meta, "dec_record": rec, "faults": faults}


def ben_unit(row: str, seed: int, cond: str, M: dict) -> dict:
    want_ck = checkpoint_of(M, row, seed, f"ben{cond}")
    ck = want_ck.rsplit("/", 1)[1]
    hits = sorted((TDEC / f"{row}{seed}-p7ben" / "ben").glob(f"*/{ck}/test_k64/{cond}.npz"))
    if len(hits) != 1:
        return {"npz": None, "faults": [f"{len(hits)} decodes found for {ck} {cond}"]}
    npz = hits[0]
    js = json.loads(npz.with_suffix(".json").read_text())
    faults = ben_faults(js, cond, want_ck, sha_file(npz))
    kv = TVALID / f"{row}{seed}-p7ben.json"
    if not kv.exists() or json.loads(kv.read_text()).get("valid") is not True:
        faults.append(f"{kv.name}: the kit's validity record is missing or not valid")
    return {"npz": str(npz), "json": js, "faults": faults}


def all_units(M: dict, hash_decode: bool = True) -> dict:
    units = {"maps": {}, "ben": {}}
    for task in MAPS:
        for row in ROWS:
            for seed in SEEDS:
                units["maps"][f"{task}/{row}{seed}"] = map_unit(row, seed, task, M, hash_decode)
    for cond in BEN_CONDS:
        for row in ROWS:
            for seed in SEEDS:
                units["ben"][f"{cond}/{row}{seed}"] = ben_unit(row, seed, cond, M)
    return units


def unit_faults(units: dict) -> list:
    return [f"{k}: {'; '.join(u['faults'])}" for g in units.values() for k, u in g.items() if u["faults"]]


# ================================================================================================ BEN labels
def ben_labels(rows: np.ndarray, split: str) -> np.ndarray:
    """(n, 19) int8 labels of the given token-index rows, read from GEO-Bench-2's BEN v2 tortilla (its `labels` column)
    in this process. The rows' split is checked from the metadata BEFORE any label is parsed."""
    import pandas as pd
    from eo.geobench import benv2 as B
    ix = pd.read_parquet(BEN_INDEX).set_index("row")
    rows = np.asarray(rows, dtype=np.int64)
    pos = ix.loc[rows, "pos"].to_numpy()
    if not (ix.loc[rows, "split"].to_numpy() == split).all():
        raise ValueError(f"rows outside the index's {split} split were asked for")
    df = B._taco()
    sp = pd.Series(df["tortilla:data_split"].values).map(B.SPLIT_NAMES).to_numpy()
    if not (sp[pos] == split).all():
        raise ValueError(f"positions outside the tortilla's {split} split were asked for")
    pid = np.asarray([str(x) for x in df["patch_id"].values])
    if not (pid[pos] == ix.loc[rows, "patch_id"].to_numpy()).all():
        raise ValueError("the token index's patch ids differ from the tortilla's at these positions")
    return np.stack([B.multi_hot(list(df["labels"].values[p])) for p in pos]).astype(np.int8)


def ben_value(y: np.ndarray, marginal: np.ndarray) -> float:
    from eo.eval import ben as E
    return float(E.f1_macro_tm(np.asarray(y, bool), np.asarray(marginal) > 0.5)["macro_f1"]) * 100


def ben_row(ys_ms: list, sel: np.ndarray = None) -> dict:
    """ys_ms: [(y, marginal)] of the five models on the same rows; sel: the rows kept (indices), or None for all."""
    pairs = [(y if sel is None else y[sel], m if sel is None else m[sel]) for y, m in ys_ms]
    vals = [ben_value(y, m) for y, m in pairs]
    n = len(pairs[0][0])
    v = np.array([np.mean([ben_value(y[i], m[i]) for y, m in pairs]) for i in T1.boot_idx(n)])
    return {"mean": float(np.mean(vals)), "sd": float(st.stdev(vals)), "values": vals,
            "lo95": float(np.percentile(v, 2.5)), "hi95": float(np.percentile(v, 97.5)), "n": int(n)}


# ================================================================================================ maps
def map_measures(task: str, alpha_refit: float) -> dict:
    src = HEAD_SRC[task]
    return {"headline": (src, float(alpha_refit)), "plain": (src, 0.0),
            "t1_alpha": (src, float(T1.ALPHA[task][T1.HEADLINE[task]])), "k8_plain": ("k8", 0.0)}


def model_cms(task: str, d: Path, lab: np.ndarray, measures: dict) -> dict:
    out, done = {}, {}
    for name, (src, al) in measures.items():
        if (src, al) not in done:
            done[(src, al)] = T1.cms_of(task, np.load(d / f"counts_{src}.npy", mmap_mode="r"), lab, al)
        out[name] = done[(src, al)]
    return out


def map_row(task: str, cms: list, sel: np.ndarray = None) -> dict:
    """cms: the five models' per-sample confusions (same samples, same order); sel: the samples kept, or None."""
    use = [c if sel is None else c[sel] for c in cms]
    vals = [float(T1.miou(c.sum(0), T1.IGN[task])) * 100 for c in use]
    m = T1.mean_of(task, use)
    return {"mean": m["mIoU"], "sd": float(st.stdev(vals)), "values": vals, "lo95": m["lo95"], "hi95": m["hi95"],
            "n": int(m["n"])}


def subset_index(ids: list, keep: list) -> np.ndarray:
    pos = {str(s): i for i, s in enumerate(ids)}
    bad = [s for s in keep if str(s) not in pos]
    if bad:
        raise ValueError(f"{len(bad)} subset ids are not among the samples, e.g. {bad[:3]}")
    return np.sort(np.asarray([pos[str(s)] for s in keep], dtype=np.int64))


# ================================================================================================ leaderboard
def leaderboard(task: str) -> dict:
    if task in MAPS:
        return T1.leaderboard(task)
    import pandas as pd
    out = {}
    for tag, sub, mode in (("full_ft", T1.LB_MAIN, "full_ft"), ("full_ft_sar", T1.LB_SAR, "full_ft"),
                           ("frozen", T1.LB_FROZEN, "frozen")):
        d = pd.read_csv(T1.LB / sub / "results_and_parameters.csv")
        d = d[(d.dataset == "benv2") & (d.frozen_or_full_ft == mode) & (d.partition_name == "default")]
        g = d.groupby("backbone")["test metric"].agg(["mean", "std", "count"]).reset_index()
        g["mean"], g["std"] = g["mean"] * 100, g["std"] * 100
        out[tag] = sorted(({"model": r.backbone, "mean": float(r["mean"]), "sd": float(r["std"]), "n": int(r["count"])}
                           for _, r in g.iterrows()), key=lambda x: -x["mean"])
    return out


def beside_lb(x: dict, lb: dict) -> dict:
    p = {"mIoU": x["mean"], "lo95": x["lo95"], "hi95": x["hi95"]}
    tml = [e for e in lb["full_ft"] if e["model"] == "terramind_v1_large"]
    return {"place_full_ft": T1.place(p, lb["full_ft"]), "place_frozen": T1.place(p, lb["frozen"]),
            "terramind_l": tml[0]["mean"] if tml else None,
            "best_full_ft": lb["full_ft"][0] if lb["full_ft"] else None}


# ================================================================================================ the read
def cmd_read(a) -> int:
    out = Path(a.out)
    ck = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
    if ck.get("pass") is not True or ck.get("script_sha256") != sha_file(Path(__file__)):
        raise SystemExit("check.json does not pass for this script: the read stays closed")
    if (out / "read.json").exists():
        raise SystemExit(f"{out / 'read.json'} exists: the test is read once")
    subsets = Path(a.subsets)
    if sha_file(subsets) != a.subsets_sha:
        raise SystemExit(f"{subsets}: SHA-256 differs from the one given")
    sub = json.loads(subsets.read_text())
    alpha = json.loads(ALPHA_JSON.read_text())
    fa = alpha_faults(alpha)
    M = kit_models()
    units = all_units(M)
    faults = unit_faults(units) + [f"alpha: {x}" for x in fa]
    if faults:
        raise SystemExit("validity: " + " | ".join(faults))
    # ---- every check passed: labels are opened from here on
    res = {"rule": "docs/plans/paper_c_thread1.md, C1.5, The test read's rule (written 14 Dec 2026, 18:25)",
           "alpha": alpha["alpha"], "alpha_file": str(ALPHA_JSON), "alpha_sha256": sha_file(ALPHA_JSON),
           "subsets": str(subsets), "subsets_sha256": a.subsets_sha, "script_sha256": sha_file(Path(__file__)),
           "t1_test_read_sha256": sha_file(Path(T1.__file__)), "cells": {}, "models": {}}
    t1read = json.loads((T1.OUT / "read.json").read_text())
    for task in MAPS:
        lab_all, ids_all = T1.test_labels(task)
        meas = map_measures(task, alpha["alpha"][task])
        cms, samples0 = {}, None
        for row in ROWS:
            for seed in SEEDS:
                u = units["maps"][f"{task}/{row}{seed}"]
                samples = u["meta"]["samples"]
                if samples0 is None:
                    samples0 = samples
                elif samples != samples0:
                    raise SystemExit(f"{u['dir']}: its samples are not the first model's, in order")
                lab = T1.lookup(task, lab_all, ids_all, samples)
                cms[f"{row}{seed}"] = model_cms(task, Path(u["dir"]), lab, meas)
                print(f"{task} {row}{seed}: counted", flush=True)
        keep = subset_index(samples0, sub[task]["no_overlap"])
        cell = {"measures": {k: {"source": v[0], "alpha": v[1]} for k, v in meas.items()}, "n_all": len(samples0),
                "n_no_overlap": int(len(keep)), "rows": {}}
        for name in meas:
            for row in ROWS:
                five = [cms[f"{row}{s}"][name] for s in SEEDS]
                cell["rows"].setdefault(name, {})[row] = {"all": map_row(task, five), "no_overlap": map_row(task, five, keep)}
            r = cell["rows"][name]
            for setn in ("all", "no_overlap"):
                r[f"m_minus_s_{setn}"] = r["m"][setn]["mean"] - r["s"][setn]["mean"]
        lb = leaderboard(task)
        cell["leaderboard"] = {row: beside_lb(cell["rows"]["headline"][row]["all"], lb) for row in ROWS}
        cell["t1"] = t1read["rows"].get(task)
        res["cells"][task] = cell
    import pandas as pd
    ix = pd.read_parquet(BEN_INDEX)
    test_rows = ix[ix.split == "test"].row.to_numpy()
    if not (np.array_equal(test_rows, np.arange(*BEN_ROWS))):
        raise SystemExit("BEN's test rows are not 24000-27999")
    y = ben_labels(test_rows, "test")
    lb = leaderboard("benv2")
    for cond in BEN_CONDS:
        cell = {"rows": {}, "n_all": int(len(test_rows))}
        ym = {}
        for row in ROWS:
            for seed in SEEDS:
                u = units["ben"][f"{cond}/{row}{seed}"]
                z = np.load(u["npz"])
                if not np.array_equal(z["rows"], test_rows):
                    raise SystemExit(f"{u['npz']}: its rows are not the test rows in order")
                ym[f"{row}{seed}"] = (y, z["marginal"].astype(np.float64))
        keep = subset_index([str(r) for r in test_rows], [str(r) for r in sub["benv2"]["no_overlap"]])
        cell["n_no_overlap"] = int(len(keep))
        for row in ROWS:
            five = [ym[f"{row}{s}"] for s in SEEDS]
            cell["rows"][row] = {"all": ben_row(five), "no_overlap": ben_row(five, keep)}
        for setn in ("all", "no_overlap"):
            cell[f"m_minus_s_{setn}"] = cell["rows"]["m"][setn]["mean"] - cell["rows"]["s"][setn]["mean"]
        cell["leaderboard"] = {row: beside_lb(cell["rows"][row]["all"], lb) for row in ROWS}
        res["cells"][f"ben_{cond}"] = cell
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read.md").write_text(render(res))
    print(render(res), flush=True)
    return 0


def render(res: dict) -> str:
    L = ["# C1.5's test read", "", f"Rule: {res['rule']}. α (the refit's): {res['alpha']}.", "",
         "| cell | measure | set | n | S mean (SD) [95%] | M1′ mean (SD) [95%] | M1′ − S |", "|---|---|---|---|---|---|---|"]
    for c, cell in res["cells"].items():
        if c.startswith("ben_"):
            items = [("macro F1 @0.5, K = 64", cell["rows"], cell)]
        else:
            items = [(n, cell["rows"][n], cell["rows"][n]) for n in cell["measures"]]
        for name, rows, dif in items:
            for setn in ("all", "no_overlap"):
                s, m = rows["s"][setn], rows["m"][setn]
                L.append(f"| {c} | {name} | {setn} | {s['n']} | {s['mean']:.2f} ({s['sd']:.2f}) [{s['lo95']:.2f}, "
                         f"{s['hi95']:.2f}] | {m['mean']:.2f} ({m['sd']:.2f}) [{m['lo95']:.2f}, {m['hi95']:.2f}] | "
                         f"{dif[f'm_minus_s_{setn}']:+.2f} |")
    L += ["", "Each model (all test samples, the headline measure):", ""]
    for c, cell in res["cells"].items():
        rows = cell["rows"] if c.startswith("ben_") else cell["rows"]["headline"]
        L.append(f"- {c}: " + "; ".join(f"{ROW_NAME[r]} " + ", ".join(f"{v:.2f}" for v in rows[r]["all"]["values"])
                                         for r in ROWS))
    L += ["", "Leaderboard (GEO-Bench-2 snapshot 2025-11-20, beside, not ruled):", ""]
    for c, cell in res["cells"].items():
        for r in ROWS:
            b = cell["leaderboard"][r]
            best = b["best_full_ft"]
            L.append(f"- {c} {ROW_NAME[r]}: rank {b['place_full_ft']['rank']} of {b['place_full_ft']['of']} (full FT), "
                     f"{b['place_frozen']['rank']} of {b['place_frozen']['of']} (frozen); TerraMind-L "
                     f"{b['terramind_l']}; best {best['model'] if best else None} {best['mean'] if best else None}")
    return "\n".join(L) + "\n"


# ================================================================================================ the check
def cmd_check(a) -> int:
    out = Path(a.out)
    cases, ok = [], True

    def case(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        cases.append({"case": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'} {name}: {detail}", flush=True)

    # K1: T1's test read reproduced through this script's path
    t1 = json.loads((T1.OUT / "read.json").read_text())
    worst, ctl_moved, cms_p = 0.0, 0.0, []
    for name, m in T1.MODELS.items():
        task = m["task"]
        d = T1.VOTES / name
        meta = json.loads((d / "counts.json").read_text())
        lab_all, ids_all = T1.test_labels(task)
        lab = T1.lookup(task, lab_all, ids_all, meta["samples"])
        for meas, al in T1.ALPHA[task].items():
            src = T1.SOURCE[meas]
            cm = model_cms(task, d, lab, {meas: (src, al)})[meas]
            got = float(T1.miou(cm.sum(0), T1.IGN[task])) * 100
            worst = max(worst, abs(got - t1["models"][name][meas]["mIoU"]))
            if meas == T1.HEADLINE[task] and task == "pastis":
                cms_p.append(cm)
        src, al = T1.SOURCE[T1.HEADLINE[task]], T1.ALPHA[task][T1.HEADLINE[task]]
        cm_bad = model_cms(task, d, np.roll(lab, 1, axis=0), {"x": (src, al)})["x"]
        ctl_moved = max(ctl_moved, abs(float(T1.miou(cm_bad.sum(0), T1.IGN[task])) * 100
                                       - t1["models"][name][T1.HEADLINE[task]]["mIoU"]))
    row_p = T1.mean_of("pastis", cms_p)["mIoU"]
    row_ref = t1["rows"]["pastis"][T1.HEADLINE["pastis"]]["mIoU"]
    case("K1 T1's test read reproduced", worst < 1e-6 and abs(row_p - row_ref) < 1e-6,
         f"largest per-model difference {worst:.2e}; PASTIS-7 row {row_p:.6f} vs {row_ref:.6f}")
    case("K1 control: labels one sample off move a value by > 1 point", ctl_moved > 1.0, f"{ctl_moved:.2f} points")

    # K2: the BEN path on val
    import pandas as pd
    lab19 = np.load(BEN_LABELS19, mmap_mode="r")
    worst_b, eq_truth, eq_l19, ctl_b = 0.0, True, True, 0.0
    for cond in BEN_CONDS:
        z = np.load(BEN_VAL_REF / f"{cond}.npz")
        ref = json.loads((BEN_VAL_REF / f"{cond}.json").read_text())["marginal_macro_f1_at_0.5"] * 100
        y = ben_labels(z["rows"], "val")
        eq_truth &= bool(np.array_equal(y.astype(bool), z["truth"].astype(bool)))
        eq_l19 &= bool(np.array_equal(y, np.asarray(lab19[z["rows"]])))
        worst_b = max(worst_b, abs(ben_value(y, z["marginal"]) - ref))
        ctl_b = max(ctl_b, abs(ben_value(np.roll(y, 1, axis=0), z["marginal"]) - ref))
    case("K2 BEN path on val", worst_b < 1e-9 and eq_truth and eq_l19,
         f"largest difference {worst_b:.2e}; labels = npz truth {eq_truth}; = labels19 {eq_l19}")
    case("K2 control: labels one row off differ", ctl_b > 1.0, f"{ctl_b:.2f} points")
    ix = pd.read_parquet(BEN_INDEX)
    for ask, rows in (("test", ix[ix.split == "val"].row.to_numpy()[:4]), ("val", ix[ix.split == "test"].row.to_numpy()[:4])):
        try:
            ben_labels(rows, ask)
            refused = False
        except ValueError:
            refused = True
        case(f"K2 control: {ask} labels asked for {'val' if ask == 'test' else 'test'} rows are refused", refused)

    # K3: validity rules on planted faults
    M = kit_models()
    u = map_unit("m", 43, "cloudsen12", M, hash_decode=False)
    meta, ck, drec = u["meta"], checkpoint_of(M, "m", 43, "cloudsen12"), u["dec_record"]
    case("K3 a real count is accepted", not map_faults(meta, "cloudsen12", ck, None, drec),
         str(map_faults(meta, "cloudsen12", ck, None, drec)))
    case("K3 control: a decode record at split val refused",
         bool(map_faults(meta, "cloudsen12", ck, None, dict(drec, split="val"))))
    plants = {
        "pass False": lambda d: d.__setitem__("pass", False),
        "validity 4 False": lambda d: d["validity4_plain_equals_scorer"].__setitem__("k40", False),
        "split val": lambda d: d.__setitem__("split", "val"),
        "another card": lambda d: d.__setitem__("gpu", "NVIDIA GeForce GTX TITAN X"),
        "another vote script": lambda d: d.__setitem__("script_sha256", "0" * 64),
        "a wrong checkpoint": lambda d: d["record"].__setitem__("checkpoint", checkpoint_of(M, "m", 44, "x")),
    }
    for name, f in plants.items():
        bad = copy.deepcopy(meta)
        f(bad)
        case(f"K3 control: count with {name} refused", bool(map_faults(bad, "cloudsen12", ck)))
    case("K3 control: codes hash off refused", bool(map_faults(meta, "cloudsen12", ck,
                                                               {"codes": "0" * 64, "record": meta["record_sha256"]})))
    b = ben_unit("m", 43, "S2", M)
    bjs, bck = b.get("json") or {}, checkpoint_of(M, "m", 43, "benS2")
    case("K3 a real BEN decode is accepted", b["npz"] is not None and not ben_faults(bjs, "S2", bck), str(b["faults"]))
    for name, (k, v) in {"bf16": ("autocast", "bf16"), "view 1": ("view", 1), "K = 8": ("k", 8),
                         "role val": ("role", "val")}.items():
        case(f"K3 control: BEN decode at {name} refused", bool(ben_faults(dict(bjs, **{k: v}), "S2", bck)))
    case("K3 control: BEN npz hash off refused", bool(ben_faults(bjs, "S2", bck, "0" * 64)))
    good_alpha = {"rule": ALPHA_RULE, "script_sha256": ALPHA_SCRIPT_SHA, "one_card": True, "gpus": [CARD],
                  "alpha": {t: 0.25 for t in MAPS}, "tasks": {t: {"alpha": 0.25, "models": 10} for t in MAPS}}
    case("K3 a well-formed alpha record is accepted", not alpha_faults(good_alpha), str(alpha_faults(good_alpha)))
    for name, bad in {"another rule": dict(good_alpha, rule="x"), "another script": dict(good_alpha, script_sha256="0" * 64),
                      "two cards": dict(good_alpha, one_card=False)}.items():
        case(f"K3 control: alpha with {name} refused", bool(alpha_faults(bad)))

    # K4: the read's inputs pass validity (no label opened)
    units = all_units(M)
    fl = unit_faults(units)
    case("K4 the 30 counts and 20 BEN decodes are valid", not fl, "; ".join(fl[:4]) or "all valid")

    # K5: arithmetic
    ids = [str(i) for i in range(10)]
    case("K5 subset of every id is the whole", np.array_equal(subset_index(ids, ids[::-1]), np.arange(10)))
    try:
        subset_index(ids, ["99"])
        unk = False
    except ValueError:
        unk = True
    case("K5 control: an unknown subset id is refused", unk)
    rng = np.random.default_rng(1)
    yy = (rng.random((200, 19)) < 0.2).astype(np.int8)
    mm = [np.clip(yy + rng.normal(0, s, yy.shape), 0, 1) for s in (0.3, 0.35, 0.4, 0.45, 0.5)]
    r_all = ben_row([(yy, m) for m in mm])
    r_sel = ben_row([(yy, m) for m in mm], np.arange(200))
    vals = [ben_value(yy, m) for m in mm]
    case("K5 row statistics", abs(r_all["mean"] - np.mean(vals)) < 1e-12 and abs(r_all["sd"] - st.stdev(vals)) < 1e-12
         and r_all["lo95"] <= r_all["mean"] <= r_all["hi95"] and r_all == r_sel,
         f"mean {r_all['mean']:.3f} sd {r_all['sd']:.3f} [{r_all['lo95']:.3f}, {r_all['hi95']:.3f}]")

    rec = {"pass": bool(ok), "cases": cases, "script_sha256": sha_file(Path(__file__)),
           "t1_test_read_sha256": sha_file(Path(T1.__file__)), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"check: {'PASS' if ok else 'FAIL'} ({sum(c['pass'] for c in cases)} of {len(cases)})", flush=True)
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check")
    c.add_argument("--out", default=str(OUT))
    r = sp.add_parser("read")
    r.add_argument("--subsets", required=True)
    r.add_argument("--subsets-sha", required=True)
    r.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    return {"check": cmd_check, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
