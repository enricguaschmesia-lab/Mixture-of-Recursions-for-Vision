#!/usr/bin/env python
"""Paper C, the scaling plan's label shares (Thread 1, 2026-12-30): the pinned training subsets of the one model's four
tasks at 1/2, 1/4 and 1/8 of their labels, for seeds 42, 43 and 44 (`.venv`, CPU).

THE RULE (fixed 30 Dec, before any run that uses it)
  For each task and seed, the task's training samples as the one model's mixture sees them (BEN: the training role's
  rows of eo_ben/benv2_opt_d8, 20,000; the maps: the specialist's SegDataset samples, PASTIS 1,200, CloudSen12 4,000,
  KuroSiwo 4,000), in their dataset order, are permuted once by numpy.random.default_rng([seed, TASK_KEY[task]]). The
  first N/2 are the 1/2 subset, the first N/4 the 1/4 and the first N/8 the 1/8, so the three are nested, and every seed
  draws its own. The draw is never repeated to bring a class in: `report` names every class of the full set that a
  subset holds no pixel (maps) or no patch (BEN) of.

    write    eo/data/subsets/sc_<task>_s<seed>_1of<k>.json (refuses to replace a file whose content would change), and
             the list of files with their SHA-256 in eo/data/subsets/sc_subsets.sha256
    report   <out>/subsets_report.json: per subset, n, the classes of the full set it lacks (by name), each class's
             share of pixels or patches in the subset beside the full set's

The file (seg_subset.py's for the maps, the same keys for BEN): task, split "train", n_total, n, seed, rule, sample_idx
(the maps: the dataset's sample_idx; BEN: the rows' `row` ids), in the order drawn. The mixture takes a subset through
thread1.tasks.<task>.subset and subset_sha256 (eo/data/thread1_mix.py).

Classes: BEN from labels19 (19 classes); PASTIS and CloudSen12 from the stored training maps of A2 Step 1
(eo/maps/sets.py, the train split, matched by sample id); KuroSiwo from test I2's per-sample class shares
(/data/enric/reports/paper_c/icl/i2/shares.npz, train rows in sample_idx order).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEST = REPO / "eo/data/subsets"
SEEDS = (42, 43, 44)
SHARES = (2, 4, 8)                                   # 1/k
TASK_KEY = {"ben": 101, "pastis": 102, "cloudsen12": 103, "kurosiwo": 104}
CONFIGS = {"ben": "eo_ben/benv2_opt_d8", "pastis": "eo_seg/s70j_b4375", "cloudsen12": "eo_seg/s70j3_c12_b4375",
           "kurosiwo": "eo_seg/umt_kurosiwo"}
N_TOTAL = {"ben": 20000, "pastis": 1200, "cloudsen12": 4000, "kurosiwo": 4000}
KS_SHARES = Path("/data/enric/reports/paper_c/icl/i2/shares.npz")
RULE = ("numpy.random.default_rng([seed, TASK_KEY[task]]).permutation(N) of the task's training samples in dataset "
        "order; the first N/k are the 1/k subset (nested); TASK_KEY = " + json.dumps(TASK_KEY, sort_keys=True))


def file_of(task: str, seed: int, k: int) -> Path:
    return DEST / f"sc_{task}_s{seed}_1of{k}.json"


def samples(task: str) -> np.ndarray:
    """The training samples as the mixture's stream sees them, in dataset order."""
    from eo.data import thread1_mix as TM
    entry = TM.TaskEntry(name=task, config=CONFIGS[task], exposure=1)
    tcfg = TM.task_config(entry, 42, 85680)
    if task == "ben":
        from eo.data import ben_dataset as B
        ben = B.from_config(tcfg, (tcfg.get("ben") or {}).get("train_role", None) or "train", max_length=int(tcfg.max_length))
        return np.asarray(ben.rows, np.int64)                # positions in BEN's index (labels19[rows])
    from eo.data import seg_dataset as SD
    seg = SD.SegDataset(SD.spec_from_cfg(tcfg, "train"), max_length=None, seed=42, batch=int(tcfg.get("total_batch_size") or 1))
    return np.asarray(seg.samples, np.int64)


def draw(task: str, seed: int, ids: np.ndarray) -> dict:
    if len(ids) != N_TOTAL[task]:
        raise ValueError(f"{task}: {len(ids)} training samples, not {N_TOTAL[task]}")
    perm = np.random.default_rng([int(seed), TASK_KEY[task]]).permutation(len(ids))
    out = {}
    for k in SHARES:
        if len(ids) % k:
            raise ValueError(f"{task}: 1/{k} of {len(ids)} is not whole")
        out[k] = ids[perm[: len(ids) // k]]
    return out


def content(task: str, seed: int, k: int, sub: np.ndarray) -> str:
    return json.dumps({"what": f"Paper C scaling plan: {task}'s 1/{k} label subset at seed {seed}", "task": task,
                       "split": "train", "n_total": N_TOTAL[task], "n": int(len(sub)), "share": f"1/{k}", "seed": int(seed),
                       "rule": RULE, "sample_idx": [int(x) for x in sub]}, indent=0) + "\n"


def write() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    lines, bad = [], 0
    for task in CONFIGS:
        ids = samples(task)
        for seed in SEEDS:
            for k, sub in draw(task, seed, ids).items():
                p, text = file_of(task, seed, k), content(task, seed, k, sub)
                if p.exists() and p.read_text() != text:
                    print(f"REFUSED: {p} exists with other content"); bad += 1; continue
                p.write_text(text)
                lines.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {p.name}")
                print(f"{p.name}: n {len(sub)} of {len(ids)}")
    (DEST / "sc_subsets.sha256").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


# ------------------------------------------------------------------ classes
def class_table(task: str, ids: np.ndarray):
    """(names, presence (len(ids), C) bool, amount (len(ids), C) float: pixels or 1 per patch), rows in ids' order."""
    from eo.maps import palette as P
    if task == "ben":
        from eo.data import thread1_mix as TM
        from eo.data import ben_dataset as B
        tcfg = TM.task_config(TM.TaskEntry(name="ben", config=CONFIGS["ben"], exposure=1), 42, 85680)
        ben = B.from_config(tcfg, "train", max_length=int(tcfg.max_length))
        names = tuple(getattr(B, "CLASSES19", None) or [f"class {c}" for c in range(19)])
        m = np.asarray(ben.labels19[ben.rows], np.int64)
        pres = ((m[:, None] >> np.arange(19)[None, :]) & 1).astype(bool)
        return names, pres, pres.astype(float)
    if task == "kurosiwo":
        z = np.load(KS_SHARES)
        if not np.array_equal(z["train_idx"], ids):
            raise ValueError("KuroSiwo's shares are not in the training samples' order")
        amt = z["train"].astype(float)
        return P.KUROSIWO_NAMES, amt > 0, amt
    import pandas as pd
    from eo.maps import sets
    task_p = P.TASKS[task]
    lab, sid = sets.load(task, "train")                  # (labels, ids)
    v = pd.read_parquet(f"/data/enric/data/geobench2/{task}/tok/views.parquet", columns=["split", "sample_idx", "sample_id"])
    v = v[v.split == "train"].drop_duplicates("sample_idx").set_index("sample_idx").sample_id
    pos = {str(s): i for i, s in enumerate(sid)}
    rows = [pos[str(v.loc[int(i)])] for i in ids]
    C = len(task_p.class_names)
    amt = np.zeros((len(ids), C))
    for r, j in enumerate(rows):
        a = np.bincount(np.asarray(lab[j]).ravel(), minlength=256)
        amt[r] = a[:C]
    if task_p.ignore is not None:
        amt[:, task_p.ignore] = 0
    return task_p.class_names, amt > 0, amt


def report(out: Path, planted_drop: str = "") -> int:
    """planted_drop "task:class": the control, that class's samples taken out of every subset before the count."""
    res = {}
    for task in CONFIGS:
        ids = samples(task)
        names, pres, amt = class_table(task, ids)
        full = amt.sum(0)
        where = {int(s): i for i, s in enumerate(ids)}
        for seed in SEEDS:
            for k in SHARES:
                d = json.loads(file_of(task, seed, k).read_text())
                sel = np.array([where[int(s)] for s in d["sample_idx"]])
                if planted_drop.startswith(task + ":"):
                    c = names.index(planted_drop.split(":", 1)[1])
                    sel = sel[~pres[sel, c]]
                got = amt[sel].sum(0)
                missing = [names[c] for c in range(len(names)) if full[c] > 0 and got[c] == 0]
                res[f"{task} s{seed} 1/{k}"] = {
                    "n": int(len(sel)), "missing": missing,
                    "share_subset": {names[c]: float(got[c] / max(got.sum(), 1)) for c in range(len(names)) if full[c] > 0},
                    "share_full": {names[c]: float(full[c] / full.sum()) for c in range(len(names)) if full[c] > 0}}
                print(f"{task} s{seed} 1/{k}: n {len(sel)}, missing {missing or 'none'}")
    # nested and seed-distinct
    nest = {}
    for task in CONFIGS:
        for seed in SEEDS:
            s = {k: set(json.loads(file_of(task, seed, k).read_text())["sample_idx"]) for k in SHARES}
            nest[f"{task} s{seed}"] = bool(s[8] <= s[4] <= s[2])
        a = set(json.loads(file_of(task, 42, 2).read_text())["sample_idx"])
        b = set(json.loads(file_of(task, 43, 2).read_text())["sample_idx"])
        nest[f"{task} s42 vs s43 1/2 overlap"] = len(a & b) / len(a)
    res["nested_and_overlap"] = nest
    print(json.dumps(nest))
    out.mkdir(parents=True, exist_ok=True)
    name = "subsets_report.json" if not planted_drop else f"subsets_report_control_{planted_drop.replace(':', '_').replace(' ', '_')}.json"
    (out / name).write_text(json.dumps(res, indent=1))
    print("wrote", out / name)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("write", "report"))
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/paper_c/thread1/scaling/subsets"))
    ap.add_argument("--planted-drop", default="")
    a = ap.parse_args()
    return write() if a.cmd == "write" else report(a.out, a.planted_drop)


if __name__ == "__main__":
    sys.exit(main())
