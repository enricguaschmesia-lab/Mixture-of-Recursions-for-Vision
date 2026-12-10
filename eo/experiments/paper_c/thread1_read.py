#!/usr/bin/env python
"""Paper C Thread 1: the reads of C1.2 and C1.4, by the rules fixed on 3 Dec before any number (`.venv`, CPU).

docs/plans/paper_c_thread1.md, C1.2 and C1.4. This collects each model's records and applies the rules. It trains,
decodes and scores nothing: the records are those the existing tools write.
  BEN         eval_ben.py's val metrics, <dir>/val/{S2,S1S2}.json: K = 8, macro F1 at 0.5 (marginal_macro_f1_at_0.5)
              on all 4,000 val patches, decoded at fp32 (autocast none), which binds every N6-based model (5 Dec).
  maps        step52_score.py's score.json: the per-pixel vote of K = 8 samples, GEO-Bench-2's mIoU, on every val
              view (PASTIS-7 482, CloudSen12 4,815, KuroSiwo 1,000), variant full, split val.
  forgetting  eval_forgetting.py's reading (forgetting.json, tokens_ce.npz): the 4,416 held-out rows at fp32, paired
              per token by eo/experiments/temporal/forgetting_compare.compare.
  time        read_ckpt_nc.sh full's margins.json (pilot_margins.margins_nc) and the run.json beside it.
A C1.2 arm is read at its final checkpoint (checkpoint-2222), once: every record must name that checkpoint of its run.
A C1.4 run is read at the save its own rule picks, as S's are, and the reader applies that rule itself: a map run's
lowest map CE over its saves (the earlier on a tie), a BEN row's best K = 8 macro F1 over all 12 saves.

A C1.4 RUN COUNTS ONLY IF (fixed 10 Dec, 14:03; `run_record`) its own records, pulled beside its saves, show
  start       the weights the plan names, by SHA-256 (C14_STARTS: M1', M1'-K with KuroSiwo's token reset, M0 with its map
              rows reset), through a packaged continued base; BEN's rows not reset
  recipe      S's config of the same task and seed, key by key, except the names and paths and the changes C1.4 makes
              (BEN at 85,680 ids with finetune.reset false; the curve's 3,375 steps with 675 of decay, and its subset)
  labels      for the curve, the subset its fraction names, by SHA-256 (C14_SUBSETS; none at 100%)
  seeds       42, 43 and 44, each once
  health      every logged loss, grad norm and eval CE finite. A run that never goes below its start's eval CE counts, and
              the read names it: M1' and M1'-K can already write maps, so for them it is a result, not a failure (S's own
              health rule called it one, from starts that had never written a map)
  reads       every val view at its decode's precision: a map with its Z8 record (passed at that precision, its control
              fired: `z8_verdict`), BEN at fp32 (eval_ben.py writes no record when its cache check fails)
A zero-shot read must be of the curve's own start before the reset (C14_ZERO; its rows play no part in that read), by run,
checkpoint and SHA-256. Merge must be the plan's recipe over S's four seed-42 adapters (merge.json).

THE RULES (the plan's, copied; scores in points, x 100)
  bar         per task and BEN row: S-bar - max(1.0, 2 SD*). S-bar is the mean of S's seeds 42-44 at the screening
              decode; SD* the larger of S's sample SD and the recorded K = 8 seed SD on the old base (BEN S2 0.49,
              S1+S2 0.88; PASTIS-7 0.49; CloudSen12 0.19; KuroSiwo none, its own seeds alone).
  parity      M1 >= the bar.
  forgetting  CE(M1) - CE(M0) <= +0.02 overall and <= +0.05 on every modality, on the 4,416 rows. Beside, not ruled:
              CE(M0) - CE(N6 final) and CE(M1) - CE(N6 final), paired the same way although the tables differ in size
              (85,680 against 81,296 ids; every other field of the two readings must agree).
  time        every verdict of margins_nc passes: the same 36 that N6 final and the pilot's checkpoint-2960 passed
              (a verdict missing or provisional fails). Beside: each cell's CE against M0's.
  outcome     (A) every task and row at parity, forgetting and time pass: M1 is the one model, no C1.3.
              (B) forgetting or time fails: C1.3, option R.
              (C) both pass, and some tasks or rows miss parity: C1.3, option D if every miss is at most twice its
                  margin (bar - M1 <= 2 max(1.0, 2 SD*): the plan's "misses its bar by at most twice the bar", read
                  as twice the margin), else option X.
              (D) no task at parity: C1.3, option X2.
              A task is at parity when all its rows are (BEN: S2 and S1+S2). When (B) and (D) both hold, the read
              names both and picks neither: the plan does not order them.
  question 2  per task and BEN row: d = mean(M1+L) - mean(S), seeds 42-44 each; m = max(1.0, 2 SD*), SD* the larger
              of both arms' sample SDs and the recorded one. "Multi-task training is a better starting point" iff
              d > m on at least 3 of the 4 tasks, BEN counting only when both its rows clear m. A loss (d < -m) on any
              task or row is reported. Otherwise level.
  question 3  KuroSiwo at 10% of its labels: d = mean(from M1-K) - mean(from M0), seeds 42-44; m = max(1.0, 2 SD*),
              SD* the larger of the two arms' sample SDs (none recorded). "An output learned on some tasks helps the
              next task that writes it" iff d > m; otherwise a second, consistent negative beside R1. The 1% and 100%
              points and the 0% zero-shot read are reported with it.
  merge       the baseline that fails, and goes no further, if it keeps under 95% of S-bar on any task or BEN row;
              otherwise a competitive baseline.

    python eo/experiments/paper_c/thread1_read.py bars [--out DIR]          S's bars, recomputed from S's records
    python eo/experiments/paper_c/thread1_read.py c12 SPEC.json [--out DIR]   C1.2 (spec: C12_SPEC below)
    python eo/experiments/paper_c/thread1_read.py c14 SPEC.json [--out DIR]   C1.4 (spec: C14_SPEC below)
    python eo/experiments/paper_c/thread1_read.py z8 RECORD.json              one Z8 record's verdict (C1.4's job reads it):
                                                                              exit 0 passed, 1 failed, 3 unreadable
    python eo/experiments/paper_c/thread1_read.py selftest                    each loader and rule, with controls
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path("/data/enric/reports/paper_c/thread1/read")
BEN_BARS = Path("/data/enric/reports/paper_c/thread1/ben_s/parity_bars.json")
BEN_SEEDS = Path("/data/enric/reports/paper_c/thread1/ben_s/seeds_read/read.json")
BEN_VAL = Path("/data/enric/reports/benv2/opt/val")
MAP_READ = Path("/data/enric/reports/paper_c/thread1/map_s/read/read.json")
N6_MARGINS = Path("/data/enric/reports/temporal/nc/b10cltrxnct_n6/checkpoint-23680/margins.json")
PILOT_MARGINS = Path("/data/enric/reports/temporal/nc/b10cltrxnct_pilot/checkpoint-2960/margins.json")
PILOT_QUARTER = Path("/data/enric/reports/temporal/nc/b10cltrxnct_pilot/checkpoint-740/margins.json")
N6_FORGET = Path("/data/enric/reports/temporal/forgetting/b10cltrxnct_n6/checkpoint-23680")
FINAL = "checkpoint-2222"

ROWS = {"ben": ("S2", "S1S2"), "pastis": ("map",), "cloudsen12": ("map",), "kurosiwo": ("map",)}
TASKS = tuple(ROWS)
CELLS = tuple(f"{t}/{r}" for t, rs in ROWS.items() for r in rs)          # ben/S2, ben/S1S2, pastis/map, ...
MAP_KEY = {"pastis": "p7", "cloudsen12": "c12", "kurosiwo": "ks"}          # read_ms.py's task keys
VIEWS = {"pastis": 482, "cloudsen12": 4815, "kurosiwo": 1000}
RECORDED_SD = {"ben/S2": 0.49, "ben/S1S2": 0.88, "pastis/map": 0.49, "cloudsen12/map": 0.19, "kurosiwo/map": None}
FORGET_ALL, FORGET_MOD = 0.02, 0.05
MERGE_SHARE = 0.95

C12_SPEC = """{
  "bars": "<bars.json written by `bars` (default OUT/bars.json)>",
  "arms": {
    "M1":   {"run": "<run id>", "ben": "<eval_ben.py's output dir: val/S2.json, val/S1S2.json>",
             "pastis": {"score": "<score.json>", "z8": "<its decode's z8_<precision>.json>"},
             "cloudsen12": {"score": ..., "z8": ...}, "kurosiwo": {"score": ..., "z8": ...},
             "forgetting": "<eval_forgetting.py's reading dir>", "margins": "<margins.json>"},
    "M0":   {"run": "...", "forgetting": "...", "margins": "..."},
    "M1-K": {"run": "...", "ben": "...", "pastis": "...", "cloudsen12": "...", "forgetting": "...", "margins": "..."}},
  "n6_final": {"forgetting": "<default: N6's reading>", "margins": "<default: N6's margins.json>"},
  "zero_shot": {"<label>": "<thread1_zeroshot.py's read json>"}
}  (M1 needs every key; M0 forgetting and margins; M1-K and zero_shot are descriptive and optional)"""
C14_SPEC = """{
  "bars": "<bars.json>",
  "m1l": {"ben": [REC, REC, REC], "pastis": [...], "cloudsen12": [...], "kurosiwo": [...]},
  "label_curve": {"M1-K": {"0.01": [REC x 3], "0.10": [...], "1.00": [...]}, "M0": {...}},
  "zero_shot": {"M1-K": "<thread1_zeroshot.py's read json>", "M0": "..."},
  "merge": {"run_dir": "<the merged model's directory>", "ben": "<a BEN output dir>",
            "pastis": {"score": "<score.json>", "z8": "<its z8_<precision>.json>"}, "cloudsen12": {...}, "kurosiwo": {...}}
}  REC = {"run_dir": <the run's records on the workstation; its name is the run id>, "path": <BEN: the directory of its
       saves' decodes, <path>/checkpoint-N/val/<row>.json; a map: its score.json>}, and for a map also "z8": <its
       decode's z8_<precision>.json>"""
# What the plan fixed for C1.4 (10 Dec 2026): the starts' weights (package_continued.py, gate T14), the label subsets
# (thread1_subsets.py, gate T15), and the checkpoints whose zero-shot reads are the curve's 0% points.
C14_STARTS = {"M1+L": "e3a79c40e2f3d66c42e7f5e0baa051ec9283eb40b68c72ca1858017d2b0bc234",
              "M1-K": "5a031277c0bf3da5f2a4db136ec5dfdd280fb67264e9f854ac797448578aeeca",
              "M0": "eec03325e6004243f726668a0cf273971eb4001ca7a79dc5b1ed619c9d267380"}
C14_SUBSETS = {"0.01": "d7828ea8fd941ce325ff76326e7ef4a280ae91fac109b9dbee7b465ef8d6ceb7",
               "0.10": "3c61b60d7bf62822e71e1ce6864dc6b6c9a9397408b11763ffa4932a8fd664dc", "1.00": None}
C14_ZERO = {"M1-K": ("t1m1rk_s42_20261209_0937", "checkpoint-3067",
                     "d1fbf4ee70567bfbdb2827985c7f9bd9dd5a430daa6e4e857c701eb9c01ce383"),
            "M0": ("t1m0_s42_20261208_0612", "checkpoint-2222",
                   "dcd345c943183ad189f7046fb29a3137cc097385687eb6120ff61286d97b7b02")}
M1_DATA = Path("/data/enric/runs/pretrain/paper_c/t1m1r_s42_20261208_1943/temporal_data.json")     # M1''s exposures
SEEDS = (42, 43, 44)
RUNS = Path("/data/enric/runs/pretrain")
S_RUN = {"ben": "phase6/t1bs_s{}_20261205_1312", "pastis": "a2_seg/t1msp7_s{}_20261206_1325",
         "cloudsen12": "a2_seg/t1msc12_s{}_20261206_1325", "kurosiwo": "a2_seg/t1msks_s{}_20261206_1325"}
BEN_SAVES = tuple(313 * i for i in range(1, 13))                       # S's 12 saves, one an epoch
PER_RUN = ("name", "wandb_run_name", "wandb_run_id", "output_dir", "tensorboard_dir", "finetune.init_from",
           "seg.subset")                                               # a name or a path: the hashes say what it is
CURVE = {"num_train_steps": 3375, "stop_steps": 3375, "lr_scheduler_kwargs.num_decay_steps": 675}


# ------------------------------------------------------------------ loaders

def _tail(p) -> tuple:
    """A checkpoint path's (run, checkpoint) names: the records hold lts4 or workstation paths."""
    q = Path(str(p).rstrip("/"))
    return q.parent.name, q.name


def _ben_file(path, row: str) -> Path:
    p = Path(path)
    for f in (p / "val" / f"{row}.json", p / f"{row}.json", p):
        if f.is_file():
            return f
    raise FileNotFoundError(f"no BEN record for {row} under {p}")


def ben_score(path, row: str, run=None, checkpoint=None) -> dict:
    """One BEN row's K = 8 macro F1 at 0.5, in points, from eval_ben.py's val record, after its checks."""
    f = _ben_file(path, row)
    d = json.loads(f.read_text())
    bad = []
    if d.get("condition") != row:
        bad.append(f"condition {d.get('condition')!r}, not {row}")
    for k, want in (("k", 8), ("n", 4000), ("autocast", "none"), ("wrong_input", False), ("limit", None)):
        if d.get(k) != want:
            bad.append(f"{k} {d.get(k)!r}, not {want!r}")
    if run is not None and _tail(d.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"checkpoint {d.get('checkpoint')!r}, not {run}/{checkpoint}")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return {"value": 100.0 * float(d["marginal_macro_f1_at_0.5"]), "file": str(f), "checkpoint": d["checkpoint"]}


Z8_ROUNDING = 1000.0        # A2's Step 4.1, item 15: an fp32 drift this many times below its own control's is rounding


def z8_verdict(d: dict) -> tuple:
    """(passed, why) for one Z8 record (eval_seg.py cachecheck) at the precision it was taken at, by A2's rules
    (docs/plans/a2_segmentation.md, Steps 3.6, 4.1 and 5.2; eo/experiments/segmentation/step41_read.py). The control, the
    cache fed positions one off, must fire in every case.
      bf16   the record's own flag: at most 4 rounding steps.
      fp32   that flag asks for 4 steps here too, which a change of GEMM shape alone exceeds (of A2's 48 fp32 records on
             A100s one passes it), so it is not read. The drift is within max(4 steps, 2 x the round-off floor measured on
             the same prompts), or at least 1,000 times below the control's; every code is in the slot; and the control is
             outside that tolerance."""
    c, ctl = d.get("check") or {}, d.get("control_positions_one_off") or {}
    if d.get("control_fires") is not True:
        return False, f"control_fires {d.get('control_fires')!r}, not True"
    if d.get("precision") == "bf16":
        return d.get("pass") is True, f"pass {d.get('pass')!r} at bf16 (4 rounding steps)"
    if d.get("precision") != "fp32":
        return False, f"no rule at precision {d.get('precision')!r}"
    if c.get("codes_in_slot") is not True:
        return False, "codes outside the slot at fp32"
    if ctl.get("within") is not False:
        return False, "the control is within the fp32 tolerance"
    drift, off = (float(x.get("max_abs_logit_diff", "nan")) for x in (c, ctl))
    if not (np.isfinite(drift) and np.isfinite(off)):
        return False, f"drift {drift} and control {off} at fp32"
    if c.get("within") is True:
        return True, f"drift {drift:.1e} within max(4 steps, 2 x the floor) = {c.get('tol', float('nan')):.1e} at fp32"
    return drift * Z8_ROUNDING <= off, (f"drift {drift:.1e} at fp32, above max(4 steps, 2 x the floor), and the control's {off:.1e} "
                                        f"is {off / drift if drift else float('inf'):,.0f} times it (rounding from {Z8_ROUNDING:,.0f})")


def z8_problems(path, task: str, run, checkpoint, precision) -> list:
    """A2's cache check (Z8) for the decode a map read came from: passed at its precision with its control firing
    (`z8_verdict`), same task, checkpoint and precision (at bf16, read_ms.py's validity rule for S)."""
    d = json.loads(Path(path).read_text())
    passed, why = z8_verdict(d)
    bad = [] if passed else [f"Z8: {why}"]
    bad += [f"Z8 {k} {got!r}, not {want!r}" for k, got, want in
            (("task", d.get("task"), task), ("precision", d.get("precision"), precision)) if got != want]
    if _tail(d.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"Z8 of {d.get('checkpoint')!r}, not {run}/{checkpoint}")
    return bad


def map_score(path, task: str, run=None, checkpoint=None, z8=None) -> dict:
    """One map task's K = 8 val mIoU, in points, from step52_score.py's score.json, after its checks (and its Z8
    record's, when given)."""
    f = Path(path)
    d = json.loads(f.read_text())
    s = d.get("source", {})
    bad = []
    if z8 is not None:
        bad += z8_problems(z8, task, run, checkpoint, s.get("precision"))
    for k, got, want in (("task", d.get("task"), task), ("K", d.get("K"), 8), ("views", d.get("views"), VIEWS[task]),
                         ("split", s.get("split"), "val"), ("variant", s.get("variant"), "full"),
                         ("arm", s.get("arm"), "b4375_224"), ("greedy", s.get("greedy"), False),
                         ("temperature", s.get("temperature"), 1.0), ("source task", s.get("task"), task)):
        if got != want:
            bad.append(f"{k} {got!r}, not {want!r}")
    if run is not None and _tail(s.get("checkpoint", "")) != (run, checkpoint):
        bad.append(f"checkpoint {s.get('checkpoint')!r}, not {run}/{checkpoint}")
    if bad:
        raise ValueError(f"{f}: " + "; ".join(bad))
    return {"value": 100.0 * float(d["result"]["mIoU"]), "file": str(f), "checkpoint": s["checkpoint"],
            "precision": s.get("precision")}


def score(cell: str, path, run=None, checkpoint=None, z8=None) -> dict:
    """A cell's read. A map read in a spec must name its Z8 record: an M arm's, or a C1.4 run's, is valid only with it."""
    task, row = cell.split("/")
    if task == "ben":
        return ben_score(path, row, run, checkpoint)
    if z8 is None:
        raise ValueError(f"{cell}: a map read needs its Z8 record ({path})")
    return map_score(path, task, run, checkpoint, z8)


# ------------------------------------------------------------------ a C1.4 run's own records

def _flat(d, at="") -> dict:
    """A nested config as {dotted key: value}."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{at}{k}."))
        else:
            out[f"{at}{k}"] = v
    return out


def recipe_changes(run_cfg: dict, s_cfg: dict) -> dict:
    """{key: (S's value, the run's)} of every config key that differs, names and paths aside (PER_RUN). A key set to
    null and a key left out are the same setting."""
    a, b = _flat(s_cfg), _flat(run_cfg)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in PER_RUN and a.get(k) != b.get(k)}


def ben_pick(root: Path, row: str, run: str) -> dict:
    """A BEN row at the save S's rule picks: the best K = 8 macro F1 at 0.5 over all 12 saves, the earlier on a tie."""
    got = sorted(int(d.name.split("-")[1]) for d in Path(root).glob("checkpoint-*"))
    if tuple(got) != BEN_SAVES:
        raise ValueError(f"{root}: decodes of saves {got}, not S's {list(BEN_SAVES)}")
    rs = [ben_score(Path(root) / f"checkpoint-{s}", row, run, f"checkpoint-{s}") for s in BEN_SAVES]
    best = max(range(len(rs)), key=lambda i: (rs[i]["value"], -i))
    return {**rs[best], "pick": f"checkpoint-{BEN_SAVES[best]}", "per_save": [r["value"] for r in rs]}


def run_log(run_dir: Path) -> dict:
    """The run's own log: {evals: {step: CE}, saves, steps, start_ce, best_ce, above_start}, refused if a logged loss, grad
    norm or eval CE is not finite, or if nothing was evaluated after step 0. `above_start` (no later eval below step 0's)
    refuses nothing: module docstring, health."""
    h = json.loads((run_dir / "trainer_state.json").read_text())
    evals = {int(x["step"]): float(x["eval_loss"]) for x in h["log_history"] if "eval_loss" in x}
    vals = [float(x[k]) for x in h["log_history"] for k in ("loss", "grad_norm", "eval_loss") if k in x]
    later = [v for s, v in evals.items() if s > 0]
    if not np.isfinite(vals).all():
        raise ValueError(f"{run_dir.name}: {int((~np.isfinite(vals)).sum())} logged losses, grad norms or evals are not finite")
    if not later:
        raise ValueError(f"{run_dir.name}: no eval after step 0")
    every = int(h["save_steps"])
    return {"evals": evals, "saves": [s for s in sorted(evals) if s > 0 and s % every == 0], "steps": int(h["global_step"]),
            "start_ce": evals.get(0), "best_ce": min(later), "above_start": 0 in evals and min(later) >= evals[0]}


def map_pick(log: dict) -> int:
    """The step of the save S's rule picks for a map run: the lowest eval CE over its saves, the earlier on a tie
    (step41_select.py)."""
    return min(log["saves"], key=lambda s: (log["evals"][s], s))


def run_record(rec: dict, task: str, start: str, fraction=None) -> dict:
    """One C1.4 run's {cell: read} after every check of the module docstring. `start` names C14_STARTS' weights,
    `fraction` the label curve's (None: M1+L, every label)."""
    import yaml
    want = {"run_dir", "path"} | ({"z8"} if task != "ben" else set())
    if not isinstance(rec, dict) or set(rec) != want:
        raise ValueError(f"a {task} record is {sorted(want)}, got {rec!r}")
    d = Path(rec["run_dir"])
    run = d.name
    fi = json.loads((d / "finetune_init.json").read_text())
    cfg = yaml.safe_load((d / "finetune_config.yaml").read_text())
    seed = int(cfg["seed"])
    bad = []
    if fi.get("weights_sha256") != C14_STARTS[start] or fi.get("init_kind") != "continued":
        bad.append(f"it started from {str(fi.get('weights_sha256'))[:12]} ({fi.get('init_kind')}), not {start}'s "
                   f"{C14_STARTS[start][:12]}")
    if task == "ben" and not (fi.get("reset") or {}).get("skipped"):
        bad.append("BEN's rows were reset")
    if seed not in SEEDS:
        bad.append(f"seed {seed}")
    allowed = {"model_config.vocab_size": 85_680, "finetune.reset": False} if task == "ben" else {}
    if fraction is not None:
        allowed = dict(CURVE, **({"seg.subset_sha256": C14_SUBSETS[fraction]} if C14_SUBSETS[fraction] else {}))
    s_dir = RUNS / S_RUN[task].format(seed if seed in SEEDS else SEEDS[0])
    diff = recipe_changes(cfg, yaml.safe_load((s_dir / "finetune_config.yaml").read_text()))
    got = {k: v[1] for k, v in diff.items()}
    if got != allowed:
        off = {k: v for k, v in diff.items() if k not in allowed or allowed[k] != v[1]}
        bad.append(f"its config differs from {s_dir.name}'s in {off or 'nothing'}; missing changes "
                   f"{sorted(set(allowed) - set(got)) or 'none'}")
    if bad:
        raise ValueError(f"{run}: " + "; ".join(bad))
    log = run_log(d)
    if task == "ben":
        cells = {f"ben/{row}": ben_pick(Path(rec["path"]), row, run) for row in ROWS["ben"]}
    else:
        ck = f"checkpoint-{map_pick(log)}"
        cells = {f"{task}/map": {**score(f"{task}/map", rec["path"], run, ck, rec["z8"]), "pick": ck}}
    for c in cells.values():                                   # training examples drawn up to the save that is read
        c["examples"] = int(c["pick"].split("-")[1]) * int(cfg["total_batch_size"])
    return {"run": run, "seed": seed, "start": start, "fraction": fraction, "steps": log["steps"], "cells": cells,
            **{k: log[k] for k in ("start_ce", "best_ce", "above_start")}}


def three_seeds(recs, task: str, start: str, fraction=None) -> list:
    """The three runs of one cell of C1.4, in seed order; refused unless they are seeds 42, 43 and 44, each once."""
    rs = sorted((run_record(r, task, start, fraction) for r in recs), key=lambda r: r["seed"])
    if tuple(r["seed"] for r in rs) != SEEDS:
        raise ValueError(f"{task} from {start}{f' at {fraction}' if fraction else ''}: seeds {[r['seed'] for r in rs]}, "
                         f"not {list(SEEDS)}; the question waits")
    return rs


def zero_shot_read(path, arm: str) -> dict:
    """The label curve's 0% point: thread1_zeroshot.py's full KuroSiwo read of the arm's own checkpoint (C14_ZERO)."""
    d = json.loads(Path(path).read_text())
    run, ck, sha = C14_ZERO[arm]
    bad = []
    if _tail(d.get("checkpoint", "")) != (run, ck) or d.get("weights_sha256") != sha:
        bad.append(f"a read of {'/'.join(_tail(d.get('checkpoint', '')))} ({str(d.get('weights_sha256'))[:12]}), not "
                   f"{run}/{ck} ({sha[:12]})")
    if d.get("smoke") is not False or d.get("views") != VIEWS["kurosiwo"] or d.get("frames") != ["post", "pre_2"]:
        bad.append(f"smoke {d.get('smoke')}, {d.get('views')} views, frames {d.get('frames')}")
    if bad:
        raise ValueError(f"{path}: " + "; ".join(bad))
    z, c = d["zero_shot_K"], d["control_another_scene"]
    return {"file": str(path), "checkpoint": d["checkpoint"], "mIoU": 100.0 * z["miou4"], "flood_IoU": 100.0 * z["flood_iou"],
            "another_scene_mIoU": 100.0 * c["miou4"], "another_scene_flood_IoU": 100.0 * c["flood_iou"]}


def _merge_module():
    spec = importlib.util.spec_from_file_location("thread1_merge", REPO / "eo/experiments/paper_c/thread1_merge.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def merge_record(m: dict) -> dict:
    """Merge's {cell: read} after its checks: merge.json's recipe and inputs are the plan's, and every decode is of its
    one checkpoint, whose weights are the ones merge.json wrote."""
    tm = _merge_module()
    d = Path(m["run_dir"])
    doc = json.loads((d / "merge.json").read_text())
    sums = dict(reversed(x.split()) for x in (d / "SHA256SUMS").read_text().splitlines())
    want = {t: sha for t, (_, sha) in tm.ADAPTERS.items()}
    got = {t: a.get("weights_sha256") for t, a in doc.get("adapters", {}).items()}
    bad = []
    if got != want or (doc.get("keep"), doc.get("lambda")) != (tm.KEEP, tm.LAM):
        bad.append(f"keep {doc.get('keep')}, lambda {doc.get('lambda')}, adapters "
                   f"{[t for t in want if got.get(t) != want[t]] or 'as planned'}")
    if sums.get("./checkpoint-0/model.safetensors") != doc.get("weights_sha256"):
        bad.append("its weights are not the ones merge.json wrote")
    if bad:
        raise ValueError(f"{d}: " + "; ".join(bad))
    out = {}
    for c in CELLS:
        task = c.split("/")[0]
        r = m[task]
        out[c] = score(c, r, d.name, "checkpoint-0") if task == "ben" else \
            score(c, r["score"], d.name, "checkpoint-0", r["z8"])
    return out


# ------------------------------------------------------------------ rules

def margin_of(sds) -> tuple:
    """(SD*, max(1.0, 2 SD*)) over the given SDs, None ones ignored."""
    sd_star = max(x for x in sds if x is not None)
    return sd_star, max(1.0, 2.0 * sd_star)


def bar_row(values, recorded) -> dict:
    """C1.2's bar from S's seed values and the recorded SD (None: S's own seeds alone)."""
    if len(values) != 3:
        raise ValueError(f"S has {len(values)} seeds, not 3")
    m, sd = st.mean(values), st.stdev(values)
    sd_star, mg = margin_of([sd, recorded])
    return {"values": list(values), "S_mean": m, "S_sd": sd, "SD_recorded": recorded, "SD_star": sd_star,
            "margin": mg, "bar": m - mg}


def outcome(parity: dict, forgetting_ok: bool, time_ok: bool) -> dict:
    """C1.2's outcome from {cell: {value, bar, margin}}, the forgetting verdict and the time verdict."""
    for c in CELLS:
        if c not in parity:
            raise ValueError(f"no parity read for {c}")
    at = {c: parity[c]["value"] >= parity[c]["bar"] for c in CELLS}
    task_at = {t: all(at[f"{t}/{r}"] for r in ROWS[t]) for t in TASKS}
    misses = {c: parity[c]["bar"] - parity[c]["value"] for c in CELLS if not at[c]}
    small = all(misses[c] <= 2.0 * parity[c]["margin"] for c in misses)
    flags = []
    if not (forgetting_ok and time_ok):
        flags.append("B")
    if not any(task_at.values()):
        flags.append("D")
    if flags:
        label = "+".join(flags)
        follow = {"B": "C1.3 option R", "D": "C1.3 option X2", "B+D": "both B and D hold: the plan orders neither"}[label]
    elif all(at.values()):
        label, follow = "A", "M1 is the one model; no C1.3, C1.4 starts on M1"
    else:
        label, follow = "C", ("C1.3 option D (every miss at most twice its margin)" if small
                              else "C1.3 option X (a miss over twice its margin)")
    return {"outcome": label, "follows": follow, "cell_at_parity": at, "task_at_parity": task_at,
            "misses": misses, "misses_within_twice_margin": small if misses else None}


def margins_verdicts(doc: dict) -> dict:
    """margins.json's verdicts as {name: passed}: one per group with its own `passed`, else one per member that has
    one (the date task has none: descriptive)."""
    out = {}
    for g, c in doc["verdicts"].items():
        if not isinstance(c, dict):
            continue
        if "passed" in c:
            out[g] = c["passed"]
            continue
        for k, v in c.items():
            if isinstance(v, dict) and "passed" in v:
                out[f"{g}/{k}"] = v["passed"]
    return out


def time_read(margins_path, run=None, checkpoint=FINAL, reference=N6_MARGINS) -> dict:
    """The time rule: a full nc1 pass whose verdicts are the reference's (N6 final's 36), every one True."""
    mp = Path(margins_path)
    doc = json.loads(mp.read_text())
    ref = margins_verdicts(json.loads(Path(reference).read_text()))
    got = margins_verdicts(doc)
    bad = []
    if doc.get("pass") != "full" or doc.get("layouts") != "nc1":
        bad.append(f"a {doc.get('pass')} pass of {doc.get('layouts')}, not a full pass of nc1")
    if run is not None:
        rj = mp.parent / "run.json"
        ck = json.loads(rj.read_text()).get("checkpoint", "") if rj.exists() else ""
        if doc.get("checkpoint") != checkpoint or _tail(ck) != (run, checkpoint):
            bad.append(f"margins of {doc.get('checkpoint')} ({ck or 'no run.json'}), not {run}/{checkpoint}")
    missing = sorted(set(ref) - set(got))
    failing = sorted(k for k, v in got.items() if v is not True)
    return {"file": str(mp), "verdicts": len(got), "reference_verdicts": len(ref), "missing": missing,
            "not_passed": failing, "problems": bad, "passed": not (bad or missing or failing)}


def cell_ces(doc: dict) -> dict:
    """Each margins cell's CE (bars, kits, gains, tasks): the time read's descriptive side."""
    out = {}
    for g in ("bars", "kits", "gain", "tasks_vs_base"):
        for k, v in doc["verdicts"].get(g, {}).items():
            if isinstance(v, dict) and "ce" in v:
                out[f"{g}/{k}"] = v["ce"]
    return out


def _fc():
    spec = importlib.util.spec_from_file_location(
        "forgetting_compare", REPO / "eo/experiments/temporal/forgetting_compare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def forgetting_read(reading, base, beside=False, run=None, checkpoint=FINAL) -> dict:
    """forgetting_compare.compare(reading, base): the C1.2 margin when both are M arms. `beside` (an M arm against N6
    final's A1 reading, named explicitly) is forgetting_compare's across_tables: the table size alone may differ,
    every other field and the scored tokens still equal."""
    fc = _fc()
    doc_c, tok_c = fc.load(Path(reading))
    doc_b, tok_b = fc.load(Path(base))
    if run is not None and _tail(doc_c.get("checkpoint", "")) != (run, checkpoint):
        raise ValueError(f"{reading}: a reading of {doc_c.get('checkpoint')}, not {run}/{checkpoint}")
    try:
        rep = fc.compare(doc_c, tok_c, doc_b, tok_b, across_tables=beside)
    except SystemExit as e:
        raise ValueError(f"{reading} against {base}: {e}") from None
    if (fc.MARGIN_ALL, fc.MARGIN_MOD) != (FORGET_ALL, FORGET_MOD):
        raise ValueError("forgetting_compare's margins are not C1.2's")
    rep.update(reading=str(reading), base=str(base), beside=beside)
    return rep


def q2(s_vals: dict, l_vals: dict) -> dict:
    """Question 2 from {cell: [3 values]} for S and for M1+L."""
    cells = {}
    for c in CELLS:
        a, b = s_vals[c], l_vals[c]
        if len(a) != 3 or len(b) != 3:
            raise ValueError(f"{c}: {len(a)} S and {len(b)} M1+L seeds, not 3 and 3")
        sd_star, mg = margin_of([st.stdev(a), st.stdev(b), RECORDED_SD[c]])
        d = st.mean(b) - st.mean(a)
        cells[c] = {"S_mean": st.mean(a), "M1L_mean": st.mean(b), "diff": d, "SD_star": sd_star, "margin": mg,
                    "above": d > mg, "loss": d < -mg}
    task_above = {t: all(cells[f"{t}/{r}"]["above"] for r in ROWS[t]) for t in TASKS}
    n = sum(task_above.values())
    losses = [c for c in CELLS if cells[c]["loss"]]
    verdict = ("better starting point" if n >= 3 else ("a loss, reported" if losses else "level"))
    return {"cells": cells, "tasks_above": task_above, "n_tasks_above": n, "losses": losses, "verdict": verdict}


def q3(from_m1k: list, from_m0: list) -> dict:
    """Question 3 at 10% of KuroSiwo's labels, from the two arms' 3 seed values each."""
    if len(from_m1k) != 3 or len(from_m0) != 3:
        raise ValueError("question 3 needs 3 seeds from each arm")
    sd_star, mg = margin_of([st.stdev(from_m1k), st.stdev(from_m0)])
    d = st.mean(from_m1k) - st.mean(from_m0)
    return {"from_M1-K": st.mean(from_m1k), "from_M0": st.mean(from_m0), "diff": d, "SD_star": sd_star, "margin": mg,
            "helps": d > mg, "verdict": ("an output learned on some tasks helps the next task that writes it"
                                         if d > mg else "not shown: a second, consistent negative beside R1")}


def merge_read(s_means: dict, merge_vals: dict) -> dict:
    cells = {c: {"S_mean": s_means[c], "merge": merge_vals[c], "share": merge_vals[c] / s_means[c],
                 "under_95": merge_vals[c] < MERGE_SHARE * s_means[c]} for c in CELLS}
    under = [c for c in CELLS if cells[c]["under_95"]]
    return {"cells": cells, "under_95": under,
            "verdict": "fails: goes no further" if under else "a competitive baseline"}


# ------------------------------------------------------------------ the S bars

def ben_bars(recorded=None) -> dict:
    """BEN's two bars, recomputed from S's own val records at the save each run's rule picked."""
    recorded = RECORDED_SD if recorded is None else recorded
    pb = json.loads(BEN_BARS.read_text())
    per_run = json.loads(BEN_SEEDS.read_text())["per_run"]
    out = {}
    for row in ROWS["ben"]:
        vals, files = [], []
        for run in pb["runs"]:
            ck = per_run[run][row]["ck"]
            r = ben_score(BEN_VAL / run / ck, row, run, ck)
            vals.append(r["value"])
            files.append(r["file"])
        b = bar_row(vals, recorded[f"ben/{row}"])
        b.update(runs=pb["runs"], files=files)
        out[f"ben/{row}"] = b
    return out


def map_bars(recorded=None, old_base=False) -> dict:
    """The map tasks' bars from read_ms.py's read.json, each run's value read again from its score.json (old_base:
    the old base's S runs in their place, the control)."""
    recorded = RECORDED_SD if recorded is None else recorded
    if not MAP_READ.exists():
        return {}
    rd = json.loads(MAP_READ.read_text())
    out = {}
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        t = rd["tasks"].get(MAP_KEY[task])
        if not t or t.get("problems") or len([r for r in t["runs"] if r]) != 3:
            continue
        if old_base:                                    # the control: each seed read from an old-base S file instead
            files = [t["old_base"]["files"][i % len(t["old_base"]["files"])] for i in range(3)]
            vals = [100.0 * json.loads(Path(f).read_text())["result"]["mIoU"] for f in files]
        else:
            rs = [map_score(r["score_json"], task, r["run"], r["selected"]) for r in t["runs"]]
            vals, files = [r["value"] for r in rs], [r["file"] for r in rs]
        b = bar_row(vals, recorded[f"{task}/map"])
        b.update(runs=[r["run"] for r in t["runs"]], files=files)
        out[f"{task}/map"] = b
    return out


def bars_check(ben: dict, maps: dict) -> list:
    """Differences between the recomputed bars and the stored ones (parity_bars.json, read_ms.py's read.json)."""
    off = []
    pb = json.loads(BEN_BARS.read_text())["bars"]
    for row in ROWS["ben"]:
        b, s = ben[f"ben/{row}"], pb[row]
        if any(abs(x - y) > 1e-4 for x, y in zip(b["values"], s["k8"])):
            off.append(f"ben/{row} values {b['values']} != {s['k8']}")
        for k in ("S_mean", "SD_star", "margin", "bar"):
            if abs(b[k] - s[k]) > 1e-3:
                off.append(f"ben/{row} {k} {b[k]:.4f} != {s[k]}")
    if maps:
        rd = json.loads(MAP_READ.read_text())["tasks"]
        for c, b in maps.items():
            s = rd[MAP_KEY[c.split("/")[0]]]
            if any(abs(x - r["miou"]) > 1e-9 for x, r in zip(b["values"], s["runs"])):
                off.append(f"{c} values {b['values']} != {[r['miou'] for r in s['runs']]}")
            for k, sk in (("S_mean", "mean"), ("SD_star", "sd_star"), ("margin", "margin"), ("bar", "bar")):
                if abs(b[k] - s[sk]) > 1e-9:
                    off.append(f"{c} {k} {b[k]:.4f} != {s[sk]}")
    return off


def cmd_bars(out: Path) -> int:
    ben, maps = ben_bars(), map_bars()
    off = bars_check(ben, maps)
    if off:
        print("the recomputed bars differ from the stored ones:\n  " + "\n  ".join(off))
        return 1
    rows = {**ben, **maps}
    pending = [c for c in CELLS if c not in rows]
    doc = {"rule": "bar = S-bar - max(1.0, 2 SD*); SD* = max(S's sample SD over seeds 42-44, the recorded old-base "
                   "K = 8 SD); scores in points", "rows": rows, "pending": pending,
           "checked_against": [str(BEN_BARS)] + ([str(MAP_READ)] if maps else [])}
    out.mkdir(parents=True, exist_ok=True)
    (out / "bars.json").write_text(json.dumps(doc, indent=1) + "\n")
    for c, b in rows.items():
        print(f"{c:15s} S {', '.join(f'{v:.2f}' for v in b['values'])}: mean {b['S_mean']:.2f}, SD {b['S_sd']:.2f}, "
              f"SD* {b['SD_star']:.2f}, bar {b['bar']:.2f}")
    print(f"pending: {pending or 'none'}; wrote {out / 'bars.json'}")
    return 0


# ------------------------------------------------------------------ C1.2

def _load_bars(spec) -> dict:
    doc = json.loads(Path(spec.get("bars", OUT / "bars.json")).read_text())
    if doc.get("pending"):
        raise ValueError(f"bars pending for {doc['pending']}: the read needs every bar")
    return doc["rows"]


def cmd_c12(spec_path: Path, out: Path) -> int:
    spec = json.loads(spec_path.read_text())
    bars = _load_bars(spec)
    arms = spec["arms"]
    n6 = {"forgetting": str(N6_FORGET), "margins": str(N6_MARGINS), **spec.get("n6_final", {})}
    rep = {"spec": str(spec_path), "spec_doc": spec, "bars": bars, "arms": {}}
    for arm in ("M1", "M1-K"):
        if arm not in arms:
            continue
        a = arms[arm]
        cells = {}
        for c in CELLS:
            task = c.split("/")[0]
            if task not in a:
                continue
            if task == "ben":
                r = score(c, a[task], a["run"], FINAL)
            else:
                if not isinstance(a[task], dict) or set(a[task]) != {"score", "z8"}:
                    raise ValueError(f"{arm} {task}: a map read is {{score, z8}}, got {a[task]!r}")
                r = score(c, a[task]["score"], a["run"], FINAL, a[task]["z8"])
            r.update(bar=bars[c]["bar"], margin=bars[c]["margin"], S_mean=bars[c]["S_mean"],
                     at_parity=r["value"] >= bars[c]["bar"], minus_bar=r["value"] - bars[c]["bar"])
            cells[c] = r
        rep["arms"][arm] = {"cells": cells}
    m1, m0 = arms["M1"], arms["M0"]
    forg = forgetting_read(m1["forgetting"], m0["forgetting"], run=m1["run"])
    rep["forgetting"] = forg
    beside = {}
    for arm in ("M0", "M1", "M1-K"):
        if arm in arms:
            beside[f"{arm} - N6 final"] = forgetting_read(arms[arm]["forgetting"], n6["forgetting"], beside=True,
                                                          run=arms[arm]["run"])
    if "M1-K" in arms:
        beside["M1-K - M0"] = forgetting_read(arms["M1-K"]["forgetting"], m0["forgetting"], run=arms["M1-K"]["run"])
    rep["forgetting_beside"] = beside
    tm = {arm: time_read(arms[arm]["margins"], arms[arm]["run"]) for arm in ("M1", "M0", "M1-K") if arm in arms}
    tm["N6 final"] = time_read(n6["margins"])
    rep["time"] = tm
    c1 = cell_ces(json.loads(Path(m1["margins"]).read_text()))
    c0 = cell_ces(json.loads(Path(m0["margins"]).read_text()))
    rep["time_ce_M1_minus_M0"] = {k: c1[k] - c0[k] for k in c1 if k in c0}
    rep["outcome"] = outcome(rep["arms"]["M1"]["cells"], forg["passed"], tm["M1"]["passed"])
    rep["zero_shot"] = {k: json.loads(Path(p).read_text()) for k, p in spec.get("zero_shot", {}).items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "c12.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    lines = ["# Thread 1, C1.2: M0, M1 and M1-K, read by the rule of 3 Dec", "",
             "| Task / row | S-bar | Bar | M1 | M1 - bar | M1-K |", "|---|---|---|---|---|---|"]
    for c in CELLS:
        m = rep["arms"]["M1"]["cells"][c]
        k = rep["arms"].get("M1-K", {}).get("cells", {}).get(c)
        mk = f"{k['value']:.2f}" if k else "—"
        lines.append(f"| {c} | {bars[c]['S_mean']:.2f} | {bars[c]['bar']:.2f} | {m['value']:.2f} | "
                     f"{m['minus_bar']:+.2f} {'at parity' if m['at_parity'] else 'MISS'} | {mk} |")
    g = forg["groups"]
    lines += ["", f"Forgetting, M1 - M0: all {g['all']['diff']:+.4f} [{g['all']['ci95'][0]:+.4f}, "
                  f"{g['all']['ci95'][1]:+.4f}] (margin +0.02); per modality "
              + ", ".join(f"{k} {v['diff']:+.4f}" for k, v in g.items() if k != "all")
              + f" (margin +0.05): {'pass' if forg['passed'] else 'FAIL'}",
              "Beside: " + "; ".join(f"{k} {v['groups']['all']['diff']:+.4f}" for k, v in beside.items()),
              f"Time: M1 {tm['M1']['verdicts']} verdicts, not passed {tm['M1']['not_passed'] or 'none'}, missing "
              f"{tm['M1']['missing'] or 'none'}: {'pass' if tm['M1']['passed'] else 'FAIL'}",
              "", f"**Outcome ({rep['outcome']['outcome']}):** {rep['outcome']['follows']}."]
    (out / "c12.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / 'c12.json'} and c12.md")
    return 0


# ------------------------------------------------------------------ C1.4

def above_start_line(runs) -> str:
    """The line that names the runs whose eval CE never went below their start's."""
    up = [f"{r['run']} ({r['start_ce']:.3f} at its start, {r['best_ce']:.3f} at best)" for r in runs if r["above_start"]]
    return f"Runs whose eval CE never went below their start's: {'; '.join(up) or 'none'}."


def s_examples(cell: str) -> list:
    """Training examples each S seed had drawn at the save its rule picked: the exposure beside question 2."""
    import yaml
    task, row = cell.split("/")
    out = []
    for s in SEEDS:
        d = RUNS / S_RUN[task].format(s)
        step = int(ben_pick(BEN_VAL / d.name, row, d.name)["pick"].split("-")[1]) if task == "ben" else map_pick(run_log(d))
        out.append(step * int(yaml.safe_load((d / "finetune_config.yaml").read_text())["total_batch_size"]))
    return out


def cmd_c14(spec_path: Path, out: Path) -> int:
    spec = json.loads(spec_path.read_text())
    unknown = sorted(set(spec) - {"bars", "m1l", "label_curve", "zero_shot", "merge"})
    if unknown:
        raise ValueError(f"unknown keys in the spec: {unknown}")
    bars = _load_bars(spec)
    rep = {"spec": str(spec_path), "spec_doc": spec}
    lines = ["# Thread 1, C1.4, read by the rules of 3 Dec (choices fixed 10 Dec, 14:03)", ""]
    if "m1l" in spec:
        runs = {t: three_seeds(spec["m1l"][t], t, "M1+L") for t in TASKS}
        rep["m1l_runs"] = runs
        q = rep["question_2"] = q2({c: bars[c]["values"] for c in CELLS},
                                   {c: [r["cells"][c]["value"] for r in runs[c.split("/")[0]]] for c in CELLS})
        m1 = {k: int(v["exposure"]) for k, v in json.loads(M1_DATA.read_text())["thread1"]["tasks"].items()}
        for c in CELLS:
            task = c.split("/")[0]
            q["cells"][c]["examples"] = {"S": s_examples(c), "M1": m1[task],
                                         "M1+L": [m1[task] + r["cells"][c]["examples"] for r in runs[task]]}
        lines += ["**Question 2: is a LoRA on the one model a better start?**", "",
                  "| Task / row | S | M1'+L | Difference | Margin | Examples seen: S | M1'+L (M1' included) |",
                  "|---|---|---|---|---|---|---|"]
        for c in CELLS:
            x = q["cells"][c]
            mark = "above" if x["above"] else "LOSS" if x["loss"] else "level"
            lines.append(f"| {c} | {x['S_mean']:.2f} | {x['M1L_mean']:.2f} | {x['diff']:+.2f} {mark} | {x['margin']:.2f} | "
                         f"{st.mean(x['examples']['S']):,.0f} | {st.mean(x['examples']['M1+L']):,.0f} |")
        lines += ["", f"{q['n_tasks_above']} of 4 tasks above the margin (3 needed): **{q['verdict']}**. Losses: "
                      f"{q['losses'] or 'none'}. M1' had seen each task's data before its LoRA, so a win is the one model plus "
                      "a LoRA, not multi-task training alone. " + above_start_line([r for rs in runs.values() for r in rs]), ""]
    if "label_curve" in spec:
        lc = spec["label_curve"]
        runs = {arm: {fr: three_seeds(lc[arm][fr], "kurosiwo", arm, fr) for fr in C14_SUBSETS if fr in lc[arm]}
                for arm in ("M1-K", "M0")}
        rep["label_curve_runs"] = runs
        pts = {arm: {fr: [r["cells"]["kurosiwo/map"]["value"] for r in rs] for fr, rs in runs[arm].items()}
               for arm in runs}
        rep["label_curve"] = pts
        q = rep["question_3"] = q3(pts["M1-K"]["0.10"], pts["M0"]["0.10"])
        q["beside"] = {fr: {arm: {"mean": st.mean(pts[arm][fr]), "sd": st.stdev(pts[arm][fr])} for arm in pts}
                       for fr in C14_SUBSETS if all(fr in pts[a] for a in pts)}
        q["zero_shot"] = {arm: zero_shot_read(f, arm) for arm, f in spec.get("zero_shot", {}).items()}
        lines += ["**Question 3: does a map task learn faster when other tasks wrote maps first?** KuroSiwo, val mIoU, mean "
                  "(SD) of three seeds", "", "| Labels | from M1'-K | from M0 | Difference |", "|---|---|---|---|"]
        z = q["zero_shot"]
        if set(z) == {"M1-K", "M0"}:
            lines.append(f"| 0% (zero-shot) | {z['M1-K']['mIoU']:.2f} | {z['M0']['mIoU']:.2f} | "
                         f"{z['M1-K']['mIoU'] - z['M0']['mIoU']:+.2f} |")
        for fr, b in q["beside"].items():
            lines.append(f"| {100 * float(fr):.0f}% | {b['M1-K']['mean']:.2f} ({b['M1-K']['sd']:.2f}) | {b['M0']['mean']:.2f} "
                         f"({b['M0']['sd']:.2f}) | {b['M1-K']['mean'] - b['M0']['mean']:+.2f} |")
        lines += ["", f"At 10% of the labels: {q['diff']:+.2f} against a margin of {q['margin']:.2f}: **{q['verdict']}**. Beside "
                      "it: M1'-K trained 3,067 updates and M0 2,222; M1'-K also trained BEN, which reads S1GRD, KuroSiwo's "
                      "sensor; every save was picked on all 1,000 val samples. "
                      + above_start_line([r for a in runs.values() for rs in a.values() for r in rs]), ""]
    if "merge" in spec:
        mv = merge_record(spec["merge"])
        rep["merge_reads"] = mv
        q = rep["merge"] = merge_read({c: bars[c]["S_mean"] for c in CELLS}, {c: r["value"] for c, r in mv.items()})
        lines += ["**Merge: TIES over S's four seed-42 adapters, no training**", "", "| Task / row | S | Merge | Share of S |",
                  "|---|---|---|---|"]
        lines += [f"| {c} | {x['S_mean']:.2f} | {x['merge']:.2f} | {100 * x['share']:.1f}%{' under 95%' if x['under_95'] else ''} |"
                  for c, x in q["cells"].items()]
        lines += ["", f"**{q['verdict']}**", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "c14.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / "c14.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out / 'c14.json'} and c14.md")
    return 0


# ------------------------------------------------------------------ self-test

def selftest() -> int:
    res = []

    def check(name, ok, detail):
        res.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    def raises(fn) -> str:
        try:
            fn()
        except (ValueError, FileNotFoundError) as e:
            return str(e)[:160]
        return ""

    # R1: BEN's bars, recomputed from S's records, equal the stored ones; without O7's SD they move
    t0 = time.time()
    ben = ben_bars()
    off = bars_check(ben, {})
    check("R1 BEN bars", not off, f"S2 {ben['ben/S2']['bar']:.4f}, S1+S2 {ben['ben/S1S2']['bar']:.4f} from "
          f"{len(ben['ben/S2']['files']) * 2} val records equal parity_bars.json (off: {off})")
    ctl = ben_bars(recorded={**RECORDED_SD, "ben/S1S2": None})
    off_c = bars_check(ctl, {})
    check("R1 control", bool(off_c), f"S's own SD alone (no recorded SD): {len(off_c)} fields differ, S1+S2's bar "
          f"{ctl['ben/S1S2']['bar']:.4f}")
    # R2: the map bars, once read_ms.py has read the nine runs
    maps = map_bars()
    if maps:
        off = [o for o in bars_check(ben, maps) if not o.startswith("ben/")]
        check("R2 map bars", not off, f"{sorted(maps)} equal read_ms.py's read.json (off: {off})")
        old = map_bars(old_base=True)
        off_c = [o for o in bars_check(ben, old) if not o.startswith("ben/")]
        check("R2 control", bool(off_c), f"the old base's S runs in their place: {len(off_c)} fields differ")
    else:
        print(f"[SKIP] R2 map bars: {MAP_READ} not written yet (the map S reruns)")
    # R3: the record checks
    s42 = "t1bs_s42_20261205_1312"
    r = ben_score(BEN_VAL / s42 / "checkpoint-3756", "S2", s42, "checkpoint-3756")
    check("R3 BEN record", abs(r["value"] - 65.0965) < 1e-3, f"{s42} S2 at checkpoint-3756: {r['value']:.4f}")
    c1 = raises(lambda: ben_score(BEN_VAL / s42 / "checkpoint-3756", "S2", s42, FINAL))
    c2 = raises(lambda: ben_score(BEN_VAL / "a4bo4_s43_20261201_1430" / "checkpoint-3756", "S2"))
    c3 = raises(lambda: ben_score(BEN_VAL / s42 / "checkpoint-3756" / "val" / "S1S2.json", "S2"))
    check("R3 BEN record controls", c1 and c2 and c3, f"another checkpoint: {c1!r}; O7's bf16 decode: {c2!r}; "
          f"the S1+S2 record as S2: {c3!r}")
    ks = Path("/data/enric/reports/a2_seg/umt/g2/gen/ksg2_s42_20261129_122655")
    ksr = "ksg2_s42_20261129_122655"
    r = map_score(ks / "full_k8/score.json", "kurosiwo", ksr, "checkpoint-3375", ks / "z8_bf16.json")
    check("R3 map record", abs(r["value"] - 68.2371) < 1e-3, f"ksg2 s42 K = 8 with its Z8 at bf16: {r['value']:.4f}")
    z8_bad = json.loads((ks / "z8_bf16.json").read_text())
    z8_bad["pass"] = False
    tmp = OUT / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "z8_failed.json").write_text(json.dumps(z8_bad))
    c1 = raises(lambda: map_score(ks / "full_k40/score.json", "kurosiwo"))
    c2 = raises(lambda: map_score(ks / "full_k8/score.json", "cloudsen12"))
    c3 = raises(lambda: map_score(ks / "full_k8/score.json", "kurosiwo", ksr, FINAL))
    c4 = raises(lambda: map_score(ks / "full_k8/score.json", "kurosiwo", ksr, "checkpoint-3375", tmp / "z8_failed.json"))
    c5 = raises(lambda: score("kurosiwo/map", ks / "full_k8/score.json", ksr, "checkpoint-3375"))
    check("R3 map record controls", c1 and c2 and c3 and c4 and c5, f"K = 40: {c1!r}; another task: {c2!r}; another "
          f"checkpoint: {c3!r}; a failed Z8: {c4!r}; no Z8 record in a spec: {c5!r}")
    # R3b: Z8 at each precision, on every record A2 kept, against A2's own reader (step41_read.py); then one record altered
    ok3, d3, cases3 = _z8_cases(tmp, raises)
    check("R3b Z8's rules are A2's", ok3, d3)
    check("R3b controls", all(cases3.values()), "failed, or refused by its exit code: " + "; ".join(f"{k}: {v!r}" for k, v in cases3.items()))
    # R4: the outcome
    bars = {c: {"bar": 60.0, "margin": 1.0} for c in CELLS}

    def at(vals):
        return {c: dict(bars[c], value=v) for c, v in zip(CELLS, vals)}
    cases = [("A", at([61, 61, 61, 61, 61]), True, True), ("B", at([61] * 5), False, True),
             ("B", at([61] * 5), True, False), ("C/D", at([61, 59, 61, 61, 58.5]), True, True),
             ("C/X", at([61, 61, 61, 57.9, 61]), True, True), ("D", at([59, 61, 59.5, 58, 57]), True, True),
             ("B+D", at([59, 61, 59.5, 58, 57]), False, True)]
    got = []
    for want, p, f_ok, t_ok in cases:
        o = outcome(p, f_ok, t_ok)
        lab = o["outcome"] + ("/D" if o["outcome"] == "C" and o["misses_within_twice_margin"] else
                              "/X" if o["outcome"] == "C" else "")
        got.append((want, lab))
    check("R4 outcome", all(w == g for w, g in got), f"(wanted, got): {got}; BEN at parity only with both rows "
          f"(the D case has S1+S2 at parity, S2 not)")
    o1 = outcome(at([61, 61, 61, 61, 59.99]), True, True)["outcome"]
    o2 = outcome(at([61, 61, 61, 61, 57.99]), True, True)
    check("R4 controls", o1 == "C" and not o2["misses_within_twice_margin"],
          f"one row 0.01 under its bar: {o1}, not A; a miss 0.01 over twice its margin: option X")
    # R5: forgetting, through forgetting_compare
    stored = json.loads((N6_FORGET / "forgetting_compare.json").read_text())
    rep = forgetting_read(N6_FORGET, Path(stored["base"]))
    same = all(rep["groups"][k]["diff"] == stored["groups"][k]["diff"] for k in stored["groups"])
    check("R5 forgetting", same and rep["passed"] == stored["passed"],
          f"N6 final against the nc base reproduces forgetting_compare.json: all {rep['groups']['all']['diff']:+.4f}")
    fc = _fc()
    doc, tok = fc.load(N6_FORGET)
    self_rep = fc.compare(doc, tok, doc, tok)
    doc_x = json.loads(json.dumps(doc))
    tok_x = dict(tok)
    doc_x["per_modality"]["NDVI"]["ce"] += 0.06
    tok_x["ce"] = np.where(tok["label_mod"] == 5, tok["ce"].astype(np.float32) + 0.06, tok["ce"]).astype(np.float16)
    over = fc.compare(doc_x, tok_x, doc, tok)
    check("R5 forgetting control", self_rep["passed"] and not over["passed"]
          and [k for k, v in over["groups"].items() if not v["within_margin"]] == ["NDVI"],
          "an arm against itself passes at 0; NDVI raised by 0.06 fails on NDVI alone")
    doc_v = dict(doc, vocab=85_680)

    def _refusal(fn) -> str:
        try:
            fn()
        except SystemExit as e:
            return str(e)
        return ""
    refused = _refusal(lambda: fc.compare(doc_v, tok, doc, tok))
    across = fc.compare(doc_v, tok, doc, tok, across_tables=True)
    allowed = across["passed"] and across.get("tables") == [85_680, int(doc["vocab"])]
    tok_r = dict(tok, rows=tok["rows"][::-1].copy())
    refused_rows = _refusal(lambda: fc.compare(doc_v, tok_r, doc, tok, across_tables=True))
    refused_prec = _refusal(lambda: fc.compare(dict(doc_v, precision="bf16"), tok, doc, tok, across_tables=True))
    stub = OUT / "_selftest" / "r5_reading"                 # the same through forgetting_read, from files
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "forgetting.json").write_text(json.dumps(doc_v))
    np.savez_compressed(stub / "tokens_ce.npz", **tok)
    via = forgetting_read(stub, N6_FORGET, beside=True)
    check("R5 beside", refused and allowed and refused_rows and refused_prec and via.get("tables") == [85_680, 81_296]
          and via["groups"]["all"]["diff"] == 0.0,
          f"85,680 against 81,296: compare refuses ({refused!r}); across_tables lets only the size differ "
          f"({allowed}, tables {across.get('tables')}); rows reordered ({refused_rows!r}) and another precision "
          f"({refused_prec!r}) still refused; forgetting_read(beside) from files: tables {via.get('tables')}, "
          f"diff {via['groups']['all']['diff']}")
    # R6: time
    n6 = time_read(N6_MARGINS)
    pi = time_read(PILOT_MARGINS)
    check("R6 time", n6["passed"] and pi["passed"] and n6["verdicts"] == 36 == pi["verdicts"],
          f"N6 final {n6['verdicts']} verdicts, the pilot's checkpoint-2960 {pi['verdicts']}: all pass")
    d = json.loads(PILOT_MARGINS.read_text())
    d["verdicts"]["lattice"]["passed"] = False
    (tmp / "margins.json").write_text(json.dumps(d))
    flip = time_read(tmp / "margins.json")
    qu = time_read(PILOT_QUARTER)
    wrong = time_read(N6_MARGINS, run="t1m1_s42", checkpoint=FINAL)
    check("R6 controls", not flip["passed"] and not qu["passed"] and not wrong["passed"],
          f"one verdict flipped: not passed {flip['not_passed']}; the pilot's quarter pass: {qu['problems']}, "
          f"{len(qu['missing'])} missing; another checkpoint: {wrong['problems']}")
    # R7: questions 2, 3 and Merge
    s = {c: [60.0, 61.0, 62.0] for c in CELLS}
    plus = {c: [v + 2.5 for v in s[c]] for c in CELLS}
    r2 = q2(s, plus)
    r2b = q2(s, {**plus, "ben/S1S2": s["ben/S1S2"], "pastis/map": s["pastis/map"]})
    r2c = q2(s, {**s, "kurosiwo/map": [v - 2.5 for v in s["kurosiwo/map"]]})
    r3 = q3([65, 66, 67], [62, 63, 64])
    r3c = q3([65, 66, 67], [63.1, 64.1, 65.1])
    mg = merge_read({c: 60.0 for c in CELLS}, {c: 57.0 for c in CELLS})
    mgc = merge_read({c: 60.0 for c in CELLS}, {**{c: 57.0 for c in CELLS}, "ben/S2": 56.99})
    check("R7 questions 2, 3 and Merge", r2["verdict"] == "better starting point" and r3["helps"]
          and mg["verdict"] == "a competitive baseline",
          f"q2 +2.5 everywhere (margin {r2['cells']['ben/S2']['margin']:.2f}): {r2['verdict']}; q3 +3.0 (margin "
          f"{r3['margin']:.2f}): helps; Merge at exactly 95%: {mg['verdict']}")
    check("R7 controls", r2b["verdict"] == "level" and r2b["n_tasks_above"] == 2 and r2c["verdict"] ==
          "a loss, reported" and not r3c["helps"] and mgc["verdict"] == "fails: goes no further",
          f"q2 with BEN's S1+S2 and PASTIS-7 level: {r2b['n_tasks_above']} tasks above, {r2b['verdict']}; q2 with "
          f"KuroSiwo -2.5: {r2c['verdict']}; q3 at +1.9: {r3c['verdict']}; Merge 0.01 under 95% on BEN S2: "
          f"{mgc['verdict']}")
    # R8: c12 end to end on stand-in records (copies of real ones under a fake run's checkpoint-2222)
    ok8, d8 = _end_to_end(tmp, ben)
    check("R8 c12 end to end", ok8, d8)
    # R9: c14 end to end on S's own runs under C1.4's names: the reader finds S's saves and S's values by itself
    if maps:
        with contextlib.redirect_stdout(io.StringIO()):
            ok9, d9, cases = _c14_end_to_end(tmp / "c14", {**ben, **maps})
        check("R9 c14 end to end", ok9, d9)
        check("R9 controls", all(cases.values()), "refused: " + "; ".join(f"{k}: {v!r}" for k, v in cases.items()))
    else:
        print(f"[SKIP] R9 c14 end to end: {MAP_READ} not written yet")
    n_fail = sum(1 for _, ok in res if not ok)
    print(f"\n{len(res)} checks: {len(res) - n_fail} pass, {n_fail} fail ({time.time() - t0:.0f} s)")
    return 1 if n_fail else 0


Z8_STORE = Path("/data/enric/reports/a2_seg")             # A2's stored Z8 records, at both precisions, from A100s


def _z8_cases(tmp: Path, raises) -> tuple:
    """z8_verdict on A2's records against A2's own reader, and its controls: (equal, what was read, {control: why})."""
    sys.path.insert(0, str(REPO))
    from eo.experiments.segmentation import step41_read as A2
    n, off, by = {"bf16": [0, 0], "fp32": [0, 0]}, [], {}
    for f in sorted(Z8_STORE.glob("**/z8_*.json")):
        d = json.loads(f.read_text())
        p = d.get("precision")
        if f.name != f"z8_{p}.json" or "A100" not in d.get("gpu", ""):
            continue
        z = A2.z8_of(f.parent, p)
        a2 = z["control_fires"] and (z["pass"] or (p == "fp32" and z["max_abs_logit_diff"] * 1000.0 <= z["control_abs"]))
        mine, why = z8_verdict(d)
        n[p][0] += 1
        n[p][1] += mine
        if mine != a2:
            off.append(str(f))
        if p == "fp32" and mine and not d["pass"]:
            by.setdefault("floor" if d["check"]["within"] else "ratio", f)
    ok = not off and n["fp32"][0] >= 40 and n["bf16"][0] >= 40 and set(by) == {"floor", "ratio"} and n["bf16"][1] < n["bf16"][0]
    say = (f"equal to step41_read.py's on {n['bf16'][0]} bf16 records ({n['bf16'][1]} pass) and {n['fp32'][0]} fp32 records "
           f"({n['fp32'][1]} pass); they differ on {len(off)}")
    if not ok:
        return ok, f"{say}: {off[:3]}", {}
    rec = json.loads(by["ratio"].read_text())
    ctl = rec["control_positions_one_off"]["max_abs_logit_diff"]

    def changed(**kw) -> str:
        """The verdict on the record that passes by the ratio, with something changed: why it failed, "" if it passed."""
        d = json.loads(json.dumps(rec))
        for k, v in kw.items():
            at, _, key = k.partition("__")
            if key:
                d[{"check": "check", "control": "control_positions_one_off"}[at]][key] = v
            else:
                d[k] = v
        passed, why = z8_verdict(d)
        return "" if passed else why
    bf = next(f for f in sorted(Z8_STORE.glob("**/z8_bf16.json")) if json.loads(f.read_text())["pass"] is False)
    t = tmp / "z8"
    t.mkdir(parents=True, exist_ok=True)
    (t / "cut.json").write_text(by["ratio"].read_text()[:200])
    with contextlib.redirect_stdout(io.StringIO()):
        codes = {k: cmd_z8(f) for k, f in (("ratio", by["ratio"]), ("floor", by["floor"]), ("bf16 failed", bf), ("cut", t / "cut.json"),
                                           ("missing", t / "none.json"))}
    cases = {"a bf16 failure, its drift far below its control's": "" if z8_verdict(json.loads(bf.read_text()))[0] else "refused",
             "a drift 999 times below the control's": changed(check__max_abs_logit_diff=ctl / 999.0),
             "codes outside the slot": changed(check__codes_in_slot=False),
             "the control within the tolerance": changed(control__within=True), "a silent control": changed(control_fires=False),
             "a drift that is not a number": changed(check__max_abs_logit_diff=float("nan"), check__within=True),
             "another precision": changed(precision="fp16"),
             "the exit codes": str(codes) if codes == {"ratio": 0, "floor": 0, "bf16 failed": 1, "cut": 3, "missing": 3} else ""}
    if changed():
        cases["the record unchanged"] = ""
    return ok, say, cases


OLD_MAPS = {"pastis": "/data/enric/reports/a2_seg/step70e/gen/p7j196_s42_20261128_141935/full_k8/score.json",
            "cloudsen12": "/data/enric/reports/a2_seg/step70j3/gen/c12j196_s42_20261128_230103/full_k8/score.json",
            "kurosiwo": "/data/enric/reports/a2_seg/umt/g2/gen/ksg2_s42_20261129_122655/full_k8/score.json"}


def _standin(src: Path, dst: Path, run: str, ck: str, kind: str) -> None:
    """A copy of a real record that names `run/ck` (the end-to-end check's stand-ins)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(src.read_text())
    fake = f"/standin/runs/{run}/{ck}"
    if kind == "map":
        d["source"]["checkpoint"] = fake
    elif kind == "z8":
        d["checkpoint"] = fake
    elif kind == "forgetting":
        d["checkpoint"], d["vocab"] = fake, 85_680
    else:
        d["checkpoint"] = fake
    dst.write_text(json.dumps(d))


def _end_to_end(tmp: Path, ben: dict) -> tuple:
    root = tmp / "e2e"
    bars = dict(ben)
    for t, f in OLD_MAPS.items():
        v = 100.0 * json.loads(Path(f).read_text())["result"]["mIoU"]
        bars[f"{t}/map"] = bar_row([v - 0.5, v, v + 0.5], RECORDED_SD[f"{t}/map"])
    (root).mkdir(parents=True, exist_ok=True)
    (root / "bars.json").write_text(json.dumps({"rows": bars, "pending": []}))
    s42 = BEN_VAL / "t1bs_s42_20261205_1312" / "checkpoint-3756" / "val"
    arms = {}
    for arm, run in (("M1", "standin_m1"), ("M0", "standin_m0")):
        a = {"run": run}
        if arm == "M1":
            for row in ROWS["ben"]:
                _standin(s42 / f"{row}.json", root / arm / "ben" / "val" / f"{row}.json", run, FINAL, "ben")
            a["ben"] = str(root / arm / "ben")
            for t, f in OLD_MAPS.items():
                _standin(Path(f), root / arm / t / "score.json", run, FINAL, "map")
                _standin(Path(f).parent.parent / "z8_bf16.json", root / arm / t / "z8_bf16.json", run, FINAL, "z8")
                a[t] = {"score": str(root / arm / t / "score.json"), "z8": str(root / arm / t / "z8_bf16.json")}
        fd = root / arm / "forgetting"
        _standin(N6_FORGET / "forgetting.json", fd / "forgetting.json", run, FINAL, "forgetting")
        if not (fd / "tokens_ce.npz").exists():
            (fd / "tokens_ce.npz").symlink_to(N6_FORGET / "tokens_ce.npz")
        md = root / arm / "margins"
        md.mkdir(parents=True, exist_ok=True)
        m = json.loads(N6_MARGINS.read_text())
        m["checkpoint"] = FINAL
        (md / "margins.json").write_text(json.dumps(m))
        _standin(N6_MARGINS.parent / "run.json", md / "run.json", run, FINAL, "run")
        a.update(forgetting=str(fd), margins=str(md / "margins.json"))
        arms[arm] = a
    spec = root / "c12_spec.json"
    spec.write_text(json.dumps({"bars": str(root / "bars.json"), "arms": arms}))
    out = root / "out"
    rc = cmd_c12(spec, out)
    r = json.loads((out / "c12.json").read_text()) if rc == 0 else {}
    want = {c: (r["arms"]["M1"]["cells"][c]["value"] >= bars[c]["bar"]) for c in CELLS} if r else {}
    ok8 = (rc == 0 and r["forgetting"]["passed"] and r["forgetting"]["groups"]["all"]["diff"] == 0.0
           and r["time"]["M1"]["passed"] and r["outcome"]["cell_at_parity"] == want)
    bad = dict(arms, M1=dict(arms["M1"], ben=str(s42.parent)))           # the M1 BEN record at S's checkpoint-3756
    spec_c = root / "c12_spec_ctl.json"
    spec_c.write_text(json.dumps({"bars": str(root / "bars.json"), "arms": bad}))
    try:
        cmd_c12(spec_c, root / "out_ctl")
        refused = ""
    except ValueError as e:
        refused = str(e)[:120]
    d8 = (f"stand-ins for M1 and M0 (real records renamed to checkpoint-2222): exit {rc}, outcome "
          f"{r.get('outcome', {}).get('outcome')}, forgetting M1 - M0 {r['forgetting']['groups']['all']['diff'] if r else None}, "
          f"time {r['time']['M1']['verdicts'] if r else None} verdicts; control, M1's BEN record at checkpoint-3756: "
          f"refused {bool(refused)} ({refused!r})")
    ok8 = ok8 and bool(refused)
    return ok8, d8


def _c14_run(root: Path, name: str, task: str, seed: int, start: str, fraction=None, cfg=None, init=None, log=None,
             shift: float = 0.0) -> dict:
    """A stand-in C1.4 run: S's own run of the task and seed under another name, its records changed only where C1.4
    changes them (start, allowed config keys), and its stored decodes renamed. `cfg`, `init`, `log`: a control's edits;
    `shift`: points added to its map score. Returns its REC."""
    import yaml
    src = RUNS / S_RUN[task].format(seed)
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    c = yaml.safe_load((src / "finetune_config.yaml").read_text())
    c.update(name=name, wandb_run_name=name, output_dir=f"x/{name}", tensorboard_dir=f"/x/{name}")
    c["finetune"]["init_from"] = f"/x/base/{start}"
    if task == "ben":
        c["model_config"]["vocab_size"] = 85_680
        c["finetune"]["reset"] = False
    if fraction is not None:
        c.update(num_train_steps=3375, stop_steps=3375)
        c["lr_scheduler_kwargs"]["num_decay_steps"] = 675
        if C14_SUBSETS[fraction]:
            c["seg"].update(subset="eo/data/subsets/x.json", subset_sha256=C14_SUBSETS[fraction])
    (cfg or (lambda x: None))(c)
    (d / "finetune_config.yaml").write_text(yaml.safe_dump(c))
    fi = json.loads((src / "finetune_init.json").read_text())
    fi.update(weights_sha256=C14_STARTS[start], init_kind="continued")
    if task == "ben":
        fi["reset"] = {"skipped": True}
    (init or (lambda x: None))(fi)
    (d / "finetune_init.json").write_text(json.dumps(fi))
    h = json.loads((src / "trainer_state.json").read_text())
    (log or (lambda x: None))(h)
    (d / "trainer_state.json").write_text(json.dumps(h))
    gen = root / "gen" / name
    if task == "ben":
        for s in BEN_SAVES:
            for row in ROWS["ben"]:
                _standin(BEN_VAL / src.name / f"checkpoint-{s}" / "val" / f"{row}.json",
                         gen / f"checkpoint-{s}" / "val" / f"{row}.json", name, f"checkpoint-{s}", "ben")
        return {"run_dir": str(d), "path": str(gen)}
    s_rec = next(r for r in json.loads(MAP_READ.read_text())["tasks"][MAP_KEY[task]]["runs"] if r["run"] == src.name)
    f = Path(s_rec["score_json"])
    _standin(f, gen / "score.json", name, s_rec["selected"], "map")
    _standin(f.parent.parent / f"z8_{s_rec['precision']}.json", gen / "z8.json", name, s_rec["selected"], "z8")
    if shift:
        doc = json.loads((gen / "score.json").read_text())
        doc["result"]["mIoU"] += shift / 100.0
        (gen / "score.json").write_text(json.dumps(doc))
    return {"run_dir": str(d), "path": str(gen / "score.json"), "z8": str(gen / "z8.json")}


def _c14_end_to_end(root: Path, bars: dict) -> tuple:
    """c14 on S's runs as M1+L (every difference must be exactly 0, so the reader picked S's saves), on S's KuroSiwo runs
    as both arms of the curve with 5 points added to M1-K's at 10%, and on S seed 42's decodes as Merge; then the controls,
    each refused."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "bars.json").write_text(json.dumps({"rows": bars, "pending": []}))

    def low_start(h):                                          # a start better than every later eval, as M1''s may be
        next(x for x in h["log_history"] if x.get("step") == 0 and "eval_loss" in x)["eval_loss"] = 0.5
    m1l = {t: [_c14_run(root, f"l{t}_s{s}", t, s, "M1+L", log=low_start if (t, s) == ("kurosiwo", 43) else None)
               for s in SEEDS] for t in TASKS}
    curve = {arm: {fr: [_c14_run(root, f"k{arm}_{fr}_s{s}", "kurosiwo", s, arm, fr,
                                 shift=5.0 if (arm, fr) == ("M1-K", "0.10") else 0.0) for s in SEEDS]
                   for fr in C14_SUBSETS} for arm in ("M1-K", "M0")}
    zs = Path("/data/enric/reports/paper_c/thread1/zeroshot")
    doc = json.loads((zs / "m1k_s42/kurosiwo/read.json").read_text())
    run, ck, sha = C14_ZERO["M1-K"]
    (root / "zero_m1k.json").write_text(json.dumps(dict(doc, checkpoint=f"/x/{run}/{ck}", weights_sha256=sha)))
    zero = {"M1-K": str(root / "zero_m1k.json"), "M0": str(zs / "m0_s42/kurosiwo/read.json")}

    def merged(name, edit=lambda d: None, weights="w" * 64) -> dict:
        tm = _merge_module()
        d = root / "runs" / name
        d.mkdir(parents=True, exist_ok=True)
        m = {"keep": tm.KEEP, "lambda": tm.LAM, "weights_sha256": "w" * 64,
             "adapters": {t: {"weights_sha256": s} for t, (_, s) in tm.ADAPTERS.items()}}
        edit(m)
        (d / "merge.json").write_text(json.dumps(m))
        (d / "SHA256SUMS").write_text(f"{weights}  ./checkpoint-0/model.safetensors\n")
        rec = {"run_dir": str(d), "ben": str(root / "gen" / name / "ben")}
        src = RUNS / S_RUN["ben"].format(42)
        for row in ROWS["ben"]:
            _standin(BEN_VAL / src.name / "checkpoint-3756" / "val" / f"{row}.json",
                     root / "gen" / name / "ben" / "val" / f"{row}.json", name, "checkpoint-0", "ben")
        for t in ("pastis", "cloudsen12", "kurosiwo"):
            f = Path(json.loads(MAP_READ.read_text())["tasks"][MAP_KEY[t]]["runs"][0]["score_json"])
            g = root / "gen" / name / t
            _standin(f, g / "score.json", name, "checkpoint-0", "map")
            _standin(f.parent.parent / "z8_bf16.json", g / "z8.json", name, "checkpoint-0", "z8")
            rec[t] = {"score": str(g / "score.json"), "z8": str(g / "z8.json")}
        return rec

    def read(name, **parts):
        sp = root / f"{name}.json"
        sp.write_text(json.dumps({"bars": str(root / "bars.json"), **parts}))
        cmd_c14(sp, root / name)
        return json.loads((root / name / "c14.json").read_text())

    def refused(name, **parts) -> str:
        try:
            read(name, **parts)
        except ValueError as e:
            return str(e).split(": ", 1)[-1][:110]
        return ""

    r = read("ok", m1l=m1l, label_curve=curve, zero_shot=zero, merge=merged("merge_ok"))
    q2_, q3_, mg = r["question_2"], r["question_3"], r["merge"]
    off2 = max(abs(x["diff"]) for x in q2_["cells"].values())
    rd = json.loads(MAP_READ.read_text())["tasks"]
    picks = {t: [x["cells"][f"{t}/map"]["pick"] for x in r["m1l_runs"][t]] for t in ("pastis", "cloudsen12", "kurosiwo")}
    want = {t: [x["selected"] for x in rd[MAP_KEY[t]]["runs"]] for t in picks}
    ex = q2_["cells"]["pastis/map"]["examples"]
    beside = {fr: b["M1-K"]["mean"] - b["M0"]["mean"] for fr, b in q3_["beside"].items()}
    ok = (off2 < 1e-9 and q2_["verdict"] == "level" and picks == want and q3_["helps"] and abs(q3_["diff"] - 5.0) < 1e-9
          and abs(beside["0.01"]) < 1e-9 and abs(beside["1.00"]) < 1e-9 and set(q3_["zero_shot"]) == {"M1-K", "M0"}
          and mg["verdict"] == "a competitive baseline" and ex["M1+L"] == [ex["M1"] + v for v in ex["S"]])
    up = [x["run"] for rs in r["m1l_runs"].values() for x in rs if x["above_start"]]
    md = (root / "ok/c14.md").read_text()
    ok = ok and up == ["lkurosiwo_s43"] and "lkurosiwo_s43 (0.500 at its start" in md and "start's: none." in md
    d9 = (f"S's 12 runs as M1+L: the reader's own saves {picks} (S's: {picks == want}) and BEN's best of 12 give every "
          f"difference {off2:.1e}, question 2 {q2_['verdict']}; S's KuroSiwo runs as the curve, +5 at M1-K's 10%: "
          f"{q3_['diff']:+.2f} against {q3_['margin']:.2f}, {q3_['helps']}, the other fractions {beside['0.01']:+.1e} and "
          f"{beside['1.00']:+.1e}; S seed 42 as Merge: {mg['verdict']}; a run that never beat its start counts and is named: {up}")

    def l_with(task, i, **kw):
        rs = list(m1l[task])
        rs[i] = _c14_run(root, f"ctl_{task}_{'_'.join(kw)}", task, SEEDS[i], "M1+L", **kw)
        return {**m1l, task: rs}

    def k_with(rec, fr="0.10"):
        return {**curve, "M0": {**curve["M0"], fr: [rec] + curve["M0"][fr][1:]}}

    def no_evals(h):
        h["log_history"] = [x for x in h["log_history"] if x["step"] == 0 or "eval_loss" not in x]

    def nan_loss(h):
        next(x for x in h["log_history"] if "loss" in x)["loss"] = float("nan")

    s_start = json.loads((RUNS / S_RUN["kurosiwo"].format(42) / "finetune_init.json").read_text())["weights_sha256"]
    other = _c14_run(root, "ctl_save", "kurosiwo", 42, "M0", "0.10")          # a decode of another save than the rule's
    for f, key in ((Path(other["path"]), "map"), (Path(other["z8"]), "z8")):
        _standin(f, f, "ctl_save", "checkpoint-2000", key)
    short = _c14_run(root, "ctl_ben_short", "ben", 42, "M1+L")
    shutil.rmtree(Path(short["path"]) / "checkpoint-3756")                     # the stand-in's copy of one save's decode
    cases = {
        "S's start": refused("c_start", label_curve=k_with(_c14_run(
            root, "ctl_start", "kurosiwo", 42, "M0", "0.10", init=lambda x: x.update(weights_sha256=s_start)))),
        "M0's start in M1-K's place": refused("c_arm", label_curve={**curve, "M1-K": curve["M0"]}),
        "another learning rate": refused("c_lr", m1l=l_with("pastis", 0, cfg=lambda c: c.update(learning_rate=1e-3))),
        "S's 6,250 steps on the curve": refused("c_steps", label_curve=k_with(_c14_run(
            root, "ctl_steps", "kurosiwo", 42, "M0", "0.10", cfg=lambda c: c.update(num_train_steps=6250, stop_steps=6250)))),
        "the 1% subset at 10%": refused("c_subset", label_curve=k_with(curve["M0"]["0.01"][0])),
        "BEN's rows reset": refused("c_reset", m1l=l_with("ben", 1, init=lambda x: x.update(reset={"rows": [81188, 81209]}))),
        "seed 42 twice": refused("c_seeds", m1l={**m1l, "kurosiwo": [m1l["kurosiwo"][0]] * 2 + [m1l["kurosiwo"][2]]}),
        "two seeds": refused("c_two", m1l={**m1l, "pastis": m1l["pastis"][:2]}),
        "a nan loss": refused("c_nan", m1l=l_with("cloudsen12", 2, log=nan_loss)),
        "no eval after step 0": refused("c_evals", m1l=l_with("pastis", 1, log=no_evals)),
        "a BEN save not decoded": refused("c_ben", m1l={**m1l, "ben": [short] + m1l["ben"][1:]}),
        "another save than the rule's": refused("c_save", label_curve=k_with(other)),
        "M1-K's zero-shot read of 8 Dec": refused("c_zero", label_curve=curve, zero_shot={
            "M1-K": str(zs / "m1k_s42/kurosiwo/read.json")}),
        "Merge of another adapter": refused("c_merge", merge=merged(
            "merge_bad", lambda d: d["adapters"]["ben"].update(weights_sha256="0" * 64))),
        "Merge's weights replaced": refused("c_merge_w", merge=merged("merge_w", weights="0" * 64))}
    return ok, d9, cases


def cmd_z8(record: Path) -> int:
    """One Z8 record's verdict as an exit code: 0 passed, 1 failed, 3 no readable record (neither, so no precision follows
    from it). 2 is argparse's and 1 also Python's own for a crash, so a caller reads the printed word too."""
    try:
        d = json.loads(record.read_text())
        if not {"precision", "pass", "control_fires", "check", "control_positions_one_off"} <= set(d):
            raise ValueError("not a Z8 record")
    except (OSError, ValueError, TypeError) as e:
        print(f"Z8 unreadable: {record}: {e}")
        return 3
    passed, why = z8_verdict(d)
    print(f"Z8 {'passed' if passed else 'failed'}: {why}")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bars")
    b.add_argument("--out", type=Path, default=OUT)
    for n in ("c12", "c14"):
        p = sub.add_parser(n)
        p.add_argument("spec", type=Path)
        p.add_argument("--out", type=Path, default=OUT)
    sub.add_parser("z8").add_argument("record", type=Path)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "z8":
        return cmd_z8(a.record)
    if a.cmd == "bars":
        return cmd_bars(a.out)
    if a.cmd == "c12":
        return cmd_c12(a.spec, a.out)
    if a.cmd == "c14":
        return cmd_c14(a.spec, a.out)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
