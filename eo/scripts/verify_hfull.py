#!/usr/bin/env python
"""Paper C, the consistency test, Step 4's build step 5 (docs plan paper_c_consistency.md, 4.16): H-full's CPU gate.
H-full is M1''s recipe (Thread 1's C1.5: eo_thread1/m1, six task slots an update, R's fractions of the run) from N6's
stable save with MM-5B as a fifth task at its specialist's exposure: conf/pretrain_vision/eo_consistency/hfull.yaml.
The tree under test is this file's; the parent tree (--parent-tree) is the commit before the edits, whose
thread1_mix.py, stream_losses.py and init.py are Thread 1's. `.venv`, on the CPU. Every check ships with a deliberately
broken control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_hfull.py --parent-tree <dir> [--only H1,H2,...] [--out <dir>]

  H1  The M arms are unchanged: on this tree, thread1_mix.plan's data settings and schedule hash equal the parent
      tree's for eo_thread1/m0, m1, m1k and m1_cpu_smoke, M1' (R) at seed 42, C1.5's seeds 43-46, and every
      eo_mor_mx config                 | a tree with mm5b inserted mid-way in the streams' codes changes M1's schedule
  H2  MM-5B's stream is its specialist's: at seeds 42 and 43, the mm5b micro-batches at the stream's start, around its
      first epoch boundary, in its middle and at its end hold, row by row, the specialist's training set (eo_seg/mm5b_s
      at the seed, through seg_dataset.build) at the same (epoch, position): the member is order(e)[g % E], all five
      keys equal over the micro-batch's width, the rest of the example padding
                                       | the specialist at the other seed; the draw epoch one on
  H3  The schedule and the numbers: hfull.yaml's exposure, length, warm-up, stable end, decay and save cadence follow
      4.16's rule from the specialist's two kept saves (select41.json); at seeds 42 and 43 no update holds more than 6
      task micro-batches, the spare slots are replay, every stream is served exactly its total (MM-5B's
      ceil(X / per)), the replay kinds within one of each other in every update; the LR warms to 3e-4 at W, holds to S,
      decays linearly to 0 at U; S is a save and an eval; no save is deleted
                                       | the run one update shorter is refused; a cadence that misses S fails
  H4  The other tasks are M1''s: at seeds 42 and 43 each of BEN's two streams, PASTIS-7's, CloudSen12's and
      KuroSiwo's serves the same micro-batches (members) in the same order as M1' at that seed (R at 42, C1.5 at 43),
      and its record is M1''s                | M1' at the other seed
  H5  The stream log: every micro-batch of H-full's first and last updates, and MM-5B's first, middle and last
      micro-batches, read from their content (eo/train/stream_losses.StreamClassifier) as the schedule names them
                                       | the parent tree's classifier reads MM-5B's micro-batches as single
      (12:16, Thread 1's gate 3) an MM-5B micro-batch with a PASTIS-7 row planted reads mixed; N6's replay never reads
      as mm5b: 64+ replay micro-batches (updates 1 and U, and 24 of each kind spread over the run) read as scheduled,
      32+ of them hold TerraMesh's LULC BO, which is not among the classifier's mm5b rows
                                       | a replay micro-batch with its LULC BO replaced by MM-5B's L2 row reads mm5b
  H6  init: untrained_map_rows refuses H-full's data record, and gives the parent's rows for M1''s and M0's
                                       | the parent tree's init reads H-full's three mm5b rows as untrained
      (12:16, Thread 1's gate 4) map_rows_to_reset ("all", "pastis") refuses it too; the record with mm5b under
      as_replay is not refused, its rows hold mm5b's three and equal the parent's on that record
  H7  pretrain.py on the CPU, 2 updates of eo_consistency/hfull_cpu_smoke (MM-5B at 2,222 examples: one micro-batch
      in update 1, none in update 2): exit 0; every micro-batch the five int64 keys and its scheduled stream; each log
      line the scheduled streams, finite, the loss their micro-batches' mean, so loss_stream_mm5b at step 1 and not at
      step 2; the init M1''s (continue, BEN reset); the data record the plan's settings; preflight's thread1 data check
      passes H-full at seeds 42 and 43
                                       | the smoke at 161,665 ids is refused; the log read against a schedule that
                                         calls MM-5B's micro-batches single; step 1's line read against update 2's
                                         schedule (no MM-5B served)
  H8  The eval sets (thread1_mix.build_eval, which H7's smoke never runs): at seeds 42 and 43, H-full evaluates M1''s
      sets plus mm5b; mm5b's micro-batches (21 examples) hold, row by row, the specialist's selection set (eo_seg/mm5b_s's
      eval role: val, format mix, 1,026 views, the same at both seeds); every other set has M1''s length at that seed,
      and its first and last micro-batches equal M1''s
                                       | the selection set one row on
  Added 12:16 (docs plan 4.16), from Thread 1's review of the scope, before any of them ran:
  H9  T3's rule on H-full: at seeds 42 and 43, verify_thread1.py's own _t3_on on H-full's mixture (its stream lookup
      over ALL_STREAMS, substituted here): every task stream, mm5b included, serves its specialist's examples in its
      order and draw at the start, around the first epoch boundary (MM-5B's micro-batch 251 holds examples
      5,271-5,291) and at the end                      | the specialist at the next seed (T3's)
      MM-5B's formats over its epochs 0 and 38 at each seed: every example's written order (its task tokens' order, read
      from its content) is the format the specialist deals it there; by slot 880 of each D, 1,320 of C, 88 of each F
      order; by written order 968 of each level alone, 1,408 of 123, 88 of each other order
                                       | the same counts over the 5,280 examples across epochs 0 and 1 miss the deal
  H10 T6's rules on H-full's schedule at seeds 42 and 43: U updates of 16; 6 task slots an update, the spare ones
      replay (10+ replay micro-batches an update, 10 U + spare in all); single- and four-date within one of each other
      in every update and equal in total; every exposure exact, each example once (BEN 240,000, PASTIS-7 28,416,
      CloudSen12 200,000, KuroSiwo 108,000, MM-5B X); each task's micro-batches M1''s at the seed, MM-5B's N; each
      task's longest gap within T6's limit, ceil(1 / rate) + 1
                                       | MM-5B's exposure one example short
  H11 T19r's comparison on H-full: verify_thread1.py's own t19r with H-full's config and overrides in C1.5's place:
      at seed 43 with +thread1.replay.seed=42 the replay's micro-batches (both kinds: the first of draw epoch 28, both
      sides of its boundary with 29, the last) equal N6's at seed 42, five keys, and N6's record matches
                                       | the pin unset (T19r's, the record check off)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CONFIG = "eo_consistency/hfull"
SMOKE = "eo_consistency/hfull_cpu_smoke"
SPEC_CONFIG = "eo_seg/mm5b_s"
SPEC_RUNS = {42: Path("/data/enric/runs/pretrain/a2_seg/mm5bs_s42_20261212_1020"),
             43: Path("/data/enric/runs/pretrain/a2_seg/mm5bs_s43_20261212_1020")}
EPOCH_EXAMPLES = 5280                 # MM-5B's training epoch at batch 32 (4.15)
SLOTS = 6
PEAK = 3e-4
M_START_SHA = "ab89c9702607182931b4c50ed15898d4e8955b905bc4cf3c1d13194a8d15d97d"   # checkpoint-20720 at 85,680
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
THREADS = 3
#: M1''s four exposures (verify_thread1.py's EXPOSURE, as Thread 1's review lists them, 12 Dec)
EXPOSURE_M = {"ben": 240_000, "pastis": 28_416, "cloudsen12": 200_000, "kurosiwo": 108_000}
SMOKE_MM5B = 2222                     # hfull_cpu_smoke.yaml: 1,111 micro-batches of 2, in update 1 and not in update 2
#: M1''s recipes (Thread 1, C1.3 and C1.5; eo/scripts/verify_thread1.py R_OVR, C15_OVR)
R_OVR = ["thread1.task_slots=6", "thread1.updates=3067", "num_train_steps=3067", "stop_steps=3067",
         "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=583", "save_steps=207", "eval_steps=207"]
C15_OVR = ["thread1.task_slots=6", "thread1.updates=3068", "num_train_steps=3068", "stop_steps=3068",
           "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=584", "save_steps=207", "eval_steps=207",
           "+thread1.replay.seed=42"]
PIN = "+thread1.replay.seed=42"
OUT = Path("/data/enric/reports/paper_c/consistency/step5/gate")
RESULTS: List[tuple] = []
_CACHE: dict = {}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _env() -> None:
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")


def m1p(seed: int) -> List[str]:
    """M1''s overrides at a seed: R at 42 (as it ran), C1.5 at 43-46."""
    return (R_OVR if seed == 42 else C15_OVR) + [f"seed={seed}"]


def hf(seed: int) -> List[str]:
    """H-full's overrides at a seed: the replay pinned to N6's seed-42 stream at seed 43 (4.9 item 12 (c))."""
    return ([PIN] if seed != 42 else []) + [f"seed={seed}"]


def _plan(config: str, overrides=()):
    from eo.data import thread1_mix as TM
    key = ("plan", config, tuple(overrides))
    if key not in _CACHE:
        _env()
        _CACHE[key] = TM.plan(TM.compose(config, list(overrides)))
    return _CACHE[key]


def _mixture(config: str, overrides=()):
    from eo.data import thread1_mix as TM
    key = ("mixture", config, tuple(overrides))
    if key not in _CACHE:
        _env()
        _CACHE[key] = TM.build_train(TM.compose(config, list(overrides)))
    return _CACHE[key]


def _load_parent(tree: Path, rel: str, name: str):
    """A module of the parent tree, loaded from its file under another name (its imports resolve in this tree; the
    modules it imports are unchanged by the edit)."""
    spec = importlib.util.spec_from_file_location(name, str(tree / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _vt1():
    """This tree's eo/scripts/verify_thread1.py as a module (H9-H11 run Thread 1's own rules), loaded once."""
    if "vt1" not in _CACHE:
        _env()
        _CACHE["vt1"] = _load_parent(REPO, "eo/scripts/verify_thread1.py", "verify_thread1_for_hfull")
    return _CACHE["vt1"]


@contextlib.contextmanager
def _patched(mod, **attrs):
    """Set module attributes for the duration (Thread 1's checks with H-full's lookups), then restore them."""
    old = {k: getattr(mod, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(mod, k, v)
        yield mod
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def _adopt(vt1, n0: int, rename=None) -> int:
    """verify_thread1's results recorded since n0, as this gate's (name prefixes renamed); returns how many."""
    rows = vt1.RESULTS[n0:]
    for name, verdict, detail in rows:
        for a, b in (rename or {}).items():
            if name.startswith(a):
                name = b + name[len(a):]
        RESULTS.append((name, verdict, detail))
    return len(rows)


# --------------------------------------------------------------------------- 4.16's rule
def kept_epochs() -> Dict[int, int]:
    """Each specialist seed's kept save, in epochs (select41.json, pulled from lts4)."""
    out = {}
    for s, run in SPEC_RUNS.items():
        sel = json.loads((run / "select41.json").read_text())["selected"]
        if not sel.get("exists"):
            raise RuntimeError(f"{run}: the selected save is not there")
        out[s] = int(sel["epoch"])
    return out


def _half_up(x: float) -> int:
    return math.floor(x + 0.5)


def schedule_numbers(U: int) -> Dict[str, int]:
    """4.16 as amended (11:53): d = round(207 U / 3,067); the stable end S the multiple of d nearest
    floor(1,800 U / 2,222), the lower on a tie; warm-up round(111 U / 2,222); decay U - S. Rounding half up."""
    d = _half_up(207 * U / 3067)
    q = ((1800 * U) // 2222) / d
    S = d * (math.floor(q) if q - math.floor(q) <= 0.5 else math.ceil(q))
    return {"U": U, "W": _half_up(111 * U / 2222), "S": S, "D": U - S, "d": d}


def rule(k_max: int, task_mb: Dict[int, int], per: int) -> Dict[str, int]:
    """4.16: X, MM-5B's micro-batches N, the length U, and U's schedule numbers."""
    X = int(k_max) * EPOCH_EXAMPLES
    N = -(-X // int(per))
    U = max(-(-(int(t) + N) // SLOTS) for t in task_mb.values())
    return {"X": X, "N": N, **schedule_numbers(U)}


def _cfg_numbers(cfg) -> Dict[str, int]:
    from omegaconf import OmegaConf
    c = OmegaConf.to_container(cfg, resolve=True)
    t1 = c["thread1"]
    return {"X": int(t1["tasks"]["mm5b"]["exposure"]), "U": int(t1["updates"]), "steps": int(c["num_train_steps"]),
            "stop": int(c["stop_steps"]), "W": int(c["num_warmup_steps"]),
            "D": int(c["lr_scheduler_kwargs"]["num_decay_steps"]), "save": int(c["save_steps"]),
            "eval": int(c["eval_steps"]), "slots": int(t1["task_slots"])}


def _lr_curve(c: dict, n: int) -> np.ndarray:
    """The LR at every update 0..n as HF steps it (verify_thread1.py's _lr_curve)."""
    from transformers import get_scheduler
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=float(c["learning_rate"]))
    sch = get_scheduler(c.get("lr_scheduler_type", "cosine_with_min_lr"), optimizer=opt,
                        num_warmup_steps=int(c["num_warmup_steps"]), num_training_steps=int(c["num_train_steps"]),
                        scheduler_specific_kwargs=dict(c.get("lr_scheduler_kwargs", {"min_lr_rate": 0.1})))
    out = []
    for _ in range(n + 1):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    return np.array(out)


def _lr_problems(cfg, U: int, W: int, S: int) -> tuple:
    from omegaconf import OmegaConf
    c = OmegaConf.to_container(cfg, resolve=True)
    probs = []
    if int(c["num_train_steps"]) != U or int(c["stop_steps"]) != U:
        return [f"num_train_steps {c['num_train_steps']}, stop_steps {c['stop_steps']}, not {U}"], {}
    if float(c["learning_rate"]) != PEAK:
        probs.append(f"learning_rate {c['learning_rate']}, not {PEAK}")
    lr = _lr_curve(c, U)
    if not np.isclose(lr[W], PEAK, rtol=1e-9, atol=0) or not (lr[:W] < PEAK).all():
        probs.append(f"the peak not first reached at {W} (lr[{W}] {lr[W]:.3e})")
    if not np.allclose(lr[W:S + 1], PEAK, rtol=1e-12, atol=0):
        probs.append(f"not flat at the peak over {W}-{S}")
    if not lr[S + 1] < PEAK:
        probs.append(f"still at the peak at {S + 1}: the decay does not start at {S}")
    dd = np.diff(lr[S:U + 1])
    if not (np.allclose(dd, dd[0], rtol=1e-6) and dd[0] < 0 and abs(lr[U]) < 1e-12):
        probs.append(f"not linear to 0 over {S}-{U} (lr[{U}] {lr[U]:.3e})")
    ss, es = int(c["save_steps"]), int(c["eval_steps"])
    if S % ss or S % es:
        probs.append(f"{S} is not a save and an eval (save_steps {ss}, eval_steps {es})")
    if c.get("save_total_limit") is not None:
        probs.append(f"save_total_limit {c.get('save_total_limit')}: saves may be deleted")
    facts = {"type": c.get("lr_scheduler_type"), "lr at": {k: float(lr[k]) for k in (0, W - 1, W, S, S + 1, U)},
             "saves": len(range(ss, U, ss)) + 1, "eval rounds": len(range(es, U, es)) + 1 + bool(c.get("eval_on_start"))}
    return probs, facts


def _schedule_problems(p) -> list:
    """No update holds more than SLOTS task micro-batches, and the spare task slots are replay; every stream is served
    exactly its total; the two replay kinds within one of each other in every update (verify_thread1.py T19's, over
    ALL_STREAMS)."""
    from eo.data import thread1_mix as TM
    M, U = p.microbatches, p.schedule.updates
    codes = np.asarray(p.schedule.codes).reshape(U, M)
    tasks = [x for x in p.schedule.totals if x not in TM.REPLAY]
    per_update = np.isin(codes, [TM.ALL_STREAMS.index(x) for x in tasks]).sum(1)
    spare = SLOTS * U - sum(int(p.schedule.totals[x]) for x in tasks)
    probs = []
    if spare < 0 or (per_update > SLOTS).any():
        probs.append(f"more task micro-batches than {SLOTS} slots an update")
    if int((SLOTS - per_update).sum()) != spare:
        probs.append(f"{int((SLOTS - per_update).sum())} task slots served as replay, not {spare}")
    for x, n in p.schedule.totals.items():
        got = int((codes == TM.ALL_STREAMS.index(x)).sum())
        if got != int(n):
            probs.append(f"{x}: {got} slots for {n} micro-batches")
    for x, st in p.task_streams.items():
        if int(p.schedule.totals.get(x, 0)) != int(st.total):
            probs.append(f"{x}: the schedule serves {p.schedule.totals.get(x, 0)} of its {st.total} micro-batches")
    apart = np.abs((codes == TM.ALL_STREAMS.index("single")).sum(1) - (codes == TM.ALL_STREAMS.index("temporal")).sum(1))
    if (apart > 1).any():
        probs.append(f"the replay kinds {int(apart.max())} apart in an update")
    return probs


def _task_mb(p) -> int:
    """M1''s four tasks' micro-batches in a plan (BEN's two streams, PASTIS-7, CloudSen12, KuroSiwo)."""
    from eo.data import thread1_mix as TM
    return sum(int(p.task_streams[x].total) for x in TM.TASK_STREAMS if x in p.task_streams)


# --------------------------------------------------------------------------- H1
_WORKER = r"""
import hashlib, json, os, sys
sys.path.insert(0, os.getcwd())
from util.env import load_dotenv
load_dotenv()
os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", %(root)r)
from eo.data import thread1_mix as TM
out = {}
for key, config, ovr in json.loads(sys.argv[1]):
    try:
        p = TM.plan(TM.compose(config, ovr))
        s = json.dumps(p.settings, sort_keys=True)
        out[key] = {"settings": hashlib.sha256(s.encode()).hexdigest(), "schedule": p.schedule.sha256(),
                    "totals": p.schedule.totals}
    except Exception as e:
        out[key] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}
print("H1JSON " + json.dumps(out))
"""


def _h1_run(tree: Path, cases) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(tree), OMP_NUM_THREADS=str(THREADS))
    r = subprocess.run([sys.executable, "-c", _WORKER % {"root": TRAIN_ROOT}, json.dumps(cases)], cwd=str(tree),
                       env=env, capture_output=True, text=True, timeout=7200)
    line = [x for x in r.stdout.splitlines() if x.startswith("H1JSON ")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"{tree}: exit {r.returncode}: {(r.stdout + r.stderr).strip()[-600:]}")
    return json.loads(line[-1][len("H1JSON "):])


def h1(parent: Path) -> None:
    t0 = time.time()
    conf = REPO / "conf/pretrain_vision"
    cases = [("m0", "eo_thread1/m0", []), ("m1", "eo_thread1/m1", []), ("m1k", "eo_thread1/m1k", []),
             ("m1_cpu_smoke", "eo_thread1/m1_cpu_smoke", []), ("m1p_s42", "eo_thread1/m1", m1p(42))]
    cases += [(f"c15_s{s}", "eo_thread1/m1", m1p(s)) for s in (43, 44, 45, 46)]
    cases += [(f"mor_{f.stem}", f"eo_mor_mx/{f.stem}", []) for f in sorted((conf / "eo_mor_mx").glob("*.yaml"))]
    mine, theirs = _h1_run(REPO, cases), _h1_run(parent, cases)
    diff = [k for k, *_ in cases if mine.get(k) != theirs.get(k)]
    errors = {k: v["error"] for k, v in mine.items() if "error" in v}
    built = [k for k, v in mine.items() if "error" not in v]
    record("H1 the M arms: plan settings and schedule hash equal the parent tree's", not diff and len(built) >= 9
           and all(mine[k].get("error") == theirs[k].get("error") for k in errors),
           f"{len(cases)} configs, {len(built)} build on both trees, equal: {len(cases) - len(diff)}; differ: {diff}; "
           f"errors on both trees alike: {errors}; m1 schedule {mine['m1'].get('schedule', '')[:12]}, M1' (R) "
           f"{mine['m1p_s42'].get('schedule', '')[:12]}; {time.time() - t0:.0f} s")
    # control: mm5b inserted mid-way in the streams' codes
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        broken = Path(td) / "tree"
        subprocess.run(["cp", "-a", str(REPO), str(broken)], check=True)
        f = broken / "eo/data/thread1_mix.py"
        s = f.read_text()
        old = "ALL_STREAMS = STREAMS + EXTRA_TASKS"
        if s.count(old) != 1:
            record("H1 control: mm5b mid-way in the codes", False, "the edit's line is not in this tree")
            return
        f.write_text(s.replace(old, "ALL_STREAMS = REPLAY + EXTRA_TASKS + TASK_STREAMS"))
        b = _h1_run(broken, [c for c in cases if c[0] in ("m1", "m0")])
    record("H1 control: a tree with mm5b mid-way in the streams' codes changes M1's schedule",
           b["m1"].get("schedule") != theirs["m1"].get("schedule"),
           f"m1 {b['m1'].get('schedule', '')[:12]} against the parent's {theirs['m1'].get('schedule', '')[:12]}; "
           f"m0 (replay only) {'equal' if b['m0'] == theirs['m0'] else 'differs'}")


# --------------------------------------------------------------------------- H2
def _row_problems(b: dict, r: int, ref: dict, pad: int) -> list:
    """Row r of micro-batch b against one example (verify_thread1.py's _row_problems)."""
    from eo.data import thread1_mix as TM
    L = int(b["input_ids"].shape[1])
    out = [k for k in TM.KEYS if int(ref[k].shape[0]) < L or not torch.equal(b[k][r], ref[k][:L])]
    if ((ref["input_ids"][L:] != pad).any() or (ref["attention_mask"][L:] != 0).any()
            or (ref["labels"][L:] != -100).any()):
        out.append("its tail is not padding")
    return out


def _specialist(seed: int):
    from eo.data import seg_dataset as SD
    from eo.data import thread1_mix as TM
    key = ("spec", seed)
    if key not in _CACHE:
        _env()
        with contextlib.redirect_stdout(sys.stderr):
            _CACHE[key] = SD.build(TM.compose(SPEC_CONFIG, [f"seed={seed}"]), "train")
    return _CACHE[key]


def _h2_picks(st) -> list:
    E, per, n = int(st.E), int(st.per), int(st.total)
    b = E // per
    return sorted({0, 1, 2, b - 1, b, b + 1, n // 2, n - 1} & set(range(n)))


def _h2_compare(st, ref, picks, epoch_shift: int = 0) -> tuple:
    """(rows compared, problems) of stream st's micro-batches `picks` against `ref` at each member's (epoch, position)."""
    pad = int(ref.lay.pad_id)
    probs, rows = [], 0
    for m in picks:
        b = st.microbatch(m)
        mem = st.members(m)
        lo = m * st.per
        for r, (e, sample) in enumerate(mem):
            g = lo + r
            pos = g % st.E
            if int(ref.order(e)[pos]) != int(sample):
                probs.append(f"mb {m} row {r}: member {sample}, the specialist's order({e})[{pos}] {int(ref.order(e)[pos])}")
                continue
            ref.set_draw_epoch(e + epoch_shift)
            want = ref[pos] if epoch_shift == 0 else ref.sequence(ref.draw_view(int(sample), e + epoch_shift))
            bad = _row_problems(b, r, want, pad)
            rows += 1
            if bad:
                probs.append(f"mb {m} row {r} (epoch {e}, position {pos}): {bad}")
    return rows, probs


def h2() -> None:
    t0 = time.time()
    for seed in (42, 43):
        p = _plan(CONFIG, hf(seed))
        st = p.task_streams["mm5b"]
        ref = _specialist(seed)
        picks = _h2_picks(st)
        rows, probs = _h2_compare(st, ref, picks)
        fmts = sorted({ref.format_at(g % st.E, g // st.E) for m in picks for g in range(m * st.per,
                       min((m + 1) * st.per, st.exposure))})
        record(f"H2 seed {seed}: MM-5B's micro-batches are the specialist's examples, row by row",
               not probs and rows >= 100,
               f"{len(picks)} micro-batches {picks} of {st.total} ({st.per} a micro-batch, epoch {st.E}), {rows} rows, "
               f"formats {fmts}; problems {probs[:2]}; {time.time() - t0:.0f} s")
        other = _specialist(85 - seed)                         # 42 <-> 43
        _, cp = _h2_compare(st, other, picks[:3])
        record(f"H2 control seed {seed}: the specialist at seed {85 - seed}", bool(cp), f"{len(cp)} rows differ: {cp[:1]}")
        _, cp2 = _h2_compare(st, ref, picks[:3], epoch_shift=1)
        record(f"H2 control seed {seed}: the draw epoch one on", bool(cp2), f"{len(cp2)} rows differ: {cp2[:1]}")


# --------------------------------------------------------------------------- H3
def h3() -> None:
    from eo.data import thread1_mix as TM
    t0 = time.time()
    k = kept_epochs()
    task_mb = {s: _task_mb(_plan("eo_thread1/m1", m1p(s))) for s in (42, 43)}
    p42 = _plan(CONFIG, hf(42))
    per = int(p42.task_streams["mm5b"].per)
    want = rule(max(k.values()), task_mb, per)
    cfg = TM.compose(CONFIG, hf(42))
    got = _cfg_numbers(cfg)
    num_probs = [f"{a} {got[b]} not {want[c]}" for a, b, c in
                 (("exposure", "X", "X"), ("updates", "U", "U"), ("num_train_steps", "steps", "U"),
                  ("stop_steps", "stop", "U"), ("warm-up", "W", "W"), ("decay", "D", "D"), ("save_steps", "save", "d"),
                  ("eval_steps", "eval", "d")) if got[b] != want[c]]
    if got["slots"] != SLOTS:
        num_probs.append(f"task_slots {got['slots']}")
    own = {u: schedule_numbers(u) for u in (3067, 3068)}
    if (own[3067]["d"], own[3067]["S"], own[3067]["W"], own[3067]["D"]) != (207, 2484, 153, 583):
        num_probs.append(f"the rule does not give R's numbers: {own[3067]}")
    if (own[3068]["d"], own[3068]["S"], own[3068]["W"], own[3068]["D"]) != (207, 2484, 153, 584):
        num_probs.append(f"the rule does not give C1.5's numbers: {own[3068]}")
    record("H3 hfull.yaml's numbers follow 4.16's rule from the specialist's kept saves", not num_probs,
           f"kept epochs {k}; M1''s task micro-batches {task_mb}; per {per}; rule {want}; problems {num_probs}")
    for seed in (42, 43):
        p = _plan(CONFIG, hf(seed))
        probs = _schedule_problems(p)
        mm = int(p.schedule.totals.get("mm5b", 0))
        if mm != want["N"]:
            probs.append(f"mm5b served {mm}, not ceil(X / {per}) = {want['N']}")
        spare = SLOTS * p.schedule.updates - sum(int(v) for x, v in p.schedule.totals.items() if x not in TM.REPLAY)
        record(f"H3 seed {seed}: the schedule", not probs,
               f"{p.schedule.updates} updates of {p.microbatches}; totals {p.schedule.totals}; spare {spare}; "
               f"schedule {p.schedule.sha256()[:12]}; problems {probs[:3]}")
    lp, facts = _lr_problems(cfg, want["U"], want["W"], want["S"])
    record("H3 the LR and the saves", not lp, f"{facts}; problems {lp}")
    # controls
    short = want["U"] - 1
    ovr = [f"thread1.updates={short}", f"num_train_steps={short}", f"stop_steps={short}"]
    refused = {}
    for seed in (42, 43):
        try:
            _env()
            TM.plan(TM.compose(CONFIG, hf(seed) + ovr))
            refused[seed] = False
        except ValueError as e:
            refused[seed] = str(e).splitlines()[0][:120]
    record("H3 control: the run one update shorter is refused", any(isinstance(v, str) for v in refused.values()),
           f"at {short} updates: {refused}")
    bad_d = next(v for v in range(want["d"] + 1, want["S"]) if want["S"] % v)
    lp2, _ = _lr_problems(TM.compose(CONFIG, hf(42) + [f"save_steps={bad_d}", f"eval_steps={bad_d}"]),
                          want["U"], want["W"], want["S"])
    record("H3 control: a cadence that misses the stable end", bool(lp2), f"every {bad_d}: {lp2}")
    print(f"H3 {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------- H4
def _members_all(st) -> list:
    return [tuple(map(tuple, st.members(q))) for q in range(int(st.total))]


def h4() -> None:
    from eo.data import thread1_mix as TM
    t0 = time.time()
    sig = {}
    for seed in (42, 43):
        h, m = _plan(CONFIG, hf(seed)), _plan("eo_thread1/m1", m1p(seed))
        probs = []
        for x in TM.TASK_STREAMS:
            if x not in m.task_streams:
                continue
            a, b = _members_all(h.task_streams[x]), _members_all(m.task_streams[x])
            sig[(seed, x)] = hashlib.sha256(json.dumps(b).encode()).hexdigest()
            if a != b:
                probs.append(f"{x}: {sum(u != v for u, v in zip(a, b))} of {len(b)} micro-batches differ "
                             f"(totals {len(a)}, {len(b)})")
        for t in TM.TASKS:
            if h.settings["tasks"].get(t) != m.settings["tasks"].get(t):
                probs.append(f"{t}'s record differs")
        record(f"H4 seed {seed}: the four tasks' streams and records are M1''s at that seed", not probs,
               f"{[x for x in TM.TASK_STREAMS if x in m.task_streams]}; problems {probs}")
    m43 = _plan("eo_thread1/m1", m1p(43))
    h42 = _plan(CONFIG, hf(42))
    same = [x for x in TM.TASK_STREAMS if x in m43.task_streams
            and _members_all(h42.task_streams[x]) == _members_all(m43.task_streams[x])]
    record("H4 control: M1' at seed 43 against H-full at 42", not same, f"streams equal: {same}; {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------- H5
def _index_of(ds, stream: str, ordinal: int) -> int:
    from eo.data import thread1_mix as TM
    s = ds.schedule
    at = np.flatnonzero((s.codes == TM.ALL_STREAMS.index(stream)) & (s.ordinals == int(ordinal)))
    if len(at) != 1:
        raise RuntimeError(f"{stream} micro-batch {ordinal}: {len(at)} indices")
    return int(at[0])


def h5(parent: Path) -> None:
    from eo.train.stream_losses import StreamClassifier
    t0 = time.time()
    ds = _mixture(CONFIG, hf(42))
    sc = StreamClassifier(int(ds.data_settings["vocab_size"]))
    M, U = ds.microbatches_per_update, ds.updates
    idx = list(range(M)) + list(range((U - 1) * M, U * M))
    n_mm = int(ds.schedule.totals["mm5b"])
    mm_idx = [_index_of(ds, "mm5b", q) for q in sorted({0, n_mm // 2, n_mm - 1})]
    bad, seen = [], {}
    for i in idx + mm_idx:
        s, _ = ds.stream_at(i)
        want = "ben" if s.startswith("ben") else s
        got = sc.classify(ds[i]["input_ids"])
        seen[want] = seen.get(want, 0) + 1
        if got != want:
            bad.append((i, want, got))
    record("H5 the stream log: H-full's micro-batches read as their scheduled streams", not bad and "mm5b" in seen,
           f"updates 1 and {U} and MM-5B's {len(mm_idx)} picks: {seen}; mismatches {bad[:3]}; {time.time() - t0:.0f} s")
    old = _load_parent(parent, "eo/train/stream_losses.py", "parent_stream_losses")
    osc = old.StreamClassifier(int(ds.data_settings["vocab_size"]))
    reads = [osc.classify(ds[i]["input_ids"]) for i in mm_idx]
    record("H5 control: the parent tree's classifier reads MM-5B's micro-batches as single",
           all(r == "single" for r in reads), f"{reads}")
    # (12:16, Thread 1's gate 3) a PASTIS-7 row planted in an MM-5B micro-batch reads mixed
    from eo.data import map_vocab as MV
    from eo.data import temporal_vocab_nc as TV
    from eo.data import thread1_mix as TM
    V = int(ds.data_settings["vocab_size"])
    pad = int(MV.for_total(V).pad_id)
    b, pa = ds[mm_idx[0]]["input_ids"], ds[_index_of(ds, "pastis", 0)]["input_ids"]
    W = max(int(b.shape[1]), int(pa.shape[1]))
    wide = [torch.nn.functional.pad(x, (0, W - int(x.shape[1])), value=pad) for x in (b[1:], pa[:1])]
    planted = sc.classify(torch.cat(wide, 0))
    record("H5 an MM-5B micro-batch with one row replaced by a PASTIS-7 row reads mixed", planted == "mixed",
           f"{int(b.shape[0]) - 1} MM-5B rows and PASTIS-7's first, padded to {W}: {planted}; unplanted: "
           f"{sc.classify(b)}")
    # N6's replay never reads as mm5b: its LULC BO is not one of the tag's rows
    lulc = int(TV.get_modality("LULC").bo_id)
    tag_ids = sorted(int(x) for x in sc.tagged["mm5b"].tolist())
    rep_idx = {i for i in idx if ds.stream_at(i)[0] in TM.REPLAY}
    for kind in TM.REPLAY:
        n = int(ds.schedule.totals[kind])
        rep_idx |= {_index_of(ds, kind, int(q)) for q in np.linspace(0, n - 1, 24).round().astype(int)}
    rep_idx = sorted(rep_idx)
    bad_r, reads_r, with_lulc, first_lulc = [], {}, 0, None
    for i in rep_idx:
        kind, _ = ds.stream_at(i)
        x = ds[i]["input_ids"]
        got = sc.classify(x)
        reads_r[got] = reads_r.get(got, 0) + 1
        if bool((x == lulc).any()):
            with_lulc += 1
            first_lulc = i if first_lulc is None else first_lulc
        if got != kind:
            bad_r.append((i, kind, got))
    record("H5 N6's replay never reads as mm5b", not bad_r and len(rep_idx) >= 64 and with_lulc >= 32
           and lulc not in tag_ids,
           f"{len(rep_idx)} replay micro-batches (updates 1 and {U}, 24 of each kind over the run) read {reads_r}; "
           f"{with_lulc} hold TerraMesh's LULC BO {lulc}, not among the tag's rows {tag_ids}; mismatches {bad_r[:3]}; "
           f"{time.time() - t0:.0f} s")
    if first_lulc is not None:
        x = ds[first_lulc]["input_ids"].clone()
        x[x == lulc] = int(MV.for_total(V).bo("mm5b_l2"))
        got = sc.classify(x)
    else:
        got = "no replay micro-batch holds LULC"
    record("H5 control: a replay micro-batch with its LULC BO replaced by MM-5B's L2 row reads mm5b", got == "mm5b",
           f"micro-batch {first_lulc}: {got}")


# --------------------------------------------------------------------------- H6
def h6(parent: Path) -> None:
    from eo.data import map_vocab as MV
    from eo.finetune import init as I
    lay = MV.for_total(85680)
    hrec = _plan(CONFIG, hf(42)).settings
    try:
        I.untrained_map_rows(hrec, lay)
        refused = None
    except RuntimeError as e:
        refused = str(e).splitlines()[0][:160]
    old = _load_parent(parent, "eo/finetune/init.py", "parent_init")
    same = {}
    for name, rec in (("M1'", _plan("eo_thread1/m1", m1p(42)).settings), ("M0", _plan("eo_thread1/m0").settings)):
        same[name] = I.untrained_map_rows(rec, lay) == old.untrained_map_rows(rec, lay)
    record("H6 init: H-full's record refused; M1''s and M0's rows the parent's", refused is not None and all(same.values()),
           f"refused: {refused}; equal to the parent's: {same}")
    rows = old.untrained_map_rows(hrec, lay)
    tag = {int(lay.bo(n)) for n in MV.TASK_TAGS["mm5b"]}
    record("H6 control: the parent tree's init reads H-full's three mm5b rows as untrained", tag <= rows,
           f"mm5b rows {sorted(tag)} among the {len(rows)} it would call untrained: {tag <= rows}")
    # (12:16, Thread 1's gate 4) map_rows_to_reset refuses it too; mm5b as replay is not refused
    reset = {}
    for rm in ("all", "pastis"):
        try:
            I.map_rows_to_reset(rm, hrec, lay)
            reset[rm] = None
        except RuntimeError as e:
            reset[rm] = str(e).splitlines()[0][:100]
    record("H6 map_rows_to_reset refuses H-full's record", all(v is not None for v in reset.values()), f"{reset}")
    arec = copy.deepcopy(hrec)
    t1 = arec["thread1"]
    t1["as_replay"] = sorted(set(t1.get("as_replay") or []) | {"mm5b"})
    try:
        got = I.untrained_map_rows(arec, lay)
        err = None
    except RuntimeError as e:
        got, err = set(), str(e).splitlines()[0][:120]
    want = old.untrained_map_rows(arec, lay)
    record("H6 the record with mm5b as replay: not refused, mm5b's rows untrained, the parent's rows",
           err is None and tag <= got and got == want,
           f"refused: {err}; mm5b rows {sorted(tag)} untrained: {tag <= got}; {len(got)} rows, the parent's {len(want)}, "
           f"equal: {got == want}")


# --------------------------------------------------------------------------- H7
def _scheduled(p, update: int) -> dict:
    from eo.data import thread1_mix as TM
    M, out = p.microbatches, {}
    for c in p.schedule.codes[(update - 1) * M: update * M]:
        s = TM.ALL_STREAMS[int(c)]
        s = "ben" if s.startswith("ben") else s
        out[s] = out.get(s, 0) + 1
    return out


def _log_lines(ck: Path) -> dict:
    hist = json.loads((ck / "trainer_state.json").read_text())["log_history"]
    return {int(h["step"]): h for h in hist if "loss" in h and not any(k.startswith("eval_") for k in h)}


def _line_problems(line: Optional[dict], want: dict, M: int, step: int) -> list:
    """verify_thread1.py's _line_problems: the streams logged are the scheduled ones, finite, the loss their mean."""
    if line is None:
        return [f"no training log line at step {step}"]
    got = {k[len("loss_stream_"):]: float(v) for k, v in line.items() if k.startswith("loss_stream_")}
    if set(got) != set(want):
        return [f"step {step}: streams logged {sorted(got)}, scheduled {sorted(want)}"]
    out = []
    vals = list(got.values()) + [float(line["loss"]), float(line.get("grad_norm", 0.0))]
    if not np.isfinite(vals).all():
        out.append(f"step {step}: a non-finite value")
    mix = sum(want[s] * got[s] for s in want) / M
    if abs(mix - float(line["loss"])) > 2e-4:
        out.append(f"step {step}: loss {line['loss']} is not the micro-batches' mean {mix:.5f}")
    return out


def h7() -> None:
    import yaml
    from eo.data import thread1_mix as TM
    from eo.train import preflight as PF
    from eo.train.stream_losses import StreamClassifier
    t0 = time.time()
    _env()
    cfg = TM.compose(SMOKE)
    p = TM.plan(cfg)
    sched = {u: _scheduled(p, u) for u in (1, 2)}
    ds = TM.build_train(cfg)
    sc = StreamClassifier(int(cfg.model_config.vocab_size))
    bad_keys, bad_stream = [], []
    for i in range(2 * ds.microbatches_per_update):
        b = ds[i]
        s, _ = ds.stream_at(i)
        if sorted(b) != sorted(TM.KEYS) or any(v.dtype != torch.long or v.shape != b["input_ids"].shape
                                               for v in b.values()):
            bad_keys.append(i)
        if sc.classify(b["input_ids"]) != ("ben" if s.startswith("ben") else s):
            bad_stream.append((i, s, sc.classify(b["input_ids"])))
    save = Path(os.environ["MOR_SAVE_DIR"])
    rel = f"gate_hfull/{time.strftime('%Y%m%d_%H%M%S')}_h7"
    out = save / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", SMOKE,
           f"name={out.name}", f"output_dir={rel}", f"wandb_run_name={out.name}", "wandb=false",
           f"hydra.run.dir={out}/hydra"]
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=10800)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pretrain.log").write_text(r.stdout + r.stderr)
    ck1, ck2 = out / "checkpoint-1", out / "checkpoint-2"
    name = "H7 smoke: pretrain.py, 2 updates of H-full on the CPU"
    if r.returncode != 0 or not ck1.is_dir() or not ck2.is_dir():
        record(name, False, f"exit {r.returncode}; {out / 'pretrain.log'}: {(r.stdout + r.stderr).strip()[-400:]}")
    else:
        lines = _log_lines(ck2)
        problems = [q for u in (1, 2) for q in _line_problems(lines.get(u), sched[u], p.microbatches, u)]
        pi = json.loads((out / "pretrain_init.json").read_text())
        rep = pi.get("reset_report") or {}
        td = json.loads((out / "temporal_data.json").read_text())
        vocab = json.loads((ck2 / "config.json").read_text()).get("vocab_size")
        init_ok = (pi.get("variant") == "continue" and pi.get("reset") == "ben" and pi.get("lora") is None
                   and pi.get("conversion_weights_sha256") == M_START_SHA and list(rep.get("rows", [])) == [81188, 81209])
        mm_where = sched[1].get("mm5b", 0) > 0 and sched[2].get("mm5b", 0) == 0
        ok = (not bad_keys and not bad_stream and not problems and init_ok and td == p.settings and vocab == 85680
              and mm_where and int(p.task_streams["mm5b"].exposure) == SMOKE_MM5B)
        mm_loss = [lines[u].get("loss_stream_mm5b") for u in sorted(lines)]
        relabel = {u: {**{k: v for k, v in sched[u].items() if k != "mm5b"},
                       "single": sched[u].get("single", 0) + sched[u].get("mm5b", 0)} for u in (1, 2)}
        caught = [q for u in (1, 2) for q in _line_problems(lines.get(u), relabel[u], p.microbatches, u)]
        record(name, ok, f"scheduled {sched}; {len(bad_keys)} of {2 * ds.microbatches_per_update} micro-batches off "
               f"the five int64 keys, {len(bad_stream)} read as another stream {bad_stream[:2]}; exit 0, checkpoints at "
               f"{vocab}; loss_stream_mm5b {mm_loss}; log problems {problems or 'none'}; init continue from "
               f"{str(pi.get('conversion_weights_sha256'))[:12]}, reset {pi.get('reset')} rows {rep.get('rows')}; data "
               f"record = the plan's settings {td == p.settings}; {time.time() - t0:.0f} s; {out}")
        record("H7 control: the log read against a schedule that calls MM-5B's micro-batches single", bool(caught),
               f"{caught[:2]}")
        logged = {u: "loss_stream_mm5b" in lines.get(u, {}) for u in (1, 2)}
        record("H7 loss_stream_mm5b is logged only where MM-5B was served", mm_where and logged == {1: True, 2: False},
               f"MM-5B micro-batches served {[sched[u].get('mm5b', 0) for u in (1, 2)]} in updates 1 and 2; logged "
               f"{logged}")
        wrong = _line_problems(lines.get(1), sched[2], p.microbatches, 1)
        record("H7 control: step 1's line read against update 2's schedule (no MM-5B served)", bool(wrong),
               f"{wrong[:1]}")
    # preflight's thread1 data check on H-full at seeds 42 and 43
    tmp = Path("/data/enric/tmp/hfull_gate")
    tmp.mkdir(parents=True, exist_ok=True)

    def ctx(ovr):
        d = {}
        for o in ovr:
            k, _, v = o.partition("=")
            try:
                d[k] = yaml.safe_load(v)
            except Exception:
                d[k] = v
        return PF.PreflightContext(gpu_alias="a100", run_dir=Path(tempfile.mkdtemp(dir=tmp)) / "fresh",
                                   config_path=REPO / "conf/pretrain_vision" / f"{CONFIG}.yaml", overrides=d,
                                   env=dict(os.environ), check_torch=False)
    res = {}
    with contextlib.redirect_stdout(sys.stderr):
        for seed in (42, 43):
            res[seed] = PF.check_thread1_data(ctx(hf(seed)))
    record("H7 preflight: check_thread1_data passes H-full at seeds 42 and 43", all(v.ok for v in res.values()),
           f"{ {s: v.ok for s, v in res.items()} }; {res[42].detail[:300]}")
    try:
        TM.plan(TM.compose(SMOKE, ["model_config.vocab_size=161665"]))
        refused = None
    except (ValueError, RuntimeError) as e:
        refused = str(e).splitlines()[0][:160]
    record("H7 control: the smoke at 161,665 ids is refused", refused is not None, f"{refused}")


# --------------------------------------------------------------------------- H8
def _eval_mm5b_problems(mm, ref, shift: int = 0) -> tuple:
    pad = int(ref.lay.pad_id)
    probs, rows = [], 0
    for m in range(len(mm)):
        b = mm[m]
        for r in range(int(b["input_ids"].shape[0])):
            j = m * mm.per + r + shift
            if j >= len(ref):
                probs.append(f"mb {m} row {r}: no item {j}")
                continue
            bad = _row_problems(b, r, ref[j], pad)
            rows += 1
            if bad:
                probs.append(f"mb {m} row {r} (item {j}): {bad}")
    return rows, probs


def h8() -> None:
    from eo.data import seg_dataset as SD
    from eo.data import thread1_mix as TM
    t0 = time.time()
    _env()
    with contextlib.redirect_stdout(sys.stderr):
        ev = {s: TM.build_eval(TM.compose(CONFIG, hf(s))) for s in (42, 43)}
        m1 = {s: TM.build_eval(TM.compose("eo_thread1/m1", m1p(s))) for s in (42, 43)}
        ref = SD.build(TM.compose(SPEC_CONFIG, ["seed=42"]), "eval")
    for s in (42, 43):
        e, probs = ev[s], []
        if set(e) != set(m1[s]) | {"mm5b"} or "mm5b" in m1[s]:
            probs.append(f"eval sets {sorted(e)}, not M1''s {sorted(m1[s])} plus mm5b")
        mm = e.get("mm5b")
        rows = 0
        if mm is None or len(mm.ds) != len(ref) or mm.per != 21:
            probs.append(f"mm5b: {None if mm is None else (len(mm.ds), mm.per)}, not ({len(ref)}, 21)")
        else:
            rows, bad = _eval_mm5b_problems(mm, ref)
            probs += bad[:3]
        for k in sorted(m1[s]):
            a, b = e.get(k), m1[s][k]
            if a is None or len(a) != len(b):
                probs.append(f"{k}: {None if a is None else len(a)} micro-batches, M1' {len(b)}")
                continue
            for m in sorted({0, len(b) - 1}):
                x, y = a[m], b[m]
                if sorted(x) != sorted(y) or any(not torch.equal(x[q], y[q]) for q in x):
                    probs.append(f"{k}: micro-batch {m} differs from M1''s")
        record(f"H8 seed {s}: the eval sets are M1''s plus MM-5B's selection set, row by row", not probs,
               f"sets {sorted(e)}; mm5b {len(mm) if mm is not None else 0} micro-batches, {rows} rows against the "
               f"specialist's {len(ref)}; problems {probs[:3]}; {time.time() - t0:.0f} s")
    _, cp = _eval_mm5b_problems(ev[42]["mm5b"], ref, shift=1)
    record("H8 control: the selection set one row on", bool(cp), f"{len(cp)} rows differ: {cp[:1]}")


# --------------------------------------------------------------------------- H9
def _t3_mm5b(ds, p, label: str) -> None:
    """T3's rule (verify_thread1._t3_on's map branch, at T3's picks) for MM-5B. One difference, in the control:
    MM-5B's sequence(view) takes its format from the crop's place in the epoch, and an epoch serves 5,280 of its 5,297
    crops, so the specialist at the next seed may not serve a member's crop in that epoch (at seed 43, micro-batch 0's
    crop 738 in epoch 0 is not served at seed 44, found 12:20 before H9 ran), where _t3_on's control would raise. Such a
    member counts as differing."""
    from eo.data import map_vocab as MV
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import load_dataset_from_config
    VT1 = _vt1()
    entry = next(e for e in p.tc.tasks if e.name == "mm5b")
    pad = int(MV.for_total(p.vocab).pad_id)
    with contextlib.redirect_stdout(sys.stderr):
        spec = load_dataset_from_config(TM.task_config(entry, p.seed, p.vocab))
        ctl = load_dataset_from_config(TM.task_config(entry, p.seed + 1, p.vocab))
    st = ds.streams["mm5b"]
    picks = VT1._picks(st)
    n_ex, epochs, bad, differ, unserved, high, across = 0, set(), [], 0, 0, 0, []
    for m in picks:
        i = _index_of(ds, "mm5b", m)
        b, mem = ds[i], ds.describe(i)["members"]
        high = max(high, int(b["input_ids"].max()))
        if len({e for e, _ in mem}) > 1:
            across.append(m)
        for r, (e, pos) in enumerate(mem):
            g = m * st.per + r
            j = g % st.E
            if e != g // st.E or int(spec.order(e)[j]) != pos:
                bad.append((m, r, f"member ({e}, {pos}) is not the specialist's ({g // st.E}, "
                                  f"{int(spec.order(g // st.E)[j])})"))
            spec.set_draw_epoch(e)
            probs = VT1._row_problems(b, r, spec[j], pad)
            if probs:
                bad.append((m, r, probs))
            if int(pos) in {int(x) for x in ctl.order(e)}:
                ctl.set_draw_epoch(e)
                differ += bool(VT1._row_problems(b, r, ctl.sequence(ctl.draw_view(pos, e)), pad))
            else:
                unserved += 1
                differ += 1
            n_ex += 1
            epochs.add(e)
    record(f"{label} mm5b: the mixture's examples are its specialist's", not bad and n_ex >= 64 and len(epochs) >= 2
           and bool(across) and high < p.vocab,
           f"{n_ex} examples in micro-batches {picks} (across an epoch boundary: {across}) over epochs "
           f"{sorted(epochs)[:3]}..{max(epochs)}, five keys equal to {entry.config}'s training set at seed {p.seed} and "
           f"{p.vocab} ids ({len(bad)} off: {bad[:2]}); ids < {high + 1}")
    record(f"{label} control mm5b: the view seed changed", differ > 0,
           f"{differ} of {n_ex} examples differ from {entry.config}'s at seed {p.seed + 1} ({unserved} of them crops "
           f"that seed does not serve in that epoch)")


def _written(x: torch.Tensor, lv: Dict[int, int]) -> str:
    """An example's written order: its task tokens' levels, in the order they stand."""
    ids = x.flatten()
    at = torch.isin(ids, torch.tensor(sorted(lv), dtype=ids.dtype)).nonzero().flatten().tolist()
    return "".join(str(lv[int(ids[k])]) for k in at)


def _format_counts(st, ref, lv: Dict[int, int], start: int) -> tuple:
    """Over the stream's examples start .. start + E - 1: (written-order counts, slot counts, problems). Each example's
    written order must be the format the specialist deals it at its place and epoch, and its member the specialist's."""
    E, per = int(st.E), int(st.per)
    written, slots, probs, mem = {}, {}, [], {}
    for g in range(start, start + E):
        m, r = divmod(g, per)
        if m not in mem:
            mem = {m: st.members(m)}
        e, sample = mem[m][r]
        pos = g % E
        order = _written(st.example(e, sample)["input_ids"], lv)
        written[order] = written.get(order, 0) + 1
        slot = ref.slot_at(pos, e)
        slots[slot] = slots.get(slot, 0) + 1
        if e != g // E or int(ref.order(e)[pos]) != int(sample):
            probs.append(f"example {g}: member ({e}, {sample}), the specialist's ({g // E}, {int(ref.order(e)[pos])})")
        elif order != ref.format_at(pos, e):
            probs.append(f"example {g} (epoch {e}, place {pos}): written {order!r}, dealt {ref.format_at(pos, e)!r}")
    return written, slots, probs


def h9() -> None:
    import gc
    import types

    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as MD
    VT1 = _vt1()
    t0 = time.time()
    E = EPOCH_EXAMPLES
    want_slots = {n: int(c) for (n, _, _), c in zip(MD.SLOTS, MD.apportion(E, [x for _, _, x in MD.SLOTS]))}
    want_written = {}
    for n, f, _ in MD.SLOTS:
        want_written[f] = want_written.get(f, 0) + want_slots[n]
    lit = ({n: (880 if n[0] == "D" else 1320 if n == "C" else 88) for n, _, _ in MD.SLOTS},
           {f: (968 if len(f) == 1 else 1408 if f == "123" else 88) for f in want_written})
    if (want_slots, want_written) != lit:
        record("H9 the deal's counts", False, f"apportion gives {want_slots}, {want_written}; Thread 1's {lit}")
    for seed in (42, 43):
        p, ds = _plan(CONFIG, hf(seed)), _mixture(CONFIG, hf(seed))
        n0 = len(VT1.RESULTS)
        four = types.SimpleNamespace(tc=types.SimpleNamespace(tasks=[e for e in p.tc.tasks if e.name != "mm5b"]),
                                     seed=p.seed, vocab=p.vocab)
        VT1._t3_on(ds, four, f"H9 seed {seed}")                # Thread 1's code, unchanged, on the four M tasks
        n = _adopt(VT1, n0)
        if n != 2 * len(four.tc.tasks):
            record(f"H9 seed {seed}: T3's rule", False, f"{n} results for the tasks {[e.name for e in four.tc.tasks]}")
        _t3_mm5b(ds, p, f"H9 seed {seed}")
        st, ref = ds.streams["mm5b"], _specialist(seed)
        lay = MV.for_total(int(p.vocab))
        lv = {int(lay.bo(f"mm5b_l{k}")): k for k in (1, 2, 3)}
        last = int(st.exposure) // E - 1
        res = {ep: _format_counts(st, ref, lv, ep * E) for ep in (0, last)}
        probs = [q for ep, (w, sl, pr) in res.items() for q in
                 pr[:2] + ([f"epoch {ep}: slots {sl}"] if sl != want_slots else [])
                 + ([f"epoch {ep}: written {w}"] if w != want_written else [])]
        record(f"H9 seed {seed}: MM-5B's formats over epochs 0 and {last} are the deal's", not probs
               and int(st.exposure) % E == 0,
               f"by slot {res[0][1] == want_slots and res[last][1] == want_slots} (D 880, C 1,320, F 88 each); by "
               f"written order {dict(sorted(res[0][0].items()))} in epoch 0, equal to the deal's in both: "
               f"{res[0][0] == want_written and res[last][0] == want_written}; every example's written order the "
               f"specialist's format: {not any(r[2] for r in res.values())}; problems {probs[:3]}; {time.time() - t0:.0f} s")
        w_ctl, _, _ = _format_counts(st, ref, lv, E // 2)
        off = {f: (w_ctl.get(f, 0), c) for f, c in want_written.items() if w_ctl.get(f, 0) != c}
        record(f"H9 control seed {seed}: the counts over the 5,280 examples across epochs 0 and 1", bool(off),
               f"{len(off)} written orders off the deal (got, deal): {dict(list(off.items())[:4])}")
        if seed == 42:                                    # at most two replays in memory at once (T19r's rule)
            _CACHE.pop(("mixture", CONFIG, tuple(hf(42))), None)
            del ds
            gc.collect()
    print(f"H9 {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------- H10
def _t6_problems(p, m, X: int, N: int, U: int) -> tuple:
    """(problems, facts) of H-full's schedule against T6's rules (verify_thread1._schedule_problems, its M1 branch, with
    H-full's six slots, length and five tasks); m: M1''s plan at the same seed."""
    from eo.data import thread1_mix as TM
    VT1 = _vt1()
    s = p.schedule
    M = s.microbatches
    codes = np.asarray(s.codes).reshape(s.updates, M)
    per = {x: (codes == TM.ALL_STREAMS.index(x)).sum(1) for x in TM.ALL_STREAMS}
    task = {t: sum(per[x] for x in TM.stream_of_task(t)) for t in TM.ALL_TASKS}
    n_task = sum(task.values())
    single, temporal = per["single"], per["temporal"]
    spare = SLOTS * s.updates - int(n_task.sum())
    probs, facts = [], {"task slots": [int(n_task.min()), int(n_task.max())], "spare": spare}
    if (s.updates, M) != (U, 16) or (single + temporal + n_task != M).any():
        probs.append(f"{s.updates} updates of {M}, or an update that is not 16 micro-batches")
    if (n_task > SLOTS).any() or spare < 0:
        probs.append(f"an update with more than {SLOTS} task micro-batches")
    replay = single + temporal
    if (replay < M - SLOTS).any() or int(replay.sum()) != (M - SLOTS) * s.updates + spare:
        probs.append(f"replay {int(replay.sum())}, not {M - SLOTS} x {s.updates} + {spare} spare")
    if int(np.abs(single - temporal).max()) > 1:
        probs.append(f"an update whose single- and four-date replay differ by {int(np.abs(single - temporal).max())}")
    if int(single.sum()) != int(temporal.sum()):
        probs.append(f"replay {int(single.sum())} + {int(temporal.sum())}, not split in halves")
    facts["replay"] = [int(single.sum()), int(temporal.sum())]
    for t in TM.ALL_TASKS:
        served, pairs = 0, set()
        for x in TM.stream_of_task(t):
            st = p.task_streams[x]
            for q in range(int(s.totals.get(x, 0))):
                mem = st.members(q)
                served += len(mem)
                pairs.update((x[:3], e, j) for e, j in mem)
        mb = int(task[t].sum())
        gap, limit = VT1._gap(np.flatnonzero(task[t] > 0), s.updates), int(np.ceil(s.updates / max(mb, 1))) + 1
        want_ex = X if t == "mm5b" else EXPOSURE_M[t]
        want_mb = N if t == "mm5b" else sum(int(m.task_streams[x].total) for x in TM.stream_of_task(t))
        facts[t] = {"examples": served, "micro-batches": mb, "longest gap": gap, "limit": limit}
        if served != want_ex or len(pairs) != served:
            probs.append(f"{t}: {served} examples served ({len(pairs)} distinct), exposure {want_ex}")
        if mb != want_mb:
            probs.append(f"{t}: {mb} micro-batches, not {want_mb}")
        if gap > limit:
            probs.append(f"{t}: a gap of {gap} updates > {limit}")
    return probs, facts


def h10() -> None:
    t0 = time.time()
    VT1 = _vt1()
    if VT1.EXPOSURE != EXPOSURE_M:
        record("H10 the M exposures", False, f"verify_thread1's {VT1.EXPOSURE}, Thread 1's review {EXPOSURE_M}")
    k = kept_epochs()
    task_mb = {s: _task_mb(_plan("eo_thread1/m1", m1p(s))) for s in (42, 43)}
    per = int(_plan(CONFIG, hf(42)).task_streams["mm5b"].per)
    want = rule(max(k.values()), task_mb, per)
    for seed in (42, 43):
        probs, facts = _t6_problems(_plan(CONFIG, hf(seed)), _plan("eo_thread1/m1", m1p(seed)), want["X"], want["N"],
                                    want["U"])
        record(f"H10 seed {seed}: T6's rules on H-full's schedule", not probs,
               f"{facts}; {probs[:3] or 'every rule holds'}; {time.time() - t0:.0f} s")
    probs, _ = _t6_problems(_plan(CONFIG, hf(42) + [f"thread1.tasks.mm5b.exposure={want['X'] - 1}"]),
                            _plan("eo_thread1/m1", m1p(42)), want["X"], want["N"], want["U"])
    record("H10 control: MM-5B's exposure one example short", bool(probs), f"{probs[:2]}")


# --------------------------------------------------------------------------- H11
def h11() -> None:
    import gc
    VT1 = _vt1()
    key = ("mixture", CONFIG, tuple(hf(43)))
    obj = _CACHE.pop(key, None)                    # T19r's own copy, so that it frees it before its control
    for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] == "mixture"]:
        _CACHE.pop(k)
    if obj is not None:
        VT1._CACHE[key] = obj
        del obj
    gc.collect()
    n0 = len(VT1.RESULTS)
    with _patched(VT1, M_ARMS={**VT1.M_ARMS, "m1": CONFIG},
                  _c15=lambda seed, pin=True: hf(seed) if pin else [f"seed={seed}"]):
        VT1.t19r()                                  # Thread 1's code, its config and overrides H-full's
    n = _adopt(VT1, n0, {"T19r": "H11 (T19r on H-full)"})
    if n != 2:
        record("H11 T19r on H-full", False, f"{n} results, not 2")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent-tree", type=Path, required=True)
    ap.add_argument("--only", default="H1,H2,H3,H4,H5,H6,H7,H8,H9,H10,H11")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    torch.set_num_threads(THREADS)
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    t0 = time.time()
    for name in only:
        fn = {"H1": lambda: h1(a.parent_tree), "H2": h2, "H3": h3, "H4": h4, "H5": lambda: h5(a.parent_tree),
              "H6": lambda: h6(a.parent_tree), "H7": h7, "H8": h8, "H9": h9, "H10": h10, "H11": h11}[name]
        try:
            fn()
        except Exception as e:                           # a crash is a failed check, never a silent pass
            import traceback
            traceback.print_exc()
            record(f"{name} crashed", False, f"{type(e).__name__}: {str(e)[:300]}")
    n_ok = sum(r[1] == "PASS" for r in RESULTS)
    tag = "_".join(only)
    a.out.mkdir(parents=True, exist_ok=True)
    doc = {"pass": n_ok == len(RESULTS), "n": len(RESULTS), "seconds": round(time.time() - t0), "tree": str(REPO),
           "parent_tree": str(a.parent_tree), "results": [{"check": n, "verdict": v, "detail": d} for n, v, d in RESULTS]}
    (a.out / f"gate_{tag}.json").write_text(json.dumps(doc, indent=1))
    (a.out / f"gate_{tag}.md").write_text("\n".join(f"- **{v}** {n}: {d}" for n, v, d in RESULTS) + "\n")
    print(f"{'PASS' if doc['pass'] else 'FAIL'}: {n_ok}/{len(RESULTS)} ({doc['seconds']} s) -> {a.out / f'gate_{tag}.json'}")
    sys.exit(0 if doc["pass"] else 1)


if __name__ == "__main__":
    main()
