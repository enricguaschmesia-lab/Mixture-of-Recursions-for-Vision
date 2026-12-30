#!/usr/bin/env python
"""Gate of the scaling plan's label shares (Paper C Thread 1, 2026-12-30): `thread1.tasks.<task>.subset` in
eo/data/thread1_mix.py and the pinned files of eo/experiments/paper_c/scaling_subsets.py. `.venv`, CPU. Every check has
a control that must fail it.

  L1  M1''s recipe without a subset is unchanged: the data record (thread1 block, tasks, schedule) of today's recipe at
      seeds 42 and 43 equals the one the twin code_c15 (the code every M1' run trained on) writes, and every task stream's
      members are the same over the whole run
                                     | control: with pastis at 1/2 the record differs
  L2  the whole set as the subset (a file of every training sample) gives each task's stream, member for member over
      the run and micro-batch for micro-batch at the first, an epoch boundary's and the last, the full stream's
                                     | control: the 1/2 subset's members differ
  L3  each pinned 1/k subset at seeds 42 and 43 (k = 2, 4, 8): every member of the stream is one of the file's samples
      (BEN: rows), every sample is served, each pass of a map task is a permutation of the subset, BEN serves each row
      exposure / n times exactly, the exposure and the micro-batch totals are the block's
                                     | control: one sample outside the subset planted in a member list is seen
  L4  the record: each subset's file, hash and n beside samples (maps) or rows (BEN) = n; the schedule's totals the
      full run's (the exposures do not change); seeds 42 and 43 record different files and hashes
                                     | control: the record of the full set holds no subset key
  L5  refusals: a file whose SHA-256 differs; a file of another task; subset without subset_sha256; a subset row that
      is not a training row of BEN; a specialist config naming seg.subset itself (the old refusal)
                                     | control: the pinned file with its own hash loads
  L6  the files: nested (1/8 in 1/4 in 1/2) for every task and seed, seeds 42/43/44 distinct draws, sc_subsets.sha256
      equal to the files, and subsets_report.json names the classes each lacks; the planted report (a class dropped)
      names it in every subset of its task
                                     | control: the planted report's missing class is found

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_scaling_labels.py --out <dir>/labels.json [--only L1,L2,...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TWIN15 = Path("/data/enric/code_snapshots/code_c15/Mixture-of-Recursions-for-Vision")
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
SUBSETS = REPO / "eo/data/subsets"
REPORT = Path("/data/enric/reports/paper_c/thread1/scaling/subsets")
TASKS = ("ben", "pastis", "cloudsen12", "kurosiwo")
#: today's recipe (C1.5; the kit's lib.sh key_ovr less the base path), by seed
RECIPE = {42: ["thread1.task_slots=6", "thread1.updates=3067", "num_train_steps=3067", "stop_steps=3067",
               "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=583", "save_steps=207", "eval_steps=207",
               "+thread1.replay.seed=42", "seed=42"],
          43: ["thread1.task_slots=6", "thread1.updates=3068", "num_train_steps=3068", "stop_steps=3068",
               "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=584", "save_steps=207", "eval_steps=207",
               "+thread1.replay.seed=42", "seed=43"]}
RESULTS, _CACHE = [], {}


def record(name, ok, detail):
    RESULTS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def env():
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sub_ovr(task, f: Path):
    return [f"+thread1.tasks.{task}.subset={f}", f"+thread1.tasks.{task}.subset_sha256={sha(f)}"]


def pinned(task, seed, k) -> Path:
    return SUBSETS / f"sc_{task}_s{seed}_1of{k}.json"


def plan(seed, extra=()):
    from eo.data import thread1_mix as TM
    env()
    if extra:                                          # not cached: each holds its own task datasets (8 GB cap)
        # a BEN subset moves examples between ben1 and ben2, so its run may need an update or two more (C1.5's rule:
        # the fewest updates of six task slots that hold every micro-batch): 3,070 holds every single-task subset here
        rec = [o for o in RECIPE[seed] if not o.startswith(("thread1.updates=", "num_train_steps=", "stop_steps="))]
        rec += ["thread1.updates=3070", "num_train_steps=3070", "stop_steps=3070"]
        return TM.plan(TM.compose("eo_thread1/m1", rec + list(extra)))
    if seed not in _CACHE:
        _CACHE[seed] = TM.plan(TM.compose("eo_thread1/m1", RECIPE[seed]))
    return _CACHE[seed]


def members_all(p, stream):
    st = p.task_streams[stream]
    return [tuple(x) for m in range(int(st.total)) for x in st.members(m)]


def streams_of(task):
    return ("ben1", "ben2") if task == "ben" else (task,)


def twin_settings(seed) -> dict:
    code = ("import json,os,sys; sys.path.insert(0,os.getcwd()); from util.env import load_dotenv; load_dotenv(); "
            f"os.environ.setdefault('TERRAMESH_TRAIN_TOK_ROOT','{TRAIN_ROOT}'); "
            "from eo.data import thread1_mix as TM; "
            f"p=TM.plan(TM.compose('eo_thread1/m1', {RECIPE[seed]!r})); "
            "mem={s: [list(x) for m in range(int(st.total)) for x in st.members(m)] for s, st in p.task_streams.items()}; "
            "print('JSON'+json.dumps({'settings': p.settings, 'members': mem}))")
    r = subprocess.run([str(REPO / ".venv/bin/python"), "-c", code], cwd=TWIN15, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"), timeout=3600)
    line = [x for x in r.stdout.splitlines() if x.startswith("JSON")]
    if r.returncode or not line:
        raise RuntimeError(f"the twin's plan failed: {r.stderr[-800:]}")
    return json.loads(line[-1][4:])


def site_free(s: dict) -> dict:
    s = json.loads(json.dumps(s))
    for t in s.get("thread1", {}).get("tasks", {}).values():
        t["overrides"] = [o for o in t["overrides"] if "root=" not in o and "dihedral=" not in o]
    for t in s.get("tasks", {}).values():
        t["overrides"] = [o for o in t.get("overrides", []) if "root=" not in o and "dihedral=" not in o]
    return s


def l1():
    for seed in (42, 43):
        tw = twin_settings(seed)
        p = plan(seed)
        same_rec = site_free(p.settings) == site_free(tw["settings"])
        diff = [s for s in p.task_streams if [list(x) for x in members_all(p, s)] != tw["members"][s]]
        record(f"L1 seed {seed}: the record and the members equal the twin code_c15's", same_rec and not diff,
               f"record equal {same_rec}, schedule {p.settings['schedule']['sha256'][:12]} vs "
               f"{tw['settings']['schedule']['sha256'][:12]}, streams differing {diff}")
    q = plan(42, sub_ovr("pastis", pinned("pastis", 42, 2)))
    record("L1 control: pastis at 1/2 changes the record", site_free(q.settings) != site_free(plan(42).settings),
           f"pastis record subset {q.settings['tasks']['pastis'].get('subset')}")


def whole_file(task, tmp: Path) -> Path:
    """A file of every training sample of the task (scaling_subsets.py's format), in a temporary folder."""
    from eo.experiments.paper_c import scaling_subsets as SS
    ids = SS.samples(task)
    f = tmp / f"whole_{task}.json"
    f.write_text(json.dumps({"task": task, "split": "train", "n_total": len(ids), "n": len(ids), "seed": 0,
                             "rule": "every training sample (gate L2)", "sample_idx": [int(x) for x in ids]}))
    return f


def _equal_mb(a, b) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a) and set(a) == set(b)


def l2(tmp: Path):
    base = plan(42)
    for task in TASKS:
        p = plan(42, sub_ovr(task, whole_file(task, tmp)))
        for s in streams_of(task):
            a, b = members_all(base, s), members_all(p, s)
            st, sb = base.task_streams[s], p.task_streams[s]
            picks = sorted({0, int(st.total) // 2, int(st.total) - 1})
            mb = all(_equal_mb(st.microbatch(m), sb.microbatch(m)) for m in picks)
            record(f"L2 {s}: the whole set as the subset is the full stream", a == b and mb and st.total == sb.total,
                   f"{len(a)} members equal {a == b}, micro-batches {picks} equal {mb}")
        h = plan(42, sub_ovr(task, pinned(task, 42, 2)))
        s0 = streams_of(task)[0]
        record(f"L2 control {task}: the 1/2 subset's members differ", members_all(h, s0) != members_all(base, s0), "")


def l3():
    for seed in (42, 43):
        for task in TASKS:
            for k in (2, 4, 8):
                f = pinned(task, seed, k)
                ids = set(json.loads(f.read_text())["sample_idx"])
                p = plan(seed, sub_ovr(task, f))
                full = plan(seed)
                probs = []
                if task == "ben":
                    bs = p.task_streams["ben1"].parent
                    rows = np.asarray(bs.ben.rows)
                    seen = np.concatenate([bs.items[c][:, 1] for c in (1, 2)])
                    got = set(int(rows[x]) for x in np.unique(seen))
                    counts = np.bincount(seen, minlength=len(rows))[bs.pos]
                    if got != ids:
                        probs.append(f"rows served {len(got)}, file {len(ids)}, outside {len(got - ids)}")
                    if not (counts == bs.exposure // len(ids)).all():
                        probs.append(f"counts {counts.min()}-{counts.max()}, not {bs.exposure // len(ids)}")
                    tot = sum(len(bs.items[c]) for c in (1, 2))      # examples: the split by input count moves
                    ftot = bs.exposure
                    planted = list(seen[:5]) + [int(np.setdiff1d(np.arange(len(rows)), bs.pos)[0])]
                    ctl = any(int(rows[x]) not in ids for x in planted)
                else:
                    st = p.task_streams[task]
                    mem = members_all(p, task)
                    got = set(s for _, s in mem)
                    if not got <= ids or got != ids:
                        probs.append(f"samples served {len(got)}, file {len(ids)}, outside {len(got - ids)}")
                    by_pass = {}
                    for pp, s in mem:
                        by_pass.setdefault(pp, []).append(s)
                    full_passes = [pp for pp, v in by_pass.items() if len(v) == len(ids)]
                    if any(sorted(by_pass[pp]) != sorted(ids) for pp in full_passes):
                        probs.append("a whole pass is not a permutation of the subset")
                    if len(mem) != st.exposure:
                        probs.append(f"{len(mem)} examples, exposure {st.exposure}")
                    tot, ftot = st.total, full.task_streams[task].total     # micro-batches: one length a task
                    outside = next(iter(set(full.task_streams[task].seg.samples.tolist()) - ids))
                    ctl = any(s not in ids for s in [s for _, s in mem[:5]] + [int(outside)])
                if tot != ftot:
                    probs.append(f"{'examples' if task == 'ben' else 'micro-batches'} {tot}, the full run's {ftot}")
                record(f"L3 {task} s{seed} 1/{k}", not probs, "; ".join(probs) or f"{len(ids)} samples, all served, totals {tot}")
                record(f"L3 control {task} s{seed} 1/{k}: a planted outside sample is seen", ctl, "")


def l4():
    base = plan(42)
    for task in TASKS:
        a = plan(42, sub_ovr(task, pinned(task, 42, 4)))
        b = plan(43, sub_ovr(task, pinned(task, 43, 4)))
        ra, rb = a.settings["tasks"][task], b.settings["tasks"][task]
        n = len(json.loads(pinned(task, 42, 4).read_text())["sample_idx"])
        count = ra["rows"] if task == "ben" else ra["samples"]
        ok = (ra.get("subset", {}).get("n") == n == count and ra["subset"]["sha256"] == sha(pinned(task, 42, 4))
              and a.settings["thread1"]["tasks"][task].get("subset_sha256") == sha(pinned(task, 42, 4))
              and all(a.settings["schedule"]["totals"][s] == base.settings["schedule"]["totals"][s]
                      for s in ("pastis", "cloudsen12", "kurosiwo"))
              and (sum(ra["examples"].values()) == ra["exposure"] if task == "ben" else True)
              and rb["subset"]["sha256"] != ra["subset"]["sha256"])
        record(f"L4 {task}: the record holds the subset (1/4)", ok,
               f"n {ra.get('subset', {}).get('n')}, count {count}; the map streams' totals equal the full run's "
               f"(the replay's follow the run's length)")
        record(f"L4 control {task}: the full record has no subset key",
               "subset" not in base.settings["tasks"][task] and "subset" not in base.settings["thread1"]["tasks"][task], "")


def _refused(fn) -> str:
    try:
        fn()
    except Exception as e:   # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:120]}"
    return ""


def l5(tmp: Path):
    f = pinned("kurosiwo", 42, 2)
    cases = {
        "a wrong SHA-256": lambda: plan(42, [f"+thread1.tasks.kurosiwo.subset={f}", "+thread1.tasks.kurosiwo.subset_sha256=" + "0" * 64]),
        "a file of another task": lambda: plan(42, [f"+thread1.tasks.pastis.subset={f}", f"+thread1.tasks.pastis.subset_sha256={sha(f)}"]),
        "subset alone": lambda: plan(42, [f"+thread1.tasks.kurosiwo.subset={f}"]),
        "a specialist config naming seg.subset": lambda: plan(42, [f"thread1.tasks.kurosiwo.overrides=[+seg.subset={f},+seg.subset_sha256={sha(f)}]"]),
    }
    d = json.loads(pinned("ben", 42, 8).read_text())
    d["sample_idx"][0] = 10 ** 9
    bad = tmp / "ben_bad.json"
    bad.write_text(json.dumps(d))
    cases["a BEN row outside the training role"] = lambda: plan(42, sub_ovr("ben", bad))
    for what, fn in cases.items():
        why = _refused(fn)
        record(f"L5 refused: {what}", bool(why), why)
    why = _refused(lambda: plan(42, sub_ovr("kurosiwo", f)))
    record("L5 control: the pinned file with its own hash loads", not why, why or "loads")


def l6():
    lines = (SUBSETS / "sc_subsets.sha256").read_text().split("\n")
    sums = dict(reversed(x.split("  ")) for x in lines if x.strip())
    bad = [n for n, h in sums.items() if sha(SUBSETS / n) != h]
    record("L6 sc_subsets.sha256 equals the 36 files", len(sums) == 36 and not bad, f"{len(sums)} files, differing {bad}")
    probs = []
    for task in TASKS:
        for seed in (42, 43, 44):
            s = {k: set(json.loads(pinned(task, seed, k).read_text())["sample_idx"]) for k in (2, 4, 8)}
            if not s[8] <= s[4] <= s[2]:
                probs.append(f"{task} s{seed} not nested")
        h = [set(json.loads(pinned(task, sd, 2).read_text())["sample_idx"]) for sd in (42, 43, 44)]
        if h[0] == h[1] or h[1] == h[2] or h[0] == h[2]:
            probs.append(f"{task}: two seeds draw the same")
    record("L6 nested in every task and seed; each seed its own draw", not probs, "; ".join(probs) or "36 files")
    rep = json.loads((REPORT / "subsets_report.json").read_text())
    miss = {k: v["missing"] for k, v in rep.items() if k != "nested_and_overlap" and v["missing"]}
    record("L6 the report names each subset's missing classes", len([k for k in rep if k != "nested_and_overlap"]) == 36,
           f"subsets lacking a class: {miss or 'none'}")
    for f, task, cls in (("subsets_report_control_kurosiwo_Flood.json", "kurosiwo", "Flood"),
                         ("subsets_report_control_pastis_corn.json", "pastis", "corn")):
        c = json.loads((REPORT / f).read_text())
        fired = all(cls in v["missing"] for k, v in c.items() if k.startswith(task + " "))
        record(f"L6 control: the planted report names {task}'s {cls} missing everywhere", fired, f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="L1,L2,L3,L4,L5,L6")
    a = ap.parse_args()
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="sc_labels_", dir="/data/enric/tmp"))
    for c in a.only.split(","):
        fn = {"L1": l1, "L2": lambda: l2(tmp), "L3": l3, "L4": l4, "L5": lambda: l5(tmp), "L6": l6}[c]
        try:
            fn()
        except Exception as e:   # noqa: BLE001
            import traceback
            traceback.print_exc()
            record(f"{c} crashed", False, f"{type(e).__name__}: {str(e)[:300]}")
    out = {"passed": all(r["result"] == "PASS" for r in RESULTS), "results": RESULTS, "seconds": time.time() - t0,
           "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "thread1_mix_sha256": sha(REPO / "eo/data/thread1_mix.py")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"{sum(r['result'] == 'PASS' for r in RESULTS)}/{len(RESULTS)} pass -> {a.out}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
