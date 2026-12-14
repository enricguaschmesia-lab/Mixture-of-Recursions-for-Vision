"""Paper C Thread 1, C1.U's U3 read: S-U's parity bars (C1.0's S read and C1.2's bar rule, unchanged, on the S reruns
from N6-U final), with S-U minus S beside. Written 14 Dec 2026 from the rule in docs/plans/paper_c_thread1.md (C1.U,
"U3's read: the rule", written 13 Dec 12:50, before any run). Runs in `a2seg` (numpy, yaml, scipy), on the CPU, on the
records pulled back from Kuma (u3kit/kuma/pull_runs.sh). thread1_read.py's loaders are imported and used unchanged.

The rule:
  A run counts if
    - it trained from U's base: BEN from S-U's BEN base (weights 09acb96d..., a continued base, BEN's 21 rows reset as
      S's were), a map task from S-U's map base (c7e01241..., an extension, at 85,680 ids);
    - its config is S's of the same seed (C1.0's run) but for paths: every key that differs is an absolute path on both
      sides (Kuma's copies of the same data and bases), and its seed is the run id's;
    - its logged losses, grad norms and evals are finite (thread1_read.run_log);
    - BEN: K = 8 decodes of all 12 saves at fp32, n 4,000 (thread1_read.ben_score's checks); the save is O7's rule's
      (thread1_read.ben_pick), and the job chose that save; its K = 64 decode at that save is view 0, k 64, n 4,000,
      fp32, on an L40S, with a finite cache check;
    - a map task: the save is A2's rule's after the plateau stop (thread1_read.map_pick on the run's own log) and the job
      selected that save; its K = 8 maps cover every val view, scored on the L40S, with Z8 passed at the precision read
      (thread1_read.map_score with its Z8 record).
  A run that fails is rerun once (C1.0's rule); the read says which and stops for that cell.
  Bars: bar = S-U mean - max(1.0, 2 SD*), SD* = max(S-U's sample SD over seeds 42-44, the recorded SD: BEN S2 0.49,
  S1+S2 0.88, PASTIS-7 0.49, CloudSen12 0.19, KuroSiwo none) (thread1_read.bar_row, RECORDED_SD). U3 has no pass or
  fail on its scores: it gives the bars U4 reads M1'-U against.
  Beside, deciding nothing: S-U minus S per cell (means over seeds, Welch's t-test p), S's values recomputed from S's
  records and checked against the stored bars (thread1_read.ben_bars, map_bars, bars_check); BEN's K = 64 for both.
  Caveat printed with it: S-U decoded and scored on an L40S, S decoded on an A100 and scored on the Titan X (the scoring
  gate, job 5311558, matched the scorer across cards within 1.2e-07 mIoU).

Controls, each must refuse: a run's start record with N6's BEN base hash; a run's seed changed in its config; S's own
BEN run read as an S-U run; a map run whose selected save is moved.

    python eo/experiments/paper_c/c1u_u3_read.py [--out DIR]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thread1_read as T  # noqa: E402

U = Path("/data/enric/reports/paper_c/c1u/u3")
STAMP = "20261213_1720"
OUT = U / "read"
MAP_EXT = Path("/data/enric/runs/pretrain/paper_c_u/base/c1u_n6u_ext_map_cu_ckpt23680/extension.json")
START = {"ben": ("09acb96d475be67609711b39629accc5fed1a73c0cacf281a655b0c6e754d629", "continued", "c1u_n6u_ckpt23680"),
         "map": (json.loads(MAP_EXT.read_text())["weights_sha256"], "extension", "c1u_n6u_ext_map_cu_ckpt23680")}
TASK = {"ben": "b", "pastis": "p7", "cloudsen12": "c12", "kurosiwo": "ks"}
BEN_RESET = [81188, 81209]


def run_id(task: str, seed: int) -> str:
    return f"c1u3{TASK[task]}_s{seed}_{STAMP}"


def _is_path(v) -> bool:
    return isinstance(v, str) and v.startswith("/")


def check_start(d: Path, task: str, seed: int) -> list:
    """The run's start, recipe and seed (the rule's first two items)."""
    bad = []
    fi = json.loads((d / "finetune_init.json").read_text())
    cfg = yaml.safe_load((d / "finetune_config.yaml").read_text())
    sha, kind, name = START["ben" if task == "ben" else "map"]
    if fi.get("weights_sha256") != sha or fi.get("init_kind") != kind or Path(str(fi.get("init_from"))).name != name:
        bad.append(f"start {str(fi.get('weights_sha256'))[:12]} {fi.get('init_kind')} {fi.get('init_from')}, not {sha[:12]} "
                   f"{kind} .../{name}")
    if task == "ben" and (fi.get("reset") or {}).get("rows") != BEN_RESET:
        bad.append(f"BEN rows reset {(fi.get('reset') or {}).get('rows')}, not {BEN_RESET}")
    if int(cfg.get("seed", -1)) != seed:
        bad.append(f"seed {cfg.get('seed')} in its config, not {seed}")
    s_dir = T.RUNS / T.S_RUN[task].format(seed)
    diff = T.recipe_changes(cfg, yaml.safe_load((s_dir / "finetune_config.yaml").read_text()))
    off = {k: v for k, v in diff.items() if not (_is_path(v[0]) and _is_path(v[1]))}
    if off:
        bad.append(f"config differs from {s_dir.name}'s beyond paths: {off}")
    return bad


def read_ben(seed: int, root: Path = U) -> dict:
    run = run_id("ben", seed)
    d = root / "runs" / run
    bad = check_start(d, "ben", seed)
    log = T.run_log(d)
    cells = {}
    sel = json.loads((root / "ben_dec" / run / "select.json").read_text())
    for row in T.ROWS["ben"]:
        p = T.ben_pick(root / "ben_val" / run, row, run)
        if (sel.get(row) or {}).get("checkpoint") != p["pick"]:
            bad.append(f"{row}: the job chose {(sel.get(row) or {}).get('checkpoint')}, the rule {p['pick']}")
        k = json.loads((root / "ben_dec" / run / p["pick"] / "k64" / f"{row}.json").read_text())
        cc = (k.get("cache_check") or {}).get("max_abs_logit_diff", float("nan"))
        want = {"condition": row, "k": 64, "view": 0, "n": 4000, "autocast": "none", "limit": None}
        kb = [f"{a} {k.get(a)!r}" for a, w in want.items() if k.get(a) != w]
        if T._tail(k.get("checkpoint", "")) != (run, p["pick"]) or "L40S" not in str(k.get("gpu")) or not math.isfinite(cc):
            kb.append(f"checkpoint {k.get('checkpoint')} gpu {k.get('gpu')} cache {cc}")
        if kb:
            bad.append(f"{row} K = 64: " + ", ".join(kb))
        cells[f"ben/{row}"] = {"value": p["value"], "pick": p["pick"], "per_save": p["per_save"],
                               "k64": 100.0 * float(k["marginal_macro_f1_at_0.5"])}
    return {"run": run, "seed": seed, "problems": bad, "cells": cells, "start_ce": log["start_ce"], "best_ce": log["best_ce"]}


def read_map(task: str, seed: int, root: Path = U) -> dict:
    run = run_id(task, seed)
    d = root / "runs" / run
    bad = check_start(d, task, seed)
    log = T.run_log(d)
    ck = f"checkpoint-{T.map_pick(log)}"
    sel = (d / "selected_checkpoint.txt").read_text().split()[0] if (d / "selected_checkpoint.txt").is_file() else None
    if sel != ck:
        bad.append(f"the job selected {sel}, the rule {ck}")
    z8b = json.loads((root / "gen" / run / "z8_bf16.json").read_text())
    if z8b.get("pass") is True:
        gen, z8 = root / "gen" / run, root / "gen" / run / "z8_bf16.json"
    else:
        gen, z8 = root / "gen" / f"{run}_fp32", root / "gen" / run / "z8_fp32.json"
    rec = json.loads((gen / "full_k8" / "record.json").read_text())
    if "L40S" not in str(rec.get("gpu")):
        bad.append(f"maps on {rec.get('gpu')}, not an L40S")
    cell = {}
    try:
        r = T.map_score(gen / "full_k8" / "score.json", task, run, ck, z8)
        cell = {"value": r["value"], "pick": ck, "precision": r["precision"], "file": r["file"]}
    except ValueError as e:
        bad.append(str(e))
    return {"run": run, "seed": seed, "problems": bad, "cells": {f"{task}/map": cell} if cell else {},
            "start_ce": log["start_ce"], "best_ce": log["best_ce"]}


def welch(a, b) -> dict:
    t = stats.ttest_ind(a, b, equal_var=False)
    return {"diff": st.mean(a) - st.mean(b), "t": float(t.statistic), "p": float(t.pvalue)}


def s_k64(row: str) -> list:
    """S's K = 64 at the save its rule picked (C1.0's decodes)."""
    out = []
    for s in T.SEEDS:
        run = Path(T.S_RUN["ben"].format(s)).name
        ck = T.ben_pick(T.BEN_VAL / run, row, run)["pick"]
        f = Path("/data/enric/reports/benv2/opt/decodes") / run / ck / "k64" / f"{row}.json"
        out.append(100.0 * float(json.loads(f.read_text())["marginal_macro_f1_at_0.5"]))
    return out


def controls() -> list:
    """Each planted fault must be refused. Returns [(name, refused, detail)]."""
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        run = run_id("ben", 42)
        for sub in ("runs", "ben_val", "ben_dec"):
            shutil.copytree(U / sub / run, t / sub / run)
        fi = json.loads((t / "runs" / run / "finetune_init.json").read_text())
        s_fi = json.loads((T.RUNS / T.S_RUN["ben"].format(42) / "finetune_init.json").read_text())
        good = copy.deepcopy(fi)
        fi["weights_sha256"] = s_fi["weights_sha256"]
        (t / "runs" / run / "finetune_init.json").write_text(json.dumps(fi))
        r = read_ben(42, t)
        res.append(("N6's BEN base hash in an S-U run's start record", bool(r["problems"]), r["problems"][:1]))
        (t / "runs" / run / "finetune_init.json").write_text(json.dumps(good))
        c = (t / "runs" / run / "finetune_config.yaml").read_text()
        (t / "runs" / run / "finetune_config.yaml").write_text(re.sub(r"^seed: 42$", "seed: 43", c, flags=re.M))
        r = read_ben(42, t)
        res.append(("seed 43 in seed 42's config", bool(r["problems"]), r["problems"][:1]))
        # S's own BEN run (N6's base, C1.0) read as an S-U run
        t2 = t / "s_as_u"
        shutil.copytree(T.RUNS / T.S_RUN["ben"].format(42), t2 / "runs" / run,
                        ignore=shutil.ignore_patterns("*.safetensors", "*.bin", "optimizer.pt", "scheduler.pt", "rng_state*"))
        res.append(("S's own BEN run read as S-U", bool(check_start(t2 / "runs" / run, "ben", 42)),
                    check_start(t2 / "runs" / run, "ben", 42)[:1]))
        # a map run whose selected save is moved
        mrun = run_id("pastis", 42)
        for sub in ("runs", "gen"):
            shutil.copytree(U / sub / mrun, t / sub / mrun)
        sel = t / "runs" / mrun / "selected_checkpoint.txt"
        log = T.run_log(t / "runs" / mrun)
        other = [s for s in log["saves"] if f"checkpoint-{s}" != f"checkpoint-{T.map_pick(log)}"][0]
        sel.write_text(f"checkpoint-{other}\n")
        r = read_map("pastis", 42, t)
        res.append(("PASTIS-7 s42 with another save selected", bool(r["problems"]), r["problems"][:1]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ctl = controls()
    for name, refused, why in ctl:
        print(f"control {'refused' if refused else 'NOT REFUSED'}: {name}: {why}")
    if not all(r for _, r, _ in ctl):
        print("a control was not refused: no read")
        return 1
    s_ben, s_maps = T.ben_bars(), T.map_bars()
    off = T.bars_check(s_ben, s_maps)
    if off:
        print("S's recomputed bars differ from the stored ones:", off)
        return 1
    s_rows = {**s_ben, **s_maps}
    runs = {"ben": [read_ben(s) for s in T.SEEDS]}
    for task in ("pastis", "cloudsen12", "kurosiwo"):
        runs[task] = [read_map(task, s) for s in T.SEEDS]
    rows, beside, failed = {}, {}, {}
    for task, rs in runs.items():
        bad = {r["run"]: r["problems"] for r in rs if r["problems"]}
        if bad:
            failed[task] = bad
            continue
        for cell in T.CELLS:
            if not cell.startswith(task + "/"):
                continue
            vals = [r["cells"][cell]["value"] for r in rs]
            rows[cell] = {**T.bar_row(vals, T.RECORDED_SD[cell]), "runs": [r["run"] for r in rs],
                          "picks": [r["cells"][cell]["pick"] for r in rs]}
            s_vals = s_rows[cell]["values"]
            beside[cell] = {"S_values": s_vals, "S_mean": st.mean(s_vals), "S_bar": s_rows[cell]["bar"], **welch(vals, s_vals)}
            if task == "ben":
                k_u, k_s = [r["cells"][cell]["k64"] for r in rs], s_k64(cell.split("/")[1])
                beside[cell]["k64"] = {"S_U": k_u, "S": k_s, **welch(k_u, k_s)}
    doc = {"rule": "docs/plans/paper_c_thread1.md, C1.U, U3's read: the rule (13 Dec 2026, 12:50, before any run); "
                   "bar = S-U mean - max(1.0, 2 SD*), SD* = max(S-U's sample SD, the recorded SD); scores in points",
           "rows": rows, "pending": [c for c in T.CELLS if c not in rows], "failed_runs": failed,
           "beside_S": beside, "controls": [{"name": n, "refused": r} for n, r, _ in ctl],
           "caveat": "S-U decoded and scored on an L40S (Kuma); S decoded on A100s and scored on the Titan X. The scoring "
                     "gate (job 5311558) matched the scorer across cards within 1.2e-07 mIoU.",
           "runs": runs}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    (a.out / "bars.json").write_text(json.dumps({"rule": doc["rule"], "rows": rows, "pending": doc["pending"],
                                                 "of": "S-U (C1.U U3)"}, indent=1) + "\n")
    print(f"\n{'cell':15s} {'S-U values':24s} {'mean':>6s} {'SD':>5s} {'SD*':>5s} {'bar':>6s} | {'S mean':>6s} {'S bar':>6s} "
          f"{'S-U - S':>7s} {'p':>6s}")
    for c, b in rows.items():
        z = beside[c]
        print(f"{c:15s} {', '.join(f'{v:.2f}' for v in b['values']):24s} {b['S_mean']:6.2f} {b['S_sd']:5.2f} "
              f"{b['SD_star']:5.2f} {b['bar']:6.2f} | {z['S_mean']:6.2f} {z['S_bar']:6.2f} {z['diff']:+7.2f} {z['p']:6.3f}")
        if "k64" in z:
            k = z["k64"]
            print(f"{'':15s} K = 64: S-U {', '.join(f'{v:.2f}' for v in k['S_U'])}; S {', '.join(f'{v:.2f}' for v in k['S'])}; "
                  f"S-U - S {k['diff']:+.2f}, p {k['p']:.3f}")
    print(f"picks: " + "; ".join(f"{c} {b['picks']}" for c, b in rows.items()))
    if failed:
        print("runs that fail the rule (rerun once):", json.dumps(failed, indent=1))
    print(f"pending: {doc['pending'] or 'none'}; wrote {a.out / 'read.json'} and bars.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
