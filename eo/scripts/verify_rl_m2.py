#!/usr/bin/env python
"""Gate for Paper C flagship 2's M2 (docs/plans/paper_c_rl.md §5, "M2's implementation" items 5 and 6). `.venv`.

Run from M2's local twin of code_rl3 (/data/enric/reports/paper_c/rl/m2/code_rl3_local: the code the A100 jobs run), so
that the shared map files are a60e1b7's; this file is copied there beside verify_rl.py, whose helpers it imports.

    # J1, the job budget across a pod restart (bash only; about 2 minutes)
    python eo/scripts/verify_rl_m2.py --part jobs
    # the map path's controls A and B and its KL guard through pretrain.py on CPU (about 40 minutes)
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_rl_m2.py --part cpu
    # preflight's map branch on M2's real overlays and counts files, and its controls (needs both counts files)
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_rl_m2.py --part pre

Every check is paired with a deliberately broken control that must fail it (CLAUDE.md rule 2):
  J1   kit/jobs/m2_budget.sh in a mock job (budget 20 s, heartbeat 1 s): attempt 1 is killed with SIGKILL after 12 s of
       work; attempt 2 must stop within what is left (<= 8 s + 3 s slack), write STOPPED and exit 0; attempt 3 must exit 0
       at once (< 3 s) without working. A failure the script detects exits 0 with FAILED, and its restart exits at once.
       Control: M1's budget logic (timed from each attempt's start, exit 9 at its stop) under the same sequence: its
       attempt 2 gets a fresh budget and exits non-zero, so it fails the check.
  M2A  control A (s70j_b4375_rl_ctlA) through pretrain.py on CPU, stopped at its save at update 2: the fine-tune's own
       trainer (no RL record or log), finite losses, checkpoint-2. Control: the RL run at the same settings fails it.
  M2B  control B (s70j_b4375_rl_ctlB, M1's RL18 9e-5 log as its weights): its weight at each update is that log's mean
       |A / sigma|, its G_t is logged, the guard is off. Control: the RL run's own weights fail it.
  M2G  the KL guard on the map path: the RL run with rl.kl_guard 1e-6 trips at update 2, stops there and writes no
       checkpoint at it; kl_guard.json records the trip; G_t in its log equals the recount. Control: the guard off, the
       same run writes checkpoint-2.
  M2P  preflight's map branch on M2's overlays with M2's counts files (RL on seeds 42 and 43 with the 20-nat guard,
       control A, control B). Controls: seed 43's counts with seed 42's start; the guard on control B; a wrong counts
       SHA-256; a 16-patch counts file (the smoke's), which does not cover the 1,200.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import verify_rl as V                                                  # noqa: E402  (the twin's, code_rl3's)

REPO = V.REPO
KIT = Path("/data/enric/reports/paper_c/rl/kit")
M2 = Path("/data/enric/reports/paper_c/rl/m2")
LIB = KIT / "jobs" / "m2_budget.sh"
RL18_LOG = Path("/data/enric/reports/paper_c/rl/m1/rl18/20261206_1111/runs/rl/rl_updates.jsonl")
COUNTS = {42: M2 / "counts_s42.npz", 43: M2 / "counts_s43.npz"}
SMOKE_COUNTS = M2 / "smoke" / "counts_s42_l16.npz"
START = {42: Path("/data/enric/runs/pretrain/a2_seg/p7j196_s42_20261128_141935/checkpoint-925"),
         43: Path("/data/enric/runs/pretrain/a2_seg/p7j196_s43_20261128_165455/checkpoint-851")}
record = V.record


# ============================================================================== J1: the job budget across a restart
NEW_JOB = r'''
set -uo pipefail
source "$LIB"
budget_init "$LEDGER" 20 "$LEDGER.log"
need 2 "work"
if [[ $WORK == fail ]]; then false || fail "work exited 1"; fi
timeout -s TERM $(left) sleep "$WORK"; rc=$?
[[ $rc -eq 124 ]] && stop_budget "work"
[[ $rc -eq 0 ]] || fail "work exited $rc"
finish "work"
'''
OLD_JOB = r'''
set -uo pipefail
T0=$(date +%s); BUDGET=20
left() { echo $(( BUDGET - ($(date +%s) - T0) )); }
(( $(left) > 2 )) || exit 9
timeout -s TERM $(left) sleep "$WORK"; rc=$?
[[ $rc -eq 124 ]] && { echo "budget: STOP"; exit 9; }
exit $rc
'''


def _attempt(script: str, ledger: Path, work: str, kill_after: float | None = None):
    env = dict(os.environ, LIB=str(LIB), LEDGER=str(ledger), WORK=work, BUDGET_HB="1")
    t0 = time.time()
    p = subprocess.Popen(["bash", "-c", script], env=env, start_new_session=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    if kill_after is not None:
        time.sleep(kill_after)
        # a pod killed from outside: every process of the session dies at once (timeout runs in its own group)
        subprocess.run(["pkill", "-KILL", "-s", str(p.pid)], check=False)
    out, _ = p.communicate(timeout=120)
    return {"rc": p.returncode, "seconds": time.time() - t0, "out": out.strip().splitlines()[-3:]}


def _sequence(script: str, tag: str):
    d = Path(tempfile.mkdtemp(prefix=f"m2j1_{tag}_"))
    a1 = _attempt(script, d / "ledger", "60", kill_after=12)
    a2 = _attempt(script, d / "ledger", "60")
    a3 = _attempt(script, d / "ledger", "60")
    marks = sorted(p.name for p in (d / "ledger").glob("*") if p.name in ("DONE", "STOPPED", "FAILED")) \
        if (d / "ledger").is_dir() else []
    return a1, a2, a3, marks


def _safe(a2, a3, marks) -> bool:
    return (a2["rc"] == 0 and a2["seconds"] <= 8 + 3 and marks == ["STOPPED"] and a3["rc"] == 0 and a3["seconds"] < 3)


def j1():
    import hashlib
    lib_sha = hashlib.sha256(LIB.read_bytes()).hexdigest()
    a1, a2, a3, marks = _sequence(NEW_JOB, "new")
    record("J1 the ledger budget: attempt 1 killed at 12 s; attempt 2 stops within what is left with STOPPED and exit 0; "
           "attempt 3 exits 0 at once", _safe(a2, a3, marks) and a1["rc"] != 0,
           f"m2_budget.sh {lib_sha[:12]}; attempt 1 rc {a1['rc']} after {a1['seconds']:.1f} s; attempt 2 rc {a2['rc']} "
           f"after {a2['seconds']:.1f} s ({a2['out']}); attempt 3 rc {a3['rc']} after {a3['seconds']:.1f} s "
           f"({a3['out']}); markers {marks}")
    d = Path(tempfile.mkdtemp(prefix="m2j1_fail_"))
    f1 = _attempt(NEW_JOB, d / "ledger", "fail")
    f2 = _attempt(NEW_JOB, d / "ledger", "60")
    fm = sorted(p.name for p in (d / "ledger").glob("*") if p.name in ("DONE", "STOPPED", "FAILED"))
    record("J1 a detected failure exits 0 with FAILED; its restart exits 0 at once",
           f1["rc"] == 0 and fm == ["FAILED"] and f2["rc"] == 0 and f2["seconds"] < 3,
           f"attempt 1 rc {f1['rc']} after {f1['seconds']:.1f} s; attempt 2 rc {f2['rc']} after {f2['seconds']:.1f} s; "
           f"markers {fm}")
    o1, o2, o3, om = _sequence(OLD_JOB, "old")
    record("J1 control: M1's budget logic under the same sequence fails the check (a fresh budget, a non-zero exit)",
           not _safe(o2, o3, om),
           f"attempt 1 rc {o1['rc']} after {o1['seconds']:.1f} s; attempt 2 rc {o2['rc']} after {o2['seconds']:.1f} s "
           f"(left was about 8 s); attempt 3 rc {o3['rc']} after {o3['seconds']:.1f} s; markers {om}")


# ============================================================================== M2A, M2B, M2G: pretrain.py on CPU
def _map_pretrain_cpu(tag: str, config: str, extra: dict):
    """pretrain.py on the map path on CPU, as RL18 (cpu) runs it (micro-batch 2, accumulation 2, K 4, RL18's 32 patches,
    M1's counts), a schedule of 4 updates stopped at update 2, LR 9e-5 with no warm-up, fp32, launched as train_eo.sh
    launches on RCP (plain python, no ACCELERATE_* variable)."""
    from util.env import load_dotenv
    from eo.rl import reward as RW
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    M = V.MAPS
    rel = f"gate_rl/{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    od = Path(save) / "pretrain" / rel
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACCELERATE_")}
    env.update(WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": od.name, "output_dir": rel, "wandb_run_name": od.name, "wandb": "false",
          "finetune.init_from": str(M["base"]), "finetune.continue_from": str(M["start"]),
          "rl.counts": str(M["counts"]), "rl.counts_sha256": RW.sha256_file(M["counts"]),
          "rl.samples": str(M["patches"]), "rl.samples_sha256": RW.sha256_file(M["patches"]),
          "seg.root": str(M["seg_root"]), "rl.k": "4", "rl.kl_guard": "null", "learning_rate": "9e-5",
          "num_train_steps": "4", "stop_steps": "2", "num_warmup_steps": "0", "save_steps": "2",
          "total_batch_size": "4", "per_device_train_batch_size": "2", "logging_steps": "1",
          "dataloader_num_workers": "0", "precision": "fp32", "seed": "42", "hydra.run.dir": f"{od}/hydra", **extra}
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", config] \
        + [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=5400)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pretrain.log").write_text(r.stdout + r.stderr)
    st = od / "trainer_state.json"
    hist = json.loads(st.read_text())["log_history"] if st.exists() else []
    return {"rc": r.returncode, "dir": od, "seconds": time.time() - t0,
            "step": json.loads(st.read_text())["global_step"] if st.exists() else None,
            "losses": [h["loss"] for h in hist if "loss" in h],
            "lines": [json.loads(x) for x in (od / "rl_updates.jsonl").read_text().splitlines() if x.strip()]
            if (od / "rl_updates.jsonl").exists() else [],
            "record": json.loads((od / "rl_record.json").read_text()) if (od / "rl_record.json").exists() else {},
            "guard": json.loads((od / "kl_guard.json").read_text()) if (od / "kl_guard.json").exists() else None,
            "ckpts": sorted(int(p.name.split("-")[1]) for p in od.glob("checkpoint-*")),
            "tail": (r.stdout + r.stderr).strip().splitlines()[-3:]}


def cpu():
    from eo.rl import rloo as RO
    w18 = {int(d["update"]): float(d["mean_abs_adv_over_sigma"])
           for d in (json.loads(x) for x in RL18_LOG.read_text().splitlines() if x.strip())}
    a = _map_pretrain_cpu("m2a", "eo_seg/s70j_b4375_rl_ctlA", {})
    b = _map_pretrain_cpu("m2b", "eo_seg/s70j_b4375_rl_ctlB", {"rl.control_b_from": str(RL18_LOG)})
    g = _map_pretrain_cpu("m2g_on", "eo_seg/s70j_b4375_rl", {"rl.kl_guard": "1e-6", "rl.kl_guard_window": "10"})
    o = _map_pretrain_cpu("m2g_off", "eo_seg/s70j_b4375_rl", {})

    def as_a(run):
        return (run["rc"] == 0 and run["step"] == 2 and len(run["losses"]) == 2
                and all(math.isfinite(x) for x in run["losses"]) and not run["record"] and not run["lines"]
                and run["ckpts"] == [2])

    def as_b(run):
        d = [abs(x["mean_abs_adv_over_sigma"] - w18[x["update"]]) / w18[x["update"]] for x in run["lines"]]
        ok = (run["rc"] == 0 and run["step"] == 2 and [x["update"] for x in run["lines"]] == [1, 2] and bool(d)
              and max(d) <= 1e-9 and all(x["kl_guard_stat"] is not None and math.isfinite(x["kl_guard_stat"])
                                         for x in run["lines"])
              and run["guard"] is None and run["ckpts"] == [2])
        return ok, (max(d) if d else None)

    record("M2A control A through pretrain.py on maps (CPU): the fine-tune's trainer, stopped at its save at update 2",
           as_a(a), f"exit {a['rc']}; last step {a['step']}; losses {[round(x, 5) for x in a['losses']]}; RL record "
           f"{bool(a['record'])}, RL log {len(a['lines'])} lines; checkpoints {a['ckpts']}; {a['seconds']:.0f} s; "
           f"{a['dir']}; {a['tail'] if a['rc'] else ''}")
    ok_b, d_b = as_b(b)
    record("M2B control B through pretrain.py on maps (CPU): its weight at each update is RL18's mean |A / sigma| there, "
           "the guard off", ok_b and b["record"].get("control") == "B" and b["record"].get("kl_guard") is None,
           f"exit {b['rc']}; weights {[round(x['mean_abs_adv_over_sigma'], 6) for x in b['lines']]} against RL18's "
           f"{[round(w18[u], 6) for u in (1, 2)]} (max relative difference {d_b}); G {[x['kl_guard_stat'] for x in b['lines']]}; "
           f"record control {b['record'].get('control')}, guard {b['record'].get('kl_guard')}; checkpoints {b['ckpts']}; "
           f"{b['seconds']:.0f} s; {b['dir']}; {b['tail'] if b['rc'] else ''}")
    ok_ob, d_ob = as_b(o)
    record("M2A/M2B control: the RL run at the same settings (guard off) fails both checks", not as_a(o) and not ok_ob,
           f"as A {as_a(o)} (RL record {bool(o['record'])}, {len(o['lines'])} log lines); as B {ok_ob} (max relative "
           f"difference from RL18's weights {d_ob}); exit {o['rc']}; {o['seconds']:.0f} s; {o['dir']}")
    lim = 1e-6
    rc = RO.recount_kl_guard(g["lines"], lim, 10)
    dg = max((abs(x - y["kl_guard_stat"]) / max(abs(x), 1e-30) for x, y in zip(rc["G"], g["lines"])), default=None)
    G = [x["kl_guard_stat"] for x in g["lines"]]
    gg = g["guard"] or {}
    ok_g = (g["rc"] == 0 and g["step"] == 2 and [x["update"] for x in g["lines"]] == [1, 2] and dg is not None
            and dg <= 1e-9 and rc["tripped_at"] == 2 and gg.get("tripped_at_update") == 2
            and gg.get("statistic") == G[-1] and gg.get("limit") == lim and g["ckpts"] == []
            and g["record"].get("kl_guard") == lim and G[0] <= lim < G[1])
    record("M2G the KL guard on maps (CPU): a limit of 1e-6 trips at update 2, stops there and writes no checkpoint at it",
           ok_g, f"exit {g['rc']}; last step {g['step']}; G {[f'{x:.3g}' for x in G]}; kl_guard.json trip at "
           f"{gg.get('tripped_at_update')} (statistic = the log's {gg.get('statistic') == (G[-1] if G else None)}); "
           f"checkpoints {g['ckpts']}; recount to {dg}; {g['seconds']:.0f} s; {g['dir']}; {g['tail'] if g['rc'] else ''}")
    Go = [x["kl_guard_stat"] for x in o["lines"]]
    record("M2G control: the guard off, the same run writes checkpoint-2 (its G would trip at 2)",
           o["rc"] == 0 and o["ckpts"] == [2] and o["guard"] is None and len(Go) == 2 and Go[1] > lim,
           f"exit {o['rc']}; checkpoints {o['ckpts']}; kl_guard.json {o['guard'] is not None}; G {[f'{x:.3g}' for x in Go]}")
    V.EXTRA["m2_cpu"] = {"dirs": {k: str(r["dir"]) for k, r in (("A", a), ("B", b), ("guard_on", g), ("guard_off", o))}}


# ============================================================================== M2P: preflight on the real files
def pre():
    from eo.rl import reward as RW
    from eo.train.preflight import PreflightContext, check_rl
    M = V.MAPS
    tmp = Path(tempfile.mkdtemp(prefix="m2pre_"))

    def ctx(cfg, seed=42, counts=None, ov=None):
        c = counts or COUNTS[seed]
        base = {"finetune.init_from": str(M["base"]), "finetune.continue_from": str(START[seed]), "rl.counts": str(c),
                "rl.counts_sha256": RW.sha256_file(c), "rl.kl_guard": 20.0, "rl.kl_guard_window": 10,
                "seg.root": str(M["seg_root"]), "precision": "fp32", "seed": seed}
        if cfg.endswith("ctlB"):
            base.update({"rl.control_b_from": str(RL18_LOG), "rl.kl_guard": None})
        return PreflightContext(gpu_alias="a100", run_dir=tmp / f"run_{cfg}_{seed}", check_torch=False,
                                config_path=REPO / f"conf/pretrain_vision/eo_seg/{cfg}.yaml",
                                overrides={**base, **(ov or {})})

    for cfg, seed in (("s70j_b4375_rl", 42), ("s70j_b4375_rl", 43), ("s70j_b4375_rl_ctlB", 42)):
        r = check_rl(ctx(cfg, seed))
        record(f"M2P preflight's map check: {cfg}, seed {seed}, M2's counts (guard 20 on RL)", r.ok, r.detail)
    ra = check_rl(ctx("s70j_b4375_rl_ctlA", 42))
    record("M2P preflight: control A is not an RL run (n/a, passes)", ra.ok, ra.detail)
    for label, kw in (("seed 43's counts with seed 42's start", dict(cfg="s70j_b4375_rl", seed=42, counts=COUNTS[43])),
                      ("the guard on control B", dict(cfg="s70j_b4375_rl_ctlB", ov={"rl.kl_guard": 20.0})),
                      ("a wrong counts SHA-256", dict(cfg="s70j_b4375_rl", ov={"rl.counts_sha256": "0" * 64})),
                      ("a 16-patch counts file (the smoke's)", dict(cfg="s70j_b4375_rl", counts=SMOKE_COUNTS))):
        rc = check_rl(ctx(**kw))
        record(f"M2P control: {label}", not rc.ok, rc.detail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("jobs", "cpu", "pre"), required=True)
    ap.add_argument("--out", type=Path, default=M2 / "gate")
    a = ap.parse_args()
    t0 = time.time()
    try:
        {"jobs": j1, "cpu": cpu, "pre": pre}[a.part]()
    except Exception as e:                                       # a crash is a failure, recorded with its trace
        import traceback
        record(f"{a.part} crashed", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    n_fail = sum(1 for r in V.RESULTS if r[1] == "FAIL")
    from eo.rl.reward import sha256_file
    code = {str(p.relative_to(REPO)): sha256_file(str(p)) for p in sorted([*(REPO / "eo/rl").glob("*.py"),
            REPO / "pretrain.py", REPO / "eo/train/preflight.py", REPO / "eo/data/seg_dataset.py",
            REPO / "eo/data/map_vocab.py", REPO / "lm_dataset/modality_registry.py", Path(__file__).resolve(),
            REPO / "eo/scripts/verify_rl.py"])}
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"part": a.part, "checks": [{"name": r[0], "result": r[1], "detail": r[2]} for r in V.RESULTS],
           "passed": len(V.RESULTS) - n_fail, "failed": n_fail, "seconds": round(time.time() - t0), "repo": str(REPO),
           "code_sha256": code, "budget_lib_sha256": sha256_file(str(LIB)), "written": time.strftime("%F %T"),
           **V.EXTRA}
    (a.out / f"gate_m2_{a.part}.json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    print(f"\n{len(V.RESULTS) - n_fail}/{len(V.RESULTS)} passed ({time.time() - t0:.0f} s) -> "
          f"{a.out / f'gate_m2_{a.part}.json'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
