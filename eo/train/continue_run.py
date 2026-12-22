#!/usr/bin/env python
"""Continue a finished, early-stopped warm-start run in a NEW run directory (Paper C MoR analyses plan 6.1.4.13; HXNP to
3300, 2026-12-22). The finished run's own files stay as they were read; the copy holds what a resume needs:

    checkpoint-<start>/   the branch's start (branch.json hashes it)      checkpoint-<step>/   the save to resume from
    branch.json, temporal_data.json, warm_start.json                      copied as they are
    depth_shares.jsonl    the header and the lines up to <step> (the resumed run appends from <step> + 1)
    continued.json        this tool's record: the source, the step, every file's SHA-256, what was cut from the depth log

    python -m eo.train.continue_run make  --source <run dir> --step 1320 --dest <new run dir>
    python -m eo.train.continue_run check --source <run dir> --step 1320 --dest <new run dir> --config eo_mor_mx/hxnp_mx \\
        [--override k=v ...] --out <json>

`check` (each a ValueError with its reason; eo/scripts/verify_continue_run.py pairs each with controls that must fail):
  CR1 files     every copied file equals the source's by the source's own SHA256SUMS; the depth log is the source's lines
                <start>+1..<step>, one per update; the latest checkpoint is <step>; nothing else is there
  CR2 price     the config's compute block has gain, proportional and price_init exactly 0; the save's compute_target.json
                holds that block with lam and price_next exactly 0 at <step>; the price is exactly 0.0 on every line
  CR3 schedule  the save's training_args.bin and the config give the same LR at every step <step>..num_train_steps;
                scheduler.pt is at <step> with that LR; the trainer state is at <step>, max_steps = num_train_steps =
                the config's stop_steps, cadence the config's: only the source's early stop is gone
  CR4 config    the source's train_done.json names this config; branch.check_resume accepts the copy under its data
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

RECORD = "continued.json"
RECORDS = ("branch.json", "temporal_data.json", "warm_start.json")
DEPTH = "depth_shares.jsonl"
SUMS = "SHA256SUMS"


def sums(source: Path) -> dict:
    out = {}
    for ln in (Path(source) / SUMS).read_text().splitlines():
        h, f = ln.split(None, 1)
        out[f.strip().removeprefix("./")] = h
    return out


def start_step(run: Path) -> int:
    return int(json.loads((Path(run) / "branch.json").read_text())["step"])


def wanted(source: Path, step: int) -> list:
    """The files copied as they are, from the source's SHA256SUMS."""
    s, st = sums(source), start_step(source)
    fs = [f for f in s if f in RECORDS or f.startswith((f"checkpoint-{st}/", f"checkpoint-{step}/"))]
    miss = [f for f in RECORDS if f not in fs] + [f"checkpoint-{c}/{f}" for c in (st, step) for f in
                                                  ("pytorch_model.bin", "optimizer.pt", "scheduler.pt", "scaler.pt",
                                                   "rng_state.pth", "trainer_state.json", "training_args.bin",
                                                   "compute_target.json") if f"checkpoint-{c}/{f}" not in fs]
    if miss:
        raise ValueError(f"{source}/{SUMS} does not list {miss}")
    return sorted(fs)


def cut_log(text: str, step: int) -> tuple:
    """(the header and the lines up to `step`, the number of lines cut), each kept line byte for byte."""
    keep, cut = [], 0
    for ln in text.splitlines(keepends=True):
        r = json.loads(ln) if ln.strip() else {}
        if "step" in r and int(r["step"]) > step:
            cut += 1
        else:
            keep.append(ln)
    return "".join(keep), cut


def make(source: Path, step: int, dest: Path) -> dict:
    from eo.train.branch import sha256
    source, dest = Path(source), Path(dest)
    if dest.exists():
        raise ValueError(f"{dest} exists: a continuation is copied once, into a new run directory")
    s, fs = sums(source), wanted(source, step)
    if sha256(source / DEPTH) != s[DEPTH]:
        raise ValueError(f"{source / DEPTH} does not hash to its {SUMS}")
    dest.mkdir(parents=True)
    for f in fs:
        (dest / f).parent.mkdir(exist_ok=True)
        shutil.copy2(source / f, dest / f)
        if sha256(dest / f) != s[f]:
            raise ValueError(f"{dest / f} does not hash to the source's {SUMS}")
    text, cut = cut_log((source / DEPTH).read_text(), step)
    (dest / DEPTH).write_text(text)
    doc = {"tool": "eo/train/continue_run.py", "created": time.strftime("%F %T %Z"), "source_run": str(source),
           "start": start_step(source), "step": step, "files_sha256": {f: s[f] for f in fs},
           "source_depth_log_sha256": s[DEPTH], "depth_log_lines_cut": cut}
    (dest / RECORD).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def rows(path: Path) -> list:
    return [r for r in (json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()) if "step" in r]


def cr1(source: Path, step: int, dest: Path) -> dict:
    from eo.train.branch import latest_checkpoint, sha256
    source, dest = Path(source), Path(dest)
    s, fs, st = sums(source), wanted(source, step), start_step(source)
    bad = [f for f in fs if not (dest / f).is_file() or sha256(dest / f) != s[f]]
    if bad:
        raise ValueError(f"{len(bad)} files are not the source's: {bad[:4]}")
    extra = sorted({str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()} - set(fs) - {DEPTH, RECORD})
    if extra:
        raise ValueError(f"files the source did not give: {extra[:4]}")
    want, _ = cut_log((source / DEPTH).read_text(), step)
    if sha256(source / DEPTH) != s[DEPTH] or (dest / DEPTH).read_text() != want:
        raise ValueError(f"{DEPTH} is not the source's up to {step}")
    if [int(r["step"]) for r in rows(dest / DEPTH)] != list(range(st + 1, step + 1)):
        raise ValueError(f"{DEPTH} does not hold one line per update {st + 1}..{step}")
    if latest_checkpoint(dest).name != f"checkpoint-{step}":
        raise ValueError(f"the latest checkpoint is {latest_checkpoint(dest).name}, not checkpoint-{step}")
    return {"files": len(fs), "depth_lines": step - st}


def cr2(step: int, dest: Path, cfg) -> dict:
    from eo.train import compute_target as CT
    blk = CT.read_block(cfg)
    nz = {k: blk[k] for k in ("gain", "proportional", "price_init") if blk[k] != 0.0} if blk else {"block": None}
    if nz:
        raise ValueError(f"the config's price is not fixed at 0: {nz}")
    j = json.loads((Path(dest) / f"checkpoint-{step}" / "compute_target.json").read_text())
    off = {k: j.get(k) for k in ("gain", "proportional", "price_init", "lam", "price_next") if j.get(k) != 0.0}
    off.update({k: [j.get(k), blk[k]] for k in blk if j.get(k) != blk[k]})
    if off or j.get("global_step") != step:
        raise ValueError(f"checkpoint-{step}/compute_target.json: {off or j.get('global_step')}")
    bad = [r["step"] for r in rows(Path(dest) / DEPTH) if (r.get("ct") or {}).get("price") != 0.0 or r["ct"].get("next") != 0.0]
    if bad:
        raise ValueError(f"the price is not exactly 0 on {len(bad)} lines, first {bad[0]}")
    return {"block": {k: blk[k] for k in ("gain", "proportional", "price_init", "target")}, "price_next": j["price_next"]}


def cr3(step: int, dest: Path, cfg) -> dict:
    import torch

    from eo.train import branch as BR
    ck = Path(dest) / f"checkpoint-{step}"
    last = int(cfg.num_train_steps)
    f_src, r_src = BR.source_schedule(ck)
    f_new, _ = BR.config_schedule(cfg)
    bad = [s for s in range(step, last + 1) if f_src(s) != f_new(s)]
    if bad:
        raise ValueError(f"the LR differs at {len(bad)} steps, first {bad[0]}: {f_new(bad[0])} against {f_src(bad[0])}")
    if cfg.get("stop_steps") is not None and int(cfg.stop_steps) != last:
        raise ValueError(f"the config stops at {cfg.stop_steps}, not {last}")
    sch = torch.load(ck / "scheduler.pt", map_location="cpu", weights_only=False)
    lr = [float(x) for x in sch.get("_last_lr", [])]
    if int(sch.get("last_epoch", -1)) != step or not lr or any(abs(x - f_src(step)) > 1e-12 for x in lr):
        raise ValueError(f"scheduler.pt is at {sch.get('last_epoch')} with LR {lr}, not {step} with {f_src(step)}")
    t = json.loads((ck / "trainer_state.json").read_text())
    cad = {k: (t.get(k), int(cfg.get(k))) for k in BR.CADENCE}
    if int(t["global_step"]) != step or int(t["max_steps"]) != last or any(a != b for a, b in cad.values()):
        raise ValueError(f"trainer state: step {t['global_step']}, max_steps {t['max_steps']}, cadence {cad}")
    return {"steps_equal": last - step + 1, "lr_at_step": f_src(step), "lr_at_end": f_src(last), "stop": last,
            "source": r_src["lr_scheduler_type"]}


def data_settings(cfg) -> dict:
    from eo.data import thread1_mix as TM
    return json.loads(json.dumps(TM.plan(cfg).settings))


def cr4(source: Path, dest: Path, cfg, cfg_name: str, settings: dict = None) -> dict:
    from eo.train import branch as BR
    d = json.loads((Path(source) / "train_done.json").read_text())
    if d.get("config") != cfg_name:
        raise ValueError(f"the source ran {d.get('config')}, not {cfg_name}")
    doc = BR.check_resume(Path(dest), data_settings(cfg) if settings is None else settings, True)
    if doc is None:
        raise ValueError(f"{dest} is not a branch")
    return {"config": cfg_name, "source_head": d.get("head"), "branch_step": doc["step"]}


def check(source: Path, step: int, dest: Path, cfg_name: str, overrides=(), settings: dict = None) -> list:
    """`settings`: the config's data settings if already built (the gate builds them once per config)."""
    from eo.train import warm_start as WS
    cfg = WS.compose(cfg_name, list(overrides))
    out = []
    for n, fn in (("CR1_files", lambda: cr1(source, step, dest)), ("CR2_price_0", lambda: cr2(step, dest, cfg)),
                  ("CR3_same_schedule", lambda: cr3(step, dest, cfg)), ("CR4_config_resume", lambda: cr4(source, dest, cfg, cfg_name, settings))):
        try:
            out.append({"check": n, "ok": True, "detail": fn()})
        except Exception as e:  # noqa: BLE001 - every failure is a failed check, with its reason
            out.append({"check": n, "ok": False, "detail": {"error": f"{type(e).__name__}: {str(e)[:400]}"}})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("make", "check"):
        p = sp.add_parser(c)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--step", type=int, required=True)
        p.add_argument("--dest", type=Path, required=True)
        if c == "check":
            p.add_argument("--config", required=True)
            p.add_argument("--override", action="append", default=[])
            p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        print(json.dumps(make(a.source, a.step, a.dest), indent=1))
        return 0
    res = check(a.source, a.step, a.dest, a.config, a.override)
    ok = all(r["ok"] for r in res)
    if a.out:
        a.out.write_text(json.dumps({"passes": ok, "results": res}, indent=1) + "\n")
    for r in res:
        print("PASS" if r["ok"] else "FAIL", r["check"], json.dumps(r["detail"]))
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
