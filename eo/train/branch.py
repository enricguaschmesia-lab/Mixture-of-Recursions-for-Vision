# eo/train/branch.py
"""Branches (`.venv` / `mor-eo`): resume a stable save under a changed data config (Paper C Thread 1, C1.0 item 6).

A decay-only branch continues a run from its stable save (Thread 1's M arms: checkpoint-1800, the last before the
decay) with another mixture, keeping the weights, the optimizer, the scheduler and the RNG states. A plain resume may
never change the data (temporal_dataset.check_data_record refuses it), so a branch is a NEW run directory made by this
tool, and the change is allowed only there, by a `branch.json` that names the source checkpoint and the SHA-256 of
each of its files:

    python -m eo.train.branch --source <run>/checkpoint-1800 --config eo_thread1/<branch overlay> \
        --run-dir <SAVE_DIR>/pretrain/<new output_dir> [override ...]

It
  * checks the source: weights, optimizer.pt, scheduler.pt, rng_state.pth, trainer_state.json (at the step the
    directory names) and training_args.bin, and the source run's temporal_data.json and pretrain_init.json;
  * checks the learning rate continues exactly: the branch config's schedule at the source step equals the source's
    own (rebuilt from its training_args.bin with transformers.get_scheduler);
  * checks the branch config names the same init (pretrain_init's record identity) and the same model size;
  * copies the checkpoint into <run-dir>/checkpoint-<step>, each file's SHA-256 checked after the copy, and patches
    the copy's trainer_state.json cadence (save_steps, eval_steps, logging_steps) to the branch config's: on resume HF
    takes them from that file, not from the arguments (CLAUDE.md);
  * writes pretrain_init.json (the source run's), temporal_data.json (the branch's own data settings, which pretrain.py
    then finds equal) and branch.json (source, step, hashes, the two data records and what changed, the LR check).

Then the branch is launched as a resume of <run-dir> under the branch config. The mixture's builder and preflight
(`check_resume`) refuse a resume whose run directory has a checkpoint but no data record (a hand-made copy), and a
branch whose start checkpoint no longer hashes to branch.json, or that names another checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional

BRANCH = "branch.json"
DATA_RECORD = "temporal_data.json"
INIT_RECORD = "pretrain_init.json"
STATE = "trainer_state.json"
ARGS = "training_args.bin"
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
STATE_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth", STATE, ARGS)
CADENCE = {"save_steps": "save_steps", "eval_steps": "eval_steps", "logging_steps": "logging_steps"}
_CKPT = re.compile(r"^checkpoint-(\d+)$")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_step(ckpt: Path) -> int:
    m = _CKPT.match(Path(ckpt).name)
    if not m:
        raise ValueError(f"{ckpt} is not a checkpoint-<step> directory")
    return int(m.group(1))


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    cks = [d for d in run_dir.iterdir() if d.is_dir() and _CKPT.match(d.name)]
    return max(cks, key=checkpoint_step) if cks else None


def written_by(ckpt: Path) -> Optional[str]:
    """The name of the run directory whose training wrote `ckpt` (its training_args.bin's output_dir), or None when
    the checkpoint has no training_args.bin. A run moved whole keeps its name; a copy into another run does not."""
    p = Path(ckpt) / ARGS
    if not p.is_file():
        return None
    import torch
    return Path(str(torch.load(p, weights_only=False).output_dir)).name


def checkpoint_files(ckpt: Path) -> List[str]:
    """The files a branch needs from a checkpoint. Raises FileNotFoundError naming what is missing."""
    ckpt = Path(ckpt)
    weights = [w for w in WEIGHTS if (ckpt / w).is_file()]
    if len(weights) != 1:
        raise FileNotFoundError(f"{ckpt}: {len(weights)} weights files of {list(WEIGHTS)}")
    missing = [f for f in STATE_FILES if not (ckpt / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{ckpt}: missing {missing}: a branch resumes the optimizer, the scheduler and the RNG")
    return weights + list(STATE_FILES)


def lr_schedule(sched_type, sched_kwargs: Mapping, lr: float, warmup: int, max_steps: int):
    """The LR multiplier function HF's Trainer builds for these arguments."""
    import torch
    from transformers import get_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=float(lr))
    s = get_scheduler(str(getattr(sched_type, "value", sched_type)), opt, num_warmup_steps=int(warmup),
                      num_training_steps=int(max_steps), scheduler_specific_kwargs=dict(sched_kwargs or {}))
    lam = s.lr_lambdas[0]
    return lambda step: float(lr) * float(lam(int(step)))


def source_schedule(ckpt: Path):
    """(lr function, record) of the run that wrote `ckpt`, from its training_args.bin."""
    import torch
    a = torch.load(Path(ckpt) / ARGS, weights_only=False)
    warm = int(a.get_warmup_steps(int(a.max_steps)))
    rec = {"lr_scheduler_type": str(getattr(a.lr_scheduler_type, "value", a.lr_scheduler_type)),
           "lr_scheduler_kwargs": dict(a.lr_scheduler_kwargs or {}), "learning_rate": float(a.learning_rate),
           "warmup_steps": warm, "max_steps": int(a.max_steps)}
    return lr_schedule(a.lr_scheduler_type, a.lr_scheduler_kwargs, a.learning_rate, warm, a.max_steps), rec


def config_schedule(cfg):
    """(lr function, record) of a run config, as pretrain.py hands it to TrainingArguments."""
    from omegaconf import OmegaConf
    kw = cfg.get("lr_scheduler_kwargs", None)
    kw = OmegaConf.to_container(kw, resolve=True) if OmegaConf.is_config(kw) else dict(kw or {})
    rec = {"lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine_with_min_lr")), "lr_scheduler_kwargs": kw,
           "learning_rate": float(cfg.learning_rate), "warmup_steps": int(cfg.num_warmup_steps),
           "max_steps": int(cfg.num_train_steps)}
    return lr_schedule(rec["lr_scheduler_type"], kw, rec["learning_rate"], rec["warmup_steps"], rec["max_steps"]), rec


def check_lr(ckpt: Path, cfg, step: int) -> Dict:
    """The branch's LR at the source step must equal the source's exactly. Raises RuntimeError."""
    f_src, r_src = source_schedule(ckpt)
    f_new, r_new = config_schedule(cfg)
    a, b = f_src(step), f_new(step)
    if a != b:
        raise RuntimeError(f"the branch's learning rate at step {step} is {b!r}, the source's {a!r}: the schedule does "
                           f"not continue (source {r_src}, branch {r_new})")
    return {"step": int(step), "lr": a, "source": r_src, "branch": r_new,
            "schedule_equal": r_src == r_new}


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        out.update(_flat(v, key) if isinstance(v, dict) else {key: v})
    return out


def data_changes(a: Mapping, b: Mapping) -> List[str]:
    fa, fb = _flat(a), _flat(b)
    gone = object()
    return [f"{k}: {fa.get(k, '<absent>')!r} -> {fb.get(k, '<absent>')!r}"
            for k in sorted(set(fa) | set(fb)) if fa.get(k, gone) != fb.get(k, gone)]


def make_branch(source: Path, run_dir: Path, cfg, settings: Mapping, init_identity: Optional[Mapping] = None) -> Dict:
    """Make the branch directory (module docstring). `settings`: the branch config's data settings (the record its
    dataset writes); `init_identity`: the branch config's pretrain_init record identity, if it has the block."""
    source, run_dir = Path(source).resolve(), Path(run_dir)
    step = checkpoint_step(source)
    files = checkpoint_files(source)
    st = json.loads((source / STATE).read_text())
    if int(st.get("global_step", -1)) != step:
        raise RuntimeError(f"{source / STATE}: global_step {st.get('global_step')}, not {step}")
    src_run = source.parent
    for rec in (DATA_RECORD, INIT_RECORD):
        if not (src_run / rec).is_file():
            raise FileNotFoundError(f"{src_run / rec} missing: a branch needs the source run's records")
    src_data = json.loads((src_run / DATA_RECORD).read_text())
    src_init = json.loads((src_run / INIT_RECORD).read_text())
    if init_identity is not None:
        bad = {k: (src_init.get(k), v) for k, v in init_identity.items() if src_init.get(k) != v}
        if bad:
            raise RuntimeError(f"the branch config's pretrain_init is not the source run's: {bad}")
    vocab = int(cfg.model_config.vocab_size)
    src_cfg = json.loads((source / "config.json").read_text()) if (source / "config.json").is_file() else {}
    if src_cfg and int(src_cfg.get("vocab_size", -1)) != vocab:
        raise RuntimeError(f"the source model has {src_cfg.get('vocab_size')} ids, the branch config {vocab}")
    lr = check_lr(source, cfg, step)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} exists and is not empty: a branch starts a new run directory")
    hashes = {f: sha256(source / f) for f in files}
    dst = run_dir / source.name
    dst.mkdir(parents=True)
    for f in files:
        shutil.copy2(source / f, dst / f)
        if sha256(dst / f) != hashes[f]:
            raise RuntimeError(f"{dst / f}: the copy does not hash to the source's")
    for extra in ("config.json", "generation_config.json"):
        if (source / extra).is_file():
            shutil.copy2(source / extra, dst / extra)
    cadence = {k: int(cfg.get(c)) for k, c in CADENCE.items()}
    st_new = dict(st)
    st_new.update(cadence)
    (dst / STATE).write_text(json.dumps(st_new, indent=2, sort_keys=True) + "\n")
    shutil.copy2(src_run / INIT_RECORD, run_dir / INIT_RECORD)
    (run_dir / DATA_RECORD).write_text(json.dumps(settings, indent=2))
    doc = {"tool": "eo/train/branch.py", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "source_run": str(src_run), "source_checkpoint": source.name, "step": step,
           "files_sha256": hashes, "trainer_state_patched": {k: [st.get(k), v] for k, v in cadence.items()},
           "trainer_state_sha256": sha256(dst / STATE), "lr": lr,
           "source_data": src_data, "data": json.loads(json.dumps(settings)),
           "data_changes": data_changes(src_data, settings)}
    (run_dir / BRANCH).write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def check_resume(run_dir: Path, settings: Mapping, resuming: bool) -> Optional[Dict]:
    """Before a resume of `run_dir` under data `settings` (the mixture's builder and preflight). Raises RuntimeError:
      * a checkpoint in a run directory with no data record: a hand-made copy, which would change the data unrecorded;
      * a checkpoint another run wrote (its training_args.bin's output_dir names another directory) in a run directory
        with no branch.json: a hand-made copy beside a hand-written data record;
      * a branch.json whose data is not these settings;
      * a branch about to resume its start checkpoint, which no longer hashes to branch.json (or is another one).
    Returns branch.json, or None for a run that is not a branch."""
    run_dir = Path(run_dir)
    if not resuming:
        return None
    ck = latest_checkpoint(run_dir)
    rec = run_dir / DATA_RECORD
    if ck is not None and not rec.is_file():
        raise RuntimeError(f"{run_dir} holds {ck.name} but no {DATA_RECORD}: a run directory with a copied checkpoint "
                           f"is a branch, and a branch is made with eo/train/branch.py")
    bpath = run_dir / BRANCH
    if not bpath.is_file():
        owner = written_by(ck) if ck is not None else None
        if owner is not None and owner != run_dir.name:
            raise RuntimeError(f"{ck} was written by run {owner!r} (its {ARGS}), not by {run_dir.name!r}, and {run_dir} "
                               f"has no {BRANCH}: a copied checkpoint is a branch, made with eo/train/branch.py")
        return None
    doc = json.loads(bpath.read_text())
    changes = data_changes(doc.get("data") or {}, json.loads(json.dumps(settings)))
    if changes:
        raise RuntimeError(f"{bpath} records other data than this config's: {changes[:6]}")
    if ck is None:
        raise RuntimeError(f"{bpath} names {doc.get('source_checkpoint')}, but {run_dir} holds no checkpoint")
    if checkpoint_step(ck) < int(doc["step"]):
        raise RuntimeError(f"{run_dir}: latest {ck.name} is before the branch's start {doc['step']}")
    if checkpoint_step(ck) == int(doc["step"]):
        if ck.name != doc.get("source_checkpoint"):
            raise RuntimeError(f"{bpath} names {doc.get('source_checkpoint')}, the run resumes {ck.name}")
        for f, h in doc["files_sha256"].items():
            if f == STATE:
                if sha256(ck / STATE) != doc["trainer_state_sha256"]:
                    raise RuntimeError(f"{ck / STATE} is not the trainer state branch.json wrote")
                continue
            if not (ck / f).is_file() or sha256(ck / f) != h:
                raise RuntimeError(f"{ck / f} does not hash to {bpath}'s {h[:12]}: not the branch's start")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, type=Path, help="the stable checkpoint, <run>/checkpoint-<step>")
    ap.add_argument("--config", required=True, help="the branch's overlay under conf/pretrain_vision")
    ap.add_argument("--run-dir", required=True, type=Path, help="the new run directory (absent or empty)")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides for the branch config")
    a = ap.parse_args(argv)
    from eo.data import thread1_mix as TM
    cfg = TM.compose(a.config, a.overrides)
    if cfg.get("dataset") != TM.DATASET:
        raise SystemExit(f"branches are made for the {TM.DATASET} mixture; {a.config} is {cfg.get('dataset')}")
    settings = TM.plan(cfg).settings
    ident = None
    if cfg.get("pretrain_init") is not None:
        from eo.train import clevr_init as CI
        plan = CI.read_block(cfg.pretrain_init)
        ident = CI.record_identity(plan, CI.verify_init(plan, int(cfg.model_config.vocab_size)))
    doc = make_branch(a.source, a.run_dir, cfg, settings, ident)
    print(json.dumps({k: doc[k] for k in ("source_run", "source_checkpoint", "step", "lr", "data_changes")}, indent=2))
    print(f"branch written: {a.run_dir} (launch it as a resume of that directory under {a.config})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
