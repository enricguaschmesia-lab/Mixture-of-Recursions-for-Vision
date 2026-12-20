# eo/train/warm_start.py
"""Paper B intervention 4: continue a RANDOM-router run under a LEARNED router from one of its checkpoints (B1, 2026-11-15).

WHAT IT DOES. The factorial's arms C and D (Paper B plan, B2) are the cell's random-router runs continued from their
checkpoint-990 or -1980 with a learned router: C with the balancing loss, D with the compute target. Enric chose
(2026-11-15) to CONTINUE THE RUN EXACTLY rather than restart its optimizer: Adam's moments, the LR schedule and the
data order carry on, so C differs from A (the learned router from step 0) only in its routing history. And the PLAIN
gate from the switch (smoked first), and the v1 vocabulary like arm A (worklog §5).

A random-router checkpoint has no `mor_router` (the MoR layer builds it only when rand_router is false), so this writes
a COPY of the checkpoint into a new run directory that a learned-router run resumes from (`train_eo.sh --resume`):

  pytorch_model.bin   the source's tensors, every one bit for bit, plus the learned model's fresh router (its own
                      seeded init); the key sets must be exactly source + router
  optimizer.pt        the source's Adam state remapped BY PARAMETER NAME into the learned model's param groups
                      (MoRTrainer.create_optimizer's grouping: decay, no decay); the router's parameters get no state,
                      so torch's Adam initialises them (zero moments, step 0) at their first step
  scheduler.pt, scaler.pt, rng_state.pth, trainer_state.json, training_args.bin, config.json   copied as they are
  compute_target.json the controller's start (eo/train/compute_target.py), when the target config is the compute target
  warm_start.json     what was done and checked, with the source files' SHA-256

REFUSED: a source that is not a random-router MoR checkpoint, or is missing a resume file; target and source configs
that differ in anything but `mor.rand_router` (and, for the compute target, its balancing mode and block; and
`mor.token.row_index: batch`, router-dense's forward fix, which holds no tensor; for router-dense's arm, the gate to
`one`, its `mor.token.dense` block and the honest exits' `mor.token.honest`, DENSE_DIFF and HONEST_DIFF); a key or shape that does not line up;
an existing destination.

THE MIXTURE (Paper C, 16 Dec, point 1: the warm-up rerun in the mixture cell, arms eo_mor_mx/wu_mx(_s43)). A run on
Thread 1's mixture (dataset thread1_mix) resumes only a run directory that holds its data record, and a copied
checkpoint only as a BRANCH (eo/train/branch.py's check_resume). So for such a target the copy is also made a branch:
  temporal_data.json  the target's data settings, composed with the launch's site overrides (--override), which must
                      equal the source run's record in everything but the site paths (the replay record's path and the
                      tasks' data roots): same schedule, tasks, replay settings and seed, so the data order continues
  branch.json         eo/train/branch.py's record, with the SHA-256 of the WARM files (the resume checks them), the LR
                      check (the target's schedule at the source step equals the source's, from its training_args.bin)
                      and the warm-start record; the trainer state's cadence must already equal the target config's
All of it is checked before anything is written.

Checks with controls: gate W35 in eo/scripts/verify_phase3.py. Runs in `.venv` (torch, the MoR model).

    .venv/bin/python -m eo.train.warm_start --source <run>/checkpoint-1980 \\
        --source-config eo_terramesh/arm_a10crb3trnc_random --target-config eo_terramesh/arm_a10cb3trnc_mor \\
        --dest <runs>/phase3/<new run id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO = Path(__file__).resolve().parents[2]
ROUTER = "mor_router"
#: Files a resume needs, copied as they are (pytorch_model.bin and optimizer.pt are rewritten).
COPIED = ("scheduler.pt", "scaler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin", "config.json",
          "generation_config.json")
REQUIRED = ("pytorch_model.bin", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
#: The keys a target config may change against its source: the router, and the compute target's own.
ALLOWED_DIFF = {"mor.rand_router"}
#: router-dense's fix of upstream's packed-row indexing (2026-12-15): a forward key with no tensor, allowed when the target
#: sets it to 'batch' (Paper C 16 Dec point 1: every new learned-router run in the mixture cell runs with it).
ROW_DIFF = "mor.token.row_index"
#: the data record's keys that may name a site's paths (thread1_mix's record keeps the launch's roots): the replay
#: record's path, and the tasks' override lists, whose entries setting a data root (SITE_ROOTS) are the site's; every
#: other entry of those lists must still be equal.
SITE_DATA = re.compile(r"^(thread1\.replay\.record|(thread1\.)?tasks\.[A-Za-z0-9_]+\.overrides)$")
SITE_ROOTS = ("ben.root=", "ben.dihedral=", "seg.root=")


def _site_free(v):
    return [x for x in v if not str(x).startswith(SITE_ROOTS)] if isinstance(v, list) else v


def site_only_changes(a: Dict, b: Dict) -> Tuple[List[str], List[str]]:
    """(site, other): the keys where data records a and b differ, split into the site's paths and the rest."""
    from eo.train import branch as BR
    fa, fb = BR._flat(a), BR._flat(b)
    site, other = [], []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, "<absent>"), fb.get(k, "<absent>")
        if va == vb:
            continue
        ok = (SITE_DATA.match(k) is not None and (k.endswith("replay.record") or _site_free(va) == _site_free(vb)))
        (site if ok else other).append(f"{k}: {va!r} -> {vb!r}")
    return site, other
COMPUTE_DIFF = {"mor.token.balancing", "mor.token.compute.target", "mor.token.compute.gain",
                "mor.token.compute.proportional", "mor.token.compute.price_init",
                "mor.token.compute.measure", "mor.token.compute.deadband",     # these two since 2026-11-16 (B1 Step 6)
                "mor.token.compute.confidence"}                                  # since 2026-11-17 (B1 Step 7b)
#: router-dense's arm and the honest exits (Paper C plan 6.1.4, 2026-12-20): a target whose `mor.token.dense` block is set
#: may also change the gate to `one` and set the dense block; one whose `mor.token.honest` block is set, that block too.
DENSE_DIFF = {"mor.token.gating", "mor.token.dense.rate", "mor.token.dense.seed", "mor.token.dense.coeff"}
HONEST_DIFF = {"mor.token.honest.rate", "mor.token.honest.seed", "mor.token.honest.until"}
RECORD = "warm_start.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def compose(name: str, overrides=()):
    from hydra import compose as _c, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return _c(config_name=name, overrides=list(overrides))


def _flat(cfg, prefix=""):
    from omegaconf import OmegaConf
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=False)
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def config_diff(a, b) -> set:
    fa, fb = _flat(a), _flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


def check_configs(src_cfg, tgt_cfg) -> Dict:
    """The target continues the source: same everything but the router (and the compute target's own keys)."""
    from eo.train import compute_target as CT
    diff = config_diff(src_cfg, tgt_cfg)
    allowed = ALLOWED_DIFF | (COMPUTE_DIFF if CT.read_block(tgt_cfg) is not None else set())
    if tgt_cfg.mor.token.get("dense") is not None:
        from eo.routing import dense_exits as DE
        DE.read_block(tgt_cfg)          # raises unless gating one, compute, row_index batch, a learned router
        if str(tgt_cfg.mor.token.get("gating", "weighted")) != "one":
            raise ValueError("mor.token.dense: a warm start may set the gate to 'one' only")
        allowed = allowed | DENSE_DIFF
        if tgt_cfg.mor.token.get("honest") is not None:
            from eo.routing import honest_exits as HE
            HE.read_block(tgt_cfg)
            allowed = allowed | HONEST_DIFF
    if ROW_DIFF in diff:
        if str(tgt_cfg.mor.token.get("row_index", "packed")) != "batch":
            raise ValueError(f"{ROW_DIFF}: a warm start may set it to 'batch' only, not "
                             f"{tgt_cfg.mor.token.get('row_index')!r}")
        allowed = allowed | {ROW_DIFF}
    if not src_cfg.mor.rand_router or tgt_cfg.mor.rand_router:
        raise ValueError("the source config must be a random router and the target a learned one "
                         f"(rand_router {src_cfg.mor.rand_router} -> {tgt_cfg.mor.rand_router})")
    if not diff <= allowed or "mor.rand_router" not in diff:
        raise ValueError(f"the configs differ in {sorted(diff - allowed)} beyond the router "
                         f"(allowed: {sorted(allowed)}); a warm start must continue the same run")
    return {"diff": sorted(diff)}


def build(cfg_name: str, seed: int):
    """The model as pretrain.py builds it, on CPU in fp32 (eo.generate.conditional.build_model), seeded."""
    from eo.generate import conditional as G
    torch.manual_seed(seed)
    model, cfg = G.build_model(cfg_name, None, device="cpu")
    return model, cfg


def param_groups(model) -> List[List[str]]:
    """MoRTrainer.create_optimizer's two groups, as parameter names in named_parameters order."""
    from transformers import Trainer
    decay = set(Trainer.get_decay_parameter_names(None, model))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "mlp_router" not in n]
    return [[n for n, _ in named if n in decay], [n for n, _ in named if n not in decay]]


def remap_optimizer(src_opt: Dict, src_groups: List[List[str]], tgt_groups: List[List[str]],
                    tgt_shapes: Dict[str, torch.Size]) -> Tuple[Dict, Dict]:
    """The source optimizer's state dict re-indexed into the target's groups by name; router names get no state."""
    if len(src_opt["param_groups"]) != len(src_groups) or len(tgt_groups) != len(src_groups):
        raise RuntimeError(f"param groups: optimizer {len(src_opt['param_groups'])}, source {len(src_groups)}, "
                           f"target {len(tgt_groups)}")
    src_index, i = {}, 0
    for g, names in zip(src_opt["param_groups"], src_groups):
        if len(g["params"]) != len(names):
            raise RuntimeError(f"a source param group holds {len(g['params'])} tensors, the model's {len(names)}")
        for idx, n in zip(g["params"], names):
            src_index[n] = idx
            i += 1
    new_state, new_groups, j, added = {}, [], 0, []
    for g, names in zip(src_opt["param_groups"], tgt_groups):
        ng = {k: v for k, v in g.items() if k != "params"}
        ng["params"] = []
        for n in names:
            ng["params"].append(j)
            if n in src_index:
                st = src_opt["state"].get(src_index[n])
                if st is not None:
                    for k, v in st.items():
                        if torch.is_tensor(v) and v.dim() > 0 and v.shape != tgt_shapes[n]:
                            raise RuntimeError(f"{n}: optimizer {k} {tuple(v.shape)} against the model's "
                                               f"{tuple(tgt_shapes[n])}")
                    new_state[j] = st
            elif ROUTER in n:
                added.append(n)
            else:
                raise RuntimeError(f"{n} is in the target's optimizer groups but not the source's, and is not the router")
            j += 1
        new_groups.append(ng)
    missing = sorted(set(src_index) - {n for g in tgt_groups for n in g})
    if missing:
        raise RuntimeError(f"source parameters with no place in the target: {missing[:5]}")
    return {"state": new_state, "param_groups": new_groups}, {"router_params_without_state": added,
                                                              "tensors_with_state": len(new_state),
                                                              "tensors": j}


def is_mixture(cfg) -> bool:
    return str(cfg.get("dataset", "")) == "thread1_mix"


def mixture_precheck(source: Path, tgt_cfg, source_record: Path = None) -> Dict:
    """The mixture's checks, before anything is written (module docstring, THE MIXTURE). Raises RuntimeError."""
    from eo.data import thread1_mix as TM
    from eo.train import branch as BR
    step = BR.checkpoint_step(source)
    rec_path = Path(source_record) if source_record is not None else source.parent / BR.DATA_RECORD
    if not rec_path.is_file():
        raise RuntimeError(f"{rec_path} missing: the source run's data record (temporal_data.json) is needed")
    src_data = json.loads(rec_path.read_text())
    settings = json.loads(json.dumps(TM.plan(tgt_cfg).settings))
    changes = BR.data_changes(src_data, settings)
    site, other = site_only_changes(src_data, settings)
    if other:
        raise RuntimeError(f"the target's data settings differ from the source run's record beyond the site paths: "
                           f"{other[:6]}")
    lr = BR.check_lr(source, tgt_cfg, step)
    st = json.loads((source / BR.STATE).read_text())
    if int(st.get("global_step", -1)) != step:
        raise RuntimeError(f"{source / BR.STATE}: global_step {st.get('global_step')}, not {step}")
    cad = {k: [st.get(k), int(tgt_cfg.get(k))] for k in BR.CADENCE}
    bad = {k: v for k, v in cad.items() if v[0] is None or int(v[0]) != v[1]}
    if bad:
        raise RuntimeError(f"the source's trainer_state cadence differs from the target config's {bad}: HF would take "
                           f"the source's on the resume")
    init = None
    if (source.parent / BR.INIT_RECORD).is_file():
        init = source.parent / BR.INIT_RECORD
    elif tgt_cfg.get("pretrain_init") is not None:
        raise RuntimeError(f"the target names a pretrain_init but {source.parent} has no {BR.INIT_RECORD}")
    return {"step": step, "settings": settings, "source_data": src_data, "source_record": str(rec_path),
            "source_record_sha256": sha256(rec_path), "data_changes": changes, "site_changes": site, "lr": lr,
            "cadence": cad, "init_record": None if init is None else str(init)}


def mixture_write(source: Path, dest: Path, ck_dest: Path, pre: Dict, warm: Dict) -> Dict:
    """Make the warm copy a branch the mixture's resume accepts: temporal_data.json and branch.json (hashing the warm
    files), and the source's pretrain_init.json if it has one."""
    from eo.train import branch as BR
    (dest / BR.DATA_RECORD).write_text(json.dumps(pre["settings"], indent=2))
    if pre["init_record"] is not None:
        shutil.copy2(pre["init_record"], dest / BR.INIT_RECORD)
    files = BR.checkpoint_files(ck_dest)
    doc = {"tool": "eo/train/warm_start.py (a warm start is a branch: eo/train/branch.py's record)",
           "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "source_run": str(source.parent),
           "source_checkpoint": source.name, "step": pre["step"],
           "files_sha256": {f: sha256(ck_dest / f) for f in files},
           "trainer_state_patched": {}, "trainer_state_sha256": sha256(ck_dest / BR.STATE), "lr": pre["lr"],
           "cadence_equal": pre["cadence"], "source_data": pre["source_data"],
           "source_data_record": pre["source_record"], "source_data_sha256": pre["source_record_sha256"],
           "data": pre["settings"], "data_changes": pre["data_changes"], "site_changes_only": True,
           "warm_start": {k: v for k, v in warm.items() if k != "router_keys"}}
    (dest / BR.BRANCH).write_text(json.dumps(doc, indent=2) + "\n")
    return {"branch": str(dest / BR.BRANCH), "data_record": str(dest / BR.DATA_RECORD),
            "site_changes": pre["site_changes"], "lr": pre["lr"]}


def make_copy(source: Path, source_config: str, target_config: str, dest: Path, router_seed: int = None,
              overrides=(), source_record: Path = None) -> Dict:
    """Write the warm copy (see the module docstring). Returns the record also written to warm_start.json.
    `overrides`: the launch's own overrides (site roots, the replay record), composed into both configs."""
    from eo.train import compute_target as CT
    source, dest = Path(source), Path(dest)
    missing = [f for f in REQUIRED if not (source / f).is_file()]
    if missing:
        raise RuntimeError(f"{source} is missing {missing}: not a resumable checkpoint")
    ck_dest = dest / source.name
    if ck_dest.exists():
        raise RuntimeError(f"{ck_dest} exists: a warm copy is written once, never over another")
    src_cfg, tgt_cfg = compose(source_config, overrides), compose(target_config, overrides)
    diff = check_configs(src_cfg, tgt_cfg)
    pre = mixture_precheck(source, tgt_cfg, source_record) if is_mixture(tgt_cfg) else None
    seed = int(tgt_cfg.seed) if router_seed is None else int(router_seed)
    state = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if any(ROUTER in k for k in state) or not any(".block_list." in k for k in state):
        raise RuntimeError(f"{source}/pytorch_model.bin is not a random-router MoR checkpoint "
                           f"(mor_router present: {any(ROUTER in k for k in state)})")
    src_model, _ = build(source_config, seed)
    tgt_model, _ = build(target_config, seed)
    src_keys, tgt_sd = set(src_model.state_dict()), tgt_model.state_dict()
    router_keys = sorted(k for k in tgt_sd if ROUTER in k)
    if set(state) != src_keys:
        raise RuntimeError(f"the checkpoint's keys are not the source config's model: "
                           f"{sorted(set(state) ^ src_keys)[:5]}")
    if set(tgt_sd) != src_keys | set(router_keys) or not router_keys:
        raise RuntimeError(f"the target model is not the source plus a router: {sorted(set(tgt_sd) ^ src_keys)[:6]}")
    bad = [k for k in state if state[k].shape != tgt_sd[k].shape]
    if bad:
        raise RuntimeError(f"shapes differ: {bad[:5]}")
    new_sd = {k: state[k] for k in state}
    new_sd.update({k: tgt_sd[k].detach().clone() for k in router_keys})
    # strict load into the target proves the key set and shapes; the value check proves the values arrived
    tgt_model.load_state_dict(new_sd, strict=True)
    sd2 = tgt_model.state_dict()
    off = [k for k in state if not torch.equal(sd2[k], state[k])]
    if off:
        raise RuntimeError(f"{len(off)} source tensors changed on the way in, e.g. {off[0]}")
    src_opt = torch.load(source / "optimizer.pt", map_location="cpu", weights_only=True)
    new_opt, opt_rep = remap_optimizer(src_opt, param_groups(src_model), param_groups(tgt_model),
                                       {n: p.shape for n, p in tgt_model.named_parameters()})
    # the learned model's optimizer must take the remapped state, as HF will on the resume
    from torch.optim import AdamW
    groups = [{"params": [dict(tgt_model.named_parameters())[n] for n in names]} for names in param_groups(tgt_model)]
    AdamW(groups, lr=1e-3).load_state_dict(new_opt)

    ck_dest.mkdir(parents=True)
    torch.save(new_sd, ck_dest / "pytorch_model.bin")
    torch.save(new_opt, ck_dest / "optimizer.pt")
    for f in COPIED:
        if (source / f).is_file():
            shutil.copy2(source / f, ck_dest / f)
    step = CT.checkpoint_step(ck_dest)
    blk = CT.read_block(tgt_cfg)
    if blk is not None:
        CT.write_state(ck_dest, blk, CT.initial_state(blk), step,
                       origin=f"warm start from {source} (a random-router checkpoint)")
    rec = {"source": str(source), "source_config": source_config, "target_config": target_config,
           "global_step": step, "config_diff": diff["diff"], "router_seed": seed, "router_keys": router_keys,
           "router_params": int(sum(tgt_sd[k].numel() for k in router_keys)),
           "source_tensors_identical": len(state), "optimizer": opt_rep,
           "compute_target": blk, "gate": "plain (the learned router's own probability), Enric 2026-11-15",
           "source_sha256": {f: sha256(source / f) for f in ("pytorch_model.bin", "optimizer.pt")},
           "dest_sha256": {f: sha256(ck_dest / f) for f in ("pytorch_model.bin", "optimizer.pt")},
           "overrides": list(overrides)}
    (dest / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    if pre is not None:
        # the mixture: warm_start.json stays out of the checkpoint, whose files branch.json hashes
        rec["mixture"] = mixture_write(source, dest, ck_dest, pre, rec)
        (dest / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    else:
        (ck_dest / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True, help="a random-router run's checkpoint-<s> (full: optimizer etc.)")
    ap.add_argument("--source-config", required=True, help="its arm config, e.g. eo_terramesh/arm_a10crb3trnc_random")
    ap.add_argument("--target-config", required=True, help="the learned arm, e.g. eo_terramesh/arm_a10cb3trnc_mor")
    ap.add_argument("--dest", type=Path, required=True, help="the new run directory (MOR_SAVE_DIR/pretrain/phase3/<id>)")
    ap.add_argument("--router-seed", type=int, default=None, help="the fresh router's init seed (default: the target's seed)")
    ap.add_argument("--override", action="append", default=[],
                    help="a launch override composed into both configs (site roots, the replay record); repeatable")
    ap.add_argument("--source-data-record", type=Path, default=None,
                    help="the source run's temporal_data.json (default: beside the source checkpoint)")
    a = ap.parse_args(argv)
    rec = make_copy(a.source, a.source_config, a.target_config, a.dest, a.router_seed, a.override,
                    a.source_data_record)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("router_keys",)}, indent=1))
    print(f"wrote {a.dest / a.source.name}; resume with: train_eo.sh --resume --run-id {a.dest.name} "
          f"--config {a.target_config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
