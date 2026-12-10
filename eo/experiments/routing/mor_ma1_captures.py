"""M-A1: the learned routers of the MoR task mixture, captured over training (10 Dec 2026).

One unit per process (a hang costs one unit); a finished unit is skipped. The code under test is the frozen tree the runs
trained with and Read-1 read with (PROBE_TREE, tree_mxg), never the live checkout. `.venv`, one visible card.

  e1      the router alone (eo/routing/telemetry.capture_router) on E1's 4,416 held-out val_clean nc rows:
          router.npz = logits [rows, L-1, 3] float32, depth (1-3), input_mod, label_mod
  states  the state entering the shared block (after layer 0, what the router reads) on E1's first 256 rows (Q1's):
          states.npz = router_in float16, input_ids, modality_ids, position_ids, attention_mask
          Learned routers: the router's own input is checked equal to it. R42 has no router; its state is the same tensor.
  tasks   the router alone on Read-1's nine evaluation sets, in their own micro-batches:
          tasks_<set>.npz = per position, flattened over micro-batches (shapes in `shapes`): depth, logits, cls (the
          label-frame class of mx_classes), input_ids, modality_ids, valid; tasks_<set>.json = depth counts per class
  gate-e1     the capture at 3300 equals Read-1's stored arrays exactly (depth, input_mod, label_mod), same card and
              precision; control: 1980 has the same modality arrays and other depths. Exit 1 on failure
  gate-tasks  the depth counts per class at 3300, fp16, equal Read-1's on every set; control: 1980's differ
  gate-random R42's and R43's full passes at 990 and 1980 give 3300's depths exactly; control: A42's do not

Rules and gates: fixed in the step plan before any capture.
Outputs: /data/enric/reports/paper_c/mor_meeting/captures/<run>/checkpoint-<N>/<precision>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
sys.path.insert(0, TREE)
sys.path.insert(0, TREE + "/eo/scripts")
os.chdir(TREE)

import numpy as np  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
RUNS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx"),
        "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43"),
        "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx")}
ROWS_CONFIG = "eo_terramesh/arm_b10ctrxnc_vanilla"
SETS = ("single", "temporal", "temporal_S2L2A", "temporal_S1GRD", "temporal_S2L2A_S1GRD", "ben", "pastis", "cloudsen12",
        "kurosiwo")
CARD = {"fp32": "GTX TITAN X", "fp16": "TITAN V"}
N_STATE_ROWS = 256


def unit_dir(run, ckpt, prec):
    return OUT / run / f"checkpoint-{ckpt}" / prec


def save(path: Path, meta, **arrays):
    """Arrays, then the meta file that marks the unit done; both by rename, so a killed unit leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    t = path.with_suffix(".json.part")
    t.write_text(json.dumps(meta) + "\n")
    t.rename(path.with_suffix(".json"))


def setup(a):
    import torch
    from eo.scripts.eval_forgetting import build_temporal
    assert torch.cuda.device_count() == 1, "one visible card"
    card = torch.cuda.get_device_name(0)
    assert CARD[a.prec] in card, f"{a.prec} belongs on {CARD[a.prec]}, this is {card}"
    run_dir, conf = RUNS[a.run]
    torch.manual_seed(42)
    model, _, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{a.ckpt}"))
    meta = {"run": a.run, "run_dir": str(run_dir), "ckpt": a.ckpt, "precision": a.prec, "card": card,
            "config": conf, "loaded": str(loaded), "tree": TREE, "torch": torch.__version__}
    return torch, model, meta, {"fp32": None, "fp16": torch.float16}[a.prec]


def e1_loader(model):
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    _, cfg = G.build_model(ROWS_CONFIG, None, device="cpu")
    ds, loader = TF.eval_loader(cfg, num_workers=int(cfg.dataloader_num_workers))
    TF.check_layout(model, ds)
    return ds, loader


def cmd_e1(a):
    path = unit_dir(a.run, a.ckpt, a.prec) / "router.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    t0 = time.time()
    _, model, meta, dtype = setup(a)
    from eo.routing.telemetry import capture_router
    ds, loader = e1_loader(model)
    cap = capture_router(model, loader, dtype=dtype)
    assert cap["depth"].shape[0] == len(ds) == 4416, cap["depth"].shape
    assert np.isfinite(cap["logits"]).all(), "non-finite router logits"
    img = cap["input_mod"] > 0
    meta |= {"rows": len(ds), "seconds": round(time.time() - t0),
             "image_depth_shares": [float((cap["depth"][img] == d).mean()) for d in (1, 2, 3)]}
    save(path, meta, **cap)
    print(a.run, a.ckpt, a.prec, meta["image_depth_shares"], meta["seconds"], "s", flush=True)


def cmd_states(a):
    path = unit_dir(a.run, a.ckpt, a.prec) / "states.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    torch, model, meta, dtype = setup(a)
    from eo.eval import teacher_forced as TF
    layer = TF.find_mor_layers(model)[0]
    got, checked = {}, 0
    handles = [layer.register_forward_pre_hook(lambda _m, inp: got.__setitem__("x", inp[0].detach()))]
    learned = hasattr(layer, "mor_router")
    if learned:
        temp = float(layer.cfg.mor.temp)
        handles.append(layer.mor_router.register_forward_hook(lambda _m, inp, _o: got.__setitem__("r", inp[0].detach())))
    _, loader = e1_loader(model)
    rows = {k: [] for k in ("router_in", "input_ids", "modality_ids", "position_ids", "attention_mask")}
    n = 0
    with torch.no_grad():
        for batch in loader:
            got.clear()
            inputs = {k: batch[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}
            with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
                model(**inputs)
            if learned:
                assert torch.equal(got["r"], got["x"] / temp), "the router reads something other than the block's input"
                checked += 1
            rows["router_in"].append(got["x"].float().cpu().numpy().astype(np.float16))
            for k in ("input_ids", "modality_ids", "position_ids", "attention_mask"):
                rows[k].append(batch[k].numpy().astype(np.int32))
            n += len(batch["input_ids"])
            if n >= N_STATE_ROWS:
                break
    for h in handles:
        h.remove()
    arrays = {k: np.concatenate(v)[:N_STATE_ROWS] for k, v in rows.items()}
    assert np.isfinite(arrays["router_in"]).all(), "float16 storage overflowed"
    save(path, meta | {"rows": N_STATE_ROWS, "batches_checked_equal_to_router_input": checked}, **arrays)
    print(a.run, a.ckpt, a.prec, "states", arrays["router_in"].shape, "checked", checked, flush=True)


def cmd_tasks(a):
    out = unit_dir(a.run, a.ckpt, a.prec)
    todo = [s for s in SETS if not (out / f"tasks_{s}.json").exists()]
    if not todo:
        return print("skip tasks", out)
    torch, model, meta, dtype = setup(a)
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    from eo.routing.telemetry import capture_router
    from verify_mor_mx_eval import compose_cfg
    sets = TM.build_eval(compose_cfg(RUNS[a.run][1], ["thread1.replay.record=null"]))
    key = MX.MixKey(int(model.config.vocab_size))
    for s in todo:
        t0 = time.time()
        ds, acc, shapes = sets[s], {k: [] for k in ("depth", "logits", "cls", "input_ids", "modality_ids", "valid")}, []
        counts = np.zeros((len(MX.CLASSES), 3), dtype=np.int64)
        for i in range(len(ds)):
            mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
            cap = capture_router(model, [mb], dtype=dtype)
            cls = key.position_class(mb["input_ids"], mb["modality_ids"], mb["attention_mask"])[:, :-1].numpy()
            valid = mb["labels"][:, 1:].ne(-100).numpy()
            for d in (1, 2, 3):
                counts[:, d - 1] += np.bincount(cls[valid & (cap["depth"] == d)], minlength=len(MX.CLASSES))
            shapes.append(cls.shape)
            for k, v in (("depth", cap["depth"]), ("cls", cls.astype(np.int8)), ("valid", valid),
                         ("input_ids", mb["input_ids"][:, :-1].numpy().astype(np.int32)),
                         ("modality_ids", mb["modality_ids"][:, :-1].numpy().astype(np.int8))):
                acc[k].append(v.ravel())
            acc["logits"].append(cap["logits"].reshape(-1, 3))
        arrays = {k: np.concatenate(v) for k, v in acc.items()}
        save(out / f"tasks_{s}.npz", meta | {"set": s, "n_microbatches": len(ds), "seconds": round(time.time() - t0),
             "classes": {MX.CLASSES[c]: counts[c].tolist() for c in range(len(MX.CLASSES)) if counts[c].sum()}},
             shapes=np.array(shapes), **arrays)
        print(a.run, a.ckpt, a.prec, s, len(ds), "micro-batches", round(time.time() - t0), "s", flush=True)


def finish(name, checks):
    """Print every check, write the record, exit 1 if one failed."""
    ok = all(c["pass"] for c in checks)
    for c in checks:
        print("PASS" if c["pass"] else "FAIL", c)
    (OUT / "gates").mkdir(parents=True, exist_ok=True)
    (OUT / "gates" / f"{name}.json").write_text(
        json.dumps({"time": time.strftime("%F %T"), "pass": ok, "checks": checks}, indent=1) + "\n")
    print(name, "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


def cmd_gate_e1(a):
    ref = np.load(READ1 / f"e1_{a.prec}" / f"e1_{a.run}" / "checkpoint-3300" / "tokens_router.npz")
    checks = []
    for ckpt in (3300, 1980):
        cap = np.load(unit_dir(a.run, ckpt, a.prec) / "router.npz")
        same = {k: bool(np.array_equal(cap[k], ref[k])) for k in ("depth", "input_mod", "label_mod")}
        ndiff = int((cap["depth"] != ref["depth"]).sum()) if cap["depth"].shape == ref["depth"].shape else -1
        want = {"depth": ckpt == 3300, "input_mod": True, "label_mod": True}
        checks.append({"ckpt": ckpt, "role": "gate" if ckpt == 3300 else "control", "equal": same,
                       "positions_with_other_depth": ndiff, "of": int(ref["depth"].size),
                       "pass": same == want and ndiff >= 0})
    finish(f"e1_{a.run}_{a.prec}", checks)


def cmd_gate_tasks(a):
    checks = []
    for s in SETS:
        ref = json.loads((READ1 / "tasks" / f"{a.run}_c3300_{s}.json").read_text())["classes"]
        ref = {c: v["depth"] for c, v in ref.items()}
        for ckpt in (3300, 1980):
            got = json.loads((unit_dir(a.run, ckpt, "fp16") / f"tasks_{s}.json").read_text())["classes"]
            n = {c: sum(v) for c, v in got.items()} == {c: sum(v) for c, v in ref.items()}
            checks.append({"set": s, "ckpt": ckpt, "equal": got == ref, "same_token_counts": n})
    gate = [c for c in checks if c["ckpt"] == 3300]
    ctrl = [c for c in checks if c["ckpt"] == 1980]
    for c in gate:
        c["pass"] = c["equal"] and c["same_token_counts"]
    for c in ctrl:      # BEN's labels may sit whole at depth 1 at both saves, so the control is over the sets together
        c["pass"] = c["same_token_counts"]
    checks.append({"control": "1980 differs from Read-1's 3300", "sets_that_differ": sum(not c["equal"] for c in ctrl),
                   "of": len(SETS), "pass": sum(not c["equal"] for c in ctrl) >= len(SETS) - 1})
    finish(f"tasks_{a.run}_fp16", checks)


def cmd_gate_random(a):
    checks = []
    for run in ("R42", "R43", "A42"):
        ref = np.load(READ1 / f"e1_{a.prec}" / f"e1_{run}" / "checkpoint-3300" / "tokens_router.npz")
        for ckpt in (990, 1980):
            z = np.load(OUT / f"full_{a.prec}" / run / f"checkpoint-{ckpt}" / "tokens_router.npz")
            rows = bool(np.array_equal(z["input_mod"], ref["input_mod"]) and np.array_equal(z["label"], ref["label"]))
            eq = bool(np.array_equal(z["depth"], ref["depth"]))
            checks.append({"run": run, "ckpt": ckpt, "same_rows": rows, "depth_equal_to_3300": eq,
                           "pass": rows and eq == run.startswith("R")})
    for run in ("A42", "A43"):      # the full pass and the router-only capture agree at the new saves too
        for ckpt in (990, 1980):
            z = np.load(OUT / f"full_{a.prec}" / run / f"checkpoint-{ckpt}" / "tokens_router.npz")
            eq = bool(np.array_equal(z["depth"], np.load(unit_dir(run, ckpt, a.prec) / "router.npz")["depth"]))
            checks.append({"run": run, "ckpt": ckpt, "full_pass_equals_router_only": eq, "pass": eq})
    finish(f"full_{a.prec}", checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e1", "states", "tasks", "gate-e1", "gate-tasks", "gate-random"])
    ap.add_argument("--run", choices=sorted(RUNS))
    ap.add_argument("--ckpt", type=int)
    ap.add_argument("--prec", choices=sorted(CARD))
    args = ap.parse_args()
    globals()["cmd_" + args.cmd.replace("-", "_")](args)
