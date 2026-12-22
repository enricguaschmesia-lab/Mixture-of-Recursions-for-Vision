"""Gate for the random-router warm-up in the mixture cell (Paper C, the meeting of 16 Dec, point 1; mor-warmup).

A warm copy (eo/train/warm_start.py) of R-mx's checkpoint-990 or -1980 is resumed under arm A's learned router with the
row-index fix (eo_mor_mx/wu_mx, wu_mx_s43). CPU, fp32 builds; every check paired with a control that must fail:

WS1  strict load: the copy's weights are the source's key set plus the router's, every non-router tensor equal to the
     source's bit for bit, the router equal to the target's seeded fresh init, and a strict load into the target model.
     Controls: one source tensor nudged in a copy; warm_start refusing a learned source config, a non-router target
     (u2_mx) and the other seed's target.
WS2  Adam carried: for every non-router parameter (by name, through MoRTrainer's two groups) the copy's state equals the
     source's (exp_avg, exp_avg_sq, step); the router has none; the groups' hyperparameters equal; torch's AdamW over
     the target's groups takes it. Controls: the source's optimizer.pt unmapped; one tensor's state dropped.
WS3  the LR continues: scheduler.pt, scaler.pt, rng_state.pth, trainer_state.json and training_args.bin equal the source's;
     the scheduler state sits at the source step with the source's LR; the target config's schedule equals the source's
     (its training_args.bin) at every step from the switch to 3300; the trainer state's cadence is the config's.
     Controls: learning_rate moved (the step's LR differs); num_decay_steps 331 (equal at the switch, the curve differs);
     scheduler.pt missing.
WS4  row_index batch active: the target's layer reads 'batch' (a_mx 'packed'); under a forced empty row (DepthOverride
     'assign': row 0 at depth 1) the forward flags row_trigger and its logits equal each row run alone; with no empty row
     batch = packed bit for bit and no flag. Control: packed (a_mx, same weights) under the empty row misses.
WS5  the data order continues: the copy is a branch the mixture's resume accepts (eo/train/branch.check_resume with the
     target's own data settings), and the target's mixture serves, at the 16 micro-batches of the first update after
     each switch, exactly the source config's micro-batches. Controls: the other seed's settings and a nudged
     optimizer.pt are refused by check_resume; the other seed's mixture differs at those indices.

The switch smoke (a few updates on a card) is not here: a mixture micro-batch (16,728 tokens) does not fit the
workstation's 12 GB cards (P2, 2026-12-07); it runs on the first assigned card (smoke rule: the warm-up's notes).

    .venv/bin/python eo/scripts/verify_warm_start_mx.py full --out <json>          (four local copies, every check)
HX (Paper C plan 6.1.4, 2026-12-20; `full --arm hx`): the same checks for the honest-exits arm's copies (eo_mor_mx/hx_mx,
hx_mx_s43, a dense router with honest exits) from R's checkpoint-990 only, into gate_hx/; WS4 is not rerun (the row-index
fix is router-dense's RD7, rerun on this tree); WS5's order at 990. Extra controls: warm_start refuses an HX target with
a key outside the allowed ones changed (mor.z_loss), an honest block without the dense block, and the dense block under
the weighted gate.

    python eo/scripts/verify_warm_start_mx.py check --dest <run dir> --source <ckpt> --source-config eo_mor_mx/r_mx \\
        --target-config eo_mor_mx/wu_mx [--override k=v ...]                         (one copy: WS1-WS3, WS5's resume)
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

from eo.train import branch as BR  # noqa: E402
from eo.train import warm_start as WS  # noqa: E402

PH3 = Path("/data/enric/runs/pretrain/phase3")
SRC = {42: PH3 / "mxr_m1_s42_20261208_1133", 43: PH3 / "mxr_m2_s43_20261208_2049"}
SREC = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/src")
CFG = {42: ("eo_mor_mx/r_mx", "eo_mor_mx/wu_mx"), 43: ("eo_mor_mx/r_mx_s43", "eo_mor_mx/wu_mx_s43")}
GATE = Path("/data/enric/runs/pretrain/mor_router_inputs/mor-warmup/gate")
OUT = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/gate.json")
STEPS = (990, 1980)
#: `full --arm hx` (the honest-exits arm, 2026-12-20): its configs, switch and paths
HX = {"CFG": {42: ("eo_mor_mx/r_mx", "eo_mor_mx/hx_mx"), 43: ("eo_mor_mx/r_mx_s43", "eo_mor_mx/hx_mx_s43")},
      "GATE": Path("/data/enric/runs/pretrain/mor_router_inputs/mor-warmup/gate_hx"),
      "OUT": Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hx/gate/ws_hx.json"), "STEPS": (990,)}
ARM = "wu"
OUT_WU = OUT
RESULTS = []
LAST = 3300


def record(name, ok, detail=None, control=False):
    RESULTS.append({"check": name, "ok": bool(ok), "control": control, "detail": detail})
    print(("CONTROL " if control else "") + ("PASS " if ok else "FAIL ") + name, json.dumps(detail, default=str)[:400],
          flush=True)


def expect_fail(name, fn):
    """A control: fn must raise (or return False)."""
    try:
        r = fn()
        ok = r is False
        record(name, ok, {"returned": r}, control=True)
    except Exception as e:
        record(name, True, {"raised": f"{type(e).__name__}: {str(e)[:300]}"}, control=True)


# --------------------------------------------------------------------------- one copy: WS1-WS3, WS5's resume
def ws1(dest: Path, source: Path, tcfg_name: str, seed: int) -> dict:
    ck = dest / source.name
    src = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    new = torch.load(ck / "pytorch_model.bin", map_location="cpu", weights_only=True)
    tgt, _ = WS.build(tcfg_name, seed)
    tsd = tgt.state_dict()
    rkeys = sorted(k for k in tsd if WS.ROUTER in k)
    if not rkeys or set(new) != set(src) | set(rkeys) or any(WS.ROUTER in k for k in src):
        raise AssertionError(f"key sets: copy {len(new)}, source {len(src)}, router {len(rkeys)}")
    off = [k for k in src if not torch.equal(new[k], src[k])]
    if off:
        raise AssertionError(f"{len(off)} source tensors differ in the copy, e.g. {off[0]}")
    fresh = [k for k in rkeys if not torch.equal(new[k], tsd[k])]
    if fresh:
        raise AssertionError(f"router tensors are not the target's seeded init: {fresh}")
    tgt.load_state_dict(new, strict=True)
    return {"tensors": len(new), "source_equal": len(src), "router_keys": rkeys}


def ws2(dest: Path, source: Path, scfg_name: str, tcfg_name: str, seed: int) -> dict:
    ck = dest / source.name
    so = torch.load(source / "optimizer.pt", map_location="cpu", weights_only=True)
    do = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=True)
    sm, _ = WS.build(scfg_name, seed)
    tm, _ = WS.build(tcfg_name, seed)
    sg, tg = WS.param_groups(sm), WS.param_groups(tm)
    sidx = {n: i for i, n in enumerate(n for g in sg for n in g)}
    tidx = {n: i for i, n in enumerate(n for g in tg for n in g)}
    if [len(g["params"]) for g in do["param_groups"]] != [len(g) for g in tg]:
        raise AssertionError("the copy's param groups are not the target's")
    for gs, gd in zip(so["param_groups"], do["param_groups"]):
        hs = {k: v for k, v in gs.items() if k != "params"}
        hd = {k: v for k, v in gd.items() if k != "params"}
        if hs != hd:
            raise AssertionError(f"group hyperparameters differ: {hs} / {hd}")
    n_eq, router = 0, []
    for n, j in tidx.items():
        if WS.ROUTER in n:
            if j in do["state"]:
                raise AssertionError(f"{n} has Adam state in the copy")
            router.append(n)
            continue
        a, b = so["state"].get(sidx[n]), do["state"].get(j)
        if a is None or b is None or set(a) != set(b):
            raise AssertionError(f"{n}: state keys {None if a is None else sorted(a)} / {None if b is None else sorted(b)}")
        for k in a:
            if not torch.equal(torch.as_tensor(a[k]), torch.as_tensor(b[k])):
                raise AssertionError(f"{n}: {k} differs")
        n_eq += 1
    from torch.optim import AdamW
    named = dict(tm.named_parameters())
    AdamW([{"params": [named[n] for n in g]} for g in tg], lr=1e-3).load_state_dict(do)
    steps = sorted({float(torch.as_tensor(s["step"])) for s in do["state"].values()})
    return {"params_with_state_equal": n_eq, "router_without_state": router, "adam_steps": steps}


def ws3(dest: Path, source: Path, tcfg) -> dict:
    ck = dest / source.name
    step = BR.checkpoint_step(source)
    same = {}
    for f in ("scheduler.pt", "scaler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"):
        if not (ck / f).is_file():
            raise AssertionError(f"{ck / f} missing")
        same[f] = WS.sha256(ck / f) == WS.sha256(source / f)
    if not all(same.values()):
        raise AssertionError(f"copied files differ: {same}")
    f_src, r_src = BR.source_schedule(source)
    f_new, r_new = BR.config_schedule(tcfg)
    bad = [s for s in range(step, LAST + 1) if f_src(s) != f_new(s)]
    if bad:
        raise AssertionError(f"the target's schedule differs from the source's at {len(bad)} steps from {bad[0]} "
                             f"({f_new(bad[0])} vs {f_src(bad[0])})")
    lr_pt = BR.check_lr(source, tcfg, step)
    sch = torch.load(ck / "scheduler.pt", map_location="cpu", weights_only=False)
    if int(sch.get("last_epoch", -1)) != step:
        raise AssertionError(f"scheduler.pt last_epoch {sch.get('last_epoch')}, not {step}")
    last = [float(x) for x in sch.get("_last_lr", [])]
    if not last or any(abs(x - f_src(step)) > 1e-12 for x in last):
        raise AssertionError(f"scheduler.pt's last LR {last} is not the source schedule's {f_src(step)} at {step}")
    st = json.loads((ck / "trainer_state.json").read_text())
    cad = {k: (st.get(k), int(tcfg.get(k))) for k in BR.CADENCE}
    if int(st["global_step"]) != step or any(a is None or int(a) != b for a, b in cad.values()):
        raise AssertionError(f"trainer state: global_step {st['global_step']}, cadence {cad}")
    return {"step": step, "lr_at_step": f_src(step), "lr_3300": f_src(LAST), "curve_steps_equal": LAST - step + 1,
            "files_equal": same, "cadence": cad, "point": lr_pt["lr"]}


def ws5_resume(dest: Path, tcfg) -> dict:
    from eo.data import thread1_mix as TM
    settings = json.loads(json.dumps(TM.plan(tcfg).settings))
    doc = BR.check_resume(dest, settings, True)
    if doc is None:
        raise AssertionError(f"{dest} is not a branch (no branch.json)")
    rec = json.loads((dest / BR.DATA_RECORD).read_text())
    if BR.data_changes(rec, settings):
        raise AssertionError("temporal_data.json is not the target's settings")
    return {"branch_step": doc["step"], "source_checkpoint": doc["source_checkpoint"],
            "site_changes": len(json.loads((dest / WS.RECORD).read_text()).get("mixture", {}).get("site_changes", []))}


def ws1_router_seed(dest: Path, want: int) -> dict:
    got = json.loads((dest / WS.RECORD).read_text()).get("router_seed")
    if got != want:
        raise AssertionError(f"warm_start.json's router_seed is {got}, not {want}")
    return {"router_seed": got}


def check_one(dest, source, scfg_name, tcfg_name, overrides=(), tag="", router_seed=None) -> bool:
    """router_seed: the fresh router's draw the copy must hold (default: the target config's seed)."""
    dest, source = Path(dest), Path(source)
    tcfg = WS.compose(tcfg_name, list(overrides))
    seed = int(tcfg.seed) if router_seed is None else int(router_seed)
    ok = True
    for name, fn in ((f"WS1_strict_load{tag}", lambda: ws1(dest, source, tcfg_name, seed)),
                     (f"WS1_router_seed{tag}", lambda: ws1_router_seed(dest, seed)),
                     (f"WS2_adam_carried{tag}", lambda: ws2(dest, source, scfg_name, tcfg_name, seed)),
                     (f"WS3_lr_continues{tag}", lambda: ws3(dest, source, tcfg)),
                     (f"WS5_branch_resume{tag}", lambda: ws5_resume(dest, tcfg))):
        try:
            record(name, True, fn())
        except Exception as e:
            traceback.print_exc()
            record(name, False, {"error": f"{type(e).__name__}: {str(e)[:400]}"})
            ok = False
    return ok


# --------------------------------------------------------------------------- the full gate's extra checks
def mutate_copy(dest: Path, name: str) -> Path:
    tmp = GATE / f"ctl_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(dest, tmp)
    return tmp


def controls(dest: Path, source: Path, seed: int):
    scfg, tcfg_name = CFG[seed]
    tcfg = WS.compose(tcfg_name)
    ck = source.name
    # WS1: a nudged tensor
    t = mutate_copy(dest, "ws1_nudge")
    sd = torch.load(t / ck / "pytorch_model.bin", map_location="cpu", weights_only=True)
    k0 = next(k for k in sd if WS.ROUTER not in k and sd[k].is_floating_point())
    sd[k0] = sd[k0].clone(); sd[k0].view(-1)[0] += 1e-3
    torch.save(sd, t / ck / "pytorch_model.bin")
    expect_fail(f"WS1_ctl_nudged_tensor_s{seed}", lambda: ws1(t, source, tcfg_name, seed))
    # WS1: refusals
    o = CFG[43 if seed == 42 else 42][1]
    for nm, s_c, t_c in (("learned_source", "eo_mor_mx/a_mx", tcfg_name), ("table_target", scfg, "eo_mor_mx/u2_mx"),
                         ("other_seed_target", scfg, o)):
        expect_fail(f"WS1_ctl_refuses_{nm}_s{seed}",
                    lambda s_c=s_c, t_c=t_c: WS.check_configs(WS.compose(s_c), WS.compose(t_c)))
    # WS2: the source's raw optimizer, and one state dropped
    t = mutate_copy(dest, "ws2_raw")
    shutil.copy2(source / "optimizer.pt", t / ck / "optimizer.pt")
    expect_fail(f"WS2_ctl_unmapped_optimizer_s{seed}", lambda: ws2(t, source, scfg, tcfg_name, seed))
    t = mutate_copy(dest, "ws2_drop")
    op = torch.load(t / ck / "optimizer.pt", map_location="cpu", weights_only=True)
    op["state"].pop(min(op["state"]))
    torch.save(op, t / ck / "optimizer.pt")
    expect_fail(f"WS2_ctl_dropped_state_s{seed}", lambda: ws2(t, source, scfg, tcfg_name, seed))
    # WS3: schedules that do not continue, and a missing scheduler.pt
    expect_fail(f"WS3_ctl_lr_moved_s{seed}", lambda: ws3(dest, source, WS.compose(tcfg_name, ["learning_rate=0.0031"])))
    expect_fail(f"WS3_ctl_decay_331_s{seed}",
                lambda: ws3(dest, source, WS.compose(tcfg_name, ["lr_scheduler_kwargs.num_decay_steps=331"])))
    t = mutate_copy(dest, "ws3_nosched")
    (t / ck / "scheduler.pt").unlink()
    expect_fail(f"WS3_ctl_no_scheduler_s{seed}", lambda: ws3(t, source, tcfg))
    # WS5: the other seed's settings, and a nudged optimizer.pt, refused by the resume
    expect_fail(f"WS5_ctl_other_seed_settings_s{seed}", lambda: ws5_resume(dest, WS.compose(o)))
    t = mutate_copy(dest, "ws5_hash")
    with open(t / ck / "optimizer.pt", "ab") as f:
        f.write(b"\0")
    expect_fail(f"WS5_ctl_changed_file_s{seed}", lambda: ws5_resume(t, tcfg))
    if ARM == "hx":
        for nm, t_c, ov in (("key_outside_allowed", tcfg_name, ["mor.z_loss=0.01"]),
                            ("honest_without_dense", tcfg_name, ["~mor.token.dense"]),
                            ("dense_weighted_gate", tcfg_name, ["mor.token.gating=weighted"])):
            expect_fail(f"WS1_ctl_refuses_{nm}_s{seed}",
                        lambda t_c=t_c, ov=ov: WS.check_configs(WS.compose(scfg), WS.compose(t_c, ov)))
    for p in GATE.glob("ctl_*"):
        shutil.rmtree(p)


def ws5_order():
    """The target's mixture serves the source config's micro-batches at the first update after each switch."""
    import verify_mor_mx as V
    from eo.data import thread1_mix as TM
    V._env()
    M = 16
    for seed in (42, 43):
        scfg, tcfg = CFG[seed]
        a = TM.build_train(TM.compose(scfg))
        b = TM.build_train(TM.compose(tcfg))
        same = len(a) == len(b) and a.schedule.sha256() == b.schedule.sha256()
        n = 0
        for s in STEPS:
            for i in range(s * M, s * M + M):
                x, y = a[i], b[i]
                same &= sorted(x) == sorted(y) and all(torch.equal(x[k], y[k]) for k in x)
                n += 1
        record(f"WS5_order_s{seed}", same, {"indices": n, "len": len(a), "schedule": a.schedule.sha256()[:12]})
        if seed == 42:
            c = TM.build_train(TM.compose(CFG[43][1]))
            diff = any(not torch.equal(b[i]["input_ids"], c[i]["input_ids"]) if b[i]["input_ids"].shape == c[i]["input_ids"].shape
                       else True for s in STEPS for i in range(s * M, s * M + M))
            record("WS5_order_ctl_other_seed_differs", diff, {"differs": diff}, control=True)
            del c
        del a, b


def ws4():
    import verify_mor_mx as V
    from verify_mor_mx_eval import head
    from eo.data import thread1_mix as TM
    from eo.eval import teacher_forced as TF
    import numpy as np
    ds = V._mixture("eo_mor_mx/wu_mx")
    i = int(np.flatnonzero(ds.schedule.codes == TM.STREAMS.index("pastis"))[0])
    mb = head(ds[i], 4)
    inp = {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}
    cfg_w, cfg_a = V._compose("eo_mor_mx/wu_mx"), V._compose("eo_mor_mx/a_mx")
    mw, _ = V._model(cfg_w, seed=0)
    ma, _ = V._model(cfg_a, seed=0)
    ma.load_state_dict(mw.state_dict(), strict=True)
    mw.eval(); ma.eval()
    lw, la = V._mor_layer(mw), V._mor_layer(ma)
    record("WS4_flag", lw.eo_row_index == "batch" and la.eo_row_index == "packed",
           {"wu_mx": lw.eo_row_index, "a_mx": la.eo_row_index})
    rows, L = mb["input_ids"].shape
    asg = torch.full((rows, L), 2, dtype=torch.long)
    asg[0] = 1
    asg[2] = 3
    asg[1:, -1] = 3

    def per_row(m, layer, asg):
        ov = TF.install_override(m, "assign")
        ov.set_assignment(asg)
        layer.eo_row_trigger = None
        with torch.no_grad():
            full = m(**inp).logits
            trig = layer.eo_row_trigger
            mx = 0.0
            for r in range(rows):
                ov.set_assignment(asg[r:r + 1])
                one = m(**{k: v[r:r + 1] for k, v in inp.items()}).logits
                real = inp["attention_mask"][r].bool()
                mx = max(mx, float((full[r][real] - one[0][real]).abs().max()))
        TF.install_override(m, "router")
        return trig, mx

    trig, mx = per_row(mw, lw, asg)
    record("WS4_empty_row_batch_equals_per_row", bool(trig) and mx < 1e-4, {"row_trigger": trig, "max_abs": mx})
    _, mxa = per_row(ma, la, asg)
    record("WS4_ctl_packed_misses", mxa > 1e-2, {"max_abs": mxa}, control=True)
    with torch.no_grad():
        lw.eo_row_trigger = None
        a, b = mw(**inp).logits, ma(**inp).logits
    record("WS4_no_empty_row_equal", torch.equal(a, b) and not lw.eo_row_trigger,
           {"equal": torch.equal(a, b), "row_trigger": lw.eo_row_trigger})


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--dest", type=Path, required=True)
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--source-config", required=True)
    c.add_argument("--target-config", required=True)
    c.add_argument("--override", action="append", default=[])
    c.add_argument("--router-seed", type=int, default=None,
                   help="the router draw the copy was made with, if not the target's seed (HXNP-R, plan 6.1.4.12)")
    c.add_argument("--out", type=Path, default=None)
    f = sub.add_parser("full")
    f.add_argument("--out", type=Path, default=OUT)
    f.add_argument("--skip", default="", help="comma list of parts to skip: copies,controls,ws4,order")
    f.add_argument("--arm", default="wu", choices=("wu", "hx"), help="hx: the honest-exits arm's copies (6.1.4)")
    a = ap.parse_args(argv)
    if a.cmd == "full" and a.arm == "hx":
        globals().update(HX, ARM="hx")
        if a.out == OUT_WU:
            a.out = HX["OUT"]
    if a.cmd == "check":
        ok = check_one(a.dest, a.source, a.source_config, a.target_config, a.override, router_seed=a.router_seed)
        if a.out:
            a.out.write_text(json.dumps({"passes": ok, "results": RESULTS}, indent=1, default=str) + "\n")
        print("ALL PASS" if ok else "FAILED")
        return 0 if ok else 1
    skip = set(filter(None, a.skip.split(",")))
    if ARM == "hx":
        skip.add("ws4")
    GATE.mkdir(parents=True, exist_ok=True)
    for seed in (42, 43):
        for step in STEPS:
            source = SRC[seed] / f"checkpoint-{step}"
            dest = GATE / f"{ARM}{step}_s{seed}"
            scfg, tcfg = CFG[seed]
            if "copies" not in skip:
                if dest.exists():
                    shutil.rmtree(dest)
                try:
                    rec = WS.make_copy(source, scfg, tcfg, dest, None, (),
                                       SREC / f"{SRC[seed].name}.temporal_data.json")
                    record(f"WS0_copy_{step}_s{seed}", True, {"diff": rec["config_diff"],
                                                              "site_changes": len(rec["mixture"]["site_changes"])})
                except Exception as e:
                    traceback.print_exc()
                    record(f"WS0_copy_{step}_s{seed}", False, {"error": repr(e)[:400]})
                    continue
            check_one(dest, source, scfg, tcfg, (), tag=f"_{step}_s{seed}")
            if "controls" not in skip and step == 990:
                controls(dest, source, seed)
    if "ws4" not in skip:
        try:
            ws4()
        except Exception as e:
            traceback.print_exc()
            record("WS4", False, {"error": repr(e)[:400]})
    if "order" not in skip:
        try:
            ws5_order()
        except Exception as e:
            traceback.print_exc()
            record("WS5_order", False, {"error": repr(e)[:400]})
    ok = all(r["ok"] for r in RESULTS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"passes": ok, "n": len(RESULTS), "results": RESULTS}, indent=1, default=str) + "\n")
    print(f"{sum(r['ok'] for r in RESULTS)} of {len(RESULTS)} pass; " + ("ALL PASS" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
