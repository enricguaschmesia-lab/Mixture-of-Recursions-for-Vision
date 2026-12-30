#!/usr/bin/env python
"""The 90M base's two arms (arm_b90trxnc_vanilla, arm_b90trxnct_vanilla) against their 152M parents, on the CPU (`.venv`).

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_base90.py --image-state <trainer_state.json of a finished
        arm_b10ctrxnc_vanilla run> --time-run <a finished arm_b10cltrxnct_vanilla run's folder: temporal_data.json and
        a checkpoint-23680/trainer_state.json> --out <json>

  G1 the image arm differs from arm_b10ctrxnc_vanilla in exactly num_hidden_layers = 11.   Control: a stray seed.
  G2 the time arm differs from arm_b10cltrxnct_vanilla in exactly num_hidden_layers = 11 and the start.   Control: a stray
     learning rate.
  G3 the models build with 85,705,920 / 85,768,128 / 88,293,312 parameters at 81,188 / 81,296 / 85,680 ids, tied, all of
     them trainable.   Control: 12 layers.
  G4 the image arm starts from random weights: no pretrain_init, no resume, and the built model's loss level is ln V (its
     logits on random ids).   Control: arm_b10cltrxnc_vanilla, which has a pretrain_init.
  G5 the time stage's data record equals the finished run's temporal_data.json in every field.   Control: another
     statics_drop.
  G6 the learning rate of both stages equals the finished runs' logged one at every logged step up to the stage's stop, and
     the stop meets a save and an eval.   Controls: a decay 330 steps shorter; a warm-up of 165; stop_steps 20700.
Exit 0 iff every check passes and every control is caught."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
IMG, IMG_PARENT = "arm_b90trxnc_vanilla", "arm_b10ctrxnc_vanilla"
TIM, TIM_PARENT = "arm_b90trxnct_vanilla", "arm_b10cltrxnct_vanilla"
START = "${oc.env:MOR_EO_RCP,/data/enric}/runs/pretrain/paper_c/base/b90trxnc_ext_temporal_nc_ckpt33000"
STOP = {"image": 33000, "time": 20720}
PARAMS = {81188: 85705920, 81296: 85768128, 85680: 88293312}
RESULT = {}


def compose(name, overrides=()):
    from hydra import compose as hc, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision/eo_terramesh"), version_base=None):
        return hc(config_name=name, overrides=list(overrides))


def flat(c, prefix=""):
    from omegaconf import OmegaConf
    c = OmegaConf.to_container(c, resolve=False) if OmegaConf.is_config(c) else c
    out = {}
    for k, v in c.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        out.update(flat(v, key) if isinstance(v, dict) else {key: v})
    return out


def diff(a, b):
    a, b = flat(a), flat(b)
    return {k: b.get(k, "<absent>") for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}


def record(name, ok, detail, controls):
    RESULT[name] = {"pass": bool(ok), "detail": detail, "controls": {k: bool(v) for k, v in controls.items()}}
    good = ok and all(controls.values())
    print(f"{'PASS' if good else 'FAIL'} {name}: {detail}; controls " +
          ", ".join(f"{k}: {'caught' if v else 'MISSED'}" for k, v in controls.items()), flush=True)


def build(cfg_name, vocab, layers=None):
    from eo.generate import conditional as G
    ov = [f"model_config.vocab_size={vocab}"] + ([f"model_config.num_hidden_layers={layers}"] if layers else [])
    return G.build_model(f"eo_terramesh/{cfg_name}", None, device="cpu", overrides=ov)[0]


def lrs(cfg, steps):
    """The schedule the trainer would build from the config, read at the given optimizer steps."""
    import torch
    from transformers.optimization import get_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=float(cfg.learning_rate))
    s = get_scheduler(cfg.lr_scheduler_type, optimizer=opt, num_warmup_steps=int(cfg.num_warmup_steps),
                      num_training_steps=int(cfg.num_train_steps), scheduler_specific_kwargs=dict(cfg.lr_scheduler_kwargs))
    f = s.lr_lambdas[0]
    return {t: float(cfg.learning_rate) * f(t) for t in steps}


def logged(state, stop):
    h = json.loads(Path(state).read_text())["log_history"]
    return {int(x["step"]): float(x["learning_rate"]) for x in h if "learning_rate" in x and x["step"] <= stop}


def lr_gap(cfg, log):
    """HF logs the rate after the scheduler's step, or before it, by version: take the one shift that fits best."""
    return min(max(abs(lrs(cfg, [t + d])[t + d] - v) for t, v in log.items()) for d in (0, -1))


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-state", type=Path, required=True)
    ap.add_argument("--time-run", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    img, tim = compose(IMG), compose(TIM)

    want = {"model_config.num_hidden_layers": 11}
    d = diff(compose(IMG_PARENT), img)
    record("G1 image arm", d == want, f"differs from {IMG_PARENT} in {d}",
           {"a stray seed": diff(compose(IMG_PARENT), compose(IMG, ["seed=43"])) != want})
    want = {"model_config.num_hidden_layers": 11, "pretrain_init.conversion": START}
    d = diff(compose(TIM_PARENT), tim)
    record("G2 time arm", d == want, f"differs from {TIM_PARENT} in {sorted(d)}",
           {"a stray learning rate": diff(compose(TIM_PARENT), compose(TIM, ["learning_rate=0.003"])) != want})

    got, tied, train = {}, True, True
    for v, name in ((81188, IMG), (81296, TIM), (85680, TIM)):
        m = build(name, v)
        got[v] = sum(p.numel() for p in m.parameters())
        tied &= m.get_input_embeddings().weight.data_ptr() == m.get_output_embeddings().weight.data_ptr()
        train &= all(p.requires_grad for p in m.parameters())
        if v == 81188:
            torch.manual_seed(0)
            ids = torch.randint(0, v, (2, 256))
            with torch.no_grad():
                ce = float(m.float().eval()(input_ids=ids, labels=ids, use_cache=False).loss)
    twelve = sum(p.numel() for p in build(IMG, 85680, 12).parameters())
    record("G3 size", got == PARAMS and tied and train, f"parameters {got}, tied {tied}, all trainable {train}",
           {"12 layers": twelve != PARAMS[85680]})
    fresh = lambda c: c.get("pretrain_init") is None and not c.get("resume_from_checkpoint")
    record("G4 random start", fresh(img) and abs(ce - math.log(81188)) < 0.5,
           f"no pretrain_init, loss of the built model on random ids {ce:.3f} (ln V {math.log(81188):.3f})",
           {"arm_b10cltrxnc_vanilla": not fresh(compose("arm_b10cltrxnc_vanilla"))})

    from eo.data import temporal_dataset as T
    norm = lambda s: json.loads(json.dumps(s))
    ref = json.loads((a.time_run / "temporal_data.json").read_text())
    mine, other = norm(T.data_settings(tim)), norm(T.data_settings(compose(TIM, ["temporal.statics_drop=0.1"])))
    record("G5 time data", flat(mine) == flat(ref),
           f"{len(flat(mine))} fields equal {a.time_run.name}'s" if flat(mine) == flat(ref)
           else f"differs in {sorted(k for k in set(flat(mine)) | set(flat(ref)) if flat(mine).get(k) != flat(ref).get(k))[:8]}",
           {"statics_drop 0.1": flat(other) != flat(ref)})

    li, lt = logged(a.image_state, STOP["image"]), logged(a.time_run / "checkpoint-23680/trainer_state.json", STOP["time"])
    gi, gt = lr_gap(img, li), lr_gap(tim, lt)
    meets = lambda c, s: s % int(c.save_steps) == 0 and s % int(c.eval_steps) == 0
    late = lr_gap(compose(IMG, ["lr_scheduler_kwargs.num_decay_steps=2970"]), li)
    warm = lr_gap(compose(TIM, ["num_warmup_steps=165"]), lt)
    ok = (gi < 1e-9 and gt < 1e-9 and len(li) > 1000 and len(lt) > 1000 and int(img.stop_steps) == STOP["image"]
          and meets(img, STOP["image"]) and meets(tim, STOP["time"]))
    record("G6 schedule", ok, f"largest difference from the logged rate {gi:.1e} over {len(li)} steps (image), {gt:.1e} over "
           f"{len(lt)} (time); stops {STOP} meet a save and an eval",
           {"decay 330 steps shorter": late > 1e-6, "the time stage's warm-up at 165": warm > 1e-6,
            "stop 20700": not meets(tim, 20700)})

    ok = all(r["pass"] and all(r["controls"].values()) for r in RESULT.values())
    print("ALL PASS" if ok else "FAILED", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"passed": ok, "checks": RESULT}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
