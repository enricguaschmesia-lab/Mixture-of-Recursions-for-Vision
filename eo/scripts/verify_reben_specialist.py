#!/usr/bin/env python
"""reBEN's specialist, its config and its training path on the CPU: gate G1-G4 (Paper C, the consistency test, Step 5's
5.4; rules and controls written 2026-12-16 before any number, in the step plan's 5.4).

The specialist is MM-5B's S recipe unchanged on reBEN's CORINE hierarchy (all five formats of eo/data/reben_dataset.py in
their mix), from N6 final's map base at 85,680 ids: conf/pretrain_vision/eo_seg/reben_s.yaml. The gate runs on HEAD
with this step's files (MINE) laid over it, plus the workstation's .env: the tree that will be committed and run, never
the checkout itself, which holds other sessions' unfinished edits. Each check has a control that must fail.

  G1  The config is the recipe. The composed eo_seg/reben_s, flattened, differs from the composed eo_seg/mm5b_s in
      exactly seg.task, max_length and the schedule keys (num_train_steps, stop_steps, num_warmup_steps,
      lr_scheduler_kwargs.num_decay_steps, save_steps, eval_steps), and from CloudSen12's S as Thread 1's C1.0 ran it
      (eo_seg/s70j3_c12_b4375 with learning_rate=3e-3 model_config.vocab_size=85680) in exactly MM-5B's G1 set.
                                     | reben_s with learning_rate=1e-3; PASTIS-7's S (s70j_b4375) against CloudSen12's
  G2  The schedule is 50 of reBEN's epochs. Through lm_dataset's loaders at seeds 42 and 43: the train set holds 20,000
      examples (E = 625 steps at batch 32) and the eval set val's 4,000 views (role val, format mix, the same
      sequences at both seeds); num_train_steps = stop_steps = 50E, num_warmup_steps = E, num_decay_steps = 10E,
      save_steps = eval_steps = E, eval_on_start true, the plateau stop's block CloudSen12's.
                                     | MM-5B's own numbers (E = 165) under the same rule on reBEN's sets
  G3  Preflight: eo/train/preflight.py's config and init-from checks pass with N6's map base as finetune.init_from.
                                     | the same checks at 161,665 ids
  G4  The training path: 2 updates of eo_seg/reben_s through pretrain.py from N6's map base on the CPU, fp32, the
      recipe's batch (4 micro-batches of 8), weight decay 0.1 (a frozen tensor in the optimizer would move), no eval,
      the plateau stop off, a log line every step, a save at step 2.
        weights: every frozen tensor bit-identical to the base (its 81,296 table rows too); the 4,384 map rows and every
        adapter moved; trainable = adapters + 4,384 x d; saved at 85,680; finetune_init.json names the base and its
        weights' SHA-256; the epoch callback set draw epoch 0.
        data: update 1's logged map CE equals the same quantity recomputed here from N6's map base (the adapters' B is
        zero at the first forward) on RebenDataset's items 0-31 at draw epoch 0 (seed 42, batch 32) as micro-batches
        0-7, 8-15, 16-23, 24-31, within 1e-4 (the log rounds to 4 decimals).
                                     | the recomputation on items 32-63, and on items 0-31 at draw epoch 1, differ by
                                       more than 1e-4; the same run at 161,665 ids is refused

Not on the CPU: the eval, the plateau stop and the selection; the lts4 smoke runs them.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_reben_specialist.py [--only G1,G2,G3,G4] [--out <dir>] [--parent REV]
Runs in `.venv` (torch, hydra, numpy). G4 takes about a quarter of an hour on the workstation's CPU.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = Path("/data/enric/reports/paper_c/consistency/reben/specialist")
CONFIG = "eo_seg/reben_s"
MM5B_S = ("eo_seg/mm5b_s", [])
REF = ("eo_seg/s70j3_c12_b4375", ["learning_rate=3e-3", "model_config.vocab_size=85680"])   # CloudSen12's S, C1.0
P7 = ("eo_seg/s70j_b4375", REF[1])                                                         # PASTIS-7's S (G1's control)
BASE = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680")
BASE_WEIGHTS = "5a79b37547da94ceead41e8f122b0d6e8f30385742420f2addc78d5ffd9ce1b4"
#: This step's files, laid over the parent (5.3's and this gate).
MINE = ("eo/data/reben_dataset.py", "eo/data/seg_dataset.py", "conf/pretrain_vision/eo_seg/reben_s.yaml",
        "eo/scripts/verify_reben_formats.py", "eo/scripts/verify_reben_specialist.py")
DIFF_MM5B = {"seg.task", "max_length", "num_train_steps", "stop_steps", "num_warmup_steps",
             "lr_scheduler_kwargs.num_decay_steps", "save_steps", "eval_steps"}
DIFF_REF = {"seg.task", "seg.root", "seg.format", "seg.eval_format", "max_length", "num_train_steps", "stop_steps",
            "num_warmup_steps", "lr_scheduler_kwargs.num_decay_steps", "save_steps", "eval_steps"}   # MM-5B's G1 set
TRAIN_EXAMPLES, EVAL_VIEWS, BATCH, EPOCHS = 20_000, 4_000, 32, 50
MM5B_E = 165
MAP_MODALITY = 10
TOTAL, NB = 85_680, 81_296            # map_c, and the nc temporal base's rows (the frozen table)
EMB = "model.embed_tokens.weight"
TOL = 1e-4
THREADS = 3
KEYS = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
RESULTS = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _setup() -> None:
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _compose(name: str, overrides=()):
    from eo.data import thread1_mix as TM
    with contextlib.redirect_stdout(sys.stderr):
        return TM.compose(name, list(overrides))


def _flat(d, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _flat_cfg(name: str, overrides=()) -> dict:
    from omegaconf import OmegaConf
    return _flat(OmegaConf.to_container(_compose(name, overrides), resolve=True))


def _diff(a: dict, b: dict) -> list:
    miss = object()
    return sorted(k for k in set(a) | set(b) if a.get(k, miss) != b.get(k, miss))


# ------------------------------------------------------------------------------------------------------------ G1
def g1() -> None:
    got = _flat_cfg(CONFIG)
    mm, ref = _flat_cfg(*MM5B_S), _flat_cfg(*REF)
    d_mm, d_ref = _diff(got, mm), _diff(got, ref)
    record("G1 reben_s differs from mm5b_s in exactly the task, max_length and the schedule",
           set(d_mm) == DIFF_MM5B,
           f"differing {d_mm}; " + ", ".join(f"{k}: {mm.get(k, '<absent>')} -> {got.get(k, '<absent>')}" for k in d_mm))
    record("G1 reben_s differs from CloudSen12's S (C1.0) in exactly MM-5B's G1 set", set(d_ref) == DIFF_REF,
           f"differing {d_ref}")
    c1 = _diff(_flat_cfg(CONFIG, ["learning_rate=1e-3"]), mm)
    c2 = _diff(_flat_cfg(*P7), ref)
    out1, out2 = sorted(set(c1) - DIFF_MM5B), sorted(set(c2) - DIFF_REF)
    record("G1 controls: reben_s at LR 1e-3 (against mm5b_s), and PASTIS-7's S (against CloudSen12's), differ outside "
           "the sets", bool(out1) and bool(out2), f"LR 1e-3: outside {out1}; PASTIS-7's S: outside {out2}")


# ------------------------------------------------------------------------------------------------------------ G2
def _schedule_problems(cfg, E: int) -> list:
    want = {"num_train_steps": EPOCHS * E, "stop_steps": EPOCHS * E, "num_warmup_steps": E,
            "lr_scheduler_kwargs.num_decay_steps": EPOCHS * E // 5, "save_steps": E, "eval_steps": E,
            "eval_on_start": True}
    from omegaconf import OmegaConf
    flat = _flat(OmegaConf.to_container(cfg, resolve=True))
    return [f"{k} {flat.get(k)} != {v}" for k, v in want.items() if flat.get(k) != v]


def _hash_set(ds, n: int) -> str:
    h = hashlib.sha256()
    for i in range(n):
        it = ds[i]
        for k in KEYS:
            h.update(it[k].numpy().tobytes())
    return h.hexdigest()


def g2() -> None:
    from omegaconf import OmegaConf
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    from eo.data import reben_dataset as R
    ref_cfg = _compose(*REF)
    ref_ps = OmegaConf.to_container(ref_cfg.plateau_stop, resolve=True)
    rows, probs, evh, E_seen = [], [], {}, set()
    for seed in (42, 43):
        cfg = _compose(CONFIG, [f"seed={seed}"])
        with contextlib.redirect_stdout(sys.stderr):
            tr, ev = load_dataset_from_config(cfg), load_eval_dataset_from_config(cfg)
        ok_sets = (isinstance(tr, R.RebenDataset) and isinstance(ev, R.RebenDataset) and len(tr) == TRAIN_EXAMPLES
                   and len(tr) % BATCH == 0 and int(cfg.total_batch_size) == BATCH and tr.spec.split == "train"
                   and tr.spec.fmt == "mix" and len(ev) == EVAL_VIEWS and ev.spec.split == "val"
                   and ev.spec.fmt == "mix" and tr.spec.map_layout == "map_c" and tr.seed == seed)
        E = len(tr) // BATCH
        E_seen.add(E)
        p = _schedule_problems(cfg, E)
        ps = OmegaConf.to_container(cfg.plateau_stop, resolve=True)
        if ps != ref_ps:
            p.append(f"plateau_stop {ps} != CloudSen12's {ref_ps}")
        if not ok_sets:
            p.append(f"sets: train {type(tr).__name__} {len(tr)} {tr.spec.split} {tr.spec.fmt}, eval "
                     f"{type(ev).__name__} {len(ev)} {ev.spec.split} {ev.spec.fmt}, layout {tr.spec.map_layout}")
        probs += [f"seed {seed}: {x}" for x in p]
        with contextlib.redirect_stdout(sys.stderr):
            evh[seed] = _hash_set(ev, len(ev))
        rows.append(f"seed {seed}: train {len(tr)} ({E} steps an epoch), eval {len(ev)} views ({ev.spec.split}, "
                    f"{ev.spec.fmt}), eval sha {evh[seed][:12]}")
    same_eval = evh[42] == evh[43]
    record("G2 the sets and the schedule: 50 of reBEN's epochs, the selection split at both seeds",
           not probs and E_seen == {TRAIN_EXAMPLES // BATCH} and same_eval,
           "; ".join(rows) + f"; eval sets equal at 42 and 43: {same_eval}; problems {probs}")
    ctl = _schedule_problems(_compose(*MM5B_S), TRAIN_EXAMPLES // BATCH)
    record("G2 control: MM-5B's own numbers (E = 165) on reBEN's sets", bool(ctl), f"{ctl}")


# ------------------------------------------------------------------------------------------------------------ G3
def g3() -> None:
    from eo.train import preflight as PF

    def run(vocab: int):
        ctx = PF.PreflightContext(gpu_alias="titanx", run_dir=Path("/data/enric/tmp/none"),
                                  config_path=REPO / "conf/pretrain_vision" / f"{CONFIG}.yaml", check_torch=False,
                                  overrides={"model_config.vocab_size": vocab, "finetune.init_from": str(BASE)})
        with contextlib.redirect_stdout(sys.stderr):
            return PF.check_config(ctx), PF.check_init_from(ctx)

    a, b = run(TOTAL)
    record("G3 preflight's config and init-from checks on reben_s with N6's map base", a.ok and b.ok,
           f"config {a.ok} ({a.detail[:160]}); init from {b.ok} ({b.detail[:160]})")
    ca, cb = run(161_665)
    record("G3 control: the same checks at 161,665 ids", not (ca.ok and cb.ok),
           f"config {ca.ok}; init from {cb.ok} ({cb.detail[:160]})")


# ------------------------------------------------------------------------------------------------------------ G4
def _pretrain(tag: str, overrides) -> tuple:
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_reben_s/{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    out = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS))
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", CONFIG,
           f"name={out.name}", f"output_dir={rel}", f"wandb_run_name={out.name}", "wandb=false",
           f"finetune.init_from={BASE}", "seed=42", "num_train_steps=2", "stop_steps=2", "num_warmup_steps=0",
           "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2", "eval_on_start=false", "eval_steps=1000",
           "logging_steps=1", "dataloader_num_workers=0", "precision=fp32", "weight_decay=0.1",
           "plateau_stop.enable=false", f"hydra.run.dir={out}/hydra"] + list(overrides)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=4 * 3600)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pretrain.log").write_text(r.stdout + r.stderr)
    return r, out, time.time() - t0


def _map_ce(model, items) -> float:
    """util/trainer_pt._per_modality_ce for the map modality, per micro-batch of 8, averaged over the micro-batches."""
    import torch
    vals = []
    for j in range(0, len(items), 8):
        mb = {k: torch.stack([it[k] for it in items[j:j + 8]]) for k in KEYS}
        with torch.no_grad():
            logits = model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"],
                           position_ids=mb["position_ids"]).logits
        sl, lab, mid = logits[:, :-1, :], mb["labels"][:, 1:], mb["modality_ids"][:, 1:]
        fl, fy, fm = sl.reshape(-1, sl.size(-1)), lab.reshape(-1), mid.reshape(-1)
        mask = fy.ne(-100) & fm.eq(MAP_MODALITY)
        vals.append(float(torch.nn.functional.cross_entropy(fl[mask].float(), fy[mask], reduction="mean")))
    return sum(vals) / len(vals)


def g4() -> None:
    import torch
    from eo.finetune.init import _load_state, _weights, build_finetuned
    from eo.data import reben_dataset as R
    from lm_dataset.modality_registry import get_id_to_modality
    torch.set_num_threads(THREADS)
    r, out, secs = _pretrain("g4", [])
    ck = out / "checkpoint-2"
    log = r.stdout + r.stderr
    if r.returncode != 0 or not ck.is_dir():
        record("G4 pretrain.py, 2 updates on the CPU", False, f"exit {r.returncode}; log {out / 'pretrain.log'}: "
               + " | ".join(log.strip().splitlines()[-4:]))
        return
    after, before = _load_state(_weights(ck)), _load_state(_weights(BASE))
    emb_b = before[EMB]
    moved_frozen, checked = [], 0
    for k, v in after.items():
        if "lora_" in k or k.endswith("embed_tokens.new"):
            continue
        ref = emb_b[:NB] if k.endswith("embed_tokens.old") else before.get(k.replace(".base.weight", ".weight"))
        if ref is None:
            moved_frozen.append(f"{k}: no base tensor")
            continue
        checked += 1
        if not torch.equal(v, ref):
            moved_frozen.append(k)
    new = after.get("model.embed_tokens.new")
    new_moved = new is not None and new.shape[0] == TOTAL - NB and not torch.equal(new, emb_b[NB:])
    lora_b = [k for k in after if k.endswith("lora_B")]
    adapters_moved = sum(bool(after[k].abs().sum() > 0) for k in lora_b)
    rep = json.loads((out / "finetune_init.json").read_text())
    d = emb_b.shape[1]
    want_tr = rep["lora"]["adapter_params"] + (TOTAL - NB) * d
    saved_vocab = json.loads((ck / "config.json").read_text())["vocab_size"]
    cb = "SegEpochCallback: global_step 0 -> draw epoch 0" in log
    named = rep.get("init_from") == str(BASE) and rep.get("weights_sha256") == BASE_WEIGHTS
    built = "seg train: reben arm b4375_224 split train format mix layout map_c: 20000 patches" in log
    record("G4 weights: 2 LoRA updates of reben_s through pretrain.py at 85,680 (T2s's check)",
           not moved_frozen and checked > 100 and new_moved and adapters_moved == len(lora_b) and len(lora_b) > 0
           and rep["trainable_params"] == want_tr and saved_vocab == TOTAL and cb and named and built,
           f"{checked} frozen tensors bit-identical to N6's map base (moved: {moved_frozen[:3]}); the {TOTAL - NB:,} map "
           f"rows moved {new_moved}; {adapters_moved}/{len(lora_b)} adapters moved; trainable "
           f"{rep['trainable_params']:,} = adapters {rep['lora']['adapter_params']:,} + {TOTAL - NB:,} x {d}; saved at "
           f"{saved_vocab}; epoch callback {cb}; reBEN's train set built {built}; finetune_init names the base and "
           f"{str(rep.get('weights_sha256'))[:12]} {named}; {secs:.0f} s on {THREADS} CPU threads; {out}")
    # the data: update 1's logged map CE against the recomputation from the base
    cfg = _compose(CONFIG, ["seed=42"])
    name = get_id_to_modality(cfg)[MAP_MODALITY]
    hist = json.loads((ck / "trainer_state.json").read_text())["log_history"]
    line = next((h for h in hist if int(h.get("step", -1)) == 1 and "loss" in h), None)
    logged = None if line is None else line.get(f"loss_{name}")
    model, _ = build_finetuned(CONFIG, None, device="cpu", overrides=[f"finetune.init_from={BASE}", "seed=42",
                                                                       "precision=fp32"])
    with contextlib.redirect_stdout(sys.stderr):
        ds = R.build(cfg, "train")

    def items(e: int, lo: int, hi: int):
        ds.set_draw_epoch(e)
        return [ds[i] for i in range(lo, hi)]

    t0 = time.time()
    got = _map_ce(model, items(0, 0, 32))
    c_next = _map_ce(model, items(0, 32, 64))
    c_e1 = _map_ce(model, items(1, 0, 32))
    ok = logged is not None and abs(got - float(logged)) <= TOL
    record("G4 data: update 1's logged map CE equals the recomputation on RebenDataset's items 0-31 at draw epoch 0",
           ok, f"logged loss_{name} {logged} (step 1 line: loss {None if line is None else line.get('loss')}); "
               f"recomputed {got:.6f}; |diff| {abs(got - float(logged)) if logged is not None else 'n/a'}; "
               f"{time.time() - t0:.0f} s")
    bad = [x for x in (c_next, c_e1) if logged is None or abs(x - float(logged)) <= TOL]
    record("G4 data controls: items 32-63, and items 0-31 at draw epoch 1, differ by more than 1e-4", not bad,
           f"items 32-63 {c_next:.6f}; epoch 1's 0-31 {c_e1:.6f}; logged {logged}")
    rc, outc, _ = _pretrain("g4_ctl", ["model_config.vocab_size=161665"])
    msg = " | ".join(l for l in (rc.stdout + rc.stderr).strip().splitlines() if "85680" in l or "161665" in l)[-200:]
    record("G4 control: the same run at 161,665 from N6's map base", rc.returncode != 0
           and not (outc / "checkpoint-2").exists(), f"exit {rc.returncode}: {msg}")


# ------------------------------------------------------------------------------------------------------------ the tree
def lay_over(parent_rev: str, root: Path) -> Path:
    """HEAD (git archive) with MINE and the workstation's .env copied over it."""
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", parent_rev], capture_output=True, text=True,
                         check=True).stdout.strip()
    tree = root / f"tree_{rev[:12]}"
    tree.mkdir(parents=True)
    arch = subprocess.run(["git", "-C", str(REPO), "archive", rev], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arch, check=True)
    for p in MINE:
        (tree / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / p, tree / p)
    shutil.copy2(REPO / ".env", tree / ".env")
    (tree / "PARENT").write_text(rev + "\n")
    return tree


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="G1,G2,G3,G4")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--parent", default="HEAD")
    ap.add_argument("--in-tree", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not a.in_tree:                                                # lay the tree, then run this file's copy in it
        scratch = Path("/data/enric/tmp") / f"reben_specialist_{time.strftime('%Y%m%d_%H%M%S')}"
        tree = lay_over(a.parent, scratch)
        mine = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in MINE}
        (scratch / "mine_sha256.json").write_text(json.dumps(mine, indent=1))
        r = subprocess.run([sys.executable, str(tree / "eo/scripts/verify_reben_specialist.py"), "--in-tree", "--only",
                            a.only, "--out", a.out], cwd=str(tree))
        if r.returncode == 0:
            shutil.rmtree(scratch)
        sys.exit(r.returncode)
    _setup()
    t0 = time.time()
    for g in a.only.split(","):
        {"G1": g1, "G2": g2, "G3": g3, "G4": g4}[g.strip()]()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.only.replace(",", "_")
    mine = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in MINE}
    res = {"checks": [{"name": n, "status": s, "detail": d} for n, s, d in RESULTS], "seconds": round(time.time() - t0),
           "pass": all(s == "PASS" for _, s, _ in RESULTS), "tree": str(REPO),
           "parent": (REPO / "PARENT").read_text().strip() if (REPO / "PARENT").exists() else None,
           "mine_sha256": mine, "when": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    (out / f"gate_{tag}.json").write_text(json.dumps(res, indent=2))
    lines = [f"# reBEN's specialist: gate {a.only} ({res['when']}, {res['seconds']} s): "
             f"{'PASS' if res['pass'] else 'FAIL'}", "",
             f"Tree: parent `{str(res['parent'])[:12]}` with " + ", ".join(f"`{p}` `{h[:12]}…`" for p, h in mine.items())
             + ".", ""] + [f"- [{s}] **{n}**: {d}" for n, s, d in RESULTS]
    (out / f"gate_{tag}.md").write_text("\n".join(lines) + "\n")
    print(f"{'PASS' if res['pass'] else 'FAIL'}: {sum(s == 'PASS' for _, s, _ in RESULTS)}/{len(RESULTS)} "
          f"({res['seconds']} s) -> {out}/gate_{tag}.json", flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
