#!/usr/bin/env python
"""A2 universal map tokenizer, gate ZU2 (docs/plans/a2_universal_map_tokenizer.md, "U2", pre-registered 2026-11-28):
U2's PASTIS-7 pilot cells, each check with a deliberately broken control that must fail it. `.venv`, CPU; the TITAN V
re-encode runs as a subprocess in the a2seg env (under timeout -s ABRT, with a retry). A copy of 7.0j's Z39 checks
(eo/scripts/verify_seg_p7j.py) with the arm and the token root as parameters.

  ZU2a  the overlay eo_seg/umt_b15360 differs from s70_p7 in exactly seg.arm (b15360_224). Control: a stray key.
  ZU2b  the alias b15360_224: map_vocab.spec = (15,360, 196, 14), its ids the short slot's 15,360, the layout valid and
        equal to B1's base's extension.json record; frozen.verify re-hashes the diag record. Controls: a moved weight
        hash is refused; code 15,360 is refused by map_block.
  ZU2c  MAP_b15360_224 holds every PASTIS train and val view and no test row; 32 rows re-encoded on the TITAN V are equal
        (control: the next view's encoding differs); its true fold-4 tokens through eo/eval/seg.score read the frozen
        record's PASTIS ceiling within 1e-4 (control: the tokens one view off read far below).
  ZU2d  the CP roots cp_b4375 and cp_b15360 (umt_u2_prep.check_root): inputs are the original files, pure blocks hold the
        table's code, mixed blocks and test rows unchanged (controls: one input link moved; two classes' codes swapped);
        each CP root's fold-4 tokens through seg.score give its CP ceiling (reported beside U1's PASTIS number).
  ZU2e  the sequences: U2b's (umt_b15360) and U2a's (s70j_b4375 with seg.root = cp_b4375) hold B1's inputs, positions and
        label mask bit for bit, with their own codes in their own slot (control: B1's aligned block in their place).
  ZU2p  two steps of U2b and of U2a through pretrain.py on CPU (control: max_length 1,604 is refused).
  ZU2r  the read's machinery (umt_u2_read.load_cell, pair) replayed on S196-s42 against B1 reproduces 7.0j's read.json
        (K8 plain and corrected: delta and interval to 0.01). Control: S196-s43 in S196-s42's place does not.

    python eo/scripts/verify_seg_umt.py [--only ZU2a,ZU2b] [--out /data/enric/reports/a2_seg/umt/u2/gate.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

from eo.data import seg_dataset as SD              # noqa: E402

RESULTS: list = []
A2SEG = Path("/data/enric/runs/pretrain/a2_seg")
B1_BASE = A2SEG / "base/b10cltrxnct_ext_map_nc_ckpt2960"
PARENT = "eo_seg/s70_p7"
CLI = ["learning_rate=3e-3", "seed=42"]
SEG = Path("/data/enric/data/geobench2")
UMT = Path("/data/enric/data/geobench2_umt")
OUT = Path("/data/enric/reports/a2_seg/umt/u2")
TMP = OUT / "gate_tmp"
A2SEG_PY = "/data/enric/miniforge3/envs/a2seg/bin/python"
NEW_ARM, NEW_CFG = "b15360_224", "eo_seg/umt_b15360"
CP = {"cp_b4375": ("b4375_224", "eo_seg/s70j_b4375"), "cp_b15360": ("b15360_224", "eo_seg/umt_b15360")}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _diff(a, b) -> set:
    return {k for k in set(a) | set(b) if (k in a) != (k in b) or a.get(k) != b.get(k)}


def zu2a() -> None:
    from omegaconf import OmegaConf
    a = _flat(OmegaConf.to_container(_compose(PARENT, CLI), resolve=False))
    g = _flat(OmegaConf.to_container(_compose(NEW_CFG, CLI), resolve=False))
    d = _diff(a, g)
    ok = d == {"seg.arm"} and g["seg.arm"] == NEW_ARM and a["seg.arm"] == "aligned" and g["max_length"] == 1605
    record("ZU2a the overlay = s70_p7 but seg.arm", ok, f"differs in {sorted(d)}: {a.get('seg.arm')} -> {g.get('seg.arm')}; "
           f"max_length {g.get('max_length')}")
    c = _flat(OmegaConf.to_container(_compose(NEW_CFG, CLI + ["weight_decay=0.01"]), resolve=False))
    record("ZU2a control: a stray key", _diff(a, c) != {"seg.arm"}, f"differs in {sorted(_diff(a, c))}")


def zu2b() -> None:
    from eo.data import map_vocab as MV
    from eo.maps import frozen
    lay = MV.LAYOUT
    ext = json.loads((B1_BASE / "extension.json").read_text())
    ext_map = ext.get("map_vocab") or ext.get("map_layout") or {}
    same_ext = ext_map == json.loads(json.dumps(lay.record()))
    off, n = lay.slot(NEW_ARM)
    slot_ok = MV.spec(NEW_ARM) == (15360, 196, 14) and (off, n) == (lay.slots["short"][0], 15360)
    sums = frozen.verify(NEW_ARM)
    rec = frozen.record(NEW_ARM)
    rec_ok = (rec["tokens"] == 196 and rec["n_codes"] == 15360 and list(rec["grid"]) == [14, 14] and rec["band"] == "diag"
              and "bar_exception" in rec and frozen.ALL[NEW_ARM] == "diag_B_b224_15360_long")
    tok = frozen.load(NEW_ARM, "cpu")
    ok = slot_ok and not MV.layout_problems(lay) and same_ext and rec_ok and tok.n_codes == 15360
    record("ZU2b the arm, its slot and its frozen record", ok,
           f"spec {MV.spec(NEW_ARM)}, slot ({off}, {n}) = short's 15,360 {slot_ok}; layout problems "
           f"{MV.layout_problems(lay)}; = extension.json's record {same_ext}; frozen files re-hashed {len(sums)}; record "
           f"{rec_ok} (ceilings {rec.get('ceilings')})")
    dst = TMP / "frozen_ctl"
    if dst.exists():
        shutil.rmtree(dst)
    src = frozen.FROZEN / frozen.ALL[NEW_ARM]
    shutil.copytree(src, dst / frozen.ALL[NEW_ARM])
    for p in (dst / frozen.ALL[NEW_ARM]).rglob("*"):
        p.chmod(p.stat().st_mode | 0o200)
    s = dst / frozen.ALL[NEW_ARM] / "SHA256SUMS"
    lines = s.read_text().splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.split()[1].startswith("weights/"))
    h, rel = lines[i].split(maxsplit=1)
    lines[i] = f"{h[:-1]}{'0' if h[-1] != '0' else '1'}  {rel}"
    s.write_text("\n".join(lines) + "\n")
    saved = frozen.FROZEN
    try:
        frozen.FROZEN = dst
        frozen.verify(NEW_ARM)
        moved = False
    except RuntimeError:
        moved = True
    finally:
        frozen.FROZEN = saved
    try:
        lay.map_block(NEW_ARM, "pastis", [15360] + [0] * 195)
        refused = False
    except ValueError:
        refused = True
    record("ZU2b controls: a moved weight hash; code 15,360", moved and refused,
           f"verify refused the moved hash {moved}; map_block refused code 15,360 {refused}")


def _a2seg(args: list, card: str = "titanv") -> dict:
    gpu = subprocess.run([str(REPO / ".venv/bin/python"), "-m", "eo.train.gpu", card], cwd=str(REPO),
                         capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
               HF_HOME="/data/enric/hf")
    r = None
    for attempt in (1, 2):
        r = subprocess.run(["timeout", "-s", "ABRT", "300", A2SEG_PY, "-X", "faulthandler"] + args, cwd=str(REPO),
                           env=env, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            break
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / f"{Path(args[0]).stem}_{card}.log").write_text(r.stdout + r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.returncode}


def _ceiling(arm: str, root: Path, shift: int = 0) -> float:
    """True (or CP) fold-4 tokens of a root through eo/eval/seg.score (CPU), the generated-map scoring path."""
    from eo.eval import seg as SEG_
    ds = SD.SegDataset(SD.SegSpec("pastis", arm, "p1", "val", root=root))
    views = ds.views
    rows = views.view.values
    if shift:
        rows = np.roll(rows, shift)
    codes = np.asarray(ds.maps[rows])[:, None]
    return float(SEG_.score("pastis", arm, codes, views, device="cpu")["result"]["mIoU"])


def zu2c() -> None:
    import pandas as pd
    from eo.maps import frozen
    tok = SEG / "pastis" / "tok"
    v = pd.read_parquet(tok / "views.parquet")
    pres = np.load(tok / f"MAP_{NEW_ARM}/present.npy")
    meta = json.loads((tok / f"MAP_{NEW_ARM}/metadata.json").read_text())
    held = bool(pres[v.view.values[v.split.isin(["train", "val"]).values]].all()) and meta["arm"] == NEW_ARM
    test_open = bool(pres[v.view.values[v.split.values == "test"]].any())
    c = _a2seg(["eo/experiments/segmentation/step70j_maps_check.py", "--arm", NEW_ARM, "--n", "16",
                "--expect-gpu", "TITAN V"])
    record("ZU2c MAP_b15360_224: every train and val view, no test row, re-encoded equal",
           held and not test_open and c.get("equal") is True, f"all present {held}; test rows {test_open}; re-encode {c}")
    record("ZU2c control: the next view's encoding", c.get("control_next_view_equal") is False,
           f"equal {c.get('control_next_view_equal')}")
    want = float(frozen.record(NEW_ARM)["ceilings"]["pastis"])
    got, off = _ceiling(NEW_ARM, SEG), _ceiling(NEW_ARM, SEG, shift=1)
    record("ZU2c the true fold-4 tokens through seg.score = the frozen ceiling", abs(got - want) <= 1e-4,
           f"{got:.6f} against {want:.6f}")
    record("ZU2c control: the tokens one view off", off < want - 0.3, f"{off:.4f}")


def zu2d() -> None:
    import umt_u2_prep as PREP
    os.environ.setdefault("UMT_SCRATCH", str(TMP))
    u1 = {}
    for arm in ("b4375_224", "b15360_224"):
        p = Path("/data/enric/reports/a2_seg/umt/u1") / f"{arm}.json"
        u1[arm] = json.loads(p.read_text())["sets"]["pastis"]["cp"] if p.exists() else None
    for name, (arm, _) in CP.items():
        r = PREP.check_root(arm, name)
        ci = PREP.check_root(arm, name, tamper="input")
        cr = PREP.check_root(arm, name, tamper="remap")
        record(f"ZU2d the CP root {name}", r["pass"], json.dumps(r))
        record(f"ZU2d controls ({name}): an input link moved; two classes' codes swapped",
               not ci["pass"] and not cr["pass"], f"input {ci['inputs_are_the_originals']}; remap "
               f"{cr['pure_blocks_rewritten_to_table']}")
        cp = _ceiling(arm, UMT / name)
        record(f"ZU2d {name}'s fold-4 CP tokens through seg.score (reported)", math.isfinite(cp),
               f"CP ceiling {cp:.6f}; U1's (train_sub table, harness path) {u1[arm]}")


def _seq_check(cfg_name: str, arm: str, overrides: list, label: str) -> None:
    n_in = 7 * 201
    bad, n, ctl = [], 0, []
    for want in ("eval", "train"):
        cs, cb = _compose(cfg_name, CLI + overrides), _compose(PARENT, CLI)
        ds = SD.SegDataset(SD.spec_from_cfg(cs, want), max_length=1605, seed=42, batch=32 if want == "train" else 1)
        db = SD.SegDataset(SD.spec_from_cfg(cb, want), max_length=1605, seed=42, batch=32 if want == "train" else 1)
        if not ds.views.view.equals(db.views.view):
            bad.append((want, "views differ"))
            continue
        for v in [int(x) for x in ds.views.view.values[[0, 7, 100, len(ds.views) - 1]]]:
            s, t = ds.sequence(v), db.sequence(v)
            inputs = all(torch.equal(s[k][:n_in], t[k][:n_in]) for k in ("input_ids", "position_ids", "modality_ids",
                                                                           "attention_mask"))
            same_pos = all(torch.equal(s[k], t[k]) for k in ("position_ids", "modality_ids", "attention_mask"))
            same_lab = torch.equal(s["labels"] != -100, t["labels"] != -100)
            body = s["input_ids"][n_in + 1:n_in + 1 + 196].numpy().astype(np.int64)
            raw = np.asarray(ds.maps[v]).astype(np.int64)
            n_codes = ds.map_size
            codes = np.array_equal(body - ds.map_off, raw)
            in_slot = bool(((body >= ds.map_off) & (body < ds.map_off + n_codes)).all())
            r = (inputs, same_pos, same_lab, codes, in_slot, len(s["input_ids"]) == len(t["input_ids"]))
            if not all(r):
                bad.append((want, v, r))
            n += 1
            tb = t["input_ids"][n_in + 1:n_in + 1 + 196].numpy().astype(np.int64)
            ctl.append(np.array_equal(tb - db.map_off, raw))
    record(f"ZU2e {label}: B1's inputs, positions and label mask; its codes in its slot", not bad and n == 8,
           f"{n} sequences; problems {bad[:3]}")
    record(f"ZU2e control ({label}): B1's aligned block in its place", not any(ctl), f"equal {ctl}")


def zu2e() -> None:
    _seq_check(NEW_CFG, NEW_ARM, [], "U2b umt_b15360")
    _seq_check("eo_seg/s70j_b4375", "b4375_224", [f"seg.root={UMT / 'cp_b4375'}"], "U2a s70j_b4375 on cp_b4375")
    # the CP root's codes really are the CP tokens, not today's
    ds = SD.SegDataset(SD.SegSpec("pastis", "b4375_224", "p7", "val", root=UMT / "cp_b4375"))
    d0 = SD.SegDataset(SD.SegSpec("pastis", "b4375_224", "p7", "val", root=SEG))
    v = ds.views.view.values
    diff = float((np.asarray(ds.maps[v]) != np.asarray(d0.maps[v])).mean())
    record("ZU2e U2a reads the CP tokens (a share of fold-4 tokens differs from today's)", 0.05 < diff < 0.6,
           f"share differing {diff:.3f}")


def _run(tag: str, cfg: str, extra: dict) -> dict:
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_seg/{time.strftime('%Y%m%d_%H%M%S')}_zu2p_{tag}"
    out = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": out.name, "output_dir": rel, "wandb_run_name": out.name, "wandb": "false",
          "finetune.init_from": str(B1_BASE), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
          "lr_scheduler_kwargs.num_decay_steps": "0", "save_steps": "2", "eval_on_start": "false", "eval_steps": "1000",
          "total_batch_size": "2", "per_device_train_batch_size": "1", "logging_steps": "1",
          "dataloader_num_workers": "0", "precision": "fp32", "plateau_stop.enable": "false", "learning_rate": "3e-3",
          "seed": "42", "hydra.run.dir": f"{out}/hydra"}
    ov.update(extra)
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", cfg] + \
        [f"{k}={v}" for k, v in ov.items()]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=7200)
    out.mkdir(parents=True, exist_ok=True)
    log = r.stdout + r.stderr
    (out / "pretrain.log").write_text(log)
    st = out / "trainer_state.json"
    hist = json.loads(st.read_text())["log_history"] if st.exists() else []
    return {"rc": r.returncode, "out": out, "seconds": time.time() - t0, "log": log,
            "losses": [h["loss"] for h in hist if "loss" in h],
            "line": next((ln for ln in log.splitlines() if ln.startswith("seg train:")), "")}


def zu2p() -> None:
    for tag, cfg, arm, extra in (("u2b", NEW_CFG, NEW_ARM, {}),
                                 ("u2a", "eo_seg/s70j_b4375", "b4375_224", {"seg.root": str(UMT / "cp_b4375")})):
        A = _run(tag, cfg, extra)
        ok = (A["rc"] == 0 and f"arm {arm}" in A["line"] and "1605 tokens" in A["line"] and len(A["losses"]) == 2
              and all(math.isfinite(x) for x in A["losses"]))
        record(f"ZU2p {tag} through pretrain.py on CPU", ok,
               f"exit {A['rc']}; losses {A['losses']}; {A['seconds']:.0f} s; '{A['line'][-110:]}'")
    C = _run("short", NEW_CFG, {"max_length": "1604"})
    record("ZU2p control: max_length 1,604", C["rc"] != 0 and "max_length 1604 <" in C["log"], f"exit {C['rc']}")


def zu2r() -> None:
    import step70e_read as RD
    import step70k_read as K
    import umt_u2_read as U
    prior = json.loads(RD.PRIOR.read_text())
    ref = json.loads(Path("/data/enric/reports/a2_seg/step70j/read.json").read_text())["pairs"]
    b1 = np.load(K.gen_dir(K.B1_RUN) / "full_k8" / "per_patch_cm.npy")
    b1cf = RD.test2_of(U.B1_K8_VOTES, prior)["_cf"]

    def nums(run):
        why = []
        k8, cf, _ = U.load_cell(run, prior, why, "replay")
        return why, {"k8_plain": U.pair(k8, b1), "k8_corrected": U.pair(cf, b1cf)}

    def same(got):
        return all(abs(got[m][q] - ref[m]["i_s196_minus_b1"][q]) <= 0.01 for m in got for q in ("delta", "lo95", "hi95"))
    why, got = nums(U.S196[42])
    record("ZU2r the read replayed on S196-s42 = 7.0j's S196 - B1", not why and same(got),
           f"{({m: round(v['delta'], 2) for m, v in got.items()})}; why {why}")
    _, ctl = nums(U.S196[43])
    record("ZU2r control: S196-s43 in its place", not same(ctl), f"{({m: round(v['delta'], 2) for m, v in ctl.items()})}")


CHECKS = {"ZU2a": zu2a, "ZU2b": zu2b, "ZU2c": zu2c, "ZU2d": zu2d, "ZU2e": zu2e, "ZU2p": zu2p, "ZU2r": zu2r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--out", default=str(OUT / "gate.json"))
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    for k, f in CHECKS.items():
        if a.only and k not in a.only.split(","):
            continue
        try:
            f()
        except Exception as e:                                   # noqa: BLE001
            record(f"{k} raised", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
    n_pass = sum(1 for r in RESULTS if r[1] == "PASS")
    print(f"\nZU2: {n_pass}/{len(RESULTS)} PASS")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"results": RESULTS, "pass": n_pass == len(RESULTS), "time": time.ctime()}, indent=1))
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
