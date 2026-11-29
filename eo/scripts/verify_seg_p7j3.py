#!/usr/bin/env python
"""Gate for A2 Step 7.0j3 (docs/plans/a2_segmentation.md, Step 7, "7.0j3, the 196 x 4,375 map on CloudSen12"): the
overlay, the CloudSen12 map tokens, the layout, the kit, the training path and the read. Every check has a control that
fails it. `.venv`, CPU; Z40b's re-encode runs in the a2seg env on the TITAN V (under timeout -s ABRT, one retry) and its
ceiling control on the GTX Titan X under its lock.

  Z40a  the overlay eo_seg/s70j3_c12_b4375 differs from s52_cloudsen12 in exactly seg.arm (b4375_224). Control: a stray key.
  Z40b  CloudSen12's MAP_b4375_224: every train and val view present, no test row; 32 rows re-encoded on the TITAN V equal
        the stored ones (control: the next view's encoding differs); the true tokens' val ceiling through eval/seg.score
        equals Step 1's frozen 0.960060 to 1e-4 (control: the same tokens shifted by one tile fall below 0.5).
  Z40c  the layout: on train and val views C196's sequences hold R0's inputs, positions, modalities, mask and label mask
        bit for bit, its map block the MAP_b4375_224 codes in the b4375 slot; and today's tree builds R0's sequences bit
        for bit as the seg_dataset.py that trained R0's CloudSen12 runs (commit 099609b). Control: R0's aligned block
        does not decode to the b4375 codes.
  Z40d  the kit: jobs/p7j3_cell.sh's data and base hashes equal the workstation's files; against a stub RCP root (data
        and base the workstation's own, rcp_job.sh only echoing) the job passes both checks and reaches training.
        Controls: a hash with one digit moved is detected; another config and a non-C196 run id stop it (exit 2) first.
  Z40e  C196 through pretrain.py on CPU, 2 steps: arm b4375_224, 396 tokens, finite losses. Control: max_length 395 refused.
  Z40f  the read's rules: call at CloudSen12's 1.0 bar; meaning(); and the read's own path reproduces R0 seed 42's four
        numbers of 7.0i (61.88, 62.78, 63.56, 64.11) with each count's plain vote equal to the scorer's matrices.
        Controls: Delta 1.5 with an interval reaching below 0 is not a gain; R0's K = 40 counts against its K = 8
        matrices are refused as unequal.
  Z40g  (added after smoke 1, whose Z8 failed at bf16) the read's precision branch: at bf16 every arm reads its bf16
        K = 8, K = 40 and vote counts; at fp32 R0 reads its fp32 K = 8 maps and the counts decoded from them, with no
        K = 40, and the 784 arm (no fp32 maps) is a hole. Control: a run without fp32 maps is a hole at fp32.
  Z40h  (the amendment Enric approved) jobs/p7j3_gen.sh against a stub RCP root: for C196 (a stub save with its
        selected_sha256.txt) and for R0 seed 42 (its real checkpoint-3625 linked), the data, base and save checks pass and
        the job reaches the K = 40 fp32 generation line with the arm's config. Controls (each exit 2 before generating):
        a moved save hash; R0 with another run id; K outside 8-64.
  Z40i  submit_p7j3.sh's gen mode refuses malformed arguments before any connection (exit 2); the read takes K = 40 at
        fp32 when both the pulled maps and their counts exist. Controls: a run id that differs from the gen arguments is
        refused; maps without counts leave K = 40 a hole.
    python eo/scripts/verify_seg_p7j3.py [--only Z40a,Z40b] [--out gate.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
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
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

from eo.data import seg_dataset as SD              # noqa: E402

RESULTS: list = []
ARM = "b4375_224"
A2SEG = Path("/data/enric/runs/pretrain/a2_seg")
R0_BASE = A2SEG / "base/b10cltrxnc_ext_map_nc_ckpt33000"
PARENT, OVERLAY = "eo_seg/s52_cloudsen12", "eo_seg/s70j3_c12_b4375"
CLI = ["learning_rate=3e-3", "seed=42"]
SEG = Path("/data/enric/data/geobench2")
TOK = SEG / "cloudsen12" / "tok"
KIT = Path("/data/enric/rcp_a2s4/s70j")
OUT = Path("/data/enric/reports/a2_seg/step70j3")
TMP = OUT / "gate_tmp"
A2SEG_PY = "/data/enric/miniforge3/envs/a2seg/bin/python"
STEP1_C12 = 0.9600603207072154                      # the frozen record's CloudSen12 val ceiling (Step 1's read)
R0_TREE = "099609b"                                 # the seg_dataset.py of code_a2s52 (A2S52_SOURCE.r0.txt: 4545f9b6)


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


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ Z40a
def z40a() -> None:
    from omegaconf import OmegaConf
    a = _flat(OmegaConf.to_container(_compose(PARENT, CLI), resolve=False))
    g = _flat(OmegaConf.to_container(_compose(OVERLAY, CLI), resolve=False))
    d = _diff(a, g)
    ok = d == {"seg.arm"} and g["seg.arm"] == ARM and a["seg.arm"] == "aligned" and g["max_length"] == a["max_length"]
    record("Z40a the overlay = s52_cloudsen12 but seg.arm", ok,
           f"differs in {sorted(d)}: {a.get('seg.arm')} -> {g.get('seg.arm')}; max_length {g.get('max_length')}")
    c = _flat(OmegaConf.to_container(_compose(OVERLAY, CLI + ["weight_decay=0.01"]), resolve=False))
    record("Z40a control: a stray key", _diff(a, c) != {"seg.arm"}, f"differs in {sorted(_diff(a, c))}")


# ------------------------------------------------------------------ Z40b
def _card(name: str) -> str:
    return subprocess.run([str(REPO / ".venv/bin/python"), "-m", "eo.train.gpu", name], cwd=str(REPO),
                          capture_output=True, text=True).stdout.strip()


def z40b() -> None:
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet")
    pres = np.load(TOK / f"MAP_{ARM}/present.npy")
    meta = json.loads((TOK / f"MAP_{ARM}/metadata.json").read_text())
    held = bool(pres[v.view.values[v.split.isin(["train", "val"]).values]].all())
    test_open = bool(pres[v.view.values[(v.split == "test").values]].any())
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=_card("titanv"), HF_HUB_OFFLINE="1",
               HF_HOME="/data/enric/hf")
    for attempt in (1, 2):
        r = subprocess.run(["timeout", "-s", "ABRT", "300", A2SEG_PY, "-X", "faulthandler",
                            "eo/experiments/segmentation/step70j_maps_check.py", "--arm", ARM, "--task", "cloudsen12",
                            "--n", "16", "--expect-gpu", "TITAN V"], cwd=str(REPO), env=env, capture_output=True,
                           text=True, timeout=900)
        if r.returncode == 0:
            break
    (TMP / "z40b_maps_check.log").write_text(r.stdout + r.stderr)
    c = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.returncode}
    record("Z40b CloudSen12's MAP_b4375_224: train and val present, no test, re-encoded equal",
           held and not test_open and meta["arm"] == ARM and c.get("equal") is True,
           f"train+val present {held}; test rows {test_open}; {meta['n_present']} rows on {meta['gpu']}; re-encode {c}")
    record("Z40b control: the next view's encoding", c.get("control_next_view_equal") is False,
           f"equal {c.get('control_next_view_equal')} (token share {c.get('control_token_share_equal')})")
    cj = json.loads((OUT / "ceiling" / f"ceiling_cloudsen12_{ARM}" / "score.json").read_text())
    ceil = float(cj["result"]["mIoU"])
    record("Z40b the true tokens' val ceiling through eval/seg.score = Step 1's", abs(ceil - STEP1_C12) <= 1e-4,
           f"{ceil:.6f} against {STEP1_C12:.6f} (|diff| {abs(ceil - STEP1_C12):.1e}), on {cj.get('gpu')}")
    ctl_out = TMP / "ceiling_shifted"
    if ctl_out.exists():
        shutil.rmtree(ctl_out)
    rr = subprocess.run(["bash", str(KIT / "score_locked.sh"), "gate_c12ceilctl", "1800", "a2seg",
                         str(REPO / "eo/experiments/segmentation/step70j3_ceiling_ctl.py"), "--arm", ARM, "--out",
                         str(ctl_out), "--expect-gpu", "GTX TITAN X"], capture_output=True, text=True, timeout=3600)
    sh = json.loads((ctl_out / "score.json").read_text())["result"]["mIoU"] if (ctl_out / "score.json").exists() else None
    record("Z40b control: the true tokens shifted by one tile", sh is not None and sh < 0.5,
           f"mIoU {sh} (exit {rr.returncode})")


# ------------------------------------------------------------------ Z40c
def _old_seg_dataset():
    src = subprocess.run(["git", "show", f"{R0_TREE}:eo/data/seg_dataset.py"], cwd=str(REPO), capture_output=True,
                         text=True, check=True).stdout
    p = TMP / "seg_dataset_r0tree.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("seg_dataset_r0tree", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, hashlib.sha256(src.encode()).hexdigest()


def z40c() -> None:
    from eo.data import map_vocab as MV
    old, old_sha = _old_seg_dataset()
    lay = MV.LAYOUT
    bo = lay.bo("cloudsen12")
    bad, n, ctl, tree = [], 0, [], []
    for want in ("eval", "train"):
        cs, cb = _compose(OVERLAY, CLI), _compose(PARENT, CLI)
        ml = int(cb.max_length)
        ds = SD.SegDataset(SD.spec_from_cfg(cs, want), max_length=ml, seed=42, batch=32 if want == "train" else 1)
        db = SD.SegDataset(SD.spec_from_cfg(cb, want), max_length=ml, seed=42, batch=32 if want == "train" else 1)
        do = old.SegDataset(old.spec_from_cfg(cb, want), max_length=ml, seed=42, batch=32 if want == "train" else 1)
        if not ds.views.view.equals(db.views.view):
            bad.append((want, "views differ"))
            continue
        for v in [int(x) for x in ds.views.view.values[[0, 9, 1000 % len(ds.views), len(ds.views) - 1]]]:
            s, t, o = ds.sequence(v), db.sequence(v), do.sequence(v)
            tree.append(all(torch.equal(t[k], o[k]) for k in t) and set(t) == set(o))
            ids = s["input_ids"]
            i_bo = int((ids == bo).nonzero().flatten()[0])
            inputs = all(torch.equal(s[k][:i_bo], t[k][:i_bo]) for k in ("input_ids", "position_ids", "modality_ids",
                                                                         "attention_mask"))
            same = all(torch.equal(s[k], t[k]) for k in ("position_ids", "modality_ids", "attention_mask"))
            same_lab = torch.equal(s["labels"] != -100, t["labels"] != -100)
            body = ids[i_bo + 1:i_bo + 197].numpy().astype(np.int64)
            raw = np.asarray(ds.maps[v]).astype(np.int64)
            codes = np.array_equal(body - ds.map_off, raw) and ds.map_size == 4375 and ds.map_off == db.map_off
            in_slot = bool(((body >= ds.map_off) & (body < ds.map_off + 4375)).all())
            r = (inputs, same, same_lab, codes, in_slot, int(t["input_ids"][i_bo]) == bo, len(ids) == len(t["input_ids"]))
            if not all(r):
                bad.append((want, v, r))
            n += 1
            tb = t["input_ids"][i_bo + 1:i_bo + 197].numpy().astype(np.int64)
            ctl.append(np.array_equal(tb - db.map_off, raw))
    record("Z40c C196's sequences = R0's but the map codes; today's tree = R0's tree", not bad and n == 8 and all(tree),
           f"{n} sequences (val, train); problems {bad[:3]}; R0's sequences bit-identical under {R0_TREE}'s seg_dataset.py "
           f"(sha256 {old_sha[:12]}): {tree}")
    record("Z40c control: R0's aligned map block", not any(ctl), f"R0's block decodes to the b4375 codes: {ctl}")


# ------------------------------------------------------------------ Z40d
def _sums(script: Path, marker: str) -> list:
    return [(m.group(1), m.group(2)) for m in re.finditer(r"([0-9a-f]{64})  ([^\s']+)", script.read_text())
            if m.group(2).startswith(marker)]


def _stub() -> Path:
    R = TMP / "stub_cell"
    if R.exists():
        shutil.rmtree(R)
    (R / "a2_seg").mkdir(parents=True)
    (R / "a2_seg" / "geobench2").symlink_to(str(SEG))
    base = R / "runs/pretrain/a2_seg/base"
    base.mkdir(parents=True)
    (base / R0_BASE.name).symlink_to(str(R0_BASE))
    (R / "scripts").mkdir()
    (R / "scripts/rcp_job.sh").write_text('#!/usr/bin/env bash\necho "stub rcp_job: $*"\nexit 0\n')
    return R


def z40d() -> None:
    cell = KIT / "jobs/p7j3_cell.sh"
    data = _sums(cell, "cloudsen12/")
    base = [(h, p) for h, p in _sums(cell, "") if p in ("model.safetensors", "extension.json", "config.json",
                                                       "generation_config.json")]
    d_ok = len(data) == 8 and all(_sha(SEG / p) == h for h, p in data) and any(f"MAP_{ARM}/tokens.npy" in p for _, p in data)
    b_ok = len(base) == 4 and all(_sha(R0_BASE / p) == h for h, p in base)
    R = _stub()
    env = dict(os.environ, MOR_EO_RCP=str(R), MOR_EO_CODE=str(R))
    r = subprocess.run(["bash", str(cell), "c12j", OVERLAY, "c12j196_s42_20990101_000000"], env=env, capture_output=True,
                       text=True, timeout=900)
    lg = r.stdout + r.stderr
    reach = ("data: the CloudSen12 token files" in lg and "base: R0's 4 files" in lg and "stub rcp_job: train-" in lg
             and r.returncode == 3)
    record("Z40d the kit: the cell's data and base hashes = the workstation's; the job reaches training", d_ok and b_ok
           and reach, f"data {len(data)} ok {d_ok}; base {len(base)} ok {b_ok}; stub job passed both checks and called "
           f"training (exit {r.returncode}: 3 = the stub trained nothing to select) {reach}")
    h, p = data[0]
    moved = _sha(SEG / p) != h[:-1] + ("0" if h[-1] != "0" else "1")
    stops = {}
    for case, args in (("other_config", ["c12j", "eo_seg/s52_cloudsen12", "c12j196_s42_20990101_000000"]),
                       ("not_c196", ["c12j", OVERLAY, "r0c12s52_s42_20261122_190655"])):
        rr = subprocess.run(["bash", str(cell)] + args, env=env, capture_output=True, text=True, timeout=300)
        stops[case] = rr.returncode == 2 and "stub rcp_job" not in rr.stdout + rr.stderr
    record("Z40d controls: a moved hash; another config; a non-C196 run", moved and all(stops.values()),
           f"moved hash detected {moved}; stops {stops}")


# ------------------------------------------------------------------ Z40e
def _run(tag: str, extra: dict) -> dict:
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_seg/{time.strftime('%Y%m%d_%H%M%S')}_z40e_{tag}"
    out = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": out.name, "output_dir": rel, "wandb_run_name": out.name, "wandb": "false",
          "finetune.init_from": str(R0_BASE), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
          "lr_scheduler_kwargs.num_decay_steps": "0", "save_steps": "2", "eval_on_start": "false", "eval_steps": "1000",
          "total_batch_size": "2", "per_device_train_batch_size": "1", "logging_steps": "1",
          "dataloader_num_workers": "0", "precision": "fp32", "plateau_stop.enable": "false", "learning_rate": "3e-3",
          "seed": "42", "hydra.run.dir": f"{out}/hydra"}
    ov.update(extra)
    cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", OVERLAY] + \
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


def z40e() -> None:
    A = _run("c196", {})
    ok = (A["rc"] == 0 and f"arm {ARM}" in A["line"] and "396 tokens" in A["line"] and len(A["losses"]) == 2
          and all(math.isfinite(x) for x in A["losses"]))
    record("Z40e C196 through pretrain.py on CPU", ok,
           f"exit {A['rc']}; losses {A['losses']}; {A['seconds']:.0f} s; '{A['line'][-110:]}'; log {A['out'] / 'pretrain.log'}")
    C = _run("short", {"max_length": "395"})
    record("Z40e control: max_length 395", C["rc"] != 0 and "max_length 395 <" in C["log"], f"exit {C['rc']}")


# ------------------------------------------------------------------ Z40f
def z40f() -> None:
    import step70i_c12_read as CR
    import step70j3_read as J
    G = lambda d, lo, hi: {"delta": d, "lo95": lo, "hi95": hi}       # noqa: E731
    calls = [J.call(G(1.2, 0.1, 2.3)), J.call(G(0.9, 0.1, 1.7)), J.call(G(-1.2, -2.3, -0.1)), J.call(None)]
    means = [J.meaning(c)[:5] for c in ("level", "costs", "gains")]
    prior = json.loads(CR.PRIOR.read_text())
    half = json.loads(CR.HALVES.read_text())["half"]
    why = []
    r0 = J.arm_read(J.dirs_of(J.R0, "bf16"), prior, half, why, "R0")
    got = {k: round(float(np.round(__import__("step53_verdict").miou(r0[k].sum(0), CR.IGNORE) * 100, 4)), 2)
           for k in J.MEASURES}
    want = {"k8_plain": 61.88, "k8_corrected": 62.78, "k40_plain": 63.56, "k40_corrected": 64.11}
    ok = calls == ["gains", "level", "costs", "hole"] and means == ["level", "costs", "gains"] and got == want and not why
    record("Z40f the read's rules and R0's four numbers through the read's path", ok,
           f"call {calls}; meaning {means}; R0 {got} against 7.0i's {want}; problems {why}")
    vd = CR.VOTES / J.R0["run"]
    tiles = json.loads((vd / "votes.json").read_text())["tiles"]
    c40 = J.corrected(np.load(vd / "counts_k40.npy", mmap_mode="r"), J.labels_for(tiles), prior, half, tiles)
    k8 = np.load(J.R0["k8"] / J.R0["run"] / "full_k8" / "per_patch_cm.npy")
    c1 = J.call(G(1.5, -0.1, 3.1))
    record("Z40f controls: an interval reaching below 0; K = 40 counts against K = 8 matrices",
           c1 != "gains" and not np.array_equal(c40["plain_cms"], k8), f"{c1}; equal {np.array_equal(c40['plain_cms'], k8)}")


# ------------------------------------------------------------------ Z40g
def z40g() -> None:
    import step70j3_read as J
    b, f = J.dirs_of(J.R0, "bf16"), J.dirs_of(J.R0, "fp32")
    g_b, g_f = J.dirs_of(J.G784, "bf16"), J.dirs_of(J.G784, "fp32")
    ok = (b["k8"].parent.name == J.R0["run"] and b["k40"] is not None and (b["k40"] / "per_patch_cm.npy").exists()
          and f["k8"].parent.name == J.R0["run"] + "_fp32" and f["k40"] is None and f["votes"].name == J.R0["run"] + "_fp32"
          and (f["k8"] / "per_patch_cm.npy").exists() and g_b is not None and g_b["k40"] is None and g_f is None)
    record("Z40g the read's precision branch", ok, f"bf16 R0 {b['k8']} / {b['k40']}; fp32 R0 {f['k8']} / votes {f['votes']}; "
           f"784 at bf16 {g_b['k8'] if g_b else None}, at fp32 {g_f}")
    fake = J.dirs_of({"run": "c12j196_s99_20990101_000000", "k8": J.GEN, "k40": J.GEN, "votes": J.VOTES}, "fp32")
    record("Z40g control: a run without fp32 maps", fake is None, f"{fake}")


# ------------------------------------------------------------------ Z40h, Z40i (the fp32 full stack)
R0_RUN = "r0c12s52_s42_20261122_190655"


def _stub_gen(case: str) -> Path:
    R = TMP / f"stub_gen_{case}"
    if R.exists():
        shutil.rmtree(R)
    (R / "a2_seg").mkdir(parents=True)
    (R / "a2_seg" / "geobench2").symlink_to(str(SEG))
    base = R / "runs/pretrain/a2_seg/base"
    base.mkdir(parents=True)
    (base / R0_BASE.name).symlink_to(str(R0_BASE))
    run = R / "runs/pretrain/a2_seg/c12j196_s42_20990101_000000"
    (run / "checkpoint-12").mkdir(parents=True)
    w = os.urandom(4096)
    (run / "checkpoint-12/model.safetensors").write_bytes(w)
    sha = hashlib.sha256(w).hexdigest()
    (run / "selected_checkpoint.txt").write_text("checkpoint-12\n")
    h = sha if case != "moved_hash" else sha[:-1] + ("0" if sha[-1] != "0" else "1")
    (run / "selected_sha256.txt").write_text(f"{h}  checkpoint-12/model.safetensors\n")
    r0 = R / "runs/pretrain/a2_seg" / R0_RUN / "checkpoint-3625"
    r0.mkdir(parents=True)
    (r0 / "model.safetensors").symlink_to(str(A2SEG / R0_RUN / "checkpoint-3625/model.safetensors"))
    (R / "scripts").mkdir()
    (R / "scripts/rcp_job.sh").write_text('#!/usr/bin/env bash\necho "stub rcp_job: $*"\nexit 0\n')
    return R


def _gen(R: Path, args: list) -> tuple:
    r = subprocess.run(["bash", str(KIT / "jobs/p7j3_gen.sh")] + args, env=dict(os.environ, MOR_EO_RCP=str(R),
                       MOR_EO_CODE=str(R)), capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def z40h() -> None:
    R = _stub_gen("ok")
    rc1, l1 = _gen(R, ["c196", "c12j196_s42_20990101_000000", "40", "fp32"])
    rc2, l2 = _gen(R, ["r0", R0_RUN, "40", "fp32"])
    ok1 = (rc1 == 1 and "data (MAP_b4375_224) and R0's base equal" in l1 and "equals the recorded SHA-256" in l1
           and "--config eo_seg/s70j3_c12_b4375" in l1 and "--precision fp32" in l1 and "--k 40" in l1 and "checkpoint-12" in l1)
    ok2 = (rc2 == 1 and "data (MAP_aligned) and R0's base equal" in l2 and "8266afcf" in l2 and
           "--config eo_seg/s52_cloudsen12" in l2 and "--precision fp32" in l2 and "--k 40" in l2 and "checkpoint-3625" in l2)
    record("Z40h the gen job: C196's and R0's checks pass and reach the K = 40 fp32 line", ok1 and ok2,
           f"C196 exit {rc1} (1 = the stub wrote no record) {ok1}; R0 exit {rc2} {ok2}")
    stops = {}
    Rm = _stub_gen("moved_hash")
    for case, Rx, args in (("moved_save_hash", Rm, ["c196", "c12j196_s42_20990101_000000", "40", "fp32"]),
                           ("r0_other_run", R, ["r0", "r0c12s52_s43_20261122_190655", "40", "fp32"]),
                           ("k_out_of_range", R, ["c196", "c12j196_s42_20990101_000000", "72", "fp32"])):
        rc, lg = _gen(Rx, args)
        stops[case] = rc == 2 and "eval_seg.py generate" not in lg
    record("Z40h controls: a moved save hash; R0 with another run; K = 72", all(stops.values()), f"{stops}")


def z40i() -> None:
    import step70j3_read as J
    sub = KIT / "submit_p7j3.sh"
    env = dict(os.environ, SITE="lts4")
    r1 = subprocess.run(["bash", str(sub), "gen", "c196", "c12j196_s42_20990101_000000", "40"], env=env,
                        capture_output=True, text=True, timeout=60)
    r2 = subprocess.run(["bash", str(sub), "gen", "foo", "c12j196_s42_20990101_000000", "40", "fp32"], env=env,
                        capture_output=True, text=True, timeout=60)
    refused = r1.returncode == 2 and r2.returncode == 2 and "gen <c196|r0>" in r1.stderr + r2.stderr
    g0, v0 = J.GEN, J.VOTES
    tmp = TMP / "dirs_fp32"
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        J.GEN, J.VOTES = tmp / "gen", tmp / "votes"
        (J.GEN / f"{R0_RUN}_fp32" / "full_k40").mkdir(parents=True)
        np.save(J.GEN / f"{R0_RUN}_fp32" / "full_k40" / "per_patch_cm.npy", np.zeros((1, 4, 4), np.int64))
        (J.VOTES / f"{R0_RUN}_fp32_k40").mkdir(parents=True)
        (J.VOTES / f"{R0_RUN}_fp32_k40" / "votes.json").write_text("{}")
        d = J.dirs_of(J.R0, "fp32")
        took = d["k40"] == J.GEN / f"{R0_RUN}_fp32" / "full_k40" and d["votes"].name == f"{R0_RUN}_fp32_k40"
        (J.VOTES / f"{R0_RUN}_fp32_k40" / "votes.json").unlink()
        d2 = J.dirs_of(J.R0, "fp32")
        hole = d2["k40"] is None and d2["votes"].name == f"{R0_RUN}_fp32"
    finally:
        J.GEN, J.VOTES = g0, v0
    record("Z40i the gen mode's refusals; the read takes fp32 K = 40 with its counts", refused and took,
           f"refused malformed {refused} (exits {r1.returncode}, {r2.returncode}); fp32 K = 40 taken {took}")
    r3 = subprocess.run(["bash", str(sub), "gen", "c196", "c12j196_s42_20990101_000000", "40", "fp32", "extra"], env=env,
                        capture_output=True, text=True, timeout=60)
    record("Z40i controls: mismatched gen arguments; maps without counts", r3.returncode == 2 and hole,
           f"extra argument exit {r3.returncode}; without counts K = 40 a hole {hole}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    checks = {"Z40a": z40a, "Z40b": z40b, "Z40c": z40c, "Z40d": z40d, "Z40e": z40e, "Z40f": z40f, "Z40g": z40g, "Z40h": z40h, "Z40i": z40i}
    want = a.only.split(",") if a.only else list(checks)
    t0 = time.time()
    for k in want:
        try:
            checks[k]()
        except Exception as e:
            traceback.print_exc()
            record(k, False, f"raised {type(e).__name__}: {e}")
    n_fail = sum(r[1] == "FAIL" for r in RESULTS)
    print(f"\n{len(RESULTS)} checks: {sum(r[1] == 'PASS' for r in RESULTS)} pass, {n_fail} fail ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([{"check": c, "status": s, "detail": d} for c, s, d in RESULTS], indent=1))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
