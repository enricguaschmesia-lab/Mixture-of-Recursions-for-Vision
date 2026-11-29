#!/usr/bin/env python
"""Gate for A2 Step 7.0j (docs/plans/a2_segmentation.md, Step 7, "7.0j, a 196-token map with E784's codebook size, on
PASTIS-7"): the arm, its map tokens, the layout, the training path, the kit and the read. Every check has a control that
fails it. `.venv`, CPU; Z39c's re-encodes run as subprocesses in the a2seg env on the TITAN V (each under
timeout -s ABRT, one retry: the card stalls with no identifiable op).

  Z39a  the overlay eo_seg/s70j_b4375 differs from s70_p7 in exactly seg.arm (b4375_224). Control: a stray key.
  Z39b  the arm: map_vocab.spec = (4,375, 196, 14), its ids the aligned slot's first 4,375, the layout valid and equal to
        B1's base's extension.json record (gate Z4's); frozen.verify re-hashes every file of diag_B_b224_4375_long, the
        record names 196 tokens, 4,375 codes, a 14 x 14 grid, band diag and the bar exception; frozen.load gives a
        tokenizer of 4,375 codes at 224 px. Controls: a copy of the frozen record with one weight hash digit moved fails
        verify; map_block refuses code 4,375.
  Z39c  the map tokens: today's MAP_b4375_224 holds every PASTIS train and val view; 32 rows re-encoded on the TITAN V
        equal the stored ones (control: the next view's encoding differs); the TTA root's MAP_b4375_224 holds 3,856
        rows, its k = 0 rows equal today's, 16 new rows re-encoded equal (control: encoded at k = 0 they differ); the true
        tokens of every orientation, decoded and brought back, score within 0.005 of k = 0's (control: not brought back).
  Z39d  the layout: on train and val views S196's sequences hold B1's inputs bit for bit (input_ids, position_ids,
        modality_ids, attention_mask over 7 x 201 tokens), its map block at B1's positions and labels, its map ids the
        MAP_b4375_224 codes in the new slot. Control: B1's (aligned) map block does not decode to the b4375 codes.
  Z39e  the kit: the data hashes written into jobs/p7j_cell.sh and jobs/p7j_stack.sh equal the workstation's files; the
        stack job, against a stub RCP root, finds S196's save by its records and reaches the generation line with
        eo_seg/s70j_b4375. Controls: a hash with one digit moved fails the check; a moved selected_sha256.txt and a
        non-S196 run id each stop the job (exit 2) before generating.
  Z39f  the read's rules: step70k_read.call at B1's 1.2 bar; pattern() on all nine (i, ii) cases; the measure labels and
        their robustness. Controls: Delta 1.5 with an interval reaching below 0 is not a gain; (gains, costs) is not
        "explains the gap".
  Z39p  S196 through pretrain.py on CPU, 2 steps: arm b4375_224, 1,605 tokens, finite losses. Control: max_length 1,604
        is refused.
  Z39g  (7.0j2) the read with E784's references given explicitly (seed 42's) reproduces 7.0j's read.json number for
        number. Control: seed 43's references change the E784 column.
  Z39h  (7.0j2) runner_p7j.sh in its dry mode: seed 43 has its own state, log, read directory and E784-s43's references
        and writes nothing. Controls: seed 42's finished queue is refused (exit 3); a seed without an E784 run (44) too.
    python eo/scripts/verify_seg_p7j.py [--only Z39a,Z39b] [--out gate.json]
"""
from __future__ import annotations

import argparse
import hashlib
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
B1_BASE = A2SEG / "base/b10cltrxnct_ext_map_nc_ckpt2960"
PARENT, OVERLAY = "eo_seg/s70_p7", "eo_seg/s70j_b4375"
B1_CLI = ["learning_rate=3e-3", "seed=42"]
SEG = Path("/data/enric/data/geobench2")
TTA = Path("/data/enric/data/geobench2_tta")
TODAY = SEG / "pastis" / "tok"
KIT = Path("/data/enric/rcp_a2s4/s70j")
OUT = Path("/data/enric/reports/a2_seg/step70j")
TMP = OUT / "gate_tmp"
A2SEG_PY = "/data/enric/miniforge3/envs/a2seg/bin/python"
TRUTH = "tta_truth_b4375"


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


# ------------------------------------------------------------------ Z39a
def z39a() -> None:
    from omegaconf import OmegaConf
    a = _flat(OmegaConf.to_container(_compose(PARENT, B1_CLI), resolve=False))
    g = _flat(OmegaConf.to_container(_compose(OVERLAY, B1_CLI), resolve=False))
    d = _diff(a, g)
    ok = d == {"seg.arm"} and g["seg.arm"] == ARM and a["seg.arm"] == "aligned" and g["max_length"] == 1605
    record("Z39a the overlay = s70_p7 but seg.arm", ok, f"differs in {sorted(d)}: {a.get('seg.arm')} -> {g.get('seg.arm')}; "
           f"max_length {g.get('max_length')}")
    c = _flat(OmegaConf.to_container(_compose(OVERLAY, B1_CLI + ["weight_decay=0.01"]), resolve=False))
    record("Z39a control: a stray key", _diff(a, c) != {"seg.arm"}, f"differs in {sorted(_diff(a, c))}")


# ------------------------------------------------------------------ Z39b
def z39b() -> None:
    from eo.data import map_vocab as MV
    from eo.maps import frozen
    lay = MV.LAYOUT
    ext = json.loads((B1_BASE / "extension.json").read_text())
    ext_map = ext.get("map_vocab") or ext.get("map_layout") or {}
    same_ext = ext_map == json.loads(json.dumps(lay.record()))
    off, n = lay.slot(ARM)
    slot_ok = MV.spec(ARM) == (4375, 196, 14) and (off, n) == (lay.slots["aligned"][0], 4375)
    sums = frozen.verify(ARM)
    rec = frozen.record(ARM)
    rec_ok = (rec["tokens"] == 196 and rec["n_codes"] == 4375 and list(rec["grid"]) == [14, 14] and rec["band"] == "diag"
              and "bar_exception" in rec and frozen.ALL[ARM] == "diag_B_b224_4375_long")
    tok = frozen.load(ARM, "cpu")
    tok_ok = tok.n_codes == 4375 and tok.input_size == 224
    ok = slot_ok and not MV.layout_problems(lay) and same_ext and rec_ok and tok_ok
    record("Z39b the arm, its slot and its frozen record", ok,
           f"spec {MV.spec(ARM)}, slot ({off}, {n}) = aligned's first 4,375 {slot_ok}; layout problems "
           f"{MV.layout_problems(lay)}; = extension.json's record {same_ext}; frozen files re-hashed {len(sums)}; record "
           f"{rec_ok} (passes {rec.get('passes')}, ceilings {rec.get('ceilings')}); tokenizer {tok.n_codes} codes at "
           f"{tok.input_size} px from {tok.frozen['loader_source']}")
    # control 1: a copy whose SHA256SUMS moves one digit of the weights' hash
    dst = TMP / "frozen_ctl"
    if dst.exists():
        shutil.rmtree(dst)
    src = frozen.FROZEN / frozen.ALL[ARM]
    shutil.copytree(src, dst / frozen.ALL[ARM])
    for p in (dst / frozen.ALL[ARM]).rglob("*"):
        p.chmod(p.stat().st_mode | 0o200)
    s = dst / frozen.ALL[ARM] / "SHA256SUMS"
    lines = s.read_text().splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.split()[1].startswith("weights/"))
    h, rel = lines[i].split(maxsplit=1)
    lines[i] = f"{h[:-1]}{'0' if h[-1] != '0' else '1'}  {rel}"
    s.write_text("\n".join(lines) + "\n")
    saved = frozen.FROZEN
    try:
        frozen.FROZEN = dst
        frozen.verify(ARM)
        moved = False
    except RuntimeError:
        moved = True
    finally:
        frozen.FROZEN = saved
    try:
        lay.map_block(ARM, "pastis", [4375] + [0] * 195)
        refused = False
    except ValueError:
        refused = True
    record("Z39b controls: a moved weight hash; code 4,375", moved and refused,
           f"verify refused the moved hash {moved}; map_block refused code 4,375 {refused}")


# ------------------------------------------------------------------ Z39c
def _a2seg(args: list, card: str = "titanv") -> dict:
    gpu = subprocess.run([str(REPO / ".venv/bin/python"), "-m", "eo.train.gpu", card], cwd=str(REPO),
                         capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
               HF_HOME="/data/enric/hf")
    for attempt in (1, 2):
        r = subprocess.run(["timeout", "-s", "ABRT", "300", A2SEG_PY, "-X", "faulthandler"] + args, cwd=str(REPO),
                           env=env, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            break
    (TMP / f"z39c_{Path(args[0]).stem}_{args[2] if len(args) > 2 else ''}.log").write_text(r.stdout + r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.returncode, "attempts": attempt}


def z39c() -> None:
    import pandas as pd
    import step70e_read as RD
    import step70f_read as F
    from step4_score import per_patch_cm
    from step52_read import IGNORE
    from step53_verdict import miou
    v = pd.read_parquet(TODAY / "views.parquet")
    pres = np.load(TODAY / f"MAP_{ARM}/present.npy")
    meta = json.loads((TODAY / f"MAP_{ARM}/metadata.json").read_text())
    want = v.split.isin(["train", "val"]).values
    held = bool(pres[v.view.values[want]].all()) and meta["arm"] == ARM and int(meta["frozen"]["tokens"]) == 196
    test_open = bool(pres[v.view.values[v.split.values == "test"]].any())
    c = _a2seg(["eo/experiments/segmentation/step70j_maps_check.py", "--arm", ARM, "--n", "16", "--expect-gpu", "TITAN V"])
    record("Z39c today's MAP_b4375_224: every train and val view, re-encoded equal", held and not test_open
           and c.get("equal") is True, f"train+val all present {held}; test rows written {test_open}; re-encode {c}")
    record("Z39c control: the next view's encoding", c.get("control_next_view_equal") is False,
           f"equal {c.get('control_next_view_equal')} (token share {c.get('control_token_share_equal')})")
    tok = TTA / "pastis" / "tok"
    copy = json.loads((tok / "tta_copy.json").read_text())["map"]
    new, old = np.load(tok / f"MAP_{ARM}/tokens.npy", mmap_mode="r"), np.load(TODAY / f"MAP_{ARM}/tokens.npy",
                                                                             mmap_mode="r")
    rows = np.array(sorted(int(k) for k in copy))
    k0 = np.array_equal(new[rows], old[[copy[str(r)] for r in rows]])
    tp = np.load(tok / f"MAP_{ARM}/present.npy")
    t = _a2seg(["eo/experiments/segmentation/step70e_tta_tokens.py", "--part", "check_maps", "--arm", ARM])
    ok = new.shape == (3856, 196) and tp.all() and k0 and t.get("equal") is True
    record("Z39c the TTA root's MAP_b4375_224", bool(ok), f"rows {new.shape}, all present {bool(tp.all())}; k = 0 rows = "
           f"today's {k0}; new rows re-encoded {t}")
    record("Z39c control: the same maps encoded at k = 0", t.get("control_k0_equal") is False,
           f"equal {t.get('control_k0_equal')} (token share {t.get('control_k0_token_share_equal')})")
    ceil = F.truth_ceilings(TRUTH)
    tm, tv, _ = RD.load_maps(TRUTH)
    ks = np.asarray(tv["k"])
    raw = {}
    for k in range(1, 8):
        r = np.where(ks == k)[0]
        lab = RD.labels_for([tv["sample_id"][i] for i in r])
        raw[k] = miou(per_patch_cm(np.stack([np.asarray(tm[i, 0]) for i in r]), lab, 20, IGNORE["pastis"]).sum(0),
                      IGNORE["pastis"])
    record("Z39c the true b4375 tokens of every orientation, brought back", all(abs(x - ceil[0]) <= 0.005
                                                                                for x in ceil.values()),
           f"by k {({k: round(x, 4) for k, x in ceil.items()})}")
    record("Z39c control: not brought back", all(x < ceil[0] - 0.1 for x in raw.values()),
           f"by k {({k: round(x, 4) for k, x in raw.items()})}")


# ------------------------------------------------------------------ Z39d
def z39d() -> None:
    n_in = 7 * 201
    bad, n, ctl = [], 0, []
    for want in ("eval", "train"):
        cs, cb = _compose(OVERLAY, B1_CLI), _compose(PARENT, B1_CLI)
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
            codes = np.array_equal(body - ds.map_off, raw) and ds.map_off == db.map_off and ds.map_size == 4375
            in_slot = bool(((body >= ds.map_off) & (body < ds.map_off + 4375)).all())
            bo_eo = (int(s["input_ids"][n_in]) == int(t["input_ids"][n_in])
                     and int(s["input_ids"][n_in + 197]) == int(t["input_ids"][n_in + 197]))
            r = (inputs, same_pos, same_lab, codes, in_slot, bo_eo, len(s["input_ids"]) == len(t["input_ids"]))
            if not all(r):
                bad.append((want, v, r))
            n += 1
            tb = t["input_ids"][n_in + 1:n_in + 1 + 196].numpy().astype(np.int64)
            ctl.append(np.array_equal(tb - db.map_off, raw))
    record("Z39d S196's sequences = B1's inputs, positions and labels, the new map codes in the new slot", not bad and n == 8,
           f"{n} sequences (val, train): inputs bit for bit, positions/modalities/mask, label mask, codes = MAP_{ARM}, in "
           f"slot, BO/EO_MAP; problems {bad[:3]}")
    record("Z39d control: B1's aligned map block", not any(ctl), f"B1's block decodes to the b4375 codes: {ctl}")


# ------------------------------------------------------------------ Z39e
def _sums_in(script: Path, marker: str) -> list:
    """The 'sha  path' lines of a job script's heredoc or quoted list that name files under `marker`."""
    return [(m.group(1), m.group(2)) for m in re.finditer(r"([0-9a-f]{64})  ([^\s']+)", script.read_text())
            if m.group(2).startswith(marker)]


def _stub(case: str) -> Path:
    R = TMP / f"stub_{case}"
    if R.exists():
        shutil.rmtree(R)
    (R / "a2_seg").mkdir(parents=True)
    (R / "a2_seg" / "geobench2_tta").symlink_to(str(TTA))
    base = R / "runs/pretrain/a2_seg/base"
    base.mkdir(parents=True)
    (base / B1_BASE.name).symlink_to(str(B1_BASE))
    run = R / "runs/pretrain/a2_seg/p7j196_s42_20990101_000000"
    (run / "checkpoint-12").mkdir(parents=True)
    w = os.urandom(4096)
    (run / "checkpoint-12/model.safetensors").write_bytes(w)
    sha = hashlib.sha256(w).hexdigest()
    (run / "selected_checkpoint.txt").write_text("checkpoint-12\n")
    h = sha if case != "moved_hash" else sha[:-1] + ("0" if sha[-1] != "0" else "1")
    (run / "selected_sha256.txt").write_text(f"{h}  checkpoint-12/model.safetensors\n")
    (R / "scripts").mkdir()
    (R / "scripts/rcp_job.sh").write_text('#!/usr/bin/env bash\necho "stub rcp_job: $*"\nexit 0\n')
    return R


def z39e() -> None:
    cell, stack = KIT / "jobs/p7j_cell.sh", KIT / "jobs/p7j_stack.sh"
    cs, ss = _sums_in(cell, "pastis/"), _sums_in(stack, "pastis/")
    cell_ok = len(cs) == 11 and all(_sha(SEG / p) == h for h, p in cs) and any(f"MAP_{ARM}/tokens.npy" in p for _, p in cs)
    stack_ok = len(ss) == 8 and all(_sha(TTA / p) == h for h, p in ss) and any(f"MAP_{ARM}/tokens.npy" in p for _, p in ss)
    R = _stub("ok")
    env = dict(os.environ, MOR_EO_RCP=str(R), MOR_EO_CODE=str(R))
    r = subprocess.run(["bash", str(stack), "gatestack", "p7j196_s42_20990101_000000"], env=env, capture_output=True,
                       text=True, timeout=600)
    log = (R / "runs/joblogs/gen-gatestack.log")
    lg = (log.read_text() if log.exists() else "") + r.stdout + r.stderr
    reach = ("equal the recorded SHA-256" in lg and "eval_seg.py generate --config eo_seg/s70j_b4375" in lg
             and "checkpoint-12" in lg and r.returncode == 1)
    record("Z39e the kit: job scripts' data hashes = the workstation's; the stack job finds S196's save", cell_ok and stack_ok
           and reach, f"cell {len(cs)} hashes ok {cell_ok}; stack {len(ss)} ok {stack_ok}; stack job reached the "
           f"generation with s70j_b4375 (exit {r.returncode}, 1 = the stub wrote no record) {reach}")
    h, p = cs[0]
    moved = _sha(SEG / p) != (h[:-1] + ("0" if h[-1] != "0" else "1"))
    stops = {}
    for case, rid in (("moved_hash", "p7j196_s42_20990101_000000"), ("ok2", "p7e784_s42_20261127_004451")):
        Rc = _stub(case)
        rr = subprocess.run(["bash", str(stack), "gatestack", rid], env=dict(os.environ, MOR_EO_RCP=str(Rc),
                            MOR_EO_CODE=str(Rc)), capture_output=True, text=True, timeout=600)
        lc = Rc / "runs/joblogs/gen-gatestack.log"
        stops[case] = rr.returncode == 2 and "eval_seg.py generate" not in ((lc.read_text() if lc.exists() else "") + rr.stdout)
    record("Z39e controls: a moved data hash; a moved save hash; a non-S196 run", moved and all(stops.values()),
           f"moved data hash detected {moved}; stops {stops}")


# ------------------------------------------------------------------ Z39f
def z39f() -> None:
    import step70j_read as J
    import step70k_read as K
    G = lambda d, lo, hi: {"delta": d, "lo95": lo, "hi95": hi}       # noqa: E731
    calls = [K.call(G(1.5, 0.2, 2.8)), K.call(G(1.0, 0.1, 1.9)), K.call(G(-1.5, -2.8, -0.2)), K.call(None)]
    P = {(i, ii): J.pattern(i, ii) for i in ("gains", "level", "costs") for ii in ("gains", "level", "costs")}
    want = {("gains", "level"): "the codebook explains the gap", ("gains", "costs"): "the codebook explains part of it",
            ("gains", "gains"): "more than the gap: at 4,375 codes, 196 tokens beat 784"}
    p_ok = (all(P[k] == v for k, v in want.items())
            and all(P[("level", ii)] == "the codebook explains none of it" for ii in ("gains", "level", "costs"))
            and all(P[("costs", ii)].endswith("a small codebook hurts at 196 tokens") for ii in ("gains", "level", "costs"))
            and J.pattern("hole", "level") == "hole")
    c = {m: {"i": "gains", "ii": "costs"} for m in J.MEASURES}
    L1 = J.labels_for_measures(c)
    c["stack"] = {"i": "gains", "ii": "level"}
    L2 = J.labels_for_measures(c)
    lab_ok = (L1["robust"] and L1["call"] == "the codebook explains part of it" and not L2["robust"]
              and L2["call"] == L1["call"])
    ok = calls == ["gains", "level", "costs", "hole"] and p_ok and lab_ok
    record("Z39f the read's rules", ok, f"call {calls}; pattern table ok {p_ok}; labels ok {lab_ok} "
           f"(robust {L1['robust']} / {L2['robust']})")
    c1 = K.call(G(1.5, -0.1, 3.1))
    c2 = J.pattern("gains", "costs")
    record("Z39f controls: an interval reaching below 0; (gains, costs)", c1 != "gains" and c2 != want[("gains", "level")],
           f"{c1}; {c2}")


# ------------------------------------------------------------------ Z39p
def _run(tag: str, extra: dict) -> dict:
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    rel = f"gate_seg/{time.strftime('%Y%m%d_%H%M%S')}_z39p_{tag}"
    out = Path(save) / "pretrain" / rel
    env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    ov = {"name": out.name, "output_dir": rel, "wandb_run_name": out.name, "wandb": "false",
          "finetune.init_from": str(B1_BASE), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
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


def z39p() -> None:
    A = _run("s196", {})
    ok = (A["rc"] == 0 and f"arm {ARM}" in A["line"] and "1605 tokens" in A["line"] and len(A["losses"]) == 2
          and all(math.isfinite(x) for x in A["losses"]))
    record("Z39p S196 through pretrain.py on CPU", ok,
           f"exit {A['rc']}; losses {A['losses']}; {A['seconds']:.0f} s; '{A['line'][-110:]}'; log {A['out'] / 'pretrain.log'}")
    C = _run("short", {"max_length": "1604"})
    record("Z39p control: max_length 1,604", C["rc"] != 0 and "max_length 1604 <" in C["log"], f"exit {C['rc']}")


# ------------------------------------------------------------------ Z39g, Z39h (7.0j2)
CELL42, STACK42 = "p7j196_s42_20261128_141935", "p7jstack_20261128_141935"


def _read(out: Path, extra: list) -> dict:
    r = subprocess.run([sys.executable, "eo/experiments/segmentation/step70j_read.py", "--cell", CELL42, "--stack", STACK42,
                        "--out", str(out)] + extra, cwd=str(REPO), capture_output=True, text=True, timeout=3600)
    (out.parent / f"{out.name}.log").write_text(r.stdout + r.stderr)
    return json.loads((out / "read.json").read_text())


def _nums(j: dict) -> dict:
    return {f"{m}.{k}.{q}": round(v[q], 9) for m, d in j["pairs"].items() for k, v in d.items() for q in ("x", "y", "delta",
                                                                                                     "lo95", "hi95")}


def z39g() -> None:
    ref = json.loads((OUT / "read.json").read_text())
    a = _read(TMP / "read42", ["--e784-run", "p7e784_s42_20261127_004451", "--e784-stack", "p7fstack_20261127_080904"])
    same = _nums(a) == _nums(ref) and a["verdict"] == ref["verdict"] and a["valid"] == ref["valid"]
    record("Z39g the read with seed 42's E784 references given explicitly = 7.0j's read", same,
           f"{len(_nums(a))} numbers equal {_nums(a) == _nums(ref)}; verdict {a['verdict']}")
    c = _read(TMP / "read42_e43", ["--e784-run", "p7e784_s43_20261127_133608", "--e784-stack", "p7gstack_20261127_133608"])
    ch = {m: round(c["pairs"][m]["ii_s196_minus_e784"]["y"], 2) for m in c["pairs"]}
    record("Z39g control: seed 43's E784 references", all(ch[m] != round(ref["pairs"][m]["ii_s196_minus_e784"]["y"], 2)
                                                         for m in ch), f"E784 column {ch}")


def z39h() -> None:
    run = lambda seed, stamp: subprocess.run(["bash", str(KIT / "runner_p7j.sh"), stamp, str(seed)],      # noqa: E731
                                             env=dict(os.environ, DRY="1"), capture_output=True, text=True, timeout=60)
    before = sorted(x.name for x in KIT.glob("state_p7j*"))
    r = run(43, "20990101_000000")
    ok = (r.returncode == 0 and "ST=/data/enric/rcp_a2s4/s70j/state_p7j_s43" in r.stdout and "step70j_s43_runner.log" in r.stdout
          and "OUTR=/data/enric/reports/a2_seg/step70j/s43" in r.stdout and "--e784-run p7e784_s43_20261127_133608" in r.stdout
          and "--e784-stack p7gstack_20261127_133608" in r.stdout and "CELL=p7j196_s43_20990101_000000" in r.stdout
          and sorted(x.name for x in KIT.glob("state_p7j*")) == before)
    record("Z39h the runner's seed-43 paths, dry", ok, r.stdout.strip()[:300])
    a, b = run(42, "20261128_141935"), run(44, "20990101_000000")
    record("Z39h controls: seed 42's finished queue; seed 44", a.returncode == 3 and b.returncode == 2,
           f"seed 42 exit {a.returncode} ({a.stderr.strip()[:80]}); seed 44 exit {b.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    checks = {"Z39a": z39a, "Z39b": z39b, "Z39c": z39c, "Z39d": z39d, "Z39e": z39e, "Z39f": z39f, "Z39p": z39p, "Z39g": z39g, "Z39h": z39h}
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
