#!/usr/bin/env python
"""The gate of the MoR code table (CT; Paper C's MoR thread, 2026-12-21): a fixed depth per image code, keyed by the
position's INPUT token id (eo/train/code_table.py; eo/train/depth_table.py, THE CODE MODE; the layer in
model/mor_model/token_choice_router.py), trained as arms CT-mx (conf/pretrain_vision/eo_mor_mx/ct_mx.yaml, ct_mx_s43.yaml).
The checks are those of mor-codetable's design note (§3), fixed 2026-12-21 22:58 CET before any check ran. Every check
ships with a deliberately broken control that must fail it. `.venv`, CPU only (about 30 min; two 2-update smokes):

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_codetable.py --out <dir>/gate.json
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_codetable.py --only CT0,CT1,CT6,CT8 --out <dir>/files.json

  CT0  The files. Each table rebuilt from the stored load and counts by the rule equals its file byte for byte; the file's
       sha256 is its config's; the inputs' hashes are the ones recorded
                         | another table seed gives another file; a copy with one depth changed is refused through
                           the config (its hash), and parses without the hash
  CT1  The load. On the train-split counts each modality's realised shares are within the stored bound of the load
       (A_k's E1 shares); (f) the "frequent" builder puts every more frequent code at least as deep
                         | the depths rotated 1->2->3->1 fail in every modality; ct_s42 against A43's load fails in at
                           least one; CT's random table is not frequency-ordered
  CT2  The key is the input code. On the smoke's micro-batches of all 7 streams: the key is the table's depth of every
       image-code input, -1 everywhere else; every keyed position's modality id is its code's modality
                         | the key from the ids shifted one position (the label frame) breaks the equality
  CT3  The forward. A small model of the mixture's shape, the same weights and global RNG state, under CT and R:
       (a) every non-keyed position's router weights, top-1 and gate are R's exactly; (b) every keyed position's top-1
       is its code's depth, its gate R's max(u) there; (c) the layer's draw at fp16, bf16 and fp32
                         | (b) read on R's forward (the table removed); (b) under the label-frame key
  CT4  Consistency in training. (a) Through the trainer's own hand-off (MoRTrainer._dt_forward), on the smoke's two
       updates of micro-batches, every occurrence of every code takes the table's depth; (b) the smoke's logged depth
       shares per (stream, class) are the table's counts at keyed positions plus the free positions' draws
                         | (a) R on the same batches puts most repeated codes at more than one depth; (b) R's smoke's
                           logs fail the same accounting
  CT5  A table-free model is unchanged. R-mx's and U2-mx's read_block, initial weights, logits, losses and gradients on
       the same batches and RNG states equal HEAD's (git archive of the tree before the code mode) bit for bit
                         | CT-mx's logits and loss differ from R-mx's on the same batches
  CT6  Malformed configs are refused (read_block; the learned router by config_problems, preflight and the layer)
                         | ct_mx, ct_mx_s43 and U2-mx's per-slot block pass
  CT7  Records and resume. Each save of the CT smoke writes depth_table.json naming the code table; preflight resumes it
       under its own table and refuses it under the other seed's code table, U2-mx's table and no table; R's checkpoint
       is refused under CT without the transplant record
                         | the positive cases pass (own table; R's checkpoint with a transplant record naming CT's table)
  CT9  The evaluation path. run_pass hands over the code key (the realised depth at every image-input position is the
       table's); eval_checkpoint's record names the code table; its refusal (table_refusal, called by main) refuses the
       CT smoke's checkpoint under the other seed's table, R-mx's and U2-mx's
                         | a forward with the key withheld raises; the CT smoke's checkpoint under its own table passes
  CT10 The launch tree is R's (added 2026-12-21 23:33 CET, before it ran; note §11). R42 and R43 trained on RCP's code_mx:
       cc0936e plus P0's 26 files (rcp_mormx/p2/MX_SOURCE.txt), rebuilt here from git and p2/p0_files. (a) CT5's probe
       in R's tree equals the launch tree's for R-mx and U2-mx bit for bit; (b) at each seed, R-mx in R's tree and CT-mx
       in the launch tree, with R's jobs' site overrides in the workstation's paths, build equal data records, schedules
       and micro-batches (updates 1-2, each stream's first, middle and last, 64 drawn once); (c) the launch tree's record,
       its workstation paths mapped to the lts4 strings and written by write_data_record, equals R's temporal_data.json
       from lts4 byte for byte (runs/mor-codetable/r_records)
                         | (a) the launch tree's CT-mx against R's tree's R-mx; (b) seed 43's record and micro-batches
                           against seed 42's (the schedule, built from each seed's task totals, reported); (c) seed 42's record
                           against R43's
  SMOKE pretrain.py, 2 updates of CT-mx and R-mx on the CPU at fp32 (the mixture's smoke micro-batches): exit 0, finite
       losses and grad norms, every scheduled stream logged, 85,680 ids saved, a depth-shares line per update;
       depth_table.json at both saves names ct_s42's sha256; the per-update depth shares by class, reported
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Optional
from unittest import mock

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

HEAD_REF = "47129b3"                 # the tree before the code mode (CT5's reference)
ARMS = {42: "eo_mor_mx/ct_mx", 43: "eo_mor_mx/ct_mx_s43"}
R_ARMS = {42: "eo_mor_mx/r_mx", 43: "eo_mor_mx/r_mx_s43"}
U2 = "eo_mor_mx/u2_mx"
A42 = "eo_mor_mx/a_mx"
TABLES = {42: "eo/train/code_tables/ct_s42.json", 43: "eo/train/code_tables/ct_s43.json"}
TMP = Path("/data/enric/tmp/mor_codetable/gate")
UNDER_TEST = ("eo/train/code_table.py", "eo/train/depth_table.py", "model/mor_model/token_choice_router.py",
              "eo/scripts/eval_checkpoint.py", "eo/train/preflight.py", "conf/pretrain_vision/eo_mor_mx/ct_mx.yaml",
              "conf/pretrain_vision/eo_mor_mx/ct_mx_s43.yaml", TABLES[42], TABLES[43], "eo/scripts/verify_codetable.py")
RESULTS: list = []
_CACHE: dict = {}
REUSE_SMOKES = False


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _refusal(fn) -> Optional[str]:
    """The first line of the refusal fn raises (ValueError, RuntimeError, KeyError), or None when it returns."""
    try:
        fn()
    except (ValueError, RuntimeError, KeyError) as e:
        return (str(e).splitlines() or [type(e).__name__])[0][:200]
    return None


def _vmx():
    """eo/scripts/verify_mor_mx.py, whose helpers build the mixture, its models and its smoke runs."""
    if "vmx" not in _CACHE:
        spec = importlib.util.spec_from_file_location("verify_mor_mx", REPO / "eo/scripts/verify_mor_mx.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m._env()
        _CACHE["vmx"] = m
    return _CACHE["vmx"]


def _ec():
    """eo/scripts/eval_checkpoint.py as a module (its table record and refusal)."""
    if "ec" not in _CACHE:
        spec = importlib.util.spec_from_file_location("eval_checkpoint", REPO / "eo/scripts/eval_checkpoint.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _CACHE["ec"] = m
    return _CACHE["ec"]


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _table(k: int) -> dict:
    """The layer's settings of CT_k, as read_block gives them from its config."""
    from eo.train import depth_table as DT
    return DT.read_block(_vmx()._compose(ARMS[k]))


def _dep0(k: int) -> dict:
    """{modality: (size,) int64 depth index 0..2}, read straight from the file's strings (not through the loader)."""
    doc = json.loads((REPO / TABLES[k]).read_bytes())
    return {m: np.frombuffer(s.encode(), np.uint8).astype(np.int64) - 49 for m, s in doc["depths"].items()}


def _expected_key(ids: np.ndarray, dep0: dict) -> np.ndarray:
    """Each position's depth index from its input id, -1 off the image codebooks; built independently of code_table.key."""
    from eo.train import code_table as CT
    out = np.full(ids.shape, -1, np.int64)
    for m, (off, size) in CT.codebooks().items():
        sel = (ids >= off) & (ids < off + size)
        out[sel] = dep0[m][ids[sel] - off]
    return out


def _shifted(ids: torch.Tensor) -> torch.Tensor:
    """The label frame: each position given the NEXT position's id; the last one a non-image id."""
    from eo.train import code_table as CT
    return torch.cat([ids[:, 1:], torch.full_like(ids[:, :1], CT.N_IDS)], 1)


def _stream_batches(n: int = 1):
    vmx = _vmx()
    from eo.data import thread1_mix as TM
    ds = vmx._mixture(ARMS[42], vmx.SMOKE)
    return [(s, i, ds[i]) for s in TM.STREAMS for i in vmx._indices(ds, s)[:n]]


# ================================================================================================================ CT0
def ct0() -> None:
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    vmx = _vmx()
    ok, det, raws = True, [], {}
    for k in (42, 43):
        raw = (REPO / TABLES[k]).read_bytes()
        raws[k] = raw
        rebuilt = CT.dumps(CT.build_from_stored(k, f"A{k}")).encode()
        cfg = vmx._compose(ARMS[k])
        blk = cfg.mor.token.depth_table
        prov = json.loads(raw)["build"]
        inputs_ok = (_sha(prov["load_source"]["path"]) == prov["load_source"]["sha256"]
                     and _sha(prov["counts"]["path"]) == prov["counts"]["sha256"])
        h = CT.sha256_bytes(raw)
        this = rebuilt == raw and h == blk.sha256 and blk.codes == TABLES[k] and inputs_ok and int(cfg.seed) == k
        ok = ok and this
        det.append(f"ct_s{k}: rebuilt {'byte for byte' if rebuilt == raw else 'DIFFERS'}; sha256 {h[:16]} "
                   f"{'=' if h == blk.sha256 else '!='} {ARMS[k]}'s; inputs' hashes {'as recorded' if inputs_ok else 'CHANGED'} "
                   f"(load {prov['load_source']['sha256'][:12]}, counts {prov['counts']['sha256'][:12]}); config seed {cfg.seed}")
    record("CT0 the files: each table rebuilt from the stored load and counts byte for byte, its sha256 the config's",
           ok, "; ".join(det))
    # controls
    other = CT.build_from_stored(44, "A42")
    d42 = json.loads(raws[42])["depths"]
    frac = {m: round(float(np.mean(np.frombuffer(other["depths"][m].encode(), np.uint8)
                                   != np.frombuffer(d42[m].encode(), np.uint8))), 4) for m in CT.MODALITIES}
    seed_differs = CT.dumps(other).encode() != raws[42]
    TMP.mkdir(parents=True, exist_ok=True)
    doc = json.loads(raws[42])
    roundtrip = CT.dumps(doc).encode() == raws[42]
    s = doc["depths"]["S2L2A"]
    doc["depths"]["S2L2A"] = ("2" if s[0] != "2" else "3") + s[1:]
    bad = CT.dumps(doc).encode()
    tampered, good = TMP / "ct0_tampered_ct_s42.json", TMP / "ct0_copy_ct_s42.json"
    tampered.write_bytes(bad)
    good.write_bytes(raws[42])
    cfg = vmx._compose(ARMS[42])
    with mock.patch.object(CT, "resolve", lambda rel: tampered):
        refused = _refusal(lambda: DT.read_block(cfg))
    with mock.patch.object(CT, "resolve", lambda rel: good):
        copy_ok = _refusal(lambda: DT.read_block(cfg))
    unhashed = _refusal(lambda: CT.parse(bad, None, 3))
    record("CT0 control: another table seed gives another file; a copy with one depth changed is refused by its hash",
           seed_differs and roundtrip and refused is not None and copy_ok is None and unhashed is None,
           f"seed [20261222, 44] at A42's load: file {'differs' if seed_differs else 'IDENTICAL'}, codes at another depth "
           f"{frac}; one S2L2A depth changed, read through ct_mx's config: {refused or 'ACCEPTED'}; the unchanged copy at "
           f"the same place: {copy_ok or 'accepted'}; the changed copy parsed without the hash: {unhashed or 'accepted'} "
           f"(so the hash is what refuses it); JSON round trip byte for byte: {roundtrip}")


# ================================================================================================================ CT1
def _loads() -> dict:
    from eo.train import code_table as CT
    ctx = json.loads(Path(CT.LOAD_JSON).read_bytes())["context"]
    return {k: {m: np.asarray(ctx[m]["own_shares"][f"A{k}"], dtype=np.float64) for m in CT.MODALITIES} for k in (42, 43)}


def _counts() -> dict:
    from eo.train import code_table as CT
    z = np.load(CT.COUNTS_NPZ)
    return {m: np.asarray(z[m], dtype=np.int64) for m in CT.MODALITIES}


def _within(depths: dict, counts: dict, load: dict, bound: dict) -> dict:
    """{modality: (ok, max |realised - load|)} on the given counts."""
    from eo.train import code_table as CT
    real = CT.shares(depths, counts, 3)
    out = {}
    for m in CT.MODALITIES:
        dev = np.abs(np.asarray(real[m]) - load[m])
        out[m] = (bool((dev <= np.asarray(bound[m]) + 1e-12).all()), float(dev.max()))
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties at their average rank."""
    x = np.asarray(x, dtype=np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho (the Pearson correlation of tie-averaged ranks); descriptive only."""
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def ct1() -> None:
    from eo.train import code_table as CT
    counts, loads = _counts(), _loads()
    ok, det, tabs = True, [], {}
    for k in (42, 43):
        t = CT.read(REPO / TABLES[k], n=3)
        tabs[k] = t
        b = t["doc"]["build"]
        w = _within(t["depths"], counts, loads[k], b["bound"])
        same_load = all(np.array_equal(np.asarray(b["load"][m]), loads[k][m]) for m in CT.MODALITIES)
        real = CT.shares(t["depths"], counts, 3)
        stored = all(np.allclose(b["realised"][m], real[m], rtol=0, atol=1e-15) for m in CT.MODALITIES)
        mean_t = {m: round(float(np.dot(real[m], [1, 2, 3])), 3) for m in CT.MODALITIES}
        mean_a = {m: round(float(np.dot(loads[k][m], [1, 2, 3])), 3) for m in CT.MODALITIES}
        rho = {m: round(_spearman(np.log(counts[m][counts[m] > 0]), t["depths"][m][counts[m] > 0]), 3)
               for m in CT.MODALITIES}
        this = all(v[0] for v in w.values()) and same_load and stored
        ok = ok and this
        det.append(f"ct_s{k}: within bound {all(v[0] for v in w.values())}, max |realised - load| "
                   f"{ {m: f'{v[1]:.2e}' for m, v in w.items()} }, bound max "
                   f"{ {m: round(max(b['bound'][m]), 5) for m in CT.MODALITIES} }; the file's load is A{k}'s to full "
                   f"precision: {same_load}; stored shares recomputed: {stored}; mean depth table {mean_t} vs A{k} {mean_a}; "
                   f"Spearman(log train count, depth) over seen codes {rho}")
    record("CT1 the load: on the train-split counts every modality's realised shares are within the stored bound of "
           "A_k's E1 shares", ok, "; ".join(det))
    rot = {m: (tabs[42]["depths"][m] % 3) + 1 for m in CT.MODALITIES}
    w_rot = _within(rot, counts, loads[42], tabs[42]["doc"]["build"]["bound"])
    w_x = _within(tabs[42]["depths"], counts, loads[43], tabs[42]["doc"]["build"]["bound"])
    n_rot = sum(not v[0] for v in w_rot.values())
    x_fail = [m for m, v in w_x.items() if not v[0]]
    record("CT1 control: ct_s42 rotated 1->2->3->1 fails in every modality; ct_s42 against A43's load fails in one or more",
           n_rot == len(CT.MODALITIES) and len(x_fail) >= 1,
           f"rotated: fails in {n_rot} of {len(CT.MODALITIES)} (max dev { {m: round(v[1], 4) for m, v in w_rot.items()} }); "
           f"against A43's load: fails in {x_fail}")
    # (f) the frequent-deep builder (F), built to the scratch directory only: every more frequent code at least as deep
    f_ok, f_det, ct_mono = True, [], []
    for k in (42, 43):
        t = CT.build_from_stored(k, f"A{k}", order="frequent")
        d = {m: np.frombuffer(t["depths"][m].encode(), np.uint8).astype(np.int64) - 48 for m in CT.MODALITIES}
        w = _within(d, counts, loads[k], t["build"]["bound"])
        mono = {}
        for m in CT.MODALITIES:
            c = counts[m]
            lo_max = [c[d[m] == j].max() if (d[m] == j).any() else -1 for j in (1, 2, 3)]
            hi_min = [c[d[m] == j].min() if (d[m] == j).any() else np.inf for j in (1, 2, 3)]
            mono[m] = all(lo_max[j] <= hi_min[j2] for j in range(3) for j2 in range(j + 1, 3))
            dc = tabs[k]["depths"][m]
            lo2 = [c[dc == j].max() if (dc == j).any() else -1 for j in (1, 2, 3)]
            hi2 = [c[dc == j].min() if (dc == j).any() else np.inf for j in (1, 2, 3)]
            ct_mono.append(all(lo2[j] <= hi2[j2] for j in range(3) for j2 in range(j + 1, 3)))
        f_ok = f_ok and all(mono.values()) and all(v[0] for v in w.values())
        f_det.append(f"F_s{k}: ordered {all(mono.values())}, within bound {all(v[0] for v in w.values())}")
    record("CT1(f) the frequent-deep builder: every more frequent code at least as deep, at the load within the bound "
           "(built to scratch, not used)", f_ok, "; ".join(f_det))
    record("CT1(f) control: CT's random tables are not frequency-ordered", not any(ct_mono),
           f"modalities ordered by count in ct_s42/ct_s43: {sum(ct_mono)} of {len(ct_mono)}")


# ================================================================================================================ CT2
def ct2() -> None:
    from eo.data import eo_vocab_nc as N
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    tab, dep0 = _table(42), _dep0(42)
    bad, tot, n_keyed, mis, n_img = [], {}, 0, {}, {}
    for s, i, b in _stream_batches(3):
        ids = b["input_ids"].numpy().astype(np.int64)
        mids = b["modality_ids"].numpy()
        key = DT.slot_key_for(tab, b, b["modality_ids"]).numpy()
        exp = _expected_key(ids, dep0)
        if not np.array_equal(key, exp):
            bad.append(f"{s}[{i}]: key off at {int((key != exp).sum())} positions")
        for m, (off, size) in CT.codebooks().items():
            sel = (ids >= off) & (ids < off + size)
            if sel.any():
                tot[f"{s}/{m}"] = tot.get(f"{s}/{m}", 0) + int(sel.sum())
                if bool((mids[sel] != N.MODALITY_TO_ID[m]).any()):
                    bad.append(f"{s}[{i}] {m}: modality ids {sorted(set(mids[sel].tolist()))}")
        n_keyed += int((exp >= 0).sum())
        ks = CT.key(tab["ids"], _shifted(b["input_ids"])).numpy()
        for m, (off, size) in CT.codebooks().items():
            sel = (ids >= off) & (ids < off + size)
            mis[m] = mis.get(m, 0) + int((ks[sel] != exp[sel]).sum())
            n_img[m] = n_img.get(m, 0) + int(sel.sum())
    streams = {k.split("/")[0] for k in tot}
    from eo.data import thread1_mix as TM
    record("CT2 the key is the input code: the table's depth at every image-code input, -1 elsewhere, modality ids agree "
           "(3 smoke micro-batches of each stream)", not bad and streams == set(TM.STREAMS),
           f"{n_keyed:,} keyed positions; image inputs by stream/modality {tot}; off: {bad[:4] or 'none'}")
    tm = sum(mis.values())
    record("CT2 control: the key from the ids shifted one position (the label frame) breaks the equality", tm > 0,
           f"mismatched at {tm:,} of {sum(n_img.values()):,} image positions ({tm / max(sum(n_img.values()), 1):.3f}); by "
           f"modality { {m: round(mis[m] / n_img[m], 3) for m in mis if n_img[m]} }")


# ================================================================================================================ CT3
def _capture(layer, table: bool):
    """Record the layer's router weights before and after the table (r_in, r_out) and its top-1 on the next forward."""
    rec = {}
    if table:
        orig = type(layer)._eo_table_draw

        def wrapped(r):
            out = orig(layer, r)
            rec["r_in"], rec["r_out"] = r.detach().clone(), out.detach().clone()
            return out
        layer._eo_table_draw = wrapped
    else:
        def passthrough(r):
            rec["r_in"], rec["r_out"] = r.detach().clone(), r.detach().clone()
            return r
        layer.rand_override = passthrough
    h = layer.register_forward_hook(lambda m, i, o: rec.__setitem__("top", o.token_expert_indices.detach().clone()))

    def undo():
        h.remove()
        if table:
            del layer._eo_table_draw
        else:
            layer.rand_override = None
    return rec, undo


def _same_weights(a, b) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def ct3() -> None:
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    vmx = _vmx()
    cfg_ct, cfg_r = vmx._compose(ARMS[42], vmx.SMOKE), vmx._compose(R_ARMS[42], vmx.SMOKE)
    m_ct, _ = vmx._model(cfg_ct, tiny=True, seed=0)
    m_r, _ = vmx._model(cfg_r, tiny=True, seed=0)
    same = _same_weights(m_ct, m_r)
    L_ct, L_r = vmx._mor_layer(m_ct), vmx._mor_layer(m_r)
    alpha = float(L_ct.cfg.mor.token.get("alpha", 0.1))
    m_ct.train()
    m_r.train()
    probs, ctl1, ctl2, n_free, n_key = [], [], [], 0, 0
    for j, (s, i, b) in enumerate(_stream_batches(1)):
        inp = {k: b[k] for k in ("input_ids", "attention_mask", "position_ids")}
        key = DT.slot_key_for(L_ct.eo_table, b, b["modality_ids"])
        res = {}
        for tag, model, layer, k_ in (("ct", m_ct, L_ct, key), ("r", m_r, L_r, None),
                                      ("lab", m_ct, L_ct, CT.key(L_ct.eo_table["ids"], _shifted(b["input_ids"])))):
            if k_ is not None:
                layer.eo_table_slot, layer.eo_table_seed = k_, DT.draw_seed(0, "train", 0, j, 0)
            rec, undo = _capture(layer, k_ is not None)
            torch.manual_seed(1000 + j)
            try:
                with torch.no_grad():
                    model.model(**inp)
            finally:
                undo()
                layer.eo_table_slot = layer.eo_table_seed = None
            res[tag] = rec
        c, r, lab = res["ct"], res["r"], res["lab"]
        free, kd = key < 0, key >= 0
        n_free += int(free.sum())
        n_key += int(kd.sum())
        g = lambda x: x["r_out"].gather(-1, x["top"].unsqueeze(-1)).squeeze(-1) * alpha   # noqa: E731
        p = []
        if not torch.equal(c["r_in"], r["r_in"]):
            p.append("the layer's uniforms differ from R's")
        if not (torch.equal(c["r_out"][free], r["r_out"][free]) and torch.equal(c["top"][free], r["top"][free])
                and torch.equal(g(c)[free], g(r)[free])):
            p.append("(a) a non-keyed position differs from R")
        top1 = c["r_out"][kd].gather(-1, c["top"][kd].unsqueeze(-1)).squeeze(-1)
        one_hot = bool((c["r_out"][kd] != 0).sum(-1).eq(1).all())
        if not (torch.equal(c["top"][kd], key[kd]) and torch.equal(top1, r["r_in"][kd].amax(-1)) and one_hot):
            p.append(f"(b) keyed: top-1 off at {int((c['top'][kd] != key[kd]).sum())}, gate off at "
                     f"{int((top1 != r['r_in'][kd].amax(-1)).sum())}, one nonzero weight {one_hot}")
        if p:
            probs.append(f"{s}[{i}]: {p}")
        ctl1.append(int((r["top"][kd] != key[kd]).sum()))
        ctl2.append(int((lab["top"][kd] != key[kd]).sum()))
    record("CT3 the forward: (a) every non-keyed position's router weights, top-1 and gate are R's exactly; (b) every "
           "keyed position takes its code's depth with R's max(u) as gate",
           same and not probs and n_free > 0 and n_key > 0,
           f"a tiny model of the mixture's shape (one smoke micro-batch per stream, train mode), CT's and R's initial "
           f"weights identical: {same}; alpha {alpha}; {n_key:,} keyed and {n_free:,} non-keyed positions; off: "
           f"{probs or 'none'}")
    record("CT3 control: (b) read on R's forward, and under the label-frame key, fails",
           sum(ctl1) > 0 and sum(ctl2) > 0,
           f"keyed positions off the table's depth: R's forward {sum(ctl1):,} of {n_key:,} ({sum(ctl1) / max(n_key, 1):.3f}); "
           f"label-frame key {sum(ctl2):,} ({sum(ctl2) / max(n_key, 1):.3f})")
    # (c) the layer's draw on its own, at the training dtypes
    bad = []
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        gen = torch.Generator().manual_seed(5)
        r = torch.rand(3, 400, 3, generator=gen).to(dt)
        key = torch.randint(-1, 3, (3, 400), generator=gen)
        L_ct.eo_table_slot, L_ct.eo_table_seed = key, 0
        try:
            out = L_ct._eo_table_draw(r)
        finally:
            L_ct.eo_table_slot = L_ct.eo_table_seed = None
        kd = key >= 0
        top = torch.topk(out * alpha, 1, dim=-1).indices.squeeze(-1)
        if not (out.dtype == dt and torch.equal(out[~kd], r[~kd]) and torch.equal(top[kd], key[kd])
                and torch.equal(out[kd].gather(-1, key[kd].unsqueeze(-1)).squeeze(-1), r[kd].amax(-1))
                and bool((out[kd] != 0).sum(-1).eq(1).all())):
            bad.append(str(dt))
    record("CT3(c) the layer's draw at fp16, bf16 and fp32: free positions untouched, keyed ones one-hot at the table's "
           "depth with the top uniform, dtype kept", not bad, f"off: {bad or 'none'}")


# ================================================================================================================ CT5
PROBE = r'''
import hashlib, importlib.util, json, os, sys
root, out, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
sys.path.insert(0, root)
os.chdir(root)
import numpy as np
import torch
torch.set_num_threads(3)
spec = importlib.util.spec_from_file_location("vmx_probe", os.path.join(root, "eo/scripts/verify_mor_mx.py"))
vmx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vmx)
vmx._env()
from eo.train import depth_table as DT


def h(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def js(v):
    if torch.is_tensor(v):
        return {"tensor": h(v), "shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, dict):
        return {str(k): js(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [js(x) for x in v]
    return v


res = {"root": root}
for arm in arms:
    cfg = vmx._compose(arm, vmx.SMOKE)
    tab = DT.read_block(cfg)
    model, _ = vmx._model(cfg, tiny=True, seed=0)
    model.train()
    init = hashlib.sha256()
    for n, p in model.state_dict().items():
        init.update(n.encode())
        init.update(p.detach().cpu().numpy().tobytes())
    layer = [m for m in model.modules() if getattr(m, "mor_type", None) == "token"][0]
    ds = vmx._mixture(arm, vmx.SMOKE)
    per = {}
    for j, s in enumerate(("single", "temporal", "kurosiwo", "ben1")):
        b = ds[vmx._indices(ds, s)[0]]
        inp = {k: v for k, v in b.items() if k != "modality_ids"}
        if tab is not None:
            layer.eo_table_slot = DT.slot_key_for(tab, inp, b["modality_ids"])
            layer.eo_table_seed = DT.draw_seed(tab["seed"], "train", 0, j, 0)
        torch.manual_seed(2024 + j)
        model.zero_grad(set_to_none=True)
        o = model(**inp)
        o.loss.backward()
        layer.eo_table_slot = layer.eo_table_seed = None
        g = hashlib.sha256()
        for n, p in model.named_parameters():
            if p.grad is not None:
                g.update(n.encode())
                g.update(p.grad.detach().cpu().numpy().tobytes())
        per[s] = {"loss": float(o.loss), "loss_hex": float(o.loss).hex(), "logits": h(o.logits), "grads": g.hexdigest()}
    res[arm] = {"read_block": js(tab), "identity": None if tab is None else DT.identity(tab), "init": init.hexdigest(),
                "per": per}
with open(out, "w") as f:
    json.dump(res, f, indent=1)
'''


def ct5() -> None:
    _vmx()                                   # .env into this process's environment, which the probes inherit
    head = TMP / f"head_{HEAD_REF}"
    if not (head / "pretrain.py").is_file():
        if head.exists():
            shutil.rmtree(head)
        head.mkdir(parents=True)
        subprocess.run(f"git -C {REPO} archive {HEAD_REF} | tar -x -C {head}", shell=True, check=True)
    probe = TMP / "ct5_probe.py"
    probe.write_text(PROBE)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", WANDB_MODE="disabled")
    outs, fails = {}, []
    for tag, root, arms in (("head", head, [R_ARMS[42], U2]), ("tree", REPO, [R_ARMS[42], U2, ARMS[42]])):
        o = TMP / f"ct5_{tag}.json"
        if o.exists():
            o.unlink()
        t0 = time.time()
        r = subprocess.run([sys.executable, str(probe), str(root), str(o), ",".join(arms)], env=env, capture_output=True,
                           text=True, timeout=3600)
        print(f"  CT5 probe {tag}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
        if r.returncode != 0 or not o.is_file():
            fails.append(f"{tag}: exit {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[-3:]}")
            continue
        outs[tag] = json.loads(o.read_text())
    if fails:
        record("CT5 a table-free model is unchanged against HEAD", False, "; ".join(fails))
        return
    hd, tr = outs["head"], outs["tree"]
    off = [f"{arm}: {k}" for arm in (R_ARMS[42], U2) for k in ("read_block", "identity", "init", "per")
           if hd[arm][k] != tr[arm][k]]
    record(f"CT5 a table-free model is unchanged: R-mx's and U2-mx's read_block, initial weights, logits, losses and "
           f"gradients equal HEAD's ({HEAD_REF}) bit for bit", not off,
           f"4 smoke micro-batches (single, temporal, kurosiwo, ben1), tiny models, train mode; differing: "
           f"{off or 'none'}; losses R {[v['loss'] for v in tr[R_ARMS[42]]['per'].values()]}, U2 "
           f"{[v['loss'] for v in tr[U2]['per'].values()]}")
    dif = {s: (tr[ARMS[42]]["per"][s]["logits"] != tr[R_ARMS[42]]["per"][s]["logits"],
               tr[ARMS[42]]["per"][s]["loss"] != tr[R_ARMS[42]]["per"][s]["loss"]) for s in tr[R_ARMS[42]]["per"]}
    record("CT5 control: CT-mx's logits and loss differ from R-mx's on the same batches and RNG states",
           all(a and b for a, b in dif.values()) and tr[ARMS[42]]["init"] == tr[R_ARMS[42]]["init"],
           f"(logits differ, loss differs) by stream {dif}; CT's initial weights R's: "
           f"{tr[ARMS[42]]['init'] == tr[R_ARMS[42]]['init']}; CT's losses "
           f"{[v['loss'] for v in tr[ARMS[42]]['per'].values()]}")


# ================================================================================================================ CT6
def ct6() -> None:
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    from eo.train import preflight as PF
    vmx = _vmx()
    base = ARMS[42]
    TMP.mkdir(parents=True, exist_ok=True)
    doc0 = json.loads((REPO / TABLES[42]).read_bytes())

    def variant(name, edit):
        d = copy.deepcopy(doc0)
        edit(d)
        p = TMP / f"ct6_{name}.json"
        p.write_bytes(CT.dumps(d).encode())
        return p, _sha(p)

    def drop_lulc(d):
        del d["depths"]["LULC"]
        d["modalities"] = [m for m in d["modalities"] if m != "LULC"]

    files = {
        "a file missing a modality (LULC)": variant("missing", drop_lulc),
        "a modality of the wrong size (S2L2A one short)": variant("short", lambda d: d["depths"].__setitem__(
            "S2L2A", d["depths"]["S2L2A"][:-1])),
        "a depth outside 1..Nr (a 4 in DEM)": variant("depth4", lambda d: d["depths"].__setitem__(
            "DEM", "4" + d["depths"]["DEM"][1:])),
        "a depth 0 (in NDVI)": variant("depth0", lambda d: d["depths"].__setitem__("NDVI", "0" + d["depths"]["NDVI"][1:])),
        "a file for another Nr (n 4)": variant("n4", lambda d: d.__setitem__("n", 4)),
        "another kind": variant("kind", lambda d: d.__setitem__("kind", "mor_depth_table")),
    }
    refused = {}
    for label, (p, h) in files.items():
        cfg = vmx._compose(base, [f"mor.token.depth_table.sha256={h}"])
        with mock.patch.object(CT, "resolve", lambda rel, p=p: p):
            refused[label] = _refusal(lambda: DT.read_block(cfg))
    sha = vmx._compose(base).mor.token.depth_table.sha256
    rows = "{S2L2A:[0,1,0],S1:[0,1,0],DEM:[0,1,0],NDVI:[0,1,0],LULC:[0,1,0]}"
    overrides = {
        "rows and codes together": [f"+mor.token.depth_table.rows={rows}"],
        "codes without sha256": ["~mor.token.depth_table.sha256"],
        "a wrong sha256": [f"mor.token.depth_table.sha256={'0' * 64}"],
        "a malformed sha256 (63 digits)": [f"mor.token.depth_table.sha256={sha[:-1]}"],
        "an unknown key": ["+mor.token.depth_table.foo=1"],
        "gate one": ["mor.token.depth_table.gate=one"],
        "gate sample": ["mor.token.depth_table.gate=sample"],
        "a seed in the code mode": ["+mor.token.depth_table.seed=0"],
        "codes absolute": ["mor.token.depth_table.codes=/data/enric/tmp/ct_s42.json"],
        "codes outside the repository": ["mor.token.depth_table.codes=../ct_s42.json"],
        "codes naming no file": ["mor.token.depth_table.codes=eo/train/code_tables/none.json"],
        "the other seed's file under this hash": ["mor.token.depth_table.codes=" + TABLES[43]],
        "recursive.num_recursion 4": ["recursive.num_recursion=4"],
    }
    for label, ov in overrides.items():
        refused[label] = _refusal(lambda ov=ov: DT.read_block(vmx._compose(base, ov)))
    # the learned router: read_block takes the block; config_problems, preflight and the layer refuse the run
    learned = vmx._compose(base, ["mor.rand_router=false"])
    lp = DT.config_problems(learned)
    env = dict(os.environ)

    def pf(config, ov=None):
        c = PF.PreflightContext(gpu_alias="titanx", run_dir=TMP / "ct6_none", config_path=REPO / "conf/pretrain_vision" /
                                f"{config}.yaml", overrides=ov or {}, env=env, check_torch=False, allow_existing=True,
                                resuming=False, n_gpus=1)
        return PF.check_depth_table(c)
    pf_learned = pf(base, {"mor.rand_router": False})
    layer_learned = _refusal(lambda: vmx._model(learned, tiny=True))
    refused["the code mode on a learned router (config_problems | preflight | the layer)"] = (
        f"{lp[0][:60] if lp else None} | {pf_learned.detail[:60] if not pf_learned.ok else None} | {layer_learned}"
        if lp and not pf_learned.ok and layer_learned else None)
    pf_wrong = pf(base, {"mor.token.depth_table.sha256": "0" * 64})
    refused["a wrong sha256, through preflight"] = None if pf_wrong.ok else pf_wrong.detail[:100]
    missed = [k for k, v in refused.items() if v is None]
    record("CT6 malformed configs are refused", not missed,
           f"{len(refused) - len(missed)} of {len(refused)} refused; accepted: {missed or 'none'}; "
           + "; ".join(f"{k}: {v}" for k, v in refused.items()))
    pos = {}
    for config in (ARMS[42], ARMS[43], U2):
        cfg = vmx._compose(config)
        t = _refusal(lambda cfg=cfg: DT.read_block(cfg))
        cp = DT.config_problems(cfg) if t is None else ["read_block refused"]
        p = pf(config)
        pos[config] = (t is None and not cp and p.ok, p.detail[:110])
    record("CT6 control: ct_mx, ct_mx_s43 and U2-mx's per-slot block pass read_block, config_problems and preflight",
           all(v[0] for v in pos.values()), f"{pos}")


# ================================================================================================================ CT8
def ct8() -> None:
    vmx = _vmx()
    det, ok = [], True
    for k in (42, 43):
        diff = vmx._diff_keys(vmx._loaded(ARMS[k]), vmx._loaded(R_ARMS[k]))
        beyond = vmx._covered(diff, ["mor.token.depth_table"])
        ok = ok and bool(diff) and not beyond
        det.append(f"{ARMS[k]} vs {R_ARMS[k]}: {sorted(diff)}; beyond the table {beyond or 'none'}")
    record("CT8 the configs: CT-mx differs from R-mx only in mor.token.depth_table, at both seeds", ok, "; ".join(det))
    diff = vmx._diff_keys(vmx._loaded(A42), vmx._loaded(R_ARMS[42]))
    beyond = vmx._covered(diff, ["mor.token.depth_table"])
    sib = sorted(vmx._diff_keys(vmx._loaded(ARMS[43]), vmx._loaded(ARMS[42])))
    record("CT8 control: A-mx against R-mx fails the same check", bool(beyond),
           f"A-mx vs R-mx beyond the table: {beyond}; (descriptive) ct_mx_s43 vs ct_mx: {sib}")


# ============================================================================================================= SMOKE
def _smokes() -> dict:
    if "smokes" in _CACHE:
        return _CACHE["smokes"]
    vmx = _vmx()
    out = {}
    for tag, arm in (("ct", ARMS[42]), ("r", R_ARMS[42])):
        rel = f"mor_codetable/gate/cpu_{tag}"
        d = vmx._save_dir() / "pretrain" / rel
        if REUSE_SMOKES and (d / "checkpoint-2").is_dir():
            out[tag] = {"rc": 0, "dir": d, "s": 0.0, "tail": "reused"}
            print(f"  smoke {tag}: reused {d}", flush=True)
            continue
        if d.exists():
            shutil.rmtree(d)
        t0 = time.time()
        r, d = vmx._pretrain(rel, arm, vmx.RUN_SMOKE + ["precision=fp32"], device="cpu")
        out[tag] = {"rc": r.returncode, "dir": d, "s": time.time() - t0,
                    "tail": "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])}
        print(f"  smoke {tag}: exit {r.returncode} in {time.time() - t0:.0f} s ({d})", flush=True)
    _CACHE["smokes"] = out
    return out


def smoke() -> None:
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    vmx = _vmx()
    runs = _smokes()
    n0 = len(vmx.RESULTS)
    vmx._check_runs("cpu", {ARMS[42]: runs["ct"], R_ARMS[42]: runs["r"]}, "fp32")
    for x in vmx.RESULTS[n0:]:
        record("SMOKE pretrain.py, 2 updates of CT-mx and R-mx on the mixture (cpu, fp32)", x["ok"], x["detail"])
    d = runs["ct"]["dir"]
    recs = {p.parent.name: json.loads(p.read_text()) for p in sorted(d.glob("checkpoint-*/" + DT.FILE))}
    want = DT.identity(_table(42))
    rec_ok = (sorted(recs) == ["checkpoint-1", "checkpoint-2"]
              and all(r["table"] == want and r.get("codes") == TABLES[42] for r in recs.values())
              and want.get("sha256") == _sha(REPO / TABLES[42]))
    r_none = not list(runs["r"]["dir"].glob("checkpoint-*/" + DT.FILE))
    record("SMOKE depth_table.json at both saves names ct_s42's sha256 (and R's smoke carries none)", rec_ok and r_none,
           f"{ {k: v['table'] for k, v in recs.items()} }; R's checkpoints without a record: {r_none}")
    # reported: the per-update depth shares by class (label frame), pooled over streams, against the table's load
    hdr, rows = vmx._depth_lines(d)
    if hdr is None:
        return
    rep = {}
    loads = CT.shares(CT.read(REPO / TABLES[42], n=3)["depths"], _counts(), 3)
    for x in rows:
        c = np.asarray(x["counts"]).reshape(len(hdr["streams"]), len(hdr["stream_classes"]), -1).sum(0)
        rep[x["step"]] = {k: [round(float(v), 3) for v in c[j] / c[j].sum()] for j, k in enumerate(hdr["stream_classes"])
                          if k in CT.MODALITIES and c[j].sum()}
    record("SMOKE (reported) depth shares by class per update, label frame, all streams", True,
           f"{rep}; table's train-split load { {m: [round(v, 3) for v in loads[m]] for m in CT.MODALITIES} }")


# ================================================================================================================ CT4
def ct4() -> None:
    from eo.routing import mx_classes as MX
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    from util.trainer_pt import MoRTrainer
    vmx = _vmx()
    runs = _smokes()
    ds = vmx._mixture(ARMS[42], vmx.SMOKE)
    M = ds.microbatches_per_update
    batches = [ds[i] for i in range(2 * M)]
    tab = _table(42)
    lut = tab["ids"].numpy()
    # (a) in-process, through the trainer's own hand-off, train mode
    pairs = {}
    for tag, arm, table in (("ct", ARMS[42], tab), ("r", R_ARMS[42], None)):
        model, _ = vmx._model(vmx._compose(arm, vmx.SMOKE), tiny=True, seed=0)
        model.train()
        L = vmx._mor_layer(model)
        stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=0), _dt=None if table is None else {
            "layer": L, "table": table, "seed": table["seed"], "rank": 0, "step": None, "micro": -1, "eval_idx": -1})
        tops = []
        h = L.register_forward_hook(lambda m, i, o: tops.append(o.token_expert_indices.detach().clone()))
        try:
            for u in range(2):
                stub.state.global_step = u
                for j in range(M):
                    b = batches[u * M + j]
                    inputs = {k: v for k, v in b.items() if k != "modality_ids"}
                    with torch.no_grad():
                        MoRTrainer._dt_forward(stub, model, inputs, b["modality_ids"], True)
        finally:
            h.remove()
        if L.eo_table_slot is not None or L.eo_table_seed is not None:
            raise RuntimeError("the hand-off was left set after a forward")
        codes, deps = [], []
        for b, t in zip(batches, tops):
            img = b["input_ids"] < CT.N_IDS
            codes.append(b["input_ids"][img].numpy().astype(np.int64))
            deps.append(t[img].numpy().astype(np.int64))
        pairs[tag] = (np.concatenate(codes), np.concatenate(deps))

    def multi(c, d):
        u, cnt = np.unique(c, return_counts=True)
        nd = np.bincount(np.searchsorted(u, np.unique(c * 3 + d) // 3), minlength=len(u))
        rep = cnt >= 2
        return int(rep.sum()), int((nd[rep] > 1).sum()), int((nd > 1).sum())
    c, d = pairs["ct"]
    off = int((d != lut[c]).sum())
    n_rep, n_multi, n_multi_all = multi(c, d)
    record("CT4(a) consistency in training: through MoRTrainer._dt_forward on the smoke's 2 updates, every occurrence of "
           "every code takes the table's depth", off == 0 and n_multi_all == 0 and n_rep > 0,
           f"{len(c):,} image-code positions, {len(np.unique(c)):,} codes ({n_rep:,} occurring more than once); off the "
           f"table's depth {off}; codes at more than one depth {n_multi_all}")
    cr, dr = pairs["r"]
    rn, rm, _ = multi(cr, dr)
    record("CT4(a) control: R on the same batches puts most repeated codes at more than one depth", rm > rn / 2,
           f"{rm:,} of {rn:,} repeated codes ({rm / max(rn, 1):.3f}) at more than one depth; R off the table's depth at "
           f"{int((dr != lut[cr]).sum()):,} of {len(cr):,}")
    # (b) the smoke's own logs: per (stream, class), the counts are the table's at keyed positions plus the free ones
    key = MX.MixKey(85680)
    acc = {}
    for u in (1, 2):
        tabc = np.zeros((len(MX.STREAMS), len(MX.CLASSES), 3), np.int64)
        free = np.zeros(tabc.shape[:2], np.int64)
        for b in batches[(u - 1) * M:u * M]:
            st = key.stream(b["input_ids"])
            cls = key.position_class(b["input_ids"], b["modality_ids"], b["attention_mask"]).numpy()
            kk = CT.key(tab["ids"], b["input_ids"]).numpy()
            si = MX.STREAM_INDEX[st]
            m = cls >= 0
            np.add.at(tabc[si], (cls[m & (kk >= 0)], kk[m & (kk >= 0)]), 1)
            np.add.at(free[si], cls[m & (kk < 0)], 1)
        acc[u] = (tabc, free)
    res = {}
    for tag in ("ct", "r"):
        hdr, rows = vmx._depth_lines(runs[tag]["dir"])
        if hdr is None or runs[tag]["rc"] != 0:
            res[tag] = None
            continue
        S, C = len(hdr["streams"]), len(hdr["stream_classes"])
        viol, cells = 0, 0
        for u in (1, 2):
            line = [x for x in rows if x["step"] == u]
            if not line:
                viol += 1
                continue
            got = np.asarray(line[-1]["counts"]).reshape(S, C, -1)
            if (S, C) != acc[u][0].shape[:2]:
                raise RuntimeError(f"depth_shares header {S} streams x {C} classes, the class key {acc[u][0].shape[:2]}")
            tabc, free = acc[u]
            rem = got - tabc
            bad = (rem < 0).any(-1) | (rem.sum(-1) != free)
            viol += int(bad.sum())
            cells += int((got.sum(-1) > 0).sum())
        res[tag] = (viol, cells)
    record("CT4(b) the smoke's logged depth shares per (stream, class) are the table's counts at keyed positions plus "
           "the free positions' draws, both updates", res["ct"] is not None and res["ct"][0] == 0 and res["ct"][1] > 0,
           f"CT's smoke: cells off {res['ct']}")
    record("CT4(b) control: R's smoke's logs fail the same accounting", res["r"] is not None and res["r"][0] > 0,
           f"R's smoke: cells off {res['r']}")


# ================================================================================================================ CT7
def ct7() -> None:
    from eo.train import depth_table as DT
    from eo.train import preflight as PF
    runs = _smokes()
    ct_dir, r_dir = runs["ct"]["dir"], runs["r"]["dir"]
    env = dict(os.environ)

    def check(config: str, run_dir: Path):
        c = PF.PreflightContext(gpu_alias="titanx", run_dir=run_dir, config_path=REPO / "conf/pretrain_vision" /
                                f"{config}.yaml", overrides={}, env=env, check_torch=False, allow_existing=True,
                                resuming=True, n_gpus=1)
        return PF.check_depth_table(c)
    want = DT.identity(_table(42))
    recs = [json.loads(p.read_text()) for p in sorted(ct_dir.glob("checkpoint-*/" + DT.FILE))]
    rec_ok = len(recs) == 2 and all(r["table"] == want and r["table"]["mode"] == "code" and r["table"]["gate"] == "draw"
                                    for r in recs)
    own = check(ARMS[42], ct_dir)
    refused = {"under ct_mx_s43's code table": check(ARMS[43], ct_dir), "under U2-mx's table": check(U2, ct_dir),
               "with no table (R-mx)": check(R_ARMS[42], ct_dir), "R's checkpoint under CT, no record": check(ARMS[42], r_dir)}
    record("CT7 records and resume: both saves name the code table; preflight resumes the CT smoke under its own table "
           "and refuses the other cases", rec_ok and own.ok and not any(v.ok for v in refused.values()),
           f"records {rec_ok} ({want}); own table: {own.ok} ({own.detail[:90]}); "
           + "; ".join(f"{k}: {'PASSED' if v.ok else 'refused'} ({v.detail[:110]})" for k, v in refused.items()))
    tdir = TMP / "ct7_transplant"
    if tdir.exists():
        shutil.rmtree(tdir)
    (tdir / "checkpoint-2").mkdir(parents=True)
    for f in (r_dir / "checkpoint-2").iterdir():
        (tdir / "checkpoint-2" / f.name).symlink_to(f)
    (tdir / "checkpoint-2" / DT.TRANSPLANT).write_text(json.dumps({"version": 1, "table": want}, indent=1) + "\n")
    with_rec = check(ARMS[42], tdir)
    other_rec = check(ARMS[43], tdir)
    record("CT7 control: R's checkpoint with a transplant record naming CT's table passes (and not under the other table)",
           with_rec.ok and not other_rec.ok,
           f"under ct_mx: {with_rec.ok} ({with_rec.detail[:90]}); under ct_mx_s43: {other_rec.ok} ({other_rec.detail[:100]})")


# ================================================================================================================ CT9
def ct9() -> None:
    from eo.eval import teacher_forced as TF
    from eo.train import code_table as CT
    from eo.train import depth_table as DT
    vmx = _vmx()
    cfg = vmx._compose(ARMS[42], vmx.SMOKE)
    m, _ = vmx._model(cfg, tiny=True, seed=0)
    m.eval()
    L = vmx._mor_layer(m)
    tab = L.eo_table
    bad, n_key, n_free = [], 0, 0
    for s, i, b in _stream_batches(1):
        out = TF.run_pass(m, [dict(b)], device="cpu", dtype=None, keep_tokens=True)
        dep = out["tokens"]["depth"].astype(np.int64)
        exp = _expected_key(b["input_ids"][:, :-1].numpy().astype(np.int64), _dep0(42))
        kd = exp >= 0
        n_key += int(kd.sum())
        n_free += int((~kd).sum())
        if dep.shape != exp.shape or not np.array_equal(dep[kd] - 1, exp[kd]):
            bad.append(f"{s}[{i}]: {int((dep[kd] - 1 != exp[kd]).sum()) if dep.shape == exp.shape else dep.shape}")
        if L.eo_table_slot is not None or L.eo_table_seed is not None:
            bad.append(f"{s}[{i}]: the hand-off was left set")
    record("CT9 run_pass hands over the code key: the realised depth at every image-input position is the table's",
           not bad and n_key > 0, f"one smoke micro-batch per stream; {n_key:,} image-input positions, {n_free:,} others; "
           f"off: {bad or 'none'}")
    b = _stream_batches(1)[0][2]
    err = _refusal(lambda: m.model(**{k: b[k] for k in ("input_ids", "attention_mask", "position_ids")}))
    record("CT9 control: a forward with the key withheld raises; a table model never falls back to the draw",
           err is not None and "no slot key" in err, f"{err}")
    EC = _ec()
    doc_ct = EC.depth_table_doc(tab)
    u2 = DT.read_block(vmx._compose(U2))
    doc_u2 = EC.depth_table_doc(u2)
    rec_ok = (doc_ct == {"mode": "code", "codes": TABLES[42], "sha256": _sha(REPO / TABLES[42]), "gate": "draw"}
              and doc_u2 == {"rows": u2["rows"], "gate": u2["gate"], "seed": u2["seed"]})
    runs = _smokes()
    ck = runs["ct"]["dir"] / "checkpoint-2"
    from eo.scripts.eval_forgetting import build_temporal
    why = {}
    for config in (ARMS[42], ARMS[43], R_ARMS[42], U2):
        model, _, _ = build_temporal(config, ck, device="cpu")
        why[config] = EC.table_refusal(model, ck)
        del model
    record("CT9 eval_checkpoint: its record names the code table (U2-mx's unchanged); its refusal refuses the CT smoke's "
           "checkpoint under the other seed's table, R-mx's and U2-mx's",
           rec_ok and why[ARMS[42]] is None and all(why[c] for c in (ARMS[43], R_ARMS[42], U2)),
           f"record {doc_ct}; U2-mx's record {doc_u2}; refusals of {ck}: "
           + "; ".join(f"{c}: {(w or 'none')[:110]}" for c, w in why.items()))


# ================================================================================================================ CT10
R_TREE_REF = "cc0936e"               # R42's and R43's RCP checkout code_mx: this commit plus P0's 26 files
P0_FILES = Path("/data/enric/rcp_mormx/p2/p0_files")
P0_SOURCE = Path("/data/enric/rcp_mormx/p2/MX_SOURCE.txt")
R_RECORDS = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-codetable/r_records")
R_RECORD_SHA = {42: "1b64beeeb10a647b51c298d69faa7230354cec5364ccb93ab482d2edf701ac04",
                43: "eb0b7206f3b3ac23281d9c59885b8eb5d86ecc3b396039fd7cba1b4b7a9af44c"}
LTS4 = "/mnt/lts4-students/scratch/students/guasch/mor-eo-rcp"
WS_N6 = "/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_n6_20261204_100011/temporal_data.json"
WS_BEN, WS_D8, WS_SEG = ("/data/enric/data/geobench2/benv2/tok", "/data/enric/data/geobench2_tta/benv2/tok",
                         "/data/enric/data/geobench2")
#: the workstation's path of each site override -> the string R's jobs passed on lts4 (rcp_mormx/m1, m2: jobs/mx_m*.sh)
SITE_PATHS = {WS_N6: f"{LTS4}/runs/pretrain/phase3/vanilla10cltrxnct_n6_20261204_100011/temporal_data.json",
              WS_BEN: f"{LTS4}/a4_ben/benv2/tok", WS_D8: f"{LTS4}/a4_ben/benv2_d8/tok", WS_SEG: f"{LTS4}/a2_seg/geobench2"}

PROBE10 = r'''
import hashlib, json, os, sys
root, out, arm, ovs = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.path.insert(0, root)
os.chdir(root)
import numpy as np
import torch
torch.set_num_threads(3)
from util.env import load_dotenv
load_dotenv()
os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
from eo.data import thread1_mix as TM


def h(a):
    a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


ds = TM.build_train(TM.compose(arm, ovs))
sc = ds.schedule
n = len(ds)
idx = set(range(32))
for k in range(len(TM.STREAMS)):
    at = np.flatnonzero(sc.codes == k)
    if len(at):
        idx |= {int(at[0]), int(at[len(at) // 2]), int(at[-1])}
idx |= {int(i) for i in np.random.default_rng(0).choice(n, 64, replace=False)}
mbs = {}
for i in sorted(idx):
    b = ds[i]
    mbs[str(i)] = {"stream": ds.stream_at(i)[0],
                   "keys": {k: [h(b[k]), list(b[k].shape), str(b[k].dtype)] for k in sorted(b)}}
res = {"root": root, "arm": arm, "overrides": ovs, "n": n, "settings": ds.data_settings,
       "codes": h(sc.codes), "ordinals": h(sc.ordinals), "schedule_sha256": sc.sha256(), "mbs": mbs}
with open(out, "w") as f:
    json.dump(res, f, indent=1)
'''


def _site(seed: int) -> list:
    """R's jobs' site overrides (jobs/mx_m2.sh: N6's record at seed 42 only, then BEN's and the maps' roots), in the
    workstation's paths."""
    ov = [f"thread1.replay.record={WS_N6}"] if seed == 42 else []
    return ov + [f"thread1.tasks.ben.overrides=['ben.root={WS_BEN}','ben.dihedral={WS_D8}']"] + \
        [f"thread1.tasks.{t}.overrides=['seg.root={WS_SEG}']" for t in ("pastis", "cloudsen12", "kurosiwo")]


def _r_tree() -> Path:
    """R's tree: git archive cc0936e plus P0's 26 files, each checked against MX_SOURCE.txt (what R's jobs checked)."""
    d = TMP / f"rtree_{R_TREE_REF}"
    want = {}
    for line in P0_SOURCE.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            sha, rel = line.split()
            want[rel] = sha
    if len(want) != 26:
        raise RuntimeError(f"MX_SOURCE.txt lists {len(want)} files, not 26")
    if not (d / "pretrain.py").is_file():
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        subprocess.run(f"git -C {REPO} archive {R_TREE_REF} | tar -x -C {d}", shell=True, check=True)
        for rel in want:
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(P0_FILES / rel, d / rel)
    off = [rel for rel, sha in want.items() if _sha(d / rel) != sha]
    if off:
        raise RuntimeError(f"R's tree's P0 files differ from MX_SOURCE.txt: {off}")
    return d


def _probe10(tag: str, root: Path, arm: str, ovs: list, env: dict) -> dict:
    probe = TMP / "ct10_probe.py"
    probe.write_text(PROBE10)
    o = TMP / f"ct10_{tag}.json"
    if o.exists():
        o.unlink()
    t0 = time.time()
    r = subprocess.run([sys.executable, str(probe), str(root), str(o), arm, json.dumps(ovs)], env=env,
                       capture_output=True, text=True, timeout=3600)
    print(f"  CT10 stream probe {tag}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
    if r.returncode != 0 or not o.is_file():
        raise RuntimeError(f"probe {tag} exit {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[-4:]}")
    return json.loads(o.read_text())


def _to_lts4(v):
    """Every workstation site path inside a string replaced by the lts4 string R's jobs passed (longest first)."""
    import re
    pat = re.compile("|".join(re.escape(k) for k in sorted(SITE_PATHS, key=len, reverse=True)))
    if isinstance(v, str):
        return pat.sub(lambda m: SITE_PATHS[m.group(0)], v)
    if isinstance(v, dict):
        return {k: _to_lts4(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_to_lts4(x) for x in v]
    return v


def ct10() -> None:
    _vmx()                                   # .env into this process's environment, which the probes inherit
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", WANDB_MODE="disabled")
    rt = _r_tree()
    # (a) R's model in R's tree: CT5's probe in both trees
    probe = TMP / "ct5_probe.py"
    probe.write_text(PROBE)
    outs = {}
    for tag, root, arms in (("rtree", rt, [R_ARMS[42], U2]), ("tree", REPO, [R_ARMS[42], U2, ARMS[42]])):
        o = TMP / f"ct10a_{tag}.json"
        if o.exists():
            o.unlink()
        t0 = time.time()
        r = subprocess.run([sys.executable, str(probe), str(root), str(o), ",".join(arms)], env=env, capture_output=True,
                           text=True, timeout=3600)
        print(f"  CT10 model probe {tag}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
        if r.returncode != 0 or not o.is_file():
            raise RuntimeError(f"model probe {tag} exit {r.returncode}: {(r.stdout + r.stderr).strip().splitlines()[-4:]}")
        outs[tag] = json.loads(o.read_text())
    rr, tr = outs["rtree"], outs["tree"]
    off = [f"{arm}: {k}" for arm in (R_ARMS[42], U2) for k in ("read_block", "identity", "init", "per")
           if rr[arm][k] != tr[arm][k]]
    record(f"CT10 (a) R's model in R's tree: R-mx's and U2-mx's read_block, initial weights, logits, losses and "
           f"gradients in R's tree ({R_TREE_REF} plus P0's 26 files) equal the launch tree's bit for bit", not off,
           f"4 smoke micro-batches (single, temporal, kurosiwo, ben1), tiny models, train mode; differing: "
           f"{off or 'none'}; R's losses in R's tree {[v['loss'] for v in rr[R_ARMS[42]]['per'].values()]}")
    dif = {s: (tr[ARMS[42]]["per"][s]["logits"] != rr[R_ARMS[42]]["per"][s]["logits"],
               tr[ARMS[42]]["per"][s]["loss"] != rr[R_ARMS[42]]["per"][s]["loss"]) for s in rr[R_ARMS[42]]["per"]}
    record("CT10 (a) control: the launch tree's CT-mx against R's tree's R-mx differs in logits and loss on every stream",
           all(a and b for a, b in dif.values()), f"(logits differ, loss differs) by stream {dif}")
    # (b) R's stream in both trees, at each seed
    got = {}
    for seed in (42, 43):
        got[("r", seed)] = _probe10(f"rtree_s{seed}", rt, R_ARMS[seed], _site(seed), env)
        got[("l", seed)] = _probe10(f"tree_s{seed}", REPO, ARMS[seed], _site(seed), env)
    bad, det = [], []
    for seed in (42, 43):
        a, b = got[("r", seed)], got[("l", seed)]
        for k in ("n", "settings", "codes", "ordinals", "schedule_sha256"):
            if a[k] != b[k]:
                bad.append(f"s{seed} {k}")
        if a["mbs"] != b["mbs"]:
            bad.append(f"s{seed} micro-batches: {sum(a['mbs'].get(i) != b['mbs'].get(i) for i in set(a['mbs']) | set(b['mbs']))} "
                       f"of {len(set(a['mbs']) | set(b['mbs']))} differ")
        det.append(f"s{seed}: {len(b['mbs'])} micro-batches over the streams "
                   f"{sorted({m['stream'] for m in b['mbs'].values()})}, schedule {b['schedule_sha256'][:12]}")
    record("CT10 (b) R's stream in both trees: R-mx in R's tree and CT-mx in the launch tree, the site's overrides in the "
           "workstation's paths, build equal data records, schedules and micro-batches (the five keys) at each seed",
           not bad, f"differing: {bad or 'none'}; " + "; ".join(det))
    l42, l43 = got[("l", 42)], got[("l", 43)]
    common = sorted(set(l42["mbs"]) & set(l43["mbs"]), key=int)
    ndif = sum(l42["mbs"][i] != l43["mbs"][i] for i in common)
    by_stream = {}
    for i in common:
        s = l42["mbs"][i]["stream"]
        d0, d1 = by_stream.get(s, (0, 0))
        by_stream[s] = (d0 + (l42["mbs"][i] != l43["mbs"][i]), d1 + 1)
    record("CT10 (b) control: seed 43's record and micro-batches differ from seed 42's (the schedule, built from each "
           "seed's task totals: reported)", l42["settings"] != l43["settings"] and ndif > 0,
           f"records differ: {l42['settings'] != l43['settings']}; micro-batches differing at the common indices: "
           f"{ndif} of {len(common)}, by stream (differ, of) {by_stream}; schedules equal: "
           f"{l42['schedule_sha256'] == l43['schedule_sha256']}")
    # (c) R's own records, from lts4
    from eo.data.temporal_dataset import write_data_record
    shas, left = {}, []
    for seed in (42, 43):
        mapped = _to_lts4(got[("l", seed)]["settings"])
        if "/data/enric" in json.dumps(mapped):
            left.append(seed)
        d = TMP / f"ct10c_s{seed}"
        if d.exists():
            shutil.rmtree(d)
        shas[seed] = _sha(write_data_record(d, mapped))
    files = {seed: _sha(R_RECORDS / f"r{seed % 100}_temporal_data.json") for seed in (42, 43)}
    ok = not left and all(files[s] == R_RECORD_SHA[s] == shas[s] for s in (42, 43))
    record("CT10 (c) R's own records: the launch tree's data record at each seed, its workstation paths mapped to the "
           "lts4 strings R's jobs passed and written by write_data_record, equals R's temporal_data.json from lts4 byte "
           "for byte", ok, f"written {{42: {shas[42][:16]}, 43: {shas[43][:16]}}}; R's files {{42: {files[42][:16]}, "
           f"43: {files[43][:16]}}} (expected {R_RECORD_SHA[42][:16]}, {R_RECORD_SHA[43][:16]}); workstation paths left "
           f"in: {left or 'none'}")
    record("CT10 (c) control: the seed-42 record written the same way differs from R43's file",
           shas[42] != files[43], f"seed 42's written {shas[42][:16]} against R43's {files[43][:16]}")


# =============================================================================================================== main
ORDER = ("CT0", "CT1", "CT6", "CT8", "CT2", "CT3", "CT5", "SMOKE", "CT4", "CT7", "CT9", "CT10")
FUNCS = {"CT0": ct0, "CT1": ct1, "CT2": ct2, "CT3": ct3, "CT4": ct4, "CT5": ct5, "CT6": ct6, "CT7": ct7, "CT8": ct8,
         "CT9": ct9, "CT10": ct10, "SMOKE": smoke}


def main() -> int:
    global REUSE_SMOKES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(ORDER), help=f"comma list of {','.join(ORDER)}")
    ap.add_argument("--out", required=True, help="the results' JSON")
    ap.add_argument("--reuse-smokes", action="store_true", help="reuse the two smoke runs when their checkpoint-2 exists")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (empty)")
    REUSE_SMOKES = a.reuse_smokes
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    unknown = [x for x in only if x not in FUNCS]
    if unknown:
        raise SystemExit(f"unknown checks {unknown}")
    torch.set_num_threads(3)
    TMP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in ORDER:
        if name not in only:
            continue
        t1 = time.time()
        try:
            FUNCS[name]()
        except Exception as e:                      # noqa: BLE001 - a check that raises fails
            record(f"{name} raised", False, f"{type(e).__name__}: {e}; {traceback.format_exc().splitlines()[-3:]}")
        print(f"  ({name}: {time.time() - t1:.0f} s)", flush=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {"when": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "head": head, "seconds": round(time.time() - t0),
           "files": {f: _sha(REPO / f) for f in UNDER_TEST}, "only": only, "results": RESULTS,
           "passed": all(r["ok"] for r in RESULTS)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print("\n" + "=" * 70)
    for r in RESULTS:
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['check']}")
    print("=" * 70)
    print(f"{'ALL PASS' if doc['passed'] else 'FAILED'}: {sum(r['ok'] for r in RESULTS)} of {len(RESULTS)}; {out}")
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
