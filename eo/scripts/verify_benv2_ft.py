#!/usr/bin/env python
"""Gate for A4 Step 4: BEN v2's training path on the Coords-free (nc) temporal layout (`.venv`; ZB13 runs in `a2seg`).

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_benv2_ft.py [--only ZB6,ZB7] [--out <json>]

Each check is paired with a control that must fail it. The data gate (ZB1-ZB5) is eo/scripts/verify_benv2.py.

  ZB6   registry: ben_vocab_nc's ids are temporal_vocab_nc's reserved block in ben_vocab's shape; label blocks round-
        trip; BEN under multimodal.vocab nc routes to it, v1 to ben_vocab; for_vocab_size by checkpoint size.
        Controls: v1's ids, a block moved into the date ids and a table without date rows are refused; 81,188 has no
        BEN layout; an nc block read by v1's decoder raises.
  ZB7   the index adapter: BEN v2's masks equal labels19.npy on every labelled row, the roles are the splits, test -1.
        Controls: the classes rolled by one disagree; a labels file with one test row labelled is refused.
  ZB8   the dataset on nc: sampled train and val examples at two epochs, rebuilt from the stored tokens; the same draws
        as a v1-layout dataset over the same root, whose sequences map onto these id for id. Test refused; its
        prompts end in nc's BO_BEN. Control: unmapped, the v1-layout sequences differ at every BO/EO and label id.
  ZB9   BEN v1 unchanged: examples and prompts bit-identical to HEAD's ben_dataset.py; from_config on b10_lora equals
        the old construction; HEAD's SplitEmbedding forward and state keys; frozen_rows, expected_vocab, no reset and
        no tail for v1; the decoder's v1 ids. Control: another epoch's draw differs (the comparison sees draws).
  ZB10  the reset: on the single-date base it reproduces the stored BEN rows bit for bit; on the pilot it equals an
        independent recomputation from the pilot's own nc rows; no other row moves. Controls: seed 1, and the mean
        over the whole table, do not reproduce the stored rows.
  ZB11  the overlays: benv2_lora differs from benv2_base in exactly the regime keys, benv2_base from its arm in exactly
        its declared keys; geometry, vocabulary and the budget's arithmetic. Controls: a stray key; vocab 81,188.
  ZB12  LoRA's split with its tail (the pilot, CPU): logits unchanged by the wrap; trainable = adapters + 21 rows;
        after 3 AdamW steps with weight decay 0.1 every frozen tensor bit-identical. Control: the two-part split
        trains 108 rows, and the date rows move.
  ZB13  macro F1 at 0.5 (eo/eval/ben.f1_macro_tm) against torchmetrics' MultilabelF1Score (a2seg). Controls: the
        nan-mean macro on a class with no support; >= at ties; unthresholded marginals above 1 (torchmetrics' sigmoid).
  ZB14  preflight from either base. Controls: eval role test, a root without tokens, a v1 base, an unknown source,
        the v1 layout at 81,296.
  ZB15  pretrain.py, 2 steps on CPU at fp32 from each base: finite losses with loss_BEN, the reset recorded (0 on the
        single-date base), checkpoint-2's frozen tensors equal the base's. Control: its BEN rows moved.
  ZB16  decoding on nc (CPU, the pilot): marginals finite, the cache check passes. Controls: v1 prompts on the nc
        model, and nc prompts on a v1-sized model, are refused before any forward.
  ZB17  Step 6's trial overlays (pre-registered 2026-11-30 14:13): T2-T5 each differ from benv2_lora (T1) in exactly
        their keys, with the budget's arithmetic; T4's plateau stop accepts its schedule; preflight passes each from
        the pilot. Controls: a stray key; T4 with eval_steps != save_steps refused by the stop.
  ZB18  T6's date input: each sampled patch's date block is temporal_vocab_nc's for its date and decodes back; the
        sequence is [date][inputs][labels] with the date on the lattice (inputs at 0 and 198, BO_BEN at 396 for S1+S2),
        the date unlabelled, and the inputs and labels those of the date-less example; prompts and their positions are
        the training example's prefix; decoding the pilot with explicit 0..L-1 positions equals decoding without them,
        and the lattice prompt's cache check passes; the fragment adds exactly ben.date and max_length. Controls: the
        same date prompts decoded at 0..L-1 give other marginals; a date on v1's layout or source is refused.
  ZB19  T6's five overlays (one per possible winner): each differs from its trial in exactly ben.date and max_length,
        builds a date dataset, and passes preflight from the pilot. Control: T6-from-T1 against T2 differs in more.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eo.ben import labels as L  # noqa: E402
from eo.data import ben_dataset as D  # noqa: E402
from eo.data import ben_vocab as V1  # noqa: E402
from eo.data import ben_vocab_nc as N  # noqa: E402
from eo.data import temporal_vocab_nc as T  # noqa: E402
from eo.terramesh_tok.contract import tok_dir_name  # noqa: E402

ROOT = Path(D.BENV2_ROOT)
SD_BASE = Path("/data/enric/runs/pretrain/temporal/base/b10cltrxnc_ext_temporal_nc_ckpt33000")
PL_BASE = Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960")
V1_BASE = Path("/data/enric/runs/pretrain/phase6/base/b10_ext_ckpt3300")
A2SEG_PY = "/data/enric/miniforge3/envs/a2seg/bin/python"
CONFIG = "eo_ben/benv2_lora"
#: benv2_base's keys that differ from arm_b10ctrxnc_vanilla's (composed 2026-11-30)
BASE_KEYS = {"ben.eval_role", "ben.loss_on", "ben.root", "ben.source", "ben.train_role", "dataset", "eval_steps",
             "finetune.init_from", "finetune.lora.alpha", "finetune.lora.r", "finetune.regime", "fixed_eval_steps",
             "fixed_save_steps", "lr_scheduler_kwargs.num_decay_steps", "max_length", "model_config.vocab_size",
             "multimodal.eval_split", "num_train_steps", "num_warmup_steps", "per_device_eval_batch_size",
             "per_device_train_batch_size", "save_steps", "stop_steps", "total_batch_size", "wandb_project"}
LORA_KEYS = {"finetune.regime", "learning_rate", "weight_decay"}
GEOMETRY = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "vocab_size")
RESULTS = []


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


def _flat_cfg(name: str, overrides=()):
    from omegaconf import OmegaConf
    return _flat(OmegaConf.to_container(_compose(name, overrides), resolve=False))


def _head_module(rel: str, name: str):
    """The module at `rel` as HEAD has it (git show), imported under its own name."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"], capture_output=True, text=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="zb9_")) / f"{name}.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --------------------------------------------------------------------------------------------- ZB6
def zb6() -> None:
    from omegaconf import OmegaConf
    from lm_dataset.modality_registry import get_registry
    ids = N.CLASS_IDS + [N.BO_BEN, N.EO_BEN]
    lay = (ids == list(range(T.BEN_BASE, T.BASE)) and N.TOTAL_VOCAB_SIZE == T.TOTAL_VOCAB_SIZE == 81_296
           and N.PAD_ID == T.PAD_ID == 81_187 and (N.BEN.bo_id, N.BEN.eo_id) == (T.BEN.bo_id, T.BEN.eo_id)
           and not N.layout_problems(N.CLASS_IDS, N.BO_BEN, N.EO_BEN, N.TOTAL_VOCAB_SIZE))
    rng = np.random.default_rng(0)
    masks = rng.integers(0, 1 << L.N_CLASSES, 3000).tolist() + [0, (1 << L.N_CLASSES) - 1]
    rt = all(N.decode_label_block(N.label_block(L.from_mask(m))) == L.from_mask(m) for m in masks)
    shifted = all([i + N.SHIFT for i in N.label_block(L.from_mask(m))] == V1.label_block(L.from_mask(m))
                  for m in masks[:500])
    lenient = N.decode_label_block([N.BO_BEN, N.CLASS_IDS[2], T.BO_DATE, 5, N.EO_BEN, N.CLASS_IDS[9]],
                                   strict=False) == [2]
    reg_nc = get_registry(OmegaConf.create(dict(dataset="ben_multimodal", multimodal=dict(vocab="nc")))) is N
    reg_v1 = get_registry(OmegaConf.create(dict(dataset="ben_multimodal"))) is V1
    sizes = (N.for_vocab_size(81_296) is N and N.for_vocab_size(87_577) is V1 and N.for_vocab_size(87_664) is V1)
    record("ZB6 registry", lay and rt and shifted and lenient and reg_nc and reg_v1 and sizes,
           f"BEN ids {ids[0]}..{ids[-1]} = temporal_vocab_nc's reserved block, PAD {N.PAD_ID}, table {N.TOTAL_VOCAB_SIZE} "
           f"= {lay}; {len(masks)} masks round-trip = {rt}, = v1's blocks shifted by {N.SHIFT} = {shifted}; lenient "
           f"decode stops at EO_BEN = {lenient}; routing nc -> ben_vocab_nc {reg_nc}, v1 -> ben_vocab {reg_v1}; "
           f"by size {sizes}")
    c1 = bool(N.layout_problems(V1.CLASS_IDS, V1.BO_BEN, V1.EO_BEN, N.TOTAL_VOCAB_SIZE))
    c2 = bool(N.layout_problems([i + N.N_NEW for i in N.CLASS_IDS], N.BO_BEN + N.N_NEW, N.EO_BEN + N.N_NEW,
                                N.TOTAL_VOCAB_SIZE))
    c3 = bool(N.layout_problems(N.CLASS_IDS, N.BO_BEN, N.EO_BEN, N.BASE + N.N_NEW))
    try:
        N.for_vocab_size(81_188)
        c4 = False
    except ValueError:
        c4 = True
    try:
        V1.decode_label_block(N.label_block([0, 3, 7]))
        c5 = False
    except ValueError:
        c5 = True
    record("ZB6 control: broken layouts refused", c1 and c2 and c3 and c4 and c5,
           f"v1's ids flagged {c1}; a block moved into the date ids flagged {c2}; a table without the date rows "
           f"flagged {c3}; 81,188 (nc without BEN) has no BEN layout {c4}; an nc block through v1's decoder raises {c5}")


# --------------------------------------------------------------------------------------------- ZB7
def zb7() -> None:
    import pandas as pd
    idx = D.load_index_v2(ROOT)
    raw = pd.read_parquet(ROOT / "index.parquet")
    y = np.load(ROOT / "labels19.npy")
    lab = ~idx["test"].to_numpy()
    bits = ((idx["labels19"].to_numpy()[lab, None] >> np.arange(L.N_CLASSES)) & 1).astype(np.int8)
    counts = {r: int(idx[r].sum()) for r in D.BENV2_ROLES}
    ok = (np.array_equal(bits, y[lab]) and (idx["labels19"].to_numpy()[~lab] == -1).all()
          and counts == {"train": 20_000, "val": 4_000, "test": 4_000}
          and (idx["s2"].to_numpy() == raw["patch_id"].astype(str).to_numpy()).all()
          and (idx["split"].to_numpy() == raw["split"].astype(str).to_numpy()).all()
          and all((idx[r].to_numpy() == (raw["split"].to_numpy() == r)).all() for r in D.BENV2_ROLES))
    record("ZB7 index adapter", ok, f"{int(lab.sum())} labelled rows' masks = labels19.npy bit for bit; test rows -1; "
           f"roles {counts}; patch ids and splits as index.parquet")
    rolled = ((np.roll(y[lab], 1, axis=1).astype(np.int64) << np.arange(L.N_CLASSES)).sum(1))
    c1 = float((rolled != idx["labels19"].to_numpy()[lab]).mean())
    tmp = Path(tempfile.mkdtemp(prefix="zb7_"))
    try:
        (tmp / "index.parquet").symlink_to(ROOT / "index.parquet")
        y2 = y.copy()
        t0 = int(np.flatnonzero(raw["split"].to_numpy() == "test")[0])
        y2[t0] = 0
        y2[t0, 4] = 1
        np.save(tmp / "labels19.npy", y2)
        try:
            D.load_index_v2(tmp)
            c2 = False
        except RuntimeError:
            c2 = True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    record("ZB7 control: a rolled class order, a labelled test row", c1 > 0.9 and c2,
           f"the classes rolled by one disagree on {c1:.1%} of rows; one labelled test row refused {c2}")


# --------------------------------------------------------------------------------------------- ZB8
def _map_v1_to_nc(ids: torch.Tensor) -> torch.Tensor:
    """v1-layout ids of a BEN example -> nc ids: input BO/EO, BEN's block and PAD; image codes are the same."""
    m = {V1.PAD_ID: N.PAD_ID, V1.BO_BEN: N.BO_BEN, V1.EO_BEN: N.EO_BEN,
         **{V1.BASE + c: N.BASE + c for c in range(N.N_CLASSES)}}
    for mod in V1.INPUT_MODALITIES.values():
        a, b = V1.get_modality(mod), N.get_modality(mod)
        m[a.bo_id], m[a.eo_id] = b.bo_id, b.eo_id
    return torch.tensor([m.get(int(t), int(t)) for t in ids])


def zb8() -> None:
    tok = {s: np.load(ROOT / tok_dir_name(m) / "tokens.npy", mmap_mode="r") for s, m in N.INPUT_MODALITIES.items()}
    keys = {"input_ids", "attention_mask", "labels", "position_ids", "modality_ids"}
    n_ok = n = n_map = n_diff = 0
    conds = set()
    for role in ("train", "val"):
        ds = D.BenTokenDataset(root=ROOT, role=role, vocab=N, source="benv2")
        dv = D.BenTokenDataset(root=ROOT, role=role, source="benv2")          # v1's layout, the same root
        pos = np.random.default_rng(1).choice(len(ds), 40, replace=False)
        for ep in (0, 1):
            ds.set_epoch(ep)
            dv.set_epoch(ep)
            for p in pos:
                p, row = int(p), int(ds.rows[int(p)])
                x, xv = ds[p], dv[p]
                srcs = ds.inputs_for(p)
                conds.add("+".join(srcs))
                want = []
                for s in srcs:
                    info = N.get_modality(N.INPUT_MODALITIES[s])
                    want += [info.bo_id] + (np.asarray(tok[s][row], np.int64) + info.codebook_offset).tolist() \
                        + [info.eo_id]
                block = N.label_block(L.from_mask(int(ds.labels19[row])))
                want += block
                ids = x["input_ids"]
                n_real = len(want)
                lab = x["labels"]
                lab_want = torch.full_like(lab, -100)
                lab_want[n_real - len(block) + 1: n_real] = torch.tensor(block[1:])
                good = (set(x) == keys and tuple(ids.shape) == (417,) and ids[:n_real].tolist() == want
                        and (ids[n_real:] == N.PAD_ID).all() and int(x["attention_mask"].sum()) == n_real
                        and torch.equal(lab, lab_want) and srcs == dv.inputs_for(p))
                n_ok += int(good)
                n += 1
                mapped = {k: (_map_v1_to_nc(v) if k == "input_ids" else
                              torch.where(v == -100, v, _map_v1_to_nc(v)) if k == "labels" else v) for k, v in xv.items()}
                n_map += int(_same(mapped, x))
                at = torch.isin(ids, torch.tensor([N.get_modality(m).bo_id for m in N.INPUT_MODALITIES.values()]
                                                  + [N.get_modality(m).eo_id for m in N.INPUT_MODALITIES.values()]
                                                  + N.CLASS_IDS + [N.BO_BEN, N.EO_BEN]))
                n_diff += int(bool((xv["input_ids"][at] != ids[at]).all()))
    try:
        D.BenTokenDataset(root=ROOT, role="test", vocab=N, source="benv2")
        t_ref = False
    except ValueError:
        t_ref = True
    pt = D.BenTokenDataset(root=ROOT, role="test", vocab=N, source="benv2", prompts_only=True)
    pr = pt.prompt(0, "S1S2")
    try:
        pt.classes(int(pt.rows[0]))
        t_lab = False
    except RuntimeError:
        t_lab = True
    p_ok = int(pr[-1]) == N.BO_BEN and len(pr) == 2 * D.INPUT_WIDTH + 1 and t_ref and t_lab
    record("ZB8 dataset on nc", n_ok == n and n_map == n and p_ok,
           f"{n_ok}/{n} sampled train and val examples at epochs 0 and 1 rebuilt from the stored tokens (nc BO/EO, the "
           f"label block, labels only on c..EO_BEN, PAD {N.PAD_ID}, 417 long), inputs drawn {sorted(conds)}; "
           f"{n_map}/{n} equal the v1-layout dataset's id for id after the map; test refused {t_ref}, its prompts end "
           f"in BO_BEN {N.BO_BEN} with no labels served = {p_ok}")
    record("ZB8 control: the v1 layout unmapped", n_diff == n,
           f"{n_diff}/{n} v1-layout examples differ at every BO/EO and label position")


# --------------------------------------------------------------------------------------------- ZB9
def zb9() -> None:
    from eo.eval import ben as E
    from eo.finetune import init as I
    from eo.finetune import lora as LR
    H = _head_module("eo/data/ben_dataset.py", "ben_dataset_head")
    HL = _head_module("eo/finetune/lora.py", "lora_head")
    HE = _head_module("eo/eval/ben.py", "eval_ben_head")
    idx = H.load_index()
    n = n_ok = n_pr = 0
    for role, cond in (("ft_train", "random"), ("ft_valsel", "random"), ("test_a", "S1S2")):
        a = H.BenTokenDataset(role=role, condition=cond, index=idx)
        b = D.BenTokenDataset(role=role, condition=cond, index=idx)
        pos = np.random.default_rng(2).choice(len(a), 25, replace=False)
        for ep in (0, 3):
            a.set_epoch(ep)
            b.set_epoch(ep)
            for p in pos:
                n += 1
                n_ok += int(_same(a[int(p)], b[int(p)]))
        n_pr += int(all(torch.equal(a.prompt(int(p), c), b.prompt(int(p), c)) for p in pos[:5] for c in D.CONDITIONS))
    cfg = _compose("eo_ben/b10_lora", ["finetune.init_from=/nonexistent"])
    bc = cfg.get("ben")
    f = D.from_config(cfg, "ft_train", max_length=cfg.max_length, root=D.DEFAULT_ROOT, index=idx)
    old = H.BenTokenDataset(root=D.DEFAULT_ROOT, role="ft_train", condition="random", seed=cfg.get("seed", 42),
                            max_length=cfg.max_length, loss_on=bc.get("loss_on", "labels"),
                            conditions=tuple(bc.get("conditions", None) or H.CONDITIONS),
                            gen_s2=bc.get("gen_s2", None), index=idx)
    fc = f.V is V1 and all(_same(f[i], old[i]) for i in range(0, len(f), len(f) // 20))
    w = torch.randn(100, 8)
    se, sh = LR.SplitEmbedding(w, 80), HL.SplitEmbedding(w, 80)
    ids = torch.tensor([[0, 5, 79, 80, 99, 85], [1, 2, 3, 4, 5, 6]])
    h = torch.randn(3, 8)
    lo = (torch.equal(se(ids), sh(ids)) and set(dict(se.named_parameters())) == set(dict(sh.named_parameters()))
          and torch.equal(LR.SplitLMHead(se)(h), HL.SplitLMHead(sh)(h)) and se.tail is None)
    rows = (I.frozen_rows(cfg) == V1.BASE and I.expected_vocab(cfg) == V1.TOTAL_VOCAB_SIZE
            and I.trainable_rows(cfg) is None and I.reset_spec(cfg) is None)
    dec = E.ALLOWED == HE.ALLOWED and E.layout_of(SimpleNamespace(config=SimpleNamespace(vocab_size=87_577))) is V1
    record("ZB9 BEN v1 unchanged", n_ok == n and n_pr == 3 and fc and lo and rows and dec,
           f"{n_ok}/{n} examples (ft_train, ft_valsel random; test_a S1S2; epochs 0 and 3) and every condition's "
           f"prompts bit-identical to HEAD's ben_dataset; from_config on b10_lora = the old construction {fc}; "
           f"SplitEmbedding without a tail = HEAD's (forward, head, keys) {lo}; frozen rows {I.frozen_rows(cfg)}, "
           f"vocab {I.expected_vocab(cfg)}, no tail, no reset {rows}; the decoder's v1 ids {dec}")
    a = H.BenTokenDataset(role="ft_train", condition="random", index=idx)
    b = D.BenTokenDataset(role="ft_train", condition="random", index=idx)
    a.set_epoch(0)
    b.set_epoch(1)
    nd = sum(not _same(a[i], b[i]) for i in range(40))
    record("ZB9 control: another epoch's draw", nd > 0, f"{nd}/40 examples differ between epochs 0 and 1")


# --------------------------------------------------------------------------------------------- ZB10
class _Stub(torch.nn.Module):
    """The tied table alone, as extend.reset_rows sees a model."""

    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(w.shape[0], w.shape[1])
        self.model.embed_tokens.weight.data.copy_(w)
        self.lm_head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.config = SimpleNamespace(vocab_size=int(w.shape[0]))


def zb10() -> None:
    from safetensors.torch import load_file
    from eo.finetune import extend as X
    k = "model.embed_tokens.weight"
    sd, pl = load_file(str(SD_BASE / "model.safetensors"))[k], load_file(str(PL_BASE / "model.safetensors"))[k]
    lo, hi = N.TRAIN_ROWS
    out = {}
    for name, w in (("single-date", sd), ("pilot", pl)):
        m = _Stub(w)
        rep = X.reset_rows(m, **N.RESET)
        after = m.model.embed_tokens.weight.data
        others = torch.equal(after[:lo], w[:lo]) and torch.equal(after[hi:], w[hi:])
        g = torch.Generator(device="cpu").manual_seed(0)
        ref = w[:N.BASE].float()
        indep = (ref.mean(0, keepdim=True) + 0.01 * ref.std(0, keepdim=True)
                 * torch.randn(T.N_APPENDED, w.shape[1], generator=g))[: hi - lo].to(w.dtype)
        out[name] = (rep, others, torch.equal(after[lo:hi], indep), float((after[lo:hi] - w[lo:hi]).abs().max()))
    s_rep, s_oth, s_ind, s_d = out["single-date"]
    p_rep, p_oth, p_ind, p_d = out["pilot"]
    ok = s_d == 0.0 and s_oth and s_ind and p_oth and p_ind and p_d > 1e-2 and p_rep["max_abs_change"] == p_d
    record("ZB10 reset of BEN's rows", ok,
           f"single-date base: the reset reproduces its stored rows (max |d| {s_d}), = the independent recomputation "
           f"{s_ind}, no other row moved {s_oth}; pilot: = the recomputation from its own nc rows {p_ind}, its rows "
           f"replaced (max |d| {p_d:.3f}, median rel {p_rep['rel_change_median']:.3f}), no other row moved {p_oth}")
    m1 = _Stub(sd)
    X.reset_rows(m1, **{**N.RESET, "seed": 1})
    c1 = float((m1.model.embed_tokens.weight.data[lo:hi] - sd[lo:hi]).abs().max())
    m2 = _Stub(sd)
    X.reset_rows(m2, **{**N.RESET, "noise": 0.02})
    c2 = float((m2.model.embed_tokens.weight.data[lo:hi] - sd[lo:hi]).abs().max())
    record("ZB10 control: another seed, another noise", c1 > 1e-3 and c2 > 1e-4,
           f"seed 1 misses the stored rows by {c1:.4f}; noise 0.02 by {c2:.4f}")


# --------------------------------------------------------------------------------------------- ZB11
def zb11() -> None:
    from lm_dataset.modality_registry import assert_vocab_size
    b, l = _flat_cfg("eo_ben/benv2_base"), _flat_cfg(CONFIG)
    a = _flat_cfg("eo_terramesh/arm_b10ctrxnc_vanilla")

    def diff(x, y):
        return {k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")}
    d_lora, d_base = diff(b, l), diff(a, b)
    # every model key but the vocabulary is the arm's; and both bases' config.json have the overlay's geometry
    geo = all(b[k] == a[k] for k in a if k.startswith("model_config.") and k != "model_config.vocab_size")
    for base in (SD_BASE, PL_BASE):
        cj = json.loads((base / "config.json").read_text())
        geo &= (cj["num_hidden_layers"] == b["model_config.num_hidden_layers"]
                and cj["vocab_size"] == b["model_config.vocab_size"] == N.TOTAL_VOCAB_SIZE
                and all(cj[g] == json.loads((SD_BASE / "config.json").read_text())[g] for g in GEOMETRY))
    n_train = 20_000
    per_epoch = math.ceil(math.ceil(n_train / l["per_device_train_batch_size"])
                          / (l["total_batch_size"] // l["per_device_train_batch_size"]))
    steps = 6 * per_epoch
    budget = (per_epoch == 313 and l["num_train_steps"] == l["stop_steps"] == steps
              and l["num_warmup_steps"] == int(0.05 * steps) and l["lr_scheduler_kwargs.num_decay_steps"] == int(0.2 * steps)
              and l["save_steps"] == per_epoch and l["eval_steps"] == per_epoch // 2
              and l["lr_scheduler_type"] == "warmup_stable_decay")
    cfg = _compose(CONFIG, ["finetune.init_from=/nonexistent"])
    rest = (l["max_length"] == D.MAX_LENGTH_BOUND and l["precision"] == "bf16" and l["dataset"] == "ben_multimodal"
            and l["ben.source"] == "benv2" and (l["ben.train_role"], l["ben.eval_role"]) == ("train", "val")
            and l["multimodal.vocab"] == "nc" and assert_vocab_size(cfg) == N.TOTAL_VOCAB_SIZE
            and (l["finetune.regime"], l["learning_rate"], l["weight_decay"], l["finetune.lora.r"],
                 l["finetune.lora.alpha"]) == ("lora", 1e-3, 0.0, 16, 32))
    record("ZB11 overlays", d_lora == LORA_KEYS and d_base == BASE_KEYS and geo and budget and rest,
           f"benv2_lora - benv2_base = {sorted(d_lora)}; benv2_base - arm = its {len(BASE_KEYS)} declared keys "
           f"{d_base == BASE_KEYS}; geometry = arm_b10ctrxnc's and both bases' config.json {geo}; {per_epoch} steps an epoch, {steps} in 6, warmup "
           f"{l['num_warmup_steps']}, decay {l['lr_scheduler_kwargs.num_decay_steps']}, save {l['save_steps']}, eval "
           f"{l['eval_steps']} = {budget}; vocab {N.TOTAL_VOCAB_SIZE} checked, bf16, 417, benv2 train/val, LoRA r16 "
           f"LR 1e-3 no decay = {rest}")
    stray = diff(b, _flat_cfg(CONFIG, ["max_length=416"])) != LORA_KEYS
    try:
        assert_vocab_size(_compose(CONFIG, ["finetune.init_from=/x", "model_config.vocab_size=81188"]))
        c_v = False
    except ValueError:
        c_v = True
    record("ZB11 control: a stray key, the nc table without BEN", stray and c_v,
           f"max_length 416 on the LoRA overlay breaks the exact diff {stray}; vocab 81,188 refused {c_v}")


# --------------------------------------------------------------------------------------------- ZB12
def _val_batch(n: int = 2, cond: str = "S1S2"):
    ds = D.BenTokenDataset(root=ROOT, role="val", condition=cond, vocab=N, source="benv2")
    xs = [ds[i] for i in range(n)]
    return {k: torch.stack([x[k] for x in xs]) for k in ("input_ids", "attention_mask", "labels", "position_ids")}


def _base_model(base: Path):
    from eo.finetune import extend as X
    from eo.finetune import init as I
    from eo.generate import conditional as G
    model, cfg = G.build_model(CONFIG, None, device="cpu", overrides=[f"finetune.init_from={base}"])
    I.strict_load(model, base)
    X.assert_tied(model)
    X.reset_rows(model, **I.reset_spec(cfg))
    return model, cfg


def _steps(model, batch, n=3, wd=0.1):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=wd)
    for _ in range(n):
        loss = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                     position_ids=batch["position_ids"], labels=batch["labels"]).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return float(loss)


def zb12() -> None:
    from eo.finetune import init as I
    from eo.finetune import lora as LR
    torch.manual_seed(0)
    batch = _val_batch()
    model, cfg = _base_model(PL_BASE)
    kw = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], position_ids=batch["position_ids"])
    with torch.no_grad():
        ref = model(**kw).logits.float()
    rep = LR.apply_lora(model, 16, 32.0, I.frozen_rows(cfg), I.trainable_rows(cfg))
    with torch.no_grad():
        wrapped = model(**kw).logits.float()
    d_wrap = float((ref - wrapped).abs().max())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    split = model.model.embed_tokens
    frozen = LR.frozen_state(model)
    new0 = split.new.detach().clone()
    loss = _steps(model, batch)
    params = dict(model.named_parameters())
    still = sum(torch.equal(v, params[k].detach().cpu()) for k, v in frozen.items())
    moved_new = float((split.new.detach() - new0).abs().max())
    ok = (d_wrap <= 1e-5 and trainable == rep["adapter_params"] + 21 * 576 and split.new.shape[0] == 21
          and split.tail.shape[0] == 87 and still == len(frozen) and moved_new > 0 and math.isfinite(loss))
    record("ZB12 LoRA split with its tail", ok,
           f"logits unchanged by the wrap (max |d| {d_wrap:.1e}); trainable {trainable:,} = adapters "
           f"{rep['adapter_params']:,} + 21 x 576; rows {rep.get('trainable_rows')} trainable, a tail of "
           f"{split.tail.shape[0]}; after 3 AdamW steps (LR 1e-3, weight decay 0.1, loss {loss:.3f}) {still}/{len(frozen)} "
           f"frozen tensors bit-identical, BEN's rows moved {moved_new:.2e}")
    del model
    model, cfg = _base_model(PL_BASE)
    LR.apply_lora(model, 16, 32.0, I.frozen_rows(cfg), None)
    split = model.model.embed_tokens
    dates0 = split.new.detach()[21:].clone()
    _steps(model, batch)
    moved_dates = float((split.new.detach()[21:] - dates0).abs().max())
    record("ZB12 control: the two-part split", split.new.shape[0] == 108 and moved_dates > 0,
           f"without the tail {split.new.shape[0]} rows train, and after the same steps the 87 date rows moved by "
           f"{moved_dates:.2e}")


# --------------------------------------------------------------------------------------------- ZB13
_ZB13 = r'''
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
from eo.eval.ben import f1_macro_tm, f1_scores
from torchmetrics.classification import MultilabelF1Score
import torchmetrics
def tm(y, s):
    return float(MultilabelF1Score(num_labels=19, average="macro", threshold=0.5)(
        torch.tensor(np.asarray(s, np.float32)), torch.tensor(np.asarray(y, np.int32))))
rng = np.random.default_rng(0)
y = rng.random((500, 19)) < 0.2; s = rng.random((500, 19))
y2 = y.copy(); y2[:, 3] = False; s2 = s.copy(); s2[:, 3] = 0.1
s3 = s.copy(); s3[::7] = 0.5
yv = np.load(sys.argv[2]).astype(np.int64)[np.load(sys.argv[3])].astype(bool)
sv = np.clip(0.35 * yv + 0.6 * rng.random(yv.shape), 0, 1)   # positives in [0.35, 0.95], negatives in [0, 0.6]
cases = {"random": (y, s), "a class with no support or prediction": (y2, s2), "ties at 0.5": (y, s3), "val-shaped": (yv, sv)}
out = {"torchmetrics": torchmetrics.__version__, "cases": {}}
for k, (yy, ss) in cases.items():
    ours, theirs = f1_macro_tm(yy, ss > 0.5)["macro_f1"], tm(yy, ss)
    out["cases"][k] = {"ours": ours, "torchmetrics": theirs, "diff": abs(ours - theirs)}
out["control_nanmean"] = {"nanmean": f1_scores(y2, s2 > 0.5)["macro_f1"], "torchmetrics": tm(y2, s2)}
out["control_ge"] = {"ge": f1_macro_tm(y, s3 >= 0.5)["macro_f1"], "torchmetrics": tm(y, s3)}
s4 = sv.copy(); s4[0, 0] = 1.2
out["control_above_one"] = {"ours": f1_macro_tm(yv, s4 > 0.5)["macro_f1"], "torchmetrics_raw": tm(yv, s4)}
print("ZB13JSON " + json.dumps(out))
'''


def zb13() -> None:
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="zb13_"))
    val = tmp / "val_rows.npy"
    np.save(val, np.flatnonzero(pd.read_parquet(ROOT / "index.parquet")["split"].astype(str).to_numpy() == "val"))
    try:
        r = subprocess.run([A2SEG_PY, "-c", _ZB13, str(REPO), str(ROOT / "labels19.npy"), str(val)],
                           capture_output=True, text=True, timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("ZB13JSON ")), None)
    if line is None:
        record("ZB13 macro F1 vs torchmetrics", False, f"a2seg exit {r.returncode}: {r.stderr[-400:]}")
        return
    o = json.loads(line[len("ZB13JSON "):])
    worst = max(c["diff"] for c in o["cases"].values())
    record("ZB13 macro F1 vs torchmetrics", worst <= 1e-6,
           f"torchmetrics {o['torchmetrics']} MultilabelF1Score(macro, 0.5) = f1_macro_tm within {worst:.1e} on "
           + "; ".join(f"{k} {v['ours']:.4f}" for k, v in o["cases"].items()))
    cn, cg, ca = o["control_nanmean"], o["control_ge"], o["control_above_one"]
    ok = (abs(cn["nanmean"] - cn["torchmetrics"]) > 1e-3 and abs(cg["ge"] - cg["torchmetrics"]) > 1e-4
          and abs(ca["ours"] - ca["torchmetrics_raw"]) > 1e-2)
    record("ZB13 control: nan-mean, >=, a marginal above 1", ok,
           f"nan-mean macro {cn['nanmean']:.4f} vs {cn['torchmetrics']:.4f}; >= at ties {cg['ge']:.4f} vs "
           f"{cg['torchmetrics']:.4f}; one marginal at 1.2 sends torchmetrics through its sigmoid: "
           f"{ca['torchmetrics_raw']:.4f} vs thresholded {ca['ours']:.4f}")


# --------------------------------------------------------------------------------------------- ZB14
def zb14() -> None:
    from eo.train import preflight as P
    cfgp = REPO / "conf/pretrain_vision" / f"{CONFIG}.yaml"

    def run(check, **ov):
        ctx = P.PreflightContext(gpu_alias="titanx", run_dir=Path("/data/enric/runs/pretrain/phase6/_zb14_probe"),
                                 config_path=cfgp, overrides=ov, env=dict(os.environ), check_torch=False)
        return check(ctx)
    res = {}
    for name, base in (("single-date", SD_BASE), ("pilot", PL_BASE)):
        for chk in (P.check_config, P.check_ben_data, P.check_init_from, P.check_coords):
            r = run(chk, **{"finetune.init_from": str(base)})
            res[f"{name} {r.name}"] = r
    ok = all(r.ok for r in res.values())
    record("ZB14 preflight", ok, "; ".join(f"{k}: {'pass' if r.ok else 'FAIL ' + r.detail}" for k, r in res.items()
                                           if "single" in k) + f"; and from the pilot: {res['pilot init from'].detail[:90]}")
    tmp = Path(tempfile.mkdtemp(prefix="zb14_"))
    try:
        for f in ("index.parquet", "labels19.npy"):
            (tmp / f).symlink_to(ROOT / f)
        bad = {
            "eval role test": run(P.check_ben_data, **{"finetune.init_from": str(SD_BASE), "ben.eval_role": "test"}),
            "a root without tokens": run(P.check_ben_data, **{"finetune.init_from": str(SD_BASE), "ben.root": str(tmp)}),
            "a v1 base (87,577)": run(P.check_init_from, **{"finetune.init_from": str(V1_BASE)}),
            "source benv3": run(P.check_ben_data, **{"finetune.init_from": str(SD_BASE), "ben.source": "benv3"}),
            "the v1 layout at 81,296": run(P.check_config, **{"finetune.init_from": str(SD_BASE),
                                                              "multimodal.vocab": "v1"}),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    record("ZB14 control: five broken launches", not any(r.ok for r in bad.values()),
           "; ".join(f"{k}: {'refused' if not r.ok else 'PASSED'} ({r.detail[:70]})" for k, r in bad.items()))


# --------------------------------------------------------------------------------------------- ZB15
def zb15() -> None:
    from safetensors.torch import load_file
    from util.env import load_dotenv
    load_dotenv()
    save = os.environ.get("MOR_SAVE_DIR", "")
    if not save.startswith("/data/"):
        raise RuntimeError(f"MOR_SAVE_DIR {save!r} is not under /data")
    for name, base in (("single-date", SD_BASE), ("pilot", PL_BASE)):
        rel = f"gate_benv2/{time.strftime('%Y%m%d_%H%M%S')}_zb15_{name}"
        out = Path(save) / "pretrain" / rel
        env = dict(os.environ, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        ov = {"name": out.name, "output_dir": rel, "wandb_run_name": out.name, "wandb": "false",
              "finetune.init_from": str(base), "num_train_steps": "2", "stop_steps": "2", "num_warmup_steps": "0",
              "lr_scheduler_kwargs.num_decay_steps": "0", "save_steps": "2", "eval_on_start": "false",
              "eval_steps": "1000", "total_batch_size": "4", "per_device_train_batch_size": "2", "logging_steps": "1",
              "dataloader_num_workers": "0", "precision": "fp32", "seed": "42", "hydra.run.dir": f"{out}/hydra"}
        cmd = [sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", CONFIG] \
            + [f"{k}={v}" for k, v in ov.items()]
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=3600)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pretrain.log").write_text(r.stdout + r.stderr)
        st = out / "trainer_state.json"
        hist = json.loads(st.read_text())["log_history"] if st.exists() else []
        losses = [h["loss"] for h in hist if "loss" in h]
        ben = [h.get("loss_BEN") for h in hist if "loss" in h]
        fi = json.loads((out / "finetune_init.json").read_text()) if (out / "finetune_init.json").exists() else {}
        reset = (fi.get("reset") or {}).get("max_abs_change")
        ck = out / "checkpoint-2" / "model.safetensors"
        frozen_ok = moved = False
        if ck.exists():
            s, b = load_file(str(ck)), load_file(str(base / "model.safetensors"))
            w = b["model.embed_tokens.weight"]
            lo, hi = N.TRAIN_ROWS
            pairs = [(k, k.replace(".weight", ".base.weight")) for k in b if "embed_tokens" not in k]
            frozen_ok = (torch.equal(s["model.embed_tokens.old"], w[:lo]) and torch.equal(s["model.embed_tokens.tail"], w[hi:])
                         and all(torch.equal(b[k], s[k2] if k2 in s else s[k]) for k, k2 in pairs))
            moved = float((s["model.embed_tokens.new"] - w[lo:hi]).abs().max())
        want_reset = (reset == 0.0) if name == "single-date" else (reset is not None and reset > 1e-2)
        ok = (r.returncode == 0 and len(losses) == 2 and all(math.isfinite(x) for x in losses)
              and all(x is not None and math.isfinite(x) for x in ben) and want_reset
              and fi.get("trainable_params") == 4_733_760 and frozen_ok)
        record(f"ZB15 pretrain.py from the {name} base", ok,
               f"exit {r.returncode}; losses {[round(x, 3) for x in losses]}, loss_BEN {[round(x, 3) for x in ben if x]}; "
               f"reset max |d| {reset}; trainable {fi.get('trainable_params')}; checkpoint-2's old, tail and every "
               f"other base tensor = the base's {frozen_ok}; {time.time() - t0:.0f} s, CPU fp32; log {out / 'pretrain.log'}")
        record(f"ZB15 control: BEN's rows moved ({name})", bool(moved) and moved > 1e-4,
               f"checkpoint-2's 21 BEN rows differ from the base's stored rows by {moved:.3e}")


# --------------------------------------------------------------------------------------------- ZB16
def zb16() -> None:
    from eo.eval import ben as E
    model, cfg = _base_model(PL_BASE)
    model.eval()
    ds = D.BenTokenDataset(root=ROOT, role="val", condition="S1S2", vocab=N, source="benv2")
    prompts = torch.stack([ds.prompt(i, "S1S2") for i in range(4)])
    cc = E.cache_check(model, prompts)
    r = E.decode_labels(model, prompts, k_samples=2, greedy=True, seed=0)
    ok = (cc["max_abs_logit_diff"] <= E.CACHE_TOL["none"] and np.isfinite(r["marginal"]).all()
          and (r["marginal"] >= 0).all() and r["greedy"].shape == (4, 19) and np.isfinite(r["slot_mass"]).all())
    record("ZB16 decoding on nc", ok,
           f"cache check max |d| {cc['max_abs_logit_diff']:.1e} (tol {E.CACHE_TOL['none']}); K = 2 marginals finite, in "
           f"[{r['marginal'].min():.3f}, {r['marginal'].max():.3f}]; greedy {r['greedy'].shape}; first-step slot mass "
           f"{r['slot_mass'].round(4).tolist()} (the base, before any fine-tune)")
    dv = D.BenTokenDataset(root=ROOT, role="val", condition="S1S2", source="benv2")
    v1p = torch.stack([dv.prompt(i, "S1S2") for i in range(4)])
    try:
        E.decode_labels(model, v1p, k_samples=0, greedy=True)
        c1 = False
    except ValueError:
        c1 = True
    stub = SimpleNamespace(config=SimpleNamespace(vocab_size=V1.TOTAL_VOCAB_SIZE))   # not callable: any forward raises
    try:
        E.decode_labels(stub, prompts, k_samples=0, greedy=True)
        c2 = False
    except ValueError:
        c2 = True
    record("ZB16 control: prompts of the other layout", c1 and c2,
           f"v1 prompts (ending {int(v1p[0, -1])}) on the nc model refused {c1}; nc prompts on a v1-sized model "
           f"refused before any forward {c2}")


# --------------------------------------------------------------------------------------------- ZB17
#: Step 6's trials: overlay -> the keys it changes from benv2_lora (T1)
TRIALS = {"eo_ben/benv2_lora_lr3e3": {"learning_rate"},
          "eo_ben/benv2_lora_e12": {"num_train_steps", "stop_steps", "num_warmup_steps",
                                    "lr_scheduler_kwargs.num_decay_steps"},
          "eo_ben/benv2_lora_plateau": {"learning_rate", "num_train_steps", "stop_steps", "num_warmup_steps",
                                        "lr_scheduler_kwargs.num_decay_steps", "eval_steps", "plateau_stop.enable",
                                        "plateau_stop.patience", "plateau_stop.rel", "plateau_stop.decay_frac",
                                        "plateau_stop.min_decay"},
          "eo_ben/benv2_full": {"finetune.regime", "learning_rate", "weight_decay"}}


def zb17() -> None:
    from eo.train import preflight as P
    from eo.train.plateau_stop import PlateauStopCallback
    t1 = _flat_cfg(CONFIG)

    def diff(x, y):
        return {k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")}
    E = 313
    d, f = {}, {}
    for name, keys in TRIALS.items():
        f[name] = _flat_cfg(name)
        d[name] = diff(t1, f[name]) == keys
    t2, t3, t4, t5 = (f[n] for n in TRIALS)
    arith = (t2["learning_rate"] == 3e-3
             and t3["num_train_steps"] == t3["stop_steps"] == 12 * E and t3["num_warmup_steps"] == int(0.05 * 12 * E)
             and t3["lr_scheduler_kwargs.num_decay_steps"] == int(0.2 * 12 * E)
             and t4["learning_rate"] == 3e-3 and t4["num_train_steps"] == t4["stop_steps"] == 50 * E
             and t4["num_warmup_steps"] == E and t4["lr_scheduler_kwargs.num_decay_steps"] == int(0.2 * 50 * E)
             and t4["eval_steps"] == t4["save_steps"] == E and t4["plateau_stop.enable"] is True
             and (t4["plateau_stop.patience"], t4["plateau_stop.rel"], t4["plateau_stop.decay_frac"],
                  t4["plateau_stop.min_decay"]) == (3, 1e-3, 0.25, 2)
             and (t5["finetune.regime"], t5["learning_rate"], t5["weight_decay"]) == ("full", 1e-4, 0.1))

    def begin(cfg_flat, cfg):
        args = SimpleNamespace(eval_strategy="steps", eval_steps=cfg_flat["eval_steps"], save_steps=cfg_flat["save_steps"],
                               lr_scheduler_type=cfg_flat["lr_scheduler_type"], output_dir=tempfile.mkdtemp(prefix="zb17_"),
                               lr_scheduler_kwargs={"num_decay_steps": cfg_flat["lr_scheduler_kwargs.num_decay_steps"]})
        cb = PlateauStopCallback(cfg, verbose=False)
        cb.on_train_begin(args, SimpleNamespace(global_step=0, max_steps=cfg_flat["num_train_steps"]), None)
        shutil.rmtree(args.output_dir, ignore_errors=True)
        return cb
    c4 = _compose("eo_ben/benv2_lora_plateau", ["finetune.init_from=/x"])
    cb = begin(t4, c4)
    stop_ok = (cb.E == E and cb.sched_decay_start == 50 * E - int(0.2 * 50 * E) and cb.patience == 3)
    cfgdir = REPO / "conf/pretrain_vision"
    pre = {}
    for name in [CONFIG] + list(TRIALS):
        for chk in (P.check_config, P.check_ben_data, P.check_init_from):
            ctx = P.PreflightContext(gpu_alias="a100", run_dir=Path("/data/enric/runs/pretrain/phase6/_zb17_probe"),
                                     config_path=cfgdir / f"{name}.yaml", overrides={"finetune.init_from": str(PL_BASE)},
                                     env=dict(os.environ), check_torch=False)
            r = chk(ctx)
            pre[f"{name.split('/')[-1]} {r.name}"] = r.ok
    ok = all(d.values()) and arith and stop_ok and all(pre.values())
    record("ZB17 Step 6's trial overlays", ok,
           f"each of T2-T5 differs from T1 in exactly its keys: {d}; budgets (12 x 313, 50 x 313, warmups and decays, "
           f"eval = save = 313, A2's plateau values, full at 1e-4 with decay 0.1) = {arith}; the plateau stop accepts "
           f"T4 (an epoch {cb.E} steps, the scheduled decay from step {cb.sched_decay_start}) = {stop_ok}; preflight "
           f"(config, BEN data, init from) from the pilot for T1-T5: {sum(pre.values())}/{len(pre)}")
    stray = diff(t1, _flat_cfg("eo_ben/benv2_lora_lr3e3", ["seed=43"])) != TRIALS["eo_ben/benv2_lora_lr3e3"]
    bad = dict(t4)
    bad["eval_steps"] = 156
    try:
        begin(bad, c4)
        c_stop = False
    except ValueError:
        c_stop = True
    record("ZB17 control: a stray key, T4 with eval != save", stray and c_stop,
           f"seed 43 on T2 breaks the exact diff {stray}; the plateau stop refuses eval_steps 156 with save_steps 313 "
           f"{c_stop}")


# --------------------------------------------------------------------------------------------- ZB18
def zb18() -> None:
    import pandas as pd
    from eo.data.temporal_index import date_ids, date_rule_report
    from eo.eval import ben as E
    raw = pd.read_parquet(ROOT / "index.parquet")
    n_blk = n = n_seq = n_pr = 0
    years = set()
    for role in ("train", "val"):
        dd = D.BenTokenDataset(root=ROOT, role=role, vocab=N, source="benv2", date="first", max_length=421)
        d0 = D.BenTokenDataset(root=ROOT, role=role, vocab=N, source="benv2")
        pos = np.random.default_rng(3).choice(len(dd), 30, replace=False)
        for ep in (0, 1):
            dd.set_epoch(ep)
            d0.set_epoch(ep)
            for p in pos:
                p, row = int(p), int(dd.rows[int(p)])
                y, dbin = (int(v) for v in date_ids([raw["date"].iloc[row]])[0])
                years.add(y)
                blk = dd.date_chunk(row)
                n_blk += int(blk.tolist() == T.date_block(y, dbin) and T.decode_date_block(blk.tolist()) == (y, dbin))
                x, x0 = dd[p], d0[p]
                m = int(x0["attention_mask"].sum())
                srcs = dd.inputs_for(p)
                ids, pid = x["input_ids"], x["position_ids"]
                w = [198] * len(srcs)
                lab_start = 4 + sum(w)
                want_pos = list(range(4)) + list(range(sum(w))) + list(range(sum(w), sum(w) + m - sum(w)))
                good = (ids[:4].tolist() == blk.tolist() and torch.equal(ids[4:4 + m], x0["input_ids"][:m])
                        and pid[:4 + m].tolist() == want_pos and (x["labels"][:4] == -100).all()
                        and torch.equal(x["labels"][4:4 + m], x0["labels"][:m])
                        and x["modality_ids"][1:3].tolist() == [N.MODALITY_TO_ID["Date"]] * 2
                        and int(x["attention_mask"].sum()) == m + 4 and tuple(ids.shape) == (421,)
                        and int(pid[lab_start]) == sum(w))
                n_seq += int(good)
                n += 1
            for c in D.CONDITIONS:
                pr, pp = dd.prompt(int(pos[0]), c), dd.prompt_positions(int(pos[0]), c)
                dd_fixed = D.BenTokenDataset(root=ROOT, role=role, condition=c, vocab=N, source="benv2", date="first",
                                             max_length=421)
                xf = dd_fixed[int(pos[0])]
                L_ = len(pr)
                n_pr += int(torch.equal(pr, xf["input_ids"][:L_]) and torch.equal(pp, xf["position_ids"][:L_])
                            and int(pr[-1]) == N.BO_BEN)
    rule = date_rule_report()["passed"]
    model, cfg = _base_model(PL_BASE)
    model.eval()
    dd = D.BenTokenDataset(root=ROOT, role="val", condition="S1S2", vocab=N, source="benv2", date="first", max_length=421)
    d0 = D.BenTokenDataset(root=ROOT, role="val", condition="S1S2", vocab=N, source="benv2")
    pr = torch.stack([dd.prompt(i, "S1S2") for i in range(2)])
    pp = torch.stack([dd.prompt_positions(i, "S1S2") for i in range(2)])
    p0 = torch.stack([d0.prompt(i, "S1S2") for i in range(2)])
    a = E.decode_labels(model, p0, k_samples=2, greedy=True, seed=0)
    b = E.decode_labels(model, p0, k_samples=2, greedy=True, seed=0,
                        position_ids=torch.arange(p0.shape[1]).expand(p0.shape[0], -1).contiguous())
    inert = all(np.array_equal(a[k], b[k]) for k in ("marginal", "greedy", "slot_mass"))
    cc = E.cache_check(model, pr, position_ids=pp)
    lat = E.decode_labels(model, pr, k_samples=2, greedy=True, seed=0, position_ids=pp)
    from omegaconf import OmegaConf
    frag = _flat(OmegaConf.to_container(OmegaConf.load(REPO / "conf/pretrain_vision/eo_ben/benv2_date.yaml")))
    cfg6 = _compose(CONFIG, ["finetune.init_from=/x", "+ben.date=first", "max_length=421"])
    d6 = D.from_config(cfg6, "train")
    frag_ok = (frag == {"ben.date": "first", "max_length": 421} and d6.date == "first"
               and d6.required_length <= 421 == d6.max_length)
    ok = (n_blk == n and n_seq == n and n_pr == 2 * len(D.CONDITIONS) * 2 and rule and inert and frag_ok
          and cc["max_abs_logit_diff"] <= E.CACHE_TOL["none"] and np.isfinite(lat["marginal"]).all()
          and years <= {2, 3})
    record("ZB18 T6's date input", ok,
           f"{n_blk}/{n} date blocks = temporal_vocab_nc's for the patch's date and decode back (year ids {sorted(years)}: "
           f"2017-2018, trained); {n_seq}/{n} sequences [date][inputs][labels] on the lattice, the date unlabelled, the "
           f"rest the date-less example's; {n_pr}/{4 * len(D.CONDITIONS)} prompts and positions = the example's prefix; "
           f"temporal_index's date rule on its hand cases {rule}; decoding at explicit 0..L-1 = decoding without "
           f"positions {inert}; the lattice prompt's cache check {cc['max_abs_logit_diff']:.1e}; the fragment is exactly "
           f"ben.date first and max_length 421, and T1 with it builds a date dataset needing {d6.required_length} = {frag_ok}")
    with torch.no_grad():
        l_lat = model(input_ids=pr, position_ids=pp).logits[:, -1].float()
        l_seq = model(input_ids=pr).logits[:, -1].float()
    c1 = float((l_lat - l_seq).abs().max())
    try:
        D.BenTokenDataset(root=ROOT, role="val", source="benv2", date="first")          # v1's layout
        c2 = False
    except ValueError:
        c2 = True
    record("ZB18 control: 0..L-1 positions, a date on v1's layout", c1 > 0.5 and c2,
           f"read at 0..L-1, the date prompts' next-token logits at BO_BEN move by up to {c1:.2f} (the image blocks "
           f"four positions off their lattice); a date on ben_vocab's layout refused {c2}")


# --------------------------------------------------------------------------------------------- ZB19
T6_FROM = {1: "eo_ben/benv2_lora", 2: "eo_ben/benv2_lora_lr3e3", 3: "eo_ben/benv2_lora_e12",
           4: "eo_ben/benv2_lora_plateau", 5: "eo_ben/benv2_full"}


def zb19() -> None:
    from eo.train import preflight as P

    def diff(x, y):
        return {k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")}
    res = {}
    for k, trial in T6_FROM.items():
        name = f"eo_ben/benv2_t6_t{k}"
        f6, ft = _flat_cfg(name), _flat_cfg(trial)
        d = diff(ft, f6) == {"ben.date", "max_length"} and f6["ben.date"] == "first" and f6["max_length"] == 421
        ds = D.from_config(_compose(name, ["finetune.init_from=/x"]), "val")
        ok_ds = ds.date == "first" and ds.required_length <= 421
        pre = True
        for chk in (P.check_config, P.check_ben_data, P.check_init_from):
            ctx = P.PreflightContext(gpu_alias="a100", run_dir=Path("/data/enric/runs/pretrain/phase6/_zb19_probe"),
                                     config_path=REPO / "conf/pretrain_vision" / f"{name}.yaml",
                                     overrides={"finetune.init_from": str(PL_BASE)}, env=dict(os.environ),
                                     check_torch=False)
            pre &= chk(ctx).ok
        res[k] = d and ok_ds and pre
    record("ZB19 T6's overlays", all(res.values()),
           f"benv2_t6_t<k> - T<k> = exactly ben.date first and max_length 421, a date dataset, preflight from the pilot: "
           f"{res}")
    c = diff(_flat_cfg("eo_ben/benv2_lora_lr3e3"), _flat_cfg("eo_ben/benv2_t6_t1")) != {"ben.date", "max_length"}
    record("ZB19 control: T6-from-T1 against T2", c, f"T6-from-T1 differs from T2 in more than the date keys = {c}")


CHECKS = {"ZB6": zb6, "ZB7": zb7, "ZB8": zb8, "ZB9": zb9, "ZB10": zb10, "ZB11": zb11, "ZB12": zb12, "ZB13": zb13,
          "ZB14": zb14, "ZB15": zb15, "ZB16": zb16, "ZB17": zb17, "ZB18": zb18, "ZB19": zb19}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("note: run with CUDA_VISIBLE_DEVICES= (every check is CPU)", flush=True)
    want = a.only.split(",") if a.only else list(CHECKS)
    t0 = time.time()
    for k in want:
        try:
            CHECKS[k]()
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
