#!/usr/bin/env python
"""Extend a pretrained EO checkpoint's vocabulary, with its identity control (D6.4, `.venv`).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<titanv> python eo/scripts/extend_checkpoint.py \\
        --arm-config eo_terramesh/arm_b10_vanilla \\
        --checkpoint /data/enric/runs/pretrain/phase3/vanilla10_20261002_133848/checkpoint-3300 \\
        --out /data/enric/runs/pretrain/phase6/base/b10_ext_ckpt3300

`--layout ben`, the default, adds BEN's 21 ids. `--layout temporal` adds those and the 87 date ids
of eo/data/temporal_vocab.py, 108 rows in all. `--layout temporal_nc` (2026-11-17) does the same to a
Coords-free (nc, 81,188-id) checkpoint: BEN's 21 reserved ids and the 87 date ids of
eo/data/temporal_vocab_nc.py, 81,296 in all; its identity covers ids 0..81,187 and its control 1 inserts
before nc's PAD (81,187). `--layout map` (A2 Step 3.1, 2026-11-19) appends A2's map rows
(eo/data/map_vocab.py: three arms' slots, EO_MAP, eight BO_MAP_<task>; 80,369 rows) to a TEMPORAL base, its
layout derived from the checkpoint's own vocab size (81,296 -> 161,665), built from the base's arm with
`--override model_config.vocab_size=<base size>`. Its identity covers every base id, and its control 1 inserts
the rows before the base's LAST id (gate Z4's control). `--layout map_c` (2026-12-06, Paper C Thread 1, decision 10)
builds the compact map layout over the nc temporal base (81,296 -> 85,680; map_vocab.py, THE COMPACT LAYOUT): it draws
`map`'s 80,369 rows with the same seed, then keeps map_c's 4,384 of them (extend.select_rows over full_ids), so on the
device A2 used the result equals A2's base's row selection exactly (gate T2, eo/scripts/verify_thread1.py); identity
and controls as for `map`. `--device cpu` runs without a card: the check compares
before and after on one device, so it holds on either, and a T360 pass takes minutes.

`extend()` is the same, callable (2026-11-09): eo/scripts/verify_temporal.py's Y15 extends a miniature
of T360's arm through it, with Hydra overrides (recorded in extension.json as `arm_overrides`) and an
identity batch of its own (`batch_rows`, kept off val's temporal test side). The CLI's output is as before.

Writes the extended weights (same format convention as training: safetensors unless the
model shares weights) plus `extension.json`, the identity artifact preflight's
`check_init_from` requires before any fine-tune may start from this directory:

  * identity: logits over ids 0..87,555 on a fixed, stratified TerraMesh held-out batch,
    before vs after, fp32. Must be within IDENTITY_TOL.
  * control 1 (must FAIL the identity): the BEN ids inserted before PAD.
  * control 2 (must FAIL the tie check): an untied resize (input side only, as HF's
    resize does on the recursive class).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eo.data import ben_vocab as BV  # noqa: E402
from eo.data import eo_vocab as EV  # noqa: E402
from eo.data import eo_vocab_nc as EVNC  # noqa: E402
from eo.data import map_vocab as MV  # noqa: E402
from eo.data import temporal_vocab as TV  # noqa: E402
from eo.data import temporal_vocab_nc as TVNC  # noqa: E402
from eo.finetune import extend as X  # noqa: E402
from eo.generate import conditional as G  # noqa: E402

IDENTITY_TOL = 1e-4      # fp32 GEMM round-off is ~1e-6 at these logit scales; a moved row is O(1)
N_ROWS_PER_CORPUS = 2    # stratified: majortom (S1RTC) AND ssl4eos12 (S1GRD) rows
#: layout -> (vocabulary after the extension, the key extension.json keeps it under, its record)
LAYOUTS = {"ben": (BV.TOTAL_VOCAB_SIZE, "ben_vocab",
                   {"base": BV.BASE, "bo_ben": BV.BO_BEN, "eo_ben": BV.EO_BEN,
                    "total": BV.TOTAL_VOCAB_SIZE, "pad_id": BV.PAD_ID}),
           "temporal": (TV.TOTAL_VOCAB_SIZE, "temporal_vocab", TV.layout_record()),
           "temporal_nc": (TVNC.TOTAL_VOCAB_SIZE, "temporal_vocab", TVNC.layout_record())}
#: layout -> the pretraining vocabulary it extends: the source checkpoint's size and its PAD (control 1)
SOURCES = {"ben": EV, "temporal": EV, "temporal_nc": EVNC}
#: Layouts derived from the checkpoint's own vocab size (the map rows go after ANY temporal base's last id). map_c
#: (2026-12-06, Paper C's compact layout) draws the full layout's rows as `map` does, then keeps its own of them.
DERIVED = (MV.FULL, MV.COMPACT)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_file(d: Path) -> Path:
    for n in ("model.safetensors", "pytorch_model.bin"):
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"no weights in {d}")


def fixed_batch(cfg, rows=None):
    """A stratified held-out TerraMesh batch, built exactly as evaluation builds it. `rows` names
    held-out rows instead of the stratified pick (a gate's miniature, kept off val's temporal test
    side: eo/scripts/verify_temporal.py, Y15)."""
    from eo.data.eval_split import load_row_table
    from eo.eval.teacher_forced import eval_loader
    ds, _ = eval_loader(cfg, num_workers=0)
    if rows is not None:
        where = {int(r): i for i, r in enumerate(ds.rows)}
        missing = [int(r) for r in rows if int(r) not in where]
        if missing:
            raise ValueError(f"rows {missing} are not held-out rows of {cfg.multimodal.get('eval_split')}")
        pos = [where[int(r)] for r in rows]
    else:
        corpus = load_row_table(ds.root_dir).corpus.values
        pos = []
        for c in ("majortom", "ssl4eos12"):
            cand = [i for i, r in enumerate(ds.rows) if corpus[r] == c]
            pos += cand[:: max(1, len(cand) // N_ROWS_PER_CORPUS)][:N_ROWS_PER_CORPUS]
    items = [ds[i] for i in pos]
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
    return batch, [int(ds.rows[i]) for i in pos]


def per_row_logits(model, batch, device):
    out = []
    for i in range(batch["input_ids"].shape[0]):
        b = {k: v[i:i + 1] for k, v in batch.items()}
        out.append(X.logits_on(model, b, device).cpu())
    return torch.cat(out)


class ExtensionRefused(RuntimeError):
    """The output exists, or the identity check failed or a control did not fire: nothing is saved."""


def extend(arm_config: str, checkpoint: Path, out: Path, *, seed: int = 0, layout: str = "ben",
           device: str = "cuda", overrides=None, batch_rows=None) -> dict:
    """The extension, its identity check and its two controls; writes the weights and extension.json
    only if all three hold, and returns extension.json's content. Raises ExtensionRefused otherwise.

    `overrides` are Hydra overrides of the arm, recorded in extension.json: a gate builds a miniature
    of the arm with them (eo/scripts/verify_temporal.py, Y15), through this same writer and check.
    `batch_rows` names the identity batch's held-out rows (fixed_batch); None is the stratified pick."""
    checkpoint, out = Path(checkpoint), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ExtensionRefused(f"{out} exists and is not empty")
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"

    model, cfg = G.build_model(arm_config, str(checkpoint), device=device, overrides=overrides)
    model.float()
    X.assert_tied(model)
    batch, rows = fixed_batch(cfg, batch_rows)
    before = per_row_logits(model, batch, device)
    if layout in DERIVED:
        # The map rows go after the checkpoint's last id, whatever temporal layout it is (map_vocab.for_base
        # refuses a size it does not know). Control 1 inserts them before that last id.
        v_old = int(before.shape[-1])
        try:
            lay = MV.for_base(v_old, layout)
        except ValueError as e:
            raise ExtensionRefused(f"--layout {layout}: {e}")
        v_total, layout_key, layout_record = lay.total, "map_vocab", lay.record()
        ctrl_at = v_old - 1
    else:
        v_total, layout_key, layout_record = LAYOUTS[layout]
        src = SOURCES[layout]
        v_old = src.TOTAL_VOCAB_SIZE
        if before.shape[-1] != v_old:
            raise ExtensionRefused(f"--layout {layout} extends a {v_old}-id checkpoint; {checkpoint} built from "
                                   f"{arm_config} has {before.shape[-1]} (another vocabulary layout)")
        ctrl_at = src.PAD_ID
    n_new = v_total - v_old

    # Control 1: insert before PAD (map: before the base's last id). Must FAIL identity.
    ctrl = copy.deepcopy(model)
    X.extend_vocab(ctrl, n_new, seed=seed, insert_before_pad=True, pad_id=ctrl_at)
    rep_c1 = X.identity_report(before, per_row_logits(ctrl, batch, device),
                               batch["attention_mask"], v_old)
    del ctrl
    # Control 2: an untied resize. Must FAIL the tie assertion.
    ctrl = copy.deepcopy(model)
    old = ctrl.model.embed_tokens.weight.data
    e = torch.nn.Embedding(old.shape[0] + n_new, old.shape[1], device=old.device)
    e.weight.data[: old.shape[0]] = old
    ctrl.model.embed_tokens = e
    ctrl.config.vocab_size = old.shape[0] + n_new
    try:
        X.assert_tied(ctrl)
        c2_fired = False
    except AssertionError as err:
        c2_fired, c2_msg = True, str(err)
    del ctrl
    torch.cuda.empty_cache()

    # The real extension.
    if layout == MV.COMPACT:
        # A2's draw (the full layout's 80,369 rows, the same seed), then map_c's rows of it: the compact table is
        # exactly a row selection of the full extension built on the same device (gate T2, verify_thread1.py).
        drawn = X.extend_vocab(model, lay.full().n_new, seed=seed)
        sel = X.select_rows(model, lay.full_ids())
        rec = {**drawn, "vocab_after": sel["vocab_after"], "n_new": sel["vocab_after"] - drawn["vocab_before"],
               "drawn": {"n_new": drawn["n_new"], "vocab_after": drawn["vocab_after"]}, "selected": sel}
    else:
        rec = X.extend_vocab(model, n_new, seed=seed)
    after = per_row_logits(model, batch, device)
    assert after.shape[-1] == v_total
    rep = X.identity_report(before, after, batch["attention_mask"], v_old)
    new_logit_mean = float(after[batch["attention_mask"].bool()][:, v_old:].mean())
    old_logit_mean = float(after[batch["attention_mask"].bool()][:, :v_old].mean())

    ok = rep["max_abs_diff"] <= IDENTITY_TOL
    c1_fired = rep_c1["max_abs_diff"] > IDENTITY_TOL
    print(f"identity: max |dlogit| {rep['max_abs_diff']:.3e} (tol {IDENTITY_TOL}) -> {'PASS' if ok else 'FAIL'}")
    print(f"control 1 (insert before PAD): max |dlogit| {rep_c1['max_abs_diff']:.3e}, worst id "
          f"{rep_c1['worst_id']} -> {'fired' if c1_fired else 'DID NOT FIRE'}")
    print(f"control 2 (untied resize): {'fired: ' + c2_msg if c2_fired else 'DID NOT FIRE'}")
    print(f"new-row logit mean {new_logit_mean:.3f} vs old-row mean {old_logit_mean:.3f}")
    if not (ok and c1_fired and c2_fired):
        raise ExtensionRefused("extension identity check failed; nothing saved")

    out.mkdir(parents=True, exist_ok=True)
    shares = bool(cfg.recursive.get("enable")) or bool(cfg.get("mor", {}).get("enable"))
    model.save_pretrained(out, safe_serialization=not shares)
    wf = weights_file(out)
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse",
                             "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    doc = {
        "source_checkpoint": str(checkpoint),
        "source_weights_sha256": sha256(weights_file(checkpoint)),
        "arm_config": arm_config,
        "token_set": (cfg.get("multimodal") or {}).get("token_set", "original"),
        "extension": rec,
        "layout": layout,
        layout_key: layout_record,
        "identity": {**rep, "tol": IDENTITY_TOL, "passed": ok, "batch_rows": rows,
                     "precision": "fp32"},
        "control_insert_before_pad": {**rep_c1, "fired": c1_fired, "inserted_at": int(ctrl_at)},
        "control_untied_resize": {"fired": c2_fired},
        "new_row_logit_mean": new_logit_mean, "old_row_logit_mean": old_logit_mean,
        "weights_file": wf.name, "weights_sha256": sha256(wf),
        "tied": True, "fork_commit": commit, "gpu": gpu,
    }
    if overrides:
        doc["arm_overrides"] = list(overrides)
    (out / "extension.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"saved {wf} ({doc['weights_sha256'][:12]}) + extension.json")
    return doc



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-config", required=True)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", choices=sorted(LAYOUTS) + list(DERIVED), default="ben")
    ap.add_argument("--device", default="cuda", help="cuda, or cpu")
    ap.add_argument("--override", action="append", default=[],
                    help="a Hydra override of the arm (repeatable), e.g. model_config.vocab_size=81296 to build "
                         "an extended temporal base from its source arm")
    a = ap.parse_args()
    try:
        extend(a.arm_config, a.checkpoint, a.out, seed=a.seed, layout=a.layout, device=a.device,
               overrides=a.override or None)
    except ExtensionRefused as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
