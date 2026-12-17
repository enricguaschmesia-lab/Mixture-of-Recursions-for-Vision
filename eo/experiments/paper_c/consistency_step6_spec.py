#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.3: S''s config and training path on the CPU, gate G1'-G5
(`.venv`). Plan: docs/plans/paper_c_mm5b_accuracy.md, "6.3's rules and controls" (17 Dec, 15:55, before any number).

S' (conf/pretrain_vision/eo_seg/mm5b_s5.yaml) is S (eo_seg/mm5b_s) with the 5% root, the void rule and S's schedule in
the 5% root's epochs. This runs S's own gate, eo/scripts/verify_mm5b_specialist.py, imported unchanged, on S''s config
and numbers (its module constants set here), and adds G1' and G5. Each check has a control that must fail.

  G1' The composed mm5b_s5 differs from mm5b_s in exactly seg.root, seg.void and the schedule's steps
      (num_train_steps, stop_steps, num_warmup_steps, lr_scheduler_kwargs.num_decay_steps, save_steps, eval_steps).
                                     | mm5b_s5 at learning_rate=1e-3 differs outside that set
  G2  S's G2 at S''s numbers: train 10,112 examples (E = 316), the selection set 1,788 views (val, mix), equal at seeds
      42 and 43; the schedule 50E, E, 10E, E; the plateau stop's block S's. Here also: both sets carry the void rule.
                                     | S's control: CloudSen12's numbers on these sets
  G3  S's G3 on mm5b_s5: preflight's config and init-from checks with N6's map base.  | the same at 161,665 ids
  G4  S's G4 on mm5b_s5: 2 updates through pretrain.py on the CPU; frozen tensors bit-identical, map rows and adapters
      moved; update 1's logged map CE equals the recomputation (MM5BDataset through mm5b_dataset.build, so under the
      config's void rule) on items 0-31 at draw epoch 0, within 1e-4.   | items 32-63, epoch 1, the run at 161,665
  G5  The void rule reaches the loss. The same recomputation with the void kept differs from the logged CE by more than
      1e-4; and on items 0-31, the map-code labels set to -100 are exactly the void cells of the blocks written (their
      count equals the mask's count over the written blocks, and no EO_MAP label is -100).
                                     | the kept recomputation is G5's own control; a planted mask of one cell fails the count

    CUDA_VISIBLE_DEVICES= python eo/experiments/paper_c/consistency_step6_spec.py [--only G1,G2,G3,G4,G5]
G4 and G5 take about a quarter of an hour on the workstation's CPU.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
import verify_mm5b_specialist as VS  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/consistency/step6/spec")
CONFIG, S_CONFIG = "eo_seg/mm5b_s5", "eo_seg/mm5b_s"
DIFF_FROM_S = {"seg.root", "seg.void", "num_train_steps", "stop_steps", "num_warmup_steps",
               "lr_scheduler_kwargs.num_decay_steps", "save_steps", "eval_steps"}
TRAIN_EXAMPLES, EVAL_VIEWS = 10_112, 1_788
VS.CONFIG, VS.TRAIN_EXAMPLES, VS.EVAL_VIEWS = CONFIG, TRAIN_EXAMPLES, EVAL_VIEWS   # S's gate, S''s numbers
record = VS.record
T_START = time.time()


def g1p() -> None:
    s, got = VS._flat_cfg(S_CONFIG), VS._flat_cfg(CONFIG)
    d = VS._diff(got, s)
    record("G1' mm5b_s5 differs from mm5b_s in exactly the root, the void rule and the schedule's steps",
           set(d) == DIFF_FROM_S,
           f"differing {d}; " + ", ".join(f"{k}: {s.get(k, '<absent>')} -> {got.get(k, '<absent>')}" for k in d))
    c = VS._diff(VS._flat_cfg(CONFIG, ["learning_rate=1e-3"]), s)
    out = sorted(set(c) - DIFF_FROM_S)
    record("G1' control: mm5b_s5 at LR 1e-3 differs outside that set", bool(out), f"outside {out}")


def g2v() -> None:
    """The void rule on both sets, as lm_dataset's loaders build them (G2's own loaders)."""
    from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config
    cfg = VS._compose(CONFIG, ["seed=42"])
    with contextlib.redirect_stdout(sys.stderr):
        tr, ev = load_dataset_from_config(cfg), load_eval_dataset_from_config(cfg)
    ok = all(getattr(d, "void_rule", None) == "ignored" and d.void is not None for d in (tr, ev))
    record("G2 the void rule on both sets (train and selection)", ok,
           f"train {getattr(tr, 'void_rule', None)}, selection {getattr(ev, 'void_rule', None)}; void share of the "
           f"train role's cells {float(tr.void[tr.views.view.values].mean()) if tr.void is not None else 'n/a'}")
    s = VS._compose(S_CONFIG, ["seed=42"])
    with contextlib.redirect_stdout(sys.stderr):
        st = load_dataset_from_config(s)
    record("G2 control: S's own config builds without the void rule", getattr(st, "void", None) is None,
           f"S's train void {getattr(st, 'void_rule', None)}")


def _g4_dir() -> Path:
    root = Path(os.environ["MOR_SAVE_DIR"]) / "pretrain" / "gate_mm5b_s"
    cands = [p for p in root.glob("*_g4") if p.is_dir() and p.stat().st_mtime >= T_START]
    if not cands:
        raise RuntimeError(f"no G4 run of this gate under {root}")
    return max(cands, key=lambda p: p.stat().st_mtime)


def g5() -> None:
    import numpy as np
    import torch
    from eo.data import mm5b_dataset as M
    from eo.finetune.init import build_finetuned
    from lm_dataset.modality_registry import get_id_to_modality
    torch.set_num_threads(VS.THREADS)
    ck = _g4_dir() / "checkpoint-2"
    cfg = VS._compose(CONFIG, ["seed=42"])
    name = get_id_to_modality(cfg)[VS.MAP_MODALITY]
    hist = json.loads((ck / "trainer_state.json").read_text())["log_history"]
    line = next((h for h in hist if int(h.get("step", -1)) == 1 and "loss" in h), None)
    logged = None if line is None else float(line.get(f"loss_{name}"))
    with contextlib.redirect_stdout(sys.stderr):
        ign = M.build(cfg, "train")
        spec = M.spec_from_cfg(cfg, "train", void_ok=True)
        kept = M.MM5BDataset(spec, max_length=int(cfg.max_length), seed=42, batch=int(cfg.total_batch_size), void="kept")
    for d in (ign, kept):
        d.set_draw_epoch(0)
    it_ign, it_kept = [ign[i] for i in range(32)], [kept[i] for i in range(32)]
    same_in = all(all(bool((a[k] == b[k]).all()) for k in VS.KEYS if k != "labels") for a, b in zip(it_ign, it_kept))
    record("G5 the void rule changes only the labels: items 0-31 under both rules have equal inputs", same_in,
           f"input_ids, attention_mask, position_ids and modality_ids equal: {same_in}")
    model, _ = build_finetuned(CONFIG, None, device="cpu", overrides=[f"finetune.init_from={VS.BASE}", "seed=42",
                                                                       "precision=fp32"])
    t0 = time.time()
    ce_kept = VS._map_ce(model, it_kept)
    record("G5 the void rule reaches the loss: the recomputation with the void kept differs from the logged CE",
           logged is not None and abs(ce_kept - logged) > VS.TOL,
           f"logged loss_{name} {logged}; kept {ce_kept:.6f}; |diff| {abs(ce_kept - logged) if logged is not None else 'n/a'}"
           f"; {time.time() - t0:.0f} s")

    def count(items, ds, mask_of):
        got = want = eo_bad = 0
        for i, (a, b) in enumerate(zip(items, it_kept)):
            v = ds.view_at(i)
            lab_i, lab_k = a["labels"].numpy(), b["labels"].numpy()
            for j in range(1, 4):
                lo = M.BLOCK * j + 1
                if lo + ds.n_map >= len(lab_k) or lab_k[lo] == -100:
                    continue
                got += int(((lab_i[lo: lo + ds.n_map] == -100) & (lab_k[lo: lo + ds.n_map] != -100)).sum())
                want += int(np.asarray(mask_of(v)).sum())
                eo_bad += int(lab_i[lo + ds.n_map] == -100)
        return got, want, eo_bad

    g, w, e = count(it_ign, ign, lambda v: ign.void[v])
    record("G5 the -100 map-code labels on items 0-31 are exactly the void cells of the blocks written", g == w and e == 0
           and w > 0, f"labels -100 at codes {g:,}; the mask's void cells over the written blocks {w:,}; EO_MAP at -100 {e}")
    one = np.zeros(ign.n_map, bool)
    one[37] = True
    g1, w1, _ = count(it_ign, ign, lambda v: one)
    record("G5 control: a planted one-cell mask does not match the count", g1 != w1, f"{g:,} labels against {w1:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="G1,G2,G3,G4,G5")
    a = ap.parse_args()
    VS._setup()
    t0 = time.time()
    fns = {"G1": [g1p], "G2": [VS.g2, g2v], "G3": [VS.g3], "G4": [VS.g4], "G5": [g5]}
    for g in a.only.split(","):
        for f in fns[g.strip()]:
            f()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.only.replace(",", "_")
    res = {"checks": [{"name": n, "status": s, "detail": d} for n, s, d in VS.RESULTS],
           "seconds": round(time.time() - t0), "pass": all(s == "PASS" for _, s, _ in VS.RESULTS), "repo": str(REPO),
           "config": CONFIG, "when": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "code_sha256": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), Path(VS.__file__), REPO / "eo/data/mm5b_dataset.py",
                                     REPO / "conf/pretrain_vision/eo_seg/mm5b_s5.yaml")}}
    (OUT / f"gate_{tag}.json").write_text(json.dumps(res, indent=2))
    lines = [f"# S' (eo_seg/mm5b_s5): gate {a.only} ({res['when']}, {res['seconds']} s): "
             f"{'PASS' if res['pass'] else 'FAIL'}", ""] + [f"- [{s}] **{n}**: {d}" for n, s, d in VS.RESULTS]
    (OUT / f"gate_{tag}.md").write_text("\n".join(lines) + "\n")
    print(f"{'PASS' if res['pass'] else 'FAIL'}: {sum(s == 'PASS' for _, s, _ in VS.RESULTS)}/{len(VS.RESULTS)} "
          f"({res['seconds']} s) -> {OUT}/gate_{tag}.json", flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
