#!/usr/bin/env python
"""M6's gate (docs plan mor_task_mixture.md): the evaluation path for a MoR model of the task-mixture cell at 85,680 ids
(map_c). Every check ships with a deliberately broken control that must fail it. `.venv`, CPU, fp32:

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_mx_eval.py --out /data/enric/tmp/mor_mx/m6/verify.json

Models: the CPU smoke checkpoints of A-mx (learned router), R-mx (random) and U2-mx (depth table, uniform 2), 2 updates
at fp32 through pretrain.py with eo_mor_mx/mx_cpu_smoke's overrides (`--ckpt-root`; built by
/data/enric/tmp/mor_mx/m6/make_ckpts.sh). Eval sets: thread1_mix.build_eval under the same overrides (micro-batches of
at most 2,788 tokens), and E1's nc rows from eo_terramesh/arm_b10ctrxnc_vanilla.

  A  E1 at 85,680. eval_checkpoint.py's --model-config path (eval_forgetting.build_temporal: strict load, tied head),
     its rows (4,416 val_clean nc rows), its layout and token-set checks, and teacher_forced.run_pass at fp32 on the first
     4 batches (8 rows): per-modality CE finite for every modality targeted there (at least 5; the first 24 rows hold
     no S1GRD) and equal to a hand CE from the logits (R-mx under a seeded RandomDepthForce draw, U2-mx under the table's eval draws)
                                  | the hand CE against unshifted labels
  B  Each task's teacher-forced val CE through MoRTrainer.evaluate (a dict of the first 2 micro-batches of each of
     build_eval's 9 sets, each cut to its first 4 rows for the CPU's memory; eval_<name>_loss): equal to a hand mean over micro-batches of the mean CE over labelled tokens,
     U2-mx with the trainer's eval table draws, R-mx with a seeded draw per set
                                  | the hand CE against unshifted labels (A, R); U2's slot key all -1 (depth 3)
  C  Depth forcing on each of the 9 slots (eo/routing/mx_classes.SLOTS), depth 1: learned (DepthOverride force1,
     only_slot), random (install_random_depth, only_slot), table (teacher_forced.force_table_slot). Every position the
     trainer's table key gives slot s is at depth 1, every other position at its unforced depth, and the force moved
     at least one position
                                  | the same reading against the INPUT-frame key (each position keyed by its own token)
     C0 run_pass's table key is depth_table.slot_key_for (the mixture's on U2) | the cell's slot_key on a mixture batch
  D  The task decoders on a MoR model.
     D0 UncachedMoR's modality ids from token ids equal the data's on every micro-batch used, at real positions
                                  | a lookup without the map codes
     D1 the cached decoders refuse a MoR model (seg.generate, ben.decode_labels, cached.sample)  | a vanilla-shaped
        call is not refused; and the reason: the model's own KV cache raises at 4 rows (recorded, not a check)
     D2 UncachedMoR.prefix_gate: 8 greedy map codes (PASTIS, KuroSiwo, CloudSen12) and 4 BEN classes, each step's logits
        equal one teacher-forced forward over the decoded sequence, for A, R and U2
                                  | A: the decoded steps' positions moved by one; R: fresh uniforms each forward;
                                    U2: the last position keyed -1 (the training frame's "predicts nothing")
     D3 seg.generate and ben.decode_labels (greedy + K = 2 samples) run through UncachedMoR: codes in the slot, finite
        marginals, and the greedy map equals the gate's decode
     D4 K-sample expansion keeps each row's draws (ben._expand_cache on the row ids)  | rows renumbered 0..BK-1 (R)
     D5 (U2) the documented frame difference at EO_BEN: a position predicting EO_BEN is keyed BEN in decoding, -1 in
        the scored sequence (reported; ok when the difference is there, as documented)
  E  Layout refusals: a v1 model (87,556; eo_terramesh/arm_a10cb3tr_mor, untrained) on the nc rows and on the mixture's
     BEN prompts; an 85,680 model on v1 rows (arm_a10cb3tr_mor's)  | the matching pairs pass
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SMOKE = ["thread1.tokens_cap=2788", "thread1.tasks.ben.exposure=24000", "thread1.tasks.pastis.exposure=2842",
         "thread1.tasks.cloudsen12.exposure=20000", "thread1.tasks.kurosiwo.exposure=10800",
         "temporal.stages=[{dates:4,locations:1,epochs:null}]", "temporal.scenes_per_microbatch=1",
         "thread1.replay.record=null", "dataloader_num_workers=0", "precision=fp32"]
ARMS = {"A": "eo_mor_mx/a_mx", "R": "eo_mor_mx/r_mx", "U2": "eo_mor_mx/u2_mx"}
ROWS_NC = "eo_terramesh/arm_b10ctrxnc_vanilla"
V1_ARM = "eo_terramesh/arm_a10cb3tr_mor"
N_E1_ROWS = 4416
TOL = 1e-4          # every check's tolerance at fp32 on the CPU; a control must exceed it (fail the check)

RESULTS = []


def record(check, ok, detail, control=False):
    RESULTS.append({"check": check, "control": bool(control), "ok": bool(ok), "detail": detail})
    print(f"[{'ok ' if ok else 'FAIL'}] {check}{' (control)' if control else ''}: {json.dumps(detail, default=str)[:400]}",
          flush=True)


def guarded(name):
    def deco(fn):
        def run(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:  # noqa: BLE001 - a crashed check is a failed check
                record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
        return run
    return deco


def compose_cfg(name, overrides=()):
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from util.config import preprocess_config
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        cfg = compose(config_name=name, overrides=list(overrides))
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
    return preprocess_config(cfg)


ROWS = 4            # rows kept of a micro-batch: the single stream's hold 16 scenes (~16k tokens, 5.6 GB of fp32 logits)


def head(mb, rows=ROWS):
    """A micro-batch's first `rows` rows, cut to their longest real one: still one stream's micro-batch, smaller."""
    out = {k: v[:rows] for k, v in mb.items()}
    n = int(out["attention_mask"].sum(1).max())
    return {k: v[:, :n].contiguous() for k, v in out.items()}


class HeadSet(torch.utils.data.Dataset):
    """The first `n` micro-batches of an eval set, each through `head` (what MoRTrainer.evaluate is handed in B)."""

    def __init__(self, ds, n=2, rows=ROWS):
        self.ds, self.n, self.rows = ds, min(int(n), len(ds)), rows

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return head(self.ds[i], self.rows)


def ce_hand(logits, labels, shift=True):
    lg = logits[:, :-1] if shift else logits
    lab = labels[:, 1:] if shift else labels
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), lab.reshape(-1), ignore_index=-100)


class TableForward:
    """The trainer's eval draws for a table model, by hand: slot key in the table's frame and draw_seed(seed, 'eval',
    idx, 0) (util/trainer_pt.MoRTrainer._dt_forward)."""

    def __init__(self, model, key_fn=None):
        from eo.generate.uncached import mor_layers
        self.layer = next((m for m in mor_layers(model) if getattr(m, "eo_table", None) is not None), None)
        self.key_fn = key_fn

    def __call__(self, model, mb, idx):
        from eo.train import depth_table as DT
        inputs = {k: mb[k] for k in ("input_ids", "attention_mask", "position_ids")}
        if self.layer is None:
            return model(**inputs).logits
        key = (self.key_fn or (lambda m: DT.slot_key_for(self.layer.eo_table, m, m["modality_ids"])))(mb)
        self.layer.eo_table_slot = key
        self.layer.eo_table_seed = DT.draw_seed(self.layer.eo_table["seed"], "eval", idx, 0)
        try:
            return model(**inputs).logits
        finally:
            self.layer.eo_table_slot = self.layer.eo_table_seed = None


# ====================================================================================================== A
def check_A(models, mcfgs):
    from eo.eval import teacher_forced as TF
    cfg_rows = compose_cfg(ROWS_NC)
    ds, loader = TF.eval_loader(cfg_rows, num_workers=0, batch_size=2)
    want = (cfg_rows.get("multimodal") or {}).get("token_set", "original")
    batches, seen = [], set()
    for b in itertools.islice(iter(loader), 4):           # the first batches, until every nc modality is a target
        batches.append(b)
        seen |= set(b["modality_ids"].unique().tolist())
        if seen >= set(TF.layout_of(ds).ID_TO_MODALITY):
            break
    for arm, model in models.items():
        name = f"A_e1_{arm}"
        try:
            have = (mcfgs[arm].get("multimodal") or {}).get("token_set", "original")
            TF.check_layout(model, ds)
            rf = None
            if arm == "R":
                rf = TF.install_random_depth(model, None, seed=0)
                rf.own_draw = True
            res = TF.run_pass(model, batches, device="cpu", keep_tokens=False, dtype=None)
            # hand: the same forwards, the same draws
            if rf is not None:
                rf.reseed(0)
            tf = TableForward(model)
            tot, tot_un = {}, {}
            names = dict(TF.layout_for_model(model).ID_TO_MODALITY)
            with torch.no_grad():
                for bi, b in enumerate(batches):
                    lg = tf(model, b, bi)[:, :-1].float()
                    lab, lm = b["labels"][:, 1:], b["modality_ids"][:, 1:]
                    ce = F.cross_entropy(lg.transpose(1, 2), lab.clamp_min(0), reduction="none")
                    ceu = F.cross_entropy(lg.transpose(1, 2), b["labels"][:, :-1].clamp_min(0), reduction="none")
                    for mid, n in names.items():
                        m = (lab != -100) & (lm == mid)
                        if m.any():
                            s = tot.setdefault(n, [0.0, 0])
                            s[0] += float(ce[m].double().sum()); s[1] += int(m.sum())
                            su = tot_un.setdefault(n, [0.0, 0])
                            su[0] += float(ceu[m].double().sum()); su[1] += int(m.sum())
            if rf is not None:
                from eo.generate.uncached import mor_layers
                mor_layers(model)[0].rand_override = None
            pm = res["per_modality"]
            diffs = {n: abs(pm[n]["ce"] - tot[n][0] / tot[n][1]) for n in tot}
            finite = all(math.isfinite(pm[n]["ce"]) for n in pm)
            ok = (len(ds) == N_E1_ROWS and want == have and set(pm) == set(tot) and len(pm) >= 5 and finite
                  and max(diffs.values()) <= TOL)
            record(name, ok, {"rows": len(ds), "token_set": [have, want], "vocab": int(model.config.vocab_size),
                              "layout": TF.layout_for_model(model).__name__, "per_modality_ce":
                              {n: round(pm[n]["ce"], 5) for n in pm}, "max_hand_diff": max(diffs.values())})
            du = {n: abs(pm[n]["ce"] - tot_un[n][0] / tot_un[n][1]) for n in tot_un}
            record(name, max(du.values()) > 0.01, {"max_diff_unshifted": max(du.values())}, control=True)
        except Exception as e:  # noqa: BLE001
            record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})


# ====================================================================================================== B
def check_B(models, mcfgs, sets):
    from transformers import TrainingArguments
    from eo.data.temporal_dataset import unwrap_microbatch
    from eo.eval import teacher_forced as TF
    from util.trainer_pt import MoRTrainer
    sub = {n: HeadSet(ds) for n, ds in sets.items()}
    for arm, model in models.items():
        name = f"B_task_ce_{arm}"
        try:
            args = TrainingArguments(output_dir=f"/data/enric/tmp/mor_mx/m6/trainer_{arm}", per_device_eval_batch_size=1,
                                     per_device_train_batch_size=1, prediction_loss_only=True,
                                     remove_unused_columns=False, report_to=[], dataloader_num_workers=0, use_cpu=True)
            tr = MoRTrainer(model=model, args=args, train_dataset=None, eval_dataset=None, cfg=mcfgs[arm],
                            data_collator=unwrap_microbatch)
            rf = None
            if arm == "R":
                rf = TF.install_random_depth(model, None, seed=0)
                rf.own_draw = True
                metrics = {}
                for n, d in sub.items():
                    rf.reseed(0)
                    metrics.update(tr.evaluate(eval_dataset=d, metric_key_prefix=f"eval_{n}"))
            else:
                metrics = tr.evaluate(eval_dataset=sub)
            model.eval()
            got, hand, hand_bad = {}, {}, {}
            tf = TableForward(model)
            tf_bad = TableForward(model, key_fn=lambda m: torch.full_like(m["input_ids"], -1))
            with torch.no_grad():
                for n, d in sub.items():
                    got[n] = metrics[f"eval_{n}_loss"]
                    if rf is not None:
                        rf.reseed(0)
                    vals, bad = [], []
                    for i in range(len(d)):
                        mb = unwrap_microbatch([d[i]])
                        lg = tf(model, mb, i)
                        vals.append(float(ce_hand(lg, mb["labels"])))
                        if arm == "U2":
                            bad.append(float(ce_hand(tf_bad(model, mb, i), mb["labels"])))
                        else:
                            bad.append(float(ce_hand(lg, mb["labels"], shift=False)))
                    hand[n], hand_bad[n] = sum(vals) / len(vals), sum(bad) / len(bad)
            if rf is not None:
                from eo.generate.uncached import mor_layers
                mor_layers(model)[0].rand_override = None
            diffs = {n: abs(got[n] - hand[n]) for n in got}
            record(name, len(got) == 9 and max(diffs.values()) <= TOL,
                   {"eval_loss": {n: round(v, 5) for n, v in got.items()}, "max_hand_diff": max(diffs.values()),
                    "per_modality_keys": sorted(k for k in metrics if k.count("_loss_"))[:6]})
            dbad = {n: abs(got[n] - hand_bad[n]) for n in got}
            record(name, min(dbad.values()) > TOL, {"min_diff_broken": min(dbad.values()), "tol": TOL,
                                                     "broken": "slot key all -1" if arm == "U2" else "unshifted labels"},
                   control=True)
        except Exception as e:  # noqa: BLE001
            record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})


# ====================================================================================================== C
def slot_batches(sets):
    from eo.data.temporal_dataset import unwrap_microbatch
    return {n: head(unwrap_microbatch([sets[n][0]])) for n in ("single", "ben", "pastis", "cloudsen12", "kurosiwo")}


def keys_for(mb, frame="label"):
    from eo.data import map_vocab as MV
    from eo.routing import mx_classes as MX
    from eo.train import depth_table as DT
    if frame == "label":
        return DT.slot_key_for({"frame": DT.MIX_FRAME, "vocab_size": MV.TOTAL_VOCAB_SIZE_C}, mb, mb["modality_ids"])
    key = MX.MixKey(MV.TOTAL_VOCAB_SIZE_C)
    cls = MX.input_frame_class(key, mb["input_ids"], mb["modality_ids"], mb["attention_mask"])
    return torch.where(cls >= 0, key.slot_of_class[cls.clamp(min=0)], cls)


def depths(model, mb, override=None):
    from eo.eval import teacher_forced as TF
    res = TF.run_pass(model, [mb], device="cpu", override=override, keep_tokens=True, dtype=None)
    return torch.as_tensor(res["tokens"]["depth"]).long()            # (B, L-1), positions 0..L-2


def check_C(models, sets):
    from eo.eval import teacher_forced as TF
    from eo.generate.uncached import mor_layers
    from eo.routing import mx_classes as MX
    from eo.train import depth_table as DT
    sb = slot_batches(sets)
    where = {s: ("single" if s in MX.IMAGE_SLOTS else s.lower()) for s in MX.SLOTS}
    # C0: run_pass's table key
    try:
        mb = sb["pastis"]
        layer = next(m for m in mor_layers(models["U2"]) if getattr(m, "eo_table", None) is not None)
        ours = DT.slot_key_for(layer.eo_table, mb, mb["modality_ids"])
        ref = keys_for(mb)
        d = depths(models["U2"], mb)
        real = mb["attention_mask"][:, 1:].bool()
        k = ref[:, :-1]
        exp = torch.where(k >= 0, torch.full_like(k, 2), torch.full_like(k, 3))
        record("C0_table_key", bool(torch.equal(ours, ref)) and bool((d[real] == exp[real]).all()),
               {"frame": layer.eo_table.get("frame"), "slots_seen": sorted(set(k[k >= 0].tolist())),
                "depth_counts": torch.bincount(d[real], minlength=4).tolist()})
        try:
            DT.slot_key(mb["modality_ids"])
            record("C0_table_key", False, {"cell slot_key on a mixture batch": "did not raise"}, control=True)
        except ValueError as e:
            record("C0_table_key", True, {"cell slot_key on a mixture batch raises": str(e)[:160]}, control=True)
    except Exception as e:  # noqa: BLE001
        record("C0_table_key", False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})

    for arm, model in models.items():
        name = f"C_slot_force_{arm}"
        try:
            per, ctl = {}, {}
            for si, s in enumerate(MX.SLOTS):
                mb = sb[where[s]]
                if arm == "A":
                    ov = TF.install_learned_depth(model, None)
                    ov.only_slot = None
                    base = depths(model, mb, ov)
                    ov = TF.install_learned_depth(model, 1)
                    ov.only_slot = si
                    forced = depths(model, mb, ov)
                    ov.only_slot = None
                    TF.install_learned_depth(model, None)
                elif arm == "R":
                    rf = TF.install_random_depth(model, None, seed=0)
                    rf.own_draw = True
                    base = depths(model, mb)
                    rf = TF.install_random_depth(model, 1, seed=0)
                    rf.only_slot = si
                    forced = depths(model, mb)
                    mor_layers(model)[0].rand_override = None
                else:
                    base = depths(model, mb)
                    with TF.force_table_slot(model, si, 1):
                        forced = depths(model, mb)
                real = mb["attention_mask"][:, :-1].bool()

                def reading(key):
                    P = (key[:, :-1] == si) & real
                    moved = (forced != base) & real
                    return {"n_slot": int(P.sum()), "all_at_1": bool((forced[P] == 1).all()) if P.any() else False,
                            "moved_outside": int((moved & ~P).sum()), "moved": int(moved.sum())}
                r = reading(keys_for(mb))
                per[s] = r
                ctl[s] = reading(keys_for(mb, "input"))
            ok = all(r["n_slot"] > 0 and r["all_at_1"] and r["moved_outside"] == 0 and r["moved"] > 0
                     for r in per.values())
            record(name, ok, per)
            bad = [s for s, r in ctl.items() if r["n_slot"] > 0 and r["all_at_1"] and r["moved_outside"] == 0]
            record(name, not bad, {"input_frame_passes_on": bad,
                                   "moved_outside": {s: r["moved_outside"] for s, r in ctl.items()}}, control=True)
        except Exception as e:  # noqa: BLE001
            record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})


# ====================================================================================================== D
def prompts_of(mb, stop_ids):
    """Rows' prefixes up to and including the first token in stop_ids, rows of the most common prompt length."""
    ids, pos = mb["input_ids"], mb["position_ids"]
    cut = []
    for r in range(ids.shape[0]):
        hit = torch.isin(ids[r], torch.as_tensor(list(stop_ids))).nonzero()
        cut.append(int(hit[0]) + 1 if len(hit) else -1)
    lens = [c for c in cut if c > 0]
    L = max(set(lens), key=lens.count)
    rows = [r for r, c in enumerate(cut) if c == L][:4]
    return ids[rows, :L].clone(), pos[rows, :L].clone()


def check_D(models, sets):
    from eo.data import ben_vocab_nc as BV, map_vocab as MV
    from eo.data.temporal_dataset import unwrap_microbatch
    from eo.eval import ben as E, seg as SG
    from eo.generate import cached as CG
    from eo.generate import uncached as UN
    lay = MV.LAYOUT_C
    off, size = dict(lay.slots)[MV.COMPACT_ARM]
    # D0
    try:
        bad_lut = {}
        n_pos = 0
        for n in sets:
            for i in range(min(2, len(sets[n]))):
                mb = unwrap_microbatch([sets[n][i]])
                real = mb["attention_mask"].bool()
                got = UN.modality_ids_of(mb["input_ids"], MV.TOTAL_VOCAB_SIZE_C)
                n_pos += int(real.sum())
                if not torch.equal(got[real], mb["modality_ids"][real]):
                    bad_lut[n] = int((got[real] != mb["modality_ids"][real]).sum())
        record("D0_modality_ids", not bad_lut, {"positions": n_pos, "mismatch": bad_lut})
        UN._MID_LUT[MV.TOTAL_VOCAB_SIZE_C][off:off + size] = 0         # control: no map codes
        mb = unwrap_microbatch([sets["pastis"][0]])
        real = mb["attention_mask"].bool()
        got = UN.modality_ids_of(mb["input_ids"], MV.TOTAL_VOCAB_SIZE_C)
        record("D0_modality_ids", not torch.equal(got[real], mb["modality_ids"][real]),
               {"mismatch_without_map_codes": int((got[real] != mb["modality_ids"][real]).sum())}, control=True)
    except Exception as e:  # noqa: BLE001
        record("D0_modality_ids", False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    finally:
        UN._MID_LUT.clear()

    maps = {}
    for task in ("pastis", "kurosiwo", "cloudsen12"):
        mb = unwrap_microbatch([sets[task][0]])
        maps[task] = prompts_of(mb, [int(t) for t in lay.bo_map.values()])
    ben_mb = unwrap_microbatch([sets["ben"][0]])
    ben_ids, ben_pos = prompts_of(ben_mb, [BV.BO_BEN])

    # D1
    try:
        model = models["A"]
        ids, pos = maps["pastis"]
        refused = {}
        for fn, call in (("seg.generate", lambda: SG.generate(model, ids, pos, (off, size), 2)),
                         ("ben.decode_labels", lambda: E.decode_labels(model, ben_ids, position_ids=ben_pos)),
                         ("cached.sample", lambda: CG.sample(model, ids, "S2L2A", temperature=1.0, top_p=1.0, seed=0,
                                                             position_ids=pos, n_tokens=2, slot_range=(off, size)))):
            try:
                call()
                refused[fn] = False
            except ValueError as e:
                refused[fn] = "UncachedMoR" in str(e)
        native = None
        nids, npos = maps["cloudsen12"]                  # 4 rows (PASTIS's micro-batches hold one)
        with torch.no_grad():
            try:
                o = model(input_ids=nids, position_ids=npos, use_cache=True, logits_to_keep=1)
                pkv = o.past_key_values
                for t in range(6):
                    nxt = torch.full((nids.shape[0], 1), off + t)
                    o = model(input_ids=nxt, past_key_values=pkv, position_ids=npos[:, -1:] + 1 + t, use_cache=True)
                    pkv = o.past_key_values
                native = f"no error in 6 steps at {nids.shape[0]} rows"
            except Exception as e:  # noqa: BLE001
                native = f"{type(e).__name__}: {str(e)[:160]}"
        record("D1_cached_refuses_mor", all(refused.values()), {"refused": refused, "native_cache_4_rows": native})
        # control: the guard passes a non-MoR call (the wrapper; and a vanilla-shaped module)
        UN.refuse_mor(UN.UncachedMoR(model), "x")
        UN.refuse_mor(torch.nn.Linear(2, 2), "x")
        record("D1_cached_refuses_mor", True, {"wrapper and a module without MoR layers": "not refused"}, control=True)
    except Exception as e:  # noqa: BLE001
        record("D1_cached_refuses_mor", False, {"error": f"{type(e).__name__}: {e}",
                                                "trace": traceback.format_exc()[-1500:]})

    # D2 + D3
    ben_allowed = list(BV.CLASS_IDS)
    for arm, model in models.items():
        name = f"D2_prefix_gate_{arm}"
        try:
            dec = UN.UncachedMoR(model, seed=0)
            res = {}
            for task, (ids, pos) in maps.items():
                res[task] = UN.prefix_gate(dec, ids, pos, (off, size), 8)
            res["ben"] = UN.prefix_gate(dec, ben_ids, ben_pos, ben_allowed, 4)
            record(name, all(r["within"] for r in res.values()),
                   {t: {k: r[k] for k in ("max_abs_logit_diff", "tol", "batch")} for t, r in res.items()} |
                   {"kind": dec.kind})
            ctl = {}
            if arm == "A":
                for task, (ids, pos) in maps.items():
                    ctl[task] = UN.prefix_gate(dec, ids, pos, (off, size), 8, position_offset=1)
                ctl["ben"] = UN.prefix_gate(dec, ben_ids, ben_pos, ben_allowed, 4, position_offset=1)
            else:
                cd = UN.UncachedMoR(model, seed=0, control="fresh" if arm == "R" else "last_unkeyed")
                for task, (ids, pos) in maps.items():
                    ctl[task] = UN.prefix_gate(cd, ids, pos, (off, size), 8)
                ctl["ben"] = UN.prefix_gate(cd, ben_ids, ben_pos, ben_allowed, 4)
            record(name, not any(r["within"] for r in ctl.values()),
                   {t: {k: r[k] for k in ("max_abs_logit_diff", "tol")} for t, r in ctl.items()} |
                   {"broken": {"A": "positions +1", "R": "fresh uniforms", "U2": "last position keyed -1"}[arm]},
                   control=True)
            # D3: the decoders end to end
            ids, pos = maps["pastis"]
            codes, mass = SG.generate(dec, ids, pos, (off, size), 8)
            same = codes.add(off).tolist() == res["pastis"]["decoded"]
            out = E.decode_labels(dec, ben_ids, k_samples=2, greedy=True, seed=0, position_ids=ben_pos)
            fin = all(bool(torch.isfinite(torch.as_tensor(out[k])).all()) for k in ("marginal", "slot_mass"))
            record(f"D3_decoders_{arm}", same and fin and bool(((codes >= 0) & (codes < size)).all()),
                   {"greedy_equals_gate": same, "finite_marginals": fin, "map_slot_mass": float(mass.mean()),
                    "ben_greedy_steps": out["greedy_steps"], "ben_slot_mass": float(out["slot_mass"].mean())})
        except Exception as e:  # noqa: BLE001
            record(name, False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})

    # D4: K-sample expansion keeps each row's draws (R)
    try:
        dec = UN.UncachedMoR(models["R"], seed=0)
        ids, pos = maps["pastis"]
        B, k = ids.shape[0], 2
        o = dec(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1)
        nxt = torch.full((B, 1), off)
        p1 = pos[:, -1:] + 1
        ref = dec(input_ids=nxt, position_ids=p1, past_key_values=E._copy_cache(o.past_key_values),
                  use_cache=True).logits[:, -1]
        ex = E._expand_cache(o.past_key_values, k)
        got = dec(input_ids=nxt.repeat_interleave(k, 0), position_ids=p1.repeat_interleave(k, 0), past_key_values=ex,
                  use_cache=True).logits[:, -1]
        d = float((got - ref.repeat_interleave(k, 0)).abs().max())
        record("D4_expand_keeps_draws", d <= TOL, {"max_abs_logit_diff": d})
        bad = E._expand_cache(o.past_key_values, k)
        bad.key_cache[1] = torch.arange(B * k).view(-1, 1, 1)
        bad.value_cache[1] = bad.key_cache[1]
        got = dec(input_ids=nxt.repeat_interleave(k, 0), position_ids=p1.repeat_interleave(k, 0), past_key_values=bad,
                  use_cache=True).logits[:, -1]
        d = float((got - ref.repeat_interleave(k, 0)).abs().max())
        record("D4_expand_keeps_draws", d > TOL, {"max_abs_logit_diff_renumbered": d, "tol": TOL}, control=True)
    except Exception as e:  # noqa: BLE001
        record("D4_expand_keeps_draws", False, {"error": f"{type(e).__name__}: {e}",
                                                "trace": traceback.format_exc()[-1500:]})

    # D5: U2's documented EO_BEN frame difference
    try:
        dec = UN.UncachedMoR(models["U2"], seed=0)
        r = UN.prefix_gate(dec, ben_ids, ben_pos, [BV.EO_BEN], 1)
        record("D5_u2_eo_ben_frame", not r["within"],
               {"max_abs_logit_diff": r["max_abs_logit_diff"], "tol": r["tol"],
                "note": "a position predicting EO_BEN: BEN's slot (depth 2) in decoding, -1 (depth 3) when scored"})
    except Exception as e:  # noqa: BLE001
        record("D5_u2_eo_ben_frame", False, {"error": f"{type(e).__name__}: {e}"})


# ====================================================================================================== E
def check_E(models, sets):
    from eo.data import ben_vocab_nc as BV
    from eo.data.temporal_dataset import unwrap_microbatch
    from eo.eval import ben as E, teacher_forced as TF
    from eo.generate import conditional as G
    from eo.generate import uncached as UN
    try:
        v1, cfg_v1 = G.build_model(V1_ARM, None, device="cpu")
        ds_nc, _ = TF.eval_loader(compose_cfg(ROWS_NC), num_workers=0)
        ds_v1, _ = TF.eval_loader(cfg_v1, num_workers=0)
        m = models["A"]
        out = {}

        def refused(fn, needle="layout"):
            try:
                fn()
                return False
            except ValueError as e:
                return needle in str(e)
        out["v1_model_on_nc_rows"] = refused(lambda: TF.check_layout(v1, ds_nc))
        mb = unwrap_microbatch([sets["ben"][0]])
        ids = mb["input_ids"][:1, :int((mb["input_ids"][0] == BV.BO_BEN).nonzero()[0]) + 1]
        # through UncachedMoR, so the refusal met is the layout's (BO_BEN), not refuse_mor's
        # (87,556 has no BEN layout at all: ben_vocab_nc.for_vocab_size refuses it; 87,577 would refuse at BO_BEN)
        out["v1_model_on_mixture_ben_prompts"] = refused(lambda: E.decode_labels(UN.UncachedMoR(v1), ids), "layout")
        out["85680_model_on_v1_rows"] = refused(lambda: TF.check_layout(m, ds_v1))
        record("E_layout_refusals", all(out.values()), {**out, "v1_vocab": int(v1.config.vocab_size)})
        def passes(fn):
            try:
                fn()
                return True
            except ValueError:
                return False
        ctl = {"v1_model_on_v1_rows": passes(lambda: TF.check_layout(v1, ds_v1)),
               "85680_model_on_nc_rows": passes(lambda: TF.check_layout(m, ds_nc))}
        record("E_layout_refusals", all(ctl.values()), {"matching pairs pass": ctl}, control=True)
    except Exception as e:  # noqa: BLE001
        record("E_layout_refusals", False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})


# ====================================================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default="/data/enric/runs/pretrain/mor_mx/m6")
    ap.add_argument("--checkpoint", default="checkpoint-2")
    ap.add_argument("--only", default="A,B,C,D,E")
    ap.add_argument("--arms", default="A,R,U2", help="debugging only: a subset of the arms (the gate needs all three)")
    ap.add_argument("--out", type=Path, default=Path("/data/enric/tmp/mor_mx/m6/verify.json"))
    a = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("CPU only: run with CUDA_VISIBLE_DEVICES=")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "/data/enric/data/TerraMesh/train_root")
    torch.manual_seed(0)
    t0 = time.time()
    from eo.scripts.eval_forgetting import build_temporal
    from eo.data import thread1_mix as TM
    models, mcfgs = {}, {}
    for arm, conf in ARMS.items():
        if arm not in a.arms.split(","):
            continue
        ck = Path(a.ckpt_root) / f"m6_{conf.split('/')[1]}" / a.checkpoint
        models[arm], _, loaded = build_temporal(conf, ck, device="cpu")
        mcfgs[arm] = compose_cfg(conf, SMOKE)
        print(f"{arm}: {ck} {loaded['load']}", flush=True)
    only = set(a.only.split(","))
    sets = TM.build_eval(mcfgs["A"]) if only & {"B", "C", "D", "E"} else None
    if "A" in only:
        check_A(models, mcfgs)
    if "B" in only:
        check_B(models, mcfgs, sets)
    if "C" in only:
        check_C(models, sets)
    if "D" in only:
        check_D(models, sets)
    if "E" in only:
        check_E(models, sets)
    ok = all(r["ok"] for r in RESULTS) and bool(RESULTS) and set(models) == set(ARMS) and only >= set("ABCDE")
    summary = {"ok": ok, "n_checks": sum(not r["control"] for r in RESULTS),
               "n_controls": sum(r["control"] for r in RESULTS), "seconds": round(time.time() - t0),
               "results": [{k: r[k] for k in ("check", "control", "ok")} for r in RESULTS]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "results": RESULTS}, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
