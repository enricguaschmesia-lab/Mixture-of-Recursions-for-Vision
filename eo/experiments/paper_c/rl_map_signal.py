#!/usr/bin/env python
"""Paper C flagship 2, M0: do PASTIS-7's training patches carry the RL signal S1 found on val?
(docs/plans/paper_c_rl.md, §5 "M0"; its rule and gates written before any number, its implementation choices under
"M0's implementation" before any M0 number.)

p7j196 seed 42's final save writes K = 8 maps for 482 of the 1,200 pinned training patches (view 0, T = 1.0,
constrained to the map slot, fp32 on the GTX Titan X) through eval_seg.py's generator (eo.eval.seg.generate_views,
imported, not rewritten). The maps are decoded on CPU in `.venv` as rl_map_decode_check.py decodes them. Then S1's reward
(rl_signal.py seg: the first-order change in mIoU at the vote's counts) and the measures M0's rule reads, on train and on
val like for like: p7j196 seed 42's stored K = 8 val codes, decoded and measured by the same code here.

    # 0. CPU: the draw, written once (gate M0-G2 reads it)
    python eo/experiments/paper_c/rl_map_signal.py draw --out /data/enric/reports/paper_c/rl/m0
    # 1. GPU (`.venv`, the GTX Titan X, through kit/gpu_locked.sh): the train generation
    python eo/experiments/paper_c/rl_map_signal.py generate --out /data/enric/reports/paper_c/rl/m0/train_gen [--limit N]
    # 2. CPU (`.venv`): codes -> native class maps (the train codes above; val's stored codes)
    python eo/experiments/paper_c/rl_map_signal.py decode --codes <codes dir> --out <dir>
    # 3. CPU (`.venv`): gates M0-G1..G4, the measures, the rule
    python eo/experiments/paper_c/rl_map_signal.py read --m0 /data/enric/reports/paper_c/rl/m0 --out <read.json>

Every metric value is in mIoU points. Pixels whose truth is PASTIS's void label (19) are never scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/experiments/paper_c"))

import rl_signal as S  # noqa: E402

DRAW_SEED = 20261209
N_PINNED = 1200
N_DRAW = 482
K = 8
RUN = "p7j196_s42_20261128_141935"
CKPT = f"/data/enric/runs/pretrain/a2_seg/{RUN}/checkpoint-925"
CKPT_SHA = Path(f"/data/enric/runs/pretrain/a2_seg/{RUN}/selected_sha256.txt")   # "<sha>  checkpoint-925/model.safetensors"
CONFIG = "eo_seg/s70j_b4375"
BASE = "/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_ext_map_nc_ckpt2960"
SEG_ROOT = Path("/data/enric/data/geobench2")
VAL_GEN = Path(f"/data/enric/reports/a2_seg/step70e/gen/{RUN}/full_k8")              # codes.npy (482, 8, 196), A100 bf16
VAL_MAPS = Path(f"/data/enric/reports/a2_seg/step70e/votes/{RUN}_k8")                # classmaps.npy (482, 8, 128, 128)
S1_RUN = Path("/data/enric/reports/paper_c/step1/s1/runs/j196_s42.json")
ARM, TASK = "b4375_224", "pastis"
G4_N = 16
G4_A, G4_B = 0.92, 0.20         # M0-G4 as amended (plan §5, 12:39, approved by the flagship-2 orchestrator): (a), (b)
G4_PLAN_BAR = 0.98              # the plan's bar as first written, miscalibrated (above the tokenizer's ceiling); beside
COUNTS_B = 128                  # the counts beside: the first 128 drawn patches (4 batches of 32)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def seg_task():
    from eo.maps import palette as P
    t = P.TASKS[TASK]
    return int(t.n_classes), int(t.ignore)


def compose_cfg():
    """The fine-tune's config as eo.generate.conditional.build_model composes it (Hydra), without building a model."""
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from util.config import preprocess_config
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        cfg = compose(config_name=CONFIG, overrides=[f"finetune.init_from={BASE}"])
    with open_dict(cfg):
        cfg.wandb = False
        cfg.tensorboard = False
        cfg.num_train_steps = 1
        cfg.stop_steps = 1
    return preprocess_config(cfg)


# ============================================================================== the draw (CPU)
def pinned_patches():
    """The views table, and the 1,200 pinned training patches (sample_idx) in the views table's order."""
    import pandas as pd
    v = pd.read_parquet(SEG_ROOT / TASK / "tok" / "views.parquet")
    t = v[(v.split == "train") & (v.in_pinned == True)]                                   # noqa: E712
    order = np.asarray(list(dict.fromkeys(t.sample_idx.tolist())), np.int64)
    return v, t, order


def make_draw() -> dict:
    v, t, order = pinned_patches()
    if len(order) != N_PINNED:
        raise SystemExit(f"{len(order)} pinned training patches, not {N_PINNED}")
    pos = np.random.default_rng(DRAW_SEED).permutation(N_PINNED)[:N_DRAW]
    sidx = order[pos]
    k0 = t[t.k == 0].set_index("sample_idx")
    view = k0.loc[sidx, "view"].to_numpy(np.int64)
    sid = k0.loc[sidx, "sample_id"].to_numpy(np.int64)
    gen = np.argsort(view, kind="stable")              # generation and reads: the views table's order
    return {"draw_seed": DRAW_SEED, "n_pinned": N_PINNED, "n": N_DRAW,
            "rule": "numpy.random.default_rng(20261209).permutation(1200)[:482] over the pinned training patches in "
                    "the views table's order (first appearance in views.parquet, split train, in_pinned); view k = 0",
            "positions": pos.tolist(), "sample_idx": sidx.tolist(), "sample_id": sid.tolist(), "view": view.tolist(),
            "gen_order": gen.tolist(), "view_gen": view[gen].tolist(), "sample_id_gen": sid[gen].tolist()}


def cmd_draw(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "draw.json"
    d = make_draw()
    if f.exists():
        old = json.loads(f.read_text())
        if old != d:
            raise SystemExit(f"{f} exists and differs from the draw recomputed here")
        print(f"[same] {f}", flush=True)
        return 0
    f.write_text(json.dumps(d) + "\n")
    print(f"wrote {f}: {d['n']} patches, first views {d['view_gen'][:5]}", flush=True)
    return 0


def load_draw(m0: Path) -> dict:
    d = json.loads((Path(m0) / "draw.json").read_text())
    if d != make_draw():
        raise SystemExit(f"{m0}/draw.json differs from the draw recomputed here")
    return d


# ============================================================================== generation (GPU)
def cmd_generate(a) -> int:
    import torch
    from eo.data import seg_dataset as SD
    from eo.eval import seg as SEG
    from eo.finetune.init import build_finetuned

    if not torch.cuda.is_available():
        raise SystemExit("generate needs the GTX Titan X")
    gpu = torch.cuda.get_device_name(0)
    if "TITAN V" in gpu or a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu} (never the TITAN V outside its watchdog), CUDA returned {gpu}")
    want = CKPT_SHA.read_text().split()[0]
    got = sha256(Path(CKPT) / "model.safetensors")
    if got != want:
        raise SystemExit(f"{CKPT}/model.safetensors sha256 {got} != {want}")
    d = load_draw(Path(a.m0))
    views = np.asarray(d["view_gen"], np.int64)
    if a.limit:
        views = views[: a.limit]
    out = Path(a.out)
    if (out / "record.json").exists():
        raise SystemExit(f"{out}/record.json exists: never overwritten")
    ov = [f"finetune.init_from={BASE}"]
    model, cfg = build_finetuned(CONFIG, CKPT, device="cuda", overrides=ov)
    model.float()                                           # fp32 (M0's implementation, item 1)
    spec = SD.spec_from_cfg(cfg, "train")
    if (spec.task, spec.frames, spec.arm, spec.split, spec.in_pinned) != (TASK, "p7", ARM, "train", True):
        raise SystemExit(f"the training spec is {spec}, not PASTIS-7's pinned training patches on {ARM}")
    if Path(spec.root) != SEG_ROOT:
        raise SystemExit(f"seg.root {spec.root}, not {SEG_ROOT}")
    ds = SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))
    if not np.isin(views, ds.views.view.values).all():
        raise SystemExit("a drawn view is not in the training role")
    # The KV cache against full recomputation at fp32 (eo/eval/seg.cache_check: A2's fp32 rule, max(4 rounding steps,
    # 2 x the measured GEMM-shape floor)), on the first 8 prompts; its control, positions one off, must land past it.
    pr = [ds.prompt(int(v)) for v in views[:8]]
    ids = torch.stack([p[0] for p in pr]).cuda()
    pos = torch.stack([p[1] for p in pr]).cuda()
    slot = ds.lay.slot(spec.arm)
    sp = ds.step_positions().cuda()
    cc = SEG.cache_check(model, ids, pos, slot, 6, autocast=None, step_positions=sp)
    cx = SEG.cache_check(model, ids, pos, slot, 6, autocast=None, cache_offset=1, step_positions=sp)
    cache_ok = bool(cc["within"] and cc["codes_in_slot"])
    ctl_fires = bool(cx["max_abs_logit_diff"] > cc["tol"])
    print(f"cache check fp32: |dlogit| {cc['max_abs_logit_diff']:.3e} (tol {cc['tol']:.3e}) -> "
          f"{'PASS' if cache_ok else 'FAIL'}; control {cx['max_abs_logit_diff']:.3e} -> "
          f"{'fires' if ctl_fires else 'DOES NOT FIRE'}", flush=True)
    if not (cache_ok and ctl_fires):
        raise SystemExit("refused: the cache check fails or its control does not fire")
    torch.cuda.synchronize()
    t0 = time.time()
    res = SEG.generate_views(model, ds, views, "full", K, False, 1.0, 0, a.batch, "cuda", autocast=None,
                             log_every=5)
    rec = {"what": "M0's train generation (docs/plans/paper_c_rl.md, §5 M0)", "config": CONFIG, "checkpoint": CKPT,
           "checkpoint_sha256": got, "init_from": str(cfg.finetune.init_from), "overrides": ov, "task": spec.task,
           "arm": spec.arm, "frames": spec.frames, "split": spec.split, "in_pinned": spec.in_pinned,
           "root": str(spec.root), "map_order": spec.map_order, "map_shift": spec.map_shift, "codes_order": "raster",
           "variant": "full", "k": K, "greedy": False, "temperature": 1.0, "seed": 0, "batch": a.batch,
           "precision": "fp32", "views": [int(v) for v in views], "limit": a.limit,
           "draw_sha256": sha256(Path(a.m0) / "draw.json"), "cache_check": cc, "cache_check_control": cx,
           "seconds": time.time() - t0, "gpu": gpu, "torch": torch.__version__, "fork_commit": commit(),
           "generator": "eo.eval.seg.generate_views (eval_seg.py generate's)", "slot_mass_mean": float(res["slot_mass"].mean())}
    SEG.write_codes(out, res, rec)
    print(f"wrote {out}: {len(views)} views x K {K}, slot mass {rec['slot_mass_mean']:.4f}, {rec['seconds']:.0f} s",
          flush=True)
    return 0


# ============================================================================== decode (CPU)
def decode_codes(codes: np.ndarray, device: str = "cpu", chunk: int = 64, tok=None) -> np.ndarray:
    """(V, K, 196) raster codes -> (V, K, 128, 128) uint8 native class maps, as rl_map_decode_check.py decodes: the frozen
    tokenizer (frozen.load), harness.class_scores, decode.apply_rule with the arm's frozen rule."""
    import torch
    from eo.maps import decode as D, frozen, harness as H, palette as P
    if tok is None:
        tok = frozen.load(ARM, device)
    rule = frozen.record(ARM)["rule"]
    t = P.TASKS[TASK]
    V, Kc, G = codes.shape
    out = np.zeros((V, Kc, t.native, t.native), np.uint8)
    with torch.no_grad():
        for j in range(Kc):
            for s in range(0, V, chunk):
                ib = torch.as_tensor(np.asarray(codes[s:s + chunk, j]).astype(np.int64), device=device)
                sc = H.class_scores(tok, ib.view(-1, 14, 14), TASK, P.arm_palette(ARM), "crop224")
                out[s:s + len(ib), j] = D.apply_rule(sc, t.ignore, rule, tok.output).to(torch.uint8).cpu().numpy()
    return out


def cmd_decode(a) -> int:
    from eo.maps import frozen
    src = Path(a.codes)
    out = Path(a.out)
    if (out / "classmaps.npy").exists():
        raise SystemExit(f"{out}/classmaps.npy exists: never overwritten")
    rec = json.loads((src / "record.json").read_text())
    if rec.get("task") != TASK or rec.get("arm") != ARM or rec.get("codes_order") != "raster":
        raise SystemExit(f"{src}: not {TASK} codes of arm {ARM} in raster order")
    codes = np.load(src / "codes.npy")
    if codes.shape[1:] != (K, 196) or codes.shape[0] != len(rec["views"]):
        raise SystemExit(f"{src}/codes.npy {codes.shape} for {len(rec['views'])} views")
    t0 = time.time()
    tok = frozen.load(ARM, "cpu")
    maps = decode_codes(codes, "cpu", tok=tok)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "classmaps.npy", maps)
    m = {"codes": str(src), "codes_sha256": sha256(src / "codes.npy"), "views": rec["views"], "split": rec["split"],
         "K": K, "arm": ARM, "rule": frozen.record(ARM)["rule"], "tokenizer": tok.frozen, "device": "cpu",
         "env": sys.prefix, "seconds": time.time() - t0, "fork_commit": commit()}
    (out / "decode.json").write_text(json.dumps(m, indent=1, default=str) + "\n")
    print(f"wrote {out}/classmaps.npy {maps.shape} ({m['seconds']:.0f} s)", flush=True)
    return 0


# ============================================================================== the measures (CPU)
def class_groups(maps: np.ndarray, truth: np.ndarray, C: int, ignore: int) -> dict:
    """S1's class groups (rl_signal.cmd_seg): the scored classes by true pixel count, rarest 7, middle, top 5."""
    true_px = np.zeros(C, np.int64)
    vcounts = np.zeros((len(maps), C, 3), np.int64)
    for v in range(len(maps)):
        mv = np.asarray(maps[v])
        cm = S.seg_cm(mv[:1], truth[v], C, ignore)[0]
        true_px += cm.sum(1)
        vcounts[v] = S.counts_of(S.seg_cm(S.vote(mv, C)[None], truth[v], C, ignore))[0]
    _, _, scored = S.miou(vcounts, ignore)
    order = [int(c) for c in np.argsort(true_px, kind="stable") if scored[c]]
    n = len(order)
    return {"rarest7": order[:7], "middle": order[7:n - 5], "top5": order[n - 5:]}


def ap_levels(pos: np.ndarray, cnt: np.ndarray) -> float:
    """AP with ties grouped over K + 1 score levels (n_c / K): walk the levels from high to low (the orchestrator's
    ap_one in /data/enric/reports/paper_c/rl/r2/orch_recheck.py), skipping empty levels."""
    P_ = pos.sum()
    if P_ == 0:
        return float("nan")
    p, c = pos[::-1].astype(np.float64), cnt[::-1].astype(np.float64)
    keep = c > 0
    tp, n = np.cumsum(p[keep]), np.cumsum(c[keep])
    prec, rec = tp / n, tp / P_
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def ap_one(y: np.ndarray, s: np.ndarray) -> float:
    """The orchestrator's ap_one, copied (for the self-check of ap_levels only)."""
    if y.sum() == 0:
        return np.nan
    u, inv = np.unique(-s, return_inverse=True)
    pos = np.bincount(inv, weights=y.astype(float), minlength=u.size)
    cnt = np.bincount(inv, minlength=u.size).astype(float)
    tp, n = np.cumsum(pos), np.cumsum(cnt)
    prec, rec = tp / n, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def measures(maps, truth: np.ndarray, rare, groups: dict, extra: bool = False, ref_counts=None) -> dict:
    """maps (V, K, H, W) class maps, truth (V, H, W). rl_signal.py seg's measures (reference: the vote of the K samples
    over these views, unless ref_counts (V', C, 3) is given), z, C_rare, and beside them the class groups' IoU.
    extra (train only): control C at the vote's counts, the per-class AP of each pixel's class frequency, the samples'
    disagreement share."""
    C, ignore = seg_task()
    V, Kc = maps.shape[:2]
    assert Kc == K, Kc
    rare = np.asarray(sorted(rare), np.int64)
    rare_m = np.zeros(C, bool)
    rare_m[rare] = True
    cm = np.zeros((V, K, C, C), np.int64)
    vcounts = np.zeros((V, C, 3), np.int64)
    tal = dict.fromkeys(("rare_px", "rare_contested", "other_px", "other_contested", "valid_px", "disagree_valid",
                         "all_px", "disagree_all"), 0)
    written = np.zeros(C, np.int64)                       # pixels written per class, over the K samples (valid only)
    true_px = np.zeros(C, np.int64)
    pos = np.zeros((C, K + 1), np.int64)                  # AP: pixels at each level n_c, true class c
    cnt = np.zeros((C, K + 1), np.int64)                  # AP: pixels at each level n_c
    n_all = np.zeros((V, C) + truth.shape[1:], np.uint8) if extra else None
    for v in range(V):
        mv = np.asarray(maps[v])
        gt = truth[v].astype(np.int64)
        if (mv == ignore).any() or mv.max() >= C:
            raise SystemExit(f"view {v}: a sample writes the void label or a class >= {C}")
        cm[v] = S.seg_cm(mv, gt, C, ignore)
        vcounts[v] = S.counts_of(S.seg_cm(S.vote(mv, C)[None], gt, C, ignore))[0]
        n = np.stack([(mv == c).sum(0) for c in range(C)]).astype(np.uint8)          # (C, H, W): samples per class
        valid = gt != ignore
        n_true = np.take_along_axis(n, gt[None], 0)[0]
        contested = (n_true > 0) & (n_true < K)
        r = rare_m[gt] & valid
        o = ~rare_m[gt] & valid
        dis = n.max(0) < K
        tal["rare_px"] += int(r.sum())
        tal["rare_contested"] += int((contested & r).sum())
        tal["other_px"] += int(o.sum())
        tal["other_contested"] += int((contested & o).sum())
        tal["valid_px"] += int(valid.sum())
        tal["disagree_valid"] += int((dis & valid).sum())
        tal["all_px"] += int(dis.size)
        tal["disagree_all"] += int(dis.sum())
        nv = n[:, valid]
        written += nv.sum(1, dtype=np.int64)
        true_px += np.bincount(gt[valid], minlength=C)
        if extra:
            gv = gt[valid]
            for c in range(C):
                cnt[c] += np.bincount(nv[c], minlength=K + 1)
                pos[c] += np.bincount(nv[c][gv == c], minlength=K + 1)
            n_all[v] = n
    counts = S.counts_of(cm)                                                         # (V, K, C, 3)
    ref = vcounts if ref_counts is None else ref_counts
    hit, fa = S.seg_weights(ref, ignore)
    R = 100 * ((counts[..., 0] * hit).sum(-1) - (counts[..., 1] * fa).sum(-1))       # (V, K), points
    ar = np.arange(V)

    def summ(per_list):
        m = [S.miou(x, ignore) for x in per_list]
        per = np.mean([x[1] for x in m], 0)
        out = {"macro": float(np.mean([x[0] for x in m])), "per_class": per.tolist()}
        out.update({k: float(per[g].mean()) for k, g in groups.items()})
        return out

    best = R.argmax(1)
    res = {"n": int(V), "K": int(K),
           "m1": summ([counts[:, k] for k in range(K)]),
           "b8": summ([counts[ar, best]]),
           "v8": summ([vcounts])}
    res["G"] = res["b8"]["macro"] - res["v8"]["macro"]
    res["b8_minus_m1"] = res["b8"]["macro"] - res["m1"]["macro"]
    sp = S.spread(R, [np.arange(K)])
    res["z"] = sp["zero_signal_share"]
    res["within_over_between_sd"] = sp["within_over_between_sd"]
    adv = R - (R.sum(1, keepdims=True) - R) / (K - 1)
    res["mean_abs_adv"] = float(np.abs(adv).mean())
    res["C_rare"] = tal["rare_contested"] / tal["rare_px"]
    res["C_other"] = tal["other_contested"] / tal["other_px"]
    res["pixels"] = tal
    res["rare_share_written"] = float(written[rare].sum() / written.sum())
    res["rare_share_true"] = float(true_px[rare].sum() / true_px.sum())
    res["written_share"] = (written / written.sum()).tolist()
    res["true_share"] = (true_px / true_px.sum()).tolist()
    res["_R"], res["_counts"], res["_vcounts"], res["_hit"], res["_fa"] = R, counts, vcounts, hit, fa
    if extra:
        _, _, scored = S.miou(ref, ignore)
        ok = scored & (ref.sum(0).sum(-1) > 0)                                       # seg_weights' scored classes
        # control C (plan §3.3): per pixel, argmax over the reward's scored classes of P(c) hit_c - (1 - P(c)) fa_c
        ccm = np.zeros((V, C, C), np.int64)
        for v in range(V):
            P_ = n_all[v].astype(np.float64) / K
            dd = P_ * hit[:, None, None] - (1 - P_) * fa[:, None, None]
            dd[~ok] = -np.inf
            cmap = dd.argmax(0)                                                       # ties to the lower class
            ccm[v] = S.seg_cm(cmap[None], truth[v].astype(np.int64), C, ignore)[0]
        c8 = summ([S.counts_of(ccm)])
        aps = np.array([ap_levels(pos[c], cnt[c]) if ok[c] else np.nan for c in range(C)])
        other = [c for c in range(C) if ok[c] and not rare_m[c]]
        res["C"] = c8
        res["C_gain"] = c8["macro"] - res["v8"]["macro"]
        res["C_scored_classes"] = [int(c) for c in np.flatnonzero(ok)]
        res["AP"] = {"per_class": [None if np.isnan(x) else float(x) for x in aps],
                     "rarest7": float(np.nanmean(aps[rare])), "rest": float(np.nanmean(aps[other])),
                     "rest_classes": other, "score": "each non-void pixel's class frequency n_c / 8 among the 8 samples",
                     "ties": "grouped (levels walked from high to low)"}
        res["disagreement_share"] = tal["disagree_valid"] / tal["valid_px"]
        res["disagreement_share_all_pixels"] = tal["disagree_all"] / tal["all_px"]
        res["_n_levels"] = (pos, cnt)
    return res


def public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def outcome(tr: dict, va: dict) -> dict:
    """M0's rule (plan §5, written before any number): (M0-1) G_train >= 0.5 G_val and C_rare,train >= 0.5 C_rare,val;
    (M0-3) G_train < 0.25 G_val; (M0-2) neither."""
    c1 = {"G": bool(tr["G"] >= 0.5 * va["G"]), "C_rare": bool(tr["C_rare"] >= 0.5 * va["C_rare"])}
    m03 = bool(tr["G"] < 0.25 * va["G"])
    oc = "M0-1" if all(c1.values()) else ("M0-3" if m03 else "M0-2")
    return {"M0_1_conditions": c1, "M0_3_condition_G_under_quarter": m03,
            "bars": {"G_half": 0.5 * va["G"], "G_quarter": 0.25 * va["G"], "C_rare_half": 0.5 * va["C_rare"]},
            "outcome": oc}


# ============================================================================== the gates (CPU)
def val_truth(views_json: Path):
    import pandas as pd
    from eo.eval import seg as SEG
    v = json.loads(views_json.read_text())
    df = pd.DataFrame({"view": v["view"], "sample_id": v["sample_id"], "split": "val"})
    labels, s_idx = SEG.gt_for_views(TASK, df)
    return np.asarray(labels[s_idx]), [int(x) for x in v["view"]]


def train_truth(sample_ids, allow_ids_of=None):
    """sets.load('pastis', 'train') (the manifest's sha256 checked), rows selected by PASTIS patch id; refuses an id
    that is not in the training set exactly once."""
    from eo.maps import sets
    labels, ids = sets.load(TASK, "train")
    ids = np.asarray(ids).astype(np.int64)
    where = {int(i): n for n, i in enumerate(ids)}
    if len(where) != len(ids):
        raise RuntimeError("sets.load's training ids are not unique")
    missing = [int(s) for s in sample_ids if int(s) not in where]
    if missing:
        raise KeyError(f"{len(missing)} ids are not in {TASK}'s training set, e.g. {missing[:3]}")
    return np.asarray(labels[[where[int(s)] for s in sample_ids]])


def g1(dec_val: np.ndarray, stored: np.ndarray) -> dict:
    eq = float((dec_val == stored).mean())
    ctl = float(np.mean([(dec_val[:, j] == stored[:, (j + 1) % K]).mean() for j in range(K)]))
    return S.check("M0-G1 the decode equals the stored val class maps on >= 0.9999 of pixels", eq >= 0.9999,
                   f"equal share {eq:.7f} over {dec_val.size} pixels ({dec_val.shape[0]} views x {K}); control "
                   f"(each map against the next sample's stored map) {ctl:.4f}, fires below 0.90", ctl < 0.90)


def g2(d: dict) -> dict:
    """The drawn patches are pinned training patches, none in val or test, and the truth is sets.load's rows for their
    ids. Control: val's ids are refused by the same lookup."""
    from eo.maps import sets
    v, t, order = pinned_patches()
    ok_draw = d == make_draw()
    sub = v.set_index("view").loc[d["view_gen"]]
    ok_role = bool((sub.split == "train").all() and (sub.in_pinned == True).all() and (sub.k == 0).all())  # noqa: E712
    ok_unique = len(set(d["sample_id"])) == N_DRAW and len(set(d["view"])) == N_DRAW
    other = set(v[v.split.isin(["val", "test"])].sample_id.astype(np.int64).tolist())
    _, val_ids = sets.load(TASK, "val")
    other |= set(np.asarray(val_ids).astype(np.int64).tolist())
    ok_disjoint = not (set(d["sample_id"]) & other)
    lab = train_truth(d["sample_id_gen"])
    labels, ids = sets.load(TASK, "train")
    idx = [int(np.flatnonzero(np.asarray(ids).astype(np.int64) == s)[0]) for s in d["sample_id_gen"]]
    ok_lab = bool(np.array_equal(lab, np.asarray(labels[idx])))
    vval = v[v.split == "val"].sample_id.astype(np.int64).tolist()
    try:
        train_truth(vval)
        refused = False
    except KeyError:
        refused = True
    vview = v[v.split == "val"].view.tolist()[:N_DRAW]
    sub_c = v.set_index("view").loc[vview]
    role_refused = not bool((sub_c.split == "train").all() and (sub_c.in_pinned == True).all())   # noqa: E712
    ok = bool(ok_draw and ok_role and ok_unique and ok_disjoint and ok_lab)
    return S.check("M0-G2 the drawn patches are pinned training patches, none in val or test, with sets.load's labels",
                   ok, f"draw recomputed equal {ok_draw}; train/pinned/k=0 {ok_role}; unique {ok_unique}; disjoint "
                       f"from val and test ids {ok_disjoint}; labels = sets.load rows by id {ok_lab}; control (val's "
                       f"{len(vval)} ids) refused by the lookup {refused} and by the role check {role_refused}",
                   bool(refused and role_refused))


def g3(stored: np.ndarray, truth: np.ndarray, groups: dict, rare) -> dict:
    s1 = json.loads(S1_RUN.read_text())
    m = measures(stored, truth, rare, groups)
    db8, dv8 = abs(m["b8"]["macro"] - s1["b8"]["macro"]), abs(m["v8"]["macro"] - s1["v8"]["macro"])
    der = S.derange(len(truth))
    mc = measures(stored, truth[der], rare, groups)
    move = abs(mc["b8"]["macro"] - m["b8"]["macro"])
    return S.check("M0-G3 on val's stored maps, S1's b8 and v8 reproduced to 1e-9", db8 <= 1e-9 and dv8 <= 1e-9,
                   f"b8 {m['b8']['macro']:.10f} vs S1 {s1['b8']['macro']:.10f}; v8 {m['v8']['macro']:.10f} vs "
                   f"{s1['v8']['macro']:.10f}; m1 {m['m1']['macro']:.10f} vs {s1['m1']['macro']:.10f}; control (truth "
                   f"deranged over views) moves b8 by {move:.2f}", bool(move > 1.0)), m


def g4(d: dict):
    """M0-G4, the frame, as amended (plan §5, 2026-12-05 12:39, approved by the flagship-2 orchestrator): the
    fine-tune's view-0 target tokens of the first 16 drawn patches (draw order), cut from the training sequence's
    labels and decoded, against sets.load's labels, pooled and pixel-weighted over the tokenizer ceiling's pixel mask
    (the 19 scored classes, void excluded). Passes iff (a) the identity frame's agreement is >= 0.92 and (b) it beats
    each of the label's 7 other dihedral transforms by >= 0.20. Control: the label rotated by 90 degrees, used as the
    truth, fails both (a) and (b). Beside: the per-patch agreements, the 8-frame table, interior and boundary agreement
    (eo/maps/scoring.Confusion, the ceiling's own split), and the plan's first bar (98%, miscalibrated), as written."""
    import torch
    from eo.data import seg_dataset as SD
    from eo.maps import scoring
    cfg = compose_cfg()
    spec = SD.spec_from_cfg(cfg, "train")
    if (spec.task, spec.frames, spec.arm, spec.split, spec.in_pinned) != (TASK, "p7", ARM, "train", True):
        raise SystemExit(f"the training spec is {spec}, not PASTIS-7's pinned training patches on {ARM}")
    ds = SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))
    C, ignore = seg_task()
    views = d["view"][:G4_N]
    ids = d["sample_id"][:G4_N]
    tgt, same_art = [], True
    for v in views:
        s = ds.sequence(int(v))
        lab = (s["labels"] != -100).nonzero().flatten()
        codes = (s["labels"][lab[:-1]] - ds.map_off).numpy()                   # the codes; the last label is EO_MAP
        codes = ds.to_raster(codes)
        same_art &= bool(np.array_equal(codes, np.asarray(ds.maps[int(v)]).astype(np.int64)))
        tgt.append(codes)
    dec = decode_codes(np.asarray(tgt)[:, None, :], "cpu")[:, 0]                    # (16, 128, 128)
    gt = train_truth(ids).astype(np.int64)

    def agree(lbl):
        valid = lbl != ignore                                   # the ceiling's mask: the scored classes, void excluded
        return float((dec == lbl)[valid].mean())                # pooled over the 16 patches, pixel-weighted

    def frames(truth):
        t = {}
        for f in (False, True):
            for r in range(4):
                g = np.flip(truth, 2) if f else truth
                t[f"rot{90 * r}{'_flip' if f else ''}"] = agree(np.rot90(g, r, axes=(1, 2)))
        return t

    def test(truth):
        t = frames(truth)
        ident = t["rot0"]
        best_other = max(x for k_, x in t.items() if k_ != "rot0")
        return t, ident, best_other, ident >= G4_A, ident - best_other >= G4_B

    trans, ident, others, a_ok, b_ok = test(gt)
    ctl_truth = np.ascontiguousarray(np.rot90(gt, 1, axes=(1, 2)))          # the label rotated 90 degrees, as truth
    ctl_trans, c_ident, c_others, c_a, c_b = test(ctl_truth)
    ctl_fires = bool(not c_a and not c_b)
    conf = scoring.Confusion(C, ignore)
    conf.update(torch.as_tensor(gt), torch.as_tensor(dec.astype(np.int64)))
    ceil = conf.result()
    same_acc = abs(ceil["pixel_acc"] - ident) <= 1e-12
    per_patch = [float((dec[i] == gt[i])[gt[i] != ignore].mean()) for i in range(len(gt))]
    amended = S.check("M0-G4 (amended 12:39) the decoded view-0 targets agree with sets.load's labels, pooled over the "
                      "ceiling's mask: (a) >= 0.92 and (b) the identity beats each other dihedral frame by >= 0.20",
                      bool(a_ok and b_ok and same_acc),
                      f"(a) identity {ident:.4f} (bar {G4_A}; the tokenizer's ceiling on val 0.9418); (b) best other "
                      f"frame {others:.4f}, margin {ident - others:.4f} (bar {G4_B}); {G4_N} patches, "
                      f"{ceil['pixels']} pixels; Confusion's pixel_acc equals the pooled agreement {same_acc}; targets "
                      f"= the map artifact's rows {same_art}; control (the label rotated 90 degrees as truth): (a) "
                      f"{c_ident:.4f}, (b) margin {c_ident - c_others:.4f}, fails both {ctl_fires}", ctl_fires)
    detail = {"agreement_by_transform": trans, "control_agreement_by_transform": ctl_trans,
              "per_patch_identity": per_patch, "interior_acc": ceil["interior_acc"],
              "boundary_acc": ceil["boundary_acc"], "boundary_share": ceil["boundary_share"],
              "pixel_acc": ceil["pixel_acc"], "mIoU": ceil["mIoU"], "pixels": ceil["pixels"],
              "ceiling_val_reference": {"pixel_acc": 0.9417692657946385, "interior_acc": 0.9917838246527534,
                                        "boundary_acc": 0.7276470313358785, "boundary_share": 0.18935097314562452,
                                        "mIoU": 0.8733873245957184,
                                        "source": "/data/enric/reports/a2_seg/step1/B/rcp/b224_4375_long/"
                                                  "read_best.json, read.pastis.ceiling"},
              "plan_bar_98_as_written": {"bar": G4_PLAN_BAR, "agreement": ident, "passes": bool(ident >= G4_PLAN_BAR),
                                         "label": "the plan's miscalibrated bar (set above the tokenizer's ceiling); "
                                                  "decides nothing"},
              "targets_equal_map_artifact": same_art, "views": views, "sample_ids": ids}
    return amended, detail


# ============================================================================== the read
def cmd_read(a) -> int:
    t0 = time.time()
    m0 = Path(a.m0)
    C, ignore = seg_task()
    d = load_draw(m0)
    gates, extra = [], {}
    # val: M0's decode of the stored codes (like for like), the stored class maps (S1's input) for G1 and G3
    vdec = json.loads((m0 / "val_dec" / "decode.json").read_text())
    vrec = json.loads((VAL_GEN / "record.json").read_text())
    if vdec["codes"] != str(VAL_GEN) or vdec["views"] != vrec["views"]:
        raise SystemExit("val_dec is not the stored val codes' decode")
    vtruth, vviews = val_truth(VAL_MAPS / "views.json")
    if vviews != vrec["views"]:
        raise SystemExit("the stored class maps' views are not the stored codes' views")
    vmaps = np.load(m0 / "val_dec" / "classmaps.npy")
    stored = np.load(VAL_MAPS / "classmaps.npy")
    gates.append(g1(vmaps, stored))
    groups = class_groups(stored, vtruth, C, ignore)
    s1 = json.loads(S1_RUN.read_text())
    if groups != s1["class_groups"]:
        raise SystemExit(f"the class groups {groups} are not S1's {s1['class_groups']}")
    rare = groups["rarest7"]
    gates.append(g2(d))
    gate3, mv_stored = g3(stored, vtruth, groups, rare)
    gates.append(gate3)
    # AP self-check: the level walk equals the orchestrator's ap_one on random scores at 9 levels
    rng = np.random.default_rng(0)
    lv = rng.integers(0, K + 1, 5000)
    yy = rng.random(5000) < (0.05 + 0.1 * lv)
    p_ = np.bincount(lv[yy], minlength=K + 1)
    c_ = np.bincount(lv, minlength=K + 1)
    ap_ok = abs(ap_levels(p_, c_) - ap_one(yy, lv / K)) <= 1e-12
    gates.append(S.check("AP's level walk equals the orchestrator's ap_one (self-check)", ap_ok,
                         f"{ap_levels(p_, c_):.12f} vs {ap_one(yy, lv / K):.12f}; control (scores reversed) "
                         f"{ap_one(yy, -lv / K):.4f}", abs(ap_one(yy, -lv / K) - ap_one(yy, lv / K)) > 0.05))
    if a.skip_g4:
        extra["g4"] = "skipped (--skip-g4)"
    else:
        g4a, g4d = g4(d)
        gates.append(g4a)
        extra["g4"] = g4d
    # train
    tdec = json.loads((m0 / a.train_dec / "decode.json").read_text())
    trec = json.loads((Path(tdec["codes"]) / "record.json").read_text())
    n = len(trec["views"])
    if trec["views"] != d["view_gen"][:n] or tdec["views"] != trec["views"]:
        raise SystemExit("the train decode's views are not the draw's, in its generation order")
    if trec["checkpoint_sha256"] != CKPT_SHA.read_text().split()[0] or trec["precision"] != "fp32" \
            or trec["temperature"] != 1.0 or trec["k"] != K or trec["seed"] != 0 or trec["variant"] != "full":
        raise SystemExit("the train generation's record is not M0's settings")
    smoke = n < N_DRAW
    if smoke and not a.smoke:
        raise SystemExit(f"{n} train views: a smoke; pass --smoke to read it")
    tmaps = np.load(m0 / a.train_dec / "classmaps.npy")
    ttruth = train_truth(d["sample_id_gen"][:n])
    mt = measures(tmaps, ttruth, rare, groups, extra=True)
    mvv = measures(vmaps, vtruth, rare, groups)
    oc = outcome(mt, mvv)
    # the counts beside (X1's): train's advantages under (a) its own vote, (b) the first 128 drawn patches' vote,
    # (c) val's vote (M0's val decode)
    pos_in_gen = {int(vw): i for i, vw in enumerate(d["view_gen"][:n])}
    first = [pos_in_gen[int(vw)] for vw in d["view"][:COUNTS_B] if int(vw) in pos_in_gen]
    advf = lambda R: (R - (R.sum(1, keepdims=True) - R) / (K - 1)).ravel()     # noqa: E731
    Ra = mt["_R"]
    hb, fb = S.seg_weights(mt["_vcounts"][first], ignore)
    Rb = 100 * ((mt["_counts"][..., 0] * hb).sum(-1) - (mt["_counts"][..., 1] * fb).sum(-1))
    hc, fc = mvv["_hit"], mvv["_fa"]
    Rc = 100 * ((mt["_counts"][..., 0] * hc).sum(-1) - (mt["_counts"][..., 1] * fc).sum(-1))
    ha, fa_ = mt["_hit"], mt["_fa"]
    ratio = lambda x, y: [None if y[c] <= 0 else float(x[c] / y[c]) for c in range(C)]   # noqa: E731
    counts_beside = {"first_n": len(first),
                     "corr_adv_first128": float(np.corrcoef(advf(Ra), advf(Rb))[0, 1]),
                     "corr_adv_val": float(np.corrcoef(advf(Ra), advf(Rc))[0, 1]),
                     "hit_ratio_first128": ratio(hb, ha), "hit_ratio_val": ratio(hc, ha),
                     "fa_ratio_first128": ratio(fb, fa_), "fa_ratio_val": ratio(fc, fa_),
                     "note": "weights of one more right (hit) or wrong (fa) pixel per class, relative to train's own "
                             "vote's; a smaller window's counts are smaller, so its weights are larger: the "
                             "correlation, not the scale, is the measure"}
    out = {"rule": "docs/plans/paper_c_rl.md, §5 M0 (rule and gates written before any number); implementation "
                   "choices under 'M0's implementation', written before any M0 number",
           "smoke": smoke, "draw": {k_: d[k_] for k_ in ("draw_seed", "n_pinned", "n", "rule")},
           "draw_file": str(m0 / "draw.json"), "draw_sha256": sha256(m0 / "draw.json"),
           "class_groups": groups, "rare7": rare,
           "train_generation": {k_: v for k_, v in trec.items() if k_ != "views"},
           "train_decode": {k_: v for k_, v in tdec.items() if k_ != "views"},
           "val_codes": {k_: v for k_, v in vrec.items() if k_ != "views"},
           "val_decode": {k_: v for k_, v in vdec.items() if k_ != "views"},
           "g4_counted": "M0-G4 as amended at 12:39 (approved by the flagship-2 orchestrator; plan §5); the plan's 98% "
                         "bar sits in g4_detail as the plan's miscalibrated bar",
           "gates": gates, "gates_pass": all(g["status"] == "PASS" for g in gates),
           "g4_detail": extra["g4"],
           "train": public({k_: v for k_, v in mt.items() if k_ not in ("C", "C_gain", "AP", "disagreement_share",
                                                                         "disagreement_share_all_pixels",
                                                                         "C_scored_classes")}),
           "val": public(mvv), "val_on_stored_maps": {k_: public(mv_stored)[k_] for k_ in ("m1", "b8", "v8", "G", "z",
                                                                                           "C_rare", "C_other")},
           "rule_read": oc, "outcome": oc["outcome"],
           "beside_train_only": {"C": mt["C"], "C_gain": mt["C_gain"], "C_scored_classes": mt["C_scored_classes"],
                                 "AP": mt["AP"], "disagreement_share": mt["disagreement_share"],
                                 "disagreement_share_all_pixels": mt["disagreement_share_all_pixels"],
                                 "C_gain_over_G": mt["C_gain"] / mt["G"] if mt["G"] else None,
                                 "reference_counts": "the vote of the 8 samples over the drawn training patches "
                                                     "(the reward's reference)"},
           "counts_beside": counts_beside, "seconds": time.time() - t0, "fork_commit": commit()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    np.savez_compressed(Path(a.out).with_suffix(".rewards.npz"), R_train=mt["_R"].astype(np.float32),
                        R_val=mvv["_R"].astype(np.float32), views_train=np.asarray(trec["views"]),
                        views_val=np.asarray(vviews), ap_pos=mt["_n_levels"][0], ap_cnt=mt["_n_levels"][1])
    brief = {"outcome": oc["outcome"], "smoke": smoke, "gates_pass": out["gates_pass"],
             "G_train": round(mt["G"], 3), "G_val": round(mvv["G"], 3), "C_rare_train": round(mt["C_rare"], 4),
             "C_rare_val": round(mvv["C_rare"], 4), "z_train": mt["z"], "z_val": mvv["z"]}
    for g in gates:
        print(f"[{g['status']}] {g['check']}: {g['detail']}", flush=True)
    print(json.dumps(brief, indent=1), flush=True)
    return 0 if out["gates_pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--out", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--m0", default="/data/enric/reports/paper_c/rl/m0")
    g.add_argument("--out", required=True)
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--expect-gpu", default="GTX TITAN X")
    c = sub.add_parser("decode")
    c.add_argument("--codes", required=True)
    c.add_argument("--out", required=True)
    r = sub.add_parser("read")
    r.add_argument("--m0", default="/data/enric/reports/paper_c/rl/m0")
    r.add_argument("--train-dec", default="train_dec", help="the train decode's directory under --m0")
    r.add_argument("--out", required=True)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--skip-g4", action="store_true")
    a = ap.parse_args()
    return {"draw": cmd_draw, "generate": cmd_generate, "decode": cmd_decode, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
