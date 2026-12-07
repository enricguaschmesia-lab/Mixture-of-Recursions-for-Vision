#!/usr/bin/env python
"""Paper C Thread 1: the zero-shot reads (descriptive), E1's recipe on N6 final and the M arms.

docs/plans/paper_c_thread1.md, "Reads": E1's recipe generates LULC from a task's inputs and reads LULC's classes as the
task's. It is read on CloudSen12 and KuroSiwo for N6 final and M0, and on KuroSiwo for M1-K (C1.2), and it is the 0%
point of KuroSiwo's label curve (C1.4). Ported from A2's E1 (meeting of 25 Nov; /data/enric/reports/a2_seg/
meeting_2026-11-25/training/scripts/m3_e1_{gen,score}.py, left as recorded). E1's rule is kept; new are the model (any
checkpoint of N6's architecture, at 81,296 or 85,680 ids), the beside row (S seed 42 on N6's base instead of R0) and
KuroSiwo's frames and classes.

THE READ RULE
  model     a checkpoint of N6's arm (eo_terramesh/arm_b10cltrxnct_vanilla) at its own table size (config.json): 81,296
            ids (N6 final) or 85,680 (an M arm), loaded strictly. fp32, TF32 off. LULC's rows are the base's own
            (76,800 + 0..4,374); the map and BEN rows play no part.
  prompt    [BO_<mod> s1..s196 EO_<mod>][BO_LULC] at positions 0..198 (A2 Step 4.3's chain prompt, E1's). Every id is
            below 81,296, so a prompt is the same on both tables.
  sampling  196 codes, multinomial over LULC's slot, T 1.0, K = 2 samples a prompt (the prompt repeated in the batch);
            a batch's generator is seeded SEED + its first view's index (+ FRAME_SEED[frame], KuroSiwo).
  checks    A2's cache check on the first 8 prompts (Z8's fp32 rule, or Step 4.1's 1,000x rule) and its control (the
            cache one position off) must fail it.
  decode    (score, `a2seg`) TerraMind's LULC decoder (eo/terramesh_tok/tokenizers, the ViT; no diffusion), argmax over
            LULC's classes 1..9 (no data never predicted).
  CloudSen12  E1 unchanged: val, the first 100 tiles in view order (900 views, each tile's 3 x 3 crops at stride 144,
            k = 0), S2L2A prompts. Clouds (8) -> thick cloud (1), every other class -> clear (0); one-hot votes summed
            over the crops covering a pixel and the K samples, ties to clear; 512-px tiles. Headline: thick-cloud IoU
            and 4-class mIoU (GEO-Bench-2's read, nothing ignored) on the pooled confusion. Beside: any-cloud IoU, clear
            IoU, the first sample alone, and S seed 42 on the same tiles (its stored per-tile confusions).
  KuroSiwo  Proposed by `c10-code` and fixed by the Thread 1 session on 6 Dec, 18:00, before any M arm had a number
            (KS_RULE_FIXED). Val, all 1,000 views (k = 0). LULC is generated from the post-event S1GRD block and,
            separately, from the pre-event block seg_dataset names pre_2 (KS_FRAMES). Which pre-event frame lies nearer
            the event is not established: GEO-Bench-2's TACO gives every frame the flood date as its stac:time_start.
            Water is LULC's class 1 alone; Flooded vegetation (3) does not count. Per sample k: water in post's LULC
            and not in pre_2's -> Flood (3); water in both -> Permanent Water (2); else No Water (1); No Data (0) is
            never predicted. Votes over the K samples,
            ties to No Water. Headline: Flood IoU and 4-class mIoU (GEO-Bench-2's read: all four classes, nothing
            ignored; a class with neither target nor prediction pixels weighs 0, as in eo/maps/scoring.py) on the
            pooled confusion. Beside: water IoU (Permanent Water or Flood, predicted against true),
            post alone (every post water pixel read as Flood), the first sample alone, and S seed 42 on the same views.
  control   another scene: each tile's (view's) prediction scored against tile (i + n/2) mod n's labels. If the
            headline IoU is not clearly above it, the prediction does not depend on the input and nothing is read.

    .venv:  python eo/experiments/paper_c/thread1_zeroshot.py gen --task cloudsen12|kurosiwo --checkpoint DIR
                --label NAME (--expect-gpu "GTX TITAN X" | --cpu --smoke N [--n-tokens 4])
    a2seg:  python eo/experiments/paper_c/thread1_zeroshot.py score --task ... --label NAME (--expect-gpu ... | --cpu)
                [--smoke]
GPU: the GTX Titan X under the shared lock (flock /data/enric/reports/temporal/step9/.titanx.lock), as E1's 8-10
GPU-minutes for CloudSen12; KuroSiwo's two frames over 1,000 views are about 2.2x that. Resumable: one npz per chunk of
views; a chunk that exists is skipped. Outputs: OUT/<label>/<task>/{gen,smoke}/ and read.json (read_smoke.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "eo"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/thread1/zeroshot")
ARM_CONFIG = "eo_terramesh/arm_b10cltrxnct_vanilla"          # N6's arm: the architecture of N6 and every M arm
TABLES = (81_296, 85_680)
SEED = 20261125                                              # E1's
FRAME_SEED = {"single": 0, "post": 0, "pre_2": 1_000_003}    # KuroSiwo's two frames draw apart
FRAMES = {"cloudsen12": ("single",), "kurosiwo": ("post", "pre_2")}
KS_FRAME_INDEX = {"dem": 0, "pre_1": 1, "pre_2": 2, "post": 3}  # seg_dataset.KS_FRAMES' order
RATIO_RULE = 1000.0
LULC_SLOT = (76_800, 4_375)
LULC_WATER, LULC_CLOUDS = 1, 8
KS_RULE_FIXED = True                                         # fixed by the Thread 1 session, 6 Dec 18:00
S42 = {"cloudsen12": "t1msc12_s42", "kurosiwo": "t1msks_s42"}   # S seed 42 on N6's base (read_ms.py's runs)
NC4 = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _device(a) -> tuple:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if a.cpu:
        return "cpu", "cpu"
    if torch.cuda.device_count() != 1:
        raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=...)")
    gpu = torch.cuda.get_device_name(0)
    if not a.expect_gpu or a.expect_gpu not in gpu:
        raise SystemExit(f"CUDA sees {gpu!r}, expected {a.expect_gpu!r}")
    return "cuda", gpu


def views_for(task: str, ds) -> np.ndarray:
    """The read's views: CloudSen12's first 100 tiles (900 views, in the stitching plan's order), KuroSiwo's 1,000."""
    from eo.eval import seg as SG
    views = ds.views.reset_index(drop=True)
    assert set(views.split) == {"val"}, "not val"
    if task == "cloudsen12":
        tiles = list(dict.fromkeys(views.sample_id.tolist()))[:100]
        sel = views[views.sample_id.isin(set(tiles))]
        assert len(sel) == 900 and (sel.groupby("sample_id").size() == 9).all(), "not 9 crops a tile"
    else:
        sel = views
        assert len(sel) == 1000 and set(sel.k) == {0}, "not KuroSiwo's 1,000 val views at k = 0"
    assert not SG.crop_order_problems(task, sel), "crops not in the stitching plan's order"
    return sel.view.values.astype(np.int64)


def prompt_fn(task: str, ds):
    from eo.data import seg_dataset as SD
    lulc = ds.V.get_modality("LULC")
    bo = torch.tensor([lulc.bo_id], dtype=torch.long)

    def prompt(view: int, frame: str) -> torch.Tensor:
        rows = ds.in_rows[view]
        if task == "cloudsen12":
            chunk = ds._s2_chunk(int(rows[0]))
        else:
            assert SD.KS_FRAMES[KS_FRAME_INDEX[frame]] == frame
            chunk = ds._mod_chunk("S1GRD", int(rows[KS_FRAME_INDEX[frame]]))
        return torch.cat([chunk, bo])
    return prompt


def cmd_gen(a) -> int:
    dev, gpu = _device(a)
    if dev == "cpu" and not a.smoke:
        raise SystemExit("the CPU is for a smoke only (--smoke N)")
    if a.n_tokens != 196 and not a.smoke:
        raise SystemExit("--n-tokens is for a smoke only")
    from eo.data import map_vocab as MV, seg_dataset as SD
    from eo.eval import seg as SG
    from eo.finetune.init import strict_load
    from eo.generate import conditional as G

    ck = Path(a.checkpoint)
    V = int(json.loads((ck / "config.json").read_text())["vocab_size"])
    if V not in TABLES:
        raise SystemExit(f"{ck} has {V} ids, not N6's 81,296 or an M arm's 85,680")
    model, _ = G.build_model(ARM_CONFIG, None, device="cpu", overrides=[f"model_config.vocab_size={V}"])
    load = strict_load(model, ck)
    model.to(dev).eval()
    wfile = next(f for f in (ck / "model.safetensors", ck / "pytorch_model.bin") if f.exists())
    ds = SD.SegDataset(SD.SegSpec(a.task, MV.COMPACT_ARM, SD.FRAMES[a.task][0], "val", map_layout=MV.COMPACT))
    vs = views_for(a.task, ds)
    if a.smoke:
        vs = vs[: a.smoke]
    info = ds.V.get_modality("LULC")
    slot = (int(info.codebook_offset), int(info.codebook_size))
    if slot != LULC_SLOT:
        raise SystemExit(f"LULC's slot is {slot}, not {LULC_SLOT}")
    prompt = prompt_fn(a.task, ds)
    frames = FRAMES[a.task]
    out = OUT / a.label / a.task / ("smoke" if a.smoke else "gen")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        ids = torch.stack([prompt(int(v), frames[0]) for v in vs[:8]]).to(dev)
        if int(ids.max()) >= TABLES[0]:
            raise SystemExit("a prompt id at or above 81,296: not the base's own ids")
        pos = torch.arange(ids.shape[1], device=dev).expand(len(ids), -1)
        chk = SG.cache_check(model, ids, pos, slot, n_steps=4)
        ctl = SG.cache_check(model, ids, pos, slot, n_steps=4, cache_offset=1)
        ratio = ctl["max_abs_logit_diff"] / max(chk["max_abs_logit_diff"], 1e-30)
        ok = (chk["within"] or ratio >= RATIO_RULE) and chk["codes_in_slot"] and not ctl["within"]
        cache = {"check": chk, "control": ctl, "control_ratio": ratio, "by": "z8" if chk["within"] else "ratio_1000",
                 "pass": bool(ok)}
        print(f"cache check: {chk['max_ulp_diff']:.1f} fp32 steps (tol {chk['tol']:.2e}); control "
              f"{ctl['max_abs_logit_diff']:.3f}; ratio {ratio:.3g}; {'pass' if ok else 'FAIL'}", flush=True)
        if not ok:
            raise SystemExit("cache check failed")
        for c0 in range(0, len(vs), a.chunk_views):
            f = out / f"chunk_{c0:04d}.npz"
            if f.exists():
                continue
            cv = vs[c0:c0 + a.chunk_views]
            codes = np.zeros((len(cv), len(frames), a.k, 196), np.uint16)
            mass = np.zeros((len(cv), len(frames), a.k), np.float32)
            for b in range(0, len(cv), a.views_per_batch):
                bv = cv[b:b + a.views_per_batch]
                for j, fr in enumerate(frames):
                    p = torch.stack([prompt(int(v), fr) for v in bv])                # (n, 199)
                    if p.shape[1] != 199 or int(p.max()) >= TABLES[0]:
                        raise SystemExit(f"a prompt of {p.shape[1]} tokens or with an id >= 81,296")
                    x = p.repeat_interleave(a.k, 0).to(dev)                          # view-major, K rows each
                    ps = torch.arange(x.shape[1], device=dev).expand(len(x), -1)
                    cd, m = SG.generate(model, x, ps, slot, a.n_tokens, greedy=False, temperature=1.0,
                                        seed=SEED + FRAME_SEED[fr] + int(bv[0]))
                    cd = cd.cpu().numpy()
                    if a.n_tokens != 196:                                            # smoke: pad to a full grid
                        pad = np.random.default_rng(0).integers(0, slot[1], (cd.shape[0], 196 - a.n_tokens))
                        cd = np.concatenate([cd, pad], 1)
                    if cd.min() < 0 or cd.max() >= slot[1]:
                        raise SystemExit("a code outside LULC's slot")
                    codes[b:b + len(bv), j] = cd.reshape(len(bv), a.k, 196).astype(np.uint16)
                    mass[b:b + len(bv), j] = m.float().cpu().numpy().reshape(len(bv), a.k)
            np.savez(f.with_suffix(".tmp.npz"), views=cv, codes=codes, slot_mass=mass, frames=np.array(frames))
            os.replace(f.with_suffix(".tmp.npz"), f)
            print(f"views {c0 + len(cv)}/{len(vs)}, {time.time() - t0:.0f} s, slot mass {mass.mean():.4f}", flush=True)
    meta = {"what": __doc__.splitlines()[0], "task": a.task, "label": a.label, "checkpoint": str(ck), "vocab_size": V,
            "weights": str(wfile), "weights_sha256": sha256(wfile), "load": load, "arm_config": ARM_CONFIG,
            "views": int(len(vs)), "frames": list(frames), "k": a.k, "n_tokens": a.n_tokens,
            "seed_rule": f"batch generator seeded {SEED} + FRAME_SEED[frame] + its first view's index; "
                         f"{a.views_per_batch} views x K rows a batch", "slot": list(slot), "precision": "fp32",
            "tf32": False, "device": gpu, "cache_check": cache, "seconds": round(time.time() - t0, 1),
            "code_sha256": sha256(Path(__file__))}
    (out / "metadata.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"done: {len(vs)} views x {len(frames)} frames x K {a.k} in {meta['seconds']} s on {gpu}", flush=True)
    return 0


# ------------------------------------------------------------------ scoring (a2seg)

def iou(cm: np.ndarray, c: int) -> float:
    tp = cm[c, c]
    den = cm[c, :].sum() + cm[:, c].sum() - tp
    return float(tp / den) if den > 0 else float("nan")


def iou_set(cm: np.ndarray, cs) -> float:
    """One IoU for a set of classes merged (predicted in the set against true in the set)."""
    cs = list(cs)
    tp = cm[np.ix_(cs, cs)].sum()
    den = cm[cs, :].sum() + cm[:, cs].sum() - tp
    return float(tp / den) if den > 0 else float("nan")


def summary(cm: np.ndarray, task: str) -> dict:
    """cm[true, pred] over the task's 4 classes. mIoU4 is eo/maps/scoring.py's macro mean with nothing ignored: a
    class with neither target nor prediction pixels (IoU nan here) weighs 0, a class predicted but never true scores
    0 and counts."""
    per = [iou(cm, c) for c in range(NC4)]
    scored = [v for v in per if not np.isnan(v)]
    out = {"miou4": float(np.mean(scored)) if scored else float("nan"), "per_class_iou": per,
           "pixel_acc": float(np.trace(cm) / cm.sum()),
           "pred_share": (cm.sum(0) / cm.sum()).tolist(), "true_share": (cm.sum(1) / cm.sum()).tolist()}
    if task == "cloudsen12":
        any_true = cm[1, :] + cm[2, :]                       # true thick or thin
        tp = cm[1, 1] + cm[2, 1]                             # predicted thick where true thick or thin
        den = any_true.sum() + cm[:, 1].sum() - tp
        out.update(headline_iou=per[1], thick_cloud_iou=per[1],
                   any_cloud_iou=float(tp / den) if den > 0 else float("nan"))
    else:
        out.update(headline_iou=per[3], flood_iou=per[3], water_iou=iou_set(cm, (2, 3)))
    return out


def ks_classes(post_water: np.ndarray, pre_water: np.ndarray) -> np.ndarray:
    """KuroSiwo's rule (fixed 6 Dec, 18:00), per sample: Flood 3 (water in post, not in pre_2), Permanent Water 2
    (both), else No Water 1. Water is LULC's class 1 alone (LULC_WATER)."""
    out = np.ones(post_water.shape, np.uint8)
    out[post_water & pre_water] = 2
    out[post_water & ~pre_water] = 3
    return out


def vote4(preds: np.ndarray, ties_to: int) -> np.ndarray:
    """(V, K, H, W) class maps in 0..3 -> (V, H, W): the per-pixel majority over K; any tie goes to `ties_to`."""
    oh = np.stack([(preds == c).sum(1) for c in range(NC4)], -1)           # (V, H, W, 4)
    top = oh.max(-1, keepdims=True)
    tied = (oh == top).sum(-1) > 1
    out = oh.argmax(-1).astype(np.uint8)
    out[tied] = ties_to
    return out


def cmd_score(a) -> int:
    if a.task == "kurosiwo" and not KS_RULE_FIXED and not a.smoke:
        raise SystemExit("KuroSiwo's rule is proposed, not fixed: the Thread 1 session fixes it (KS_RULE_FIXED) "
                         "before any number is read; --smoke runs the path on a smoke generation only")
    dev, gpu = _device(a)
    base = OUT / a.label / a.task
    src = base / ("smoke" if a.smoke else "gen")
    chunks = sorted(src.glob("chunk_*.npz"))
    if not chunks:
        raise SystemExit(f"no chunks in {src}")
    meta = json.loads((src / "metadata.json").read_text())
    views = np.concatenate([np.load(c)["views"] for c in chunks])
    codes = np.concatenate([np.load(c)["codes"] for c in chunks])                # (V, F, K, 196)
    res = score_codes(a.task, views, codes, meta, dev, gpu, a.smoke)
    outf = base / ("read_smoke.json" if a.smoke else "read.json")
    outf.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", outf)
    return 0


E1 = Path("/data/enric/reports/a2_seg/meeting_2026-11-25/training/e1")


def cmd_check(a) -> int:
    """The port's checks, each with a control that must fail: (1) this scorer on E1's own stored samples gives E1's
    recorded read (control: the K samples' order reversed moves the first-sample read); (2) KuroSiwo's class rule and
    vote on a hand-made case (control: the frames swapped, pre read as post)."""
    dev, gpu = _device(a)
    ok = []
    chunks = sorted((E1 / "gen").glob("chunk_*.npz"))
    views = np.concatenate([np.load(c)["views"] for c in chunks])
    codes = np.concatenate([np.load(c)["codes"] for c in chunks])[:, None]       # (V, 1, K, 196)
    rec = json.loads((E1 / "e1_read.json").read_text())
    meta = {"checkpoint": "E1's map base", "vocab_size": 161_665, "weights_sha256": None, "frames": ["single"]}
    cache = Path("/data/enric/tmp/c10_gates/e1_lulc_decoded.npz")             # a rerun of the check skips the decode
    if cache.exists() and np.array_equal(np.load(cache)["codes"], codes):
        lulc, dec_s = np.load(cache)["lulc"], 0.0
        print(f"E1's samples decoded earlier: {cache}", flush=True)
    else:
        lulc, dec_s = decode_lulc(codes, dev)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, codes=codes, lulc=lulc)
        print(f"decoded E1's {codes.shape[0]} x {codes.shape[2]} samples in {dec_s:.0f} s on {gpu}", flush=True)
    res = score_codes("cloudsen12", views, codes, meta, dev, gpu, False, s42=False, lulc=lulc)
    keys = (("zero_shot_K", "zero_shot_K"), ("zero_shot_first_sample", "zero_shot_first_sample"),
            ("control_another_scene", "control_another_scene"))
    worst = max(abs(res[m][f] - rec[e][g]) for m, e in keys
                for f, g in (("headline_iou", "thick_cloud_iou"), ("miou4", "miou4"), ("any_cloud_iou", "any_cloud_iou")))
    ok.append(worst <= 1e-3)
    print(f"[{'PASS' if ok[-1] else 'FAIL'}] E1 reproduced: this scorer on E1's {len(views)} views x K "
          f"{codes.shape[2]}: thick-cloud IoU {res['zero_shot_K']['headline_iou']:.4f} (E1 "
          f"{rec['zero_shot_K']['thick_cloud_iou']:.4f}), first sample "
          f"{res['zero_shot_first_sample']['headline_iou']:.4f} ({rec['zero_shot_first_sample']['thick_cloud_iou']:.4f}),"
          f" control {res['control_another_scene']['headline_iou']:.4f} "
          f"({rec['control_another_scene']['thick_cloud_iou']:.4f}); max |diff| {worst:.2e} (rule 1e-3; decoded on "
          f"{gpu}, E1 on {rec['decode_device']})", flush=True)
    rev = score_codes("cloudsen12", views, codes[:, :, ::-1], meta, dev, gpu, False, s42=False,
                      lulc=np.ascontiguousarray(lulc[:, :, ::-1]))
    d_first = abs(rev["zero_shot_first_sample"]["headline_iou"] - rec["zero_shot_first_sample"]["thick_cloud_iou"])
    d_all = abs(rev["zero_shot_K"]["headline_iou"] - rec["zero_shot_K"]["thick_cloud_iou"])
    ok.append(d_first > 1e-3 and d_all <= 1e-3)
    print(f"[{'PASS' if ok[-1] else 'FAIL'}] control: the K samples reversed: the first sample moves by {d_first:.4f} "
          f"(> 1e-3), the vote of both stays within {d_all:.2e}", flush=True)
    post = np.array([[[1, 1, 0, 0]]], bool)                                      # (1, 1, 4): one sample, 4 pixels
    pre = np.array([[[1, 0, 1, 0]]], bool)
    got = ks_classes(post, pre)[0, 0].tolist()
    k3 = np.array([[[[3, 3]], [[2, 3]], [[3, 1]]]], np.uint8)                   # (V 1, K 3, H 1, W 2)
    v = vote4(k3, ties_to=1)[0, 0].tolist()
    tie = int(vote4(np.array([[[[3]], [[1]]]], np.uint8), ties_to=1)[0, 0, 0])  # K 2: one Flood, one No Water
    ok.append(got == [2, 3, 1, 1] and v == [3, 3] and tie == 1)
    print(f"[{'PASS' if ok[-1] else 'FAIL'}] KuroSiwo's rule: (post, pre) water (1,1) (1,0) (0,1) (0,0) -> {got} "
          f"(want Permanent Water 2, Flood 3, No Water 1, 1); votes of 3 samples -> {v} (want [3, 3]); a 1-1 tie -> "
          f"{tie} (want No Water 1)", flush=True)
    swapped = ks_classes(pre, post)[0, 0].tolist()
    ok.append(swapped != [2, 3, 1, 1])
    print(f"[{'PASS' if ok[-1] else 'FAIL'}] control: pre read as post -> {swapped}: the rule tells the frames apart",
          flush=True)
    print(f"{sum(ok)} of {len(ok)} pass")
    return 0 if all(ok) else 1


def decode_lulc(codes: np.ndarray, dev: str) -> tuple:
    """(V, F, K, 196) LULC codes -> (V, F, K, 224, 224) LULC classes 1..9 (argmax over 1..9), and the seconds."""
    from terramesh_tok import tokenizers as TK
    V, F, K, _ = codes.shape
    tok = TK.build("LULC", device=dev)
    t0 = time.time()
    lulc = np.zeros((V, F, K, 224, 224), np.uint8)
    with torch.no_grad():
        for j in range(F):
            for k in range(K):
                for s in range(0, V, 16):
                    g = torch.as_tensor(codes[s:s + 16, j, k].astype(np.int64), device=dev).view(-1, 14, 14)
                    out = TK.decode(tok, g, seed=0).float()
                    if out.shape[1:] != (10, 224, 224):
                        raise SystemExit(f"LULC decoder gave {tuple(out.shape)}")
                    lulc[s:s + 16, j, k] = (out[:, 1:].argmax(1) + 1).cpu().numpy().astype(np.uint8)
    return lulc, time.time() - t0


def score_codes(task, views, codes, meta, dev, gpu, smoke, s42=True, lulc=None) -> dict:
    """Decode (V, F, K, 196) LULC codes (or take them decoded, `lulc`) and read them by the task's rule (module
    docstring)."""
    import pandas as pd
    from eo.eval import seg as SG
    from eo.maps import tiling

    class _A:                                                                    # the old body's names
        pass
    a = _A()
    a.task, a.smoke = task, smoke
    V, F, K, _ = codes.shape
    dec_s = 0.0
    if lulc is None:
        lulc, dec_s = decode_lulc(codes, dev)
    hist = np.bincount(lulc.ravel(), minlength=10)
    print(f"decoded {V} x {F} x {K} on {gpu} in {dec_s:.0f} s; LULC class shares "
          f"{np.round(hist / hist.sum(), 4).tolist()}", flush=True)
    allv = pd.read_parquet(f"/data/enric/data/geobench2/{a.task}/tok/views.parquet").set_index("view")
    vdf = allv.loc[views].reset_index()
    assert set(vdf.split) == {"val"}
    assert not SG.crop_order_problems(a.task, vdf), "crop order"
    labels, s_idx = SG.gt_for_views(a.task, vdf)                                  # (T, H, W), view -> sample
    T = len(labels)
    if a.task == "cloudsen12":
        crops = tiling.plan("cloudsen12", 512, "crop224")
        assert len(crops) == 9 and V == 9 * T
        cls = (lulc[:, 0] == LULC_CLOUDS).astype(np.uint8)                         # (V, K, 224, 224): 1 thick, 0 clear

        def stitched(sub):                                                        # (V, K', 224, 224) -> (T, 512, 512)
            x = torch.as_tensor(np.stack([(sub == 0).sum(1), (sub == 1).sum(1)], 1).astype(np.float32))
            out = torch.zeros(T, 2, 512, 512)
            xs = x.view(T, 9, 2, 224, 224)
            for j, (y, xx, c) in enumerate(crops):
                out[:, :, y:y + c, xx:xx + c] += xs[:, j]
            return (out[:, 1] > out[:, 0]).numpy().astype(np.int64)              # ties -> clear
        pred_all, pred_first = stitched(cls), stitched(cls[:, :1])
        beside = {}
    else:
        assert V == T and (s_idx == np.arange(T)).all(), "KuroSiwo: one view a sample, in order"
        water = lulc == LULC_WATER                                                # (V, F, K, H, W)
        per_k = ks_classes(water[:, 0], water[:, 1])                              # (V, K, H, W)
        pred_all = vote4(per_k, ties_to=1).astype(np.int64)
        pred_first = per_k[:, 0].astype(np.int64)
        post_only = np.where(water[:, 0], 3, 1).astype(np.uint8)                  # every post water pixel as Flood
        beside = {"post_alone": vote4(post_only, ties_to=1).astype(np.int64)}

    def confusions(pred, lab_of=None):
        cms = np.zeros((T, NC4, NC4), np.int64)
        for t in range(T):
            lab = labels[t if lab_of is None else lab_of[t]].astype(np.int64)
            cms[t] = np.bincount(lab.ravel() * NC4 + pred[t].ravel(), minlength=NC4 * NC4).reshape(NC4, NC4)
        return cms
    cm_all, cm_first = confusions(pred_all), confusions(pred_first)
    cm_ctl = confusions(pred_all, (np.arange(T) + T // 2) % T)
    res = {"what": f"Thread 1 zero-shot: {a.task} val from LULC generated by {meta['checkpoint']}",
           "rule": "E1's (CloudSen12)" if a.task == "cloudsen12" else
                   f"KuroSiwo's rule of 6 Dec, 18:00 (fixed: {KS_RULE_FIXED})",
           "label": meta.get("label"), "checkpoint": meta["checkpoint"], "vocab_size": meta["vocab_size"],
           "weights_sha256": meta["weights_sha256"], "samples": T, "views": int(V), "frames": meta["frames"],
           "K": int(K), "decode_device": gpu, "decode_seconds": round(dec_s, 1), "smoke": bool(a.smoke),
           "lulc_class_share": (hist / hist.sum()).tolist(), "label_values": np.unique(labels).tolist(),
           "zero_shot_K": summary(cm_all.sum(0), a.task), "zero_shot_first_sample": summary(cm_first.sum(0), a.task),
           "control_another_scene": summary(cm_ctl.sum(0), a.task),
           "per_sample_headline_iou": [summary(c, a.task)["headline_iou"] for c in cm_all]}
    for k, p in beside.items():
        res[k] = summary(confusions(p).sum(0), a.task)
    # S seed 42 on N6's base, on the same samples, from its stored per-sample confusions (when it has been read)
    found = sorted(Path("/data/enric/reports/paper_c/thread1/map_s/gen").glob(f"{S42[a.task]}_*/full_k8"))
    if s42 and found and (found[-1] / "per_patch_cm.npy").exists() and not a.smoke:
        full = allv.reset_index()
        val_s = list(dict.fromkeys(full[full.split == "val"].sample_id.tolist()))
        ours = list(dict.fromkeys(vdf.sample_id.tolist()))
        cm = np.load(found[-1] / "per_patch_cm.npy")
        if cm.shape[0] == len(val_s):
            res["s_seed42_same_samples"] = summary(cm[[val_s.index(t) for t in ours]].sum(0).astype(np.int64), a.task)
            res["s_seed42_source"] = str(found[-1])
    name = "thick-cloud" if a.task == "cloudsen12" else "Flood"
    for k in ("zero_shot_K", "zero_shot_first_sample", "control_another_scene", *beside, "s_seed42_same_samples"):
        if k in res:
            r = res[k]
            print(f"{k:28s} {name} IoU {r['headline_iou']:.4f}  mIoU4 {r['miou4']:.4f}  per class "
                  f"{np.round(r['per_class_iou'], 4).tolist()}  pred shares {np.round(r['pred_share'], 3).tolist()}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--k", type=int, default=2)
    g.add_argument("--views-per-batch", type=int, default=32)
    g.add_argument("--chunk-views", type=int, default=90)
    g.add_argument("--smoke", type=int, default=0, help="only the first N views, written under smoke/")
    g.add_argument("--n-tokens", type=int, default=196, help="smoke only: generate fewer codes, pad with random ones")
    s = sub.add_parser("score")
    s.add_argument("--smoke", action="store_true")
    for p in (g, s):
        p.add_argument("--task", required=True, choices=tuple(FRAMES))
        p.add_argument("--label", required=True, help="the model's name in the output tree, e.g. n6_final, m0_s42")
    c = sub.add_parser("check", help="a2seg: the scorer against E1's record, and KuroSiwo's rule, with controls")
    for p in (g, s, c):
        p.add_argument("--expect-gpu", default=None)
        p.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    return {"gen": cmd_gen, "score": cmd_score, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
