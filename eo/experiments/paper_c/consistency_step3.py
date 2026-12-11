#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 3: does a model's own land cover flag the errors of its task maps?

On one input the one model (M1', 85,680 ids) writes a task's map and, in the same interface, the pretraining LULC. Where
the two contradict each other, is the task map wrong more often than the model's own samples of that map already show?
Nothing trains. Val only.

WHAT IS COMPARED (rule fixed before any number; docs/plans/paper_c_consistency.md, Step 3)
  errors    the prediction is the vote of C1.3's 8 stored samples, reduced to a yes/no side (SIDES); an error is a
            labelled pixel whose true side differs.
  own       a logistic regression on the task's own 16 samples (PASTIS-7: 15).
  own+LULC  the same on the 8 stored samples and 8 LULC samples (PASTIS-7: 7, one per date): as many samples.
            Both also see the vote's side and the pixel's distance to the vote's nearest edge (EDGES).
  terms     a signal with a samples against the vote and b for it enters as log((a+.5)/(b+.5)) and (a-b)/(a+b+1), with a
            slope per vote side. The task's samples enter twice, by side and by exact class. Ridge 1e-6 on the mean loss.
  D         AUC(own+LULC) - AUC(own) over pixels: fit on a random half of the units, read on the other, both ways, over
            SPLITS splits. 95% interval: BOOT bootstraps over units, refit, percentiles re-centred on the point value.
  controls  LULC from another unit (must add nothing), the truth with another unit's LULC errors (must pass), the truth
            itself (AUC >= 0.999).

    .venv   python consistency_step3.py gen --set c12_lulc|p7cal_lulc|p7_lulc|ks_lulc|ben_lulc|c12_task|p7_task|ks_task
                --expect-gpu "GTX TITAN X" [--smoke N]
    .venv   python consistency_step3.py same-model            (CPU: this build of the model equals eval_seg.py's)
    a2seg   python consistency_step3.py decode --task c12|p7|p7cal|ks|ben|n6 --expect-gpu "GTX TITAN X"
    a2seg   python consistency_step3.py selftest              (CPU: the comparison on made-up maps, where the answer is known)
    a2seg   python consistency_step3.py calibrate             (CPU: which PASTIS classes LULC calls crops)
    a2seg   python consistency_step3.py gates --task c12|p7|ks   (CPU)
    a2seg   python consistency_step3.py read --task c12|p7|ks    (CPU; refuses unless the task's gates passed)
    a2seg   python consistency_step3.py read-ben              (CPU; descriptive)
GPU work runs on the GTX Titan X under the shared lock. Generation resumes: one npz per chunk, an existing chunk is skipped.
Outputs: OUT/{selection.json, gen/<set>/, dec/<task>/, calibration.json, gates_<task>.json, read_<task>.json}.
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

OUT = Path(os.environ.get("CONSISTENCY_STEP3_OUT", "/data/enric/reports/paper_c/consistency/step3"))
CKPT = Path("/data/enric/runs/pretrain/paper_c/t1m1r_s42_20261208_1943/checkpoint-3067")
MSTART = Path("/data/enric/runs/pretrain/paper_c/base/b10cltrxnct_n6_ext_map_c_ckpt20720")
C13 = Path("/data/enric/reports/paper_c/thread1/c13/dec/t1m1r_s42_20261208_1943/checkpoint-3067")
N6ZS = Path("/data/enric/reports/paper_c/thread1/zeroshot/n6_final/cloudsen12")
GB = Path("/data/enric/data/geobench2")
ARM_CONFIG = "eo_terramesh/arm_b10cltrxnct_vanilla"      # the architecture of N6 and every M arm
SEG_CONFIG = {"c12": "eo_seg/s70j3_c12_b4375", "p7": "eo_seg/s70j_b4375", "ks": "eo_seg/umt_kurosiwo"}
TASK = {"c12": "cloudsen12", "p7": "pastis", "ks": "kurosiwo"}
VOCAB = 85_680
LULC_SLOT = (76_800, 4_375)
SEED = 20261210
N_CAL, N_BEN = 192, 1000
MIN_CAL_PATCHES = 5
K_STORED = 8

#: set -> (kind, samples per prompt, seed offset). c12 / ks / ben: 8 samples of one image; PASTIS: one sample per date.
SETS = {"c12_lulc": ("lulc", 8, 1), "p7cal_lulc": ("lulc", 1, 2), "p7_lulc": ("lulc", 1, 3), "ks_lulc": ("lulc", 8, 4),
        "ben_lulc": ("lulc", 8, 5), "c12_task": ("task", 8, 11), "p7_task": ("task", 7, 12), "ks_task": ("task", 8, 13)}

WATER, TREES, CROPS, BUILT, SNOW, CLOUDS = 1, 2, 4, 5, 7, 8          # LULC's classes
NOVOTE = 255
EDGES = (1, 2, 4, 8, 16, 32)                                          # px to the vote's nearest edge; a 7th bin beyond
SPLITS, BOOT, RIDGE = 10, 1000, 1e-6
BAR, LEAK = 0.02, 0.005


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def dump(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    os.replace(tmp, path)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


# ====================================================================================== the units
def selection() -> dict:
    """The units, drawn once (SEED): one CloudSen12 val tile per location, PASTIS's calibration patches from the
    training folds, every second KuroSiwo val sample, BEN's 1,000 of C1.3's 4,000 val patches. PASTIS val is whole."""
    f = OUT / "selection.json"
    if f.exists():
        return json.loads(f.read_text())
    import pandas as pd
    v = pd.read_parquet(GB / "cloudsen12/tok/views.parquet")
    v = v[v.split == "val"]
    tiles = list(dict.fromkeys(v.sample_id.tolist()))
    by_roi: dict = {}
    for t in tiles:
        by_roi.setdefault(t.split("__")[0], []).append(t)
    rng = np.random.default_rng(SEED)
    pick = [sorted(by_roi[r])[int(rng.integers(len(by_roi[r])))] for r in sorted(by_roi)]
    c12 = [v[v.sample_id == t].view.tolist() for t in pick]
    assert len(pick) == 107 and all(len(x) == 9 for x in c12), "not 107 locations of 9 crops"
    p = pd.read_parquet(GB / "pastis/tok/views.parquet")
    pv = p[p.split == "val"]
    tr = p[(p.split == "train") & (p.k == 0)]
    assert tr.sample_id.is_unique and len(tr) == 1455 and set(zip(tr.y0, tr.x0, tr["size"])) == {(0, 0, 128)}
    cal = np.sort(np.random.default_rng([SEED, 1]).choice(len(tr), N_CAL, replace=False))
    k = pd.read_parquet(GB / "kurosiwo/tok/views.parquet")
    kv = k[k.split == "val"].iloc[::2]
    ben = np.sort(np.random.default_rng([SEED, 2]).choice(4000, N_BEN, replace=False))
    doc = {"seed": SEED, "c12_tiles": pick, "c12_views": c12,
           "p7_ids": pv.sample_id.tolist(), "p7_views": pv.view.tolist(),
           "p7cal_ids": tr.sample_id.values[cal].tolist(), "p7cal_views": tr.view.values[cal].tolist(),
           "ks_ids": kv.sample_id.tolist(), "ks_views": kv.view.tolist(), "ben_index": ben.tolist()}
    dump(f, doc)
    return doc


def derange(n: int) -> np.ndarray:
    """Unit i's "another scene": half the list away. Every unit is another location (CloudSen12) or patch."""
    return (np.arange(n) + n // 2) % n


# ====================================================================================== generation (.venv)
def device(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if getattr(a, "cpu", False):
        return "cpu", "cpu"
    if torch.cuda.device_count() != 1:
        raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=...)")
    gpu = torch.cuda.get_device_name(0)
    if not a.expect_gpu or a.expect_gpu not in gpu:
        raise SystemExit(f"CUDA sees {gpu!r}, expected {a.expect_gpu!r}")
    return "cuda", gpu


def load_model(dev: str):
    import torch
    from eo.finetune.init import strict_load
    from eo.generate import conditional as G
    if int(json.loads((CKPT / "config.json").read_text())["vocab_size"]) != VOCAB:
        raise SystemExit(f"{CKPT} is not an M arm's {VOCAB} ids")
    model, _ = G.build_model(ARM_CONFIG, None, device="cpu", overrides=[f"model_config.vocab_size={VOCAB}"])
    strict_load(model, CKPT)
    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise SystemExit("the model is not fp32")
    return model.to(dev).eval()


def seg_ds(task: str):
    """The task's val dataset with C1.3's layout (record.json: raster map, no shift, every date)."""
    from eo.data import map_vocab as MV, seg_dataset as SD
    name = TASK[task]
    frames = {"c12": "single", "p7": "p7", "ks": "dem_s1x3"}[task]
    return SD.SegDataset(SD.SegSpec(name, MV.COMPACT_ARM, frames, "val", map_layout=MV.COMPACT))


def lulc_prompts(name: str, sel: dict):
    """(n_prompts, f): f(i) is prompt i, [BO_<mod> 196 codes EO_<mod>][BO_LULC], at positions 0..198."""
    import torch
    task = {"c12_lulc": "c12", "p7_lulc": "p7", "p7cal_lulc": "p7", "ks_lulc": "ks", "ben_lulc": "c12"}[name]
    ds = seg_ds(task)
    lulc = ds.V.get_modality("LULC")
    if (int(lulc.codebook_offset), int(lulc.codebook_size)) != LULC_SLOT:
        raise SystemExit("LULC's slot moved")
    bo = torch.tensor([lulc.bo_id], dtype=torch.long)
    if name == "c12_lulc":
        views = np.asarray(sel["c12_views"]).reshape(-1)
        return len(views), lambda i: torch.cat([ds._s2_chunk(int(ds.in_rows[views[i]][0])), bo])
    if name in ("p7_lulc", "p7cal_lulc"):                         # unit-major, then the seven dates in order
        views = np.asarray(sel["p7_views" if name == "p7_lulc" else "p7cal_views"])
        return 7 * len(views), lambda i: torch.cat([ds._s2_chunk(int(ds.in_rows[views[i // 7]][i % 7])), bo])
    if name == "ks_lulc":
        from eo.data import seg_dataset as SD
        post = SD.KS_FRAMES.index("post")
        views = np.asarray(sel["ks_views"])
        return len(views), lambda i: torch.cat([ds._mod_chunk("S1GRD", int(ds.in_rows[views[i]][post])), bo])
    z = np.load(next((C13 / "ben").glob("*/checkpoint-3067/val/S2.npz")))
    rows = z["input_rows"][np.asarray(sel["ben_index"])]
    tok = np.load(GB / "benv2/tok/S2L2A_tok224/tokens.npy", mmap_mode="r")
    s2 = ds.V.get_modality("S2L2A")

    def ben(i):
        body = torch.from_numpy(np.asarray(tok[int(rows[i])]).astype(np.int64)) + s2.codebook_offset
        return torch.cat([torch.tensor([s2.bo_id]), body, torch.tensor([s2.eo_id]), bo])
    return len(rows), ben


def cache_gate(model, ids, pos, slot, sp=None) -> dict:
    """A2's cache check (Z8) at fp32, and its control: the cache fed positions one off must fail it."""
    from eo.eval import seg as SG
    chk = SG.cache_check(model, ids, pos, slot, n_steps=4, step_positions=sp)
    ctl = SG.cache_check(model, ids, pos, slot, n_steps=4, cache_offset=1, step_positions=sp)
    ratio = ctl["max_abs_logit_diff"] / max(chk["max_abs_logit_diff"], 1e-30)
    ok = (chk["within"] or ratio >= 1000.0) and chk["codes_in_slot"] and not ctl["within"]
    print(f"cache check: diff {chk['max_abs_logit_diff']:.2e} (tol {chk['tol']:.2e}), control {ctl['max_abs_logit_diff']:.3f}"
          f": {'pass' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit("cache check failed")
    return {"check": chk, "control": ctl, "control_ratio": ratio}


def cmd_gen(a) -> int:
    import torch
    from eo.eval import seg as SG
    dev, gpu = device(a)
    kind, k, off = SETS[a.set]
    sel = selection()
    out = OUT / ("smoke" if a.smoke else "gen") / a.set
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").exists():
        print(f"{out}: complete already")
        return 0
    model = load_model(dev)
    t0, made = time.time(), 0
    torch.set_grad_enabled(False)

    def leave(done: int, n: int) -> bool:
        if done < n and time.time() - t0 > 60 * a.max_minutes:
            print(f"{now()} {a.set}: leaving the card at {done}/{n}", flush=True)
            return True
        return False
    if kind == "lulc":
        n, prompt = lulc_prompts(a.set, sel)
        n = min(n, a.smoke) if a.smoke else n
        slot = LULC_SLOT
        ids = torch.stack([prompt(i) for i in range(min(8, n))]).to(dev)
        if ids.shape[1] != 199 or int(ids.max()) >= 81_296:
            raise SystemExit("not a 199-token prompt of the base's own ids")
        gate = cache_gate(model, ids, torch.arange(199, device=dev).expand(len(ids), -1), slot)
        per = max(a.batch // k, 1)                                            # prompts a batch, k rows each
        chunk = per * a.batches_per_chunk
        for c0 in range(0, n, chunk):
            f = out / f"chunk_{c0:06d}.npz"
            if f.exists():
                continue
            c1 = min(c0 + chunk, n)
            codes, mass = np.zeros((c1 - c0, k, 196), np.uint16), np.zeros((c1 - c0, k), np.float32)
            for b in range(c0, c1, per):
                e = min(b + per, c1)
                x = torch.stack([prompt(i) for i in range(b, e)]).repeat_interleave(k, 0).to(dev)
                ps = torch.arange(199, device=dev).expand(len(x), -1)
                cd, m = SG.generate(model, x, ps, slot, 196, greedy=False, temperature=1.0,
                                    seed=SEED * 100 + off * 1_000_000_000 + b)
                codes[b - c0:e - c0] = cd.cpu().numpy().reshape(e - b, k, 196).astype(np.uint16)
                mass[b - c0:e - c0] = m.float().cpu().numpy().reshape(e - b, k)
            np.savez(f.with_suffix(".tmp.npz"), first=c0, codes=codes, slot_mass=mass)
            os.replace(f.with_suffix(".tmp.npz"), f)
            made += (c1 - c0) * k
            print(f"{now()} {a.set}: prompts {c1}/{n}, {made / (time.time() - t0):.2f} samples/s, slot mass "
                  f"{mass.mean():.4f}", flush=True)
            if leave(c1, n):
                return 75
    else:
        task = a.set.split("_")[0]
        ds = seg_ds(task)
        views = np.asarray(sel[f"{task}_views"]).reshape(-1)
        if a.smoke:                                                             # never val: the calibration patches
            if task != "p7":
                raise SystemExit("a task smoke runs on PASTIS's training patches (--set p7_task)")
            views = np.asarray(sel["p7cal_views"])[: a.smoke]
        n, slot = len(views), ds.lay.slot(ds.spec.arm)
        pr = [ds.prompt(int(v), "full") for v in views[:4]]
        gate = cache_gate(model, torch.stack([p[0] for p in pr]).to(dev), torch.stack([p[1] for p in pr]).to(dev), slot,
                          ds.step_positions("full").to(dev))
        chunk = a.batch * a.batches_per_chunk
        for c0 in range(0, n, chunk):
            f = out / f"chunk_{c0:06d}.npz"
            if f.exists():
                continue
            vs = [int(v) for v in views[c0:c0 + chunk]]
            g = SG.generate_views(model, ds, vs, "full", k, False, 1.0, SEED + off * 1_000_003 + c0, a.batch, dev)
            np.savez(f.with_suffix(".tmp.npz"), first=c0, codes=g["codes"], slot_mass=g["slot_mass"])
            os.replace(f.with_suffix(".tmp.npz"), f)
            made += len(vs) * k
            print(f"{now()} {a.set}: views {c0 + len(vs)}/{n}, {made / (time.time() - t0):.2f} samples/s, slot mass "
                  f"{g['slot_mass'].mean():.4f}", flush=True)
            if leave(c0 + len(vs), n):
                return 75
    dump(out / "metadata.json", {
        "set": a.set, "kind": kind, "prompts": int(n), "k": k, "checkpoint": str(CKPT),
        "weights_sha256": sha256(CKPT / "model.safetensors"), "precision": "fp32", "temperature": 1.0, "batch": a.batch,
        "device": gpu, "cache_gate": gate, "seconds_this_process": round(time.time() - t0, 1), "samples_this_process": made,
        "finished": now(), "code_sha256": sha256(Path(__file__)), "smoke": int(a.smoke)})
    print(f"{now()} done: {a.set}, {made} samples in {time.time() - t0:.0f} s on {gpu}", flush=True)
    return 0


def cmd_same_model(a) -> int:
    """This script's model and prompts are eval_seg.py's (C1.3's decodes): the two builds give the same logits on two
    val prompts a task, and the dataset's spec equals the config's. Control: prompt 2's logits differ from prompt 1's."""
    import torch
    from eo.data import seg_dataset as SD
    from eo.finetune.init import build_finetuned
    torch.set_grad_enabled(False)
    mine, ok = load_model("cpu"), []
    for t in ("c12", "p7", "ks"):
        other, cfg = build_finetuned(SEG_CONFIG[t], str(CKPT), device="cpu", overrides=[
            f"model_config.vocab_size={VOCAB}", "finetune.regime=full", f"finetune.init_from={MSTART}"])
        spec, ds = SD.spec_from_cfg(cfg, "eval"), seg_ds(t)
        same_spec = spec == ds.spec
        ds2 = SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))
        rec = json.loads((C13 / TASK[t] / "full_k8/record.json").read_text())
        vs = rec["views"][:2]
        a1, a2 = [ds.prompt(v, "full") for v in vs], [ds2.prompt(v, "full") for v in vs]
        same_prompt = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a1, a2))
        ids, pos = torch.stack([x[0] for x in a1]), torch.stack([x[1] for x in a1])
        l1 = mine(input_ids=ids, position_ids=pos, logits_to_keep=1).logits[:, -1]
        l2 = other.float()(input_ids=ids, position_ids=pos, logits_to_keep=1).logits[:, -1]
        d, ctl = float((l1 - l2).abs().max()), float((l1[0] - l1[1]).abs().max())
        good = bool(same_spec and same_prompt and d <= 1e-4 and ctl > 1e-2)
        ok.append(good)
        print(f"[{'PASS' if good else 'FAIL'}] {t}: spec equal {same_spec}, prompts equal {same_prompt}, max |logit diff| "
              f"{d:.2e} (rule 1e-4); control, the other prompt: {ctl:.3f}", flush=True)
        del other
    want = [ln.split()[0] for ln in (CKPT.parent / "SHA256SUMS").read_text().splitlines()
            if ln.endswith("checkpoint-3067/model.safetensors")] if (CKPT.parent / "SHA256SUMS").exists() else []
    got = sha256(CKPT / "model.safetensors")
    ok.append(want == [got])
    print(f"[{'PASS' if ok[-1] else 'FAIL'}] the weights are the ones C1.3 decoded (SHA256SUMS): {got[:12]}", flush=True)
    dump(OUT / "same_model.json", {"pass": all(ok), "weights_sha256": got, "when": now()})
    return 0 if all(ok) else 1


# ====================================================================================== decoding (a2seg)
def load_gen(name: str) -> np.ndarray:
    d = OUT / "gen" / name
    if not (d / "metadata.json").exists():
        raise SystemExit(f"{d} is not complete")
    ch = [np.load(f) for f in sorted(d.glob("chunk_??????.npz"))]
    codes = np.concatenate([c["codes"] for c in ch])
    n = json.loads((d / "metadata.json").read_text())["prompts"]
    assert len(codes) == n and [int(c["first"]) for c in ch] == np.cumsum([0] + [len(c["codes"]) for c in ch])[:-1].tolist()
    return codes


def lulc_probs(codes: np.ndarray, dev: str):
    """Generator of (start, (B, 9, 224, 224) softmax over LULC's classes 1..9) for (N, 196) codes, 16 at a time."""
    import torch
    from terramesh_tok import tokenizers as TK
    tok = TK.build("LULC", device=dev)
    for s in range(0, len(codes), 16):
        g = torch.as_tensor(codes[s:s + 16].astype(np.int64), device=dev).view(-1, 14, 14)
        out = TK.decode(tok, g, seed=0).float()
        if out.shape[1:] != (10, 224, 224):
            raise SystemExit(f"LULC decoder gave {tuple(out.shape)}")
        yield s, torch.softmax(out[:, 1:], 1)


def lulc_maps(codes: np.ndarray, native: int, dev: str) -> np.ndarray:
    """(N, 196) codes -> (N, native, native) classes 1..9, pooled from 224 px as the task's maps are."""
    from eo.maps import decode as D
    out = np.zeros((len(codes), native, native), np.uint8)
    for s, p in lulc_probs(codes, dev):
        p = D.to_native(p, native)
        out[s:s + len(p)] = (p.argmax(1) + 1).cpu().numpy()
    return out


def lulc_tiles(codes: np.ndarray, dev: str) -> np.ndarray:
    """(T, 9, K, 196) codes of a tile's crops -> (T, K, 512, 512) classes: per sample, the softmax averaged where crops
    overlap (eo/maps/tiling, the task maps' stitching)."""
    import torch
    from eo.maps import tiling
    T, C, K, G = codes.shape
    crops = tiling.plan("cloudsen12", 512, "crop224")
    assert C == len(crops) == 9
    out = np.zeros((T, K, 512, 512), np.uint8)
    for t in range(T):
        x = codes[t].transpose(1, 0, 2).reshape(K * C, G)                        # sample-major: 9 crops a map
        p = torch.cat([q for _, q in lulc_probs(x, dev)])
        out[t] = (tiling.stitch(p, crops, 512).argmax(1) + 1).cpu().numpy()
    return out


def task_maps(task: str, codes: np.ndarray, dev: str) -> np.ndarray:
    """(V, K, 196) task codes -> (units, K, H, W) class maps, each sample decoded and stitched by A2's scorer."""
    import torch
    from eo.data import map_vocab as MV
    from eo.maps import decode as D, frozen, harness as H, palette as P
    name, arm = TASK[task], MV.COMPACT_ARM
    t, side, tok, rule = P.TASKS[name], MV.spec(arm)[2], frozen.load(arm, dev), frozen.record(arm)["rule"]
    nc = 9 if task == "c12" else 1
    U, K = len(codes) // nc, codes.shape[1]
    per = 4 if task == "c12" else 64
    out = np.zeros((U, K, t.native, t.native), np.uint8)
    with torch.no_grad():
        for s in range(0, U, per):
            e = min(s + per, U)
            for j in range(K):
                ib = torch.as_tensor(codes[s * nc:e * nc, j].astype(np.int64), device=dev)
                sc = H.class_scores(tok, ib.view(-1, side, side), name, P.arm_palette(arm), "crop224")
                out[s:e, j] = D.apply_rule(sc, t.ignore, rule, tok.output).cpu().numpy().astype(np.uint8)
    return out


def stored_codes(task: str, views) -> np.ndarray:
    d = C13 / TASK[task] / "full_k8"
    rec = json.loads((d / "record.json").read_text())
    if rec["split"] != "val" or rec["k"] != K_STORED or rec["variant"] != "full":
        raise SystemExit(f"{d}: not C1.3's val decode")
    where = {int(v): i for i, v in enumerate(rec["views"])}
    return np.load(d / "codes.npy")[[where[int(v)] for v in views]]


def truth(task: str, sel: dict) -> np.ndarray:
    import pandas as pd
    from eo.eval import seg as SG
    allv = pd.read_parquet(GB / TASK[task] / "tok/views.parquet").set_index("view")
    vdf = allv.loc[np.asarray(sel[f"{task}_views"]).reshape(-1)].reset_index()
    if SG.crop_order_problems(TASK[task], vdf):
        raise SystemExit("crop order")
    labels, s_idx = SG.gt_for_views(TASK[task], vdf)                               # refuses any split but val
    assert (s_idx == np.repeat(np.arange(len(labels)), 9 if task == "c12" else 1)).all()
    return labels


def cmd_decode(a) -> int:
    import torch
    dev, gpu = device(a)
    torch.set_grad_enabled(False)
    sel, t0 = selection(), time.time()
    d = OUT / "dec" / a.task
    if (d / "metadata.json").exists():
        print(f"{d}: complete already")
        return 0
    d.mkdir(parents=True, exist_ok=True)
    src = {}
    if a.task == "n6":                              # gate: this LULC path on N6's stored samples (E1's first 100 tiles)
        ch = [np.load(f) for f in sorted((N6ZS / "gen").glob("chunk_*.npz"))]
        codes = np.concatenate([c["codes"] for c in ch])[:, 0]                                         # (900, 2, 196)
        np.save(d / "views.npy", np.concatenate([c["views"] for c in ch]))
        np.save(d / "lulc_crops.npy", lulc_maps(codes.reshape(-1, 196), 224, dev).reshape(900, 2, 224, 224))
        np.save(d / "lulc.npy", lulc_tiles(codes.reshape(100, 9, 2, 196), dev))
    elif a.task == "p7cal":
        codes = load_gen("p7cal_lulc")
        np.save(d / "lulc.npy", lulc_maps(codes.reshape(-1, 196), 128, dev).reshape(N_CAL, 7, 128, 128))
        m = np.load(GB / "pastis/tok/MAP_b4375_224/tokens.npy", mmap_mode="r")[np.asarray(sel["p7cal_views"])]
        np.save(d / "ceiling.npy", task_maps("p7", np.asarray(m)[:, None], dev)[:, 0])   # the true codes, decoded
        src = {"lulc": "p7cal_lulc"}
    elif a.task == "ben":
        codes = load_gen("ben_lulc")
        maps = lulc_maps(codes.reshape(-1, 196), 224, dev).reshape(len(codes), codes.shape[1], -1)
        np.save(d / "shares.npy", np.stack([(maps == c).mean(-1) for c in range(10)], -1).astype(np.float32))
        src = {"lulc": "ben_lulc"}
    else:
        views = np.asarray(sel[f"{a.task}_views"]).reshape(-1)
        old, new = stored_codes(a.task, views), load_gen(f"{a.task}_task")
        np.save(d / "codes_own.npy", np.concatenate([old, new], 1))                                # stored first
        np.save(d / "own.npy", task_maps(a.task, np.concatenate([old, new], 1), dev))
        lc = load_gen(f"{a.task}_lulc")
        if a.task == "c12":
            lm = lulc_tiles(lc.reshape(len(sel["c12_views"]), 9, 8, 196), dev)
        elif a.task == "p7":
            lm = lulc_maps(lc.reshape(-1, 196), 128, dev).reshape(len(views), 7, 128, 128)
        else:
            lm = lulc_maps(lc.reshape(-1, 196), 224, dev).reshape(len(views), 8, 224, 224)
        np.save(d / "lulc.npy", lm)
        np.save(d / "truth.npy", truth(a.task, sel).astype(np.uint8))
        src = {"lulc": f"{a.task}_lulc", "new": f"{a.task}_task"}
    dump(d / "metadata.json", {"task": a.task, "sources": src, "device": gpu, "seconds": round(time.time() - t0, 1),
                               "finished": now(), "code_sha256": sha256(Path(__file__))})
    print(f"{now()} decoded {a.task} in {time.time() - t0:.0f} s on {gpu}", flush=True)
    return 0


# ====================================================================================== the comparison
def lulc_sides(task: str) -> np.ndarray:
    """LULC class -> its side: 1, 0, or NOVOTE (PASTIS: cloud and snow hide the ground)."""
    s = np.zeros(256, np.uint8)
    s[{"c12": CLOUDS, "p7": CROPS, "ks": WATER}[task]] = 1
    if task == "p7":
        s[[CLOUDS, SNOW]] = NOVOTE
    return s


def task_sides(task: str, alt: bool = False) -> np.ndarray:
    """The task's class -> its side. alt: the beside reading (thin cloud as cloud; meadow on the other side)."""
    s = np.zeros(256, np.uint8)
    if task == "c12":
        s[[1, 2] if alt else [1]] = 1
    elif task == "ks":
        s[[2, 3]] = 1
    else:
        cal = json.loads((OUT / "calibration.json").read_text())
        s[np.asarray(cal["crop_side_classes"], int)] = 1
        if alt:
            s[1] = 1 - s[1]
    return s


def unlabelled(task: str):
    return {"c12": None, "p7": 19, "ks": 0}[task]


def vote_classes(maps: np.ndarray, n: int) -> np.ndarray:
    """(K, H, W) class maps -> the per-pixel majority, ties to the lower class (eo/eval/seg.vote)."""
    return np.stack([(maps == c).sum(0) for c in range(n)]).argmax(0).astype(np.uint8)


def edge_bin(side: np.ndarray) -> np.ndarray:
    """The bin of each pixel's distance (px) to the nearest pixel of the vote's other side."""
    from scipy.ndimage import distance_transform_edt as edt
    if side.min() == side.max():
        return np.full(side.shape, len(EDGES), np.int64)
    d = np.where(side == 1, edt(side == 1), edt(side == 0))
    return np.searchsorted(np.asarray(EDGES, float), d, side="left")


def evidence(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.stack([np.log((a + 0.5) / (b + 0.5)), (a - b) / (a + b + 1.0)], -1)


class Cells:
    """One score's inputs: the pixels counted by unit and by the values the score sees, split by right and wrong.
    fields (in this order): v the vote's side, e the edge bin, n and c the task's samples against the vote by side and by
    class (of K), and la, lb the LULC samples against and for it."""

    def __init__(self, K: int, M: int):
        self.K, self.M = K, M
        self.sizes = (2, len(EDGES) + 1, K + 1, K + 1, M + 1, M + 1)
        self.parts, self.n_units = [], 0

    def add(self, err, v, e, n, c, la=None, lb=None) -> None:
        z = np.zeros_like(v, np.int64)
        f = [np.asarray(x, np.int64) for x in (v, e, n, c, z if la is None else la, z if lb is None else lb)]
        code = np.ravel_multi_index(f, self.sizes) * 2 + np.asarray(err, np.int64)
        u, k = np.unique(code, return_counts=True)
        self.parts.append((u, k))
        self.n_units += 1

    def build(self, edges: bool = True):
        """(right counts, wrong counts): CSR units x cells; X: cells x terms."""
        import scipy.sparse as sp
        cells = np.unique(np.concatenate([u // 2 for u, _ in self.parts]))
        rows = np.concatenate([np.full(len(u), i) for i, (u, _) in enumerate(self.parts)])
        cols = np.searchsorted(cells, np.concatenate([u // 2 for u, _ in self.parts]))
        bad = np.concatenate([u % 2 for u, _ in self.parts]).astype(bool)
        cnt = np.concatenate([k for _, k in self.parts]).astype(float)
        shp = (self.n_units, len(cells))
        m0 = sp.csr_matrix((cnt[~bad], (rows[~bad], cols[~bad])), shape=shp)
        m1 = sp.csr_matrix((cnt[bad], (rows[bad], cols[bad])), shape=shp)
        v, e, n, c, la, lb = np.unravel_index(cells, self.sizes)
        g = v * (len(EDGES) + 1) + e if edges else v
        X = [np.eye(2 * (len(EDGES) + 1) if edges else 2)[g]]
        sig = [evidence(n, self.K - n), evidence(c, self.K - c)] + ([evidence(la, lb)] if self.M else [])
        for s in sig:
            for side in (0, 1):
                X.append(s * (v == side)[:, None])
        return m0, m1, np.concatenate(X, 1)


def fit(X, n0, n1, beta=None, iters: int = 60):
    """Ridge logistic regression on counts, by damped Newton."""
    keep = (n0 + n1) > 0
    X, n0, n1 = X[keep], n0[keep], n1[keep]
    N = n0.sum() + n1.sum()
    w, y = (n0 + n1) / N, n1 / N
    p_ = X.shape[1]
    beta = np.zeros(p_) if beta is None else beta.copy()

    def loss(b):
        eta = X @ b
        return float((w * np.logaddexp(0, eta) - y * eta).sum() + RIDGE * (b @ b))
    cur = loss(beta)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        g = X.T @ (y - w * mu) - 2 * RIDGE * beta
        H = (X.T * (w * mu * (1 - mu))) @ X + 2 * RIDGE * np.eye(p_)
        step, t = np.linalg.solve(H, g), 1.0
        while True:
            new = loss(beta + t * step)
            if new <= cur or t < 1e-6:
                break
            t /= 2
        beta, gain, cur = beta + t * step, cur - new, new
        if gain < 1e-11:
            break
    return beta


def auc(score, n0, n1) -> float:
    """P(a wrong pixel scores above a right one), ties at half, from counts per cell."""
    o = np.argsort(score, kind="stable")
    s, a0, a1 = score[o], n0[o], n1[o]
    i = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    g0, g1 = np.add.reduceat(a0, i), np.add.reduceat(a1, i)
    below = np.cumsum(g0) - g0
    return float((g1 * (below + 0.5 * g0)).sum() / (g0.sum() * g1.sum()))


def left_after_drop(score, n0, n1, q: float = 0.10) -> float:
    """The error rate of what stays after the q most suspect pixels are dropped (the cell on the cut is split evenly)."""
    o = np.argsort(-score, kind="stable")
    a0, a1 = n0[o], n1[o]
    tot = a0 + a1
    cut = q * tot.sum()
    before = np.cumsum(tot) - tot
    frac = np.clip((cut - before) / np.maximum(tot, 1e-12), 0, 1)                         # the share of a cell dropped
    return float((a1 * (1 - frac)).sum() / (tot * (1 - frac)).sum())


def halves(n: int) -> np.ndarray:
    rng = np.random.default_rng([SEED, 3])
    h = np.zeros((SPLITS, n), bool)
    for s in range(SPLITS):
        h[s, rng.permutation(n)[: n // 2]] = True
    return h


def crossfit(model, w, H, start=None, want_left: bool = False):
    """The mean held-out AUC of one score over the 2 x SPLITS reads, with units weighted w."""
    m0, m1, X = model
    out, left = [], []
    for h in H:
        for side in (h, ~h):
            beta = fit(X, (w * side) @ m0, (w * side) @ m1, start)
            r0, r1 = (w * ~side) @ m0, (w * ~side) @ m1
            keep = (r0 + r1) > 0
            s = X[keep] @ beta
            out.append(auc(s, r0[keep], r1[keep]))
            if want_left:
                left.append(left_after_drop(s, r0[keep], r1[keep]))
    return (float(np.mean(out)), float(np.mean(left))) if want_left else float(np.mean(out))


_MODELS: dict = {}


def _boot(job):
    """One bootstrap replicate: every score refit and read on the same resampled units."""
    r, n, names = job
    w = np.bincount(np.random.default_rng([SEED, 4, r]).integers(0, n, n), minlength=n).astype(float)
    H = halves(n)
    return [crossfit(_MODELS[k][0], w, H, _MODELS[k][1]) for k in names]


def compare(models: dict, pairs: dict, boot: int = BOOT, procs: int = 4) -> dict:
    """models: name -> (m0, m1, X). pairs: name -> (a, b), the difference AUC(a) - AUC(b) with its 95% interval."""
    import multiprocessing as mp
    n = next(iter(models.values()))[0].shape[0]
    H, one = halves(n), np.ones(n)
    point, left = {}, {}
    for k, m in models.items():
        start = fit(m[2], one @ m[0], one @ m[1])
        _MODELS[k] = (m, start)
        point[k], left[k] = crossfit(m, one, H, start, want_left=True)
    names = sorted({x for p in pairs.values() for x in p})
    with mp.get_context("fork").Pool(procs) as pool:
        B = np.asarray(pool.map(_boot, [(r, n, names) for r in range(boot)], chunksize=5))
    reps = {k: B[:, i] for i, k in enumerate(names)}
    res = {"auc": point, "error_left_after_dropping_10pct": left, "diff": {}}
    for k, (a, b) in pairs.items():
        d, x = point[a] - point[b], reps[a] - reps[b]
        lo, hi = d + np.percentile(x - x.mean(), [2.5, 97.5])
        res["diff"][k] = {"a": a, "b": b, "D": d, "lo": float(lo), "hi": float(hi), "boot_mean": float(x.mean())}
    _MODELS.clear()
    return res


def kappa(t: np.ndarray) -> float:
    t = t / t.sum()
    pe = (t.sum(0) * t.sum(1)).sum()
    return float((np.trace(t) - pe) / (1 - pe))


def tally(table, i, j) -> None:
    """Add the pixels' (i, j) sides to a 2 x 2 table."""
    table += np.bincount(np.asarray(i, np.int64) * 2 + np.asarray(j, np.int64), minlength=4).reshape(2, 2)


def unit_fields(own, vote, gt_side, lab, ts, K_all):
    """The own-sample fields of one unit's labelled pixels."""
    v = ts[vote]
    sd = ts[own] != v[None]
    cl = own != vote[None]
    return {"v": v[lab], "e": edge_bin(v)[lab], "err": (v != gt_side)[lab],
            "n8": sd[:K_STORED].sum(0)[lab], "c8": cl[:K_STORED].sum(0)[lab],
            "nK": sd[:K_all].sum(0)[lab], "cK": cl[:K_all].sum(0)[lab]}


def run_comparison(own, lulc_s, gt, ts, ignore, n_classes, full: bool, boot: int = BOOT, procs: int = 4) -> dict:
    """own (U, K_all, H, W) class maps, the 8 stored samples first; lulc_s (U, M, H, W) sides (1, 0, NOVOTE); gt classes.
    The scores: own (K_all samples), own8, lulc (8 + M), add (K_all + M), each with the LULC variants the rule names."""
    U, K, M = len(own), own.shape[1], lulc_s.shape[1]
    der = derange(U)
    lulc_s = np.asarray(lulc_s)
    gts = ts[gt]
    valid = np.ones(gt.shape, bool) if ignore is None else gt != ignore

    def planted(u):                                  # the truth, with the LULC errors of another unit copied in
        j = der[u]
        bad = lulc_s[j] != gts[j][None]
        x = np.where(bad, 1 - gts[u][None], gts[u][None]).astype(np.uint8)
        return np.where((lulc_s[j] == NOVOTE) | ~valid[j][None], NOVOTE, x).astype(np.uint8)
    variants = {"real": lambda u: lulc_s[u], "other": lambda u: lulc_s[der[u]], "planted": planted,
                "mirror": lambda u: lulc_s[u][..., ::-1], "truth": lambda u: np.repeat(gts[u][None], M, 0)}
    tab = {"own": Cells(K, 0), "own8": Cells(K_STORED, 0)}
    for k in variants:
        tab[f"lulc_{k}"] = Cells(K_STORED, M)
    for k in ("real", "other", "mirror"):
        tab[f"add_{k}"] = Cells(K, M)
    tabs = {k: np.zeros((2, 2)) for k in ("task_truth", "lulc_truth", "task_lulc", "task_other")}
    ehist = {"real": {}, "other": {}}
    per_unit = []
    for u in range(U):
        lab = valid[u]
        if not lab.any():
            raise SystemExit(f"unit {u} has no labelled pixel")
        vote = vote_classes(own[u][:K_STORED], n_classes)
        f = unit_fields(own[u], vote, gts[u], lab, ts, K)
        tab["own"].add(f["err"], f["v"], f["e"], f["nK"], f["cK"])
        tab["own8"].add(f["err"], f["v"], f["e"], f["n8"], f["c8"])
        v = ts[vote]
        g = gts[u][lab]
        tally(tabs["task_truth"], f["v"], g)
        row = {"error_rate": float(f["err"].mean()), "own_disagreement": float(f["n8"].mean() / K_STORED)}
        for k, fn in variants.items():
            s = fn(u)
            la = ((s != v[None]) & (s != NOVOTE)).sum(0)[lab]
            lb = (s == v[None]).sum(0)[lab]
            tab[f"lulc_{k}"].add(f["err"], f["v"], f["e"], f["n8"], f["c8"], la, lb)
            if f"add_{k}" in tab:
                tab[f"add_{k}"].add(f["err"], f["v"], f["e"], f["nK"], f["cK"], la, lb)
            if k in ("real", "other"):
                some = (la + lb) > 0
                q_against = np.where(some, la / np.maximum(la + lb, 1), 0.0)       # LULC's share against the vote
                p_against = f["n8"] / K_STORED
                en = p_against * (1 - q_against) + (1 - p_against) * q_against     # = the share of pairs that disagree
                key, cnt = np.unique(np.round(en[some] * 1e6).astype(np.int64) * 2 + f["err"][some], return_counts=True)
                for a, b in zip(key.tolist(), cnt.tolist()):
                    ehist[k][a] = ehist[k].get(a, 0) + b
                lv = np.where(la > lb, 1 - f["v"], f["v"])                          # LULC's majority side ...
                lv = np.where(la == lb, 0, lv)                                      # ... a tie is the "no" side
                tally(tabs["task_lulc" if k == "real" else "task_other"], f["v"][some], lv[some])
                if k == "real":
                    tally(tabs["lulc_truth"], lv[some], g[some])
                    row["energy"] = float(en[some].mean()) if some.any() else None
                    row["no_vote_share"] = float(1 - some.mean())
        per_unit.append(row)
    built = {k: t.build() for k, t in tab.items()}
    if full:
        built["own_noedge"], built["lulc_real_noedge"] = tab["own"].build(False), tab["lulc_real"].build(False)
    pairs = {"D": ("lulc_real", "own"), "control_other_scene_added": ("add_other", "own"),
             "control_planted": ("lulc_planted", "own")}
    if full:
        pairs.update({"eight_more_own": ("own", "own8"), "eight_lulc": ("lulc_real", "own8"),
                      "lulc_added_to_all_own": ("add_real", "own"), "mirrored_added_to_all_own": ("add_mirror", "own"),
                      "other_scene_matched": ("lulc_other", "own"), "D_without_edges": ("lulc_real_noedge", "own_noedge")})
    res = compare(built, pairs, boot, procs)
    n0, n1 = (np.asarray(m.sum(0)).ravel() for m in built["own"][:2])
    res.update({"units": U, "own_samples": K, "lulc_samples": M, "pixels": float(n0.sum() + n1.sum()),
                "error_rate": float(n1.sum() / (n0.sum() + n1.sum())),
                "kappa": {k: kappa(t) for k, t in tabs.items()}, "tables": {k: t.tolist() for k, t in tabs.items()},
                "lulc_iou_yes": float(tabs["lulc_truth"][1, 1] / (tabs["lulc_truth"].sum() - tabs["lulc_truth"][0, 0])),
                "task_iou_yes": float(tabs["task_truth"][1, 1] / (tabs["task_truth"].sum() - tabs["task_truth"][0, 0])),
                "per_unit": per_unit})
    res["energy_auc"] = {}
    for k, h in ehist.items():
        val = sorted({x // 2 for x in h})
        res["energy_auc"][k] = auc(np.asarray(val, float), np.asarray([h.get(2 * x, 0) for x in val], float),
                                   np.asarray([h.get(2 * x + 1, 0) for x in val], float))
    return res


def verdict(res: dict) -> dict:
    """The rule (plan, 3.4 and 3.5), applied to one task's comparison."""
    d, o, p = (res["diff"][k] for k in ("D", "control_other_scene_added", "control_planted"))
    leak = o["D"] >= LEAK and o["lo"] > 0
    can = p["D"] >= BAR and p["lo"] > 0
    true_ok = res["auc"]["lulc_truth"] >= 0.999
    if leak or not true_ok:
        out = "NO READ"
    elif d["D"] >= BAR and d["lo"] > 0:
        out = "PASS"
    elif d["hi"] < BAR:
        out = "FAIL" if can else "FAIL, but the planted control cannot pass either: says nothing"
    else:
        out = "UNDECIDED"
    return {"outcome": out, "control_other_scene_ok": not leak, "control_planted_passes": can, "control_truth_ok": true_ok}


# ====================================================================================== self-test, gates, reads
def blobs(rng, n, size, sigma, share):
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(rng.standard_normal((n, size, size)), (0, sigma, sigma), mode="wrap")
    return x > np.quantile(x, 1 - share)


def synthetic(kind: str, U: int = 80, size: int = 64, seed: int = 0):
    """Made-up maps. The task's samples miss blobs of the truth. LULC is `independent` (its own mistakes), `copies` (it
    repeats the task's mistakes, with noise of its own) or `unrelated` (another map altogether)."""
    rng = np.random.default_rng(seed)
    gt = blobs(rng, U, size, 6, 0.3)
    miss = blobs(rng, U, size, 4, 0.12)                                        # where the task is confidently wrong
    own = np.stack([(gt ^ miss) ^ blobs(rng, U, size, 2, 0.06) for _ in range(16)], 1).astype(np.uint8)
    lm = {"independent": lambda: gt ^ lmiss, "copies": lambda: gt ^ miss, "unrelated": lambda: other}[kind]
    lmiss, other = blobs(rng, U, size, 4, 0.15), blobs(rng, U, size, 6, 0.3)
    lulc = np.stack([lm() ^ blobs(rng, U, size, 2, 0.08) for _ in range(8)], 1).astype(np.uint8)
    return own, lulc, gt.astype(np.uint8)


def cmd_selftest(a) -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    ok = []

    def say(good, text):
        ok.append(bool(good))
        print(f"[{'PASS' if good else 'FAIL'}] {text}", flush=True)
    ts = np.zeros(256, np.uint8)
    ts[1] = 1
    for kind, want in (("independent", "PASS"), ("copies", "FAIL"), ("unrelated", "FAIL")):
        own, lulc, gt = synthetic(kind)
        r = run_comparison(own, lulc, gt, ts, None, 2, False, boot=200)
        vd, d = verdict(r), r["diff"]
        say(vd["outcome"].startswith(want) and vd["control_other_scene_ok"] and vd["control_truth_ok"],
            f"LULC {kind}: {vd['outcome']} (want {want}); D {d['D']['D']:+.4f} [{d['D']['lo']:+.4f}, {d['D']['hi']:+.4f}], "
            f"own AUC {r['auc']['own']:.4f}; other scene added {d['control_other_scene_added']['D']:+.4f}; planted "
            f"{d['control_planted']['D']:+.4f}; truth AUC {r['auc']['lulc_truth']:.5f}")
    rng = np.random.default_rng(1)                                             # the AUC and the fit against scikit-learn
    s = rng.integers(0, 12, 20000).astype(float)
    y = rng.random(20000) < 1 / (1 + np.exp(-(s - 6) / 3))
    n0, n1 = np.bincount(s[~y].astype(int), minlength=12).astype(float), np.bincount(s[y].astype(int), minlength=12).astype(float)
    d = abs(auc(np.arange(12.0), n0, n1) - roc_auc_score(y, s))
    say(d < 1e-12, f"the AUC from counts equals scikit-learn's (difference {d:.1e})")
    yb = rng.permutation(y)
    say(abs(roc_auc_score(yb, s) - auc(np.arange(12.0), n0, n1)) > 0.05, "control: shuffled errors give another AUC")
    X = np.stack([np.ones(12), np.arange(12.0) - 6], 1)
    b = fit(X, n0, n1)
    c = LogisticRegression(C=1e10, fit_intercept=False, tol=1e-10, max_iter=1000).fit(
        np.r_[X, X], np.r_[np.zeros(12), np.ones(12)], sample_weight=np.r_[n0, n1]).coef_[0]
    say(np.abs(b - c).max() < 1e-3, f"the fit equals scikit-learn's: {np.round(b, 4)} and {np.round(c, 4)}")
    v = np.zeros((64, 64), np.uint8)
    v[:, 32:] = 1
    e = edge_bin(v)
    say(e[0, 31] == 0 and e[0, 32] == 0 and e[0, 30] == 1 and e[0, 24] == 3 and e[0, 23] == 4 and
        (edge_bin(v * 0) == 6).all(), "the edge bins of a straight edge; a map of one side has none")
    k2 = np.array([[40.0, 10.0], [5.0, 45.0]])
    say(abs(kappa(k2) - 0.7) < 1e-12, "Cohen's kappa on a worked example (0.70)")
    print(f"{sum(ok)} of {len(ok)} pass")
    dump(OUT / "selftest.json", {"pass": all(ok), "checks": len(ok), "when": now(), "code_sha256": sha256(Path(__file__))})
    return 0 if all(ok) else 1


def cmd_calibrate(a) -> int:
    """Plan 3.2, on training patches only: which PASTIS classes LULC calls crops."""
    from eo.maps import palette as P, sets
    sel, d = selection(), OUT / "dec/p7cal"
    labels, ids = sets.load("pastis", "train")
    where = {int(i): n for n, i in enumerate(ids)}
    gt = np.asarray(labels[[where[int(i)] for i in sel["p7cal_ids"]]])
    ceil, lulc = np.load(d / "ceiling.npy"), np.load(d / "lulc.npy")
    lab = gt != 19
    acc = float((ceil == gt)[lab].mean())
    ctl = float((ceil[derange(len(gt))] == gt)[lab].mean())
    if not (acc > 0.9 and ctl < acc - 0.3):
        raise SystemExit(f"the labels do not line up with the tokens: the true codes decode to {acc:.3f} of the labels")
    s = lulc_sides("p7")[lulc]
    yes, no = (s == 1).sum(1), (s == 0).sum(1)
    some, crops = (yes + no) > 0, yes > no                                     # a tie is not crops
    rows, side = [], []
    for c in range(19):
        m = (gt == c) & some
        patches = int(((gt == c).reshape(len(gt), -1).any(1)).sum())
        share = float(crops[m].mean()) if m.any() else None
        by_rule = patches >= MIN_CAL_PATCHES and share is not None
        goes = (share >= 0.5) if by_rule else c != 0
        rows.append({"class": c, "name": P.PASTIS_NAMES[c], "patches": patches, "pixels": int(m.sum()),
                     "lulc_says_crops": share, "crop_side": bool(goes), "by": "share" if by_rule else "too few patches"})
        if goes:
            side.append(c)
        print(f"{c:2d} {P.PASTIS_NAMES[c]:28s} {patches:3d} patches  LULC crops {share if share is None else round(share, 3)}"
              f"  -> {'crops' if goes else 'not crops'}")
    usable = 0 not in side and 2 in side and 3 in side
    per_date = [{"date": j, "no_vote_share": float((s[:, j][lab] == NOVOTE).mean())} for j in range(7)]
    dump(OUT / "calibration.json", {
        "patches": len(gt), "crop_side_classes": side, "usable": usable, "classes": rows, "per_date": per_date,
        "labels_line_up": {"pixel_accuracy_of_the_true_codes": acc, "control_another_patch": ctl}, "when": now(),
        "lulc_class_share": (np.bincount(lulc.ravel(), minlength=10) / lulc.size).tolist()})
    print(f"labels line up: {acc:.3f} (another patch: {ctl:.3f}); usable relation on PASTIS: {usable}; crop side: {side}")
    return 0


def confusion(pred, gt, n, ignore):
    out = np.zeros((len(gt), n, n), np.int64)
    for i in range(len(gt)):
        m = np.ones(gt[i].shape, bool) if ignore is None else gt[i] != ignore
        out[i] = np.bincount(gt[i][m].astype(np.int64) * n + pred[i][m], minlength=n * n).reshape(n, n)
    return out


def load_task(task: str):
    d = OUT / "dec" / task
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("own", "lulc", "truth", "codes_own")}


N_CLASSES = {"c12": 4, "p7": 20, "ks": 4}


def cmd_gates(a) -> int:
    t, sel, ok = a.task, selection(), []

    def say(good, text):
        ok.append({"pass": bool(good), "text": text})
        print(f"[{'PASS' if good else 'FAIL'}] {text}", flush=True)
    x = load_task(t)
    n, ign = N_CLASSES[t], {"c12": None, "p7": 19, "ks": None}[t]
    own, gt = x["own"], np.asarray(x["truth"])
    U, K = own.shape[:2]
    votes = np.stack([vote_classes(own[u][:K_STORED], n) for u in range(U)])
    rec = json.loads((C13 / TASK[t] / "full_k8/record.json").read_text())
    cms = np.load(C13 / TASK[t] / "full_k8/per_patch_cm.npy")
    nc = 9 if t == "c12" else 1
    first = {int(v): i // nc for i, v in enumerate(rec["views"])}
    take = [first[int(np.atleast_1d(v)[0])] for v in sel[f"{t}_views"]]
    mine, want = confusion(votes, gt, n, ign), cms[take]
    off = int(np.abs(mine - want).sum()) // 2
    say(off == 0, f"the stored codes give C1.3's confusion matrices: {off} pixels differ of {int(want.sum())}")
    roll = int(np.abs(confusion(votes[derange(U)], gt, n, ign) - want).sum()) // 2
    say(roll > 0.01 * want.sum(), f"control: another unit's maps differ on {roll} pixels")
    if t == "c12":
        from eo.experiments.paper_c import thread1_zeroshot as Z
        nd = OUT / "dec/n6"
        crops, views = np.load(nd / "lulc_crops.npy")[:, None], np.load(nd / "views.npy")
        meta = {"checkpoint": "N6 final", "vocab_size": 81_296, "weights_sha256": None, "frames": ["single"]}
        codes = np.zeros((900, 1, 2, 196), np.uint16)
        got = Z.score_codes("cloudsen12", views, codes, meta, "cpu", "cpu", False, s42=False, lulc=crops)["zero_shot_K"]
        ref = json.loads((N6ZS / "read.json").read_text())["zero_shot_K"]
        d = abs(got["headline_iou"] - ref["headline_iou"])
        say(d <= 1e-3, f"this LULC path on N6's stored samples: thick-cloud IoU {got['headline_iou']:.4f}, stored "
                       f"{ref['headline_iou']:.4f}")
        bad = Z.score_codes("cloudsen12", views, codes, meta, "cpu", "cpu", False, s42=False,
                            lulc=np.roll(crops.reshape(100, 9, 1, 2, 224, 224), 1, 1).reshape(crops.shape))["zero_shot_K"]
        say(abs(bad["headline_iou"] - ref["headline_iou"]) > 1e-2, f"control: the crops one place off: {bad['headline_iou']:.4f}")
    valid = np.ones(gt.shape, bool) if unlabelled(t) is None else gt != unlabelled(t)
    acc = np.array([[float((own[u][k] == gt[u])[valid[u]].mean()) for k in range(K)] for u in range(U)])
    d = acc[:, K_STORED:].mean(1) - acc[:, :K_STORED].mean(1)
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(U))
    say(abs(m) <= 2 * se, f"new and stored samples are equally accurate: {acc[:, K_STORED:].mean():.4f} and "
                          f"{acc[:, :K_STORED].mean():.4f}, difference {m:+.4f} (2 SE {2 * se:.4f})")
    der = derange(U)
    bad = np.array([np.mean([float((own[der[u]][k] == gt[u])[valid[u]].mean()) for k in range(K_STORED, K)]) for u in range(U)])
    db = bad - acc[:, :K_STORED].mean(1)
    say(abs(db.mean()) > 2 * db.std(ddof=1) / np.sqrt(U), f"control: another unit's new samples: {bad.mean():.4f}")
    c = np.asarray(x["codes_own"])                                             # (V, K, 196)

    def same(i, j):
        return float((c[:, i] == c[:, j]).all(-1).mean())
    cross = np.mean([same(i, j) for i in range(K_STORED) for j in range(K_STORED, K)])
    within = np.mean([same(i, j) for i in range(K_STORED) for j in range(i)])
    say(cross <= within + 0.02, f"new samples repeat a stored one as often as stored ones repeat each other: {cross:.4f} "
                                f"and {within:.4f} (one-class maps repeat)")
    say(same(0, 0) > within + 0.02, "control: a sample against itself repeats always")
    for f in ("selftest.json", "same_model.json"):
        say((OUT / f).exists() and json.loads((OUT / f).read_text())["pass"], f"{f} passed")
    good = all(o["pass"] for o in ok)
    dump(OUT / f"gates_{t}.json", {"pass": good, "checks": ok, "when": now(), "code_sha256": sha256(Path(__file__))})
    print(f"{sum(o['pass'] for o in ok)} of {len(ok)} pass")
    return 0 if good else 1


def cmd_read(a) -> int:
    t = a.task
    g = OUT / f"gates_{t}.json"
    if not g.exists() or not json.loads(g.read_text())["pass"]:
        raise SystemExit(f"{t}: its gates have not passed; nothing is read")
    x, t0 = load_task(t), time.time()
    ls, gt, own = lulc_sides(t)[np.asarray(x["lulc"])], np.asarray(x["truth"]), np.asarray(x["own"])
    res = run_comparison(own, ls, gt, task_sides(t), unlabelled(t), N_CLASSES[t], True)
    res["verdict"] = verdict(res)
    if t == "p7" and not json.loads((OUT / "calibration.json").read_text())["usable"]:
        res["verdict"]["outcome"] = "FAIL: LULC carries no usable relation on PASTIS's inputs (calibration)"
    if t in ("c12", "p7"):
        alt = run_comparison(own, ls, gt, task_sides(t, True), unlabelled(t), N_CLASSES[t], False)
        alt.pop("per_unit")
        res["other_reading"] = alt
    from scipy.stats import spearmanr
    u = [r for r in res["per_unit"] if r.get("energy") is not None]
    err = [r["error_rate"] for r in u]
    res["unit_spearman_with_error_rate"] = {"energy": float(spearmanr([r["energy"] for r in u], err)[0]),
                                            "own_disagreement": float(spearmanr([r["own_disagreement"] for r in u], err)[0])}
    res.update({"task": TASK[t], "seconds": round(time.time() - t0, 1), "when": now(), "code_sha256": sha256(Path(__file__)),
                "bar": BAR, "splits": SPLITS, "boot": BOOT, "seed": SEED})
    dump(OUT / f"read_{t}.json", res)
    print(f"{TASK[t]}: {res['units']} units, error rate {res['error_rate']:.4f}")
    for k, v in res["auc"].items():
        print(f"  AUC {k:18s} {v:.4f}")
    for k, v in res["diff"].items():
        print(f"  {k:28s} {v['D']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    print(f"  kappa {({k: round(v, 3) for k, v in res['kappa'].items()})}")
    print(f"  {res['verdict']}")
    return 0


BEN_PAIRS = {"water": (("Inland waters", "Marine waters"), WATER), "arable land": (("Arable land",), CROPS),
             "forest": (("Broad-leaved forest", "Coniferous forest", "Mixed forest"), TREES),
             "urban fabric": (("Urban fabric",), BUILT)}                       # names of eo/ben/labels.NEW_LABELS


def cmd_read_ben(a) -> int:
    """Descriptive: a label group's error (the stored label probability at 0.5 against the truth), flagged by that
    probability alone and with LULC's share of the patch beside it. Labels, not pixels: one row a patch."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from eo.ben.labels import NEW_LABELS
    sel = np.asarray(selection()["ben_index"])
    z = np.load(next((C13 / "ben").glob("*/checkpoint-3067/val/S2.npz")))
    sh = np.load(OUT / "dec/ben/shares.npy").mean(1)                                          # (patches, 10)
    H, out = halves(len(sel)), {}
    for name, (names, cls) in BEN_PAIRS.items():
        labels = [NEW_LABELS.index(x) for x in names]
        p = np.clip(z["marginal"][sel][:, labels].max(1).astype(float), 1e-4, 1 - 1e-4)
        y, v = z["truth"][sel][:, labels].any(1), p >= 0.5
        err, f = y != v, sh[:, cls].astype(float)
        lp, lf = np.log(p / (1 - p)), np.log((f + 0.002) / (1 - f + 0.002))

        def scores(x2):
            own = np.stack([v, lp * v, lp * ~v], 1).astype(float)
            both = np.concatenate([own, np.stack([x2 * v, x2 * ~v], 1)], 1)
            r = []
            for h in H:
                for s in (h, ~h):
                    r.append([roc_auc_score(err[~s], LogisticRegression(C=1e3, max_iter=2000).fit(X[s], err[s])
                                            .decision_function(X[~s])) for X in (own, both)])
            return np.mean(r, 0)
        real, other = scores(lf), scores(lf[derange(len(sel))])
        out[name] = {"present": float(y.mean()), "error_rate": float(err.mean()), "errors": int(err.sum()),
                     "lulc_share_auc_for_presence": float(roc_auc_score(y, f)), "own_auc_for_presence": float(roc_auc_score(y, p)),
                     "auc_own": real[0], "auc_own_lulc": real[1], "D": real[1] - real[0], "D_other_patch": other[1] - other[0]}
        print(name, {k: round(float(x), 4) for k, x in out[name].items()})
    dump(OUT / "read_ben.json", {"labels": out, "patches": len(sel), "when": now(), "pairs": BEN_PAIRS})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--set", required=True, choices=tuple(SETS))
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--batches-per-chunk", type=int, default=4)
    g.add_argument("--smoke", type=int, default=0, help="the first N prompts, written under smoke/")
    g.add_argument("--max-minutes", type=float, default=1e9, help="leave the card after this long (exit 75: more to do)")
    d = sub.add_parser("decode")
    d.add_argument("--task", required=True, choices=("c12", "p7", "p7cal", "ks", "ben", "n6"))
    for p in (g, d):
        p.add_argument("--expect-gpu", default=None)
    for name in ("gates", "read"):
        sub.add_parser(name).add_argument("--task", required=True, choices=tuple(TASK))
    for name in ("select", "same-model", "selftest", "calibrate", "read-ben"):
        sub.add_parser(name)
    a = ap.parse_args()
    if a.cmd == "select":
        s = selection()
        print({k: (len(v) if isinstance(v, list) else v) for k, v in s.items()})
        return 0
    return {"gen": cmd_gen, "decode": cmd_decode, "same-model": cmd_same_model, "selftest": cmd_selftest,
            "calibrate": cmd_calibrate, "gates": cmd_gates, "read": cmd_read, "read-ben": cmd_read_ben}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
