#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 3b: does M1' stay consistent with what it has already written?

NDVI is a fixed function of S2L2A (eo/terramesh_tok/clean.ndvi_from_s2, exactly as TerraMesh computes it). From S1RTC,
M1' writes S2L2A and NDVI in one sequence, in both orders. Is the output it writes second consistent with the one it
wrote first, more than two outputs written from the input alone in separate sequences are? Nothing trains. Val only:
October's 256 held-out rows of the S1RTC -> S2L2A -> NDVI chain (seed 0 of the 4,032 Major TOM rows with S1RTC), on
val_clean. The rule was fixed before any number: OUT/rule_20261211.md.

PATHS (per row; K = 8 samples per row and order, T = 1; M1' checkpoint-3067 at fp32 on the GTX Titan X)
  A        [S1RTC][S2L2A][NDVI]: S2L2A from S1RTC, then NDVI with that S2L2A in context
  B        [S1RTC][NDVI][S2L2A]: the other order
  indep    A's S2L2A with B's NDVI, same row and sample index: each written from S1RTC alone, in separate sequences
  derive   f(A's S2L2A): consistent by construction, read for its accuracy only
  floor    both true token sets, decoded
  chance   A's S2L2A with B's NDVI of another row (half the list away), same sample index
  cross    each sample's first output with the next sample's second output, cyclically, within a row and an order:
           the coupling control

MEASURE  E = the mean over the 224 x 224 crop of |NDVI - f(S2L2A)|, in NDVI units, on the decoded pair. Every set is
decoded as October decoded it (s12_decoded_eval: DiVAE, clamp off, 50 steps, batch 4, seed 0 per batch), each row at
the same batch position in every set. A row's E is the mean over its samples.
R = (E_chain - E_floor) / (E_indep - E_floor), per order. 95% intervals: BOOT bootstraps over rows, the percentiles of
the centred replicates added to the point value (as in Step 3).

RULE (pass or not): in both orders, R <= 0.5 with its interval below 1, and the second-written output's mean err (MSE
in z units^2 against the true raster, October's metric) at most 1.05 x the same output's written first (point value).
Controls: the cross pairing must not meet the first bar, or that order's pass does not count; E_chance - E_indep and
E_indep - E_floor must each have a 95% interval above 0, or there is no reading.

    .venv  python consistency_step3b.py rows                  (CPU: October's rows, re-drawn and checked; smoke rows)
    .venv  python consistency_step3b.py layout                (CPU: the prompts are the replay's own layout)
    mor    python consistency_step3b.py relation              (CPU: NDVI = f(S2L2A) on the true rasters; its control)
    .venv  python consistency_step3b.py selftest              (CPU: the read's indexing and verdicts, known answers)
    .venv  python consistency_step3b.py gen --order A|B --expect-gpu "GTX TITAN X" [--smoke]
    mor    python consistency_step3b.py decode --unit U --expect-gpu "GTX TITAN X"   (U: units below; smoke_<U>)
    .venv  python consistency_step3b.py decode-gate           (CPU: the floor's errors equal October's)
    .venv  python consistency_step3b.py read [--smoke]        (CPU; the full read refuses unless every gate passed)
    .venv  python consistency_step3b.py read-pilot            (CPU: October's A10c and B10c chain, order A, one sample)
Decode units: floor_S2L2A, floor_NDVI, {A,B}_{S2L2A,NDVI}_{0..7}, and the pilot's oct_{a10c,b10c}_{mid,chained,direct}.
GPU work runs on the GTX Titan X under the shared lock, one process per unit; generation resumes by chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "eo"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("CONSISTENCY_STEP3B_OUT", "/data/enric/reports/paper_c/consistency/step3b"))
CKPT = Path("/data/enric/runs/pretrain/paper_c/t1m1r_s42_20261208_1943/checkpoint-3067")
ARM_CONFIG = "eo_terramesh/arm_b10cltrxnct_vanilla"      # the architecture of N6 and every M arm
VOCAB = 85_680
BASE_IDS = 81_296                                        # the temporal nc table: every id the replay writes is below
OCT = Path("/data/enric/reports/chain_S1RTC_S2L2A_NDVI")
OCT_ARMS = ("a10", "b10", "a10c", "b10c")
PILOT_ARMS = ("a10c", "b10c")                            # the val_clean pair; A10 and B10 read the original tokens
VAL = Path(os.environ.get("TERRAMESH_TOK_ROOT", "/data/enric/data/TerraMesh/val"))
VAL_CLEAN = Path("/data/enric/data/TerraMesh/val_clean")
SRC = "S1RTC"
ORDERS = {"A": ("S2L2A", "NDVI"), "B": ("NDVI", "S2L2A")}
ORD = {"A": 1, "B": 2}
K = 8
N_ROWS = 256
SMOKE_ROWS = 8
SEED = 20261211
# M1''s single-date replay (its temporal_data.json: multimodal.*, temporal.single_max_length, seed)
REPLAY = {"active_modalities": ["S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC"], "max_length": 994, "seed": 42}
BOOT = 1000
BAR_R, BAR_R_HI, BAR_MSE = 0.5, 1.0, 1.05
TOL_FLOOR = 1e-3                                         # decode gate: relative difference from October's floor errors
UNITS = ["floor_S2L2A", "floor_NDVI"] + [f"{o}_{m}_{j}" for j in range(K) for o in ORDERS for m in ORDERS[o]]
PILOT_UNITS = [f"oct_{arm}_{c}" for arm in PILOT_ARMS for c in ("mid", "chained", "direct")]
SMOKE_UNITS = ["smoke_floor_S2L2A", "smoke_floor_NDVI"] + [f"smoke_{o}_{m}_0" for o in ORDERS for m in ORDERS[o]]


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


def derange(n: int) -> np.ndarray:
    """Row i's "another row": half the list away (Step 3's rule)."""
    return (np.arange(n) + n // 2) % n


def gate_ok(name: str) -> bool:
    f = OUT / f"{name}.json"
    return f.exists() and bool(json.loads(f.read_text()).get("ok"))


# ====================================================================================== rows and layout (.venv, CPU)
def replay_ds():
    """M1''s single-date replay on val_clean, built as eo/data/temporal_dataset._base builds it."""
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    return TerraMeshTokenDataset(root_dir=str(VAL_CLEAN), split="val", active_modalities=REPLAY["active_modalities"],
                                 max_length=REPLAY["max_length"], modality_order="random", seed=REPLAY["seed"],
                                 shuffle_image_patches=False, rows=None, vocab="nc")


def load_rows(smoke: bool = False) -> np.ndarray:
    doc = json.loads((OUT / "rows.json").read_text())
    if not doc["ok"]:
        raise SystemExit("rows.json did not pass")
    return np.asarray(doc["smoke_rows" if smoke else "rows"], dtype=np.int64)


def cmd_rows(a) -> int:
    """October's rows: equal in all four arms' files, and re-drawn the way s12_chain_any drew them."""
    from eo.data.eval_split import load_eval_rows
    st = {arm: np.load(OCT / arm / "gen_mid.npz")["rows"].astype(np.int64) for arm in OCT_ARMS}
    base = st["a10c"]
    ds = replay_ds()
    held = load_eval_rows(root_dir=str(VAL))
    cand = [int(r) for r in held if all(m in ds.present_modalities(int(r)) for m in (SRC, "S2L2A", "NDVI"))]
    rng = np.random.default_rng([0, zlib.crc32(f"{SRC}|S2L2A|NDVI".encode())])
    redrawn = np.array(sorted(int(r) for r in rng.choice(cand, size=N_ROWS, replace=False)), dtype=np.int64)
    # Smoke rows: val rows OUTSIDE the held-out set (the val-trained arms' training rows), with the three modalities.
    held_set = set(int(r) for r in held)
    smoke = np.array([r for r in range(ds.n_rows) if r not in held_set
                      and all(m in ds.present_modalities(r) for m in (SRC, "S2L2A", "NDVI"))][:SMOKE_ROWS], dtype=np.int64)
    checks = {"arms_agree": all(np.array_equal(base, v) for v in st.values()),
              "n_rows": int(len(base)) == N_ROWS,
              "candidates_4032": len(cand) == 4032,
              "redrawn_equal": bool(np.array_equal(redrawn, base)),
              "smoke_outside_the_held_out_set": not (set(smoke.tolist()) & held_set) and len(smoke) == SMOKE_ROWS}
    ok = all(checks.values())
    dump(OUT / "rows.json", {"ok": ok, "checks": checks, "rows": base.tolist(), "smoke_rows": smoke.tolist(),
                             "n_candidates": len(cand), "made": now(), "code_sha256": sha256(Path(__file__))})
    print(f"rows: {checks} -> {'pass' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def m1_registry():
    """M1''s own id table: the base under the map layout its size names (85,680: the compact layout over nc)."""
    from eo.data import map_vocab as MV
    n = int(json.loads((CKPT / "config.json").read_text())["vocab_size"])
    if n != VOCAB:
        raise SystemExit(f"{CKPT}: vocab_size {n}, expected {VOCAB}")
    return MV.for_total(n).base


def build(ds, row: int, mods) -> dict:
    """A row's sequence in a given modality order, assembled exactly as the replay assembles one."""
    from lm_dataset.sequence_assembly import assemble_sequence
    V = ds._V
    return assemble_sequence(chunks=[ds._load_chunk(m, row) for m in mods],
                             chunk_modality_ids=[V.MODALITY_TO_ID[m] for m in mods],
                             chunk_shufflable=[m in V.IMAGE_MODALITIES for m in mods],
                             max_length=ds.max_length, pad_id=V.PAD_ID,
                             rng=np.random.default_rng(0), shuffle_image_patches=False)


def drawn_order(ds, row: int) -> list:
    """The modality order the replay itself draws for this row (TerraMeshTokenDataset.__getitem__)."""
    rng = ds._get_rng(row)
    ordered = ds.present_modalities(row)
    if len(ordered) > 1:
        perm = rng.permutation(len(ordered))
        ordered = [ordered[i] for i in perm]
    return ordered


def prompt1(ds, row: int, first: str):
    """[BO_S1RTC 196 EO_S1RTC][BO_first]: 199 ids at positions 0..198."""
    import torch
    return torch.cat([ds._load_chunk(SRC, row), torch.tensor([ds._V.get_modality(first).bo_id], dtype=torch.long)])


def prompt2(ds, row: int, first: str, second: str, body1):
    """prompt1, then the first output's 196 ids, EO_first and BO_second: 397 ids at positions 0..396."""
    import torch
    V = ds._V
    tail = torch.tensor([V.get_modality(first).eo_id, V.get_modality(second).bo_id], dtype=torch.long)
    return torch.cat([prompt1(ds, row, first), body1.long(), tail])


def cmd_layout(a) -> int:
    import torch
    ds, M = replay_ds(), m1_registry()
    V = ds._V
    rows = load_rows()
    fields = ("codebook_offset", "codebook_size", "bo_id", "eo_id")
    reg = {m: {f: [int(getattr(V.get_modality(m), f)), int(getattr(M.get_modality(m), f))] for f in fields}
           for m in (SRC, "S2L2A", "NDVI")}
    checks = {"registry_equal": all(x == y for d in reg.values() for x, y in d.values())}

    def same(x, y):
        return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in y)
    # 1. The builder IS the replay's path: 16 rows in the orders the replay draws; reversed, it must differ (control).
    eq, neg = [], []
    for row in rows[:16]:
        assert int(ds.rows[row]) == row
        ref, order = ds[int(row)], drawn_order(ds, int(row))
        eq.append(same(build(ds, int(row), order), ref))
        neg.append(not same(build(ds, int(row), order[::-1]), ref))
    checks["builder_is_the_replay_16"] = all(eq)
    checks["builder_control_reversed_differs_16"] = all(neg)
    # 2. Every prompt is the training layout's prefix, block 1 and block 2, with positions running on.
    bad = {o: [] for o in ORDERS}
    for o, (first, second) in ORDERS.items():
        for row in rows:
            row = int(row)
            seq = build(ds, row, [SRC, first, second])
            ids, pos = seq["input_ids"], seq["position_ids"]
            p1 = prompt1(ds, row, first)
            p2 = prompt2(ds, row, first, second, ds._load_chunk(first, row)[1:-1])
            ok = (len(p1) == 199 and len(p2) == 397 and torch.equal(ids[:199], p1) and torch.equal(ids[:397], p2)
                  and torch.equal(pos[:397 + 196], torch.arange(397 + 196)) and int(p2.max()) < BASE_IDS
                  and int(ids[397 + 196]) == V.get_modality(second).eo_id)
            if not ok:
                bad[o].append(row)
    checks["prompts_are_prefixes"] = not any(bad.values())
    checks["orders_differ"] = all(not torch.equal(prompt1(ds, int(r), "S2L2A"), prompt1(ds, int(r), "NDVI"))
                                  for r in rows)
    ok = all(checks.values())
    dump(OUT / "layout.json", {"ok": ok, "checks": checks, "registry": reg, "bad_rows": bad, "made": now(),
                               "code_sha256": sha256(Path(__file__))})
    print(f"layout: {checks} -> {'pass' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


# ====================================================================================== the relation (mor, CPU)
def dec_module():
    """October's decode path (mor env): s12_decoded_eval's decode() and score(), DiVAE, 50 steps, batch 4, seed 0."""
    p = str(REPO / "eo" / "experiments" / "generation")
    if p not in sys.path:
        sys.path.insert(0, p)
    import s12_decoded_eval as DE
    if (DE.BATCH, DE.SEED, DE.STEPS) != (4, 0, 50) or DE.SETTING["S2L2A"] != "unclamped" or DE.SETTING["NDVI"] != "unclamped":
        raise SystemExit("s12_decoded_eval's settings are not October's")
    return DE


def crop(x: np.ndarray) -> np.ndarray:
    from terramesh_tok import preprocess as P
    return P.center_crop(x[0] if x.ndim == 4 else x)


def cmd_relation(a) -> int:
    DE = dec_module()
    from terramesh_tok import clean as CL
    rows = load_rows()
    s2 = np.stack([crop(x) for x in DE.D.read_rasters("S2L2A", rows, "clean")])            # (N, 12, 224, 224) DN
    nd = np.stack([crop(x) for x in DE.D.read_rasters("NDVI", rows, "clean")])[:, 0]       # (N, 224, 224)
    f = CL.ndvi_from_s2(s2)[:, 0]                                                          # float16, as stored
    if nd.dtype != np.float16:
        print(f"note: the NDVI raster reads as {nd.dtype}", flush=True)
    diff = np.abs(f.astype(np.float64) - nd.astype(np.float64))
    per_row = diff.reshape(len(rows), -1).max(1)
    ctl = np.abs(f[derange(len(rows))].astype(np.float64) - nd.astype(np.float64)).reshape(len(rows), -1).max(1)
    ulp = float(np.spacing(np.float16(1.0)))                                               # 2^-10, the coarsest |NDVI|<=1
    checks = {"equal_to_float16_rounding": bool(per_row.max() <= ulp),
              "control_no_row_matches": bool((ctl > ulp).all()),
              "no_nan": bool(np.isfinite(f).all() and np.isfinite(nd.astype(np.float32)).all())}
    ok = all(checks.values())
    np.save(OUT / "truth_ndvi.npy", nd.astype(np.float32))
    np.save(OUT / "truth_f.npy", f.astype(np.float32))
    dump(OUT / "relation.json", {"ok": ok, "checks": checks, "max_abs_diff": float(per_row.max()),
                                 "rows_exactly_equal": int((per_row == 0).sum()), "control_min_row_max": float(ctl.min()),
                                 "control_mean_abs": float(np.abs(f[derange(len(rows))].astype(np.float64)
                                                                  - nd.astype(np.float64)).mean()),
                                 "ulp": ulp, "made": now(), "code_sha256": sha256(Path(__file__))})
    print(f"relation: max |f(S2) - NDVI| {per_row.max():.3g} ({int((per_row == 0).sum())}/{len(rows)} rows exact); "
          f"control min of row max {ctl.min():.3g}: {checks} -> {'pass' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


# ====================================================================================== generation (.venv, GPU)
def device(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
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


def cache_gate(model, ids, slot) -> dict:
    """A2's cache check (Z8) at fp32, and its control: the cache fed positions one off must fail it."""
    import torch
    from eo.eval import seg as SG
    pos = torch.arange(ids.shape[1], device=ids.device).expand(len(ids), -1)
    chk = SG.cache_check(model, ids, pos, slot, n_steps=4)
    ctl = SG.cache_check(model, ids, pos, slot, n_steps=4, cache_offset=1)
    ratio = ctl["max_abs_logit_diff"] / max(chk["max_abs_logit_diff"], 1e-30)
    ok = (chk["within"] or ratio >= 1000.0) and chk["codes_in_slot"] and not ctl["within"]
    print(f"cache check ({ids.shape[1]} ids): diff {chk['max_abs_logit_diff']:.2e} (tol {chk['tol']:.2e}), control "
          f"{ctl['max_abs_logit_diff']:.3f}: {'pass' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit("cache check failed")
    return {"check": chk, "control": ctl, "control_ratio": ratio}


def gen_seed(order: str, block: int, b: int) -> int:
    return ((SEED * 10 + ORD[order]) * 10 + block) * 1000 + b


def cmd_gen(a) -> int:
    import torch
    from eo.eval import seg as SG
    dev, gpu = device(a)
    o = a.order
    first, second = ORDERS[o]
    rows = load_rows(a.smoke)
    out = OUT / ("smoke" if a.smoke else "") / "gen" / o
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").exists():
        print(f"{out}: complete already")
        return 0
    if not (gate_ok("rows") and gate_ok("layout")):
        raise SystemExit("generation needs rows.json and layout.json to have passed")
    ds = replay_ds()
    V = ds._V
    i1, i2 = V.get_modality(first), V.get_modality(second)
    slot1 = (int(i1.codebook_offset), int(i1.codebook_size))
    slot2 = (int(i2.codebook_offset), int(i2.codebook_size))
    model = load_model(dev)
    torch.set_grad_enabled(False)
    t0, made = time.time(), 0
    g_rows = [int(r) for r in rows[:8]]
    gate = {"block1": cache_gate(model, torch.stack([prompt1(ds, r, first) for r in g_rows]).to(dev), slot1),
            "block2": cache_gate(model, torch.stack([prompt2(ds, r, first, second, ds._load_chunk(first, r)[1:-1])
                                                     for r in g_rows]).to(dev), slot2)}
    per = max(a.batch // K, 1)                                   # rows a batch; each row's K samples side by side
    chunk = per * a.batches_per_chunk
    n = len(rows)
    for c0 in range(0, n, chunk):
        f = out / f"chunk_{c0:04d}.npz"
        if f.exists():
            continue
        c1 = min(c0 + chunk, n)
        codes = {1: np.zeros((c1 - c0, K, 196), np.uint16), 2: np.zeros((c1 - c0, K, 196), np.uint16)}
        mass = {1: np.zeros((c1 - c0, K), np.float32), 2: np.zeros((c1 - c0, K), np.float32)}
        for b in range(c0, c1, per):
            e = min(b + per, c1)
            x = torch.stack([prompt1(ds, int(rows[i]), first) for i in range(b, e)]).repeat_interleave(K, 0).to(dev)
            cd1, m1 = SG.generate(model, x, torch.arange(199, device=dev).expand(len(x), -1), slot1, 196,
                                  greedy=False, temperature=1.0, seed=gen_seed(o, 1, b))
            tail = torch.tensor([i1.eo_id, i2.bo_id], device=dev).expand(len(x), -1)
            x2 = torch.cat([x, cd1 + slot1[0], tail], 1)
            cd2, m2 = SG.generate(model, x2, torch.arange(397, device=dev).expand(len(x2), -1), slot2, 196,
                                  greedy=False, temperature=1.0, seed=gen_seed(o, 2, b))
            for blk, cd, m in ((1, cd1, m1), (2, cd2, m2)):
                codes[blk][b - c0:e - c0] = cd.cpu().numpy().reshape(e - b, K, 196).astype(np.uint16)
                mass[blk][b - c0:e - c0] = m.float().cpu().numpy().reshape(e - b, K)
        np.savez(f.with_suffix(".tmp.npz"), first=c0, rows=rows[c0:c1], codes1=codes[1], codes2=codes[2],
                 mass1=mass[1], mass2=mass[2])
        os.replace(f.with_suffix(".tmp.npz"), f)
        made += (c1 - c0) * K
        print(f"{now()} gen {o}: rows {c1}/{n}, {made / (time.time() - t0):.2f} sequences/s, slot mass "
              f"{mass[1].mean():.4f} / {mass[2].mean():.4f}", flush=True)
        if c1 < n and time.time() - t0 > 60 * a.max_minutes:
            print(f"{now()} gen {o}: leaving the card at {c1}/{n}", flush=True)
            return 75
    dump(out / "metadata.json", {
        "order": o, "blocks": [first, second], "rows": int(n), "k": K, "smoke": bool(a.smoke), "checkpoint": str(CKPT),
        "weights_sha256": sha256(CKPT / "model.safetensors"), "precision": "fp32", "temperature": 1.0,
        "batch": a.batch, "device": gpu, "cache_gate": gate, "seed_rule": "((SEED*10+ORD)*10+block)*1000+first_row",
        "seconds_this_process": round(time.time() - t0, 1), "sequences_this_process": made, "finished": now(),
        "code_sha256": sha256(Path(__file__))})
    print(f"{now()} done: gen {o}, {made} sequences in {time.time() - t0:.0f} s on {gpu}", flush=True)
    return 0


def gen_codes(order: str, block: int, j: int, smoke: bool = False) -> np.ndarray:
    """(N, 196) codes of one order's block, sample j, in the rows' order; refuses an unfinished generation."""
    d = OUT / ("smoke" if smoke else "") / "gen" / order
    if not (d / "metadata.json").exists():
        raise SystemExit(f"{d}: generation not finished")
    parts = [np.load(f) for f in sorted(d.glob("chunk_*.npz")) if not f.name.endswith(".tmp.npz")]
    rows = np.concatenate([p["rows"] for p in parts])
    if not np.array_equal(rows, load_rows(smoke)):
        raise SystemExit(f"{d}: chunks do not cover the rows in order")
    return np.concatenate([p[f"codes{block}"][:, j] for p in parts]).astype(np.int64)


# ====================================================================================== decoding (mor, GPU)
def unit_source(unit: str):
    """-> (modality, smoke, how): how is 'floor', ('gen', order, block, j) or ('oct', path)."""
    smoke = unit.startswith("smoke_")
    u = unit[len("smoke_"):] if smoke else unit
    if u.startswith("floor_"):
        return u[len("floor_"):], smoke, "floor"
    if u.startswith("oct_"):
        _, arm, c = u.split("_")
        if smoke or arm not in PILOT_ARMS or c not in ("mid", "chained", "direct"):
            raise SystemExit(f"unknown unit {unit}")
        return ("S2L2A" if c == "mid" else "NDVI"), False, ("oct", OCT / arm / f"gen_{c}.npz")
    o, m, j = u.split("_")
    if o not in ORDERS or m not in ORDERS[o] or not 0 <= int(j) < K:
        raise SystemExit(f"unknown unit {unit}")
    return m, smoke, ("gen", o, 1 + ORDERS[o].index(m), int(j))


def cmd_decode(a) -> int:
    import torch
    mod, smoke, how = unit_source(a.unit)
    dst = OUT / ("smoke" if smoke else "") / "dec" / f"{a.unit}.npz"
    if dst.exists():
        print(f"{dst}: done already")
        return 0
    if torch.cuda.device_count() != 1 or a.expect_gpu not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {a.expect_gpu!r}")
    DE = dec_module()
    from terramesh_tok import clean as CL, contract as C
    rows = load_rows(smoke)
    if how == "floor":
        grids = DE.D.read_tokens(mod, rows, "clean")
    elif how[0] == "oct":
        z = np.load(how[1])
        if not np.array_equal(z["rows"], rows):
            raise SystemExit(f"{how[1]}: rows differ from ours")
        if not z["valid"].all():
            raise SystemExit(f"{how[1]}: holds codes off the slot")
        grids = np.asarray(z["grids"], dtype=np.int64)
    else:
        grids = gen_codes(how[1], how[2], how[3], smoke)
    grids = np.asarray(grids, dtype=np.int64).reshape(len(rows), C.GRID, C.GRID)
    t0 = time.time()
    tok = DE.TK.build(mod, device=DE.TK.DEVICE)
    sched = DE.CT.scheduler_like(tok, **DE.CT.VARIANTS["noclip"])
    refs = [crop(x).astype(np.float32) for x in DE.D.read_rasters(mod, rows, "clean")]
    t1 = time.time()
    out = DE.decode(tok, mod, grids, sched)                                     # (N, C, 224, 224), z units
    t2 = time.time()
    err, err_ml7, _ = DE.score(mod, out, refs)
    mean = np.array(C.V1_TOK_MEAN[mod], dtype=np.float32)[:, None, None]
    std = np.array(C.V1_TOK_STD[mod], dtype=np.float32)[:, None, None]
    phys = out.numpy() * std + mean
    mp = (CL.ndvi_from_s2(phys)[:, 0] if mod == "S2L2A" else phys[:, 0]).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst.with_suffix(".tmp.npz"), rows=rows, err=err, err_ml7=err_ml7, map=mp,
             unit=a.unit, modality=mod, gpu=torch.cuda.get_device_name(0), seconds_decode=t2 - t1,
             seconds_total=time.time() - t0, code_sha256=sha256(Path(__file__)))
    os.replace(dst.with_suffix(".tmp.npz"), dst)
    print(f"{now()} decoded {a.unit}: {len(rows)} images, {(t2 - t1) / len(rows):.2f} s/image, err {err.mean():.4f} "
          f"(ml7 {err_ml7.mean():.4f}), map mean {mp.mean():.4f}", flush=True)
    return 0


def cmd_decode_gate(a) -> int:
    """Our floor decodes against October's (same tokens, settings, batches and card): equal to TOL_FLOOR. Control: the
    same comparison with October's errors one row along must fail it."""
    rows = load_rows()
    res, checks = {}, {}
    for mod in ("S2L2A", "NDVI"):
        ours = np.load(OUT / "dec" / f"floor_{mod}.npz")
        for arm in PILOT_ARMS:
            oc = np.load(OCT / arm / f"decoded_{mod}.npz")
            meta = json.loads((OCT / arm / f"decoded_{mod}.json").read_text())
            if not (np.array_equal(oc["floor|rows"], rows) and np.array_equal(ours["rows"], rows)):
                raise SystemExit(f"{arm} {mod}: rows differ")
            for k in ("err", "err_ml7"):
                rel = np.abs(ours[k] - oc[f"floor|{k}"]) / np.abs(oc[f"floor|{k}"])
                ctl = np.abs(ours[k] - np.roll(oc[f"floor|{k}"], 1)) / np.abs(np.roll(oc[f"floor|{k}"], 1))
                res[f"{mod}|{arm}|{k}"] = {"max_rel": float(rel.max()), "median_rel": float(np.median(rel)),
                                           "control_median_rel": float(np.median(ctl))}
                checks[f"{mod}|{arm}|{k}"] = bool(rel.max() <= TOL_FLOOR and np.median(ctl) > TOL_FLOOR)
            checks[f"{mod}|{arm}|settings"] = (meta.get("token_set") == "clean"
                                               and meta.get("decode") == {"seed": 0, "batch": 4, "timesteps": 50})
    ok = all(checks.values())
    dump(OUT / "decode_gate.json", {"ok": ok, "checks": checks, "numbers": res, "tolerance": TOL_FLOOR, "made": now(),
                                    "code_sha256": sha256(Path(__file__))})
    print(f"decode gate: {json.dumps(res, indent=0)}\n-> {'pass' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


# ====================================================================================== the read (.venv, CPU)
def e_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean |x - y| over the last two axes."""
    return np.abs(x - y).mean(axis=(-2, -1), dtype=np.float64)


def measure(fl_f, fl_n, fA, nA, nB, fB, perm) -> dict:
    """E per row (and sample). fl_*: (N,H,W); fA, nA, nB, fB: (N,K,H,W) maps in NDVI units (f = f(S2L2A))."""
    k = fA.shape[1]
    nxt = (np.arange(k) + 1) % k
    return {
        "floor": e_map(fl_n, fl_f),                                  # (N,)
        "chain_A": e_map(nA, fA),                                    # (N,K)
        "chain_B": e_map(nB, fB),
        "indep": e_map(nB, fA),
        "chance": e_map(nB[perm], fA),
        "cross_A": e_map(nA[:, nxt], fA),                            # A's S2L2A j with A's NDVI j+1
        "cross_B": e_map(nB, fB[:, nxt]),                            # B's NDVI j with B's S2L2A j+1
        "belief_A": e_map(nA.mean(1), fA.mean(1)),                   # (N,)
        "belief_B": e_map(nB.mean(1), fB.mean(1)),
        "belief_indep": e_map(nB.mean(1), fA.mean(1)),
    }


def boot_idx(n: int, boot: int = BOOT, key: str = "rows") -> np.ndarray:
    return np.random.default_rng([SEED, zlib.crc32(key.encode())]).integers(0, n, size=(boot, n))


def interval(point: float, reps: np.ndarray) -> list:
    lo, hi = point + np.percentile(reps - reps.mean(), [2.5, 97.5])
    return [float(lo), float(hi)]


def ratio_stat(E: dict, num: str, idx: np.ndarray) -> dict:
    """R = (E_num - E_floor) / (E_indep - E_floor), over rows (E per row: the mean over its samples)."""
    rowm = {k: (v.mean(1) if v.ndim == 2 else v) for k, v in E.items()}

    def r(ix):
        f, i, c = rowm["floor"][ix].mean(-1), rowm["indep"][ix].mean(-1), rowm[num][ix].mean(-1)
        return (c - f) / (i - f)
    pt = float(r(np.arange(len(rowm["floor"]))))
    return {"R": pt, "ci": interval(pt, r(idx))}


def diff_stat(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    pt = float(a.mean() - b.mean())
    return {"d": pt, "ci": interval(pt, a[idx].mean(-1) - b[idx].mean(-1))}


def mse_ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> dict:
    """mean err of the second-written output over the same output written first; num, den: (N,K)."""
    a, b = num.mean(1), den.mean(1)
    pt = float(a.mean() / b.mean())
    return {"ratio": pt, "ci": interval(pt, a[idx].mean(-1) / b[idx].mean(-1)),
            "second": float(a.mean()), "first": float(b.mean())}


def meets_first_bar(s: dict) -> bool:
    return s["R"] <= BAR_R and s["ci"][1] < BAR_R_HI


def verdict(E: dict, errs: dict, boot: int = BOOT) -> dict:
    n = len(E["floor"])
    idx = boot_idx(n, boot)
    scale = {"chance_minus_indep": diff_stat(E["chance"].mean(1), E["indep"].mean(1), idx),
             "indep_minus_floor": diff_stat(E["indep"].mean(1), E["floor"], idx)}
    scale_ok = all(s["ci"][0] > 0 for s in scale.values())
    orders = {}
    for o, (first, second) in ORDERS.items():
        R, cross = ratio_stat(E, f"chain_{o}", idx), ratio_stat(E, f"cross_{o}", idx)
        other = "B" if o == "A" else "A"            # the order that writes `second` first
        mse = mse_ratio(errs[f"{o}_{second}"], errs[f"{other}_{second}"], idx)
        bar1, bar2, coupled = meets_first_bar(R), mse["ratio"] <= BAR_MSE, not meets_first_bar(cross)
        orders[o] = {"R": R, "second_written": second, "mse": mse, "cross": cross, "bar1": bar1, "bar2": bar2,
                     "cross_fails_the_bar": coupled, "passes": bar1 and bar2 and coupled,
                     "belief_R": ratio_stat({"floor": E["floor"], "indep": E["belief_indep"],
                                             f"b{o}": E[f"belief_{o}"]}, f"b{o}", idx)}
    if not scale_ok:
        word = "no reading: R has no scale"
    elif all(v["passes"] for v in orders.values()):
        word = "PASS: in both orders M1' stays consistent with what it wrote, at no cost, and not by blander outputs"
    else:
        why = []
        for o, v in orders.items():
            if not v["bar1"]:
                why.append(f"{o}: R {v['R']['R']:.3f} {v['R']['ci']}")
            if not v["bar2"]:
                why.append(f"{o}: second-written {v['second_written']} err x{v['mse']['ratio']:.3f}")
            if v["bar1"] and not v["cross_fails_the_bar"]:
                why.append(f"{o}: the cross pairing meets the bar too (blander outputs)")
        word = "DOES NOT PASS: " + "; ".join(why)
    return {"verdict": word, "scale": scale, "scale_ok": scale_ok, "orders": orders,
            "means": {k: float(v.mean()) for k, v in E.items()}, "boot": boot}


def cmd_selftest(a) -> int:
    """Known answers. (1) measure's indexing against a brute-force loop on random maps; (2) verdicts on planted E."""
    rng = np.random.default_rng(1)
    N, Kk, H = 6, 4, 5
    fl_f, fl_n = rng.random((N, H, H)), rng.random((N, H, H))
    fA, nA, nB, fB = (rng.random((N, Kk, H, H)) for _ in range(4))
    perm = derange(N)
    E = measure(fl_f, fl_n, fA, nA, nB, fB, perm)
    ok_idx = True
    for i in range(N):
        ok_idx &= np.isclose(E["floor"][i], np.abs(fl_n[i] - fl_f[i]).mean())
        for j in range(Kk):
            jn = (j + 1) % Kk
            ok_idx &= np.isclose(E["chain_A"][i, j], np.abs(nA[i, j] - fA[i, j]).mean())
            ok_idx &= np.isclose(E["chain_B"][i, j], np.abs(nB[i, j] - fB[i, j]).mean())
            ok_idx &= np.isclose(E["indep"][i, j], np.abs(nB[i, j] - fA[i, j]).mean())
            ok_idx &= np.isclose(E["chance"][i, j], np.abs(nB[perm[i], j] - fA[i, j]).mean())
            ok_idx &= np.isclose(E["cross_A"][i, j], np.abs(nA[i, jn] - fA[i, j]).mean())
            ok_idx &= np.isclose(E["cross_B"][i, j], np.abs(nB[i, j] - fB[i, jn]).mean())
        ok_idx &= np.isclose(E["belief_A"][i], np.abs(nA[i].mean(0) - fA[i].mean(0)).mean())
        ok_idx &= np.isclose(E["belief_indep"][i], np.abs(nB[i].mean(0) - fA[i].mean(0)).mean())

    def planted(chain, cross, chance, cost=1.0, indep=0.05, n=256, k=8, sd=0.004):
        # Each planted difference is >= 16 standard errors (sd / sqrt(n k) ~ 1.25e-4 for a difference of two paths).
        r = np.random.default_rng(2)
        e = lambda m: np.clip(m + sd * r.standard_normal((n, k)), 0, None)  # noqa: E731
        E = {"floor": np.clip(0.01 + sd * r.standard_normal(n), 0, None), "indep": e(indep), "chance": e(chance),
             "chain_A": e(chain), "chain_B": e(chain), "cross_A": e(cross), "cross_B": e(cross),
             "belief_A": np.full(n, chain), "belief_B": np.full(n, chain), "belief_indep": np.full(n, 0.04)}
        err = {"A_S2L2A": np.full((n, k), 1.2), "B_NDVI": np.full((n, k), 0.7)}
        err["A_NDVI"], err["B_S2L2A"] = err["B_NDVI"] * cost, err["A_S2L2A"] * cost
        return E, err
    cases = {"coupled (R 0.25): pass": (planted(0.02, 0.05, 0.10), "PASS"),
             "bland (cross as low as chain): no pass": (planted(0.02, 0.02, 0.10), "DOES NOT PASS"),
             "costly (second written 10% worse): no pass": (planted(0.02, 0.05, 0.10, cost=1.10), "DOES NOT PASS"),
             "uncoupled (R 0.75): no pass": (planted(0.04, 0.05, 0.10), "DOES NOT PASS"),
             "no scale (chance below indep): no reading": (planted(0.02, 0.05, 0.048), "no reading"),
             "no scale (indep at the floor): no reading": (planted(0.02, 0.05, 0.10, indep=0.008), "no reading")}
    got = {}
    for name, ((E2, err2), want) in cases.items():
        v = verdict(E2, err2, boot=200)
        got[name] = {"verdict": v["verdict"], "R_A": v["orders"]["A"]["R"], "ok": v["verdict"].startswith(want)}
    r_ok = abs(got["coupled (R 0.25): pass"]["R_A"]["R"] - 0.25) < 0.02
    ok = bool(ok_idx) and r_ok and all(g["ok"] for g in got.values())
    dump(OUT / "selftest.json", {"ok": ok, "indexing": bool(ok_idx), "planted_R_recovered": bool(r_ok), "cases": got,
                                 "made": now(),
                                 "code_sha256": sha256(Path(__file__))})
    for k_, g in got.items():
        print(f"  {k_}: {g['verdict'][:90]} (R_A {g['R_A']['R']:.3f})", flush=True)
    print(f"selftest: indexing {bool(ok_idx)}, planted R recovered {bool(r_ok)} -> {'pass' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def load_maps(smoke: bool = False):
    d = OUT / ("smoke" if smoke else "") / "dec"
    pre = "smoke_" if smoke else ""
    ks = [0] if smoke else list(range(K))
    rows = load_rows(smoke)

    def get(u):
        z = np.load(d / f"{pre}{u}.npz")
        if not np.array_equal(z["rows"], rows):
            raise SystemExit(f"{u}: rows differ")
        return z
    fl = {m: get(f"floor_{m}") for m in ("S2L2A", "NDVI")}
    maps, errs = {}, {}
    for o in ORDERS:
        for m in ORDERS[o]:
            zs = [get(f"{o}_{m}_{j}") for j in ks]
            maps[f"{o}_{m}"] = np.stack([z["map"] for z in zs], 1)
            errs[f"{o}_{m}"] = np.stack([z["err"] for z in zs], 1)
            errs[f"{o}_{m}|ml7"] = np.stack([z["err_ml7"] for z in zs], 1)
    for m in ("S2L2A", "NDVI"):
        errs[f"floor_{m}"], errs[f"floor_{m}|ml7"] = fl[m]["err"], fl[m]["err_ml7"]
    return fl["S2L2A"]["map"], fl["NDVI"]["map"], maps, errs


def derive_err(f_maps: np.ndarray, truth_ndvi: np.ndarray) -> np.ndarray:
    """October's metric for NDVI computed from a decoded S2L2A: MSE in NDVI's z units against the true raster."""
    from terramesh_tok import contract as C
    mu, sd = float(C.V1_TOK_MEAN["NDVI"][0]), float(C.V1_TOK_STD["NDVI"][0])
    t = (truth_ndvi - mu) / sd
    z = (f_maps - mu) / sd
    t = t[:, None] if z.ndim == 4 else t
    sq = (z - t) ** 2
    return np.nanmean(sq, axis=(-2, -1))


def cmd_read(a) -> int:
    smoke = a.smoke
    if not smoke:
        need = ["rows", "layout", "relation", "selftest", "decode_gate"]
        missing = [g for g in need if not gate_ok(g)]
        if missing:
            raise SystemExit(f"refusing to read: gates not passed: {missing}")
    fl_f, fl_n, maps, errs = load_maps(smoke)
    rows = load_rows(smoke)
    perm = derange(len(rows))
    E = measure(fl_f, fl_n, maps["A_S2L2A"], maps["A_NDVI"], maps["B_NDVI"], maps["B_S2L2A"], perm)
    if smoke:
        print("smoke (val rows outside the held-out set, sample 0 only; decides nothing): mean E "
              + ", ".join(f"{k} {v.mean():.4f}" for k, v in E.items() if not k.startswith(("cross", "belief"))), flush=True)
        dump(OUT / "smoke" / "read_smoke.json", {"means": {k: float(v.mean()) for k, v in E.items()}, "made": now()})
        return 0
    v = verdict(E, errs)
    truth = np.load(OUT / "truth_ndvi.npy")
    acc = {k: {"err": float(errs[k].mean()), "err_ml7": float(errs[f"{k}|ml7"].mean())}
           for k in ("A_S2L2A", "B_S2L2A", "A_NDVI", "B_NDVI", "floor_S2L2A", "floor_NDVI")}
    acc["derive_A (f of A's S2L2A, first written)"] = {"err": float(derive_err(maps["A_S2L2A"], truth).mean())}
    acc["derive_B (f of B's S2L2A, second written)"] = {"err": float(derive_err(maps["B_S2L2A"], truth).mean())}
    acc["derive_floor (f of the true tokens' S2L2A)"] = {"err": float(derive_err(fl_f, truth).mean())}
    v["accuracy"] = acc
    v["rule"] = {"bars": {"R": BAR_R, "R_ci_hi_below": BAR_R_HI, "mse_ratio": BAR_MSE},
                 "rule_file_sha256": sha256(OUT / "rule_20261211.md") if (OUT / "rule_20261211.md").exists() else None}
    v["made"], v["code_sha256"] = now(), sha256(Path(__file__))
    np.savez(OUT / "read_E.npz", **{k: np.asarray(x) for k, x in E.items()})
    dump(OUT / "read.json", v)
    lines = [f"Step 3b read ({now()}): {v['verdict']}",
             f"scale: chance - indep {v['scale']['chance_minus_indep']}, indep - floor {v['scale']['indep_minus_floor']}"]
    for o, x in v["orders"].items():
        lines.append(f"order {o}: R {x['R']['R']:.3f} {x['R']['ci']}  | second-written {x['second_written']} err ratio "
                     f"{x['mse']['ratio']:.3f} {x['mse']['ci']}  | cross R {x['cross']['R']:.3f} {x['cross']['ci']}  | "
                     f"belief R {x['belief_R']['R']:.3f} {x['belief_R']['ci']}")
    lines.append("mean E: " + ", ".join(f"{k} {x:.4f}" for k, x in v["means"].items()))
    lines.append("accuracy (err, z^2): " + "; ".join(f"{k} {x['err']:.4f}" for k, x in acc.items()))
    (OUT / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


def cmd_read_pilot(a) -> int:
    """October's stored chain on A10c and B10c, order A, one sample a row: R against our floor (same tokens)."""
    if not gate_ok("decode_gate"):
        raise SystemExit("the pilot needs the decode gate")
    rows = load_rows()
    fl_f, fl_n = (np.load(OUT / "dec" / f"floor_{m}.npz")["map"] for m in ("S2L2A", "NDVI"))
    perm = derange(len(rows))
    res = {}
    for arm in PILOT_ARMS:
        z = {c: np.load(OUT / "dec" / f"oct_{arm}_{c}.npz") for c in ("mid", "chained", "direct")}
        f, nc, nd = z["mid"]["map"][:, None], z["chained"]["map"][:, None], z["direct"]["map"][:, None]
        E = {"floor": e_map(fl_n, fl_f), "indep": e_map(nd, f), "chance": e_map(nd[perm], f), "chain_A": e_map(nc, f)}
        idx = boot_idx(len(rows), key=f"pilot|{arm}")
        res[arm] = {"R": ratio_stat(E, "chain_A", idx),
                    "scale": {"chance_minus_indep": diff_stat(E["chance"].mean(1), E["indep"].mean(1), idx),
                              "indep_minus_floor": diff_stat(E["indep"].mean(1), E["floor"], idx)},
                    "means": {k: float(x.mean()) for k, x in E.items()},
                    "chained_over_direct_err (on record since October)":
                        float(z["chained"]["err"].mean() / z["direct"]["err"].mean())}
    dump(OUT / "read_pilot.json", {"arms": res, "made": now(), "code_sha256": sha256(Path(__file__))})
    for arm, x in res.items():
        print(f"pilot {arm}: R {x['R']['R']:.3f} {x['R']['ci']}; means {x['means']}; scale {x['scale']}", flush=True)
    return 0


# ======================================================================================
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "layout", "relation", "selftest", "decode-gate", "read-pilot"):
        sub.add_parser(name)
    g = sub.add_parser("gen")
    g.add_argument("--order", choices=list(ORDERS), required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--batches-per-chunk", type=int, default=4)
    g.add_argument("--max-minutes", type=float, default=15.0)
    g.add_argument("--expect-gpu", default=None)
    d = sub.add_parser("decode")
    d.add_argument("--unit", required=True)
    d.add_argument("--expect-gpu", default="GTX TITAN X")
    r = sub.add_parser("read")
    r.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"rows": cmd_rows, "layout": cmd_layout, "relation": cmd_relation, "selftest": cmd_selftest,
            "gen": cmd_gen, "decode": cmd_decode, "decode-gate": cmd_decode_gate, "read": cmd_read,
            "read-pilot": cmd_read_pilot}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
