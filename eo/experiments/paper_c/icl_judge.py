#!/usr/bin/env python
"""Paper C, flagship 1, test I3: does the base judge its own LULC maps? (C2.3 (d), the noisy channel;
docs/plans/paper_c_icl.md, "Tests before the plan", I3; its rule was written before any number here.)

    gen    (.venv, the GTX Titan X) the temporal pilot (checkpoint-2960, fp32, loaded as T0 loads it) writes K = 8 LULC
           samples per query from [date(q, t)][S2L2A(q, t)][BO_LULC] (KV-cached, multinomial over LULC's slot, T 1.0),
           for val_clean's 544 dev locations at S2's draw date t; then scores each sample teacher-forced:
               direct  = -196 x CE of the sample's body in [date][S2L2A(q, t)][L]       log P(L | S2)
               channel = -196 x CE of S2L2A(q, t)'s body in [date][L][S2L2A(q, t)]      log P(S2 | L)  (T0's "own")
           and the true LULC the same way. Gates GJ1 (the builder), GJ2 (the channel scorer against T0's stored CE),
           GJ3 (E1's cache check). -> <out>/gen.npz, <out>/gen.json
    read   (a2seg, one GPU) TerraMind's LULC decoder on every sample and on the true tokens, argmax over classes 1-9;
           the conditions (vote, judge, channel only, direct only, first sample, top-half vote, oracle, ceiling) against
           the raw LULC(q, t) (centre 224), GEO-Bench-2 macro IoU (no data ignored) on the pooled confusion; paired
           bootstrap over queries (10,000 draws) and the 5-km groups beside; gate GJ4; the rule. -> <out>/i3.json, i3.md

    /data/enric/reports/paper_c/icl/kit/gpu_locked.sh i3_gen 5400 venv eo/experiments/paper_c/icl_judge.py gen
    /data/enric/reports/paper_c/icl/kit/gpu_locked.sh i3_read 3600 a2seg eo/experiments/paper_c/icl_judge.py read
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
sys.path.insert(0, str(REPO / "eo" / "experiments" / "paper_c"))

OUT = Path("/data/enric/reports/paper_c/icl/i3")
T0_SCORES = Path("/data/enric/reports/paper_c/icl/t0/t0_scores.npz")
I1_ROWS = Path("/data/enric/reports/paper_c/icl/i1/rows.json")
SEED = 2026120403
K = 8
QUERIES_PER_BATCH = 8                     # x K rows a generation batch (E1: 64 rows on the Titan X)
SCORE_BATCH = 16                          # T0's
N_GJ1 = 32
GJ2_TOL, GJ2_CTL = 1e-5, 0.1
RATIO_RULE = 1000.0                       # E1's cache rule
DRAWS = 10_000
BAR = 0.010                               # (J): judge - vote >= +1.0 mIoU points
LULC_CLASSES = 10                         # 0 = no data (ignored, never predicted), 1..9 scored


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


# ============================================================================== gen (.venv)
def build_with(IC, temporal, blocks, lulc_chunk=None) -> dict:
    """icl_check.build, with the LULC block's chunk replaced by `lulc_chunk` when given."""
    import torch
    from eo.data.temporal_dataset import DATE, LULC, _assemble
    V = temporal.V
    chunks, mods = [], []
    for loc, t, m in blocks:
        row = int(temporal.rows(int(loc))[int(t)])
        if m == DATE:
            y, d = temporal.index.date_of(row)
            chunks.append(torch.tensor(V.date_block(y, d, True), dtype=torch.long))
        elif m == LULC and lulc_chunk is not None:
            chunks.append(lulc_chunk)
        else:
            chunks.append(temporal.base._load_chunk(m, row))
        mods.append(m)
    out = _assemble(chunks, mods, sum(int(c.shape[0]) for c in chunks), V)
    if int(out["attention_mask"].sum()) != len(out["input_ids"]):
        raise RuntimeError("padding inside an unpadded build")
    return out


def cmd_gen(out: Path, limit: int | None, expect_gpu: str) -> int:
    import torch
    import icl_check as IC
    from eo.data.temporal_dataset import DATE, LULC
    from eo.eval import seg as SG
    from eo.eval import temporal as ET
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1:
        raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES by name)")
    gpu = torch.cuda.get_device_name(0)
    if "TITAN V" in gpu or expect_gpu not in gpu:
        raise SystemExit(f"CUDA sees {gpu!r}; this runs on the {expect_gpu} only (fp32 stalls the TITAN V)")
    device = "cuda"
    S2 = IC.S2
    temporal, _ = ET.dev_temporal(IC.VAL, vocab="nc")
    queries = np.asarray(temporal.location_ids, dtype=np.int64)
    dr = json.loads(IC.S2_DRAW.read_text())
    if len(queries) != 544 or dr != IC.draw(queries):
        raise SystemExit("S2's stored draw is not the draw of these 544 dev locations")
    n = len(queries) if limit is None else int(limit)
    q_, t_ = dr["q"][:n], dr["t"][:n]
    info = temporal.V.get_modality(LULC)
    off, size = int(info.codebook_offset), int(info.codebook_size)
    if size != 4375:
        raise SystemExit(f"LULC's slot has {size} codes, not 4,375")

    def lay_direct(i):
        return [(q_[i], t_[i], DATE), (q_[i], t_[i], S2), (q_[i], t_[i], LULC)]

    def lay_channel(i):
        return [(q_[i], t_[i], DATE), (q_[i], t_[i], LULC), (q_[i], t_[i], S2)]

    def chunk(codes) -> "torch.Tensor":
        c = torch.as_tensor(np.asarray(codes, dtype=np.int64)) + off
        return torch.cat([torch.tensor([info.bo_id]), c, torch.tensor([info.eo_id])])

    t0 = time.time()
    true_codes = np.stack([(temporal.base._load_chunk(LULC, int(temporal.rows(q_[i])[t_[i]]))[1:-1] - off).numpy()
                           for i in range(n)]).astype(np.int64)
    if true_codes.min() < 0 or true_codes.max() >= size:
        raise SystemExit("a true LULC code outside the slot")
    # GJ1: the builder with a chunk made from codes equals icl_check.build's with the true block
    bad, ctl = 0, 0
    for i in range(min(N_GJ1, n)):
        for lay in (lay_direct(i), lay_channel(i)):
            ref = IC.build(temporal, lay)
            mine = build_with(IC, temporal, lay, chunk(true_codes[i]))
            bad += any(not torch.equal(mine[k], ref[k]) for k in ref) or set(mine) != set(ref)
            alt = true_codes[i].copy()
            alt[0] = (alt[0] + 1) % size
            other = build_with(IC, temporal, lay, chunk(alt))
            ctl += any(not torch.equal(other[k], ref[k]) for k in ref)
    m = min(N_GJ1, n)
    gj1 = {"check": "GJ1 a LULC block built from codes equals icl_check.build's true block (both layouts, 5 keys)",
           "status": "PASS" if bad == 0 and ctl == 2 * m else "FAIL",
           "detail": f"{2 * m - bad}/{2 * m} equal; control (one code changed) differs in {ctl}/{2 * m}"}
    print(json.dumps(gj1), flush=True)

    model, loaded = IC.load_model(device)
    ET.check_layout(model, temporal)
    print(f"model ready ({time.time() - t0:.0f} s, {gpu}); {n} queries", flush=True)

    # prompts: [date][S2L2A][BO_LULC] = the direct layout's first 203 tokens
    full = [IC.build(temporal, lay_direct(i)) for i in range(n)]
    P = 4 + 198 + 1
    prompts = torch.stack([f["input_ids"][:P] for f in full])
    pos = torch.stack([f["position_ids"][:P] for f in full])
    if not bool((prompts[:, -1] == info.bo_id).all()):
        raise SystemExit("a prompt does not end at BO_LULC")
    with torch.no_grad():
        ids8, pos8 = prompts[:8].to(device), pos[:8].to(device)
        chk = SG.cache_check(model, ids8, pos8, (off, size), n_steps=4)
        cctl = SG.cache_check(model, ids8, pos8, (off, size), n_steps=4, cache_offset=1)
    ratio = cctl["max_abs_logit_diff"] / max(chk["max_abs_logit_diff"], 1e-30)
    ok3 = (chk["within"] or ratio >= RATIO_RULE) and chk["codes_in_slot"] and not cctl["within"]
    gj3 = {"check": "GJ3 E1's cache check (Z8's fp32 rule or the 1,000x rule); control: the cache one position off",
           "status": "PASS" if ok3 else "FAIL", "check_result": chk, "control": cctl, "ratio": ratio,
           "by": "z8" if chk["within"] else "ratio_1000"}
    print(json.dumps({k: gj3[k] for k in ("check", "status", "ratio", "by")}), flush=True)
    if not ok3:
        raise SystemExit("the cache check failed")

    # generation
    codes = np.zeros((n, K, 196), np.uint16)
    mass = np.zeros((n, K), np.float32)
    t1 = time.time()
    with torch.no_grad():
        for b in range(0, n, QUERIES_PER_BATCH):
            sl = slice(b, min(b + QUERIES_PER_BATCH, n))
            ids = prompts[sl].repeat_interleave(K, 0).to(device)
            pp = pos[sl].repeat_interleave(K, 0).to(device)
            cd, ms = SG.generate(model, ids, pp, (off, size), 196, greedy=False, temperature=1.0, seed=SEED + b)
            cd = cd.cpu().numpy()
            if cd.min() < 0 or cd.max() >= size:
                raise SystemExit("a code outside LULC's slot")
            nb = sl.stop - sl.start
            codes[sl] = cd.reshape(nb, K, 196).astype(np.uint16)
            mass[sl] = ms.float().cpu().numpy().reshape(nb, K)
            if (b // QUERIES_PER_BATCH) % 10 == 0:
                print(f"generated {sl.stop}/{n} queries, {time.time() - t1:.0f} s, slot mass {mass[:sl.stop].mean():.4f}",
                      flush=True)
    gen_s = time.time() - t1

    # teacher-forced scores
    def score(lays, chunks, target):
        items = [IC.target_only(build_with(IC, temporal, lay, ch), lay) for lay, ch in zip(lays, chunks)]
        return ET.score_target(model, items, target, SCORE_BATCH, dtype=None, device=device)["ce"]

    t2 = time.time()
    true_ch = score([lay_channel(i) for i in range(n)], [chunk(true_codes[i]) for i in range(n)], S2)
    next_ch = score([lay_channel(i) for i in range(n)], [chunk(true_codes[(i + 1) % n]) for i in range(n)], S2)
    true_di = score([lay_direct(i) for i in range(n)], [chunk(true_codes[i]) for i in range(n)], LULC)
    t0ref = np.load(T0_SCORES)["dated/own/ce"][:n]
    d2 = float(np.abs(true_ch - t0ref).max())
    c2 = float(np.abs(next_ch - true_ch).mean())
    gj2 = {"check": "GJ2 the true LULC's channel CE equals T0's stored dated/own CE",
           "status": "PASS" if d2 <= GJ2_TOL and c2 > GJ2_CTL else "FAIL",
           "detail": f"max |difference| {d2:.3g} nats over {n} queries (tol {GJ2_TOL}); control (the next query's true "
                     f"LULC) moves it by {c2:.3f} on average", "control_fired": c2 > GJ2_CTL}
    print(json.dumps(gj2), flush=True)
    direct = np.zeros((n, K))
    channel = np.zeros((n, K))
    for k in range(K):
        channel[:, k] = score([lay_channel(i) for i in range(n)], [chunk(codes[i, k]) for i in range(n)], S2)
        direct[:, k] = score([lay_direct(i) for i in range(n)], [chunk(codes[i, k]) for i in range(n)], LULC)
        print(f"scored sample {k + 1}/{K}: channel CE {channel[:, k].mean():.4f}, direct CE {direct[:, k].mean():.4f} "
              f"({time.time() - t2:.0f} s)", flush=True)
    score_s = time.time() - t2
    groups = IC.dev_groups(q_)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "gen.npz", q=np.asarray(q_), t=np.asarray(t_), rows=np.asarray(
        [int(temporal.rows(q_[i])[t_[i]]) for i in range(n)]), codes=codes, slot_mass=mass,
        direct_ce=direct, channel_ce=channel, true_codes=true_codes.astype(np.uint16), true_direct_ce=true_di,
        true_channel_ce=true_ch, next_true_channel_ce=next_ch, groups=groups)
    gates = [gj1, gj2, gj3]
    doc = {"what": "Paper C ICL plan, test I3, generation and scores", "model": IC.CHECKPOINT, "config": IC.CONFIG,
           "loaded": {k: str(v)[:300] for k, v in loaded.items()}, "gpu": gpu, "precision": "fp32",
           "n_queries": n, "K": K, "slot": [off, size], "seed_rule": f"batch generator seeded {SEED} + its first query's "
           f"index; {QUERIES_PER_BATCH} queries x K rows a batch", "temperature": 1.0, "score_batch": SCORE_BATCH,
           "gates": gates, "gates_pass": all(g["status"] == "PASS" for g in gates), "gen_seconds": round(gen_s, 1),
           "score_seconds": round(score_s, 1), "seconds": round(time.time() - t0, 1), "fork_commit": git_commit(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "means": {"slot_mass": float(mass.mean()), "sample_channel_ce": float(channel.mean()),
                     "sample_direct_ce": float(direct.mean()), "true_channel_ce": float(true_ch.mean()),
                     "true_direct_ce": float(true_di.mean())}}
    (out / "gen.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({"gates_pass": doc["gates_pass"], "means": doc["means"], "seconds": doc["seconds"]}), flush=True)
    return 0 if doc["gates_pass"] else 1


# ============================================================================== read (a2seg)
def miou_from_cm(cm: np.ndarray) -> np.ndarray:
    """(..., 10, 10) target x prediction -> GEO-Bench-2 macro IoU over classes 1..9 (scoring.Confusion's weights:
    the ignored class and classes with neither target nor prediction weigh 0)."""
    cm = cm.astype(np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols = cm.sum(-1), cm.sum(-2)
    denom = rows + cols - tp
    iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1), 0.0)
    w = ((rows + cols) > 0).astype(np.float64)
    w[..., 0] = 0
    return (w * iou).sum(-1) / w.sum(-1)


def per_query_cm(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(n, H, W) each -> (n, 10, 10), no-data targets dropped."""
    n = len(gt)
    out = np.zeros((n, LULC_CLASSES, LULC_CLASSES), np.int64)
    for i in range(n):
        g, p = gt[i].astype(np.int64).ravel(), pred[i].astype(np.int64).ravel()
        v = g != 0
        out[i] = np.bincount(g[v] * LULC_CLASSES + p[v], minlength=LULC_CLASSES ** 2).reshape(LULC_CLASSES,
                                                                                               LULC_CLASSES)
    return out


def boot(cms: dict, keys, groups: np.ndarray) -> dict:
    """Pooled mIoU per bootstrap draw for each condition; paired over queries (and over 5-km groups)."""
    n = len(groups)
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, n, (DRAWS, n))
    counts = np.zeros((DRAWS, n), np.int64)
    for d in range(DRAWS):
        counts[d] = np.bincount(pick[d], minlength=n)
    ug = np.unique(groups)
    gpick = np.random.default_rng(SEED + 1).integers(0, len(ug), (DRAWS, len(ug)))
    gcounts = np.zeros((DRAWS, n), np.int64)
    gidx = {g: np.where(groups == g)[0] for g in ug}
    for d in range(DRAWS):
        c = np.bincount(gpick[d], minlength=len(ug))
        for j, g in enumerate(ug):
            if c[j]:
                gcounts[d, gidx[g]] += c[j]
    out = {}
    for k in keys:
        flat = cms[k].reshape(n, -1).astype(np.float64)
        out[k] = {"q": miou_from_cm((counts @ flat).reshape(DRAWS, LULC_CLASSES, LULC_CLASSES)),
                  "g": miou_from_cm((gcounts @ flat).reshape(DRAWS, LULC_CLASSES, LULC_CLASSES))}
    return out


def cmd_read(out: Path) -> int:
    import torch
    sys.path.insert(0, str(REPO / "eo"))
    from terramesh_tok import tokenizers as TK
    from eo.maps import scoring as S
    import icl_families as IF
    z = np.load(out / "gen.npz")
    gen = json.loads((out / "gen.json").read_text())
    if not gen["gates_pass"]:
        raise SystemExit("gen's gates did not pass")
    q, codes, true_codes = z["q"], z["codes"].astype(np.int64), z["true_codes"].astype(np.int64)
    n = len(q)
    rows_blob = json.loads(I1_ROWS.read_text())["rows"][:n]
    if [r["q"] for r in rows_blob] != q.tolist() or [r["row_t"] for r in rows_blob] != z["rows"].tolist():
        raise SystemExit("I1's rows are not these queries' rows")
    need: dict = {}
    for r in rows_blob:
        need.setdefault(r["shard_t"], set()).add(r["stem_t"])
    got = {}
    for shard, stems in sorted(need.items()):
        got.update(IF.read_members("LULC", shard, stems))
    gt = np.stack([got[r["stem_t"]] for r in rows_blob]).astype(np.int64)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    tok = TK.build("LULC", device=device)
    t0 = time.time()

    def decode(c: np.ndarray) -> np.ndarray:                     # (m, 196) -> (m, 224, 224) classes 1..9
        outs = []
        with torch.no_grad():
            for s in range(0, len(c), 16):
                g = torch.as_tensor(c[s:s + 16], device=device).view(-1, 14, 14)
                o = TK.decode(tok, g, seed=0).float()
                if o.shape[1:] != (10, 224, 224):
                    raise SystemExit(f"LULC decoder gave {tuple(o.shape)}")
                outs.append((o[:, 1:].argmax(1) + 1).to(torch.uint8).cpu().numpy())
        return np.concatenate(outs)

    samples = decode(codes.reshape(-1, 196)).reshape(n, K, 224, 224)
    ceiling = decode(true_codes)
    dec_s = time.time() - t0
    print(f"decoded {n} x {K} + {n} maps on {gpu} in {dec_s:.0f} s", flush=True)

    def vote(maps: np.ndarray) -> np.ndarray:                     # (n, k, H, W) -> (n, H, W), ties to the lower class
        cnt = np.zeros((maps.shape[0], LULC_CLASSES, *maps.shape[2:]), np.int16)
        for c in range(1, LULC_CLASSES):
            cnt[:, c] = (maps == c).sum(1)
        return cnt.argmax(1).astype(np.uint8)       # class 0 never wins: every pixel has k votes among classes 1..9

    judge = -(z["channel_ce"] + z["direct_ce"])                   # log-likelihoods / 196: higher is better
    ch, di = -z["channel_ce"], -z["direct_ce"]
    ar = np.arange(n)
    preds = {"vote": vote(samples),
             "judge": samples[ar, judge.argmax(1)],
             "channel_only": samples[ar, ch.argmax(1)],
             "direct_only": samples[ar, di.argmax(1)],
             "first_sample": samples[:, 0],
             "top_half_vote": vote(np.stack([samples[i, np.argsort(-judge[i])[:K // 2]] for i in range(n)])),
             "ceiling": ceiling}
    per_sample = np.stack([per_query_cm(gt, samples[:, k]) for k in range(K)], 1)     # (n, K, 10, 10)
    best = miou_from_cm(per_sample).argmax(1)
    preds["oracle"] = samples[ar, best]
    cms = {k: per_query_cm(gt, p) for k, p in preds.items()}
    cms["control_vote_next_truth"] = per_query_cm(np.roll(gt, -1, 0), preds["vote"])
    # the numpy macro IoU against eo/maps/scoring.Confusion on the vote (an internal check)
    c = S.Confusion(LULC_CLASSES, 0, "cpu")
    c.update(torch.as_tensor(gt), torch.as_tensor(preds["vote"]))
    m_conf = c.result()["mIoU"]
    pooled = {k: float(miou_from_cm(v.sum(0))) for k, v in cms.items()}
    if abs(pooled["vote"] - m_conf) > 1e-12:
        raise SystemExit(f"the numpy macro IoU {pooled['vote']} != Confusion's {m_conf}")
    keys = ["vote", "judge", "channel_only", "direct_only", "first_sample", "top_half_vote", "oracle", "ceiling"]
    bs = boot(cms, keys, z["groups"])

    def diff(a: str, b: str) -> dict:
        dq, dg = bs[a]["q"] - bs[b]["q"], bs[a]["g"] - bs[b]["g"]
        return {"mean": pooled[a] - pooled[b], "lo": float(np.percentile(dq, 2.5)), "hi": float(np.percentile(dq, 97.5)),
                "groups_lo": float(np.percentile(dg, 2.5)), "groups_hi": float(np.percentile(dg, 97.5))}
    diffs = {f"{a} - vote": diff(a, "vote") for a in keys if a != "vote"}
    diffs["judge - first_sample"] = diff("judge", "first_sample")
    diffs["channel_only - direct_only"] = diff("channel_only", "direct_only")
    d = diffs["judge - vote"]
    if d["lo"] > 0 and d["mean"] >= BAR:
        outcome = "J"
    elif d["lo"] > 0:
        outcome = "W"
    else:
        outcome = "N"
    gj4 = {"check": "GJ4 the read can fail: the vote against the next query's truth reads at most half",
           "status": "PASS" if pooled["control_vote_next_truth"] <= 0.5 * pooled["vote"] else "FAIL",
           "vote": pooled["vote"], "control": pooled["control_vote_next_truth"]}
    per_class = {k: S.Confusion(LULC_CLASSES, 0, "cpu") for k in keys}
    for k in keys:
        per_class[k].update(torch.as_tensor(gt), torch.as_tensor(preds[k]))
    pc = {k: per_class[k].result()["iou_per_class"] for k in keys}
    doc = {"what": "Paper C ICL plan, test I3, the read", "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "gen": {k: gen[k] for k in ("model", "gpu", "n_queries", "K", "seed_rule", "gates_pass", "means")},
           "decode_gpu": gpu, "decode_seconds": round(dec_s, 1), "pooled_mIoU": pooled, "per_class_iou": pc,
           "diffs": diffs, "gates": [gj4], "outcome": outcome if gj4["status"] == "PASS" else "unread (GJ4 failed)",
           "rule": {"J": f"judge - vote >= +{BAR} with the query interval above 0", "W": "interval above 0, mean below",
                    "N": "the interval reaches 0"},
           "picked_share_true_sample_rank": None, "fork_commit": git_commit()}
    # descriptive: how often the judge / channel / direct pick the oracle's sample
    doc["agreement_with_oracle"] = {"judge": float((judge.argmax(1) == best).mean()),
                                    "channel_only": float((ch.argmax(1) == best).mean()),
                                    "direct_only": float((di.argmax(1) == best).mean()), "chance": 1.0 / K}
    (out / "i3.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    lines = [f"# I3, the LULC judge ({doc['written']})", "",
             f"{n} queries x K {K}; decoded on {gpu}. Outcome by the rule: **{doc['outcome']}**", "",
             "| Condition | pooled mIoU |", "|---|---:|"] + [f"| {k} | {pooled[k]:.4f} |" for k in keys + [
                 "control_vote_next_truth"]] + ["", "| Difference | mean | 95% (queries) | 95% (5-km groups) |",
                                                "|---|---:|---:|---:|"] + [
             f"| {k} | {v['mean']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | [{v['groups_lo']:+.4f}, "
             f"{v['groups_hi']:+.4f}] |" for k, v in diffs.items()]
    (out / "i3.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--expect-gpu", default="GTX TITAN X")
    a = ap.parse_args()
    if a.cmd == "gen":
        sys.exit(cmd_gen(a.out, a.limit, a.expect_gpu))
    sys.exit(cmd_read(a.out))


if __name__ == "__main__":
    main()
