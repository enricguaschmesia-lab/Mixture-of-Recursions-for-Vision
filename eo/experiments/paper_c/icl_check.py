#!/usr/bin/env python
"""Paper C step 1, S2: does the temporal base already use an (S2L2A, LULC) example from another place, put before
the query? (docs/plans/paper_c_step1.md, S2; `.venv`)

The Coords-free temporal pilot, loaded strictly as eval_temporal.py loads it, scores the 196 body tokens of one
LULC block, LULC(q, t), after five contexts, in two formats (dated: each (S2L2A, LULC) pair after its own row's
date block, as 80% of training wrote it; undated: no date blocks, 10% of training):

    none        S2L2A(q, t), LULC(q, t)
    matched     S2L2A(a), LULC(a), S2L2A(q, t), LULC(q, t)
    mismatched  S2L2A(a), LULC(b), S2L2A(q, t), LULC(q, t)
    leak        S2L2A(a), LULC(q, t), S2L2A(q, t), LULC(q, t)       the positive control
    self        S2L2A(q, t'), LULC(q, t'), S2L2A(q, t), LULC(q, t)    the reference, t' != t

Every one of val_clean's 544 dev locations is a query once. Its date index t and t' are drawn by a fixed seed; the
example location a and the mismatched label's location b come from two fixed derangements of the queries, b not in
{a, q}. The example's rows (a's, and b's label) are their locations' rows at the query's date index t. Blocks are
assembled by the training code's own _assemble (lattice positions: a date block does not advance the counter).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(python -m eo.train.gpu titanx) \\
        python eo/experiments/paper_c/icl_check.py run --out /data/enric/reports/paper_c/step1/s2 [--limit N]
    python eo/experiments/paper_c/icl_check.py read --out /data/enric/reports/paper_c/step1/s2
    # S2-desc (descriptive, added after S2's read): the query's S2L2A(q, t) scored after other / copy / self
    python eo/experiments/paper_c/icl_check.py desc --out /data/enric/reports/paper_c/step1/s2
    # T0 (docs/plans/paper_c_icl.md): S2L2A(q, t) after its own LULC, another place's, nothing, NDVI or S1GRD
    python eo/experiments/paper_c/icl_check.py t0 [--out /data/enric/reports/paper_c/icl/t0] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from eo.data.temporal_dataset import DATE, LULC, Block, _assemble  # noqa: E402
from eo.eval import temporal as ET  # noqa: E402

S2 = "S2L2A"
VAL = Path("/data/enric/data/TerraMesh/val_clean")
CONFIG = "eo_terramesh/arm_b10cltrxnct_vanilla"          # eval_temporal.NC_TEMPORAL_CONFIG
CHECKPOINT = "/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_20261117_111531/checkpoint-2960"
VOCAB = 81_296
SEED = 20261202
DRAWS = 10_000
CONDITIONS = ("none", "matched", "mismatched", "leak", "self")
FORMATS = ("dated", "undated")
N_G4 = 32                                                 # queries whose sequences G4 compares


# ============================================================================== the draw and the layouts
def derangement(n: int, rng: np.random.Generator, avoid=None) -> np.ndarray:
    """A permutation with no fixed point, and (if given) p[i] != avoid[i] for every i."""
    while True:
        p = rng.permutation(n)
        if (p == np.arange(n)).any() or (avoid is not None and (p == avoid).any()):
            continue
        return p


def draw(queries: np.ndarray, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(queries)
    t = rng.integers(0, 4, n)
    tp = (t + 1 + rng.integers(0, 3, n)) % 4
    pa = derangement(n, rng)
    pb = derangement(n, rng, avoid=pa)
    return {"seed": seed, "q": queries.tolist(), "t": t.tolist(), "t_prime": tp.tolist(),
            "a": queries[pa].tolist(), "b": queries[pb].tolist()}


def layout(cond: str, fmt: str, q: int, a: int, b: int, t: int, tp: int):
    """(location, date index, modality) per block, the scored block last."""
    def pair(img, img_t, lab, lab_t):
        return ([(img, img_t, DATE)] if fmt == "dated" else []) + [(img, img_t, S2), (lab, lab_t, LULC)]
    query = pair(q, t, q, t)
    return {"none": query, "matched": pair(a, t, a, t) + query, "mismatched": pair(a, t, b, t) + query,
            "leak": pair(a, t, q, t) + query, "self": pair(q, tp, q, tp) + query}[cond]


def build(temporal, blocks) -> dict:
    """Blocks of any locations -> the five keys, as TemporalLocations.sequence assembles one location's."""
    V = temporal.V
    chunks, mods = [], []
    for loc, t, m in blocks:
        row = int(temporal.rows(int(loc))[int(t)])
        if m == DATE:
            y, d = temporal.index.date_of(row)
            chunks.append(torch.tensor(V.date_block(y, d, True), dtype=torch.long))
        else:
            chunks.append(temporal.base._load_chunk(m, row))
        mods.append(m)
    out = _assemble(chunks, mods, sum(int(c.shape[0]) for c in chunks), V)
    if int(out["attention_mask"].sum()) != len(out["input_ids"]):
        raise RuntimeError("padding inside an unpadded build")
    return out


def target_only(seq: dict, blocks) -> dict:
    """Labels -100 outside the last block's body (ET.scored's rule), checked to start at LULC's BO."""
    widths = [4 if m == DATE else ET.block_width(Block(m, 0)) for (_, _, m) in blocks]
    start = sum(widths[:-1])
    end = start + widths[-1]
    out = {k: v.clone() for k, v in seq.items()}
    if end != len(out["input_ids"]):
        raise RuntimeError("the scored block is not last")
    lab = torch.full_like(out["labels"], -100)
    lab[start + 1:end - 1] = out["labels"][start + 1:end - 1]
    out["labels"] = lab
    return out


def as_blocks(lay) -> list:
    return [Block(m, int(t)) for (_, t, m) in lay]


# ============================================================================== gates
def gate_g4(temporal, dr: dict, n: int) -> dict:
    """G4: one location's blocks built here equal task_sequence's (all five keys), for 'self' and 'none' in both
    formats on the first n queries. Control: 'self' with its first S2L2A block taken from location a differs."""
    bad, ctl_differs, checked = [], 0, 0
    for i in range(n):
        q, a, t, tp = dr["q"][i], dr["a"][i], dr["t"][i], dr["t_prime"][i]
        for fmt in FORMATS:
            for cond in ("self", "none"):
                lay = layout(cond, fmt, q, a, dr["b"][i], t, tp)
                mine = build(temporal, lay)
                ref = ET.task_sequence(temporal, q, as_blocks(lay)).full
                checked += 1
                if set(mine) != set(ref) or any(not torch.equal(mine[k], ref[k]) for k in ref):
                    bad.append((i, fmt, cond))
                if cond == "self":
                    k = next(j for j, x in enumerate(lay) if x[2] == S2)
                    mixed = list(lay)
                    mixed[k] = (a, lay[k][1], S2)
                    alt = build(temporal, mixed)
                    ctl_differs += any(not torch.equal(alt[k2], ref[k2]) for k2 in ref)
    ok = not bad
    return {"check": "G4 the builder equals task_sequence on one location's blocks", "status":
            "PASS" if ok and ctl_differs == 2 * n else "FAIL",
            "detail": f"{checked - len(bad)}/{checked} sequences equal in all five keys; control (one S2L2A block from "
                      f"another location) differs in {ctl_differs}/{2 * n}", "control_fired": ctl_differs == 2 * n,
            "mismatches": bad[:10]}


# ============================================================================== the model and the scores
def load_model(device: str):
    from eo.scripts.eval_forgetting import build_temporal
    model, cfg, loaded = build_temporal(CONFIG, CHECKPOINT, device=device)
    if int(model.config.vocab_size) != VOCAB or next(model.parameters()).dtype != torch.float32:
        raise SystemExit(f"the base at {VOCAB:,} ids with fp32 parameters expected")
    return model, loaded


def score(model, items, batch, device) -> dict:
    r = ET.score_target(model, items, LULC, batch, dtype=None, device=device)
    return {"ce": r["ce"], "top1": r["top1"]}


def cmd_run(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = a.device
    gpu = "cpu"
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES by name)")
        gpu = torch.cuda.get_device_name(0)
        if "TITAN V" in gpu or a.expect_gpu not in gpu:
            raise SystemExit(f"CUDA sees {gpu!r}; this runs on the {a.expect_gpu} only (CLAUDE.md: fp32 stalls the TITAN V)")
    temporal, index = ET.dev_temporal(VAL, vocab="nc")
    queries = np.asarray(temporal.location_ids, dtype=np.int64)
    if len(queries) != 544:
        raise SystemExit(f"{len(queries)} dev locations, not 544")
    dr = draw(queries)
    n = len(queries) if a.limit is None else int(a.limit)
    (out / "draw.json").write_text(json.dumps(dr) + "\n")
    t0 = time.time()
    gates = [gate_g4(temporal, dr, min(N_G4, n))]
    print(gates[-1]["status"], gates[-1]["check"], "|", gates[-1]["detail"], flush=True)
    model, loaded = load_model(device)
    ET.check_layout(model, temporal)
    print(f"model ready ({time.time() - t0:.0f} s, {gpu}); {n} queries", flush=True)

    res = {}
    for fmt in FORMATS:
        for cond in CONDITIONS:
            t1 = time.time()
            items = []
            for i in range(n):
                lay = layout(cond, fmt, dr["q"][i], dr["a"][i], dr["b"][i], dr["t"][i], dr["t_prime"][i])
                items.append(target_only(build(temporal, lay), lay))
            r = score(model, items, a.batch, device)
            res[f"{fmt}/{cond}"] = r
            print(f"{fmt:8s} {cond:10s} CE {r['ce'].mean():.4f} top-1 {r['top1'].mean():.4f} "
                  f"({time.time() - t1:.0f} s)", flush=True)

    # G5: 'none' here against score_target on task_sequence's own sequences. Control: another query's LULC
    # block in place of the target moves the CE.
    g5 = []
    for fmt in FORMATS:
        ref_items, ctl_items = [], []
        for i in range(n):
            q, t = dr["q"][i], dr["t"][i]
            lay = layout("none", fmt, q, dr["a"][i], dr["b"][i], t, dr["t_prime"][i])
            ref_items.append(ET.scored(ET.task_sequence(temporal, q, as_blocks(lay))))
            alt = list(lay)
            alt[-1] = (dr["b"][i], t, LULC)
            ctl_items.append(target_only(build(temporal, alt), alt))
        ref = score(model, ref_items, a.batch, device)["ce"]
        ctl = score(model, ctl_items, a.batch, device)["ce"]
        mine = res[f"{fmt}/none"]["ce"]
        d, dc = float(np.abs(mine - ref).max()), float(np.abs(ctl - ref).mean())
        g5.append({"check": f"G5 the scorer equals score_target on task_sequence ({fmt})",
                   "status": "PASS" if d <= 1e-6 and dc > 0.1 else "FAIL",
                   "detail": f"max |CE difference| {d:.3g} nats over {n} queries; control (another location's LULC "
                             f"as the target) moves it by {dc:.3f} on average", "control_fired": dc > 0.1})
        print(g5[-1]["status"], g5[-1]["check"], "|", g5[-1]["detail"], flush=True)
    gates += g5

    np.savez(out / "scores.npz", **{f"{k}/{m}": v[m] for k, v in res.items() for m in ("ce", "top1")})
    meta = {"model": CHECKPOINT, "config": CONFIG, "loaded": {k: str(v)[:300] for k, v in loaded.items()},
            "gpu": gpu, "precision": "fp32", "root": str(VAL), "n_queries": n, "batch": a.batch,
            "attn": str(getattr(model.config, "_attn_implementation", "?")), "seconds": round(time.time() - t0, 1),
            "fork_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                          capture_output=True, text=True).stdout.strip(),
            "gates": gates, "gates_pass": all(g["status"] == "PASS" for g in gates)}
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"gates_pass": meta["gates_pass"], "seconds": meta["seconds"]}), flush=True)
    return 0 if meta["gates_pass"] else 1


# ============================================================================== S2-desc
DESC = ("s2_other", "s2_copy", "s2_self")


def desc_layout(cond: str, q: int, a: int, t: int, tp: int):
    """Dated format, the query's S2L2A(q, t) scored last (the step plan's S2-desc)."""
    tail = [(q, t, DATE), (q, t, S2)]
    return {"s2_other": [(a, t, DATE), (a, t, S2), (a, t, LULC)] + tail,
            "s2_copy": [(a, t, DATE), (q, t, S2), (a, t, LULC)] + tail,
            "s2_self": [(q, tp, DATE), (q, tp, S2), (q, tp, LULC)] + tail}[cond]


def cmd_desc(a) -> int:
    out = Path(a.out)
    run = json.loads((out / "run.json").read_text())
    if not run["gates_pass"]:
        raise SystemExit("S2's gates did not pass: no S2-desc")
    device = a.device
    if device == "cuda":
        gpu = torch.cuda.get_device_name(0)
        if torch.cuda.device_count() != 1 or "TITAN V" in gpu or a.expect_gpu not in gpu:
            raise SystemExit(f"CUDA sees {gpu!r}; this runs on the {a.expect_gpu} only")
    temporal, _ = ET.dev_temporal(VAL, vocab="nc")
    dr = json.loads((out / "draw.json").read_text())
    n = run["n_queries"]
    model, _ = load_model(device)
    ET.check_layout(model, temporal)
    res = {}
    for cond in DESC:
        t1 = time.time()
        items = []
        for i in range(n):
            lay = desc_layout(cond, dr["q"][i], dr["a"][i], dr["t"][i], dr["t_prime"][i])
            items.append(target_only(build(temporal, lay), lay))
        r = ET.score_target(model, items, S2, a.batch, dtype=None, device=device)
        res[cond] = r["ce"]
        print(f"dated    {cond:10s} S2L2A CE {r['ce'].mean():.4f} top-1 {r['top1'].mean():.4f} ({time.time() - t1:.0f} s)",
              flush=True)
    np.savez(out / "desc_scores.npz", **{f"{k}/ce": v for k, v in res.items()})
    z = np.load(out / "scores.npz")
    lulc = {c: z[f"dated/{c}/ce"][:n] for c in ("matched", "leak", "self")}
    doc = {"written": "after S2's read; descriptive, decides nothing (step plan, S2-desc)", "n_queries": n,
           "S2L2A": {"mean_ce": {k: float(v.mean()) for k, v in res.items()},
                     "copy-other": interval(res["s2_copy"] - res["s2_other"]),
                     "self-other": interval(res["s2_self"] - res["s2_other"])},
           "LULC": {"leak-matched": interval(lulc["leak"] - lulc["matched"]),
                    "self-matched": interval(lulc["self"] - lulc["matched"])}}
    (out / "desc.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: {m: round(v["mean"], 4) for m, v in d.items() if isinstance(v, dict) and "mean" in v}
                      for k, d in doc.items() if isinstance(d, dict)}), flush=True)
    return 0


# ============================================================================== T0 (docs/plans/paper_c_icl.md)
# Does the base read its own place's LULC as an input? S2L2A(q, t) scored last, after at most one block of its own
# date group: nothing, its own LULC, another place's LULC (the control), or its own NDVI or S1GRD (references).
T0_CONDS = ("none", "own", "other", "ndvi", "s1grd")
T0_ONE_LOCATION = ("none", "own", "ndvi", "s1grd")
T0_BAR = -0.05                                            # (R): own - other <= this, its interval below 0
S2_DRAW = Path("/data/enric/reports/paper_c/step1/s2/draw.json")


def t0_layout(cond: str, fmt: str, q: int, a: int, t: int):
    """Dated: the group's date block first, as the temporal stage writes a group; undated: no date block."""
    head = [(q, t, DATE)] if fmt == "dated" else []
    mid = {"none": [], "own": [(q, t, LULC)], "other": [(a, t, LULC)], "ndvi": [(q, t, "NDVI")],
           "s1grd": [(q, t, "S1GRD")]}[cond]
    return head + mid + [(q, t, S2)]


def gate_g4_t0(temporal, dr: dict, n: int) -> dict:
    """G4': T0's one-location sequences equal task_sequence's (all five keys). Control: other against own differs."""
    bad, ctl, checked = [], 0, 0
    for i in range(n):
        q, a, t = dr["q"][i], dr["a"][i], dr["t"][i]
        for fmt in FORMATS:
            for cond in T0_ONE_LOCATION:
                lay = t0_layout(cond, fmt, q, a, t)
                mine = build(temporal, lay)
                ref = ET.task_sequence(temporal, q, as_blocks(lay)).full
                checked += 1
                if set(mine) != set(ref) or any(not torch.equal(mine[k], ref[k]) for k in ref):
                    bad.append((i, fmt, cond))
                if cond == "own":
                    alt = build(temporal, t0_layout("other", fmt, q, a, t))
                    ctl += any(not torch.equal(alt[k], ref[k]) for k in ref)
    fired = ctl == 2 * n
    return {"check": "G4' the builder equals task_sequence on T0's one-location sequences",
            "status": "PASS" if not bad and fired else "FAIL",
            "detail": f"{checked - len(bad)}/{checked} sequences equal in all five keys; control (other against "
                      f"task_sequence's own) differs in {ctl}/{2 * n}", "control_fired": fired, "mismatches": bad[:10]}


def gate_g6(items: dict, n: int, fmt: str) -> dict:
    """G6: the scored tokens are the same S2L2A(q, t) body in every condition. Control: query i's against i+1's."""
    def tok(x):
        return x["labels"][x["labels"] != -100]
    same = sum(all(torch.equal(tok(items[c][i]), tok(items["none"][i])) for c in T0_CONDS) for i in range(n))
    sizes = {int(tok(items[c][i]).numel()) for c in T0_CONDS for i in range(n)}
    ctl = sum(not torch.equal(tok(items["none"][i]), tok(items["none"][(i + 1) % n])) for i in range(n))
    fired = n > 1 and ctl == n
    return {"check": f"G6 one target in every condition ({fmt})",
            "status": "PASS" if same == n and sizes == {196} and fired else "FAIL",
            "detail": f"{same}/{n} queries score the same {sorted(sizes)} tokens in all {len(T0_CONDS)} conditions; "
                      f"control (the next query's target) differs in {ctl}/{n}", "control_fired": fired}


def gate_g5_t0(model, temporal, dr: dict, n: int, res: dict, batch: int, device: str) -> list:
    """G5': none and own scored here equal score_target on task_sequence's sequences. Control: another location's
    S2L2A as the target moves the CE."""
    out = []
    for fmt in FORMATS:
        for cond in ("none", "own"):
            ref_items, ctl_items = [], []
            for i in range(n):
                q, a, t = dr["q"][i], dr["a"][i], dr["t"][i]
                lay = t0_layout(cond, fmt, q, a, t)
                ref_items.append(ET.scored(ET.task_sequence(temporal, q, as_blocks(lay))))
                alt = list(lay)
                alt[-1] = (a, t, S2)
                ctl_items.append(target_only(build(temporal, alt), alt))
            ref = ET.score_target(model, ref_items, S2, batch, dtype=None, device=device)["ce"]
            ctl = ET.score_target(model, ctl_items, S2, batch, dtype=None, device=device)["ce"]
            d, dc = float(np.abs(res[f"{fmt}/{cond}"]["ce"] - ref).max()), float(np.abs(ctl - ref).mean())
            out.append({"check": f"G5' the scorer equals score_target on task_sequence ({fmt}, {cond})",
                        "status": "PASS" if d <= 1e-6 and dc > 0.1 else "FAIL",
                        "detail": f"max |CE difference| {d:.3g} nats over {n} queries; control (another location's "
                                  f"S2L2A as the target) moves it by {dc:.3f} on average", "control_fired": dc > 0.1})
            print(out[-1]["status"], out[-1]["check"], "|", out[-1]["detail"], flush=True)
    return out


def t0_read(res: dict, groups: np.ndarray, smoke: bool) -> dict:
    """The step plan's rule, on the dated format; everything else reported."""
    doc = {"rule": "dated format: (R) own - other <= -0.05 nats, its interval below 0; (W) interval below 0, mean "
                   "above -0.05; (N) the interval reaches 0", "smoke": smoke, "formats": {}}
    for fmt in FORMATS:
        c = {k: res[f"{fmt}/{k}"]["ce"] for k in T0_CONDS}
        d = {"own-other": c["own"] - c["other"], "own-none": c["own"] - c["none"],
             "other-none": c["other"] - c["none"], "ndvi-none": c["ndvi"] - c["none"],
             "s1grd-none": c["s1grd"] - c["none"]}
        iv = {k: interval(v) for k, v in d.items()}
        p = iv["own-other"]
        doc["formats"][fmt] = {
            "mean_ce": {k: float(v.mean()) for k, v in c.items()},
            "mean_top1": {k: float(res[f"{fmt}/{k}"]["top1"].mean()) for k in T0_CONDS},
            "query_interval": iv, "group_interval_descriptive": {k: ET.group_ci(v, groups) for k, v in d.items()},
            "outcome_by_the_rule": "R" if p["hi"] < 0 and p["mean"] <= T0_BAR else ("W" if p["hi"] < 0 else "N")}
    doc["outcome"] = doc["formats"]["dated"]["outcome_by_the_rule"]
    return doc


def cmd_t0(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device, gpu = a.device, "cpu"
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise SystemExit("pin exactly one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES by name)")
        gpu = torch.cuda.get_device_name(0)
        if "TITAN V" in gpu or a.expect_gpu not in gpu:
            raise SystemExit(f"CUDA sees {gpu!r}; this runs on the {a.expect_gpu} only (CLAUDE.md: fp32 stalls the TITAN V)")
    temporal, _ = ET.dev_temporal(VAL, vocab="nc")
    queries = np.asarray(temporal.location_ids, dtype=np.int64)
    raw = S2_DRAW.read_bytes()
    dr = json.loads(raw)
    if len(queries) != 544 or dr != draw(queries):
        raise SystemExit("S2's stored draw is not the draw of these 544 dev locations")
    n = len(queries) if a.limit is None else int(a.limit)
    (out / "draw.json").write_bytes(raw)
    t0 = time.time()
    gates = [gate_g4_t0(temporal, dr, min(N_G4, n))]
    print(gates[-1]["status"], gates[-1]["check"], "|", gates[-1]["detail"], flush=True)
    items = {fmt: {c: [target_only(build(temporal, lay), lay)
                       for lay in (t0_layout(c, fmt, dr["q"][i], dr["a"][i], dr["t"][i]) for i in range(n))]
                   for c in T0_CONDS} for fmt in FORMATS}
    for fmt in FORMATS:
        gates.append(gate_g6(items[fmt], n, fmt))
        print(gates[-1]["status"], gates[-1]["check"], "|", gates[-1]["detail"], flush=True)
    model, loaded = load_model(device)
    ET.check_layout(model, temporal)
    print(f"model ready ({time.time() - t0:.0f} s, {gpu}); {n} queries", flush=True)
    res = {}
    for fmt in FORMATS:
        for c in T0_CONDS:
            t1 = time.time()
            r = ET.score_target(model, items[fmt][c], S2, a.batch, dtype=None, device=device)
            res[f"{fmt}/{c}"] = {"ce": r["ce"], "top1": r["top1"]}
            print(f"{fmt:8s} {c:6s} S2L2A CE {r['ce'].mean():.4f} top-1 {r['top1'].mean():.4f} "
                  f"({time.time() - t1:.0f} s)", flush=True)
    gates += gate_g5_t0(model, temporal, dr, n, res, a.batch, device)
    np.savez(out / "t0_scores.npz", **{f"{k}/{m}": v[m] for k, v in res.items() for m in ("ce", "top1")})
    ok = all(g["status"] == "PASS" for g in gates)
    doc = {"model": CHECKPOINT, "config": CONFIG, "loaded": {k: str(v)[:300] for k, v in loaded.items()},
           "gpu": gpu, "precision": "fp32", "root": str(VAL), "draw": str(S2_DRAW), "n_queries": n, "batch": a.batch,
           "attn": str(getattr(model.config, "_attn_implementation", "?")),
           "fork_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
           "gates": gates, "gates_pass": ok, "seconds": round(time.time() - t0, 1)}
    if ok:
        doc["read"] = t0_read(res, dev_groups(dr["q"][:n]), smoke=a.limit is not None)
        f = doc["read"]["formats"]
        print("outcome (dated):", doc["read"]["outcome"], "| undated:", f["undated"]["outcome_by_the_rule"], flush=True)
        for fmt in FORMATS:
            print(fmt, {k: round(v["mean"], 4) for k, v in f[fmt]["query_interval"].items()}, flush=True)
    (out / "t0.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"gates_pass": ok, "seconds": doc["seconds"]}), flush=True)
    return 0 if ok else 1


# ============================================================================== the rule
def interval(x: np.ndarray, seed: int = SEED, draws: int = DRAWS) -> dict:
    """Mean and 95% bootstrap interval over queries (the step plan's)."""
    x = np.asarray(x, dtype=np.float64)
    pick = np.random.default_rng(seed).integers(0, len(x), (draws, len(x)))
    lo, hi = np.percentile(x[pick].mean(1), [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def dev_groups(queries) -> np.ndarray:
    """Each query's 5 km group (temporal_split's dev groups), for a descriptive group bootstrap."""
    from eo.data.temporal_index import load_temporal_index
    from eo.data.temporal_split import load_temporal_split
    index = load_temporal_index(VAL)
    dev = load_temporal_split(index.root)["dev"]
    line = {tuple(int(r) for r in quad): i for i, quad in enumerate(index.locations)}
    g = {line[tuple(int(r) for r in rows)]: int(grp) for rows, grp in zip(dev["rows"], dev["groups"])}
    return np.asarray([g[int(q)] for q in queries])


def cmd_read(a) -> int:
    out = Path(a.out)
    run = json.loads((out / "run.json").read_text())
    z = np.load(out / "scores.npz")
    dr = json.loads((out / "draw.json").read_text())
    n = run["n_queries"]
    groups = dev_groups(dr["q"][:n])
    ce = {k[:-3]: z[k] for k in z.files if k.endswith("/ce")}
    doc = {"gates_pass": run["gates_pass"], "n_queries": n, "formats": {}}
    for fmt in FORMATS:
        c = {cond: ce[f"{fmt}/{cond}"] for cond in CONDITIONS}
        diffs = {"leak-none": c["leak"] - c["none"], "matched-none": c["matched"] - c["none"],
                 "matched-mismatched": c["matched"] - c["mismatched"], "self-none": c["self"] - c["none"],
                 "mismatched-none": c["mismatched"] - c["none"]}
        iv = {k: interval(v) for k, v in diffs.items()}
        giv = {k: ET.group_ci(v, groups) for k, v in diffs.items()}
        valid = iv["leak-none"]["mean"] <= -1.0 and iv["leak-none"]["hi"] < 0
        r1 = iv["matched-none"]["hi"] < 0
        r2 = iv["matched-mismatched"]["hi"] < 0
        outcome = "void" if not valid else ("c" if r1 else ("b" if r2 else "a"))
        doc["formats"][fmt] = {"mean_ce": {k: float(v.mean()) for k, v in c.items()}, "query_interval": iv,
                               "group_interval_descriptive": giv, "valid": valid, "reading_i": r1, "reading_ii": r2,
                               "outcome": outcome}
    valid = [f for f in FORMATS if doc["formats"][f]["valid"]]
    doc["starting_format"] = (min(valid, key=lambda f: doc["formats"][f]["query_interval"]["leak-none"]["mean"])
                              if valid else None)
    (out / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    for f in FORMATS:
        d = doc["formats"][f]
        print(f, d["outcome"], {k: round(v["mean"], 4) for k, v in d["query_interval"].items()}, flush=True)
    print("starting format:", doc["starting_format"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None, help="the first N queries only (a smoke run)")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    r.add_argument("--expect-gpu", default="GTX TITAN X")
    d = sub.add_parser("read")
    d.add_argument("--out", required=True)
    e = sub.add_parser("desc")
    e.add_argument("--out", required=True)
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    e.add_argument("--expect-gpu", default="GTX TITAN X")
    z = sub.add_parser("t0", help="flagship 1's T0: does the base read its own place's LULC as an input?")
    z.add_argument("--out", default="/data/enric/reports/paper_c/icl/t0")
    z.add_argument("--limit", type=int, default=None, help="the first N queries only (a smoke run)")
    z.add_argument("--batch", type=int, default=16)
    z.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    z.add_argument("--expect-gpu", default="GTX TITAN X")
    a = ap.parse_args()
    return {"run": cmd_run, "read": cmd_read, "desc": cmd_desc, "t0": cmd_t0}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
