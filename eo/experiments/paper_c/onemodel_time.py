#!/usr/bin/env python
"""Paper C, C16.GT (27 Dec): does the one model predict images in time, scored as images?

The rule is in the C16 plan (docs, "C16.GT"), fixed before any number. In short:
  * Models: M1' at seeds 42-44 and its base (N6 at save 20,720), C16.G's checkpoints (onemodel_gen.MODELS).
    Part 2, only if part 1 says something: E-half at seeds 42-44.
  * Locations: dev's 544 less Step 0's 256 (which chose nc1's layouts and baselines) = 288, in dev order. The test
    side is refused by the dev set itself (temporal.dev_temporal).
  * Cells (8): a season left out (S2L2A, S1GRD, NDVI at t), a forecast (the same at date 3), an optical gap filled
    (S2L2A, NDVI at t); t = (i + j) % 4 as nc1's (temporal.target_date).
  * Conditions: `time` = nc1's task layout (frozen by its hash, lattice positions); `alone` (the gap fill only) = the
    same model given that day's S1GRD alone, as a single scene without date blocks, TerraMind-B's input; `swap` (G4,
    and the left-out season's and forecast's "does it read the dates") = `time` with every other date's image blocks
    taken from another location.
  * Q1 is two comparisons, decoded against decoded (revised 27 Dec on the orchestrator's review): one image against
    one image (each network's sample against the nearest other date's true tokens), and an average of three against an
    average of three (the pixel mean of the three networks' samples against the mean of the other dates' true tokens,
    over the dates whose own cloud_mask says land, water or snow at that pixel, all of them where none does; S1GRD all).
    The same rules from the raw rasters, and the decoded truth's own error, stand beside: what a user gets, and which
    cells cannot be won with these tokens. TerraMind-B (three samples) from that day's S1GRD, gap fill only.
  * Scale and verdicts: C16.G's (onemodel_gen.skill, verdict, seed_check, compare), with a bootstrap over the
    5-km groups. For S2L2A and NDVI the deciding locations have cloud_cover <= 0.05 at t.

Commands:
    .venv  rows                               CPU: the 288, their cells, nearest dates, clouds and true tokens
    mor    clouds                             CPU: every date's S2L2A cloud_mask (224 crop): clear = land, water, snow
    .venv  gen --model TAG --cond C [--sample K] [--cells ...]      GPU (Titan X): tokens per cell
    .venv  gate-prompt                        GPU, G1: this script's prompts against M1' s42's stored nc1 CE
    .venv  gate-repeat --model TAG            GPU, G3: a first batch repeats bit for bit; another seed differs
    mor    decode --cond C                    GPU: TerraMind's decoder (cond `truth`: every date's true tokens)
    mor    tmgen --sample K                   GPU: TerraMind-B from tokens on the gap fill's rows (seed base 1000 + 100 K)
    mor    score [--conds ...]                CPU: per scene errors in physical units
    mor    gate-scorer                        CPU, G5
    any    gate-source                        CPU, G4 (a reading, never a stop): does another location's context lose?
    any    read [--part 1|2]                  CPU: the rule's questions and sentences
    any    selftest                           CPU: every sentence on planted numbers
G2 (the cache with lattice positions, and its control) runs inside every `gen`, on each cell's first batch.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
for _p in (REPO, REPO / "eo", REPO / "eo/scripts", HERE.parent, HERE.parents[1] / "generation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import onemodel_gen as OG  # noqa: E402   (numpy only at import)

OUT = Path(os.environ.get("OMT_OUT", "/data/enric/generations/onemodel_time"))
VAL = "/data/enric/data/TerraMesh/val_clean"
META = "/data/enric/data/TerraMesh/val_metadata.parquet"
GPU = OG.GPU
CELLS = ["left_out:S2L2A", "left_out:S1GRD", "left_out:NDVI", "forecast:S2L2A", "forecast:S1GRD", "forecast:NDVI",
         "gap_fill:S2L2A", "gap_fill:NDVI"]
LAYOUT = {"left_out": "t.left_out", "forecast": "t.forecast", "gap_fill": "t.gap_fill"}
MODS = ("S2L2A", "S1GRD", "NDVI")
N_LOC, CLOUD_MAX, SEED0, BATCH, TOP_P = 288, 0.05, 2000, 32, OG.TOP_P
M_TASK, M_MEAN, FLOOR, BOOT, BOOT_SEED = OG.M_TASK, OG.M_MEAN, OG.FLOOR, OG.BOOT, 0
CACHE_TOL, CONTROL_MIN = OG.CACHE_TOL, OG.CONTROL_MIN
GAP = ["gap_fill:S2L2A", "gap_fill:NDVI"]
DATED = [c for c in CELLS if c not in GAP]
CLEAR = (0, 1, 2)          # cloud_mask's land, water, snow (the orchestrator's check, time_baselines_256.py)
# derived conditions: a pixel mean of decoded images (score); "the average of three networks" decides, one network's
# three samples stand beside
# each network draws its own random numbers: seed 42 at sample 0, 43 at 1, 44 at 2 (c-consistency, 27 Dec: at one
# index two networks share 29-51% of their tokens)
AVG = {"m1_avg3": ["m1_s42_time_k0", "m1_s43_time_k1", "m1_s44_time_k2"],
       "m1s42_avg3": ["m1_s42_time_k0", "m1_s42_time_k1", "m1_s42_time_k2"],
       "eh_avg3": ["eh_s42_time_k0", "eh_s43_time_k1", "eh_s44_time_k2"]}
PART1 = {"m1": ["m1_s42_time_k0", "m1_s43_time_k1", "m1_s44_time_k2"], "m1_avg3": ["m1_avg3"],
         "m1s42": ["m1_s42_time_k0", "m1_s42_time_k1", "m1_s42_time_k2"], "m1s42_avg3": ["m1s42_avg3"],
         "m1s42_k0": ["m1_s42_time_k0"], "m1_alone": ["m1_s42_alone_k0", "m1_s43_alone_k1", "m1_s44_alone_k2"],
         "base": ["base_time_k0"], "base_alone": ["base_alone_k0"], "swap": ["m1_s42_swap_k0"],
         "tmb": ["tmb_k0", "tmb_k1", "tmb_k2"]}
PART2 = {"eh": ["eh_s42_time_k0", "eh_s43_time_k1", "eh_s44_time_k2"], "eh_avg3": ["eh_avg3"]}
RULES = ("nearest", "meanclr", "nearest_raw", "mean_raw", "meanclr_raw")
BASELINES = RULES
LABEL = {"m1": "M1′", "eh": "E-half", "base": "the base"}


def sha(p) -> str:
    return OG.sha(Path(p))


now, dump = OG.now, OG.dump


def cell_parts(c: str):
    task, tgt = c.split(":")
    return task, tgt


# ====================================================================================== rows (.venv, CPU)
def locations288():
    """(ids in the index, groups, names, row quads, in-256's-group flags), dev order, Step 0's 256 left out."""
    from eo.data.temporal_index import load_temporal_index
    from eo.data.temporal_split import load_temporal_split
    from eo.eval import temporal as T
    index = load_temporal_index(VAL)
    dev = load_temporal_split(VAL)["dev"]
    idx256 = np.sort(np.random.default_rng(T.STEP0_SEED).permutation(len(dev["locations"]))[:T.STEP0_N])
    rest = np.setdiff1d(np.arange(len(dev["locations"])), idx256)
    line = {tuple(int(r) for r in quad): i for i, quad in enumerate(index.locations)}
    ids = np.asarray([line[tuple(int(r) for r in dev["rows"][k])] for k in rest], dtype=np.int64)
    groups = np.asarray(dev["groups"], dtype=np.int64)
    g256 = set(groups[idx256].tolist())
    return (ids, groups[rest], [dev["locations"][k] for k in rest], np.asarray(dev["rows"], dtype=np.int64)[rest],
            np.isin(groups[rest], list(g256)), index, ids_of_256(index, dev, idx256, line))


def ids_of_256(index, dev, idx256, line):
    return np.asarray([line[tuple(int(r) for r in dev["rows"][k])] for k in idx256], dtype=np.int64)


def cmd_rows(a) -> int:
    import pandas as pd
    from eo.eval import temporal as T
    ids, groups, names, quads, near256, index, ids256 = locations288()
    doc = T.load_layouts("nc1")
    temporal, _ = T.dev_temporal(VAL, vocab="nc")
    md = pd.read_parquet(META, columns=["zarr", "cloud_cover", "S2_time", "S1_time"])
    ti = pd.read_parquet(f"{VAL}/tok_index.parquet", columns=["stem"])
    checks = {}
    checks["metadata rows are the token rows"] = bool((md["zarr"].str.replace(".zarr.zip", "", regex=False).values
                                                      == ti["stem"].values).all())
    checks["288 locations"] = len(ids) == N_LOC and len(set(ids.tolist())) == N_LOC
    checks["none of Step 0's 256"] = not set(ids.tolist()) & set(ids256.tolist())
    checks["all in the dev set"] = set(ids.tolist()) <= set(int(x) for x in temporal.location_ids)
    checks["none on the test side"] = not set(ids.tolist()) & set(int(x) for x in temporal.test_ids)
    checks["quads chronological in S2 time"] = bool(all(
        (np.diff(pd.to_datetime(md["S2_time"].values[q]).values.astype("datetime64[s]").astype(np.int64)) > 0).all()
        for q in quads))
    cells = {}
    for c in CELLS:
        task, tgt = cell_parts(c)
        e = doc["layouts"][LAYOUT[task]]
        t = np.asarray([T.target_date(e, i, tgt) for i in range(N_LOC)], dtype=np.int64)
        when = pd.to_datetime(md["S1_time" if tgt == "S1GRD" else "S2_time"].values)
        others = [[u for u in range(4) if u != t[i] and (task != "forecast" or u < 3)] for i in range(N_LOC)]
        near = []
        for i in range(N_LOC):
            d0 = when[quads[i, t[i]]]
            near.append(min(others[i], key=lambda u: (abs((when[quads[i, u]] - d0).total_seconds()), u)))
        near = np.asarray(near, dtype=np.int64)
        rows = quads[np.arange(N_LOC), t]
        cloud = md["cloud_cover"].values[rows].astype(float)
        clear = np.ones(N_LOC, bool) if tgt == "S1GRD" else cloud <= CLOUD_MAX
        partner = []
        for i in range(N_LOC):    # another location, half the list away, outside this one's 5-km group
            j = next(j % N_LOC for j in range(i + N_LOC // 2, i + 2 * N_LOC) if groups[j % N_LOC] != groups[i])
            partner.append(j)
        cells[c] = {"t": t.tolist(), "rows": rows.tolist(), "nearest": near.tolist(),
                    "nearest_rows": quads[np.arange(N_LOC), near].tolist(), "others": others,
                    "cloud_cover": cloud.tolist(), "decides": clear.tolist(), "partner": partner}
        checks[f"{c}: the nearest date is another date"] = bool((near != t).all())
        checks[f"{c}: forecast reads dates 0-2 only"] = task != "forecast" or bool((t == 3).all() and (near <= 2).all())
        checks[f"{c}: partners are other locations of other groups"] = bool(all(groups[p] != groups[i] for i, p in enumerate(partner)))
    # the true tokens of every (location, date, modality), raw codebook indices
    from eo.data import temporal_vocab_nc as TVL
    V = TVL.layout(TVL.NAME)
    tok = np.zeros((N_LOC, 4, len(MODS), 196), dtype=np.uint16)
    for i in range(N_LOC):
        for u in range(4):
            for j, m in enumerate(MODS):
                ch = temporal.base._load_chunk(m, int(quads[i, u])).numpy()
                tok[i, u, j] = ch[1:-1] - V.get_modality(m).codebook_offset
    checks["true tokens in their slots"] = bool(tok.max() < 15360)
    control = dict(checks); control["none of Step 0's 256"] = not set(ids256[:1].tolist()) <= set(ids256.tolist())
    res = {"ok": all(checks.values()) and not all(control.values()), "checks": checks, "control_fires": not all(control.values()),
           "locations": ids.tolist(), "groups": groups.tolist(), "names": names, "quads": quads.tolist(),
           "in_a_group_of_the_256": near256.tolist(), "cells": cells, "layouts_sha256": T.canonical_sha(doc),
           "n_groups": int(len(set(groups.tolist()))), "n_own_groups": int((~near256).sum()),
           "decides": {c: int(np.sum(cells[c]["decides"])) for c in CELLS}, "code_sha256": sha(HERE), "made": now()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "truth.tmp.npz", tokens=tok, locations=ids)
    os.replace(OUT / "truth.tmp.npz", OUT / "truth.npz")
    dump(OUT / "rows.json", res)
    print({k: v for k, v in res.items() if k in ("ok", "checks", "control_fires", "n_groups", "n_own_groups", "decides")})
    return 0 if res["ok"] else 1


def rows_doc() -> dict:
    r = json.loads((OUT / "rows.json").read_text())
    if not r["ok"]:
        raise SystemExit("rows.json did not pass")
    return r


# ====================================================================================== prompts (.venv)
def blocks_for(cell: str, t: int, cond: str, doc):
    from eo.eval import temporal as T
    task, tgt = cell_parts(cell)
    if cond in ("time", "swap"):
        return T.layout_blocks(doc["layouts"][LAYOUT[task]], tgt, int(t))
    if cond == "alone":            # the gap fill only: that day's S1GRD, TerraMind-B's input, as one scene
        if task != "gap_fill":
            raise SystemExit("`alone` is for the gap fill only (the rule): for the other cells it would mean elevation only")
        return T.without_dates(T.parse_blocks(f"S1GRD@{t} {tgt}@{t}"))
    raise SystemExit(f"condition {cond!r}")


def sequence(temporal, doc, cell, i, cond, R):
    """The TaskSequence of location i (of the 288) for a cell and condition; swap takes every other date's image
    blocks from the location's partner (same blocks, so the same widths and positions)."""
    from eo.data.temporal_dataset import DATE, STATICS_NC
    from eo.eval import temporal as T
    c = R["cells"][cell]
    t, loc = int(c["t"][i]), int(R["locations"][i])
    blocks = blocks_for(cell, t, cond, doc)
    ts = T.task_sequence(temporal, loc, blocks)
    if cond != "swap":
        return ts
    other = T.task_sequence(temporal, int(R["locations"][c["partner"][i]]), blocks)
    full = {k: v.clone() for k, v in ts.full.items()}
    for b, s in zip(blocks[:-1], T.block_starts(blocks)[:-1]):
        if b.modality == DATE or b.modality in STATICS_NC or b.t == t:
            continue
        w = T.block_width(b)
        if not (full["modality_ids"][s:s + w] == other.full["modality_ids"][s:s + w]).all():
            raise SystemExit(f"swap: {b} differs in modality between the two sequences")
        full["input_ids"][s:s + w] = other.full["input_ids"][s:s + w]
        full["labels"][s:s + w] = other.full["labels"][s:s + w]
    return T._with(ts, full)


def target_slot(tgt):
    from eo.data import temporal_vocab_nc as TVL
    i = TVL.layout(TVL.NAME).get_modality(tgt)
    return i.codebook_offset, i.codebook_size


# ====================================================================================== generation (.venv, GPU)
def card():
    import torch
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GPU}")
    return torch.cuda.get_device_name(0)


def cond_name(model: str, cond: str, k: int) -> str:
    return f"{model}_{cond}_k{k}"


def cmd_gen(a) -> int:
    import torch
    from eo.eval import temporal as T
    from eo.generate.cached import cache_check, sample
    gpu, R = card(), rows_doc()
    doc = T.load_layouts("nc1")
    if T.canonical_sha(doc) != R["layouts_sha256"]:
        raise SystemExit("the nc1 layouts changed since rows.json")
    truth = np.load(OUT / "truth.npz")["tokens"]
    temporal, _ = T.dev_temporal(VAL, vocab="nc")
    model = OG.load_model(a.model)
    T.check_layout(model, temporal)
    name = cond_name(a.model, a.cond, a.sample)
    d = OUT / "gen" / name
    d.mkdir(parents=True, exist_ok=True)
    for cell in a.cells or (GAP if a.cond == "alone" else CELLS):
        if (d / f"{cell}.json").exists():
            continue
        task, tgt = cell_parts(cell)
        off, size = target_slot(tgt)
        j = MODS.index(tgt)
        c = R["cells"][cell]
        seqs = [sequence(temporal, doc, cell, i, a.cond, R) for i in range(N_LOC)]
        tru = np.stack([truth[i, int(c["t"][i]), j] for i in range(N_LOC)]).astype(np.int64)
        for i, ts in enumerate(seqs):     # the target the prompt leads to is this location's own block at t
            x0, x1 = ts.target_tokens
            if not np.array_equal(ts.full["input_ids"][x0:x1].numpy() - off, tru[i]):
                raise SystemExit(f"{cell} location {i}: the sequence's target is not the stored true block")
        order = sorted(range(N_LOC), key=lambda i: (int(seqs[i].prompt["input_ids"].shape[0]), i))
        toks = np.zeros((N_LOC, 196), dtype=np.uint16)
        mass, checks, tg, b = np.zeros(N_LOC), [], time.time(), 0
        base = SEED0 + 100 * a.sample
        torch.cuda.reset_peak_memory_stats()
        k = 0
        while k < N_LOC:
            L = int(seqs[order[k]].prompt["input_ids"].shape[0])
            part = [i for i in order[k:k + BATCH] if int(seqs[i].prompt["input_ids"].shape[0]) == L]
            P = torch.stack([seqs[i].prompt["input_ids"] for i in part]).cuda()
            pos = torch.stack([seqs[i].prompt["position_ids"] for i in part]).cuda()
            if b == 0:    # G2: the cache with this layout's positions, and a control that must disagree
                cont = torch.from_numpy(tru[part[:4], :4] + off).cuda()
                ok = cache_check(model, P[:4], cont, position_ids=pos[:4])["max_abs_logit_diff"]
                ctl = cache_check(model, P[:4], cont, position_ids=pos[:4], decode_offset=1)["max_abs_logit_diff"]
                checks.append({"cache_check": ok, "control_offset_1": ctl})
                if not (ok < CACHE_TOL and ctl > CONTROL_MIN):
                    raise SystemExit(f"{name} {cell}: cache check {ok:.2e}, control {ctl:.2f}")
            x, m = sample(model, P, tgt, temperature=1.0, top_p=TOP_P, seed=base + b, position_ids=pos)
            toks[part] = x.cpu().numpy().astype(np.uint16)
            mass[part] = m.cpu().numpy()
            k += len(part)
            b += 1
        np.savez(d / f"{cell}.tmp.npz", locations=np.asarray(R["locations"]), t=np.asarray(c["t"]), rows=np.asarray(c["rows"]),
                 tokens=toks.reshape(-1, 14, 14), truth=tru.astype(np.uint16).reshape(-1, 14, 14))
        os.replace(d / f"{cell}.tmp.npz", d / f"{cell}.npz")
        dump(d / f"{cell}.json", {"cond": name, "model": a.model, "checkpoint": OG.MODELS[a.model][0], "condition": a.cond,
                                  "seed_base": base, "batches": b, "batch": BATCH, "top_p": TOP_P, "temperature": 1.0,
                                  "prompt_lengths": sorted({int(s.prompt["input_ids"].shape[0]) for s in seqs}),
                                  "gpu": gpu, "cache": checks, "token_accuracy": float((toks == tru).mean()),
                                  "slot_mass": float(mass.mean()), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                  "seconds": round(time.time() - tg, 1), "code_sha256": sha(HERE)})
        print(f"{now()} {name} {cell}: {time.time() - tg:.0f} s", flush=True)
    return 0


def cmd_gate_prompt(a) -> int:
    """G1: on 8 of Step 0's 256, this script's sequences (task_sequence on nc1's layouts) score the true target as
    M1' s42's stored nc1 reading did, within 1e-4 per location. Control: the target's date moved by 36 bins (half a year)
    must move at least one location's CE by more than 0.1."""
    from eo.eval import temporal as T
    gpu = card()
    stored = Path("/data/enric/reports/paper_c/thread1/c13/read/temporal/t1m1r_s42/checkpoint-3067/units")
    doc = T.load_layouts("nc1")
    temporal, index = T.dev_temporal(VAL, vocab="nc")
    model = OG.load_model("m1_s42")
    out, ok, ctl_moves = {}, True, []
    for cell in ("left_out:S2L2A", "forecast:S1GRD", "gap_fill:NDVI"):
        task, tgt = cell_parts(cell)
        z = np.load(stored / f"{LAYOUT[task]}__{tgt}.npz")
        locs, ts_, ce = z["locations"][:8], z["t"][:8], z["ce"][:8]
        e = doc["layouts"][LAYOUT[task]]
        seqs = [T.task_sequence(temporal, int(l), T.layout_blocks(e, tgt, int(t))) for l, t in zip(locs, ts_)]
        # batch 1: four full prompts' logits over the vocabulary do not fit the Titan X (out of memory on 27 Dec, 09:33)
        mine = T.score_target(model, [T.scored(s) for s in seqs], tgt, 1)["ce"]
        moved = T.score_target(model, [T.scored(T.move_dates(s, "target", 36, 0)) for s in seqs], tgt, 1)["ce"]
        diff, mv = float(np.abs(mine - ce).max()), float(np.abs(moved - ce).max())
        out[cell] = {"max_abs_diff": diff, "control_max_abs_diff": mv, "stored": ce.tolist(), "here": mine.tolist()}
        ok &= diff < 1e-4
        ctl_moves.append(mv)
    res = {"ok": bool(ok and max(ctl_moves) > 0.1), "cells": out, "control_fires": bool(max(ctl_moves) > 0.1), "gpu": gpu,
           "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "gate_prompt.json", res); print(res)
    return 0 if res["ok"] else 1


def cmd_gate_repeat(a) -> int:
    """G3: gen's first batch of a cell, sampled again here, equals the stored tokens bit for bit; seed + 100 differs on
    more than half the tokens."""
    import torch
    from eo.eval import temporal as T
    from eo.generate.cached import sample
    gpu, R = card(), rows_doc()
    doc = T.load_layouts("nc1")
    temporal, _ = T.dev_temporal(VAL, vocab="nc")
    model = OG.load_model(a.model)
    res = {"model": a.model, "cells": {}}
    for cell in ("left_out:S2L2A", "gap_fill:NDVI"):
        task, tgt = cell_parts(cell)
        z = np.load(OUT / "gen" / cond_name(a.model, "time", 0) / f"{cell}.npz")
        seqs = [sequence(temporal, doc, cell, i, "time", R) for i in range(N_LOC)]
        order = sorted(range(N_LOC), key=lambda i: (int(seqs[i].prompt["input_ids"].shape[0]), i))
        L = int(seqs[order[0]].prompt["input_ids"].shape[0])
        part = [i for i in order[:BATCH] if int(seqs[i].prompt["input_ids"].shape[0]) == L]
        P = torch.stack([seqs[i].prompt["input_ids"] for i in part]).cuda()
        pos = torch.stack([seqs[i].prompt["position_ids"] for i in part]).cuda()
        x0, _ = sample(model, P, tgt, temperature=1.0, top_p=TOP_P, seed=SEED0, position_ids=pos)
        x1, _ = sample(model, P, tgt, temperature=1.0, top_p=TOP_P, seed=SEED0 + 100, position_ids=pos)
        st = z["tokens"].reshape(N_LOC, -1)[part]
        res["cells"][cell] = {"repeats_bit_for_bit": bool(np.array_equal(x0.cpu().numpy().astype(np.uint16), st)),
                              "control_disagreement": float((x1.cpu().numpy().astype(np.uint16) != st).mean())}
    res["ok"] = all(v["repeats_bit_for_bit"] and v["control_disagreement"] > 0.5 for v in res["cells"].values())
    res.update(gpu=gpu, code_sha256=sha(HERE), made=now())
    dump(OUT / f"gate_repeat_{a.model}.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== decode and TerraMind-B (mor, GPU)
def decode_seed(cond: str) -> int:
    """The decoder's noise seed (27 Dec, the orchestrator; rule C16.GT, Decoder noise): a condition with a sample index k (…_k<k>,
    tmb_k<k>) is decoded with seed k, so the three networks, drawn at samples 0, 1 and 2, no longer share the decoder's noise scene by
    scene and their average reduces it, as the simple rule's dates already do. The true tokens keep seed 0 (TM.DECODE_SEED), so what
    was decoded before the change (truth; m1_s42_time_k0) is unchanged."""
    m = re.search(r"_k(\d+)$", cond)
    return int(m.group(1)) if m else 0


def decode_tokens(T_, g, seed: int = 0):
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import tokenizers as TK
    tok, outs = TK.build(T_, device=TK.DEVICE), []
    with torch.no_grad():
        for i in range(0, len(g), TM.BATCH):
            outs.append(TK.decode(tok, torch.from_numpy(np.asarray(g[i:i + TM.BATCH], dtype=np.int64)).to(TK.DEVICE),
                                  timesteps=TM.STEPS, seed=TM.DECODE_SEED + seed).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float16)


def cmd_decode(a) -> int:
    import tm_compare_eval as TM
    gpu = TM.D.assert_gpu(False)
    if a.cond == "truth":          # every date's true tokens of every location: the top, the nearest date, the mean
        z = np.load(OUT / "truth.npz")["tokens"]
        for j, m in enumerate(MODS):
            f = OUT / "decoded" / "truth" / f"{m}.npy"
            if f.exists():
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            x = decode_tokens(m, z[:, :, j].reshape(-1, 14, 14))
            np.save(f.with_suffix(".tmp.npy"), x.reshape((N_LOC, 4) + x.shape[1:])); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} decoded truth {m}: {time.time() - t0:.0f} s ({gpu})", flush=True)
        return 0
    for cell in CELLS:
        src = OUT / "gen" / a.cond / f"{cell}.npz"
        if a.cond.startswith("tmb_k"):
            if cell not in GAP:
                continue
            src = OUT / f"tmgen_k{int(a.cond[5:])}" / "tm_base_tok" / f"S1GRD-{cell_parts(cell)[1]}.npz"
        f = OUT / "decoded" / a.cond / f"{cell}.npy"
        if f.exists() or not src.exists():
            continue
        z = np.load(src)
        if not np.array_equal(np.asarray(z["rows"]), np.asarray(rows_doc()["cells"][cell]["rows"])):
            raise SystemExit(f"{a.cond} {cell}: rows differ")
        f.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        x = decode_tokens(cell_parts(cell)[1], np.asarray(z["tokens"], dtype=np.int64).reshape(-1, 14, 14), seed=decode_seed(a.cond))
        np.save(f.with_suffix(".tmp.npy"), x); os.replace(f.with_suffix(".tmp.npy"), f)
        print(f"{now()} decoded {a.cond} {cell} (decoder seed {decode_seed(a.cond)}): {time.time() - t0:.0f} s ({gpu})", flush=True)
    return 0


def cmd_tmgen(a) -> int:
    import tm_compare_eval as TM
    R = rows_doc()
    g = OUT / f"tmgen_k{a.sample}"
    g.mkdir(parents=True, exist_ok=True)
    dump(g / "rows.json", {"token_set": "clean", "n": N_LOC, "eval_split": "val dev, C16.GT's 288",
                           "rows": {f"S1GRD-{cell_parts(c)[1]}": R["cells"][c]["rows"] for c in GAP}})
    TM.GEN, TM.TM_SEED = g, 1000 + 100 * a.sample     # C16.G's tm_base_tok and tmgen: its code, sampler and decoder
    return TM.terramind_cmd(argparse.Namespace(models=["tm_base_tok"]))


def cmd_clouds(a) -> int:
    """Every date's S2L2A cloud_mask of the 288 (224 centre crop), from val's raw files (the mask does not depend on the
    offset), as `clear` = land, water or snow (CLEAR). Checks: every row found; at most 1 in 10 of the scenes with no
    pixel clear has a cloud_cover of 0 (on 27 Dec: 1 of 13, all of its pixels code 3, against the scalar's 0); control:
    the scenes with cloud_cover 0 are under 5% not clear on average."""
    import io as _io
    import tarfile
    import pandas as pd
    from terramesh_tok import io as tio, preprocess as P
    R = rows_doc()
    quads = np.asarray(R["quads"], dtype=np.int64)
    flat = quads.reshape(-1)
    idx = pd.read_parquet(f"{VAL}/tok_index.parquet").set_index("row")
    meta = pd.read_parquet(META, columns=["cloud_cover"])
    stems = idx.loc[flat, "stem"].values
    pos = {st: k for k, st in enumerate(stems)}
    cm = np.full((len(flat), 224, 224), 255, dtype=np.uint8)
    seen = np.zeros(len(flat), bool)
    for shard, g in idx.loc[flat].groupby("source_shard"):
        want = set(g.stem)
        with tarfile.open(f"/data/enric/data/TerraMesh/val/S2L2A/{shard}") as tf:
            for m in tf:
                st = m.name[:-len(".zarr.zip")]
                if st not in want:
                    continue
                c = np.squeeze(tio._decode_zarr_zip(tf.extractfile(m).read(), key="cloud_mask"))
                c = c[None] if c.ndim == 2 else c
                for k in [k for k, x in enumerate(stems) if x == st]:
                    cm[k] = P.center_crop(c)[0]; seen[k] = True
                want.discard(st)
                if not want:
                    break
        if want:
            raise SystemExit(f"{shard}: {len(want)} rows not found")
    clear = np.isin(cm, CLEAR)
    cc = meta["cloud_cover"].values[flat]
    share = 1 - clear.reshape(len(flat), -1).mean(1)
    checks = {"every row found": bool(seen.all()), "mask values known": bool(set(np.unique(cm).tolist()) <= set(range(16))),
              "at most 1 in 10 scenes with nothing clear has cloud_cover 0": bool((cc[share == 1] == 0).mean() <= 0.1),
              "control: scenes with cloud_cover 0 are mostly clear": bool(share[cc == 0].mean() < 0.05)}
    np.savez(OUT / "clouds.tmp.npz", clear=clear.reshape(quads.shape + (224, 224)), values=cm.reshape(quads.shape + (224, 224)))
    os.replace(OUT / "clouds.tmp.npz", OUT / "clouds.npz")
    res = {"ok": all(checks.values()), "checks": checks, "nothing clear": int((share == 1).sum()),
           "nothing clear with cloud_cover 0": int(((share == 1) & (cc == 0)).sum()), "values": {int(v): int(n) for v, n in zip(*np.unique(cm, return_counts=True))},
           "share_not_clear": {"cloud_cover <= 0.05": float(share[cc <= CLOUD_MAX].mean()), "above": float(share[cc > CLOUD_MAX].mean())},
           "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "clouds.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== score (mor, CPU)
RULE_CONDS = ("top", "wrong") + RULES
CLEAR2 = ("top", "wrong", "nearest", "m1_s42_time_k0", "m1_s43_time_k1", "m1_s44_time_k2")


def raw_all(mod: str):
    """(288, 4, C, 224, 224) float32 rasters in physical units (val_clean's: S2 without the offset, NDVI from it), every
    date of every location, written once by chunks and read memory-mapped."""
    import tm_compare_eval as TM
    from terramesh_tok import preprocess as P
    f = OUT / "raw" / f"{mod}.npy"
    if not f.exists():
        quads = np.asarray(rows_doc()["quads"], dtype=np.int64)
        f.parent.mkdir(parents=True, exist_ok=True)
        arr = None
        for i in range(0, N_LOC, 24):
            rr = quads[i:i + 24].reshape(-1)
            x = np.stack([P.center_crop(r[0] if r.ndim == 4 else r).astype(np.float32)
                          for r in TM.D.read_rasters(mod, rr, "clean")]) * TM.SCALE.get(mod, 1.0)
            if arr is None:
                arr = np.lib.format.open_memmap(f.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32,
                                                shape=(N_LOC, 4) + x.shape[1:])
            arr[i:i + 24] = x.reshape((-1, 4) + x.shape[1:])
        arr.flush(); del arr
        os.replace(f.with_suffix(".tmp.npy"), f)
    return np.load(f, mmap_mode="r")


def weights(cell: str, i: int, others) -> np.ndarray:
    """(len(others), 1, 224, 224): at each pixel the other dates whose own cloud_mask says clear, all of them where none
    does; S1GRD: all."""
    if cell_parts(cell)[1] == "S1GRD":
        return np.ones((len(others), 1, 224, 224))
    global _CLEAR
    if _CLEAR is None:
        _CLEAR = np.load(OUT / "clouds.npz")["clear"]
    co = _CLEAR[i, others][:, None]
    return np.where(co.any(0, keepdims=True), co, True).astype(np.float64)


_CLEAR = None


def wmean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(x)
    num, den = (np.where(ok, x, 0.0) * w).sum(0), (w * ok).sum(0)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def scene_err(q, r) -> np.ndarray:
    """OG.errors' first three columns for one scene; a pixel the prediction leaves NaN (a raw rule over S1's fill) drops
    out too (a model's image has none)."""
    ok = ~np.isnan(r) & ~np.isnan(q)
    d = (np.asarray(q, np.float64) - np.asarray(r, np.float64))[ok]
    return np.array([np.abs(d).sum(), (d ** 2).sum(), ok.sum(), np.nan])


def predictions(cell: str, cond: str):
    """A function i -> the physical image condition `cond` gives for location i of `cell`, or None if it is missing."""
    import tm_compare_eval as TM
    R = rows_doc()
    c = R["cells"][cell]
    T_ = cell_parts(cell)[1]
    raw = raw_all(T_)
    t, near, oth = np.asarray(c["t"]), np.asarray(c["nearest"]), c["others"]
    phys = lambda z: TM.physical(np.asarray(z, dtype=np.float32)[None], T_)[0]  # noqa: E731
    if cond in ("top", "wrong", "nearest", "meanclr"):
        tr = np.load(OUT / "decoded" / "truth" / f"{T_}.npy", mmap_mode="r")
        if cond == "top":
            return lambda i: phys(tr[i, t[i]])
        if cond == "wrong":
            return lambda i: phys(tr[(i + N_LOC // 2) % N_LOC, t[(i + N_LOC // 2) % N_LOC]])
        if cond == "nearest":
            return lambda i: phys(tr[i, near[i]])
        return lambda i: wmean(np.stack([phys(tr[i, u]) for u in oth[i]]).astype(np.float64), weights(cell, i, oth[i]))
    if cond == "nearest_raw":
        return lambda i: raw[i, near[i]]
    if cond == "mean_raw":
        return lambda i: wmean(np.asarray(raw[i, oth[i]], np.float64), np.ones((len(oth[i]), 1, 1, 1)))
    if cond == "meanclr_raw":
        return lambda i: wmean(np.asarray(raw[i, oth[i]], np.float64), weights(cell, i, oth[i]))
    members = AVG.get(cond, [cond])
    srcs = [OUT / "decoded" / m / f"{cell}.npy" for m in members]
    if not all(x.exists() for x in srcs):
        return None
    arrs = [np.load(x, mmap_mode="r") for x in srcs]
    return lambda i: np.mean([phys(z[i]) for z in arrs], axis=0)


def cmd_score(a) -> int:
    conds = a.conds or (sorted(x.name for x in (OUT / "decoded").glob("*") if x.is_dir() and x.name != "truth")
                        + sorted(AVG))
    for cell in CELLS:
        T_ = cell_parts(cell)[1]
        t = np.asarray(rows_doc()["cells"][cell]["t"])
        raw = raw_all(T_)
        for cond in list(RULE_CONDS) + list(conds):
            f = OUT / "score" / cond / f"{cell}.npy"
            if f.exists():
                continue
            pr = predictions(cell, cond)
            if pr is None:
                continue
            m = np.stack([scene_err(pr(i), raw[i, t[i]]) for i in range(N_LOC)])
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_suffix(".tmp.npy"), m); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} scored {cond} {cell}", flush=True)
        if T_ == "S1GRD":
            continue
        # beside Q1's first comparison: only the pixels clear at t and in the nearest date (CLEAR2)
        near = np.asarray(rows_doc()["cells"][cell]["nearest"])
        clear = np.load(OUT / "clouds.npz")["clear"]
        for cond in CLEAR2:
            f = OUT / "score_clear2" / cond / f"{cell}.npy"
            if f.exists():
                continue
            pr = predictions(cell, cond)
            if pr is None:
                continue
            def ref(i):
                r = np.array(raw[i, t[i]], dtype=np.float64)
                r[:, ~(clear[i, t[i]] & clear[i, near[i]])] = np.nan
                return r
            m = np.stack([scene_err(pr(i), ref(i)) for i in range(N_LOC)])
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_suffix(".tmp.npy"), m); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} scored {cond} {cell} on pixels clear at both dates", flush=True)
    return 0


def cmd_gate_scorer(a) -> int:
    """G5: the decoded truth beats the rolled truth on every cell; the raw nearest date's MAE recomputed here in one pass
    over the rasters equals the stored score within 1e-6. Control: the same against rows rolled by one must differ.
    Also: the cloud-aware mean equals the plain mean where every date is clear (S1GRD: always), on the first location."""
    bad, out = [], {}
    for cell in CELLS:
        T_ = cell_parts(cell)[1]
        c = rows_doc()["cells"][cell]
        top, wrong, nr = (np.load(OUT / "score" / x / f"{cell}.npy") for x in ("top", "wrong", "nearest_raw"))
        mt, mw = top[:, 0].sum() / top[:, 2].sum(), wrong[:, 0].sum() / wrong[:, 2].sum()
        raw = raw_all(T_)
        t, near = np.asarray(c["t"]), np.asarray(c["nearest"])
        ref = np.stack([raw[i, t[i]] for i in range(N_LOC)]).astype(np.float64)
        nn = np.stack([raw[i, near[i]] for i in range(N_LOC)]).astype(np.float64)
        ok = ~np.isnan(ref) & ~np.isnan(nn)
        here = np.abs(nn - ref)[ok].sum() / ok.sum()
        rl = np.roll(nn, 1, axis=0); ok2 = ~np.isnan(ref) & ~np.isnan(rl)
        ctl = np.abs(rl - ref)[ok2].sum() / ok2.sum()
        stored = nr[:, 0].sum() / nr[:, 2].sum()
        x = np.asarray(raw[0, c["others"][0]], np.float64)
        plain = np.nanmean(x, 0); w = np.ones((len(c["others"][0]), 1, 224, 224))
        same = bool(np.allclose(wmean(x, w), plain, equal_nan=True))
        out[cell] = {"mae_top": float(mt), "mae_wrong": float(mw), "nearest_raw": float(stored), "recomputed": float(here),
                     "control": float(ctl), "weighted_mean_with_unit_weights_is_the_mean": same}
        if not mt < mw:
            bad.append(f"{cell}: the top does not beat the rolled truth")
        if abs(here / stored - 1) > 1e-6:
            bad.append(f"{cell}: the raw nearest date's MAE {here:.6g} against {stored:.6g}")
        if abs(ctl / stored - 1) < 1e-3:
            bad.append(f"{cell}: the control does not fire")
        if not same:
            bad.append(f"{cell}: the weighted mean with unit weights is not the mean")
    res = {"ok": not bad, "fails": bad, "cells": out, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "gate_scorer.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== the read (CPU, numpy)
def group_draws(groups: np.ndarray, seed: int) -> np.ndarray:
    """(BOOT, L) location weights from a bootstrap over the 5-km groups, one draw shared by every cell."""
    u, gi = np.unique(groups, return_inverse=True)
    G = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT).astype(float)
    return G[:, gi]


def load(groups: dict, subset: str = "decides", R=None, score=None) -> dict:
    """{cell: C16.G's per-pair structure}: g (group mean), members, ceil, wrong, W, with the locations outside the subset
    holding zero error and zero pixels (so they drop out of every pooled MAE)."""
    R = R or rows_doc()
    W0 = group_draws(np.asarray(R["groups"]), BOOT_SEED)
    own = ~np.asarray(R["in_a_group_of_the_256"])
    S = {}
    ld = score or (lambda c, cell: np.load(OUT / "score" / c / f"{cell}.npy"))
    for cell in CELLS:
        dec = np.asarray(R["cells"][cell]["decides"])
        mask = {"decides": dec, "all": np.ones(N_LOC, bool), "own_groups": own & dec}[subset]
        pl = lambda m: np.where(mask[:, None], m[:, [0, 2]], 0.0)  # noqa: E731
        have = {}
        for g, ms in groups.items():
            got = []
            for c in ms:
                try:
                    got.append(pl(ld(c, cell)))
                except FileNotFoundError:
                    pass
            if got and len(got) == len(ms):
                have[g] = got
        S[cell] = {"W": W0, "ceil": pl(ld("top", cell)), "wrong": pl(ld("wrong", cell)), "members": have,
                   "g": {g: np.mean(v, axis=0) for g, v in have.items()}, "n": int(mask.sum())}
    return S


ORDER = ["ahead", "higher, by an amount not resolved against the margin", "higher, by less than the margin", "level",
         "lower, by less than the margin", "lower, by an amount not resolved against the margin", "behind", "not resolved",
         "seed-dependent"]
HIGHER = ("ahead", "higher, by an amount not resolved against the margin", "higher, by less than the margin")
LOWER = ("behind", "lower, by an amount not resolved against the margin", "lower, by less than the margin")
NICE = {c: {"left_out": "a season left out", "forecast": "a forecast", "gap_fill": "an optical gap filled"}[cell_parts(c)[0]]
        + f" ({cell_parts(c)[1]})" for c in CELLS}


def by_cell(c: dict, cells: list) -> str:
    t, by = c["tasks"], {}
    for p in cells:
        by.setdefault(t[p]["verdict"], []).append(f"{NICE[p]} {t[p]['delta']:+.3f} [{t[p]['ci95'][0]:+.3f}, {t[p]['ci95'][1]:+.3f}]")
    return " By cell: " + "; ".join(f"{v} on {', '.join(by[v])}" for v in ORDER if v in by) + "."


def span(c: dict, what: str) -> str:
    lo, hi = c["mean"]["ci95"]
    return f"mean Δ {c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] in skill over {what}"


def seeded(head: str, c: dict) -> str:
    if c["mean"]["verdict"] != "seed-dependent":
        return head
    seeds = ", ".join(f"{x:+.3f}" for x in c["mean"]["per_seed"])
    return head.replace(" is seed-dependent (", " depends on the training seed (seeds " + seeds + "; ")


SMOOTH = " Lower MAE is not called better images: a prediction that spreads less lowers MAE without knowing more."


def s_one(c, who, n):
    """Q1, one image against one image: each network's sample against the nearest other date's true tokens."""
    v, sp = c["mean"]["verdict"], span(c, f"the {n} cells the base can do")
    if v in HIGHER:
        h = f"One image against one image, {who}'s sample beats copying the nearest date ({sp}, {v})."
    elif v == "level":
        h = f"One image against one image, {who}'s sample is level with copying the nearest date, within the margin ({sp})."
    elif v in LOWER:
        h = f"One image against one image, copying the nearest date does better than {who}'s sample ({sp}, {v})."
    else:
        h = f"One image against one image, whether {who}'s sample beats copying the nearest date is {v} ({sp})."
    return seeded(h, c) + by_cell(c, c["mean"]["tasks"])


def s_avg(c, who, n):
    """Q1, an average of three against an average of three: the three networks' samples, averaged per pixel, against a
    cloud-free average of the other dates. Its negative is written as plainly as its positive."""
    v, sp = c["mean"]["verdict"], span(c, f"the {n} cells the base can do")
    if v in HIGHER:
        h = (f"An average of three against an average of three, the mean of {who}'s three networks' images beats a "
             f"cloud-free average of the other dates ({sp}, {v}).")
    elif v == "level" or v in LOWER:
        h = (f"A cloud-free average of the other dates is as good as {who}'s image, or better: averaged over its three "
             f"networks, {who} against it: {v} ({sp}).")
    else:
        h = (f"Whether the mean of {who}'s three networks' images beats a cloud-free average of the other dates is {v} "
             f"({sp}).")
    return (h + " The three seeds are inside the average, so there is no seed check: the interval covers locations only "
                "(5-km groups); seed 42's own three samples averaged stand beside." + by_cell(c, c["mean"]["tasks"]))


Q1_X = ("copying the nearest date", "a cloud-free average of the other dates")


def q1_part(c: dict, x: str) -> str:
    """One side of Q1's headline: higher -> "beats"; level or lower -> "does not beat"; not resolved or seed-dependent ->
    "is not shown to beat"; always with its Δ, interval and verdict word."""
    v, (lo, hi) = c["mean"]["verdict"], c["mean"]["ci95"]
    word = "beats" if v in HIGHER else "does not beat" if (v == "level" or v in LOWER) else "is not shown to beat"
    return f"{word} {x} (Δ {c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {v})"


def s_q1(one, avg, who) -> str:
    """The headline from two parts: one image against the nearest date, the three networks' mean against a cloud-free
    average of the other dates. "Beats both simple rules" only when both are higher, still with both sizes."""
    p1, p2 = q1_part(one, Q1_X[0]), q1_part(avg, Q1_X[1])
    if one["mean"]["verdict"] in HIGHER and avg["mean"]["verdict"] in HIGHER:
        return f"Scored as images, {who} beats both simple rules: it {p1}, and {p2}." + SMOOTH
    return f"Scored as images, {who} {p1}, and {p2}."


def s_q2(c, who):
    """Q2, the gap fill only: what the location's other dates add over that day's radar alone, for the same model."""
    v, sp = c["mean"]["verdict"], span(c, "the gap-fill cells")
    if v in HIGHER:
        h = (f"For the optical gap, the location's other dates, with its elevation and land cover, improve {who}'s image "
             f"over that day's radar alone ({sp}, {v}).")
    elif v == "level":
        h = (f"For the optical gap, the location's other dates, with its elevation and land cover, add nothing measurable "
             f"over that day's radar alone ({sp}).")
    elif v in LOWER:
        h = (f"For the optical gap, {who} does worse with the location's other dates, with its elevation and land cover, "
             f"than from that day's radar alone ({sp}, {v}).")
    else:
        h = (f"Whether the location's other dates, with its elevation and land cover, improve {who}'s optical fill over "
             f"that day's radar alone is {v} ({sp}).")
    return seeded(h, c) + by_cell(c, c["mean"]["tasks"])


def s_reads(c, who):
    """The left-out season and the forecast: does it read the location's dates? Its own dates against another
    location's (G4's swap), one network (seed 42), one sample each."""
    v, sp = c["mean"]["verdict"], span(c, "the left-out season's and forecast's cells")
    if v in HIGHER:
        h = f"{who} reads the location's other dates: given another location's instead, its images get worse ({sp}, {v})."
    elif v == "level":
        h = f"Another location's dates in place of its own make no measurable difference to {who}'s images ({sp})."
    elif v in LOWER:
        h = f"{who}'s images are better with another location's dates than with its own ({sp}, {v})."
    else:
        h = f"Whether {who} reads the location's other dates is {v} ({sp})."
    return h + " One network (seed 42), one sample each." + by_cell(c, c["mean"]["tasks"])


def s_q3(c, model, dates, who):
    """Q3, the optical gap only, split: TerraMind-B and the same model from the same day's radar (the model), and what
    the other dates add (the dates). Never 'better in time': TerraMind-B was not built to read other dates."""
    v, sp = c["mean"]["verdict"], span(c, "the gap-fill cells")
    if v in HIGHER:
        h = (f"With the location's other dates, {who} fills an optical date better than TerraMind-B does from that day's "
             f"radar ({sp}, {v}).")
    elif v == "level":
        h = f"With the location's other dates, {who} fills an optical date level with TerraMind-B from that day's radar ({sp})."
    elif v in LOWER:
        h = f"TerraMind-B from that day's radar fills an optical date better than {who} with the other dates ({sp}, {v})."
    else:
        h = f"Whether {who} fills an optical date better than TerraMind-B from that day's radar is {v} ({sp})."
    h = seeded(h, c)
    if model is not None:
        lo, hi = model["mean"]["ci95"]
        h += (f" From the same radar alone, {who} against TerraMind-B: {model['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], "
              f"{model['mean']['verdict']} (the model).")
    if dates is not None:
        lo, hi = dates["mean"]["ci95"]
        h += (f" What the location's other dates, with its elevation and land cover, add to {who}: "
              f"{dates['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {dates['mean']['verdict']} (the dates).")
    if v in HIGHER:
        h += SMOOTH
    return h + " The optical fill only; TerraMind-B reads no other date."


def s_q4(c, who, n):
    v, sp = c["mean"]["verdict"], span(c, f"the {n} cells the base can do")
    if v == "level":
        h = f"Task training leaves {who}'s images in time level with its base's, within the margin ({sp})."
    elif v in LOWER:
        h = f"Task training costs {who}'s images in time against its base ({sp}, {v})."
    elif v in HIGHER:
        h = (f"{who}'s images in time read above its base's ({sp}, {v}); a sampler that spreads less lowers MAE without "
             f"knowing more, so it is not called better.")
    else:
        h = f"Whether task training costs {who}'s images in time is {v} ({sp})."
    return seeded(h, c) + by_cell(c, c["mean"]["tasks"]) + " The base is one sample."


def mae(m: np.ndarray) -> float:
    return float(m[:, 0].sum() / m[:, 1].sum()) if m[:, 1].sum() else float("nan")


def users(S: dict, who: str = "m1", avg: str = "m1_avg3") -> dict:
    """Per cell, what a user gets (MAE in physical units on the deciding locations): the model's sample (the mean of its
    networks' errors), its three-network average, the rules decoded and raw, and the decoded truth itself. Where the
    decoded truth is not below a raw rule, that rule cannot be won with these tokens."""
    out = {}
    for p, T_ in S.items():
        g = T_["g"]
        row = {k: mae(g[k]) for k in (who, avg, "nearest", "meanclr", "nearest_raw", "mean_raw", "meanclr_raw") if k in g}
        row["decoded truth"] = mae(T_["ceil"])
        rules = ("nearest_raw", "mean_raw") if p.endswith("S1GRD") else ("nearest_raw", "mean_raw", "meanclr_raw")
        row["cannot be won with these tokens"] = [k for k in rules if k in row and row["decoded truth"] >= row[k]]
        out[p] = row
    return out


def s_users(u: dict, cells: list) -> str:
    lost = {p: v["cannot be won with these tokens"] for p, v in u.items() if p in cells and v["cannot be won with these tokens"]}
    names = {"nearest_raw": "the raw nearest date", "mean_raw": "the raw plain mean of the other dates",
             "meanclr_raw": "the raw cloud-free average"}
    if not lost:
        return ("From the raw rasters, what a user gets: the decoded truth itself is below all three raw rules in every cell, so "
                "each can be won with these tokens (the MAE of each stands in `users`).")
    return ("From the raw rasters, what a user gets: the decoded truth itself is not below "
            + "; ".join(f"{' and '.join(names[k] for k in ks)} on {NICE[p]}" for p, ks in lost.items())
            + ". There it cannot be won with these tokens, whatever the model knows, and it is not read as the model's "
              "failure (the MAE of each stands in `users`).")


def read_core(S: dict, who: str = "m1", base: str = "base", avg: str = "m1_avg3") -> dict:
    res = {"rule": {"m_task": M_TASK, "m_mean": M_MEAN, "floor": FLOOR, "boot": BOOT, "cloud_max": CLOUD_MAX}, "base_skill": {}}
    for p in CELLS:
        T_ = S[p]
        res["base_skill"][p] = {"skill": float(OG.skill(T_["g"][base], T_["ceil"], T_["wrong"])),
                                "ci95": OG.ci(OG.skill(T_["g"][base], T_["ceil"], T_["wrong"], T_["W"])), "n": T_["n"]}
    counting = [p for p in CELLS if res["base_skill"][p]["ci95"][0] > FLOOR]
    res["counting"], res["not_counting"] = counting, [p for p in CELLS if p not in counting]
    gap, dated = [p for p in counting if p in GAP], [p for p in counting if p in DATED]
    lab = LABEL.get(who, who)
    have = lambda g, cells: bool(cells) and all(g in S[p]["g"] for p in cells)  # noqa: E731
    cmp = lambda x, y, cells: OG.compare(S, x, y, cells) if have(x, cells) and have(y, cells) else None  # noqa: E731
    one, av = cmp(who, "nearest", counting), cmp(avg, "meanclr", counting)
    if one:
        one["sentence"] = s_one(one, lab, len(counting))
    if av:
        av["sentence"] = s_avg(av, lab, len(counting))
    res["Q1_one"], res["Q1_avg"] = one or {"missing": True}, av or {"missing": True}
    res["Q1"] = {"sentence": s_q1(one, av, lab)} if one and av else {"missing": True}
    q2 = cmp(who, f"{who}_alone", gap)
    if q2:
        q2["sentence"] = s_q2(q2, lab)
    res["Q2"] = q2 or {"missing": True}
    real = f"{who}s42_k0" if who == "m1" else who
    rd = cmp(real, "swap", dated)
    if rd:
        rd["sentence"] = s_reads(rd, lab)
    res["Q2_reads"] = rd or {"missing": True}
    gs = cmp(real, "swap", gap)          # beside Q2 on the gap fill: the elevation the same, the dates and land cover not
    if gs:
        lo, hi = gs["mean"]["ci95"]
        gs["sentence"] = (f"Beside, on the optical gap with its elevation the same: its own dates and land cover against "
                          f"another location's, Δ {gs['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {gs['mean']['verdict']} "
                          f"(one network, seed 42, one sample).")
        if q2:
            q2["sentence"] += " " + gs["sentence"]
    res["Q2_gap_swap"] = gs or {"missing": True}
    g4 = cmp(real, "swap", CELLS)        # G4, a reading (27 Dec): does the model read the location's dates at all?
    if g4:
        lo, hi = g4["mean"]["ci95"]
        g4["reads"] = bool(lo > 0)
        g4["sentence"] = ("" if g4["reads"] else
                          f" With another location's dates in place of its own its images are not shown to be worse over the eight "
                          f"cells (Δ {g4['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {g4['mean']['verdict']}; one network, "
                          f"one sample): it is not shown to read the location's dates.")
        if "sentence" in res["Q1"]:
            res["Q1"]["sentence"] += g4["sentence"]
    res["G4"] = g4 or {"missing": True}
    q3, q3m = cmp(who, "tmb", gap), cmp(f"{who}_alone", "tmb", gap)
    if q3:
        q3["sentence"] = s_q3(q3, q3m, q2, lab)
    res["Q3"], res["Q3_model"] = q3 or {"missing": True}, q3m or {"missing": True}
    q4 = cmp(who, base, counting)
    if q4:
        q4["sentence"] = s_q4(q4, lab, len(counting))
    res["Q4"] = q4 or {"missing": True}
    res["users"] = users(S, who, avg)
    res["users_sentence"] = s_users(res["users"], counting)
    return res


QS = ("Q1_one", "Q1_avg", "Q2", "Q3", "Q4")


def s_clear2(full, c2, who) -> str:
    """Beside Q1's first comparison, on the optical cells: the same pairs on the pixels clear at t and in the nearest
    date. A lead on all pixels that is level or lower on these "may come from clouds in that date"; one not resolved or
    seed-dependent there leaves it open (fewer pixels can only widen the interval)."""
    lo, hi = c2["mean"]["ci95"]
    sz = f"Δ {c2['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], {c2['mean']['verdict']}"
    v2 = c2["mean"]["verdict"]
    if full["mean"]["verdict"] in HIGHER and (v2 == "level" or v2 in LOWER):
        return (f"On the pixels clear at both dates the lead over the nearest date is not found ({sz}), so it may come "
                f"from clouds in that date.")
    if full["mean"]["verdict"] in HIGHER and v2 not in HIGHER:
        return (f"On the pixels clear at both dates the lead over the nearest date is {v2} ({sz}), so whether it comes "
                f"from clouds in that date is open.")
    if full["mean"]["verdict"] in HIGHER:
        return f"On the pixels clear at both dates the lead of {who}'s sample over the nearest date stays ({sz})."
    return f"On the pixels clear at both dates, {who}'s sample against the nearest date: {sz}."


def read_all(groups: dict, score=None, R=None, score_clear2=None) -> dict:
    S = load(groups, "decides", R=R, score=score)
    res = read_core(S)
    opt = [p for p in res["counting"] if not p.endswith("S1GRD")]
    ld2 = score_clear2 or (lambda c, cell: np.load(OUT / ("score" if cell.endswith("S1GRD") else "score_clear2") / c
                                                   / f"{cell}.npy"))
    try:
        S2 = load({"m1": groups["m1"], "nearest": ["nearest"]}, "decides", R=R, score=ld2)
        if opt and all("m1" in S2[p]["g"] and "nearest" in S2[p]["g"] for p in opt):
            full, c2 = OG.compare(S, "m1", "nearest", opt), OG.compare(S2, "m1", "nearest", opt)
            res["Q1_clear2"] = {"all_pixels": full, "clear_at_both": c2, "sentence": s_clear2(full, c2, LABEL["m1"])}
    except FileNotFoundError:
        pass
    res.setdefault("Q1_clear2", {"missing": True})
    res["part2_runs"] = any(res[q].get("mean", {}).get("verdict", "not resolved") != "not resolved" for q in QS)
    bes, cnt = {}, res["counting"]
    have = lambda g: all(g in S[p]["g"] for p in cnt)  # noqa: E731
    for k, (x, y) in {"base_vs_nearest": ("base", "nearest"), "base_vs_meanclr": ("base", "meanclr"),
                      "m1_vs_nearest_raw": ("m1", "nearest_raw"), "m1_avg3_vs_meanclr_raw": ("m1_avg3", "meanclr_raw"),
                      "one_network_three_samples_vs_meanclr": ("m1s42_avg3", "meanclr"),
                      "one_network_against_three_networks": ("m1s42_avg3", "m1_avg3")}.items():
        if cnt and have(x) and have(y):
            bes[k] = OG.compare(S, x, y, cnt)
    if cnt and len(S[cnt[0]]["members"].get("m1s42", [])) >= 2:      # the noise line: two samples of one network
        for p in CELLS:
            if "m1s42" in S[p]["members"]:
                S[p]["g"]["_k0"], S[p]["g"]["_k1"] = S[p]["members"]["m1s42"][:2]
                S[p]["members"]["_k0"] = [S[p]["members"]["m1s42"][0]]
        bes["m1_s42_noise"] = OG.compare(S, "_k0", "_k1", cnt)
    for sub in ("all", "own_groups"):
        Sx = load(groups, sub, R=R, score=score)
        r = read_core(Sx)
        bes[f"subset_{sub}"] = {q: {k: r[q][k] for k in ("mean", "tasks") if k in r[q]} for q in QS + ("Q2_reads",)}
        bes[f"subset_{sub}"]["n"] = {p: Sx[p]["n"] for p in CELLS}
    res["beside"] = bes
    return res


def groups_for(part: int) -> dict:
    g = dict(PART1, **{b: [b] for b in BASELINES})
    if part == 2:
        g.update(PART2)
    return g


def cmd_read(a) -> int:
    groups = groups_for(a.part)
    res = read_all(groups)
    if a.part == 2:
        S = load(groups, "decides")
        res["part2"] = {"eh_vs_m1": OG.compare(S, "eh", "m1", res["counting"]),
                        "eh_vs_nearest": OG.compare(S, "eh", "nearest", res["counting"]),
                        "eh_avg3_vs_meanclr": OG.compare(S, "eh_avg3", "meanclr", res["counting"])}
    res.update(code_sha256=sha(HERE), made=now(), part=a.part)
    dump(OUT / f"read_part{a.part}.json", res)
    for q in ("Q1", "Q1_one", "Q1_avg", "Q2", "Q2_reads", "Q3", "Q4"):
        print(f"[{q}] {res[q].get('sentence', res[q])}")
    print("[users]", res["users_sentence"])
    print("part 2 runs:", res["part2_runs"])
    return 0


def cmd_gate_source(a) -> int:
    """G4, a reading since 27 Dec (it no longer stops the queue; G1 proves the path against stored values): M1' s42 with
    every other date's images from another location, against the real one, over all eight cells. "reads" when the real
    one's lead has its interval wholly above 0; otherwise the log says so and Q1's headline carries it."""
    groups = {"swap": ["m1_s42_swap_k0"], "real": ["m1_s42_time_k0"]}
    S = load(groups, "decides")
    c = OG.compare(S, "real", "swap", CELLS)
    reads = bool(c["mean"]["ci95"][0] > 0)
    res = {"reads": reads, "mean": c["mean"], "tasks": c["tasks"], "code_sha256": sha(HERE), "made": now(),
           "note": "a reading, not a stop" + ("" if reads else ": another location's dates do as well as its own; "
                                                               "Q1's headline will say so")}
    dump(OUT / "gate_source.json", res)
    print(("G4: reads the location's dates" if reads else "G4: NOT SHOWN TO READ THE LOCATION'S DATES (the queue goes on)"),
          res["mean"])
    return 0


# ====================================================================================== self-test (CPU)
GROUPS_T = groups_for(1)


def planted_scores(delta: dict, sd: float = 0.02, top: float = 0.3, noise: dict | None = None):
    """Per-scene errors where a group's skill on every cell moves by `delta[group]` (a number, or {cell: number}); a
    group's members spread by `sd` around its mean; `top` sets the decoded truth's error (as a share of the base error)."""
    rng = np.random.default_rng(0)
    base_err = {cell: rng.uniform(80, 120, N_LOC) for cell in CELLS}

    def ld(c, cell):
        e = base_err[cell]
        if c == "top":
            x = top * e
        elif c == "wrong":
            x = 1.6 * e
        else:
            if c in ("tmb_k0", "tmb_k1", "tmb_k2", "m1_s42_alone_k0", "m1_s43_alone_k1", "m1_s44_alone_k2", "base_alone_k0") \
                    and cell not in GAP:
                raise FileNotFoundError(c)
            g = next((g for g, ms in GROUPS_T.items() if c in ms and g not in ("m1s42", "m1s42_k0")), c)
            d = delta.get(g, 0.0)
            d = d.get(cell, 0.0) if isinstance(d, dict) else d
            ms = GROUPS_T.get(g, [c])
            k = ms.index(c) - (len(ms) - 1) / 2
            sk = 0.5 + d + sd * k + np.random.default_rng(zlib.crc32(f"{c}|{cell}".encode())).normal(0, (noise or {}).get(g, 0.02), N_LOC)
            x = 1.6 * e - sk * (1.3 * e)
        m = np.zeros((N_LOC, 4)); m[:, 0] = x * 1000; m[:, 2] = 1000; m[:, 3] = np.nan
        return m
    return ld


def planted_rows():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 190, N_LOC)
    return {"groups": g.tolist(), "in_a_group_of_the_256": (rng.random(N_LOC) < 0.4).tolist(),
            "cells": {c: {"decides": (rng.random(N_LOC) < 0.9).tolist()} for c in CELLS}}


def cmd_selftest(a) -> int:
    cases, fails = [], []
    R = planted_rows()

    def case(name, delta, key, must, must_not=(), sd=0.0, top=0.3, noise=None, delta2=None, noise2=None, sd2=0.0):
        sc = planted_scores(delta, sd=sd, top=top, noise=noise)
        sc2 = planted_scores(delta2, sd=sd2, noise=noise2) if delta2 is not None else sc
        r = read_all(GROUPS_T, score=sc, R=R, score_clear2=sc2)
        s = r[key].get("sentence", "") if key != "users" else r["users_sentence"]
        ok = all(x in s for x in must) and not any(x in s for x in must_not)
        cases.append({"case": name, "key": key, "sentence": s, "ok": ok})
        if not ok:
            fails.append(name)
        return r

    both = {"m1": 0.2, "m1_avg3": 0.2}
    case("Q1 both higher", both, "Q1", ["beats both simple rules: it beats copying the nearest date (Δ +0.2",
                                        "and beats a cloud-free average", "is not called better images"])
    NB = ["beats both simple rules"]
    case("Q1 only the first higher", {"m1": 0.2, "m1_avg3": 0.0}, "Q1",
         ["M1′ beats copying the nearest date (Δ +0.2", "and does not beat a cloud-free average of the other dates (Δ"], NB)
    case("Q1 only the second higher", {"m1": 0.0, "m1_avg3": 0.2}, "Q1",
         ["M1′ does not beat copying the nearest date (Δ", "and beats a cloud-free average of the other dates (Δ +0.2"], NB)
    case("Q1 the first not resolved, the second higher", {"m1": 0.0, "m1_avg3": 0.2}, "Q1",
         ["M1′ is not shown to beat copying the nearest date (Δ", "not resolved)"], NB, noise={"m1": 3.0})
    case("Q1 neither", {"m1": -0.2, "m1_avg3": -0.2}, "Q1", ["does not beat copying", "and does not beat a cloud-free"], NB)
    case("G4 as a reading: reads the dates, nothing added", {"m1": 0.2, "m1_avg3": 0.2}, "Q1", ["beats both"],
         ["not shown to read"])
    case("G4 as a reading: does not read the dates, said in Q1", {"m1": 0.2, "m1_avg3": 0.2, "swap": 0.2}, "Q1",
         ["are not shown to be worse over the eight cells", "it is not shown to read the location's dates"], ["are not worse"])
    case("G4 as a reading: the lead not resolved, said in Q1", {"m1": 0.2, "m1_avg3": 0.2, "swap": 0.17}, "Q1",
         ["are not shown to be worse", "not resolved;", "it is not shown to read the location's dates"], ["are not worse"],
         noise={"swap": 3.0})
    case("Q2 carries the gap swap beside", {"m1": 0.2}, "Q2", ["with its elevation the same", "(one network, seed 42, one sample)"])
    case("clear pixels: the lead goes, it may come from clouds", {"m1": 0.2}, "Q1_clear2",
         ["is not found", "so it may come from clouds in that date"], ["explain"], delta2={})
    case("clear pixels: the lead lower", {"m1": 0.2}, "Q1_clear2", ["is not found", "may come from clouds"], delta2={"m1": -0.2})
    case("clear pixels: not resolved leaves it open", {"m1": 0.2}, "Q1_clear2",
         ["is not resolved", "whether it comes from clouds in that date is open"], ["may come", "explain"], delta2={"m1": 0.0},
         noise2={"m1": 3.0})
    case("clear pixels: seed-dependent leaves it open", {"m1": 0.2}, "Q1_clear2",
         ["is seed-dependent", "whether it comes from clouds in that date is open"], ["may come", "explain"],
         delta2={"m1": 0.04}, sd2=0.06)
    case("clear pixels: the lead stays", {"m1": 0.2}, "Q1_clear2", ["stays"], ["clouds"], delta2={"m1": 0.2})
    case("clear pixels: no lead to explain", {}, "Q1_clear2", ["against the nearest date: Δ"], ["clouds", "stays"], delta2={})
    case("Q1_avg level: the plain negative", {"m1_avg3": 0.0}, "Q1_avg",
         ["A cloud-free average of the other dates is as good as M1′'s image, or better", "M1′ against it: level"])
    case("Q1_avg lower: the plain negative", {"m1_avg3": -0.2}, "Q1_avg", ["is as good as M1′'s image, or better", "against it: behind"])
    case("Q1_avg higher", {"m1_avg3": 0.2}, "Q1_avg", ["beats a cloud-free average of the other dates", "no seed check"],
         ["as good as"])
    case("Q1_one higher", {"m1": 0.2}, "Q1_one", ["sample beats copying the nearest date"])
    case("Q1_one lower", {"m1": -0.2}, "Q1_one", ["copying the nearest date does better than M1′'s sample"])
    case("Q1_avg says it has no seed check", {"m1_avg3": 0.2}, "Q1_avg", ["the interval covers locations only"])
    case("Q1_one seed-dependent", {"m1": 0.04}, "Q1_one", ["depends on the training seed (seeds -0.0"], sd=0.06)
    case("control: no spread, no seed dependence", {"m1": 0.04}, "Q1_one", [], ["depends on the training seed"])
    case("Q2 higher (gap only)", {"m1": 0.2}, "Q2", ["with its elevation and land cover, improve M1′'s image over that day's radar alone", "over the gap-fill cells"])
    case("Q2 level", {}, "Q2", ["add nothing measurable over that day's radar alone"])
    case("reads the dates", {"m1": 0.2}, "Q2_reads", ["reads the location's other dates", "One network (seed 42)"])
    case("does not read the dates", {}, "Q2_reads", ["make no measurable difference"])
    case("Q3 split", {"m1": 0.3, "m1_alone": 0.1}, "Q3", ["better than TerraMind-B does", "(the model)", "with its elevation and land cover, add to M1′", "(the dates)",
                                                           "TerraMind-B reads no other date"], ["better in time"])
    case("Q3 lower", {"m1": -0.2, "m1_alone": -0.2}, "Q3", ["TerraMind-B from that day's radar fills an optical date better"])
    case("Q4 level", {}, "Q4", ["leaves M1′'s images in time level", "The base is one sample"])
    case("Q4 lower", {"m1": -0.2, "m1_avg3": -0.2}, "Q4", ["Task training costs M1′'s images in time"])
    case("users: truth behind a raw rule", {"meanclr_raw": 0.6}, "users", ["cannot be won with these tokens", "the raw cloud-free average on"], ["nearest date on", "plain mean"])
    case("users: truth behind the raw plain mean only", {"mean_raw": 0.6}, "users",
         ["the raw plain mean of the other dates on"], ["cloud-free average on", "nearest date on"])
    case("users control: truth ahead of both", {}, "users", ["each can be won with these tokens"])
    r = case("floor", {"base": {"left_out:S1GRD": -0.45}}, "Q1_one", ["over the 7 cells the base can do"])
    if "left_out:S1GRD" not in r["not_counting"]:
        fails.append("floor: not_counting")
    # Q1's headline for all 81 pairs of verdicts, against a table of its own (not the script's HIGHER/LOWER)
    WORD = {"ahead": "beats", "higher, by an amount not resolved against the margin": "beats",
            "higher, by less than the margin": "beats", "level": "does not beat", "lower, by less than the margin": "does not beat",
            "lower, by an amount not resolved against the margin": "does not beat", "behind": "does not beat",
            "not resolved": "is not shown to beat", "seed-dependent": "is not shown to beat"}
    bad81 = []
    for i, va in enumerate(WORD):
        for j, vb in enumerate(WORD):
            mk = lambda v, d: {"mean": {"verdict": v, "delta": d, "ci95": [d - 0.01, d + 0.01]}}  # noqa: E731
            h = s_q1(mk(va, 0.011 * (i + 1)), mk(vb, -0.007 * (j + 1)), "M1′")
            both_hi = WORD[va] == "beats" and WORD[vb] == "beats"
            want = [f"{WORD[va]} copying the nearest date (Δ {0.011 * (i + 1):+.3f} ", f", {va})",
                    f"and {WORD[vb]} a cloud-free average of the other dates (Δ {-0.007 * (j + 1):+.3f} ", f", {vb})."]
            ok = all(w in h for w in want) and (("beats both simple rules" in h) == both_hi) and "neither" not in h \
                and "as good as" not in h
            if not ok:
                bad81.append((va, vb, h))
    cases.append({"case": "Q1's headline on all 81 pairs of verdicts", "ok": not bad81, "sentence": str(bad81[:2])})
    if bad81:
        fails.append(f"81 pairs: {len(bad81)} wrong")
    r1 = read_all(GROUPS_T, score=planted_scores({}, sd=0.0), R=R)
    ok = bool(r1["part2_runs"])
    cases.append({"case": "part 2 runs on a level (resolved) reading", "ok": ok})
    if not ok:
        fails.append("part2")
    res = {"ok": not fails, "fails": fails, "cases": cases, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "selftest.json", res)
    for c in cases:
        print(("ok  " if c["ok"] else "FAIL") + f" {c['case']}: {c.get('sentence', '')[:220]}")
    print("selftest", "passed" if res["ok"] else f"FAILED {fails}")
    return 0 if res["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("rows")
    g = sp.add_parser("gen"); g.add_argument("--model", required=True, choices=list(OG.MODELS))
    g.add_argument("--cond", required=True, choices=("time", "alone", "swap")); g.add_argument("--sample", type=int, default=0)
    g.add_argument("--cells", nargs="*", choices=CELLS)
    sp.add_parser("gate-prompt")
    gr = sp.add_parser("gate-repeat"); gr.add_argument("--model", required=True, choices=list(OG.MODELS))
    d = sp.add_parser("decode"); d.add_argument("--cond", required=True)
    tg = sp.add_parser("tmgen"); tg.add_argument("--sample", type=int, default=0)
    sp.add_parser("clouds")
    s = sp.add_parser("score"); s.add_argument("--conds", nargs="*")
    for x in ("gate-scorer", "gate-source", "selftest"):
        sp.add_parser(x)
    r = sp.add_parser("read"); r.add_argument("--part", type=int, choices=(1, 2), default=1)
    a = ap.parse_args()
    return {"rows": cmd_rows, "gen": cmd_gen, "gate-prompt": cmd_gate_prompt, "gate-repeat": cmd_gate_repeat,
            "decode": cmd_decode, "tmgen": cmd_tmgen, "clouds": cmd_clouds, "score": cmd_score, "gate-scorer": cmd_gate_scorer,
            "gate-source": cmd_gate_source, "read": cmd_read, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
