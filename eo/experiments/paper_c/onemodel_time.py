#!/usr/bin/env python
"""Paper C, C16.GT (27 Dec): does the one model predict images in time, scored as images?

The rule is in the C16 plan (docs, "C16.GT"), fixed before any number. In short:
  * Models: M1' at seeds 42-44 and its base (N6 at save 20,720), C16.G's checkpoints (onemodel_gen.MODELS).
    Part 2, only if part 1 says something: E-half at seeds 42-44.
  * Locations: dev's 544 less Step 0's 256 (which chose nc1's layouts and baselines) = 288, in dev order. The test
    side is refused by the dev set itself (temporal.dev_temporal).
  * Cells (8): a season left out (S2L2A, S1GRD, NDVI at t), a forecast (the same at date 3), an optical gap filled
    (S2L2A, NDVI at t); t = (i + j) % 4 as nc1's (temporal.target_date).
  * Conditions: `time` = nc1's task layout (frozen by its hash, lattice positions); `alone` = the same model with only
    that date's own inputs as a single scene without date blocks (DEM -> target; gap fill DEM, S1GRD at t -> target);
    `swap` (gate G4) = `time` with every other date's image blocks taken from another location.
  * Baselines from the true tokens, decoded: the nearest other date (decides), the mean of the other dates; the
    nearest date's raw raster beside; TerraMind-B from that day's S1GRD (gap fill only, C16.G's tm_base_tok code).
  * Scale and verdicts: C16.G's (onemodel_gen.skill, verdict, seed_check, compare), with a bootstrap over the
    5-km groups. For S2L2A and NDVI the deciding locations have cloud_cover <= 0.05 at t.

Commands:
    .venv  rows                               CPU: the 288, their cells, nearest dates, clouds and true tokens
    .venv  gen --model TAG --cond C [--sample K] [--cells ...]      GPU (Titan X): tokens per cell
    .venv  gate-prompt                        GPU, G1: this script's prompts against M1' s42's stored nc1 CE
    .venv  gate-repeat --model TAG            GPU, G3: a first batch repeats bit for bit; another seed differs
    mor    decode --cond C                    GPU: TerraMind's decoder (cond `truth`: every date's true tokens)
    mor    tmgen                              GPU: TerraMind-B from tokens on the gap fill's rows
    mor    score [--conds ...]                CPU: per scene errors in physical units
    mor    gate-scorer                        CPU, G5
    any    gate-source                        CPU, G4: the swapped context must lose
    any    read [--part 1|2]                  CPU: the rule's questions and sentences
    any    selftest                           CPU: every sentence on planted numbers
G2 (the cache with lattice positions, and its control) runs inside every `gen`, on each cell's first batch.
"""
from __future__ import annotations

import argparse
import json
import os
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
PART1 = {"m1": ["m1_s42_time_k0", "m1_s43_time_k0", "m1_s44_time_k0"],
         "m1_alone": ["m1_s42_alone_k0", "m1_s43_alone_k0", "m1_s44_alone_k0"],
         "base": ["base_time_k0", "base_time_k1"], "base_alone": ["base_alone_k0"], "swap": ["m1_s42_swap_k0"]}
PART2 = {"eh": ["eh_s42_time_k0", "eh_s43_time_k0", "eh_s44_time_k0"]}
BASELINES = ("nearest", "mean", "nearest_raw", "tmb")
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
    if cond == "alone":
        spec = f"DEM@0 S1GRD@{t} {tgt}@{t}" if task == "gap_fill" else f"DEM@0 {tgt}@{t}"
        return T.without_dates(T.parse_blocks(spec))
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
    for cell in a.cells or CELLS:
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
        mine = T.score_target(model, [T.scored(s) for s in seqs], tgt, 4)["ce"]
        moved = T.score_target(model, [T.scored(T.move_dates(s, "target", 36, 0)) for s in seqs], tgt, 4)["ce"]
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
def decode_tokens(T_, g):
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import tokenizers as TK
    tok, outs = TK.build(T_, device=TK.DEVICE), []
    with torch.no_grad():
        for i in range(0, len(g), TM.BATCH):
            outs.append(TK.decode(tok, torch.from_numpy(np.asarray(g[i:i + TM.BATCH], dtype=np.int64)).to(TK.DEVICE),
                                  timesteps=TM.STEPS, seed=TM.DECODE_SEED).float().cpu().numpy())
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
        if a.cond == "tmb":
            if not cell.startswith("gap_fill"):
                continue
            src = OUT / "tmgen" / "tm_base_tok" / f"S1GRD-{cell_parts(cell)[1]}.npz"
        f = OUT / "decoded" / a.cond / f"{cell}.npy"
        if f.exists() or not src.exists():
            continue
        z = np.load(src)
        if not np.array_equal(np.asarray(z["rows"]), np.asarray(rows_doc()["cells"][cell]["rows"])):
            raise SystemExit(f"{a.cond} {cell}: rows differ")
        f.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        x = decode_tokens(cell_parts(cell)[1], np.asarray(z["tokens"], dtype=np.int64).reshape(-1, 14, 14))
        np.save(f.with_suffix(".tmp.npy"), x); os.replace(f.with_suffix(".tmp.npy"), f)
        print(f"{now()} decoded {a.cond} {cell}: {time.time() - t0:.0f} s ({gpu})", flush=True)
    return 0


def cmd_tmgen(a) -> int:
    import tm_compare_eval as TM
    R = rows_doc()
    g = OUT / "tmgen"
    g.mkdir(parents=True, exist_ok=True)
    dump(g / "rows.json", {"token_set": "clean", "n": N_LOC, "eval_split": "val dev, C16.GT's 288",
                           "rows": {f"S1GRD-{cell_parts(c)[1]}": R["cells"][c]["rows"] for c in CELLS if c.startswith("gap_fill")}})
    TM.GEN, TM.TM_SEED = g, 1000          # C16.G's tm_base_tok: its code, sampler, seed base and decoder
    return TM.terramind_cmd(argparse.Namespace(models=["tm_base_tok"]))


# ====================================================================================== score (mor, CPU)
def refs(cell: str, which: str = "rows"):
    import tm_compare_eval as TM
    from terramesh_tok import preprocess as P
    f = OUT / "refs" / f"{cell}__{which}.npy"
    if not f.exists():
        T_ = cell_parts(cell)[1]
        rows = rows_doc()["cells"][cell][which]
        r = np.stack([P.center_crop(x[0] if x.ndim == 4 else x).astype(np.float32)
                      for x in TM.D.read_rasters(T_, np.asarray(rows), "clean")]) * TM.SCALE.get(T_, 1.0)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f.with_suffix(".tmp.npy"), r); os.replace(f.with_suffix(".tmp.npy"), f)
    return np.load(f, mmap_mode="r")


def baseline_pred(cell: str, which: str):
    import tm_compare_eval as TM
    R = rows_doc()
    c = R["cells"][cell]
    T_ = cell_parts(cell)[1]
    tr = np.load(OUT / "decoded" / "truth" / f"{T_}.npy", mmap_mode="r")
    ii = np.arange(N_LOC)
    if which == "top":
        return TM.physical(np.asarray(tr[ii, np.asarray(c["t"])]), T_)
    if which == "wrong":
        return np.roll(baseline_pred(cell, "top"), N_LOC // 2, axis=0)
    if which == "nearest":
        return TM.physical(np.asarray(tr[ii, np.asarray(c["nearest"])]), T_)
    if which == "mean":
        return np.stack([np.mean([TM.physical(np.asarray(tr[i, u])[None], T_)[0] for u in c["others"][i]], axis=0)
                         for i in range(N_LOC)])
    if which == "nearest_raw":
        return np.asarray(refs(cell, "nearest_rows"))
    raise SystemExit(which)


def cmd_score(a) -> int:
    import tm_compare_eval as TM
    conds = a.conds or sorted(x.name for x in (OUT / "decoded").glob("*") if x.is_dir() and x.name != "truth")
    for cell in CELLS:
        ref = np.asarray(refs(cell))
        for cond in list(conds) + ["top", "wrong", "nearest", "mean", "nearest_raw"]:
            f = OUT / "score" / cond / f"{cell}.npy"
            if f.exists():
                continue
            if cond in ("top", "wrong", "nearest", "mean", "nearest_raw"):
                pred = baseline_pred(cell, cond)
            else:
                src = OUT / "decoded" / cond / f"{cell}.npy"
                if not src.exists():
                    continue
                pred = TM.physical(np.load(src), cell_parts(cell)[1])
            m = OG.errors(pred, ref)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_suffix(".tmp.npy"), m); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} scored {cond} {cell}", flush=True)
    return 0


def cmd_gate_scorer(a) -> int:
    """G5: the decoded truth beats the rolled truth on every cell; the raw nearest date's MAE recomputed here from the
    rasters equals the stored score. Control: the same recomputation against the rolled rows must differ."""
    bad, out = [], {}
    for cell in CELLS:
        top, wrong = (np.load(OUT / "score" / c / f"{cell}.npy") for c in ("top", "wrong"))
        mt, mw = top[:, 0].sum() / top[:, 2].sum(), wrong[:, 0].sum() / wrong[:, 2].sum()
        raw = np.load(OUT / "score" / "nearest_raw" / f"{cell}.npy")
        ref, near = np.asarray(refs(cell), dtype=np.float64), np.asarray(refs(cell, "nearest_rows"), dtype=np.float64)
        ok = ~np.isnan(ref) & ~np.isnan(near)
        here = np.abs(near - ref)[ok].sum() / ok.sum()
        ok2 = ~np.isnan(ref) & ~np.isnan(np.roll(near, 1, axis=0))
        ctl = np.abs(np.roll(near, 1, axis=0) - ref)[ok2].sum() / ok2.sum()
        stored = raw[:, 0].sum() / raw[:, 2].sum()
        out[cell] = {"mae_top": float(mt), "mae_wrong": float(mw), "nearest_raw": float(stored), "recomputed": float(here),
                     "control": float(ctl)}
        if not mt < mw:
            bad.append(f"{cell}: the top does not beat the rolled truth")
        if abs(here / stored - 1) > 1e-6:
            bad.append(f"{cell}: the raw nearest date's MAE {here:.6g} against {stored:.6g}")
        if abs(ctl / stored - 1) < 1e-3:
            bad.append(f"{cell}: the control does not fire")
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
    """{cell: C16.G's per-pair structure}: g (group mean), members, ceil, wrong, W (masked to the subset)."""
    R = R or rows_doc()
    W0 = group_draws(np.asarray(R["groups"]), BOOT_SEED)
    own = ~np.asarray(R["in_a_group_of_the_256"])
    S = {}
    ld = score or (lambda c, cell: np.load(OUT / "score" / c / f"{cell}.npy"))
    for cell in CELLS:
        mask = {"decides": np.asarray(R["cells"][cell]["decides"]), "all": np.ones(N_LOC, bool),
                "own_groups": own & np.asarray(R["cells"][cell]["decides"])}[subset]
        pl = lambda m: np.where(mask[:, None], m[:, [0, 2]], 0.0)  # noqa: E731   (L, 2), excluded locations hold 0
        have = {}
        for g, ms in groups.items():
            got = []
            for c in ms:
                try:
                    got.append(pl(ld(c, cell)))
                except FileNotFoundError:
                    pass
            if got:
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


def span(c: dict, n: int) -> str:
    lo, hi = c["mean"]["ci95"]
    return f"mean Δ {c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] in skill over the {n} cells the base can do"


def sentence(q: str, c: dict, who: str, cells: list) -> str:
    """The sentence the rule allows for one question, never stronger than its reading (fixed before any number)."""
    v, sp = c["mean"]["verdict"], span(c, len(cells))
    tail = by_cell(c, cells)
    if q == "Q1":
        if v in HIGHER:
            head = (f"Scored as images, {who} predicts a left-out season, a forecast and an optical gap better than copying "
                    f"the nearest date ({sp}, {v}).")
        elif v == "level":
            head = f"Scored as images, {who} is no better than copying the nearest date, within the margin ({sp})."
        elif v in LOWER:
            head = f"Scored as images, copying the nearest date does better than {who} ({sp}, {v})."
        else:
            head = f"Whether {who} predicts images in time better than copying the nearest date is {v} ({sp})."
    elif q == "Q2":
        if v in HIGHER:
            head = f"The other dates improve {who}'s images over the same model given only that date's own inputs ({sp}, {v})."
        elif v == "level":
            head = f"In pixels, the other dates add nothing measurable to {who}'s images, within the margin ({sp})."
        elif v in LOWER:
            head = f"Given the other dates, {who}'s images are worse than from that date's own inputs alone ({sp}, {v})."
        else:
            head = f"Whether the other dates improve {who}'s images is {v} ({sp})."
    elif q == "Q3":
        sp = span(c, len(cells)).replace("cells the base can do", "gap-fill cells")
        if v in HIGHER:
            head = (f"With the location's other dates, {who} fills an optical date better than TerraMind-B does from that "
                    f"day's radar ({sp}, {v}).")
        elif v == "level":
            head = f"With the location's other dates, {who} fills an optical date level with TerraMind-B from that day's radar ({sp})."
        elif v in LOWER:
            head = f"TerraMind-B from that day's radar fills an optical date better than {who} with the other dates ({sp}, {v})."
        else:
            head = f"Whether {who} fills an optical date better than TerraMind-B from that day's radar is {v} ({sp})."
    elif q == "Q4":
        if v == "level":
            head = f"Task training leaves {who}'s images in time level with its base's, within the margin ({sp})."
        elif v in LOWER:
            head = f"Task training costs {who}'s images in time against its base ({sp}, {v})."
        elif v in HIGHER:
            head = (f"{who}'s images in time read above its base's ({sp}, {v}); a sampler that spreads less lowers MAE without "
                    f"knowing more, so it is not called better.")
        else:
            head = f"Whether task training costs {who}'s images in time is {v} ({sp})."
    else:
        raise ValueError(q)
    if v == "seed-dependent":
        seeds = ", ".join(f"{x:+.3f}" for x in c["mean"]["per_seed"])
        head = head.replace(" is seed-dependent (", " depends on the training seed (seeds " + seeds + "; ")
    if v in HIGHER and q in ("Q1", "Q3"):
        tail += " Lower MAE is not called better images: a prediction that spreads less lowers MAE without knowing more."
    return head + tail


def read_core(S: dict, who: str = "m1", base: str = "base") -> dict:
    res = {"rule": {"m_task": M_TASK, "m_mean": M_MEAN, "floor": FLOOR, "boot": BOOT, "cloud_max": CLOUD_MAX}, "base_skill": {}}
    for p in CELLS:
        T_ = S[p]
        res["base_skill"][p] = {"skill": float(OG.skill(T_["g"][base], T_["ceil"], T_["wrong"])),
                                "ci95": OG.ci(OG.skill(T_["g"][base], T_["ceil"], T_["wrong"], T_["W"])), "n": T_["n"]}
    counting = [p for p in CELLS if res["base_skill"][p]["ci95"][0] > FLOOR]
    res["counting"], res["not_counting"] = counting, [p for p in CELLS if p not in counting]
    gap = [p for p in counting if p.startswith("gap_fill")]
    lab = LABEL.get(who, who)
    for q, b, cells in (("Q1", "nearest", counting), ("Q2", f"{who}_alone", counting), ("Q3", "tmb", gap), ("Q4", base, counting)):
        if b not in S[CELLS[0]]["g"] and b not in S[CELLS[-1]]["g"] or not cells:
            res[q] = {"missing": b}
            continue
        c = OG.compare(S, who, b, cells)
        c["sentence"] = sentence(q, c, lab, cells)
        res[q] = c
    return res


def read_all(groups: dict, score=None, R=None) -> dict:
    S = load(groups, "decides", R=R, score=score)
    res = read_core(S)
    res["part2_runs"] = any(res[q].get("mean", {}).get("verdict", "not resolved") != "not resolved" for q in ("Q1", "Q2", "Q3", "Q4"))
    bes = {}
    cnt = res["counting"]
    for k, (a, b, cells) in {"base_vs_nearest": ("base", "nearest", cnt), "base_vs_alone": ("base", "base_alone", cnt),
                             "base_vs_tmb": ("base", "tmb", [p for p in cnt if p.startswith("gap_fill")]),
                             "m1_vs_mean": ("m1", "mean", cnt), "m1_vs_nearest_raw": ("m1", "nearest_raw", cnt)}.items():
        if a in S[CELLS[0]]["g"] and (b in S[CELLS[0]]["g"] or b in S[CELLS[-1]]["g"]) and cells:
            bes[k] = OG.compare(S, a, b, cells)
    if len(S[CELLS[0]]["members"].get("base", [])) >= 2:
        for p in CELLS:
            S[p]["g"]["_b0"], S[p]["g"]["_b1"] = S[p]["members"]["base"]
            S[p]["members"]["_b0"] = [S[p]["members"]["base"][0]]
        bes["base_noise"] = OG.compare(S, "_b0", "_b1", CELLS)
    for sub in ("all", "own_groups"):
        Sx = load(groups, sub, R=R, score=score)
        r = read_core(Sx)
        bes[f"subset_{sub}"] = {q: {k: r[q][k] for k in ("mean", "tasks") if k in r[q]} for q in ("Q1", "Q2", "Q3", "Q4")}
        bes[f"subset_{sub}"]["n"] = {p: Sx[p]["n"] for p in CELLS}
    res["beside"] = bes
    return res


def cmd_read(a) -> int:
    groups = dict(PART1, **{b: [b] for b in BASELINES})
    if a.part == 2:
        groups.update(PART2)
    res = read_all(groups)
    if a.part == 2:
        S = load(groups, "decides")
        res["part2"] = {"eh_vs_m1": OG.compare(S, "eh", "m1", res["counting"]),
                        "eh_vs_nearest": OG.compare(S, "eh", "nearest", res["counting"])}
    res.update(code_sha256=sha(HERE), made=now(), part=a.part)
    dump(OUT / f"read_part{a.part}.json", res)
    for q in ("Q1", "Q2", "Q3", "Q4"):
        print(f"[{q}] {res[q].get('sentence', res[q])}")
    print("part 2 runs:", res["part2_runs"])
    return 0


def cmd_gate_source(a) -> int:
    """G4: M1' s42 with every other date's images from another location must lose to the real one: the mean skill
    difference over the counting cells (all eight if the floor is not read yet) with its interval wholly below 0."""
    groups = {"swap": ["m1_s42_swap_k0"], "real": ["m1_s42_time_k0"], "base": ["m1_s42_time_k0"]}
    S = load(groups, "decides")
    c = OG.compare(S, "swap", "real", CELLS)
    res = {"ok": bool(c["mean"]["ci95"][1] < 0), "mean": c["mean"], "tasks": c["tasks"], "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "gate_source.json", res); print(res["ok"], res["mean"])
    return 0 if res["ok"] else 1


# ====================================================================================== self-test (CPU)
def planted_scores(delta: dict, rng_seed: int = 0, sd: float = 0.02):
    """Per-scene errors where a group's skill on every cell moves by `delta[group]` (a number, or {cell: number})."""
    rng = np.random.default_rng(rng_seed)
    base_err = {cell: rng.uniform(80, 120, N_LOC) for cell in CELLS}
    def ld(c, cell):
        e = base_err[cell]
        if c == "top":
            x = 0.3 * e
        elif c == "wrong":
            x = 1.6 * e
        else:
            g = next((g for g, ms in GROUPS_T.items() if c in ms), c)
            d = delta.get(g, 0.0)
            d = d.get(cell, 0.0) if isinstance(d, dict) else d
            ms = GROUPS_T.get(g, [c])
            k = ms.index(c) - (len(ms) - 1) / 2       # spread around the group's mean; one member: none
            sk = 0.5 + d + sd * k + np.random.default_rng(zlib.crc32(f"{c}|{cell}".encode())).normal(0, 0.02, N_LOC)
            x = 1.6 * e - sk * (1.3 * e)
        m = np.zeros((N_LOC, 4)); m[:, 0] = x * 1000; m[:, 2] = 1000; m[:, 3] = np.nan
        return m
    return ld


GROUPS_T = dict(PART1, **{b: [b] for b in BASELINES})


def planted_rows():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 190, N_LOC)
    return {"groups": g.tolist(), "in_a_group_of_the_256": (rng.random(N_LOC) < 0.4).tolist(),
            "cells": {c: {"decides": (rng.random(N_LOC) < 0.9).tolist()} for c in CELLS}}


def cmd_selftest(a) -> int:
    cases, fails = [], []
    R = planted_rows()

    def case(name, delta, q, must, must_not=(), sd=0.0):
        r = read_all(GROUPS_T, score=planted_scores(delta, sd=sd), R=R)
        s = r[q].get("sentence", "")
        ok = all(x in s for x in must) and not any(x in s for x in must_not)
        cases.append({"case": name, "q": q, "sentence": s, "ok": ok})
        if not ok:
            fails.append(name)
        return r

    case("Q1 higher", {"m1": 0.2}, "Q1", ["better than copying the nearest date", "is not called better images"])
    case("Q1 level", {}, "Q1", ["no better than copying the nearest date, within the margin"], ["better than copying the nearest date ("])
    case("Q1 lower", {"m1": -0.2}, "Q1", ["copying the nearest date does better than M1′"])
    case("Q1 mixed cells", {"m1": {c: (0.2 if c.startswith("gap") else -0.2) for c in CELLS}}, "Q1", ["By cell: ahead on", "behind on"])
    case("Q2 higher", {"m1": 0.2}, "Q2", ["The other dates improve M1′'s images"])
    case("Q2 level", {}, "Q2", ["add nothing measurable"])
    case("Q2 lower", {"m1": -0.2}, "Q2", ["worse than from that date's own inputs alone"])
    case("Q3 higher", {"m1": 0.2}, "Q3", ["better than TerraMind-B does", "over the 2 gap-fill cells"])
    case("Q3 lower", {"m1": -0.2}, "Q3", ["TerraMind-B from that day's radar fills an optical date better"])
    case("Q4 level", {}, "Q4", ["leaves M1′'s images in time level"])
    case("Q4 lower", {"m1": -0.2, "m1_alone": -0.2, "nearest": 0, "tmb": 0}, "Q4", ["Task training costs M1′'s images in time"])
    case("Q4 higher: not called better", {"m1": 0.2}, "Q4", ["not called better"])
    case("seed-dependent", {"m1": 0.04}, "Q1", ["depends on the training seed (seeds -0.0", "; mean Δ +0.040"], sd=0.06)
    case("control: the same mean, no spread, is not seed-dependent", {"m1": 0.04}, "Q1", ["(mean Δ +0.040"], ["depends on the training seed"], sd=0.0)
    case("control: a level reading is not called better", {}, "Q1", [], ["better than copying the nearest date ("])
    # the floor: a cell the base cannot do leaves the count
    r = case("floor", {"base": {"left_out:S1GRD": -0.45}}, "Q1", ["over the 7 cells the base can do"])
    if "left_out:S1GRD" not in r["not_counting"]:
        fails.append("floor: not_counting")
    # part 2's trigger
    r1 = read_all(GROUPS_T, score=planted_scores({"m1": 0.0, "m1_alone": 0.0, "base": 0.0, "nearest": 0.0, "tmb": 0.0}, sd=0.0), R=R)
    cases.append({"case": "part 2 runs on a level reading (resolved)", "ok": bool(r1["part2_runs"])})
    if not r1["part2_runs"]:
        fails.append("part2 on level")
    res = {"ok": not fails, "fails": fails, "cases": cases, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "selftest.json", res)
    for c in cases:
        print(("ok  " if c["ok"] else "FAIL") + f" {c['case']}: {c.get('sentence', '')[:200]}")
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
    sp.add_parser("tmgen")
    s = sp.add_parser("score"); s.add_argument("--conds", nargs="*")
    for x in ("gate-scorer", "gate-source", "selftest"):
        sp.add_parser(x)
    r = sp.add_parser("read"); r.add_argument("--part", type=int, choices=(1, 2), default=1)
    a = ap.parse_args()
    return {"rows": cmd_rows, "gen": cmd_gen, "gate-prompt": cmd_gate_prompt, "gate-repeat": cmd_gate_repeat,
            "decode": cmd_decode, "tmgen": cmd_tmgen, "score": cmd_score, "gate-scorer": cmd_gate_scorer,
            "gate-source": cmd_gate_source, "read": cmd_read, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
