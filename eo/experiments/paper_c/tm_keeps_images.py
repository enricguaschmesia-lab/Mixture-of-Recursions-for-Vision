#!/usr/bin/env python
"""C16.TG (docs plan C16.TG, 27 Dec): does TerraMind-B still make images once it has learned the four tasks?

Before: TerraMind-B's generation model as released, from pixels. After: the same model with the whole encoder of one C16.T
shared run (`shared_concat_lr0.0001_s4x`, seeds 42-44) in its place: the blocks, `encoder_norm` and the one input embedding,
113 tensors. The released generation decoder stays. C16.G's rows, skill, sampler, decoder, scorer, margins and verdict words
(onemodel_gen.py, imported, frozen).

Conditions `<arm>_k<k>`: sampler seed base 1000 + 100 k, decoder seed k.
  released_k0 (= the stored tm_base), released_k1, released_k2;
  s42f_k0, s43f_k1, s44f_k2 (last saves, deciding); s42l_k0, s43l_k1, s44l_k2 (lowest-loss saves, beside);
  rnd_k0 (a randomly initialised encoder, beside); src_k0 (the released network given another location's input: gate 3).

Commands (one process per unit, under the queue):
  selftest       (CPU, numpy)  every sentence branch on planted readings, the paired seed check against compare()'s, the
                               planted per-scene arrays end to end; each with a control
  check-weights  (CPU)         the six pulled saves against done.json's sha256
  gate-swap      (mor, CPU)    gate 2: what the swap moves, by name and count, on the six tasks, with controls
  gen            (mor, GPU)    one condition's tokens on the six tasks; --check: gate 1 (released_k0 bit-equal to tm_base)
  decode         (mor, GPU)    one condition's tokens to images, decoder seed k
  score          (mor, CPU)    per-scene errors (onemodel_gen.errors; --ssim fills SSIM)
  gate-scorer    (mor, CPU)    gate 4: the stored tm_base rescored here equals onemodel_gen's score; control: rolled rows
  read           (CPU, numpy)  gate 3, the verdicts and the sentences
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "generation"))
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
sys.path.insert(0, str(HERE.parents[3]))

import numpy as np  # noqa: E402

import onemodel_gen as OG  # noqa: E402   (numpy only at import)

OUT = Path(os.environ.get("TG_OUT", "/data/enric/generations/tm_keeps_images"))
WEIGHTS = Path("/data/enric/weights/paper_c/c16tg")
RUNREC = Path("/data/enric/reports/paper_c/thread1/tm_shared/tmft4/runs")
RUN = "shared_concat_lr0.0001_s{}"
TASKS = ["S1GRD-S2L2A", "S2L2A-S1GRD", "S2L2A-DEM", "S1GRD-NDVI", "S2L2A-S1RTC"]      # decide (their input was trained)
BESIDE_TASKS = ["S1GRD-DEM"]
ALL6 = TASKS + BESIDE_TASKS
S2_IN, S1_IN = [p for p in TASKS if p.startswith("S2L2A")], [p for p in TASKS if p.startswith("S1GRD")]
EMB = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224", "DEM": "untok_dem@224"}
RUN_MODS = ["S2L2A", "S1GRD", "DEM"]
N_ENC, N_TAKE = 119, 113
MISSING_OK = ("decoder", "decoder_embeddings", "decoder_norm", "decoder_proj_context", "mask_token")
SEED_BASE, TM_BATCH = 1000, 16
SEEDS = [42, 43, 44]
FINAL = {"before": ["released_k0", "released_k1", "released_k2"], "final": ["s42f_k0", "s43f_k1", "s44f_k2"],
         "lowest": ["s42l_k0", "s43l_k1", "s44l_k2"]}
LL_UPDATES = "2,368, 1,894 and 1,421 of 7,104"
FLOOR, M_TASK, M_MEAN, DROP = OG.FLOOR, OG.M_TASK, OG.M_MEAN, OG.SOURCE_DROP
LIMIT = ("TerraMind-B was fine-tuned the usual way: its encoder and four task decoders, without replay and with no image "
         "generation in the recipe. Nobody asked it to keep its images. Its generation decoder was never trained with the new "
         "encoder, so a loss may be a mismatch between the two; whether retraining that decoder, or replay, brings the images "
         "back is not tested. With a frozen encoder TerraMind-B keeps its images by construction, and its accuracy on the tasks "
         "is then a frozen encoder's, which we have not measured on these four. In these runs S1GRD was only ever seen "
         "together with the DEM.")
NOT_ONE = ("The two are not one comparison: the one model trained with a replay of its pretraining, and TerraMind-B's "
           "fine-tuning had none.")
LOSS_WORDS = ("behind", "lower, by an amount not resolved against the margin", "lower, by less than the margin")
UP_WORDS = ("level", "higher, by less than the margin", "higher, by an amount not resolved against the margin", "ahead")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


now, dump = OG.now, OG.dump


def parse_cond(c: str) -> tuple:
    m = re.fullmatch(r"(released|s4[234][fl]|rnd|src)_k([012])", c)
    if not m:
        raise SystemExit(f"unknown condition {c!r}")
    return m.group(1), int(m.group(2))


def save_file(arm: str) -> Path:
    s, kind = int(arm[1:3]), arm[3]
    d = json.loads((RUNREC / RUN.format(s) / "done.json").read_text())
    return WEIGHTS / RUN.format(s) / d["final" if kind == "f" else "lowest_loss"]["file"]


def want_sha(arm: str) -> str:
    s, kind = int(arm[1:3]), arm[3]
    d = json.loads((RUNREC / RUN.format(s) / "done.json").read_text())
    return d["final" if kind == "f" else "lowest_loss"]["sha256"]


# ====================================================================================== the encoder swap (mor)
def encoder_state(arm: str) -> dict:
    """The 119 tensors of an encoder: the released backbone's, a random one's, or a shared run's (its `encoder.` prefix off)."""
    import torch
    from terratorch.registry import BACKBONE_REGISTRY as B
    if arm in ("released", "src", "rnd"):
        if arm == "rnd":
            torch.manual_seed(0)
        m = B.build("terramind_v1_base", pretrained=arm != "rnd", modalities=RUN_MODS, merge_method="mean")
        sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    else:
        f = save_file(arm)
        if sha(f) != want_sha(arm):
            raise SystemExit(f"{f}: sha256 differs from done.json")
        z = torch.load(f, map_location="cpu")
        sd = {k[len("encoder."):]: v for k, v in z.items() if k.startswith("encoder.")}
    if len(sd) != N_ENC:
        raise SystemExit(f"{arm}: {len(sd)} encoder tensors, not {N_ENC}")
    return sd


def swap(gen, enc: dict, S: str) -> dict:
    """Load the encoder into gen.sampler.model; refuse unless exactly the expected names move and are left over."""
    tgt = gen.sampler.model
    own = tgt.state_dict()
    take = {k: v for k, v in enc.items() if k in own}
    left = sorted(set(enc) - set(take))
    other = [m for m in RUN_MODS if m != S]
    want_left = sorted(k for k in enc if any(k.startswith(f"encoder_embeddings.{EMB[m]}.") for m in other))
    if len(take) != N_TAKE or left != want_left or len(left) != N_ENC - N_TAKE:
        raise SystemExit(f"swap {S}: {len(take)} taken, left over {left}")
    if not any(k.startswith("encoder_norm.") for k in take) or \
            sum(k.startswith(f"encoder_embeddings.{EMB[S]}.") for k in take) != 3:
        raise SystemExit(f"swap {S}: the norm or the input embedding is not in what moves")
    r = tgt.load_state_dict(take, strict=False)
    bad_missing = [k for k in r.missing_keys if k.split(".")[0] not in MISSING_OK]
    if r.unexpected_keys or bad_missing:
        raise SystemExit(f"swap {S}: unexpected {r.unexpected_keys}, missing {bad_missing}")
    return {"taken": len(take), "left_over": left, "missing_prefixes": sorted({k.split(".")[0] for k in r.missing_keys})}


def build_gen(S: str, T: str, device: str):
    from terratorch.registry import FULL_MODEL_REGISTRY
    return FULL_MODEL_REGISTRY.build("terramind_v1_base_generate", modalities=[S], output_modalities=[T], pretrained=True,
                                     standardize=False).to(device).eval()


def cmd_gate_swap(a) -> int:
    """Gate 2 on the CPU: for each of the six tasks, a shared run's encoder moves 113 tensors that then equal the run's, every
    other tensor equals the released file's, the six left over are the other inputs' embeddings by name. Controls: a state
    dict without encoder_norm.weight is refused; the released backbone swapped in changes no tensor."""
    import gc
    import torch
    res, ok = {"tasks": {}}, True
    run = encoder_state("s42f")
    rel = encoder_state("released")
    for p in ALL6:
        S, T = p.split("-")
        g = build_gen(S, T, "cpu")
        before = {k: v.clone() for k, v in g.state_dict().items()}
        r0 = swap(g, rel, S)
        same_rel = all(torch.equal(before[k], v) for k, v in g.state_dict().items())
        r1 = swap(g, run, S)
        after = g.state_dict()
        moved = {f"sampler.model.{k}" for k in run if f"sampler.model.{k}" in after}
        eq_run = all(torch.equal(after[f"sampler.model.{k}"], run[k]) for k in run if f"sampler.model.{k}" in after)
        rest_eq = all(torch.equal(after[k], before[k]) for k in after if k not in moved)
        try:
            swap(g, {k: v for k, v in run.items() if k != "encoder_norm.weight"}, S)
            refused = False
        except SystemExit:
            refused = True
        t = {"released_changes_nothing": same_rel, "moved": len(moved), "moved_equal_run": eq_run,
             "everything_else_released": rest_eq, "left_over": r1["left_over"], "missing_prefixes": r1["missing_prefixes"],
             "control_no_norm_refused": refused, "released_swap": r0["taken"]}
        t["pass"] = same_rel and len(moved) == N_TAKE and eq_run and rest_eq and refused
        ok &= t["pass"]
        res["tasks"][p] = t
        print(p, t, flush=True)
        del g, before, after             # free this task's model and its copies before the next is built (the 8 GB watchdog)
        gc.collect()
    res.update(ok=bool(ok), code_sha256=sha(HERE), made=now())
    dump(OUT / "gate_swap.json", res)
    return 0 if ok else 1


# ====================================================================================== generate (mor, GPU)
def cmd_gen(a) -> int:
    import gc
    import random
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import contract as C, preprocess as P, tokenizers as TK
    gpu = TM.D.assert_gpu(False)
    TM.check_stats()
    arm, k = parse_cond(a.cond)
    seed0 = SEED_BASE + 100 * k
    enc = encoder_state("released" if arm == "src" else arm)
    rows, res = TM.spec(), {}
    odir = OUT / "gen" / a.cond
    odir.mkdir(parents=True, exist_ok=True)
    for S, T, R in TM.pairs(rows, ALL6):
        p = f"{S}-{T}"
        if (odir / f"{p}.json").exists() and not a.check:
            continue
        t0 = time.time()
        m = build_gen(S, T, TK.DEVICE)
        info = swap(m, enc, S)
        m.sampler.model.to(TK.DEVICE)
        cap = {}
        for key in m.tokenizer.keys():
            def grab(tok, *x, _k=key, **kw):
                cap[_k] = tok.detach().cpu()
                return torch.zeros(tok.shape[0], 1, 1, 1)
            m.tokenizer[key].decode_tokens = grab
        R_in = np.roll(R, len(R) // 2) if arm == "src" else R          # gate 3: another location's input, half the list away
        src = TM.D.read_rasters(S, R_in, "clean")
        toks = []

        def run_batch(b, i, base):
            x = torch.cat([P.prepare(z, S, device="cpu")[0] for z in src[i:i + TM_BATCH]]).to(TK.DEVICE)
            random.seed(base + b); torch.manual_seed(base + b)
            cap.clear()
            with torch.no_grad():
                m(x)
            (t,) = cap.values()
            return t.numpy().astype(np.uint16)
        for b, i in enumerate(range(0, len(R), TM_BATCH)):
            toks.append(run_batch(b, i, seed0))
        tok = np.concatenate(toks)
        assert tok.shape == (len(R), C.GRID, C.GRID), tok.shape
        truth = TM.D.read_tokens(T, R, "clean")
        man = {"cond": a.cond, "arm": arm, "sample": k, "seed_base": seed0, "batch": TM_BATCH, "source": S, "target": T,
               "n": len(R), "gpu": gpu, "swap": info, "token_accuracy": float((tok == truth).mean()),
               "codes_used": int(len(np.unique(tok))), "seconds": round(time.time() - t0, 1), "code_sha256": sha(HERE)}
        if a.check:                     # gate 1: the released encoder through this path gives back the stored tm_base tokens
            st = np.load(OG.TMC / "tm_base" / f"{p}.npz")
            if not np.array_equal(st["rows"], R):
                raise SystemExit(f"{p}: rows differ from tm_base's")
            man["bit_equal_tm_base"] = bool(np.array_equal(tok, st["tokens"]))
            man["control_seed1001_disagreement"] = float((run_batch(0, 0, seed0 + 1) != st["tokens"][:TM_BATCH]).mean())
            res[p] = {"bit_equal": man["bit_equal_tm_base"], "control": man["control_seed1001_disagreement"]}
            print(p, res[p], flush=True)
        np.savez(odir / f"{p}.npz", rows=R, input_rows=R_in, tokens=tok)
        (odir / f"{p}.json").write_text(json.dumps(man, indent=1) + "\n")
        print(f"{now()} gen {a.cond} {p}: token acc {man['token_accuracy']:.4f}, {man['seconds']} s ({gpu})", flush=True)
        del m, cap
        gc.collect(); torch.cuda.empty_cache()
    if a.check:
        ok = len(res) == len(ALL6) and all(v["bit_equal"] and v["control"] > 0.05 for v in res.values())
        dump(OUT / "gate_path.json", {"ok": bool(ok), "tasks": res, "code_sha256": sha(HERE), "made": now()})
        return 0 if ok else 1
    return 0


# ====================================================================================== decode (mor, GPU), score (mor, CPU)
def decoded_path(cond: str, p: str) -> Path:
    if cond == "released_k0":           # the stored tm_base decode: decoder seed 0, batch 8, as decode below (gate 1 holds its tokens)
        return OG.TMC / "decoded" / "tm_base" / f"{p}.npy"
    return OUT / "decoded" / cond / f"{p}.npy"


def cmd_decode(a) -> int:
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import tokenizers as TK
    gpu = TM.D.assert_gpu(False)
    _, k = parse_cond(a.cond)
    if a.cond == "released_k0":
        return 0
    for p in ALL6:
        f = decoded_path(a.cond, p)
        if f.exists():
            continue
        z = np.load(OUT / "gen" / a.cond / f"{p}.npz")
        if not np.array_equal(z["rows"], OG.tmc_rows()[p]):
            raise SystemExit(f"{a.cond} {p}: rows differ")
        g, T, outs, t0 = np.asarray(z["tokens"], dtype=np.int64).reshape(-1, 14, 14), p.split("-")[1], [], time.time()
        tok = TK.build(T, device=TK.DEVICE)
        with torch.no_grad():
            for i in range(0, len(g), TM.BATCH):
                outs.append(TK.decode(tok, torch.from_numpy(g[i:i + TM.BATCH]).to(TK.DEVICE), timesteps=TM.STEPS,
                                      seed=TM.DECODE_SEED + k).float().cpu().numpy())
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f.with_suffix(".tmp.npy"), np.concatenate(outs).astype(np.float16)); os.replace(f.with_suffix(".tmp.npy"), f)
        print(f"{now()} decoded {a.cond} {p} (decoder seed {TM.DECODE_SEED + k}): {time.time() - t0:.0f} s ({gpu})", flush=True)
    return 0


def cmd_score(a) -> int:
    import tm_compare_eval as TM
    rows = OG.tmc_rows()
    conds = a.conds or sorted(x.name for x in (OUT / "gen").glob("*_k*") if x.is_dir()) + ["released_k0"]
    for cond in sorted(set(conds)):
        for p in ALL6:
            f = OUT / "score" / cond / f"{p}.npy"
            if not decoded_path(cond, p).exists():
                continue
            if f.exists() and not (a.ssim and np.isnan(np.load(f)[:, 3]).any()):
                continue
            refs, rng = OG.refs_of(p, rows)
            pred = TM.physical(np.load(decoded_path(cond, p)), p.split("-")[1])
            m = TM.scene_metrics(pred, np.asarray(refs), rng) if a.ssim else OG.errors(pred, refs)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_suffix(".tmp.npy"), m); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} scored {cond} {p}", flush=True)
    return 0


def cmd_gate_scorer(a) -> int:
    """Gate 4: released_k0 scored here equals onemodel_gen's stored tm_base score (errors, rel 1e-9); control: rows rolled by one."""
    import tm_compare_eval as TM
    rows, bad = OG.tmc_rows(), []
    for p in ALL6:
        mine, theirs = np.load(OUT / "score" / "released_k0" / f"{p}.npy"), np.load(OG.OUT / "score" / "tm_base" / f"{p}.npy")
        if not np.allclose(mine[:, :3], theirs[:, :3], rtol=1e-9, atol=0):
            bad.append(p)
    p = TASKS[0]
    refs, _ = OG.refs_of(p, rows)
    m = OG.errors(np.roll(TM.physical(np.load(decoded_path("released_k0", p)), p.split("-")[1]), 1, axis=0), refs)
    th = np.load(OG.OUT / "score" / "tm_base" / f"{p}.npy")
    control = bool(abs(m[:, 0].sum() / th[:, 0].sum() - 1) > 1e-3)
    res = {"ok": not bad and control, "mismatches": bad, "control_fires": control, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "gate_scorer.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== the read (CPU, numpy)
def load(conds_tg: list, m1_samples=(0, 1, 2)) -> tuple:
    """{pair: {'W', 'ceil', 'wrong', 'c': {cond: per-location}}} for the six tasks, C16.G's location draws per pair; M1' and its
    base from onemodel_gen's stored scores. M1' uses all three samples a network if all nine exist, else sample 0."""
    locs = json.loads((OG.OUT / "rows.json").read_text())["location"]
    m1_names = [f"m1_s{s}_k{k}" for s in SEEDS for k in m1_samples]
    three = all((OG.OUT / "score" / c / f"{p}.npy").exists() for c in m1_names for p in TASKS)
    S = {}
    for p in ALL6:
        li, L = OG.loc_index(locs[p])
        ldo = lambda c: OG.per_loc(np.load(OG.OUT / "score" / c / f"{p}.npy"), li, L)  # noqa: E731
        c = {x: OG.per_loc(np.load(OUT / "score" / x / f"{p}.npy"), li, L) for x in conds_tg if (OUT / "score" / x / f"{p}.npy").exists()}
        for s in SEEDS:
            ks = m1_samples if three else (0,)
            if all((OG.OUT / "score" / f"m1_s{s}_k{k}" / f"{p}.npy").exists() for k in ks):
                c[f"m1_s{s}"] = np.mean([ldo(f"m1_s{s}_k{k}") for k in ks], axis=0)
        for k in range(3):
            if (OG.OUT / "score" / f"base_k{k}" / f"{p}.npy").exists():
                c[f"base_k{k}"] = ldo(f"base_k{k}")
        S[p] = {"W": OG.draws(L, OG.BOOT_SEED + OG.PAIRS.index(p)), "ceil": ldo("ceiling"), "wrong": ldo("wrong_scene"), "c": c}
    return S, ("three samples a network" if three else "one set of random numbers (sample 0 a network)")


def sk(T: dict, x, W=True):
    return OG.skill(x, T["ceil"], T["wrong"], T["W"] if W else None)


def compare_paired(S: dict, A: list, B: list, tasks: list, m_task=M_TASK, m_mean=M_MEAN) -> dict:
    """Δ = skill(mean of A) − skill(mean of B) per task and on the mean; the seed check pairs A[i] with B[i] (each network with
    the released network drawn at its own random numbers). With len(B) == 1 every member is paired with B[0]."""
    out, md, pts = {"tasks": {}}, [], []
    for p in tasks:
        T = S[p]
        a, b = np.mean([T["c"][x] for x in A], axis=0), np.mean([T["c"][x] for x in B], axis=0)
        d = sk(T, a) - sk(T, b)
        pt = float(sk(T, a, False) - sk(T, b, False))
        Bp = B if len(B) == len(A) else B * len(A)
        seeds = [float(sk(T, T["c"][x], False) - sk(T, T["c"][y], False)) for x, y in zip(A, Bp)]
        lo, hi = OG.ci(d)
        after = sk(T, a)
        out["tasks"][p] = {"delta": pt, "ci95": [lo, hi], "per_seed": seeds,
                           "verdict": OG.seed_check(OG.verdict(lo, hi, m_task), seeds, m_task),
                           "skill_after": float(sk(T, a, False)), "skill_after_ci95": OG.ci(after),
                           "skill_before": float(sk(T, b, False)), "skill_before_ci95": OG.ci(sk(T, b)), "_draws": d}
        md.append(d); pts.append(seeds)
    if tasks:
        m = np.mean(md, axis=0); lo, hi = OG.ci(m)
        seeds = np.mean(pts, axis=0).tolist()
        out["mean"] = {"delta": float(np.mean([out["tasks"][p]["delta"] for p in tasks])), "ci95": [lo, hi], "per_seed": seeds,
                       "verdict": OG.seed_check(OG.verdict(lo, hi, m_mean), seeds, m_mean), "tasks": list(tasks), "_draws": m}
    return out


def level_of(S: dict, names: list, tasks: list) -> dict:
    v = np.mean([sk(S[p], np.mean([S[p]["c"][x] for x in names], axis=0)) for p in tasks], axis=0)
    pt = float(np.mean([sk(S[p], np.mean([S[p]["c"][x] for x in names], axis=0), False) for p in tasks]))
    return {"skill": pt, "ci95": OG.ci(v)}


def strip(x):
    """Drop the bootstrap draws (keys starting with "_"), recursively, for the record."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def reading(S: dict, m1_label: str) -> dict:
    """Gate 3, the floor, the counting tasks, every comparison the sentences use."""
    R = {"rule": {"m_task": M_TASK, "m_mean": M_MEAN, "floor": FLOOR, "drop": DROP, "boot": OG.BOOT}, "m1_read": m1_label}
    g3 = {}
    for p in TASKS:
        T = S[p]
        a0, a1 = float(sk(T, T["c"]["released_k0"], False)), float(sk(T, T["c"]["src_k0"], False))
        g3[p] = {"skill": a0, "skill_other_input": a1, "drop": a0 - a1, "ok": bool(a0 - a1 >= DROP)}
    R["gate3"] = g3
    failed = [p for p in TASKS if not g3[p]["ok"]]
    if len(failed) > 2:
        R["refused"] = f"gate 3 fails on {len(failed)} tasks ({', '.join(failed)}): the read is refused"
        return R
    floor = {p: OG.ci(sk(S[p], np.mean([S[p]["c"][x] for x in FINAL["before"]], axis=0))) for p in TASKS}
    counting = [p for p in TASKS if g3[p]["ok"] and floor[p][0] > FLOOR]
    R.update(gate3_failed=failed, below_floor=[p for p in TASKS if floor[p][0] <= FLOOR], counting=counting)
    R["main"] = compare_paired(S, FINAL["final"], FINAL["before"], counting)
    if all(x in S[TASKS[0]]["c"] for x in FINAL["lowest"]):
        R["lowest"] = compare_paired(S, FINAL["lowest"], FINAL["before"], counting)
    R["parts"] = {name: compare_paired(S, FINAL["final"], FINAL["before"], [p for p in ps if p in counting], M_MEAN, M_MEAN).get("mean")
                  for name, ps in (("S2L2A_input", S2_IN), ("S1GRD_input", S1_IN))}
    m1, base = [f"m1_s{s}" for s in SEEDS], [f"base_k{k}" for k in range(3)]
    R["m1"] = m1_vs_base(S, m1, base, counting)      # the base is one network: its samples averaged, each M1' network against it
    dd = [R["main"]["tasks"][p]["_draws"] - R["m1"]["tasks"][p]["_draws"] for p in counting]
    if counting:
        ddm = np.mean(dd, axis=0)
        R["diff"] = {"delta": float(R["main"]["mean"]["delta"] - R["m1"]["mean"]["delta"]), "ci95": OG.ci(ddm)}
    R["levels"] = {"before": level_of(S, FINAL["before"], counting), "after": level_of(S, FINAL["final"], counting),
                   "m1": level_of(S, m1, counting), "base": level_of(S, base, counting)}
    R["null"] = compare_paired(S, ["released_k0"], ["released_k1"], counting).get("mean")
    if "rnd_k0" in S[TASKS[0]]["c"]:
        R["random_encoder"] = {p: float(sk(S[p], S[p]["c"]["rnd_k0"], False)) for p in ALL6}
    R["beside_task"] = {p: compare_paired(S, FINAL["final"], FINAL["before"], [p])["tasks"][p] for p in BESIDE_TASKS
                        if all(x in S[p]["c"] for x in FINAL["final"] + FINAL["before"])}
    return R


def m1_vs_base(S, m1, base, tasks):
    """M1' against its base, as C16.G reads it: the base's samples averaged; each network against that mean (seed check)."""
    out, md, pts = {"tasks": {}}, [], []
    for p in tasks:
        T = S[p]
        a, b = np.mean([T["c"][x] for x in m1], axis=0), np.mean([T["c"][x] for x in base], axis=0)
        d = sk(T, a) - sk(T, b); lo, hi = OG.ci(d)
        seeds = [float(sk(T, T["c"][x], False) - sk(T, b, False)) for x in m1]
        out["tasks"][p] = {"delta": float(sk(T, a, False) - sk(T, b, False)), "ci95": [lo, hi], "per_seed": seeds,
                           "verdict": OG.seed_check(OG.verdict(lo, hi, M_TASK), seeds, M_TASK), "_draws": d}
        md.append(d); pts.append(seeds)
    if tasks:
        m = np.mean(md, axis=0); lo, hi = OG.ci(m); seeds = np.mean(pts, axis=0).tolist()
        out["mean"] = {"delta": float(np.mean([out["tasks"][p]["delta"] for p in tasks])), "ci95": [lo, hi], "per_seed": seeds,
                       "verdict": OG.seed_check(OG.verdict(lo, hi, M_MEAN), seeds, M_MEAN)}
    return out


# ====================================================================================== the sentences
def f3(x):
    return f"{x:+.3f}"


def iv(c):
    return f"{f3(c['delta'])} [{f3(c['ci95'][0])}, {f3(c['ci95'][1])}]"


def lv(x):
    return f"{x['skill']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"


def tname(p):
    return p.replace("-", "→")


def lists(c: dict, tasks: list) -> dict:
    t = c["tasks"]
    nm = lambda v: [p for p in tasks if t[p]["verdict"] == v]  # noqa: E731
    return {"behind": nm("behind"), "lower_u": nm("lower, by an amount not resolved against the margin"),
            "within": nm("lower, by less than the margin"), "unres": nm("not resolved"), "seeddep": nm("seed-dependent"),
            "higher": nm("higher, by less than the margin") + nm("higher, by an amount not resolved against the margin") + nm("ahead")}


def collapse(c: dict, tasks: list) -> tuple:
    gone = [p for p in tasks if c["tasks"][p]["skill_after_ci95"][1] < FLOOR]
    unsure = [p for p in tasks if p not in gone and c["tasks"][p]["skill_after_ci95"][0] < FLOOR]
    return gone, unsure


def headline(c: dict, tasks: list, ssim: str = "") -> str:
    """The first sentence: the mean verdict, then every task that is lost, lower, not resolved, seed-dependent or higher, by name
    (under every mean verdict), the tasks that read level when anything was lost, and the collapse texts."""
    mv, n = c["mean"]["verdict"], len(tasks)
    L = lists(c, tasks)
    gone, unsure = collapse(c, tasks)
    out_c = gone + unsure
    span = f"Δ {iv(c['mean'])} over the {n} tasks"
    det = lambda ps: ", ".join(f"{tname(p)} {iv(c['tasks'][p])}" for p in ps)  # noqa: E731
    lost_b, lost_u = [p for p in L["behind"] if p not in out_c], [p for p in L["lower_u"] if p not in out_c]
    within = [p for p in L["within"] if p not in out_c]
    names = ""
    if lost_b:
        names += f" Behind on {det(lost_b)}."
    if lost_u:
        names += f" Lower, by an amount not resolved against the margin, on {det(lost_u)}."
    if within:
        names += f" Slightly lower, within the margin, on {det(within)}."
    if L["unres"]:
        names += f" Not resolved on {det(L['unres'])}."
    if L["seeddep"]:
        names += f" The three networks disagree on {det(L['seeddep'])}."
    if L["higher"]:
        names += f" Higher on {det(L['higher'])}."
    if out_c or lost_b or lost_u:
        lvl = [p for p in tasks if c["tasks"][p]["verdict"] == "level" and p not in out_c]
        if lvl:
            names += f" Level on {', '.join(tname(p) for p in lvl)}."
    if mv == "level" and not L["behind"] and not L["lower_u"] and not out_c:
        where = f"on average over these {n} tasks" if (L["unres"] or L["seeddep"]) else f"on these {n} tasks"
        s = (f"Fine-tuned on the four tasks, TerraMind-B keeps its images {where} ({span}).{names} So keeping its images after "
             f"learning the tasks is not shown to set the one model apart from TerraMind-B here, which weakens that part of our claim.")
    elif mv == "level":
        s = (f"Fine-tuned on the four tasks, TerraMind-B's images are level with the released network's on average ({span}), "
             f"but not on every task.{names}")
    elif mv == "behind":
        s = (f"Fine-tuned on the four tasks, TerraMind-B loses part of its images: {span}.{names} The loss comes from the "
             f"fine-tuned encoder under the released generation decoder. Whether the encoder lost what images need, or the decoder "
             f"can no longer read it, is not tested; nor does it show that TerraMind-B cannot hold both.")
    elif mv == "lower, by less than the margin":
        s = f"Fine-tuned on the four tasks, TerraMind-B's images are slightly lower than the released network's ({span}), by less than the margin.{names}"
    elif mv == "lower, by an amount not resolved against the margin":
        s = (f"Fine-tuned on the four tasks, TerraMind-B's images are lower than the released network's; whether by more than the "
             f"margin is not resolved ({span}).{names}")
    elif mv == "seed-dependent":
        ps = ", ".join(f3(x) for x in c["mean"]["per_seed"])
        s = (f"Whether learning the four tasks costs TerraMind-B its images is not resolved: the three networks disagree "
             f"({span}; per network {ps}).{names}")
    elif mv == "not resolved":
        s = f"Whether learning the four tasks costs TerraMind-B its images is not resolved ({span}).{names}"
    else:   # higher or ahead
        s = (f"Fine-tuned on the four tasks, TerraMind-B's images read closer to the truth in MAE than the released network's "
             f"({span}, {mv}). This is not called better: a network whose samples spread less scores a lower MAE without knowing "
             f"more{' (' + ssim + ')' if ssim else ''}.{names}")
    for p in gone:
        t = c["tasks"][p]
        s += (f" It no longer does {tname(p)} (skill {t['skill_before']:.3f} → {t['skill_after']:.3f} "
              f"[{t['skill_after_ci95'][0]:.3f}, {t['skill_after_ci95'][1]:.3f}]).")
    for p in unsure:
        t = c["tasks"][p]
        s += (f" It is not shown to do {tname(p)} any more (skill {t['skill_before']:.3f} → {t['skill_after']:.3f} "
              f"[{t['skill_after_ci95'][0]:.3f}, {t['skill_after_ci95'][1]:.3f}]).")
    return s


def ssim_text(M: dict) -> str:
    if not M or M.get("ssim", {}).get("before") is None or M["ssim"].get("after") is None:
        return "SSIM beside: not scored"
    return f"SSIM beside, mean over the tasks and scenes: {M['ssim']['before']:.3f} before, {M['ssim']['after']:.3f} after"


def sentences(R: dict) -> dict:
    if "refused" in R:
        return {"text": R["refused"] + ".", "parts": {}}
    tasks, c = R["counting"], R["main"]
    P = {"headline": headline(c, tasks, ssim_text(R.get("measures")))}
    L = R["levels"]
    P["levels"] = (f"Over these tasks TerraMind-B's skill goes from {lv(L['before'])} to {lv(L['after'])} (from pixels, at its "
                   f"last save); M1′ is at {lv(L['m1'])} and its base at {lv(L['base'])} (from tokens).")
    s1, s2 = R["parts"].get("S1GRD_input"), R["parts"].get("S2L2A_input")
    s2_lost = [p for p in S2_IN if p in tasks and c["tasks"][p]["verdict"] in ("behind", "lower, by an amount not resolved against the margin")]
    if s1 and s2 and c["mean"]["verdict"] in LOSS_WORDS and s1["verdict"] in LOSS_WORDS and s2["verdict"] in UP_WORDS and not s2_lost:
        P["s1grd"] = (f"The loss is on the S1GRD-input tasks ({s1['verdict']}, Δ {iv(s1)}), on an input the four tasks only "
                      f"ever showed together with the DEM; the S2L2A-input tasks read {s2['verdict']} (Δ {iv(s2)}). These two "
                      f"part-means decide nothing.")
    if "lowest" in R:
        lw, mw = R["lowest"]["mean"]["verdict"], c["mean"]["verdict"]
        P["lowest"] = (f"At its lowest-loss saves (updates {LL_UPDATES}) the reading is {lw} instead (Δ {iv(R['lowest']['mean'])})."
                       if lw != mw else f"Its lowest-loss saves (updates {LL_UPDATES}) read the same ({lw}, Δ {iv(R['lowest']['mean'])}).")
    m, d = R["m1"]["mean"], R["diff"]
    s = (f"Beside, on the same {len(tasks)} tasks, M1′ against its base reads {m['verdict']} (Δ {iv(m)}; {R['m1_read']}). "
         f"TerraMind-B's change minus M1′'s reads {iv(d)}.")
    lo, hi = d["ci95"]
    if hi < 0 or lo > 0:     # "loses more" needs the interval, a loss word for the loser, and its three networks each below the other's
        tm_lose = hi < 0
        verd = c["mean"]["verdict"] if tm_lose else m["verdict"]
        mine, theirs = (c["mean"]["per_seed"], m["per_seed"]) if tm_lose else (m["per_seed"], c["mean"]["per_seed"])
        sep = max(mine) < min(theirs)
        who = "TerraMind-B" if tm_lose else "the one model"
        if verd in LOSS_WORDS and sep:
            s += (" So TerraMind-B, fine-tuned without replay, loses more of its images here than the one model." if tm_lose else
                  " So the one model loses more of its images here than TerraMind-B, which was fine-tuned without replay.")
        else:
            first = "TerraMind-B's change reads lower than the one model's" if tm_lose else "The one model's change reads lower than TerraMind-B's"
            why = (f"no loss is shown for {who}" if verd not in LOSS_WORDS else
                   "the networks do not separate (not each of its three below each of the other's)")
            s += f" {first}, but {why}, so neither is said to lose more."
    else:
        s += " The difference is not resolved, so neither is said to lose more."
    P["m1"] = s + " " + NOT_ONE
    if R.get("gate3_failed"):
        P["gate3"] = (f"Another location's input did not cost the released network {DROP} of skill on "
                      f"{', '.join(tname(p) for p in R['gate3_failed'])}, so the measure cannot see a loss there: read beside, not counted.")
    if R.get("below_floor"):
        P["floor"] = f"The released network's skill does not clear {FLOOR} on {', '.join(tname(p) for p in R['below_floor'])}: not counted."
    P["limit"] = LIMIT
    order = ["headline", "levels", "s1grd", "lowest", "m1", "gate3", "floor", "limit"]
    return {"text": " ".join(P[k] for k in order if k in P), "parts": P}


def measures(tasks: list) -> dict:
    """Beside, deciding nothing: mean SSIM (score --ssim's column 3, over scenes, then the group's members, then the tasks) and the
    token agreement with the true tokens (gen's record), for before, the last saves and the lowest-loss saves."""
    out = {"ssim": {}, "token_accuracy": {}}
    for g, names in (("before", FINAL["before"]), ("after", FINAL["final"]), ("lowest", FINAL["lowest"])):
        ss, ta = [], []
        for p in tasks:
            v = [np.load(OUT / "score" / x / f"{p}.npy")[:, 3] for x in names if (OUT / "score" / x / f"{p}.npy").exists()]
            ss.append(float(np.mean([np.mean(z) for z in v])) if len(v) == 3 and not any(np.isnan(z).any() for z in v) else None)
            t = [json.loads((OUT / "gen" / x / f"{p}.json").read_text())["token_accuracy"] for x in names
                 if (OUT / "gen" / x / f"{p}.json").exists()]
            ta.append(float(np.mean(t)) if len(t) == 3 else None)
        out["ssim"][g] = float(np.mean(ss)) if ss and None not in ss else None
        out["token_accuracy"][g] = float(np.mean(ta)) if ta and None not in ta else None
    return out


def cmd_read(a) -> int:
    conds = FINAL["before"] + FINAL["final"] + FINAL["lowest"] + ["rnd_k0", "src_k0"]
    S, label = load(conds)
    need = FINAL["before"] + FINAL["final"] + ["src_k0"]
    miss = [f"{x} {p}" for p in TASKS for x in need if x not in S[p]["c"]]
    if miss:
        raise SystemExit(f"not scored: {miss[:6]}…")
    R = reading(S, label)
    if "refused" not in R:
        R["measures"] = measures(R["counting"])
    out = {"reading": strip(R)}
    out["sentences"] = sentences(R)
    out.update(code_sha256=sha(HERE), onemodel_gen_sha256=sha(Path(OG.__file__)), made=now())
    dump(OUT / "read.json", out)
    print(out["sentences"]["text"])
    return 0


# ====================================================================================== self-test (planted)
def plant(rng, deltas: dict, L=120, noise=0.01, seed_off=None, rel_noise=0.0) -> dict:
    """Per-location arrays for the six tasks: ceiling, wrong, released k0-k2, a version shifted by deltas[p] of skill (each
    network paired with its released sample), M1' and base equal (Δ 0), src far off."""
    S = {}
    for i, p in enumerate(ALL6):
        cnt = np.full(L, 1000.0)
        ceil = np.c_[rng.uniform(50, 60, L) * 10, cnt]
        wrong = np.c_[ceil[:, 0] + rng.uniform(400, 600, L) * 10, cnt]
        span = wrong[:, 0] - ceil[:, 0]
        base_rel = ceil[:, 0] + 0.3 * span
        c = {}
        for k in range(3):
            r = base_rel + rel_noise * span * rng.standard_normal(L)
            c[f"released_k{k}"] = np.c_[r, cnt]
        for j, s in enumerate(SEEDS):
            k = j
            d = deltas.get(p, 0.0) + (seed_off.get(s, 0.0) if seed_off else 0.0)
            shift = d * span + noise * span * rng.standard_normal(L)          # d: skill lost
            c[f"s{s}f_k{k}"] = np.c_[c[f"released_k{k}"][:, 0] + shift, cnt]
            c[f"s{s}l_k{k}"] = c[f"s{s}f_k{k}"].copy()
            c[f"m1_s{s}"] = np.c_[ceil[:, 0] + 0.45 * span + 0.01 * span * rng.standard_normal(L), cnt]
        for k in range(3):
            c[f"base_k{k}"] = np.c_[ceil[:, 0] + 0.45 * span + 0.01 * span * rng.standard_normal(L), cnt]
        c["src_k0"] = np.c_[ceil[:, 0] + 0.95 * span, cnt]
        S[p] = {"W": OG.draws(L, 7 + i), "ceil": ceil, "wrong": wrong, "c": c}
    return S


def planted_reading(mv: str, tv: dict, after=None, parts=None, ll=None, diff=(-0.01, -0.03, 0.01), per_seed=None,
                    m1=("not resolved", [-0.009, -0.007, -0.008]), ssim=None) -> dict:
    tasks = list(TASKS)
    T = {}
    for p in tasks:
        a = (after or {}).get(p, (0.70, 0.62, 0.78))
        T[p] = {"delta": -0.01, "ci95": [-0.03, 0.01], "per_seed": [-0.01] * 3, "verdict": tv.get(p, "level"),
                "skill_before": 0.74, "skill_after": a[0], "skill_after_ci95": [a[1], a[2]]}
    c = {"tasks": T, "mean": {"delta": -0.01, "ci95": [-0.02, 0.0], "per_seed": per_seed or [-0.01] * 3, "verdict": mv}}
    lvl = {"skill": 0.7, "ci95": [0.68, 0.72]}
    R = {"counting": tasks, "main": c, "levels": {"before": lvl, "after": lvl, "m1": lvl, "base": lvl},
         "parts": parts or {"S1GRD_input": {"delta": 0, "ci95": [-0.01, 0.01], "verdict": "level"},
                            "S2L2A_input": {"delta": 0, "ci95": [-0.01, 0.01], "verdict": "level"}},
         "m1": {"mean": {"delta": -0.008, "ci95": [-0.029, 0.012], "verdict": m1[0], "per_seed": m1[1]}},
         "diff": {"delta": diff[0], "ci95": [diff[1], diff[2]]}, "m1_read": "planted", "gate3_failed": [], "below_floor": []}
    if ll:
        R["lowest"] = {"mean": {"delta": -0.1, "ci95": [-0.12, -0.08], "verdict": ll}}
    if ssim:
        R["measures"] = {"ssim": {"before": ssim[0], "after": ssim[1]}}
    return R


def cmd_selftest(a) -> int:
    cases, fails = {}, []

    def case(name, text, must=(), must_not=()):
        body = text[:-len(LIMIT)] if text.endswith(LIMIT) else text          # the fixed limit says "keeps its images by construction"
        ok = all(m in text for m in must) and not any(m in body for m in must_not)
        bad_words = re.search(r"\bforget|\bforgets", text) or ("better" in text and "not called better" not in text)
        ok = ok and not bad_words and text.endswith(LIMIT)
        cases[name] = {"ok": bool(ok), "text": text}
        if not ok:
            fails.append(name)

    lvl = sentences(planted_reading("level", {}))["text"]
    case("level", lvl, ["keeps its images on these 5 tasks", "not shown to set the one model apart", "weakens", "M1′ against its base reads not resolved", NOT_ONE, "from pixels", "from tokens"],
         [" also ", "loses part"])
    case("level_task_behind", sentences(planted_reading("level", {"S2L2A-DEM": "behind"}))["text"],
         ["level with the released network's on average", "but not on every task. Behind on S2L2A→DEM", "Level on S1GRD→S2L2A"], ["keeps its images"])
    case("level_task_lower_u", sentences(planted_reading("level", {"S1GRD-NDVI": "lower, by an amount not resolved against the margin"}))["text"],
         ["but not on every task. Lower, by an amount not resolved against the margin, on S1GRD→NDVI"], ["keeps its images"])
    case("level_seeddep_named", sentences(planted_reading("level", {"S1GRD-NDVI": "seed-dependent"}))["text"],
         ["keeps its images on average over these 5 tasks", "The three networks disagree on S1GRD→NDVI"], ["on these 5 tasks"])
    case("behind", sentences(planted_reading("behind", {"S2L2A-DEM": "behind"}))["text"],
         ["loses part of its images", "Behind on S2L2A→DEM", "comes from the fine-tuned encoder under the released generation decoder",
          "cannot hold both"], ["no longer fit together", "keeps its images"])
    case("collapse_gone", sentences(planted_reading("behind", {"S2L2A-DEM": "behind"}, after={"S2L2A-DEM": (0.04, 0.01, 0.08)}))["text"],
         ["It no longer does S2L2A→DEM (skill 0.740 → 0.040 [0.010, 0.080])", "Level on S1GRD→S2L2A, S2L2A→S1GRD, S1GRD→NDVI, S2L2A→S1RTC"],
         ["Behind on S2L2A→DEM", "not shown to do S2L2A→DEM"])
    case("collapse_unsure", sentences(planted_reading("behind", {"S2L2A-DEM": "behind"}, after={"S2L2A-DEM": (0.12, 0.05, 0.20)}))["text"],
         ["It is not shown to do S2L2A→DEM any more (skill 0.740 → 0.120 [0.050, 0.200])"], ["no longer does S2L2A→DEM"])
    case("collapse_control_above", sentences(planted_reading("behind", {"S2L2A-DEM": "behind"}, after={"S2L2A-DEM": (0.30, 0.11, 0.45)}))["text"],
         ["Behind on S2L2A→DEM"], ["no longer does", "not shown to do"])
    case("lower_within", sentences(planted_reading("lower, by less than the margin", {}))["text"], ["slightly lower", "by less than the margin"], ["keeps its images"])
    case("lower_u", sentences(planted_reading("lower, by an amount not resolved against the margin", {}))["text"],
         ["whether by more than the margin is not resolved"], ["keeps its images"])
    case("not_resolved", sentences(planted_reading("not resolved", {}))["text"], ["costs TerraMind-B its images is not resolved"], ["keeps", "loses part"])
    case("seed_dependent", sentences(planted_reading("seed-dependent", {}, per_seed=[-0.1, 0.0, 0.01]))["text"],
         ["the three networks disagree", "per network -0.100, +0.000, +0.010"])
    case("higher", sentences(planted_reading("higher, by less than the margin", {}))["text"], ["not called better", "closer to the truth in MAE", "SSIM beside: not scored"], ["keeps its images"])
    case("higher_ssim", sentences(planted_reading("ahead", {}, ssim=(0.41, 0.38)))["text"], ["SSIM beside, mean over the tasks and scenes: 0.410 before, 0.380 after"])
    case("ahead", sentences(planted_reading("ahead", {}))["text"], ["not called better"])
    s1loss = {"S1GRD_input": {"delta": -0.06, "ci95": [-0.08, -0.04], "verdict": "lower, by an amount not resolved against the margin"},
              "S2L2A_input": {"delta": 0, "ci95": [-0.01, 0.01], "verdict": "level"}}
    case("s1grd_only", sentences(planted_reading("lower, by an amount not resolved against the margin", {}, parts=s1loss))["text"],
         ["on an input the four tasks only ever showed together with the DEM", "part-means decide nothing"])
    s1ctl = {"S1GRD_input": s1loss["S1GRD_input"], "S2L2A_input": {"delta": 0, "ci95": [-0.03, 0.02], "verdict": "not resolved"}}
    case("s1grd_clause_not_under_level", sentences(planted_reading("level", {}, parts=s1loss))["text"], [], ["only ever showed together with the DEM"])
    case("s1grd_clause_not_with_s2_task_lost", sentences(planted_reading("lower, by an amount not resolved against the margin", {"S2L2A-DEM": "behind"}, parts=s1loss))["text"],
         [], ["only ever showed together with the DEM"])
    case("s1grd_only_control_s2_unresolved", sentences(planted_reading("lower, by an amount not resolved against the margin", {}, parts=s1ctl))["text"],
         [], ["only ever showed together with the DEM"])
    case("lowest_differs", sentences(planted_reading("level", {}, ll="behind"))["text"], ["At its lowest-loss saves", "the reading is behind instead"])
    case("lowest_same", sentences(planted_reading("level", {}, ll="level"))["text"], ["lowest-loss saves", "read the same (level"])
    case("diff_below", sentences(planted_reading("behind", {}, diff=(-0.1, -0.15, -0.05), per_seed=[-0.12, -0.10, -0.09]))["text"],
         ["TerraMind-B, fine-tuned without replay, loses more of its images here than the one model"])
    # point 1: "loses more" needs a loss word for the loser and its networks each below the other's
    case("diff_below_seeddep", sentences(planted_reading("seed-dependent", {}, diff=(-0.04, -0.07, -0.01), per_seed=[-0.13, 0.0, 0.0]))["text"],
         ["TerraMind-B's change reads lower than the one model's, but no loss is shown for TerraMind-B", "neither is said to lose more"],
         ["loses more of its images here"])
    case("diff_below_tm_level", sentences(planted_reading("level", {}, diff=(-0.06, -0.08, -0.04), m1=("higher, by an amount not resolved against the margin", [0.05, 0.06, 0.07])))["text"],
         ["no loss is shown for TerraMind-B"], ["loses more of its images here"])
    case("diff_below_overlap", sentences(planted_reading("behind", {}, diff=(-0.06, -0.08, -0.04), per_seed=[-0.12, -0.10, 0.0]))["text"],
         ["the networks do not separate"], ["loses more of its images here"])
    case("diff_above_m1_unresolved", sentences(planted_reading("higher, by less than the margin", {}, diff=(0.05, 0.02, 0.08), per_seed=[0.04, 0.04, 0.04]))["text"],
         ["The one model's change reads lower than TerraMind-B's, but no loss is shown for the one model"], ["loses more of its images here"])
    case("diff_unresolved", sentences(planted_reading("behind", {}, diff=(-0.05, -0.12, 0.02)))["text"],
         ["neither is said to lose more"], ["loses more of its images here"])
    case("diff_above", sentences(planted_reading("level", {}, diff=(0.05, 0.02, 0.08), m1=("behind", [-0.09, -0.07, -0.06])))["text"],
         ["the one model loses more of its images here than TerraMind-B, which was fine-tuned without replay"])
    # point 2: lost and higher tasks named under every mean verdict
    case("names_under_lower_within", sentences(planted_reading("lower, by less than the margin", {"S1GRD-S2L2A": "behind", "S1GRD-NDVI": "behind"}))["text"],
         ["Behind on S1GRD→S2L2A", "S1GRD→NDVI"])
    case("names_under_not_resolved", sentences(planted_reading("not resolved", {"S2L2A-DEM": "lower, by an amount not resolved against the margin"}))["text"],
         ["Lower, by an amount not resolved against the margin, on S2L2A→DEM"])
    hi4 = {q: "higher, by less than the margin" for q in TASKS if q != "S2L2A-DEM"} | {"S2L2A-DEM": "behind"}
    case("names_gains_hide_loss", sentences(planted_reading("level", hi4))["text"],
         ["but not on every task. Behind on S2L2A→DEM", "Higher on S1GRD→S2L2A"], ["keeps its images"])
    r = planted_reading("level", {}); r["gate3_failed"] = ["S2L2A-S1RTC"]
    case("gate3_one_failed", sentences(r)["text"], ["did not cost the released network 0.2 of skill on S2L2A→S1RTC"])
    # end to end on planted per-scene arrays
    rng = np.random.default_rng(0)
    S = plant(rng, {})
    R = reading(S, "planted")
    case("e2e_level", sentences(R)["text"], ["keeps its images on these 5 tasks"])
    cases["e2e_level"]["mean"] = strip(R["main"]["mean"])
    S = plant(np.random.default_rng(1), {p: 0.15 for p in TASKS})
    R = reading(S, "planted")
    case("e2e_behind", sentences(R)["text"], ["loses part of its images"], ["keeps"])
    S = plant(np.random.default_rng(2), {"S2L2A-DEM": 0.65})
    R = reading(S, "planted")
    case("e2e_collapse", sentences(R)["text"], ["no longer does S2L2A→DEM"])
    S = plant(np.random.default_rng(3), {p: 0.15 for p in S1_IN})
    R = reading(S, "planted")
    case("e2e_s1grd_only", sentences(R)["text"], ["only ever showed together with the DEM"])
    # gate 3: one failure counted out; three failures refuse
    S = plant(np.random.default_rng(4), {})
    for p in TASKS[:1]:
        S[p]["c"]["src_k0"] = S[p]["c"]["released_k0"].copy()
    R = reading(S, "planted")
    case("e2e_gate3_one", sentences(R)["text"], ["did not cost the released network", "over the 4 tasks"])
    for p in TASKS[:3]:
        S[p]["c"]["src_k0"] = S[p]["c"]["released_k0"].copy()
    R = reading(S, "planted")
    cases["e2e_gate3_three_refused"] = {"ok": "refused" in R, "text": sentences(R)["text"]}
    if "refused" not in R:
        fails.append("e2e_gate3_three_refused")
    # the paired seed check: network 43 equals released k1 exactly, k1 is far from k0 and k2. Paired: level; against b's mean
    # (onemodel_gen.compare's per_seed) it would not be. Control: pairing with the mean gives another per-seed value.
    S = plant(np.random.default_rng(5), {}, noise=0.0)
    for p in ALL6:
        T = S[p]; span = T["wrong"][:, 0] - T["ceil"][:, 0]
        T["c"]["released_k1"] = T["c"]["released_k1"].copy(); T["c"]["released_k1"][:, 0] += 0.2 * span
        T["c"]["s43f_k1"] = T["c"]["released_k1"].copy()
    c = compare_paired(S, FINAL["final"], FINAL["before"], TASKS)
    vs_mean = [float(sk(S[p], S[p]["c"]["s43f_k1"], False) - sk(S[p], np.mean([S[p]["c"][x] for x in FINAL["before"]], axis=0), False)) for p in TASKS]
    pair_ok = all(abs(c["tasks"][p]["per_seed"][1]) < 1e-12 for p in TASKS) and all(abs(x) > 0.05 for x in vs_mean)
    cases["paired_seed_check"] = {"ok": bool(pair_ok), "paired_s43": [c["tasks"][p]["per_seed"][1] for p in TASKS], "against_mean_s43": vs_mean}
    if not pair_ok:
        fails.append("paired_seed_check")
    # the condition names and the decoder seeds
    names_ok = [parse_cond(x) for x in FINAL["final"]] == [("s42f", 0), ("s43f", 1), ("s44f", 2)]
    try:
        parse_cond("s45f_k0"); names_ok = False
    except SystemExit:
        pass
    cases["condition_names"] = {"ok": bool(names_ok)}
    if not names_ok:
        fails.append("condition_names")
    res = {"ok": not fails, "fails": fails, "n": len(cases), "cases": cases, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "selftest.json", res)
    for k, v in cases.items():
        print(("PASS " if v["ok"] else "FAIL ") + k)
    print(f"{len(cases) - len(fails)}/{len(cases)} pass")
    return 0 if not fails else 1


def cmd_check_weights(a) -> int:
    res = {}
    for s in SEEDS:
        for kind in "fl":
            arm = f"s{s}{kind}"
            f = save_file(arm)
            res[arm] = {"file": str(f), "ok": f.exists() and sha(f) == want_sha(arm)}
    ok = all(v["ok"] for v in res.values())
    dump(OUT / "weights_check.json", {"ok": ok, "files": res, "made": now()})
    print(res)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest"); sp.add_parser("check-weights"); sp.add_parser("gate-swap"); sp.add_parser("gate-scorer"); sp.add_parser("read")
    g = sp.add_parser("gen"); g.add_argument("--cond", required=True); g.add_argument("--check", action="store_true")
    d = sp.add_parser("decode"); d.add_argument("--cond", required=True)
    s = sp.add_parser("score"); s.add_argument("--conds", nargs="*"); s.add_argument("--ssim", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"selftest": cmd_selftest, "check-weights": cmd_check_weights, "gate-swap": cmd_gate_swap, "gen": cmd_gen,
            "decode": cmd_decode, "score": cmd_score, "gate-scorer": cmd_gate_scorer, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
