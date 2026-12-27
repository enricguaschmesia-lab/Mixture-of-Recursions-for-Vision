#!/usr/bin/env python
"""Paper C, Thread 1: does the one model still generate images? TerraMind's nine generation tasks on the 256 stored rows per
task (eo/experiments/generation/tm_compare_gen.py's rows.json), for the M arms, their base and TerraMind-B from tokens.

Every model uses tm_compare's protocol unchanged: the prompt [BO_S, 196 source tokens, EO_S, BO_T], the cached slot sampler
(eo.generate.cached.sample) at temperature 1 and top-p 0.8, batch 32, seed = seed base + batch index, fp32 on the GTX Titan X;
TerraMind's tokenizer decoder with 10 steps and seed 0 per batch (tm_compare_eval's constants, imported); its scorer
(physical units, pooled MAE, SSIM per scene). Outputs go under OUT, never into tm_compare's own folders or summary.

    .venv  python onemodel_gen.py rows                                   CPU: the rows' locations, the layout gate's CPU half
    .venv  python onemodel_gen.py gen --model TAG [--sample K] [--pairs S-T ...] [--swap]      GPU (Titan X)
    mor    python onemodel_gen.py tmgen --sample K                       GPU: TerraMind-B from tokens, another sample
    mor    python onemodel_gen.py decode --cond COND [--pairs ...]       GPU (Titan X)
    mor    python onemodel_gen.py score [--conds ...]                    CPU: per-scene metrics, stored conditions included
    any    python onemodel_gen.py gate-path | gate-scorer | gate-source  read the gates' records (gate-scorer computes)
    any    python onemodel_gen.py read [--dry]                           CPU: the rule; --dry reads stored conditions only
    any    python onemodel_gen.py selftest                               CPU: planted cases for every outcome and control
A condition is <model>_k<K> (sample K: seed base 1000 + 100 K; bases 1000/1001/1002 would share batch seeds across samples).
Beside, deciding nothing (26 Dec): `gen --top-p 1.0` samples at temperature 1 over the whole slot (the project's sampler,
tm_compare's "t1"), with the same seeds; its conditions are <model>_k<K>_t1, read by `read --sampler t1` and gated by
`gate-path --sampler t1` against tm_compare's stored t1 tokens. Without --top-p every path is the deciding one, unchanged.
Beside, deciding nothing (26 Dec, C16.G's size read): the 393M base (b360ext: B360-tr-x10-NC's checkpoint-8250 extended to the
temporal nc table, a fresh init) against the 153M base of the same recipe and init (b153: B10c-tr-x10-NC's checkpoint-33000),
three samples each at the deciding sampler; `gate-repeat --model TAG` (GPU) checks that a first batch repeats itself bit for bit
and that another sample's does not; `read --size` reads them, with wording fixed before any number. A model's architecture is its
ARCH entry (N6's, ARM_CONFIG, when it has none). Every other path is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
for _p in (REPO, REPO / "eo", REPO / "eo/scripts", HERE.parent, HERE.parents[1] / "generation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("OMG_OUT", "/data/enric/generations/onemodel_gen"))
TMC = Path("/data/enric/generations/tm_compare")
SUMMARY = Path("/data/enric/reports/tm_compare/summary.json")
GPU = "GTX TITAN X"
PAIRS = ["S1GRD-S2L2A", "S1RTC-S2L2A", "S2L2A-S1GRD", "S2L2A-DEM", "S1GRD-NDVI", "S1GRD-DEM", "S1RTC-DEM", "S1RTC-NDVI",
         "S2L2A-S1RTC"]
ARM_CONFIG = "eo_terramesh/arm_b10cltrxnct_vanilla"        # N6's and every M arm's architecture (consistency_step3b's)
R = "/data/enric/runs/pretrain"
MODELS = {   # tag -> (checkpoint, vocab size, role)
    "gate149": (f"{R}/phase3/vanilla10cltrxnc_20261114_185037/checkpoint-33000", 81_188, "gate"),
    "base": (f"{R}/temporal/vanilla10cltrxnct_n6_20261204_100011/checkpoint-20720", 81_296, "base"),
    "n6final": (f"{R}/temporal/vanilla10cltrxnct_n6_20261204_100011/checkpoint-23680", 81_296, "beside"),
    "m1_s42": (f"{R}/paper_c/t1m1r_s42_20261208_1943/checkpoint-3067", 85_680, "m1"),
    "m1_s43": (f"{R}/paper_c/t1m15_s43_20261211_1522/checkpoint-3068", 85_680, "m1"),
    "m1_s44": (f"{R}/paper_c/t1m15_s44_20261211_1522/checkpoint-3068", 85_680, "m1"),
    "eh_s42": (f"{R}/paper_c/t1c16_ehalf_s42_20261220_1343/checkpoint-6134", 85_680, "eh"),
    "eh_s43": (f"{R}/paper_c/t1c162_ehalf_s43_20261223_1043/checkpoint-6136", 85_680, "eh"),
    "eh_s44": (f"{R}/paper_c/t1c162_ehalf_s44_20261223_1257/checkpoint-6135", 85_680, "eh"),
    "m0l": (f"{R}/paper_c/t1c16_m0l_s42_20261220_1343/checkpoint-6134", 85_680, "beside"),
    "b360ext": (f"{R}/paper_c/base/b360trxnc_ext_temporal_nc_ckpt8250", 81_296, "size"),
    "b153": (f"{R}/phase3/vanilla10ctrxnc_20261114_181026/checkpoint-33000", 81_188, "size"),
}
ARCH = {"b360ext": "eo_terramesh/arm_b360trxnct_vanilla"}   # T360's shape (960/32/15/5/2560); b153 has N6's shape
N_PARAMS = {"b360ext": 392_679_360}                          # checked at load: built at its own shape, not N6's
SEED0, BATCH, TOP_P = 1000, 32, 0.8
CACHE_TOL, CONTROL_MIN = 1e-3, 1.0
# ---- the rule (docs/plans/paper_c_c16_scaling.md, C16.G, revised 25 Dec): fixed before any number
M_TASK, M_MEAN, FLOOR, SOURCE_DROP = 0.05, 0.025, 0.10, 0.20
BOOT, BOOT_SEED = 4000, 0
GROUPS = {"base": ["base_k0", "base_k1", "base_k2"], "m1": ["m1_s42_k0", "m1_s43_k0", "m1_s44_k0"],
          "eh": ["eh_s42_k0", "eh_s43_k0", "eh_s44_k0"], "tmtok": ["tm_base_tok", "tmtok_k1", "tmtok_k2"],
          "n6final": ["n6final_k0"], "m0l": ["m0l_k0"], "tm_base": ["tm_base"], "tm_large": ["tm_large"],
          "b360": ["b360ext_k0", "b360ext_k1", "b360ext_k2"], "b153": ["b153_k0", "b153_k1", "b153_k2"]}
LABEL = {"m1": "M1′", "eh": "E-half", "base": "the base (N6 at save 20,720)", "tmtok": "TerraMind-B from tokens"}
FORGET = {"m1": "+0.0259 nats (M1′'s five seeds against C1.2's M0)", "eh": "+0.0189 nats (E-half's three seeds against M0-long)"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def dump(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".tmp").write_text(json.dumps(d, indent=1, default=str) + "\n")
    os.replace(p.with_suffix(".tmp"), p)


def tmc_rows() -> dict:
    s = json.loads((TMC / "rows.json").read_text())
    if s["token_set"] != "clean" or s["n"] != 256 or sorted(s["rows"]) != sorted(PAIRS):
        raise SystemExit("tm_compare's rows.json is not the 256-row clean set of the nine tasks")
    return {p: np.asarray(v, dtype=np.int64) for p, v in s["rows"].items()}


# ====================================================================================== rows and layout (.venv, CPU)
def cmd_rows(a) -> int:
    import consistency_step3b as S3
    from eo.data.eval_split import load_row_table
    from eo.data import eo_vocab, eo_vocab_nc
    t, rows = load_row_table(str(S3.VAL)), tmc_rows()
    corpus, sid = t.corpus.values, t.sample_id.values
    loc = lambda r: f"{corpus[r]}|" + "_".join(sid[r].split("_")[:1 if corpus[r] == "ssl4eos12" else 2])  # noqa: E731
    ds = S3.replay_ds()
    checks, layout = {}, {}
    for p in PAIRS:
        S, T = p.split("-")
        c = prompt(ds, int(rows[p][0]), S, T)
        nS, nT = eo_vocab_nc.get_modality(S), eo_vocab_nc.get_modality(T)
        vS = eo_vocab.get_modality(S)
        layout[p] = {"bo_s": int(c[0]), "eo_s": int(c[-2]), "bo_t": int(c[-1]), "max_id": int(c.max())}
        checks[f"{p}: nc BO/EO ids"] = (int(c[0]), int(c[-2]), int(c[-1])) == (nS.bo_id, nS.eo_id, nT.bo_id)
        checks[f"{p}: control, v1's BO_S refused"] = vS.bo_id != nS.bo_id and not layout_ok(_set(c, 0, vS.bo_id), S, T)
        checks[f"{p}: ids below every model's table"] = int(c.max()) < min(v for _, v, _ in MODELS.values())
    missing = [k for k, (ck, _, _) in MODELS.items() if not (Path(ck) / "config.json").exists()]
    vocab = {k: json.loads((Path(ck) / "config.json").read_text())["vocab_size"] for k, (ck, _, _) in MODELS.items() if k not in missing}
    checks["every checkpoint on disk"] = not missing
    checks["every vocab size as listed"] = all(vocab[k] == MODELS[k][1] for k in vocab)
    ok = all(checks.values())
    dump(OUT / "rows.json", {"ok": ok, "checks": checks, "missing": missing, "vocab": vocab, "layout": layout,
                             "location": {p: [loc(int(r)) for r in rows[p]] for p in PAIRS}, "made": now(), "code_sha256": sha(HERE)})
    print(json.dumps(checks, indent=1)); print("ok" if ok else "FAILED")
    return 0 if ok else 1


def _set(c, i, v):
    c = c.copy(); c[i] = v
    return c


def layout_ok(c, S, T) -> bool:
    from eo.data import eo_vocab_nc
    nS, nT = eo_vocab_nc.get_modality(S), eo_vocab_nc.get_modality(T)
    body = c[1:-2]
    return (len(c) == 199 and int(c[0]) == nS.bo_id and int(c[-2]) == nS.eo_id and int(c[-1]) == nT.bo_id
            and int(body.min()) >= nS.codebook_offset and int(body.max()) < nS.codebook_offset + nS.codebook_size)


def prompt(ds, row: int, S: str, T: str) -> np.ndarray:
    """[BO_S, 196, EO_S, BO_T] in the nc layout, from val_clean (the stored rows' token set)."""
    i = ds._V.get_modality(T)
    return np.concatenate([ds._load_chunk(S, row).numpy(), [i.bo_id]]).astype(np.int64)


# ====================================================================================== generation (.venv, GPU)
def load_model(tag: str, device: str = "cuda"):
    import torch
    from eo.finetune.init import strict_load
    from eo.generate import conditional as G
    ck, v, _ = MODELS[tag]
    if json.loads((Path(ck) / "config.json").read_text())["vocab_size"] != v:
        raise SystemExit(f"{ck}: not {v} ids")
    model, _ = G.build_model(ARCH.get(tag, ARM_CONFIG), None, device="cpu", overrides=[f"model_config.vocab_size={v}"])
    strict_load(model, Path(ck))
    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise SystemExit("not fp32")
    if tag in N_PARAMS and sum(p.numel() for p in model.parameters()) != N_PARAMS[tag]:
        raise SystemExit(f"{tag}: {sum(p.numel() for p in model.parameters()):,} parameters, not {N_PARAMS[tag]:,}")
    return model.to(device).eval()


def cmd_gen(a) -> int:
    import torch
    import consistency_step3b as S3
    from eo.eval import ben_chain as BC
    from eo.generate.cached import sample
    torch.set_float32_matmul_precision("highest")
    if not json.loads((OUT / "rows.json").read_text())["ok"]:
        raise SystemExit("rows.json did not pass")
    if torch.cuda.device_count() != 1 or GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GPU}")
    gpu, rows, locs = torch.cuda.get_device_name(0), tmc_rows(), json.loads((OUT / "rows.json").read_text())["location"]
    if a.top_p not in (TOP_P, 1.0):
        raise SystemExit(f"top-p {a.top_p}: only {TOP_P} (deciding) or 1.0 (beside)")
    cond = f"{a.model}_k{a.sample}" + ("_swap" if a.swap else "") + ("" if a.top_p == TOP_P else "_t1")
    d = OUT / "gen" / cond
    d.mkdir(parents=True, exist_ok=True)
    ds, model, t0 = S3.replay_ds(), load_model(a.model), time.time()
    for p in a.pairs or PAIRS:
        if (d / f"{p}.json").exists():
            continue
        S, T = p.split("-")
        rr = rows[p]
        src = rr
        if a.swap:     # gate 3: each row's source from another location, half the list away
            n, L = len(rr), locs[p]
            src = np.array([rr[next(j % n for j in range(i + n // 2, i + 2 * n) if L[j % n] != L[i])] for i in range(n)])
        P = np.stack([prompt(ds, int(s), S, T) for s in src])
        if not all(layout_ok(c, S, T) for c in P):
            raise SystemExit(f"{p}: a prompt outside the nc layout")
        truth = np.stack([ds._load_chunk(T, int(r)).numpy()[1:-1] for r in rr]) - BC.slot(T)[0]
        prompts = torch.from_numpy(P).cuda()
        chk = BC.gen_cache_check(model, prompts[:8], torch.from_numpy(truth[:8]), T, n_steps=4)
        ctl = BC.gen_cache_check(model, prompts[:8], torch.from_numpy(truth[:8]), T, n_steps=4, shift=1)
        if not (chk < CACHE_TOL and ctl > CONTROL_MIN):
            raise SystemExit(f"{p}: cache check {chk:.2e}, control {ctl:.2f}")
        tg, toks, mass = time.time(), [], []
        base = SEED0 + 100 * a.sample
        for b, i in enumerate(range(0, len(rr), BATCH)):
            x, m = sample(model, prompts[i:i + BATCH], T, seed=base + b, temperature=1.0, top_p=a.top_p)
            toks.append(x.cpu()); mass.append(m.cpu())
        tok = torch.cat(toks).numpy().astype(np.uint16).reshape(-1, 14, 14)
        np.savez(d / f"{p}.tmp.npz", rows=rr, source_rows=src, truth=truth.astype(np.uint16).reshape(-1, 14, 14), tokens=tok)
        os.replace(d / f"{p}.tmp.npz", d / f"{p}.npz")
        dump(d / f"{p}.json", {"cond": cond, "model": a.model, "checkpoint": MODELS[a.model][0], "seed_base": base, "batch": BATCH,
                               "top_p": a.top_p, "temperature": 1.0, "swap": a.swap, "gpu": gpu, "cache_check": chk, "cache_control": ctl,
                               "token_accuracy": float((tok.reshape(len(rr), -1) == truth).mean()), "slot_mass": float(torch.cat(mass).mean()),
                               "seconds": round(time.time() - tg, 1), "code_sha256": sha(HERE)})
        print(f"{now()} {cond} {p}: {time.time() - tg:.0f} s", flush=True)
    print(f"{cond}: done in {time.time() - t0:.0f} s")
    return 0


def cmd_gate_path(a) -> int:
    """Gate 1: gate149_k0 regenerated S1GRD-S2L2A equals tm_compare's stored b10cltrxnc p08 tokens; gate149_k1 (seed base
    1100) must differ (the control). With --sampler t1: gate149_k0_t1 against the stored t1 tokens, gate149_k1_t1 the control."""
    p, t = "S1GRD-S2L2A", "" if a.sampler == "p08" else "_t1"
    ref = np.load(TMC / "b10cltrxnc" / f"{p}.npz")[f"{a.sampler}|tokens"]
    k0 = np.load(OUT / f"gen/gate149_k0{t}" / f"{p}.npz")["tokens"]
    k1 = np.load(OUT / f"gen/gate149_k1{t}" / f"{p}.npz")["tokens"]
    res = {"equal": bool(np.array_equal(k0, ref)), "control_differs": float((k1 != ref).mean()) > 0.5,
           "k1_disagreement": float((k1 != ref).mean())}
    res["ok"] = res["equal"] and res["control_differs"]
    dump(OUT / f"gate_path{t}.json", res); print(res)
    return 0 if res["ok"] else 1


def cmd_gate_source(a) -> int:
    """Gate 3: M1' seed 42 given another location's source (gen --swap) must lose at least SOURCE_DROP in skill on both pairs."""
    locs, res = json.loads((OUT / "rows.json").read_text())["location"], {"pairs": {}}
    for i, p in enumerate(["S1GRD-S2L2A", "S2L2A-S1GRD"]):
        li, L = loc_index(locs[p])
        ld = lambda c: per_loc(np.load(OUT / "score" / c / f"{p}.npy"), li, L)  # noqa: E731
        ce, w = ld("ceiling"), ld("wrong_scene")
        a0, a1 = skill(ld("m1_s42_k0"), ce, w), skill(ld("m1_s42_k0_swap"), ce, w)
        res["pairs"][p] = {"skill": float(a0), "skill_swapped": float(a1), "drop": float(a0 - a1), "ok": bool(a0 - a1 >= SOURCE_DROP)}
    res["ok"] = all(x["ok"] for x in res["pairs"].values())
    dump(OUT / "gate_source.json", res); print(res)
    return 0 if res["ok"] else 1


def cmd_gate_repeat(a) -> int:
    """The size read's gate (26 Dec), per model: gen's first S1GRD-S2L2A batch of sample 0 (seed 1000), sampled again in this
    process, must equal the stored one bit for bit; sample 1's first batch (seed 1100) must differ on more than half the tokens
    (the control). gen's own cache check ran on this model before its tokens were kept; it runs here again on the batch, with
    its shifted control, and the card's peak memory is recorded."""
    import torch
    import consistency_step3b as S3
    from eo.eval import ben_chain as BC
    from eo.generate.cached import sample
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GPU}")
    p = "S1GRD-S2L2A"; S, T = p.split("-")
    z = np.load(OUT / "gen" / f"{a.model}_k0" / f"{p}.npz")
    rr = tmc_rows()[p][:BATCH]
    if not np.array_equal(z["rows"][:BATCH], rr):
        raise SystemExit("rows differ")
    ds = S3.replay_ds()
    P = torch.from_numpy(np.stack([prompt(ds, int(r), S, T) for r in rr])).cuda()
    truth = torch.from_numpy(np.stack([ds._load_chunk(T, int(r)).numpy()[1:-1] for r in rr]) - BC.slot(T)[0])
    model = load_model(a.model)
    torch.cuda.reset_peak_memory_stats()
    chk = BC.gen_cache_check(model, P[:8], truth[:8], T, n_steps=4)
    ctl = BC.gen_cache_check(model, P[:8], truth[:8], T, n_steps=4, shift=1)
    t0 = time.time()
    x0, _ = sample(model, P, T, seed=SEED0, temperature=1.0, top_p=TOP_P)
    sec = time.time() - t0
    x1, _ = sample(model, P, T, seed=SEED0 + 100, temperature=1.0, top_p=TOP_P)
    stored = z["tokens"][:BATCH].reshape(BATCH, -1)
    x0, x1 = x0.cpu().numpy().astype(np.uint16), x1.cpu().numpy().astype(np.uint16)
    res = {"model": a.model, "checkpoint": MODELS[a.model][0], "pair": p, "rows": BATCH,
           "repeats_bit_for_bit": bool(np.array_equal(x0, stored)), "control_disagreement": float((x1 != stored).mean()),
           "cache_check": chk, "cache_control": ctl, "seconds_per_batch": round(sec, 1),
           "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "gpu": torch.cuda.get_device_name(0),
           "code_sha256": sha(HERE), "made": now()}
    res["ok"] = res["repeats_bit_for_bit"] and res["control_disagreement"] > 0.5 and chk < CACHE_TOL and ctl > CONTROL_MIN
    dump(OUT / f"gate_repeat_{a.model}.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== TerraMind-B, more samples (mor, GPU)
def cmd_tmgen(a) -> int:
    import shutil
    import tm_compare_eval as TM
    g = OUT / f"tmgen_k{a.sample}"
    g.mkdir(parents=True, exist_ok=True)
    shutil.copy(TMC / "rows.json", g / "rows.json")
    TM.GEN, TM.TM_SEED = g, 1000 + 100 * a.sample          # its own code, another seed base and folder
    return TM.terramind_cmd(argparse.Namespace(models=["tm_base_tok"]))


# ====================================================================================== decode (mor, GPU) and score (mor, CPU)
def tokens_of(cond: str, p: str) -> np.ndarray:
    if cond.startswith("tmtok_k"):
        z = np.load(OUT / f"tmgen_{cond.split('_')[1]}" / "tm_base_tok" / f"{p}.npz")
    else:
        z = np.load(OUT / "gen" / cond / f"{p}.npz")
    if not np.array_equal(z["rows"], tmc_rows()[p]):
        raise SystemExit(f"{cond} {p}: rows differ")
    return np.asarray(z["tokens"], dtype=np.int64).reshape(-1, 14, 14)


def cmd_decode(a) -> int:
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import tokenizers as TK
    gpu = TM.D.assert_gpu(False)
    for p in a.pairs or PAIRS:
        f = OUT / "decoded" / a.cond / f"{p}.npy"
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        T, g, outs, t0 = p.split("-")[1], tokens_of(a.cond, p), [], time.time()
        tok = TK.build(T, device=TK.DEVICE)
        with torch.no_grad():
            for i in range(0, len(g), TM.BATCH):
                outs.append(TK.decode(tok, torch.from_numpy(g[i:i + TM.BATCH]).to(TK.DEVICE), timesteps=TM.STEPS,
                                      seed=TM.DECODE_SEED).float().cpu().numpy())
        np.save(f.with_suffix(".tmp.npy"), np.concatenate(outs).astype(np.float16))
        os.replace(f.with_suffix(".tmp.npy"), f)
        print(f"{now()} decoded {a.cond} {p}: {time.time() - t0:.0f} s ({gpu})", flush=True)
    return 0


STORED = ["ceiling", "tm_base_tok", "tm_base", "tm_large", "b10cltrxnc_p08", "b10cltrxnc_t1", "t360_p08", "b10c_p08"]


def decoded_path(cond: str, p: str) -> Path:
    return (TMC / "decoded" / cond if cond in STORED else OUT / "decoded" / cond) / f"{p}.npy"


def refs_of(p: str, rows) -> tuple:
    """The pair's reference rasters in physical units (224 centre crop, val_clean), cached under OUT/refs."""
    import tm_compare_eval as TM
    from terramesh_tok import preprocess as P
    f = OUT / "refs" / f"{p}.npy"
    if not f.exists():
        T = p.split("-")[1]
        r = np.stack([P.center_crop(x[0] if x.ndim == 4 else x).astype(np.float32)
                      for x in TM.D.read_rasters(T, rows[p], "clean")]) * TM.SCALE.get(T, 1.0)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f.with_suffix(".tmp.npy"), r); os.replace(f.with_suffix(".tmp.npy"), f)
    r = np.load(f, mmap_mode="r")
    return r, float(np.nanmax(r) - np.nanmin(r))


def errors(pred, ref) -> np.ndarray:
    """(N, 4): abs sum, sq sum, count, NaN (SSIM, filled by `score --ssim`): tm_compare_eval.scene_metrics' first three."""
    out = np.full((len(ref), 4), np.nan)
    for i, (q, r) in enumerate(zip(pred, ref)):
        ok = ~np.isnan(r)
        d = (q - r)[ok].astype(np.float64)
        out[i, :3] = (np.abs(d).sum(), (d ** 2).sum(), ok.sum())
    return out


def cmd_score(a) -> int:
    """Per scene (abs sum, sq sum, count, SSIM) for every decoded condition; wrong_scene = the ceiling rolled by half the list.
    Errors first (they decide); --ssim fills the SSIM column (tm_compare_eval.scene_metrics, beside), on the --pairs given."""
    import tm_compare_eval as TM
    rows = tmc_rows()
    conds = a.conds or STORED + sorted(x.name for x in (OUT / "decoded").glob("*") if x.is_dir())
    for p in a.pairs or PAIRS:
        T = p.split("-")[1]
        for cond in conds + ["wrong_scene"]:
            f = OUT / "score" / cond / f"{p}.npy"
            src = "ceiling" if cond == "wrong_scene" else cond
            if not decoded_path(src, p).exists():
                continue
            if f.exists() and not (a.ssim and np.isnan(np.load(f)[:, 3]).any()):
                continue
            refs, rng = refs_of(p, rows)
            pred = TM.physical(np.load(decoded_path(src, p)), T)
            if cond == "wrong_scene":
                pred = np.roll(pred, len(pred) // 2, axis=0)
            m = TM.scene_metrics(pred, np.asarray(refs), rng) if a.ssim else errors(pred, refs)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_suffix(".tmp.npy"), m); os.replace(f.with_suffix(".tmp.npy"), f)
            print(f"{now()} scored {cond} {p}{' (with SSIM)' if a.ssim else ''}", flush=True)
    return 0


def cmd_gate_scorer(a) -> int:
    """Gate 2: our per-scene metrics of the stored conditions give summary.json's pooled MAE and mean SSIM (rel 1e-6); the
    control: tm_base_tok's decode rolled by one row, scored the same way, must NOT match."""
    import tm_compare_eval as TM
    from terramesh_tok import preprocess as P
    s, bad, n_ssim = json.loads(SUMMARY.read_text())["pairs"], [], 0
    for p in PAIRS:
        for cond in STORED + ["wrong_scene"]:
            m = np.load(OUT / "score" / cond / f"{p}.npy"); w = s[p]["conditions"][cond]
            mae = m[:, 0].sum() / m[:, 2].sum()
            if abs(mae / w["mae"] - 1) > 1e-6:
                bad.append(f"{p} {cond}: MAE {mae:.6g}/{w['mae']:.6g}")
            if not np.isnan(m[:, 3]).any():
                n_ssim += 1
                if abs(m[:, 3].mean() / w["ssim"] - 1) > 1e-6:
                    bad.append(f"{p} {cond}: SSIM {m[:, 3].mean():.6g}/{w['ssim']:.6g}")
    p = "S1GRD-S2L2A"; T = "S2L2A"
    refs, _ = refs_of(p, tmc_rows())
    pred = np.roll(TM.physical(np.load(decoded_path("tm_base_tok", p)), T), 1, axis=0)
    m = errors(pred, refs)
    control = bool(abs(m[:, 0].sum() / m[:, 2].sum() / s[p]["conditions"]["tm_base_tok"]["mae"] - 1) > 1e-3)
    res = {"ok": not bad and control and n_ssim >= 1, "mismatches": bad, "control_fires": control, "ssim_checked_files": n_ssim}
    dump(OUT / "gate_scorer.json", res); print(res)
    return 0 if res["ok"] else 1


# ====================================================================================== the read (CPU, numpy)
def loc_index(locs: list) -> tuple:
    u = sorted(set(locs))
    return np.array([u.index(x) for x in locs]), len(u)


def per_loc(m: np.ndarray, li: np.ndarray, L: int) -> np.ndarray:
    """(L, 2): summed abs error and pixel count per location."""
    out = np.zeros((L, 2))
    np.add.at(out, li, m[:, [0, 2]])
    return out


def group_loc(ms: list, li, L) -> np.ndarray:
    """A group's per-location (abs, count): each member's, averaged (one sample per seed, or per base sample)."""
    return np.mean([per_loc(m, li, L) for m in ms], axis=0)


def draws(L: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(L, np.full(L, 1 / L), size=BOOT).astype(float)    # (BOOT, L)


def skill(g, ceil, wrong, W=None) -> np.ndarray:
    """Pooled skill, on the full set (W None) or on each bootstrap draw (W: (BOOT, L) location counts)."""
    if W is None:
        mae = lambda x: x[:, 0].sum() / x[:, 1].sum()  # noqa: E731
    else:
        mae = lambda x: (W @ x[:, 0]) / (W @ x[:, 1])  # noqa: E731
    return (mae(wrong) - mae(g)) / (mae(wrong) - mae(ceil))


def verdict(lo: float, hi: float, m: float) -> str:
    if hi < -m:
        return "behind"
    if lo > m:
        return "ahead"
    if -m < lo and hi < m:
        return "lower, by less than the margin" if hi < 0 else "higher, by less than the margin" if lo > 0 else "level"
    if hi < 0:
        return "lower, by an amount not resolved against the margin"
    if lo > 0:
        return "higher, by an amount not resolved against the margin"
    return "not resolved"


def seed_check(v: str, points: list, m: float) -> str:
    """A verdict holds only if every seed's own Δ is on its side of ±m; otherwise 'seed-dependent'."""
    if len(points) < 2 or v == "not resolved":
        return v
    ok = {"behind": all(x < -m for x in points), "ahead": all(x > m for x in points),
          "lower, by an amount not resolved against the margin": all(x < 0 for x in points),
          "higher, by an amount not resolved against the margin": all(x > 0 for x in points)}.get(v, all(-m < x < m for x in points))
    return v if ok else "seed-dependent"


def ci(x) -> list:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def compare(S: dict, a: str, b: str, tasks: list, m_task=M_TASK, m_mean=M_MEAN) -> dict:
    """Δ = skill(a) - skill(b) per task and on the mean over `tasks` (a group's own seeds give the seed check)."""
    out, mean_draws = {"tasks": {}}, []
    for p in tasks:
        T = S[p]
        W = T["W"]
        d = skill(T["g"][a], T["ceil"], T["wrong"], W) - skill(T["g"][b], T["ceil"], T["wrong"], W)
        pt = float(skill(T["g"][a], T["ceil"], T["wrong"]) - skill(T["g"][b], T["ceil"], T["wrong"]))
        seeds = [float(skill(x, T["ceil"], T["wrong"]) - skill(T["g"][b], T["ceil"], T["wrong"])) for x in T["members"][a]]
        lo, hi = ci(d)
        out["tasks"][p] = {"delta": pt, "ci95": [lo, hi], "half_width": (hi - lo) / 2, "per_seed": seeds,
                           "verdict": seed_check(verdict(lo, hi, m_task), seeds, m_task)}
        mean_draws.append(d)
    if tasks:
        md = np.mean(mean_draws, axis=0); lo, hi = ci(md)
        pts = np.array([[out["tasks"][p]["per_seed"][i] for p in tasks] for i in range(len(out["tasks"][tasks[0]]["per_seed"]))])
        seeds = pts.mean(1).tolist()
        out["mean"] = {"delta": float(np.mean([out["tasks"][p]["delta"] for p in tasks])), "ci95": [lo, hi], "per_seed": seeds,
                       "verdict": seed_check(verdict(lo, hi, m_mean), seeds, m_mean), "tasks": tasks}
    return out


def sentence_vs_base(c: dict, who: str, counting: list, not_counting: list) -> str:
    """The sentence the rule allows, never stronger than its reading."""
    mv, t = c["mean"]["verdict"], c["tasks"]
    lo, hi = c["mean"]["ci95"]
    nm = lambda v: [p for p in counting if t[p]["verdict"] == v]  # noqa: E731
    behind, within = nm("behind"), nm("lower, by less than the margin")
    lower_u = nm("lower, by an amount not resolved against the margin")
    lower = behind + lower_u + within
    unres = nm("not resolved") + nm("seed-dependent")
    tail = (f" Behind on: {', '.join(behind)}." if behind else "") + \
           (f" Lower, by an amount not resolved against the margin, on: {', '.join(lower_u)}." if lower_u else "") + \
           (f" Slightly lower, within the margin, on: {', '.join(within)}." if within else "") + (f" Not resolved: {', '.join(unres)}." if unres else "") + \
           (f" The base cannot do {', '.join(not_counting)} (its skill does not clear {FLOOR}), so there is nothing to lose there."
            if not_counting else "")
    span = f"mean Δ {c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] over the {len(counting)} tasks the base can do"
    if mv in ("ahead", "higher, by less than the margin", "higher, by an amount not resolved against the margin"):
        return (f"{who} reads ahead of its base in MAE ({span}), but its held-out loss is higher than before task training "
                f"({FORGET.get(c['key'], 'positive forgetting')}): narrower sampling can lower MAE without more knowledge, so it is "
                f"not called better.{tail}")
    if mv == "level" and not behind and not lower_u:
        return f"Task training leaves {who}'s generation intact on TerraMind's nine tasks ({span}, within ±{M_MEAN}).{tail}"
    if mv == "level":
        return f"{who}'s generation is level with its base on average ({span}), but not on every task.{tail}"
    if mv == "behind":
        return f"Task training costs {who} generation ({span}, beyond −{M_MEAN}).{tail}"
    if mv == "lower, by an amount not resolved against the margin":
        return f"{who}'s generation is lower than its base's ({span}); whether by more than the margin is not resolved.{tail}"
    if mv == "lower, by less than the margin":
        return f"{who}'s generation is slightly lower than its base's, by less than the margin ({span}).{tail}"
    return f"Whether task training costs {who} generation is not resolved ({span}, {mv}).{tail}"


def sentence_vs_tm(c: dict, who: str) -> str:
    t, lo, hi = c["tasks"], *c["mean"]["ci95"]
    cnt = {v: [p for p in t if t[p]["verdict"] == v] for v in {x["verdict"] for x in t.values()}}
    parts = "; ".join(f"{v} on {len(ps)} ({', '.join(ps)})" for v, ps in sorted(cnt.items()))
    s = (f"Against TerraMind-B given the same tokens, {who} is {c['mean']['verdict']} over the nine (mean Δ {c['mean']['delta']:+.3f} "
         f"[{lo:+.3f}, {hi:+.3f}]): {parts}.")
    if c["mean"]["verdict"].startswith(("ahead", "higher")):
        s += " A sampler that spreads less lowers MAE without knowing more, so this is not called better; SSIM stands beside."
    return s


LOWER = ("behind", "lower, by an amount not resolved against the margin", "lower, by less than the margin")
LEVEL = ("level", "lower, by less than the margin", "higher, by less than the margin")
DEM = "S2L2A-DEM"


def sentence_t1(c: dict, who: str, counting: list) -> str:
    """Beside, deciding nothing: does top-p 0.8's reading ("level with its base on average, elevation from optical lower")
    hold at temperature 1? Each outcome's wording fixed on 26 Dec before any temperature-1 number."""
    m, lo, hi = c["mean"]["verdict"], *c["mean"]["ci95"]
    avg = f"mean Δ {c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] over the {len(counting)} tasks the base can do at temperature 1"
    end = " Beside, deciding nothing: the deciding sampler is top-p 0.8."
    if DEM not in counting:
        return (f"At temperature 1, {who} is {m} against its base on average ({avg}). The base cannot do elevation from optical at "
                f"temperature 1 (its skill does not clear {FLOOR}), so that half of top-p 0.8's reading cannot be read here.{end}")
    d = c["tasks"][DEM]
    dem = f"elevation from optical Δ {d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}], {d['verdict']}"
    if m in LEVEL and d["verdict"] in LOWER:
        return f"At temperature 1, top-p 0.8's reading holds for {who}: level with its base on average ({avg}), and {dem}.{end}"
    if m in LEVEL:
        return f"At temperature 1, {who} is level with its base on average ({avg}), but elevation from optical is not lower: {dem}.{end}"
    if d["verdict"] in LOWER:
        return f"At temperature 1, {who}'s elevation from optical is lower again ({dem}), but the average is not level: {m} ({avg}).{end}"
    return f"For {who} at temperature 1, neither half of top-p 0.8's reading holds: on average {m} ({avg}); {dem}.{end}"


SIZE_TAIL = (" One training seed a size: the intervals are over locations, and each model's three values are three samples of "
             "it, not seeds. The two bases differ in size (393M against 153M) and in stage 2's batch (1,024 against 256); both "
             "start fresh and saw the same 8,448,000 scenes. Beside, deciding nothing.")


def sentence_size(c: dict, counting: list, not_counting: list, skill360: dict) -> str:
    """The size read's sentence (26 Dec, fixed before any number): the verdict's own words, the tasks by verdict, the tasks
    the 153M base cannot do with the 393M base's skill there, and the caveat. A seed check across samples says
    'sample-dependent'. Never "better": a sampler that spreads less lowers MAE without knowing more."""
    w = lambda v: "sample-dependent" if v == "seed-dependent" else v  # noqa: E731
    lo, hi = c["mean"]["ci95"]
    t = c["tasks"]
    s = (f"Against the 153M base, the 393M base's generation is {w(c['mean']['verdict'])} on average (mean Δ "
         f"{c['mean']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] in skill over the {len(counting)} tasks the 153M base can do).")
    by = {}
    for p in counting:
        by.setdefault(w(t[p]["verdict"]), []).append(f"{p} {t[p]['delta']:+.3f} [{t[p]['ci95'][0]:+.3f}, {t[p]['ci95'][1]:+.3f}]")
    order = ["ahead", "higher, by an amount not resolved against the margin", "higher, by less than the margin", "level",
             "lower, by less than the margin", "lower, by an amount not resolved against the margin", "behind", "not resolved",
             "sample-dependent"]
    s += " By task: " + "; ".join(f"{v} on {', '.join(by[v])}" for v in order if v in by) + "."
    if not_counting:
        s += (" The 153M base cannot do " + ", ".join(not_counting) + f" (its skill does not clear {FLOOR}); the 393M base's skill "
              "there, beside: " + ", ".join(f"{p} {skill360[p]['skill']:+.3f} [{skill360[p]['ci95'][0]:+.3f}, "
                                            f"{skill360[p]['ci95'][1]:+.3f}]" for p in not_counting) + ".")
    if c["mean"]["verdict"].startswith(("ahead", "higher")):
        s += " Lower MAE is not called better generation: a sampler that spreads less lowers MAE without knowing more."
    return s + SIZE_TAIL


def read_size(S: dict) -> dict:
    """C16.G's size read (beside): the 393M base against the 153M base, the floor on the 153M base, the 153M base's own noise."""
    res = read_core(S, recipes=("b360",), base="b153", tm="none")
    sk = {p: {"skill": float(skill(S[p]["g"]["b360"], S[p]["ceil"], S[p]["wrong"])),
              "ci95": ci(skill(S[p]["g"]["b360"], S[p]["ceil"], S[p]["wrong"], S[p]["W"]))} for p in PAIRS}
    res["b360_skill"] = sk
    res["b360_vs_b153"] = res.pop("b360_vs_base")
    res["b360_vs_b153"]["sentence"] = sentence_size(res["b360_vs_b153"], res["counting"], res["not_counting"], sk)
    res["role"] = "beside, deciding nothing (C16.G's size read, 26 Dec)"
    return res


def load_scores(conds: list, dry_groups: dict = None) -> dict:
    """{pair: {'g': {group: per-location}, 'members': {group: [per-location]}, 'ceil', 'wrong', 'W', ...}}"""
    locs = json.loads((OUT / "rows.json").read_text())["location"]
    groups = dry_groups or GROUPS
    S = {}
    for i, p in enumerate(PAIRS):
        li, L = loc_index(locs[p])
        ld = lambda c: np.load(OUT / "score" / c / f"{p}.npy")  # noqa: E731
        have = {g: [c for c in ms if (OUT / "score" / c / f"{p}.npy").exists()] for g, ms in groups.items()}
        S[p] = {"W": draws(L, BOOT_SEED + i), "ceil": per_loc(ld("ceiling"), li, L), "wrong": per_loc(ld("wrong_scene"), li, L),
                "members": {g: [per_loc(ld(c), li, L) for c in ms] for g, ms in have.items() if ms},
                "have": {g: ms for g, ms in have.items() if ms}}
        S[p]["g"] = {g: np.mean(v, axis=0) for g, v in S[p]["members"].items()}
    return S


def read_core(S: dict, recipes=("m1", "eh"), base="base", tm="tmtok") -> dict:
    res = {"rule": {"m_task": M_TASK, "m_mean": M_MEAN, "floor": FLOOR, "boot": BOOT}, "base_skill": {}}
    for p in PAIRS:
        T = S[p]
        res["base_skill"][p] = {"skill": float(skill(T["g"][base], T["ceil"], T["wrong"])), "ci95": ci(skill(T["g"][base], T["ceil"], T["wrong"], T["W"]))}
    counting = [p for p in PAIRS if res["base_skill"][p]["ci95"][0] > FLOOR]
    res["counting"], res["not_counting"] = counting, [p for p in PAIRS if p not in counting]
    if len(S[PAIRS[0]]["members"][base]) >= 2:   # the base's own noise: sample 0 against sample 1
        for p in PAIRS:
            S[p]["g"]["_b0"], S[p]["g"]["_b1"] = S[p]["members"][base][0], S[p]["members"][base][1]
            S[p]["members"]["_b0"] = [S[p]["members"][base][0]]
        res["base_noise"] = compare(S, "_b0", "_b1", PAIRS)
    for r in recipes:
        if r not in S[PAIRS[0]]["g"]:
            continue
        if r == tm:
            res[f"{r}_vs_base"] = compare(S, r, base, counting); res[f"{r}_vs_base"]["key"] = r
            res[f"{r}_vs_base"]["sentence"] = sentence_vs_base(res[f"{r}_vs_base"], LABEL.get(r, r), counting, res["not_counting"])
            continue
        c = compare(S, r, base, counting); c["key"] = r
        res[f"{r}_vs_base"] = c
        res[f"{r}_vs_base"]["sentence"] = sentence_vs_base(c, LABEL.get(r, r), counting, res["not_counting"])
        if tm in S[PAIRS[0]]["g"]:
            t = compare(S, r, tm, PAIRS)
            t["sentence"] = sentence_vs_tm(t, LABEL.get(r, r)); res[f"{r}_vs_tmtok"] = t
    if all(r in S[PAIRS[0]]["g"] for r in ("m1", "eh")):
        res["eh_vs_m1"] = compare(S, "eh", "m1", counting)       # beside: decides nothing
    return res


def cmd_read(a) -> int:
    if a.dry:      # the stored conditions, one sample each: what the rule's sentences say on real numbers
        dry = {"base": ["b10cltrxnc_p08"], "t360": ["t360_p08"], "b10c": ["b10c_p08"], "base_t1": ["b10cltrxnc_t1"],
               "tmtok": ["tm_base_tok"]}
        S = load_scores([], dry)
        res = read_core(S, recipes=("t360", "b10c", "base_t1", "tmtok"))
        name = "read_dry.json"
    elif a.sampler == "t1":   # beside, deciding nothing: the same rule on the temperature-1 samples
        S = load_scores([], {g: [f"{c}_t1" for c in GROUPS[g]] for g in ("base", "m1", "eh")})
        res = read_core(S, tm="none")
        for r in ("m1", "eh"):
            if f"{r}_vs_base" in res:
                res[f"{r}_vs_base"]["sentence"] = sentence_t1(res[f"{r}_vs_base"], LABEL[r], res["counting"])
        res["sampler"], name = {"temperature": 1.0, "top_p": 1.0, "role": "beside, deciding nothing"}, "read_t1.json"
    elif a.size:     # beside, deciding nothing: the 393M base against the 153M base (26 Dec)
        S = load_scores([], {g: GROUPS[g] for g in ("b360", "b153")})
        res, name = read_size(S), "read_size.json"
    else:
        S = load_scores([])
        res = read_core(S)
        name = "read.json"
    res["code_sha256"], res["made"] = sha(HERE), now()
    dump(OUT / name, res)
    for k, v in res.items():
        if isinstance(v, dict) and "sentence" in v:
            print(f"[{k}] {v['sentence']}")
    print("counting:", res["counting"], "| not counting:", res["not_counting"])
    return 0


# ====================================================================================== self-test (CPU, planted)
def cmd_selftest(a) -> int:
    rng = np.random.default_rng(1)
    L, n = 200, 256

    def planted(shift: dict, base_skill=0.5, sd=0.3, seeds_sd=None):
        """Per pair: ceiling err 1, wrong err 3; the base at 3 - 2*base_skill; a group at base - 2*shift (skill + shift)."""
        S = {}
        for i, p in enumerate(PAIRS):
            li = np.arange(n) % L
            mk = lambda e: per_loc(np.c_[np.clip(e + rng.normal(0, sd, n), 0, None), np.zeros(n), np.ones(n), np.zeros(n)], li, L)  # noqa: E731
            bs = base_skill[p] if isinstance(base_skill, dict) else base_skill
            T = {"W": draws(L, i), "ceil": mk(np.full(n, 1.0)), "wrong": mk(np.full(n, 3.0)), "members": {}}
            T["members"]["base"] = [mk(np.full(n, 3 - 2 * bs)) for _ in range(3)]
            for g, sh in shift.items():
                s = sh[p] if isinstance(sh, dict) else sh
                ss = (seeds_sd or {}).get(g, [0, 0, 0])
                T["members"][g] = [mk(np.full(n, 3 - 2 * (bs + s + ss[k]))) for k in range(3)]
            T["g"] = {g: np.mean(v, axis=0) for g, v in T["members"].items()}
            S[p] = T
        return S

    cases, fails = [], []
    def expect(name, S, key, must, must_not=()):
        r = read_core(S, recipes=("m1",), tm="none")
        s = r[f"{key}_vs_base"]["sentence"]
        ok = all(x in s for x in must) and not any(x in s for x in must_not)
        cases.append({"case": name, "ok": ok, "sentence": s})
        if not ok:
            fails.append(name)
    weak = {p: (0.0 if p == "S1GRD-DEM" else 0.5) for p in PAIRS}
    expect("intact", planted({"m1": 0.0}, weak), "m1", ["leaves M1′'s generation intact", "cannot do S1GRD-DEM"], ["costs", "better"])
    expect("control: one task behind breaks intact", planted({"m1": {p: (-0.2 if p == "S1RTC-NDVI" else 0.0) for p in PAIRS}}), "m1",
           ["Behind on: S1RTC-NDVI"], ["intact"])
    expect("behind", planted({"m1": -0.15}), "m1", ["costs M1′ generation"], ["intact"])
    expect("slightly lower", planted({"m1": -0.012}), "m1", ["slightly lower"], ["intact"])
    expect("ahead is not called better", planted({"m1": 0.15}), "m1", ["not called better", "+0.0259"], ["intact"])
    expect("lower, amount not resolved", planted({"m1": -0.025}, sd=0.9), "m1", ["is lower than its base's", "not resolved"], ["intact", "Task training costs"])
    expect("seed-dependent", planted({"m1": 0.0}, seeds_sd={"m1": [-0.2, 0.0, 0.2]}), "m1", [], ["intact"])
    expect("not resolved", planted({"m1": -0.04}, sd=1.5), "m1", ["not resolved"], ["intact", "Task training costs"])
    expect("intact names a task lower within the margin", planted({"m1": {p: (-0.03 if p == "S2L2A-S1RTC" else 0.00375) for p in PAIRS}}, sd=0.05),
           "m1", ["intact", "within the margin, on: S2L2A-S1RTC"], ["costs"])
    # verdict edges and floor
    edges = {"behind": verdict(-0.2, -0.06, 0.05), "ahead": verdict(0.06, 0.2, 0.05), "level": verdict(-0.04, 0.03, 0.05),
             "lower, by less than the margin": verdict(-0.04, -0.01, 0.05), "not resolved": verdict(-0.07, 0.01, 0.05),
             "lower, by an amount not resolved against the margin": verdict(-0.07, -0.01, 0.05),
             "higher, by an amount not resolved against the margin": verdict(0.01, 0.07, 0.05)}
    for want, got in edges.items():
        if want != got:
            fails.append(f"edge {want}: {got}")
    r = read_core(planted({"m1": 0.0}, weak), recipes=("m1",), tm="none")
    if r["not_counting"] != ["S1GRD-DEM"]:
        fails.append(f"floor: {r['not_counting']}")
    if any(w in c["sentence"] for c in cases for w in ("no loss", "better than its base")):
        fails.append("a sentence stronger than its reading")
    # the temperature-1 sentences: every outcome planted, and the counting floor (beside, deciding nothing)
    def t1(name, S, must, must_not=()):
        r = read_core(S, recipes=("m1",), tm="none")
        s = sentence_t1(r["m1_vs_base"], "M1′", r["counting"])
        ok = all(x in s for x in must) and not any(x in s for x in must_not)
        cases.append({"case": f"t1: {name}", "ok": ok, "sentence": s})
        if not ok:
            fails.append(f"t1: {name}")
    dem_low = {p: (-0.15 if p == DEM else 0.017) for p in PAIRS}
    t1("holds", planted({"m1": dem_low}, sd=0.05), ["reading holds for M1′", "level with its base", "elevation from optical Δ -0.1"],
       ["not lower", "not level", "neither"])
    t1("level, elevation not lower", planted({"m1": 0.0}, sd=0.05), ["level with its base on average", "is not lower"], ["holds", "neither"])
    t1("elevation lower, average not level", planted({"m1": {p: (-0.3 if p == DEM else -0.1) for p in PAIRS}}, sd=0.05),
       ["lower again", "the average is not level: behind"], ["holds", "neither"])
    t1("neither", planted({"m1": 0.15}, sd=0.05), ["neither half", "ahead"], ["reading holds for"])
    t1("elevation not counting", planted({"m1": 0.0}, {p: (0.0 if p == DEM else 0.5) for p in PAIRS}, sd=0.05),
       ["cannot do elevation from optical"], ["holds", "neither"])
    # the size read (26 Dec): every outcome planted, the floor on the 153M base, and the sample (not seed) wording
    def size(name, S, must, must_not=()):
        for p in PAIRS:
            S[p]["members"]["b153"] = S[p]["members"].pop("base"); S[p]["members"]["b360"] = S[p]["members"].pop("m1")
            S[p]["g"] = {g: np.mean(v, axis=0) for g, v in S[p]["members"].items()}
        sn = read_size(S)["b360_vs_b153"]["sentence"]
        ok = all(x in sn for x in must + ["One training seed a size", "Beside, deciding nothing"]) and not any(x in sn for x in must_not)
        cases.append({"case": f"size: {name}", "ok": ok, "sentence": sn})
        if not ok:
            fails.append(f"size: {name}")
    size("ahead", planted({"m1": 0.15}, sd=0.05), ["is ahead on average", "By task: ahead on", "not called better"],
         ["is level", "behind", "seed-dependent"])
    size("level", planted({"m1": 0.0}, sd=0.05), ["is level on average", "level on S1GRD-S2L2A"], ["ahead", "behind", "not called"])
    size("behind", planted({"m1": -0.15}, sd=0.05), ["is behind on average", "behind on S1GRD-S2L2A"], ["is level", "ahead", "not called"])
    nr = {"mean": {"verdict": "not resolved", "delta": -0.01, "ci95": [-0.06, 0.04]},
          "tasks": {p: {"verdict": "not resolved", "delta": -0.01, "ci95": [-0.09, 0.07]} for p in PAIRS}}
    sn = sentence_size(nr, PAIRS, [], {})      # the verdict's words pass through unchanged
    ok = "is not resolved on average" in sn and "not resolved on S1GRD-S2L2A -0.010" in sn and "level" not in sn
    cases.append({"case": "size: not resolved (stated reading)", "ok": ok, "sentence": sn})
    if not ok:
        fails.append("size: not resolved")
    size("sample-dependent", planted({"m1": 0.0}, seeds_sd={"m1": [-0.2, 0.0, 0.2]}), ["sample-dependent"], ["seed-dependent", "is level"])
    size("floor on the 153M base", planted({"m1": 0.0}, weak, sd=0.05),
         ["over the 8 tasks", "cannot do S1GRD-DEM", "the 393M base's skill there, beside: S1GRD-DEM"], ["over the 9 tasks"])
    size("control: the floor follows the 153M base, not the 393M", planted({"m1": {p: (0.5 if p == "S1GRD-DEM" else 0.0) for p in PAIRS}}, weak, sd=0.05),
         ["cannot do S1GRD-DEM"], ["over the 9 tasks"])
    res = {"ok": not fails, "fails": fails, "cases": cases, "code_sha256": sha(HERE), "made": now()}
    dump(OUT / "selftest.json", res)
    for c in cases:
        print(("ok  " if c["ok"] else "FAIL") + f" {c['case']}: {c['sentence'][:160]}")
    print("selftest", "passed" if res["ok"] else f"FAILED {fails}")
    return 0 if res["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("rows")
    g = sp.add_parser("gen"); g.add_argument("--model", required=True, choices=list(MODELS)); g.add_argument("--sample", type=int, default=0)
    g.add_argument("--pairs", nargs="*"); g.add_argument("--swap", action="store_true")
    g.add_argument("--top-p", type=float, default=TOP_P, help=f"{TOP_P} decides; 1.0 (temperature 1 alone) stands beside, as <cond>_t1")
    t = sp.add_parser("tmgen"); t.add_argument("--sample", type=int, required=True)
    d = sp.add_parser("decode"); d.add_argument("--cond", required=True); d.add_argument("--pairs", nargs="*")
    s = sp.add_parser("score"); s.add_argument("--conds", nargs="*"); s.add_argument("--pairs", nargs="*"); s.add_argument("--ssim", action="store_true")
    for x in ("gate-scorer", "gate-source", "selftest"):
        sp.add_parser(x)
    gp = sp.add_parser("gate-path"); gp.add_argument("--sampler", choices=("p08", "t1"), default="p08")
    r = sp.add_parser("read"); r.add_argument("--dry", action="store_true"); r.add_argument("--sampler", choices=("p08", "t1"), default="p08")
    r.add_argument("--size", action="store_true", help="beside: the 393M base against the 153M base (read_size.json)")
    gr = sp.add_parser("gate-repeat"); gr.add_argument("--model", required=True, choices=["b360ext", "b153"])
    a = ap.parse_args()
    return {"rows": cmd_rows, "gen": cmd_gen, "tmgen": cmd_tmgen, "decode": cmd_decode, "score": cmd_score,
            "gate-path": cmd_gate_path, "gate-scorer": cmd_gate_scorer, "gate-source": cmd_gate_source, "gate-repeat": cmd_gate_repeat, "read": cmd_read, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
