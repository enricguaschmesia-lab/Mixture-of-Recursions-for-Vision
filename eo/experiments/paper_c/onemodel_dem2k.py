#!/usr/bin/env python
"""Paper C, Thread 1, C16.G beside: elevation from optical (S2L2A -> DEM) alone, on 2,048 new validation locations.

The 256 stored rows (tm_compare's) put the one model's optical-to-elevation skill below its base's, with intervals too wide to
say whether longer training or the tasks did it. This script asks again on new locations, by onemodel_gen.py's protocol
(imported, not copied): the same prompt, sampler (temperature 1, top-p 0.8), seeds (base 1000 + 100 K, + batch index),
batch 32, fp32 on the GTX Titan X, TerraMind's DEM decoder (10 steps, seed 0), physical units, pooled MAE, the same skill
(wrong scene = the decoded truth rolled by half the list; ceiling = the decoded truth) and the same verdict words.

ROWS (fixed before any number, seed ROW_SEED): validation rows carrying S2L2A and DEM, outside every 5-km group
(eval_split.spatial_groups) that holds one of the 256's rows, one location per group, one row per location, 2,048
locations: SSL4EO-S12 first, as many as it has groups to itself (its locations crowd: 720 under this seed), Major TOM the rest. Every model compared here trained on the train split only, so the whole validation split is unseen.

    .venv  python onemodel_dem2k.py rows                       CPU: the 2,048 rows and their checks
    .venv  python onemodel_dem2k.py gen --model TAG [--sample K]   GPU (Titan X); --old-check: first batch on the 256
    mor    python onemodel_dem2k.py decode --cond COND         GPU (Titan X); COND "ceiling" decodes the true tokens
    mor    python onemodel_dem2k.py score                      CPU
    any    python onemodel_dem2k.py read | control-old | selftest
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
sys.path.insert(0, str(HERE.parent))
import onemodel_gen as G  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("DEM2K_OUT", "/data/enric/generations/onemodel_dem2k"))
P, S_, T_ = "S2L2A-DEM", "S2L2A", "DEM"
N_ROWS, ROW_SEED = 2048, 20261226
# onemodel_gen.py's two versions with the functions used here unchanged: the GO's (ad10efb3) and the temperature-1 one
GEN_OK = {"ad10efb3b2fffd2ada7766e1c731408699d217e3bb2811bc4f6da7c3fccd99da",
          "39b43c457278b184b67c6e9ec4e76804dca145b16c466f23e595e53c9230071b"}
CONDS = {"base": ["base_k0", "base_k1", "base_k2"], "m0l": ["m0l_k0", "m0l_k1", "m0l_k2"],
         "m1": ["m1_s42_k0", "m1_s43_k0", "m1_s44_k0"], "eh": ["eh_s42_k0", "eh_s43_k0", "eh_s44_k0"]}
LABEL = {"m1": "M1′", "eh": "E-half", "m0l": "M0-long"}
LOWER = ("behind", "lower, by an amount not resolved against the margin", "lower, by less than the margin")
CANNOT = ("This says nothing about the other eight tasks: this one was asked again because it came out lowest on the 256.")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


CODE = sha(HERE)


def code() -> str:
    g = sha(Path(G.__file__))
    if g not in GEN_OK:
        raise SystemExit(f"onemodel_gen.py is {g[:16]}…, not one of the versions this script was checked with")
    return f"{CODE}+{g}"


# ====================================================================================== rows (.venv, CPU)
def cmd_rows(a) -> int:
    import consistency_step3b as S3
    from eo.data.eval_split import load_row_table, spatial_groups
    t = load_row_table(str(S3.VAL_CLEAN))
    n, corpus, sid = len(t), t.corpus.values, t.sample_id.values
    loc = np.array([f"{corpus[r]}|" + "_".join(sid[r].split("_")[:1 if corpus[r] == "ssl4eos12" else 2]) for r in range(n)])
    grp = spatial_groups(t.center_lat.values, t.center_lon.values)
    ds = S3.replay_ds()
    ok = np.array([{S_, T_} <= set(ds.present_modalities(r)) for r in range(n)])
    old = G.tmc_rows()[P]
    old_loc, old_grp = set(loc[old]), set(grp[old])
    free = ok & ~np.isin(grp, list(old_grp))
    rng = np.random.default_rng(ROW_SEED)
    used_g, pick = set(), []
    for c in ("ssl4eos12", "majortom"):          # SSL4EO-S12 first (its locations crowd into fewer groups), Major TOM fills to N_ROWS
        locs = sorted(set(loc[free & (corpus == c)]))
        rng.shuffle(locs)
        for L in locs:
            rows = np.flatnonzero((loc == L) & free)
            g = int(grp[rows[0]])
            if g in used_g or len(set(grp[rows])) != 1:
                continue
            pick.append(int(rng.choice(rows))); used_g.add(g)
            if len(pick) == N_ROWS:
                break
    pick = sorted(pick)
    pl, pg = loc[pick], grp[pick]
    checks = {"2,048 rows": len(pick) == N_ROWS, "both corpora": all(int((corpus[pick] == c).sum()) > 0 for c in ("ssl4eos12", "majortom")),
              "every row carries S2L2A and DEM": bool(ok[pick].all()),
              "one row per location": len(set(pl)) == len(pick), "one location per 5-km group": len(set(pg)) == len(pick),
              "none of the 256's locations": not (set(pl) & old_loc), "none in the 256's 5-km groups": not (set(pg) & old_grp),
              "control: the 256 themselves would fail both": bool(set(loc[old]) & old_loc) and bool(set(grp[old]) & old_grp)}
    res = {"ok": all(checks.values()), "checks": checks, "rows": pick, "location": pl.tolist(), "group": pg.tolist(),
           "corpus": corpus[pick].tolist(), "per_corpus": {c: int((corpus[pick] == c).sum()) for c in ("ssl4eos12", "majortom")}, "seed": ROW_SEED, "available": {"locations": int(len(set(loc[free]))), "groups": int(len(set(grp[free])))},
           "old": {"rows": len(old), "locations": len(old_loc), "groups": len(old_grp)}, "made": G.now(), "code": CODE}
    G.dump(OUT / "rows.json", res)
    print(json.dumps(checks, indent=1), "\n", res["available"], "ok" if res["ok"] else "FAILED")
    return 0 if res["ok"] else 1


def rows_new() -> np.ndarray:
    d = json.loads((OUT / "rows.json").read_text())
    if not d["ok"]:
        raise SystemExit("rows.json did not pass")
    return np.asarray(d["rows"], dtype=np.int64)


# ====================================================================================== generation (.venv, GPU)
def cmd_gen(a) -> int:
    import torch
    import consistency_step3b as S3
    from eo.eval import ben_chain as BC
    from eo.generate.cached import sample
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or G.GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {G.GPU}")
    cd = code()
    rr = G.tmc_rows()[P][:G.BATCH] if a.old_check else rows_new()
    cond = f"{a.model}_k{a.sample}"
    f = OUT / ("old_check" if a.old_check else "gen") / f"{cond}.npz"
    if f.exists() and not a.old_check:      # a check always runs again
        return 0
    f.parent.mkdir(parents=True, exist_ok=True)
    ds, model, t0 = S3.replay_ds(), G.load_model(a.model), time.time()
    Pm = np.stack([G.prompt(ds, int(r), S_, T_) for r in rr])
    if not all(G.layout_ok(c, S_, T_) for c in Pm):
        raise SystemExit("a prompt outside the nc layout")
    truth = np.stack([ds._load_chunk(T_, int(r)).numpy()[1:-1] for r in rr]) - BC.slot(T_)[0]
    prompts = torch.from_numpy(Pm).cuda()
    chk = BC.gen_cache_check(model, prompts[:8], torch.from_numpy(truth[:8]), T_, n_steps=4)
    ctl = BC.gen_cache_check(model, prompts[:8], torch.from_numpy(truth[:8]), T_, n_steps=4, shift=1)
    if not (chk < G.CACHE_TOL and ctl > G.CONTROL_MIN):
        raise SystemExit(f"cache check {chk:.2e}, control {ctl:.2f}")
    base, toks = G.SEED0 + 100 * a.sample, []
    for b, i in enumerate(range(0, len(rr), G.BATCH)):
        x, _ = sample(model, prompts[i:i + G.BATCH], T_, seed=base + b, temperature=1.0, top_p=G.TOP_P)
        toks.append(x.cpu())
    tok = torch.cat(toks).numpy().astype(np.uint16).reshape(-1, 14, 14)
    np.savez(f.with_suffix(".tmp.npz"), rows=rr, truth=truth.astype(np.uint16).reshape(-1, 14, 14), tokens=tok)
    os.replace(f.with_suffix(".tmp.npz"), f)
    G.dump(f.with_suffix(".json"), {"cond": cond, "model": a.model, "checkpoint": G.MODELS[a.model][0], "seed_base": base, "batch": G.BATCH,
                                    "top_p": G.TOP_P, "temperature": 1.0, "gpu": torch.cuda.get_device_name(0), "cache_check": chk,
                                    "cache_control": ctl, "token_accuracy": float((tok.reshape(len(rr), -1) == truth).mean()),
                                    "seconds": round(time.time() - t0, 1), "code": cd})
    if a.old_check:     # the 256's first batch through this code must equal onemodel_gen's stored tokens bit for bit
        ref = np.load(G.OUT / "gen" / cond / f"{P}.npz")["tokens"][:G.BATCH]
        other = np.load(G.OUT / "gen" / f"{a.model}_k{(a.sample + 1) % 3}" / f"{P}.npz")["tokens"][:G.BATCH]
        r = {"equal": bool(np.array_equal(tok, ref)), "control_other_sample_differs": float((other != ref).mean())}
        r["ok"] = r["equal"] and r["control_other_sample_differs"] > 0.5
        G.dump(OUT / "old_check" / f"gen_{cond}.json", r); print(r)
        return 0 if r["ok"] else 1
    print(f"{G.now()} {cond}: {time.time() - t0:.0f} s")
    return 0


# ====================================================================================== decode (mor, GPU) and score (mor, CPU)
def cmd_decode(a) -> int:
    import torch
    import tm_compare_eval as TM
    from terramesh_tok import tokenizers as TK
    gpu, old = TM.D.assert_gpu(False), a.old_check
    src = (OUT / "old_check" / "base_k0.npz") if old else (OUT / "gen" / f"{'base_k0' if a.cond == 'ceiling' else a.cond}.npz")
    f = OUT / ("old_check" if old else "decoded") / f"{a.cond}.npy"
    if f.exists() and not old:
        return 0
    z = np.load(src)
    if not old and not np.array_equal(z["rows"], rows_new()):
        raise SystemExit("rows differ")
    g = np.asarray(z["truth" if a.cond == "ceiling" else "tokens"], dtype=np.int64).reshape(-1, 14, 14)
    f.parent.mkdir(parents=True, exist_ok=True)
    tok, outs, t0 = TK.build(T_, device=TK.DEVICE), [], time.time()
    with torch.no_grad():
        for i in range(0, len(g), TM.BATCH):
            outs.append(TK.decode(tok, torch.from_numpy(g[i:i + TM.BATCH]).to(TK.DEVICE), timesteps=TM.STEPS,
                                  seed=TM.DECODE_SEED).float().cpu().numpy())
    out = np.concatenate(outs).astype(np.float16)
    np.save(f.with_suffix(".tmp.npy"), out); os.replace(f.with_suffix(".tmp.npy"), f)
    if old:             # the 256's first batch, decoded here, must equal the stored decodes
        ref = np.load(G.decoded_path("ceiling" if a.cond == "ceiling" else "base_k0", P))[:len(out)]
        r = {"equal": bool(np.array_equal(out, ref)), "max_abs": float(np.abs(out.astype(np.float32) - ref.astype(np.float32)).max())}
        r["ok"] = r["equal"]
        if a.cond == "ceiling":   # tm_compare decoded it on 3 Nov in its own process: one fp16 step may move (26 Dec, 18:47)
            step = np.abs(out.astype(np.float32) - ref.astype(np.float32)) <= 2.0 ** -11   # one fp16 step in [0.5, 1)
            refs = np.load(G.OUT / "refs" / f"{P}.npy", mmap_mode="r")[:len(out)]
            mae = lambda x: (lambda e: e[:, 0].sum() / e[:, 2].sum())(G.errors(TM.physical(x, T_), refs))  # noqa: E731
            r.update({"differing": int((out != ref).sum()), "of": int(out.size), "within_one_fp16_step_of_the_top_range": bool(step.all()),
                      "ceiling_mae_m": [float(mae(out)), float(mae(ref))]})
            r["mae_diff_m"] = abs(r["ceiling_mae_m"][0] - r["ceiling_mae_m"][1])
            r["ok"] = r["within_one_fp16_step_of_the_top_range"] and r["mae_diff_m"] < 1e-4
        G.dump(OUT / "old_check" / f"decode_{a.cond}.json", r); print(r)
        return 0 if r["ok"] else 1
    print(f"{G.now()} decoded {a.cond}: {time.time() - t0:.0f} s ({gpu})")
    return 0


def cmd_score(a) -> int:
    import tm_compare_eval as TM
    from terramesh_tok import preprocess as PP
    rr = rows_new()
    rf = OUT / "refs.npy"
    if not rf.exists():
        r = np.stack([PP.center_crop(x[0] if x.ndim == 4 else x).astype(np.float32) for x in TM.D.read_rasters(T_, rr, "clean")]) * TM.SCALE.get(T_, 1.0)
        np.save(rf.with_suffix(".tmp.npy"), r); os.replace(rf.with_suffix(".tmp.npy"), rf)
    refs = np.load(rf, mmap_mode="r")
    for cond in ["ceiling", "wrong_scene"] + [c for v in CONDS.values() for c in v]:
        f, src = OUT / "score" / f"{cond}.npy", OUT / "decoded" / f"{'ceiling' if cond == 'wrong_scene' else cond}.npy"
        if f.exists() or not src.exists():
            continue
        pred = TM.physical(np.load(src), T_)
        if cond == "wrong_scene":
            pred = np.roll(pred, len(pred) // 2, axis=0)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f.with_suffix(".tmp.npy"), G.errors(pred, refs)); os.replace(f.with_suffix(".tmp.npy"), f)
        print(f"{G.now()} scored {cond}", flush=True)
    return 0


# ====================================================================================== the read (CPU)
def load(score_dir: Path, locs: list, groups: dict, name=lambda c: c, keep=None) -> dict:
    """One task's S in onemodel_gen.read_core's shape, resampling locations (one draw set, seed BOOT_SEED + 3 as before).
    keep: a row mask (one corpus); each row keeps its own wrong-scene error, as scored on the whole list."""
    keep = np.ones(len(locs), bool) if keep is None else np.asarray(keep)
    li, L = G.loc_index([x for x, k in zip(locs, keep) if k])
    ld = lambda c: G.per_loc(np.load(score_dir / name(c))[keep], li, L)  # noqa: E731
    have = {g: [c for c in cs if (score_dir / name(c)).exists()] for g, cs in groups.items()}
    T = {"W": G.draws(L, G.BOOT_SEED + G.PAIRS.index(P)), "ceil": ld("ceiling"), "wrong": ld("wrong_scene"),
         "members": {g: [ld(c) for c in cs] for g, cs in have.items() if cs}, "have": {g: cs for g, cs in have.items() if cs}, "L": L}
    T["g"] = {g: np.mean(v, axis=0) for g, v in T["members"].items()}
    return {P: T}


def fmt(c) -> str:
    return f"{c['delta']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"


def base_skill(T) -> dict:
    return {"skill": float(G.skill(T["g"]["base"], T["ceil"], T["wrong"])), "ci95": G.ci(G.skill(T["g"]["base"], T["ceil"], T["wrong"], T["W"]))}


def recipe(S: dict, r: str, place: str, split: bool) -> tuple:
    """One recipe against its base on optical to elevation, in the rule's words, at a place ("on new locations", ...)."""
    T, Place = S[P], place[0].upper() + place[1:]
    c = G.compare(S, r, "base", [P])["tasks"][P]
    w, v = LABEL[r], c["verdict"]
    if v == "behind":
        s = f"{Place} {w} is behind its base on elevation from optical: {fmt(c)}, beyond −{G.M_TASK}."
    elif v == "lower, by an amount not resolved against the margin":
        s = f"{Place} {w} is lower than its base on elevation from optical again: {fmt(c)}; whether by more than the margin of {G.M_TASK} is not resolved."
    elif v == "lower, by less than the margin":
        s = f"{Place} {w} is lower than its base on elevation from optical again, by less than the margin of {G.M_TASK}: {fmt(c)}."
    elif v == "not resolved":
        s = f"Whether the loss repeats {place} is not resolved: {w} reads {fmt(c)} against its base on elevation from optical."
    elif v == "seed-dependent":
        s = (f"The loss is not there on every seed {place}: {w}'s three seeds read {', '.join(f'{x:+.3f}' for x in c['per_seed'])} against its "
             f"base on elevation from optical, and their mean {fmt(c)}.")
    else:
        s = f"The loss does not repeat {place}: {w} reads {fmt(c)} against its base on elevation from optical ({v})."
    sp = None
    if split and v in LOWER and "m0l" in T["g"]:
        lo, ta = G.compare(S, "m0l", "base", [P])["tasks"][P], G.compare(S, r, "m0l", [P])["tasks"][P]
        sp = {"m0l_vs_base": lo, f"{r}_vs_m0l": ta}
        s += (f" Of that, longer training (M0-long − base) is {fmt(lo)} ({lo['verdict']}), and the tasks ({w} − M0-long) "
              f"{fmt(ta)} ({ta['verdict']}). M0-long is one training seed; its three values are three samples of it.")
    c["sentence"] = s
    return s, c, sp


def floor_text(bs: dict, place: str) -> str:
    return (f"{place[0].upper() + place[1:]} the base cannot do elevation from optical (skill {bs['skill']:.3f}, interval "
            f"[{bs['ci95'][0]:.3f}, {bs['ci95'][1]:.3f}], not above {G.FLOOR}), so there is nothing to lose there.")


def sentences(S: dict, sub: dict = None, old: dict = None) -> dict:
    """The rule (orchestrator 26 Dec, fixed before any number on the new rows). First all 2,048 locations; then, as a stated
    second look (orchestrator 17:5x, on the 256's corpus description), the new SSL4EO-S12 locations with verdicts, the split
    where the loss repeats, and Major TOM's verdict beside. sub: {"ssl4eos12": S, "majortom": S}; old: by_corpus of the 256."""
    T = S[P]
    bs = base_skill(T)
    res = {"base_skill": bs, "locations": T["L"], "text": []}
    if bs["ci95"][0] <= G.FLOOR:
        res["text"].append(floor_text(bs, "on the new locations") + " " + CANNOT)
        return res
    main = []
    for r in ("m1", "eh"):
        if r in T["g"]:
            s, c, sp = recipe(S, r, "on new locations", True)
            res[f"{r}_vs_base"] = c
            if sp:
                res[f"{r}_split"] = sp
            main.append(s)
    res["text"].append(" ".join(main))
    if sub:                                   # right after the 2,048, so a "does not repeat" above is never left alone
        ss, mt = sub["ssl4eos12"], sub["majortom"]
        n_s, n_m = ss[P]["L"], mt[P]["L"]
        o = old or {}
        head = ("On the 256, by corpus: " + "; ".join(
            f"{LABEL[r]} {fmt(o['ssl4eos12'][f'{r}_vs_base'])} within SSL4EO-S12 and {fmt(o['majortom'][f'{r}_vs_base'])} within Major TOM"
            for r in ("m1", "eh") if f"{r}_vs_base" in o.get("ssl4eos12", {})) + ". M1′'s numbers are why SSL4EO-S12 is read on its own here. ") if o else ""
        place = f"on the {n_s:,} new SSL4EO-S12 locations"
        bss = base_skill(ss[P]); res["ssl4eos12"] = {"base_skill": bss, "locations": n_s}
        if bss["ci95"][0] <= G.FLOOR:
            look = [floor_text(bss, place)]
        else:
            look = []
            for r in ("m1", "eh"):
                if r in ss[P]["g"]:
                    s, c, sp = recipe(ss, r, place, True)
                    res["ssl4eos12"][f"{r}_vs_base"] = c
                    if sp:
                        res["ssl4eos12"][f"{r}_split"] = sp
                    look.append(s)
        res["text"].append(head + " ".join(look))
        place_m = f"on the {n_m:,} new Major TOM locations"
        bsm = base_skill(mt[P]); res["majortom"] = {"base_skill": bsm, "locations": n_m}
        if bsm["ci95"][0] <= G.FLOOR:
            side = [floor_text(bsm, place_m)]
        else:
            side = []
            for r in ("m1", "eh"):
                if r in mt[P]["g"]:
                    s, c, _ = recipe(mt, r, place_m, False)
                    res["majortom"][f"{r}_vs_base"] = c
                    side.append(s)
        res["text"].append("Beside, Major TOM alone: " + " ".join(side) + " A difference between the two corpora is not explained here.")
    res["text"].append(CANNOT)
    if len(T["members"]["base"]) >= 2:
        T["g"]["_b0"], T["g"]["_b1"] = T["members"]["base"][0], T["members"]["base"][1]
        T["members"]["_b0"] = [T["members"]["base"][0]]
        res["base_noise"] = G.compare(S, "_b0", "_b1", [P])["tasks"][P]
    return res


PAIRS_BESIDE = (("m1", "base"), ("eh", "base"), ("m0l", "base"), ("eh", "m0l"), ("m1", "m0l"))
CORPUS_NAME = {"ssl4eos12": "SSL4EO-S12", "majortom": "Major TOM"}


def by_corpus(score_dir: Path, locs: list, groups: dict, name) -> dict:
    """Beside, a description with no verdict words: the same differences within each corpus."""
    out = {}
    for c in ("ssl4eos12", "majortom"):
        keep = np.array([x.startswith(c + "|") for x in locs])
        S = load(score_dir, locs, groups, name, keep)
        d = {f"{a}_vs_{b}": G.compare(S, a, b, [P])["tasks"][P] for a, b in PAIRS_BESIDE if a in S[P]["g"] and b in S[P]["g"]}
        out[c] = {"locations": S[P]["L"], "rows": int(keep.sum()), **{k: {"delta": v["delta"], "ci95": v["ci95"]} for k, v in d.items()}}
        out[c]["text"] = (f"Within {CORPUS_NAME[c]} ({S[P]['L']} locations): " + "; ".join(
            f"{LABEL.get(a, 'the base') if a != 'base' else 'the base'} − {LABEL.get(b, 'the base')} {fmt(v)}"
            for (a, b), v in zip([x for x in PAIRS_BESIDE if f"{x[0]}_vs_{x[1]}" in d], d.values())) + ".")
    return out


def cmd_read(a) -> int:
    d = json.loads((OUT / "rows.json").read_text())
    nm = lambda c: f"{c}.npy"  # noqa: E731
    S = load(OUT / "score", d["location"], CONDS, nm)
    sub = {c: load(OUT / "score", d["location"], CONDS, nm, np.array([x.startswith(c + "|") for x in d["location"]])) for c in ("ssl4eos12", "majortom")}
    old_locs = json.loads((G.OUT / "rows.json").read_text())["location"][P]
    old_bc = by_corpus(G.OUT / "score", old_locs, {g: G.GROUPS[g] for g in ("base", "m1", "eh", "m0l")}, lambda c: f"{c}/{P}.npy")
    res = sentences(S, sub, old_bc)
    res["by_corpus_beside"] = by_corpus(OUT / "score", d["location"], CONDS, nm)
    res["by_corpus_beside_the_256"] = old_bc
    res["text"] += ["Beside, a description: the same differences within each corpus, new locations. "
                    + " ".join(v["text"] for v in res["by_corpus_beside"].values()),
                    "The 256, within each corpus: " + " ".join(v["text"] for v in res["by_corpus_beside_the_256"].values())]
    old = json.loads((G.OUT / "read.json").read_text())
    res["beside_the_256_never_pooled"] = {r: old[f"{r}_vs_base"]["tasks"][P] for r in ("m1", "eh")}
    m0 = G.OUT / "read_m0l_beside.json"
    if m0.exists():
        b = json.loads(m0.read_text())
        res["beside_the_256_never_pooled"].update({"m0l_vs_base": b["m0l_vs_base"]["tasks"][P], "eh_vs_m0l": b["eh_vs_m0l"]["tasks"][P]})
    res["code"], res["made"] = code(), G.now()
    G.dump(OUT / "read.json", res)
    print("\n".join(res["text"]))
    return 0


def cmd_control_old(a) -> int:
    """The 256 through this script's read must give onemodel_gen's read.json numbers again (and read_m0l_beside's, if any)."""
    locs = json.loads((G.OUT / "rows.json").read_text())["location"][P]
    S = load(G.OUT / "score", locs, {g: G.GROUPS[g] for g in ("base", "m1", "eh", "m0l")}, lambda c: f"{c}/{P}.npy")
    old, out = json.loads((G.OUT / "read.json").read_text()), {}
    for r in ("m1", "eh"):
        c, o = G.compare(S, r, "base", [P])["tasks"][P], old[f"{r}_vs_base"]["tasks"][P]
        out[r] = {"equal": c["delta"] == o["delta"] and c["ci95"] == o["ci95"] and c["verdict"] == o["verdict"], "new": fmt(c), "stored": fmt(o)}
    m0 = G.OUT / "read_m0l_beside.json"
    if m0.exists() and "m0l" in S[P]["g"]:
        c, o = G.compare(S, "m0l", "base", [P])["tasks"][P], json.loads(m0.read_text())["m0l_vs_base"]["tasks"][P]
        out["m0l"] = {"equal": c["delta"] == o["delta"] and c["ci95"] == o["ci95"], "new": fmt(c), "stored": fmt(o)}
    bc = by_corpus(G.OUT / "score", locs, {g: G.GROUPS[g] for g in ("base", "m1", "eh", "m0l")}, lambda c: f"{c}/{P}.npy")
    words = ("behind", "ahead", "level", "resolved", "lower", "higher", "margin")
    out["by_corpus on the 256"] = {"equal": bc["ssl4eos12"]["rows"] + bc["majortom"]["rows"] == len(locs) and
                                   not any(w in v["text"] for v in bc.values() for w in words),
                                   "rows": [bc[c]["rows"] for c in bc], "text": [v["text"] for v in bc.values()]}
    sub = {c: load(G.OUT / "score", locs, {g: G.GROUPS[g] for g in ("base", "m1", "eh", "m0l")}, lambda c: f"{c}/{P}.npy",
                   np.array([x.startswith(c + "|") for x in locs])) for c in ("ssl4eos12", "majortom")}
    tx = sentences(S, sub, bc)["text"]                 # the read's path runs on real scores (its words on the 256 are not printed)
    out["the read's path runs"] = {"equal": len(tx) == 4 and tx[1].startswith("On the 256, by corpus: ")
                                   and "not explained here" in tx[2]}
    S[P]["g"]["m1"] = S[P]["g"]["m1"] * 1.01      # the control: a 1% change in M1''s errors must be seen
    c = G.compare(S, "m1", "base", [P])["tasks"][P]
    out["control: changed errors differ"] = c["delta"] != old["m1_vs_base"]["tasks"][P]["delta"]
    out["ok"] = all(v["equal"] for k, v in out.items() if isinstance(v, dict)) and out["control: changed errors differ"]
    out["code"], out["made"] = code(), G.now()
    G.dump(OUT / "control_old.json", out); print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


def cmd_selftest(a) -> int:
    rng = np.random.default_rng(3)
    L = 2048

    def planted(shift: dict, base_skill=0.5, sd=0.3, seeds=None):
        li = np.arange(L)
        mk = lambda e: G.per_loc(np.c_[np.clip(e + rng.normal(0, sd, L), 0, None), np.zeros(L), np.ones(L), np.zeros(L)], li, L)  # noqa: E731
        T = {"W": G.draws(L, 0), "ceil": mk(np.full(L, 1.0)), "wrong": mk(np.full(L, 3.0)), "L": L,
             "members": {"base": [mk(np.full(L, 3 - 2 * base_skill)) for _ in range(3)]}}
        for g, sh in shift.items():
            ss = (seeds or {}).get(g, [0, 0, 0])
            T["members"][g] = [mk(np.full(L, 3 - 2 * (base_skill + sh + ss[k]))) for k in range(3)]
        T["g"] = {g: np.mean(v, axis=0) for g, v in T["members"].items()}
        return {P: T}
    cases, fails = [], []

    def expect(name, S, must, must_not=()):
        t = " ".join(sentences(S)["text"])
        ok = all(x in t for x in must) and not any(x in t for x in must_not)
        cases.append({"case": name, "ok": ok, "text": t})
        fails.extend([] if ok else [name])
    expect("behind, split given", planted({"m1": -0.15, "eh": -0.15, "m0l": -0.07}), ["M1′ is behind", "E-half is behind", "longer training (M0-long − base) is -0.",
           "one training seed", "other eight tasks"], ["does not repeat"])
    expect("lower, not resolved", planted({"m1": -0.05, "eh": -0.05, "m0l": 0.0}, sd=1.6), ["lower than its base on elevation from optical again", "not resolved", "Of that"], ["does not repeat"])
    expect("lower within the margin", planted({"m1": -0.02, "eh": -0.02, "m0l": -0.01}, sd=0.1), ["by less than the margin", "Of that"], ["does not repeat", "behind"])
    expect("does not repeat: level", planted({"m1": 0.0, "eh": 0.0, "m0l": 0.0}, sd=0.1), ["The loss does not repeat on new locations: M1′", "(level)"], ["Of that"])
    expect("does not repeat: higher", planted({"m1": 0.1, "eh": 0.1, "m0l": 0.0}), ["does not repeat", "ahead"], ["Of that"])
    expect("one recipe repeats, the other not", planted({"m1": -0.15, "eh": 0.0, "m0l": 0.0}, sd=0.1), ["M1′ is behind", "does not repeat on new locations: E-half"], [])
    expect("seed-dependent, mean below 0", planted({"m1": -0.04, "eh": 0.0, "m0l": 0.0}, sd=0.1, seeds={"m1": [-0.1, 0.0, -0.02]}),
           ["The loss is not there on every seed on new locations: M1′'s three seeds read", "and their mean -0.0"], ["does not repeat on new locations: M1′", "Of that"])
    expect("not resolved", planted({"m1": -0.02, "eh": 0.0, "m0l": 0.0}, sd=2.5),
           ["Whether the loss repeats on new locations is not resolved: M1′"], ["does not repeat on new locations: M1′", "Of that"])
    expect("floor", planted({"m1": 0.0, "eh": 0.0, "m0l": 0.0}, base_skill=0.05), ["cannot do elevation from optical"], ["does not repeat", "Of that"])
    # the second look: level on all 2,048, lower within SSL4EO-S12; "does not repeat" must be followed at once by the look
    old = {"ssl4eos12": {"m1_vs_base": {"delta": -0.161, "ci95": [-0.273, -0.060]}, "eh_vs_base": {"delta": -0.066, "ci95": [-0.137, 0.008]}},
           "majortom": {"m1_vs_base": {"delta": 0.009, "ci95": [-0.078, 0.093]}, "eh_vs_base": {"delta": -0.048, "ci95": [-0.141, 0.040]}}}

    def look(name, S, sub, check):
        tx = sentences(S, sub, old)["text"]
        ok = check(tx)
        cases.append({"case": name, "ok": ok, "text": " | ".join(tx)})
        fails.extend([] if ok else [name])
    lvl = lambda: planted({"m1": 0.006, "eh": 0.006, "m0l": 0.006}, sd=0.1)  # noqa: E731   (+0.006: "higher, within the margin", never drawn lower
    low = lambda: planted({"m1": -0.15, "eh": -0.15, "m0l": -0.07}, sd=0.1)  # noqa: E731
    def follows(tx):
        i = next(k for k, t in enumerate(tx) if "does not repeat on new locations" in t)
        return (tx[i + 1].startswith("On the 256, by corpus: M1′ -0.161 [-0.273, -0.060] within SSL4EO-S12 and +0.009")
                and "new SSL4EO-S12 locations M1′ is behind" in tx[i + 1] and "new SSL4EO-S12 locations E-half is behind" in tx[i + 1]
                and tx[i + 1].count("Of that, longer training") == 2 and "does not repeat on the 2,048" in tx[i + 2]
                and "not explained here" in tx[i + 2] and "Of that" not in tx[i + 2])
    look("level on all, lower within SSL4EO-S12", lvl(), {"ssl4eos12": low(), "majortom": lvl()}, follows)
    look("control: the look moved after the closing line is caught", lvl(), {"ssl4eos12": low(), "majortom": lvl()},
         lambda tx: not follows([tx[0], tx[-1], *tx[1:-1]]))
    look("SSL4EO-S12 level too: no split there", lvl(), {"ssl4eos12": lvl(), "majortom": lvl()},
         lambda tx: "does not repeat on the 2,048 new SSL4EO-S12" in tx[1] and "Of that" not in " ".join(tx))
    look("Major TOM's verdict stands beside", low(), {"ssl4eos12": low(), "majortom": low()},
         lambda tx: "new Major TOM locations M1′ is behind" in tx[2] and "Of that" not in tx[2])
    look("floor within SSL4EO-S12", lvl(), {"ssl4eos12": planted({"m1": 0.0, "eh": 0.0, "m0l": 0.0}, base_skill=0.05), "majortom": lvl()},
         lambda tx: "new SSL4EO-S12 locations the base cannot do" in tx[1])
    res = {"ok": not fails, "fails": fails, "cases": cases, "code": CODE, "made": G.now()}
    G.dump(OUT / "selftest.json", res)
    for c in cases:
        print(("ok  " if c["ok"] else "FAIL") + f" {c['case']}: {c['text'][:200]}")
    print("selftest", "passed" if res["ok"] else f"FAILED {fails}")
    return 0 if res["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("rows")
    g = sp.add_parser("gen"); g.add_argument("--model", required=True, choices=["base", "m0l", "m1_s42", "m1_s43", "m1_s44", "eh_s42", "eh_s43", "eh_s44"])
    g.add_argument("--sample", type=int, default=0); g.add_argument("--old-check", action="store_true")
    d = sp.add_parser("decode"); d.add_argument("--cond", required=True); d.add_argument("--old-check", action="store_true")
    for x in ("score", "read", "control-old", "selftest"):
        sp.add_parser(x)
    a = ap.parse_args()
    return {"rows": cmd_rows, "gen": cmd_gen, "decode": cmd_decode, "score": cmd_score, "read": cmd_read,
            "control-old": cmd_control_old, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
