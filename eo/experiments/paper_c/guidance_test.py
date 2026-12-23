#!/usr/bin/env python
"""Paper C: classifier-free guidance on M1''s generated images, over TerraMind's nine generation tasks. Nothing trains.

Each token is drawn from softmax(c + w (c - u)): c, the logits after [BO_S 196 EO_S BO_T]; u, those of the same model after
[BO_T] alone at position 0, which training in random modality order taught it; both read the tokens written so far. The rule is
OUT/rule.md: `generate`, `decode`, `select` and `read` refuse without it and its rule.sha256.

    .venv  python guidance_test.py rows                         (CPU: tuning and test rows, no shared location)
    .venv  python guidance_test.py branch --pair S-T [--cpu]     (teacher-forced: is the no-source branch a no-source model?)
    .venv  python guidance_test.py branch-read                  (CPU: its verdict over the nine tasks)
    .venv  python guidance_test.py gate [--cpu --rows 2 --tokens 6]
    .venv  python guidance_test.py selftest                     (CPU: a planted case per outcome and control)
    .venv  python guidance_test.py generate --split tune|test --pair S-T --cell C
    mor    python guidance_test.py decode   --split tune|test --pair S-T --cell C        (C: also `ceiling`)
    mor    python guidance_test.py score    --split tune|test --pair S-T --cell C        (CPU)
    .venv  python guidance_test.py select                       (CPU: exit 0 test, 10 more cells, 20 stop)
    .venv  python guidance_test.py read                         (CPU)
Cells: t1, p08, p05, p03 (plain); g025, g05, g1, g2, g4 (guided, T 1, no top-p); <plain>b (a second plain sample).
Generation and decoding run on the GTX Titan X, one process per unit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1], HERE, HERE.parent / "generation", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import consistency_step3b as S3  # noqa: E402  (imported, never edited: M1''s loader, replay dataset and helpers)

OUT = Path(os.environ.get("GUIDANCE_OUT", "/data/enric/reports/paper_c/guidance"))
TMC_ROWS = Path("/data/enric/generations/tm_compare/rows.json")
GPU = "GTX TITAN X"
PAIRS = ["S1GRD-S2L2A", "S1RTC-S2L2A", "S2L2A-S1GRD", "S2L2A-DEM", "S1GRD-NDVI", "S1GRD-DEM", "S1RTC-DEM", "S1RTC-NDVI", "S2L2A-S1RTC"]
PLAIN = {"t1": 1.0, "p08": 0.8, "p05": 0.5, "p03": 0.3}                     # top-p, mildest first
GUIDED = {"g025": 0.25, "g05": 0.5, "g1": 1.0, "g2": 2.0, "g4": 4.0}        # w, mildest first
FIRST_PLAIN, FIRST_GUIDED = ["t1", "p08", "p05"], ["g025", "g05", "g1", "g2"]
EDGE = {"p05": "p03", "g2": "g4"}
N = {"tune": 128, "test": 256}
BATCH, N_TOK, SEED, BOOT, TIE = 32, 196, 20261222, 4000, 0.002
BAR, NEED_WRONG = 0.97, 8
STEPS, DECODE_BATCH, DECODE_SEED = 10, 8, 0                                 # tm_compare_eval's


def require_rule() -> str:
    f, g = OUT / "rule.md", OUT / "rule.sha256"
    if not (f.exists() and g.exists()):
        raise SystemExit(f"refused: {f} and {g} do not both exist (the rule is not accepted yet)")
    h = S3.sha256(f)
    if g.read_text().split()[:1] != [h]:
        raise SystemExit(f"refused: {f} differs from its recorded hash")
    return h


def me() -> str:
    return S3.sha256(Path(__file__))


def ok_file(name: str) -> bool:
    f = OUT / f"{name}.json"
    return f.exists() and bool(json.loads(f.read_text()).get("ok"))


def card(cpu: bool = False) -> tuple:
    import torch
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if cpu:
        return "cpu", "cpu"
    if torch.cuda.device_count() != 1 or GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GPU!r}")
    return "cuda", torch.cuda.get_device_name(0)


# ====================================================================================== rows
def location(corpus: str, sample_id: str) -> str:
    """An SSL4EO-S12 location (its 4 dates are 4 rows), or a Major TOM grid cell (its tiles are several rows)."""
    return f"{corpus}|" + "_".join(sample_id.split("_")[:1 if corpus == "ssl4eos12" else 2])


def cmd_rows(a) -> int:
    from eo.data.eval_split import load_eval_rows, load_row_table
    root = str(S3.VAL)
    held, t = [int(r) for r in load_eval_rows(root_dir=root)], load_row_table(root)
    corpus, sid = t.corpus.values, t.sample_id.values
    loc = {r: location(corpus[r], sid[r]) for r in held}
    ds = S3.replay_ds()
    has = {r: set(ds.present_modalities(r)) for r in held}
    tmc, r3 = json.loads(TMC_ROWS.read_text())["rows"], set(S3.load_rows().tolist())
    rng = np.random.default_rng(SEED)
    grd = sorted(r for r in held if corpus[r] == "ssl4eos12")
    locs = rng.permutation(sorted({loc[r] for r in grd}))
    ssl = {"tune": [r for r in grd if loc[r] in set(locs[:32])], "test": [r for r in grd if loc[r] in set(locs[32:])]}
    half = {"tune": [r for r in grd if loc[r] in set(locs[:16])], "test": [r for r in grd if loc[r] in set(locs[32:64])]}
    mt_test = {p: [r for r in tmc[p] if corpus[r] == "majortom"] for p in PAIRS}
    taken = {loc[r] for p in PAIRS for r in mt_test[p]} | {loc[r] for r in r3}
    free = rng.permutation([r for r in held if corpus[r] == "majortom" and loc[r] not in taken
                            and {"S1RTC", "S2L2A", "DEM", "NDVI"} <= has[r]])[:N["tune"]].tolist()
    rows = {"tune": {}, "test": {}}
    for p in PAIRS:
        if "S1GRD" in p:
            rows["tune"][p], rows["test"][p] = ssl["tune"], ssl["test"]
        elif p == "S2L2A-DEM":
            rows["tune"][p] = sorted(half["tune"] + free[:64])
            rows["test"][p] = sorted(half["test"] + mt_test[p][:128])
        else:
            rows["tune"][p], rows["test"][p] = sorted(free), list(tmc[p])
    where = {s: {loc[r] for p in PAIRS for r in rows[s][p]} for s in N}
    checks = {"sizes": all(len(rows[s][p]) == len(set(rows[s][p])) == n for s, n in N.items() for p in PAIRS),
              "both modalities present": all(set(p.split("-")) <= has[r] for s in N for p in PAIRS for r in rows[s][p]),
              "all held out": all(set(rows[s][p]) <= set(held) for s in N for p in PAIRS),
              "no shared location": not (where["tune"] & where["test"]),
              "tuning rows are not 3b's": not (r3 & {r for p in PAIRS for r in rows["tune"][p]}),
              "control: the comparison's own unused rows do share locations": bool(
                  {loc[r] for r in grd if r not in set(tmc["S1GRD-S2L2A"])} & {loc[r] for r in tmc["S1GRD-S2L2A"]})}
    ok = all(checks.values())
    S3.dump(OUT / "rows.json", {"ok": ok, "checks": checks, "rows": rows, "location": {str(r): loc[r] for s in N for p in PAIRS for r in rows[s][p]},
                                "n_locations": {s: len(where[s]) for s in N}, "made": S3.now(), "code_sha256": me()})
    print(json.dumps(checks, indent=1), {s: len(where[s]) for s in N})
    return 0 if ok else 1


def load_rows(split: str, pair: str) -> tuple:
    d = json.loads((OUT / "rows.json").read_text())
    if not d["ok"]:
        raise SystemExit("rows.json did not pass")
    r = d["rows"][split][pair]
    return np.array(r, dtype=np.int64), np.array([d["location"][str(x)] for x in r])


# ====================================================================================== the sampler (.venv)
def prompts(ds, rows, S: str, T: str):
    """-> ([BO_S 196 EO_S BO_T] per row, [BO_T] per row, T's slot)."""
    import torch
    i = ds._V.get_modality(T)
    bo = torch.tensor([i.bo_id], dtype=torch.long)
    c = torch.stack([torch.cat([ds._load_chunk(S, int(r)), bo]) for r in rows])
    if c.shape[1] != N_TOK + 3:
        raise SystemExit(f"{S}: a prompt of {c.shape[1]} ids")
    return c, bo.expand(len(rows), 1).clone(), (int(i.codebook_offset), int(i.codebook_size))


def mix(c, u, w: float):
    return c + w * (c - u)


def guided(model, cond, none, slot, *, w: float, seed: int, n_tokens: int = N_TOK, none_shift: int = 0, feed=None, keep=False):
    """Guided sampling, T 1, inside the slot; two KV caches. The draw is eo/generate/cached.sample's, so w = 0 is that sampler.
    feed: (B, n) codes to write instead of the draws; keep: also return every step's mixed logits. none_shift moves
    the no-source branch's written tokens, not its first (the gate's control: RoPE does not see a shift of the whole branch)."""
    import torch
    off, size = slot
    g = torch.Generator(device=cond.device).manual_seed(int(seed))
    toks, seen = [], []
    with torch.no_grad():
        side = []
        for ids, sh in ((cond, 0), (none, none_shift)):
            pos = torch.arange(ids.shape[1], device=ids.device).expand(len(ids), -1)
            o = model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1)
            side.append([o.past_key_values, o.logits[:, -1, off:off + size].float(), ids.shape[1] + sh])
        for t in range(n_tokens):
            z = mix(side[0][1], side[1][1], w)
            if keep:
                seen.append(z.cpu())
            x = torch.multinomial(torch.softmax(z, -1), 1, generator=g).squeeze(1) if feed is None else feed[:, t]
            toks.append(x)
            if t == n_tokens - 1:
                break
            for s in side:
                p = torch.full((len(x), 1), s[2] + t, device=x.device)
                o = model(input_ids=(x + off).unsqueeze(1), past_key_values=s[0], position_ids=p, use_cache=True)
                s[0], s[1] = o.past_key_values, o.logits[:, -1, off:off + size].float()
    return (torch.stack(toks, 1), torch.stack(seen, 1)) if keep else torch.stack(toks, 1)


def full_mix(model, cond, none, slot, codes, w: float):
    """The same mixed logits from two uncached passes."""
    import torch
    off, size = slot
    out = []
    with torch.no_grad():
        for ids in (cond, none):
            x = torch.cat([ids, codes[:, :-1] + off], 1)
            pos = torch.arange(x.shape[1], device=x.device).expand(len(x), -1)
            out.append(model(input_ids=x, position_ids=pos, use_cache=False).logits[:, ids.shape[1] - 1:, off:off + size].float().cpu())
    return mix(out[0], out[1], w)


def plain(model, cond, slot, *, top_p: float, seed: int, n_tokens: int = N_TOK):
    from eo.generate.cached import sample
    return sample(model, cond, None, temperature=1.0, top_p=top_p, seed=seed, n_tokens=n_tokens, slot_range=slot)[0]


def cmd_gate(a) -> int:
    import torch
    dev, gpu = card(a.cpu)
    t0, ds, model = time.time(), S3.replay_ds(), S3.load_model(dev)
    checks, num = {}, {}
    for pair in ("S1RTC-S2L2A", "S2L2A-DEM"):
        S, T = pair.split("-")
        rows, _ = load_rows("tune", pair)
        c, u, slot = prompts(ds, rows[:a.rows], S, T)
        c, u = c.to(dev), u.to(dev)
        ref = plain(model, c, slot, top_p=1.0, seed=5, n_tokens=a.tokens)
        checks[f"{pair}: w = 0 gives the plain sampler's tokens"] = torch.equal(guided(model, c, u, slot, w=0.0, seed=5, n_tokens=a.tokens), ref)
        checks[f"{pair}: control, w = 1 does not"] = not torch.equal(guided(model, c, u, slot, w=1.0, seed=5, n_tokens=a.tokens), ref)
        feed = torch.stack([ds._load_chunk(T, int(r))[1:-1] for r in rows[:a.rows]]).to(dev)[:, :a.tokens] - slot[0]
        full = full_mix(model, c, u, slot, feed, 1.0)
        d, s = (float((guided(model, c, u, slot, w=1.0, seed=5, n_tokens=a.tokens, none_shift=k, feed=feed, keep=True)[1] - full).abs().max())
                for k in (0, 1))
        checks[f"{pair}: cached logits equal full passes"] = d < 1e-3
        checks[f"{pair}: control, the no-source branch's tokens one position off do not"] = s > max(0.05, 100 * d)
        num[pair] = {"cached_vs_full": d, "shifted": s}
    ok = all(checks.values())
    S3.dump(OUT / f"gate{'_cpu' if a.cpu else ''}.json", {"ok": ok, "checks": checks, "numbers": num, "rows": a.rows, "tokens": a.tokens,
                                                          "gpu": gpu, "seconds": time.time() - t0, "made": S3.now(), "code_sha256": me()})
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    print(num, f"{time.time() - t0:.0f} s")
    return 0 if ok else 1


# ====================================================================================== is it a real no-source model?
def cmd_branch(a) -> int:
    """Per tuning row, the true target's mean CE over the slot: with its source, with none, with another location's source, and
    with none after another modality's begin token (control)."""
    import torch
    dev, gpu = card(a.cpu)
    ds, model = S3.replay_ds(), S3.load_model(dev)
    S, T = a.pair.split("-")
    rows, loc = load_rows("tune", a.pair)
    take = np.sort(np.random.default_rng(SEED).permutation(len(rows))[:a.rows])
    rows, loc = rows[take], loc[take]
    other = np.array([next(j % len(rows) for j in range(i + len(rows) // 2, i + 2 * len(rows)) if loc[j % len(rows)] != loc[i]) for i in range(len(rows))])
    c, u, (off, size) = prompts(ds, rows, S, T)
    y = torch.stack([ds._load_chunk(T, int(r))[1:-1] for r in rows])
    bo2 = int(ds._V.get_modality("DEM" if T != "DEM" else "NDVI").bo_id)
    ce = {}
    for name, p in (("source", c), ("none", u), ("wrong", c[other]), ("none_other_bo", torch.full_like(u, bo2))):
        got = []
        for i in range(0, len(rows), a.batch):
            x = torch.cat([p[i:i + a.batch], y[i:i + a.batch, :-1]], 1).to(dev)
            pos = torch.arange(x.shape[1], device=dev).expand(len(x), -1)
            with torch.no_grad():
                z = model(input_ids=x, position_ids=pos, use_cache=False).logits[:, p.shape[1] - 1:, off:off + size].float()
            got.append(-torch.log_softmax(z, -1).gather(-1, (y[i:i + a.batch].to(dev) - off)[..., None])[..., 0].mean(1).cpu())
        ce[name] = torch.cat(got).numpy()
        print(f"{a.pair} {name:9s} {ce[name].mean():.4f}", flush=True)
    (OUT / "branch").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "branch" / f"{a.pair}.npz", rows=rows, loc=loc, gpu=gpu, code_sha256=me(), **ce)
    return 0


def cmd_branch_read(a) -> int:
    z = {p: np.load(OUT / "branch" / f"{p}.npz") for p in PAIRS}
    B, steps, table = boots([v["loc"] for v in z.values()]), {}, {}
    for name, hi, lo in (("none above source", "none", "source"), ("wrong above none", "wrong", "none"), ("control: another begin token above none", "none_other_bo", "none")):
        d = [v[hi] - v[lo] for v in z.values()]
        point = float(np.mean([x.mean() for x in d]))
        rep = np.mean([(w @ x) / w.sum(1) for w, x in zip(B, d)], 0)
        steps[name] = {"d": point, "ci": ci(rep)}
    for p, v in z.items():
        table[p] = {k: float(v[k].mean()) for k in ("source", "none", "wrong", "none_other_bo")}
    ok = all(s["ci"][0] > 0 for s in steps.values())
    S3.dump(OUT / "branch.json", {"ok": ok, "steps": steps, "table": table, "rows_per_pair": {p: len(v["rows"]) for p, v in z.items()},
                                  "made": S3.now(), "code_sha256": me()})
    print(json.dumps({"ok": ok, "steps": steps, "table": table}, indent=1))
    return 0 if ok else 1


# ====================================================================================== generate, decode, score
def unit(a, kind: str, ext: str) -> Path:
    f = OUT / a.split / kind / a.cell / f"{a.pair}{ext}"
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def cell_spec(cell: str) -> tuple:
    """-> (guided?, w or top-p, sample 0 or 1)"""
    second = cell.endswith("b")
    base = cell[:-1] if second else cell
    if base in GUIDED and not second:
        return True, GUIDED[base], 0
    if base in PLAIN:
        return False, PLAIN[base], int(second)
    raise SystemExit(f"unknown cell {cell!r}")


def draw_seed(split: str, pair: str, sample: int, b: int) -> int:
    """Shared by every cell of a sample, so cells differ by their setting and not by their luck."""
    return (((SEED * 10 + list(N).index(split)) * 10 + PAIRS.index(pair)) * 10 + sample) * 100 + b


def cmd_generate(a) -> int:
    import torch
    rule = require_rule()
    f = unit(a, "gen", ".npz")
    if f.exists():
        print(f"{f}: done already")
        return 0
    if not (ok_file("gate") and ok_file("branch") and ok_file("selftest")):
        raise SystemExit("generation needs gate.json, branch.json and selftest.json to have passed")
    if a.split == "test":
        s = json.loads((OUT / "select.json").read_text())
        if a.cell not in (s["plain"], s["plain"] + "b", s["guided"]) or s["next"] != "test":
            raise SystemExit("the test takes only the tuned cells")
    dev, gpu = card()
    t0, (is_guided, v, sample) = time.time(), cell_spec(a.cell)
    S, T = a.pair.split("-")
    ds, model = S3.replay_ds(), S3.load_model(dev)
    rows, _ = load_rows(a.split, a.pair)
    c, u, slot = prompts(ds, rows, S, T)
    out = []
    for b, i in enumerate(range(0, len(rows), BATCH)):
        x, y, seed = c[i:i + BATCH].to(dev), u[i:i + BATCH].to(dev), draw_seed(a.split, a.pair, sample, b)
        out.append((guided(model, x, y, slot, w=v, seed=seed) if is_guided else plain(model, x, slot, top_p=v, seed=seed)).cpu())
    codes = torch.cat(out).numpy().astype(np.uint16)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, codes=codes, cell=a.cell, value=v, gpu=gpu, rule_sha256=rule, code_sha256=me(), seconds=time.time() - t0)
    os.replace(tmp, f)
    print(f"{S3.now()} {a.split} {a.pair} {a.cell}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return 0


def tm():
    import tm_compare_eval as TM
    if (TM.STEPS, TM.BATCH, TM.DECODE_SEED) != (STEPS, DECODE_BATCH, DECODE_SEED):
        raise SystemExit("tm_compare_eval's decode settings changed")
    return TM


def cmd_decode(a) -> int:
    import torch
    rule = require_rule()
    f = unit(a, "dec", ".npy")
    if f.exists():
        print(f"{f}: done already")
        return 0
    TM = tm()
    card()
    from terramesh_tok import contract as C, tokenizers as TK
    T, (rows, _) = a.pair.split("-")[1], load_rows(a.split, a.pair)
    if a.cell == "ceiling":
        grids = TM.D.read_tokens(T, rows, "clean")
    else:
        z = np.load(unit(a, "gen", ".npz"))
        if not np.array_equal(z["rows"], rows) or str(z["rule_sha256"]) != rule or str(z["code_sha256"]) != me():
            raise SystemExit("the tokens' rows, rule or code differ")
        grids = z["codes"]
    grids = np.asarray(grids, dtype=np.int64).reshape(len(rows), C.GRID, C.GRID)
    tok, outs, t0 = TK.build(T, device=TK.DEVICE), [], time.time()
    with torch.no_grad():
        for i in range(0, len(grids), DECODE_BATCH):
            outs.append(TK.decode(tok, torch.from_numpy(grids[i:i + DECODE_BATCH]).to(TK.DEVICE), timesteps=STEPS, seed=DECODE_SEED).float().cpu().numpy())
    np.save(f.with_suffix(".tmp.npy"), np.concatenate(outs).astype(np.float16))
    os.replace(f.with_suffix(".tmp.npy"), f)
    print(f"{S3.now()} decoded {a.split} {a.pair} {a.cell}: {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_score(a) -> int:
    """Per row: summed |error|, squared error, pixels, SSIM (tm_compare_eval's). Cells `wrong` and `avg` need no decode of their own."""
    rule = require_rule()
    f = unit(a, "score", ".npz")
    if f.exists():
        return 0
    TM = tm()
    from terramesh_tok import preprocess as P
    T, (rows, loc) = a.pair.split("-")[1], load_rows(a.split, a.pair)
    refs = np.stack([P.center_crop(x[0] if x.ndim == 4 else x).astype(np.float32) for x in TM.D.read_rasters(T, rows, "clean")]) * TM.SCALE.get(T, 1.0)
    img = lambda c: TM.physical(np.load(OUT / a.split / "dec" / c / f"{a.pair}.npy"), T)  # noqa: E731
    if a.cell == "wrong":                                                       # another location's true tokens, decoded
        n = len(rows)
        far = [next(j % n for j in range(i + n // 2, i + 2 * n) if loc[j % n] != loc[i]) for i in range(n)]
        pred = img("ceiling")[far]
    elif a.cell == "avg":
        p = json.loads((OUT / "select.json").read_text())["plain"]
        pred = (img(p) + img(p + "b")) / 2
    else:
        pred = img(a.cell)
    m = TM.scene_metrics(pred, refs, float(np.nanmax(refs) - np.nanmin(refs)))
    np.savez(f, m=m, rows=rows, loc=loc, rule_sha256=rule, code_sha256=me())
    print(f"{a.split} {a.pair} {a.cell}: MAE {m[:, 0].sum() / m[:, 2].sum():.4g} SSIM {m[:, 3].mean():.3f}", flush=True)
    return 0


# ====================================================================================== statistics
def boots(locs: list, n: int = BOOT, seed: int = 0) -> list:
    """Per task, (n, rows) weights: locations drawn with replacement within a corpus, one draw shared by all tasks."""
    every = sorted({x for v in locs for x in v})
    rng, W = np.random.default_rng(seed), np.zeros((n, len(every)))
    for c in sorted({x.split("|")[0] for x in every}):
        k = [i for i, x in enumerate(every) if x.split("|")[0] == c]
        W[:, k] = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), size=n)
    at = {x: i for i, x in enumerate(every)}
    return [W[:, [at[x] for x in v]] for v in locs]


def ci(rep) -> list:
    return [float(x) for x in np.percentile(rep, [2.5, 97.5])]


def compare(x: dict, y: dict, B: list) -> dict:
    """x over y. {task: (rows, 4)} -> G (geometric mean MAE ratio), each task's ratio, and SSIM's mean difference."""
    lr, ds, per = [], [], {}
    for w, p in zip(B, x):
        a, b = x[p], y[p]
        r = lambda q, m: (q @ m[:, 0]) / (q @ m[:, 2])                           # noqa: E731  pooled over valid pixels
        one = np.ones((1, len(a)))
        lr.append((np.log(r(one, a) / r(one, b))[0], np.log(r(w, a) / r(w, b))))
        d = a[:, 3] - b[:, 3]
        ds.append((d.mean(), (w @ d) / w.sum(1)))
        per[p] = {"ratio": float(np.exp(lr[-1][0])), "ci": [float(np.exp(v)) for v in ci(lr[-1][1])], "ssim": float(ds[-1][0]), "ssim_ci": ci(ds[-1][1])}
    return {"G": float(np.exp(np.mean([q[0] for q in lr]))), "ci": [float(np.exp(v)) for v in ci(np.mean([q[1] for q in lr], 0))],
            "ssim": float(np.mean([q[0] for q in ds])), "ssim_ci": ci(np.mean([q[1] for q in ds], 0)), "tasks": per}


def pick(score: dict, order: list) -> str:
    """The lowest G; within TIE of it, the mildest."""
    have = [c for c in order if c in score]
    best = min(score[c] for c in have)
    return next(c for c in have if score[c] <= best * (1 + TIE))


def decide_tune(G: dict) -> dict:
    p, g = pick(G, list(PLAIN)), pick(G, list(GUIDED))
    more = [EDGE[c] for c in (p, g) if c in EDGE and EDGE[c] not in G]
    return {"plain": p, "guided": g, "next": "more" if more else ("test" if G[g] < G[p] else "stop"), "more": more}


def decide_test(one: dict, avg: dict, bad: list) -> tuple:
    """one: guided over one plain sample; avg: guided over the average of two; bad: failed controls."""
    if bad:
        return 0, "NO READING: " + "; ".join(bad)
    worse = [p for p, t in one["tasks"].items() if t["ci"][0] > 1]
    tail = f" (worse on {', '.join(worse)})" if worse else ""
    if one["G"] <= BAR and one["ci"][1] < 1:
        if one["ssim_ci"][1] < 0:
            return 3, "A TRADE: lower error, but lower SSIM" + tail
        if avg["ci"][1] < 1:
            return 1, "GUIDANCE HELPS, and beats averaging two samples at the same cost" + tail
        return 2, "GUIDANCE HELPS one sample, but not more than averaging two does" + tail
    if one["ci"][0] > BAR:
        return 4, "NO WORTHWHILE GAIN" + tail
    return 5, "UNDECIDED" + tail


def load_scores(split: str, cell: str, rule: str) -> dict:
    out = {}
    for p in PAIRS:
        z = np.load(OUT / split / "score" / cell / f"{p}.npz")
        if not np.array_equal(z["rows"], load_rows(split, p)[0]) or str(z["rule_sha256"]) != rule or str(z["code_sha256"]) != me():
            raise SystemExit(f"{split} {cell} {p}: other rows, rule or code")
        out[p] = z["m"]
    return out


def cmd_select(a) -> int:
    rule = require_rule()
    cells = [c for c in [*PLAIN, *GUIDED] if all((OUT / "tune" / "score" / c / f"{p}.npz").exists() for p in PAIRS)]
    if not set(FIRST_PLAIN + FIRST_GUIDED) <= set(cells):
        raise SystemExit(f"tuning is incomplete: {cells}")
    B, m = boots([load_rows("tune", p)[1] for p in PAIRS]), {c: load_scores("tune", c, rule) for c in cells}
    res = {c: compare(m[c], m["t1"], B) for c in cells}
    d = decide_tune({c: r["G"] for c, r in res.items()})
    S3.dump(OUT / "select.json", {**d, "relative_to_t1": res, "rule_sha256": rule, "made": S3.now(), "code_sha256": me()})
    print(json.dumps({**d, "G": {c: [round(r["G"], 4), *(round(v, 4) for v in r["ci"])] for c, r in res.items()}}, indent=1))
    return {"test": 0, "more": 10, "stop": 20}[d["next"]]


def cmd_read(a) -> int:
    rule, s = require_rule(), json.loads((OUT / "select.json").read_text())
    if s["rule_sha256"] != rule or s["next"] == "more":
        raise SystemExit("select.json is another rule's, or tuning is unfinished")
    bad = [f"{g} did not pass" for g in ("rows", "gate", "branch", "selftest") if not ok_file(g)]
    if s["next"] == "stop":
        doc = {"outcome": 0 if bad else 4, "verdict": "NO READING: " + "; ".join(bad) if bad else "NO WORTHWHILE GAIN: on the tuning rows no guided setting beats the best plain one; no test row was generated"}
    else:
        B = boots([load_rows("test", p)[1] for p in PAIRS])
        m = {c: load_scores("test", c, rule) for c in (s["plain"], s["guided"], "avg", "ceiling", "wrong")}
        one, avg = compare(m[s["guided"]], m[s["plain"]], B), compare(m[s["guided"]], m["avg"], B)
        mae = {c: {p: float(x[:, 0].sum() / x[:, 2].sum()) for p, x in v.items()} for c, v in m.items()}
        bad += [f"{p}: the true tokens do not beat {c}" for p in PAIRS for c in (s["plain"], s["guided"], "avg") if mae["ceiling"][p] >= mae[c][p]]
        if sum(mae["wrong"][p] > mae[s["plain"]][p] for p in PAIRS) < NEED_WRONG:
            bad.append("another scene's true tokens are not worse than plain on 8 of 9 tasks")
        out, words = decide_test(one, avg, bad)
        doc = {"outcome": out, "verdict": words, "guided_over_plain": one, "guided_over_average": avg,
               "average_over_plain": compare(m["avg"], m[s["plain"]], B), "mae": mae}
    S3.dump(OUT / "read.json", {**doc, "plain": s["plain"], "guided": s["guided"], "rule_sha256": rule, "made": S3.now(), "code_sha256": me()})
    L = [f"Guidance on M1' ({S3.now()}): outcome {doc['outcome']}, {doc['verdict']}", f"plain {s['plain']}, guided {s['guided']}"]
    for k in ("guided_over_plain", "guided_over_average", "average_over_plain"):
        if k in doc:
            v = doc[k]
            L.append(f"{k}: MAE x{v['G']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}], SSIM {v['ssim']:+.4f} [{v['ssim_ci'][0]:+.4f}, {v['ssim_ci'][1]:+.4f}]")
            L += [f"  {p}: x{t['ratio']:.3f} [{t['ci'][0]:.3f}, {t['ci'][1]:.3f}], SSIM {t['ssim']:+.4f}" for p, t in v["tasks"].items()]
    (OUT / "read.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def cmd_selftest(a) -> int:
    """Planted scores, through compare(), decide_tune() and decide_test()."""
    locs = [np.array([f"ssl4eos12|{i // 4}" for i in range(256)]) if "S1GRD" in p else np.array([f"majortom|{i}" for i in range(256)]) for p in PAIRS]
    B, r = boots(locs, n=1000), np.random.default_rng(1)
    base = {p: np.exp(0.3 * r.standard_normal(256)) for p in PAIRS}

    def plant(ratio, ssim=0.6, sd=0.05, seed=0, tasks=None):
        q, out = np.random.default_rng([2, seed]), {}
        for p in PAIRS:
            e = base[p] * (tasks or {}).get(p, ratio) * np.exp(sd * q.standard_normal(256) - sd ** 2 / 2)
            out[p] = np.stack([e * 100, e ** 2 * 100, np.full(256, 100.0), ssim + 0.02 * q.standard_normal(256)], 1)
        return out
    P1, checks, got = plant(1.0), {}, {}
    cases = {"1 helps, beats averaging": (plant(0.85, seed=1), plant(0.92, seed=2), [], 1),
             "2 helps, not beyond averaging": (plant(0.93, seed=1), plant(0.92, seed=2), [], 2),
             "3 lower SSIM": (plant(0.85, ssim=0.55, seed=1), plant(0.92, seed=2), [], 3),
             "4 a real but small gain": (plant(0.99, seed=1), plant(0.92, seed=2), [], 4),
             "4 guidance hurts": (plant(1.2, seed=1), plant(0.92, seed=2), [], 4),
             "5 too noisy": (plant(0.99, sd=1.2, seed=1), plant(0.92, seed=2), [], 5),
             "0 a failed control": (plant(0.85, seed=1), plant(0.92, seed=2), ["planted"], 0)}
    for k, (g, v, bad, want) in cases.items():
        one = compare(g, P1, B)
        out, words = decide_test(one, compare(g, v, B), bad)
        checks[k], got[k] = out == want, [out, words, one["G"], one["ci"]]
    one = compare(plant(0.85, seed=1, tasks={"S1GRD-DEM": 1.3}), P1, B)
    checks["a task made worse is named"] = "S1GRD-DEM" in decide_test(one, one, [])[1]
    checks["a planted ratio of 0.85 is recovered"] = abs(compare(plant(0.85, seed=1), P1, B)["G"] - 0.85) < 0.01
    shared = {p: np.repeat(np.exp(0.5 * np.random.default_rng(9).standard_normal(64)), 4) for p in PAIRS}
    x = {p: np.stack([shared[p] * 100, shared[p], np.full(256, 100.0), np.full(256, 0.6)], 1) for p in PAIRS}
    y = {p: np.stack([np.full(256, 100.0), np.ones(256), np.full(256, 100.0), np.full(256, 0.6)], 1) for p in PAIRS}
    L4, L1 = [np.array([f"ssl4eos12|{i // 4}" for i in range(256)])] * 9, [np.array([f"ssl4eos12|{i}" for i in range(256)])] * 9
    wide = [np.diff(np.log(compare(x, y, boots(v, n=1000))["ci"]))[0] for v in (L4, L1)]
    checks["errors shared by a location's 4 dates double the interval; rows drawn one by one would miss it"] = 1.6 < wide[0] / wide[1] < 2.4
    G = {"t1": 1.0, "p08": 0.97, "p05": 0.98, "g025": 0.96, "g05": 0.93, "g1": 0.95, "g2": 1.0}
    for k, g, want in (("the lowest of each kind goes to the test", G, ("p08", "g05", "test")), ("a tie goes to the milder", {**G, "g025": 0.931}, ("p08", "g025", "test")),
                       ("an edge asks for one more cell", {**G, "g2": 0.9}, ("p08", "g2", "more")), ("an edge asks once", {**G, "g2": 0.9, "g4": 0.92}, ("p08", "g2", "test")),
                       ("both edges ask", {**G, "g2": 0.9, "p05": 0.9}, ("p05", "g2", "more")), ("guided not below plain stops", {**G, "g05": 0.98, "g025": 0.98, "g1": 0.99}, ("p08", "g025", "stop"))):
        d = decide_tune(g)
        checks[f"tuning: {k}"], got[k] = (d["plain"], d["guided"], d["next"]) == want, d
    seeds = [draw_seed(s, p, j, b) for s in N for p in PAIRS for j in (0, 1) for b in range(8)]
    checks["every batch has its own seed"] = len(set(seeds)) == len(seeds)
    checks["cells parse; a guided second sample is refused"] = cell_spec("p08b") == (False, 0.8, 1) and cell_spec("g05") == (True, 0.5, 0) and _refuses("g05b")
    ok = all(checks.values())
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k, "" if v else got.get(k, ""))
    S3.dump(OUT / "selftest.json", {"ok": ok, "checks": checks, "cases": got, "made": S3.now(), "code_sha256": me()})
    return 0 if ok else 1


def _refuses(cell: str) -> bool:
    try:
        cell_spec(cell)
    except SystemExit:
        return True
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("rows", "branch-read", "selftest", "select", "read"):
        sub.add_parser(n)
    b = sub.add_parser("branch")
    b.add_argument("--pair", choices=PAIRS, required=True)
    b.add_argument("--cpu", action="store_true")
    b.add_argument("--rows", type=int, default=128)
    b.add_argument("--batch", type=int, default=8)
    g = sub.add_parser("gate")
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--rows", type=int, default=4)
    g.add_argument("--tokens", type=int, default=24)
    for n in ("generate", "decode", "score"):
        u = sub.add_parser(n)
        u.add_argument("--split", choices=list(N), required=True)
        u.add_argument("--pair", choices=PAIRS, required=True)
        u.add_argument("--cell", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"rows": cmd_rows, "branch": cmd_branch, "branch-read": cmd_branch_read, "gate": cmd_gate, "selftest": cmd_selftest, "generate": cmd_generate,
            "decode": cmd_decode, "score": cmd_score, "select": cmd_select, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
