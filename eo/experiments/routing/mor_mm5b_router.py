#!/usr/bin/env python
"""Paper C's MoR thread, meeting point 5, second half (2026-12-22): where does a router trained on the loss at every depth
spend its passes on MM-5B's levels, when it has 1.5 passes a token to give? The rule, written before those runs existed:
docs notes/routing/mor_mm5b_router_2026-12-22.md (private). `.venv` (or mor-eo on RCP).

    python eo/experiments/routing/mor_mm5b_router.py capture --ckpt DIR --config CFG --out F.npz [--precision fp32|fp16]
           [--probe] [--forced] [--mm5b-root DIR] [--device cuda|cpu] [--rows 32] [--limit N]
    python eo/experiments/routing/mor_mm5b_router.py ring --runs DIR [DIR ...] [--target 1.5]
    python eo/experiments/routing/mor_mm5b_router.py read --s42 F.npz [...] --s43 F.npz [...] --out DIR
           [--design budget|none --why "how the budget failed" --start990 F42 F43]
           [--runs DIR42 DIR43 --starts RUN42 RUN43 --checks F42.json F43.json --start-read read.json]
    python eo/experiments/routing/mor_mm5b_router.py selftest

CAPTURE (one save). Every crop of MM-5B's selection role (1,026 crops, 15 scenes), teacher-forced in the contexts of
mor_mm5b_passes.CONTEXTS, at the router's own depths. Stored per (context, level): the passes GIVEN (the router's largest
probability) at the 196 positions that predict the level's codes and the 196 that hold them (197 positions, one apart); the
router's mean probabilities a crop; the loss a cell. --probe adds the router's input at 8 cells; --forced adds the loss with
every position at 1, 2 and 3 passes (the router's logits replaced). R2: at every position the passes it really ran equal the
passes given, and the depth given has the largest probability; its control changes one position.
The rule reads six captures a seed: the saves at 1311, 1330, 1353 and 1370 (the config key fixed_save_steps) and the last
weights, 1390, at fp32, the last with --probe and --forced; and 1390 again at --precision fp16.

RING. The per-update depth log (depth_shares.jsonl) over updates 1291-1390, the router's own tokens only (tokens sent to a
random depth left out): the mean passes, and the movement, i.e. per update how far each kind of token is from its own mean
over the window, averaged over all tokens. Steady: at most 0.05 in at least 90 of the 100 updates. Each kind also has its own
test, which a level of MM-5B (3% of the tokens) must pass to be read: its ten 10-update means within 0.10 passes of its
average, and single updates within 0.20 in at least 90 of 100.

READ. Passes given and passes expected (sum of d x p_d), a crop, averaged over the saves; S = true parents - none, T = true -
wrong; mean over crops +- t(0.975, scenes - 1) x the standard error clustered by scene. States, two-seed classes and sentences
as the rule states them. `--design none` is the fallback without a budget.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from eo.experiments.routing.mor_mm5b_passes import BLOCK, CONTEXTS, NC, ONE_SEED, T975, donors, interval  # noqa: E402

MARGIN = 0.10                                       # passes a token
SAVES = (1311, 1330, 1353, 1370, 1390)              # unevenly spaced, so that a regular swing cannot hide between them
FIRST, LAST = 991, 1390
WINDOW = (1291, 1390)
BUDGET, SLACK = 1.5, 0.05
MOVE, STEADY = 0.05, 0.90
SINGLE = 0.20                                       # one update holds about 38 maps of a level: their mix alone moves it by up to 0.08
FLAT = 0.90
PROBE_CELLS = np.linspace(0, NC - 1, 8).round().astype(int)
PROBE_OK = 0.90
STATES = ("more", "fewer", "the same")
MM5B = tuple(f"MAP_MM5B_L{lv}" for lv in (1, 2, 3))
KINDS = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC", "BEN", "MAP_PASTIS", "MAP_CLOUDSEN12", "MAP_KUROSIWO") + MM5B


# ------------------------------------------------------------------------------------------------- capture
def cmd_capture(a) -> int:
    import torch
    import torch.nn.functional as F
    from util.env import load_dotenv
    load_dotenv()
    from eo.data import mm5b_dataset as M5
    from eo.data import thread1_mix as TM
    from eo.eval import teacher_forced as TF
    from eo.scripts.eval_forgetting import build_temporal
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0, dev = time.time(), a.device
    assert a.precision == "fp32" or dev == "cuda", "fp16 is read on a GPU"
    cast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if a.precision == "fp16" else contextlib.nullcontext
    ds = M5.build(TM.compose("eo_seg/mm5b_s", [f"seg.root={a.mm5b_root}", "seed=42"]), "eval")
    views = ds.views.view.to_numpy(np.int64)
    scene = np.unique(ds.views.scene.astype(str).to_numpy(), return_inverse=True)[1]
    assert set(ds.views.split) == {"val"} and len(views) == 1026 and len(set(scene)) == 15, (len(views), len(set(scene)))
    don = [donors(scene, 0)]
    don.append(donors(scene, 1, don[0]))
    n = len(views) if not a.limit else min(a.limit, len(views))
    pick = np.arange(len(views)) if not a.limit else np.linspace(0, len(views) - 1, n).round().astype(int)
    model, _, loaded = build_temporal(a.config, a.ckpt, device=dev)
    model.float()
    layers = TF.find_mor_layers(model)
    assert len(layers) == 1 and not layers[0].cfg.mor.rand_router and layers[0].eo_table is None
    assert str(layers[0].cfg.mor.token.get("router_func", "softmax")) == "softmax"
    layer, st = layers[0], {"force": None}
    orig = layer.select_tokens_and_batch_with_padding

    def sel(x, *args, top_expert_indices=None, index=None, **kw):
        out = orig(x, *args, top_expert_indices=top_expert_indices, index=index, **kw)
        if st["ran"] is None:
            st["ran"], st["top"] = torch.zeros_like(top_expert_indices), top_expert_indices.detach().clone()
        assert torch.equal(st["top"], top_expert_indices)
        if out[0] is not None:
            for row, pos in zip(out[5], out[6]):
                st["ran"][row, pos] += 1                          # this position runs pass index + 1
        return out

    def seen(_, inp, out):
        if st["force"] is not None:
            out = torch.full_like(out, -50.0)
            out[..., st["force"] - 1] = 50.0
        st["r_in"], st["prob"] = inp[0].detach(), torch.softmax(out.detach().float(), -1)
        return out
    layer.select_tokens_and_batch_with_padding = sel
    layer.mor_router.register_forward_hook(seen)
    r2 = {"positions": 0, "passes run differ": 0, "not the largest probability": 0, "control, one position changed": 0}

    def rows(fmt, given, idx):
        seqs = []
        for i in idx:
            gv = {lv: ds.maps[lv][int(views[don[k][i]])] for lv, k in given.items()}
            s = ds.sequence(int(views[i]), fmt=fmt, given=gv or None)
            L = BLOCK * (1 + len(fmt))
            assert int(s["attention_mask"].sum()) == L, (fmt, int(s["attention_mask"].sum()))
            seqs.append({k: s[k][:L] for k in ("input_ids", "attention_mask", "position_ids")})
        return {k: torch.stack([s[k] for s in seqs]) for k in seqs[0]}

    @torch.no_grad()
    def one(fmt, given, scored, idx, force=None):
        """{level: (passes given [B, 197], mean probabilities [B, 3], loss [B, 196], router input [B, 8, h])}"""
        b = rows(fmt, given, idx)
        st.update(ran=None, top=None, force=force)
        with cast():
            h = model.model(**{k: v.to(dev) for k, v in b.items()}).last_hidden_state
        d, p = st["ran"], st["prob"]
        given_d = st["top"] + 1
        at = lambda q: p.gather(-1, (q - 1).unsqueeze(-1)).squeeze(-1) == p.amax(-1)      # noqa: E731
        moved = given_d.clone()
        moved[0, 5] = moved[0, 5] % 3 + 1
        r2["positions"] += d.numel()
        r2["passes run differ"] += int((d != given_d).sum())
        r2["not the largest probability"] += int((~at(given_d)).sum())
        r2["control, one position changed"] += int((d != moved).sum())
        out = {}
        for lv in scored:
            m = BLOCK * (1 + fmt.index(str(lv))) + 1              # the level's first code; m - 1 is its task token
            y = b["input_ids"][:, m:m + NC].to(dev)
            with cast():
                lg = model.lm_head(h[:, m - 1:m - 1 + NC])
            ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").view(len(idx), NC)
            out[lv] = (given_d[:, m - 1:m + NC].to(torch.int8).cpu().numpy(), p[:, m - 1:m - 1 + NC].mean(1).cpu().numpy(),
                       ce.cpu().numpy(), st["r_in"][:, m - 1 + PROBE_CELLS].float().cpu().numpy().astype(np.float16))
        return out
    z, times = {}, {}
    for name, (fmt, given, scored) in CONTEXTS.items():
        t1 = time.time()
        got = [one(fmt, given, scored, pick[lo:lo + a.rows]) for lo in range(0, n, a.rows)]
        for lv in scored:
            for j, key in enumerate(("d", "p", "ce") + (("x",) if a.probe and lv > 1 else ())):
                z[f"{key}|{name}|L{lv}"] = np.concatenate([g[lv][j] for g in got])
        if a.forced:
            for f in (1, 2, 3):
                got = [one(fmt, given, scored, pick[lo:lo + a.rows], f) for lo in range(0, n, a.rows)]
                for lv in scored:
                    assert all((g[lv][0] == f).all() for g in got)
                    z[f"f|{name}|L{lv}|{f}"] = np.concatenate([g[lv][2].astype(np.float64).mean(1) for g in got])
        times[name] = round(time.time() - t1, 1)
        print(f"{name}: {times[name]} s; " + ", ".join(
            f"L{lv} passes {z[f'd|{name}|L{lv}'][:, :NC].mean():.3f} (expected {(z[f'p|{name}|L{lv}'] @ (1, 2, 3)).mean():.3f}), "
            f"loss {z[f'ce|{name}|L{lv}'].mean():.4f}" for lv in scored), flush=True)
    ck = Path(a.ckpt)
    wf = next(p for p in (ck / "pytorch_model.bin", ck / "model.safetensors") if p.is_file())
    ts = ck / "trainer_state.json"
    meta = {"ckpt": str(ck), "config": a.config, "update": json.loads(ts.read_text())["global_step"] if ts.is_file() else None,
            "weights_sha256": hashlib.sha256(wf.read_bytes()).hexdigest(), "precision": a.precision,
            "head": os.popen(f"git -C {REPO} rev-parse HEAD 2>/dev/null").read().strip(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "matmul": torch.get_float32_matmul_precision(),
            "torch": torch.__version__, "rows": a.rows, "crops": n, "scenes": int(len(set(scene[pick]))), "R2": r2, "times": times,
            "seconds": round(time.time() - t0), "loaded": str(loaded)[:400],
            "peak_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20) if dev == "cuda" else None}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, scene=scene[pick], view=views[pick], **z)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("update", "precision", "seconds", "R2", "peak_mib", "device")}), flush=True)
    return 0 if r2_ok(r2) else 1


def r2_ok(r) -> bool:
    return r["positions"] > 0 and r["passes run differ"] == 0 and r["not the largest probability"] == 0 and r["control, one position changed"] > 0


# --------------------------------------------------------------------------------------------- the depth log
def log_rows(run: Path):
    """(header, rows in update order, the last line of an update winning) from depth_shares.jsonl."""
    L = [json.loads(q) for q in (Path(run) / "depth_shares.jsonl").read_text().splitlines() if q.strip()]
    rows = {r["step"]: r for r in L if "counts" in r}
    return next(r["header"] for r in L if "header" in r), [rows[s] for s in sorted(rows)]


def by_kind(head: dict, rows: list):
    """[updates, kinds, depths] the router's own tokens: counts less the tokens drawn to a random depth."""
    cls = [c.split("/")[-1] for c in head["classes"]]
    at = [[i for i, c in enumerate(cls) if c == k] for k in KINDS]
    out = np.zeros((len(rows), len(KINDS), int(head["num_recursion"])))
    for t, r in enumerate(rows):
        c = np.asarray(r["counts"], np.float64)
        h = (r.get("honest") or {}).get("counts")
        c = c - np.asarray(h, np.float64) if h is not None else c
        out[t] = [c[i].sum(0) if i else np.zeros(c.shape[1]) for i in at]
    return out


def steady(head: dict, rows: list, window=WINDOW, target=BUDGET) -> dict:
    """The rule's points 2-4 on the window: MM-5B priced, the budget held, no ringing."""
    w = [r for r in rows if window[0] <= r["step"] <= window[1]]
    C = by_kind(head, w)
    d = np.arange(1, C.shape[2] + 1)
    N, P = C.sum(2), (C * d).sum(2)                                                  # tokens and passes, [updates, kinds]
    avg = P.sum(0) / np.maximum(N.sum(0), 1)
    y = np.where(N > 0, P / np.maximum(N, 1), avg)
    move = (np.abs(y - avg) * (N.sum(0) / N.sum())).sum(1)
    logged = np.array([(r.get("ct") or {}).get("hard_mean", np.nan) for r in w], np.float64)
    m = np.array([k in MM5B for k in KINDS])
    withs, without = P.sum(1) / N.sum(1), P[:, ~m].sum(1) / N[:, ~m].sum(1)
    near = lambda x: bool(np.all(np.abs(x - logged) < 1e-5))                         # noqa: E731
    mean = float(withs.mean())
    more = C[:, :, 1:].sum((0, 2))                                                   # tokens with a second pass, by kind
    own = {}
    for i, k in enumerate(KINDS):
        on = N[:, i] > 0
        if on.sum() >= 50:
            ten = [abs(P[j:j + 10, i].sum() / N[j:j + 10, i].sum() - avg[i]) for j in range(0, len(w), 10) if N[j:j + 10, i].sum() > 0]
            inside = float((np.abs(y[on, i] - avg[i]) <= SINGLE).mean())
            own[k] = {"10-update means, farthest": round(max(ten), 3), "single updates within": round(inside, 2), "steady": max(ten) <= MARGIN and inside >= STEADY}
    return {"updates": len(w), "mean passes": round(mean, 4), "budget held": abs(mean - target) <= SLACK,
            "movement: updates within": int((move <= MOVE).sum()), "movement: median": round(float(np.median(move)), 4),
            "steady": len(w) == window[1] - window[0] + 1 and float((move <= MOVE).mean()) >= STEADY,
            "MM-5B priced": bool(N[:, m].sum() > 0) and near(withs) and not near(without),
            "by kind": {k: round(float(avg[i]), 3) for i, k in enumerate(KINDS) if N[:, i].sum() > 0}, "each kind": own,
            "who gets the second passes": {k: {"tokens with one": round(float(more[i] / N[:, i].sum()), 3), "share of all second passes": round(float(more[i] / max(more.sum(), 1)), 3),
                                               "share of all tokens": round(float(N[:, i].sum() / N.sum()), 3)} for i, k in enumerate(KINDS) if N[:, i].sum() > 0}}


def warm_copy_ok(f, run: str) -> bool:
    """The kit's check of the warm copy, joblogs/hxcheck-<run>.json: it must be this run's own, and every line of it must pass."""
    if not f or not Path(f).is_file() or Path(f).name != f"hxcheck-{run}.json":
        return False
    c = json.loads(Path(f).read_text())
    return c.get("passes") is True and bool(c.get("results")) and all(r.get("ok") is True for r in c["results"])


def run_counts(run: Path, start: str, start_counts, design: str, check=None) -> dict:
    """Section 2's "a run counts", from the run's directory (the names the warm-start kit of plan 6.1.4 writes) and `check`,
    the kit's hxcheck-<run>.json, which it leaves with the job logs and not in the run's directory."""
    run = Path(run)
    head, rows = log_rows(run)
    ws = (run / "warm_start.json").read_text() if (run / "warm_start.json").is_file() else ""
    ts = json.loads((run / "trainer_state.json").read_text())
    vals = [v for e in ts["log_history"] if e.get("step", 0) >= FIRST for k, v in e.items()
            if k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))]
    hon = [int((r.get("honest") or {}).get("n", 0)) for r in rows]
    price = [(r.get("ct") or {}).get("price") for r in rows]
    paid = price + [(r.get("ct") or {}).get("next") for r in rows]                   # the price after each update too
    s = steady(head, rows)
    x = {"starts from that run's checkpoint-990": bool(start) and start in ws and "checkpoint-990" in ws, "that run counts": bool(start_counts),
         "the warm copy's check": warm_copy_ok(check, run.name),
         "never stopped": not any((run / f).exists() for f in ("sentinel_stop.json", "record_stop.json", "yielded.json")),
         "done and hashed": (run / "train_done.json").is_file() and (run / "SHA256SUMS").is_file(),
         "ends at 1390, finite": ts["global_step"] == LAST and bool(vals) and all(isinstance(v, (int, float)) and np.isfinite(v) for v in vals),
         "a depth line for every update": [r["step"] for r in rows] == list(range(FIRST, LAST + 1)) and all(r.get("row_trigger") is not None for r in rows),
         "the exits check": all(float((r.get("dense") or {}).get("check", 1)) <= 0.05 for r in rows), "does not ring": s["steady"]}
    if design == "budget":
        x.update({"random positions in every update": all(h > 0 for h in hon), "MM-5B priced": s["MM-5B priced"], "budget held": s["budget held"],
                  "a price that moves": len({p for p in price if p is not None}) > 1})
    else:
        x.update({"no random positions": not any(hon), "price exactly 0": all(p == 0 for p in paid)})
    return {"counts": all(x.values()), "checks": x, "window": s}


# --------------------------------------------------------------------------------------------------- read
def state(g, e) -> str:
    """One seed's state from the differences (mean, half-width) in passes given and passes expected."""
    (mg, hg), (me, he) = g, e
    if mg >= MARGIN and mg - hg > 0 and me - he > 0:
        return "more"
    if mg <= -MARGIN and mg + hg < 0 and me + he < 0:
        return "fewer"
    if all(-MARGIN < m - h and m + h < MARGIN for m, h in (g, e)):
        return "the same"
    return "unclear"


def two(a: str, b: str) -> str:
    if "unclear" in (a, b):
        return "not resolved"
    return a if a == b else "depends on the seed"


def sentence(S: str, T: str, design: str, flat=()) -> str:
    """The rule's sentence for one level (section 4's table; section 6's for the fallback). flat: per seed, the one depth
    that more than 0.90 of the level's tokens take in every context, or None."""
    passes = lambda d: f"{d} pass" + ("" if d == 1 else "es")                        # noqa: E731
    if (S, T) == ("the same", "the same") and any(flat):
        if all(flat):
            what = passes(flat[0]) if len(set(flat)) == 1 else f"one depth a seed ({', '.join(passes(d) for d in flat)})"
            return (f"NO CHOICE HERE. The router gives this whole level {what}, with its parents or without" +
                    (", and spends its other passes on other kinds of token." if design == "budget" else "."))
        return "Not special on either seed, but one seed gives the whole level a single depth, so only the other one shows a choice."
    if S == "depends on the seed":
        return "It depends on the seed; each seed is described, with no general sentence."
    if S == "not resolved":
        return "Not settled; the numbers and their intervals are given."
    if design == "none":
        t = {"the same": ", whatever the parent says" if S != "the same" else ", and a wrong parent does not change it either"}.get(
            T, ", because of what the parent says" if T == S else "; what a wrong parent does is given beside this")
        return (f"The best depth of a map token does not change once its parent is written{t}." if S == "the same" else
                f"The best depth of a map token changes once its parent is written ({S} passes){t}.")
    if S == "the same":
        return ("NOTHING SPECIAL. A map token gets as many passes with its parent map there as without it, and a wrong parent changes nothing."
                if T == "the same" else "A map token gets as many passes with its parent map there as without it. What a wrong parent does is given beside this.")
    if T == S:
        return ("SPECIAL. When passes are scarce, the router gives more of them to a map token once the right parent map is written." if S == "more"
                else "SPECIAL, THE OTHER WAY. It saves passes on a map token once the right parent map is written.")
    if T == "the same":
        return f"It gives these tokens {S} passes once a map comes before them, whatever that map says."
    if {S, T} == {"more", "fewer"}:
        return f"It gives these tokens {S} passes once a map comes before them, and the {'most' if S == 'more' else 'fewest'} when that map is wrong."
    return f"It gives these tokens {S} passes once their parents are written. Whether it matters what the parents say is not settled."


def swapped(d: np.ndarray, scene: np.ndarray, key: int) -> np.ndarray:
    """R4: the differences with the two contexts swapped in a random half of each scene's crops."""
    rng, d = np.random.default_rng([13, key]), np.array(d, np.float64)
    for g in np.unique(scene):
        i = rng.permutation(np.flatnonzero(scene == g))
        d[i[:len(i) // 2]] *= -1
    return d


def probe(xa: np.ndarray, xb: np.ndarray, scene: np.ndarray, shuffle=None) -> float:
    """Balanced accuracy of a ridge probe telling context a from b on the router's input: 5 folds of whole scenes."""
    n, k, h = xa.shape
    X = np.concatenate([xa, xb]).astype(np.float64).reshape(2 * n * k, h)
    X = np.concatenate([X, np.tile(np.eye(k), (2 * n, 1))], 1)                       # and which cell it is
    y = np.repeat(np.r_[np.ones(n), -np.ones(n)], k)
    if shuffle is not None:
        flip = np.where(np.random.default_rng([9, shuffle]).random(n) < 0.5, -1.0, 1.0)
        y = y * np.repeat(np.r_[flip, flip], k)
    sc, G, hit = np.repeat(np.r_[scene, scene], k), np.unique(scene), np.empty(2 * n * k, bool)
    for f in range(5):
        te = np.isin(sc, G[f::5])
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-6
        A = (X[~te] - mu) / sd
        w = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(A.shape[1]), A.T @ (y[~te] - y[~te].mean()))
        hit[te] = np.sign((X[te] - mu) / sd @ w + y[~te].mean()) == y[te]
    return float((hit[y > 0].mean() + hit[y < 0].mean()) / 2)


def analyse(zs: dict, design: str = "budget", logs=None, start=None) -> dict:
    """zs: seed -> {(update, precision): {"scene", "d|..", "p|..", "ce|..", ...}}; logs: seed -> steady(...) of its training log;
    start: seed -> mor_mm5b_passes.py's capture of R-mm5b's checkpoint-990 (the fallback's "worth at the start").
    Every number of the rule."""
    seeds = sorted(zs)
    res = {"seeds": seeds, "design": design, "levels": {}, "controls": {}}
    main = {s: sorted(u for u, q in zs[s] if q == "fp32") for s in seeds}
    last = {s: zs[s][(main[s][-1], "fp32")] for s in seeds}
    given = lambda z, c, lv: z[f"d|{c}|L{lv}"][:, :NC].astype(np.float64).mean(1)      # noqa: E731
    expct = lambda z, c, lv: z[f"p|{c}|L{lv}"].astype(np.float64) @ (1.0, 2.0, 3.0)    # noqa: E731
    # R1, pairing: L1 alone against L1 in the chain, every fp32 save
    gap, off, shifted = {}, {}, {}
    for s in seeds:
        for u in main[s]:
            z = zs[s][(u, "fp32")]
            a, b = (z[f"ce|{c}|L1"].astype(np.float64).mean(1) for c in ("none1", "true"))
            k = f"{s}, {u}"
            gap[k], shifted[k] = float(np.abs(a - b).max()), float((np.abs(np.roll(a, 1) - b) > 1e-3).mean())
            off[k] = float((z["d|none1|L1"][:, :NC] != z["d|true|L1"][:, :NC]).mean())
    res["controls"]["R1"] = {"ok": max(gap.values()) <= 1e-3 and max(off.values()) <= 1e-3 and min(shifted.values()) > 0.5,
                             "largest loss gap a crop": max(gap.values()), "largest share at another depth": max(off.values()),
                             "smallest share of crops off when shifted by one": min(shifted.values())}
    r4 = {}
    for lv in (2, 3):
        ctx = {"none": f"none{lv}", "true": "true", "wrong": f"wrong{lv}", "second": f"second{lv}"}
        L = {"passes": {}, "S": {}, "T": {}, "steady": {}}
        ce = {s: {c: last[s][f"ce|{k}|L{lv}"].astype(np.float64).mean(1) for c, k in ctx.items()} for s in seeds}
        L["parent use"] = {f"{c} - true": [interval(ce[s][c] - ce[s]["true"], last[s]["scene"]) for s in seeds] for c in ("wrong", "none")}
        L["uses parent"] = all(m - h > 0 for v in L["parent use"].values() for m, h in v)
        for s in seeds:
            G = {q: {c: given(zs[s][q], k, lv) for c, k in ctx.items()} for q in zs[s]}
            E = {q: {c: expct(zs[s][q], k, lv) for c, k in ctx.items()} for q in zs[s]}
            avg = lambda X, c: np.mean([X[(u, "fp32")][c] for u in main[s]], 0)      # noqa: E731,B023
            sh = lambda c: np.mean([[(zs[s][(u, "fp32")][f"d|{ctx[c]}|L{lv}"][:, :NC] == d).mean() for d in (1, 2, 3)] for u in main[s]], 0)   # noqa: E731,B023
            L["passes"][s] = {c: {"given": float(avg(G, c).mean()), "expected": float(avg(E, c).mean()), "share at 1/2/3": sh(c).round(4).tolist()} for c in ctx}
            by_save = {c: [float(G[(u, "fp32")][c].mean()) for u in main[s]] for c in ctx}
            far = max(max(abs(v - np.mean(q)) for v in q) for q in by_save.values())
            log = (logs or {}).get(s, {}).get("each kind", {}).get(f"MAP_MM5B_L{lv}")
            L["steady"][s] = {"saves, farthest from their average": round(far, 3), "log": log, "steady": far <= MARGIN and (log is None or log["steady"])}
            iv = lambda x, y, c: (interval(x("true") - x(c), last[s]["scene"]), interval(y("true") - y(c), last[s]["scene"]))      # noqa: E731,B023
            for name, c in (("S", "none"), ("T", "wrong")):
                g, e = iv(lambda k: avg(G, k), lambda k: avg(E, k), c)               # noqa: B023
                sw = [swapped(avg(X, "true") - avg(X, c), last[s]["scene"], s + lv) for X in (G, E)]
                r4[f"{name}, L{lv}, {s}"] = state(*(interval(x, last[s]["scene"]) for x in sw))
                st, each = state(g, e), {}
                for q in sorted(zs[s]):
                    if q[1] == "fp32" or q[0] == main[s][-1]:
                        each[f"{q[0]} {q[1]}"] = state(*iv(lambda k: G[q][k], lambda k: E[q][k], c))      # noqa: B023
                if name == "T":
                    each["second wrong crop"] = state(*iv(lambda k: avg(G, k), lambda k: avg(E, k), "second"))      # noqa: B023
                against = [k for k, v in each.items() if v in STATES and v != st]
                if not L["steady"][s]["steady"]:
                    against = against + ["the level still moves"]
                L[name][s] = {"given": g, "expected": e, "state on the average": st, "each": each, "against": against,
                              "state": "unclear" if against else st}
        L["one depth"] = {}
        for s in seeds:
            top = [int(np.argmax(L["passes"][s][c]["share at 1/2/3"])) for c in ("none", "true", "wrong")]
            full = all(L["passes"][s][c]["share at 1/2/3"][top[0]] > FLAT for c in ("none", "true", "wrong"))
            L["one depth"][s] = top[0] + 1 if full else None
        for name in ("S", "T"):
            L[f"{name} class"] = two(*(L[name][s]["state"] for s in seeds)) if len(seeds) == 2 else ONE_SEED
        L["sentence"] = (ONE_SEED if len(seeds) < 2 else "NOT READ: this level does not use its parents." if not L["uses parent"]
                         else sentence(L["S class"], L["T class"], design, [L["one depth"][s] for s in seeds]))
        if design == "none" and L["uses parent"] and L["S class"] in ("more", "fewer"):
            worth = {}
            for s in seeds if start else ():
                move = np.subtract(L["passes"][s]["true"]["share at 1/2/3"], L["passes"][s]["none"]["share at 1/2/3"])
                to, off_ = int(np.argmax(move)) + 1, int(np.argmin(move)) + 1        # the depths tokens move to and from
                c = start[s]["ce"]
                worth[s] = {"from, to": (off_, to), "nats": float((c[f"true|L{lv}|{off_}"] - c[f"true|L{lv}|{to}"]).mean())}
            L["worth at the start"] = worth or "NOT GIVEN: --start990 is missing"
            if worth and min(abs(v["nats"]) for v in worth.values()) < 0.005:
                L["sentence"] += " A choice worth less than 0.005 nats a token at the start."
        if all(f"x|true|L{lv}" in last[s] for s in seeds):
            P = {n: {s: probe(last[s][f"x|true|L{lv}"], last[s][f"x|{ctx[c]}|L{lv}"], last[s]["scene"]) for s in seeds} for n, c in (("S", "none"), ("T", "wrong"))}
            ctl = {s: probe(last[s][f"x|true|L{lv}"], last[s][f"x|{ctx['none']}|L{lv}"], last[s]["scene"], shuffle=s) for s in seeds}
            L["probe"] = {**P, "shuffled labels": ctl}
            for n in ("S", "T"):
                if L[f"{n} class"] == "the same" and L["uses parent"] and min(P[n].values()) < PROBE_OK:
                    L["sentence"] += (f" We cannot say whether that is a choice: a linear probe on the router's input tells "
                                      f"{'whether a parent is there' if n == 'S' else 'whether the parent is the right one'} in only {min(P[n].values()):.0%} of cases.")
        # descriptive: tokens that change depth; the child's second pass and its parents'; the worth of a pass at the last save
        dq = lambda s, c: last[s][f"d|{ctx[c]}|L{lv}"][:, :NC]                       # noqa: E731,B023
        L["tokens at another depth"] = {s: {f"{x} / {y}": float((dq(s, x) != dq(s, y)).mean()) for x, y in (("true", "none"), ("true", "wrong"), ("wrong", "second"))}
                                        for s in seeds}
        L["child's 2nd pass with the parent's code there too"] = {
            s: {f"L{p}": (float((last[s][f"d|true|L{p}"][:, 1:][dq(s, "true") >= 2] >= 2).mean()) if (dq(s, "true") >= 2).any() else None) for p in range(1, lv)} for s in seeds}
        if all(f"f|true|L{lv}|1" in last[s] for s in seeds):
            L["worth of a pass, forced"] = {s: {k: {c: interval(last[s][f"f|{ctx[c]}|L{lv}|{k - 1}"] - last[s][f"f|{ctx[c]}|L{lv}|{k}"], last[s]["scene"]) for c in ctx}
                                                for k in (2, 3)} for s in seeds}
        res["levels"][f"L{lv}"] = L
    res["controls"]["R4"] = {"ok": all(v == "the same" for v in r4.values()), "with the contexts swapped in half of each scene": r4}
    pr = [v for L in res["levels"].values() for v in L.get("probe", {}).get("shuffled labels", {}).values()]
    if pr:
        res["controls"]["the probe with shuffled labels"] = {"ok": all(0.45 <= v <= 0.55 for v in pr), "accuracy": [round(v, 3) for v in pr]}
    res["L1"] = {s: {"given": float(np.mean([given(zs[s][(u, "fp32")], "true", 1).mean() for u in main[s]])),
                     "expected": float(np.mean([expct(zs[s][(u, "fp32")], "true", 1).mean() for u in main[s]]))} for s in seeds}
    if len(seeds) == 2:
        q = {L["sentence"] for L in res["levels"].values()}
        res["both levels"] = q.pop() if len(q) == 1 else "L2 and L3 give different sentences: nothing is said of the cross-level steps in general."
    return res


def _load(files) -> dict:
    out = {}
    for f in files:
        z, m = np.load(f), json.loads(Path(f).with_suffix(".json").read_text())
        out[(int(m["update"]), m["precision"])] = {**{k: z[k] for k in z.files}, "meta": m}
    return out


def _table(res: dict) -> str:
    f = lambda v: f"{v[0]:+.3f} ± {v[1]:.3f}"                                       # noqa: E731
    o = [f"# Point 5, where the router spends its passes ({time.strftime('%Y-%m-%d %H:%M')}; seeds {res['seeds']}; design: {res['design']})", ""]
    o += [f"- {k}: {'ok' if v['ok'] else 'FAILED'} ({json.dumps({a: b for a, b in v.items() if a != 'ok'})[:400]})" for k, v in res["controls"].items()]
    for s, r in res.get("runs", {}).items():
        o.append(f"- seed {s} counts: {r['counts']}" + ("" if r["counts"] else f" (fails: {[k for k, v in r['checks'].items() if not v]})") + f"; window {json.dumps(r['window'])}")
    o.append("- Every sentence is said of update 1,390 of 3,300; whether such a table lasts is read on the old cell (HXNP-C without a budget, L15 with one).")
    for s, w in res.get("windows", {}).items():
        o += ["", f"Seed {s}, updates {WINDOW[0]}-{WINDOW[1]}: who gets the second passes", "", "| kind | passes a token | tokens with a second pass | share of all second passes | share of all tokens |", "|---|---|---|---|---|"]
        o += [f"| {k} | {w['by kind'][k]:.3f} | {v['tokens with one']:.3f} | {v['share of all second passes']:.3f} | {v['share of all tokens']:.3f} |" for k, v in w["who gets the second passes"].items()]
    if res["design"] == "none":
        o.insert(1, f"\n**The budget of {BUDGET} passes a token was not held: {res.get('why no budget') or 'REASON MISSING'}. What follows is the fallback without a budget.**")
    for lv, L in res["levels"].items():
        o += ["", f"## {lv}: {L['sentence']}", "", f"Steady: {json.dumps(L['steady'])}; more than {FLAT} at one depth: {json.dumps(L['one depth'])}", "", f"Uses its parents: {L['uses parent']} (" + "; ".join(f"{k} {', '.join(f(v) for v in q)}" for k, q in L["parent use"].items()) + ")", "",
              "| seed | context | passes given | expected | share at 1 / 2 / 3 |", "|---|---|---|---|---|"]
        o += [f"| {s} | {c} | {v['given']:.3f} | {v['expected']:.3f} | {' / '.join(f'{x:.2f}' for x in v['share at 1/2/3'])} |" for s in res["seeds"] for c, v in L["passes"][s].items()]
        for n, what in (("S", "true parents against none"), ("T", "true against wrong")):
            o += ["", f"**{n}, {what}: {L[f'{n} class']}**"] + [
                f"- seed {s}: given {f(L[n][s]['given'])}, expected {f(L[n][s]['expected'])}: {L[n][s]['state']}" + (f" (against: {L[n][s]['against']})" if L[n][s]["against"] else "")
                for s in res["seeds"]]
        o += ["", f"Descriptive: tokens at another depth {json.dumps(L['tokens at another depth'])}; probe {json.dumps(L.get('probe'))}; "
              f"the parent's code in the child's second pass {json.dumps(L[chr(99) + 'hild' + chr(39) + 's 2nd pass with the parent' + chr(39) + 's code there too'])}"]
        if "worth of a pass, forced" in L:
            o.append("Worth of a second pass at the last save, forced: " + "; ".join(f"seed {s} " + ", ".join(f"{c} {v[0]:+.4f} ± {v[1]:.4f}" for c, v in q[2].items())
                                                                                      for s, q in L["worth of a pass, forced"].items()))
    return "\n".join(o + ["", f"L1: {json.dumps(res['L1'])}", f"Both levels: {res.get('both levels', ONE_SEED)}"]) + "\n"


def cmd_read(a) -> int:
    zs = {s: _load(f) for s, f in ((42, a.s42), (43, a.s43)) if f}
    v = [z["view"] for q in zs.values() for z in q.values()]
    assert all(np.array_equal(v[0], x) for x in v)
    assert a.design == "budget" or a.why, "--design none needs --why: the reason the budget was not held (it is reported first)"
    logs = {s: steady(*log_rows(Path(d))) for s, d in zip(sorted(zs), a.runs or [])}
    start = {}
    for s, f in zip(sorted(zs), a.start990 or []):
        q = np.load(f)
        start[s] = {"ce": {k[3:]: q[k] for k in q.files if k.startswith("ce|")}}
    res = analyse(zs, a.design, logs, start)
    res["windows"] = logs
    res["why no budget"], res["levels tested on the training log"] = a.why, bool(logs)
    r2 = {f"{s}, {u} {p}": z["meta"]["R2"] for s, q in zs.items() for (u, p), z in q.items()}
    res["controls"]["R2"] = {"ok": all(r2_ok(r) for r in r2.values()), "captures": len(r2), "positions": sum(r["positions"] for r in r2.values())}
    st = selftest(quiet=True)
    res["controls"]["R3"] = {"ok": st[0] == st[1], "planted cases": f"{st[0]} of {st[1]}"}
    res["saves"] = {s: sorted(f"{u} {p}" for u, p in q) for s, q in zs.items()}
    res["the rule's saves"] = all({(u, "fp32") for u in SAVES} | {(LAST, "fp16")} <= set(q) for q in zs.values())
    if a.runs:
        prev = json.loads(Path(a.start_read).read_text())["runs"] if a.start_read else {}
        res["runs"] = {s: run_counts(d, b, (prev.get(str(s)) or {}).get("counts"), a.design, c)
                       for s, d, b, c in zip(sorted(zs), a.runs, a.starts or ["", ""], a.checks or ["", ""])}
        res["how the table forms"] = {s: forming(Path(d)) for s, d in zip(sorted(zs), a.runs)}
        if not all(r["counts"] for r in res["runs"].values()):
            res["both levels"] = "NOT READ: a run does not count."
    res["meta"] = {s: {f"{u} {p}": z["meta"] for (u, p), z in q.items()} for s, q in zs.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "read.md").write_text(_table(res))
    print(_table(res))
    if not res["the rule's saves"]:
        print(f"NOT THE RULE'S SAVES: {res['saves']} (the rule reads {SAVES} at fp32 and {LAST} at fp16)")
    return 0 if all(c["ok"] for c in res["controls"].values()) and res["the rule's saves"] else 1


def forming(run: Path, step: int = 50) -> dict:
    head, rows = log_rows(run)
    C, d = by_kind(head, rows), np.arange(1, int(head["num_recursion"]) + 1)
    u = np.array([r["step"] for r in rows])
    out = {}
    for lo in range(int(u[0]), int(u[-1]) + 1, step):
        c = C[(u >= lo) & (u < lo + step)].sum(0)
        out[f"{lo}-{min(lo + step - 1, int(u[-1]))}"] = {k: round(float((c[i] * d).sum() / c[i].sum()), 3) for i, k in enumerate(KINDS) if c[i].sum() > 0}
    return out


def cmd_ring(a) -> int:
    for r in a.runs:
        s = steady(*log_rows(Path(r)), target=a.target)
        print(f"{Path(r).name}: {'steady' if s['steady'] else 'RINGS'}, {s['movement: updates within']} of {s['updates']} updates; mean passes {s['mean passes']}"
              f" ({'within' if s['budget held'] else 'NOT within'} {SLACK} of {a.target}); by kind {json.dumps(s['by kind'])}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- selftest (R3)
def _plant(S, T, seed, soft=0.6, donor=0.0, use=0.3, sd=0.01, at=None, fp16=None, exp=None, r1=0, sep=3.0, same_x=False, q=0.4, drift=None):
    """One seed's captures. The share of tokens with a second pass: 0.4 with no parent, 0.4 + S after true parents, 0.4 + S - T
    after wrong ones; the expected passes move by `soft` times that (or by `exp`). at: {save: S} for one save that differs;
    q: the share with no parent, in place of 0.4; drift: {save: shift of L2 in every context}."""
    rng = np.random.default_rng([88, seed])
    scene = np.repeat(np.arange(15), 20)
    N, out = len(scene), {}
    eff = {k: rng.normal(0, sd, 15)[scene] for k in ("none", "true", "wrong", "second", "L1")}
    base = 3 + rng.normal(0, 0.4, N)
    q0 = rng.random((N, NC + 1))
    for u, p in [(u, "fp32") for u in SAVES] + [(LAST, "fp16")]:
        s_ = (at or {}).get(u, S) if p == "fp32" else (S if fp16 is None else fp16)
        z = {"scene": scene, "view": np.arange(N)}

        def put(c, lv, share, lean, off, tag):
            pr = np.clip(share + eff[tag], 0, 1)[:, None]
            z[f"d|{c}|L{lv}"] = (1 + (q0 < pr)).astype(np.int8)                      # noqa: B023
            e = np.clip(0.4 + lean + eff[tag], 0, 1)
            z[f"p|{c}|L{lv}"] = np.stack([1 - e, e, 0 * e], 1)                       # noqa: B023
            z[f"ce|{c}|L{lv}"] = np.repeat((base + off)[:, None], NC, 1)             # noqa: B023
        put("none1", 1, 0.4, 0, 0, "L1")
        put("true", 1, 0.4, 0, 0, "L1")
        if r1:
            z["ce|true|L1"] = np.roll(z["ce|true|L1"], r1, 0)
        for lv in (2, 3):
            lean = (lambda x: soft * x) if exp is None else (lambda x: exp if x else 0.0)      # noqa: E731
            b = q + ((drift or {}).get(u, 0.0) if lv == 2 and p == "fp32" else 0.0)
            put(f"none{lv}", lv, b, 0, 0, "none")
            put("true", lv, b + s_, lean(s_), -use, "true")
            put(f"wrong{lv}", lv, b + s_ - T, lean(s_ - T), use, "wrong")
            put(f"second{lv}", lv, b + s_ - T + donor, lean(s_ - T + donor), use, "second")
            if (u, p) == (LAST, "fp32"):
                for c, m in ((f"none{lv}", 0.0), ("true", sep), (f"wrong{lv}", sep if same_x else -sep)):
                    z[f"x|{c}|L{lv}"] = (rng.normal(0, 1, (N, len(PROBE_CELLS), 6)) + m * np.eye(6)[0]).astype(np.float16)
        out[(u, p)] = z
    return out


def _plant_log(mean=1.5, swing=0.0, priced=True, honest=True, gap=None, l2=0.0, half=4, mix=0):
    """A depth log whose tokens average `mean`, MM-5B's a little deeper than the rest. swing moves half the kinds up and the
    other half down; l2 moves MM-5B's L2 alone, `half` updates each way; mix: L2 is that many maps an update, each at 1 or 2."""
    rng = np.random.default_rng(3)
    cls = [f"{s}/{c}" for s in ("single", "mm5b") for c in ("none",) + KINDS + ("Task", "pad")]
    rows = []
    for u in range(FIRST, LAST + 1):
        if u == gap:
            continue
        c, h, P, N, Pm, Nm = np.zeros((len(cls), 3)), np.zeros((len(cls), 3)), 0.0, 0.0, 0.0, 0.0
        for i, name in enumerate(cls):
            k = name.split("/")[1]
            if k not in KINDS or (k in MM5B) != name.startswith("mm5b"):
                continue
            j = KINDS.index(k)
            up = (mean - 1) + (0.2 if k in MM5B else 0.0) * len(KINDS) / 3 / 2 - (0.0 if k in MM5B else 0.2 * 3 / 10 * len(KINDS) / 3 / 2)
            up = min(max(up + (swing if j % 2 else -swing) * (1 if (u // 5) % 2 else -1), 0.0), 1.0)
            if k == "MAP_MM5B_L2":
                up = float(rng.binomial(mix, 0.5) / mix) if mix else min(max(up + l2 * (1 if (u // half) % 2 else -1), 0.0), 1.0)
            c[i, :2] = 1000 * (1 - up), 1000 * up
            P, N = P + 1000 * (1 + up), N + 1000
            if k not in MM5B:
                Pm, Nm = Pm + 1000 * (1 + up), Nm + 1000
            if honest:
                h[i] = 37
        rows.append({"step": u, "counts": (c + h).tolist(), "row_trigger": [0, 16], "ct": {"hard_mean": P / N if priced else Pm / Nm, "price": 0.01 + 1e-5 * u, "next": 0.01 + 1e-5 * (u + 1)},
                     "dense": {"check": 0.01}, "honest": {"n": int(h.sum()), "counts": h.tolist()}})
    return {"classes": cls, "num_recursion": 3}, rows


def _plant_dir(d: Path, fault: str, design: str) -> Path:
    """A run's directory as the warm-start kit leaves it, with one planted fault."""
    d.mkdir(parents=True)
    head, rows = _plant_log(gap=1100 if fault == "a missing update" else None, honest=design == "budget", priced=fault != "MM-5B not priced",
                            mean=1.6 if fault == "budget missed" else 1.5, swing=0.2 if fault == "rings" else 0.0)
    for r in rows:
        for k, f, at in (("price", "a price", 1200), ("next", "a price after the last update", LAST)):
            r["ct"][k] = r["ct"][k] if design == "budget" or (fault == f and r["step"] == at) else 0.0
        if fault == "exits off" and r["step"] == 1200:
            r["dense"]["check"] = 0.2
        if fault == "random positions" and r["step"] == 1200:                       # missing in one update, or present in one
            r["honest"] = {"n": 0 if design == "budget" else 9, "counts": np.zeros((len(head["classes"]), 3)).tolist()}
    (d / "depth_shares.jsonl").write_text("\n".join(json.dumps(x) for x in [{"header": head}] + rows) + "\n")
    (d / "warm_start.json").write_text(json.dumps({"source": f"/x/{'other' if fault == 'another start' else 'mxrmm5b_s42_x'}/checkpoint-990"}))
    (d.parent / f"hxcheck-{d.name}.json").write_text(json.dumps({"passes": fault != "warm copy", "results": [{"check": "WS1", "ok": True}, {"check": "WS2", "ok": fault != "warm copy"}]}))
    for f in ("train_done.json", "SHA256SUMS") + (("sentinel_stop.json",) if fault == "stopped" else ()):
        (d / f).write_text("x")
    lg = [{"step": u, "loss": float("nan") if fault == "nan" and u == 1200 else 3.0} for u in range(1000, LAST + 1, 10)]
    (d / "trainer_state.json").write_text(json.dumps({"global_step": 1320 if fault == "ends early" else LAST, "log_history": lg}))
    return d


def selftest(quiet=False):
    ok, n = 0, 0

    def check(name, got, want):
        nonlocal ok, n
        n += 1
        ok += got == want
        if not quiet or got != want:
            print(f"[{'PASS' if got == want else 'FAIL'}] {name}: {got}" + ("" if got == want else f", wanted {want}"))
    run = lambda S, T, design="budget", **k: analyse({s: _plant(S, T, s, **k) for s in (42, 43)}, design)      # noqa: E731
    cls = lambda r, lv=2: (r["levels"][f"L{lv}"]["S class"], r["levels"][f"L{lv}"]["T class"])                 # noqa: E731
    say = lambda r: r["levels"]["L2"]["sentence"]                                                              # noqa: E731
    r = run(0.0, 0.0)
    check("nothing", cls(r), ("the same", "the same"))
    check("nothing: the sentence, both levels", say(r).startswith("NOTHING SPECIAL") and "hardly" not in say(r) and r["both levels"] == say(r), True)
    check("nothing: every control", all(v["ok"] for v in r["controls"].values()), True)
    r = run(0.3, 0.3)
    check("more, more", (cls(r), say(r)[:8]), (("more", "more"), "SPECIAL."))
    r = run(-0.3, -0.3)
    check("fewer, fewer", (cls(r), say(r)[:18]), (("fewer", "fewer"), "SPECIAL, THE OTHER"))
    r = run(0.3, 0.0)
    check("more, the same", (cls(r), say(r).endswith("whatever that map says.")), (("more", "the same"), True))
    check("the same, more", cls(run(0.0, 0.3)), ("the same", "more"))
    r = run(0.3, -0.3)
    check("more, and the most after a wrong map", (cls(r), say(r).endswith("and the most when that map is wrong.")), (("more", "fewer"), True))
    r = run(-0.2, 0.2)
    check("fewer, and the fewest after a wrong map", (cls(r), say(r).endswith("and the fewest when that map is wrong.")), (("fewer", "more"), True))
    check("more, content not settled", say(run(0.3, 0.3, donor=0.3)).endswith("is not settled."), True)
    z = _plant(0.9, 0.9, 42, q=0.05)[(1330, "fp32")]
    d = (z["d|true|L2"][:, :NC].mean(1) - z["d|none2|L2"][:, :NC].mean(1), (z["p|true|L2"] - z["p|none2|L2"]) @ (1.0, 2.0, 3.0))
    on = lambda f: state(*(interval(f(x), z["scene"]) for x in d))                                             # noqa: E731
    check("R4: a difference of 0.9 goes when half the contexts are swapped", (on(lambda x: x), on(lambda x: swapped(x, z["scene"], 1))), ("more", "the same"))
    check("R4 catches a reader that drops the sign", on(lambda x: np.abs(swapped(x, z["scene"], 1))), "more")
    check("just under 0.10", cls(run(0.09, 0.09, sd=0.0005))[0], "the same")
    check("just over 0.10", cls(run(0.115, 0.115, sd=0.0005))[0], "more")
    check("scenes that scatter", cls(run(0.0, 0.0, sd=0.2)), ("not resolved", "not resolved"))
    check("given moves, expected does not", cls(run(0.3, 0.3, soft=0.0))[0], "not resolved")
    check("given moves, expected the other way", cls(run(0.3, 0.3, soft=-0.5))[0], "not resolved")
    check("expected moves, given does not", analyse({s: {q: {**z, "p|true|L2": z["p|true|L2"][:, [1, 0, 2]]} for q, z in _plant(0.0, 0.0, s).items()} for s in (42, 43)})[
        "levels"]["L2"]["S class"], "not resolved")
    check("one save that disagrees", cls(run(0.3, 0.3, at={1353: 0.0}))[0], "not resolved")
    check("one save the other way", cls(run(0.3, 0.3, at={1311: -0.3}))[0], "not resolved")
    check("the last save at fp16 disagrees", cls(run(0.3, 0.3, fp16=0.0))[0], "not resolved")
    check("nothing on average, one save with more", cls(run(0.0, 0.0, at={1330: 0.3}))[0], "not resolved")
    check("a second wrong crop that disagrees blocks T only", cls(run(0.3, 0.3, donor=0.3)), ("more", "not resolved"))
    mix = lambda a, b: analyse({42: _plant(*a, 42), 43: _plant(*b, 43)})                                       # noqa: E731
    check("seeds: more and fewer", cls(mix((0.3, 0.3), (-0.3, -0.3))), ("depends on the seed", "depends on the seed"))
    check("seeds: more and the same", (cls(mix((0.3, 0.3), (0.0, 0.0)))[0], say(mix((0.3, 0.3), (0.0, 0.0)))[:22]), ("depends on the seed", "It depends on the seed"))
    one = analyse({42: _plant(0.3, 0.3, 42)})
    check("one seed gives no class", (cls(one), say(one), "both levels" in one), ((ONE_SEED, ONE_SEED), ONE_SEED, False))
    check("parents unused: not read", say(run(0.3, 0.3, use=0.0))[:8], "NOT READ")
    check("R1 catches crops shifted by one", run(0.0, 0.0, r1=1)["controls"]["R1"]["ok"], False)
    p = {s: _plant(0.0, 0.0, s) for s in (42, 43)}
    p[43][(1330, "fp32")]["d|true|L1"] = 3 - p[43][(1330, "fp32")]["d|true|L1"]
    check("R1 catches another depth at the same loss", analyse(p)["controls"]["R1"]["ok"], False)
    r = run(0.0, 0.0, sep=0.0)
    check("a router that cannot see the parent", say(r).count("We cannot say whether that is a choice"), 2)
    r = run(0.0, 0.0, same_x=True)
    check("a router that sees a parent, not whether it is right", (say(r).count("whether a parent is there"), say(r).count("the right one")), (0, 1))
    r = run(0.0, 0.0, q=0.0)
    check("a whole level at one pass", (cls(r), say(r).startswith("NO CHOICE HERE. The router gives this whole level 1 pass, with its parents or without")), (("the same", "the same"), True))
    r = analyse({42: _plant(0.0, 0.0, 42, q=0.0), 43: _plant(0.0, 0.0, 43)})
    check("a whole level at one pass on one seed", say(r)[:34], "Not special on either seed, but on")
    r = analyse({42: _plant(0.0, 0.0, 42, q=0.0), 43: _plant(0.0, 0.0, 43, q=1.0)})
    check("a whole level at one depth, another on each seed", "one depth a seed (1 pass, 2 passes)" in say(r), True)
    r = run(0.0, 0.0, drift={1330: 0.35, 1370: 0.35})
    check("a level that swings in every context at once", (cls(r), cls(r, 3)), (("not resolved", "not resolved"), ("the same", "the same")))
    r = run(0.3, 0.3, design="none")
    check("fallback: more", say(r), "The best depth of a map token changes once its parent is written (more passes), because of what the parent says.")
    r = run(0.0, 0.0, design="none")
    check("fallback: nothing", (say(r)[:43], "SPECIAL" in say(r)), ("The best depth of a map token does not chan", False))
    st = lambda g: {s: {"ce": {f"true|L{lv}|{d}": np.full((2, 300), 3 - g * (d - 1)) for lv in (2, 3) for d in (1, 2, 3)}} for s in (42, 43)}      # noqa: E731
    for g, want in ((0.02, False), (0.002, True)):
        r = analyse({s: _plant(0.3, 0.3, s) for s in (42, 43)}, "none", None, st(g))
        check(f"fallback: the choice is worth {g} nats at the start", (say(r).endswith("less than 0.005 nats a token at the start."),
                                                                   r["levels"]["L2"]["worth at the start"][42]["from, to"]), (want, (1, 2)))
    ok2 = {"positions": 9, "passes run differ": 0, "not the largest probability": 0, "control, one position changed": 1}
    check("R2", [r2_ok(ok2), r2_ok({**ok2, "passes run differ": 1}), r2_ok({**ok2, "not the largest probability": 1}), r2_ok({**ok2, "control, one position changed": 0})],
          [True, False, False, False])
    lvl = lambda **k: (lambda s: (s["steady"], s["each kind"]["MAP_MM5B_L2"]["steady"], s["each kind"]["MAP_MM5B_L3"]["steady"]))(steady(*_plant_log(**k)))      # noqa: E731
    check("log: each level steady", lvl(), (True, True, True))
    check("log: L2 swings fast, the whole passes", lvl(l2=0.4, half=2), (True, False, True))
    check("log: L2 swings slowly, the whole passes", lvl(l2=0.15, half=20), (True, False, True))
    check("log: 38 or 25 maps an update at either depth is a mix, not a swing", (lvl(mix=38), lvl(mix=25)), ((True, True, True), (True, True, True)))
    bad = analyse({s: _plant(0.0, 0.0, s) for s in (42, 43)}, "budget", {s: steady(*_plant_log(l2=0.4, half=2)) for s in (42, 43)})
    check("a level that swings in the log is not read", (cls(bad), cls(bad, 3)), (("not resolved", "not resolved"), ("the same", "the same")))
    get = lambda **k: (lambda s: (s["budget held"], s["steady"], s["MM-5B priced"]))(steady(*_plant_log(**k)))      # noqa: E731
    check("log: held, steady, priced", get(), (True, True, True))
    check("log: misses its budget", get(mean=1.58), (False, True, True))
    check("log: kinds swap while the mean holds", get(swing=0.2), (True, False, True))
    check("log: a small swing is allowed", get(swing=0.03), (True, True, True))
    check("log: MM-5B left out of the price", get(priced=False), (True, True, False))
    check("log: random positions are left out of the mean", steady(*_plant_log())["mean passes"], steady(*_plant_log(honest=False))["mean passes"])
    check("log: a missing update", get(gap=1300)[1], False)
    w = steady(*_plant_log())["who gets the second passes"]
    check("log: the shares of second passes add up", round(sum(v["share of all second passes"] for v in w.values()), 2), 1.0)
    both = ("a missing update", "exits off", "random positions", "another start", "warm copy", "stopped", "nan", "ends early", "rings")
    with tempfile.TemporaryDirectory() as t:
        for design, faults in (("budget", ("",) + both + ("MM-5B not priced", "budget missed")), ("none", ("",) + both + ("a price", "a price after the last update"))):
            for f in faults:
                d = _plant_dir(Path(t) / design / (f or "clean").replace(" ", "_"), f, design)
                x = run_counts(d, "mxrmm5b_s42_x", True, design, d.parent / f"hxcheck-{d.name}.json")
                check(f"a run counts ({design}), planted: {f or 'clean'}", (x["counts"], sum(not v for v in x["checks"].values())), (not f, int(bool(f))))
        d, f = Path(t) / "budget/clean", Path(t) / "budget/hxcheck-clean.json"
        check("a run whose start does not count", run_counts(d, "mxrmm5b_s42_x", False, "budget", f)["counts"], False)
        check("the warm copy's check: missing, or another run's", [run_counts(d, "mxrmm5b_s42_x", True, "budget", q)["counts"]
                                                                   for q in (None, Path(t) / "budget/hxcheck-stopped.json", f)], [False, False, True])
    return ok, n


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    for k, kw in (("--ckpt", dict(required=True)), ("--config", dict(required=True)), ("--out", dict(required=True)), ("--precision", dict(choices=("fp32", "fp16"), default="fp32")),
                  ("--probe", dict(action="store_true")), ("--forced", dict(action="store_true")), ("--mm5b-root", dict(default="/data/enric/data")),
                  ("--device", dict(default="cuda")), ("--rows", dict(type=int, default=32)), ("--limit", dict(type=int, default=0))):
        c.add_argument(k, **kw)
    g = sub.add_parser("ring")
    g.add_argument("--runs", nargs="+", required=True)
    g.add_argument("--target", type=float, default=BUDGET)
    r = sub.add_parser("read")
    for k, kw in (("--s42", dict(nargs="+")), ("--s43", dict(nargs="+")), ("--out", dict(required=True)), ("--design", dict(choices=("budget", "none"), default="budget")),
                  ("--runs", dict(nargs="*")), ("--starts", dict(nargs="*")), ("--checks", dict(nargs="*")), ("--start-read", dict()), ("--why", dict()),
                  ("--start990", dict(nargs="*"))):
        r.add_argument(k, **kw)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        ok, n = selftest()
        print(f"{ok} of {n}")
        return 0 if ok == n else 1
    return {"capture": cmd_capture, "ring": cmd_ring, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
