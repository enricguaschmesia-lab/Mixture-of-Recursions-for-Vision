#!/usr/bin/env python
"""Paper C's MoR thread, meeting point 5 (2026-12-22): what is a second and a third pass worth when a map level is written
after its parent levels, on R-mm5b (the random router on the mixture cell with MM-5B, eo_mor_mx/r_mm5b)? The rule, written
before the model existed: docs notes/routing/mor_mm5b_point5_2026-12-22.md (private). `.venv` (or mor-eo on RCP).

    python eo/experiments/routing/mor_mm5b_passes.py capture --ckpt DIR --config eo_mor_mx/r_mm5b --out F.npz
           [--mm5b-root DIR] [--device cuda|cpu] [--rows 32] [--limit N] [--no-extra]
    python eo/experiments/routing/mor_mm5b_passes.py read --s42 F.npz --s43 F.npz --out DIR [--runs DIR42 DIR43]
    python eo/experiments/routing/mor_mm5b_passes.py selftest

CAPTURE (one checkpoint, fp32 with full-precision matrix products). Every crop of MM-5B's selection role (1,026 crops, 15
scenes), teacher-forced, in the contexts of CONTEXTS: each level direct; the chain with the true parents; the chain with the
parents' codes of a crop of another scene (donor draws default_rng([5, 0]) and ([5, 1])). Every position at 1, 2 or 3 passes
(the frame of DC): R's draw is replaced through the layer's rand_override, the gate at the forced slot, zero elsewhere. The
gate is the maximum of 3 uniforms, as in training, from default_rng([gate seed, crop, block]) with the block 0 (image) or its
level, one per cell, so a token keeps its gate in every context and at every depth. Rows of one context have one length, so
nothing is padded. Stored: the mean loss over the scored level's 196 codes per (context, level, depth, gate seed, crop), and
the loss per cell averaged over the gates.
EXTRA (descriptive): the orders 23, 13, 32, 21; and the child's 196 queries and its parents' 196 code positions a block at 1
or 2 passes each, everything else at 2.

READ. Per crop, g_k = CE_(k-1) - CE_k; D = g(true) - g(none), J = g(true) - g(wrong). Mean over crops +- t(0.975, scenes - 1)
x the standard error clustered by scene. Classes at both seeds: more / less / the same / not resolved, margin 0.005 nats. The
share g_k / CE_(k-1) is compared by a jackknife over scenes. Controls C1-C4 as the rule states them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

BLOCK, NC = 198, 196
#: context -> (format, {level: donor index}, the levels scored)
CONTEXTS = {"none1": ("1", {}, (1,)), "none2": ("2", {}, (2,)), "none3": ("3", {}, (3,)), "true": ("123", {}, (1, 2, 3)),
            "wrong2": ("12", {1: 0}, (2,)), "wrong3": ("123", {1: 0, 2: 0}, (3,)),
            "second2": ("12", {1: 1}, (2,)), "second3": ("123", {1: 1, 2: 1}, (3,))}
ORDERS = {"o23": ("23", {}, (3,)), "o13": ("13", {}, (3,)), "o32": ("32", {}, (2,)), "o21": ("21", {}, (1,))}
#: the split patterns: name -> (context's format and donors, the child's level); (child, parents) passes
SPLITS = {"true2": ("12", {}, 2), "true3": ("123", {}, 3), "wrong2": ("12", {1: 0}, 2), "wrong3": ("123", {1: 0, 2: 0}, 3)}
PAIRS = ((1, 1), (1, 2), (2, 1))
GATES = (0, 1)
MARGIN = 0.005
ONE_SEED = "one seed, no class"
#: Student's t, 0.975 quantile, by degrees of freedom (no scipy in .venv): 15 scenes; 6 in a planted check
T975 = {14: 2.1447866879, 5: 2.5705818356}


# ------------------------------------------------------------------------------------------------- capture
def donors(scene: np.ndarray, which: int, first=None) -> np.ndarray:
    """For every crop, one crop of another scene: draw `which` of default_rng([5, which]); never `first`'s crop."""
    rng = np.random.default_rng([5, which])
    out = np.empty(len(scene), np.int64)
    for i in range(len(scene)):
        ok = scene != scene[i]
        if first is not None:
            ok[first[i]] = False
        out[i] = rng.choice(np.flatnonzero(ok))
    return out


def gates(views, fmt: str, g: int) -> np.ndarray:
    """[B, L] the gate of every position: the maximum of 3 uniforms, keyed by (gate seed, crop, block, cell)."""
    roles = [0] + [int(c) for c in fmt]
    return np.stack([np.concatenate([np.random.default_rng([g, int(v), r]).random((BLOCK, 3)).max(-1) for r in roles])
                     for v in views])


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
    t0 = time.time()
    dev = a.device
    cfg = TM.compose("eo_seg/mm5b_s", [f"seg.root={a.mm5b_root}", "seed=42"])
    ds = M5.build(cfg, "eval")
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
    assert len(layers) == 1 and layers[0].cfg.mor.rand_router and layers[0].eo_table is None
    layer, st = layers[0], {"taken": [], "calls": 0}
    orig = layer.select_tokens_and_batch_with_padding

    def sel(x, *args, top_expert_indices=None, index=None, **kw):
        st["taken"].append((top_expert_indices.detach() + 1).to(torch.int8).cpu())
        return orig(x, *args, top_expert_indices=top_expert_indices, index=index, **kw)

    def force(w):
        d = st["depth"].to(w.device)
        out = torch.zeros_like(w)
        return out.scatter_(-1, (d - 1).unsqueeze(-1), st["gate"].to(w.device, w.dtype).unsqueeze(-1))
    layer.select_tokens_and_batch_with_padding = sel
    layer.rand_override = force
    bad_depth, ctl_depth = 0, 0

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
    def loss(fmt, given, levels, depth_fn, idx, g):
        """{level: [B, 196] loss of its codes} with every position at depth_fn(L), under gate seed g."""
        nonlocal bad_depth, ctl_depth
        b = rows(fmt, given, idx)
        B, L = b["input_ids"].shape
        d = torch.as_tensor(depth_fn(L), dtype=torch.long).expand(B, L)
        st.update(depth=d, gate=torch.from_numpy(gates(views[idx], fmt, g)), taken=[])
        h = model.model(**{k: v.to(dev) for k, v in b.items()}).last_hidden_state
        assert len(st["taken"]) >= 1
        moved = d.clone()
        moved[0, 5] = moved[0, 5] % 3 + 1                         # C3's control: one position changed
        for t in st["taken"]:
            bad_depth += int((t.long() != d).sum())
            ctl_depth += int((t.long() != moved).sum())
        out = {}
        for lv in levels:
            m = BLOCK * (1 + fmt.index(str(lv))) + 1              # the level's first code
            y = b["input_ids"][:, m:m + NC].to(dev)
            lg = model.lm_head(h[:, m - 1:m - 1 + NC]).float()
            out[lv] = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction="none").view(B, NC).cpu().numpy()
        return out

    def sweep(fmt, given, levels, depth_fn):
        """{level: (crop means [gates, n], cell losses averaged over the gates [n, 196])}"""
        got = {lv: np.empty((len(GATES), n, NC), np.float32) for lv in levels}
        for gi, g in enumerate(GATES):
            for lo in range(0, n, a.rows):
                r = loss(fmt, given, levels, depth_fn, pick[lo:lo + a.rows], g)
                for lv in levels:
                    got[lv][gi, lo:lo + a.rows] = r[lv]
        return {lv: (v.astype(np.float64).mean(-1), v.mean(0)) for lv, v in got.items()}
    ce, cell, times = {}, {}, {}
    todo = list(CONTEXTS.items()) + ([] if a.no_extra else list(ORDERS.items()))
    for name, (fmt, given, levels) in todo:
        t1 = time.time()
        for d in (1, 2, 3):
            for lv, (m, c) in sweep(fmt, given, levels, lambda L, d=d: np.full(L, d)).items():
                ce[f"{name}|L{lv}|{d}"] = m
                if name in CONTEXTS:
                    cell[f"cell|{name}|L{lv}|{d}"] = c
        times[name] = round(time.time() - t1, 1)
        print(f"{name}: {times[name]} s; " + ", ".join(f"{k} {ce[k].mean():.4f}" for k in ce if k.startswith(name + "|")), flush=True)
    for name, (fmt, given, child) in ({} if a.no_extra else SPLITS).items():
        t1 = time.time()
        for c, p in PAIRS:
            def dep(L, c=c, p=p):
                x = np.full(L, 2)
                for j, lv in enumerate(fmt):
                    s = BLOCK * (1 + j) + 1
                    if int(lv) == child:
                        x[s - 1:s - 1 + NC] = c                   # the child's queries: its task token and 195 codes
                    else:
                        x[s:s + NC] = p                           # a parent's codes
                return x
            ce[f"split_{name}|L{child}|c{c}p{p}"] = sweep(fmt, given, (child,), dep)[child][0]
        times["split_" + name] = round(time.time() - t1, 1)
        print(f"split {name}: {times['split_' + name]} s", flush=True)
    wf = next(p for p in (Path(a.ckpt) / "pytorch_model.bin", Path(a.ckpt) / "model.safetensors") if p.is_file())
    head = os.popen(f"git -C {REPO} rev-parse HEAD 2>/dev/null").read().strip()
    meta = {"ckpt": str(a.ckpt), "config": a.config, "weights_sha256": hashlib.sha256(wf.read_bytes()).hexdigest(),
            "head": head, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "when": time.strftime("%Y-%m-%d %H:%M:%S"), "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "precision": "fp32", "matmul": torch.get_float32_matmul_precision(), "torch": torch.__version__,
            "rows": a.rows, "crops": n, "scenes": int(len(set(scene[pick]))), "seconds": round(time.time() - t0), "times": times,
            "C3": {"positions off": bad_depth, "control, one position changed": ctl_depth}, "loaded": str(loaded)[:400],
            "peak_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20) if dev == "cuda" else None}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, scene=scene[pick], view=views[pick], donor0=views[don[0][pick]], donor1=views[don[1][pick]],
                        **{f"ce|{k}": v for k, v in ce.items()}, **cell)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("seconds", "C3", "peak_mib", "device", "matmul")}), flush=True)
    return 0 if bad_depth == 0 and ctl_depth > 0 else 1


# --------------------------------------------------------------------------------------------------- read
def interval(x: np.ndarray, scene: np.ndarray):
    """(mean, half-width): the mean over crops, the 95% t interval from the standard error clustered by scene."""
    x, G = np.asarray(x, np.float64), np.unique(scene)
    r = x - x.mean()
    s = np.array([r[scene == g].sum() for g in G])
    se = np.sqrt(len(G) / (len(G) - 1) * (s ** 2).sum()) / len(x)
    return float(x.mean()), float(T975[len(G) - 1] * se)


def share_diff(ga, ca, gb, cb, scene):
    """mean(ga)/mean(ca) - mean(gb)/mean(cb), with a 95% t interval by a jackknife over scenes."""
    f = lambda m: float(ga[m].mean() / ca[m].mean() - gb[m].mean() / cb[m].mean())     # noqa: E731
    G = np.unique(scene)
    j = np.array([f(scene != g) for g in G])
    se = np.sqrt((len(G) - 1) / len(G) * ((j - j.mean()) ** 2).sum())
    return f(np.ones(len(scene), bool)), float(T975[len(G) - 1] * se)


def klass(ms) -> str:
    """The rule's class from the seeds' (mean, half-width) pairs."""
    if all(m - h > 0 and m >= MARGIN for m, h in ms):
        return "more"
    if all(m + h < 0 and m <= -MARGIN for m, h in ms):
        return "less"
    if all(-MARGIN < m - h and m + h < MARGIN for m, h in ms):
        return "the same"
    return "not resolved"


def side(ms) -> str:
    if all(m - h > 0 for m, h in ms):
        return "larger"
    if all(m + h < 0 for m, h in ms):
        return "smaller"
    return "no shared direction"


def sentence(D: str, sh: str, J: str) -> str:
    """The rule's sentence for one level (section 4's table; D and J one at a time)."""
    d = {"the same": "an extra pass is worth the same whether the map is written after its parents or directly" if sh ==
         "no shared direction" else f"an extra pass is worth the same in nats after the parents, but a {sh} share of the loss that is left",
         "more": "an extra pass is worth more once the parents are written", "less": "an extra pass is worth less once the parents are written",
         "not resolved": "what an extra pass is worth after the parents, against writing the map directly, is not settled"}[D]
    if D == "less" and sh != "smaller":
        d += " (fewer nats because less is left, not a smaller share)"
    if D == "more" and sh != "larger":
        d += " (more nats, not a larger share)"
    j = {"the same": "it does not change how strongly the model follows its parents", "more": "it makes the model follow its parents more strongly",
         "less": "it makes the model follow its parents less strongly", "not resolved": "whether it changes how strongly the model follows its parents is not settled"}[J]
    tag = {("the same", "the same"): "NOTHING SPECIAL: " if sh == "no shared direction" else "", ("more", "more"): "SPECIAL, in recursion's favour: ",
           ("less", "less"): "THE CHAIN DOES PART OF THE PASS'S WORK: ", ("less", "the same"): "LESS AFTER A MAP, NOT FOR WHAT IT SAYS: ",
           ("more", "the same"): "MORE AFTER A MAP, NOT FOR WHAT IT SAYS: ", ("more", "less"): "MORE AFTER A MAP, NOT FOR WHAT IT SAYS: "}.get((D, J), "")
    return f"{tag}{d}; {j}"


def analyse(zs: dict) -> dict:
    """zs: seed -> {"scene": [N], "ce": {key: [gates, N]}}. Every number of the rule, for the seeds given."""
    res = {"levels": {}, "controls": {}, "seeds": sorted(zs)}
    seeds = sorted(zs)
    C = {s: {k: v.mean(0) for k, v in zs[s]["ce"].items()} for s in seeds}
    c1, c1x = {}, {}
    for s in seeds:
        a = np.stack([C[s][f"none1|L1|{d}"] for d in (1, 2, 3)])
        b = np.stack([C[s][f"true|L1|{d}"] for d in (1, 2, 3)])
        c1[s], c1x[s] = float(np.abs(a - b).max()), float((np.abs(np.roll(a, 1, axis=1) - b) > 1e-3).mean())
    res["controls"]["C1"] = {"ok": all(v <= 1e-3 for v in c1.values()) and all(v > 0.5 for v in c1x.values()), "largest gap a crop": c1,
                             "share of crops off when shifted by one": c1x}
    for lv in (2, 3):
        L = {}
        ctx = {"none": f"none{lv}", "true": "true", "wrong": f"wrong{lv}", "second": f"second{lv}"}
        E = {s: {c: {d: C[s][f"{n}|L{lv}|{d}"] for d in (1, 2, 3)} for c, n in ctx.items()} for s in seeds}
        L["ce"] = {s: {c: {d: float(E[s][c][d].mean()) for d in (1, 2, 3)} for c in ctx} for s in seeds}
        use = {k: [interval(E[s][c][2] - E[s]["true"][2], zs[s]["scene"]) for s in seeds] for k, c in (("wrong - true", "wrong"), ("none - true", "none"))}
        L["parent use at 2 passes"] = use
        L["uses parent"] = all(m - h > 0 for v in use.values() for m, h in v)
        for k, name in ((2, "second pass"), (3, "third pass")):
            g = {s: {c: E[s][c][k - 1] - E[s][c][k] for c in ctx} for s in seeds}
            iv = lambda x, y: [interval(g[s][x] - g[s][y], zs[s]["scene"]) for s in seeds]      # noqa: E731
            r = {"gain": {c: [interval(g[s][c], zs[s]["scene"]) for s in seeds] for c in ctx}, "D": iv("true", "none"),
                 "J": iv("true", "wrong"), "J, second donor": iv("true", "second"), "C2": iv("second", "wrong")}
            r["share"] = [share_diff(g[s]["true"], E[s]["true"][k - 1], g[s]["none"], E[s]["none"][k - 1], zs[s]["scene"]) for s in seeds]
            r["D class"], r["share side"] = klass(r["D"]), side(r["share"])
            j, j2, c2 = klass(r["J"]), klass(r["J, second donor"]), klass(r["C2"])
            r["C2 class"] = c2
            r["J class"] = ("not read (C2)" if c2 in ("more", "less") else j if c2 == "the same" or j == j2 else "not resolved")
            r["sentence"] = sentence(r["D class"], r["share side"], r["J class"] if r["J class"] in ("more", "less", "the same") else "not resolved")
            L[name] = r
        res["levels"][f"L{lv}"] = L
    if len(seeds) < 2:
        res["note"] = ONE_SEED
        for L in res["levels"].values():
            L["uses parent"] = ONE_SEED
            for r in (L["second pass"], L["third pass"]):
                r.update({"D class": ONE_SEED, "share side": ONE_SEED, "J class": ONE_SEED, "C2 class": ONE_SEED, "sentence": ONE_SEED})
    # descriptive: the gain of a pass on each direct level and each order; child against parents
    res["direct gains"] = {f"L{lv}": {k: [interval(C[s][f"none{lv}|L{lv}|{k - 1}"] - C[s][f"none{lv}|L{lv}|{k}"], zs[s]["scene"]) for s in seeds]
                                      for k in (2, 3)} for lv in (1, 2, 3)}
    if all(f"o23|L3|1" in C[s] for s in seeds):
        res["orders"] = {n: {k: [interval(C[s][f"{n}|L{lv[0]}|{k - 1}"] - C[s][f"{n}|L{lv[0]}|{k}"], zs[s]["scene"]) for s in seeds]
                             for k in (2, 3)} for n, (_, _, lv) in ORDERS.items()}
        sp = {}
        for n, (_, _, ch) in SPLITS.items():
            u = {"true2": "true|L2|2", "true3": "true|L3|2", "wrong2": "wrong2|L2|2", "wrong3": "wrong3|L3|2"}[n]
            q = lambda s, c, p: C[s][u] if (c, p) == (2, 2) else C[s][f"split_{n}|L{ch}|c{c}p{p}"]    # noqa: E731
            sp[n] = {"child's 2nd pass, parents at 1": [interval(q(s, 1, 1) - q(s, 2, 1), zs[s]["scene"]) for s in seeds],
                     "child's 2nd pass, parents at 2": [interval(q(s, 1, 2) - q(s, 2, 2), zs[s]["scene"]) for s in seeds],
                     "parents' 2nd pass, child at 2": [interval(q(s, 2, 1) - q(s, 2, 2), zs[s]["scene"]) for s in seeds],
                     "interaction": [interval((q(s, 1, 2) - q(s, 2, 2)) - (q(s, 1, 1) - q(s, 2, 1)), zs[s]["scene"]) for s in seeds]}
        res["child and parents"] = sp
    return res


def _load(f) -> dict:
    z = np.load(f)
    return {"scene": z["scene"], "view": z["view"], "ce": {k[3:]: z[k] for k in z.files if k.startswith("ce|")},
            "meta": json.loads(Path(f).with_suffix(".json").read_text())}


def run_counts(d: Path) -> dict:
    """Section 4's "a run counts if", from the pulled reading files."""
    x = {"train_done": (d / "train_done.json").is_file(), "hashes": (d / "SHA256SUMS").is_file(),
         "never stopped": not any((d / f).exists() for f in ("sentinel_stop.json", "record_stop.json", "yielded.json"))}
    log = next(d.glob("joblogs/mxrmm5b-*.log"), None)
    txt = "\n".join(p.read_text(errors="replace") for p in d.glob("joblogs/mxrmm5b-*[0-9].log")) if log else ""
    last_read = re.search(r"final sentinel read: ((OK|NOTE)\b.*|.*)", txt)      # NOTE: one isolated fp16 skip, never a stop
    x["the pod's checks"] = all(w in txt for w in ("MM-5B's tokens: 14 files", "= the gate's seed")) and bool(last_read and last_read[2])
    st = json.loads((d / "checkpoint-3300/trainer_state.json").read_text())
    lg = [e for e in st["log_history"] if "loss" in e]
    x["3300 updates, finite losses"] = st["global_step"] == 3300 and all(np.isfinite(float(e["loss"])) for e in lg)
    rows = [json.loads(q) for q in (d / "depth_shares.jsonl").read_text().splitlines() if q.strip()]
    h = rows[0]["header"]
    last = {r["step"]: np.asarray(r["counts"]) for r in rows if "step" in r}
    c = sum(last.values()).reshape(len(h["streams"]), len(h["stream_classes"]), -1)
    sh = {f"L{lv}": (c[h["streams"].index("mm5b"), h["stream_classes"].index(f"MAP_MM5B_L{lv}")]) for lv in (1, 2, 3)}
    sh = {k: (v / v.sum()).round(4).tolist() for k, v in sh.items()}
    x["a depth line for every update"] = sorted(last) == list(range(1, 3301))
    x["each level at 1/3 a depth"] = all(abs(v - 1 / 3) <= 0.01 for q in sh.values() for v in q)
    return {"counts": all(x.values()), "checks": x, "depth shares": sh, "final sentinel": last_read[1][:300] if last_read else None}


def _table(res: dict) -> str:
    f = lambda v: " / ".join(f"{m:+.4f} ± {h:.4f}" for m, h in v)       # noqa: E731
    o = [f"# R-mm5b, point 5: the read ({time.strftime('%Y-%m-%d %H:%M')}; seeds {res['seeds']})", ""]
    for k, v in res["controls"].items():
        o.append(f"- {k}: {'ok' if v['ok'] else 'FAILED'} ({json.dumps({a: b for a, b in v.items() if a != 'ok'})[:300]})")
    for lv, L in res["levels"].items():
        o += ["", f"## {lv}", "", f"Uses its parents: {L['uses parent']}. At 2 passes, wrong − true {f(L['parent use at 2 passes']['wrong - true'])}; "
              f"none − true {f(L['parent use at 2 passes']['none - true'])}.", "", "| loss, seed | context | 1 pass | 2 passes | 3 passes |", "|---|---|---|---|---|"]
        o += [f"| {s} | {c} | " + " | ".join(f"{L['ce'][s][c][d]:.4f}" for d in (1, 2, 3)) + " |" for s in res["seeds"] for c in L["ce"][s]]
        for k in ("second pass", "third pass"):
            r = L[k]
            o += ["", f"**{k}:** gain with no parent {f(r['gain']['none'])}, true {f(r['gain']['true'])}, wrong {f(r['gain']['wrong'])}",
                  f"- D {f(r['D'])}: **{r['D class']}**; share {f(r['share'])}: {r['share side']}", f"- J {f(r['J'])}: **{r['J class']}** (second donor {f(r['J, second donor'])}; C2 {f(r['C2'])}: {r['C2 class']})",
                  f"- {r['sentence']}"]
    return "\n".join(o) + "\n"


def cmd_read(a) -> int:
    zs = {s: _load(f) for s, f in ((42, a.s42), (43, a.s43)) if f}
    if len(zs) == 2:
        assert np.array_equal(zs[42]["view"], zs[43]["view"]) and np.array_equal(zs[42]["scene"], zs[43]["scene"])
    res = analyse(zs)
    res["controls"]["C3"] = {"ok": all(z["meta"]["C3"]["positions off"] == 0 and z["meta"]["C3"]["control, one position changed"] > 0
                                       for z in zs.values()), **{str(s): z["meta"]["C3"] for s, z in zs.items()}}
    st = selftest(quiet=True)
    res["controls"]["C4"] = {"ok": st[0] == st[1], "planted cases": f"{st[0]} of {st[1]}"}
    if a.runs:
        res["runs"] = {s: run_counts(Path(d)) for s, d in zip(sorted(zs), a.runs)}
    res["meta"] = {s: z["meta"] for s, z in zs.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "read.md").write_text(_table(res))
    print(_table(res))
    print("runs:", json.dumps({s: r["counts"] for s, r in res.get("runs", {}).items()}))
    return 0 if all(v["ok"] for v in res["controls"].values()) else 1


# ----------------------------------------------------------------------------------------------- selftest (C4)
def _plant(D, J, seed, noise=0.004, share=None, donor=0.0, use=0.3):
    """Losses with a second pass worth 0.02 written direct, 0.02 + D after true parents and 0.02 + D - J after wrong ones."""
    rng = np.random.default_rng([77, seed])
    scene = np.repeat(np.arange(15), 60)
    N, ce = len(scene), {}
    base = 3 + rng.normal(0, 0.4, N)
    sc = lambda s: rng.normal(0, s, 15)[scene] + rng.normal(0, 5 * s, N)           # noqa: E731
    lev = {"none1": (1, 0, 0.02), "true1": (1, 0, 0.02)}
    for lv in (2, 3):
        lev.update({f"none{lv}": (lv, 0, 0.02), f"true{lv}": (lv, -use, 0.02 + D), f"wrong{lv}": (lv, +use, 0.02 + D - J),
                    f"second{lv}": (lv, +use, 0.02 + D - J + donor)})
    for n, (lv, off, g) in lev.items():
        key = f"true|L{lv}" if n.startswith("true") else f"{n}|L{lv}"
        c1 = base + off
        c2 = c1 - g - (sc(noise) if lv > 1 else 0)
        c3 = c2 - 0.001 - (sc(noise) if lv > 1 else 0)
        for d, c in ((1, c1), (2, c2), (3, c3)):
            ce[f"{key}|{d}"] = np.stack([c, c])
    if share is not None:                                                          # a large difference in what is left to save
        for d in (1, 2, 3):
            ce[f"true|L2|{d}"] = ce[f"true|L2|{d}"] - share
    return {"scene": scene, "ce": ce}


def _plant_run(d: Path, fault: str = "") -> Path:
    """A run's reading files as the pull lays them out, with one planted fault."""
    (d / "joblogs").mkdir(parents=True)
    (d / "checkpoint-3300").mkdir()
    for f in ("train_done.json", "SHA256SUMS") + (("sentinel_stop.json",) if fault == "stopped" else ()):
        (d / f).write_text("x")
    word = {"note": "NOTE one grad_norm nan at 1200", "stop read": "STOP SKIPS"}.get(fault, "OK 330 logs")
    (d / "joblogs/mxrmm5b-mxrmm5b_s42_20261222_2300.log").write_text(
        f"## MM-5B's tokens: 14 files under x\n## the data record: sha256 y = the gate's seed-42 record\n## final sentinel read: {word}\n")
    lg = [{"loss": float("nan") if fault == "nan" and i == 500 else 3.0, "step": i} for i in range(10, 3301, 10)]
    (d / "checkpoint-3300/trainer_state.json").write_text(json.dumps({"global_step": 3300, "log_history": lg}))
    names = ["S2L2A", "MAP_MM5B_L1", "MAP_MM5B_L2", "MAP_MM5B_L3"]
    c = np.full((2, len(names), 3), 100)
    if fault == "share":
        c[1, 3] = (120, 90, 90)
    rows = [{"header": {"streams": ["single", "mm5b"], "stream_classes": names}}]
    rows += [{"step": i, "counts": c.reshape(-1, 3).tolist()} for i in range(1, 3301) if not (fault == "gap" and i == 1700)]
    (d / "depth_shares.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d


def selftest(quiet=False):
    ok, n = 0, 0

    def check(name, got, want):
        nonlocal ok, n
        n += 1
        ok += got == want
        if not quiet or got != want:
            print(f"[{'PASS' if got == want else 'FAIL'}] {name}: {got}" + ("" if got == want else f", wanted {want}"))
    run = lambda *p, **k: analyse({s: _plant(*p, s, **k) for s in (42, 43)})        # noqa: E731
    two = lambda r: (r["levels"]["L2"]["second pass"]["D class"], r["levels"]["L2"]["second pass"]["J class"])     # noqa: E731
    q = dict(noise=0.0005)
    check("nothing", two(run(0.0, 0.0, **q)), ("the same", "the same"))
    check("nothing: the tag", run(0.0, 0.0, use=0.0001, **q)["levels"]["L2"]["second pass"]["sentence"].startswith("NOTHING SPECIAL"), True)
    check("more, more", two(run(0.012, 0.012, **q)), ("more", "more"))
    check("less, less", two(run(-0.012, -0.012, **q)), ("less", "less"))
    check("less, the same", two(run(-0.012, 0.0, **q)), ("less", "the same"))
    check("less, more", two(run(-0.012, 0.012, **q)), ("less", "more"))
    check("the same, more", two(run(0.0, 0.012, **q)), ("the same", "more"))
    check("a wide interval", two(run(0.0, 0.0, noise=0.03)), ("not resolved", "not resolved"))
    mixed = analyse({42: _plant(0.012, 0.012, 42, **q), 43: _plant(-0.012, -0.012, 43, **q)})
    check("seeds that disagree", two(mixed), ("not resolved", "not resolved"))
    check("a donor that matters blocks J only", two(run(0.012, 0.012, donor=0.02, **q)), ("more", "not read (C2)"))
    check("the share: same nats, less left", run(0.0, 0.0, share=1.5, **q)["levels"]["L2"]["second pass"]["share side"], "larger")
    check("parents unused", run(0.0, 0.0, use=0.0, noise=0.01)["levels"]["L2"]["uses parent"], False)
    check("parents used", run(0.0, 0.0, **q)["levels"]["L2"]["uses parent"], True)
    check("one seed gives no class", {two(analyse({s: _plant(0.012, 0.012, s, **q)})) for s in (42, 43)}, {(ONE_SEED, ONE_SEED)})
    p = {s: _plant(0.0, 0.0, s, **q) for s in (42, 43)}
    check("C1 holds", analyse(p)["controls"]["C1"]["ok"], True)
    p[43]["ce"]["true|L1|2"] = np.roll(p[43]["ce"]["true|L1|2"], 1, axis=1)
    check("C1 catches crops shifted by one", analyse(p)["controls"]["C1"]["ok"], False)
    m, h = interval(np.r_[np.ones(30), -np.ones(30)], np.repeat(np.arange(6), 10))
    check("the interval clusters by scene", (m, round(h, 3)), (0.0, round(T975[5] * np.sqrt(6 / 5 * 6 * 100) / 60, 3)))
    sc = np.repeat(np.arange(15), 5)
    d0 = donors(sc, 0)
    d1 = donors(sc, 1, d0)
    check("donors: another scene, two different crops", bool((sc[d0] != sc).all() and (sc[d1] != sc).all() and (d0 != d1).all()), True)
    g = gates([7, 9], "12", 0)
    g2 = gates([7], "2", 0)
    check("gates: a block's gates do not depend on the context", bool(np.array_equal(g[0, 2 * BLOCK:], g2[0, BLOCK:]) and
                                                                      not np.array_equal(g[0], g[1])), True)
    with tempfile.TemporaryDirectory() as t:
        for f, want in (("", True), ("note", True), ("stop read", False), ("stopped", False), ("nan", False), ("share", False), ("gap", False)):
            check(f"a run counts, planted: {f or 'clean'}", run_counts(_plant_run(Path(t) / (f or "clean").replace(" ", "_"), f))["counts"], want)
    return ok, n


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    for k, kw in (("--ckpt", dict(required=True)), ("--config", dict(required=True)), ("--out", dict(required=True)),
                  ("--mm5b-root", dict(default="/data/enric/data")), ("--device", dict(default="cuda")),
                  ("--rows", dict(type=int, default=32)), ("--limit", dict(type=int, default=0)), ("--no-extra", dict(action="store_true"))):
        c.add_argument(k, **kw)
    r = sub.add_parser("read")
    r.add_argument("--s42")
    r.add_argument("--s43")
    r.add_argument("--runs", nargs="*")
    r.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        ok, n = selftest()
        print(f"{ok} of {n}")
        return 0 if ok == n else 1
    return cmd_capture(a) if a.cmd == "capture" else cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
